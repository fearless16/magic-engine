use std::collections::{HashMap, HashSet};
use std::io;

use crate::loader::model_index::ModelIndex;
use crate::storage::reuse::ReuseStat;
use crate::trace::TensorAccess;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    budget_bytes: usize,
    used_bytes: usize,
    estimated_saved_bytes: u64,
    observed_lru_bytes: Option<u64>,
    pinned_names: Vec<String>,
}

impl PlacementPlan {
    pub fn empty(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            estimated_saved_bytes: 0,
            observed_lru_bytes: None,
            pinned_names: Vec::new(),
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn remaining_bytes(&self) -> usize {
        self.budget_bytes - self.used_bytes
    }

    pub fn estimated_saved_bytes(&self) -> u64 {
        self.estimated_saved_bytes
    }

    pub fn observed_lru_bytes(&self) -> Option<u64> {
        self.observed_lru_bytes
    }

    pub fn pinned_names(&self) -> &[String] {
        &self.pinned_names
    }

    pub fn len(&self) -> usize {
        self.pinned_names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pinned_names.is_empty()
    }

    pub fn pins(&self, name: &str) -> bool {
        self.pinned_names.iter().any(|pinned| pinned == name)
    }
}

#[derive(Debug)]
struct Candidate {
    name: String,
    bytes: usize,
    calls: u64,
    required_lru_bytes: u64,
    estimated_saved_bytes: u64,
}

pub fn plan_from_profile(
    index: &ModelIndex,
    accesses: &[TensorAccess],
    reuse_stats: &[ReuseStat],
    candidate_names: &[&str],
    budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let calls_by_name = accesses
        .iter()
        .map(|access| (access.name.as_str(), access.calls))
        .collect::<HashMap<_, _>>();

    let reuse_by_name = reuse_stats
        .iter()
        .map(|stat| (stat.name.as_str(), stat))
        .collect::<HashMap<_, _>>();

    let budget_u64 =
        u64::try_from(budget_bytes).map_err(|_| invalid_data("ram budget does not fit u64"))?;

    let mut seen = HashSet::new();
    let mut candidates = Vec::new();

    for &name in candidate_names {
        if !seen.insert(name) {
            continue;
        }

        let entry = index.get(name).ok_or_else(|| {
            invalid_data(format!("placement candidate missing from model: {name}"))
        })?;

        let bytes = usize::try_from(entry.byte_len)
            .map_err(|_| invalid_data(format!("tensor byte length does not fit usize: {name}")))?;

        let calls = calls_by_name.get(name).copied().unwrap_or(0);

        if calls == 0 {
            continue;
        }

        let Some(reuse_stat) = reuse_by_name.get(name).copied() else {
            continue;
        };

        if reuse_stat.tensor_bytes != entry.byte_len {
            return Err(invalid_data(format!("reuse tensor size mismatch: {name}")));
        }

        if reuse_stat.accesses != calls {
            return Err(invalid_data(format!("reuse access count mismatch: {name}")));
        }

        /*
        A weight touched only once has no reuse.
        Pinning it cannot save a later disk read.
        */
        if reuse_stat.reuses == 0 {
            continue;
        }

        let Some(required_lru_bytes) = reuse_stat.required_lru_bytes else {
            continue;
        };

        let estimated_saved_bytes = calls
            .checked_mul(entry.byte_len)
            .ok_or_else(|| invalid_data(format!("placement savings overflow: {name}")))?;

        candidates.push(Candidate {
            name: name.to_string(),
            bytes,
            calls,
            required_lru_bytes,
            estimated_saved_bytes,
        });
    }

    let observed_lru_bytes = candidates
        .iter()
        .map(|candidate| candidate.required_lru_bytes)
        .max();

    let mut plan = PlacementPlan::empty(budget_bytes);

    plan.observed_lru_bytes = observed_lru_bytes;

    /*
    If the measured reuse working set already fits in
    the supplied RAM budget, normal LRU is sufficient.

    Do not consume the budget with pinned tensors.
    Leave all of it available to the normal cache.
    */
    if observed_lru_bytes.is_some_and(|required| required <= budget_u64) {
        return Ok(plan);
    }

    /*
    The measured working set does not fit in LRU.

    V1 deliberate-placement ranking:

    1. more calls first
    2. larger LRU requirement first
    3. smaller tensor first
    4. deterministic name order
    */
    candidates.sort_by(|a, b| {
        b.calls
            .cmp(&a.calls)
            .then_with(|| b.required_lru_bytes.cmp(&a.required_lru_bytes))
            .then_with(|| a.bytes.cmp(&b.bytes))
            .then_with(|| a.name.cmp(&b.name))
    });

    for candidate in candidates {
        let next_used = plan
            .used_bytes
            .checked_add(candidate.bytes)
            .ok_or_else(|| invalid_data("placement byte count overflow"))?;

        if next_used > budget_bytes {
            continue;
        }

        plan.used_bytes = next_used;

        plan.estimated_saved_bytes = plan
            .estimated_saved_bytes
            .checked_add(candidate.estimated_saved_bytes)
            .ok_or_else(|| invalid_data("placement savings total overflow"))?;

        plan.pinned_names.push(candidate.name);
    }

    Ok(plan)
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::loader::model_file::{NamedTensor, write_model};
    use crate::tensor::Tensor;

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-placement-{}-{id}.mge",
            std::process::id(),
        ))
    }

    fn access(name: &str, calls: u64, bytes: u64) -> TensorAccess {
        TensorAccess {
            name: name.to_string(),
            calls,
            bytes_per_call: bytes,
            total_bytes: calls * bytes,
        }
    }

    fn reuse(
        name: &str,
        accesses: u64,
        reuses: u64,
        bytes: u64,
        required_lru_bytes: Option<u64>,
    ) -> ReuseStat {
        ReuseStat {
            name: name.to_string(),
            accesses,
            reuses,
            tensor_bytes: bytes,

            min_reuse_distance_bytes: required_lru_bytes.map(|required| required - bytes),

            max_reuse_distance_bytes: required_lru_bytes.map(|required| required - bytes),

            required_lru_bytes,
        }
    }

    fn write_three_weights(path: &Path) {
        write_model(
            path,
            &[
                NamedTensor {
                    name: "a.weight".to_string(),
                    tensor: Tensor::new(&[2], vec![1.0, 2.0]),
                },
                NamedTensor {
                    name: "b.weight".to_string(),
                    tensor: Tensor::new(&[2], vec![3.0, 4.0]),
                },
                NamedTensor {
                    name: "c.weight".to_string(),
                    tensor: Tensor::new(&[2], vec![5.0, 6.0]),
                },
            ],
        )
        .expect("failed to write placement model");
    }

    #[test]
    fn planner_pins_when_observed_lru_working_set_exceeds_budget() {
        let path = temp_model_path();

        write_three_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [
            access("a.weight", 4, 8),
            access("b.weight", 4, 8),
            access("c.weight", 4, 8),
        ];

        let reuse_stats = [
            reuse("a.weight", 4, 3, 8, Some(24)),
            reuse("b.weight", 4, 3, 8, Some(24)),
            reuse("c.weight", 4, 3, 8, Some(24)),
        ];

        let plan = plan_from_profile(
            &index,
            &accesses,
            &reuse_stats,
            &["a.weight", "b.weight", "c.weight"],
            16,
        )
        .expect("failed to build placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.observed_lru_bytes(), Some(24));
        assert_eq!(plan.used_bytes(), 16);

        assert_eq!(
            plan.pinned_names(),
            &["a.weight".to_string(), "b.weight".to_string()]
        );

        assert_eq!(plan.estimated_saved_bytes(), 64);
    }

    #[test]
    fn planner_keeps_lru_when_observed_working_set_fits() {
        let path = temp_model_path();

        write_three_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [
            access("a.weight", 2, 8),
            access("b.weight", 2, 8),
            access("c.weight", 2, 8),
        ];

        let reuse_stats = [
            reuse("a.weight", 2, 1, 8, Some(24)),
            reuse("b.weight", 2, 1, 8, Some(24)),
            reuse("c.weight", 2, 1, 8, Some(24)),
        ];

        let plan = plan_from_profile(
            &index,
            &accesses,
            &reuse_stats,
            &["a.weight", "b.weight", "c.weight"],
            24,
        )
        .expect("failed to build placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.observed_lru_bytes(), Some(24));
        assert!(plan.is_empty());
        assert_eq!(plan.used_bytes(), 0);
        assert_eq!(plan.remaining_bytes(), 24);
    }

    #[test]
    fn planner_prefers_hotter_weight_when_pinning() {
        let path = temp_model_path();

        write_three_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [access("a.weight", 10, 8), access("b.weight", 4, 8)];

        let reuse_stats = [
            reuse("a.weight", 10, 9, 8, Some(16)),
            reuse("b.weight", 4, 3, 8, Some(16)),
        ];

        let plan = plan_from_profile(
            &index,
            &accesses,
            &reuse_stats,
            &["a.weight", "b.weight"],
            8,
        )
        .expect("failed to build placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.pinned_names(), &["a.weight".to_string()]);
        assert_eq!(plan.estimated_saved_bytes(), 80);
    }

    #[test]
    fn planner_does_not_pin_single_use_weight() {
        let path = temp_model_path();

        write_three_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [access("a.weight", 1, 8)];

        let reuse_stats = [reuse("a.weight", 1, 0, 8, None)];

        let plan = plan_from_profile(&index, &accesses, &reuse_stats, &["a.weight"], 8)
            .expect("failed to build placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert!(plan.is_empty());
        assert_eq!(plan.observed_lru_bytes(), None);
    }
}
