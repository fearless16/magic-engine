use std::collections::{HashMap, HashSet};
use std::io;

use crate::loader::model_index::ModelIndex;
use crate::trace::TensorAccess;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    budget_bytes: usize,
    used_bytes: usize,
    estimated_saved_bytes: u64,
    pinned_names: Vec<String>,
}

impl PlacementPlan {
    pub fn empty(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            estimated_saved_bytes: 0,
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
    estimated_saved_bytes: u64,
}

pub fn plan_from_trace(
    index: &ModelIndex,
    accesses: &[TensorAccess],
    candidate_names: &[&str],
    budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let calls_by_name = accesses
        .iter()
        .map(|access| (access.name.as_str(), access.calls))
        .collect::<HashMap<_, _>>();

    let mut seen = HashSet::new();

    let mut candidates = Vec::new();

    for name in candidate_names {
        if !seen.insert(*name) {
            continue;
        }

        let entry = index.get(name).ok_or_else(|| {
            invalid_data(format!("placement candidate missing from model: {name}"))
        })?;

        let bytes = usize::try_from(entry.byte_len)
            .map_err(|_| invalid_data(format!("tensor byte length does not fit usize: {name}")))?;

        let calls = calls_by_name.get(name).copied().unwrap_or(0);

        let estimated_saved_bytes = calls
            .checked_mul(entry.byte_len)
            .ok_or_else(|| invalid_data(format!("placement savings overflow: {name}")))?;

        candidates.push(Candidate {
            name: (*name).to_string(),
            bytes,
            calls,
            estimated_saved_bytes,
        });
    }

    /*
    V0 hotness heuristic.

    More accesses = more valuable RAM.

    If access counts tie, prefer smaller
    tensors so the fixed byte budget can
    pack more repeatedly-used weights.
    */
    candidates.sort_by(|a, b| {
        b.calls
            .cmp(&a.calls)
            .then_with(|| a.bytes.cmp(&b.bytes))
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut plan = PlacementPlan::empty(budget_bytes);

    for candidate in candidates {
        if candidate.calls == 0 {
            continue;
        }

        let Some(next_used) = plan.used_bytes.checked_add(candidate.bytes) else {
            return Err(invalid_data("placement byte count overflow"));
        };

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
    use std::path::PathBuf;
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

    #[test]
    fn planner_prefers_more_frequently_used_weights() {
        let path = temp_model_path();

        write_model(
            &path,
            &[
                NamedTensor {
                    name: "hot.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![1.0, 2.0]),
                },
                NamedTensor {
                    name: "warm.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![3.0, 4.0]),
                },
                NamedTensor {
                    name: "cold.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![5.0, 6.0]),
                },
            ],
        )
        .expect("failed to write placement model");

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [
            access("hot.weight", 10, 8),
            access("warm.weight", 5, 8),
            access("cold.weight", 1, 8),
        ];

        let plan = plan_from_trace(
            &index,
            &accesses,
            &["hot.weight", "warm.weight", "cold.weight"],
            16,
        )
        .expect("failed to create placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.used_bytes(), 16);

        assert_eq!(plan.remaining_bytes(), 0);

        assert_eq!(
            plan.pinned_names(),
            &["hot.weight".to_string(), "warm.weight".to_string(),]
        );

        assert!(plan.pins("hot.weight"));

        assert!(!plan.pins("cold.weight"));

        assert_eq!(plan.estimated_saved_bytes(), 120);
    }

    #[test]
    fn planner_uses_smaller_weights_to_fill_equal_hotness_budget() {
        let path = temp_model_path();

        write_model(
            &path,
            &[
                NamedTensor {
                    name: "small-a.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![1.0, 2.0]),
                },
                NamedTensor {
                    name: "small-b.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![3.0, 4.0]),
                },
                NamedTensor {
                    name: "large.weight".to_string(),

                    tensor: Tensor::new(&[4], vec![5.0, 6.0, 7.0, 8.0]),
                },
            ],
        )
        .expect("failed to write placement model");

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [
            access("small-a.weight", 4, 8),
            access("small-b.weight", 4, 8),
            access("large.weight", 4, 16),
        ];

        let plan = plan_from_trace(
            &index,
            &accesses,
            &["small-a.weight", "small-b.weight", "large.weight"],
            16,
        )
        .expect("failed to create placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.used_bytes(), 16);

        assert_eq!(plan.len(), 2);

        assert!(plan.pins("small-a.weight"));

        assert!(plan.pins("small-b.weight"));

        assert!(!plan.pins("large.weight"));
    }

    #[test]
    fn planner_ignores_weights_not_seen_during_calibration() {
        let path = temp_model_path();

        write_model(
            &path,
            &[
                NamedTensor {
                    name: "used.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![1.0, 2.0]),
                },
                NamedTensor {
                    name: "unused.weight".to_string(),

                    tensor: Tensor::new(&[2], vec![3.0, 4.0]),
                },
            ],
        )
        .expect("failed to write placement model");

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let accesses = [access("used.weight", 4, 8)];

        let plan = plan_from_trace(&index, &accesses, &["used.weight", "unused.weight"], 16)
            .expect("failed to create placement plan");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.pinned_names(), &["used.weight".to_string(),]);

        assert_eq!(plan.used_bytes(), 8);
    }
}
