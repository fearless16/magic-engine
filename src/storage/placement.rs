use std::collections::{HashMap, HashSet};
use std::io;

use crate::loader::model_index::ModelIndex;
use crate::storage::cache_sim::{SimulationResult, simulate_placement};
use crate::storage::reuse::ReuseStat;
use crate::trace::TraceEvent;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    budget_bytes: usize,
    used_bytes: usize,
    observed_lru_bytes: Option<u64>,

    baseline_total_bytes: u64,

    predicted_preload_bytes: u64,
    predicted_inference_bytes: u64,
    predicted_total_bytes: u64,
    predicted_total_reads: u64,
    predicted_saved_bytes: u64,

    pinned_names: Vec<String>,
}

impl PlacementPlan {
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn remaining_bytes(&self) -> usize {
        self.budget_bytes - self.used_bytes
    }

    pub fn observed_lru_bytes(&self) -> Option<u64> {
        self.observed_lru_bytes
    }

    pub fn baseline_total_bytes(&self) -> u64 {
        self.baseline_total_bytes
    }

    pub fn predicted_preload_bytes(&self) -> u64 {
        self.predicted_preload_bytes
    }

    pub fn predicted_inference_bytes(&self) -> u64 {
        self.predicted_inference_bytes
    }

    pub fn predicted_total_bytes(&self) -> u64 {
        self.predicted_total_bytes
    }

    pub fn predicted_total_reads(&self) -> u64 {
        self.predicted_total_reads
    }

    pub fn predicted_saved_bytes(&self) -> u64 {
        self.predicted_saved_bytes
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

pub fn plan_from_simulation(
    index: &ModelIndex,
    events: &[TraceEvent],
    reuse_stats: &[ReuseStat],
    candidate_names: &[&str],
    budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let mut seen = HashSet::new();
    let mut sizes = HashMap::new();
    let mut active_candidates = Vec::new();

    let observed_names = events
        .iter()
        .map(|event| event.name.as_str())
        .collect::<HashSet<_>>();

    for &name in candidate_names {
        if !seen.insert(name) {
            return Err(invalid_data(format!(
                "duplicate placement candidate: {name}"
            )));
        }

        let entry = index.get(name).ok_or_else(|| {
            invalid_data(format!("placement candidate missing from model: {name}"))
        })?;

        let bytes = usize::try_from(entry.byte_len)
            .map_err(|_| invalid_data(format!("tensor byte length does not fit usize: {name}")))?;

        for event in events.iter().filter(|event| event.name == name) {
            if event.bytes != entry.byte_len {
                return Err(invalid_data(format!(
                    "trace tensor size does not match model index: {name}"
                )));
            }
        }

        sizes.insert(name.to_string(), bytes);

        if observed_names.contains(name) {
            active_candidates.push(name.to_string());
        }
    }

    /*
    This is intentionally an exact V0 planner.

    Exhaustive subset search is excellent for
    the current tiny model because it gives us a
    ground-truth placement result.

    It is not intended for thousands of tensors.
    */
    if active_candidates.len() > 20 {
        return Err(invalid_data(
            "exact placement planner supports at most 20 active candidates",
        ));
    }

    let baseline = simulate_placement(events, candidate_names, &[], budget_bytes)?;

    let mut best_result = baseline.clone();
    let mut best_pins = Vec::new();
    let mut best_used_bytes = 0;

    let subset_count = 1_usize << active_candidates.len();

    for mask in 1..subset_count {
        let mut pinned_names = Vec::new();
        let mut used_bytes = 0_usize;
        let mut fits_budget = true;

        for (index, name) in active_candidates.iter().enumerate() {
            if mask & (1_usize << index) == 0 {
                continue;
            }

            let bytes = sizes
                .get(name)
                .copied()
                .expect("active candidate size missing");

            let Some(next_used) = used_bytes.checked_add(bytes) else {
                return Err(invalid_data("placement byte count overflow"));
            };

            if next_used > budget_bytes {
                fits_budget = false;
                break;
            }

            used_bytes = next_used;
            pinned_names.push(name.clone());
        }

        if !fits_budget {
            continue;
        }

        let result = simulate_placement(events, candidate_names, &pinned_names, budget_bytes)?;

        if better_than(&result, &pinned_names, &best_result, &best_pins) {
            best_result = result;
            best_pins = pinned_names;
            best_used_bytes = used_bytes;
        }
    }

    let observed_lru_bytes = reuse_stats
        .iter()
        .filter(|stat| seen.contains(stat.name.as_str()))
        .filter_map(|stat| stat.required_lru_bytes)
        .max();

    let predicted_saved_bytes = baseline
        .total_bytes()
        .checked_sub(best_result.total_bytes())
        .ok_or_else(|| invalid_data("predicted storage savings underflow"))?;

    Ok(PlacementPlan {
        budget_bytes,
        used_bytes: best_used_bytes,
        observed_lru_bytes,

        baseline_total_bytes: baseline.total_bytes(),

        predicted_preload_bytes: best_result.preload_bytes,

        predicted_inference_bytes: best_result.inference_bytes,

        predicted_total_bytes: best_result.total_bytes(),

        predicted_total_reads: best_result.total_reads(),

        predicted_saved_bytes,

        pinned_names: best_pins,
    })
}

fn better_than(
    candidate: &SimulationResult,
    candidate_pins: &[String],
    current: &SimulationResult,
    current_pins: &[String],
) -> bool {
    let candidate_score = (
        candidate.total_bytes(),
        candidate.total_reads(),
        candidate.preload_bytes,
        candidate_pins.len(),
    );

    let current_score = (
        current.total_bytes(),
        current.total_reads(),
        current.preload_bytes,
        current_pins.len(),
    );

    candidate_score < current_score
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
    use crate::storage::reuse::analyze_reuse;
    use crate::tensor::Tensor;

    const CANDIDATES: [&str; 8] = ["q", "k", "v", "o", "gate", "up", "down", "lm_head"];

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "magic-engine-placement-{}-{id}.mge",
            std::process::id(),
        ))
    }

    fn write_toy_weights(path: &Path) {
        write_model(
            path,
            &[
                matrix("q"),
                matrix("k"),
                matrix("v"),
                matrix("o"),
                matrix("gate"),
                matrix("up"),
                matrix("down"),
                NamedTensor {
                    name: "lm_head".to_string(),

                    tensor: Tensor::new(&[6], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                },
            ],
        )
        .expect("failed to write placement model");
    }

    fn matrix(name: &str) -> NamedTensor {
        NamedTensor {
            name: name.to_string(),

            tensor: Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]),
        }
    }

    fn event(name: &str, bytes: u64) -> TraceEvent {
        TraceEvent {
            name: name.to_string(),
            bytes,
        }
    }

    fn toy_events() -> Vec<TraceEvent> {
        let mut events = Vec::new();

        for _ in 0..4 {
            events.extend([
                event("q", 16),
                event("k", 16),
                event("v", 16),
                event("o", 16),
                event("gate", 16),
                event("up", 16),
                event("down", 16),
                event("lm_head", 24),
            ]);
        }

        events
    }

    #[test]
    fn exact_planner_finds_best_64_byte_placement() {
        let path = temp_model_path();

        write_toy_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let events = toy_events();

        let reuse = analyze_reuse(&events, &CANDIDATES).expect("reuse analysis failed");

        let plan = plan_from_simulation(&index, &events, &reuse, &CANDIDATES, 64)
            .expect("placement planning failed");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.observed_lru_bytes(), Some(136));

        assert_eq!(plan.used_bytes(), 64);

        assert_eq!(plan.remaining_bytes(), 0);

        assert_eq!(
            plan.pinned_names(),
            &[
                "q".to_string(),
                "k".to_string(),
                "v".to_string(),
                "o".to_string(),
            ]
        );

        assert_eq!(plan.baseline_total_bytes(), 544);

        assert_eq!(plan.predicted_preload_bytes(), 64);

        assert_eq!(plan.predicted_inference_bytes(), 288);

        assert_eq!(plan.predicted_total_bytes(), 352);

        assert_eq!(plan.predicted_total_reads(), 20);

        assert_eq!(plan.predicted_saved_bytes(), 192);
    }

    #[test]
    fn exact_planner_keeps_full_lru_when_it_is_already_optimal() {
        let path = temp_model_path();

        write_toy_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let events = toy_events();

        let reuse = analyze_reuse(&events, &CANDIDATES).expect("reuse analysis failed");

        let plan = plan_from_simulation(&index, &events, &reuse, &CANDIDATES, 136)
            .expect("placement planning failed");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.observed_lru_bytes(), Some(136));

        assert!(plan.is_empty());

        assert_eq!(plan.used_bytes(), 0);

        assert_eq!(plan.remaining_bytes(), 136);

        assert_eq!(plan.baseline_total_bytes(), 136);

        assert_eq!(plan.predicted_preload_bytes(), 0);

        assert_eq!(plan.predicted_inference_bytes(), 136);

        assert_eq!(plan.predicted_total_bytes(), 136);

        assert_eq!(plan.predicted_total_reads(), 8);

        assert_eq!(plan.predicted_saved_bytes(), 0);
    }

    #[test]
    fn exact_planner_improves_partial_32_byte_budget() {
        let path = temp_model_path();

        write_toy_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let events = toy_events();

        let reuse = analyze_reuse(&events, &CANDIDATES).expect("reuse analysis failed");

        let plan = plan_from_simulation(&index, &events, &reuse, &CANDIDATES, 32)
            .expect("placement planning failed");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(plan.used_bytes(), 32);

        assert_eq!(plan.len(), 2);

        assert_eq!(plan.baseline_total_bytes(), 544);

        assert_eq!(plan.predicted_preload_bytes(), 32);

        assert_eq!(plan.predicted_inference_bytes(), 416);

        assert_eq!(plan.predicted_total_bytes(), 448);

        assert_eq!(plan.predicted_saved_bytes(), 96);
    }

    #[test]
    fn exact_planner_does_not_pin_single_use_tensor_for_no_gain() {
        let path = temp_model_path();

        write_model(
            &path,
            &[NamedTensor {
                name: "only".to_string(),

                tensor: Tensor::new(&[4], vec![1.0, 2.0, 3.0, 4.0]),
            }],
        )
        .expect("failed to write placement model");

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let events = [event("only", 16)];

        let reuse = analyze_reuse(&events, &["only"]).expect("reuse analysis failed");

        let plan = plan_from_simulation(&index, &events, &reuse, &["only"], 16)
            .expect("placement planning failed");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert!(plan.is_empty());

        assert_eq!(plan.baseline_total_bytes(), 16);

        assert_eq!(plan.predicted_total_bytes(), 16);

        assert_eq!(plan.predicted_saved_bytes(), 0);
    }
}
