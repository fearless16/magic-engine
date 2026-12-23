use std::collections::HashSet;
use std::io;

use crate::loader::model_index::ModelIndex;
use crate::storage::cache_sim::{
    SimulationResult, SimulationTensor, simulate_placement_with_tensors,
};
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

#[derive(Debug, Clone)]
struct ActiveCandidate {
    name: String,

    /*
    RAM cost after decoding.

    Greedy packing and placement budget use
    this value.
    */
    resident_bytes: usize,
    resident_bytes_u64: u64,

    ordinal: usize,
}

#[derive(Debug)]
struct GreedyChoice {
    name: String,

    resident_bytes: usize,
    resident_bytes_u64: u64,

    ordinal: usize,

    marginal_saved_bytes: u64,
    marginal_saved_reads: u64,

    result: SimulationResult,
}

pub fn plan_from_simulation(
    index: &ModelIndex,
    events: &[TraceEvent],
    reuse_stats: &[ReuseStat],
    candidate_names: &[&str],
    budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let (active_candidates, simulation_tensors) =
        collect_active_candidates(index, events, candidate_names)?;

    let baseline = simulate_placement_with_tensors(events, &simulation_tensors, &[], budget_bytes)?;

    let mut current_result = baseline.clone();

    let mut pinned_names = Vec::<String>::new();

    let mut used_bytes = 0_usize;

    loop {
        let mut best_choice: Option<GreedyChoice> = None;

        for candidate in &active_candidates {
            if pinned_names.iter().any(|name| name == &candidate.name) {
                continue;
            }

            let next_used = used_bytes
                .checked_add(candidate.resident_bytes)
                .ok_or_else(|| invalid_data("placement resident byte count overflow"))?;

            if next_used > budget_bytes {
                continue;
            }

            let mut trial_pins = pinned_names.clone();

            trial_pins.push(candidate.name.clone());

            let trial_result = simulate_placement_with_tensors(
                events,
                &simulation_tensors,
                &trial_pins,
                budget_bytes,
            )?;

            if !simulation_better(&trial_result, &current_result) {
                continue;
            }

            let marginal_saved_bytes = current_result
                .total_bytes()
                .saturating_sub(trial_result.total_bytes());

            let marginal_saved_reads = current_result
                .total_reads()
                .saturating_sub(trial_result.total_reads());

            let choice = GreedyChoice {
                name: candidate.name.clone(),

                resident_bytes: candidate.resident_bytes,

                resident_bytes_u64: candidate.resident_bytes_u64,

                ordinal: candidate.ordinal,

                marginal_saved_bytes,

                marginal_saved_reads,

                result: trial_result,
            };

            let replace = match &best_choice {
                None => true,

                Some(current_best) => greedy_choice_better(&choice, current_best),
            };

            if replace {
                best_choice = Some(choice);
            }
        }

        let Some(choice) = best_choice else {
            break;
        };

        used_bytes = used_bytes
            .checked_add(choice.resident_bytes)
            .ok_or_else(|| invalid_data("placement resident byte count overflow"))?;

        pinned_names.push(choice.name);

        current_result = choice.result;
    }

    build_plan(
        budget_bytes,
        used_bytes,
        &baseline,
        &current_result,
        reuse_stats,
        candidate_names,
        pinned_names,
    )
}

/*
Exact oracle retained for tiny workloads.

RAM subset feasibility uses decoded resident
bytes.

SSD objective comes from encoded storage
bytes through the simulator.
*/
pub fn plan_from_simulation_exact(
    index: &ModelIndex,
    events: &[TraceEvent],
    reuse_stats: &[ReuseStat],
    candidate_names: &[&str],
    budget_bytes: usize,
) -> io::Result<PlacementPlan> {
    let (active_candidates, simulation_tensors) =
        collect_active_candidates(index, events, candidate_names)?;

    if active_candidates.len() > 20 {
        return Err(invalid_data(
            "exact placement planner supports at most 20 active candidates",
        ));
    }

    let baseline = simulate_placement_with_tensors(events, &simulation_tensors, &[], budget_bytes)?;

    let mut best_result = baseline.clone();

    let mut best_pins = Vec::<String>::new();

    let mut best_used_bytes = 0_usize;

    let subset_count = 1_usize << active_candidates.len();

    for mask in 1..subset_count {
        let mut pinned_names = Vec::new();

        let mut used_bytes = 0_usize;

        let mut fits_budget = true;

        for (index, candidate) in active_candidates.iter().enumerate() {
            if mask & (1_usize << index) == 0 {
                continue;
            }

            let next_used = used_bytes
                .checked_add(candidate.resident_bytes)
                .ok_or_else(|| invalid_data("placement resident byte count overflow"))?;

            if next_used > budget_bytes {
                fits_budget = false;

                break;
            }

            used_bytes = next_used;

            pinned_names.push(candidate.name.clone());
        }

        if !fits_budget {
            continue;
        }

        let result = simulate_placement_with_tensors(
            events,
            &simulation_tensors,
            &pinned_names,
            budget_bytes,
        )?;

        if exact_result_better(&result, &pinned_names, &best_result, &best_pins) {
            best_result = result;

            best_pins = pinned_names;

            best_used_bytes = used_bytes;
        }
    }

    build_plan(
        budget_bytes,
        best_used_bytes,
        &baseline,
        &best_result,
        reuse_stats,
        candidate_names,
        best_pins,
    )
}

fn collect_active_candidates(
    index: &ModelIndex,
    events: &[TraceEvent],
    candidate_names: &[&str],
) -> io::Result<(Vec<ActiveCandidate>, Vec<SimulationTensor>)> {
    let mut seen = HashSet::new();

    let observed_names = events
        .iter()
        .map(|event| event.name.as_str())
        .collect::<HashSet<_>>();

    let mut active_candidates = Vec::new();

    let mut simulation_tensors = Vec::new();

    for (ordinal, &name) in candidate_names.iter().enumerate() {
        if !seen.insert(name) {
            return Err(invalid_data(format!(
                "duplicate placement candidate: {name}"
            )));
        }

        let entry = index.get(name).ok_or_else(|| {
            invalid_data(format!("placement candidate missing from model: {name}"))
        })?;

        if !observed_names.contains(name) {
            continue;
        }

        let resident_bytes = entry.resident_byte_len()?;

        for event in events.iter().filter(|event| event.name == name) {
            if event.bytes != resident_bytes {
                return Err(invalid_data(format!(
                    "trace resident size does not match model tensor for {name}: trace says {}, decoded tensor requires {resident_bytes}",
                    event.bytes
                )));
            }
        }

        let resident_bytes_usize = usize::try_from(resident_bytes).map_err(|_| {
            invalid_data(format!(
                "resident tensor byte length does not fit usize: {name}"
            ))
        })?;

        active_candidates.push(ActiveCandidate {
            name: name.to_string(),

            resident_bytes: resident_bytes_usize,

            resident_bytes_u64: resident_bytes,

            ordinal,
        });

        simulation_tensors.push(SimulationTensor {
            name: name.to_string(),

            storage_bytes: entry.storage_byte_len(),

            resident_bytes,
        });
    }

    Ok((active_candidates, simulation_tensors))
}

fn simulation_better(candidate: &SimulationResult, current: &SimulationResult) -> bool {
    (
        candidate.total_bytes(),
        candidate.total_reads(),
        candidate.preload_bytes,
    ) < (
        current.total_bytes(),
        current.total_reads(),
        current.preload_bytes,
    )
}

fn greedy_choice_better(candidate: &GreedyChoice, current: &GreedyChoice) -> bool {
    /*
    SSD savings per decoded RAM byte.

    Q8 example:

    save 24 SSD bytes
    using 16 RAM bytes

    NOT using its 8-byte encoded size as
    the RAM denominator.
    */
    let candidate_density_left =
        u128::from(candidate.marginal_saved_bytes) * u128::from(current.resident_bytes_u64);

    let current_density_right =
        u128::from(current.marginal_saved_bytes) * u128::from(candidate.resident_bytes_u64);

    if candidate_density_left != current_density_right {
        return candidate_density_left > current_density_right;
    }

    if candidate.resident_bytes != current.resident_bytes {
        return candidate.resident_bytes < current.resident_bytes;
    }

    if candidate.marginal_saved_reads != current.marginal_saved_reads {
        return candidate.marginal_saved_reads > current.marginal_saved_reads;
    }

    if candidate.result.total_bytes() != current.result.total_bytes() {
        return candidate.result.total_bytes() < current.result.total_bytes();
    }

    if candidate.result.total_reads() != current.result.total_reads() {
        return candidate.result.total_reads() < current.result.total_reads();
    }

    candidate.ordinal < current.ordinal
}

fn exact_result_better(
    candidate: &SimulationResult,
    candidate_pins: &[String],
    current: &SimulationResult,
    current_pins: &[String],
) -> bool {
    (
        candidate.total_bytes(),
        candidate.total_reads(),
        candidate.preload_bytes,
        candidate_pins.len(),
    ) < (
        current.total_bytes(),
        current.total_reads(),
        current.preload_bytes,
        current_pins.len(),
    )
}

fn build_plan(
    budget_bytes: usize,
    used_bytes: usize,
    baseline: &SimulationResult,
    selected: &SimulationResult,
    reuse_stats: &[ReuseStat],
    candidate_names: &[&str],
    pinned_names: Vec<String>,
) -> io::Result<PlacementPlan> {
    let candidate_set = candidate_names.iter().copied().collect::<HashSet<_>>();

    /*
    Reuse analysis is based on logical trace
    bytes, which are decoded resident bytes.

    Therefore observed_lru_bytes remains a RAM
    working-set measurement.
    */
    let observed_lru_bytes = reuse_stats
        .iter()
        .filter(|stat| candidate_set.contains(stat.name.as_str()))
        .filter_map(|stat| stat.required_lru_bytes)
        .max();

    let predicted_saved_bytes = baseline
        .total_bytes()
        .checked_sub(selected.total_bytes())
        .ok_or_else(|| invalid_data("predicted storage savings underflow"))?;

    Ok(PlacementPlan {
        budget_bytes,
        used_bytes,

        observed_lru_bytes,

        baseline_total_bytes: baseline.total_bytes(),

        predicted_preload_bytes: selected.preload_bytes,

        predicted_inference_bytes: selected.inference_bytes,

        predicted_total_bytes: selected.total_bytes(),

        predicted_total_reads: selected.total_reads(),

        predicted_saved_bytes,

        pinned_names,
    })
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

    use crate::loader::model_file::{
        ModelMetadata, NamedTensor, write_model, write_model_v3_quantized_with_metadata,
    };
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

    fn plans_for_budget(budget_bytes: usize) -> (PlacementPlan, PlacementPlan) {
        let path = temp_model_path();

        write_toy_weights(&path);

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let events = toy_events();

        let reuse = analyze_reuse(&events, &CANDIDATES).expect("reuse analysis failed");

        let greedy = plan_from_simulation(&index, &events, &reuse, &CANDIDATES, budget_bytes)
            .expect("greedy placement planning failed");

        let exact = plan_from_simulation_exact(&index, &events, &reuse, &CANDIDATES, budget_bytes)
            .expect("exact placement planning failed");

        fs::remove_file(&path).expect("failed to remove placement model");

        (greedy, exact)
    }

    #[test]
    fn greedy_matches_exact_oracle_at_64_bytes() {
        let (greedy, exact) = plans_for_budget(64);

        assert_eq!(greedy.predicted_total_bytes(), 352);

        assert_eq!(exact.predicted_total_bytes(), 352);

        assert_eq!(
            greedy.predicted_total_bytes(),
            exact.predicted_total_bytes()
        );

        assert_eq!(
            greedy.predicted_total_reads(),
            exact.predicted_total_reads()
        );

        assert_eq!(greedy.used_bytes(), 64);

        assert_eq!(
            greedy.pinned_names(),
            &[
                "q".to_string(),
                "k".to_string(),
                "v".to_string(),
                "o".to_string(),
            ]
        );

        assert_eq!(greedy.baseline_total_bytes(), 544);

        assert_eq!(greedy.predicted_preload_bytes(), 64);

        assert_eq!(greedy.predicted_inference_bytes(), 288);

        assert_eq!(greedy.predicted_saved_bytes(), 192);

        assert_eq!(greedy.observed_lru_bytes(), Some(136));
    }

    #[test]
    fn greedy_matches_exact_oracle_at_32_bytes() {
        let (greedy, exact) = plans_for_budget(32);

        assert_eq!(greedy.used_bytes(), 32);

        assert_eq!(greedy.len(), 2);

        assert_eq!(greedy.predicted_total_bytes(), 448);

        assert_eq!(exact.predicted_total_bytes(), 448);

        assert_eq!(
            greedy.predicted_total_bytes(),
            exact.predicted_total_bytes()
        );

        assert_eq!(greedy.predicted_saved_bytes(), 96);
    }

    #[test]
    fn greedy_keeps_full_lru_when_it_is_optimal() {
        let (greedy, exact) = plans_for_budget(136);

        assert!(greedy.is_empty());

        assert_eq!(greedy.used_bytes(), 0);

        assert_eq!(greedy.remaining_bytes(), 136);

        assert_eq!(greedy.predicted_total_bytes(), 136);

        assert_eq!(exact.predicted_total_bytes(), 136);

        assert_eq!(greedy.predicted_saved_bytes(), 0);
    }

    #[test]
    fn q8_planner_uses_encoded_ssd_bytes_and_decoded_ram_bytes() {
        let path = temp_model_path();

        let tensors = [NamedTensor {
            name: "q8.weight".to_string(),

            tensor: Tensor::new(&[4], vec![1.0, 0.0, 0.0, 1.0]),
        }];

        write_model_v3_quantized_with_metadata(
            &path,
            ModelMetadata {
                vocab_size: 1,
                hidden_size: 2,
                layer_count: 1,
                rope_theta: 10000.0,
            },
            &tensors,
            &["q8.weight"],
        )
        .expect("failed to write q8 placement model");

        let index = ModelIndex::open(&path).expect("failed to index q8 placement model");

        let entry = index.get("q8.weight").expect("missing q8 weight");

        assert_eq!(entry.storage_byte_len(), 8);

        assert_eq!(
            entry
                .resident_byte_len()
                .expect("failed to calculate q8 resident bytes",),
            16
        );

        let events = [
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
        ];

        let candidates = ["q8.weight"];

        let reuse = analyze_reuse(&events, &candidates).expect("reuse analysis failed");

        /*
        8 B budget:

        encoded weight is 8 B on disk,
        but decoded weight is 16 B in RAM.

        Therefore it must NOT fit in cache
        or pinned placement.
        */
        let plan = plan_from_simulation(&index, &events, &reuse, &candidates, 8)
            .expect("q8 planning failed");

        fs::remove_file(&path).expect("failed to remove q8 placement model");

        assert!(plan.is_empty());

        assert_eq!(plan.used_bytes(), 0);

        /*
        Four SSD reads * 8 encoded bytes.
        */
        assert_eq!(plan.baseline_total_bytes(), 32);

        assert_eq!(plan.predicted_total_bytes(), 32);
    }

    #[test]
    fn exact_planner_remains_a_small_model_oracle() {
        let path = temp_model_path();

        let names = (0..21)
            .map(|index| format!("weight.{index}"))
            .collect::<Vec<_>>();

        let tensors = names
            .iter()
            .map(|name| NamedTensor {
                name: name.clone(),

                tensor: Tensor::new(&[1], vec![1.0]),
            })
            .collect::<Vec<_>>();

        write_model(&path, &tensors).expect("failed to write large placement fixture");

        let index = ModelIndex::open(&path).expect("failed to index placement model");

        let candidate_names = names.iter().map(String::as_str).collect::<Vec<_>>();

        let mut events = Vec::new();

        for _ in 0..2 {
            for name in &names {
                events.push(event(name, 4));
            }
        }

        let reuse = analyze_reuse(&events, &candidate_names).expect("reuse analysis failed");

        let greedy = plan_from_simulation(&index, &events, &reuse, &candidate_names, 16)
            .expect("greedy planner should support more than twenty candidates");

        assert_eq!(greedy.used_bytes(), 16);

        assert_eq!(greedy.len(), 4);

        let error = plan_from_simulation_exact(&index, &events, &reuse, &candidate_names, 16)
            .expect_err("exact planner should reject large candidate sets");

        fs::remove_file(&path).expect("failed to remove placement model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
