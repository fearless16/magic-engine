use std::collections::{HashMap, HashSet};
use std::io;

use crate::trace::TraceEvent;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationTensor {
    pub name: String,

    /*
    Bytes physically stored/read from SSD.

    F32 [2,2] = 16
    Q8  [2,2] = 8
    */
    pub storage_bytes: u64,

    /*
    Bytes occupied after decoding into the
    current RAM Tensor representation.

    Both examples below become F32 Tensor:

    F32 [2,2] = 16
    Q8  [2,2] = 16
    */
    pub resident_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationResult {
    pub pinned_bytes: u64,

    pub preload_reads: u64,
    pub preload_bytes: u64,

    pub inference_reads: u64,
    pub inference_bytes: u64,

    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_evictions: u64,
    pub cache_bypasses: u64,
}

impl SimulationResult {
    pub fn total_reads(&self) -> u64 {
        self.preload_reads + self.inference_reads
    }

    pub fn total_bytes(&self) -> u64 {
        self.preload_bytes + self.inference_bytes
    }
}

#[derive(Debug)]
struct CacheEntry {
    resident_bytes: u64,
    last_used: u64,
}

/*
Compatibility simulator.

This reproduces the old behavior where
storage bytes == resident bytes.

Useful for existing pure-F32 tests.
*/
pub fn simulate_placement(
    events: &[TraceEvent],
    candidate_names: &[&str],
    pinned_names: &[String],
    ram_budget_bytes: usize,
) -> io::Result<SimulationResult> {
    let candidate_set = candidate_names.iter().copied().collect::<HashSet<_>>();

    let mut sizes = HashMap::<String, u64>::new();

    for event in events {
        if !candidate_set.contains(event.name.as_str()) {
            continue;
        }

        match sizes.get(&event.name) {
            Some(previous_bytes) => {
                if *previous_bytes != event.bytes {
                    return Err(invalid_data(format!(
                        "tensor size changed during trace: {}",
                        event.name
                    )));
                }
            }

            None => {
                sizes.insert(event.name.clone(), event.bytes);
            }
        }
    }

    let mut tensors = Vec::with_capacity(sizes.len());

    for &name in candidate_names {
        let Some(bytes) = sizes.get(name) else {
            continue;
        };

        tensors.push(SimulationTensor {
            name: name.to_string(),

            storage_bytes: *bytes,

            resident_bytes: *bytes,
        });
    }

    simulate_placement_with_tensors(events, &tensors, pinned_names, ram_budget_bytes)
}

/*
Storage-aware simulator.

RAM budget is consumed using resident_bytes.

Physical SSD traffic is counted using
storage_bytes.

This distinction is essential for encoded
weights such as Q8.
*/
pub fn simulate_placement_with_tensors(
    events: &[TraceEvent],
    tensors: &[SimulationTensor],
    pinned_names: &[String],
    ram_budget_bytes: usize,
) -> io::Result<SimulationResult> {
    let ram_budget_bytes =
        u64::try_from(ram_budget_bytes).map_err(|_| invalid_data("ram budget does not fit u64"))?;

    let tensor_map = build_tensor_map(tensors)?;

    let mut pinned = HashSet::new();

    let mut pinned_bytes = 0_u64;

    let mut preload_reads = 0_u64;

    let mut preload_bytes = 0_u64;

    for name in pinned_names {
        if !pinned.insert(name.as_str()) {
            return Err(invalid_data(format!("duplicate pinned tensor: {name}")));
        }

        let tensor = tensor_map.get(name.as_str()).ok_or_else(|| {
            invalid_data(format!(
                "pinned tensor is not a simulation candidate: {name}"
            ))
        })?;

        pinned_bytes = pinned_bytes
            .checked_add(tensor.resident_bytes)
            .ok_or_else(|| invalid_data("pinned resident byte count overflow"))?;

        preload_bytes = preload_bytes
            .checked_add(tensor.storage_bytes)
            .ok_or_else(|| invalid_data("pinned preload byte count overflow"))?;

        preload_reads = preload_reads
            .checked_add(1)
            .ok_or_else(|| invalid_data("pinned preload read count overflow"))?;
    }

    if pinned_bytes > ram_budget_bytes {
        return Err(invalid_data(format!(
            "pinned tensors require {pinned_bytes} resident bytes but ram budget is {ram_budget_bytes}"
        )));
    }

    let cache_capacity = ram_budget_bytes - pinned_bytes;

    let mut result = SimulationResult {
        pinned_bytes,

        preload_reads,
        preload_bytes,

        inference_reads: 0,
        inference_bytes: 0,

        cache_hits: 0,
        cache_misses: 0,
        cache_evictions: 0,
        cache_bypasses: 0,
    };

    let mut cache = HashMap::<String, CacheEntry>::new();

    let mut used_bytes = 0_u64;

    let mut clock = 0_u64;

    for event in events {
        let Some(tensor) = tensor_map.get(event.name.as_str()) else {
            /*
            Resident norms, embeddings and other
            non-placement tensors do not
            participate in this simulator.
            */
            continue;
        };

        if event.bytes != tensor.resident_bytes {
            return Err(invalid_data(format!(
                "trace resident size mismatch for {}: trace says {}, placement metadata says {}",
                event.name, event.bytes, tensor.resident_bytes
            )));
        }

        if pinned.contains(event.name.as_str()) {
            continue;
        }

        clock = clock.wrapping_add(1);

        if let Some(entry) = cache.get_mut(&event.name) {
            result.cache_hits = result
                .cache_hits
                .checked_add(1)
                .ok_or_else(|| invalid_data("cache hit count overflow"))?;

            entry.last_used = clock;

            continue;
        }

        result.cache_misses = result
            .cache_misses
            .checked_add(1)
            .ok_or_else(|| invalid_data("cache miss count overflow"))?;

        result.inference_reads = result
            .inference_reads
            .checked_add(1)
            .ok_or_else(|| invalid_data("inference read count overflow"))?;

        result.inference_bytes = result
            .inference_bytes
            .checked_add(tensor.storage_bytes)
            .ok_or_else(|| invalid_data("inference storage byte count overflow"))?;

        if tensor.resident_bytes > cache_capacity {
            result.cache_bypasses = result
                .cache_bypasses
                .checked_add(1)
                .ok_or_else(|| invalid_data("cache bypass count overflow"))?;

            continue;
        }

        while used_bytes
            .checked_add(tensor.resident_bytes)
            .is_none_or(|next_used| next_used > cache_capacity)
        {
            let Some((lru_name, _)) = cache.iter().min_by_key(|(_, entry)| entry.last_used) else {
                return Err(invalid_data(
                    "cache accounting cannot satisfy resident tensor insertion",
                ));
            };

            let lru_name = lru_name.clone();

            let removed = cache
                .remove(&lru_name)
                .expect("selected lru cache entry disappeared");

            used_bytes = used_bytes
                .checked_sub(removed.resident_bytes)
                .ok_or_else(|| invalid_data("cache resident byte count underflow"))?;

            result.cache_evictions = result
                .cache_evictions
                .checked_add(1)
                .ok_or_else(|| invalid_data("cache eviction count overflow"))?;
        }

        used_bytes = used_bytes
            .checked_add(tensor.resident_bytes)
            .ok_or_else(|| invalid_data("cache resident byte count overflow"))?;

        cache.insert(
            event.name.clone(),
            CacheEntry {
                resident_bytes: tensor.resident_bytes,

                last_used: clock,
            },
        );
    }

    Ok(result)
}

fn build_tensor_map(tensors: &[SimulationTensor]) -> io::Result<HashMap<&str, &SimulationTensor>> {
    let mut map = HashMap::with_capacity(tensors.len());

    for tensor in tensors {
        if tensor.resident_bytes == 0 {
            return Err(invalid_data(format!(
                "simulation tensor has zero resident size: {}",
                tensor.name
            )));
        }

        if tensor.storage_bytes == 0 {
            return Err(invalid_data(format!(
                "simulation tensor has zero storage size: {}",
                tensor.name
            )));
        }

        if map.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(invalid_data(format!(
                "duplicate simulation tensor: {}",
                tensor.name
            )));
        }
    }

    Ok(map)
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANDIDATES: [&str; 8] = ["q", "k", "v", "o", "gate", "up", "down", "lm_head"];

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
    fn simulation_matches_observed_lru_thrashing_at_64_bytes() {
        let result =
            simulate_placement(&toy_events(), &CANDIDATES, &[], 64).expect("simulation failed");

        assert_eq!(result.pinned_bytes, 0);

        assert_eq!(result.preload_reads, 0);

        assert_eq!(result.preload_bytes, 0);

        assert_eq!(result.inference_reads, 32);

        assert_eq!(result.inference_bytes, 544);

        assert_eq!(result.cache_hits, 0);

        assert_eq!(result.cache_misses, 32);

        assert_eq!(result.cache_evictions, 29);

        assert_eq!(result.cache_bypasses, 0);

        assert_eq!(result.total_reads(), 32);

        assert_eq!(result.total_bytes(), 544);
    }

    #[test]
    fn simulation_counts_pinned_preload_cost() {
        let pinned = [
            "q".to_string(),
            "k".to_string(),
            "v".to_string(),
            "o".to_string(),
        ];

        let result =
            simulate_placement(&toy_events(), &CANDIDATES, &pinned, 64).expect("simulation failed");

        assert_eq!(result.pinned_bytes, 64);

        assert_eq!(result.preload_reads, 4);

        assert_eq!(result.preload_bytes, 64);

        assert_eq!(result.inference_reads, 16);

        assert_eq!(result.inference_bytes, 288);

        assert_eq!(result.cache_hits, 0);

        assert_eq!(result.cache_misses, 16);

        assert_eq!(result.cache_evictions, 0);

        assert_eq!(result.cache_bypasses, 16);

        assert_eq!(result.total_reads(), 20);

        assert_eq!(result.total_bytes(), 352);
    }

    #[test]
    fn full_lru_budget_costs_one_storage_read_per_weight() {
        let result =
            simulate_placement(&toy_events(), &CANDIDATES, &[], 136).expect("simulation failed");

        assert_eq!(result.inference_reads, 8);

        assert_eq!(result.inference_bytes, 136);

        assert_eq!(result.cache_hits, 24);

        assert_eq!(result.cache_misses, 8);

        assert_eq!(result.cache_evictions, 0);

        assert_eq!(result.total_reads(), 8);

        assert_eq!(result.total_bytes(), 136);
    }

    #[test]
    fn pinning_full_working_set_ties_full_lru_total_storage_cost() {
        let pinned = CANDIDATES
            .iter()
            .map(|name| (*name).to_string())
            .collect::<Vec<_>>();

        let result = simulate_placement(&toy_events(), &CANDIDATES, &pinned, 136)
            .expect("simulation failed");

        assert_eq!(result.pinned_bytes, 136);

        assert_eq!(result.preload_reads, 8);

        assert_eq!(result.preload_bytes, 136);

        assert_eq!(result.inference_reads, 0);

        assert_eq!(result.inference_bytes, 0);

        assert_eq!(result.total_reads(), 8);

        assert_eq!(result.total_bytes(), 136);
    }

    #[test]
    fn simulation_rejects_pins_that_exceed_budget() {
        let pinned = ["lm_head".to_string()];

        let error = simulate_placement(&toy_events(), &CANDIDATES, &pinned, 16)
            .expect_err("oversized pin should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn simulation_ignores_non_candidate_events() {
        let events = [
            event("resident.norm", 1024),
            event("q", 16),
            event("resident.embedding", 2048),
            event("q", 16),
        ];

        let result = simulate_placement(&events, &["q"], &[], 16).expect("simulation failed");

        assert_eq!(result.inference_reads, 1);

        assert_eq!(result.inference_bytes, 16);

        assert_eq!(result.cache_hits, 1);
    }

    #[test]
    fn q8_storage_and_ram_cost_are_accounted_separately() {
        let events = [
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
        ];

        let tensors = [SimulationTensor {
            name: "q8.weight".to_string(),

            /*
            Four Q8 values + one F32 scale.
            */
            storage_bytes: 8,

            /*
            Decoded Tensor contains four F32.
            */
            resident_bytes: 16,
        }];

        let result =
            simulate_placement_with_tensors(&events, &tensors, &[], 8).expect("simulation failed");

        /*
        8 B RAM is not enough for the decoded
        16 B Tensor, so every access bypasses.
        */
        assert_eq!(result.cache_hits, 0);

        assert_eq!(result.cache_misses, 4);

        assert_eq!(result.cache_bypasses, 4);

        /*
        Physical disk traffic uses encoded size:

        4 reads * 8 B = 32 B.
        */
        assert_eq!(result.inference_reads, 4);

        assert_eq!(result.inference_bytes, 32);

        assert_eq!(result.total_bytes(), 32);
    }

    #[test]
    fn q8_decoded_tensor_can_fit_when_ram_budget_matches_resident_size() {
        let events = [
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
            event("q8.weight", 16),
        ];

        let tensors = [SimulationTensor {
            name: "q8.weight".to_string(),

            storage_bytes: 8,
            resident_bytes: 16,
        }];

        let result =
            simulate_placement_with_tensors(&events, &tensors, &[], 16).expect("simulation failed");

        assert_eq!(result.inference_reads, 1);

        assert_eq!(result.inference_bytes, 8);

        assert_eq!(result.cache_misses, 1);

        assert_eq!(result.cache_hits, 3);

        assert_eq!(result.cache_bypasses, 0);
    }

    #[test]
    fn q8_pin_consumes_resident_ram_but_only_reads_encoded_storage() {
        let events = [event("q8.weight", 16), event("q8.weight", 16)];

        let tensors = [SimulationTensor {
            name: "q8.weight".to_string(),

            storage_bytes: 8,
            resident_bytes: 16,
        }];

        let result =
            simulate_placement_with_tensors(&events, &tensors, &["q8.weight".to_string()], 16)
                .expect("simulation failed");

        assert_eq!(result.pinned_bytes, 16);

        assert_eq!(result.preload_reads, 1);

        assert_eq!(result.preload_bytes, 8);

        assert_eq!(result.inference_reads, 0);

        assert_eq!(result.total_bytes(), 8);
    }
}
