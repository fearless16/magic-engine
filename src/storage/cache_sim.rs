use std::collections::{HashMap, HashSet};
use std::io;

use crate::trace::TraceEvent;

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
        self.preload_reads
            .checked_add(self.inference_reads)
            .expect("simulation read count overflow")
    }

    pub fn total_bytes(&self) -> u64 {
        self.preload_bytes
            .checked_add(self.inference_bytes)
            .expect("simulation byte count overflow")
    }
}

#[derive(Debug)]
struct CacheEntry {
    bytes: u64,
    last_used: u64,
}

pub fn simulate_placement(
    events: &[TraceEvent],
    candidate_names: &[&str],
    pinned_names: &[String],
    ram_budget_bytes: usize,
) -> io::Result<SimulationResult> {
    let budget =
        u64::try_from(ram_budget_bytes).map_err(|_| invalid_data("ram budget does not fit u64"))?;

    let candidates = candidate_names.iter().copied().collect::<HashSet<_>>();

    let pinned = pinned_names
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();

    if pinned.len() != pinned_names.len() {
        return Err(invalid_data("duplicate pinned tensor"));
    }

    for name in &pinned {
        if !candidates.contains(name) {
            return Err(invalid_data(format!(
                "pinned tensor is not a placement candidate: {name}"
            )));
        }
    }

    let mut sizes = HashMap::<&str, u64>::new();

    for event in events {
        if !candidates.contains(event.name.as_str()) {
            continue;
        }

        match sizes.get(event.name.as_str()) {
            Some(existing) if *existing != event.bytes => {
                return Err(invalid_data(format!(
                    "tensor byte size changed in simulation: {}",
                    event.name
                )));
            }

            Some(_) => {}

            None => {
                sizes.insert(event.name.as_str(), event.bytes);
            }
        }
    }

    let mut pinned_bytes = 0_u64;

    for name in &pinned {
        let bytes = sizes.get(name).copied().ok_or_else(|| {
            invalid_data(format!("pinned tensor was not observed in trace: {name}"))
        })?;

        pinned_bytes = pinned_bytes
            .checked_add(bytes)
            .ok_or_else(|| invalid_data("pinned byte count overflow"))?;
    }

    if pinned_bytes > budget {
        return Err(invalid_data(format!(
            "pinned tensors require {pinned_bytes} bytes but budget is {budget}"
        )));
    }

    let cache_capacity = budget - pinned_bytes;

    let preload_reads = u64::try_from(pinned.len())
        .map_err(|_| invalid_data("pinned tensor count does not fit u64"))?;

    let mut result = SimulationResult {
        pinned_bytes,

        preload_reads,
        preload_bytes: pinned_bytes,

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
        let name = event.name.as_str();

        if !candidates.contains(name) {
            continue;
        }

        if pinned.contains(name) {
            continue;
        }

        clock = clock.wrapping_add(1);

        if let Some(entry) = cache.get_mut(name) {
            entry.last_used = clock;

            result.cache_hits = result
                .cache_hits
                .checked_add(1)
                .ok_or_else(|| invalid_data("simulation hit count overflow"))?;

            continue;
        }

        result.cache_misses = result
            .cache_misses
            .checked_add(1)
            .ok_or_else(|| invalid_data("simulation miss count overflow"))?;

        result.inference_reads = result
            .inference_reads
            .checked_add(1)
            .ok_or_else(|| invalid_data("simulation read count overflow"))?;

        result.inference_bytes = result
            .inference_bytes
            .checked_add(event.bytes)
            .ok_or_else(|| invalid_data("simulation byte count overflow"))?;

        if event.bytes > cache_capacity {
            result.cache_bypasses = result
                .cache_bypasses
                .checked_add(1)
                .ok_or_else(|| invalid_data("simulation bypass count overflow"))?;

            continue;
        }

        while used_bytes
            .checked_add(event.bytes)
            .is_none_or(|next| next > cache_capacity)
        {
            let victim = cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(name, _)| name.clone())
                .ok_or_else(|| invalid_data("simulation cache has no entry to evict"))?;

            let removed = cache
                .remove(&victim)
                .expect("simulation victim disappeared");

            used_bytes -= removed.bytes;

            result.cache_evictions = result
                .cache_evictions
                .checked_add(1)
                .ok_or_else(|| invalid_data("simulation eviction count overflow"))?;
        }

        used_bytes = used_bytes
            .checked_add(event.bytes)
            .ok_or_else(|| invalid_data("simulation cache byte count overflow"))?;

        cache.insert(
            event.name.clone(),
            CacheEntry {
                bytes: event.bytes,
                last_used: clock,
            },
        );
    }

    Ok(result)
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
        let pinned = [
            "q".to_string(),
            "k".to_string(),
            "v".to_string(),
            "o".to_string(),
            "lm_head".to_string(),
        ];

        let error = simulate_placement(&toy_events(), &CANDIDATES, &pinned, 64)
            .expect_err("oversized placement should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn simulation_ignores_non_candidate_events() {
        let events = [event("q", 16), event("resident.norm", 1024), event("q", 16)];

        let result = simulate_placement(&events, &["q"], &[], 16).expect("simulation failed");

        assert_eq!(result.inference_reads, 1);

        assert_eq!(result.inference_bytes, 16);

        assert_eq!(result.cache_hits, 1);

        assert_eq!(result.total_bytes(), 16);
    }
}
