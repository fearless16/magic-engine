use std::collections::{HashMap, HashSet};
use std::io;

use crate::trace::TraceEvent;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReuseStat {
    pub name: String,
    pub accesses: u64,
    pub reuses: u64,
    pub tensor_bytes: u64,

    pub min_reuse_distance_bytes: Option<u64>,

    pub max_reuse_distance_bytes: Option<u64>,

    pub required_lru_bytes: Option<u64>,
}

#[derive(Debug)]
struct ReuseAccumulator {
    accesses: u64,
    reuses: u64,
    tensor_bytes: u64,
    min_distance: Option<u64>,
    max_distance: Option<u64>,
}

pub fn analyze_reuse(
    events: &[TraceEvent],
    candidate_names: &[&str],
) -> io::Result<Vec<ReuseStat>> {
    let candidates = candidate_names.iter().copied().collect::<HashSet<_>>();

    /*
    Resident tensors such as norms and
    embeddings do not participate in the
    disk-weight RAM cache.

    Filter them before calculating reuse.
    */
    let filtered = events
        .iter()
        .filter(|event| candidates.contains(event.name.as_str()))
        .collect::<Vec<_>>();

    let mut last_index = HashMap::<&str, usize>::new();

    let mut stats = HashMap::<&str, ReuseAccumulator>::new();

    for (index, event) in filtered.iter().enumerate() {
        let name = event.name.as_str();

        let accumulator = stats.entry(name).or_insert(ReuseAccumulator {
            accesses: 0,
            reuses: 0,
            tensor_bytes: event.bytes,
            min_distance: None,
            max_distance: None,
        });

        if accumulator.tensor_bytes != event.bytes {
            return Err(invalid_data(format!(
                "tensor byte size changed in reuse trace: {name}"
            )));
        }

        accumulator.accesses += 1;

        if let Some(previous) = last_index.get(name) {
            let distance = reuse_distance_bytes(&filtered, *previous, index)?;

            accumulator.reuses += 1;

            accumulator.min_distance = Some(
                accumulator
                    .min_distance
                    .map_or(distance, |current| current.min(distance)),
            );

            accumulator.max_distance = Some(
                accumulator
                    .max_distance
                    .map_or(distance, |current| current.max(distance)),
            );
        }

        last_index.insert(name, index);
    }

    let mut output = Vec::with_capacity(stats.len());

    for (name, accumulator) in stats {
        let required_lru_bytes =
            match accumulator.max_distance {
                Some(distance) => Some(distance.checked_add(accumulator.tensor_bytes).ok_or_else(
                    || invalid_data(format!("lru byte requirement overflow: {name}")),
                )?),

                None => None,
            };

        output.push(ReuseStat {
            name: name.to_string(),

            accesses: accumulator.accesses,

            reuses: accumulator.reuses,

            tensor_bytes: accumulator.tensor_bytes,

            min_reuse_distance_bytes: accumulator.min_distance,

            max_reuse_distance_bytes: accumulator.max_distance,

            required_lru_bytes,
        });
    }

    output.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(output)
}

fn reuse_distance_bytes(
    events: &[&TraceEvent],
    previous: usize,
    current: usize,
) -> io::Result<u64> {
    let mut seen = HashSet::<&str>::new();

    let mut bytes = 0_u64;

    for event in &events[previous + 1..current] {
        let name = event.name.as_str();

        if seen.insert(name) {
            bytes = bytes
                .checked_add(event.bytes)
                .ok_or_else(|| invalid_data("reuse distance byte count overflow"))?;
        }
    }

    Ok(bytes)
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(name: &str, bytes: u64) -> TraceEvent {
        TraceEvent {
            name: name.to_string(),
            bytes,
        }
    }

    fn find<'a>(stats: &'a [ReuseStat], name: &str) -> &'a ReuseStat {
        stats
            .iter()
            .find(|stat| stat.name == name)
            .expect("missing reuse stat")
    }

    #[test]
    fn cyclic_access_reports_working_set_distance() {
        let events = [
            event("a.weight", 8),
            event("b.weight", 8),
            event("c.weight", 8),
            event("a.weight", 8),
            event("b.weight", 8),
            event("c.weight", 8),
        ];

        let stats = analyze_reuse(&events, &["a.weight", "b.weight", "c.weight"])
            .expect("reuse analysis failed");

        for name in ["a.weight", "b.weight", "c.weight"] {
            let stat = find(&stats, name);

            assert_eq!(stat.accesses, 2);

            assert_eq!(stat.reuses, 1);

            assert_eq!(stat.min_reuse_distance_bytes, Some(16));

            assert_eq!(stat.max_reuse_distance_bytes, Some(16));

            assert_eq!(stat.required_lru_bytes, Some(24));
        }
    }

    #[test]
    fn analysis_ignores_non_candidate_tensors() {
        let events = [
            event("a.weight", 8),
            event("resident.norm", 128),
            event("b.weight", 8),
            event("a.weight", 8),
        ];

        let stats =
            analyze_reuse(&events, &["a.weight", "b.weight"]).expect("reuse analysis failed");

        let a = find(&stats, "a.weight");

        assert_eq!(a.max_reuse_distance_bytes, Some(8));

        assert_eq!(a.required_lru_bytes, Some(16));

        assert!(stats.iter().all(|stat| { stat.name != "resident.norm" },));
    }

    #[test]
    fn adjacent_reuse_requires_only_tensor_size() {
        let events = [event("a.weight", 16), event("a.weight", 16)];

        let stats = analyze_reuse(&events, &["a.weight"]).expect("reuse analysis failed");

        let a = find(&stats, "a.weight");

        assert_eq!(a.min_reuse_distance_bytes, Some(0));

        assert_eq!(a.max_reuse_distance_bytes, Some(0));

        assert_eq!(a.required_lru_bytes, Some(16));
    }
}
