pub mod byte_trace;
pub mod file_byte_trace;
pub mod predictability;
pub mod requirements;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorAccess {
    pub name: String,
    pub calls: u64,
    pub bytes_per_call: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    pub name: String,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
struct TraceEntry {
    calls: u64,
    bytes_per_call: u64,
}

#[derive(Debug, Default)]
struct TraceState {
    entries: HashMap<String, TraceEntry>,
    events: Vec<TraceEvent>,
}

#[cfg(not(test))]
mod state {
    use super::TraceState;

    use std::sync::{Mutex, OnceLock};

    static TRACE: OnceLock<Mutex<TraceState>> = OnceLock::new();

    fn trace_state() -> &'static Mutex<TraceState> {
        TRACE.get_or_init(|| Mutex::new(TraceState::default()))
    }

    pub fn clear() {
        let mut state = trace_state().lock().expect("trace lock poisoned");

        state.entries.clear();
        state.events.clear();
    }

    pub fn write<R>(operation: impl FnOnce(&mut TraceState) -> R) -> R {
        let mut state = trace_state().lock().expect("trace lock poisoned");

        operation(&mut state)
    }

    pub fn read<R>(operation: impl FnOnce(&TraceState) -> R) -> R {
        let state = trace_state().lock().expect("trace lock poisoned");

        operation(&state)
    }
}

#[cfg(test)]
mod state {
    use super::TraceState;

    use std::cell::RefCell;

    thread_local! {
        static TRACE:
            RefCell<TraceState> =
            RefCell::new(
                TraceState::default(),
            );
    }

    pub fn clear() {
        TRACE.with(|trace| {
            let mut state = trace.borrow_mut();

            state.entries.clear();
            state.events.clear();
        });
    }

    pub fn write<R>(operation: impl FnOnce(&mut TraceState) -> R) -> R {
        TRACE.with(|trace| operation(&mut trace.borrow_mut()))
    }

    pub fn read<R>(operation: impl FnOnce(&TraceState) -> R) -> R {
        TRACE.with(|trace| operation(&trace.borrow()))
    }
}

pub fn init() {
    state::clear();
}

pub fn record(name: &str, bytes: usize) {
    let bytes = u64::try_from(bytes).expect("tensor byte count does not fit u64");

    println!("[trace] tensor={name} bytes={bytes}");

    state::write(|state| {
        {
            let entry = state.entries.entry(name.to_string()).or_insert(TraceEntry {
                calls: 0,
                bytes_per_call: bytes,
            });

            assert_eq!(
                entry.bytes_per_call, bytes,
                "tensor byte size changed between accesses: {name}"
            );

            entry.calls += 1;
        }

        state.events.push(TraceEvent {
            name: name.to_string(),
            bytes,
        });
    });
}

pub fn snapshot() -> Vec<TensorAccess> {
    state::read(|state| {
        let mut accesses = state
            .entries
            .iter()
            .map(|(name, entry)| {
                let total_bytes = entry
                    .calls
                    .checked_mul(entry.bytes_per_call)
                    .expect("trace byte count overflow");

                TensorAccess {
                    name: name.clone(),

                    calls: entry.calls,

                    bytes_per_call: entry.bytes_per_call,

                    total_bytes,
                }
            })
            .collect::<Vec<_>>();

        accesses.sort_by(|a, b| a.name.cmp(&b.name));

        accesses
    })
}

pub fn events() -> Vec<TraceEvent> {
    state::read(|state| state.events.clone())
}

pub fn access_count() -> u64 {
    state::read(|state| state.entries.values().map(|entry| entry.calls).sum())
}

pub fn total_bytes() -> u64 {
    state::read(|state| {
        state
            .entries
            .values()
            .map(|entry| {
                entry
                    .calls
                    .checked_mul(entry.bytes_per_call)
                    .expect("trace byte count overflow")
            })
            .sum()
    })
}

pub fn print_summary() {
    state::read(|state| {
        println!();
        println!("trace summary");
        println!("=============");

        let mut names = state.entries.keys().collect::<Vec<_>>();

        names.sort();

        for name in names {
            let entry = &state.entries[name];

            let total_bytes = entry
                .calls
                .checked_mul(entry.bytes_per_call)
                .expect("trace byte count overflow");

            println!(
                "{name}: calls={} bytes_per_call={} total_bytes={total_bytes}",
                entry.calls, entry.bytes_per_call
            );
        }

        let total_accesses = state.entries.values().map(|entry| entry.calls).sum::<u64>();

        let total_bytes = state
            .entries
            .values()
            .map(|entry| {
                entry
                    .calls
                    .checked_mul(entry.bytes_per_call)
                    .expect("trace byte count overflow")
            })
            .sum::<u64>();

        println!();

        println!("total accesses: {total_accesses}");

        println!("total bytes touched: {total_bytes}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_counts_accesses_and_bytes() {
        init();

        record("a.weight", 16);

        record("a.weight", 16);

        record("b.weight", 8);

        assert_eq!(access_count(), 3);

        assert_eq!(total_bytes(), 40);
    }

    #[test]
    fn trace_snapshot_returns_tensor_statistics() {
        init();

        record("b.weight", 8);

        record("a.weight", 16);

        record("a.weight", 16);

        let accesses = snapshot();

        assert_eq!(
            accesses,
            vec![
                TensorAccess {
                    name: "a.weight".to_string(),
                    calls: 2,
                    bytes_per_call: 16,
                    total_bytes: 32,
                },
                TensorAccess {
                    name: "b.weight".to_string(),
                    calls: 1,
                    bytes_per_call: 8,
                    total_bytes: 8,
                },
            ]
        );
    }

    #[test]
    fn trace_events_preserve_access_order() {
        init();

        record("q.weight", 16);

        record("k.weight", 16);

        record("v.weight", 16);

        record("q.weight", 16);

        assert_eq!(
            events(),
            vec![
                TraceEvent {
                    name: "q.weight".to_string(),
                    bytes: 16,
                },
                TraceEvent {
                    name: "k.weight".to_string(),
                    bytes: 16,
                },
                TraceEvent {
                    name: "v.weight".to_string(),
                    bytes: 16,
                },
                TraceEvent {
                    name: "q.weight".to_string(),
                    bytes: 16,
                },
            ]
        );
    }

    #[test]
    fn trace_init_clears_access_order() {
        init();

        record("a.weight", 8);

        assert_eq!(events().len(), 1);

        init();

        assert!(events().is_empty());

        assert_eq!(access_count(), 0);
    }
}
