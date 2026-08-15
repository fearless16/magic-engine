use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorAccess {
    pub name: String,
    pub calls: u64,
    pub bytes_per_call: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
struct TraceEntry {
    calls: u64,
    bytes_per_call: u64,
}

#[cfg(not(test))]
mod state {
    use super::{HashMap, TraceEntry};

    use std::sync::{Mutex, OnceLock};

    static TRACE: OnceLock<Mutex<HashMap<String, TraceEntry>>> = OnceLock::new();

    fn trace_map() -> &'static Mutex<HashMap<String, TraceEntry>> {
        TRACE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn clear() {
        trace_map().lock().expect("trace lock poisoned").clear();
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, TraceEntry>) -> R) -> R {
        let mut entries = trace_map().lock().expect("trace lock poisoned");

        operation(&mut entries)
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, TraceEntry>) -> R) -> R {
        let entries = trace_map().lock().expect("trace lock poisoned");

        operation(&entries)
    }
}

#[cfg(test)]
mod state {
    use super::{HashMap, TraceEntry};

    use std::cell::RefCell;

    thread_local! {
        static TRACE:
            RefCell<
                HashMap<String, TraceEntry>,
            > =
            RefCell::new(
                HashMap::new(),
            );
    }

    pub fn clear() {
        TRACE.with(|trace| {
            trace.borrow_mut().clear();
        });
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, TraceEntry>) -> R) -> R {
        TRACE.with(|trace| operation(&mut trace.borrow_mut()))
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, TraceEntry>) -> R) -> R {
        TRACE.with(|trace| operation(&trace.borrow()))
    }
}

pub fn init() {
    state::clear();
}

pub fn record(name: &str, bytes: usize) {
    let bytes = u64::try_from(bytes).expect("tensor byte count does not fit u64");

    println!("[trace] tensor={name} bytes={bytes}");

    state::write(|entries| {
        let entry = entries.entry(name.to_string()).or_insert(TraceEntry {
            calls: 0,
            bytes_per_call: bytes,
        });

        assert_eq!(
            entry.bytes_per_call, bytes,
            "tensor byte size changed between accesses: {name}"
        );

        entry.calls += 1;
    });
}

pub fn snapshot() -> Vec<TensorAccess> {
    state::read(|entries| {
        let mut accesses = entries
            .iter()
            .map(|(name, entry)| TensorAccess {
                name: name.clone(),

                calls: entry.calls,

                bytes_per_call: entry.bytes_per_call,

                total_bytes: entry
                    .calls
                    .checked_mul(entry.bytes_per_call)
                    .expect("trace byte count overflow"),
            })
            .collect::<Vec<_>>();

        accesses.sort_by(|a, b| a.name.cmp(&b.name));

        accesses
    })
}

pub fn access_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.calls).sum())
}

pub fn total_bytes() -> u64 {
    state::read(|entries| {
        entries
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
    state::read(|entries| {
        println!();
        println!("trace summary");
        println!("=============");

        let mut names = entries.keys().collect::<Vec<_>>();

        names.sort();

        for name in names {
            let entry = &entries[name];

            let total_bytes = entry
                .calls
                .checked_mul(entry.bytes_per_call)
                .expect("trace byte count overflow");

            println!(
                "{name}: calls={} bytes_per_call={} total_bytes={total_bytes}",
                entry.calls, entry.bytes_per_call
            );
        }

        let total_accesses = entries.values().map(|entry| entry.calls).sum::<u64>();

        let total_bytes = entries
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
}
