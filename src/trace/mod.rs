use std::collections::HashMap;

#[derive(Debug, Clone)]
struct TraceEntry {
    calls: u64,
    bytes_per_call: usize,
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

    pub fn write<R>(f: impl FnOnce(&mut HashMap<String, TraceEntry>) -> R) -> R {
        let mut map = trace_map().lock().expect("trace lock poisoned");

        f(&mut map)
    }

    pub fn read<R>(f: impl FnOnce(&HashMap<String, TraceEntry>) -> R) -> R {
        let map = trace_map().lock().expect("trace lock poisoned");

        f(&map)
    }
}

#[cfg(test)]
mod state {
    use super::{HashMap, TraceEntry};
    use std::cell::RefCell;

    thread_local! {
        static TRACE: RefCell<HashMap<String, TraceEntry>> =
            RefCell::new(HashMap::new());
    }

    pub fn clear() {
        TRACE.with(|trace| {
            trace.borrow_mut().clear();
        });
    }

    pub fn write<R>(f: impl FnOnce(&mut HashMap<String, TraceEntry>) -> R) -> R {
        TRACE.with(|trace| {
            let mut map = trace.borrow_mut();
            f(&mut map)
        })
    }

    pub fn read<R>(f: impl FnOnce(&HashMap<String, TraceEntry>) -> R) -> R {
        TRACE.with(|trace| {
            let map = trace.borrow();
            f(&map)
        })
    }
}

pub fn init() {
    state::clear();
}

pub fn record(name: &str, bytes: usize) {
    state::write(|map| {
        let entry = map.entry(name.to_string()).or_insert(TraceEntry {
            calls: 0,
            bytes_per_call: bytes,
        });

        entry.calls += 1;
        entry.bytes_per_call = bytes;
    });

    println!("[trace] tensor={name} bytes={bytes}");
}

pub fn access_count() -> u64 {
    state::read(|map| map.values().map(|entry| entry.calls).sum())
}

pub fn total_bytes() -> usize {
    state::read(|map| {
        map.values()
            .map(|entry| entry.calls as usize * entry.bytes_per_call)
            .sum()
    })
}

pub fn print_summary() {
    state::read(|map| {
        let mut entries: Vec<_> = map.iter().collect();

        entries.sort_by(|a, b| a.0.cmp(b.0));

        let total_accesses: u64 = map.values().map(|entry| entry.calls).sum();

        let total_bytes_touched: usize = map
            .values()
            .map(|entry| entry.calls as usize * entry.bytes_per_call)
            .sum();

        println!();
        println!("trace summary");
        println!("=============");

        for (name, entry) in entries {
            let entry_total_bytes = entry.calls as usize * entry.bytes_per_call;

            println!(
                "{name}: calls={} bytes_per_call={} total_bytes={}",
                entry.calls, entry.bytes_per_call, entry_total_bytes
            );
        }

        println!();
        println!("total accesses: {total_accesses}");
        println!("total bytes touched: {total_bytes_touched}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_counts_accesses_and_bytes() {
        init();

        record("layer0.weight", 16);
        record("layer0.weight", 16);
        record("layer1.weight", 32);

        assert_eq!(access_count(), 3);
        assert_eq!(total_bytes(), 64);
    }
}
