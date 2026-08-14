use std::collections::HashMap;

#[derive(Debug, Clone)]
struct IoEntry {
    reads: u64,
    total_bytes: u64,
}

#[cfg(not(test))]
mod state {
    use super::{HashMap, IoEntry};

    use std::sync::{Mutex, OnceLock};

    static IO_TRACE: OnceLock<Mutex<HashMap<String, IoEntry>>> = OnceLock::new();

    fn trace_map() -> &'static Mutex<HashMap<String, IoEntry>> {
        IO_TRACE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn clear() {
        trace_map()
            .lock()
            .expect("disk io trace lock poisoned")
            .clear();
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, IoEntry>) -> R) -> R {
        let mut map = trace_map().lock().expect("disk io trace lock poisoned");

        operation(&mut map)
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, IoEntry>) -> R) -> R {
        let map = trace_map().lock().expect("disk io trace lock poisoned");

        operation(&map)
    }
}

#[cfg(test)]
mod state {
    use super::{HashMap, IoEntry};

    use std::cell::RefCell;

    thread_local! {
        static IO_TRACE:
            RefCell<
                HashMap<String, IoEntry>,
            > =
            RefCell::new(
                HashMap::new(),
            );
    }

    pub fn clear() {
        IO_TRACE.with(|trace| {
            trace.borrow_mut().clear();
        });
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, IoEntry>) -> R) -> R {
        IO_TRACE.with(|trace| operation(&mut trace.borrow_mut()))
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, IoEntry>) -> R) -> R {
        IO_TRACE.with(|trace| operation(&trace.borrow()))
    }
}

pub fn init() {
    state::clear();
}

pub fn record_read(name: &str, bytes: u64) {
    state::write(|entries| {
        let entry = entries.entry(name.to_string()).or_insert(IoEntry {
            reads: 0,
            total_bytes: 0,
        });

        entry.reads += 1;
        entry.total_bytes += bytes;
    });
}

pub fn read_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.reads).sum())
}

pub fn total_bytes() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.total_bytes).sum())
}

pub fn print_summary() {
    state::read(|entries| {
        println!();
        println!("disk io summary");
        println!("===============");

        let mut names = entries.keys().collect::<Vec<_>>();

        names.sort();

        for name in names {
            let entry = &entries[name];

            println!(
                "{name}: reads={} total_bytes={}",
                entry.reads, entry.total_bytes
            );
        }

        let reads = entries.values().map(|entry| entry.reads).sum::<u64>();

        let bytes = entries.values().map(|entry| entry.total_bytes).sum::<u64>();

        println!();
        println!("total disk reads: {reads}");

        println!("total disk bytes read: {bytes}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_trace_counts_reads_and_bytes() {
        init();

        record_read("layer.weight", 16);

        record_read("layer.weight", 16);

        record_read("other.weight", 8);

        assert_eq!(read_count(), 3);

        assert_eq!(total_bytes(), 40);
    }
}
