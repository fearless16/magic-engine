use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
struct CacheEntry {
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    bypasses: u64,
}

#[cfg(not(test))]
mod state {
    use super::{CacheEntry, HashMap};

    use std::sync::{Mutex, OnceLock};

    static CACHE_TRACE: OnceLock<Mutex<HashMap<String, CacheEntry>>> = OnceLock::new();

    fn trace_map() -> &'static Mutex<HashMap<String, CacheEntry>> {
        CACHE_TRACE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn clear() {
        trace_map()
            .lock()
            .expect("cache trace lock poisoned")
            .clear();
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, CacheEntry>) -> R) -> R {
        let mut entries = trace_map().lock().expect("cache trace lock poisoned");

        operation(&mut entries)
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, CacheEntry>) -> R) -> R {
        let entries = trace_map().lock().expect("cache trace lock poisoned");

        operation(&entries)
    }
}

#[cfg(test)]
mod state {
    use super::{CacheEntry, HashMap};

    use std::cell::RefCell;

    thread_local! {
        static CACHE_TRACE:
            RefCell<
                HashMap<String, CacheEntry>,
            > =
            RefCell::new(
                HashMap::new(),
            );
    }

    pub fn clear() {
        CACHE_TRACE.with(|trace| {
            trace.borrow_mut().clear();
        });
    }

    pub fn write<R>(operation: impl FnOnce(&mut HashMap<String, CacheEntry>) -> R) -> R {
        CACHE_TRACE.with(|trace| operation(&mut trace.borrow_mut()))
    }

    pub fn read<R>(operation: impl FnOnce(&HashMap<String, CacheEntry>) -> R) -> R {
        CACHE_TRACE.with(|trace| operation(&trace.borrow()))
    }
}

pub fn init() {
    state::clear();
}

pub fn record_hit(name: &str) {
    state::write(|entries| {
        entries.entry(name.to_string()).or_default().hits += 1;
    });
}

pub fn record_miss(name: &str) {
    state::write(|entries| {
        entries.entry(name.to_string()).or_default().misses += 1;
    });
}

pub fn record_insert(name: &str) {
    state::write(|entries| {
        entries.entry(name.to_string()).or_default().inserts += 1;
    });
}

pub fn record_eviction(name: &str) {
    state::write(|entries| {
        entries.entry(name.to_string()).or_default().evictions += 1;
    });
}

pub fn record_bypass(name: &str) {
    state::write(|entries| {
        entries.entry(name.to_string()).or_default().bypasses += 1;
    });
}

pub fn hit_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.hits).sum())
}

pub fn miss_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.misses).sum())
}

pub fn insert_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.inserts).sum())
}

pub fn eviction_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.evictions).sum())
}

pub fn bypass_count() -> u64 {
    state::read(|entries| entries.values().map(|entry| entry.bypasses).sum())
}

pub fn print_summary() {
    state::read(|entries| {
        println!();
        println!("ram cache summary");
        println!("=================");

        let mut names = entries.keys().collect::<Vec<_>>();

        names.sort();

        for name in names {
            let entry = &entries[name];

            println!(
                "{name}: hits={} misses={} inserts={} evictions={} bypasses={}",
                entry.hits, entry.misses, entry.inserts, entry.evictions, entry.bypasses
            );
        }

        let hits = entries.values().map(|entry| entry.hits).sum::<u64>();

        let misses = entries.values().map(|entry| entry.misses).sum::<u64>();

        let inserts = entries.values().map(|entry| entry.inserts).sum::<u64>();

        let evictions = entries.values().map(|entry| entry.evictions).sum::<u64>();

        let bypasses = entries.values().map(|entry| entry.bypasses).sum::<u64>();

        println!();
        println!("total cache hits: {hits}");

        println!("total cache misses: {misses}");

        println!("total cache inserts: {inserts}");

        println!("total cache evictions: {evictions}");

        println!("total cache bypasses: {bypasses}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_trace_counts_events() {
        init();

        record_miss("a.weight");

        record_insert("a.weight");

        record_hit("a.weight");

        record_eviction("a.weight");

        record_miss("b.weight");

        record_bypass("b.weight");

        assert_eq!(hit_count(), 1);

        assert_eq!(miss_count(), 2);

        assert_eq!(insert_count(), 1);

        assert_eq!(eviction_count(), 1);

        assert_eq!(bypass_count(), 1);
    }
}
