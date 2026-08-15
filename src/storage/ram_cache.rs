use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

use crate::storage::cache_trace;
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub struct RamCache {
    state: Arc<Mutex<CacheState>>,
}

#[derive(Debug)]
struct CacheState {
    capacity_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<String, CacheEntry>,
}

#[derive(Debug)]
struct CacheEntry {
    tensor: Tensor,
    bytes: usize,
    last_used: u64,
}

impl RamCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(CacheState {
                capacity_bytes,
                used_bytes: 0,
                clock: 0,
                entries: HashMap::new(),
            })),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.state
            .lock()
            .expect("ram cache lock poisoned")
            .capacity_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.state
            .lock()
            .expect("ram cache lock poisoned")
            .used_bytes
    }

    pub fn len(&self) -> usize {
        self.state
            .lock()
            .expect("ram cache lock poisoned")
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, name: &str) -> bool {
        self.state
            .lock()
            .expect("ram cache lock poisoned")
            .entries
            .contains_key(name)
    }

    pub fn with_tensor<R>(
        &self,
        name: &str,
        loader: impl FnOnce() -> io::Result<Tensor>,
        operation: impl FnOnce(&Tensor) -> R,
    ) -> io::Result<R> {
        {
            let mut state = self.lock()?;

            state.clock += 1;

            let now = state.clock;

            if let Some(entry) = state.entries.get_mut(name) {
                entry.last_used = now;

                cache_trace::record_hit(name);

                return Ok(operation(&entry.tensor));
            }
        }

        cache_trace::record_miss(name);

        /*
        Disk I/O happens without holding
        the shared cache lock.
        */
        let loaded = loader()?;

        let loaded_bytes = loaded.bytes();

        let mut state = self.lock()?;

        state.clock += 1;

        let now = state.clock;

        /*
        A concurrent caller may have
        inserted the same tensor while
        this caller was loading it.

        The original lookup was still a
        miss, so we do not record another
        hit here.
        */
        if let Some(entry) = state.entries.get_mut(name) {
            entry.last_used = now;

            return Ok(operation(&entry.tensor));
        }

        if loaded_bytes > state.capacity_bytes {
            cache_trace::record_bypass(name);

            drop(state);

            return Ok(operation(&loaded));
        }

        while !fits(state.used_bytes, loaded_bytes, state.capacity_bytes) {
            let victim = evict_lru(&mut state)?;

            cache_trace::record_eviction(&victim);
        }

        state.used_bytes += loaded_bytes;

        state.entries.insert(
            name.to_string(),
            CacheEntry {
                tensor: loaded,
                bytes: loaded_bytes,
                last_used: now,
            },
        );

        cache_trace::record_insert(name);

        let entry = state
            .entries
            .get(name)
            .expect("inserted cache entry missing");

        Ok(operation(&entry.tensor))
    }

    fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, CacheState>> {
        self.state
            .lock()
            .map_err(|_| io::Error::other("ram cache lock poisoned"))
    }
}

fn fits(used_bytes: usize, incoming_bytes: usize, capacity_bytes: usize) -> bool {
    used_bytes
        .checked_add(incoming_bytes)
        .is_some_and(|total| total <= capacity_bytes)
}

fn evict_lru(state: &mut CacheState) -> io::Result<String> {
    let victim = state
        .entries
        .iter()
        .min_by_key(|(_, entry)| entry.last_used)
        .map(|(name, _)| name.clone())
        .ok_or_else(|| io::Error::other("ram cache has no entry to evict"))?;

    let removed = state
        .entries
        .remove(&victim)
        .expect("ram cache victim missing");

    state.used_bytes -= removed.bytes;

    Ok(victim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(value: f32) -> Tensor {
        Tensor::new(&[2], vec![value, value])
    }

    #[test]
    fn ram_cache_reuses_cached_tensor() {
        cache_trace::init();

        let cache = RamCache::new(16);

        let mut loads = 0;

        let first = cache
            .with_tensor(
                "a",
                || {
                    loads += 1;

                    Ok(tensor(1.0))
                },
                |tensor| tensor.data.clone(),
            )
            .expect("first cache access failed");

        let second = cache
            .with_tensor(
                "a",
                || {
                    loads += 1;

                    Ok(tensor(9.0))
                },
                |tensor| tensor.data.clone(),
            )
            .expect("second cache access failed");

        assert_eq!(loads, 1);

        assert_eq!(first, vec![1.0, 1.0,]);

        assert_eq!(second, first);

        assert_eq!(cache.len(), 1);

        assert_eq!(cache.used_bytes(), 8);

        assert_eq!(cache_trace::miss_count(), 1);

        assert_eq!(cache_trace::hit_count(), 1);

        assert_eq!(cache_trace::insert_count(), 1);

        assert_eq!(cache_trace::eviction_count(), 0);
    }

    #[test]
    fn ram_cache_evicts_least_recently_used_tensor() {
        cache_trace::init();

        let cache = RamCache::new(16);

        cache
            .with_tensor("a", || Ok(tensor(1.0)), |_| ())
            .expect("failed to cache a");

        cache
            .with_tensor("b", || Ok(tensor(2.0)), |_| ())
            .expect("failed to cache b");

        cache
            .with_tensor(
                "a",
                || {
                    panic!("a should already be cached");
                },
                |_| (),
            )
            .expect("failed to reuse a");

        cache
            .with_tensor("c", || Ok(tensor(3.0)), |_| ())
            .expect("failed to cache c");

        assert!(cache.contains("a"));

        assert!(!cache.contains("b"));

        assert!(cache.contains("c"));

        assert_eq!(cache.len(), 2);

        assert_eq!(cache.used_bytes(), 16);

        assert_eq!(cache_trace::hit_count(), 1);

        assert_eq!(cache_trace::miss_count(), 3);

        assert_eq!(cache_trace::insert_count(), 3);

        assert_eq!(cache_trace::eviction_count(), 1);
    }

    #[test]
    fn oversized_tensor_is_not_cached() {
        cache_trace::init();

        let cache = RamCache::new(4);

        cache
            .with_tensor("large", || Ok(tensor(1.0)), |_| ())
            .expect("oversized tensor access failed");

        assert!(cache.is_empty());

        assert_eq!(cache.used_bytes(), 0);

        assert_eq!(cache.capacity_bytes(), 4);

        assert_eq!(cache_trace::miss_count(), 1);

        assert_eq!(cache_trace::insert_count(), 0);

        assert_eq!(cache_trace::bypass_count(), 1);
    }

    #[test]
    fn cyclic_access_can_thrash_lru_cache() {
        cache_trace::init();

        let cache = RamCache::new(16);

        for _ in 0..2 {
            for name in ["a", "b", "c"] {
                cache
                    .with_tensor(name, || Ok(tensor(1.0)), |_| ())
                    .expect("cyclic cache access failed");
            }
        }

        /*
        Each tensor is 8 bytes.

        Budget holds two tensors but the
        working set contains three.

        Sequential cyclic traversal means
        every access misses.
        */
        assert_eq!(cache_trace::hit_count(), 0);

        assert_eq!(cache_trace::miss_count(), 6);

        assert_eq!(cache_trace::insert_count(), 6);

        assert_eq!(cache_trace::eviction_count(), 4);
    }
}
