use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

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

                return Ok(operation(&entry.tensor));
            }
        }

        /*
        Cache miss.

        Load outside the cache lock so
        disk I/O does not block unrelated
        cached reads.
        */
        let loaded = loader()?;

        let loaded_bytes = loaded.bytes();

        let mut state = self.lock()?;

        state.clock += 1;
        let now = state.clock;

        /*
        Another thread may have inserted
        this tensor while we were loading.
        */
        if let Some(entry) = state.entries.get_mut(name) {
            entry.last_used = now;

            return Ok(operation(&entry.tensor));
        }

        /*
        Tensor larger than the entire
        budget cannot be cached.

        It can still be used for this
        operation.
        */
        if loaded_bytes > state.capacity_bytes {
            drop(state);

            return Ok(operation(&loaded));
        }

        while !fits(state.used_bytes, loaded_bytes, state.capacity_bytes) {
            evict_lru(&mut state)?;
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

fn evict_lru(state: &mut CacheState) -> io::Result<()> {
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

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(value: f32) -> Tensor {
        Tensor::new(&[2], vec![value, value])
    }

    #[test]
    fn ram_cache_reuses_cached_tensor() {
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
    }

    #[test]
    fn ram_cache_evicts_least_recently_used_tensor() {
        let cache = RamCache::new(16);

        cache
            .with_tensor("a", || Ok(tensor(1.0)), |_| ())
            .expect("failed to cache a");

        cache
            .with_tensor("b", || Ok(tensor(2.0)), |_| ())
            .expect("failed to cache b");

        /*
        Touch a again.

        b is now the least recently used
        entry.
        */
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
    }

    #[test]
    fn oversized_tensor_is_not_cached() {
        let cache = RamCache::new(4);

        cache
            .with_tensor("large", || Ok(tensor(1.0)), |_| ())
            .expect("oversized tensor access failed");

        assert!(cache.is_empty());

        assert_eq!(cache.used_bytes(), 0);

        assert_eq!(cache.capacity_bytes(), 4);
    }
}
