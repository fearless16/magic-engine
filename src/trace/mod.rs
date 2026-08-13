//! Tensor access tracing.

use std::sync::atomic::{AtomicU64, Ordering};

static ACCESS_COUNT: AtomicU64 = AtomicU64::new(0);

pub fn init() {
    ACCESS_COUNT.store(0, Ordering::Relaxed);
}

pub fn record(name: &str, bytes: usize) {
    let id = ACCESS_COUNT.fetch_add(1, Ordering::Relaxed);

    println!("[trace:{id}] tensor={name} bytes={bytes}");
}

pub fn access_count() -> u64 {
    ACCESS_COUNT.load(Ordering::Relaxed)
}
