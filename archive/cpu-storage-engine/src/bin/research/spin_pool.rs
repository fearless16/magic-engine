//! A persistent, spinning worker pool: one dispatch costs a cache-line
//! round trip instead of a sleep/wake.  The calling thread is worker 0.
//!
//! Workers spin on a generation counter; after a long idle stretch they
//! fall back to yielding and then to short sleeps, so an idle process does
//! not pin every core forever.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

type Job = *const (dyn Fn(usize) + Sync);

struct Inner {
    n: usize,
    epoch: AtomicU64,
    done: AtomicUsize,
    job: UnsafeCell<Job>,
}
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct Pool {
    inner: &'static Inner,
    busy: std::sync::Mutex<()>,
}

impl Pool {
    fn new(n: usize) -> Pool {
        let noop: &'static (dyn Fn(usize) + Sync) = &|_| {};
        let inner: &'static Inner = Box::leak(Box::new(Inner {
            n,
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: UnsafeCell::new(noop as Job),
        }));
        for tid in 1..n {
            std::thread::Builder::new()
                .name(format!("spin-{tid}"))
                .spawn(move || worker(inner, tid))
                .expect("spawn worker");
        }
        Pool { inner, busy: std::sync::Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.inner.n
    }

    /// Run `f(tid)` on every worker (tid 0 = caller) and wait for all.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let n = self.inner.n;
        if n == 1 {
            f(0);
            return;
        }
        let _g = self.busy.lock().unwrap();
        let inner = self.inner;
        inner.done.store(0, Relaxed);
        // The borrow outlives every use: we wait for all workers below.
        unsafe { *inner.job.get() = std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
        inner.epoch.fetch_add(1, Release);
        f(0);
        while inner.done.load(Acquire) < n - 1 {
            spin_loop();
        }
    }

    /// Dynamic chunked loop over 0..n: `f(range)` for chunks of `chunk`.
    pub fn par_for(&self, n: usize, chunk: usize, f: impl Fn(Range<usize>) + Sync) {
        let chunk = chunk.max(1);
        if n <= chunk || self.inner.n == 1 {
            if n > 0 {
                f(0..n);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        self.run(&|_tid| {
            loop {
                let s = next.fetch_add(chunk, Relaxed);
                if s >= n {
                    break;
                }
                f(s..(s + chunk).min(n));
            }
        });
    }
}

fn worker(inner: &'static Inner, _tid: usize) {
    let mut seen = 0u64;
    loop {
        let mut idle = 0u32;
        let mut since: Option<Instant> = None;
        let g = loop {
            let g = inner.epoch.load(Acquire);
            if g != seen {
                break g;
            }
            idle += 1;
            if idle < 200_000 {
                spin_loop();
            } else {
                let t = *since.get_or_insert_with(Instant::now);
                if t.elapsed() < Duration::from_millis(200) {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(500));
                }
            }
        };
        seen = g;
        let job = unsafe { &*(*inner.job.get()) };
        job(_tid);
        inner.done.fetch_add(1, Release);
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Global pool; size from E8_THREADS (default 8).
pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let n = std::env::var("E8_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8usize).max(1);
        Pool::new(n)
    })
}
