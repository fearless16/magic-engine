use std::io;
use std::num::NonZeroUsize;

pub const SYSTEM_RESERVED_THREADS: usize = 2;
pub const CPU_THREADS_ENV: &str = "MAGIC_CPU_THREADS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuExecutionPlan {
    logical_threads: usize,
    reserved_threads: usize,
    worker_threads: usize,
}

impl CpuExecutionPlan {
    pub fn detect() -> io::Result<Self> {
        let logical_threads = std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1);

        match std::env::var(CPU_THREADS_ENV) {
            Ok(value) => {
                let worker_threads = parse_worker_override(&value, logical_threads)?;
                Ok(Self::from_worker_count(logical_threads, worker_threads))
            }

            Err(std::env::VarError::NotPresent) => Ok(Self::automatic(logical_threads)),

            Err(error) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("failed to read {CPU_THREADS_ENV}: {error}"),
            )),
        }
    }

    pub fn automatic(logical_threads: usize) -> Self {
        let logical_threads = logical_threads.max(1);

        let worker_threads = logical_threads
            .saturating_sub(SYSTEM_RESERVED_THREADS)
            .max(1);

        Self::from_worker_count(logical_threads, worker_threads)
    }

    pub fn logical_threads(self) -> usize {
        self.logical_threads
    }

    pub fn reserved_threads(self) -> usize {
        self.reserved_threads
    }

    pub fn worker_threads(self) -> usize {
        self.worker_threads
    }

    pub fn is_parallel(self) -> bool {
        self.worker_threads > 1
    }

    fn from_worker_count(logical_threads: usize, worker_threads: usize) -> Self {
        let logical_threads = logical_threads.max(1);
        let worker_threads = worker_threads.clamp(1, logical_threads);
        let reserved_threads = logical_threads.saturating_sub(worker_threads);

        Self {
            logical_threads,
            reserved_threads,
            worker_threads,
        }
    }
}

fn parse_worker_override(value: &str, logical_threads: usize) -> io::Result<usize> {
    let requested = value.parse::<usize>().map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{CPU_THREADS_ENV} must be a positive integer, got {value:?}: {error}"),
        )
    })?;

    if requested == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{CPU_THREADS_ENV} must be at least 1"),
        ));
    }

    if requested > logical_threads {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{CPU_THREADS_ENV} requests {requested} workers, but only {logical_threads} logical CPU threads are available"
            ),
        ));
    }

    Ok(requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_plan_reserves_two_threads_on_larger_cpus() {
        let plan = CpuExecutionPlan::automatic(16);

        assert_eq!(plan.logical_threads(), 16);
        assert_eq!(plan.reserved_threads(), 2);
        assert_eq!(plan.worker_threads(), 14);
        assert!(plan.is_parallel());
    }

    #[test]
    fn automatic_plan_keeps_one_worker_on_two_thread_cpu() {
        let plan = CpuExecutionPlan::automatic(2);

        assert_eq!(plan.logical_threads(), 2);
        assert_eq!(plan.reserved_threads(), 1);
        assert_eq!(plan.worker_threads(), 1);
        assert!(!plan.is_parallel());
    }

    #[test]
    fn automatic_plan_keeps_one_worker_on_single_thread_cpu() {
        let plan = CpuExecutionPlan::automatic(1);

        assert_eq!(plan.logical_threads(), 1);
        assert_eq!(plan.reserved_threads(), 0);
        assert_eq!(plan.worker_threads(), 1);
        assert!(!plan.is_parallel());
    }

    #[test]
    fn automatic_plan_treats_zero_as_one_logical_thread() {
        let plan = CpuExecutionPlan::automatic(0);

        assert_eq!(plan.logical_threads(), 1);
        assert_eq!(plan.reserved_threads(), 0);
        assert_eq!(plan.worker_threads(), 1);
    }

    #[test]
    fn override_accepts_valid_worker_count() {
        assert_eq!(
            parse_worker_override("6", 8).expect("valid override should parse"),
            6
        );
    }

    #[test]
    fn override_rejects_zero_workers() {
        let error =
            parse_worker_override("0", 8).expect_err("zero worker override should be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn override_rejects_more_workers_than_available_threads() {
        let error = parse_worker_override("9", 8)
            .expect_err("oversubscribed worker override should be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn override_rejects_non_numeric_value() {
        let error =
            parse_worker_override("many", 8).expect_err("non-numeric override should be rejected");

        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
}
