use std::io;
use std::sync::Arc;

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::cpu_execution::CpuExecutionPlan;

#[derive(Clone)]
pub struct CpuExecutor {
    plan: CpuExecutionPlan,
    pool: Arc<ThreadPool>,
}

impl CpuExecutor {
    pub fn detect() -> io::Result<Self> {
        Self::new(CpuExecutionPlan::detect()?)
    }

    pub fn new(plan: CpuExecutionPlan) -> io::Result<Self> {
        let requested_workers = plan.worker_threads();

        let pool = ThreadPoolBuilder::new()
            .num_threads(requested_workers)
            .thread_name(|index| format!("magic-cpu-{index}"))
            .build()
            .map_err(|error| {
                io::Error::other(format!(
                    "failed to build magic-engine CPU worker pool: {error}"
                ))
            })?;

        let actual_workers = pool.current_num_threads();

        if actual_workers != requested_workers {
            return Err(io::Error::other(format!(
                "CPU worker pool size mismatch: requested {requested_workers}, created {actual_workers}"
            )));
        }

        Ok(Self {
            plan,
            pool: Arc::new(pool),
        })
    }

    pub fn plan(&self) -> CpuExecutionPlan {
        self.plan
    }

    pub fn worker_threads(&self) -> usize {
        self.plan.worker_threads()
    }

    pub fn logical_threads(&self) -> usize {
        self.plan.logical_threads()
    }

    pub fn reserved_threads(&self) -> usize {
        self.plan.reserved_threads()
    }

    pub fn is_parallel(&self) -> bool {
        self.plan.is_parallel()
    }

    pub fn install<Operation, Output>(&self, operation: Operation) -> Output
    where
        Operation: FnOnce() -> Output + Send,
        Output: Send,
    {
        self.pool.install(operation)
    }

    pub fn is_engine_worker_thread(&self) -> bool {
        self.pool.current_thread_index().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executor_uses_exact_requested_worker_count() {
        let plan = CpuExecutionPlan::automatic(6);
        let executor = CpuExecutor::new(plan).expect("failed to create CPU executor");

        assert_eq!(executor.logical_threads(), 6);
        assert_eq!(executor.reserved_threads(), 2);
        assert_eq!(executor.worker_threads(), 4);
        assert!(executor.is_parallel());
    }

    #[test]
    fn executor_runs_installed_work_inside_private_pool() {
        let plan = CpuExecutionPlan::automatic(4);
        let executor = CpuExecutor::new(plan).expect("failed to create CPU executor");

        assert!(!executor.is_engine_worker_thread());

        let ran_inside_pool = executor.install(|| executor.is_engine_worker_thread());

        assert!(ran_inside_pool);
    }

    #[test]
    fn cloned_executor_shares_same_worker_pool() {
        let plan = CpuExecutionPlan::automatic(4);
        let first = CpuExecutor::new(plan).expect("failed to create CPU executor");
        let second = first.clone();

        let first_pool_thread = first.install(|| first.is_engine_worker_thread());
        let second_pool_thread = second.install(|| second.is_engine_worker_thread());

        assert!(first_pool_thread);
        assert!(second_pool_thread);
        assert_eq!(first.worker_threads(), second.worker_threads());
    }

    #[test]
    fn single_worker_executor_remains_valid() {
        let plan = CpuExecutionPlan::automatic(2);
        let executor = CpuExecutor::new(plan).expect("failed to create CPU executor");

        assert_eq!(executor.worker_threads(), 1);
        assert!(!executor.is_parallel());

        let value = executor.install(|| 21 * 2);

        assert_eq!(value, 42);
    }
}
