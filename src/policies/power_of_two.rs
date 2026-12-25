//! Power-of-two choices load balancing policy

use super::{get_healthy_worker_indices, LoadBalancingPolicy, RequestHeaders};
use crate::core::Worker;
use rand::Rng;
use std::collections::HashMap;
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;
use tokio::time::Instant;
use tracing::info;

pub(crate) const SCHEDULER_GAUGE_MAX_AGE: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub(crate) struct SchedulerGaugeLoad {
    pub worker: Weak<dyn Worker>,
    pub load: isize,
    pub observed_at: Instant,
}

/// Power-of-two choices policy
///
/// Randomly selects two workers and routes to the one with lower load.
/// This provides good load distribution with minimal coordination overhead.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    /// Cached load information from external monitoring
    cached_loads: RwLock<HashMap<String, isize>>,
    scheduler_gauges: RwLock<Option<HashMap<String, SchedulerGaugeLoad>>>,
}

impl PowerOfTwoPolicy {
    pub fn new() -> Self {
        Self {
            cached_loads: RwLock::new(HashMap::new()),
            scheduler_gauges: RwLock::new(None),
        }
    }

    pub(crate) fn update_scheduler_gauges(&self, loads: HashMap<String, SchedulerGaugeLoad>) {
        *self.scheduler_gauges.write().expect("scheduler gauge lock") = Some(loads);
    }

    fn get_worker_load(&self, worker: &dyn Worker) -> isize {
        let local = worker.load() as isize;

        if let Some(loads) = self
            .scheduler_gauges
            .read()
            .expect("scheduler gauge lock")
            .as_ref()
        {
            return loads
                .get(worker.url())
                .filter(|sample| {
                    sample.observed_at.elapsed() < SCHEDULER_GAUGE_MAX_AGE
                        && sample
                            .worker
                            .upgrade()
                            .is_some_and(|sampled| std::ptr::addr_eq(sampled.as_ref(), worker))
                })
                // The worker sample already includes this router's traffic.
                // max is a conservative signal, not an exact live queue size.
                .map_or(local, |sample| sample.load.max(local));
        }

        // Combine cached load (external monitoring, e.g. vLLM /load endpoint)
        // with local counter (in-flight requests tracked by router).
        // This avoids thundering herd when cached loads go stale between
        // 5-second polling intervals.
        if let Ok(loads) = self.cached_loads.read() {
            if let Some(&cached) = loads.get(worker.url()) {
                return cached + local;
            }
        }

        local
    }

    fn select_from_two_choices(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
    ) -> usize {
        // Select two random workers
        let mut rng = rand::rng();
        let idx1 = rng.random_range(0..healthy_indices.len());
        let mut idx2 = rng.random_range(0..healthy_indices.len());

        // Ensure we pick two different workers
        while idx2 == idx1 {
            idx2 = rng.random_range(0..healthy_indices.len());
        }

        let worker_idx1 = healthy_indices[idx1];
        let worker_idx2 = healthy_indices[idx2];

        // Compare loads and select the less loaded one
        let load1 = self.get_worker_load(workers[worker_idx1].as_ref());
        let load2 = self.get_worker_load(workers[worker_idx2].as_ref());

        // Log selection for debugging
        let selected_idx = if load1 <= load2 {
            worker_idx1
        } else {
            worker_idx2
        };

        info!(
            "Power-of-two selection: {}={} vs {}={} -> selected {}",
            workers[worker_idx1].url(),
            load1,
            workers[worker_idx2].url(),
            load2,
            workers[selected_idx].url()
        );

        selected_idx
    }
}

impl LoadBalancingPolicy for PowerOfTwoPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let healthy_indices = get_healthy_worker_indices(workers);

        let selected_idx = match healthy_indices.as_slice() {
            [] => return None,
            [only] => *only,
            candidates => self.select_from_two_choices(workers, candidates),
        };

        // Increment processed counter
        workers[selected_idx].increment_processed();
        workers[selected_idx].record_processed_policy_decision(self.name());

        Some(selected_idx)
    }

    fn tracks_request_load(&self) -> bool {
        // `/get_load` is the steady-state source. Until that cache is filled
        // (gRPC workers never expose it), selection falls back to the local
        // in-flight counter, which only moves when the router tracks load.
        true
    }

    fn name(&self) -> &'static str {
        "power_of_two"
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            *cached = loads.clone();
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Default for PowerOfTwoPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerRegistry, WorkerType};

    #[tokio::test(start_paused = true)]
    async fn scheduler_gauges_do_not_double_count_and_expire_to_local_load() {
        let policy = PowerOfTwoPolicy::new();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://worker".into(),
            WorkerType::Regular,
        ));
        for _ in 0..3 {
            worker.increment_load();
        }
        let sample = |load| {
            HashMap::from([(
                worker.url().to_string(),
                SchedulerGaugeLoad {
                    worker: Arc::downgrade(&worker),
                    load,
                    observed_at: Instant::now(),
                },
            )])
        };
        policy.update_scheduler_gauges(sample(8));
        assert_eq!(
            policy.get_worker_load(worker.as_ref()),
            8,
            "sample already includes local requests"
        );
        policy.update_scheduler_gauges(sample(0));
        assert_eq!(
            policy.get_worker_load(worker.as_ref()),
            3,
            "new local arrivals are visible"
        );
        policy.update_scheduler_gauges(sample(8));
        tokio::time::advance(SCHEDULER_GAUGE_MAX_AGE).await;
        assert_eq!(
            policy.get_worker_load(worker.as_ref()),
            3,
            "stale sample must not persist"
        );
        policy.update_scheduler_gauges(sample(8));
        let replacement = BasicWorker::new(worker.url().to_string(), WorkerType::Regular);
        assert_eq!(
            policy.get_worker_load(&replacement),
            0,
            "a replacement cannot inherit a sample"
        );
        policy.update_scheduler_gauges(HashMap::new());
        assert_eq!(
            policy.get_worker_load(worker.as_ref()),
            3,
            "failed scrape uses local load"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn scheduler_gauges_trace_shared_router_and_direct_traffic() {
        let policy = PowerOfTwoPolicy::new();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://worker".into(),
            WorkerType::Regular,
        ));
        let poll = |running_plus_waiting| {
            policy.update_scheduler_gauges(HashMap::from([(
                worker.url().to_string(),
                SchedulerGaugeLoad {
                    worker: Arc::downgrade(&worker),
                    load: running_plus_waiting,
                    observed_at: Instant::now(),
                },
            )]));
        };
        let load = || policy.get_worker_load(worker.as_ref());

        // One router request and two direct requests are in the poll.
        worker.increment_load();
        poll(3);
        assert_eq!(load(), 3, "router request is not counted twice");

        // The router request completes before the next poll.
        worker.decrement_load();
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(load(), 3, "sample is held until the next poll");

        poll(2);
        assert_eq!(load(), 2, "next poll drops the completed request");

        // A router arrival between polls is not added to the older sample.
        worker.increment_load();
        assert_eq!(load(), 2, "local 1 is below the sample");
        poll(3);
        assert_eq!(load(), 3, "next poll includes the new request");

        // Direct traffic drains; local accounting remains a lower bound.
        poll(1);
        assert_eq!(load(), 1);
        poll(0);
        assert_eq!(load(), 1, "local in-flight load exceeds a lagging zero");
    }

    #[test]
    fn test_power_of_two_selection() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        let worker3 = BasicWorker::new("http://w3:8000".to_string(), WorkerType::Regular);

        // Set different loads
        for _ in 0..10 {
            worker1.increment_load();
        }
        for _ in 0..5 {
            worker2.increment_load();
        }
        // worker3 has load 0

        let workers: Vec<Arc<dyn Worker>> =
            vec![Arc::new(worker1), Arc::new(worker2), Arc::new(worker3)];

        // Run multiple selections
        let mut selected_counts = [0; 3];
        for _ in 0..100 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                selected_counts[idx] += 1;
            }
        }

        // Worker with lowest load (worker3) should be selected most often
        assert!(selected_counts[2] > selected_counts[1]);
        assert!(selected_counts[1] > selected_counts[0]);
    }

    #[test]
    fn test_power_of_two_with_cached_loads() {
        let policy = PowerOfTwoPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // Update cached loads
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 100);
        loads.insert("http://w2:8000".to_string(), 10);
        policy.update_loads(&loads);

        // Should prefer worker2 with lower cached load
        let mut w2_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }

        // With only 2 workers, power-of-two always picks the same pair,
        // so the less-loaded one wins every time
        assert_eq!(w2_selected, 50);
    }

    /// Verify that cached_load and local_counter are combined:
    /// When two workers have equal cached_load, local_counter should break the tie.
    /// This prevents thundering herd when cached_load goes stale between polling intervals.
    #[test]
    fn test_power_of_two_combines_cached_and_local_load() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);

        // Set equal cached_loads, but worker1 has higher local counter
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 50);
        loads.insert("http://w2:8000".to_string(), 50);
        policy.update_loads(&loads);

        // Increment worker1's local counter
        for _ in 0..5 {
            worker1.increment_load();
        }
        // worker2 local counter remains 0

        // worker1 total load = cached(50) + local(5) = 55
        // worker2 total load = cached(50) + local(0) = 50
        // So worker2 should be selected more often
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];

        let mut w2_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }

        // With only 2 workers, the less-loaded one is always selected
        assert_eq!(w2_selected, 50);
    }

    /// Verify that without cached_load, only local_counter is used
    #[test]
    fn test_power_of_two_without_cached_loads_uses_local() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);

        // No cached_load set, rely only on local counter
        for _ in 0..10 {
            worker1.increment_load();
        }

        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];

        let mut w2_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }

        // With only 2 workers, the less-loaded one is always selected
        assert_eq!(w2_selected, 50);
    }

    #[test]
    fn test_power_of_two_counts_selection_with_one_healthy_worker() {
        let policy = PowerOfTwoPolicy::new();
        let unavailable = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        unavailable.set_healthy(false);
        let survivor = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(unavailable), Arc::new(survivor)];

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            let registry = WorkerRegistry::new();
            for worker in &workers {
                registry.register(worker.clone());
            }
            assert_eq!(policy.select_worker(&workers, None), Some(1));
        });
        assert_eq!(workers[0].processed_requests(), 0);
        assert_eq!(workers[1].processed_requests(), 1);

        let metrics = recorder.handle().render();
        for expected in [
            r#"vllm_router_processed_requests_total{worker="1"} 1"#,
            r#"vllm_router_policy_decisions_total{policy="power_of_two",worker="1"} 1"#,
        ] {
            assert!(
                metrics.lines().any(|line| line == expected),
                "missing {expected} in {metrics}"
            );
        }
    }
}
