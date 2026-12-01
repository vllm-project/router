//! Power-of-two choices load balancing policy

use super::{get_healthy_worker_indices, LoadBalancingPolicy, RequestHeaders};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use rand::Rng;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use tracing::info;

/// One worker's entry in the last load poll.
#[derive(Debug)]
struct CachedLoad {
    /// Load the worker reported (e.g. vLLM `/get_load`).
    reported: isize,
    /// The router's own in-flight counter for this worker when the entry was
    /// first consulted, or `BASELINE_UNSET` until then. The report already
    /// contains every request this router had dispatched by the poll, so only
    /// the counter's growth since that point is still missing from it.
    local_at_first_use: AtomicUsize,
}

const BASELINE_UNSET: usize = usize::MAX;

/// Power-of-two choices policy
///
/// Randomly selects two workers and routes to the one with lower load.
/// This provides good load distribution with minimal coordination overhead.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    /// Cached load information from external monitoring
    cached_loads: RwLock<HashMap<String, CachedLoad>>,
}

impl PowerOfTwoPolicy {
    pub fn new() -> Self {
        Self {
            cached_loads: RwLock::new(HashMap::new()),
        }
    }

    /// Reported load plus the requests dispatched since the worker was polled.
    ///
    /// Adding the whole local counter instead would count everything in flight
    /// at the poll twice, which doubles whatever gap the stale report already
    /// had and keeps steering a burst to the lighter-reported worker.
    fn get_worker_load(&self, worker: &dyn Worker) -> isize {
        let local = worker.load();

        let Ok(loads) = self.cached_loads.read() else {
            return local as isize;
        };
        let Some(entry) = loads.get(worker.url()) else {
            return local as isize;
        };
        // The first decision after a poll that involves this worker precedes
        // any dispatch to it, so the counter at that moment is what the report
        // already covers. Later decisions only add the growth.
        let baseline = match entry.local_at_first_use.compare_exchange(
            BASELINE_UNSET,
            local,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => local,
            Err(baseline) => baseline,
        };
        entry.reported + local.saturating_sub(baseline) as isize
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

        if healthy_indices.is_empty() {
            return None;
        }

        if healthy_indices.len() == 1 {
            return Some(healthy_indices[0]);
        }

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

        // Increment processed counter
        workers[selected_idx].increment_processed();
        RouterMetrics::record_processed_request(workers[selected_idx].url());
        RouterMetrics::record_policy_decision(self.name(), workers[selected_idx].url());

        Some(selected_idx)
    }

    fn name(&self) -> &'static str {
        "power_of_two"
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        // Every entry starts with an unset baseline: the new report already
        // includes the requests dispatched during the previous window.
        let fresh = loads
            .iter()
            .map(|(url, &reported)| {
                (
                    url.clone(),
                    CachedLoad {
                        reported,
                        local_at_first_use: AtomicUsize::new(BASELINE_UNSET),
                    },
                )
            })
            .collect();
        if let Ok(mut cached) = self.cached_loads.write() {
            *cached = fresh;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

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

    /// Issue #177: both workers report equal load at the poll, then requests
    /// are dispatched. The next decision must see those dispatches, so a burst
    /// does not pile onto whichever worker the stale report happened to favour.
    #[test]
    fn test_power_of_two_sees_dispatches_since_the_poll() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);

        // Set equal cached_loads
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 50);
        loads.insert("http://w2:8000".to_string(), 50);
        policy.update_loads(&loads);
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];

        // The poll is consulted before anything new is dispatched (both
        // baselines are taken at 0), then five requests go to worker1.
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 50);
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 50);
        for _ in 0..5 {
            workers[0].increment_load();
        }

        // worker1 = 50 reported + 5 since the poll = 55, worker2 = 50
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

    /// The report already contains everything this router had dispatched when
    /// the worker was polled, so only the growth since that point is added.
    #[test]
    fn get_worker_load_adds_only_the_growth_since_the_poll() {
        let policy = PowerOfTwoPolicy::new();
        let worker = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        for _ in 0..50 {
            worker.increment_load();
        }
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 50);
        policy.update_loads(&loads);

        // First consultation after the poll: nothing is new since the worker
        // reported 50, even though the router's own counter is also 50.
        assert_eq!(policy.get_worker_load(&worker), 50);

        // Five requests dispatched since: counted on top of the report.
        for _ in 0..5 {
            worker.increment_load();
        }
        assert_eq!(policy.get_worker_load(&worker), 55);

        // A new poll that already includes those five requests resets the
        // baseline, so they are not added a second time.
        loads.insert("http://w1:8000".to_string(), 55);
        policy.update_loads(&loads);
        assert_eq!(policy.get_worker_load(&worker), 55);

        // Completions never produce a negative correction; the stale report
        // stands until the next poll reflects them.
        for _ in 0..10 {
            worker.decrement_load();
        }
        assert_eq!(policy.get_worker_load(&worker), 55);
        loads.insert("http://w1:8000".to_string(), 45);
        policy.update_loads(&loads);
        assert_eq!(policy.get_worker_load(&worker), 45);

        // Without a cached entry the local counter is the whole score.
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        for _ in 0..7 {
            worker2.increment_load();
        }
        assert_eq!(policy.get_worker_load(&worker2), 7);
    }

    #[test]
    fn test_power_of_two_single_worker() {
        let policy = PowerOfTwoPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://w1:8000".to_string(),
            WorkerType::Regular,
        ))];

        // With single worker, should always select it
        assert_eq!(policy.select_worker(&workers, None), Some(0));
    }
}
