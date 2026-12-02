//! Power-of-two choices load balancing policy

use super::{get_healthy_worker_indices, LoadBalancingPolicy, RequestHeaders};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use rand::Rng;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use tracing::info;

/// One worker's entry in the last load poll.
#[derive(Debug, Clone, Copy)]
struct CachedLoad {
    /// Load the worker reported (e.g. vLLM `/get_load`).
    reported: isize,
    /// The router's own in-flight counter for this worker when the report
    /// arrived. The report counts the requests that had reached the worker by
    /// then, so the counter's change since that moment is what the report no
    /// longer gets right: dispatches it has not seen, completions it still
    /// counts.
    local_at_sample: usize,
}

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

    /// Reported load corrected by the change in the router's own counter
    /// since the report arrived, with that counter as the floor.
    ///
    /// Adding the whole counter instead would count everything in flight at
    /// the poll twice, which doubles whatever gap the stale report already
    /// had and keeps steering a burst to the lighter-reported worker. Ignoring
    /// completions keeps a drained worker at its reported load, so a burst
    /// piles onto whichever worker reported less.
    ///
    /// The floor keeps work the report cannot have seen: a decoder with ten
    /// requests booked while their prefills still run truthfully reports zero,
    /// and those ten are owed to it all the same.
    fn get_worker_load(&self, worker: &dyn Worker) -> isize {
        let local = worker.load();
        let sample = self
            .cached_loads
            .read()
            .ok()
            .and_then(|loads| loads.get(worker.url()).copied());
        let Some(sample) = sample else {
            return local as isize;
        };
        sample
            .reported
            .saturating_add(local as isize)
            .saturating_sub(sample.local_at_sample as isize)
            .max(local as isize)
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

    fn tracks_request_load(&self) -> bool {
        // `/get_load` is the steady-state source, but it is a snapshot: the
        // counter supplies the requests dispatched since the last poll (and
        // the whole score for workers that never report, such as gRPC
        // workers), and it only moves when the router tracks load.
        true
    }

    fn name(&self) -> &'static str {
        "power_of_two"
    }

    fn update_worker_load(&self, worker: &dyn Worker, load: Option<isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            match load {
                // Paired with the counter as the answer arrives, which is the
                // moment the report refers to; later decisions only add the
                // change since.
                Some(reported) => {
                    cached.insert(
                        worker.url().to_string(),
                        CachedLoad {
                            reported,
                            local_at_sample: worker.load(),
                        },
                    );
                }
                // No sample: the local counter scores this worker alone.
                None => {
                    cached.remove(worker.url());
                }
            }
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

        // Both idle on the router; the workers report their other traffic.
        policy.update_worker_load(workers[0].as_ref(), Some(100));
        policy.update_worker_load(workers[1].as_ref(), Some(10));

        // Should prefer worker2 with lower reported load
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
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];

        // Both report 50 with nothing of this router's on either, then five
        // requests go to worker1 before the next decision.
        policy.update_worker_load(workers[0].as_ref(), Some(50));
        policy.update_worker_load(workers[1].as_ref(), Some(50));
        for _ in 0..5 {
            workers[0].increment_load();
        }

        // worker1 = 50 reported + 5 since the poll = 55, worker2 = 50
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 55);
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

    /// The report counts what had reached the worker when it was taken; the
    /// counter's change since then corrects it in both directions, and the
    /// counter itself is the floor.
    #[test]
    fn get_worker_load_corrects_the_report_by_the_counter_change_since_the_poll() {
        let policy = PowerOfTwoPolicy::new();
        let worker = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        for _ in 0..50 {
            worker.increment_load();
        }
        // The poll finds fifty in flight, all of them this router's.
        policy.update_worker_load(&worker, Some(50));
        assert_eq!(policy.get_worker_load(&worker), 50);

        // Five requests dispatched since: counted on top of the report.
        for _ in 0..5 {
            worker.increment_load();
        }
        assert_eq!(policy.get_worker_load(&worker), 55);

        // A new poll that already includes those five requests resets the
        // baseline, so they are not added a second time.
        policy.update_worker_load(&worker, Some(55));
        assert_eq!(policy.get_worker_load(&worker), 55);

        // Ten of them completed: the report still counts them and the counter
        // does not, so they come off the score.
        for _ in 0..10 {
            worker.decrement_load();
        }
        assert_eq!(policy.get_worker_load(&worker), 45);

        // A report below the booked count is raised to it, so only a report
        // that has seen the requests corrects the counter (see
        // `reservations_the_worker_has_not_seen_stay_in_the_score`).

        // Without a cached entry the local counter is the whole score.
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        for _ in 0..7 {
            worker2.increment_load();
        }
        assert_eq!(policy.get_worker_load(&worker2), 7);
    }

    /// Both workers drain after the poll. Their reports still say 10 and 11,
    /// but the counters were read when those reports arrived, so the scores
    /// tie and the next burst spreads instead of filling the lighter-reported
    /// worker.
    #[test]
    fn drained_workers_tie_so_a_burst_spreads() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        for _ in 0..10 {
            worker1.increment_load();
        }
        for _ in 0..11 {
            worker2.increment_load();
        }
        policy.update_worker_load(&worker1, Some(10));
        policy.update_worker_load(&worker2, Some(11));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 10);
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 11);

        for worker in &workers {
            for _ in 0..worker.load() {
                worker.decrement_load();
            }
        }
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 0);
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 0);

        // One request goes to worker1. The next fifty decisions must prefer
        // worker2 (0 < 1), not worker1's stale 10 < 11.
        workers[0].increment_load();
        let mut w2_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }
        assert_eq!(w2_selected, 50);
    }

    /// Everything the report counted finishes before the next decision. The
    /// counter was read when the report arrived, so those completions come
    /// off the score: the idle worker wins against one that still serves a
    /// request, instead of losing to it on a report that no longer holds.
    #[test]
    fn completions_before_the_first_decision_after_the_poll_count() {
        let policy = PowerOfTwoPolicy::new();
        let drained = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let busy = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        for _ in 0..10 {
            drained.increment_load();
        }
        busy.increment_load();
        policy.update_worker_load(&drained, Some(10));
        policy.update_worker_load(&busy, Some(1));
        for _ in 0..10 {
            drained.decrement_load();
        }
        assert_eq!(policy.get_worker_load(&drained), 0);
        assert_eq!(policy.get_worker_load(&busy), 1);

        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(drained), Arc::new(busy)];
        for _ in 0..50 {
            assert_eq!(policy.select_worker(&workers, None), Some(0));
        }
    }

    /// Decode requests the router books while their prefill still runs have
    /// not reached the engine: it truthfully reports zero. Those reservations
    /// are owed to the worker all the same, so the router's own count is the
    /// floor of the corrected report.
    #[test]
    fn reservations_the_worker_has_not_seen_stay_in_the_score() {
        let policy = PowerOfTwoPolicy::new();
        let reserved = BasicWorker::new("http://d1:8000".to_string(), WorkerType::Decode);
        let serving = BasicWorker::new("http://d2:8000".to_string(), WorkerType::Decode);
        for _ in 0..10 {
            reserved.increment_load();
        }
        serving.increment_load();
        policy.update_worker_load(&reserved, Some(0));
        policy.update_worker_load(&serving, Some(1));
        assert_eq!(policy.get_worker_load(&reserved), 10);
        assert_eq!(policy.get_worker_load(&serving), 1);

        // Two more booked, seven of the ten finish: five are still owed.
        for _ in 0..2 {
            reserved.increment_load();
        }
        for _ in 0..7 {
            reserved.decrement_load();
        }
        assert_eq!(policy.get_worker_load(&reserved), 5);

        // The next poll finds the worker serving eight, three of them not
        // this router's. From here the report leads and the counter corrects
        // it.
        policy.update_worker_load(&reserved, Some(8));
        assert_eq!(policy.get_worker_load(&reserved), 8);
        reserved.increment_load();
        assert_eq!(policy.get_worker_load(&reserved), 9);
        for _ in 0..5 {
            reserved.decrement_load();
        }
        assert_eq!(policy.get_worker_load(&reserved), 4);
        // The router's last request on it finishes; the report still accounts
        // for three more.
        reserved.decrement_load();
        assert_eq!(policy.get_worker_load(&reserved), 3);
    }

    /// A worker that did not answer the poll has no sample: its entry goes
    /// away and the router's own counter scores it, instead of the previous
    /// report lingering or a synthetic zero hiding twenty in-flight requests.
    #[test]
    fn a_failed_sample_leaves_the_local_counter_in_charge() {
        let policy = PowerOfTwoPolicy::new();
        let busy = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let idle = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        for _ in 0..20 {
            busy.increment_load();
        }
        // A poll that finds twenty of this router's requests and five more.
        policy.update_worker_load(&busy, Some(25));
        policy.update_worker_load(&idle, Some(0));
        assert_eq!(policy.get_worker_load(&busy), 25);
        assert_eq!(policy.get_worker_load(&idle), 0);

        // The next poll gets no answer from the busy worker.
        policy.update_worker_load(&busy, None);
        assert_eq!(policy.get_worker_load(&busy), 20);

        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(busy), Arc::new(idle)];
        let mut idle_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    idle_selected += 1;
                }
            }
        }
        assert_eq!(idle_selected, 50);

        // A later answer restores the entry, paired with the counter as of then.
        for _ in 0..5 {
            workers[0].increment_load();
        }
        policy.update_worker_load(workers[0].as_ref(), Some(30));
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 30);
    }

    /// Samples arrive per worker. Worker1's sample is published while it
    /// serves three, then five more go to it; worker2's sample arrives only
    /// afterwards. Worker1's baseline is the three, whatever the scores are
    /// read and in whichever order.
    #[test]
    fn each_sample_fixes_its_own_baseline_when_it_arrives() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        for _ in 0..3 {
            worker1.increment_load();
        }
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];

        policy.update_worker_load(workers[0].as_ref(), Some(10));
        for _ in 0..5 {
            workers[0].increment_load();
        }
        policy.update_worker_load(workers[1].as_ref(), Some(1));
        // Worker1 = 10 reported + 8 − 3 since; worker2 = 1.
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 1);
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 15);

        let mut w2_selected = 0;
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }
        assert_eq!(w2_selected, 50);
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
