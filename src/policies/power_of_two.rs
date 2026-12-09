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
enum CachedLoad {
    /// A sample paired with the router's own count as it arrived, through
    /// [`LoadBalancingPolicy::update_worker_load`].
    Corrected {
        /// Load the worker reported (e.g. vLLM `/get_load`).
        reported: isize,
        /// What the router had dispatched to this worker when the report
        /// arrived: the requests the report may have counted, so their going
        /// away is what the report no longer gets right. Requests booked but
        /// not yet dispatched are left out: the worker has not seen them, so
        /// a cancelled one must not come off the report.
        dispatched_at_sample: usize,
    },
    /// A snapshot from [`LoadBalancingPolicy::update_loads`], which names no
    /// worker to pair the reports with: the report is the score, as it was
    /// before this policy started correcting reports.
    Reported(isize),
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

    /// What the router had dispatched to the worker when the report arrived.
    fn dispatched_at_sample(worker: &dyn Worker) -> usize {
        let booked = worker.load();
        booked - worker.pending_dispatch().min(booked)
    }

    /// Reported load corrected by the change in the router's count since the
    /// report arrived, with everything booked as the floor.
    ///
    /// Adding the whole count instead would count everything in flight at the
    /// poll twice, which doubles whatever gap the stale report already had and
    /// keeps steering a burst to the lighter-reported worker. Ignoring
    /// completions keeps a drained worker at its reported load, so a burst
    /// piles onto whichever worker reported less.
    ///
    /// The report is paired with what had been dispatched when it arrived, not
    /// with everything booked: a request still in its prefill had not reached
    /// the worker, so nothing it does later, arriving or being cancelled,
    /// changes what the report says about the traffic it did count. It is owed
    /// all the same, and so is a dispatched request the engine has not counted
    /// yet: the floor is everything booked.
    fn get_worker_load(&self, worker: &dyn Worker) -> isize {
        let booked = worker.load() as isize;
        let sample = self
            .cached_loads
            .read()
            .ok()
            .and_then(|loads| loads.get(worker.url()).copied());
        match sample {
            None => booked,
            Some(CachedLoad::Reported(reported)) => reported,
            Some(CachedLoad::Corrected {
                reported,
                dispatched_at_sample,
            }) => reported
                .saturating_add(booked)
                .saturating_sub(dispatched_at_sample as isize)
                .max(booked),
        }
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

    /// A snapshot has no worker to pair its reports with, so each report is
    /// the score on its own, as before; the router's monitor, which has the
    /// worker, goes through [`Self::update_worker_load`] instead. As before,
    /// the snapshot replaces every earlier entry: a worker it leaves out is
    /// scored on the router's own count.
    fn update_loads(&self, loads: &HashMap<String, isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            *cached = loads
                .iter()
                .map(|(url, &reported)| (url.clone(), CachedLoad::Reported(reported)))
                .collect();
        }
    }

    fn update_worker_load(&self, worker: &dyn Worker, load: Option<isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            match load {
                // Paired with the dispatched count as the answer arrives, which
                // is the moment the report refers to; later decisions only add
                // the change since.
                Some(reported) => {
                    let dispatched_at_sample = Self::dispatched_at_sample(worker);
                    cached.insert(
                        worker.url().to_string(),
                        CachedLoad::Corrected {
                            reported,
                            dispatched_at_sample,
                        },
                    );
                }
                // No sample: the router's own count scores this worker alone.
                None => {
                    cached.remove(worker.url());
                }
            }
        }
    }

    /// The worker is gone and will not be polled again, so nothing would
    /// clear its entry: without this, worker churn would grow the map, and a
    /// replacement under the same URL would inherit the departed worker's
    /// report.
    fn on_worker_removed(&self, worker_url: &str) {
        if let Ok(mut cached) = self.cached_loads.write() {
            cached.remove(worker_url);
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

    /// A report can lag the router: ten requests are dispatched, the engine
    /// reports none yet. They are owed to the worker all the same, so the
    /// router's own count is the floor of the corrected report.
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

    /// A worker with requests booked on it that are still to be dispatched,
    /// as a P/D decoder has while its requests are in their prefill.
    #[derive(Debug)]
    struct BookedWorker {
        inner: BasicWorker,
        pending_dispatch: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Worker for BookedWorker {
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn worker_type(&self) -> WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> crate::core::ConnectionMode {
            self.inner.connection_mode()
        }
        fn is_healthy(&self) -> bool {
            self.inner.is_healthy()
        }
        fn set_healthy(&self, healthy: bool) {
            self.inner.set_healthy(healthy);
        }
        async fn check_health_async(&self) -> crate::core::WorkerResult<()> {
            self.inner.check_health_async().await
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn pending_dispatch(&self) -> usize {
            self.pending_dispatch
                .load(std::sync::atomic::Ordering::Relaxed)
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &crate::core::worker::WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker(&self) -> &crate::core::CircuitBreaker {
            self.inner.circuit_breaker()
        }
    }

    impl BookedWorker {
        fn new(url: &str) -> Self {
            Self {
                inner: BasicWorker::new(url.to_string(), WorkerType::Decode),
                pending_dispatch: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        /// Book a request that has not been dispatched yet.
        fn book(&self) {
            self.inner.increment_load();
            self.pending_dispatch
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        /// Dispatch one of the booked requests: the worker sees it from now on.
        fn dispatch(&self) {
            self.pending_dispatch
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }

        /// Cancel one of the booked requests before it is dispatched: the
        /// worker never sees it.
        fn cancel(&self) {
            self.inner.decrement_load();
            self.dispatch();
        }

        /// Finish a dispatched request.
        fn finish(&self) {
            self.inner.decrement_load();
        }
    }

    /// A decoder's engine reports six requests of other traffic while five of
    /// this router's are booked on it, still in prefill. The five cancel before
    /// they are dispatched: the engine never saw them, so its six are owed as
    /// before. Only what had been dispatched when the report arrived is paired
    /// with the report; what is still to come is added on top.
    #[test]
    fn cancelled_reservations_do_not_subtract_traffic_the_engine_is_serving() {
        let policy = PowerOfTwoPolicy::new();
        let external = BookedWorker::new("http://d1:8000");
        let local = BookedWorker::new("http://d2:8000");
        for _ in 0..5 {
            external.book();
        }
        for _ in 0..4 {
            local.book();
        }
        policy.update_worker_load(&external, Some(6));
        policy.update_worker_load(&local, Some(0));
        // Six on the engine, five more on their way; the other owes four.
        assert_eq!(policy.get_worker_load(&external), 11);
        assert_eq!(policy.get_worker_load(&local), 4);

        // The five cancel before leaving prefill: the six are still there.
        for _ in 0..5 {
            external.cancel();
        }
        assert_eq!(policy.get_worker_load(&external), 6);
        // The decoder serving six loses against the one holding four.
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(external), Arc::new(local)];
        for _ in 0..50 {
            assert_eq!(policy.select_worker(&workers, None), Some(1));
        }
    }

    /// Had the five been dispatched instead, the engine would be serving
    /// eleven: dispatching moves a request from "to come" to "paired with the
    /// report" without changing the score.
    #[test]
    fn dispatching_a_reservation_keeps_the_score() {
        let policy = PowerOfTwoPolicy::new();
        let worker = BookedWorker::new("http://d1:8000");
        for _ in 0..5 {
            worker.book();
        }
        policy.update_worker_load(&worker, Some(6));
        assert_eq!(policy.get_worker_load(&worker), 11);
        for _ in 0..5 {
            worker.dispatch();
        }
        assert_eq!(policy.get_worker_load(&worker), 11);
        // Two of them finish: the engine lets go of them too.
        for _ in 0..2 {
            worker.finish();
        }
        assert_eq!(policy.get_worker_load(&worker), 9);
        // The next poll finds nine, all dispatched: paired anew.
        policy.update_worker_load(&worker, Some(9));
        assert_eq!(policy.get_worker_load(&worker), 9);
        for _ in 0..3 {
            worker.finish();
        }
        assert_eq!(policy.get_worker_load(&worker), 6);
    }

    /// The batch method keeps the behavior it had before this policy started
    /// correcting reports: a report is the score on its own, a worker the
    /// snapshot leaves out is scored on the router's count, and a snapshot
    /// replaces whatever earlier calls left, per-worker samples included.
    #[test]
    fn update_loads_keeps_the_report_as_the_score() {
        let policy = PowerOfTwoPolicy::new();
        let reported_heavy = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let reported_idle = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        let absent = BasicWorker::new("http://w3:8000".to_string(), WorkerType::Regular);
        for _ in 0..7 {
            absent.increment_load();
        }
        policy.update_loads(&HashMap::from([
            ("http://w1:8000".to_string(), 100),
            ("http://w2:8000".to_string(), 0),
        ]));
        assert_eq!(policy.get_worker_load(&reported_heavy), 100);
        assert_eq!(policy.get_worker_load(&reported_idle), 0);
        assert_eq!(policy.get_worker_load(&absent), 7);
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(reported_heavy), Arc::new(reported_idle)];
        for _ in 0..50 {
            assert_eq!(policy.select_worker(&workers, None), Some(1));
        }

        // A per-worker sample takes over its worker's entry ...
        policy.update_worker_load(workers[0].as_ref(), Some(1));
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 1);
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 0);
        // ... until the next snapshot, which replaces every entry.
        policy.update_loads(&HashMap::from([
            ("http://w1:8000".to_string(), 0),
            ("http://w2:8000".to_string(), 100),
        ]));
        assert_eq!(policy.get_worker_load(workers[0].as_ref()), 0);
        assert_eq!(policy.get_worker_load(workers[1].as_ref()), 100);
        for _ in 0..50 {
            assert_eq!(policy.select_worker(&workers, None), Some(0));
        }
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

    /// A worker that left the router is forgotten: its report must not be
    /// left for a replacement registered under the same URL, and the entry
    /// must not outlive the worker it was taken from.
    #[test]
    fn a_removed_worker_is_forgotten() {
        let policy = PowerOfTwoPolicy::new();
        let departed = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let peer = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);
        policy.update_worker_load(&departed, Some(100));
        policy.update_worker_load(&peer, Some(5));
        let replacement = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        // Until the router says the worker is gone, the entry is the URL's.
        assert_eq!(policy.get_worker_load(&replacement), 100);

        policy.on_worker_removed("http://w1:8000");
        assert_eq!(policy.get_worker_load(&replacement), 0);
        assert_eq!(policy.get_worker_load(&peer), 5);
        // A worker without an entry changes nothing.
        policy.on_worker_removed("http://w3:8000");
        assert_eq!(policy.get_worker_load(&peer), 5);
    }
}
