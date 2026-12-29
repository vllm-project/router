//! Least-load placement. This policy does not remember a session.
//!
//! The signal is whatever [`Worker::load`] the caller put on the slice. Native
//! P/D admission replaces that with the shared occupancy sample before calling
//! this policy. Program prefill does the same from `pd_load`, because a
//! discovery turn builds a fresh worker and its local counter would otherwise
//! stay at zero. When the session affinity module places a new session, it
//! passes its active-session counts through `select_by_loads` instead.
//!
//! Equal loads pick one of the tied workers at random, the same way
//! `cache_aware` breaks its load ties.
//!
//! With `--least-load-signal tokens`, a P/D prefill stage ranks this policy's
//! candidates by in-flight prompt tokens instead of in-flight requests, and a
//! session pin in front of it places new sessions by those tokens instead of
//! by its session counts (see `policies::prefill_charge`). The policy then
//! reads the request text, to size each prefill. Otherwise the request text is
//! not read.

use super::{get_healthy_worker_indices, pick_tied, LoadBalancingPolicy, RequestHeaders};
use crate::config::LeastLoadSignal;
use crate::core::Worker;
use std::sync::Arc;

/// Place a request on the healthy worker with the smallest in-flight load.
#[derive(Debug, Default)]
pub struct LeastLoadPolicy {
    prefill_signal: LeastLoadSignal,
}

impl LeastLoadPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// A policy whose P/D prefill stage ranks by `signal`.
    pub fn with_prefill_signal(signal: LeastLoadSignal) -> Self {
        Self {
            prefill_signal: signal,
        }
    }
}

impl LoadBalancingPolicy for LeastLoadPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let loads: Vec<(usize, usize)> = get_healthy_worker_indices(workers)
            .into_iter()
            .map(|idx| (idx, workers[idx].load()))
            .collect();
        self.select_by_loads(workers, &loads)
    }

    fn ranks_by_load(&self) -> bool {
        true
    }

    fn ranks_prefill_by_tokens(&self) -> bool {
        self.prefill_signal == LeastLoadSignal::Tokens
    }

    fn needs_request_text(&self) -> bool {
        self.ranks_prefill_by_tokens()
    }

    fn select_by_loads(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &[(usize, usize)],
    ) -> Option<usize> {
        let idx = least_by_load(loads)?;
        workers[idx].record_processed_policy_decision(self.name());
        Some(idx)
    }

    fn name(&self) -> &'static str {
        "least_load"
    }

    fn tracks_request_load(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Fewest load; a random one of the tied workers.
///
/// `loads` is `(worker index, load)`. Each load is read once by the caller, so
/// a concurrent update cannot change which workers count as tied.
pub fn least_by_load(loads: &[(usize, usize)]) -> Option<usize> {
    let min = loads.iter().map(|(_, load)| *load).min()?;
    let tied: Vec<usize> = loads
        .iter()
        .filter(|(_, load)| *load == min)
        .map(|(idx, _)| *idx)
        .collect();
    pick_tied(&tied)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, Worker, WorkerType};
    use std::collections::HashSet;

    fn workers(loads: &[usize]) -> Vec<Arc<dyn Worker>> {
        loads
            .iter()
            .enumerate()
            .map(|(i, load)| {
                let worker = Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                ));
                for _ in 0..*load {
                    worker.increment_load();
                }
                worker as Arc<dyn Worker>
            })
            .collect()
    }

    #[test]
    fn picks_the_worker_with_fewest_in_flight_requests() {
        let policy = LeastLoadPolicy::new();
        let workers = workers(&[3, 1, 2]);
        assert_eq!(policy.select_worker(&workers, None).unwrap(), 1);
    }

    #[test]
    fn ties_spread_and_never_pick_a_busier_worker() {
        let policy = LeastLoadPolicy::new();
        let workers = workers(&[1, 0, 0, 0]);
        let picked: HashSet<usize> = (0..200)
            .map(|_| policy.select_worker(&workers, Some("same body")).unwrap())
            .collect();
        assert!(!picked.contains(&0));
        assert!(picked.len() > 1);
    }

    #[test]
    fn does_not_ask_for_request_text() {
        assert!(!LeastLoadPolicy::new().needs_request_text());
        assert!(!LeastLoadPolicy::new().ranks_prefill_by_tokens());
    }

    #[test]
    fn token_signal_ranks_prefill_by_tokens_and_reads_the_body() {
        let policy = LeastLoadPolicy::with_prefill_signal(LeastLoadSignal::Tokens);
        assert!(policy.ranks_prefill_by_tokens());
        assert!(policy.needs_request_text());
        // Selection itself is unchanged: the stage puts the load on the views.
        let workers = workers(&[3, 1, 2]);
        assert_eq!(policy.select_worker(&workers, None).unwrap(), 1);
        let requests = LeastLoadPolicy::with_prefill_signal(LeastLoadSignal::Requests);
        assert!(!requests.ranks_prefill_by_tokens());
    }

    #[test]
    fn skips_unhealthy_workers() {
        let policy = LeastLoadPolicy::new();
        let workers = workers(&[0, 5]);
        workers[0].set_healthy(false);
        assert_eq!(policy.select_worker(&workers, None).unwrap(), 1);
    }

    #[test]
    fn empty_pool_returns_none() {
        let policy = LeastLoadPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![];
        assert!(policy.select_worker(&workers, None).is_none());
    }
}
