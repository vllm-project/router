//! Least-load placement. This policy does not remember a session.
//!
//! The signal is whatever [`Worker::load`] the caller put on the slice. Native
//! P/D admission replaces that with the shared occupancy sample before calling
//! this policy. Program prefill does the same from `pd_load`, because a
//! discovery turn builds a fresh worker and its local counter would otherwise
//! stay at zero. When the session affinity module is on, that module passes
//! its own active-session counts into [`least_by_load`] instead of calling
//! this policy.
//!
//! Equal loads break on a digest of the request text mixed with the worker
//! URL. The text is hashed once; each tied worker then hashes that short
//! digest, not the request body again.

use super::{
    get_healthy_worker_indices, ConsistentHashPolicy, LoadBalancingPolicy, RequestHeaders,
};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use std::sync::Arc;

/// Place a request on the healthy worker with the smallest in-flight load.
#[derive(Debug, Default)]
pub struct LeastLoadPolicy;

impl LeastLoadPolicy {
    pub fn new() -> Self {
        Self
    }

    /// Place from an already-hashed tie input.
    ///
    /// P/D admission hashes the request text before it takes the load lock and
    /// calls this, so the lock only mixes the digest with each worker URL.
    pub fn select_with_digest(&self, workers: &[Arc<dyn Worker>], digest: u64) -> Option<usize> {
        let healthy = get_healthy_worker_indices(workers);
        if healthy.is_empty() {
            return None;
        }
        let loads: Vec<(usize, usize, String)> = healthy
            .iter()
            .map(|&idx| (idx, workers[idx].load(), workers[idx].url().to_string()))
            .collect();
        let idx = least_by_digest(&loads, digest)?;
        let worker = workers[idx].url();
        RouterMetrics::record_processed_request(worker);
        RouterMetrics::record_policy_decision(self.name(), worker);
        Some(idx)
    }
}

impl LoadBalancingPolicy for LeastLoadPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        self.select_with_digest(workers, tie_digest(request_text.unwrap_or("")))
    }

    fn name(&self) -> &'static str {
        "least_load"
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn tracks_request_load(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Hash a tie input once. Callers under a lock should do this before the lock.
pub fn tie_digest(tie_break: &str) -> u64 {
    ConsistentHashPolicy::fbi_hash(tie_break)
}

/// Digest for a P/D admission, or nothing when neither stage is `least_load`.
///
/// `sticky_least_loaded` also receives the request text and does not read this
/// digest. Hashing that text on its path would be a full-body hash nobody uses.
pub fn stage_tie_digest(
    prefill: &dyn LoadBalancingPolicy,
    decode: &dyn LoadBalancingPolicy,
    text: Option<&str>,
) -> Option<u64> {
    let needed =
        prefill.as_any().is::<LeastLoadPolicy>() || decode.as_any().is::<LeastLoadPolicy>();
    if !needed {
        return None;
    }
    text.map(tie_digest)
}

/// Fewest load, ties by `hash(digest:url)`.
///
/// `loads` is `(worker index, load, worker url)`. The tie text is hashed once
/// up front; the per-worker hash only sees that digest and the URL.
pub fn least_by_load(loads: &[(usize, usize, String)], tie_break: &str) -> Option<usize> {
    least_by_digest(loads, tie_digest(tie_break))
}

pub fn least_by_digest(loads: &[(usize, usize, String)], digest: u64) -> Option<usize> {
    let min = loads.iter().map(|(_, load, _)| *load).min()?;
    let mut best: Option<(usize, u64)> = None;
    for (idx, load, url) in loads {
        if *load != min {
            continue;
        }
        let weight = ConsistentHashPolicy::fbi_hash(&format!("{digest:016x}:{url}"));
        match best {
            Some((_, best_weight)) if best_weight >= weight => {}
            _ => best = Some((*idx, weight)),
        }
    }
    best.map(|(idx, _)| idx)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, Worker, WorkerType};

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
        assert_eq!(policy.select_worker(&workers, Some("s")).unwrap(), 1);
    }

    #[test]
    fn tie_digest_is_computed_only_for_least_load() {
        let least = LeastLoadPolicy::new();
        let other = crate::policies::RoundRobinPolicy::new();
        let text = Some("a request body that sticky_least_loaded also carries");
        assert!(stage_tie_digest(&other, &other, text).is_none());
        assert_eq!(stage_tie_digest(&least, &other, text), text.map(tie_digest));
        assert_eq!(stage_tie_digest(&other, &least, text), text.map(tie_digest));
        assert!(stage_tie_digest(&least, &least, None).is_none());
    }

    #[test]
    fn tie_digest_matches_the_text_helper() {
        let loads = vec![
            (0, 1, "http://w0:8000".to_string()),
            (1, 1, "http://w1:8000".to_string()),
        ];
        let text = "a request body that should be hashed once";
        assert_eq!(
            least_by_load(&loads, text),
            least_by_digest(&loads, tie_digest(text))
        );
    }

    #[test]
    fn tie_is_stable_for_the_same_text() {
        let policy = LeastLoadPolicy::new();
        let workers = workers(&[0, 0, 0]);
        let first = policy.select_worker(&workers, Some("session-a")).unwrap();
        let second = policy.select_worker(&workers, Some("session-a")).unwrap();
        assert_eq!(first, second);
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
