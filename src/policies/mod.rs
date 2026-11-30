//! Load balancing policies for VLLM router
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use crate::core::{Worker, WorkerLoadGuard};
use crate::protocols::spec::RoutingPrompt;
use rand::Rng;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::Arc;

mod cache_aware;
mod consistent_hash;
mod factory;
pub(crate) mod hash_key;
mod kv_aware;
mod power_of_two;
mod random;
mod registry;
mod rendezvous_hash;
mod round_robin;
mod smetric;
mod sticky_least_loaded;

pub use cache_aware::PreparedCacheSelection;
pub use cache_aware::{CacheAwareCandidate, CacheAwarePlacement, CacheAwarePolicy};
pub use consistent_hash::ConsistentHashPolicy;
pub use consistent_hash::VIRTUAL_NODES_PER_WORKER;
pub use factory::PolicyFactory;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
pub(crate) use kv_aware::kv_aware_policy;
pub use kv_aware::{
    cost_components, kv_aware_ops, AffinityKey, AffinityRecord, CandidateView, CostComponents,
    CostDecision, CostParams, DecodeWorkEstimate, InMemorySlotManager, KvAffinityTable, KvAwareOps,
    KvAwarePolicy, KvRequestSlot, KvRequestTokens, KvSelectionReceipt, LoadProvider, LoadSample,
    MultiplicativeScorer, Picker, PrefillWorkEstimate, PromptHashes, Scorer, SelectionError,
    SlotManager, StagePick, TemperaturePicker, TieredMatchProvider, TransferCredits,
    WorkerTokenInputs,
};
pub use power_of_two::PowerOfTwoPolicy;
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use rendezvous_hash::RendezvousHashPolicy;
pub use round_robin::RoundRobinPolicy;
#[doc(hidden)]
pub use smetric::RequestTracker;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
pub(crate) use smetric::WorkerState;
pub use sticky_least_loaded::StickyLeastLoadedPolicy;

/// HTTP headers passed to policies for routing decisions
/// Key is lowercase header name, value is header value
pub type RequestHeaders = HashMap<String, String>;

/// Coordinates selection and reservation for one worker pool.
///
/// Reuse the same context for admissions to the same pool. It belongs to the
/// caller, not the policy: one policy may be shared by separate P and D pools.
#[derive(Debug, Default)]
pub struct SelectionContext {
    lock: parking_lot::Mutex<()>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KvRequestContext<'a> {
    pub(crate) token_ids: &'a [u32],
    pub(crate) lora_name: Option<&'a str>,
    pub(crate) cache_salt: Option<&'a str>,
    pub(crate) allow_credit: bool,
}

/// Optional request metadata for affinity-aware selection.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct RoutingContext<'a> {
    pub(crate) prompt: Option<RoutingPrompt>,
    pub(crate) kv: Option<KvRequestContext<'a>>,
    pub(crate) loads: Option<&'a [usize]>,
    pub(crate) allow_affinity: bool,
    pub(crate) colocated: bool,
    pub(crate) route: &'a str,
}

impl<'a> RoutingContext<'a> {
    pub(crate) fn from_json(
        route: &'a str,
        body: &serde_json::Value,
        headers: Option<&http::HeaderMap>,
        colocated: bool,
        kv: Option<KvRequestContext<'a>>,
    ) -> Self {
        let (prompt, allow_cache) = crate::protocols::spec::extract_json_affinity(route, body);
        Self {
            prompt,
            kv,
            loads: None,
            allow_affinity: allow_cache
                && crate::request_identity::allows_affinity_for_turn(headers),
            colocated,
            route,
        }
    }
}

/// Core trait for load balancing policies
///
/// This trait provides a unified interface for implementing routing algorithms
/// that can work with both regular single-worker selection and PD dual-worker selection.
pub trait LoadBalancingPolicy: Send + Sync + Debug {
    fn on_worker_removed(&self, _worker: &Arc<dyn Worker>) {}

    #[doc(hidden)]
    fn uses_kv_discovery(&self) -> bool {
        false
    }

    #[doc(hidden)]
    fn allows_kv_discovery(&self, _worker_url: &str) -> bool {
        false
    }

    #[doc(hidden)]
    fn register_kv_worker(
        &self,
        _worker: &dyn Worker,
        _info: Option<&crate::kv_index::WorkerKvInfo>,
        _matches: Option<Arc<dyn TieredMatchProvider>>,
    ) {
    }

    #[doc(hidden)]
    fn unregister_kv_worker(&self, _worker_url: &str) {}

    /// Select a single worker from the available workers
    ///
    /// This is used for regular routing mode where requests go to a single worker.
    /// Now uses Arc<dyn Worker> for better performance and to avoid unnecessary cloning.
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
    ) -> Option<usize> {
        // Default implementation delegates to select_worker_with_headers without headers
        self.select_worker_with_headers(workers, request_text, None)
    }

    /// Select a single worker with optional HTTP headers for routing decisions
    ///
    /// Policies like consistent_hash can use headers (e.g., X-Session-ID) for routing.
    /// Default implementation ignores headers and falls back to basic selection.
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize>;

    /// Select a worker and reserve its local load before another admission
    /// through this context can make a load-based decision.
    ///
    /// The caller owns the returned guard's lifetime. Policies with expensive
    /// preparation can override this hook, keeping only the final decision and
    /// reservation under the context lock. The default preserves existing policy
    /// behavior, including policies which maintain their own selection state.
    fn select_and_reserve<'a>(
        &self,
        context: &SelectionContext,
        workers: &'a [Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, WorkerLoadGuard<'a>)> {
        let _selection = context.lock.lock();
        let idx = self.select_worker_with_headers(workers, request_text, headers)?;
        Some((idx, WorkerLoadGuard::new(workers[idx].as_ref())))
    }

    /// Select with optional affinity metadata and request-scoped tracking.
    #[doc(hidden)]
    fn select_request(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
        _context: &RoutingContext<'_>,
    ) -> Option<(usize, Option<RequestTracker>)> {
        self.select_worker_with_headers(workers, request_text, headers)
            .map(|idx| (idx, None))
    }

    /// Request typed affinity metadata only when the policy consumes it.
    #[doc(hidden)]
    fn needs_affinity_prompt(&self) -> bool {
        false
    }

    /// Select a pair of workers (prefill and decode) for PD routing
    ///
    /// Returns indices of (prefill_worker, decode_worker) from their respective arrays.
    /// Default implementation uses select_worker for each array independently.
    fn select_worker_pair(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
    ) -> Option<(usize, usize)> {
        self.select_worker_pair_with_headers(prefill_workers, decode_workers, request_text, None)
    }

    /// Select a pair of workers with optional HTTP headers for routing decisions
    fn select_worker_pair_with_headers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, usize)> {
        // Default implementation: independently select from each pool
        let prefill_idx =
            self.select_worker_with_headers(prefill_workers, request_text, headers)?;
        let decode_idx = self.select_worker_with_headers(decode_workers, request_text, headers)?;
        Some((prefill_idx, decode_idx))
    }

    /// Update policy state after request completion
    ///
    /// This is called when a request completes (successfully or not) to allow
    /// policies to update their internal state.
    fn on_request_complete(&self, _worker_url: &str, _success: bool) {
        // Default: no-op for stateless policies
    }

    /// Mark a session (e.g. an RL trajectory) as finished.
    ///
    /// Session-aware policies (e.g. `sticky_least_loaded`) use this to
    /// release the replica capacity held by the session. Stateless policies, and
    /// policies that don't track sessions, ignore this.
    fn finish_session(&self, _session_id: &str) {
        // Default: no-op for policies that don't track sessions
    }

    /// Get policy name for metrics and debugging
    fn name(&self) -> &'static str;

    /// Check if this policy needs request text for routing decisions
    fn needs_request_text(&self) -> bool {
        false // Default: most policies don't need request text
    }

    /// Whether request text must use the content-preserving cache routing key.
    fn needs_cache_routing_key(&self) -> bool {
        false
    }

    /// Whether the router must track requests in flight for this policy.
    fn tracks_request_load(&self) -> bool {
        false
    }

    /// Check if this policy needs HTTP headers for routing decisions
    fn needs_headers(&self) -> bool {
        false // Default: most policies don't need headers
    }

    /// Whether the Decode decision can be re-run when the Decode request is
    /// dispatched, instead of at admission.
    ///
    /// True only when every input the policy scores with is still valid after
    /// a Prefill, or is carried into the commitment. Policies whose answer
    /// depends on admission-time request text or on a per-pool counter keep
    /// their admission decision.
    ///
    /// `decode_cache_ready` reports whether the caller carries the prefix
    /// selection prepared at admission, which `cache_aware` needs to score
    /// again without the request body.
    fn can_redecide_at_dispatch(&self, _decode_cache_ready: bool) -> bool {
        false
    }

    /// Prepare the prefix selection this policy scores with.
    ///
    /// Only policies that keep a prefix tree answer; the caller prepares it at
    /// admission and again at dispatch, so both sites ask the same question of
    /// the same boundary instead of downcasting to a concrete policy.
    fn prepare_cache_selection(
        &self,
        _workers: &[Arc<dyn Worker>],
        _tokens: &WorkerTokenInputs,
        _model_id: Option<&str>,
        _lora_name: Option<&str>,
        _cache_salt: Option<&str>,
    ) -> Option<PreparedCacheSelection> {
        None
    }

    /// Update worker load information
    ///
    /// This is called periodically with current load information for load-aware policies.
    fn update_loads(&self, _loads: &std::collections::HashMap<String, isize>) {
        // Default: no-op for policies that don't use load information
    }

    /// Reset any internal state
    ///
    /// This is useful for policies that maintain state (e.g., round-robin counters).
    fn reset(&self) {
        // Default: no-op for stateless policies
    }

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Returns true if this policy requires init_workers() to be called before use.
    /// Override to return true for stateful policies like cache-aware routing.
    fn requires_initialization(&self) -> bool {
        false // Default: most policies don't need initialization
    }

    /// Initialize the policy with a set of workers.
    /// Override for stateful policies that need to set up internal data structures.
    /// Default is no-op for stateless policies like round-robin.
    fn init_workers(&self, _workers: &[Arc<dyn Worker>]) {
        // Default: no-op for policies that don't need initialization
    }
}

/// Configuration for cache-aware policy
#[derive(Debug, Clone)]
pub struct CacheAwareConfig {
    pub cache_threshold: f32,
    pub balance_abs_threshold: usize,
    pub balance_rel_threshold: f32,
    pub eviction_interval_secs: u64,
    /// Per-worker character budget in each model tree, enforced by periodic eviction.
    pub max_tree_size: usize,
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 30,
            max_tree_size: 1 << 25,
        }
    }
}

/// Helper function to filter healthy workers and return their indices
pub(crate) fn get_healthy_worker_indices(workers: &[Arc<dyn Worker>]) -> Vec<usize> {
    workers
        .iter()
        .enumerate()
        .filter(|(_, w)| w.is_healthy() && w.circuit_breaker().can_execute())
        .map(|(idx, _)| idx)
        .collect()
}

/// Helper function to normalize model_id to a key for policy lookups.
///
/// Use "default" for unknown/empty model_ids for backward compatibility
#[inline]
pub(crate) fn normalize_model_key(model_id: &str) -> &str {
    if model_id.is_empty() || model_id == "unknown" {
        "default"
    } else {
        model_id
    }
}

/// Picks uniformly among tied candidates.
///
/// Equal scores carry no ranking evidence. Keeping the first candidate would
/// encode slice order as a preference: with an idle pool every cold request of
/// the same length has one cost, and all of them would land on the same worker.
pub(crate) fn pick_tied(candidates: &[usize]) -> Option<usize> {
    match candidates {
        [] => None,
        [only] => Some(*only),
        _ => Some(candidates[rand::rng().random_range(0..candidates.len())]),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[test]
    fn test_get_healthy_worker_indices() {
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // All healthy initially
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 1, 2]);

        // Mark one unhealthy
        workers[1].set_healthy(false);
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 2]);
    }
}
