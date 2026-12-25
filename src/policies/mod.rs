//! Load balancing policies for VLLM router
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use crate::core::{Worker, WorkerLoadGuard};
use rand::Rng;
use std::fmt::Debug;
use std::sync::Arc;

mod cache_aware;
mod consistent_hash;
mod factory;
mod kv_aware;
mod least_load;
mod power_of_two;
mod random;
mod registry;
pub(crate) mod regular;
mod rendezvous_hash;
mod round_robin;
mod sticky_least_loaded;

pub(crate) use cache_aware::cache_aware_policy;
pub use cache_aware::PreparedCacheSelection;
pub use cache_aware::{CacheAwareCandidate, CacheAwarePlacement, CacheAwarePolicy};
pub use consistent_hash::ConsistentHashPolicy;
pub use consistent_hash::VIRTUAL_NODES_PER_WORKER;
pub use factory::PolicyFactory;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
pub(crate) use kv_aware::kv_aware_policy;
#[doc(hidden)]
pub use kv_aware::PdWorkPrices;
pub use kv_aware::{
    cost_components, kv_aware_ops, AffinityKey, AffinityRecord, CandidateView, CostComponents,
    CostDecision, CostParams, DecodeWorkEstimate, InMemorySlotManager, KvAffinityTable, KvAwareOps,
    KvAwarePolicy, KvRequestSlot, KvRequestTokens, KvSelectionReceipt, LoadProvider, LoadSample,
    MultiplicativeScorer, Picker, PrefillWorkEstimate, PromptHashes, Scorer, SelectionError,
    SlotManager, StagePick, TemperaturePicker, TieredMatchProvider, TransferCredits,
    WorkerTokenInputs,
};
pub(crate) use kv_aware::{
    select_with_kv_observation, ObservedKvSelection, ObservedPrefillWork, QualifiedKvInput,
    ValidatedWorkPrices,
};
pub use least_load::{least_by_load, LeastLoadPolicy};
pub use power_of_two::PowerOfTwoPolicy;
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use rendezvous_hash::RendezvousHashPolicy;
pub use round_robin::RoundRobinPolicy;
pub use sticky_least_loaded::{PrefillLoad, StickyLeastLoadedPolicy};

pub use crate::request_identity::RequestHeaders;

/// Prompt work a P/D prefill pick adds to its worker, as the policy sizes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCharge {
    /// Prompt tokens the worker has to compute.
    pub new_tokens: u64,
    /// Prompt tokens the worker is expected to hold already.
    pub cached_tokens: u64,
}

impl PrefillCharge {
    /// A prompt that nothing is cached for.
    pub fn whole(prompt_tokens: u64) -> Self {
        Self {
            new_tokens: prompt_tokens,
            cached_tokens: 0,
        }
    }

    /// The same prompt with nothing cached: all of it is charged.
    pub fn uncached(self) -> Self {
        Self::whole(self.new_tokens.saturating_add(self.cached_tokens))
    }
}

/// Coordinates selection and reservation for one worker pool.
///
/// Reuse the same context for admissions to the same pool. It belongs to the
/// caller, not the policy: one policy may be shared by separate P and D pools.
#[derive(Debug, Default)]
pub struct SelectionContext {
    lock: parking_lot::Mutex<()>,
}

/// Core trait for load balancing policies
///
/// This trait provides a unified interface for implementing routing algorithms
/// that can work with both regular single-worker selection and PD dual-worker selection.
pub trait LoadBalancingPolicy: Send + Sync + Debug {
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

    /// Whether this policy can rank workers by a load the caller supplies,
    /// through [`Self::select_by_loads`]. The session pin uses this to place a
    /// new session by live pin counts.
    fn ranks_by_load(&self) -> bool {
        false
    }

    /// Pick from `(worker index, load)` pairs the caller built from healthy,
    /// allowed workers. Called only when [`Self::ranks_by_load`] is true.
    fn select_by_loads(
        &self,
        _workers: &[Arc<dyn Worker>],
        _loads: &[(usize, usize)],
    ) -> Option<usize> {
        None
    }

    /// Whether a P/D prefill stage passes this policy each candidate's
    /// in-flight prompt tokens as its [`Worker::load`] instead of its in-flight
    /// requests. The stage still passes request counts while any eligible
    /// candidate holds a request of unknown size. Only a policy whose
    /// [`Self::select_prefill`] sizes its picks may answer yes: those sizes are
    /// the token counts.
    fn ranks_prefill_by_tokens(&self) -> bool {
        false
    }

    /// Select a P/D prefill worker, with the prompt work the pick adds to it
    /// when this policy sizes requests. P/D admission charges that work to the
    /// worker until the prefill leg ends. The default sizes nothing, so the
    /// request is counted without tokens.
    fn select_prefill(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, Option<PrefillCharge>)> {
        self.select_worker_with_headers(workers, request_text, headers)
            .map(|idx| (idx, None))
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
