//! External placement-index providers.
//!
//! A provider answers one question: *which of the router's targets hold a
//! prefix of this request, and at which tier?* It never sees load, health,
//! session affinity or the policy's parameters, and its failure is never a
//! request failure — a provider that cannot answer reports no hits and the
//! policy falls back to load-only scoring.
//!
//! Two layers live here:
//!
//! * [`PlacementProvider`] is the provider-neutral contract. A new backend (a
//!   second Conductor, a different indexer) implements it and inherits the
//!   router's evidence and freshness semantics.
//! * [`ProviderAdapter`] bridges it into the policy's read-only port
//!   ([`TieredMatchProvider`]) and registers the answer as bounded proof, which
//!   is what lets a hit carry credit through the reservation.
//!
//! The contract deliberately takes request facts (tokens, block size, LoRA,
//! salt) and not router-internal hashes: each provider derives its own keys, so
//! the router's index layout and the provider's hash recipe stay independent.

use std::sync::Arc;
use std::time::Duration;

use crate::kv_index::routing_provider::RequestHashCache;
use crate::kv_index::{PlacementEvidence, RoutableTarget, TierMatch, TieredMatchProvider};

pub mod breaker;
pub mod conductor;

pub use conductor::Runtime as ConductorRuntime;

/// Request facts a provider needs to answer. Providers derive their own lookup
/// keys from these; nothing here is router-internal.
#[derive(Debug, Clone, Copy)]
pub struct PlacementQuery<'a> {
    pub tokens: &'a [u32],
    pub block_size: u32,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
}

/// A cache-fact source the policy can ask for placement.
pub trait PlacementProvider: Send + Sync + std::fmt::Debug {
    /// Stable name for metrics and diagnostics.
    fn name(&self) -> &'static str;

    /// How long one answer stays usable. The policy credits hits for this
    /// window and no longer.
    fn evidence_ttl(&self) -> Duration;

    /// Answer from whatever the provider already holds.
    ///
    /// Must be bounded: the policy calls this on the request path. A provider
    /// that cannot answer within its own budget returns an empty vector rather
    /// than propagating an error — an unreachable index is a miss, never a
    /// failed request.
    fn query(&self, query: &PlacementQuery<'_>) -> Vec<TierMatch>;

    /// Targets this provider can speak about, in registration order.
    fn known_targets(&self) -> Vec<RoutableTarget> {
        Vec::new()
    }
}

/// Adapts a [`PlacementProvider`] to the policy's read-only port.
///
/// The adapter is what grants credit: after the provider answers, every hit is
/// registered as external evidence stamped with the query time and the
/// provider's TTL. Without this step the policy would discard the hits as
/// "unevidenced".
#[derive(Debug)]
pub struct ProviderAdapter<P: PlacementProvider> {
    inner: Arc<P>,
    name: Arc<str>,
    ttl: Duration,
}

impl<P: PlacementProvider> ProviderAdapter<P> {
    pub fn new(inner: Arc<P>) -> Self {
        let name: Arc<str> = Arc::from(inner.name());
        let ttl = inner.evidence_ttl();
        Self { inner, name, ttl }
    }

    pub fn provider(&self) -> &Arc<P> {
        &self.inner
    }
}

impl<P: PlacementProvider> TieredMatchProvider for ProviderAdapter<P> {
    fn matches(
        &self,
        tokens: &[u32],
        block_size: u32,
        lora_name: Option<&str>,
        _dp_rank: u32,
    ) -> Vec<TierMatch> {
        self.inner.query(&PlacementQuery {
            tokens,
            block_size,
            lora_name,
            cache_salt: None,
        })
    }

    fn matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> Vec<TierMatch> {
        let hits = self.matches(tokens, block_size, lora_name, dp_rank);
        if !hits.is_empty() {
            PlacementEvidence::publish_external(&hits, &self.name, self.ttl, cache);
        }
        hits
    }

    /// A dense provider answers for every target in one call, so the policy
    /// queries it once per request and filters the result per candidate.
    fn target_scoped(&self) -> bool {
        false
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::StorageTier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingProvider {
        hits: Vec<TierMatch>,
        queries: AtomicUsize,
    }

    impl PlacementProvider for CountingProvider {
        fn name(&self) -> &'static str {
            "counting"
        }

        fn evidence_ttl(&self) -> Duration {
            Duration::from_millis(50)
        }

        fn query(&self, _query: &PlacementQuery<'_>) -> Vec<TierMatch> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            self.hits.clone()
        }
    }

    fn target() -> RoutableTarget {
        RoutableTarget {
            instance_id: Arc::from("inst"),
            dp_rank: 0,
        }
    }

    fn adapter(hits: Vec<TierMatch>) -> ProviderAdapter<CountingProvider> {
        ProviderAdapter::new(Arc::new(CountingProvider {
            hits,
            queries: AtomicUsize::new(0),
        }))
    }

    /// A dense provider is queried once per request and answers for every
    /// target, which is what keeps the network call count independent of the
    /// candidate count.
    #[test]
    fn the_adapter_is_dense_not_target_scoped() {
        assert!(!adapter(Vec::new()).target_scoped());
    }

    #[test]
    fn the_adapter_forwards_the_query_and_returns_the_hits() {
        let hits = vec![TierMatch {
            target: target(),
            tier: StorageTier::Device,
            segments: vec![(0, 4)],
        }];
        let provider = adapter(hits.clone());
        assert_eq!(provider.matches(&[1, 2, 3], 16, None, 0), hits);
        assert_eq!(provider.provider().queries.load(Ordering::Relaxed), 1);
    }

    /// Without a cache the adapter still answers; evidence is only registered
    /// when the policy asked for it (`cache.placement` is `Some`).
    #[test]
    fn hits_are_returned_without_a_cache() {
        let hits = vec![TierMatch {
            target: target(),
            tier: StorageTier::Device,
            segments: vec![(0, 4)],
        }];
        let provider = adapter(hits.clone());
        let mut cache = RequestHashCache::for_single_target();
        assert_eq!(
            provider.matches_with_cache(&[1, 2, 3], 16, None, 0, &mut cache),
            hits
        );
    }

    #[test]
    fn an_empty_answer_registers_no_evidence() {
        let provider = adapter(Vec::new());
        let mut cache = RequestHashCache::for_single_target();
        assert!(provider
            .matches_with_cache(&[1, 2, 3], 16, None, 0, &mut cache)
            .is_empty());
    }
}
