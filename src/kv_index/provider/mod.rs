//! External placement-index providers.
//!
//! A provider answers which targets hold a prefix of a request and at which
//! tier. It never sees load, health, affinity or policy parameters; a failure is
//! a miss, never a request failure. Each provider derives its own lookup keys
//! from request facts, so router layout and provider hash recipes stay
//! independent. Cache salts are not queried (salted requests score on load), and
//! image prefixes are skipped by the adapter.

use std::sync::Arc;
use std::time::Duration;

use crate::kv_index::routing_provider::RequestHashCache;
use crate::kv_index::{
    MatchLookup, ObservedMatches, PlacementEvidence, TierMatch, TieredMatchProvider,
};

pub mod breaker;
pub mod conductor;

/// Request facts a provider needs to answer. Providers derive their own lookup
/// keys from these; nothing here is router-internal.
#[derive(Debug, Clone, Copy)]
pub struct PlacementQuery<'a> {
    pub tokens: &'a [u32],
    pub block_size: u32,
    pub lora_name: Option<&'a str>,
    /// The binding's cache model when known, so a dense external index can
    /// issue exactly one query instead of probing every registered model.
    pub model: Option<&'a str>,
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
}

/// Adapts a [`PlacementProvider`] to the policy's read-only port, publishing
/// every hit as external evidence stamped with the query time and TTL.
#[derive(Debug)]
pub struct ProviderAdapter<P: PlacementProvider> {
    inner: Arc<P>,
    ttl: Duration,
}

impl<P: PlacementProvider> ProviderAdapter<P> {
    pub fn new(inner: Arc<P>) -> Self {
        let ttl = inner.evidence_ttl();
        Self { inner, ttl }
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
            model: None,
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
        if cache.prompt_has_images(tokens) {
            // A token-only external index cannot reproduce an image prefix.
            return Vec::new();
        }
        let hits = self.matches(tokens, block_size, lora_name, dp_rank);
        if !hits.is_empty() {
            PlacementEvidence::publish_external(&hits, self.ttl, cache);
        }
        hits
    }

    /// A dense provider answers for every target in one call, so the policy
    /// queries it once per request and filters the result per candidate.
    fn target_scoped(&self) -> bool {
        false
    }

    fn observed_matches_with_cache_for_model<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        model: Option<&str>,
        _dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> ObservedMatches {
        let start = cache.placement.as_ref().map_or(0, Vec::len);
        let hits = if cache.prompt_has_images(tokens) {
            Vec::new()
        } else {
            self.inner.query(&PlacementQuery {
                tokens,
                block_size,
                lora_name,
                model,
            })
        };
        if !hits.is_empty() {
            PlacementEvidence::publish_external(&hits, self.ttl, cache);
        }
        let matches: MatchLookup = hits.into();
        let available = !matches.hits.is_empty()
            && cache.placement.as_ref().is_some_and(|proofs| {
                let proofs = &proofs[start..];
                proofs.iter().all(|proof| {
                    proof.has_hit
                        && !proof.is_pool()
                        && matches.hits.iter().any(|hit| &hit.target == proof.target())
                }) && matches
                    .hits
                    .iter()
                    .all(|hit| proofs.iter().any(|proof| proof.target() == &hit.target))
            });
        ObservedMatches { available, matches }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::{RoutableTarget, StorageTier};

    #[derive(Debug)]
    struct FixedProvider {
        hits: Vec<TierMatch>,
        ttl: Duration,
    }

    impl PlacementProvider for FixedProvider {
        fn name(&self) -> &'static str {
            "fixed"
        }

        fn evidence_ttl(&self) -> Duration {
            self.ttl
        }

        fn query(&self, _query: &PlacementQuery<'_>) -> Vec<TierMatch> {
            self.hits.clone()
        }
    }

    fn target() -> RoutableTarget {
        RoutableTarget {
            instance_id: Arc::from("inst"),
            dp_rank: 0,
        }
    }

    /// The adapter is dense (shared across candidates), and on a hit it
    /// registers bounded evidence so the policy can credit the answer.
    #[test]
    fn the_adapter_publishes_fresh_evidence_for_hits() {
        let hits = vec![TierMatch {
            target: target(),
            tier: StorageTier::Device,
            segments: vec![(0, 4)],
        }];
        let adapter = ProviderAdapter::new(Arc::new(FixedProvider {
            hits: hits.clone(),
            ttl: Duration::from_millis(50),
        }));
        assert!(!adapter.target_scoped());

        let mut cache = RequestHashCache::for_single_target();
        cache.placement = Some(Vec::new());
        assert_eq!(
            adapter.matches_with_cache(&[1, 2, 3], 16, None, 0, &mut cache),
            hits
        );
        let evidence = cache.placement.as_ref().expect("placement cache");
        assert_eq!(evidence.len(), hits.len());
        assert!(evidence.iter().all(|proof| !proof.is_revoked()));
    }

    /// A miss publishes nothing, so a candidate with no hits cannot be
    /// credited from stale evidence.
    #[test]
    fn a_miss_publishes_no_evidence() {
        let adapter = ProviderAdapter::new(Arc::new(FixedProvider {
            hits: Vec::new(),
            ttl: Duration::from_millis(50),
        }));
        let mut cache = RequestHashCache::for_single_target();
        cache.placement = Some(Vec::new());
        assert!(adapter
            .matches_with_cache(&[1, 2, 3], 16, None, 0, &mut cache)
            .is_empty());
        assert!(cache.placement.as_ref().unwrap().is_empty());
    }
}
