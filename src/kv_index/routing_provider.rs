//! Adapt index lookups to the routing policy.

use crate::kv_index::layout::align_down;
use crate::kv_index::request_hash::{BlockKeyGenerator, ImagePrefix, SequenceHash};
use crate::kv_index::source::binding::{PlacementSnapshot, SourceLease};
use crate::kv_index::storage::source_transaction::StreamControl;
use crate::kv_index::storage::{GroupPages, PageQuery, PageTiers, SourceReadGuard};
use crate::kv_index::SourceBinding;
use crate::kv_index::{
    KvBlockIndexer, ResidencyOwner, RoutableTarget, StoreDiskContinuation, TierMatch,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use foldhash::fast::RandomState;
use smallvec::SmallVec;

/// Lookup availability is independent of source identity and recovery state.
#[derive(Clone, Default)]
pub struct ObservedMatches {
    pub matches: MatchLookup,
    /// A usable view covers every target in this query's domain, including
    /// targets with no matching prefix. When placement collection is active,
    /// `true` requires forwarding this query's source evidence for hits and
    /// misses of every covered target. Dense (`target_scoped() == false`)
    /// results can be memoized across bindings, so incomplete target or
    /// evidence coverage must report `false`.
    pub available: bool,
}

/// Confirms that a rank still belongs to the owner captured at registration.
/// Temporary loss of placement trust does not end that registration.
pub(crate) trait RankOwner: Send + Sync {
    /// Perform a short, synchronous check. The policy may hold selection or
    /// reservation locks or a targets read guard when calling this method.
    /// A short provider lifecycle mutex is allowed, but implementations must
    /// not reenter the policy, perform blocking I/O, or wait for external async
    /// work. Keep lock acquisition ordered from consumer to provider: never
    /// call the consumer while holding the provider lock.
    fn current(&self, rank: u32) -> bool;
}

/// Read-only placement provider for the routing policy.
///
/// Hashes prompts using the verified source contract and reports the prefix
/// that the cache layout can restore.
///
/// Regular Prefill reservations and P/D selection grant credit only
/// for hits with evidence from that lookup. Hits from custom providers
/// without evidence are scored as misses, and their workers remain eligible.
/// To retain credit, forward `matches_with_cache` and its cache to the
/// source provider that produced the hit. Forward `observed_matches_with_cache`
/// instead to certify misses as well.
pub trait TieredMatchProvider: Send + Sync {
    /// Forwarding providers retain credited hits with their source evidence.
    /// Empty results need an explicit observation to certify a miss.
    /// Overrides that report availability must uphold the complete-domain
    /// evidence contract on [ObservedMatches].
    fn observed_matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> ObservedMatches {
        let start = cache.placement.as_ref().map_or(0, Vec::len);
        let matches = self.matches_with_fallback(tokens, block_size, lora_name, dp_rank, cache);
        // Legacy forwarding does not establish coverage of empty results.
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
    /// Model-aware variant for dense providers. Local providers ignore the
    /// model and keep their existing observed-miss contract.
    fn observed_matches_with_cache_for_model<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        model: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> ObservedMatches {
        let _ = model;
        self.observed_matches_with_cache(tokens, block_size, lora_name, dp_rank, cache)
    }

    /// Resolve the index rank without changing the rank forwarded to the worker.
    fn index_rank(&self, local: u32) -> Option<u32> {
        Some(local)
    }

    /// Match the prompt using the provider's complete restore rules.
    fn matches(
        &self,
        _tokens: &[u32],
        _block_size: u32,
        _lora_name: Option<&str>,
        _dp_rank: u32,
    ) -> Vec<TierMatch> {
        Vec::new()
    }

    #[doc(hidden)]
    fn matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> Vec<TierMatch> {
        if cache.images.contains_key(&PromptKey(tokens)) {
            return Vec::new();
        }
        self.matches(tokens, block_size, lora_name, dp_rank)
    }

    #[doc(hidden)]
    fn matches_with_fallback<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> MatchLookup {
        self.matches_with_cache(tokens, block_size, lora_name, dp_rank, cache)
            .into()
    }

    /// Group restore evidence belongs to one target; dense lookups cover all targets.
    fn target_scoped(&self) -> bool {
        false
    }

    #[doc(hidden)]
    fn shared_prefix_lookup(&self, _rank: u32) -> Option<SharedPrefixLookup> {
        None
    }

    /// Confirm this prompt's miss before reusing a local proof from the same
    /// registration. Providers with extra trust checks must still perform them.
    #[doc(hidden)]
    fn confirms_batch_miss<'a>(
        &self,
        _tokens: &'a [u32],
        _rank: u32,
        _cache: &mut RequestHashCache<'a>,
    ) -> bool {
        false
    }

    fn nixl_decode_credit(&self, _rank: u32, _prompt_len: usize, reused: u64) -> u64 {
        reused
    }
}

/// Matches for one lookup. Use `MatchLookup::from(hits)` for a vector of
/// local [TierMatch] values. Placement evidence stays in the request cache.
#[derive(Clone, Default)]
pub struct MatchLookup {
    pub(crate) hits: Vec<TierMatch>,
    /// Store hits follow this many local hits. None means no Store matches were appended.
    pub(crate) local_hit_count: Option<usize>,
    pub(crate) store_disk_continuations: Vec<StoreDiskContinuation>,
}

impl MatchLookup {
    /// All matches in provider order, with local hits before Store hits.
    pub fn hits(&self) -> &[TierMatch] {
        &self.hits
    }

    pub(crate) fn local_hits(&self) -> Option<&[TierMatch]> {
        self.local_hit_count.map(|count| &self.hits[..count])
    }

    pub(crate) fn retain_hits(&mut self, mut keep: impl FnMut(&TierMatch, bool) -> bool) {
        let Some(local_count) = self.local_hit_count.as_mut() else {
            self.hits.retain(|hit| keep(hit, true));
            return;
        };
        let mut index = 0;
        let mut kept_local = 0;
        self.hits.retain(|hit| {
            let is_local = index < *local_count;
            index += 1;
            let keep = keep(hit, is_local);
            kept_local += usize::from(keep && is_local);
            keep
        });
        *local_count = kept_local;
    }
}

impl From<Vec<TierMatch>> for MatchLookup {
    fn from(hits: Vec<TierMatch>) -> Self {
        Self {
            hits,
            ..Self::default()
        }
    }
}

/// Cache domain and hash contract for a plain group-zero prefix lookup.
pub struct SharedPrefixLookup {
    index: Arc<KvBlockIndexer>,
    keys: BlockKeyGenerator,
}

impl SharedPrefixLookup {
    pub(crate) fn same_contract(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.index, &other.index) && self.keys == other.keys
    }

    pub(crate) fn confirms_miss<'a>(
        &self,
        tokens: &'a [u32],
        cache: &mut RequestHashCache<'a>,
    ) -> bool {
        let group = PageQuery {
            group: 0,
            stop_at_gap: true,
        };
        // A missing first page rules out the entire plain prefix. Leave the
        // full chain to rank lookup on a hit, including its trust checks.
        if tokens.len() / self.keys.block_size() > 1 {
            if let Some(first) = self.keys.plain_root_block(tokens) {
                return self.index.prefix_missing(group, first);
            }
        }
        let (keys, domain) = cache.prepared_pages(tokens, &self.keys, None, &self.index);
        let evidence = &mut domain.pages;
        if let Some(page) = evidence.get(&group) {
            return page.confirms_empty(&self.index);
        }
        let Some(page) = self.index.collect_prefix(group, keys) else {
            return true;
        };
        evidence.insert(group, page);
        false
    }
}

impl SourceBinding {
    fn supports_shared_prefix(&self, rank: u32) -> bool {
        rank == self.target.dp_rank
            && self.pool_access.is_none()
            && self.plain_attention_match()
            && self.groups[0].group_idx == 0
            && self.groups[0].block_size as usize == self.keys.block_size()
    }

    fn plain_attention_match(&self) -> bool {
        self.groups.len() == 1
            && self.groups[0].kind == crate::kv_index::GroupRule::FullAttention
            && !self.partial_hash_hits
            && self.replay_tokens == 0
            && self.tail_drop_group.is_none()
    }
}

/// Keep the hit and its source snapshot together until the provider accepts it.
pub(in crate::kv_index) struct PlacementMatch {
    hits: Vec<TierMatch>,
    snapshot: PlacementSnapshot,
}

impl PlacementMatch {
    pub(in crate::kv_index) fn publish(
        self,
        binding: &SourceBinding,
        cache: &mut RequestHashCache<'_>,
        layout_grant: Option<WorkerLayoutGrant>,
    ) -> Vec<TierMatch> {
        if let Some(placement) = &mut cache.placement {
            placement.push(PlacementEvidence {
                // A nonempty tier match can still carry zero transfer credit.
                // The policy, not the provider, decides whether this is a tie.
                layout_grant,
                ..PlacementEvidence::new(
                    self.snapshot,
                    binding.control.clone(),
                    binding.binding.clone(),
                    !self.hits.is_empty(),
                )
            });
        }
        self.hits
    }
}

/// Trust evidence for a placement lookup, carried to the routing commit boundary.
///
/// Two kinds of proof exist. A local source pins the snapshot it read, so the
/// commit can re-check it under a read guard. An external index (Conductor)
/// owns no local snapshot, stream control or lease; its proof is the freshness
/// of the answer it just returned, credited for a bounded window.
///
/// Credit is never granted without one of these: a provider that reports hits
/// but no proof is scored as a miss and its workers stay eligible.
pub(crate) struct PlacementEvidence {
    /// Misses can certify observations but never contribute routing credit.
    pub(crate) has_hit: bool,
    target: RoutableTarget,
    snapshot: Option<PlacementSnapshot>,
    control: Option<Arc<StreamControl>>,
    lease: Option<SourceLease>,
    /// Only a shared source prices a rank other than its index owner.
    pool_target: Option<RoutableTarget>,
    layout_grant: Option<WorkerLayoutGrant>,
    /// Set for an external provider's answer; no local snapshot exists.
    external: Option<ExternalEvidence>,
}

struct ExternalEvidence {
    observed_at: Instant,
    ttl: Duration,
}

/// The worker's authorization to use the layout observed at lookup.
/// A confirming probe supplies a new deadline only to future observations.
#[derive(Clone)]
pub(in crate::kv_index) struct WorkerLayoutGrant {
    pub(in crate::kv_index) active: Arc<AtomicBool>,
    pub(in crate::kv_index) expires_at: Option<Instant>,
}

impl WorkerLayoutGrant {
    fn is_current(&self) -> bool {
        self.active.load(Ordering::Acquire)
            && self
                .expires_at
                .is_none_or(|deadline| Instant::now() <= deadline)
    }
}

pub(crate) enum PlacementPinError {
    Busy,
    Revoked,
    Missing,
}

impl PlacementEvidence {
    pub(in crate::kv_index) fn new(
        snapshot: PlacementSnapshot,
        control: Arc<StreamControl>,
        lease: Option<SourceLease>,
        has_hit: bool,
    ) -> Self {
        let target = snapshot.version.target().clone();
        Self {
            has_hit,
            target,
            snapshot: Some(snapshot),
            control: Some(control),
            lease,
            pool_target: None,
            layout_grant: None,
            external: None,
        }
    }

    /// Register the hits of one external lookup as fresh, bounded proof.
    ///
    /// Providers call this from `matches_with_cache` when the cache expects
    /// evidence. It is a no-op for lookups that carry no evidence (pure scoring
    /// passes), so a provider can call it unconditionally.
    pub(crate) fn publish_external(
        hits: &[TierMatch],
        ttl: Duration,
        cache: &mut RequestHashCache<'_>,
    ) {
        let Some(placement) = &mut cache.placement else {
            return;
        };
        let observed_at = Instant::now();
        for hit in hits {
            placement.push(Self {
                has_hit: true,
                target: hit.target.clone(),
                snapshot: None,
                control: None,
                lease: None,
                pool_target: None,
                layout_grant: None,
                external: Some(ExternalEvidence { observed_at, ttl }),
            });
        }
    }

    pub(in crate::kv_index) fn with_pool_grant(
        mut self,
        target: RoutableTarget,
        grant: WorkerLayoutGrant,
    ) -> Self {
        self.pool_target = Some(target);
        self.layout_grant = Some(grant);
        self
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn set_pool_target_for_test(&mut self, target: RoutableTarget) {
        self.pool_target = Some(target);
    }

    pub(crate) fn target(&self) -> &RoutableTarget {
        self.pool_target.as_ref().unwrap_or(&self.target)
    }

    pub(crate) fn is_pool(&self) -> bool {
        self.pool_target.is_some()
    }

    pub(crate) fn is_revoked(&self) -> bool {
        self.revoked_for(false)
    }

    // Local pricing and prediction do not depend on a shared Store grant.
    // Callers can additionally require a fresh layout for local evidence.
    fn revoked_for(&self, require_layout: bool) -> bool {
        if let Some(external) = &self.external {
            return external.observed_at.elapsed() > external.ttl;
        }
        let (Some(snapshot), Some(control)) = (&self.snapshot, &self.control) else {
            return true;
        };
        !snapshot.is_current(control, self.lease.as_ref())
            || (require_layout || self.is_pool())
                && self
                    .layout_grant
                    .as_ref()
                    .is_some_and(|grant| !grant.is_current())
    }

    /// Try the source guards without waiting under the policy's selection lock.
    ///
    /// Only local proofs are pinned; an external proof is validated by its own
    /// freshness and contributes no guard. Any proof at all satisfies the
    /// "there was something to trust" check, so a purely external lookup is not
    /// reported as missing.
    pub(crate) fn try_pin_all<'a>(
        evidence: impl Iterator<Item = &'a Self>,
    ) -> Result<SmallVec<[SourceReadGuard<'a>; 1]>, PlacementPinError> {
        Self::pin(evidence, false)
    }

    pub(crate) fn try_pin_require_layout<'a>(
        evidence: impl Iterator<Item = &'a Self>,
    ) -> Result<SmallVec<[SourceReadGuard<'a>; 1]>, PlacementPinError> {
        Self::pin(evidence, true)
    }

    fn pin<'a>(
        evidence: impl Iterator<Item = &'a Self>,
        require_layout: bool,
    ) -> Result<SmallVec<[SourceReadGuard<'a>; 1]>, PlacementPinError> {
        let mut pins = SmallVec::new();
        let mut proofs = 0usize;
        for proof in evidence {
            proofs += 1;
            if let Some(snapshot) = &proof.snapshot {
                let guard = snapshot.version.try_read().ok_or(PlacementPinError::Busy)?;
                if proof.revoked_for(require_layout) {
                    return Err(PlacementPinError::Revoked);
                }
                pins.push(guard);
            } else if proof.revoked_for(require_layout) {
                return Err(PlacementPinError::Revoked);
            }
        }
        if proofs == 0 {
            return Err(PlacementPinError::Missing);
        }
        Ok(pins)
    }
}

impl crate::policies::TieredMatchProvider for SourceBinding {
    fn confirms_batch_miss<'a>(
        &self,
        tokens: &'a [u32],
        rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> bool {
        if !self.supports_shared_prefix(rank) {
            return false;
        }
        let group = PageQuery {
            group: 0,
            stop_at_gap: true,
        };
        // Only consume scans populated by a measured index lookup.
        let (_, domain) = cache.prepared_pages(tokens, &self.keys, None, &self.index);
        domain
            .pages
            .get(&group)
            .is_some_and(|page| page.confirms_miss_for(&self.index, &self.owner))
    }

    fn shared_prefix_lookup(&self, rank: u32) -> Option<SharedPrefixLookup> {
        self.supports_shared_prefix(rank)
            .then(|| SharedPrefixLookup {
                index: self.index.clone(),
                keys: self.keys.clone(),
            })
    }

    fn target_scoped(&self) -> bool {
        true
    }

    fn matches(
        &self,
        tokens: &[u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
    ) -> Vec<TierMatch> {
        self.matches_with_cache(
            tokens,
            block_size,
            lora_name,
            dp_rank,
            &mut RequestHashCache::for_single_target(),
        )
    }

    fn matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> Vec<TierMatch> {
        // Pool scoring requires the layout grant held by LayoutWorkerProvider.
        self.lookup_placement(tokens, block_size, lora_name, dp_rank, cache)
            .map_or_else(Vec::new, |hit| hit.publish(self, cache, None))
    }

    fn observed_matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> ObservedMatches {
        self.lookup_observed_placement(tokens, block_size, lora_name, dp_rank, cache)
            .publish_local(self, cache, None)
    }
}

#[derive(Default)]
pub(in crate::kv_index) struct LocalObservation {
    pub hit: Option<PlacementMatch>,
    pub available: bool,
}

impl LocalObservation {
    pub(in crate::kv_index) fn publish_local(
        self,
        index: &SourceBinding,
        cache: &mut RequestHashCache<'_>,
        grant: Option<WorkerLayoutGrant>,
    ) -> ObservedMatches {
        ObservedMatches {
            matches: self
                .hit
                .map_or_else(Vec::new, |hit| hit.publish(index, cache, grant))
                .into(),
            available: self.available && index.pool_access.is_none(),
        }
    }
}

impl SourceBinding {
    pub(in crate::kv_index) fn lookup_placement<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> Option<PlacementMatch> {
        self.lookup_observed_placement(tokens, block_size, lora_name, dp_rank, cache)
            .hit
    }

    pub(in crate::kv_index) fn lookup_observed_placement<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> LocalObservation {
        // Events and ownership are bound to one rank. A hit computed
        // from another rank's stream is never evidence for this one.
        let prompt_cap = self.reusable_prompt_cap(tokens.len());
        if block_size == 0 || dp_rank != self.target.dp_rank {
            return LocalObservation::default();
        }
        let track_misses = cache.track_misses;
        if prompt_cap < block_size as usize {
            if !track_misses {
                return LocalObservation::default();
            }
            let (view, available) =
                self.observed_page_snapshot(lora_name, tokens, cache.stop_at_gap, cache);
            if view
                .as_ref()
                .is_some_and(|(_, snapshot)| !self.snapshot_is_current(snapshot))
            {
                return LocalObservation::default();
            }
            return LocalObservation {
                hit: view.map(|(_, snapshot)| PlacementMatch {
                    hits: Vec::new(),
                    snapshot,
                }),
                available,
            };
        }
        if self.plain_attention_match() {
            let (view, available) =
                self.observed_page_snapshot(lora_name, tokens, cache.stop_at_gap, cache);
            let Some((mut claims, snapshot)) = view else {
                return LocalObservation {
                    hit: None,
                    available,
                };
            };
            let Some(group_claims) = claims.pop() else {
                return LocalObservation::default();
            };
            let hits = crate::kv_index::layout::full_attention_matches(
                &self.target,
                &self.groups[0],
                group_claims,
                self.keys.block_size(),
                block_size,
                prompt_cap as u64,
            );
            if !self.snapshot_is_current(&snapshot) {
                return LocalObservation::default();
            }
            return LocalObservation {
                hit: (track_misses || !hits.is_empty())
                    .then_some(PlacementMatch { hits, snapshot }),
                available: true,
            };
        }
        // The policy's page size can be coarser than the hash granularity: the
        // engine restores the aligned prefix, so round down instead of dropping
        // a recoverable hit.
        let (credit, available) = self.observed_credit_parts(lora_name, tokens, usize::MAX, cache);
        let Some((tokens, tier, snapshot)) = credit else {
            return LocalObservation {
                hit: None,
                available,
            };
        };
        let tokens = align_down(tokens, block_size);
        let Some(tier) = tier.filter(|_| tokens != 0) else {
            return LocalObservation {
                hit: track_misses.then_some(PlacementMatch {
                    hits: Vec::new(),
                    snapshot,
                }),
                available: true,
            };
        };
        let Ok(blocks) = u32::try_from(tokens / u64::from(block_size)) else {
            return LocalObservation::default();
        };
        // The engine restores at the tier that completes the boundary; the policy
        // weighs that tier by its transfer credit.
        LocalObservation {
            hit: Some(PlacementMatch {
                hits: vec![TierMatch {
                    target: self.target.clone(),
                    tier,
                    segments: vec![(0, blocks)],
                }],
                snapshot,
            }),
            available: true,
        }
    }
}

/// Identity of an immutable prompt slice within a selection.
#[derive(Clone, Copy)]
pub(crate) struct PromptKey<'a>(pub(crate) &'a [u32]);

impl PartialEq for PromptKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        // Slice pointers compare both their address and length.
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for PromptKey<'_> {}

impl Hash for PromptKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_ptr().hash(state);
        self.0.len().hash(state);
    }
}

/// Prepared engine hashes shared across candidates in one routing selection.
#[derive(Default)]
pub struct RequestHashCache<'a> {
    pub(crate) placement: Option<Vec<PlacementEvidence>>,
    pub(crate) allow_pool: bool,
    pub(crate) track_misses: bool,
    /// Retain the accepted layout deadline for callers that require it at pin time.
    pub(crate) require_layout_for_pinning: bool,
    /// Lower bound used only for the initial trust check within this routing stage.
    pub(crate) first_trust_check: Option<Instant>,
    /// A single candidate reads its own source snapshot without collecting other ranks.
    pub(crate) single_target: bool,
    /// Built-in scoring only consumes a device prefix and its tier continuation.
    pub(crate) stop_at_gap: bool,
    /// NIXL Decode counts resident pages even when rebuilding the sliding window.
    pub(crate) count_replay_pages: bool,
    images: HashMap<PromptKey<'a>, (&'a ImagePrefix, Vec<PreparedChain>), RandomState>,
    seen: HashMap<PromptKey<'a>, usize, RandomState>,
    prompts: HashMap<&'a [u32], usize, RandomState>,
    prepared: Vec<(&'a [u32], Vec<PreparedChain>)>,
}

struct PreparedChain {
    generator: BlockKeyGenerator,
    adapter: Option<(String, String)>,
    keys: Vec<SequenceHash>,
    domains: Vec<PreparedDomain>,
}

struct PreparedDomain {
    index: Arc<KvBlockIndexer>,
    pages: GroupPages,
    pools: HashMap<ResidencyOwner, PoolPages>,
}

pub(in crate::kv_index) struct PoolPages {
    pub(in crate::kv_index) chunks: Vec<PageTiers<'static>>,
    pub(in crate::kv_index) snapshot: PlacementSnapshot,
    pub(in crate::kv_index) endpoints:
        SmallVec<[(Arc<SourceBinding>, u32, StoreDiskContinuation); 1]>,
}

impl<'a> RequestHashCache<'a> {
    pub(crate) fn for_single_target() -> Self {
        Self {
            single_target: true,
            ..Self::default()
        }
    }

    pub(crate) fn register_image(&mut self, tokens: &'a [u32], image: &'a ImagePrefix) {
        self.images
            .entry(PromptKey(tokens))
            .or_insert((image, Vec::new()));
    }

    pub(crate) fn has_images(&self) -> bool {
        !self.images.is_empty()
    }

    /// Whether this prompt carries an image prefix that token-only providers
    /// cannot hash.
    pub(crate) fn prompt_has_images(&self, tokens: &[u32]) -> bool {
        self.images.contains_key(&PromptKey(tokens))
    }

    fn prompt_slot(&mut self, tokens: &'a [u32]) -> usize {
        let Some(&(first, _)) = self.prepared.first() else {
            self.prepared.push((tokens, Vec::new()));
            return 0;
        };
        if std::ptr::eq(first, tokens) {
            return 0;
        }
        // Populate the content map only when this request has distinct prompts.
        *self.seen.entry(PromptKey(tokens)).or_insert_with(|| {
            if self.prompts.is_empty() {
                if first == tokens {
                    return 0;
                }
                self.prompts.insert(first, 0);
            }
            *self.prompts.entry(tokens).or_insert_with(|| {
                let slot = self.prepared.len();
                self.prepared.push((tokens, Vec::new()));
                slot
            })
        })
    }

    pub(crate) fn canonical_prompt(&mut self, tokens: &'a [u32]) -> &'a [u32] {
        // Equal token IDs can reference different images.
        if self.images.contains_key(&PromptKey(tokens)) {
            tokens
        } else {
            let slot = self.prompt_slot(tokens);
            self.prepared[slot].0
        }
    }

    pub(in crate::kv_index) fn pages(
        &mut self,
        tokens: &'a [u32],
        generator: &BlockKeyGenerator,
        adapter: Option<(&str, &str)>,
        domain_index: &Arc<KvBlockIndexer>,
        groups: impl Iterator<Item = impl Into<PageQuery>>,
    ) -> (&[SequenceHash], &GroupPages) {
        let single_target = self.single_target;
        let (keys, domain) = self.prepared_pages(tokens, generator, adapter, domain_index);
        let evidence = &mut domain.pages;
        Self::collect_missing(single_target, keys, evidence, adapter, domain_index, groups);
        (keys, evidence)
    }

    fn collect_missing(
        single_target: bool,
        keys: &[SequenceHash],
        evidence: &mut GroupPages,
        adapter: Option<(&str, &str)>,
        domain_index: &Arc<KvBlockIndexer>,
        groups: impl Iterator<Item = impl Into<PageQuery>>,
    ) {
        let mut missing = groups
            .map(Into::into)
            .filter(|group| !evidence.contains_key(group))
            .peekable();
        if missing.peek().is_some() && !single_target && domain_index.has_multiple_sources() {
            let added =
                domain_index.collect_hash_groups(missing, adapter.map(|(name, _)| name), keys);
            if evidence.is_empty() {
                *evidence = added;
            } else {
                evidence.extend(added);
            }
        }
    }

    pub(in crate::kv_index) fn pool_pages(
        &mut self,
        tokens: &'a [u32],
        binding: &SourceBinding,
        adapter: Option<(&str, &str)>,
        source: &crate::kv_index::source::events::mooncake_store::PoolSource,
    ) -> Option<(usize, &mut PoolPages)> {
        let single_target = self.single_target;
        let (keys, domain) = self.prepared_pages(tokens, &binding.keys, adapter, &binding.index);
        let key_count = keys.len();
        let cached = match domain.pools.entry(source.owner.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let queries = source
                    .access
                    .groups
                    .iter()
                    .map(|group| PageQuery::from(group.group_idx));
                Self::collect_missing(
                    single_target,
                    keys,
                    &mut domain.pages,
                    adapter,
                    &binding.index,
                    queries.clone(),
                );
                let namespace = source.namespace.as_deref();
                let snapshot = binding
                    .index
                    .with_source_snapshot(&source.owner.target(), |view| {
                        let state = view.stream(&source.owner)?;
                        state.visible().then(|| PoolPages {
                            endpoints: SmallVec::new(),
                            chunks: view
                                .hash_page_runs(
                                    &source.owner,
                                    namespace,
                                    keys,
                                    &domain.pages,
                                    queries,
                                )
                                .into_iter()
                                .map(|pages| PageTiers {
                                    prefix_len: pages.prefix_len,
                                    prefix: pages.prefix,
                                    tail: std::borrow::Cow::Owned(pages.tail.into_owned()),
                                })
                                .collect(),
                            snapshot: PlacementSnapshot::new(
                                view.source_version(),
                                state.reset_generation,
                            ),
                        })
                    })
                    .flatten()?;
                entry.insert(snapshot)
            }
        };
        cached
            .snapshot
            .is_current(&source.control, None)
            .then_some((key_count, cached))
    }

    fn prepared_pages(
        &mut self,
        tokens: &'a [u32],
        generator: &BlockKeyGenerator,
        adapter: Option<(&str, &str)>,
        domain_index: &Arc<KvBlockIndexer>,
    ) -> (&[SequenceHash], &mut PreparedDomain) {
        let prompt = PromptKey(tokens);
        let (tokens, image, chains) = if self.images.contains_key(&prompt) {
            let (image, chains) = self.images.get_mut(&prompt).unwrap();
            (tokens, Some(*image), chains)
        } else {
            // Text prompts can differ in an unhashed tail. Reuse the first
            // chain without merging their provider lookups or placement proofs.
            let mut slot = self.prompt_slot(tokens);
            if slot != 0 && generator.lookahead_tokens() == 0 {
                let first = self.prepared[0].0;
                let end = tokens.len() - tokens.len() % generator.block_size();
                if first.len() == tokens.len() && first[..end] == tokens[..end] {
                    slot = 0;
                }
            }
            let (tokens, chains) = &mut self.prepared[slot];
            (*tokens, None, chains)
        };
        let index = chains.iter().position(|chain| {
            chain.generator == *generator
                && chain
                    .adapter
                    .as_ref()
                    .map(|(name, path)| (name.as_str(), path.as_str()))
                    == adapter
        });
        let index = index.unwrap_or_else(|| {
            let hashes = match (adapter, image) {
                (Some(_), Some(_)) => Vec::new(),
                (Some((name, path)), None) => {
                    generator.generate_block_keys_for_adapter(tokens, name, path)
                }
                (None, Some(image)) => generator.generate_block_keys_for_image(tokens, image),
                (None, None) => generator.generate_block_keys(tokens),
            };
            chains.push(PreparedChain {
                generator: generator.clone(),
                adapter: adapter.map(|(name, path)| (name.to_owned(), path.to_owned())),
                keys: hashes,
                domains: Vec::new(),
            });
            chains.len() - 1
        });
        let chain = &mut chains[index];
        let domain = chain
            .domains
            .iter()
            .position(|domain| Arc::ptr_eq(&domain.index, domain_index));
        let domain = domain.unwrap_or_else(|| {
            chain.domains.push(PreparedDomain {
                index: domain_index.clone(),
                pages: GroupPages::default(),
                pools: HashMap::new(),
            });
            chain.domains.len() - 1
        });
        (&chain.keys, &mut chain.domains[domain])
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn image_prefix_matches_native_events_without_aliasing_equal_token_ids() {
        // Independent vLLM sha256_cbor goldens for image positions 60 and -4.
        check_image_prefix(
            "",
            crate::kv_index::source::test_support::TEST_IMAGE_BLOCK_HASHES,
        );
        check_image_prefix(
            "content:",
            [
                "6521a2f6cff15637a5767844512eb22531d85a1834d4ad81fa398c5d601895f7",
                "8e23a619de5fe86153b8ed771642bd6ad6e326a11ff920a45c889d9617411d76",
            ],
        );
    }

    fn check_image_prefix(namespace: &str, block_hashes: [&str; 2]) {
        use crate::kv_index::source::test_support::{
            event_batch, full_binding, image_store, TEST_IMAGE_HASH,
        };
        use crate::kv_index::wire::KVEvent;

        let hash = format!("{namespace}{TEST_IMAGE_HASH}");
        let same_image = ImagePrefix::new(&hash, 60, 8, 129).unwrap();
        let other_hash = format!("{namespace}{}", "a".repeat(64));
        let other_image = ImagePrefix::new(&other_hash, 60, 8, 129).unwrap();
        let tokens: Vec<u32> = (0..129).collect();
        let identical_ids = tokens.clone();
        let text_ids = tokens.clone();
        let store = image_store(&hash, block_hashes);
        let binding = full_binding(
            crate::kv_index::RoutableTarget {
                instance_id: "image-worker".into(),
                dp_rank: 0,
            },
            64,
        );
        binding.begin_empty(0);
        binding
            .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
            .unwrap();
        for (seq, identity) in ["uuid:client-image", &other_hash].into_iter().enumerate() {
            let invalid = image_store(identity, block_hashes);
            binding
                .apply_batch(
                    seq as u64 + 1,
                    &event_batch(vec![KVEvent::BlockStored(invalid)]),
                )
                .unwrap();
        }
        let mut cache = RequestHashCache::default();
        cache.register_image(&tokens, &same_image);
        cache.register_image(&identical_ids, &other_image);
        let hits = binding.matches_with_cache(&tokens, 64, None, 0, &mut cache);
        assert_eq!(hits[0].segments, [(0, 2)]);
        assert!(binding
            .matches_with_cache(&identical_ids, 64, None, 0, &mut cache)
            .is_empty());
        assert!(binding
            .matches_with_cache(&text_ids, 64, None, 0, &mut cache)
            .is_empty());
    }

    #[test]
    fn ranks_hash_with_their_own_units_when_scored_at_a_common_unit() {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::RoutableTarget;

        let prompt: Vec<u32> = (0..49).collect();
        let mut cache = RequestHashCache::default();
        for (rank, unit) in [(0, 16), (1, 24)] {
            let target = RoutableTarget {
                instance_id: "worker".into(),
                dp_rank: rank,
            };
            let binding = full_binding(target.clone(), unit);
            binding.begin_empty(0);
            warm_full(&binding, 0, &prompt[..48]);
            let hits = binding.matches_with_cache(&prompt, 8, None, rank, &mut cache);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].target, target);
            assert_eq!(hits[0].segments, [(0, 6)]);
        }
    }

    #[test]
    fn request_chains_share_only_identical_hash_inputs_and_contracts() {
        let tokens: Vec<_> = (0..65).collect();
        assert!(PromptKey(&tokens[..64]) != PromptKey(&tokens));
        let copy = tokens.clone();
        let full_domain = Arc::new(KvBlockIndexer::new());
        let hybrid_domain = Arc::new(KvBlockIndexer::new());
        let mut cache = RequestHashCache::default();
        let generator = BlockKeyGenerator::new(16, 42);
        let first = cache
            .pages(&tokens, &generator, None, &full_domain, [0u32].into_iter())
            .0
            .as_ptr();
        let second = cache
            .pages(
                &copy,
                &generator,
                None,
                &hybrid_domain,
                [0u32, 1].into_iter(),
            )
            .0
            .as_ptr();
        assert_eq!(first, second);
        let other = BlockKeyGenerator::new(16, 43);
        assert_ne!(
            cache
                .pages(&tokens, &other, None, &hybrid_domain, [0u32, 1].into_iter())
                .0
                .as_ptr(),
            first
        );
        let lookahead = generator.clone().with_lookahead(1);
        let mut tail = tokens.clone();
        tail[64] += 1;
        // The last token is outside the complete blocks, but contributes
        // to the final key when the engine uses lookahead.
        assert!(std::ptr::eq(cache.canonical_prompt(&tail), tail.as_slice()));
        let mut chain = |ids, generator| {
            cache
                .prepared_pages(ids, generator, None, &hybrid_domain)
                .0
                .as_ptr()
        };
        assert_eq!(chain(&tail, &generator), first);
        let future = chain(&tokens, &lookahead);
        assert_ne!(future, first);
        assert_ne!(chain(&tail, &lookahead), future);
        let mut changed = tokens.clone();
        changed[32] += 1;
        assert_ne!(chain(&changed, &generator), first);
        let changed_copy = changed.clone();
        assert!(std::ptr::eq(
            cache.canonical_prompt(&changed),
            changed.as_slice()
        ));
        assert!(std::ptr::eq(
            cache.canonical_prompt(&changed_copy),
            changed.as_slice()
        ));
        assert!(std::ptr::eq(
            cache.canonical_prompt(&copy),
            tokens.as_slice()
        ));
        assert_eq!(cache.canonical_prompt(&tokens[..64]).len(), 64);
        let original = generator.generate_block_keys(&tokens);
        let sibling = generator.generate_block_keys(&changed);
        assert_eq!(original[..2], sibling[..2]);
        assert_ne!(original[2..], sibling[2..]);
    }
}
