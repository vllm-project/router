//! Bind event sources to their layout, shared index and subscription lease.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;

/// All ranks of a worker share its active flag. The gate serializes an individual
/// rank's event application with retirement.
/// Lock order is supervisor workers -> source gate -> indexer.
#[derive(Clone)]
pub(in crate::kv_index) struct SourceLease {
    pub(in crate::kv_index) gate: Arc<Mutex<()>>,
    active: Arc<AtomicBool>,
    hash_fenced: Arc<AtomicBool>,
}

impl SourceLease {
    pub(in crate::kv_index) fn new(active: Arc<AtomicBool>) -> Self {
        Self {
            gate: Arc::new(Mutex::new(())),
            active,
            hash_fenced: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(in crate::kv_index) fn fence_hash(&self) {
        self.hash_fenced.store(true, Ordering::Release);
    }

    pub(in crate::kv_index) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire) && !self.hash_fenced.load(Ordering::Acquire)
    }

    pub(in crate::kv_index) fn with_active<T>(&self, operation: impl FnOnce() -> T) -> Option<T> {
        let _guard = self.gate.lock();
        self.is_active().then(operation)
    }
}

use super::events::mooncake_store::PoolSource;
use crate::config::KvConnector;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::kv_index::layout::valid_groups;
use crate::kv_index::layout::{
    align_down, common_block_alignment, AlignedTailDrop, CacheGroup, DenseLookup, DraftWindows,
    GroupRule, PrefillBackoff, TailDrop,
};
use crate::kv_index::request_hash::BlockKeyGenerator;
use crate::kv_index::storage::source_transaction::{StreamControl, StreamPhase, StreamState};
use crate::kv_index::storage::{
    IndexBatch, PageEvidence, PageMatch, PageQuery, PageTiers, SourceVersion,
};
use crate::kv_index::SourceError;
use crate::kv_index::{
    KvBlockIndexer, RequestHashCache, ResidencyOwner, RoutableTarget, StorageTier,
};

/// A bounded index for one verified identity, worker, rank and incarnation.
/// Stores and removals across all groups share one lock and one sequence.
pub struct SourceBinding {
    pub(in crate::kv_index) target: RoutableTarget,
    pub(in crate::kv_index) groups: Vec<CacheGroup>,
    target_group_count: usize,
    pub(in crate::kv_index) keys: BlockKeyGenerator,
    /// Layout-declared restore-time recomputation window (vLLM
    /// `prefix_replay_tokens`). It applies to the whole layout: a group that
    /// publishes no events can still make this window mandatory.
    pub(in crate::kv_index) replay_tokens: u32,
    pub(in crate::kv_index) tail_drop_group: Option<u32>,
    aligned_tail_drop: Option<AlignedTailDrop>,
    dense_lookups: Vec<DenseLookup>,
    tail_proof_within_cap: bool,
    reported_prefill_backoff: Option<PrefillBackoff>,
    prefill_backoff: PrefillBackoff,
    nixl_decode_alignment: Option<u32>,
    /// LoRA adapters this worker serves, as `(name, path)`. The engine seeds an
    /// adapter's chain with both, so a layout that does not declare an adapter
    /// cannot credit it, and one that declares the wrong path credits nothing.
    pub(in crate::kv_index) adapters: Vec<(String, String)>,
    pub(in crate::kv_index) max_entries: usize,
    pub(in crate::kv_index) partial_hash_hits: bool,
    pub(in crate::kv_index) strict_event_block_size: bool,
    pub(in crate::kv_index) requires_root_proof: bool,
    /// The same domain index used by full-attention workers. Layout and stream
    /// state live here; cache residency lives only in this shared index.
    pub(in crate::kv_index) index: Arc<KvBlockIndexer>,
    pub(in crate::kv_index) owner: ResidencyOwner,
    pub(in crate::kv_index) pool_access: Option<RwLock<Vec<Arc<PoolSource>>>>,
    pub(in crate::kv_index) control: Arc<StreamControl>,
    pub(in crate::kv_index) binding: Option<crate::kv_index::source::binding::SourceLease>,
}

/// The index version and stream generation captured by one page lookup.
#[derive(Clone)]
pub(in crate::kv_index) struct PlacementSnapshot {
    pub(in crate::kv_index) version: SourceVersion,
    generation: u64,
}

impl PlacementSnapshot {
    pub(in crate::kv_index) fn new(version: SourceVersion, generation: u64) -> Self {
        Self {
            version,
            generation,
        }
    }

    pub(in crate::kv_index) fn is_current(
        &self,
        control: &StreamControl,
        lease: Option<&SourceLease>,
    ) -> bool {
        control.generation() == self.generation
            && self.version.is_current()
            && lease.is_none_or(SourceLease::is_active)
    }
}

type PageSnapshot<'a> = (SmallVec<[PageTiers<'a>; 1]>, PlacementSnapshot);

impl SourceBinding {
    /// Test constructor keyed by a `PYTHONHASHSEED` instead of a root digest.
    #[cfg_attr(coverage_nightly, coverage(off))]
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    pub fn new(
        target: RoutableTarget,
        groups: Vec<CacheGroup>,
        hash_block_size: u32,
        hash_seed: u32,
        max_entries: usize,
    ) -> Result<Self, SourceError> {
        if max_entries == 0 || !valid_groups(&groups, hash_block_size as usize) {
            return Err(SourceError::InvalidLayout);
        }
        Ok(Self::bind(
            target,
            groups,
            max_entries,
            BlockKeyGenerator::new(hash_block_size as usize, u64::from(hash_seed)),
        ))
    }

    fn bind(
        target: RoutableTarget,
        groups: Vec<CacheGroup>,
        max_entries: usize,
        keys: BlockKeyGenerator,
    ) -> Self {
        let incarnation = crate::kv_index::next_owner_incarnation();
        let owner = ResidencyOwner {
            source: target.instance_id.clone(),
            dp_rank: target.dp_rank,
            incarnation,
        };
        Self {
            target,
            target_group_count: groups.len(),
            groups,
            keys,
            replay_tokens: 0,
            tail_drop_group: None,
            aligned_tail_drop: None,
            dense_lookups: Vec::new(),
            tail_proof_within_cap: false,
            reported_prefill_backoff: None,
            prefill_backoff: PrefillBackoff::default(),
            nixl_decode_alignment: None,
            adapters: Vec::new(),
            max_entries,
            partial_hash_hits: false,
            strict_event_block_size: false,
            requires_root_proof: false,
            index: Arc::new(KvBlockIndexer::new()),
            owner,
            pool_access: None,
            control: Arc::new(StreamControl::default()),
            binding: None,
        }
    }

    /// Bind an admitted layout to its supervisor's cache domain before replay.
    pub(crate) fn with_shared_index(mut self, index: Arc<KvBlockIndexer>) -> Self {
        debug_assert!(self
            .index
            .with_source_snapshot(&self.target, |view| {
                view.stream(&self.owner)
                    .is_none_or(|state| state.next_seq.is_none())
            })
            .unwrap_or(true));
        self.index = index;
        self
    }

    /// An inferred plain layout needs a Store proving the actual hash root.
    pub(in crate::kv_index) fn require_root_proof(mut self) -> Self {
        self.requires_root_proof = true;
        self.strict_event_block_size = true;
        self
    }

    pub(in crate::kv_index) fn with_source_binding(
        mut self,
        binding: crate::kv_index::source::binding::SourceLease,
    ) -> Self {
        self.binding = Some(binding);
        self
    }

    pub(in crate::kv_index) fn with_active_binding<R>(
        &self,
        operation: impl FnOnce() -> R,
    ) -> Option<R> {
        match &self.binding {
            Some(binding) => binding.with_active(operation),
            None => Some(operation()),
        }
    }

    pub(in crate::kv_index) fn with_stream_batch<R>(
        &self,
        operation: impl FnOnce(&mut StreamState, &mut IndexBatch<'_>) -> R,
    ) -> R {
        self.index
            .with_stream_batch(&self.target, &self.owner, &self.control, operation)
    }

    pub(in crate::kv_index) fn with_page_mutation_batch<R>(
        &self,
        planned: Option<crate::kv_index::storage::PageChanges>,
        operation: impl FnOnce(&mut StreamState, &mut IndexBatch<'_>) -> R,
    ) -> R {
        self.index.with_page_mutation_batch(
            &self.target,
            &self.owner,
            &self.control,
            planned,
            operation,
        )
    }

    /// Declare the layout's restore-time recomputation window
    /// (`prefix_replay_tokens`); it lowers the credit for the whole layout.
    fn with_replay_tokens(mut self, replay_tokens: u32) -> Self {
        self.replay_tokens = replay_tokens;
        self
    }

    fn with_tail_drop_group(mut self, group: Option<u32>) -> Self {
        self.tail_drop_group = group;
        self
    }

    pub(in crate::kv_index) fn with_pd_prefill(
        mut self,
        connector: Option<KvConnector>,
        nixl_truncates_replay: bool,
        truncates_compressed: Option<bool>,
    ) -> Self {
        if let Some(backoff) = connector.and(self.reported_prefill_backoff) {
            self.prefill_backoff = backoff;
            return self;
        }
        let has_checkpoint = self
            .groups
            .iter()
            .any(|group| group.kind == GroupRule::Checkpoint);
        let has_compressed = self
            .groups
            .iter()
            .any(|group| matches!(group.kind, GroupRule::CompressedFullAttention { .. }));
        let truncates_prompt = match connector {
            Some(KvConnector::Nixl) => {
                // The pull handoff can forward parameters for a different engine connector.
                has_checkpoint
                    || (nixl_truncates_replay && self.replay_tokens != 0)
                    || (has_compressed && truncates_compressed == Some(true))
            }
            Some(KvConnector::Mooncake) => {
                has_checkpoint
                    || self.replay_tokens != 0
                    || (has_compressed && truncates_compressed.unwrap_or(true))
            }
            Some(KvConnector::MooncakeV2) => {
                // The Ascend pull scheduler checks the cache groups and HF
                // compress_ratios, which Router can read from /server_info.
                has_checkpoint
                    || self
                        .groups
                        .iter()
                        .any(|group| matches!(group.kind, GroupRule::SlidingWindow { .. }))
                    || truncates_compressed == Some(true)
            }
            _ => false,
        };
        self.prefill_backoff = PrefillBackoff {
            min_tokens: u32::from(truncates_prompt),
            checkpoint_alignment_tokens: None,
        };
        self
    }

    pub(in crate::kv_index) fn reusable_prompt_cap(&self, len: usize) -> usize {
        let min_backoff = self.prefill_backoff.min_tokens as usize;
        if len <= min_backoff {
            // NIXL skips truncation when it would remove the whole prompt.
            return len.saturating_sub(1);
        }
        let shortened = len - min_backoff;
        let reserved = self.keys.lookahead_tokens().max(1);
        let Some(alignment) = self.prefill_backoff.checkpoint_alignment_tokens else {
            return shortened.saturating_sub(if min_backoff == 0 { 1 } else { reserved });
        };
        let checkpoint = align_down(
            shortened.saturating_add(1).saturating_sub(reserved) as u64,
            alignment.get(),
        ) as usize;
        // The connector cuts to this checkpoint, then cache lookup reserves logits.
        let prefill_len = if checkpoint > 0 {
            checkpoint
        } else {
            shortened
        };
        prefill_len.saturating_sub(reserved)
    }

    pub(in crate::kv_index::source) fn with_tail_proof_limit(
        mut self,
        version: Option<(u32, u32)>,
    ) -> Result<Self, &'static str> {
        if self.aligned_tail_drop.is_some() && version.is_none_or(|version| version < (0, 30)) {
            return Err("block-aligned tail proofs require a known vLLM version of 0.30 or later");
        }
        if !self.dense_lookups.is_empty() && version.is_none_or(|version| version < (0, 30)) {
            return Err("ordered dense lookups require a known vLLM version of 0.30 or later");
        }
        self.tail_proof_within_cap = version.is_none_or(|version| version < (0, 32));
        Ok(self)
    }

    pub(in crate::kv_index) fn nixl_decode_credit(&self, prompt_len: usize, reused: u64) -> u64 {
        // vLLM keeps the partial checkpoint page unless the remote prefill
        // extends beyond it. Mamba transfers through the penultimate token.
        self.nixl_decode_alignment
            .filter(|_| prompt_len.saturating_sub(1) as u64 > reused)
            .map_or(reused, |alignment| align_down(reused, alignment))
    }

    /// Enable only when the source contract identifies hash-sized stores as
    /// fine-grained prefix entries, rather than secondary pages.
    fn with_partial_hash_hits(mut self, enabled: bool) -> Self {
        self.partial_hash_hits = enabled;
        self
    }

    /// Declare the LoRA adapters this worker serves. Adapter pages are a
    /// separate chain keyed by `(name, path)`; without the declaration their
    /// pages are skipped rather than credited to the base model.
    pub(super) fn with_adapters(mut self, adapters: Vec<(String, String)>) -> Self {
        self.adapters = adapters;
        self
    }

    pub(in crate::kv_index) fn adapter_path(&self, name: &str) -> Option<&str> {
        self.adapters
            .iter()
            .find(|(declared, _)| declared == name)
            .map(|(_, path)| path.as_str())
    }

    /// Begin tracking from an externally established empty-cache barrier.
    /// This is not a snapshot or replay implementation. Never call it merely
    /// because a subscription started or a gap occurred.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn begin_empty(&self, next_seq: u64) {
        self.with_active_binding(|| {
            self.with_stream_batch(|state, tx| {
                self.reset_stream(state, tx, Some(next_seq), true);
            });
        });
    }

    /// Start a full replay from an externally verified empty origin. Queries
    /// remain cold until the caller verifies a continuous replay watermark.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(in crate::kv_index::source) fn begin_replay(&self, next_seq: u64) {
        self.with_active_binding(|| {
            self.with_stream_batch(|state, tx| {
                self.reset_stream(state, tx, Some(next_seq), false);
            });
        });
    }

    pub(in crate::kv_index::source) fn reset_stream(
        &self,
        state: &mut StreamState,
        tx: &mut IndexBatch<'_>,
        next_seq: Option<u64>,
        visible: bool,
    ) {
        tx.clear_owner_exact(&self.owner);
        state.reset(next_seq, visible);
        if visible {
            tx.resume_source(&self.target.instance_id, self.target.dp_rank);
        }
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(in crate::kv_index::source) fn finish_replay(
        &self,
        expected_next_seq: u64,
    ) -> Result<(), SourceError> {
        self.with_active_binding(|| {
            self.with_stream_batch(|state, tx| self.publish_stream(state, tx, expected_next_seq))
        })
        .unwrap_or(Err(SourceError::Untrusted))
    }

    pub(in crate::kv_index::source) fn publish_stream(
        &self,
        state: &mut StreamState,
        tx: &mut IndexBatch<'_>,
        expected_next_seq: u64,
    ) -> Result<(), SourceError> {
        if state.phase != StreamPhase::Replaying || state.next_seq != Some(expected_next_seq) {
            return Self::fail(state, tx, &self.owner, SourceError::Sequence);
        }
        if !self.requires_root_proof || state.root_verified {
            tx.resume_source(&self.target.instance_id, self.target.dp_rank);
            state.publish();
        }
        // Track subsequent sequences even if no root store has been seen yet.
        state.phase = StreamPhase::Live;
        // The replay was accepted. A later gap has its own cause, even on
        // declared layouts where no root proof is required.
        state.hash_rejected = false;
        Ok(())
    }

    /// Discard all claims on a gap, restart, lease retirement or lost event.
    pub(in crate::kv_index::source) fn invalidate(&self) {
        self.with_stream_batch(|state, tx| {
            self.reset_stream(state, tx, None, false);
            state.lease_id = 0;
        });
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[path = "binding_tests.rs"]
pub(crate) mod tests;

use crate::kv_index::source::endpoints::EventSource;
use crate::kv_index::CacheCapabilities;

impl CacheCapabilities {
    /// Construct an index for one rank and its event source. Unknown layouts
    /// get no credit.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn index_for_source(
        &self,
        source: &EventSource,
        target: RoutableTarget,
        max_entries: usize,
    ) -> Result<SourceBinding, &'static str> {
        self.bind_source(source, target, None, max_entries)
    }

    pub(crate) fn bind_worker_source(
        &self,
        source: &EventSource,
        model: &str,
        max_entries: usize,
    ) -> Result<SourceBinding, &'static str> {
        let target = RoutableTarget {
            instance_id: source.source.clone(),
            dp_rank: source.dp_rank,
        };
        self.bind_source(source, target, Some(model), max_entries)
    }

    fn bind_source(
        &self,
        source: &EventSource,
        target: RoutableTarget,
        model: Option<&str>,
        max_entries: usize,
    ) -> Result<SourceBinding, &'static str> {
        if target.instance_id.is_empty()
            || target.dp_rank != source.dp_rank
            || target.instance_id != source.source
        {
            return Err("invalid capability or source binding");
        }
        if max_entries == 0 {
            return Err("invalid group layout");
        }
        let layout = self.verify_layout(
            source.dp_rank,
            model,
            Some(&source.topic),
            source.replay_endpoint.as_deref(),
        )?;
        let keys = BlockKeyGenerator::from_root_hash(layout.hash_block_size as usize, layout.root)
            .with_lookahead(layout.hash_lookahead_tokens);
        let mut binding = SourceBinding::bind(target, layout.groups, max_entries, keys)
            .with_replay_tokens(layout.replay_tokens)
            .with_tail_drop_group(layout.tail_drop_group)
            .with_adapters(layout.adapters)
            .with_partial_hash_hits(layout.partial_hash_hits);
        binding.target_group_count = layout.target_group_count;
        binding.aligned_tail_drop = layout.aligned_tail_drop;
        binding.dense_lookups = layout.dense_lookups;
        if let Some(rank) = self.rank_capability(source.dp_rank) {
            binding.reported_prefill_backoff = rank.prefill_backoff.or_else(|| {
                rank.prefill_truncates_prompt
                    .map(|truncates_prompt| PrefillBackoff {
                        min_tokens: u32::from(truncates_prompt),
                        checkpoint_alignment_tokens: None,
                    })
            });
            binding.strict_event_block_size = rank.has_plain_full_attention_shape();
            if layout.partial_hash_hits
                && layout.replay_tokens == 0
                && binding
                    .groups
                    .iter()
                    .any(|group| group.kind == GroupRule::Checkpoint)
            {
                // The vLLM scheduler aligns across all groups, including groups
                // that do not publish prefix residency.
                binding.nixl_decode_alignment =
                    common_block_alignment(rank.groups.iter().map(|group| group.block_size));
            }
        }
        Ok(binding)
    }

    /// Check startup declarations. Registration also checks the observed topic.
    pub(crate) fn validate_declared_source(
        &self,
        rank: u32,
        model: &str,
        replay_endpoint: &str,
    ) -> Result<(), &'static str> {
        self.verify_layout(rank, Some(model), None, Some(replay_endpoint))
            .map(drop)
    }
}

impl SourceBinding {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(in crate::kv_index) fn page_snapshot<'a, 'b>(
        &self,
        namespace: Option<&str>,
        tokens: &'a [u32],
        stop_at_gap: bool,
        cache: &'b mut RequestHashCache<'a>,
    ) -> Option<PageSnapshot<'b>> {
        self.observed_page_snapshot(namespace, tokens, stop_at_gap, cache)
            .0
    }

    pub(in crate::kv_index) fn observed_page_snapshot<'a, 'b>(
        &self,
        namespace: Option<&str>,
        tokens: &'a [u32],
        stop_at_gap: bool,
        cache: &'b mut RequestHashCache<'a>,
    ) -> (Option<PageSnapshot<'b>>, bool) {
        if self
            .binding
            .as_ref()
            .is_some_and(|binding| !binding.is_active())
        {
            return (None, false);
        }
        let generation = self.control.generation();
        if generation == 0 {
            return (None, false);
        }
        let adapter = match namespace {
            None => None,
            Some(name) => match self.adapter_path(name) {
                Some(path) => Some((name, path)),
                None => return (None, false),
            },
        };
        let queries = self.groups.iter().map(|group| PageQuery {
            group: group.group_idx,
            // One hash must cover the entire physical page. A smaller hash may
            // be absent even when a later endpoint proves the same page.
            stop_at_gap: stop_at_gap
                && group.kind == GroupRule::FullAttention
                && group.block_size as usize == self.keys.block_size(),
        });
        let track_misses = cache.track_misses;
        let (prepared, evidence) =
            cache.pages(tokens, &self.keys, adapter, &self.index, queries.clone());
        let mut groups = queries.clone().map(|query| evidence.get(&query));
        let matched = if track_misses
            && self.groups.len() == 1
            && self.pool_access.is_none()
            && queries.clone().next().is_some_and(|q| q.stop_at_gap)
        {
            groups.next().flatten().and_then(|group| {
                group.tracked_group(&self.index, &self.target, &self.owner, prepared)
            })
        } else {
            PageEvidence::unchanged_groups(&self.index, &self.target, &self.owner, prepared, groups)
        };
        if let Some(matched) = matched {
            match matched {
                PageMatch::Miss if !track_misses => return (None, false),
                PageMatch::Miss => {}
                PageMatch::Hit(claims, version) => {
                    return (
                        Some((
                            claims,
                            PlacementSnapshot {
                                version,
                                generation,
                            },
                        )),
                        true,
                    );
                }
            }
        }
        // Borrow unchanged evidence. Refresh all required groups together
        // when the source changed since collection.
        let snapshot = self
            .index
            .with_source_snapshot(&self.target, |view| {
                let state = view.stream(&self.owner)?;
                if state.next_seq.is_none() || !state.visible() {
                    return None;
                }
                // A hybrid restore needs a reachable endpoint in the first physical
                // page of every dense group. Later hashes still count for plain full
                // attention, which reports segments beyond gaps.
                if self.groups.len() > 1 {
                    if let Some(dense) = self.groups.iter().find(|group| {
                        matches!(
                            group.kind,
                            GroupRule::FullAttention | GroupRule::CompressedFullAttention { .. }
                        )
                    }) {
                        let width = dense.block_size as usize / self.keys.block_size();
                        if prepared.len() > width
                            && !view.contains_any(
                                &self.owner,
                                dense.group_idx,
                                namespace,
                                &prepared[..width],
                            )
                        {
                            return track_misses.then(|| {
                                (
                                    SmallVec::new(),
                                    PlacementSnapshot {
                                        version: view.source_version(),
                                        generation: state.reset_generation,
                                    },
                                )
                            });
                        }
                    }
                }
                let claims =
                    view.hash_page_runs(&self.owner, namespace, prepared, evidence, queries);
                Some((
                    claims,
                    PlacementSnapshot {
                        version: view.source_version(),
                        generation: state.reset_generation,
                    },
                ))
            })
            .flatten();
        let available = snapshot.is_some();
        (snapshot, available)
    }

    /// The credited prefix, its storage tier, and the snapshot that proves it.
    /// A page held in host
    /// memory or on storage is still restorable, but the policy weighs it by the
    /// transfer credit of its tier, so the boundary is reported at the slowest
    /// tier that any group needs to satisfy it.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(in crate::kv_index) fn credit_parts<'a>(
        &self,
        namespace: Option<&str>,
        tokens: &'a [u32],
        max_reusable_tokens: usize,
        cache: &mut RequestHashCache<'a>,
    ) -> Option<(u64, StorageTier, PlacementSnapshot)> {
        let (tokens, tier, snapshot) = self
            .observed_credit_parts(namespace, tokens, max_reusable_tokens, cache)
            .0?;
        Some((tokens, tier?, snapshot))
    }

    pub(in crate::kv_index) fn observed_credit_parts<'a>(
        &self,
        namespace: Option<&str>,
        tokens: &'a [u32],
        max_reusable_tokens: usize,
        cache: &mut RequestHashCache<'a>,
    ) -> (Option<(u64, Option<StorageTier>, PlacementSnapshot)>, bool) {
        let replay_tokens = if cache.count_replay_pages {
            0
        } else {
            self.replay_tokens
        };
        let (view, available) = self.observed_page_snapshot(namespace, tokens, true, cache);
        let Some((claims, snapshot)) = view else {
            return (None, available);
        };
        if claims
            .iter()
            .all(|pages| pages.prefix_len == 0 && pages.tail.is_empty())
        {
            let available = self.snapshot_is_current(&snapshot);
            return (available.then_some((0, None, snapshot)), available);
        }
        // Draft windows require zero hash lookahead, so the local lookup
        // reserves exactly one token after any connector truncation. A tighter
        // hit cap does not move the request's end.
        let prompt_cap = self.reusable_prompt_cap(tokens.len());
        let cap = prompt_cap.min(max_reusable_tokens);
        let (credited, tier) =
            self.credit_for_pages(&claims, cap, replay_tokens, Some(prompt_cap + 1));
        if u32::try_from(credited / self.keys.block_size() as u64).is_err()
            || !self.snapshot_is_current(&snapshot)
        {
            return (None, false);
        }
        (
            Some((if tier.is_some() { credited } else { 0 }, tier, snapshot)),
            true,
        )
    }

    /// The request cache already separates prompts, hash generators and pools.
    /// Compare only the remaining inputs to reusable_prompt_cap and credit_for_pages.
    pub(in crate::kv_index) fn same_restore_layout(&self, other: &Self) -> bool {
        self.groups == other.groups
            && self.target_group_count == other.target_group_count
            && self.prefill_backoff == other.prefill_backoff
            && self.replay_tokens == other.replay_tokens
            && self.tail_drop_group == other.tail_drop_group
            && self.partial_hash_hits == other.partial_hash_hits
            && self.aligned_tail_drop == other.aligned_tail_drop
            && self.tail_proof_within_cap == other.tail_proof_within_cap
            && self.dense_lookups == other.dense_lookups
    }

    pub(in crate::kv_index) fn credit_for_pages(
        &self,
        pages: &[PageTiers<'_>],
        cap: usize,
        replay_tokens: u32,
        request_tokens: Option<usize>,
    ) -> (u64, Option<StorageTier>) {
        crate::kv_index::layout::credit_from_pages(
            &self.groups,
            pages,
            self.keys.block_size(),
            cap as u64,
            replay_tokens,
            TailDrop {
                group: self.tail_drop_group,
                fine_grained: self.partial_hash_hits,
                aligned: self.aligned_tail_drop.as_ref(),
                proof_within_cap: self.tail_proof_within_cap,
                dense_lookups: &self.dense_lookups,
            },
            request_tokens
                .filter(|_| self.target_group_count < self.groups.len())
                .map(|request_tokens| DraftWindows {
                    target_group_count: self.target_group_count,
                    request_tokens,
                }),
        )
    }

    pub(in crate::kv_index) fn snapshot_is_current(&self, snapshot: &PlacementSnapshot) -> bool {
        snapshot.is_current(&self.control, self.binding.as_ref())
    }
}
