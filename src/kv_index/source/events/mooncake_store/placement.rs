//! Verify Store object layouts and project their residency into routing matches.

use std::borrow::Cow;
use std::sync::Arc;

use crate::kv_index::layout::{GroupRule, PoolAccess};
use crate::kv_index::routing_provider::WorkerLayoutGrant;
use crate::kv_index::storage::PageTiers;
use crate::kv_index::types::TierBits;
use crate::kv_index::{
    MatchLookup, PlacementEvidence, RequestHashCache, SourceBinding, StorageTier, TierMatch,
};

/// A RAM prefix and disk tail proved together by one Store pool snapshot.
#[derive(Clone, Copy)]
pub(crate) struct StoreDiskContinuation {
    pub(crate) ram_end: u32,
    pub(crate) disk_end: u32,
}

impl StoreDiskContinuation {
    pub(crate) fn after_device(
        self,
        device_blocks: u32,
        ram_credit: f64,
        disk_credit: f64,
    ) -> (u32, f64) {
        let ram_blocks = self.ram_end.saturating_sub(device_blocks);
        let disk_blocks = self
            .disk_end
            .saturating_sub(self.ram_end.max(device_blocks));
        (
            self.disk_end.saturating_sub(device_blocks),
            f64::from(ram_blocks) * ram_credit + f64::from(disk_blocks) * disk_credit,
        )
    }
}

impl SourceBinding {
    /// A Store chunk must align to this rank's verified hash and group layout.
    pub(crate) fn accepts_pool(&self, access: &PoolAccess) -> bool {
        let unit = self.keys.block_size();
        unit != 0
            && self.groups.len() == access.groups.len()
            && self.groups.iter().all(|group| {
                access
                    .groups
                    .iter()
                    .filter(|layout| {
                        let chunk = layout.chunk_tokens as usize;
                        group.group_idx == layout.group_idx
                            && chunk != 0
                            && chunk.is_multiple_of(unit)
                            && group.block_size != 0
                            && (group.block_size as usize).is_multiple_of(chunk)
                    })
                    .count()
                    == 1
            })
    }

    /// Interior restore needs hash-sized attention chunks and whole checkpoints.
    pub(in crate::kv_index) fn supports_partial_store_restore(&self, access: &PoolAccess) -> bool {
        self.groups
            .iter()
            .any(|group| group.kind == GroupRule::Checkpoint)
            && access.groups.iter().all(|layout| {
                self.groups.iter().any(|group| {
                    group.group_idx == layout.group_idx
                        && match group.kind {
                            GroupRule::FullAttention => {
                                layout.chunk_tokens as usize == self.keys.block_size()
                            }
                            GroupRule::Checkpoint => layout.chunk_tokens == group.block_size,
                            _ => false,
                        }
                })
            })
    }

    pub(in crate::kv_index) fn append_pool_matches(
        &self,
        mut local: Vec<TierMatch>,
        (mut pool, proofs): (MatchLookup, Vec<PlacementEvidence>),
        worker_layout: WorkerLayoutGrant,
        cache: &mut RequestHashCache<'_>,
    ) -> MatchLookup {
        if pool.hits.is_empty() {
            return local.into();
        }
        let local_only = Some(local.clone());
        local.append(&mut pool.hits);
        if let Some(evidence) = &mut cache.placement {
            evidence.extend(
                proofs
                    .into_iter()
                    .map(|proof| proof.with_pool_grant(self.target.clone(), worker_layout.clone())),
            );
        }
        MatchLookup {
            hits: local,
            local_only,
            ..pool
        }
    }

    /// Project Store objects to verified restore endpoints for each cache group.
    pub(in crate::kv_index) fn pool_matches<'a>(
        self: &Arc<Self>,
        tokens: &'a [u32],
        block_size: u32,
        namespace: Option<&str>,
        cache: &mut RequestHashCache<'a>,
    ) -> (MatchLookup, Vec<PlacementEvidence>) {
        let cap = self.reusable_prompt_cap(tokens.len());
        let unit = self.keys.block_size();
        if !cache.allow_pool
            || self.pool_access.is_empty()
            || block_size == 0
            || unit == 0
            || cap < block_size as usize
        {
            return (MatchLookup::default(), Vec::new());
        }
        if self
            .binding
            .as_ref()
            .is_some_and(|lease| !lease.is_active())
        {
            return (MatchLookup::default(), Vec::new());
        }
        let Some(adapter) = namespace.map_or(Some(None), |name| {
            self.adapter_path(name).map(|path| Some((name, path)))
        }) else {
            return (MatchLookup::default(), Vec::new());
        };
        let mut matches = MatchLookup::default();
        let mut proofs = Vec::new();
        for source in self
            .pool_access
            .iter()
            .filter(|pool| pool.namespace.as_deref() == namespace)
        {
            if source.control.generation() == 0 {
                continue;
            }
            let Some((key_count, pool)) = cache.pool_pages(tokens, self, adapter, source) else {
                continue;
            };
            // Cache token endpoints, including misses. Rank leases and proofs stay local.
            let project = |tier, fine_grained: bool| {
                let pages = self
                    .groups
                    .iter()
                    .map(|group| {
                        let (position, layout) = source
                            .access
                            .groups
                            .iter()
                            .enumerate()
                            .find(|(_, layout)| layout.group_idx == group.group_idx)
                            .expect("validated Mooncake cache group");
                        let chunks = &pool.chunks[position];
                        let chunk = layout.chunk_tokens as usize / unit;
                        let stride = group.block_size as usize / unit;
                        let mut tail = vec![TierBits::default(); key_count];
                        let readable = |offset: usize| {
                            chunks.get(offset - 1).is_some_and(|bits| {
                                bits.contains(tier)
                                    || (tier == StorageTier::Disk
                                        && source.access.allow_mixed_media
                                        && bits.contains(StorageTier::External))
                            })
                        };
                        // The restore rules consume the shape of this tier's
                        // coverage. The selected Store tier is priced separately.
                        if fine_grained && group.kind == GroupRule::Checkpoint {
                            // A checkpoint proves its exact hash boundary only.
                            for offset in (1..=key_count).filter(|&offset| readable(offset)) {
                                tail[offset - 1].add(StorageTier::HostPinned);
                            }
                        } else {
                            let limit = if fine_grained {
                                key_count
                            } else {
                                key_count / stride * stride
                            };
                            for start in (0..limit).step_by(stride) {
                                let block_end = start + stride;
                                for offset in (start + chunk..=block_end.min(limit))
                                    .step_by(chunk)
                                    .take_while(|&offset| readable(offset))
                                {
                                    if fine_grained || offset == block_end {
                                        tail[offset - 1].add(StorageTier::HostPinned);
                                    }
                                }
                            }
                        }
                        PageTiers {
                            prefix_len: 0,
                            prefix: TierBits::default(),
                            tail: Cow::Owned(tail),
                        }
                    })
                    .collect::<Vec<_>>();
                self.credit_for_pages(&pages, cap, self.replay_tokens).0
            };
            let ends = if let Some((_, ends)) = pool
                .endpoints
                .iter()
                .find(|(layout, _)| self.same_restore_layout(layout))
            {
                *ends
            } else {
                let fine_grained =
                    self.partial_hash_hits && self.supports_partial_store_restore(&source.access);
                let ends = [StorageTier::External, StorageTier::Disk]
                    .map(|tier| project(tier, fine_grained));
                pool.endpoints.push((self.clone(), ends));
                ends
            };
            let [ram_end, mut disk_end] = ends
                .map(|tokens| u32::try_from(tokens / u64::from(block_size)).unwrap_or_default());
            // A disk-assisted restore can use the same pool's RAM prefix.
            if source.access.allow_mixed_media && ram_end != 0 {
                if disk_end > ram_end {
                    matches
                        .store_disk_continuations
                        .push(StoreDiskContinuation { ram_end, disk_end });
                }
                disk_end = 0;
            }
            if ram_end != 0 || disk_end != 0 {
                proofs.push(PlacementEvidence::new(
                    pool.snapshot.clone(),
                    source.control.clone(),
                    self.binding.clone(),
                ));
                matches.hits.extend(
                    [
                        (StorageTier::External, ram_end),
                        (StorageTier::Disk, disk_end),
                    ]
                    .into_iter()
                    .filter(|&(_, end)| end != 0)
                    .map(|(tier, end)| TierMatch {
                        target: self.target.clone(),
                        tier,
                        segments: vec![(0, end)],
                    }),
                );
            }
        }
        (matches, proofs)
    }
}
