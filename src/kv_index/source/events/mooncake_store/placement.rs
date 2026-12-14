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

/// RAM and disk coverage proved together by one Store pool snapshot.
#[derive(Clone, Default)]
pub(crate) struct StoreDiskContinuation {
    pub(crate) ram_end: u32,
    pub(crate) disk_end: u32,
    pub(crate) ram_tail: Option<Arc<[(u32, u32)]>>,
}

impl StoreDiskContinuation {
    pub(crate) fn after_device(
        &self,
        device_blocks: u32,
        ram_credit: f64,
        disk_credit: f64,
    ) -> (u32, f64) {
        let remaining = self.disk_end.saturating_sub(device_blocks);
        let ram_blocks = self.ram_end.saturating_sub(device_blocks)
            + self
                .ram_tail
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|&(start, end)| end.saturating_sub(start.max(device_blocks)))
                .sum::<u32>();
        let disk_blocks = remaining.saturating_sub(ram_blocks);
        (
            remaining,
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
            || self.pool_access.is_none()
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
        let pool_access = self
            .pool_access
            .as_ref()
            .expect("Store access is enabled")
            .read();
        for source in pool_access
            .iter()
            .filter(|pool| pool.namespace.as_deref() == namespace)
        {
            if source.control.generation() == 0 {
                continue;
            }
            let Some((key_count, pool)) = cache.pool_pages(tokens, self, adapter, source) else {
                continue;
            };
            // Cache the restore plan, including misses. Rank leases and proofs stay local.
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
            let restore = if let Some((_, _, plan)) = pool
                .endpoints
                .iter()
                .find(|(layout, unit, _)| *unit == block_size && self.same_restore_layout(layout))
            {
                plan.clone()
            } else {
                let fine_grained =
                    self.partial_hash_hits && self.supports_partial_store_restore(&source.access);
                let [ram_end, disk_end] = [StorageTier::External, StorageTier::Disk].map(|tier| {
                    u32::try_from(project(tier, fine_grained) / u64::from(block_size))
                        .unwrap_or_default()
                });
                let plan = StoreDiskContinuation {
                    ram_end,
                    disk_end,
                    ram_tail: self.store_ram_tail(
                        &source.access,
                        &pool.chunks,
                        block_size,
                        ram_end,
                        disk_end,
                    ),
                };
                pool.endpoints
                    .push((self.clone(), block_size, plan.clone()));
                plan
            };
            let StoreDiskContinuation {
                ram_end,
                mut disk_end,
                ref ram_tail,
            } = restore;
            if ram_end != 0 || disk_end != 0 {
                proofs.push(PlacementEvidence::new(
                    pool.snapshot.clone(),
                    source.control.clone(),
                    self.binding.clone(),
                ));
                let mut ram = (ram_end != 0)
                    .then_some((0, ram_end))
                    .into_iter()
                    .collect::<Vec<_>>();
                ram.extend_from_slice(ram_tail.as_deref().unwrap_or_default());
                if !ram.is_empty() {
                    matches.hits.push(TierMatch {
                        target: self.target.clone(),
                        tier: StorageTier::External,
                        segments: ram,
                    });
                    if source.access.allow_mixed_media {
                        if disk_end > ram_end {
                            matches.store_disk_continuations.push(restore);
                        }
                        disk_end = 0;
                    }
                }
                if disk_end != 0 {
                    matches.hits.push(TierMatch {
                        target: self.target.clone(),
                        tier: StorageTier::Disk,
                        segments: vec![(0, disk_end)],
                    });
                }
            }
        }
        (matches, proofs)
    }

    /// Dense attention reads every chunk inside the verified prefix. A score
    /// block is RAM-only when all its overlapping chunks in all groups are RAM.
    fn store_ram_tail(
        &self,
        access: &PoolAccess,
        chunks: &[PageTiers<'_>],
        block_size: u32,
        ram_end: u32,
        disk_end: u32,
    ) -> Option<Arc<[(u32, u32)]>> {
        if !access.allow_mixed_media
            || disk_end <= ram_end
            || !self.groups.iter().all(|group| {
                matches!(
                    group.kind,
                    GroupRule::FullAttention | GroupRule::CompressedFullAttention { .. }
                )
            })
        {
            return None;
        }
        let block = u64::from(block_size);
        let tail_start = u64::from(ram_end) * block;
        let tail_end = u64::from(disk_end) * block;
        let mut ram = vec![true; (disk_end - ram_end) as usize];
        for (group, chunks) in access.groups.iter().zip(chunks) {
            let chunk = u64::from(group.chunk_tokens);
            for position in tail_start / chunk..tail_end.div_ceil(chunk) {
                let end = (position + 1) * chunk;
                let hash = (end / self.keys.block_size() as u64 - 1) as usize;
                if !chunks
                    .get(hash)
                    .is_some_and(|bits| bits.contains(StorageTier::External))
                {
                    let start = ((end - chunk) / block).max(u64::from(ram_end));
                    let end = end.div_ceil(block).min(u64::from(disk_end));
                    ram[(start - u64::from(ram_end)) as usize..(end - u64::from(ram_end)) as usize]
                        .fill(false);
                }
            }
        }
        let mut runs = Vec::new();
        let mut start = None;
        for (i, ram) in ram.into_iter().chain([false]).enumerate() {
            let position = ram_end + i as u32;
            if ram {
                start.get_or_insert(position);
            } else if let Some(start) = start.take() {
                runs.push((start, position));
            }
        }
        (!runs.is_empty()).then(|| runs.into())
    }
}
