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

#[derive(Default)]
pub(in crate::kv_index) struct PoolObservation {
    pub matches: MatchLookup,
    pub proofs: Vec<PlacementEvidence>,
    pub complete: bool,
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
        if pool.hits.is_empty() && proofs.is_empty() {
            return local.into();
        }
        // A proved Store miss can also expire independently of local hits.
        let local_hit_count = Some(local.len());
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
            local_hit_count,
            ..pool
        }
    }

    /// Project Store objects to verified restore endpoints for each cache group.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(in crate::kv_index) fn pool_matches<'a>(
        self: &Arc<Self>,
        tokens: &'a [u32],
        block_size: u32,
        namespace: Option<&str>,
        cache: &mut RequestHashCache<'a>,
    ) -> (MatchLookup, Vec<PlacementEvidence>) {
        let pool = self.query_pool(tokens, block_size, namespace, cache);
        (pool.matches, pool.proofs)
    }

    pub(in crate::kv_index) fn query_pool<'a>(
        self: &Arc<Self>,
        tokens: &'a [u32],
        block_size: u32,
        namespace: Option<&str>,
        cache: &mut RequestHashCache<'a>,
    ) -> PoolObservation {
        let Some(pool_access) = self.pool_access.as_ref().filter(|_| cache.allow_pool) else {
            return PoolObservation::default();
        };
        let cap = self.reusable_prompt_cap(tokens.len());
        let unit = self.keys.block_size();
        if block_size == 0 || unit == 0 || cap < block_size as usize {
            return PoolObservation::default();
        }
        if self
            .binding
            .as_ref()
            .is_some_and(|lease| !lease.is_active())
        {
            return PoolObservation::default();
        }
        let Some(adapter) = namespace.map_or(Some(None), |name| {
            self.adapter_path(name).map(|path| Some((name, path)))
        }) else {
            return PoolObservation::default();
        };
        let mut matches = MatchLookup::default();
        let mut proofs = Vec::new();
        let track_misses = cache.track_misses;
        let mut complete = true;
        let mut queried = false;
        let pool_access = pool_access.read();
        for source in pool_access
            .iter()
            .filter(|pool| pool.namespace.as_deref() == namespace)
        {
            if source.control.generation() == 0 {
                complete = false;
                continue;
            }
            let Some((key_count, pool)) = cache.pool_pages(tokens, self, adapter, source) else {
                complete = false;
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
                // The Store coordinator does not pass the request length to
                // draft managers. Keep checking the window at the hit.
                self.credit_for_pages(&pages, cap, self.replay_tokens, None)
                    .0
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
            queried = true;
            let has_hit = ram_end != 0 || disk_end != 0;
            if has_hit || track_misses {
                proofs.push(PlacementEvidence::new(
                    pool.snapshot.clone(),
                    source.control.clone(),
                    self.binding.clone(),
                    has_hit,
                ));
            }
            if has_hit {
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
        PoolObservation {
            matches,
            proofs,
            complete: complete && queried,
        }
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
        let size = u64::from(block_size);
        let unit = self.keys.block_size() as u64;
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for block in ram_end..disk_end {
            let start = u64::from(block) * size;
            let ram = access.groups.iter().zip(chunks).all(|(group, chunks)| {
                let chunk = u64::from(group.chunk_tokens);
                let end = (start + size).div_ceil(chunk);
                (start / chunk + 1..=end).all(|position| {
                    let hash = (position * chunk / unit - 1) as usize;
                    chunks
                        .get(hash)
                        .is_some_and(|bits| bits.contains(StorageTier::External))
                })
            });
            if ram {
                if let Some(run) = runs.last_mut().filter(|run| run.1 == block) {
                    run.1 += 1;
                } else {
                    runs.push((block, block + 1));
                }
            }
        }
        (!runs.is_empty()).then(|| runs.into())
    }
}
