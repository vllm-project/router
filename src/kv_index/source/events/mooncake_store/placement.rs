//! Verify Store object layouts and project their residency into routing matches.

use std::borrow::Cow;

use crate::kv_index::layout::{full_attention_matches, GroupRule, PoolAccess};
use crate::kv_index::routing_provider::WorkerLayoutGrant;
use crate::kv_index::source::binding::PlacementSnapshot;
use crate::kv_index::storage::{PageQuery, PageTiers};
use crate::kv_index::types::TierBits;
use crate::kv_index::{PlacementEvidence, RequestHashCache, SourceBinding, StorageTier, TierMatch};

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
        local: &mut Vec<TierMatch>,
        (hits, proofs): (Vec<TierMatch>, Vec<PlacementEvidence>),
        worker_layout: WorkerLayoutGrant,
        cache: &mut RequestHashCache<'_>,
    ) {
        if !hits.is_empty() {
            cache.local_only = Some(local.clone());
            local.extend(hits);
            if let Some(evidence) = &mut cache.placement {
                evidence.extend(
                    proofs
                        .into_iter()
                        .map(|proof| proof.with_worker_layout(worker_layout.clone())),
                );
            }
        }
    }

    /// Project Store objects to verified restore endpoints for each cache group.
    pub(in crate::kv_index) fn pool_matches<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        namespace: Option<&str>,
        cache: &mut RequestHashCache<'a>,
    ) -> (Vec<TierMatch>, Vec<PlacementEvidence>) {
        let cap = self.reusable_prompt_cap(tokens.len());
        let unit = self.keys.block_size();
        if !cache.allow_pool
            || self.pool_access.is_empty()
            || block_size == 0
            || unit == 0
            || cap < block_size as usize
        {
            return (Vec::new(), Vec::new());
        }
        if self
            .binding
            .as_ref()
            .is_some_and(|lease| !lease.is_active())
        {
            return (Vec::new(), Vec::new());
        }
        let Some(adapter) = namespace.map_or(Some(None), |name| {
            self.adapter_path(name).map(|path| Some((name, path)))
        }) else {
            return (Vec::new(), Vec::new());
        };
        let mut hits = Vec::new();
        let mut proofs = Vec::new();
        for source in self
            .pool_access
            .iter()
            .filter(|pool| pool.namespace.as_deref() == namespace)
        {
            if source.control.generation() == 0 {
                continue;
            }
            let queries = self.groups.iter().map(|group| PageQuery {
                group: group.group_idx,
                stop_at_gap: false,
            });
            let (keys, evidence) =
                cache.pages(tokens, &self.keys, adapter, &self.index, queries.clone());
            let Some((chunks, snapshot)) = self
                .index
                .with_source_snapshot(&source.owner.target(), |view| {
                    let state = view.stream(&source.owner)?;
                    if !state.visible() {
                        return None;
                    }
                    Some((
                        view.hash_page_runs(&source.owner, namespace, keys, evidence, queries),
                        PlacementSnapshot::new(view.source_version(), state.reset_generation),
                    ))
                })
                .flatten()
            else {
                continue;
            };
            let fine_grained =
                self.partial_hash_hits && self.supports_partial_store_restore(&source.access);
            let mut pool_hits = Vec::new();
            // Compare a RAM-only restore with a disk-assisted restore. A pool
            // page in RAM can satisfy a chunk in either plan.
            for tier in [StorageTier::External, StorageTier::Disk] {
                let pages = self
                    .groups
                    .iter()
                    .zip(&chunks)
                    .map(|(group, chunks)| {
                        let layout = source
                            .access
                            .groups
                            .iter()
                            .find(|layout| layout.group_idx == group.group_idx)
                            .expect("validated Mooncake cache group");
                        let chunk = layout.chunk_tokens as usize / unit;
                        let stride = group.block_size as usize / unit;
                        let mut tail = vec![TierBits::default(); keys.len()];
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
                            for offset in (1..=keys.len()).filter(|&offset| readable(offset)) {
                                tail[offset - 1].add(StorageTier::HostPinned);
                            }
                        } else {
                            let limit = if fine_grained {
                                keys.len()
                            } else {
                                keys.len() / stride * stride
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
                if self.plain_attention_match() {
                    let mut matches = full_attention_matches(
                        &self.target,
                        &self.groups[0],
                        pages.into_iter().next().unwrap(),
                        unit,
                        block_size,
                        cap as u64,
                    );
                    // Mooncake independently finds a Store prefix before
                    // deducting already-computed local GPU tokens.
                    for hit in &mut matches {
                        hit.tier = tier;
                        hit.segments.retain(|&(start, _)| start == 0);
                    }
                    matches.retain(|hit| !hit.segments.is_empty());
                    pool_hits.extend(matches);
                } else {
                    let (tokens, _) = self.credit_for_pages(&pages, cap, self.replay_tokens);
                    let Ok(blocks) = u32::try_from(tokens / u64::from(block_size)) else {
                        continue;
                    };
                    if blocks != 0 {
                        pool_hits.push(TierMatch {
                            target: self.target.clone(),
                            tier,
                            segments: vec![(0, blocks)],
                        });
                    }
                }
            }
            // A disk-assisted candidate that adds no coverage has
            // the same restore as an existing RAM-only candidate.
            if source.access.allow_mixed_media && pool_hits.len() == 2 {
                let (ram, disk) = pool_hits.split_at_mut(1);
                if ram[0].tier == StorageTier::External && disk[0].tier == StorageTier::Disk {
                    disk[0].segments.retain(|&(start, end)| {
                        !ram[0].segments.iter().any(|&(a, b)| a <= start && end <= b)
                    });
                    if disk[0].segments.is_empty() {
                        pool_hits.pop();
                    }
                }
            }
            if !pool_hits.is_empty() {
                proofs.push(PlacementEvidence::new(
                    self.target.clone(),
                    snapshot,
                    source.control.clone(),
                    self.binding.clone(),
                ));
                hits.extend(pool_hits);
            }
        }
        (hits, proofs)
    }
}
