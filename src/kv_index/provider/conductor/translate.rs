//! Translate a Conductor answer into router tier matches.
//!
//! Conductor reports, per instance and per data-parallel rank, four cumulative
//! ceilings in tokens: `device <= cpu_local <= cpu_share <= disk`. The router
//! scores `[start, end)` block intervals per tier, so this module turns
//! cumulative ceilings into disjoint segments and rejects any answer whose
//! invariants do not hold.
//!
//! Two rules are load-bearing:
//!
//! * **Per rank, never the aggregate.** The top-level `device`/`cpu_share`/…
//!   fields are the maximum over ranks. Crediting them to a specific rank hands
//!   one rank's residency to another, which under DP>1 means every non-zero
//!   rank loses its credit while rank 0 inherits someone else's prefix.
//! * **Reject, do not repair.** A response that breaks `d <= l <= s <= k`, or
//!   claims more tokens than the prompt holds, is dropped whole. Clamping it
//!   would silently credit a boundary the engine cannot restore from.

use std::fmt;

use super::protocol::{InstanceHit, RankHit};
use crate::kv_index::{RoutableTarget, StorageTier, TierMatch};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslateError {
    /// A ceiling is negative or the rank is not addressable.
    OutOfRange { instance: String, rank: i64 },
    /// `device <= cpu_local <= cpu_share <= disk` does not hold.
    NonMonotonic {
        instance: String,
        rank: Option<i64>,
        ceilings: [i64; 4],
    },
    /// A ceiling exceeds the number of tokens the request actually has.
    BeyondPrompt {
        instance: String,
        rank: Option<i64>,
        disk: i64,
        prompt_tokens: usize,
    },
    /// `dp[rank]` disagrees with `rank_matches[rank].device`.
    DpDisagrees {
        instance: String,
        rank: i64,
        dp: i64,
        device: i64,
    },
}

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { instance, rank } => {
                write!(f, "{instance}: rank {rank} is not addressable")
            }
            Self::NonMonotonic {
                instance,
                rank,
                ceilings,
            } => write!(
                f,
                "{instance}{}: ceilings {:?} are not monotonic",
                rank.map(|rank| format!(" rank {rank}")).unwrap_or_default(),
                ceilings
            ),
            Self::BeyondPrompt {
                instance,
                rank,
                disk,
                prompt_tokens,
            } => write!(
                f,
                "{instance}{}: disk {disk} exceeds the {prompt_tokens}-token prompt",
                rank.map(|rank| format!(" rank {rank}")).unwrap_or_default()
            ),
            Self::DpDisagrees {
                instance,
                rank,
                dp,
                device,
            } => write!(
                f,
                "{instance} rank {rank}: dp says {dp} device tokens, rank_matches says {device}"
            ),
        }
    }
}

/// Turn one instance's answer into tier matches for its data-parallel ranks.
///
/// `prompt_tokens` is the length of the request as submitted. Conductor clamps
/// its ceilings to that length, so anything longer is a contract violation.
pub fn translate(
    instance_id: &str,
    hit: &InstanceHit,
    block_size: u32,
    prompt_tokens: usize,
) -> Result<Vec<TierMatch>, TranslateError> {
    if block_size == 0 {
        return Ok(Vec::new());
    }
    // Validate the aggregate ceiling pair too: it is what an operator sees in
    // the response, and a broken aggregate means the ranks below it are not
    // trustworthy either.
    check_ceilings(
        instance_id,
        None,
        &hit.aggregate().ceilings(),
        prompt_tokens,
    )?;

    let mut out = Vec::new();
    for (rank, rank_hit) in &hit.rank_matches {
        let Ok(dp_rank) = u32::try_from(*rank) else {
            return Err(TranslateError::OutOfRange {
                instance: instance_id.to_string(),
                rank: *rank,
            });
        };
        let ceilings = rank_hit.ceilings();
        check_ceilings(instance_id, Some(*rank), &ceilings, prompt_tokens)?;
        if let Some(dp) = hit.dp.get(rank) {
            if *dp != rank_hit.device {
                return Err(TranslateError::DpDisagrees {
                    instance: instance_id.to_string(),
                    rank: *rank,
                    dp: *dp,
                    device: rank_hit.device,
                });
            }
        }
        let target = RoutableTarget {
            instance_id: std::sync::Arc::from(instance_id),
            dp_rank,
        };
        segments(&target, rank_hit, block_size, &mut out);
    }
    Ok(out)
}

fn check_ceilings(
    instance: &str,
    rank: Option<i64>,
    ceilings: &[i64; 4],
    prompt_tokens: usize,
) -> Result<(), TranslateError> {
    if ceilings.iter().any(|value| *value < 0) {
        return Err(TranslateError::OutOfRange {
            instance: instance.to_string(),
            rank: rank.unwrap_or(-1),
        });
    }
    if ceilings.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(TranslateError::NonMonotonic {
            instance: instance.to_string(),
            rank,
            ceilings: *ceilings,
        });
    }
    if ceilings[3] > prompt_tokens as i64 {
        return Err(TranslateError::BeyondPrompt {
            instance: instance.to_string(),
            rank,
            disk: ceilings[3],
            prompt_tokens,
        });
    }
    Ok(())
}

/// Split cumulative ceilings into disjoint maximal segments, one per non-empty
/// tier. Boundaries are floored to whole blocks because that is what the engine
/// can restore (`hit_tokens -= hit_tokens % block_size`).
fn segments(target: &RoutableTarget, hit: &RankHit, block_size: u32, out: &mut Vec<TierMatch>) {
    let bounds = [
        StorageTier::Device,
        StorageTier::HostPinned,
        StorageTier::External,
        StorageTier::Disk,
    ];
    let ceilings = hit.ceilings();
    let mut previous = 0_u32;
    for (tier, tokens) in bounds.into_iter().zip(ceilings) {
        let end = blocks(tokens, block_size);
        let start = previous;
        previous = end.max(previous);
        if start < end {
            out.push(TierMatch {
                target: target.clone(),
                tier,
                segments: vec![(start, end)],
            });
        }
    }
}

fn blocks(tokens: i64, block_size: u32) -> u32 {
    let block_size = u64::from(block_size);
    if tokens <= 0 || block_size == 0 {
        return 0;
    }
    ((tokens as u64) / block_size).min(u64::from(u32::MAX)) as u32
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::RoutableTarget;
    use std::collections::BTreeMap;

    fn rank(device: i64, cpu_local: i64, cpu_share: i64, disk: i64) -> RankHit {
        RankHit {
            device,
            cpu_local,
            cpu_share,
            disk,
        }
    }

    fn hit(aggregate: RankHit, ranks: &[(i64, RankHit)]) -> InstanceHit {
        let mut rank_matches = BTreeMap::new();
        let mut dp = BTreeMap::new();
        for (rank_id, value) in ranks {
            rank_matches.insert(*rank_id, *value);
            dp.insert(*rank_id, value.device);
        }
        InstanceHit {
            longest_matched: aggregate.disk,
            dp,
            rank_matches,
            device: aggregate.device,
            cpu_local: aggregate.cpu_local,
            cpu_share: aggregate.cpu_share,
            disk: aggregate.disk,
        }
    }

    /// TC-001: cumulative ceilings become disjoint per-tier block intervals.
    #[test]
    fn cumulative_ceilings_become_disjoint_segments() {
        let value = hit(
            rank(512, 1024, 2048, 4096),
            &[(0, rank(512, 1024, 2048, 4096))],
        );
        let hits = translate("inst", &value, 128, 4096).unwrap();
        let shape: Vec<(StorageTier, Vec<(u32, u32)>)> = hits
            .iter()
            .map(|hit| (hit.tier, hit.segments.clone()))
            .collect();
        assert_eq!(
            shape,
            vec![
                (StorageTier::Device, vec![(0, 4)]),
                (StorageTier::HostPinned, vec![(4, 8)]),
                (StorageTier::External, vec![(8, 16)]),
                (StorageTier::Disk, vec![(16, 32)]),
            ]
        );
    }

    /// TC-002: a prompt that is not a whole number of blocks floors every
    /// ceiling, so the last block is not credited.
    #[test]
    fn ceilings_floor_to_whole_blocks() {
        // 1000 tokens, block 128 => 7 blocks. Ceilings chosen to sit inside
        // block 7 so the floor is observable.
        let value = hit(
            rank(512, 768, 1000, 1000),
            &[(0, rank(512, 768, 1000, 1000))],
        );
        let hits = translate("inst", &value, 128, 1000).unwrap();
        let shape: Vec<(StorageTier, Vec<(u32, u32)>)> = hits
            .iter()
            .map(|hit| (hit.tier, hit.segments.clone()))
            .collect();
        assert_eq!(
            shape,
            vec![
                (StorageTier::Device, vec![(0, 4)]),
                (StorageTier::HostPinned, vec![(4, 6)]),
                (StorageTier::External, vec![(6, 7)]),
                // disk also floors to 7 blocks, so it has no segment left.
            ]
        );
    }

    /// TC-003: each rank is credited from its own ceilings. Using the aggregate
    /// would give rank 1 rank 0's 512 tokens.
    #[test]
    fn each_rank_is_credited_from_its_own_ceilings() {
        let value = hit(
            rank(1024, 1024, 1024, 1024),
            &[
                (0, rank(512, 512, 512, 512)),
                (1, rank(1024, 1024, 1024, 1024)),
            ],
        );
        let hits = translate("inst", &value, 128, 1024).unwrap();
        let by_rank: BTreeMap<u32, u32> = hits
            .iter()
            .filter(|hit| hit.tier == StorageTier::Device)
            .map(|hit| (hit.target.dp_rank, hit.segments[0].1))
            .collect();
        assert_eq!(by_rank.get(&0), Some(&4));
        assert_eq!(by_rank.get(&1), Some(&8));
    }

    /// TC-004: every violated invariant drops the whole instance.
    #[test]
    fn broken_invariants_are_rejected_rather_than_repaired() {
        // d > l
        let non_monotonic = hit(
            rank(2048, 1024, 2048, 4096),
            &[(0, rank(2048, 1024, 2048, 4096))],
        );
        assert!(matches!(
            translate("inst", &non_monotonic, 128, 4096),
            Err(TranslateError::NonMonotonic { .. })
        ));

        // disk beyond the prompt
        let beyond = hit(rank(0, 0, 0, 4096), &[(0, rank(0, 0, 0, 4096))]);
        assert!(matches!(
            translate("inst", &beyond, 128, 1000),
            Err(TranslateError::BeyondPrompt { .. })
        ));

        // dp disagrees with the per-rank device ceiling
        let mut disagree = hit(rank(512, 512, 512, 512), &[(0, rank(512, 512, 512, 512))]);
        disagree.dp.insert(0, 1024);
        assert!(matches!(
            translate("inst", &disagree, 128, 1024),
            Err(TranslateError::DpDisagrees { .. })
        ));

        // a negative rank is not addressable
        let negative = hit(rank(0, 0, 0, 0), &[(-1, rank(0, 0, 0, 0))]);
        assert!(matches!(
            translate("inst", &negative, 128, 1024),
            Err(TranslateError::OutOfRange { .. })
        ));
    }

    /// A per-rank inconsistency rejects the instance, not just that rank: once
    /// one rank's numbers are known to be wrong, the others are unverifiable.
    #[test]
    fn one_broken_rank_drops_the_whole_instance() {
        let value = hit(
            rank(0, 0, 0, 1024),
            &[(0, rank(0, 0, 0, 512)), (1, rank(512, 0, 0, 0))],
        );
        assert!(matches!(
            translate("inst", &value, 128, 1024),
            Err(TranslateError::NonMonotonic { .. })
        ));
    }

    /// An all-zero answer is a valid miss, not an error: Conductor lists every
    /// registered instance, including the ones holding nothing.
    #[test]
    fn a_zero_answer_is_an_empty_match() {
        let value = hit(rank(0, 0, 0, 0), &[(0, rank(0, 0, 0, 0))]);
        assert!(translate("inst", &value, 128, 1024).unwrap().is_empty());
    }

    #[test]
    fn targets_carry_the_instance_and_rank() {
        let value = hit(rank(512, 512, 512, 512), &[(3, rank(512, 512, 512, 512))]);
        let hits = translate("inst-x", &value, 128, 512).unwrap();
        assert_eq!(
            hits[0].target,
            RoutableTarget {
                instance_id: std::sync::Arc::from("inst-x"),
                dp_rank: 3,
            }
        );
    }
}
