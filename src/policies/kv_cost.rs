//! Cost-model inputs shared by `kv_aware` scoring and `peer_fetch` planning.
//!
//! Kept apart so the planner does not import the policy that calls it.

use crate::kv_index::{RoutableTarget, StorageTier, StoreDiskContinuation, TierMatch};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadSample {
    pub active_prefill_tokens: u64,
    pub active_requests: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransferCredits {
    pub device: f64,
    pub host_pinned: f64,
    pub external: f64,
    pub disk: f64,
}

impl Default for TransferCredits {
    fn default() -> Self {
        Self {
            device: 1.0,
            host_pinned: 0.8,
            external: 0.6,
            disk: 0.3,
        }
    }
}

impl TransferCredits {
    fn for_tier(self, tier: StorageTier) -> f64 {
        match tier {
            StorageTier::Device => self.device,
            StorageTier::HostPinned => self.host_pinned,
            StorageTier::External => self.external,
            StorageTier::Disk => self.disk,
        }
    }

    pub(super) fn valid(self) -> bool {
        self.device == 1.0
            && [self.host_pinned, self.external, self.disk]
                .into_iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(&value))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostParams {
    pub router_temperature: f64,
    pub transfer_credits: TransferCredits,
    pub block_size: u32,
}

impl Default for CostParams {
    fn default() -> Self {
        Self {
            router_temperature: 0.0,
            transfer_credits: TransferCredits::default(),
            block_size: 16,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CandidateView<'a> {
    pub target: &'a RoutableTarget,
    pub matches: &'a [TierMatch],
    pub load: LoadSample,
    pub input_tokens: usize,
    /// Precomputed work for a batch or a mixed-media Store restore.
    pub prefill_tokens: Option<u64>,
}

/// Device prefix plus one external continuation, matching vLLM's two-segment
/// reuse rule. `credited_tokens` is in tokens and can be fractional because a
/// transfer penalty is a credit ratio; `predicted_cached_tokens` is the raw
/// prefix the engine would report as cached, before transfer costs.
pub(super) struct PrefixEstimate {
    pub(super) predicted_cached_tokens: u64,
    pub(super) credited_tokens: f64,
}

impl PrefixEstimate {
    pub(super) fn remaining_work(&self, input_tokens: usize) -> u64 {
        ((input_tokens as f64 - self.credited_tokens).max(0.0)).ceil() as u64
    }
}

pub(super) fn prefix_estimate(
    candidate: &CandidateView<'_>,
    params: &CostParams,
) -> PrefixEstimate {
    prefix_estimate_with(candidate, params, 0, &[])
}

/// [`prefix_estimate`] as if the candidate also held device blocks
/// `[0, extra_device_prefix)`.
pub(super) fn prefix_estimate_with_device_prefix(
    candidate: &CandidateView<'_>,
    params: &CostParams,
    extra_device_prefix: u32,
) -> PrefixEstimate {
    prefix_estimate_with(candidate, params, extra_device_prefix, &[])
}

/// [`prefix_estimate`] that also counts the Store's disk continuations.
pub(super) fn prefix_estimate_with_store(
    candidate: &CandidateView<'_>,
    params: &CostParams,
    store_disk_continuations: &[StoreDiskContinuation],
) -> PrefixEstimate {
    prefix_estimate_with(candidate, params, 0, store_disk_continuations)
}

fn prefix_estimate_with(
    candidate: &CandidateView<'_>,
    params: &CostParams,
    extra_device_prefix: u32,
    store_disk_continuations: &[StoreDiskContinuation],
) -> PrefixEstimate {
    let device_blocks = crate::kv_index::layout::full_attention_prefix(
        candidate
            .matches
            .iter()
            .filter(|hit| hit.tier == StorageTier::Device)
            .flat_map(|hit| hit.segments.iter().copied()),
    )
    .max(extra_device_prefix)
    // vLLM must recompute the last prompt token to obtain logits. Local
    // GPU prefix reuse is block-aligned, so never credit its final block
    // when that block ends at the prompt boundary.
    .min(
        candidate
            .input_tokens
            .saturating_sub(1)
            .checked_div(params.block_size as usize)
            .unwrap_or(0)
            .min(u32::MAX as usize) as u32,
    );

    let mut longest_continuation = 0_u32;
    let mut best_continuation = 0.0_f64;
    for hit in candidate
        .matches
        .iter()
        .filter(|hit| hit.tier != StorageTier::Device)
    {
        for &(start, end) in &hit.segments {
            if start <= device_blocks && device_blocks < end {
                let blocks = end - device_blocks;
                let credit = params.transfer_credits.for_tier(hit.tier);
                // Observation measures the longest raw prefix, while the
                // scorer keeps the maximum transfer-adjusted credit.
                longest_continuation = longest_continuation.max(blocks);
                best_continuation = best_continuation.max(f64::from(blocks) * credit);
            }
        }
    }
    for continuation in store_disk_continuations {
        let (blocks, credit) = continuation.after_device(
            device_blocks,
            params.transfer_credits.external,
            params.transfer_credits.disk,
        );
        longest_continuation = longest_continuation.max(blocks);
        best_continuation = best_continuation.max(credit);
    }

    let credited_blocks = f64::from(device_blocks) + best_continuation;
    let block_size = u64::from(params.block_size);
    let raw_blocks = u64::from(device_blocks) + u64::from(longest_continuation);
    PrefixEstimate {
        // Engine usage counts local and external hits before applying transfer costs.
        predicted_cached_tokens: (raw_blocks * block_size).min(candidate.input_tokens as u64),
        // External reuse may have a different alignment, but it cannot
        // eliminate the last-token logits work either.
        credited_tokens: (credited_blocks * f64::from(params.block_size))
            .min(candidate.input_tokens.saturating_sub(1) as f64),
    }
}

pub(super) fn request_prefill_tokens(candidate: &CandidateView<'_>, params: &CostParams) -> u64 {
    request_prefill_tokens_with_device_prefix(candidate, params, 0)
}

/// [`request_prefill_tokens`] as if the candidate also held device blocks
/// `[0, extra_device_prefix)`.
pub(super) fn request_prefill_tokens_with_device_prefix(
    candidate: &CandidateView<'_>,
    params: &CostParams,
    extra_device_prefix: u32,
) -> u64 {
    if let Some(tokens) = candidate.prefill_tokens {
        return tokens;
    }
    // Round remaining work up: a fractional transfer credit never erases a
    // whole token of compute that was not fully credited.
    prefix_estimate_with_device_prefix(candidate, params, extra_device_prefix)
        .remaining_work(candidate.input_tokens)
}
