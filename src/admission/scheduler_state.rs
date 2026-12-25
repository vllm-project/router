//! Internal state shared by Program scheduling decision modules.
//!
//! All values in this module are protected by the Admission mutex.
//! They are decision facts, not an additional Program lifecycle state machine.

use super::lineage::ProgramLineage;
use super::output_length::PendingOutputPrediction;
use super::prediction_profile::PredictionProfileStore;
use super::return_time::PendingReturnPrediction;
use super::{
    ContextTokens, ProgramRef, ProgramRuntime, ProgramSchedulerConfig, ProgramTarget,
    ProgressTtlFactors, TokenizerFingerprint,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Cause of the most recently committed pause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProgramPauseReason {
    TtlExpired,
    CapacityRepair,
    MaxSegmentYield,
    RequestFailed,
    RequestCancelled,
}

impl ProgramPauseReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::TtlExpired => "ttl_expired",
            Self::CapacityRepair => "capacity_repair",
            Self::MaxSegmentYield => "max_segment_yield",
            Self::RequestFailed => "request_failed",
            Self::RequestCancelled => "request_cancelled",
        }
    }
}

/// Scheduling facts associated with one exact live Program generation.
#[derive(Debug, Clone)]
pub(crate) struct ProgramDecisionState {
    pub(crate) placement_key: String,
    pub(crate) placement_hash_key: String,
    pub(crate) task_id: Option<String>,
    pub(crate) session_id: Option<String>,
    pub(crate) agent_id: Option<String>,
    pub(crate) parent_program_id: Option<String>,
    pub(crate) blocks_parent: bool,
    pub(crate) expected_resume: bool,
    pub(crate) agent_role: Option<String>,
    pub(crate) spawn_reason: Option<String>,
    pub(crate) workflow_profile_id: Option<String>,
    pub(crate) profile_version: Option<String>,
    pub(crate) step_id: u64,
    pub(crate) home_target: Option<String>,
    pub(crate) last_target: Option<String>,
    /// Input-token demand currently reserved in the rank ledger and its provenance.
    pub(crate) context: ContextTokens,
    pub(crate) output_token_reservation: Option<usize>,
    /// Per-attempt private-token reservations for currently in-flight
    /// dispatched requests of this Program (native-visible on the backend).
    pub(crate) in_flight_private_tokens: HashMap<u64, f64>,
    /// Monotonic counter incremented on every `claim_dispatch` for this Program.
    pub(crate) dispatch_seq: u64,
    /// Bounded history of `(dispatch_seq, dispatched_at)` recorded on every
    /// `claim_dispatch`, used to determine whether the first post-checkpoint
    /// dispatch happened before or after a backend sample's `observed_at`.
    pub(crate) dispatch_history: VecDeque<(u64, Instant)>,
    pub(crate) context_shrink_observations: u8,
    pub(crate) completed_requests: usize,
    pub(crate) segment_served_rounds: usize,
    pub(crate) rounds_since_activation: usize,
    pub(crate) ttl_pause_sampled_segment_rounds: usize,
    pub(crate) rounds_since_ttl_pause: usize,
    pub(crate) segment_started_at: Option<Instant>,
    pub(crate) last_context_tokens: Option<usize>,
    pub(crate) last_completion_tokens: usize,
    pub(crate) shared_prefix_tokens: usize,
    pub(crate) shared_prefix_observed: bool,
    pub(crate) shared_prefix_freshness_anchor_at: Instant,
    pub(crate) shared_prefix_fresh_until: Option<Instant>,
    pub(crate) lifetime_generated_tokens: usize,
    pub(crate) last_request_finished_at: Option<Instant>,
    pub(crate) last_cache_miss_impact_seconds: f64,
    pub(crate) last_applied_acting_ttl: Duration,
    pub(crate) acting_since: Option<Instant>,
    pub(crate) ttl_deadline: Option<Instant>,
    pub(crate) queued_at: Option<Instant>,
    pub(crate) force_resume_deadline: Option<Instant>,
    pub(crate) force_resume_timeout: Option<Duration>,
    pub(crate) force_resume_active_remaining_rounds: f64,
    pub(crate) force_resume_pool_remaining_rounds: f64,
    pub(crate) force_resume_request_throughput_per_second: f64,
    pub(crate) paused_at: Option<Instant>,
    pub(crate) last_pause_reason: Option<ProgramPauseReason>,
    pub(crate) pause_when_idle: bool,
    pub(crate) terminate_when_idle: bool,
    pub(crate) pending_return_prediction: Option<PendingReturnPrediction>,
    pub(crate) latest_output_prediction: Option<PendingOutputPrediction>,
    pub(crate) last_return_actual_seconds: Option<f64>,
    pub(crate) last_output_actual_tokens: Option<usize>,
}

impl ProgramDecisionState {
    pub(crate) fn new(
        placement_key: String,
        placement_hash_key: String,
        home_target: Option<String>,
        context: ContextTokens,
        now: Instant,
    ) -> Self {
        Self {
            placement_key,
            placement_hash_key,
            task_id: None,
            session_id: None,
            agent_id: None,
            parent_program_id: None,
            blocks_parent: false,
            expected_resume: true,
            agent_role: None,
            spawn_reason: None,
            workflow_profile_id: None,
            profile_version: None,
            step_id: 0,
            last_target: home_target.clone(),
            home_target,
            context,
            output_token_reservation: None,
            in_flight_private_tokens: HashMap::new(),
            dispatch_seq: 0,
            dispatch_history: VecDeque::new(),
            context_shrink_observations: 0,
            completed_requests: 0,
            segment_served_rounds: 0,
            rounds_since_activation: 0,
            ttl_pause_sampled_segment_rounds: 0,
            rounds_since_ttl_pause: 0,
            segment_started_at: None,
            last_context_tokens: None,
            last_completion_tokens: 0,
            shared_prefix_tokens: 0,
            shared_prefix_observed: false,
            shared_prefix_freshness_anchor_at: now,
            shared_prefix_fresh_until: None,
            lifetime_generated_tokens: 0,
            last_request_finished_at: None,
            last_cache_miss_impact_seconds: 0.0,
            last_applied_acting_ttl: Duration::ZERO,
            acting_since: None,
            ttl_deadline: None,
            queued_at: Some(now),
            force_resume_deadline: None,
            force_resume_timeout: None,
            force_resume_active_remaining_rounds: 0.0,
            force_resume_pool_remaining_rounds: 0.0,
            force_resume_request_throughput_per_second: 0.0,
            paused_at: Some(now),
            last_pause_reason: None,
            pause_when_idle: false,
            terminate_when_idle: false,
            pending_return_prediction: None,
            latest_output_prediction: None,
            last_return_actual_seconds: None,
            last_output_actual_tokens: None,
        }
    }

    pub(crate) fn dispatched_private_tokens(&self) -> f64 {
        self.in_flight_private_tokens
            .values()
            .copied()
            .fold(0.0_f64, f64::max)
    }

    pub(crate) fn record_dispatch(&mut self, seq: u64, at: Instant) {
        if self.dispatch_history.len() >= MAX_DISPATCH_HISTORY {
            self.dispatch_history.pop_front();
        }
        self.dispatch_history.push_back((seq, at));
    }

    pub(crate) fn first_dispatch_after(&self, checkpoint_dispatch_seq: u64) -> Option<Instant> {
        self.dispatch_history
            .iter()
            .find(|(seq, _)| *seq > checkpoint_dispatch_seq)
            .map(|(_, at)| *at)
    }

    pub(crate) fn private_tokens(&self, decode_buffer_tokens: usize) -> f64 {
        self.private_tokens_with_output(decode_buffer_tokens, None)
    }

    pub(crate) fn private_tokens_with_output(
        &self,
        decode_buffer_tokens: usize,
        expected_output_tokens: Option<usize>,
    ) -> f64 {
        self.context
            .tokens()
            .saturating_sub(self.shared_prefix_tokens)
            .saturating_add(
                expected_output_tokens
                    .or(self.output_token_reservation)
                    .unwrap_or(decode_buffer_tokens),
            ) as f64
    }

    /// Private KV footprint for an explicit request-scoped context estimate.
    ///
    /// Admission of a queued turn must charge that turn's own prompt, not the
    /// largest prompt of any later turn already retained behind it.
    pub(crate) fn private_tokens_from_context(
        &self,
        context_tokens: usize,
        decode_buffer_tokens: usize,
        expected_output_tokens: Option<usize>,
    ) -> f64 {
        context_tokens
            .saturating_sub(self.shared_prefix_tokens)
            .saturating_add(
                expected_output_tokens
                    .or(self.output_token_reservation)
                    .unwrap_or(decode_buffer_tokens),
            ) as f64
    }

    /// Update the ledger size while retaining the arrival's token provenance.
    pub(crate) fn set_context_tokens(&mut self, tokens: usize) {
        self.context.tokens = tokens;
        self.context_shrink_observations = 0;
    }

    /// Reconcile an Engine-observed context with the current ledger demand.
    ///
    /// Trusted prepared counts may replace an older estimate immediately when
    /// no other attempt of this Program can still grow the context. Estimated
    /// inputs and overlapping attempts keep the two-shrink-confirmation rule so
    /// a smaller observed count cannot undercount concurrent requests.
    pub(crate) fn observe_completed_context(
        &mut self,
        observed_context_tokens: usize,
        trusted_prepared: bool,
        context_is_quiescent: bool,
    ) {
        const SHRINK_CONFIRMATIONS: u8 = 2;
        if observed_context_tokens >= self.context.tokens()
            || (trusted_prepared && context_is_quiescent)
        {
            self.set_context_tokens(observed_context_tokens);
            return;
        }
        self.context_shrink_observations = self.context_shrink_observations.saturating_add(1);
        if self.context_shrink_observations >= SHRINK_CONFIRMATIONS {
            self.set_context_tokens(observed_context_tokens);
        }
    }
}

/// Bounded capacity for per-Program dispatch timestamps retained for
/// observation-epoch reconciliation.
pub(crate) const MAX_DISPATCH_HISTORY: usize = 64;

/// Bounded capacity for per-target ledger delta events kept for observation
/// epoch reconciliation.
pub(crate) const MAX_PENDING_USAGE_DELTAS: usize = 4096;

/// One committed ledger reservation delta recorded for a target.
#[derive(Debug, Clone)]
pub(crate) struct UsageDeltaEvent {
    pub(crate) seq: u64,
    pub(crate) program: Option<ProgramRef>,
    pub(crate) delta_tokens: f64,
    pub(crate) at: Instant,
}

/// Most recent raw backend observation plus Router epoch accounting.
#[derive(Debug, Clone, Default)]
pub(crate) struct RankObservationState {
    pub(crate) kv_cache_usage: Option<f64>,
    pub(crate) running_requests: Option<usize>,
    pub(crate) waiting_requests: Option<usize>,
    pub(crate) router_active_reasoning_programs: usize,
    pub(crate) router_active_reasoning_requests: usize,
    pub(crate) estimated_active_reasoning_tokens: Option<f64>,
    pub(crate) estimated_active_program_tokens: Option<f64>,
    pub(crate) observed_at: Option<Instant>,
    pub(crate) active_program_token_delta: f64,
    pub(crate) usage_delta_seq: u64,
    pub(crate) dropped_usage_delta_seq: u64,
    pub(crate) pending_usage_deltas: VecDeque<UsageDeltaEvent>,
    /// Per-Program token contributions accounted in the current rebased
    /// non-PD backend observation (plus subsequent positive deltas). Negative
    /// adjustments are clamped to this map so releasing a Program whose
    /// high-water reservation exceeds its rebased demand cannot debit
    /// unrelated ordinary traffic.
    pub(crate) accounted_program_tokens: HashMap<ProgramRef, f64>,
    pub(crate) reported_capacity_source: Option<CapacityAccountingSource>,
}

impl RankObservationState {
    pub(crate) fn record_usage_delta(
        &mut self,
        program: Option<&ProgramRef>,
        delta_tokens: f64,
        at: Instant,
    ) {
        let applied_delta = match program {
            Some(program) if self.observed_at.is_some() && delta_tokens > 0.0 => {
                *self
                    .accounted_program_tokens
                    .entry(program.clone())
                    .or_default() += delta_tokens;
                delta_tokens
            }
            Some(program) if self.observed_at.is_some() && delta_tokens < 0.0 => {
                if let Some(accounted) = self.accounted_program_tokens.get_mut(program) {
                    let applied = delta_tokens.max(-*accounted);
                    *accounted = (*accounted + applied).max(0.0);
                    if *accounted == 0.0 {
                        self.accounted_program_tokens.remove(program);
                    }
                    applied
                } else {
                    delta_tokens
                }
            }
            _ => delta_tokens,
        };
        self.active_program_token_delta += applied_delta;
        if applied_delta == 0.0 {
            return;
        }
        self.usage_delta_seq = self.usage_delta_seq.saturating_add(1);
        if self.pending_usage_deltas.len() >= MAX_PENDING_USAGE_DELTAS {
            if let Some(dropped) = self.pending_usage_deltas.pop_front() {
                self.dropped_usage_delta_seq = self.dropped_usage_delta_seq.max(dropped.seq);
            }
        }
        self.pending_usage_deltas.push_back(UsageDeltaEvent {
            seq: self.usage_delta_seq,
            program: program.cloned(),
            delta_tokens: applied_delta,
            at,
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapacityAccountingSource {
    BackendObservation,
    RouterLedgerMissingObservation,
    RouterLedgerStaleObservation,
    RouterLedgerMissingTokenEstimate,
}

impl CapacityAccountingSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::BackendObservation => "backend_observation",
            Self::RouterLedgerMissingObservation => "router_ledger_missing_observation",
            Self::RouterLedgerStaleObservation => "router_ledger_stale_observation",
            Self::RouterLedgerMissingTokenEstimate => "router_ledger_missing_token_estimate",
        }
    }
}

/// All mutable data committed under one scheduler lock.
#[derive(Debug)]
pub(super) struct ProgramSchedulerState {
    pub(super) runtime: ProgramRuntime,
    pub(super) bindings: crate::program_core::binding::BindingTable,
    pub(super) decisions: HashMap<ProgramRef, ProgramDecisionState>,
    pub(super) targets: BTreeMap<String, ProgramTarget>,
    pub(super) model_targets: HashMap<String, BTreeSet<String>>,
    pub(super) model_target_snapshots: HashMap<String, Arc<[ProgramTarget]>>,
    /// Monotonic fence for target topology or target-attribute changes.
    pub(super) target_snapshot_revision: u64,
    pub(super) rank_queues: HashMap<String, VecDeque<ProgramRef>>,
    pub(super) global_queues: HashMap<String, VecDeque<ProgramRef>>,
    pub(super) observations: HashMap<String, RankObservationState>,
    pub(super) rank_factors: HashMap<String, ProgressTtlFactors>,
    pub(super) prediction_profiles: PredictionProfileStore,
    pub(super) next_prediction_snapshot_at: Instant,
    pub(super) lineage: ProgramLineage,
    /// Fingerprints whose prepared counts disagreed with Engine usage.
    ///
    /// Ordered by revocation time and bounded so a pathological workload cannot
    /// grow scheduler memory without limit.
    pub(super) revoked_token_fingerprints: BTreeMap<TokenizerFingerprint, Instant>,
    /// Model pools whose revocation set hit its bound. Absence from the set
    /// means "trusted", so evicting old fingerprints would fail open; instead
    /// prepared facts for a saturated pool fall back to estimation until the
    /// Router restarts, while other pools keep their exact facts.
    pub(super) token_fingerprint_saturated_pools: BTreeSet<String>,
    /// Total revocations, including entries evicted from the bounded map.
    pub(super) token_fingerprint_revocations: u64,
    /// Fingerprints with at least one matching Engine settlement.
    ///
    /// Value: `(matching_settlements, verification_sequence)`. The sequence is
    /// used to evict the oldest entry when the map grows past its bound.
    pub(super) verified_token_fingerprints: BTreeMap<TokenizerFingerprint, (usize, u64)>,
    /// Monotonic sequence for verified-fingerprint eviction.
    pub(super) token_fingerprint_verification_sequence: u64,
    /// Consecutive successful settlements without Engine prompt usage, per
    /// pool. Entries reaching the threshold stay disabled until restart.
    pub(super) token_usage_misses: BTreeMap<String, u8>,
    /// Fail closed if the bounded pool-observation map fills.
    pub(super) token_usage_tracking_saturated: bool,
    /// Most recent P-side KV-cache pressure sample.
    pub(super) prefill_pressure: Option<PrefillPressure>,
    /// Per-P-target metrics samples, keyed by base URL.
    pub(super) prefill_targets: HashMap<String, PrefillTargetObservation>,
}

/// P KV-cache usage as seen from the prefill engines.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefillPressure {
    pub(crate) kv_usage: f64,
    pub(crate) observed_at: Instant,
}

/// One prefill target's metrics sample, used by the warm-read pressure gates.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefillTargetObservation {
    pub(crate) kv_usage: Option<f64>,
    pub(crate) running_requests: Option<usize>,
    pub(crate) observed_at: Instant,
}

impl ProgramSchedulerState {
    pub(crate) fn new(config: &ProgramSchedulerConfig) -> Self {
        Self {
            runtime: ProgramRuntime::default(),
            bindings: Default::default(),
            decisions: HashMap::new(),
            targets: BTreeMap::new(),
            model_targets: HashMap::new(),
            model_target_snapshots: HashMap::new(),
            target_snapshot_revision: 0,
            rank_queues: HashMap::new(),
            global_queues: HashMap::new(),
            observations: HashMap::new(),
            rank_factors: HashMap::new(),
            prediction_profiles: PredictionProfileStore::empty(
                config
                    .prediction_profile
                    .return_time_bucket_bounds_seconds
                    .clone(),
                config
                    .prediction_profile
                    .output_length_bucket_bounds_tokens
                    .clone(),
                config.prediction_profile.max_keys,
                config.prediction_profile.stability_window_size,
            ),
            next_prediction_snapshot_at: Instant::now()
                + Duration::from_secs_f64(config.prediction_profile.snapshot_interval_seconds),
            lineage: ProgramLineage::default(),
            revoked_token_fingerprints: BTreeMap::new(),
            token_fingerprint_saturated_pools: BTreeSet::new(),
            token_fingerprint_revocations: 0,
            verified_token_fingerprints: BTreeMap::new(),
            token_fingerprint_verification_sequence: 0,
            token_usage_misses: BTreeMap::new(),
            token_usage_tracking_saturated: false,
            prefill_pressure: None,
            prefill_targets: HashMap::new(),
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn context_shrink_requires_two_authoritative_observations() {
        let now = Instant::now();
        let mut state = ProgramDecisionState::new(
            "task".into(),
            "hash".into(),
            Some("rank-0".into()),
            ContextTokens::estimated(100),
            now,
        );
        state.observe_completed_context(80, false, true);
        assert_eq!(state.context.tokens(), 100);
        state.observe_completed_context(80, false, true);
        assert_eq!(state.context.tokens(), 80);
        state.observe_completed_context(120, false, true);
        assert_eq!(state.context.tokens(), 120);
    }

    #[test]
    fn trusted_prepared_context_may_shrink_immediately() {
        let now = Instant::now();
        let mut state = ProgramDecisionState::new(
            "task".into(),
            "hash".into(),
            Some("rank-0".into()),
            ContextTokens::estimated(100_000),
            now,
        );
        state.observe_completed_context(80_000, true, true);
        assert_eq!(state.context.tokens(), 80_000);
    }

    #[test]
    fn trusted_prepared_context_keeps_overlap_confirmation() {
        let now = Instant::now();
        let mut state = ProgramDecisionState::new(
            "task".into(),
            "hash".into(),
            Some("rank-0".into()),
            ContextTokens::estimated(100_000),
            now,
        );
        state.observe_completed_context(80_000, true, false);
        assert_eq!(state.context.tokens(), 100_000);
        state.observe_completed_context(80_000, true, false);
        assert_eq!(state.context.tokens(), 80_000);
    }
}
