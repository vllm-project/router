//! Internal state shared by Program scheduling decision modules.
//!
//! All values in this module are protected by the Admission mutex.
//! They are decision facts, not an additional Program lifecycle state machine.

use super::lineage::ProgramLineage;
use super::output_length::PendingOutputPrediction;
use super::prediction_profile::{PredictionProfileStore, ReturnPrediction, ReturnTimeKey};
use super::{
    ContextTokens, ProgramIdentity, ProgramRef, ProgramRuntime, ProgramSchedulerConfig,
    ProgramTarget, ProgressTtlFactors, TokenizerFingerprint,
};
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub(crate) struct PendingReturnPrediction {
    pub keys: Vec<ReturnTimeKey>,
    pub prediction: Option<ReturnPrediction>,
}

/// One continuous wait at Program level, with the current head's promotion
/// deadline and the frozen estimate used in diagnostics.
#[derive(Debug, Default, Clone)]
pub(super) struct WaitState {
    // The index key can outlive a target change during a continuous wait.
    pub(super) group: Option<String>,
    pub(super) since: Option<Instant>,
    pub(super) force_at: Option<Instant>,
    pub(super) force_after: Option<Duration>,
    pub(super) active_remaining_rounds: f64,
    pub(super) pool_remaining_rounds: f64,
    pub(super) request_throughput_per_second: f64,
}

/// The scheduling mode is fixed at construction. Each bound Program belongs
/// to one group, keyed by rank for local scheduling or by pool for migration.
/// Fairness, not insertion order, determines the order inside a group.
#[derive(Debug, Default)]
pub(super) struct AdmissionWaiters {
    pub(super) bound: HashMap<String, HashSet<ProgramRef>>,
}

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

/// A migration changes the current target without rewriting the original
/// home. If that home disappears, diagnostics retain the historical ID while
/// later eligibility checks must never treat a recycled ID as a live binding.
#[derive(Debug, Clone, Default)]
pub(super) enum HomeBinding {
    #[default]
    Unbound,
    Bound(String),
    Invalidated(String),
}

impl From<Option<String>> for HomeBinding {
    fn from(target: Option<String>) -> Self {
        target.map_or(Self::Unbound, Self::Bound)
    }
}

impl HomeBinding {
    pub(super) fn live(&self) -> Option<&str> {
        match self {
            Self::Bound(id) => Some(id),
            _ => None,
        }
    }

    pub(super) fn recorded(&self) -> Option<&str> {
        match self {
            Self::Bound(id) | Self::Invalidated(id) => Some(id),
            Self::Unbound => None,
        }
    }

    pub(super) fn invalidate_removed(&mut self, current: &BTreeSet<String>) {
        if let Some(id) = self.live().filter(|id| !current.contains(*id)) {
            *self = Self::Invalidated(id.to_owned());
        }
    }
}

/// Latest arrival metadata for diagnostics and prediction keys. Every dispatch
/// carries its own frozen keys; a later arrival cannot relabel a completion.
#[derive(Debug, Clone)]
pub(super) struct TurnMetadata {
    pub(super) task_id: Option<String>,
    pub(super) session_id: Option<String>,
    pub(super) agent_id: Option<String>,
    pub(super) parent_program_id: Option<String>,
    pub(super) blocks_parent: bool,
    pub(super) expected_resume: bool,
    pub(super) agent_role: Option<String>,
    pub(super) spawn_reason: Option<String>,
    pub(super) workflow_profile_id: Option<String>,
    pub(super) profile_version: Option<String>,
    pub(super) step_id: u64,
}

impl TurnMetadata {
    fn from_identity(identity: &ProgramIdentity, implicit_step: u64) -> Self {
        Self {
            task_id: identity.task_id().map(str::to_owned),
            session_id: identity.session_id().map(str::to_owned),
            agent_id: identity.agent_id().map(str::to_owned),
            parent_program_id: identity.parent_program_id().map(str::to_owned),
            blocks_parent: identity.blocks_parent(),
            expected_resume: identity.expected_resume(),
            agent_role: identity.agent_role().map(str::to_owned),
            spawn_reason: identity.spawn_reason().map(str::to_owned),
            workflow_profile_id: identity.workflow_profile_id().map(str::to_owned),
            profile_version: identity.profile_version().map(str::to_owned),
            step_id: identity.step_id().unwrap_or(implicit_step),
        }
    }

    pub(super) fn update(&mut self, identity: &ProgramIdentity) {
        *self = Self::from_identity(identity, self.step_id.saturating_add(1));
    }
}

#[derive(Debug, Clone)]
pub(super) struct TokenBudget {
    /// Conservative input-token estimate and its provenance across placements.
    pub(super) context: ContextTokens,
    pub(super) output_token_reservation: Option<usize>,
    pub(super) context_shrink_observations: u8,
    pub(super) shared_prefix_tokens: usize,
    pub(super) shared_prefix_observed: bool,
    pub(super) shared_prefix_freshness_anchor_at: Instant,
    pub(super) shared_prefix_fresh_until: Option<Instant>,
}

/// Absolute private tokens held by one placement. A running backend sample
/// cannot include growth reserved for a head that has yet to dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PlacementCharge {
    pub(super) live: f64,
    pub(super) pending_growth: f64,
    /// Exact retained request owning the pending growth.
    pub(super) pending_request_id: Option<u64>,
    /// Portion of `live` transferred from a pending reservation when a new
    /// FIFO head was promoted. It stays invisible to native metrics until
    /// the promoted head claims its dispatch.
    pub(super) unclaimed_head_growth: f64,
}

impl PlacementCharge {
    pub(super) fn total(self) -> f64 {
        self.live + self.pending_growth
    }

    fn base_live(self) -> f64 {
        (self.live - self.unclaimed_head_growth).max(0.0)
    }
}

/// The portion of a Program's outstanding growth owned by one observation
/// checkpoint. The epoch owns the claim total, so it survives Program release.
#[derive(Debug, Clone)]
struct ObservedGrowth {
    pending: f64,
    /// Checkpoint pending credit temporarily reclassified into live while the
    /// same request is still retained.
    pending_in_live: f64,
    /// Live growth added since the checkpoint that carries no pending credit.
    later_live: f64,
    unclaimed_head: f64,
    /// Checkpoint credit transferred to the base of a promoted head. Unlike
    /// unclaimed_head, this is already included in live before promotion.
    head_in_live: f64,
    /// Retained base live at promotion excluding checkpoint credit and later growth.
    head_base_floor: f64,
    claimed: Weak<Mutex<f64>>,
}

impl ObservedGrowth {
    fn has_credit(&self) -> bool {
        self.pending > 0.0
            || self.pending_in_live > 0.0
            || self.unclaimed_head > 0.0
            || self.head_in_live > 0.0
    }

    fn clear_pending(&mut self) {
        self.pending = 0.0;
        self.pending_in_live = 0.0;
        self.later_live = 0.0;
    }

    /// Account for a reprice of the same request. Changes in live and pending
    /// can offset each other without releasing any of its reserved capacity.
    fn reprice_pending(&mut self, previous: PlacementCharge, charge: PlacementCharge) {
        // An unclaimed head's dispatch changes the base-live classification
        // without growing the placement. Only actual base capacity growth can
        // absorb pending credit.
        let live_growth = (charge.live - previous.live)
            .max(0.0)
            .min((charge.base_live() - previous.base_live()).max(0.0));
        let pending_release =
            (previous.pending_growth - charge.pending_growth - live_growth).max(0.0);
        let later_pending = (previous.pending_growth - self.pending).max(0.0);
        let retained = (self.pending - (pending_release - later_pending).max(0.0)).max(0.0);
        self.pending = retained.min(charge.pending_growth);
        let transferred_to_live = retained - self.pending;
        self.pending_in_live += transferred_to_live;
        self.later_live += (live_growth - transferred_to_live).max(0.0);

        // First retire real releases from later growth. Then transfer any
        // remaining decrease in live back into the pending reservation.
        let live_decrease = (previous.live - charge.live)
            .max(0.0)
            .min((previous.base_live() - charge.base_live()).max(0.0));
        let pending_increase = (charge.pending_growth - previous.pending_growth).max(0.0);
        let live_release = (live_decrease - pending_increase).max(0.0);
        let retired = (live_release - self.later_live).clamp(0.0, self.pending_in_live);
        self.pending_in_live -= retired;
        let later_after_release = (self.later_live - live_release).max(0.0);
        let shifted = live_decrease.min(pending_increase);
        let restored = (shifted - later_after_release).clamp(0.0, self.pending_in_live);
        self.pending_in_live -= restored;
        self.pending += restored;
        self.later_live = (self.later_live - live_decrease).max(0.0);
    }

    fn promote_pending(
        &mut self,
        previous: PlacementCharge,
        charge: PlacementCharge,
        promoted_growth: f64,
    ) {
        // A partial promotion retires later growth before checkpoint credit.
        self.unclaimed_head += promoted_growth.min(self.pending);

        // The same pending request now owns the head. Credit that was
        // reclassified into base live stays deferred even if promotion adds
        // no physical unclaimed-head growth.
        let base_drop = (previous.base_live() - charge.base_live()).max(0.0);
        let retained = (self.pending_in_live - (base_drop - self.later_live).max(0.0)).max(0.0);
        if retained > 0.0 {
            let later = (self.later_live - base_drop).max(0.0)
                + (charge.base_live() - previous.base_live()).max(0.0);
            // An epoch has only one original pending reservation, so it can
            // transfer this base credit to a head at most once.
            self.head_in_live = retained;
            self.head_base_floor = (charge.base_live() - retained - later).max(0.0);
        }
        self.clear_pending();
    }
}

/// Scheduling facts associated with one exact live Program generation.
#[derive(Debug, Clone)]
pub(crate) struct ProgramDecisionState {
    pub(crate) placement_key: String,
    pub(crate) placement_hash_key: String,
    pub(super) latest: TurnMetadata,
    pub(super) home: HomeBinding,
    pub(crate) last_target: Option<String>,
    pub(super) budget: TokenBudget,
    pub(super) charge: PlacementCharge,
    growth_observations: Vec<ObservedGrowth>,
    pub(crate) completed_requests: usize,
    pub(crate) segment_served_rounds: usize,
    pub(crate) rounds_since_activation: usize,
    pub(crate) ttl_pause_sampled_segment_rounds: usize,
    pub(crate) rounds_since_ttl_pause: usize,
    pub(crate) segment_started_at: Option<Instant>,
    pub(crate) last_context_tokens: Option<usize>,
    pub(crate) last_completion_tokens: usize,
    pub(crate) lifetime_generated_tokens: usize,
    pub(crate) last_request_finished_at: Option<Instant>,
    pub(crate) last_cache_miss_impact_seconds: f64,
    pub(crate) last_applied_acting_ttl: Duration,
    pub(crate) acting_since: Option<Instant>,
    pub(crate) ttl_deadline: Option<Instant>,
    pub(super) wait: WaitState,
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
        identity: &ProgramIdentity,
        home_target: Option<String>,
        context: ContextTokens,
        now: Instant,
    ) -> Self {
        Self {
            placement_key: identity.placement_key().to_owned(),
            placement_hash_key: identity.placement_hash_key().to_owned(),
            latest: TurnMetadata::from_identity(identity, 0),
            last_target: home_target.clone(),
            home: home_target.into(),
            budget: TokenBudget::new(
                context,
                identity.request_hints().expected_output_tokens,
                now,
            ),
            charge: PlacementCharge::default(),
            growth_observations: Vec::new(),
            completed_requests: 0,
            segment_served_rounds: 0,
            rounds_since_activation: 0,
            ttl_pause_sampled_segment_rounds: 0,
            rounds_since_ttl_pause: 0,
            segment_started_at: None,
            last_context_tokens: None,
            last_completion_tokens: 0,
            lifetime_generated_tokens: 0,
            last_request_finished_at: None,
            last_cache_miss_impact_seconds: 0.0,
            last_applied_acting_ttl: Duration::ZERO,
            acting_since: None,
            ttl_deadline: None,
            wait: WaitState {
                since: Some(now),
                ..Default::default()
            },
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

    pub(super) fn observe_growth(&mut self, claimed: &Arc<Mutex<f64>>) {
        self.growth_observations
            .retain(|observation| observation.claimed.strong_count() > 0);
        self.growth_observations.push(ObservedGrowth {
            pending: self.charge.pending_growth,
            pending_in_live: 0.0,
            later_live: 0.0,
            unclaimed_head: self.charge.unclaimed_head_growth,
            head_in_live: 0.0,
            head_base_floor: 0.0,
            claimed: Arc::downgrade(claimed),
        });
    }

    /// Follow only growth held at each checkpoint. A reduction retires its
    /// credit, and a replacement request cannot inherit the old pending credit.
    pub(super) fn reprice_observed_growth(
        &mut self,
        previous: PlacementCharge,
        charge: PlacementCharge,
        promoted_growth: Option<f64>,
    ) {
        self.growth_observations.retain_mut(|observation| {
            if observation.claimed.strong_count() == 0 {
                return false;
            }
            let retained_head =
                (charge.unclaimed_head_growth - promoted_growth.unwrap_or(0.0)).max(0.0);
            // Shrink the same deferred head's later growth before its
            // checkpoint-owned credit.
            observation.unclaimed_head = observation.unclaimed_head.min(retained_head);
            observation.head_in_live = observation
                .head_in_live
                .min((charge.base_live() - observation.head_base_floor).max(0.0));
            if let Some(promoted_growth) = promoted_growth {
                observation.promote_pending(previous, charge, promoted_growth);
            } else if previous.pending_request_id != charge.pending_request_id {
                observation.clear_pending();
            } else {
                observation.reprice_pending(previous, charge);
            }
            observation.has_credit()
        });
    }

    pub(super) fn claim_observed_growth(&mut self, overlapping: bool) {
        self.growth_observations.retain_mut(|observation| {
            let Some(claimed) = observation.claimed.upgrade() else {
                return false;
            };
            let converted = if overlapping {
                let pending = observation.pending + observation.pending_in_live;
                observation.clear_pending();
                pending
            } else {
                std::mem::take(&mut observation.unclaimed_head)
                    + std::mem::take(&mut observation.head_in_live)
            };
            if converted > 0.0 {
                *claimed.lock() += converted;
            }
            observation.has_credit()
        });
    }
}

impl TokenBudget {
    fn new(context: ContextTokens, output_token_reservation: Option<usize>, now: Instant) -> Self {
        Self {
            context,
            output_token_reservation,
            context_shrink_observations: 0,
            shared_prefix_tokens: 0,
            shared_prefix_observed: false,
            shared_prefix_freshness_anchor_at: now,
            shared_prefix_fresh_until: None,
        }
    }

    pub(super) fn arrive(&mut self, context: ContextTokens, output: Option<usize>, serial: bool) {
        // A serial PD turn owns its entire budget. A smaller overlapping
        // regular arrival must preserve an earlier shrink confirmation.
        if serial || context.tokens() >= self.context.tokens() {
            self.context_shrink_observations = 0;
        }
        self.context = if serial {
            context
        } else {
            self.context.max_with(context)
        };
        self.output_token_reservation = output;
    }

    pub(super) fn private_tokens(&self, decode_buffer_tokens: usize) -> f64 {
        self.private_tokens_from_context(self.context.tokens(), decode_buffer_tokens, None)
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
    /// Cumulative reserved overlap growth claimed for dispatch on this rank.
    /// A claim makes the growth potentially visible to native metrics without
    /// changing the total charge.
    pub(super) claimed_overlap_growth: f64,
    /// Detect a seat shrinking during a scrape even when another reservation
    /// offsets that decrease in the rank's net delta.
    pub(super) live_charge_decrease_revision: u64,
    pub(crate) reported_capacity_source: Option<CapacityAccountingSource>,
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
    pub(super) targets: BTreeMap<String, ProgramTarget>,
    pub(super) model_targets: HashMap<String, BTreeSet<String>>,
    pub(super) model_target_snapshots: HashMap<String, Arc<[ProgramTarget]>>,
    /// Monotonic fence for target topology or target-attribute changes.
    pub(super) target_snapshot_revision: u64,
    pub(super) waiters: AdmissionWaiters,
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
            targets: BTreeMap::new(),
            model_targets: HashMap::new(),
            model_target_snapshots: HashMap::new(),
            target_snapshot_revision: 0,
            waiters: AdmissionWaiters::default(),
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
    fn pending_credit_survives_transfers_but_not_actual_releases() {
        let cases: &[(&[(f64, f64)], f64)] = &[
            (&[(700.0, 0.0), (200.0, 500.0)], 500.0),
            (&[(400.0, 300.0), (200.0, 300.0), (200.0, 500.0)], 300.0),
            (&[(400.0, 300.0), (500.0, 300.0), (200.0, 500.0)], 500.0),
            (
                &[
                    (400.0, 300.0),
                    (400.0, 100.0),
                    (200.0, 300.0),
                    (200.0, 500.0),
                ],
                300.0,
            ),
            (&[(400.0, 300.0), (400.0, 600.0), (200.0, 800.0)], 500.0),
        ];
        for (repricings, expected) in cases {
            let mut observation = ObservedGrowth {
                pending: 500.0,
                pending_in_live: 0.0,
                later_live: 0.0,
                unclaimed_head: 0.0,
                head_in_live: 0.0,
                head_base_floor: 0.0,
                claimed: Weak::new(),
            };
            let charge = |live, pending_growth| PlacementCharge {
                live,
                pending_growth,
                pending_request_id: Some(1),
                ..Default::default()
            };
            let mut previous = charge(200.0, 500.0);
            for &(live, pending) in *repricings {
                let next = charge(live, pending);
                observation.reprice_pending(previous, next);
                assert!(observation.pending <= next.pending_growth);
                assert!(observation.pending_in_live <= next.live);
                assert!(observation.has_credit());
                previous = next;
            }
            assert_eq!(observation.pending, *expected, "repricing {repricings:?}");
            assert_eq!(observation.pending_in_live, 0.0);
        }
    }

    #[test]
    fn partial_promotion_preserves_pending_credit_across_epochs() {
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"p","expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        for promoted_growth in [0.0_f64, 600.0, 1_000.0, 1_500.0, 1_900.0] {
            let mut decision = ProgramDecisionState::new(
                &identity,
                None,
                ContextTokens::estimated(100),
                Instant::now(),
            );
            decision.charge = PlacementCharge {
                live: 1_500.0,
                pending_growth: 1_000.0,
                pending_request_id: Some(1),
                ..Default::default()
            };
            let early = Arc::new(Mutex::new(0.0));
            decision.observe_growth(&early);

            let repriced = PlacementCharge {
                live: 600.0,
                pending_growth: 1_900.0,
                pending_request_id: Some(1),
                ..Default::default()
            };
            let previous = std::mem::replace(&mut decision.charge, repriced);
            decision.reprice_observed_growth(previous, repriced, None);
            let later = Arc::new(Mutex::new(0.0));
            decision.observe_growth(&later);

            let promoted = PlacementCharge {
                live: 600.0 + promoted_growth,
                unclaimed_head_growth: promoted_growth,
                ..Default::default()
            };
            decision.charge = promoted;
            decision.reprice_observed_growth(repriced, promoted, Some(promoted_growth));
            assert_eq!(*early.lock(), 0.0);
            assert_eq!(*later.lock(), 0.0);

            decision.claim_observed_growth(false);
            assert_eq!(*early.lock(), promoted_growth.min(1_000.0));
            assert_eq!(*later.lock(), promoted_growth);
            assert!(decision.growth_observations.is_empty());
        }
    }

    #[test]
    fn reclassified_credit_is_epoch_and_request_scoped() {
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"p","expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let mut decision = ProgramDecisionState::new(
            &identity,
            None,
            ContextTokens::estimated(100),
            Instant::now(),
        );
        let reprice = |decision: &mut ProgramDecisionState, live, pending_growth, request_id| {
            let charge = PlacementCharge {
                live,
                pending_growth,
                pending_request_id: Some(request_id),
                ..Default::default()
            };
            let previous = std::mem::replace(&mut decision.charge, charge);
            decision.reprice_observed_growth(previous, charge, None);
        };

        reprice(&mut decision, 200.0, 500.0, 1);
        let early = Arc::new(Mutex::new(0.0));
        decision.observe_growth(&early);
        reprice(&mut decision, 400.0, 300.0, 1);
        let later = Arc::new(Mutex::new(0.0));
        decision.observe_growth(&later);
        reprice(&mut decision, 200.0, 500.0, 1);
        decision.claim_observed_growth(true);
        assert_eq!(*early.lock(), 500.0);
        assert_eq!(*later.lock(), 300.0);

        let cancelled = Arc::new(Mutex::new(0.0));
        decision.observe_growth(&cancelled);
        reprice(&mut decision, 700.0, 0.0, 1);
        assert_eq!(decision.growth_observations.len(), 1);
        reprice(&mut decision, 700.0, 500.0, 2);
        decision.claim_observed_growth(true);
        assert_eq!(*cancelled.lock(), 0.0);
        assert!(decision.growth_observations.is_empty());

        // A zero-growth promotion transfers reclassified credit without
        // claiming it. Later head growth and shrink must release later credit
        // first, while a further base shrink really retires old credit.
        reprice(&mut decision, 200.0, 500.0, 3);
        let promoted_epoch = Arc::new(Mutex::new(0.0));
        decision.observe_growth(&promoted_epoch);
        reprice(&mut decision, 700.0, 0.0, 3);
        let promoted = |decision: &mut ProgramDecisionState, live, unclaimed, growth| {
            let charge = PlacementCharge {
                live,
                unclaimed_head_growth: unclaimed,
                ..Default::default()
            };
            let previous = std::mem::replace(&mut decision.charge, charge);
            decision.reprice_observed_growth(previous, charge, Some(growth));
        };
        promoted(&mut decision, 700.0, 0.0, 0.0);
        assert_eq!(*promoted_epoch.lock(), 0.0);
        reprice(&mut decision, 700.0, 400.0, 4);
        promoted(&mut decision, 1_100.0, 400.0, 400.0);
        promoted(&mut decision, 700.0, 0.0, 0.0);
        assert_eq!(decision.growth_observations[0].head_in_live, 500.0);
        promoted(&mut decision, 400.0, 0.0, 0.0);
        assert_eq!(*promoted_epoch.lock(), 0.0);
        decision.claim_observed_growth(false);
        assert_eq!(*promoted_epoch.lock(), 200.0);
        assert!(decision.growth_observations.is_empty());
    }

    #[test]
    fn context_shrink_requires_two_authoritative_observations() {
        let now = Instant::now();
        let mut state = TokenBudget::new(ContextTokens::estimated(100), None, now);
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
        let mut state = TokenBudget::new(ContextTokens::estimated(100_000), None, now);
        state.observe_completed_context(80_000, true, true);
        assert_eq!(state.context.tokens(), 80_000);
    }

    #[test]
    fn trusted_prepared_context_keeps_overlap_confirmation() {
        let now = Instant::now();
        let mut state = TokenBudget::new(ContextTokens::estimated(100_000), None, now);
        state.observe_completed_context(80_000, true, false);
        assert_eq!(state.context.tokens(), 100_000);
        state.observe_completed_context(80_000, true, false);
        assert_eq!(state.context.tokens(), 80_000);
    }
}
