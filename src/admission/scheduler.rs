//! Program admission and backend observation epochs.
//!
//! Rank-local and global decision algorithms live in sibling modules. This
//! file owns atomic state access, target discovery, and observation rebasing.

use super::runtime::RuntimeProgramViewRef;
use super::scheduler_admission::CapacityDemand;
use super::scheduler_state::{
    CapacityAccountingSource, ObservationSource, PrefillPressure, ProgramDecisionState,
    ProgramSchedulerState, RankObservationState,
};
use super::{
    BackendObservation, ContextTokens, ProgramBindingCandidate, ProgramIdentity, ProgramRef,
    ProgramSchedulerConfig, ProgramState, ProgramStatus, ProgramTarget, ProgressTtlPolicyMath,
};
use crate::config::types::PredictionMode;
use parking_lot::Mutex;
use std::collections::{hash_map::Entry, HashMap};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Owns the logical ledger. No selector, executor or I/O handle is stored here.
#[derive(Debug)]
pub(crate) struct Admission {
    pub(super) config: ProgramSchedulerConfig,
    pub(super) policy: ProgressTtlPolicyMath,
    pub(super) state: Mutex<ProgramSchedulerState>,
}

impl Admission {
    pub(crate) fn new(config: ProgramSchedulerConfig) -> Self {
        let policy = ProgressTtlPolicyMath::new(config.progress_ttl.clone());
        let mut state = ProgramSchedulerState::new(&config);
        if config.prediction_profile.mode != PredictionMode::Off {
            if let Some(path) = config.prediction_profile.profile_path.as_deref() {
                if let Err(error) = state
                    .prediction_profiles
                    .load_path(std::path::Path::new(path))
                {
                    warn!(
                        event = "prediction_profile_load_failed",
                        path,
                        %error,
                        "Workflow prediction profile was not loaded"
                    );
                } else {
                    info!(
                        event = "prediction_profile_loaded",
                        path, "Workflow prediction profile loaded"
                    );
                }
            }
        }
        Self {
            config,
            policy,
            state: Mutex::new(state),
        }
    }

    pub(crate) fn capacity_first(&self) -> bool {
        self.config.capacity_first_binding
    }

    /// Immutable, bounded rank factors used by the PD keep/drop solver.
    pub fn pd_ttl_factors(&self, target: &str) -> (Vec<f64>, usize, f64) {
        let state = self.state.lock();
        let factors = state.rank_factors.get(target);
        (
            factors
                .map(|f| f.continuity_samples().map(|s| s.interval_seconds).collect())
                .unwrap_or_default(),
            factors.map_or(0, |f| f.average_context_growth_tokens().ceil() as usize),
            self.config.progress_ttl.max_acting_ttl.as_secs_f64(),
        )
    }

    /// Output reservation applied when a request carries no explicit budget.
    pub(crate) fn decode_buffer_tokens(&self) -> usize {
        self.config.progress_ttl.decode_buffer_tokens
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn prediction_snapshot(
        &self,
    ) -> Option<super::prediction_profile::PredictionProfileFile> {
        self.state
            .lock()
            .prediction_profiles
            .snapshot()
            .map(|(_, snapshot)| snapshot)
    }

    pub fn pd_explicit_ttl_enabled(&self) -> bool {
        self.config.pd_explicit_ttl
    }

    /// Exact attempt fence shared with the PD response/candidate adapter.
    pub fn dispatch_is_current(&self, dispatch: &super::ProgramDispatch) -> bool {
        self.state.lock().dispatch_is_current(dispatch)
    }

    /// Snapshot worker-reported concurrency after any asynchronous input preparation.
    pub(crate) fn running_requests<'a>(
        &self,
        targets: impl Iterator<Item = &'a str>,
    ) -> Vec<usize> {
        let state = self.state.lock();
        let now = Instant::now();
        targets
            .map(|id| {
                state
                    .observations
                    .get(id)
                    .filter(|sample| self.observation_is_fresh(sample, now))
                    .and_then(|sample| sample.running_requests)
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Fresh rank load for a calibrated PD decision; never grants capacity.
    pub fn pd_rank_load(&self, target: &str) -> Option<usize> {
        let state = self.state.lock();
        let observation = state.observations.get(target)?;
        if observation.current_sample_at()?.elapsed()
            > self
                .config
                .metrics_interval
                .saturating_mul(5)
                .max(Duration::from_secs(1))
        {
            return None;
        }
        observation.running_requests
    }

    pub fn pd_rank_kv_usage(&self, target: &str) -> Option<f64> {
        let state = self.state.lock();
        let observation = state.observations.get(target)?;
        if observation.current_sample_at()?.elapsed()
            > self
                .config
                .metrics_interval
                .saturating_mul(5)
                .max(Duration::from_secs(1))
        {
            return None;
        }
        observation.kv_cache_usage
    }

    /// Online acting-TTL fallback for automatic PD TTL without a static
    /// calibration: fit the keep/drop window from the rank's observed
    /// inter-turn intervals and the estimated cold-prefill cost.
    ///
    /// The window is bounded by `max_acting_ttl`; callers must still clamp it to
    /// the verified PD source lease. Returns `None` while the interval window is
    /// incomplete or the fitted utility is not positive.
    pub fn pd_fitted_ttl(&self, target: &str, uncached_prompt_tokens: usize) -> Option<Duration> {
        let state = self.state.lock();
        let factors = state.rank_factors.get(target)?;
        let impact = self
            .policy
            .cache_miss_impact_seconds(uncached_prompt_tokens);
        let ttl = self.policy.fitted_acting_ttl(factors, impact);
        (!ttl.is_zero()).then_some(ttl)
    }

    /// Backend observation and periodic scheduling interval.
    pub fn metrics_interval(&self) -> Duration {
        self.config.metrics_interval
    }

    /// Take one bounded online-profile snapshot for lock-free serialization.
    pub(crate) fn take_prediction_profile_snapshot(
        &self,
    ) -> Option<(
        String,
        u64,
        super::prediction_profile::PredictionProfileFile,
    )> {
        let path = self.config.prediction_profile.snapshot_path.clone()?;
        if self.config.prediction_profile.mode == PredictionMode::Off {
            return None;
        }
        let now = Instant::now();
        let mut state = self.state.lock();
        if now < state.next_prediction_snapshot_at {
            return None;
        }
        state.next_prediction_snapshot_at =
            now + Duration::from_secs_f64(self.config.prediction_profile.snapshot_interval_seconds);
        state
            .prediction_profiles
            .snapshot()
            .map(|(revision, snapshot)| (path, revision, snapshot))
    }

    pub(crate) fn mark_prediction_profile_snapshotted(&self, revision: u64) {
        self.state
            .lock()
            .prediction_profiles
            .mark_snapshotted(revision);
    }

    /// Metadata source that opts one request into Program scheduling.
    pub fn enable_key(&self) -> super::ProgramSchedulingEnableKey {
        self.config.enable_key
    }

    /// Current target snapshot for one model pool.
    pub fn targets(&self, model_pool: &str) -> Vec<ProgramTarget> {
        let state = self.state.lock();
        state
            .model_targets
            .get(model_pool)
            .into_iter()
            .flatten()
            .filter_map(|target_id| state.targets.get(target_id).cloned())
            .collect()
    }

    /// Snapshot every concrete target across model pools without duplicates.
    pub fn all_targets(&self) -> Vec<ProgramTarget> {
        let state = self.state.lock();
        state.targets.values().cloned().collect()
    }

    /// Model pools whose target snapshots must be refreshed by observation.
    pub fn model_pools(&self) -> Vec<String> {
        let state = self.state.lock();
        let mut pools = state.model_targets.keys().cloned().collect::<Vec<_>>();
        pools.sort();
        pools
    }

    /// Compute reserved private tokens for an Active+Reasoning Program that have
    /// not yet been dispatched to the backend (undispatched head or larger
    /// overlapping successor waiting in RequestPool).
    fn undispatched_reasoning_tokens(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
    ) -> f64 {
        let Some(view) = state.runtime.view(program) else {
            return 0.0;
        };
        if view.state != ProgramState::Active
            || view.status != ProgramStatus::Reasoning
            || view.placement.as_deref() != Some(target_id)
            || view.waiting_requests == 0
        {
            return 0.0;
        }
        let Some(decision) = state.decisions.get(program) else {
            return 0.0;
        };
        let decode_buffer = self.config.progress_ttl.decode_buffer_tokens;
        if view.in_flight_requests == 0 {
            return decision.private_tokens(decode_buffer);
        }
        let waiting_max_private = state
            .runtime
            .program_requests(program)
            .map(|(context_tokens, expected_output)| {
                let expected_output = if self.config.pd_mode {
                    expected_output
                } else {
                    None
                };
                decision.private_tokens_from_context(context_tokens, decode_buffer, expected_output)
            })
            .fold(0.0_f64, f64::max);
        (waiting_max_private - decision.dispatched_private_tokens()).max(0.0)
    }

    /// Capture the Router ledger before a non-blocking metrics scrape begins.
    pub fn begin_observation(&self, targets: &[ProgramTarget]) -> BackendObservationEpoch {
        let state = self.state.lock();
        let mut checkpoints = targets
            .iter()
            .map(|target| {
                let observed = state.observations.get(&target.id);
                (
                    target.id.clone(),
                    ObservationCheckpoint {
                        ledger_checkpoint: observed.map_or(0.0, |o| o.active_program_token_delta),
                        reservation_revision: observed.map_or(0, |o| o.reservation_revision),
                        delta_seq: observed.map_or(0, |o| o.usage_delta_seq),
                        ..ObservationCheckpoint::default()
                    },
                )
            })
            .collect::<HashMap<_, _>>();
        for program in state.runtime.iter_views() {
            if program.state != ProgramState::Active {
                continue;
            }
            let Some(target_id) = program.placement else {
                continue;
            };
            let Some(checkpoint) = checkpoints.get_mut(target_id) else {
                continue;
            };
            let decision = state.decisions.get(program.reference);
            let private_tokens = decision.map(|decision| {
                decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens)
            });
            match program.status {
                ProgramStatus::Reasoning => {
                    checkpoint.active_reasoning_programs += 1;
                    checkpoint.active_reasoning_requests += program.in_flight_requests;
                    // An unclaimed head has not reached the backend yet.
                    checkpoint.protect_reservations |= program.in_flight_requests == 0
                        || decision.is_some_and(|d| d.overlapping_turns);
                    if program.in_flight_requests > 0 {
                        checkpoint
                            .dispatched_reasoning_programs
                            .push(program.reference.clone());
                    }
                    if let Some(private_tokens) = private_tokens {
                        checkpoint.active_reasoning_private_tokens += private_tokens;
                    }
                    let undispatched =
                        self.undispatched_reasoning_tokens(&state, program.reference, target_id);
                    if undispatched > 0.0 {
                        let dispatch_seq = state
                            .decisions
                            .get(program.reference)
                            .map_or(0, |decision| decision.dispatch_seq);
                        checkpoint
                            .undispatched_reasoning_tokens
                            .insert(program.reference.clone(), (undispatched, dispatch_seq));
                    }
                }
                ProgramStatus::Acting => {
                    if let Some(private_tokens) = private_tokens {
                        checkpoint.active_acting_private_tokens += private_tokens;
                        checkpoint
                            .active_acting_programs
                            .insert(program.reference.clone(), private_tokens);
                    }
                }
            }
        }
        BackendObservationEpoch {
            target_snapshot_revision: state.target_snapshot_revision,
            checkpoints,
        }
    }

    /// Install raw observations and preserve transitions committed during I/O.
    pub fn apply_observations(
        &self,
        epoch: BackendObservationEpoch,
        observations: impl IntoIterator<Item = BackendObservation>,
    ) {
        let mut state = self.state.lock();
        if epoch.target_snapshot_revision != state.target_snapshot_revision {
            warn!(
                event = "stale_capacity_observation_dropped",
                epoch_revision = epoch.target_snapshot_revision,
                current_revision = state.target_snapshot_revision,
                "Dropping backend observations collected against a stale target snapshot"
            );
            return;
        }
        for raw in observations {
            let target_id = raw.target_id.clone();
            let Some(checkpoint) = epoch.checkpoints.get(&raw.target_id) else {
                continue;
            };
            if !state.targets.contains_key(&target_id)
                || checkpoint
                    .source
                    .as_ref()
                    .is_some_and(|source| !(source.0)())
            {
                continue;
            }
            if raw
                .kv_cache_usage
                .is_some_and(|usage| !usage.is_finite() || !(0.0..=1.0).contains(&usage))
            {
                continue;
            }
            let native_used_tokens = raw
                .kv_cache_usage
                .zip(self.config.progress_ttl.token_capacity)
                .map(|(usage, capacity)| usage * capacity as f64);
            let running = raw.running_requests.unwrap_or(0);
            let mixed_traffic_regular = !self.config.pd_mode && !self.capacity_first();
            let still_dispatched_reasoning_programs = if mixed_traffic_regular && running > 0 {
                checkpoint
                    .dispatched_reasoning_programs
                    .iter()
                    .filter(|program_ref| {
                        state.runtime.view(program_ref).is_some_and(|view| {
                            view.state == ProgramState::Active
                                && view.status == ProgramStatus::Reasoning
                                && view.placement.as_deref() == Some(target_id.as_str())
                                && view.in_flight_requests > 0
                        })
                    })
                    .count()
            } else {
                0
            };
            let (before_or_at_obs, after_obs_by_program, after_obs_unattributed, deltas_complete) =
                if mixed_traffic_regular && running > 0 && native_used_tokens.is_some() {
                    if let Some(observation) = state.observations.get(&target_id) {
                        if checkpoint.delta_seq >= observation.dropped_usage_delta_seq {
                            let mut before: HashMap<Option<ProgramRef>, f64> = HashMap::new();
                            let mut after_by_program: HashMap<ProgramRef, f64> = HashMap::new();
                            let mut after_unattributed = 0.0_f64;
                            for event in &observation.pending_usage_deltas {
                                if event.seq <= checkpoint.delta_seq {
                                    continue;
                                }
                                if event.at <= raw.observed_at {
                                    *before.entry(event.program.clone()).or_default() +=
                                        event.delta_tokens;
                                } else if let Some(program) = &event.program {
                                    *after_by_program.entry(program.clone()).or_default() +=
                                        event.delta_tokens;
                                } else {
                                    after_unattributed += event.delta_tokens;
                                }
                            }
                            (before, after_by_program, after_unattributed, true)
                        } else {
                            (HashMap::new(), HashMap::new(), 0.0, false)
                        }
                    } else {
                        (HashMap::new(), HashMap::new(), 0.0, true)
                    }
                } else {
                    (HashMap::new(), HashMap::new(), 0.0, false)
                };
            let mut omitted_undispatched: HashMap<ProgramRef, f64> = HashMap::new();
            let mut retained_by_program: HashMap<ProgramRef, f64> = HashMap::new();
            let still_undispatched_tokens = if mixed_traffic_regular && running > 0 {
                let decode_buffer = self.config.progress_ttl.decode_buffer_tokens;
                for (program_ref, &(checkpoint_tokens, checkpoint_dispatch_seq)) in
                    &checkpoint.undispatched_reasoning_tokens
                {
                    let decision = state.decisions.get(program_ref);
                    let first_dispatch_at = decision.and_then(|decision| {
                        decision.first_dispatch_after(checkpoint_dispatch_seq)
                    });
                    let dispatched_by_obs =
                        first_dispatch_at.is_some_and(|at| at <= raw.observed_at);
                    let dispatched_after_obs =
                        first_dispatch_at.is_some_and(|at| at > raw.observed_at);
                    let retained = if dispatched_after_obs {
                        state
                            .runtime
                            .view(program_ref)
                            .zip(decision)
                            .filter(|(view, _)| {
                                view.state == ProgramState::Active
                                    && view.placement.as_deref() == Some(target_id.as_str())
                                    && ((view.status == ProgramStatus::Reasoning
                                        && view.in_flight_requests > 0)
                                        || view.status == ProgramStatus::Acting)
                            })
                            .map(|(_, decision)| {
                                checkpoint_tokens.min(decision.private_tokens(decode_buffer))
                            })
                            .unwrap_or(0.0)
                    } else if dispatched_by_obs {
                        0.0
                    } else {
                        checkpoint_tokens.min(self.undispatched_reasoning_tokens(
                            &state,
                            program_ref,
                            &target_id,
                        ))
                    };
                    if !dispatched_by_obs {
                        let omitted = (checkpoint_tokens - retained).max(0.0);
                        if omitted > 0.0 {
                            omitted_undispatched.insert(program_ref.clone(), omitted);
                        }
                    }
                    retained_by_program.insert(program_ref.clone(), retained);
                }
                // Revisit all Active+Reasoning Programs currently waiting on
                // `target_id`. If a larger in-flight turn settled during the
                // scrape, a queued successor's uncovered demand can grow
                // without emitting a ledger delta; add any uncovered waiting
                // demand not already retained or reflected in positive deltas.
                for view in state.runtime.iter_views() {
                    if view.state != ProgramState::Active
                        || view.status != ProgramStatus::Reasoning
                        || view.placement != Some(target_id.as_str())
                        || view.waiting_requests == 0
                    {
                        continue;
                    }
                    let current_undispatched =
                        self.undispatched_reasoning_tokens(&state, view.reference, &target_id);
                    if current_undispatched <= 0.0 {
                        continue;
                    }
                    let already_retained = retained_by_program
                        .get(view.reference)
                        .copied()
                        .unwrap_or(0.0);
                    let positive_delta = if deltas_complete {
                        let before_pos = before_or_at_obs
                            .get(&Some(view.reference.clone()))
                            .copied()
                            .unwrap_or(0.0)
                            .max(0.0);
                        let after_pos = after_obs_by_program
                            .get(view.reference)
                            .copied()
                            .unwrap_or(0.0)
                            .max(0.0);
                        before_pos + after_pos
                    } else {
                        0.0
                    };
                    let extra = (current_undispatched - already_retained - positive_delta).max(0.0);
                    if extra > 0.0 {
                        *retained_by_program
                            .entry(view.reference.clone())
                            .or_default() += extra;
                    }
                }
                retained_by_program.values().sum::<f64>()
            } else {
                0.0
            };
            let estimated_reasoning_tokens = native_used_tokens.map(|native_used| {
                if running > 0 {
                    let programs = if mixed_traffic_regular {
                        still_dispatched_reasoning_programs
                    } else {
                        checkpoint.active_reasoning_programs
                    };
                    native_used * programs.max(running) as f64 / running as f64
                        + still_undispatched_tokens
                } else if checkpoint.active_reasoning_programs > 0 {
                    checkpoint.active_reasoning_private_tokens
                } else {
                    native_used
                }
            });
            let estimated_active_program_tokens = if self.config.pd_mode {
                native_used_tokens.map(|native| {
                    // Native metrics do not identify which KV belongs to
                    // Router Programs. A Program can be reserved on D while
                    // still running on P or waiting on a tool, so treating the
                    // two figures as overlapping can erase its reservation.
                    native
                        + checkpoint.active_reasoning_private_tokens
                        + checkpoint.active_acting_private_tokens
                })
            } else {
                estimated_reasoning_tokens
                    .map(|reasoning| reasoning + checkpoint.active_acting_private_tokens)
            };
            let accounted_program_tokens =
                if mixed_traffic_regular && estimated_active_program_tokens.is_some() {
                    let decode_buffer = self.config.progress_ttl.decode_buffer_tokens;
                    let mut accounted = HashMap::new();
                    for view in state.runtime.iter_views() {
                        if view.state != ProgramState::Active
                            || view.placement != Some(target_id.as_str())
                        {
                            continue;
                        }
                        let Some(decision) = state.decisions.get(view.reference) else {
                            continue;
                        };
                        let max_private = decision.private_tokens(decode_buffer);
                        let tokens = if running == 0 || view.status == ProgramStatus::Acting {
                            max_private
                        } else {
                            let retained = retained_by_program
                                .get(view.reference)
                                .copied()
                                .unwrap_or(0.0);
                            let positive_delta = if deltas_complete {
                                let before_pos = before_or_at_obs
                                    .get(&Some(view.reference.clone()))
                                    .copied()
                                    .unwrap_or(0.0)
                                    .max(0.0);
                                let after_pos = after_obs_by_program
                                    .get(view.reference)
                                    .copied()
                                    .unwrap_or(0.0)
                                    .max(0.0);
                                before_pos + after_pos
                            } else {
                                0.0
                            };
                            (decision.dispatched_private_tokens() + retained + positive_delta)
                                .min(max_private)
                        };
                        accounted.insert(view.reference.clone(), tokens);
                    }
                    accounted
                } else {
                    HashMap::new()
                };
            let observation = state.observations.entry(target_id.clone()).or_default();
            if mixed_traffic_regular && running > 0 && native_used_tokens.is_some() {
                if deltas_complete {
                    // Releases, cancels, or pauses that completed at or before
                    // `raw.observed_at` may already be excluded from
                    // `native_used_tokens`. Do not allow them to subtract into
                    // ordinary non-Program traffic; only Acting Programs that
                    // were explicitly added via `active_acting_private_tokens`
                    // may cancel their own checkpoint acting reservation.
                    let reconciled_before_obs: f64 = before_or_at_obs
                        .into_iter()
                        .map(|(program, net_delta)| {
                            let floor = program
                                .as_ref()
                                .and_then(|p| checkpoint.active_acting_programs.get(p))
                                .map_or(0.0, |&acting_tokens| -acting_tokens);
                            net_delta.max(floor)
                        })
                        .sum();
                    // Releases, cancels, or pauses after `raw.observed_at` for
                    // an undispatched Reasoning Program whose undispatched
                    // tokens were already omitted from `still_undispatched_tokens`
                    // must not double-subtract those omitted tokens into
                    // ordinary non-Program traffic.
                    let reconciled_after_obs: f64 = after_obs_unattributed
                        + after_obs_by_program
                            .into_iter()
                            .map(|(program, net_delta)| {
                                if net_delta < 0.0 {
                                    let omitted =
                                        omitted_undispatched.get(&program).copied().unwrap_or(0.0);
                                    if omitted > 0.0 {
                                        return (net_delta + omitted).min(0.0);
                                    }
                                }
                                net_delta
                            })
                            .sum::<f64>();
                    observation.active_program_token_delta =
                        reconciled_before_obs + reconciled_after_obs;
                } else {
                    observation.active_program_token_delta =
                        (observation.active_program_token_delta - checkpoint.ledger_checkpoint)
                            .max(0.0);
                }
            } else {
                observation.active_program_token_delta -= checkpoint.ledger_checkpoint;
            }
            observation
                .pending_usage_deltas
                .retain(|event| event.seq > checkpoint.delta_seq);
            observation.accounted_program_tokens = accounted_program_tokens;
            observation.kv_cache_usage = raw.kv_cache_usage;
            observation.running_requests = raw.running_requests;
            observation.waiting_requests = raw.waiting_requests;
            observation.router_active_reasoning_programs = checkpoint.active_reasoning_programs;
            observation.router_active_reasoning_requests = checkpoint.active_reasoning_requests;
            observation.estimated_active_reasoning_tokens = estimated_reasoning_tokens;
            observation.estimated_active_program_tokens = estimated_active_program_tokens;
            observation.reserved_at_sample = checkpoint.active_reasoning_private_tokens
                + checkpoint.active_acting_private_tokens;
            if self.capacity_first()
                && (checkpoint.protect_reservations
                    || checkpoint.reservation_revision != observation.reservation_revision)
            {
                observation.protect_reservations();
            }
            observation.source = checkpoint.source.clone();
            observation.observed_at = Some(raw.observed_at);
            let estimated_active_program_tokens = observation.estimated_active_program_tokens;
            let active_program_token_delta = observation.active_program_token_delta;
            let estimated_total_tokens = self.target_usage(&state, &target_id, raw.observed_at);
            debug!(
                event = "capacity_observation",
                target = %target_id,
                kv_cache_usage = ?raw.kv_cache_usage,
                native_used_tokens = ?native_used_tokens,
                vllm_running_requests = ?raw.running_requests,
                vllm_waiting_requests = ?raw.waiting_requests,
                router_active_reasoning_programs = checkpoint.active_reasoning_programs,
                router_active_reasoning_requests = checkpoint.active_reasoning_requests,
                estimated_reasoning_tokens = ?estimated_reasoning_tokens,
                active_acting_private_tokens = checkpoint.active_acting_private_tokens,
                observed_active_program_tokens = ?estimated_active_program_tokens,
                active_program_token_delta,
                estimated_total_tokens,
                capacity_tokens = ?self.config.progress_ttl.token_capacity,
                "Program scheduling diagnostic"
            );
        }
        self.wake_capacity_waiters(&state);
    }

    pub(super) fn binding_candidates(
        &self,
        state: &ProgramSchedulerState,
        identity: &ProgramIdentity,
        now: Instant,
    ) -> Vec<ProgramBindingCandidate> {
        self.binding_candidates_for(state, identity, now, CandidateScope::Existing)
    }

    /// A capacity-first request can reuse the placement scan for the exact
    /// admission gate. Legacy callers only need the aggregate counters.
    pub(super) fn binding_candidates_for(
        &self,
        state: &ProgramSchedulerState,
        identity: &ProgramIdentity,
        now: Instant,
        scope: CandidateScope<'_>,
    ) -> Vec<ProgramBindingCandidate> {
        let (mut estimated_context_tokens, demand) = match scope {
            CandidateScope::New(tokens) => (tokens, None),
            CandidateScope::Existing => (0, None),
            CandidateScope::Eligible(demand) => (0, Some(demand)),
        };
        let Some(target_ids) = state.model_targets.get(identity.model_pool()) else {
            return Vec::new();
        };
        let decision = state
            .runtime
            .current(identity)
            .and_then(|program| state.decisions.get(program));
        let mut summaries = target_ids
            .iter()
            .map(|target_id| (target_id.as_str(), BindingRuntimeSummary::default()))
            .collect::<HashMap<_, _>>();
        for program in state.runtime.iter_views() {
            if matches!(scope, CandidateScope::Existing)
                && program.reference.model_pool() == identity.model_pool()
                && program.reference.program_id() == identity.program_id()
            {
                estimated_context_tokens = program.estimated_context_tokens;
            }
            if program.state == ProgramState::Active {
                if let Some(summary) = program
                    .placement
                    .and_then(|target_id| summaries.get_mut(target_id))
                {
                    summary.active_programs += 1;
                    if demand.is_some() {
                        summary.active.push(program);
                    }
                    if let Some(decision) = state.decisions.get(program.reference) {
                        summary.router_usage +=
                            decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens);
                    }
                }
            }
            let Some(decision) = state.decisions.get(program.reference) else {
                continue;
            };
            let Some(target_id) = decision.last_target.as_deref() else {
                continue;
            };
            let Some(summary) = summaries.get_mut(target_id) else {
                continue;
            };
            let private_tokens =
                decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens);
            if program.state == ProgramState::Active || program.status == ProgramStatus::Reasoning {
                summary.accounted_programs += 1;
                summary.accounted_tokens += private_tokens;
            }
            if program.state == ProgramState::Paused
                && program.status == ProgramStatus::Reasoning
                && program.placement.is_none()
                && program.waiting_requests > 0
                && decision.completed_requests == 0
            {
                summary.pending_new_program_tokens += private_tokens;
            }
        }
        let required_tokens = estimated_context_tokens
            .saturating_add(self.config.progress_ttl.decode_buffer_tokens)
            as f64;
        let capacity = self.config.progress_ttl.token_capacity;
        target_ids
            .iter()
            .filter_map(|target_id| {
                if decision.is_some_and(|decision| !decision.target_is_eligible(target_id))
                    || (demand.is_some() && !self.rank_observations_allow(state, target_id, now))
                {
                    return None;
                }
                let summary = &summaries[target_id.as_str()];
                let target_usage = self
                    .observed_usage_with(state, target_id, now, || summary.router_usage)
                    .unwrap_or(summary.router_usage);
                let immediately_admissible = if let Some(demand) = demand {
                    if !self.binding_reservation_fits(state, target_id, now, demand.required_tokens)
                    {
                        return None;
                    }
                    self.plan_for_rank(state, target_id, demand, &summary.active, target_usage)?;
                    true
                } else {
                    summary.active_programs.saturating_add(1)
                        <= self.config.max_active_programs_per_target
                        && capacity.is_none_or(|capacity| {
                            target_usage + required_tokens
                                <= capacity as f64 * self.config.progress_ttl.low_watermark_ratio
                        })
                };
                Some(ProgramBindingCandidate {
                    target_id: target_id.clone(),
                    accounted_programs: summary.accounted_programs,
                    accounted_tokens: summary.accounted_tokens,
                    capacity_tokens: self.config.progress_ttl.token_capacity,
                    kv_pressure: capacity.map_or(0.0, |capacity| {
                        if capacity == 0 {
                            1.0
                        } else {
                            ((target_usage + summary.pending_new_program_tokens) / capacity as f64)
                                .clamp(0.0, 1.0)
                        }
                    }),
                    immediately_admissible,
                })
            })
            .collect()
    }

    pub(super) fn ensure_decision_state(
        &self,
        state: &mut ProgramSchedulerState,
        identity: &ProgramIdentity,
        reference: ProgramRef,
        context: impl Into<ContextTokens>,
        now: Instant,
        home_target: Option<String>,
    ) {
        let context = context.into();
        let _ = state.lineage.observe(
            identity.model_pool(),
            identity.program_id(),
            identity.parent_program_id(),
            identity.root_program_id(),
        );
        let request_scoped = self.config.pd_mode || self.capacity_first();
        let runtime = state.runtime.view(&reference);
        // Keep the paid budget until the returning head passes its growth check.
        let preserve_budget = request_scoped
            && runtime.is_some_and(|p| {
                p.waiting_requests > 1
                    || p.in_flight_requests > 0
                    || (self.capacity_first() && p.state == ProgramState::Active)
            });
        if let Some(target) = home_target.as_deref() {
            state.bindings.commit(identity, target);
        }
        let decision = match state.decisions.entry(reference) {
            Entry::Occupied(entry) => {
                let decision = entry.into_mut();
                if let Some(target) = home_target {
                    decision.last_target = Some(target.clone());
                    decision.home_target = Some(target);
                }
                if !preserve_budget {
                    // Only growth or an equal arrival invalidates a pending shrink.
                    if request_scoped || context.tokens() >= decision.context.tokens() {
                        decision.context_shrink_observations = 0;
                    }
                    decision.context = if request_scoped {
                        context
                    } else {
                        decision.context.max_with(context)
                    };
                    decision.output_token_reservation =
                        identity.request_hints().expected_output_tokens;
                }
                decision.step_id = identity
                    .step_id()
                    .unwrap_or_else(|| decision.step_id.saturating_add(1));
                decision
            }
            Entry::Vacant(entry) => {
                let mut decision = ProgramDecisionState::new(
                    identity.placement_key().to_string(),
                    identity.placement_hash_key().to_string(),
                    home_target,
                    context,
                    now,
                );
                decision.output_token_reservation = identity.request_hints().expected_output_tokens;
                decision.step_id = identity.step_id().unwrap_or(0);
                entry.insert(decision)
            }
        };
        decision.task_id = identity.task_id().map(str::to_string);
        decision.session_id = identity.session_id().map(str::to_string);
        decision.agent_id = identity.agent_id().map(str::to_string);
        decision.parent_program_id = identity.parent_program_id().map(str::to_string);
        decision.blocks_parent = identity.blocks_parent();
        decision.expected_resume = identity.expected_resume();
        decision.agent_role = identity.agent_role().map(str::to_string);
        decision.spawn_reason = identity.spawn_reason().map(str::to_string);
        decision.workflow_profile_id = identity.workflow_profile_id().map(str::to_string);
        decision.profile_version = identity.profile_version().map(str::to_string);
    }

    pub(crate) fn observation_is_fresh(
        &self,
        observation: &RankObservationState,
        now: Instant,
    ) -> bool {
        observation.current_sample_at().is_some_and(|observed_at| {
            now.saturating_duration_since(observed_at)
                <= self.config.metrics_interval.saturating_mul(3)
        })
    }

    pub(crate) fn capacity_accounting_source(
        &self,
        observation: Option<&RankObservationState>,
        now: Instant,
    ) -> CapacityAccountingSource {
        let Some(observation) = observation else {
            return CapacityAccountingSource::RouterLedgerMissingObservation;
        };
        let Some(observed_at) = observation.current_sample_at() else {
            return CapacityAccountingSource::RouterLedgerMissingObservation;
        };
        if now.saturating_duration_since(observed_at)
            > self.config.metrics_interval.saturating_mul(3)
        {
            return CapacityAccountingSource::RouterLedgerStaleObservation;
        }
        if observation.estimated_active_program_tokens.is_none() {
            return CapacityAccountingSource::RouterLedgerMissingTokenEstimate;
        }
        CapacityAccountingSource::BackendObservation
    }

    pub(super) fn report_capacity_accounting_transitions(
        &self,
        state: &mut ProgramSchedulerState,
        now: Instant,
    ) {
        let target_ids = state.targets.keys().cloned().collect::<Vec<_>>();
        for target_id in target_ids {
            let source = self.capacity_accounting_source(state.observations.get(&target_id), now);
            let observation = state.observations.entry(target_id.clone()).or_default();
            let previous = observation.reported_capacity_source.replace(source);
            if previous == Some(source) {
                continue;
            }
            let observation_age_seconds = observation
                .observed_at
                .map(|observed_at| now.saturating_duration_since(observed_at).as_secs_f64());
            if source == CapacityAccountingSource::BackendObservation {
                if let Some(previous) = previous {
                    info!(
                        event = "capacity_observation_recovered",
                        target = %target_id,
                        previous_capacity_accounting_source = previous.as_str(),
                        capacity_accounting_source = source.as_str(),
                        observation_age_seconds = ?observation_age_seconds,
                        "Program scheduling resumed backend-observation capacity accounting"
                    );
                }
            } else {
                warn!(
                    event = "capacity_observation_fallback",
                    target = %target_id,
                    previous_capacity_accounting_source = previous.map(|value| value.as_str()),
                    capacity_accounting_source = source.as_str(),
                    observation_age_seconds = ?observation_age_seconds,
                    freshness_threshold_seconds = self.config.metrics_interval.saturating_mul(3).as_secs_f64(),
                    "Program scheduling is using Router-ledger capacity accounting"
                );
            }
        }
    }

    pub(super) fn target_usage(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        now: Instant,
    ) -> f64 {
        self.observed_target_usage(state, target_id, now)
            .unwrap_or_else(|| self.logical_target_usage(state, target_id))
    }

    fn logical_target_usage(&self, state: &ProgramSchedulerState, target_id: &str) -> f64 {
        state
            .runtime
            .iter_views()
            .filter(|program| {
                program.state == ProgramState::Active && program.placement == Some(target_id)
            })
            .filter_map(|program| state.decisions.get(program.reference))
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
            .sum()
    }

    pub(super) fn observed_target_usage(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        now: Instant,
    ) -> Option<f64> {
        self.observed_usage_with(state, target_id, now, || {
            self.logical_target_usage(state, target_id)
        })
    }

    pub(super) fn observed_usage_with(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        now: Instant,
        logical: impl FnOnce() -> f64,
    ) -> Option<f64> {
        if self.config.pd_mode {
            let observation = state
                .observations
                .get(target_id)
                .filter(|observation| self.observation_is_fresh(observation, now))?;
            let native = observation
                .kv_cache_usage
                .zip(self.config.progress_ttl.token_capacity)
                .map(|(usage, capacity)| usage * capacity as f64)?;
            let logical = logical();
            // D metrics do not say which Program reservations they already
            // cover. The default adds both, so admission never runs ahead of
            // KV that may still be in prefill or between turns. With exclusive
            // accounting the two figures are treated as overlapping
            // observations of the same KV: native occupancy stays a floor and
            // the larger reservation set covers the sample lag.
            return Some(if self.config.pd_exclusive_capacity_accounting {
                native.max(logical)
            } else {
                native + logical
            });
        }
        state
            .observations
            .get(target_id)
            .filter(|observation| self.observation_is_fresh(observation, now))
            .and_then(|observation| {
                observation
                    .estimated_active_program_tokens
                    .map(|tokens| (tokens + observation.active_program_token_delta).max(0.0))
            })
    }

    /// Feed one prefill target's metrics sample (base URL keyed).
    ///
    /// Distinct P endpoints have no rank observation, so the warm-read gates
    /// read these per-target samples instead.
    pub fn observe_prefill_target(
        &self,
        target: &str,
        kv_usage: Option<f64>,
        running_requests: Option<usize>,
    ) {
        if !self.config.pd_mode {
            return;
        }
        let freshness = self
            .config
            .pd_prefill_kv_window
            .saturating_mul(3)
            .max(Duration::from_secs(3));
        let mut state = self.state.lock();
        // Drop samples of prefill targets that left the pool, so the map keeps
        // one entry per live P endpoint.
        state
            .prefill_targets
            .retain(|_, observation| observation.observed_at.elapsed() <= freshness);
        state.prefill_targets.insert(
            target.trim_end_matches('/').to_string(),
            super::scheduler_state::PrefillTargetObservation {
                kv_usage: kv_usage
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 1.0)),
                running_requests,
                observed_at: Instant::now(),
            },
        );
    }

    fn fresh_prefill_target(
        &self,
        target: &str,
    ) -> Option<super::scheduler_state::PrefillTargetObservation> {
        let state = self.state.lock();
        let observation = *state.prefill_targets.get(target.trim_end_matches('/'))?;
        let freshness = self
            .config
            .pd_prefill_kv_window
            .saturating_mul(3)
            .max(Duration::from_secs(3));
        (observation.observed_at.elapsed() <= freshness).then_some(observation)
    }

    /// Fresh P-target KV usage for the warm-read gate.
    pub fn pd_prefill_kv_usage(&self, target: &str) -> Option<f64> {
        self.fresh_prefill_target(target)?.kv_usage
    }

    /// Fresh P-target running requests for the warm-read gate.
    pub fn pd_prefill_load(&self, target: &str) -> Option<usize> {
        self.fresh_prefill_target(target)?.running_requests
    }

    /// Feed the current P KV-cache usage sample (maximum across P engines).
    ///
    /// Exclusive D accounting lets a rank admit until its own KV capacity
    /// fills, but every Program's prefill also competes for the shared P
    /// prefix cache. This sample is the P-side bound: once the P KV pool is
    /// under pressure the Program-count cap tightens back to the configured P
    /// prefill permits.
    pub fn observe_prefill_kv_usage(&self, kv_usage: f64) {
        if !self.config.pd_mode || !kv_usage.is_finite() {
            return;
        }
        let mut state = self.state.lock();
        let previous_cap = self.effective_active_cap(&state);
        state.prefill_pressure = Some(PrefillPressure {
            kv_usage: kv_usage.clamp(0.0, 1.0),
            observed_at: Instant::now(),
        });
        if self.effective_active_cap(&state) > previous_cap {
            self.wake_capacity_waiters(&state);
        }
    }

    /// Whether P KV pressure currently exceeds the configured watermark.
    ///
    /// Unknown or stale samples keep the guard disengaged.
    pub(super) fn prefill_pressure_high(&self, state: &ProgramSchedulerState) -> bool {
        if !self.config.pd_mode || self.config.pd_prefill_kv_high <= 0.0 {
            return false;
        }
        let freshness = self.config.pd_prefill_kv_window.saturating_mul(3);
        state.prefill_pressure.is_some_and(|pressure| {
            pressure.kv_usage >= self.config.pd_prefill_kv_high
                && pressure.observed_at.elapsed() <= freshness
        })
    }

    /// Effective Program-count cap for the current P state.
    ///
    /// Under P KV pressure the cap tightens to the P prefill permits so the
    /// shared P cache is not thrashed; otherwise the configured (or auto)
    /// limit applies.
    pub(super) fn effective_active_cap(&self, state: &ProgramSchedulerState) -> usize {
        if self.prefill_pressure_high(state) {
            return self
                .config
                .pd_prefill_permits
                .max(1)
                .min(self.config.max_active_programs_per_target);
        }
        self.config.max_active_programs_per_target
    }

    /// A partial prefill sample cannot fund a successor's reservation change.
    pub(super) fn protect_successor(&self, state: &mut ProgramSchedulerState, target: &str) {
        if !self.config.pd_mode {
            if let Some(sample) = state.observations.get_mut(target) {
                sample.mark_reservation_change();
            }
        }
    }

    pub(super) fn adjust_usage(
        state: &mut ProgramSchedulerState,
        target_id: &str,
        delta_tokens: f64,
    ) {
        Self::adjust_usage_for(state, target_id, None, delta_tokens, Instant::now());
    }

    pub(super) fn adjust_usage_for(
        state: &mut ProgramSchedulerState,
        target_id: &str,
        program: Option<&ProgramRef>,
        delta_tokens: f64,
        at: Instant,
    ) {
        state
            .observations
            .entry(target_id.to_string())
            .or_default()
            .record_usage_delta(program, delta_tokens, at);
    }
}

/// A new legacy arrival has no runtime record yet. Rebinding uses an
/// existing generation. Capacity-first binding prices the retained FIFO head.
pub(super) enum CandidateScope<'a> {
    New(usize),
    Existing,
    Eligible(&'a CapacityDemand),
}

#[derive(Debug, Default)]
struct BindingRuntimeSummary<'a> {
    active: Vec<RuntimeProgramViewRef<'a>>,
    accounted_programs: usize,
    accounted_tokens: f64,
    pending_new_program_tokens: f64,
    active_programs: usize,
    router_usage: f64,
}

/// Router-side fence captured before backend observation I/O.
#[derive(Debug, Clone, Default)]
pub struct BackendObservationEpoch {
    target_snapshot_revision: u64,
    checkpoints: HashMap<String, ObservationCheckpoint>,
}

impl BackendObservationEpoch {
    /// Bind both the in-flight scrape and its cached sample to the exact
    /// registration. A rank lost before collection is excluded for this round.
    pub(crate) fn guard_sources<F: Fn() -> bool + Send + Sync + 'static>(
        &mut self,
        mut capture: impl FnMut(&str) -> Option<F>,
    ) {
        self.checkpoints.retain(|id, checkpoint| {
            checkpoint.source =
                capture(id).map(|check| ObservationSource(std::sync::Arc::new(check)));
            checkpoint.source.is_some()
        });
    }
}

#[derive(Debug, Clone, Default)]
struct ObservationCheckpoint {
    source: Option<ObservationSource>,
    ledger_checkpoint: f64,
    reservation_revision: u64,
    delta_seq: u64,
    active_reasoning_programs: usize,
    dispatched_reasoning_programs: Vec<ProgramRef>,
    active_reasoning_requests: usize,
    protect_reservations: bool,
    active_reasoning_private_tokens: f64,
    undispatched_reasoning_tokens: HashMap<ProgramRef, (f64, u64)>,
    active_acting_programs: HashMap<ProgramRef, f64>,
    active_acting_private_tokens: f64,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::ProgressTtlConfig;
    use crate::program_core::{ProgramBindingStrategy, ProgramIdentity};
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;

    #[tokio::test]
    async fn shrink_confirmation_survives_smaller_arrivals() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(1_000_000);
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"program","expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let first = scheduler
            .acquire(
                identity.clone(),
                crate::program_core::ContextTokens::estimated(100_000),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        {
            let mut state = scheduler.test_ledger().state.lock();
            let decision = state.decisions.get_mut(first.program()).expect("decision");
            decision.context_shrink_observations = 2;
        }
        // A smaller arrival is exactly what compaction looks like; it must not
        // erase the confirmations that are still being collected.
        let smaller = scheduler.resolve_arrival_tokens(
            "model",
            crate::program_core::ArrivalTokenFacts::estimated_only(20_000),
        );
        scheduler
            .acquire(identity, smaller, std::slice::from_ref(&target), None)
            .await
            .unwrap();
        let state = scheduler.test_ledger().state.lock();
        let decision = state.decisions.get(first.program()).expect("decision");
        assert_eq!(decision.context.tokens(), 100_000);
        assert_eq!(decision.context_shrink_observations, 2);
    }

    #[test]
    fn observation_epoch_preserves_post_checkpoint_delta() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(1000);
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let epoch = scheduler.begin_observation(std::slice::from_ref(&target));
        {
            let mut state = scheduler.test_ledger().state.lock();
            Admission::adjust_usage(&mut state, "rank-0", 50.0);
        }
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: "rank-0".into(),
                base_url: "http://worker".into(),
                dp_rank: Some(0),
                kv_cache_usage: Some(0.5),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            scheduler
                .test_ledger()
                .target_usage(&state, "rank-0", Instant::now()),
            550.0
        );
    }

    #[test]
    fn stale_observation_epoch_cannot_restore_removed_target() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let epoch = scheduler.begin_observation(std::slice::from_ref(&target));
        scheduler.sync_targets("model", &[]);
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: target.id.clone(),
                base_url: target.base_url.clone(),
                dp_rank: target.dp_rank,
                kv_cache_usage: Some(0.5),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let state = scheduler.test_ledger().state.lock();
        assert!(!state.targets.contains_key(&target.id));
        assert!(!state.observations.contains_key(&target.id));
    }

    #[test]
    fn stale_observation_epoch_cannot_cross_remove_and_readd() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let epoch = scheduler.begin_observation(std::slice::from_ref(&target));
        scheduler.sync_targets("model", &[]);
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: target.id.clone(),
                base_url: target.base_url.clone(),
                dp_rank: target.dp_rank,
                kv_cache_usage: Some(0.5),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state
                .observations
                .get(&target.id)
                .and_then(|observation| observation.kv_cache_usage),
            None
        );
    }

    #[test]
    fn cache_aware_cold_burst_accounts_bound_unadmitted_programs() {
        let config = ProgramSchedulerConfig {
            binding_strategy: ProgramBindingStrategy::CacheAware,
            progress_ttl: ProgressTtlConfig {
                token_capacity: Some(1_000),
                ..ProgressTtlConfig::default()
            },
            ..ProgramSchedulerConfig::default()
        };
        let scheduler = ProgramScheduler::new(config);
        let targets = [
            ProgramTarget {
                id: "rank-0".into(),
                base_url: "http://worker-0".into(),
                dp_rank: Some(0),
            },
            ProgramTarget {
                id: "rank-1".into(),
                base_url: "http://worker-1".into(),
                dp_rank: Some(1),
            },
        ];
        scheduler.sync_targets("model", &targets);
        let identity = |program: &str| {
            ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context":{
                    "program_id":program,"task_id":null,"expected_resume":true
                }}})),
                Some("model"),
            )
            .unwrap()
            .unwrap()
        };
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let first = identity("first");
        let first_handle = state.runtime.retain_request(
            &first,
            crate::program_core::ContextTokens::estimated(100),
            Some("cold-a"),
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            Some("cold-a"),
        );
        let second = identity("second");
        let second_handle = state.runtime.retain_request(
            &second,
            crate::program_core::ContextTokens::estimated(100),
            Some("cold-b"),
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            Some("cold-b"),
        );
        assert_eq!(
            state.decisions[first_handle.program()]
                .last_target
                .as_deref(),
            Some("rank-0")
        );
        assert_eq!(
            state.decisions[second_handle.program()]
                .last_target
                .as_deref(),
            Some("rank-1")
        );
    }

    #[test]
    fn omitted_step_advances_the_previous_program_step() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let identity = |step_id: Option<u64>| {
            ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context":{
                    "program_id":"program",
                    "task_id":null,
                    "expected_resume":true,
                    "step_id":step_id
                }}})),
                Some("model"),
            )
            .unwrap()
            .unwrap()
        };
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let explicit = identity(Some(7));
        let handle = state.runtime.retain_request(
            &explicit,
            crate::program_core::ContextTokens::estimated(100),
            None,
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &explicit,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            None,
        );
        let inferred = identity(None);
        state.runtime.retain_request(
            &inferred,
            crate::program_core::ContextTokens::estimated(110),
            None,
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &inferred,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(110),
            now,
            None,
        );
        assert_eq!(state.decisions[handle.program()].step_id, 8);
    }

    #[tokio::test]
    async fn removed_target_invalidates_placement_and_rebinds_program() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let old_target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://old".into(),
            dp_rank: Some(0),
        };
        let new_target = ProgramTarget {
            id: "rank-1".into(),
            base_url: "http://new".into(),
            dp_rank: Some(1),
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"p","task_id":null,"expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(
                identity.clone(),
                crate::program_core::ContextTokens::estimated(100),
                std::slice::from_ref(&old_target),
                None,
            )
            .await
            .unwrap();
        let queued = scheduler
            .register(identity, 100.into(), None, None)
            .unwrap();
        scheduler.sync_targets("model", std::slice::from_ref(&new_target));
        queued.wait_for_change().await.unwrap();
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(state.runtime.placement(dispatch.program()), None);
        assert_eq!(
            state.runtime.state(dispatch.program()),
            Some((ProgramState::Paused, ProgramStatus::Reasoning))
        );
        assert_eq!(
            state.decisions[dispatch.program()].last_target.as_deref(),
            Some("rank-1")
        );
    }
}
