//! Request retention and rank-local Program admission.
//!
//! This module owns request-scoped ordering hints, yield-aware resume order,
//! and capacity checks. Global Queue placement is implemented separately.

use super::output_length;
use super::runtime::RuntimeProgramViewRef;
use super::scheduler::{Admission, CandidateScope};
use super::scheduler_state::{ProgramDecisionState, ProgramPauseReason, ProgramSchedulerState};
use super::transaction::AdmissionTransaction;
use super::ContextTokens;
use super::ProgramResumeOrder;
use super::{
    BatchGainInputs, ContinuitySample, ProgramDispatch, ProgramIdentity, ProgramRef,
    ProgramRequestHandle, ProgramState, ProgramStatus, ScheduleError,
};
use crate::config::types::PredictionMode;
use crate::metrics::{AgentAwareAdmissionMetrics, RouterMetrics};
use crate::program_core::binding::ProgramTargetEligibility;
use std::time::Instant;
use std::{cmp::Ordering, sync::Arc};
use tracing::{debug, info};

/// Demand belongs to the FIFO head and is independent of a candidate rank.
pub(super) struct CapacityDemand {
    context_tokens: usize,
    required_tokens: f64,
    shared_prefix_tokens: usize,
    forced: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RankAdmissionPlan {
    pub(crate) used_tokens: f64,
    pub(crate) required_tokens: f64,
    pub(crate) reserve_tokens: f64,
    pub(crate) capacity_tokens: Option<usize>,
    pub(crate) forced: bool,
    pub(crate) batch_gain: bool,
}

/// This value owns cancellation from registration up to synchronous dispatch.
/// The FIFO handle and prediction keys always describe the same arrival.
pub(crate) struct WaitingTurn<'a> {
    guard: AdmissionGuard<'a>,
    routing_text: Option<String>,
    deadline: Instant,
    expected_resume: bool,
    has_target_eligibility: bool,
    pending_output_prediction: Option<output_length::PendingOutputPrediction>,
    return_time_keys: Vec<super::prediction_profile::ReturnTimeKey>,
}

/// An arrival stays inside one synchronous transaction until the legacy
/// home is known or the unbound capacity waiter has been registered.
pub(crate) struct Arrival<'a> {
    tx: AdmissionTransaction<'a>,
    identity: ProgramIdentity,
    context: ContextTokens,
    routing_text: Option<String>,
    arrived_at: Instant,
    target_eligibility: Option<Arc<dyn ProgramTargetEligibility>>,
}

impl Admission {
    pub(crate) fn arrive(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        routing_text: Option<String>,
    ) -> Arrival<'_> {
        let arrived_at = Instant::now();
        let tx = self.transaction();
        // Settlement can revoke a fingerprint between resolution and registration.
        let context = self.revalidate_context(&tx.state, identity.model_pool(), context);
        Arrival {
            tx,
            identity,
            context,
            routing_text,
            arrived_at,
            target_eligibility: None,
        }
    }
}

impl<'a> Arrival<'a> {
    pub(crate) fn with_target_eligibility(
        mut self,
        target_eligibility: Option<Arc<dyn ProgramTargetEligibility>>,
    ) -> Self {
        self.target_eligibility = target_eligibility;
        self
    }

    fn needs_home(&self) -> bool {
        let state = &self.tx.state;
        !self.tx.ledger.capacity_first()
            && state
                .runtime
                .current(&self.identity)
                .and_then(|program| state.decisions.get(program))
                .is_none_or(|decision| decision.last_target.is_none())
    }

    pub(crate) fn initial_placement(
        &self,
    ) -> Option<(
        &ProgramIdentity,
        Vec<super::ProgramBindingCandidate>,
        Option<&str>,
    )> {
        if !self.needs_home() {
            return None;
        }
        let mut candidates = self.tx.ledger.binding_candidates_for(
            &self.tx.state,
            &self.identity,
            self.arrived_at,
            CandidateScope::New(self.context.tokens()),
        );
        if let Some(eligibility) = &self.target_eligibility {
            candidates.retain(|candidate| eligibility.allows(&candidate.target_id));
        }
        Some((&self.identity, candidates, self.routing_text.as_deref()))
    }

    pub(crate) fn register(self, home: Option<String>) -> Result<WaitingTurn<'a>, ScheduleError> {
        if home.is_none() && self.needs_home() {
            return Err(ScheduleError::NoTargets);
        }
        let Arrival {
            mut tx,
            identity,
            context,
            routing_text,
            arrived_at,
            target_eligibility,
        } = self;
        let ledger = tx.ledger;
        let expected_resume = identity.expected_resume();
        let has_target_eligibility = target_eligibility.is_some();
        let (handle, pending_output_prediction, return_time_keys) = {
            let state = &mut *tx.state;
            // No FIFO entry or generation exists for a rejected recommendation.
            // The caller cannot assign an early home on the capacity-first path.
            if let Some(target) = &home {
                if ledger.capacity_first()
                    || !state
                        .model_targets
                        .get(identity.model_pool())
                        .is_some_and(|targets| targets.contains(target))
                    || target_eligibility
                        .as_ref()
                        .is_some_and(|eligibility| !eligibility.allows(target))
                {
                    return Err(ScheduleError::NoTargets);
                }
            }
            let handle = state.runtime.retain_request(
                &identity,
                context,
                routing_text.as_deref(),
                arrived_at,
            );
            let reference = handle.program().clone();
            let continuity = state
                .runtime
                .view(&reference)
                .filter(|runtime| runtime.in_flight_requests == 0)
                .and_then(|_| {
                    state.decisions.get(&reference).and_then(|decision| {
                        decision.last_request_finished_at.map(|finished_at| {
                            (
                                decision.last_target.clone(),
                                ContinuitySample {
                                    interval_seconds: arrived_at
                                        .saturating_duration_since(finished_at)
                                        .as_secs_f64(),
                                    cache_miss_impact_seconds: decision
                                        .last_cache_miss_impact_seconds,
                                },
                                decision.pending_return_prediction.clone(),
                            )
                        })
                    })
                });
            if let Some((target_id, sample, pending_prediction)) = continuity {
                if sample.interval_seconds.is_finite() && sample.interval_seconds >= 0.0 {
                    if let Some(target_id) = target_id.as_deref() {
                        let factors = state.rank_factors.entry(target_id.to_string()).or_default();
                        debug!(
                            event = "continuity_sample",
                            program = %reference.redacted_id(),
                            target = %target_id,
                            interval_seconds = sample.interval_seconds,
                            previous_cache_miss_impact_seconds = sample.cache_miss_impact_seconds,
                            window_samples_before = factors.continuity_sample_count(),
                            window_complete_before = factors.continuity_window_complete(
                                ledger.config.progress_ttl.stats_window_size
                            ),
                            "Program scheduling diagnostic"
                        );
                        RouterMetrics::record_agent_aware_request_interval(
                            target_id,
                            sample.interval_seconds,
                        );
                        factors
                            .push_continuity(sample, ledger.config.progress_ttl.stats_window_size);
                    }
                    if ledger.config.prediction_profile.mode != PredictionMode::Off {
                        if let Some(pending) = pending_prediction {
                            if let Some(target_id) = target_id.as_deref() {
                                RouterMetrics::record_workflow_return_observation(
                                    target_id,
                                    sample.interval_seconds,
                                    pending
                                        .prediction
                                        .as_ref()
                                        .map(|prediction| prediction.probability),
                                    ledger.config.prediction_profile.return_time_horizon_seconds,
                                );
                            }
                            state
                                .prediction_profiles
                                .observe_return(&pending.keys, sample.interval_seconds);
                            debug!(
                                event = "return_time_observed",
                                program = %reference.redacted_id(),
                                actual_seconds = sample.interval_seconds,
                                predicted_probability = pending
                                    .prediction
                                    .as_ref()
                                    .map(|prediction| prediction.probability),
                                predicted_ttl_seconds = pending
                                    .prediction
                                    .as_ref()
                                    .map(|prediction| prediction.suggested_ttl_seconds),
                                "Workflow prediction shadow observation"
                            );
                        }
                    }
                    if let Some(decision) = state.decisions.get_mut(&reference) {
                        decision.pending_return_prediction = None;
                        decision.last_return_actual_seconds = Some(sample.interval_seconds);
                    }
                }
            }
            let previous_tokens = state.decisions.get(&reference).map_or(0.0, |decision| {
                decision.private_tokens(ledger.config.progress_ttl.decode_buffer_tokens)
            });
            let assigns_home = home.is_some();
            ledger.ensure_decision_state(
                state,
                &identity,
                reference.clone(),
                context,
                arrived_at,
                home,
            );
            if let Some(eligibility) = target_eligibility {
                state
                    .decisions
                    .get_mut(&reference)
                    .unwrap()
                    .target_eligibility = Some(eligibility);
            }
            // Snapshot after assigning the arrival's explicit or inferred step, while
            // holding the lock. Queuing and later arrivals must not change these keys.
            let return_time_keys = if ledger.config.prediction_profile.mode != PredictionMode::Off {
                super::return_time::keys_for_decision(
                    &state.decisions[&reference],
                    identity.model_pool(),
                    &ledger.config.prediction_profile,
                )
            } else {
                Vec::new()
            };
            let mut pending_output_prediction = None;
            if ledger.config.prediction_profile.mode != PredictionMode::Off {
                let keys = output_length::keys_for_request(&identity);
                let prediction = state.prediction_profiles.predict_output(
                    &keys,
                    ledger.config.prediction_profile.output_length_quantile,
                    ledger.config.prediction_profile.output_length_min_support,
                    ledger.config.prediction_profile.output_length_tail_samples,
                    ledger.config.prediction_profile.prior_weight,
                    ledger.config.prediction_profile.stability_window_size,
                    ledger.config.prediction_profile.stability_tolerance,
                );
                debug!(
                    event = "output_length_prediction",
                    program = %reference.redacted_id(),
                    predicted_tokens = prediction.as_ref().map(|value| value.tokens),
                    support = prediction.as_ref().map(|value| value.support),
                    mature = prediction.as_ref().is_some_and(|value| value.mature),
                    backoff_level = prediction.as_ref().map(|value| value.backoff_level),
                    source = prediction
                        .as_ref()
                        .map(|value| value.source.as_str())
                        .unwrap_or("none"),
                    "Workflow prediction shadow result"
                );
                if let (Some(target_id), Some(prediction)) = (
                    state
                        .decisions
                        .get(&reference)
                        .and_then(|decision| decision.last_target.as_deref()),
                    prediction.as_ref(),
                ) {
                    RouterMetrics::record_workflow_output_prediction(
                        target_id,
                        prediction.source.as_str(),
                        prediction.tokens,
                        prediction.support,
                        prediction.mature,
                        prediction.backoff_level,
                    );
                }
                let pending = output_length::PendingOutputPrediction { keys, prediction };
                if let Some(decision) = state.decisions.get_mut(&reference) {
                    decision.latest_output_prediction = Some(pending.clone());
                }
                pending_output_prediction = Some(pending);
            }

            let current_tokens = state.decisions[&reference]
                .private_tokens(ledger.config.progress_ttl.decode_buffer_tokens);
            if let Some(placement) = state
                .runtime
                .view(&reference)
                .and_then(|program| program.placement)
            {
                let account_growth = state
                    .decisions
                    .get(&reference)
                    .is_some_and(|decision| !decision.pause_when_idle);
                if account_growth
                    && (current_tokens > previous_tokens
                        || ((ledger.config.pd_mode || ledger.capacity_first())
                            && current_tokens < previous_tokens))
                {
                    Admission::adjust_usage(state, &placement, current_tokens - previous_tokens);
                    if current_tokens < previous_tokens {
                        state.wake_capacity_waiters();
                    }
                }
            } else if assigns_home || state.runtime.is_front(&handle) {
                // A tail arrival can restore the home of a detached legacy head.
                ledger.queue_head(state, &reference);
            }
            // Sample once after the queue and its force deadline reflect this arrival.
            if let Some(shadow_tokens) = context.shadow_tokens() {
                ledger.record_shadow_admission(
                    state,
                    &identity,
                    &reference,
                    arrived_at,
                    shadow_tokens,
                );
            }
            if ledger.config.binding_only {
                ledger.activate_binding_only(state, &reference);
            } else {
                ledger.run_request_arrival_decisions(state, arrived_at);
            }
            (handle, pending_output_prediction, return_time_keys)
        };
        Ok(WaitingTurn {
            guard: AdmissionGuard::new(ledger, handle),
            routing_text,
            deadline: arrived_at
                .checked_add(ledger.config.queue_timeout)
                .unwrap_or(arrived_at),
            expected_resume,
            has_target_eligibility,
            pending_output_prediction,
            return_time_keys,
        })
    }
}

impl WaitingTurn<'_> {
    pub(crate) fn handle(&self) -> &ProgramRequestHandle {
        self.guard.handle()
    }
    pub(crate) fn has_target_eligibility(&self) -> bool {
        self.has_target_eligibility
    }
    pub(crate) fn check_deadline(&self) -> Result<(), ScheduleError> {
        if Instant::now() >= self.deadline {
            return Err(ScheduleError::QueueTimeout);
        }
        Ok(())
    }

    pub(crate) fn text(&self) -> Option<&str> {
        self.routing_text.as_deref()
    }
    pub(crate) fn binding_task(&self) -> Result<Option<super::BindingTask>, ScheduleError> {
        self.guard
            .scheduler
            .binding_task(self.handle(), self.expected_resume, self.deadline)
    }
    pub(crate) fn finish(mut self, mut dispatch: ProgramDispatch) -> ProgramDispatch {
        dispatch.attach_prediction_context(
            self.expected_resume,
            self.pending_output_prediction.take(),
            std::mem::take(&mut self.return_time_keys),
        );
        self.guard.disarm();
        dispatch
    }
    pub(crate) async fn wait_for_change(&self) -> Result<(), ScheduleError> {
        self.check_deadline()?;
        let ledger = self.guard.scheduler;
        let handle = self.handle();
        let wake_at = {
            let state = ledger.state.lock();
            if state.runtime.is_front(handle)
                && !ledger.waits_for_completion(&state, handle.program())
            {
                let now = Instant::now();
                let refresh = now
                    .checked_add(ledger.config.metrics_interval)
                    .unwrap_or(self.deadline)
                    .min(self.deadline);
                let force = state
                    .decisions
                    .get(handle.program())
                    .and_then(|decision| decision.force_resume_deadline)
                    .filter(|force| *force > now);
                match force {
                    Some(at)
                        if !ledger.config.pd_mode
                            && !state.capacity_waiters.contains(handle.program()) =>
                    {
                        at.min(self.deadline)
                    }
                    Some(at) => at.min(refresh),
                    None => refresh,
                }
            } else {
                self.deadline
            }
        };
        let timed_out = tokio::time::timeout_at(wake_at.into(), handle.notified())
            .await
            .is_err();
        self.check_deadline()?;
        // A topology change can notify a rebound legacy head before it has a
        // seat. Recheck admission now instead of sleeping until force-resume.
        if timed_out || !ledger.capacity_first() {
            let mut state = ledger.state.lock();
            if state.runtime.is_front(handle)
                && (timed_out || state.runtime.placement(handle.program()).is_none())
            {
                ledger.run_request_arrival_decisions(&mut state, Instant::now());
            }
        }
        Ok(())
    }
}

impl Admission {
    /// Commit a new pre-output retry attempt with an atomic resource recheck.
    /// Existing q is counted once. Force deadlines never bypass this gate.
    pub fn restart_pd_attempt(&self, old: &ProgramDispatch) -> Option<ProgramDispatch> {
        let now = Instant::now();
        let mut state = self.state.lock();
        if !self.config.pd_mode
            || !state.runtime.is_live_attempt(old)
            || !state.targets.contains_key(&old.target_id)
        {
            return None;
        }
        let observation = state.observations.get(&old.target_id)?;
        if !self.observation_is_fresh(observation, now) || observation.kv_cache_usage.is_none() {
            return None;
        }
        let waiting = observation.waiting_requests?;
        if self.config.admission_waiting_request_threshold > 0
            && waiting >= self.config.admission_waiting_request_threshold
        {
            return None;
        }
        let low = self.config.progress_ttl.token_capacity? as f64
            * self.config.progress_ttl.low_watermark_ratio;
        let active = state
            .runtime
            .iter_views()
            .filter(|p| {
                p.state == ProgramState::Active && p.placement == Some(old.target_id.as_str())
            })
            .count();
        if self.target_usage(&state, &old.target_id, now) > low
            || active > self.config.max_active_programs_per_target
        {
            return None;
        }
        state.runtime.restart_attempt(old, now)
    }

    fn activate_binding_only(&self, state: &mut ProgramSchedulerState, program: &ProgramRef) {
        if state
            .runtime
            .view(program)
            .is_some_and(|view| view.state == ProgramState::Active)
        {
            state.runtime.notify_front(program);
            return;
        }
        let Some(target_id) = state
            .decisions
            .get(program)
            .and_then(|decision| decision.last_target.clone())
        else {
            return;
        };
        self.commit_admission(
            state,
            program,
            &target_id,
            RankAdmissionPlan {
                used_tokens: 0.0,
                required_tokens: 0.0,
                reserve_tokens: 0.0,
                capacity_tokens: self.config.progress_ttl.token_capacity,
                forced: false,
                batch_gain: false,
            },
            Instant::now(),
        );
    }

    /// Transfer only the portion of a legacy reservation the next head can
    /// use. Any growth must pass its own check at dispatch. PD and
    /// capacity-first already recheck the full amount before dispatch.
    pub(super) fn successor_output_reservation(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
    ) -> Option<usize> {
        let next = state
            .runtime
            .front_request_hints(program)?
            .expected_output_tokens;
        if !self.config.pd_mode
            && !self.capacity_first()
            && state.runtime.placement(program).is_some()
        {
            let held = state.decisions.get(program)?.output_token_reservation;
            let buffer = self.config.progress_ttl.decode_buffer_tokens;
            if next.unwrap_or(buffer) > held.unwrap_or(buffer) {
                return held;
            }
        }
        next
    }

    pub(crate) fn cancel_retained_request(&self, handle: &ProgramRequestHandle) {
        let mut state = self.state.lock();
        let before = state.runtime.view(handle.program());
        let before_tokens = state
            .decisions
            .get(handle.program())
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens));
        let Some(was_front) = state.runtime.withdraw_request(handle) else {
            return;
        };
        if was_front {
            state.binding_started.remove(handle.program());
        }
        if was_front && !self.waits_for_completion(&state, handle.program()) {
            state.runtime.notify_front(handle.program());
        }
        let after = state.runtime.view(handle.program());
        let request_scoped = self.config.pd_mode || self.capacity_first();
        if (request_scoped || (was_front && !self.config.binding_only))
            && after
                .as_ref()
                .is_some_and(|view| view.in_flight_requests == 0)
        {
            let next_output = self.successor_output_reservation(&state, handle.program());
            if let Some(decision) = state.decisions.get_mut(handle.program()) {
                decision.output_token_reservation = next_output;
            }
            if request_scoped {
                self.adopt_front_context(&mut state, handle.program());
            }
        }
        let after_tokens = state
            .decisions
            .get(handle.program())
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens));
        if let (Some(before), Some(after), Some(tokens), Some(next_tokens), Some(target_id)) = (
            before,
            after,
            before_tokens,
            after_tokens,
            state
                .decisions
                .get(handle.program())
                .and_then(|decision| decision.last_target.clone()),
        ) {
            if before.state == ProgramState::Active && after.state == ProgramState::Paused {
                Self::adjust_usage(&mut state, &target_id, -tokens);
                if let Some(decision) = state.decisions.get_mut(handle.program()) {
                    let now = Instant::now();
                    decision.paused_at = Some(now);
                    decision.last_pause_reason = Some(ProgramPauseReason::RequestCancelled);
                    decision.rounds_since_activation = 0;
                    decision.pause_when_idle = false;
                    Self::restart_shared_prefix_freshness(decision, now);
                }
            } else if next_tokens != tokens
                && before.state == ProgramState::Active
                && after.state == ProgramState::Active
            {
                Self::adjust_usage(&mut state, &target_id, next_tokens - tokens);
            }
        }
        let program = handle.program();
        let keep_queued = state
            .runtime
            .view(program)
            .is_some_and(|view| view.waiting_requests > 0);
        if !keep_queued {
            state.capacity_waiters.remove(program);
            for queue in state.rank_queues.values_mut() {
                queue.retain(|queued| queued != program);
            }
            for queue in state.global_queues.values_mut() {
                queue.retain(|queued| queued != program);
            }
        } else if was_front && state.runtime.placement(program).is_none() {
            self.queue_head(&mut state, program);
        }
        let remove_unstarted = state
            .runtime
            .view(program)
            .is_some_and(|view| view.in_flight_requests == 0 && view.waiting_requests == 0)
            && state
                .decisions
                .get(program)
                .is_some_and(|decision| decision.completed_requests == 0);
        if remove_unstarted {
            self.release_program(&mut state, program, Instant::now());
        }
        self.reschedule_waiters(&mut state, Instant::now());
    }

    /// Bound heads resume under this lock. Unbound heads must retry scoring outside it.
    pub(super) fn reschedule_waiters(&self, state: &mut ProgramSchedulerState, now: Instant) {
        self.schedule_waiting(state, now);
        state.wake_capacity_waiters();
    }

    pub(super) fn schedule_rank_local(
        &self,
        state: &mut ProgramSchedulerState,
        now: Instant,
    ) -> bool {
        let target_ids = state.rank_queues.keys().cloned().collect::<Vec<_>>();
        let mut changed = false;
        for target_id in target_ids {
            loop {
                let mut queued = state
                    .rank_queues
                    .get(&target_id)
                    .into_iter()
                    .flatten()
                    .filter(|program| {
                        state.runtime.view(program).is_some_and(|view| {
                            view.state == ProgramState::Paused
                                && view.status == ProgramStatus::Reasoning
                                && view.waiting_requests > 0
                        })
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                self.order_resume_candidates(state, &mut queued, now);
                let Some((candidate, plan)) = queued.into_iter().find_map(|candidate| {
                    self.rank_admission_plan(state, &candidate, &target_id, now)
                        .map(|plan| (candidate, plan))
                }) else {
                    break;
                };
                self.commit_admission(state, &candidate, &target_id, plan, now);
                changed = true;
            }
        }
        changed
    }

    pub(super) fn schedule_waiting(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        if self.capacity_first() && !state.capacity_waiters.is_empty() {
            let changed = self.schedule_capacity_resumes(state, now);
            let migrated =
                self.config.global_queue && self.schedule_global_waiting(state, now, true);
            return changed || migrated;
        }
        if self.config.global_queue {
            self.schedule_global_waiting(state, now, false)
        } else {
            self.schedule_rank_local(state, now)
        }
    }

    pub(super) fn local_resume_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
        now: Instant,
    ) -> Ordering {
        self.resume_tier_cmp(state, left, right, now)
            .then_with(|| self.segment_yield_cmp(state, left, right))
            .then_with(|| self.ordinary_resume_cmp(state, left, right))
    }

    pub(super) fn capacity_wait_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
        now: Instant,
    ) -> Ordering {
        self.resume_tier_cmp(state, left, right, now)
            .then_with(|| self.segment_yield_cmp(state, left, right))
            .then_with(|| {
                state
                    .runtime
                    .front_arrived_at(left)
                    .cmp(&state.runtime.front_arrived_at(right))
            })
            .then_with(|| left.model_pool().cmp(right.model_pool()))
            .then_with(|| left.program_id().cmp(right.program_id()))
    }

    /// Apply force-resume, request priority, one-shot yield, and local order.
    ///
    /// A Program paused after reaching the segment limit ranks behind peers in
    /// the same force/priority tier. Successful admission clears the pause
    /// reason, so this penalty applies to exactly one resume.
    pub(super) fn order_resume_candidates(
        &self,
        state: &ProgramSchedulerState,
        queued: &mut [ProgramRef],
        now: Instant,
    ) {
        queued.sort_by(|left, right| self.local_resume_cmp(state, left, right, now));
    }

    /// Keep cross-rank escape fair and predictable regardless of local order.
    pub(super) fn order_cross_rank_candidates(
        &self,
        state: &ProgramSchedulerState,
        queued: &mut [ProgramRef],
        now: Instant,
    ) {
        queued.sort_by(|left, right| {
            self.resume_tier_cmp(state, left, right, now)
                .then_with(|| self.segment_yield_cmp(state, left, right))
                .then_with(|| self.fcfs_resume_cmp(state, left, right))
        });
    }

    fn resume_tier_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
        now: Instant,
    ) -> Ordering {
        let left_state = &state.decisions[left];
        let right_state = &state.decisions[right];
        let left_forced = left_state
            .force_resume_deadline
            .is_some_and(|deadline| deadline <= now);
        let right_forced = right_state
            .force_resume_deadline
            .is_some_and(|deadline| deadline <= now);
        let left_priority = state
            .runtime
            .front_request_hints(left)
            .map_or(0, |hints| hints.priority);
        let right_priority = state
            .runtime
            .front_request_hints(right)
            .map_or(0, |hints| hints.priority);
        right_forced
            .cmp(&left_forced)
            .then_with(|| right_priority.cmp(&left_priority))
    }

    fn segment_yield_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
    ) -> Ordering {
        let yielded = |program: &ProgramRef| {
            state.decisions[program].last_pause_reason == Some(ProgramPauseReason::MaxSegmentYield)
        };
        yielded(left).cmp(&yielded(right))
    }

    fn ordinary_resume_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
    ) -> Ordering {
        let left_state = &state.decisions[left];
        let right_state = &state.decisions[right];
        match self.config.resume_order {
            ProgramResumeOrder::Fcfs => self.fcfs_resume_cmp(state, left, right),
            ProgramResumeOrder::Mru => right_state
                .last_request_finished_at
                .cmp(&left_state.last_request_finished_at)
                .then_with(|| left_state.queued_at.cmp(&right_state.queued_at))
                .then_with(|| left.program_id().cmp(right.program_id())),
        }
    }

    fn fcfs_resume_cmp(
        &self,
        state: &ProgramSchedulerState,
        left: &ProgramRef,
        right: &ProgramRef,
    ) -> Ordering {
        state.decisions[left]
            .queued_at
            .cmp(&state.decisions[right].queued_at)
            .then_with(|| left.program_id().cmp(right.program_id()))
    }

    fn waits_for_completion(&self, state: &ProgramSchedulerState, program: &ProgramRef) -> bool {
        self.config.pd_mode
            && state
                .runtime
                .view(program)
                .is_some_and(|view| view.in_flight_requests > 0)
    }

    pub(super) fn head_within_timeout(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        now: Instant,
    ) -> bool {
        state
            .runtime
            .front_arrived_at(program)
            .and_then(|at| at.checked_add(self.config.queue_timeout))
            .is_some_and(|deadline| now < deadline)
    }

    pub(super) fn rank_admission_plan(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        now: Instant,
    ) -> Option<RankAdmissionPlan> {
        self.rank_admission_plan_for_context(state, program, target_id, now, None)
    }

    /// Admission gate for an explicit demand, without mutating state.
    ///
    /// `None` uses the queued front turn's applied context; `Some(tokens)`
    /// evaluates the same count/reserve/batch-gain checks for a counterfactual
    /// demand (for example the prepared count in shadow mode).
    pub(super) fn rank_admission_plan_for_context(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        now: Instant,
        context_override: Option<usize>,
    ) -> Option<RankAdmissionPlan> {
        let runtime = state.runtime.view(program)?;
        let decision = state.decisions.get(program)?;
        if !self.config.global_queue && decision.last_target.as_deref() != Some(target_id) {
            return None;
        }
        if runtime.state != ProgramState::Paused
            || runtime.status != ProgramStatus::Reasoning
            || runtime.waiting_requests == 0
            || !self.head_within_timeout(state, program, now)
        {
            return None;
        }
        self.capacity_plan(state, program, target_id, now, context_override)
    }

    /// Read-only gate shared by local and migration decisions. The caller
    /// checks lifecycle/placement eligibility.
    pub(super) fn capacity_plan(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        now: Instant,
        context_override: Option<usize>,
    ) -> Option<RankAdmissionPlan> {
        if !self.rank_observations_allow(state, target_id, now) {
            return None;
        }
        let decision = state.decisions.get(program)?;
        if !decision.target_is_eligible(target_id) {
            return None;
        }
        let demand = self.capacity_demand(state, program, decision, context_override, now);
        let active = state
            .runtime
            .iter_views()
            .filter(|other| {
                other.state == ProgramState::Active && other.placement == Some(target_id)
            })
            .collect::<Vec<_>>();
        let logical = || {
            active
                .iter()
                .filter_map(|p| state.decisions.get(p.reference))
                .map(|d| d.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
                .sum()
        };
        let usage = self
            .observed_usage_with(state, target_id, now, logical)
            .unwrap_or_else(logical);
        self.plan_for_rank(state, target_id, &demand, &active, usage)
    }

    pub(super) fn capacity_demand(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        decision: &ProgramDecisionState,
        context_override: Option<usize>,
        now: Instant,
    ) -> CapacityDemand {
        let expected_output_tokens = state
            .runtime
            .front_request_hints(program)
            .and_then(|hints| hints.expected_output_tokens);
        // Charge the front turn's own prompt. A later retained turn with a
        // larger prompt must not inflate the front turn's capacity check. A
        // counterfactual caller supplies its own demand instead.
        let context_tokens = context_override.unwrap_or_else(|| {
            state
                .runtime
                .front_request_context(program)
                .unwrap_or(decision.context.tokens())
        });
        let required_tokens = decision.private_tokens_from_context(
            context_tokens,
            self.config.progress_ttl.decode_buffer_tokens,
            expected_output_tokens,
        );
        CapacityDemand {
            context_tokens,
            required_tokens,
            shared_prefix_tokens: decision.shared_prefix_tokens,
            forced: decision
                .force_resume_deadline
                .is_some_and(|deadline| deadline <= now),
        }
    }

    pub(super) fn rank_observations_allow(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        now: Instant,
    ) -> bool {
        let fresh = state
            .observations
            .get(target_id)
            .filter(|o| self.observation_is_fresh(o, now));
        if self.config.pd_mode
            && !fresh.is_some_and(|o| o.kv_cache_usage.is_some() && o.waiting_requests.is_some())
        {
            return false;
        }
        let threshold = self.config.admission_waiting_request_threshold;
        threshold == 0
            || fresh
                .and_then(|o| o.waiting_requests)
                .is_none_or(|count| count < threshold)
    }

    pub(super) fn plan_for_rank(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        demand: &CapacityDemand,
        active: &[RuntimeProgramViewRef<'_>],
        used_tokens: f64,
    ) -> Option<RankAdmissionPlan> {
        let CapacityDemand {
            context_tokens,
            required_tokens,
            shared_prefix_tokens,
            forced,
        } = *demand;
        let active_count = active.len();
        let capacity = self.config.progress_ttl.token_capacity;
        // P KV pressure tightens the cap back to the P prefill permits so the
        // shared prefill cache is not thrashed by exclusive D admission.
        let active_cap = self.effective_active_cap(state);
        let count_fits = |count: usize| count.saturating_add(1) <= active_cap;
        let Some(capacity_tokens) = capacity else {
            if (!forced || self.config.pd_mode || self.config.capacity_first_binding)
                && !count_fits(active_count)
            {
                return None;
            }
            return Some(RankAdmissionPlan {
                used_tokens,
                required_tokens,
                reserve_tokens: 0.0,
                capacity_tokens: None,
                forced,
                batch_gain: false,
            });
        };
        let low = capacity_tokens as f64 * self.config.progress_ttl.low_watermark_ratio;
        let immediate_fits = used_tokens + required_tokens <= low;
        let factors = state.rank_factors.get(target_id);
        let reserve_tokens = factors.map_or(0.0, |factors| {
            let target_rounds = self.policy.target_rounds(factors);
            let active_remaining = active.iter().filter_map(|active| {
                state.decisions.get(active.reference).map(|active_state| {
                    (target_rounds - active_state.rounds_since_activation as f64).max(0.0)
                })
            });
            self.policy
                .continuous_growth_reserve_tokens(factors, active_remaining)
        });
        let reserve_fits = used_tokens + required_tokens + reserve_tokens <= low;
        if (self.config.pd_mode || self.config.capacity_first_binding)
            && (!count_fits(active_count) || !immediate_fits)
        {
            return None;
        }
        if forced || (count_fits(active_count) && immediate_fits && reserve_fits) {
            return Some(RankAdmissionPlan {
                used_tokens,
                required_tokens,
                reserve_tokens,
                capacity_tokens: capacity,
                forced,
                batch_gain: false,
            });
        }
        if !count_fits(active_count) || !immediate_fits {
            return None;
        }
        if self.config.pd_mode {
            return None;
        }
        let factors = factors?;
        let target_rounds = self.policy.target_rounds(factors);
        let running = active
            .iter()
            .filter(|active| active.status == ProgramStatus::Reasoning)
            .collect::<Vec<_>>();
        let protected = active
            .iter()
            .filter_map(|active| {
                let state = state.decisions.get(active.reference)?;
                let remaining = (target_rounds - state.rounds_since_activation as f64).max(0.0);
                (remaining > 0.0).then_some((remaining, state.last_cache_miss_impact_seconds))
            })
            .collect::<Vec<_>>();
        let protected_rounds = protected
            .iter()
            .map(|(rounds, _)| *rounds)
            .collect::<Vec<_>>();
        let protected_costs = protected.iter().map(|(_, cost)| *cost).collect::<Vec<_>>();
        let estimate = self.policy.estimate_batch_gain(BatchGainInputs {
            factors,
            batch_size_before: running.len(),
            total_context_tokens_before: running
                .iter()
                .filter_map(|active| {
                    state
                        .decisions
                        .get(active.reference)
                        .map(|decision| decision.context.tokens())
                })
                .sum(),
            candidate_context_tokens: context_tokens,
            used_tokens,
            required_tokens,
            protected_remaining_rounds: &protected_rounds,
            protected_recovery_cost_seconds: &protected_costs,
            candidate_recovery_cost_seconds: self
                .policy
                .cache_miss_impact_seconds(context_tokens.saturating_sub(shared_prefix_tokens)),
        });
        estimate.admits.then_some(RankAdmissionPlan {
            used_tokens,
            required_tokens,
            reserve_tokens,
            capacity_tokens: capacity,
            forced,
            batch_gain: true,
        })
    }

    /// A new head owns its context. Only legacy regular admission keeps the
    /// previous high-water mark until a smaller prompt is confirmed.
    pub(super) fn adopt_front_context(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
    ) {
        if let (Some(context), Some(decision)) = (
            state.runtime.front_context_facts(program),
            state.decisions.get_mut(program),
        ) {
            if self.config.pd_mode
                || self.capacity_first()
                || context.tokens() > decision.context.tokens()
            {
                decision.context = context;
                decision.context_shrink_observations = 0;
            }
        }
    }

    pub(super) fn commit_admission(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        plan: RankAdmissionPlan,
        now: Instant,
    ) -> bool {
        if !self.head_within_timeout(state, program, now) {
            return false;
        }
        let previous_target = state
            .decisions
            .get(program)
            .and_then(|decision| decision.last_target.clone());
        let current_tokens = state
            .decisions
            .get(program)
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens));
        let Some(current_tokens) = current_tokens else {
            return false;
        };
        // Account for the budget that `rank_admission_plan` actually checked.
        // A later queued turn can change the decision's reservation between
        // planning and committing; re-reading it here would admit against one
        // budget and charge another. Binding-only plans carry no capacity
        // check, so keep the current decision value for them.
        let tokens = if plan.required_tokens > 0.0 {
            plan.required_tokens
        } else {
            current_tokens
        };
        if !state.runtime.activate(program, target_id.to_string()) {
            return false;
        }
        self.adopt_front_context(state, program);
        let front_output = state
            .runtime
            .front_request_hints(program)
            .and_then(|hints| hints.expected_output_tokens);
        if let Some(decision) = state.decisions.get_mut(program) {
            if !self.config.binding_only {
                decision.output_token_reservation = front_output;
            }
            decision.last_target = Some(target_id.to_string());
            decision.rounds_since_activation = 0;
            decision.acting_since = None;
            decision.ttl_deadline = None;
            decision.segment_started_at.get_or_insert(now);
            decision.paused_at = None;
            decision.last_pause_reason = None;
            decision.pause_when_idle = false;
            decision.queued_at = None;
            decision.force_resume_deadline = None;
            decision.force_resume_timeout = None;
            decision.force_resume_active_remaining_rounds = 0.0;
            decision.force_resume_pool_remaining_rounds = 0.0;
            decision.force_resume_request_throughput_per_second = 0.0;
        }
        Self::adjust_usage(state, target_id, tokens);
        for queue in state.rank_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }
        for queue in state.global_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }
        state.runtime.notify_front(program);
        info!(
            event = "program_admit",
            program = %program.redacted_id(),
            target = target_id,
            forced = plan.forced,
            batch_gain = plan.batch_gain,
            used_tokens = plan.used_tokens,
            required_tokens = plan.required_tokens,
            reserve_tokens = plan.reserve_tokens,
            capacity_tokens = ?plan.capacity_tokens,
            "Program scheduling decision"
        );
        if !self.config.binding_only {
            let observation = state.observations.get(target_id);
            RouterMetrics::record_agent_aware_admission(
                target_id,
                AgentAwareAdmissionMetrics {
                    used_tokens: plan.used_tokens,
                    required_tokens: plan.required_tokens,
                    reserve_tokens: plan.reserve_tokens,
                    capacity_tokens: plan.capacity_tokens,
                    backend_kv_usage_ratio: observation.and_then(|value| value.kv_cache_usage),
                    backend_running_requests: observation.and_then(|value| value.running_requests),
                    backend_waiting_requests: observation.and_then(|value| value.waiting_requests),
                    observation_age: observation
                        .and_then(|value| value.observed_at)
                        .map(|observed_at| now.saturating_duration_since(observed_at)),
                },
            );
        }
        let reason = if plan.forced {
            "force_resume"
        } else if plan.batch_gain {
            "batch_gain_admit"
        } else {
            "program_admit"
        };
        RouterMetrics::record_agent_aware_transition(target_id, reason);
        if previous_target
            .as_deref()
            .is_some_and(|previous| previous != target_id)
        {
            RouterMetrics::record_agent_aware_transition(target_id, "cross_rank_resume");
        }
        true
    }

    pub(super) fn pause_idle(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        reason: ProgramPauseReason,
        now: Instant,
    ) -> bool {
        let Some(target_id) = state.runtime.placement(program).map(str::to_string) else {
            return false;
        };
        let Some(tokens) = state
            .decisions
            .get(program)
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
        else {
            return false;
        };
        if !state.runtime.pause_idle(program) {
            return false;
        }
        if let Some(decision) = state.decisions.get_mut(program) {
            decision.paused_at = Some(now);
            decision.last_pause_reason = Some(reason);
            decision.rounds_since_activation = 0;
            decision.acting_since = None;
            decision.ttl_deadline = None;
            decision.pause_when_idle = false;
            Self::restart_shared_prefix_freshness(decision, now);
        }
        Self::adjust_usage(state, &target_id, -tokens);
        info!(
            event = "program_pause",
            program = %program.redacted_id(),
            target = target_id,
            reason = reason.as_str(),
            released_private_tokens = tokens,
            "Program scheduling decision"
        );
        RouterMetrics::record_agent_aware_transition(&target_id, reason.as_str());
        true
    }

    pub(crate) fn restart_shared_prefix_freshness(
        decision: &mut super::scheduler_state::ProgramDecisionState,
        pause_at: Instant,
    ) {
        let duration = decision.shared_prefix_fresh_until.map(|deadline| {
            deadline.saturating_duration_since(decision.shared_prefix_freshness_anchor_at)
        });
        decision.shared_prefix_freshness_anchor_at = pause_at;
        if let Some(duration) = duration {
            decision.shared_prefix_fresh_until = Some(pause_at + duration);
        }
    }
}

impl AdmissionTransaction<'_> {
    pub(crate) fn claim_dispatch(
        &mut self,
        handle: &ProgramRequestHandle,
    ) -> Option<ProgramDispatch> {
        let state = &mut *self.state;
        let program = handle.program();
        let ledger = self.ledger;
        let config = &ledger.config;
        if !state.runtime.is_front(handle)
            || !ledger.head_within_timeout(state, program, Instant::now())
        {
            return None;
        }
        let view = state.runtime.view(program)?;
        let live = view.in_flight_requests > 0;
        if config.pd_mode && live {
            return None;
        }
        let decision = state.decisions.get(program);
        if decision.is_some_and(|d| {
            d.last_target
                .as_deref()
                .is_some_and(|target| !d.target_is_eligible(target))
        }) {
            self.detach_ineligible_head(program);
            return None;
        }
        let target = view.placement?;
        if !config.binding_only {
            let decision = decision?;
            let now = Instant::now();
            let capacity = config.progress_ttl.token_capacity;
            if config.pd_mode {
                // Only PD requires fresh worker observations to authorize a turn.
                capacity?;
                let fresh = state.observations.get(&target).filter(|o| {
                    ledger.observation_is_fresh(o, now) && o.kv_cache_usage.is_some()
                })?;
                let threshold = config.admission_waiting_request_threshold;
                if threshold > 0 && fresh.waiting_requests.is_none_or(|n| n >= threshold) {
                    return None;
                }
            }
            let buffer = config.progress_ttl.decode_buffer_tokens;
            let request_scoped = config.pd_mode || ledger.capacity_first();
            let held = decision.output_token_reservation.unwrap_or(buffer);
            let front = state
                .runtime
                .front_request_hints(program)?
                .expected_output_tokens;
            let (output, growth) = if live {
                // A shorter overlap cannot release a live turn's budget.
                let output = Some(front.unwrap_or(buffer).max(held));
                let context = state
                    .runtime
                    .front_request_context(program)?
                    .max(decision.context.tokens());
                let demand = decision.private_tokens_from_context(context, buffer, output);
                (output, demand - decision.private_tokens(buffer))
            } else if !request_scoped {
                // Legacy prompt growth is already charged at registration.
                (front, front.unwrap_or(buffer) as f64 - held as f64)
            } else {
                (decision.output_token_reservation, 0.0)
            };
            // Legacy forced admissions have already authorized their head.
            // Only a later increase needs another gate in that mode.
            if (request_scoped || growth > 0.0)
                && capacity.is_some_and(|tokens| {
                    let mut used = ledger.target_usage(state, &target, now);
                    if let Some(sample) = state
                        .observations
                        .get(&target)
                        .filter(|s| live && ledger.observation_is_fresh(s, now))
                    {
                        used =
                            used.max(sample.reserved_at_sample + sample.active_program_token_delta);
                    }
                    used + growth > tokens as f64 * config.progress_ttl.low_watermark_ratio
                })
            {
                if live {
                    return None;
                }
                // Returning turns must re-admit growth, without adding their q twice.
                if ledger.pause_idle(state, program, ProgramPauseReason::CapacityRepair, now) {
                    state.decisions.get_mut(program)?.output_token_reservation = front;
                    ledger.queue_head(state, program);
                    ledger.reschedule_waiters(state, now);
                }
                return None;
            }
            if let Some(sample) = state.observations.get_mut(&target).filter(|_| live) {
                sample.mark_reservation_change();
            }
            state.decisions.get_mut(program)?.output_token_reservation = output;
            if growth != 0.0 {
                Admission::adjust_usage(state, &target, growth);
                if growth < 0.0 {
                    ledger.reschedule_waiters(state, now);
                }
            }
        }
        let dispatch = state
            .runtime
            .take_dispatch(handle, target, Instant::now())?;
        if !self.ledger.waits_for_completion(state, handle.program()) {
            state.runtime.notify_front(handle.program());
        }
        // Promote the admitted turn's context estimate: the front request is
        // now the Program's active turn, and later admission must account for
        // its real prompt rather than the previous front's smaller one.
        if let Some(decision) = state.decisions.get_mut(dispatch.program()) {
            decision.overlapping_turns = live;
            if dispatch.context_tokens() > decision.context.tokens() {
                decision.context = dispatch.context_facts();
                decision.context_shrink_observations = 0;
            }
        }
        RouterMetrics::record_agent_aware_queue_wait(
            &dispatch.target_id,
            dispatch
                .dispatched_at()
                .saturating_duration_since(dispatch.request_arrived_at()),
        );
        debug!(
            event = "request_dispatch",
            program = %dispatch.redacted_program_id(),
            target = %dispatch.target_id,
            router_queue_seconds = dispatch
                .dispatched_at()
                .saturating_duration_since(dispatch.request_arrived_at())
                .as_secs_f64(),
            context_tokens = dispatch.context_tokens(),
            placement_epoch = dispatch.placement_epoch(),
            placement_start_request = dispatch.placement_start_request(),
            "Program scheduling diagnostic"
        );
        Some(dispatch)
    }
}

struct AdmissionGuard<'a> {
    scheduler: &'a Admission,
    handle: Option<ProgramRequestHandle>,
}

impl<'a> AdmissionGuard<'a> {
    fn new(scheduler: &'a Admission, handle: ProgramRequestHandle) -> Self {
        Self {
            scheduler,
            handle: Some(handle),
        }
    }

    fn handle(&self) -> &ProgramRequestHandle {
        self.handle
            .as_ref()
            .expect("admission guard must remain armed while waiting")
    }

    fn disarm(&mut self) {
        self.handle = None;
    }
}

impl Drop for AdmissionGuard<'_> {
    fn drop(&mut self) {
        if let Some(handle) = &self.handle {
            self.scheduler.cancel_retained_request(handle);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    mod competition;
    use crate::admission::scheduler_state::RankObservationState;
    use crate::program_core::ProgramTarget;
    use crate::program_core::{ProgramSchedulerConfig, ProgramUsageObservation};
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;
    use std::time::Duration;

    fn identity(program: &str) -> ProgramIdentity {
        identity_with_expected_resume(program, true)
    }

    fn identity_with_expected_resume(program: &str, expected_resume: bool) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":program,"task_id":null,"expected_resume":expected_resume
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn identity_with_priority(program: &str, priority: i64) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":program,
                "task_id":null,
                "expected_resume":true,
                "priority":priority
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn identity_with_expected_output(program: &str, output_tokens: usize) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":program,
                "task_id":null,
                "expected_resume":true,
                "expected_output_length":output_tokens
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn identity_with_profile_role(program: &str, role: &str) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":program,
                "task_id":null,
                "expected_resume":true,
                "workflow_profile_id":"workflow",
                "profile_version":"1",
                "spawn_reason":role
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn target() -> ProgramTarget {
        ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        }
    }

    #[tokio::test]
    async fn legacy_selector_binds_before_wait_and_attempt_settles_once() {
        use crate::program_core::{ProgramBindingCandidate, ProgramBindingPolicy};
        #[derive(Debug)]
        struct Fixed;
        impl ProgramBindingPolicy for Fixed {
            fn select(
                &mut self,
                _: &ProgramIdentity,
                candidates: &[ProgramBindingCandidate],
                _: Option<&str>,
            ) -> Option<String> {
                assert_eq!(candidates[0].target_id, "rank-0");
                Some("rank-0".into())
            }
        }
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            ..Default::default()
        });
        scheduler.install_test_policy(Box::new(Fixed));
        let first = scheduler
            .acquire(identity("owner"), 100, &[target()], None)
            .await
            .unwrap();
        let waiting = scheduler
            .register(identity("next"), ContextTokens::estimated(100), None, None)
            .unwrap();
        {
            let state = scheduler.test_ledger().state.lock();
            assert_eq!(state.bindings.binding(&identity("next")), Some("rank-0"));
            assert!(state
                .runtime
                .placement(waiting.guard.handle().program())
                .is_none());
            assert_eq!(state.runtime.retained_request_count(), 1);
        }
        assert!(scheduler
            .test_ledger()
            .settle(&first, true, true, Default::default(), None, None));
        let next = scheduler.wait_dispatch(waiting, None).await.unwrap();
        assert!(!scheduler.test_ledger().settle(
            &first,
            false,
            true,
            Default::default(),
            None,
            None
        ));
        assert!(scheduler.dispatch_is_current(&next));
        assert!(scheduler
            .test_ledger()
            .settle(&next, true, true, Default::default(), None, None));
    }

    fn register_turn(
        scheduler: &ProgramScheduler,
        identity: ProgramIdentity,
        tokens: usize,
    ) -> WaitingTurn<'_> {
        scheduler
            .register(identity, tokens.into(), None, None)
            .unwrap()
    }

    async fn recommend_rank(
        scheduler: &ProgramScheduler,
        task: &crate::admission::BindingTask,
    ) -> crate::program_core::binding::Recommendation {
        scheduler
            .recommend(task, None, None)
            .await
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn legacy_turns_recheck_each_output_budget_and_forget_cancelled_hints() {
        for cancel_before_admission in [false, true] {
            let mut config = ProgramSchedulerConfig {
                max_active_programs_per_target: 1,
                ..Default::default()
            };
            config.progress_ttl.token_capacity = Some(1_000);
            config.progress_ttl.decode_buffer_tokens = 100;
            let scheduler = ProgramScheduler::new(config);
            let owner = scheduler
                .acquire(identity("owner"), 100, &[target()], None)
                .await
                .unwrap();
            let head = register_turn(&scheduler, identity("queued"), 100);
            let mut oversized = Some(register_turn(
                &scheduler,
                identity_with_expected_output("queued", 5_000),
                100,
            ));
            if cancel_before_admission {
                drop(oversized.take());
                scheduler.complete(&owner, true, true, Some(100), None);
                assert!(scheduler
                    .test_ledger()
                    .state
                    .lock()
                    .runtime
                    .placement(head.handle().program())
                    .is_some());
            }
            let small = register_turn(&scheduler, identity_with_expected_output("queued", 10), 100);
            if !cancel_before_admission {
                scheduler.complete(&owner, true, true, Some(100), None);
            }
            let dispatch = scheduler
                .claim_dispatch(head.handle())
                .expect("the head's default fits");
            let first = head.finish(dispatch);
            if let Some(oversized) = oversized {
                assert!(scheduler.claim_dispatch(oversized.handle()).is_none());
                assert!(scheduler.claim_dispatch(small.handle()).is_none());
                drop(oversized);
            }
            let delta = || {
                scheduler.test_ledger().state.lock().observations["rank-0"]
                    .active_program_token_delta
            };
            assert_eq!(delta(), 200.0);
            let dispatch = scheduler
                .claim_dispatch(small.handle())
                .expect("overlap is still allowed");
            let second = small.finish(dispatch);
            assert_eq!(delta(), 200.0);
            scheduler.complete(&second, true, false, Some(100), None);
            assert_eq!(delta(), 200.0);
            scheduler.complete(&first, true, true, Some(100), None);
            assert_eq!(delta(), 0.0);
        }
    }

    #[tokio::test]
    async fn legacy_cancellation_releases_an_unclaimed_heads_excess_budget() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets("model", &[target()]);
        let head = register_turn(&scheduler, identity_with_expected_output("p", 700), 100);
        let next = register_turn(&scheduler, identity("p"), 100);
        let delta = || {
            scheduler.test_ledger().state.lock().observations["rank-0"].active_program_token_delta
        };
        assert_eq!(delta(), 800.0);
        drop(head);
        assert_eq!(
            delta(),
            100.0
                + scheduler
                    .test_ledger()
                    .config
                    .progress_ttl
                    .decode_buffer_tokens as f64
        );
        let turn = scheduler.wait_dispatch(next, None).await.unwrap();
        scheduler.complete(&turn, true, true, Some(100), None);
        assert_eq!(delta(), 0.0);
    }

    #[tokio::test]
    async fn legacy_promoted_default_budget_waits_for_capacity_or_force() {
        for force in [false, true] {
            let mut config = ProgramSchedulerConfig::default();
            config.progress_ttl.token_capacity = Some(1_000);
            config.progress_ttl.low_watermark_ratio = 1.0;
            config.progress_ttl.decode_buffer_tokens = 100;
            if force {
                config.force_resume_timeout = Duration::ZERO;
            }
            let scheduler = ProgramScheduler::new(config);
            let first = scheduler
                .acquire(
                    identity_with_expected_output("p", 10),
                    950,
                    &[target()],
                    None,
                )
                .await
                .unwrap();
            let next = register_turn(&scheduler, identity("p"), 950);
            scheduler.complete(&first, true, false, Some(950), None);
            assert!(scheduler.claim_dispatch(next.handle()).is_none());
            assert_eq!(scheduler.claim_dispatch(next.handle()).is_some(), force);
        }
    }

    #[tokio::test]
    async fn first_program_is_admitted_and_dispatched() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let dispatch = scheduler
            .acquire(
                identity("p"),
                crate::program_core::ContextTokens::estimated(100),
                &[target()],
                None,
            )
            .await
            .unwrap();
        assert_eq!(dispatch.target_id, "rank-0");
        assert!(dispatch.placement_start_request());
    }

    #[tokio::test]
    async fn admission_does_not_reclaim_active_acting_programs() {
        let config = ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            ..ProgramSchedulerConfig::default()
        };
        let scheduler = ProgramScheduler::new(config);
        let target = target();
        let first = scheduler
            .acquire(
                identity("first"),
                crate::program_core::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        {
            let mut state = scheduler.test_ledger().state.lock();
            assert!(state.runtime.complete_request(&first, Some(100).into()));
        }
        let second = tokio::time::timeout(
            std::time::Duration::from_millis(10),
            scheduler.acquire(
                identity("second"),
                crate::program_core::ContextTokens::estimated(100),
                &[target],
                None,
            ),
        )
        .await;
        assert!(second.is_err());
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state.runtime.state(first.program()),
            Some((ProgramState::Active, ProgramStatus::Acting))
        );
    }

    #[tokio::test]
    async fn repeated_program_arrival_populates_continuity_window() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = target();
        let first = scheduler
            .acquire(
                identity("program"),
                crate::program_core::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(100), Some(0.1));
        let second = scheduler
            .acquire(
                identity("program"),
                crate::program_core::ContextTokens::estimated(110),
                &[target],
                None,
            )
            .await
            .unwrap();
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(state.rank_factors["rank-0"].continuity_sample_count(), 1);
        drop(state);
        scheduler.complete(&second, true, true, Some(110), Some(0.1));
    }

    #[tokio::test]
    async fn output_prediction_is_shadow_only() {
        use crate::program_core::prediction_profile::OutputLengthKey;

        let mut config = ProgramSchedulerConfig::default();
        config.prediction_profile.output_length_quantile = 0.5;
        config.prediction_profile.output_length_min_support = 1;
        config.prediction_profile.output_length_tail_samples = 1;
        config.prediction_profile.stability_window_size = 2;
        config.prediction_profile.stability_tolerance = 10.0;
        let scheduler = ProgramScheduler::new(config);
        {
            let mut state = scheduler.test_ledger().state.lock();
            let global = OutputLengthKey {
                workflow_profile_id: None,
                profile_version: None,
                model_pool: None,
                profile_role: None,
            };
            state
                .prediction_profiles
                .observe_output(std::slice::from_ref(&global), 200);
            state
                .prediction_profiles
                .observe_output(std::slice::from_ref(&global), 220);
        }

        let dispatch = scheduler
            .acquire(identity("shadow-output"), 100, &[target()], None)
            .await
            .unwrap();
        let state = scheduler.test_ledger().state.lock();
        let decision = &state.decisions[dispatch.program()];
        let prediction = decision
            .latest_output_prediction
            .as_ref()
            .and_then(|pending| pending.prediction.as_ref())
            .unwrap();
        assert_eq!(prediction.tokens, 256);
        assert!(prediction.mature);
        assert_eq!(decision.output_token_reservation, None);
        assert_eq!(
            decision.private_tokens(
                scheduler
                    .test_ledger()
                    .config
                    .progress_ttl
                    .decode_buffer_tokens
            ),
            200.0
        );
    }

    #[tokio::test]
    async fn overlapping_requests_keep_output_observations_scoped_to_dispatch() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = target();
        let first = scheduler
            .acquire(
                identity_with_profile_role("overlap", "engineer"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let second = scheduler
            .acquire(
                identity_with_profile_role("overlap", "reviewer"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();

        assert_eq!(
            first.pending_output_prediction().unwrap().keys[0]
                .profile_role
                .as_deref(),
            Some("engineer")
        );
        assert_eq!(
            second.pending_output_prediction().unwrap().keys[0]
                .profile_role
                .as_deref(),
            Some("reviewer")
        );

        scheduler.complete(
            &second,
            true,
            false,
            ProgramUsageObservation {
                completion_tokens: Some(200),
                ..ProgramUsageObservation::default()
            },
            None,
        );
        scheduler.complete(
            &first,
            true,
            true,
            ProgramUsageObservation {
                completion_tokens: Some(100),
                ..ProgramUsageObservation::default()
            },
            None,
        );

        let state = scheduler.test_ledger().state.lock();
        let (_, snapshot) = state.prediction_profiles.snapshot().unwrap();
        let maximum_for = |role: &str| {
            snapshot
                .output_length_profiles
                .iter()
                .find(|entry| {
                    entry.key.workflow_profile_id.as_deref() == Some("workflow")
                        && entry.key.profile_role.as_deref() == Some(role)
                })
                .map(|entry| entry.max_observed_tokens)
        };
        assert_eq!(maximum_for("engineer"), Some(100.0));
        assert_eq!(maximum_for("reviewer"), Some(200.0));
    }

    #[test]
    fn local_order_prefers_forced_then_non_yielded_then_mru() {
        let config = ProgramSchedulerConfig {
            resume_order: ProgramResumeOrder::Mru,
            ..ProgramSchedulerConfig::default()
        };
        let scheduler = ProgramScheduler::new(config);
        let target = target();
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let mut refs = Vec::new();
        for name in ["old", "new", "forced"] {
            let identity = identity(name);
            let handle = state.runtime.retain_request(
                &identity,
                crate::program_core::ContextTokens::estimated(100),
                None,
                now,
            );
            let reference = handle.program().clone();
            scheduler.ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                None,
            );
            state
                .rank_queues
                .entry("rank-0".into())
                .or_default()
                .push_back(reference.clone());
            refs.push(reference);
        }
        state
            .decisions
            .get_mut(&refs[0])
            .unwrap()
            .last_request_finished_at = Some(now - Duration::from_secs(10));
        state.decisions.get_mut(&refs[0]).unwrap().last_pause_reason =
            Some(ProgramPauseReason::MaxSegmentYield);
        state
            .decisions
            .get_mut(&refs[1])
            .unwrap()
            .last_request_finished_at = Some(now - Duration::from_secs(1));
        state
            .decisions
            .get_mut(&refs[2])
            .unwrap()
            .force_resume_deadline = Some(now);
        let mut ordered = refs.clone();
        ordered.sort_by(|left, right| {
            scheduler
                .test_ledger()
                .local_resume_cmp(&state, left, right, now)
        });
        assert_eq!(ordered[0], refs[2]);
        assert_eq!(ordered[1], refs[1]);
        assert_eq!(ordered[2], refs[0]);
    }

    #[test]
    fn local_order_defaults_to_mru_after_priority_tiers() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = target();
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let mut refs = Vec::new();
        for (index, name) in ["first", "second"].into_iter().enumerate() {
            let identity = identity(name);
            let handle = state.runtime.retain_request(
                &identity,
                crate::program_core::ContextTokens::estimated(100),
                None,
                now,
            );
            let reference = handle.program().clone();
            scheduler.ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                None,
            );
            let decision = state.decisions.get_mut(&reference).unwrap();
            decision.queued_at = Some(now + Duration::from_secs(index as u64));
            decision.last_request_finished_at = Some(now - Duration::from_secs((2 - index) as u64));
            refs.push(reference);
        }
        let mut ordered = refs.clone();
        ordered.sort_by(|left, right| {
            scheduler
                .test_ledger()
                .local_resume_cmp(&state, left, right, now)
        });
        assert_eq!(ordered, vec![refs[1].clone(), refs[0].clone()]);
    }

    #[test]
    fn resume_order_applies_priority_before_one_shot_yield() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets("model", &[target()]);
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let specifications = [
            ("normal", 0, false),
            ("yielded", 0, true),
            ("priority", 9, true),
        ];
        let mut queued = Vec::new();
        for (name, priority, yielded) in specifications {
            let identity = identity_with_priority(name, priority);
            let handle = state.runtime.retain_request(
                &identity,
                crate::program_core::ContextTokens::estimated(100),
                None,
                now,
            );
            let reference = handle.program().clone();
            scheduler.ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                None,
            );
            let decision = state.decisions.get_mut(&reference).unwrap();
            decision.last_request_finished_at = Some(now - Duration::from_secs(1));
            if yielded {
                decision.last_pause_reason = Some(ProgramPauseReason::MaxSegmentYield);
            }
            queued.push(reference);
        }
        scheduler
            .test_ledger()
            .order_resume_candidates(&state, &mut queued, now);
        assert_eq!(queued[0].program_id(), "priority");
        assert_eq!(queued[1].program_id(), "normal");
        assert_eq!(queued[2].program_id(), "yielded");
    }

    #[test]
    fn successful_resume_clears_max_segment_yield_marker() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets("model", &[target()]);
        let now = Instant::now();
        let identity = identity("yielded");
        let mut state = scheduler.test_ledger().state.lock();
        let handle = state.runtime.retain_request(
            &identity,
            crate::program_core::ContextTokens::estimated(100),
            None,
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            None,
        );
        state
            .decisions
            .get_mut(handle.program())
            .unwrap()
            .last_pause_reason = Some(ProgramPauseReason::MaxSegmentYield);
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, handle.program(), "rank-0", now)
            .unwrap();
        assert!(scheduler.test_ledger().commit_admission(
            &mut state,
            handle.program(),
            "rank-0",
            plan,
            now
        ));
        assert_eq!(state.decisions[handle.program()].last_pause_reason, None);
    }

    #[test]
    fn expected_output_length_replaces_default_request_capacity() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(1_000);
        config.progress_ttl.low_watermark_ratio = 1.0;
        let scheduler = ProgramScheduler::new(config);
        scheduler.sync_targets("model", &[target()]);
        let now = Instant::now();
        let identity = identity_with_expected_output("program", 200);
        let mut state = scheduler.test_ledger().state.lock();
        let handle = state.runtime.retain_request(
            &identity,
            crate::program_core::ContextTokens::estimated(100),
            None,
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            None,
        );
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, handle.program(), "rank-0", now)
            .unwrap();
        assert_eq!(plan.required_tokens, 300.0);
    }

    #[test]
    fn two_queued_turns_keep_front_output_budget_through_commit() {
        let scheduler = pd_scheduler(2_000);
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let first = identity_with_expected_output("program", 800);
        let first_handle = state.runtime.retain_request(&first, 100, None, now);
        scheduler.ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            None,
        );
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
            .expect("first queued turn should be admissible");
        assert_eq!(plan.required_tokens, 900.0);

        // A second turn arrives before the first is committed. Its smaller
        // output hint must not overwrite the budget the plan checked.
        let second = identity_with_expected_output("program", 1);
        let second_handle = state.runtime.retain_request(&second, 100, None, now);
        assert_eq!(second_handle.program(), first_handle.program());
        scheduler.ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            100,
            now,
            None,
        );
        assert_eq!(
            state.decisions[first_handle.program()].output_token_reservation,
            Some(800)
        );

        assert!(scheduler.test_ledger().commit_admission(
            &mut state,
            first_handle.program(),
            "rank-0",
            plan,
            now
        ));
        assert_eq!(
            scheduler.test_ledger().target_usage(&state, "rank-0", now),
            900.0
        );
    }

    #[test]
    fn larger_tail_budget_does_not_block_the_admitted_front_turn() {
        let scheduler = pd_scheduler(500);
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let first = identity_with_expected_output("ordered", 100);
        let first_handle = state.runtime.retain_request(&first, 100, None, now);
        scheduler.ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            None,
        );
        let second = identity_with_expected_output("ordered", 500);
        let second_handle = state.runtime.retain_request(&second, 100, None, now);
        scheduler.ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            100,
            now,
            None,
        );
        assert_eq!(
            state.decisions[first_handle.program()].output_token_reservation,
            Some(100)
        );
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
            .expect("front turn fits even though the tail does not");
        assert_eq!(plan.required_tokens, 200.0);
        assert!(scheduler.test_ledger().commit_admission(
            &mut state,
            first_handle.program(),
            "rank-0",
            plan,
            now
        ));
        drop(state);
        let dispatch = scheduler
            .claim_dispatch(&first_handle)
            .expect("the tail budget must not requeue the front turn");
        assert_eq!(
            scheduler.test_ledger().target_usage(
                &scheduler.test_ledger().state.lock(),
                "rank-0",
                now
            ),
            200.0
        );
        scheduler.complete(&dispatch, true, false, None, None);
        assert_eq!(
            scheduler.test_ledger().state.lock().decisions[second_handle.program()]
                .output_token_reservation,
            Some(500)
        );
    }

    #[test]
    fn larger_tail_context_does_not_block_the_queued_front_turn() {
        let scheduler = pd_scheduler(500);
        let now = Instant::now();
        let mut state = scheduler.test_ledger().state.lock();
        let first = identity_with_expected_output("ctx-scope", 10);
        let first_handle = state.runtime.retain_request(&first, 100, None, now);
        scheduler.ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            None,
        );
        // A tail with a much larger prompt arrives while the front is queued.
        let second = identity_with_expected_output("ctx-scope", 10);
        let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
        scheduler.ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            1_000,
            now,
            None,
        );
        assert_eq!(
            state.decisions[first_handle.program()].context.tokens(),
            100,
            "the queued tail must not overwrite the front turn's context scope"
        );
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
            .expect("front turn fits on its own 100 + 10 scope");
        assert_eq!(plan.required_tokens, 110.0);
        drop(state);

        // Cancelling the tail keeps the front's request-scoped charge.
        scheduler
            .test_ledger()
            .cancel_retained_request(&second_handle);
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state.decisions[first_handle.program()].context.tokens(),
            100
        );
        let plan = scheduler
            .test_ledger()
            .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
            .expect("front turn still fits after the tail is cancelled");
        assert_eq!(plan.required_tokens, 110.0);
    }

    #[test]
    fn successor_context_is_promoted_when_it_becomes_the_front() {
        let scheduler = pd_scheduler(2_000);
        let now = Instant::now();
        let first = identity_with_expected_output("promote", 10);
        let second = identity_with_expected_output("promote", 10);
        let (first_handle, second_handle) = {
            let mut state = scheduler.test_ledger().state.lock();
            let first_handle = state.runtime.retain_request(&first, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                None,
            );
            let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                None,
            );
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
                .expect("front turn fits");
            assert_eq!(plan.required_tokens, 110.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                first_handle.program(),
                "rank-0",
                plan,
                now
            ));
            (first_handle, second_handle)
        };
        let dispatch = scheduler
            .claim_dispatch(&first_handle)
            .expect("front turn dispatches");
        scheduler.complete(&dispatch, true, false, None, None);
        pd_observe(&scheduler, 0.0);

        // The successor is accounted with its own 1,000-token prompt (plus the
        // 10-token output budget) rather than the front turn's 100 tokens.
        let mut state = scheduler.test_ledger().state.lock();
        let active = state
            .runtime
            .view(second_handle.program())
            .is_some_and(|runtime| runtime.state == ProgramState::Active);
        if !active {
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, second_handle.program(), "rank-0", now)
                .expect("successor fits with its own context");
            assert_eq!(plan.required_tokens, 1_010.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                second_handle.program(),
                "rank-0",
                plan,
                now
            ));
        }
        drop(state);
        let dispatch = scheduler
            .claim_dispatch(&second_handle)
            .expect("successor dispatches");
        assert_eq!(
            scheduler.test_ledger().state.lock().decisions[second_handle.program()]
                .context
                .tokens(),
            1_000,
            "dispatch promotes the admitted turn's context scope"
        );
        scheduler.complete(&dispatch, true, false, None, None);
    }

    #[test]
    fn over_capacity_successor_is_not_dispatched_on_the_finished_turn() {
        let scheduler = pd_scheduler(500);
        let now = Instant::now();
        let first = identity_with_expected_output("over-capacity", 10);
        let second = identity_with_expected_output("over-capacity", 10);
        let (first_handle, second_handle) = {
            let mut state = scheduler.test_ledger().state.lock();
            let first_handle = state.runtime.retain_request(&first, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                None,
            );
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
                .expect("front turn fits");
            assert_eq!(plan.required_tokens, 110.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                first_handle.program(),
                "rank-0",
                plan,
                now
            ));
            let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                None,
            );
            (first_handle, second_handle)
        };
        let dispatch = scheduler
            .claim_dispatch(&first_handle)
            .expect("front turn dispatches");
        scheduler.complete(&dispatch, true, false, None, None);
        pd_observe(&scheduler, 0.0);
        assert!(
            scheduler.claim_dispatch(&second_handle).is_none(),
            "a 1,010-token successor must not dispatch on a 500-token rank"
        );
    }

    #[test]
    fn compacted_returning_turn_commits_its_request_scoped_context() {
        let scheduler = pd_scheduler_with_low(1_000, 0.9);
        let now = Instant::now();
        let first = identity_with_expected_output("compacted-return", 10);
        let first_handle = {
            let mut state = scheduler.test_ledger().state.lock();
            let handle = state.runtime.retain_request(&first, 800, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                handle.program().clone(),
                800,
                now,
                None,
            );
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, handle.program(), "rank-0", now)
                .expect("first turn fits");
            assert_eq!(plan.required_tokens, 810.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                handle.program(),
                "rank-0",
                plan,
                now
            ));
            handle
        };
        pd_observe(&scheduler, 0.0);
        let first_dispatch = scheduler
            .claim_dispatch(&first_handle)
            .expect("first turn dispatches");
        scheduler.complete(&first_dispatch, true, false, None, None);
        pd_observe(&scheduler, 0.0);

        let second = identity_with_expected_output("compacted-return", 200);
        let second_handle = {
            let mut state = scheduler.test_ledger().state.lock();
            let handle = state.runtime.retain_request(&second, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                handle.program().clone(),
                100,
                now,
                None,
            );
            // Exercise the commit boundary with a stale previous-turn estimate:
            // admission must still commit the front request's checked scope.
            state
                .decisions
                .get_mut(handle.program())
                .unwrap()
                .set_context_tokens(800);
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, handle.program(), "rank-0", now)
                .expect("compacted turn fits the 900-token low watermark");
            assert_eq!(plan.required_tokens, 300.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                handle.program(),
                "rank-0",
                plan,
                now
            ));
            assert_eq!(state.decisions[handle.program()].context.tokens(), 100);
            assert_eq!(state.decisions[handle.program()].private_tokens(10), 300.0);
            handle
        };
        assert!(
            scheduler.claim_dispatch(&second_handle).is_some(),
            "the compacted turn must not be requeued using the old 800-token context"
        );
    }

    #[test]
    fn compacted_queued_successor_keeps_its_active_placement() {
        let scheduler = pd_scheduler_with_low(1_000, 0.9);
        let now = Instant::now();
        let first = identity_with_expected_output("compacted-queued", 10);
        let second = identity_with_expected_output("compacted-queued", 200);
        let (first_handle, second_handle) = {
            let mut state = scheduler.test_ledger().state.lock();
            let first_handle = state.runtime.retain_request(&first, 800, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                800,
                now,
                None,
            );
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
                .expect("first turn fits");
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                first_handle.program(),
                "rank-0",
                plan,
                now
            ));
            let second_handle = state.runtime.retain_request(&second, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                100,
                now,
                None,
            );
            (first_handle, second_handle)
        };
        pd_observe(&scheduler, 0.0);
        let first_dispatch = scheduler
            .claim_dispatch(&first_handle)
            .expect("first turn dispatches");
        scheduler.complete(&first_dispatch, true, false, None, None);
        pd_observe(&scheduler, 0.0);
        assert_eq!(
            scheduler.test_ledger().state.lock().decisions[second_handle.program()]
                .context
                .tokens(),
            100
        );
        assert!(
            scheduler.claim_dispatch(&second_handle).is_some(),
            "a queued compacted successor must not be requeued at 1,000 tokens"
        );
    }

    #[test]
    fn cancelling_front_promotes_successor_output_budget() {
        let scheduler = pd_scheduler(500);
        let now = Instant::now();
        let first = identity_with_expected_output("cancel-front", 100);
        let second = identity_with_expected_output("cancel-front", 500);
        let (first_handle, second_handle) = {
            let mut state = scheduler.test_ledger().state.lock();
            let first_handle = state.runtime.retain_request(&first, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                None,
            );
            let second_handle = state.runtime.retain_request(&second, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                100,
                now,
                None,
            );
            (first_handle, second_handle)
        };
        scheduler
            .test_ledger()
            .cancel_retained_request(&first_handle);
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state.decisions[second_handle.program()].output_token_reservation,
            Some(500)
        );
        assert!(scheduler
            .test_ledger()
            .rank_admission_plan(&state, second_handle.program(), "rank-0", now)
            .is_none());
    }

    #[test]
    fn cancelling_admitted_front_promotes_successor_context_before_dispatch() {
        let scheduler = pd_scheduler(500);
        let now = Instant::now();
        let first = identity_with_expected_output("cancel-admitted-front", 10);
        let second = identity_with_expected_output("cancel-admitted-front", 10);
        let (first_handle, second_handle) = {
            let mut state = scheduler.test_ledger().state.lock();
            let first_handle = state.runtime.retain_request(&first, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                None,
            );
            let plan = scheduler
                .test_ledger()
                .rank_admission_plan(&state, first_handle.program(), "rank-0", now)
                .expect("front turn fits");
            assert_eq!(plan.required_tokens, 110.0);
            assert!(scheduler.test_ledger().commit_admission(
                &mut state,
                first_handle.program(),
                "rank-0",
                plan,
                now
            ));
            let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                None,
            );
            (first_handle, second_handle)
        };

        scheduler
            .test_ledger()
            .cancel_retained_request(&first_handle);
        assert_eq!(
            scheduler.test_ledger().state.lock().decisions[second_handle.program()]
                .context
                .tokens(),
            1_000,
            "cancellation must promote the retained front turn's context"
        );
        assert!(
            scheduler.claim_dispatch(&second_handle).is_none(),
            "a 1,010-token successor must not dispatch on a 500-token rank"
        );
    }

    #[test]
    fn cancelling_unstarted_request_removes_transient_program() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = target();
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let identity = identity("cancelled");
        let now = Instant::now();
        let handle = {
            let mut state = scheduler.test_ledger().state.lock();
            let handle = state.runtime.retain_request(
                &identity,
                crate::program_core::ContextTokens::estimated(100),
                None,
                now,
            );
            scheduler.ensure_decision_state(
                &mut state,
                &identity,
                handle.program().clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                None,
            );
            state
                .rank_queues
                .entry("rank-0".into())
                .or_default()
                .push_back(handle.program().clone());
            handle
        };
        scheduler.test_ledger().cancel_retained_request(&handle);
        let state = scheduler.test_ledger().state.lock();
        assert!(state.runtime.view(handle.program()).is_none());
        assert!(!state.decisions.contains_key(handle.program()));
    }

    #[test]
    fn backend_waiting_gate_also_blocks_forced_resume() {
        let config = ProgramSchedulerConfig {
            admission_waiting_request_threshold: 1,
            ..ProgramSchedulerConfig::default()
        };
        let scheduler = ProgramScheduler::new(config);
        let target = target();
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let now = Instant::now();
        let identity = identity("forced");
        let mut state = scheduler.test_ledger().state.lock();
        let handle = state.runtime.retain_request(
            &identity,
            crate::program_core::ContextTokens::estimated(100),
            None,
            now,
        );
        scheduler.ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            None,
        );
        state
            .decisions
            .get_mut(handle.program())
            .unwrap()
            .force_resume_deadline = Some(now);
        state.observations.insert(
            "rank-0".into(),
            RankObservationState {
                waiting_requests: Some(1),
                observed_at: Some(now),
                ..RankObservationState::default()
            },
        );
        assert!(scheduler
            .test_ledger()
            .rank_admission_plan(&state, handle.program(), "rank-0", now)
            .is_none());
    }

    #[tokio::test]
    async fn marked_program_continuation_does_not_double_count_growth() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = target();
        let first = scheduler
            .acquire(
                identity("marked"),
                crate::program_core::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        {
            let mut state = scheduler.test_ledger().state.lock();
            state
                .decisions
                .get_mut(first.program())
                .unwrap()
                .pause_when_idle = true;
            state
                .observations
                .get_mut("rank-0")
                .unwrap()
                .active_program_token_delta = 100.0;
        }
        let second = scheduler
            .acquire(
                identity("marked"),
                crate::program_core::ContextTokens::estimated(200),
                &[target],
                None,
            )
            .await
            .unwrap();
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state.observations["rank-0"].active_program_token_delta,
            100.0
        );
        drop(state);
        scheduler.complete(&first, true, false, Some(100), Some(0.1));
        scheduler.complete(&second, true, true, Some(200), Some(0.1));
    }
    fn capacity_scheduler() -> ProgramScheduler {
        let mut config = ProgramSchedulerConfig {
            capacity_first_binding: true,
            binding_strategy: crate::program_scheduling::ProgramBindingStrategy::ProgramRoundRobin,
            max_active_programs_per_target: 1,
            metrics_interval: Duration::from_secs(60),
            queue_timeout: Duration::from_secs(30),
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(10_000);
        config.progress_ttl.decode_buffer_tokens = 10;
        let scheduler = ProgramScheduler::new(config);
        scheduler.sync_targets("model", &[target()]);
        scheduler
    }

    #[tokio::test]
    async fn cold_force_deadline_follows_the_fifo_head_without_bypassing_the_active_cap() {
        let scheduler = capacity_scheduler();
        let owner = scheduler
            .acquire(identity("owner"), 100, &[target()], None)
            .await
            .unwrap();
        let priority = register_turn(&scheduler, identity_with_priority("priority", 10), 100);
        let urgent = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"urgent","expected_resume":true,"deadline_seconds":0
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let first = register_turn(&scheduler, urgent, 100);
        let next = register_turn(&scheduler, identity("urgent"), 100);
        assert!(first.binding_task().unwrap().is_none());
        scheduler.complete(&owner, true, true, Some(100), None);
        assert!(priority.binding_task().unwrap().is_none());
        let task = first.binding_task().unwrap().unwrap();
        drop(first);
        assert!(!scheduler
            .test_ledger()
            .transaction()
            .commit_binding(&task, "rank-0"));
        assert!(next.binding_task().unwrap().is_none());
        assert!(priority.binding_task().unwrap().is_some());
        let state = scheduler.test_ledger().state.lock();
        let successor = next.handle().program();
        assert_eq!(
            state.decisions[successor].force_resume_deadline,
            state
                .runtime
                .front_arrived_at(successor)
                .map(|at| at + Duration::from_secs(30))
        );
    }

    #[tokio::test]
    async fn capacity_first_orders_two_cold_heads_and_confirms_the_cursor_once() {
        let scheduler = capacity_scheduler();
        let winner = register_turn(&scheduler, identity("a"), 100);
        let first = winner.binding_task().unwrap().unwrap();
        let recommendation = recommend_rank(&scheduler, &first).await;
        let loser = register_turn(&scheduler, identity("b"), 100);
        assert!(
            loser.binding_task().unwrap().is_none(),
            "a later cold head cannot bypass the first on its only feasible rank"
        );
        assert_eq!(scheduler.cursor("model"), 0);
        assert!(scheduler.commit_binding(&first, recommendation));
        assert!(loser.binding_task().unwrap().is_none());
        let duplicate = recommend_rank(&scheduler, &first).await;
        assert!(!scheduler.commit_binding(&first, duplicate));
        assert_eq!(scheduler.cursor("model"), 1);
        drop(winner); // Cancel an authorized request before claim.
        assert_eq!(scheduler.cursor("model"), 1);
        let dispatch = scheduler.wait_dispatch(loser, None).await.unwrap();
        assert_eq!(scheduler.cursor("model"), 2);
        scheduler.complete(&dispatch, true, true, None, None);
        assert!(scheduler
            .test_ledger()
            .state
            .lock()
            .capacity_waiters
            .is_empty());
    }

    #[tokio::test]
    async fn capacity_first_regular_retained_turn_rechecks_growth_without_rebinding() {
        let scheduler = capacity_scheduler();
        let ledger = scheduler.test_ledger();
        let targets = [target()];
        let owner = ProgramIdentity::from_request(
            None,
            Some(&json!({
                "vllm_xargs": {"agentic_context":{
                    "program_id":"growing", "expected_resume":true, "kv_retention_ttl_seconds":60
                }}
            })),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let first = scheduler
            .acquire(owner.clone(), 100, &targets, None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(100), None);
        assert_eq!(
            ledger.state.lock().runtime.placement(first.program()),
            Some("rank-0")
        );

        let mut growth = Box::pin(scheduler.acquire(owner.clone(), 20_000, &targets, None));
        assert!(futures::poll!(&mut growth).is_pending());
        {
            let state = ledger.state.lock();
            assert_eq!(state.runtime.placement(first.program()), None);
            assert_eq!(state.bindings.binding(&owner), Some("rank-0"));
            assert_eq!(state.runtime.retained_request_count(), 1);
            assert_eq!(ledger.target_usage(&state, "rank-0", Instant::now()), 0.0);
        }
        assert_eq!(scheduler.cursor("model"), 1);
        let mut smaller = Box::pin(scheduler.acquire(owner.clone(), 200, &targets, None));
        assert!(futures::poll!(&mut smaller).is_pending());
        drop(growth);
        let next = tokio::time::timeout(Duration::from_secs(2), smaller)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(next.program(), first.program());
        assert_eq!(next.target_id, first.target_id);
        assert_eq!(next.context_tokens(), 200);
        assert_eq!(scheduler.cursor("model"), 1);
        scheduler.complete(&next, true, true, Some(200), None);
    }

    #[tokio::test]
    async fn capacity_first_stale_cursor_cannot_commit_even_with_free_capacity() {
        let mut scheduler = capacity_scheduler();
        scheduler
            .test_ledger_mut()
            .config
            .max_active_programs_per_target = 2;
        let mut other = target();
        other.id = "rank-1".into();
        other.dp_rank = Some(1);
        let targets = [other, target()];
        scheduler.sync_targets("model", &targets);
        let child = ProgramIdentity::from_request(
            None,
            Some(&json!({
                "vllm_xargs": {"agentic_context":{"task_id":"task","agent_id":"researcher"}}
            })),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let turn = register_turn(&scheduler, child.clone(), 50);
        let task = turn.binding_task().unwrap().unwrap();
        let stale = recommend_rank(&scheduler, &task).await;
        let owner = scheduler
            .acquire(identity("session"), 100, &targets, None)
            .await
            .unwrap();
        assert_eq!(owner.target_id, "rank-0");
        assert!(!scheduler.commit_binding(&task, stale));
        assert!(scheduler
            .test_ledger()
            .state
            .lock()
            .bindings
            .binding(&child)
            .is_none());
        assert_eq!(scheduler.cursor("model"), 1);
        let dispatch = scheduler.wait_dispatch(turn, None).await.unwrap();
        assert_eq!(dispatch.program().program_id(), "task:researcher");
        assert_eq!(dispatch.target_id, "rank-1");
        scheduler.complete(&owner, true, true, None, None);
        scheduler.complete(&dispatch, true, true, None, None);
    }

    #[tokio::test]
    async fn capacity_first_fences_removed_reused_target_and_cancelled_generation() {
        let scheduler = capacity_scheduler();
        let first = register_turn(&scheduler, identity("a"), 100);
        let task = first.binding_task().unwrap().unwrap();
        let stale = recommend_rank(&scheduler, &task).await;
        scheduler.sync_targets("model", &[]);
        assert_eq!(first.binding_task().err(), Some(ScheduleError::NoTargets));
        scheduler.sync_targets("model", &[target()]);
        assert!(!scheduler.commit_binding(&task, stale));
        let task = first.binding_task().unwrap().unwrap();
        let stale = recommend_rank(&scheduler, &task).await;
        drop(first);
        let next = register_turn(&scheduler, identity("a"), 100);
        assert!(!scheduler.commit_binding(&task, stale));
        assert_eq!(scheduler.cursor("model"), 0);
        let active = scheduler.wait_dispatch(next, None).await.unwrap();
        let continuation = scheduler
            .acquire(identity("a"), 120, &[target()], None)
            .await
            .unwrap();
        assert_eq!(scheduler.cursor("model"), 1);
        assert_eq!(active.target_id, continuation.target_id);
        scheduler.complete(&active, true, false, None, None);
        scheduler.complete(&continuation, true, true, None, None);
    }

    #[tokio::test]
    async fn capacity_first_one_release_wakes_the_33rd_waiter_without_another_tick() {
        let scheduler = capacity_scheduler();
        let waiting = || scheduler.test_ledger().state.lock().capacity_waiters.len();
        let targets = [target()];
        let owner = scheduler
            .acquire(identity("owner"), 100, &targets, None)
            .await
            .unwrap();
        let mut oversized = Vec::new();
        for i in 0..32 {
            let mut waiter =
                Box::pin(scheduler.acquire(identity(&format!("big-{i}")), 20_000, &targets, None));
            assert!(futures::poll!(&mut waiter).is_pending());
            oversized.push(waiter);
        }
        let small = register_turn(&scheduler, identity("small"), 100);
        assert!(small.binding_task().unwrap().is_none());
        assert_eq!(waiting(), 33);
        scheduler.complete(&owner, true, true, None, None);
        // Observe Notify itself: re-polling acquire could succeed without a wakeup.
        tokio::time::timeout(Duration::from_secs(2), small.guard.handle().notified())
            .await
            .unwrap();
        let dispatch = scheduler.wait_dispatch(small, None).await.unwrap();
        assert_eq!(waiting(), 32);
        scheduler.complete(&dispatch, true, true, None, None);
        drop(oversized);
        assert_eq!(waiting(), 0);
    }

    #[tokio::test]
    async fn capacity_first_scoring_cannot_extend_the_deadline_or_retain_a_seat() {
        use crate::program_scheduling::{
            ProgramBindingCandidate, ProgramBindingStrategy, SessionRankScorer,
        };
        struct Slow;
        #[async_trait::async_trait]
        impl SessionRankScorer for Slow {
            async fn recommend(
                &self,
                _: &[ProgramBindingCandidate],
            ) -> Result<Option<String>, ScheduleError> {
                futures::future::pending().await
            }
        }
        let mut scheduler = capacity_scheduler();
        scheduler.use_test_strategy(ProgramBindingStrategy::KvAware);
        scheduler.test_ledger_mut().config.queue_timeout = Duration::from_millis(10);
        let result = scheduler
            .acquire_with_scorer(
                identity("cancel"),
                ContextTokens::estimated(100),
                &[target()],
                None,
                Some(&Slow),
                None,
            )
            .await;
        assert_eq!(result.unwrap_err(), ScheduleError::QueueTimeout);
        let state = scheduler.test_ledger().state.lock();
        assert!(state.capacity_waiters.is_empty());
        assert_eq!(state.runtime.retained_request_count(), 0);
        assert!(state.bindings.binding(&identity("cancel")).is_none());
        assert_eq!(scheduler.cursor("model"), 0);
    }

    #[tokio::test]
    async fn capacity_first_pd_scorer_runs_unlocked_and_only_on_new_bindings() {
        use crate::program_scheduling::{
            ProgramBindingCandidate, ProgramBindingStrategy, SessionRankScorer,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Scorer<'a>(&'a ProgramScheduler, AtomicUsize);
        #[async_trait::async_trait]
        impl SessionRankScorer for Scorer<'_> {
            async fn recommend(
                &self,
                candidates: &[ProgramBindingCandidate],
            ) -> Result<Option<String>, ScheduleError> {
                assert!(self.0.test_ledger().state.try_lock().is_some());
                assert_eq!(candidates.len(), 1);
                self.1.fetch_add(1, Ordering::Relaxed);
                Ok(Some(candidates[0].target_id.clone()))
            }
        }
        let mut scheduler = pd_scheduler(1000);
        scheduler.test_ledger_mut().config.capacity_first_binding = true;
        scheduler.use_test_strategy(ProgramBindingStrategy::KvAware);
        scheduler.test_ledger_mut().config.queue_timeout = Duration::from_secs(3);
        scheduler.test_ledger_mut().config.metrics_interval = Duration::from_secs(10);
        let scorer = Scorer(&scheduler, AtomicUsize::new(0));
        let targets = [target()];
        for turn in 0..2 {
            let dispatch = scheduler
                .acquire_with_scorer(
                    identity("session"),
                    ContextTokens::estimated(100),
                    &targets,
                    None,
                    Some(&scorer),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(dispatch.target_id, "rank-0");
            scheduler.complete(&dispatch, true, turn == 1, Some(100), None);
        }
        assert_eq!(scorer.1.load(Ordering::Relaxed), 1);
    }

    fn pd_scheduler(capacity: usize) -> ProgramScheduler {
        pd_scheduler_with_low(capacity, 1.0)
    }

    fn pd_scheduler_with_low(capacity: usize, low_watermark_ratio: f64) -> ProgramScheduler {
        let mut config = ProgramSchedulerConfig {
            pd_mode: true,
            pd_explicit_ttl: true,
            queue_timeout: Duration::from_millis(200),
            metrics_interval: Duration::from_millis(5),
            force_resume_timeout: Duration::from_millis(1),
            ..ProgramSchedulerConfig::default()
        };
        config.progress_ttl.token_capacity = Some(capacity);
        config.progress_ttl.low_watermark_ratio = low_watermark_ratio;
        config.progress_ttl.decode_buffer_tokens = 10;
        config.progress_ttl.enable_batch_gain_admission = false;
        let scheduler = ProgramScheduler::new(config);
        scheduler.sync_targets("model", &[target()]);
        pd_observe(&scheduler, 0.0);
        scheduler
    }

    fn pd_observe(scheduler: &ProgramScheduler, usage: f64) {
        let targets = scheduler.all_targets();
        let epoch = scheduler.begin_observation(&targets);
        scheduler.apply_observations(
            epoch,
            targets
                .into_iter()
                .map(|t| super::super::BackendObservation {
                    target_id: t.id,
                    base_url: t.base_url,
                    dp_rank: t.dp_rank,
                    kv_cache_usage: Some(usage),
                    running_requests: Some(0),
                    waiting_requests: Some(0),
                    observed_at: Instant::now(),
                }),
        );
    }

    #[tokio::test]
    async fn completion_releases_the_seat_if_the_ttl_exceeds_the_remaining_clock_range() {
        // At settlement the clock has advanced since validating the request.
        // Use a trusted adapter override to reach the same boundary without
        // depending on the platform's Instant representation or a real sleep.
        let mut scheduler = pd_scheduler(10_000);
        scheduler
            .test_ledger_mut()
            .config
            .progress_ttl
            .max_acting_ttl = Duration::MAX;
        let dispatch = scheduler
            .acquire(identity("ttl-range"), 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete_with_pd_ttl(
            &dispatch,
            true,
            false,
            ProgramUsageObservation::default(),
            None,
            Some(Duration::MAX),
        );

        let state = scheduler.test_ledger().state.lock();
        let decision = &state.decisions[dispatch.program()];
        assert_eq!(decision.last_applied_acting_ttl, Duration::ZERO);
        assert_eq!(decision.ttl_deadline, None);
        assert_eq!(
            decision.last_pause_reason,
            Some(ProgramPauseReason::TtlExpired)
        );
        assert_eq!(
            state.runtime.state(dispatch.program()),
            Some((ProgramState::Paused, ProgramStatus::Acting))
        );
    }

    #[tokio::test]
    async fn pd_retry_rechecks_capacity_and_fences_old_completion() {
        let mut scheduler = pd_scheduler(100);
        scheduler
            .test_ledger_mut()
            .config
            .progress_ttl
            .low_watermark_ratio = 0.9;
        let first = scheduler
            .acquire(
                identity_with_expected_resume("retry", false),
                20,
                &[target()],
                None,
            )
            .await
            .unwrap();
        assert!(!first.expected_resume());
        assert!(first.pending_output_prediction().is_some());
        let retry = scheduler.restart_pd_attempt(&first).unwrap();
        assert_ne!(first.attempt_id(), retry.attempt_id());
        assert!(!retry.expected_resume());
        assert!(retry.pending_output_prediction().is_some());
        assert!(!first.return_time_keys().is_empty());
        assert_eq!(retry.return_time_keys(), first.return_time_keys());
        scheduler.complete(&first, false, false, Some(20), None);
        assert!(scheduler.dispatch_is_current(&retry));
        pd_observe(&scheduler, 0.95);
        assert!(scheduler.restart_pd_attempt(&retry).is_none());
        assert!(scheduler.dispatch_is_current(&retry));
        scheduler.complete(&retry, false, false, Some(20), None);
        assert!(!scheduler.dispatch_is_current(&retry));
    }

    #[tokio::test]
    async fn pd_force_timeout_never_bypasses_immediate_capacity() {
        let scheduler = pd_scheduler(100);
        let result = scheduler
            .acquire(identity("too-big"), 101, &[target()], None)
            .await;
        assert!(matches!(result, Err(ScheduleError::QueueTimeout)));
        assert_eq!(
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .retained_request_count(),
            0
        );
    }

    #[tokio::test]
    async fn pd_serial_turns_wait_for_completion_and_keep_d_affinity() {
        let scheduler = pd_scheduler(1000);
        let first = scheduler
            .acquire(identity("serial"), 100, &[target()], None)
            .await
            .unwrap();
        let targets = [target()];
        let future = scheduler.acquire(identity("serial"), 110, &targets, None);
        tokio::pin!(future);
        assert!(tokio::time::timeout(Duration::from_millis(15), &mut future)
            .await
            .is_err());
        assert_eq!(
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .view(first.program())
                .unwrap()
                .in_flight_requests,
            1
        );
        scheduler.complete(&first, true, false, None, None);
        pd_observe(&scheduler, 0.0);
        let second = future.await.unwrap();
        assert_eq!(second.target_id, first.target_id);
        assert_eq!(second.placement_epoch(), first.placement_epoch());
        scheduler.complete(&second, true, false, None, None);
        assert_eq!(
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .view(second.program())
                .unwrap()
                .in_flight_requests,
            0
        );
    }

    #[tokio::test]
    async fn pd_cancel_waiting_turn_does_not_cancel_in_flight_turn() {
        let scheduler = pd_scheduler(1000);
        let first = scheduler
            .acquire(identity("cancel"), 100, &[target()], None)
            .await
            .unwrap();
        {
            let targets = [target()];
            let future = scheduler.acquire(identity("cancel"), 110, &targets, None);
            tokio::pin!(future);
            assert!(tokio::time::timeout(Duration::from_millis(10), &mut future)
                .await
                .is_err());
        }
        let state = scheduler.test_ledger().state.lock();
        let view = state.runtime.view(first.program()).unwrap();
        assert_eq!(view.in_flight_requests, 1);
        assert_eq!(view.waiting_requests, 0);
        drop(state);
        scheduler.complete(&first, false, false, None, None);
    }

    #[tokio::test]
    async fn pd_returning_turn_rechecks_growth_without_counting_q_twice() {
        let scheduler = pd_scheduler(300);
        let initial = ProgramIdentity::from_request(
            None,
            Some(&json!({
            "vllm_xargs":{"agentic_context":{"program_id":"growth","expected_resume":true,
            "kv_retention_ttl_seconds":2.0}}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let first = scheduler
            .acquire(initial, 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, None, None);
        pd_observe(&scheduler, 0.0);
        let second = scheduler
            .acquire(identity("growth"), 180, &[target()], None)
            .await
            .unwrap();
        assert_eq!(second.placement_epoch(), first.placement_epoch());
        scheduler.complete(&second, true, false, None, None);
        pd_observe(&scheduler, 0.0);
        let result = scheduler
            .acquire(identity("growth"), 400, &[target()], None)
            .await;
        assert!(matches!(result, Err(ScheduleError::QueueTimeout)));
    }

    #[tokio::test]
    async fn pd_wire_output_budget_cannot_be_reduced_by_hint() {
        let scheduler = pd_scheduler(200);
        let mut request = identity("output");
        request.reserve_pd_output(160);
        let result = scheduler.acquire(request, 50, &[target()], None).await;
        assert!(matches!(result, Err(ScheduleError::QueueTimeout)));
    }

    #[tokio::test]
    async fn pd_native_occupancy_blocks_even_after_logical_release() {
        let scheduler = pd_scheduler(200);
        pd_observe(&scheduler, 0.95);
        let result = scheduler
            .acquire(identity("native-full"), 50, &[target()], None)
            .await;
        assert!(matches!(result, Err(ScheduleError::QueueTimeout)));
    }

    #[tokio::test]
    async fn pd_scrape_keeps_native_usage_and_unreflected_program_reservation() {
        let mut scheduler = pd_scheduler(1_000);
        // Additive accounting is now the explicit opt-out; the shipped default
        // is exclusive (see `pd_exclusive_accounting_keeps_native_occupancy_as_a_floor`).
        scheduler
            .test_ledger_mut()
            .config
            .pd_exclusive_capacity_accounting = false;
        pd_observe(&scheduler, 0.5);
        let first = scheduler
            .acquire(identity("prefilling"), 290, &[target()], None)
            .await
            .unwrap();
        // The first Program has a 300-token D reservation, but has not yet
        // entered D; all 500 native tokens belong to other traffic.
        pd_observe(&scheduler, 0.5);
        assert_eq!(
            scheduler.test_ledger().target_usage(
                &scheduler.test_ledger().state.lock(),
                "rank-0",
                Instant::now()
            ),
            800.0
        );
        let second = scheduler
            .acquire(identity("second"), 290, &[target()], None)
            .await;
        assert!(matches!(second, Err(ScheduleError::QueueTimeout)));
        scheduler.complete(&first, false, false, None, None);
    }

    #[tokio::test]
    async fn pd_exclusive_accounting_keeps_native_occupancy_as_a_floor() {
        let mut scheduler = pd_scheduler(1_000);
        scheduler
            .test_ledger_mut()
            .config
            .pd_exclusive_capacity_accounting = true;
        pd_observe(&scheduler, 0.5);
        let first = scheduler
            .acquire(identity("resident"), 290, &[target()], None)
            .await
            .unwrap();
        // The 500 native tokens already cover the 300-token reservation: the
        // two figures describe the same KV, so usage stays at the native floor
        // instead of becoming 800.
        pd_observe(&scheduler, 0.5);
        assert_eq!(
            scheduler.test_ledger().target_usage(
                &scheduler.test_ledger().state.lock(),
                "rank-0",
                Instant::now()
            ),
            500.0
        );
        // Additive accounting would need 800 + 300 > 1000 and keep this turn
        // queued; exclusive accounting admits it against real free capacity.
        let second = scheduler
            .acquire(identity("second"), 290, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&second, false, false, None, None);
        scheduler.complete(&first, false, false, None, None);
    }

    #[tokio::test]
    async fn pd_prefill_kv_pressure_tightens_the_count_cap_to_the_permits() {
        let mut scheduler = pd_scheduler(1_000);
        scheduler
            .test_ledger_mut()
            .config
            .max_active_programs_per_target = 2;
        scheduler.test_ledger_mut().config.pd_prefill_permits = 1;
        scheduler.test_ledger_mut().config.pd_prefill_kv_high = 0.5;
        scheduler.test_ledger_mut().config.pd_prefill_kv_window = Duration::from_secs(10);
        let first = scheduler
            .acquire(identity("first"), 100, &[target()], None)
            .await
            .unwrap();
        // Under P KV pressure the cap falls back to the single prefill permit,
        // so a second Program must wait even though the count cap is two.
        pd_observe(&scheduler, 0.0);
        scheduler.observe_prefill_kv_usage(0.9);
        let blocked = scheduler
            .acquire(identity("second"), 100, &[target()], None)
            .await;
        assert!(matches!(blocked, Err(ScheduleError::QueueTimeout)));
        // Once the P pool drains the configured cap applies again.
        pd_observe(&scheduler, 0.0);
        scheduler.observe_prefill_kv_usage(0.1);
        let second = scheduler
            .acquire(identity("second"), 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&second, false, false, None, None);
        scheduler.complete(&first, false, false, None, None);
    }

    #[tokio::test]
    async fn pd_stale_or_missing_metrics_fail_closed() {
        let scheduler = pd_scheduler(200);
        scheduler.test_ledger().state.lock().observations.clear();
        let result = scheduler
            .acquire(identity("unknown"), 50, &[target()], None)
            .await;
        assert!(matches!(result, Err(ScheduleError::QueueTimeout)));
    }
    #[tokio::test]
    async fn pd_disabled_ttl_and_received_cache_never_grant_long_term_protection() {
        let mut scheduler = pd_scheduler(1000);
        scheduler.test_ledger_mut().config.pd_explicit_ttl = false;
        let request = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":"ttl-off","expected_resume":true,"kv_retention_ttl_seconds":1e19}}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(request, 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            false,
            super::super::ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(1),
                cached_prompt_tokens: Some(100),
            },
            None,
        );
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state.runtime.view(dispatch.program()).unwrap().state,
            ProgramState::Paused
        );
        assert_eq!(state.decisions[dispatch.program()].shared_prefix_tokens, 0);
    }

    #[tokio::test]
    async fn pd_explicit_ttl_is_clipped_to_deployment_maximum() {
        let mut scheduler = pd_scheduler(1000);
        scheduler
            .test_ledger_mut()
            .config
            .progress_ttl
            .max_acting_ttl = Duration::from_millis(20);
        let request = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":"ttl-clamp","expected_resume":true,"kv_retention_ttl_seconds":1e19}}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(request, 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&dispatch, true, false, None, None);
        {
            let state = scheduler.test_ledger().state.lock();
            let decision = &state.decisions[dispatch.program()];
            assert_eq!(decision.last_applied_acting_ttl, Duration::from_millis(20));
            assert!(decision.ttl_deadline.is_some());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
        scheduler.tick();
        assert_eq!(
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .view(dispatch.program())
                .unwrap()
                .state,
            ProgramState::Paused
        );
    }
}
