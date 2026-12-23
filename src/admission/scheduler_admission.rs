//! Retain the exact request, coordinate checks and commit logical placement.
//! Ordering, read-only capacity plans and execution permits have separate owners.

use super::output_length;
use super::scheduler::{Admission, CandidateScope};
use super::scheduler_capacity::RankAdmissionPlan;
use super::scheduler_state::{PlacementCharge, ProgramPauseReason, ProgramSchedulerState};
use super::transaction::AdmissionTransaction;
use super::ContextTokens;
use super::{
    ProgramDispatch, ProgramIdentity, ProgramRef, ProgramRequestHandle, ProgramState,
    ProgramStatus, ScheduleError,
};
use crate::metrics::{AgentAwareAdmissionMetrics, RouterMetrics};
use std::time::Instant;
use tracing::{debug, info};

/// This value owns cancellation from registration up to synchronous dispatch.
/// The FIFO handle and prediction keys always describe the same arrival.
pub(crate) struct WaitingTurn<'a> {
    guard: AdmissionGuard<'a>,
    deadline: Instant,
    expected_resume: bool,
    pending_output_prediction: Option<output_length::PendingOutputPrediction>,
    return_time_keys: Vec<super::prediction_profile::ReturnTimeKey>,
}

/// The arrival and the home recommendation share one synchronous transaction.
pub(crate) struct Arrival<'a> {
    tx: AdmissionTransaction<'a>,
    identity: ProgramIdentity,
    context: ContextTokens,
    routing_text: Option<String>,
    arrived_at: Instant,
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
        }
    }
}

impl<'a> Arrival<'a> {
    pub(crate) fn initial_placement(
        &self,
    ) -> Option<(
        &ProgramIdentity,
        Vec<super::ProgramBindingCandidate>,
        Option<&str>,
    )> {
        if self.tx.state.runtime.current(&self.identity).is_some() {
            return None;
        }
        Some((
            &self.identity,
            self.tx.ledger.binding_candidates_for(
                &self.tx.state,
                &self.identity,
                self.arrived_at,
                CandidateScope::New(self.context.tokens()),
            ),
            self.routing_text.as_deref(),
        ))
    }

    pub(crate) fn register(self, home: Option<String>) -> Result<WaitingTurn<'a>, ScheduleError> {
        let Arrival {
            mut tx,
            identity,
            context,
            routing_text,
            arrived_at,
        } = self;
        let ledger = tx.ledger;
        let expected_resume = identity.expected_resume();
        let (handle, pending_output_prediction, return_time_keys) = {
            let state = &mut *tx.state;
            // No FIFO entry or generation exists for a rejected recommendation.
            if let Some(target) = &home {
                if !state
                    .model_targets
                    .get(identity.model_pool())
                    .is_some_and(|targets| targets.contains(target))
                {
                    return Err(ScheduleError::NoTargets);
                }
            } else if state
                .runtime
                .current(&identity)
                .and_then(|program| state.runtime.decision(program))
                .is_none_or(|decision| decision.last_target.is_none())
            {
                return Err(ScheduleError::NoTargets);
            }
            let returning_to_retained_placement = state
                .runtime
                .current(&identity)
                .and_then(|p| state.runtime.view(p))
                .is_some_and(|v| {
                    v.state == ProgramState::Active && v.status == ProgramStatus::Acting
                });
            let handle = state.runtime.retain_request(
                &identity,
                context,
                routing_text.as_deref(),
                arrived_at,
            );
            let reference = handle.program().clone();
            let is_head = state.runtime.is_front(&handle);
            if is_head
                && state
                    .runtime
                    .view(&reference)
                    .is_some_and(|v| v.in_flight_requests == 0)
            {
                ledger.observe_return(state, &reference, arrived_at);
            }
            ledger.ensure_decision_state(
                state,
                &identity,
                reference.clone(),
                context,
                arrived_at,
                home,
            );
            let (pending_output_prediction, return_time_keys) =
                ledger.predict_turn(state, &identity, &reference);
            // Shadow rollout samples the prepared counterfactual once the
            // decision state reflects this arrival.
            if let Some(shadow_tokens) = context.shadow_tokens() {
                if let Some(target_id) = state
                    .runtime
                    .decision(&reference)
                    .and_then(|decision| decision.last_target.clone())
                {
                    ledger.record_shadow_admission(
                        state,
                        &reference,
                        &target_id,
                        arrived_at,
                        shadow_tokens,
                    );
                }
            }
            if let Some(placement) = state.runtime.placement(&reference).map(str::to_owned) {
                if is_head {
                    if returning_to_retained_placement && !ledger.config.pd_mode {
                        // Keep the ordinary Program's conservative history while
                        // its Acting placement is still retained, as before R2.
                        let budget = state
                            .runtime
                            .scheduled(&reference)
                            .budget
                            .private_tokens(ledger.config.progress_ttl.decode_buffer_tokens);
                        ledger.reserve_head(state, &reference, &placement, budget);
                    } else {
                        ledger.reprice_head(state, &reference, &placement);
                    }
                } else if !ledger.config.pd_mode && !state.runtime.has_in_flight(&reference) {
                    // A tail may arrive after activation but before the first
                    // dispatch. Reserve the immediate successor under the lock.
                    let live = state.runtime.scheduled(&reference).charge.live;
                    ledger.reserve_head(state, &reference, &placement, live);
                }
            } else if is_head {
                let target_id = state
                    .runtime
                    .decision(&reference)
                    .and_then(|decision| decision.last_target.clone())
                    .ok_or(ScheduleError::NoTargets)?;
                ledger.enqueue_bound(state, &reference, &target_id, arrived_at);
            }
            if is_head {
                if ledger.config.binding_only {
                    ledger.activate_binding_only(state, &reference);
                } else {
                    ledger.run_request_arrival_decisions(state, Instant::now());
                }
            }
            (handle, pending_output_prediction, return_time_keys)
        };
        Ok(WaitingTurn {
            guard: AdmissionGuard::new(ledger, handle),
            deadline: arrived_at
                .checked_add(ledger.config.queue_timeout)
                .unwrap_or(arrived_at),
            expected_resume,
            pending_output_prediction,
            return_time_keys,
        })
    }
}

impl WaitingTurn<'_> {
    pub(crate) fn handle(&self) -> &ProgramRequestHandle {
        self.guard.handle()
    }
    pub(crate) fn check_deadline(&self) -> Result<(), ScheduleError> {
        if Instant::now() >= self.deadline {
            return Err(ScheduleError::QueueTimeout);
        }
        Ok(())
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
                    .runtime
                    .decision(handle.program())
                    .and_then(|decision| decision.wait.force_at)
                    .filter(|force| *force > now);
                // A different head may be polled before this one's deadline.
                // Only this head's timer can guarantee a retry after it expires.
                match force {
                    Some(at) if !ledger.config.pd_mode => at.min(self.deadline),
                    Some(at) => at.min(refresh),
                    None => refresh,
                }
            } else {
                // A tail or a serial successor waits for its predecessor.
                // Its hard timeout remains armed even without observations.
                self.deadline
            }
        };
        if tokio::time::timeout_at(wake_at.into(), handle.notified())
            .await
            .is_err()
        {
            self.check_deadline()?;
            let mut state = ledger.state.lock();
            if state.runtime.is_front(handle) {
                ledger.run_request_arrival_decisions(&mut state, Instant::now());
            }
        }
        self.check_deadline()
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
            .views_in(ProgramState::Active)
            .filter(|p| p.placement == Some(old.target_id.as_str()))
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
            .runtime
            .decision(program)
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

    /// Once there are no outstanding attempts, the next FIFO entry owns
    /// prompt provenance and the pending output hint. Empty queues drop the hint.
    pub(super) fn promote_head(&self, state: &mut ProgramSchedulerState, program: &ProgramRef) {
        let context = state.runtime.front_facts(program);
        let output = state
            .runtime
            .front_request_hints(program)
            .and_then(|h| h.expected_output_tokens);
        if let Some(decision) = state.runtime.decision_mut(program) {
            if let Some(context) = context {
                decision.budget.arrive(context, output, self.config.pd_mode);
            } else {
                decision.budget.output_token_reservation = None;
            }
        }
    }

    /// Replacing an unclaimed head must leave the live charge intact, even
    /// when a compacted placement costs less than the Program's history.
    pub(super) fn reprice_head(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target: &str,
    ) {
        let live = if state.runtime.has_in_flight(program) {
            state.runtime.scheduled(program).charge.live
        } else {
            self.head_private_tokens(state, program)
        };
        self.reserve_head(state, program, target, live);
    }

    pub(super) fn head_private_tokens(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
    ) -> f64 {
        let budget = &state.runtime.scheduled(program).budget;
        let buffer = self.config.progress_ttl.decode_buffer_tokens;
        if !self.config.pd_mode {
            if let Some(prompt) = state.runtime.front_request_context(program) {
                let output = state
                    .runtime
                    .front_request_hints(program)
                    .and_then(|h| h.expected_output_tokens)
                    .unwrap_or(buffer);
                return budget.private_tokens_from_context(prompt, buffer, Some(output));
            }
        }
        budget.private_tokens(buffer)
    }

    /// A seat covers the current head or live attempts, plus the growth of
    /// the immediate overlapping successor. Reserve it even before the first
    /// dispatch so a competitor cannot take its capacity in that interval.
    pub(super) fn reserve_head(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target: &str,
        live: f64,
    ) {
        let previous = state.runtime.scheduled(program).charge;
        let unclaimed_head_growth = if state.runtime.has_in_flight(program) {
            0.0
        } else {
            // Repricing an undispatched head can shrink its deferred growth.
            (previous.unclaimed_head_growth - (previous.live - live).max(0.0)).max(0.0)
        };
        let charge = self.head_charge(state, program, live, unclaimed_head_growth);
        Self::set_charge(state, program, target, charge, None);
    }

    fn head_charge(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        live: f64,
        unclaimed_head_growth: f64,
    ) -> PlacementCharge {
        let mut charge = PlacementCharge {
            live,
            unclaimed_head_growth,
            ..Default::default()
        };
        if !self.config.pd_mode {
            if let Some((request_id, prompt, output)) = state.runtime.overlapping_request(program) {
                let buffer = self.config.progress_ttl.decode_buffer_tokens;
                let budget = &state.runtime.scheduled(program).budget;
                let output = output.unwrap_or(buffer);
                let live_output = budget.output_token_reservation.unwrap_or(buffer) as f64;
                let private_prompt = prompt.saturating_sub(budget.shared_prefix_tokens) as f64;
                charge.pending_growth = (private_prompt - (live - live_output)).max(0.0)
                    + (output as f64 - live_output).max(0.0);
                charge.pending_request_id = Some(request_id);
            }
        }
        charge
    }

    // Promotion commits the successor's seat while it is still waiting to
    // dispatch. Carry the converted growth until its actual claim.
    pub(super) fn promote_unclaimed_head_charge(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target: &str,
        live: f64,
    ) {
        let previous = state.runtime.scheduled(program).charge;
        let retained_head =
            (previous.unclaimed_head_growth - (previous.live - live).max(0.0)).max(0.0);
        let promoted_growth = previous.pending_growth.min((live - previous.live).max(0.0));
        let charge = self.head_charge(state, program, live, retained_head + promoted_growth);
        Self::set_charge(state, program, target, charge, Some(promoted_growth));
    }

    fn waits_for_completion(&self, state: &ProgramSchedulerState, program: &ProgramRef) -> bool {
        self.config.pd_mode && state.runtime.has_in_flight(program)
    }

    fn wake_successor(&self, state: &ProgramSchedulerState, program: &ProgramRef) {
        if !self.waits_for_completion(state, program) {
            state.runtime.notify_front(program);
        }
    }

    pub(crate) fn cancel_retained_request(&self, handle: &ProgramRequestHandle) {
        let mut state = self.state.lock();
        let placement = state.runtime.placement(handle.program()).map(str::to_owned);
        let Some(was_front) = state.runtime.withdraw_request(handle) else {
            return;
        };
        if !was_front {
            if !self.config.pd_mode && !state.runtime.has_in_flight(handle.program()) {
                if let Some(target) = placement {
                    let live = state.runtime.scheduled(handle.program()).charge.live;
                    self.reserve_head(&mut state, handle.program(), &target, live);
                    self.schedule_waiting(&mut state, Instant::now());
                }
            }
            return;
        }
        self.wake_successor(&state, handle.program());
        let after = state.runtime.view(handle.program());
        if after.as_ref().is_some_and(|v| v.in_flight_requests == 0) {
            self.promote_head(&mut state, handle.program());
        }
        if let Some(target_id) = placement {
            if after
                .as_ref()
                .is_some_and(|v| v.state == ProgramState::Paused)
            {
                Self::set_charge(
                    &mut state,
                    handle.program(),
                    &target_id,
                    Default::default(),
                    None,
                );
                if let Some(decision) = state.runtime.decision_mut(handle.program()) {
                    let now = Instant::now();
                    decision.paused_at = Some(now);
                    decision.last_pause_reason = Some(ProgramPauseReason::RequestCancelled);
                    decision.rounds_since_activation = 0;
                    decision.pause_when_idle = false;
                    Self::restart_shared_prefix_freshness(decision, now);
                }
            } else {
                if self.config.pd_mode || state.runtime.has_in_flight(handle.program()) {
                    self.reprice_head(&mut state, handle.program(), &target_id);
                } else {
                    let live = self.head_private_tokens(&state, handle.program());
                    self.promote_unclaimed_head_charge(
                        &mut state,
                        handle.program(),
                        &target_id,
                        live,
                    );
                }
            }
        }
        let program = handle.program();
        let keep_queued = state
            .runtime
            .view(program)
            .is_some_and(|view| view.waiting_requests > 0);
        if keep_queued {
            if let Some(target) = state
                .runtime
                .decision(program)
                .filter(|d| d.wait.since.is_some())
                .and_then(|d| d.last_target.clone())
            {
                self.set_force_resume_deadline(&mut state, &target, program, Instant::now());
            }
        } else {
            self.finish_wait(&mut state, program);
        }
        let remove_unstarted = state
            .runtime
            .view(program)
            .is_some_and(|view| view.in_flight_requests == 0 && view.waiting_requests == 0)
            && state
                .runtime
                .decision(program)
                .is_some_and(|decision| decision.completed_requests == 0);
        if remove_unstarted {
            self.release_program(&mut state, program, Instant::now());
        }
        self.schedule_waiting(&mut state, Instant::now());
    }

    pub(super) fn schedule_waiting(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        self.schedule_bound(state, now)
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

    pub(super) fn commit_admission(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        plan: RankAdmissionPlan,
        now: Instant,
    ) -> bool {
        let previous_target = state
            .runtime
            .decision(program)
            .and_then(|decision| decision.last_target.clone());
        let Some(decision) = state.runtime.decision(program) else {
            return false;
        };
        // A compacted head may cost less than the conservative history.
        // Only binding-only placements have no admission plan to charge.
        let tokens = if self.config.binding_only {
            decision
                .budget
                .private_tokens(self.config.progress_ttl.decode_buffer_tokens)
        } else {
            plan.required_tokens
        };
        if !state.runtime.activate(program, target_id.to_string()) {
            return false;
        }
        self.finish_wait(state, program);
        self.promote_head(state, program);
        if let Some(decision) = state.runtime.decision_mut(program) {
            decision.last_target = Some(target_id.to_string());
            decision.rounds_since_activation = 0;
            decision.acting_since = None;
            decision.ttl_deadline = None;
            decision.segment_started_at.get_or_insert(now);
            decision.paused_at = None;
            decision.last_pause_reason = None;
            decision.pause_when_idle = false;
        }
        self.reserve_head(state, program, target_id, tokens);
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
        let Some(decision) = state.runtime.decision(program) else {
            return false;
        };
        let tokens = decision.charge.total();
        if !state.runtime.pause_idle(program) {
            return false;
        }
        if let Some(decision) = state.runtime.decision_mut(program) {
            decision.paused_at = Some(now);
            decision.last_pause_reason = Some(reason);
            decision.rounds_since_activation = 0;
            decision.acting_since = None;
            decision.ttl_deadline = None;
            decision.pause_when_idle = false;
            Self::restart_shared_prefix_freshness(decision, now);
        }
        Self::set_charge(state, program, &target_id, Default::default(), None);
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
        let duration = decision.budget.shared_prefix_fresh_until.map(|deadline| {
            deadline.saturating_duration_since(decision.budget.shared_prefix_freshness_anchor_at)
        });
        decision.budget.shared_prefix_freshness_anchor_at = pause_at;
        if let Some(duration) = duration {
            decision.budget.shared_prefix_fresh_until = Some(pause_at + duration);
        }
    }
}

impl AdmissionTransaction<'_> {
    pub(crate) fn claim_dispatch(
        &mut self,
        handle: &ProgramRequestHandle,
    ) -> Option<ProgramDispatch> {
        let state = &mut *self.state;
        if !state.runtime.is_front(handle)
            || !self
                .ledger
                .head_within_timeout(state, handle.program(), Instant::now())
        {
            return None;
        }
        if self.ledger.waits_for_completion(state, handle.program()) {
            return None;
        }
        let target = state.runtime.placement(handle.program())?.to_string();
        let overlapping = state.runtime.has_in_flight(handle.program());
        if self.ledger.config.pd_mode {
            let now = Instant::now();
            let capacity = self.ledger.config.progress_ttl.token_capacity?;
            let fresh = state
                .observations
                .get(&target)
                .filter(|o| self.ledger.observation_is_fresh(o, now))
                .filter(|o| o.kv_cache_usage.is_some())?;
            let waiting = fresh.waiting_requests.unwrap_or(usize::MAX);
            if self.ledger.config.admission_waiting_request_threshold > 0
                && waiting >= self.ledger.config.admission_waiting_request_threshold
            {
                return None;
            }
            if self.ledger.target_usage(state, &target, now)
                > capacity as f64 * self.ledger.config.progress_ttl.low_watermark_ratio
            {
                // Returning turns must re-admit growth, without adding their q twice.
                if self.ledger.pause_idle(
                    state,
                    handle.program(),
                    ProgramPauseReason::CapacityRepair,
                    now,
                ) {
                    self.ledger
                        .enqueue_bound(state, handle.program(), &target, now);
                }
                return None;
            }
        }
        // The same timestamp fences the exact FIFO removal and the attempt.
        let now = Instant::now();
        if !self
            .ledger
            .head_within_timeout(state, handle.program(), now)
        {
            return None;
        }
        let dispatch = state.runtime.take_dispatch(handle, target, now)?;
        self.ledger.wake_successor(state, handle.program());
        let buffer = self.ledger.config.progress_ttl.decode_buffer_tokens;
        let output = if state
            .runtime
            .view(dispatch.program())
            .is_some_and(|v| v.in_flight_requests > 1)
        {
            state
                .runtime
                .active_output_budget(dispatch.program(), buffer)
        } else {
            dispatch.request_hints().expected_output_tokens
        };
        // The current head is already charged. Commit its live budget without
        // discarding another attempt's output allowance.
        if let Some(decision) = state.runtime.decision_mut(dispatch.program()) {
            if dispatch.context_tokens() > decision.budget.context.tokens() {
                decision.budget.arrive(
                    dispatch.context_facts(),
                    output,
                    self.ledger.config.pd_mode,
                );
            } else {
                decision.budget.output_token_reservation = output;
            }
        }
        // Convert pending growth to live tokens and reserve the successor
        // in this transaction. No other Program can consume the gap.
        if !self.ledger.config.pd_mode {
            let charge = state.runtime.scheduled(dispatch.program()).charge;
            let (live, converted) = if overlapping {
                (charge.total(), charge.pending_growth)
            } else {
                (charge.live, charge.unclaimed_head_growth)
            };
            // A pending reservation can already be fully reclassified into
            // live before its claim, so the physical conversion may be zero.
            state
                .runtime
                .decision_mut(dispatch.program())
                .expect("claimed Program has decision state")
                .claim_observed_growth(overlapping);
            if converted > 0.0 {
                if let Some(rank) = state.observations.get_mut(&dispatch.target_id) {
                    rank.claimed_overlap_growth += converted;
                }
            }
            self.ledger
                .reserve_head(state, dispatch.program(), &dispatch.target_id, live);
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
    mod competition;
    mod ledger;
    use super::*;
    use crate::admission::scheduler_state::RankObservationState;
    use crate::admission::{ProgramResumeOrder, ProgramStatus};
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
    async fn fifo_head_owns_the_resume_hint_and_continuous_wait_keeps_its_age() {
        for global_queue in [false, true] {
            let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
                max_active_programs_per_target: 1,
                global_queue,
                ..Default::default()
            });
            let owner = scheduler
                .acquire(identity("owner"), 100, &[target()], None)
                .await
                .unwrap();
            let ledger = scheduler.test_ledger();
            let t0 = Instant::now() - Duration::from_secs(9);
            let enqueue = |at, seconds, home| {
                let id = ProgramIdentity::from_request(
                    None,
                    Some(&json!({"vllm_xargs":{"agentic_context":{
                        "program_id":"A","expected_resume":true,"deadline_seconds":seconds
                    }}})),
                    Some("model"),
                )
                .unwrap()
                .unwrap();
                let mut arrival = ledger.arrive(id, ContextTokens::estimated(100), None);
                arrival.arrived_at = t0 + Duration::from_secs(at);
                arrival.register(home).unwrap()
            };
            let first = enqueue(0, 10, Some("rank-0".into()));
            let program = first.handle().program().clone();
            let assert_wait = |deadline| {
                let state = ledger.state.lock();
                let decision = state.runtime.scheduled(&program);
                assert_eq!(decision.wait.since, Some(t0));
                assert_eq!(
                    decision.wait.force_at,
                    Some(t0 + Duration::from_secs(deadline))
                );
            };
            assert_wait(10);
            let second = enqueue(8, 60, None);
            assert_wait(10);
            drop(enqueue(9, 1, None));
            assert_wait(10);
            let lower = Instant::now() + Duration::from_secs(60);
            drop(first);
            {
                let state = ledger.state.lock();
                let decision = state.runtime.scheduled(&program);
                assert_eq!(decision.wait.since, Some(t0));
                let deadline = decision.wait.force_at.unwrap();
                assert!(deadline >= lower);
                assert!(deadline <= Instant::now() + Duration::from_secs(60));
            }
            drop(second);
            scheduler.complete(&owner, true, true, None, None);
        }
    }

    #[tokio::test]
    async fn fifo_empty_program_rejoins_behind_earlier_waiters() {
        for global_queue in [false, true] {
            let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
                max_active_programs_per_target: 1,
                resume_order: ProgramResumeOrder::Fcfs,
                global_queue,
                ..Default::default()
            });
            let previous = scheduler
                .acquire(identity("A"), 100, &[target()], None)
                .await
                .unwrap();
            scheduler.complete(&previous, true, false, Some(100), None);
            let owner = scheduler
                .acquire(identity("owner"), 100, &[target()], None)
                .await
                .unwrap();
            let ledger = scheduler.test_ledger();
            let start = Instant::now() - Duration::from_secs(3);
            let enqueue = |name: &str, at, home| {
                let mut arrival =
                    ledger.arrive(identity(name), ContextTokens::estimated(100), None);
                arrival.arrived_at = start + Duration::from_secs(at);
                arrival.register(home).unwrap()
            };
            drop(enqueue("A", 0, None));
            {
                let state = ledger.state.lock();
                let decision = state.runtime.scheduled(previous.program());
                assert_eq!(decision.wait.since, None);
                assert_eq!(decision.wait.force_at, None);
            }
            let earlier = enqueue("B", 1, Some("rank-0".into()));
            let rejoined = enqueue("A", 2, None);
            assert_eq!(previous.program(), rejoined.handle().program());
            scheduler.complete(&owner, true, true, None, None);
            let state = ledger.state.lock();
            assert_eq!(
                state.runtime.placement(earlier.handle().program()),
                Some("rank-0")
            );
            assert_eq!(state.runtime.placement(rejoined.handle().program()), None);
        }
    }

    #[tokio::test]
    async fn fifo_expired_head_cannot_claim_or_block_a_live_waiter() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            queue_timeout: Duration::from_secs(10),
            ..Default::default()
        });
        let owner = scheduler
            .acquire(identity("owner"), 100, &[target()], None)
            .await
            .unwrap();
        let ledger = scheduler.test_ledger();
        let mut arrival = ledger.arrive(
            identity_with_priority("expired", 10),
            ContextTokens::estimated(100),
            None,
        );
        arrival.arrived_at = Instant::now() - Duration::from_secs(11);
        let expired = arrival.register(Some("rank-0".into())).unwrap();
        let live = scheduler
            .register(identity("live"), ContextTokens::estimated(100), None)
            .unwrap();
        scheduler.complete(&owner, true, true, None, None);
        assert!(scheduler.claim_dispatch(expired.handle()).is_none());
        assert_eq!(
            ledger
                .state
                .lock()
                .runtime
                .placement(live.handle().program()),
            Some("rank-0")
        );
        assert!(matches!(
            scheduler.wait_dispatch(expired).await,
            Err(ScheduleError::QueueTimeout)
        ));
        let dispatch = scheduler.wait_dispatch(live).await.unwrap();
        scheduler.complete(&dispatch, true, true, None, None);
        assert_eq!(ledger.state.lock().runtime.retained_request_count(), 0);
    }

    #[tokio::test]
    async fn removed_home_after_migration_is_history_even_if_the_address_returns() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            global_queue: true,
            ..Default::default()
        });
        let first = scheduler
            .acquire(identity("p"), 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(100), None);
        let other = ProgramTarget {
            id: "rank-1".into(),
            base_url: "http://rank-1".into(),
            dp_rank: Some(1),
        };
        scheduler.sync_targets("model", &[target(), other.clone()]);
        let ledger = scheduler.test_ledger();
        // Seed the result of an allowed cross-rank resume, then lose the old home.
        ledger
            .state
            .lock()
            .runtime
            .decision_mut(first.program())
            .unwrap()
            .last_target = Some(other.id.clone());
        scheduler.sync_targets("model", std::slice::from_ref(&other));
        scheduler.sync_targets("model", &[target(), other]);
        let state = ledger.state.lock();
        let decision = state.runtime.scheduled(first.program());
        assert_eq!(decision.home.live(), None);
        assert_eq!(decision.home.recorded(), Some("rank-0"));
        assert_eq!(decision.last_target.as_deref(), Some("rank-1"));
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
            .register(identity("next"), ContextTokens::estimated(100), None)
            .unwrap();
        {
            let state = scheduler.test_ledger().state.lock();
            assert_eq!(
                state
                    .runtime
                    .scheduled(waiting.handle().program())
                    .home
                    .live(),
                Some("rank-0")
            );
            assert!(state
                .runtime
                .placement(waiting.guard.handle().program())
                .is_none());
            assert_eq!(state.runtime.retained_request_count(), 1);
        }
        assert!(scheduler
            .test_ledger()
            .settle(&first, true, true, Default::default(), None, None));
        let next = scheduler.wait_dispatch(waiting).await.unwrap();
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
    async fn retained_tail_does_not_sample_the_same_idle_interval_twice() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let first = scheduler
            .acquire(identity("returning"), 100, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(100), Some(0.1));

        // Keep both requests registered, with neither dispatched yet.
        let register = || {
            scheduler
                .register(identity("returning"), 110.into(), None)
                .unwrap()
        };
        let head = register();
        let tail = register();
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(state.runtime.retained_request_count(), 2);
        assert_eq!(state.rank_factors["rank-0"].continuity_sample_count(), 1);
        drop(state);
        drop((head, tail));
    }

    #[tokio::test]
    async fn removing_one_pool_retires_its_charge_on_a_shared_rank_once() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets("other", &[target()]);
        let turn = scheduler
            .acquire(identity("departing"), 100, &[target()], None)
            .await
            .unwrap();
        let ledger = scheduler.test_ledger();
        let delta = || ledger.state.lock().observations["rank-0"].active_program_token_delta;
        assert_eq!(delta(), 200.0);
        scheduler.sync_targets("model", &[]);
        assert!(!scheduler.dispatch_is_current(&turn));
        assert!(ledger.state.lock().rank_factors.contains_key("rank-0"));
        assert_eq!(delta(), 0.0);
        scheduler.complete(&turn, true, true, Some(100), None);
        assert_eq!(
            delta(),
            0.0,
            "late completion must not release the charge twice"
        );
    }

    #[test]
    fn detach_uses_the_enqueued_group_even_after_the_target_is_cleared() {
        for global_queue in [false, true] {
            let ledger = Admission::new(ProgramSchedulerConfig {
                global_queue,
                ..Default::default()
            });
            let mut state = ledger.state.lock();
            let id = identity("waiting");
            let now = Instant::now();
            let waiting = state.runtime.retain_request(&id, 100, None, now);
            let program = waiting.program();
            ledger.ensure_decision_state(
                &mut state,
                &id,
                program.clone(),
                100,
                now,
                Some("rank-0".into()),
            );
            ledger.enqueue_bound(&mut state, program, "rank-0", now);
            assert_eq!(state.waiters.bound().next(), Some(program));
            state.runtime.decision_mut(program).unwrap().last_target = None;
            ledger.detach_waiter(&mut state, program);
            assert!(state.waiters.bound().next().is_none());
            assert_eq!(state.runtime.scheduled(program).wait.since, Some(now));
        }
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
        let decision = state.runtime.scheduled(dispatch.program());
        let prediction = decision
            .latest_output_prediction
            .as_ref()
            .and_then(|pending| pending.prediction.as_ref())
            .unwrap();
        assert_eq!(prediction.tokens, 256);
        assert!(prediction.mature);
        assert_eq!(decision.budget.output_token_reservation, None);
        assert_eq!(
            decision.budget.private_tokens(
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
    async fn regular_overlap_charges_the_head_then_the_largest_live_output() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            ..Default::default()
        });
        let owner = scheduler
            .acquire(identity("owner"), 100, &[target()], None)
            .await
            .unwrap();
        let first = scheduler
            .register(
                identity_with_expected_output("overlap", 900),
                ContextTokens::estimated(100),
                None,
            )
            .unwrap();
        let program = first.handle().program().clone();
        let second = scheduler
            .register(
                identity_with_expected_output("overlap", 10),
                ContextTokens::estimated(2000),
                None,
            )
            .unwrap();
        let budget = || {
            let state = scheduler.test_ledger().state.lock();
            let budget = &state.runtime.scheduled(&program).budget;
            (budget.context.tokens(), budget.output_token_reservation)
        };
        let delta = || {
            scheduler.test_ledger().state.lock().observations["rank-0"].active_program_token_delta
        };
        assert_eq!(budget(), (100, Some(900)), "a queued tail owns no seat");
        scheduler.complete(&owner, true, true, None, None);
        let first = scheduler.wait_dispatch(first).await.unwrap();
        assert_eq!(budget(), (100, Some(900)));
        assert_eq!(delta(), 2_900.0, "reserve the newly runnable successor");
        let second = scheduler.wait_dispatch(second).await.unwrap();
        assert_eq!(budget(), (2000, Some(900)));
        assert_eq!(
            delta(),
            2_900.0,
            "claim consumes the reservation exactly once"
        );
        scheduler.complete(&second, true, false, Some(2000), None);
        assert_eq!(
            budget(),
            (2000, Some(900)),
            "the earlier attempt still owns its output"
        );
        scheduler.complete(&first, true, true, Some(100), None);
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                Some("rank-0".into()),
            );
            scheduler
                .test_ledger()
                .enqueue_bound(&mut state, &reference, "rank-0", now);
            refs.push(reference);
        }
        state
            .runtime
            .decision_mut(&refs[0])
            .unwrap()
            .last_request_finished_at = Some(now - Duration::from_secs(10));
        state
            .runtime
            .decision_mut(&refs[0])
            .unwrap()
            .last_pause_reason = Some(ProgramPauseReason::MaxSegmentYield);
        state
            .runtime
            .decision_mut(&refs[1])
            .unwrap()
            .last_request_finished_at = Some(now - Duration::from_secs(1));
        state.runtime.decision_mut(&refs[2]).unwrap().wait.force_at = Some(now);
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                Some("rank-0".into()),
            );
            let decision = state.runtime.decision_mut(&reference).unwrap();
            decision.wait.since = Some(now + Duration::from_secs(index as u64));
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &identity,
                reference.clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                Some("rank-0".into()),
            );
            let decision = state.runtime.decision_mut(&reference).unwrap();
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            Some("rank-0".into()),
        );
        state
            .runtime
            .decision_mut(handle.program())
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
        assert_eq!(
            state.runtime.scheduled(handle.program()).last_pause_reason,
            None
        );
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            Some("rank-0".into()),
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            Some("rank-0".into()),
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            100,
            now,
            Some("rank-0".into()),
        );
        assert_eq!(
            state
                .runtime
                .scheduled(first_handle.program())
                .budget
                .output_token_reservation,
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            Some("rank-0".into()),
        );
        let second = identity_with_expected_output("ordered", 500);
        let second_handle = state.runtime.retain_request(&second, 100, None, now);
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            100,
            now,
            Some("rank-0".into()),
        );
        assert_eq!(
            state
                .runtime
                .scheduled(first_handle.program())
                .budget
                .output_token_reservation,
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
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .scheduled(second_handle.program())
                .budget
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &first,
            first_handle.program().clone(),
            100,
            now,
            Some("rank-0".into()),
        );
        // A tail with a much larger prompt arrives while the front is queued.
        let second = identity_with_expected_output("ctx-scope", 10);
        let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &second,
            second_handle.program().clone(),
            1_000,
            now,
            Some("rank-0".into()),
        );
        assert_eq!(
            state
                .runtime
                .scheduled(first_handle.program())
                .budget
                .context
                .tokens(),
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
            state
                .runtime
                .scheduled(first_handle.program())
                .budget
                .context
                .tokens(),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
            );
            let second_handle = state.runtime.retain_request(&second, 1_000, None, now);
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                Some("rank-0".into()),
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
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .scheduled(second_handle.program())
                .budget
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                Some("rank-0".into()),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                handle.program().clone(),
                800,
                now,
                Some("rank-0".into()),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
            );
            // Exercise the commit boundary with a stale previous-turn estimate:
            // admission must still commit the front request's checked scope.
            state
                .runtime
                .decision_mut(handle.program())
                .unwrap()
                .budget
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
            assert_eq!(
                state
                    .runtime
                    .scheduled(handle.program())
                    .budget
                    .context
                    .tokens(),
                100
            );
            assert_eq!(
                state
                    .runtime
                    .scheduled(handle.program())
                    .budget
                    .private_tokens(10),
                300.0
            );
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                800,
                now,
                Some("rank-0".into()),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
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
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .scheduled(second_handle.program())
                .budget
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
            );
            let second_handle = state.runtime.retain_request(&second, 100, None, now);
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
            );
            (first_handle, second_handle)
        };
        scheduler
            .test_ledger()
            .cancel_retained_request(&first_handle);
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(
            state
                .runtime
                .scheduled(second_handle.program())
                .budget
                .output_token_reservation,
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &first,
                first_handle.program().clone(),
                100,
                now,
                Some("rank-0".into()),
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &second,
                second_handle.program().clone(),
                1_000,
                now,
                Some("rank-0".into()),
            );
            (first_handle, second_handle)
        };

        scheduler
            .test_ledger()
            .cancel_retained_request(&first_handle);
        assert_eq!(
            scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .scheduled(second_handle.program())
                .budget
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
            scheduler.test_ledger().ensure_decision_state(
                &mut state,
                &identity,
                handle.program().clone(),
                crate::program_core::ContextTokens::estimated(100),
                now,
                Some("rank-0".into()),
            );
            scheduler
                .test_ledger()
                .enqueue_bound(&mut state, handle.program(), "rank-0", now);
            handle
        };
        scheduler.test_ledger().cancel_retained_request(&handle);
        let state = scheduler.test_ledger().state.lock();
        assert!(state.runtime.view(handle.program()).is_none());
        assert!(state.runtime.decision(handle.program()).is_none());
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
        scheduler.test_ledger().ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            crate::program_core::ContextTokens::estimated(100),
            now,
            Some("rank-0".into()),
        );
        state
            .runtime
            .decision_mut(handle.program())
            .unwrap()
            .wait
            .force_at = Some(now);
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
        let first = scheduler
            .acquire(identity("marked"), 100, &[target()], None)
            .await
            .unwrap();
        let ledger = scheduler.test_ledger();
        ledger
            .state
            .lock()
            .runtime
            .decision_mut(first.program())
            .unwrap()
            .pause_when_idle = true;
        let delta = || ledger.state.lock().observations["rank-0"].active_program_token_delta;
        assert_eq!(delta(), 200.0);
        let second = scheduler
            .register(identity("marked"), 200.into(), None)
            .unwrap();
        assert_eq!(delta(), 300.0);
        let second = scheduler.wait_dispatch(second).await.unwrap();
        assert_eq!(delta(), 300.0);
        scheduler.complete(&first, true, false, Some(100), Some(0.1));
        scheduler.complete(&second, true, true, Some(200), Some(0.1));
        assert_eq!(delta(), 0.0);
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
        let decision = state.runtime.scheduled(dispatch.program());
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
        assert_eq!(
            state
                .runtime
                .scheduled(dispatch.program())
                .budget
                .shared_prefix_tokens,
            0
        );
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
            let decision = state.runtime.scheduled(dispatch.program());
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
