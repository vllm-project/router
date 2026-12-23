//! Request completion, acting TTL, lifecycle release, and capacity repair.
//!
//! Completion is the only path that records request-derived rolling factors.
//! Periodic ticks evaluate existing deadlines and never create request facts.

use super::return_time;
use super::scheduler::ProgramScheduler;
use super::scheduler_state::{ProgramPauseReason, ProgramSchedulerState};
use super::{
    CapacityRepairPolicy, ProgramDispatch, ProgramRef, ProgramState, ProgramStatus,
    ProgramUsageObservation, RequestSample,
};
use crate::config::types::PredictionMode;
use crate::metrics::RouterMetrics;
use std::cmp::Ordering;
use std::time::Instant;
use tracing::{debug, info};

const CACHE_CONTINUITY_HIT_RATIO: f64 = 0.9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompletionAction {
    Terminate,
    Pause(ProgramPauseReason),
    StartActingTtl,
}

struct CapacityVictim {
    reference: ProgramRef,
    status: ProgramStatus,
    score: f64,
    sort_private_tokens: f64,
    retention_value: Option<f64>,
    retention_ttl_seconds: f64,
    cache_miss_impact_seconds: f64,
}

impl CapacityVictim {
    fn legacy_cmp(left: &Self, right: &Self) -> Ordering {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| {
                right
                    .sort_private_tokens
                    .total_cmp(&left.sort_private_tokens)
            })
            .then_with(|| {
                left.reference
                    .program_id()
                    .cmp(right.reference.program_id())
            })
    }

    fn cmp_for_policy(left: &Self, right: &Self, policy: CapacityRepairPolicy) -> Ordering {
        match policy {
            CapacityRepairPolicy::Legacy => Self::legacy_cmp(left, right),
            CapacityRepairPolicy::RetentionValue => left
                .retention_value
                .is_none()
                .cmp(&right.retention_value.is_none())
                .then_with(|| match (left.retention_value, right.retention_value) {
                    (Some(left), Some(right)) => left.total_cmp(&right),
                    _ => Ordering::Equal,
                })
                .then_with(|| Self::legacy_cmp(left, right)),
        }
    }
}

impl ProgramScheduler {
    /// Run the historical request-arrival decision sequence before dispatch.
    pub(crate) fn run_request_arrival_decisions(
        &self,
        state: &mut ProgramSchedulerState,
        now: Instant,
    ) {
        self.release_expired_paused(state, now);
        self.expire_acting_ttls(state, now);
        self.repair_capacity(state, now);
        self.schedule_waiting(state, now);
    }

    /// Record one backend completion and run the same follow-up decisions as a tick.
    pub fn complete(
        &self,
        dispatch: &ProgramDispatch,
        success: bool,
        terminate: bool,
        usage: impl Into<ProgramUsageObservation>,
        decode_seconds: Option<f64>,
    ) {
        self.complete_with_pd_ttl(
            dispatch,
            success,
            terminate,
            usage.into(),
            decode_seconds,
            None,
        );
    }

    /// A trusted PD adapter supplies its independently calibrated keep/drop TTL.
    /// Capacity repair and the existing generation/placement/deadline transaction remain authoritative.
    pub fn complete_with_pd_ttl(
        &self,
        dispatch: &ProgramDispatch,
        success: bool,
        terminate: bool,
        usage: ProgramUsageObservation,
        decode_seconds: Option<f64>,
        pd_ttl: Option<std::time::Duration>,
    ) {
        let now = Instant::now();
        let mut state = self.state.lock();
        // Reject duplicate/stale callbacks before any verification or ledger
        // side effects, including when another attempt is still in flight.
        if !state.runtime.is_live_attempt(dispatch) {
            return;
        }
        let Some(runtime_before) = state.runtime.view(dispatch.program()) else {
            return;
        };
        if runtime_before.placement.as_deref() != Some(dispatch.target_id.as_str()) {
            return;
        }
        // Zero prompt usage is missing evidence, as in fingerprint verification.
        // Normalize it before runtime, capacity and TTL accounting so it cannot
        // erase a retained context reservation or become a zero-size sample.
        let usage = ProgramUsageObservation {
            prompt_tokens: usage.prompt_tokens.filter(|tokens| *tokens > 0),
            ..usage
        };
        let target_id = dispatch.target_id.clone();
        let observed_prompt_tokens = usage.prompt_tokens.unwrap_or(dispatch.context_tokens());
        // Reconcile the prepared fact the attempt carried. In shadow mode the
        // applied decision used the estimate, so the prepared count lives in the
        // counterfactual; reconciling it there is what lets a shadow rollout
        // detect tokenizer/template drift before enabling exact mode.
        let (reconcile_source, reconcile_fingerprint, reconcile_prepared_tokens) =
            if dispatch.context_token_source().is_prepared() {
                (
                    dispatch.context_token_source(),
                    dispatch.context_token_fingerprint(),
                    Some(dispatch.context_tokens()),
                )
            } else if let Some(shadow) = dispatch.shadow_context_facts() {
                (shadow.source(), shadow.fingerprint(), Some(shadow.tokens()))
            } else {
                (
                    dispatch.context_token_source(),
                    dispatch.context_token_fingerprint(),
                    None,
                )
            };
        // A failed/cancelled request without usage is not evidence that the
        // backend lacks usage support.
        if success || usage.prompt_tokens.is_some_and(|tokens| tokens > 0) {
            self.reconcile_observed_prompt_tokens(
                &mut state,
                dispatch.program().model_pool(),
                reconcile_source,
                reconcile_fingerprint,
                reconcile_prepared_tokens,
                usage.prompt_tokens,
            );
        }
        let fallback_cached_tokens = state
            .rank_factors
            .get(&target_id)
            .map(|factors| factors.average_cached_prompt_tokens().round() as usize)
            .unwrap_or(0);
        let cached_prompt_tokens = usage
            .cached_prompt_tokens
            .unwrap_or(fallback_cached_tokens)
            .min(observed_prompt_tokens);
        let explicitly_observed_cache_tokens = usage
            .cached_prompt_tokens
            .unwrap_or(0)
            .min(observed_prompt_tokens);
        let Some(decision_before) = state.decisions.get(dispatch.program()) else {
            return;
        };
        let accounted_tokens_before =
            decision_before.private_tokens(self.config.progress_ttl.decode_buffer_tokens);
        let shared_prefix_for_cost = decision_before
            .shared_prefix_tokens
            .min(observed_prompt_tokens);
        let cache_miss_impact_seconds = self.policy.cache_miss_impact_seconds(
            observed_prompt_tokens.saturating_sub(shared_prefix_for_cost),
        );
        let policy_acting_ttl = state
            .rank_factors
            .get(&target_id)
            .map(|factors| {
                self.policy
                    .fitted_acting_ttl(factors, cache_miss_impact_seconds)
            })
            .unwrap_or_default();
        let mut acting_ttl = dispatch
            .request_hints()
            .kv_retention_ttl
            .unwrap_or(policy_acting_ttl);
        if self.config.pd_mode {
            acting_ttl = if self.config.pd_explicit_ttl {
                pd_ttl
                    .or(dispatch.request_hints().kv_retention_ttl)
                    .unwrap_or_default()
                    .min(self.config.progress_ttl.max_acting_ttl)
            } else {
                pd_ttl
                    .unwrap_or_default()
                    .min(self.config.progress_ttl.max_acting_ttl)
            };
        }
        let ttl_window_samples = state
            .rank_factors
            .get(&target_id)
            .map_or(0, |factors| factors.continuity_sample_count());
        let ttl_window_complete = state.rank_factors.get(&target_id).is_some_and(|factors| {
            factors.continuity_window_complete(self.config.progress_ttl.stats_window_size)
        });
        let uncached_prompt_tokens = observed_prompt_tokens.saturating_sub(cached_prompt_tokens);
        let estimated_cache_miss_tokens =
            observed_prompt_tokens.saturating_sub(shared_prefix_for_cost);
        let freshness = self.shared_prefix_freshness(&state, &target_id);
        if !state.runtime.complete_request(dispatch, usage) {
            return;
        }
        let runtime_after = state.runtime.view(dispatch.program());
        let next_output_reservation = state
            .runtime
            .front_request_hints(dispatch.program())
            .and_then(|h| h.expected_output_tokens);

        // A retained successor continues the same reasoning placement. Match
        // the historical Router behavior by cancelling a deferred capacity
        // pause; capacity repair can select the Program again after the
        // successor completes if pressure still exists.
        if runtime_after
            .as_ref()
            .is_some_and(|runtime| runtime.in_flight_requests == 0 && runtime.waiting_requests > 0)
        {
            if let Some(decision) = state.decisions.get_mut(dispatch.program()) {
                decision.pause_when_idle = false;
            }
        }

        let completion_action = state
            .decisions
            .get_mut(dispatch.program())
            .and_then(|decision| {
                decision.terminate_when_idle |= terminate;
                runtime_after
                    .as_ref()
                    .filter(|runtime| {
                        runtime.in_flight_requests == 0 && runtime.waiting_requests == 0
                    })
                    .map(|_| {
                        if decision.terminate_when_idle {
                            CompletionAction::Terminate
                        } else if decision.pause_when_idle || !success {
                            CompletionAction::Pause(if decision.pause_when_idle {
                                ProgramPauseReason::CapacityRepair
                            } else {
                                ProgramPauseReason::RequestFailed
                            })
                        } else {
                            CompletionAction::StartActingTtl
                        }
                    })
            });
        let pending_return_prediction = if self.config.prediction_profile.mode
            != PredictionMode::Off
            && success
            && matches!(
                completion_action,
                Some(CompletionAction::StartActingTtl)
                    | Some(CompletionAction::Pause(ProgramPauseReason::CapacityRepair))
            ) {
            let keys = dispatch.return_time_keys().to_vec();
            let prediction = state.prediction_profiles.predict_return(
                &keys,
                0.0,
                self.config.prediction_profile.return_time_horizon_seconds,
                self.config.prediction_profile.return_time_min_support,
                self.config.prediction_profile.prior_weight,
                cache_miss_impact_seconds,
                self.config.progress_ttl.max_acting_ttl.as_secs_f64(),
            );
            Some(return_time::PendingReturnPrediction { keys, prediction })
        } else {
            None
        };
        let mut prediction_ttl_applied = false;
        if self
            .config
            .prediction_profile
            .mode
            .applies_acting_ttl(self.config.pd_mode)
            && completion_action == Some(CompletionAction::StartActingTtl)
            && dispatch.request_hints().kv_retention_ttl.is_none()
        {
            if let Some(prediction) = pending_return_prediction
                .as_ref()
                .and_then(|pending| pending.prediction.as_ref())
            {
                acting_ttl = std::time::Duration::from_secs_f64(prediction.suggested_ttl_seconds);
                prediction_ttl_applied = true;
            }
        }
        if let Some(CompletionAction::Pause(reason)) = completion_action {
            self.pause_idle(&mut state, dispatch.program(), reason, now);
        }

        let mut request_sample = None;
        let actual_output_tokens = if success {
            usage.completion_tokens
        } else {
            None
        };
        let output_observation = dispatch
            .pending_output_prediction()
            .cloned()
            .zip(actual_output_tokens);
        if let Some(decision) = state.decisions.get_mut(dispatch.program()) {
            let previous_context = decision.last_context_tokens;
            let context_growth_tokens = previous_context.and_then(|previous| {
                let growth = observed_prompt_tokens.saturating_sub(previous);
                (previous > 0 && growth > 0 && growth < previous).then_some(growth)
            });
            let cache_continuous = previous_context.is_none_or(|previous| {
                cached_prompt_tokens as f64 >= CACHE_CONTINUITY_HIT_RATIO * previous as f64
            });
            let starts_new_segment = dispatch.placement_start_request()
                && (previous_context.is_none() || !cache_continuous);
            let freshness_due = starts_new_segment
                && (!decision.shared_prefix_observed
                    || decision
                        .shared_prefix_fresh_until
                        .is_none_or(|deadline| now >= deadline));
            let context_is_quiescent = runtime_after.as_ref().is_some_and(|runtime| {
                runtime.in_flight_requests == 0 && runtime.waiting_requests == 0
            });
            let trusted_prepared = dispatch.context_token_source().is_prepared();
            if usage.prompt_tokens.is_some() {
                decision.observe_completed_context(
                    observed_prompt_tokens,
                    trusted_prepared,
                    context_is_quiescent,
                );
            } else if observed_prompt_tokens >= decision.context.tokens() {
                decision.set_context_tokens(observed_prompt_tokens);
            }
            if success {
                RouterMetrics::record_agent_aware_cache_miss_impact(
                    &target_id,
                    cache_miss_impact_seconds,
                );
                if starts_new_segment {
                    decision.segment_served_rounds = 0;
                    decision.ttl_pause_sampled_segment_rounds = 0;
                    decision.segment_started_at = Some(dispatch.dispatched_at());
                    if freshness_due {
                        decision.shared_prefix_tokens = if self.config.pd_mode {
                            0
                        } else {
                            explicitly_observed_cache_tokens
                        };
                        decision.shared_prefix_observed = true;
                        decision.shared_prefix_fresh_until =
                            Some(decision.shared_prefix_freshness_anchor_at + freshness);
                        if usage.cached_prompt_tokens.is_some() {
                            RouterMetrics::record_agent_aware_shared_prefix_observation(
                                &target_id,
                                explicitly_observed_cache_tokens,
                            );
                        }
                    }
                }
                let completion_tokens = usage.completion_tokens.unwrap_or(0);
                if let Some(actual_tokens) = usage
                    .completion_tokens
                    .filter(|_| dispatch.pending_output_prediction().is_some())
                {
                    decision.last_output_actual_tokens = Some(actual_tokens);
                }
                decision.completed_requests = decision.completed_requests.saturating_add(1);
                decision.segment_served_rounds = decision.segment_served_rounds.saturating_add(1);
                decision.rounds_since_activation = decision
                    .rounds_since_activation
                    .saturating_add(usize::from(cache_continuous));
                decision.rounds_since_ttl_pause = decision
                    .rounds_since_ttl_pause
                    .saturating_add(usize::from(cache_continuous));
                decision.last_context_tokens = Some(observed_prompt_tokens);
                decision.last_completion_tokens = completion_tokens;
                decision.lifetime_generated_tokens = decision
                    .lifetime_generated_tokens
                    .saturating_add(completion_tokens);
                decision.last_request_finished_at = Some(now);
                decision.last_cache_miss_impact_seconds = cache_miss_impact_seconds;
                if usage.cached_prompt_tokens.is_some()
                    && previous_context.is_some()
                    && !dispatch.placement_start_request()
                    && !cache_continuous
                {
                    let previous_context_tokens = previous_context.unwrap_or_default();
                    info!(
                        event = "unexpected_cache_discontinuity",
                        program = %dispatch.redacted_program_id(),
                        target = %target_id,
                        prompt_tokens = observed_prompt_tokens,
                        cached_prompt_tokens,
                        previous_context_tokens,
                        cache_hit_vs_previous_context = cached_prompt_tokens as f64
                            / previous_context_tokens as f64,
                        uncached_prompt_tokens,
                        estimated_cache_miss_tokens,
                        cache_miss_impact_seconds,
                        segment_served_rounds = decision.segment_served_rounds,
                        placement_start_request = false,
                        "Unexpected cache discontinuity within a Program placement"
                    );
                }
                debug!(
                    event = "cache_observation",
                    program = %dispatch.redacted_program_id(),
                    target = %target_id,
                    prompt_tokens = observed_prompt_tokens,
                    cached_prompt_tokens,
                    previous_context_tokens = previous_context.unwrap_or(0),
                    uncached_prompt_tokens,
                    shared_prefix_tokens_for_cost = shared_prefix_for_cost,
                    estimated_cache_miss_tokens,
                    cache_miss_impact_seconds,
                    cache_continuous,
                    placement_start_request = dispatch.placement_start_request(),
                    starts_new_segment,
                    segment_served_rounds = decision.segment_served_rounds,
                    shared_prefix_observation_due = freshness_due,
                    shared_prefix_tokens_after = decision.shared_prefix_tokens,
                    "Program scheduling diagnostic"
                );
                request_sample = Some(RequestSample {
                    prompt_tokens: observed_prompt_tokens,
                    completion_tokens,
                    cached_prompt_tokens,
                    context_growth_tokens,
                    e2e_seconds: now
                        .saturating_duration_since(dispatch.request_arrived_at())
                        .as_secs_f64(),
                    decode_seconds,
                    queue_seconds: dispatch
                        .dispatched_at()
                        .saturating_duration_since(dispatch.request_arrived_at())
                        .as_secs_f64(),
                    rounds_since_ttl_pause: decision.rounds_since_ttl_pause,
                    finished_at: now,
                });
            }
            if completion_action == Some(CompletionAction::StartActingTtl) {
                // Queueing and execution have advanced the clock since parsing.
                // Expire an unrepresentable hint like a zero TTL, releasing the
                // seat in this settlement and recording the effective duration.
                let deadline = now.checked_add(acting_ttl).unwrap_or(now);
                acting_ttl = deadline.duration_since(now);
                decision.last_applied_acting_ttl = acting_ttl;
                decision.acting_since = Some(now);
                decision.ttl_deadline = Some(deadline);
                RouterMetrics::record_agent_aware_armed_ttl(
                    &target_id,
                    if dispatch.request_hints().kv_retention_ttl.is_some() {
                        "request_hint"
                    } else if prediction_ttl_applied {
                        "return_prediction"
                    } else {
                        "fitted"
                    },
                    acting_ttl,
                );
                debug!(
                    event = "ttl_armed",
                    program = %dispatch.redacted_program_id(),
                    target = %target_id,
                    prompt_tokens = observed_prompt_tokens,
                    cached_prompt_tokens,
                    uncached_prompt_tokens,
                    shared_prefix_tokens_for_cost = shared_prefix_for_cost,
                    estimated_cache_miss_tokens,
                    request_cache_miss_impact_seconds = cache_miss_impact_seconds,
                    request_ttl_seconds = acting_ttl.as_secs_f64(),
                    ttl_window_samples,
                    ttl_window_complete,
                    "Program scheduling diagnostic"
                );
            }
            decision.output_token_reservation = if self.config.pd_mode {
                next_output_reservation
            } else {
                None
            };
        }
        // The retained successor is now the front turn. In PD mode its
        // request-scoped context may be smaller than the completed turn's;
        // update it before reconciling the active reservation below.
        if let Some(context_tokens) = state.runtime.front_request_context(dispatch.program()) {
            if let Some(decision) = state.decisions.get_mut(dispatch.program()) {
                if self.config.pd_mode || context_tokens > decision.context.tokens() {
                    decision.set_context_tokens(context_tokens);
                }
            }
        }
        if self.config.prediction_profile.mode != PredictionMode::Off {
            if let Some((pending, actual_tokens)) = output_observation {
                RouterMetrics::record_workflow_output_observation(
                    &target_id,
                    actual_tokens,
                    pending.prediction.as_ref().map(|prediction| prediction.p95),
                    pending.prediction.as_ref().map(|prediction| prediction.p99),
                );
                state
                    .prediction_profiles
                    .observe_output(&pending.keys, actual_tokens);
                debug!(
                    event = "output_length_observed",
                    program = %dispatch.redacted_program_id(),
                    actual_tokens,
                    predicted_tokens = pending
                        .prediction
                        .as_ref()
                        .map(|prediction| prediction.tokens),
                    predicted_p95 = pending
                        .prediction
                        .as_ref()
                        .map(|prediction| prediction.p95),
                    predicted_p99 = pending
                        .prediction
                        .as_ref()
                        .map(|prediction| prediction.p99),
                    "Workflow prediction shadow observation"
                );
            }

            if completion_action == Some(CompletionAction::Terminate) {
                state
                    .prediction_profiles
                    .observe_no_return(dispatch.return_time_keys());
            } else if let Some(pending) = pending_return_prediction {
                let prediction = pending.prediction.as_ref();
                debug!(
                    event = "return_time_prediction",
                    program = %dispatch.redacted_program_id(),
                    return_probability = prediction.map(|value| value.probability),
                    predicted_ttl_seconds = prediction
                        .map(|value| value.suggested_ttl_seconds),
                    support = prediction.map(|value| value.support),
                    backoff_level = prediction.map(|value| value.backoff_level),
                    source = prediction
                        .map(|value| value.source.as_str())
                        .unwrap_or("none"),
                    effective_ttl_cap_seconds = prediction
                        .and_then(|value| value.utility)
                        .map(|value| value.effective_ttl_cap_seconds),
                    modeled_return_probability_within_ttl = prediction
                        .and_then(|value| value.utility)
                        .map(|value| value.return_probability_within_ttl),
                    modeled_expected_retention_seconds = prediction
                        .and_then(|value| value.utility)
                        .map(|value| value.expected_retention_seconds),
                    modeled_cache_benefit_seconds = prediction
                        .and_then(|value| value.utility)
                        .map(|value| value.modeled_cache_benefit_seconds),
                    modeled_utility_seconds = prediction
                        .and_then(|value| value.utility)
                        .map(|value| value.modeled_utility_seconds),
                    ttl_armed = completion_action == Some(CompletionAction::StartActingTtl),
                    baseline_ttl_seconds = policy_acting_ttl.as_secs_f64(),
                    applied_ttl_seconds = acting_ttl.as_secs_f64(),
                    prediction_ttl_applied,
                    "Workflow return-time prediction result"
                );
                if let Some(prediction) = prediction {
                    RouterMetrics::record_workflow_return_prediction(
                        &target_id,
                        prediction.source.as_str(),
                        prediction.probability,
                        prediction.suggested_ttl_seconds,
                        prediction.support,
                        prediction.backoff_level,
                    );
                }
                if let Some(decision) = state.decisions.get_mut(dispatch.program()) {
                    decision.pending_return_prediction = Some(pending);
                }
            }
        }
        if state
            .runtime
            .view(dispatch.program())
            .is_some_and(|runtime| runtime.state == ProgramState::Active)
        {
            let accounted_tokens_after = state.decisions[dispatch.program()]
                .private_tokens(self.config.progress_ttl.decode_buffer_tokens);
            Self::adjust_usage(
                &mut state,
                &target_id,
                accounted_tokens_after - accounted_tokens_before,
            );
        }
        if let Some(sample) = request_sample {
            state
                .rank_factors
                .entry(target_id.clone())
                .or_default()
                .push_request(sample, self.config.progress_ttl.stats_window_size);
        }
        if completion_action == Some(CompletionAction::Terminate) {
            self.release_program(&mut state, dispatch.program(), now);
        }
        if !self.config.binding_only {
            self.yield_completed_segment(&mut state, dispatch.program(), now);
        }
        if self.config.pd_mode {
            state.runtime.notify_front(dispatch.program());
        }
        self.run_periodic_decisions(&mut state, now);
    }

    /// Evaluate deadlines, repair capacity, and admit rank-local waiters.
    pub fn tick(&self) {
        let now = Instant::now();
        let mut state = self.state.lock();
        self.run_periodic_decisions(&mut state, now);
        self.report_capacity_accounting_transitions(&mut state, now);
        self.publish_metrics(&state);
    }

    pub(crate) fn run_periodic_decisions(&self, state: &mut ProgramSchedulerState, now: Instant) {
        state.runtime.prune_released_generations(
            now,
            self.config
                .paused_retention_ttl
                .max(std::time::Duration::from_secs(60)),
        );
        self.expire_acting_ttls(state, now);
        self.release_expired_paused(state, now);
        if !self.config.binding_only {
            self.repair_capacity(state, now);
            self.schedule_waiting(state, now);
        }
    }

    fn expire_acting_ttls(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        let expired = state
            .runtime
            .iter_views()
            .filter(|runtime| {
                runtime.state == ProgramState::Active
                    && runtime.status == ProgramStatus::Acting
                    && runtime.in_flight_requests == 0
                    && state
                        .decisions
                        .get(runtime.reference)
                        .and_then(|decision| decision.ttl_deadline)
                        .is_some_and(|deadline| deadline <= now)
            })
            .map(|runtime| runtime.reference.clone())
            .collect::<Vec<_>>();
        let mut changed = false;
        for program in expired {
            let (target, rounds, segment_rounds) = state
                .decisions
                .get(&program)
                .map(|decision| {
                    (
                        decision.last_target.clone(),
                        decision
                            .segment_served_rounds
                            .saturating_sub(decision.ttl_pause_sampled_segment_rounds),
                        decision.segment_served_rounds,
                    )
                })
                .unwrap_or_default();
            if self.pause_idle(state, &program, ProgramPauseReason::TtlExpired, now) {
                if let Some(decision) = state.decisions.get_mut(&program) {
                    decision.ttl_pause_sampled_segment_rounds = segment_rounds;
                    decision.rounds_since_ttl_pause = 0;
                }
                if let Some(target) = target {
                    state
                        .rank_factors
                        .entry(target)
                        .or_default()
                        .push_ttl_pause_rounds(rounds, self.config.progress_ttl.stats_window_size);
                }
                changed = true;
            }
        }
        changed
    }

    fn release_expired_paused(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        let expired = state
            .runtime
            .iter_views()
            .filter(|runtime| {
                runtime.state == ProgramState::Paused
                    && runtime.status == ProgramStatus::Acting
                    && runtime.in_flight_requests == 0
                    && runtime.waiting_requests == 0
                    && state
                        .decisions
                        .get(runtime.reference)
                        .is_some_and(|decision| {
                            decision.paused_at.is_some_and(|paused_at| {
                                now.saturating_duration_since(paused_at)
                                    >= self.config.paused_retention_ttl
                            })
                        })
            })
            .map(|runtime| runtime.reference.clone())
            .collect::<Vec<_>>();
        for program in &expired {
            if let Some(target_id) = state
                .decisions
                .get(program)
                .and_then(|decision| decision.last_target.as_deref())
            {
                RouterMetrics::record_agent_aware_transition(target_id, "paused_retention_release");
            }
            self.release_program(state, program, now);
        }
        !expired.is_empty()
    }

    pub(crate) fn release_program(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        now: Instant,
    ) {
        for queue in state.rank_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }
        for queue in state.global_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }
        let active_relief = state
            .runtime
            .view(program)
            .filter(|runtime| runtime.state == ProgramState::Active)
            .and_then(|runtime| runtime.placement)
            .and_then(|target_id| {
                state.decisions.get(program).map(|decision| {
                    (
                        target_id,
                        decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens),
                    )
                })
            });
        if state.runtime.release_idle(program, now) {
            if let Some((target_id, tokens)) = active_relief {
                Self::adjust_usage(state, &target_id, -tokens);
            }
            state.decisions.remove(program);
            state.bindings.release_program(program);
        }
    }

    fn shared_prefix_freshness(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
    ) -> std::time::Duration {
        let Some(factors) = state.rank_factors.get(target_id) else {
            return self.config.shared_prefix_freshness_warmup;
        };
        if !factors.request_window_complete(self.config.progress_ttl.stats_window_size) {
            return self.config.shared_prefix_freshness_warmup;
        }
        let Some(capacity) = self.config.progress_ttl.token_capacity else {
            return self.config.shared_prefix_freshness_warmup;
        };
        let active_reasoning = state
            .runtime
            .iter_views()
            .filter(|program| {
                program.state == ProgramState::Active
                    && program.status == ProgramStatus::Reasoning
                    && program.placement == Some(target_id)
            })
            .count();
        let average_uncached = factors.average_uncached_prompt_tokens();
        let average_latency = factors.average_e2e_seconds();
        if active_reasoning == 0 || average_uncached <= 0.0 || average_latency <= 0.0 {
            return self.config.shared_prefix_freshness_warmup;
        }
        let seconds =
            self.config.shared_prefix_freshness_kv_turnovers * capacity as f64 * average_latency
                / active_reasoning as f64
                / average_uncached;
        if seconds.is_finite() && seconds >= 0.0 {
            std::time::Duration::from_secs_f64(seconds)
        } else {
            self.config.shared_prefix_freshness_warmup
        }
    }

    fn repair_capacity(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        let Some(capacity) = self.config.progress_ttl.token_capacity else {
            return false;
        };
        let target_ids = state.targets.keys().cloned().collect::<Vec<_>>();
        let mut changed = false;
        for target_id in target_ids {
            let high = capacity as f64 * self.config.progress_ttl.high_watermark_ratio;
            let low = capacity as f64 * self.config.progress_ttl.low_watermark_ratio;
            let average_completion = state
                .rank_factors
                .get(&target_id)
                .map_or(0.0, |factors| factors.average_completion_tokens().ceil());
            let average_prompt = state
                .rank_factors
                .get(&target_id)
                .map_or(1.0, |factors| factors.average_prompt_tokens().max(1.0));
            let mut reasoning_count = 0;
            let mut marked_reasoning_count = 0;
            let mut future_private_relief = 0.0;
            let mut router_usage = 0.0;
            let mut victims = Vec::new();
            for program in state.runtime.iter_views() {
                if program.state != ProgramState::Active
                    || program.placement != Some(target_id.as_str())
                {
                    continue;
                }
                let decision = state.decisions.get(program.reference);
                if let Some(decision) = decision {
                    let private_tokens =
                        decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens);
                    router_usage += private_tokens;
                    if program.status == ProgramStatus::Reasoning && decision.pause_when_idle {
                        marked_reasoning_count += 1;
                        future_private_relief += private_tokens;
                    }
                    let is_victim = match program.status {
                        ProgramStatus::Acting => program.in_flight_requests == 0,
                        ProgramStatus::Reasoning => {
                            !decision.pause_when_idle && program.in_flight_requests > 0
                        }
                    };
                    if is_victim {
                        let elapsed = decision.segment_started_at.map_or(0.0, |started| {
                            now.saturating_duration_since(started).as_secs_f64()
                        });
                        let input = if program.status == ProgramStatus::Acting {
                            decision
                                .last_context_tokens
                                .unwrap_or(decision.context.tokens())
                        } else {
                            decision.context.tokens()
                        };
                        let score = elapsed
                            * (1.0 / (input as f64 / average_prompt).max(1e-6).sqrt()).max(0.5);
                        let retention = CapacityRepairPolicy::victim_value(
                            program.status,
                            decision.completed_requests,
                            decision
                                .ttl_deadline
                                .map(|deadline| deadline.saturating_duration_since(now))
                                .unwrap_or_default(),
                            decision.last_applied_acting_ttl,
                            decision.last_cache_miss_impact_seconds,
                        );
                        victims.push(CapacityVictim {
                            reference: program.reference.clone(),
                            status: program.status,
                            score,
                            sort_private_tokens: private_tokens,
                            retention_value: retention.value,
                            retention_ttl_seconds: retention.ttl_seconds,
                            cache_miss_impact_seconds: retention.cache_miss_impact_seconds,
                        });
                    }
                }
                if program.status == ProgramStatus::Reasoning {
                    reasoning_count += 1;
                }
            }
            // Admission and resume use current occupancy: a reasoning Program
            // marked to pause still owns its KV until the request finishes.
            // Capacity repair is different: it is selecting any *additional*
            // victims for the same future idle boundary, so relief already
            // committed by earlier repair decisions must be subtracted here.
            let future_completion_relief = average_completion * marked_reasoning_count as f64;
            let target_usage = self
                .observed_target_usage(state, &target_id, now)
                .unwrap_or(router_usage);
            let mut projected = (target_usage + average_completion * reasoning_count as f64
                - future_private_relief
                - future_completion_relief)
                .max(0.0);
            if projected <= high {
                continue;
            }
            let repair_policy = self.config.progress_ttl.capacity_repair_policy;
            victims
                .sort_by(|left, right| CapacityVictim::cmp_for_policy(left, right, repair_policy));
            for victim in victims {
                if projected <= low {
                    break;
                }
                // Preserve the original commit-time accounting point: an earlier
                // victim may have changed scheduler state since candidates were
                // ranked, so only the sort key is frozen by the runtime scan.
                let private_tokens = state.decisions[&victim.reference]
                    .private_tokens(self.config.progress_ttl.decode_buffer_tokens);
                let relief = private_tokens
                    + if victim.status == ProgramStatus::Reasoning {
                        average_completion
                    } else {
                        0.0
                    };
                info!(
                    event = "capacity_repair_victim",
                    program = %victim.reference.redacted_id(),
                    target = %target_id,
                    policy = repair_policy.as_str(),
                    status = ?victim.status,
                    retention_value = victim.retention_value.unwrap_or_default(),
                    retention_value_observed = victim.retention_value.is_some(),
                    retention_ttl_seconds = victim.retention_ttl_seconds,
                    cache_miss_impact_seconds = victim.cache_miss_impact_seconds,
                    legacy_score = victim.score,
                    private_tokens,
                    projected_tokens = projected,
                    repair_target_tokens = low,
                    "Program capacity repair victim"
                );
                let relieved = if victim.status == ProgramStatus::Acting {
                    self.pause_idle(
                        state,
                        &victim.reference,
                        ProgramPauseReason::CapacityRepair,
                        now,
                    )
                } else if let Some(decision) = state.decisions.get_mut(&victim.reference) {
                    decision.pause_when_idle = true;
                    RouterMetrics::record_agent_aware_transition(
                        &target_id,
                        "capacity_repair_mark",
                    );
                    true
                } else {
                    false
                };
                if relieved {
                    projected = (projected - relief).max(0.0);
                    changed = true;
                }
            }
        }
        changed
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_scheduling::{ProgramIdentity, ProgramSchedulerConfig, ProgramTarget};
    use serde_json::json;
    use std::time::Duration;

    fn identity(name: &str) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":name,"task_id":null,"expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    #[tokio::test]
    async fn completion_immediately_pauses_zero_ttl_before_window_is_complete() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(
                identity("p"),
                crate::program_scheduling::ContextTokens::estimated(100),
                &[target],
                None,
            )
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            },
            Some(0.1),
        );
        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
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
    async fn return_prediction_does_not_replace_baseline_ttl_in_shadow() {
        use crate::program_scheduling::prediction_profile::ReturnTimeKey;

        let mut config = ProgramSchedulerConfig::default();
        config.prediction_profile.return_time_min_support = 1;
        let scheduler = ProgramScheduler::new(config);
        {
            let mut state = scheduler.state.lock();
            let global = ReturnTimeKey {
                workflow_profile_id: None,
                profile_version: None,
                model_pool: None,
                agent_role: None,
                spawn_reason: None,
                blocks_parent: None,
                expected_resume: None,
                step_bucket: None,
            };
            state
                .prediction_profiles
                .observe_return(std::slice::from_ref(&global), 1.0);
        }
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(identity("shadow-return"), 50_000, &[target], None)
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(50_000),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            },
            Some(0.1),
        );
        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
        let prediction = decision
            .pending_return_prediction
            .as_ref()
            .and_then(|pending| pending.prediction.as_ref())
            .unwrap();
        assert_eq!(prediction.suggested_ttl_seconds, 1.0);
        assert_eq!(decision.ttl_deadline, None);
        assert_eq!(
            decision.last_pause_reason,
            Some(ProgramPauseReason::TtlExpired)
        );
    }

    #[tokio::test]
    async fn mature_return_prediction_replaces_baseline_ttl_in_active_mode() {
        use crate::program_scheduling::prediction_profile::ReturnTimeKey;

        let mut config = ProgramSchedulerConfig::default();
        config.prediction_profile.mode = PredictionMode::Active;
        config.prediction_profile.return_time_min_support = 1;
        let scheduler = ProgramScheduler::new(config);
        {
            let mut state = scheduler.state.lock();
            let global = ReturnTimeKey {
                workflow_profile_id: None,
                profile_version: None,
                model_pool: None,
                agent_role: None,
                spawn_reason: None,
                blocks_parent: None,
                expected_resume: None,
                step_bucket: None,
            };
            state
                .prediction_profiles
                .observe_return(std::slice::from_ref(&global), 1.0);
        }
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(identity("active-return"), 50_000, &[target], None)
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(50_000),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            },
            Some(0.1),
        );

        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
        let prediction = decision
            .pending_return_prediction
            .as_ref()
            .and_then(|pending| pending.prediction.as_ref())
            .unwrap();
        assert_eq!(prediction.suggested_ttl_seconds, 1.0);
        assert_eq!(decision.last_applied_acting_ttl, Duration::from_secs(1));
        assert!(decision
            .ttl_deadline
            .is_some_and(|deadline| deadline > Instant::now()));
        assert_eq!(decision.last_pause_reason, None);
    }

    #[tokio::test]
    async fn active_mode_falls_back_to_fitted_ttl_without_a_mature_prediction() {
        use crate::program_scheduling::ContinuitySample;

        let mut config = ProgramSchedulerConfig::default();
        config.prediction_profile.mode = PredictionMode::Active;
        config.prediction_profile.return_time_min_support = 2;
        config.progress_ttl.stats_window_size = 1;
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(identity("active-return-fallback"), 50_000, &[target], None)
            .await
            .unwrap();
        scheduler
            .state
            .lock()
            .rank_factors
            .entry("rank-0".into())
            .or_default()
            .push_continuity(
                ContinuitySample {
                    interval_seconds: 1.0,
                    cache_miss_impact_seconds: 10.0,
                },
                1,
            );
        scheduler.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(50_000),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            },
            Some(0.1),
        );

        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
        assert!(decision
            .pending_return_prediction
            .as_ref()
            .is_some_and(|pending| pending.prediction.is_none()));
        assert!(decision
            .ttl_deadline
            .is_some_and(|deadline| deadline > Instant::now()));
    }

    #[tokio::test]
    async fn explicit_terminal_records_no_return_not_censoring() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(identity("terminal-profile"), 100, &[target], None)
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            true,
            ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            },
            Some(0.1),
        );
        let state = scheduler.state.lock();
        let (_, snapshot) = state.prediction_profiles.snapshot().unwrap();
        assert!(snapshot
            .return_time_profiles
            .iter()
            .any(|entry| entry.no_return_count >= 1.0));
    }

    #[tokio::test]
    async fn capacity_repair_pause_preserves_return_observation() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(
                identity("capacity-pause-return"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        scheduler
            .state
            .lock()
            .decisions
            .get_mut(dispatch.program())
            .unwrap()
            .pause_when_idle = true;

        scheduler.complete(&dispatch, true, false, None, None);
        {
            let state = scheduler.state.lock();
            let decision = &state.decisions[dispatch.program()];
            assert_eq!(
                decision.last_pause_reason,
                Some(ProgramPauseReason::CapacityRepair)
            );
            assert!(decision.pending_return_prediction.is_some());
        }

        scheduler
            .acquire(
                identity("capacity-pause-return"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let state = scheduler.state.lock();
        let (_, snapshot) = state.prediction_profiles.snapshot().unwrap();
        assert!(!snapshot.return_time_profiles.is_empty());
    }

    #[tokio::test]
    async fn request_retention_ttl_overrides_the_policy_ttl_once() {
        use crate::program_scheduling::prediction_profile::ReturnTimeKey;

        let mut config = ProgramSchedulerConfig::default();
        config.prediction_profile.mode = PredictionMode::Active;
        config.prediction_profile.return_time_min_support = 1;
        let scheduler = ProgramScheduler::new(config);
        {
            let mut state = scheduler.state.lock();
            state.prediction_profiles.observe_return(
                &[ReturnTimeKey {
                    workflow_profile_id: None,
                    profile_version: None,
                    model_pool: None,
                    agent_role: None,
                    spawn_reason: None,
                    blocks_parent: None,
                    expected_resume: None,
                    step_bucket: None,
                }],
                1.0,
            );
        }
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let request = json!({"vllm_xargs":{"agentic_context":{
            "program_id":"ttl-override",
            "task_id":null,
            "expected_resume":true,
            "kv_retention_ttl_seconds":7.0
        }}});
        let identity = ProgramIdentity::from_request(None, Some(&request), Some("model"))
            .unwrap()
            .unwrap();
        let dispatch = scheduler
            .acquire(
                identity,
                crate::program_scheduling::ContextTokens::estimated(100),
                &[target],
                None,
            )
            .await
            .unwrap();
        scheduler.complete(&dispatch, true, false, Some(100), Some(0.1));
        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
        let deadline = decision.ttl_deadline.unwrap();
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(remaining > Duration::from_secs(6));
        assert!(remaining < Duration::from_secs(8));
        assert_eq!(decision.last_applied_acting_ttl, Duration::from_secs(7));
    }

    #[tokio::test]
    async fn zero_prompt_usage_preserves_retained_context_and_capacity() {
        use crate::program_scheduling::{ArrivalTokenFacts, TokenFacts, TokenizerFingerprint};

        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            token_count_verification_settlements: 0,
            ..Default::default()
        });
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: None,
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"zero-usage", "expected_resume":true,
                "kv_retention_ttl_seconds":7.0
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let context = scheduler.resolve_arrival_tokens(
            "model",
            ArrivalTokenFacts::new(
                2000,
                Some(TokenFacts::prepared_token_ids(
                    1000,
                    TokenizerFingerprint::from_parts(&["zero-usage"]),
                )),
            ),
        );
        let dispatch = scheduler
            .acquire(identity, context, &[target], None)
            .await
            .unwrap();
        assert!(dispatch.context_token_source().is_prepared());
        let reserved_before = scheduler.diagnostics().ranks[0].router_estimated_used_tokens;
        scheduler.complete(&dispatch, true, false, Some(0), Some(0.1));

        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks[0].programs[0].status, "acting");
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 1000);
        assert_eq!(
            snapshot.ranks[0].router_estimated_used_tokens,
            reserved_before
        );
        let state = scheduler.state.lock();
        let decision = &state.decisions[dispatch.program()];
        assert_eq!(decision.last_context_tokens, Some(1000));
        assert!(decision.last_cache_miss_impact_seconds > 0.0);
    }

    #[tokio::test]
    async fn capacity_repair_does_not_remark_committed_future_relief() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(400);
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let first = scheduler
            .acquire(
                identity("first"),
                crate::program_scheduling::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let second = scheduler
            .acquire(
                identity("second"),
                crate::program_scheduling::ContextTokens::estimated(100),
                &[target],
                None,
            )
            .await
            .unwrap();
        let now = Instant::now();
        {
            let mut state = scheduler.state.lock();
            state
                .decisions
                .get_mut(first.program())
                .unwrap()
                .pause_when_idle = true;
            state
                .decisions
                .get_mut(first.program())
                .unwrap()
                .set_context_tokens(140);
            state
                .decisions
                .get_mut(second.program())
                .unwrap()
                .set_context_tokens(140);
            assert!(!scheduler.repair_capacity(&mut state, now));
            assert!(state.decisions[first.program()].pause_when_idle);
            assert!(!state.decisions[second.program()].pause_when_idle);
        }
        scheduler.complete(&first, true, true, Some(140), Some(0.1));
        scheduler.complete(&second, true, true, Some(140), Some(0.1));
    }

    #[tokio::test]
    async fn capacity_repair_policy_preserves_legacy_and_can_prefer_low_retention_value() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let high_legacy_score = scheduler
            .acquire(
                identity("high-legacy-score"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let low_retention_value = scheduler
            .acquire(identity("low-retention-value"), 100, &[target], None)
            .await
            .unwrap();
        let make_victims = || {
            vec![
                CapacityVictim {
                    reference: high_legacy_score.program().clone(),
                    status: ProgramStatus::Acting,
                    score: 10.0,
                    sort_private_tokens: 100.0,
                    retention_value: Some(5.0),
                    retention_ttl_seconds: 5.0,
                    cache_miss_impact_seconds: 1.0,
                },
                CapacityVictim {
                    reference: low_retention_value.program().clone(),
                    status: ProgramStatus::Acting,
                    score: 1.0,
                    sort_private_tokens: 100.0,
                    retention_value: Some(0.0),
                    retention_ttl_seconds: 0.0,
                    cache_miss_impact_seconds: 1.0,
                },
            ]
        };

        let mut legacy = make_victims();
        legacy.sort_by(|left, right| {
            CapacityVictim::cmp_for_policy(left, right, CapacityRepairPolicy::Legacy)
        });
        assert_eq!(legacy[0].reference, *high_legacy_score.program());

        let mut retention_value = make_victims();
        retention_value.sort_by(|left, right| {
            CapacityVictim::cmp_for_policy(left, right, CapacityRepairPolicy::RetentionValue)
        });
        assert_eq!(retention_value[0].reference, *low_retention_value.program());
        for value in [Some(0.0), None] {
            let mut tied = make_victims();
            for victim in &mut tied {
                victim.retention_value = value;
            }
            tied.sort_by(|left, right| {
                CapacityVictim::cmp_for_policy(left, right, CapacityRepairPolicy::RetentionValue)
            });
            assert_eq!(tied[0].reference, *high_legacy_score.program());
        }
    }

    #[tokio::test]
    async fn retention_value_repair_releases_low_value_and_still_reaches_capacity_target() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(500);
        config.progress_ttl.capacity_repair_policy = CapacityRepairPolicy::RetentionValue;
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let identity_with_ttl = |program: &str| {
            ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context":{
                    "program_id":program,
                    "task_id":null,
                    "expected_resume":true,
                    "kv_retention_ttl_seconds":10.0
                }}})),
                Some("model"),
            )
            .unwrap()
            .unwrap()
        };
        let high_value = scheduler
            .acquire(
                identity_with_ttl("high-value"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let low_value = scheduler
            .acquire(identity_with_ttl("low-value"), 100, &[target], None)
            .await
            .unwrap();
        scheduler.complete(&high_value, true, false, Some(100), Some(0.1));
        scheduler.complete(&low_value, true, false, Some(100), Some(0.1));

        let now = Instant::now();
        let mut state = scheduler.state.lock();
        for dispatch in [&high_value, &low_value] {
            state
                .decisions
                .get_mut(dispatch.program())
                .unwrap()
                .set_context_tokens(300);
        }
        let high = state.decisions.get_mut(high_value.program()).unwrap();
        high.ttl_deadline = Some(now + Duration::from_secs(10));
        high.last_cache_miss_impact_seconds = 2.0;
        let low = state.decisions.get_mut(low_value.program()).unwrap();
        low.ttl_deadline = Some(now + Duration::from_secs(1));
        low.last_cache_miss_impact_seconds = 0.5;

        assert!(scheduler.repair_capacity(&mut state, now));
        assert_eq!(
            state.runtime.view(high_value.program()).unwrap().state,
            ProgramState::Active
        );
        assert_eq!(
            state.runtime.view(low_value.program()).unwrap().state,
            ProgramState::Paused
        );
        let remaining_usage = state.decisions[high_value.program()]
            .private_tokens(scheduler.config.progress_ttl.decode_buffer_tokens);
        assert!(remaining_usage <= 500.0);
    }

    #[tokio::test]
    async fn low_hit_without_a_placement_restart_keeps_the_cache_segment() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let first = scheduler
            .acquire(
                identity("segment"),
                crate::program_scheduling::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let second = scheduler
            .acquire(
                identity("segment"),
                crate::program_scheduling::ContextTokens::estimated(130),
                &[target],
                None,
            )
            .await
            .unwrap();
        assert!(first.placement_start_request());
        assert!(!second.placement_start_request());
        scheduler.complete(
            &first,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(20),
            },
            Some(0.1),
        );
        scheduler.complete(
            &second,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(130),
                completion_tokens: Some(5),
                cached_prompt_tokens: Some(30),
            },
            Some(0.1),
        );
        let state = scheduler.state.lock();
        let decision = &state.decisions[second.program()];
        assert_eq!(decision.segment_served_rounds, 2);
        assert_eq!(decision.shared_prefix_tokens, 20);
    }

    #[tokio::test]
    async fn missing_cache_usage_never_becomes_shared_prefix_evidence() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(
                identity("missing-cache"),
                crate::program_scheduling::ContextTokens::estimated(100),
                &[target],
                None,
            )
            .await
            .unwrap();
        scheduler.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(5),
                cached_prompt_tokens: None,
            },
            Some(0.1),
        );
        let state = scheduler.state.lock();
        assert_eq!(state.decisions[dispatch.program()].shared_prefix_tokens, 0);
    }

    #[tokio::test]
    async fn terminal_completion_releases_active_epoch_occupancy() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let dispatch = scheduler
            .acquire(
                identity("terminal"),
                crate::program_scheduling::ContextTokens::estimated(100),
                &[target],
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            scheduler.state.lock().observations["rank-0"].active_program_token_delta,
            200.0
        );
        scheduler.complete(&dispatch, true, true, Some(100), Some(0.1));
        let state = scheduler.state.lock();
        assert_eq!(state.observations["rank-0"].active_program_token_delta, 0.0);
        assert!(!state.decisions.contains_key(dispatch.program()));
    }
    #[tokio::test]
    async fn out_of_order_completion_keeps_request_keys_for_ttl_and_training() {
        for mode in [PredictionMode::Shadow, PredictionMode::Active] {
            for terminal in [false, true] {
                for explicit_steps in [false, true] {
                    let mut config = ProgramSchedulerConfig::default();
                    config.prediction_profile.mode = mode;
                    config.prediction_profile.step_bucket_size = 1;
                    config.prediction_profile.return_time_min_support = 1;
                    let scheduler = ProgramScheduler::new(config);
                    let target = ProgramTarget {
                        id: "rank-0".into(),
                        base_url: "http://rank-0".into(),
                        dp_rank: Some(0),
                    };
                    let request = |step: u64, reason: &str| {
                        let mut context = json!({"program_id":"overlap", "expected_resume":true,
                            "workflow_profile_id":"test", "profile_version":"v1", "spawn_reason":reason});
                        if explicit_steps {
                            context["step_id"] = json!(step);
                        }
                        ProgramIdentity::from_request(
                            None,
                            Some(&json!({"vllm_xargs":{"agentic_context":context}})),
                            Some("model"),
                        )
                        .unwrap()
                        .unwrap()
                    };
                    let first = scheduler
                        .acquire(
                            request(0, "first"),
                            50_000,
                            std::slice::from_ref(&target),
                            None,
                        )
                        .await
                        .unwrap();
                    let second = scheduler
                        .acquire(
                            request(1, "second"),
                            50_000,
                            std::slice::from_ref(&target),
                            None,
                        )
                        .await
                        .unwrap();
                    let first_key = first.return_time_keys()[0].clone();
                    let second_key = second.return_time_keys()[0].clone();
                    assert_eq!(first_key.step_bucket, Some(0));
                    assert_eq!(second_key.step_bucket, Some(1));
                    assert_eq!(first_key.spawn_reason.as_deref(), Some("first"));
                    assert_eq!(second_key.spawn_reason.as_deref(), Some("second"));
                    {
                        let mut state = scheduler.state.lock();
                        state
                            .prediction_profiles
                            .observe_return(std::slice::from_ref(&first_key), 1.0);
                        state
                            .prediction_profiles
                            .observe_return(std::slice::from_ref(&second_key), 5.0);
                    }
                    scheduler.complete(&second, true, false, Some(50_000), Some(0.1));
                    scheduler.complete(&first, true, terminal, Some(50_000), Some(0.1));
                    if !terminal {
                        {
                            let state = scheduler.state.lock();
                            let decision = &state.decisions[first.program()];
                            let pending = decision.pending_return_prediction.as_ref().unwrap();
                            assert_eq!(pending.keys[0], first_key);
                            assert_eq!(
                                pending.prediction.as_ref().unwrap().suggested_ttl_seconds,
                                1.0
                            );
                            assert_eq!(
                                decision.last_applied_acting_ttl,
                                if mode == PredictionMode::Active {
                                    Duration::from_secs(1)
                                } else {
                                    Duration::ZERO
                                }
                            );
                        }
                        let next = scheduler
                            .acquire(request(2, "next"), 50_000, &[target], None)
                            .await
                            .unwrap();
                        scheduler.complete(&next, true, true, Some(50_000), Some(0.1));
                    }
                    let state = scheduler.state.lock();
                    let predict = |key| {
                        state
                            .prediction_profiles
                            .predict_return(&[key], 0.0, 10.0, 1, 1.0, 8.0, 10.0)
                            .unwrap()
                    };
                    assert_eq!(predict(first_key).support, 2);
                    assert_eq!(predict(second_key).support, 1);
                }
            }
        }
    }

    #[tokio::test]
    async fn queued_arrivals_snapshot_keys_before_later_identity_updates() {
        use std::sync::Arc;
        let config = ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            prediction_profile: crate::config::types::PredictionProfileConfig {
                step_bucket_size: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let scheduler = Arc::new(ProgramScheduler::new(config));
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let blocker = scheduler
            .acquire(
                identity("blocker"),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let spawn = |step, reason| {
            let scheduler = Arc::clone(&scheduler);
            let target = target.clone();
            let identity = ProgramIdentity::from_request(None,Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"queued", "step_id":step,"spawn_reason":reason,"expected_resume":true
            }}})),Some("model")).unwrap().unwrap();
            tokio::spawn(async move {
                scheduler
                    .acquire(identity, 100, &[target], None)
                    .await
                    .unwrap()
            })
        };
        let first = spawn(0, "first");
        tokio::time::timeout(Duration::from_secs(2), async {
            while scheduler
                .state
                .lock()
                .runtime
                .iter_views()
                .map(|p| p.waiting_requests)
                .sum::<usize>()
                != 1
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let second = spawn(1, "second");
        tokio::time::timeout(Duration::from_secs(2), async {
            while scheduler
                .state
                .lock()
                .runtime
                .iter_views()
                .map(|p| p.waiting_requests)
                .sum::<usize>()
                != 2
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        scheduler.complete(&blocker, true, true, Some(100), Some(0.1));
        let first = tokio::time::timeout(Duration::from_secs(2), first)
            .await
            .unwrap()
            .unwrap();
        let second = tokio::time::timeout(Duration::from_secs(2), second)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.return_time_keys()[0].step_bucket, Some(0));
        assert_eq!(
            first.return_time_keys()[0].spawn_reason.as_deref(),
            Some("first")
        );
        assert_eq!(second.return_time_keys()[0].step_bucket, Some(1));
        assert_eq!(
            second.return_time_keys()[0].spawn_reason.as_deref(),
            Some("second")
        );
        scheduler.complete(&first, true, false, Some(100), Some(0.1));
        scheduler.complete(&second, true, true, Some(100), Some(0.1));
    }

    #[tokio::test]
    async fn repair_preserves_unobserved_first_turn_until_observed_victims_are_released() {
        for policy in [
            CapacityRepairPolicy::Legacy,
            CapacityRepairPolicy::RetentionValue,
        ] {
            let mut config = ProgramSchedulerConfig::default();
            config.progress_ttl.token_capacity = Some(500);
            config.progress_ttl.capacity_repair_policy = policy;
            let scheduler = ProgramScheduler::new(config);
            let target = ProgramTarget {
                id: "rank-0".into(),
                base_url: "http://rank-0".into(),
                dp_rank: Some(0),
            };
            let old = scheduler
                .acquire(
                    ProgramIdentity::from_request(None,Some(&json!({"vllm_xargs":{"agentic_context":{ "program_id":"observed","expected_resume":true,"kv_retention_ttl_seconds":10.0 }}})),Some("model")).unwrap().unwrap(),
                    100,
                    std::slice::from_ref(&target),
                    None,
                )
                .await
                .unwrap();
            scheduler.complete(&old, true, false, Some(100), Some(0.1));
            let fresh = scheduler
                .acquire(identity("unobserved"), 100, &[target], None)
                .await
                .unwrap();
            let now = Instant::now();
            let mut state = scheduler.state.lock();
            // The old reservation is valuable but observed; zero on a fresh
            // in-flight request must not mean a measured zero-value prefix.
            let decision = state.decisions.get_mut(old.program()).unwrap();
            decision.ttl_deadline = Some(now + Duration::from_secs(10));
            decision.last_cache_miss_impact_seconds = 2.0;
            decision.segment_started_at = Some(now - Duration::from_secs(20));
            state
                .decisions
                .get_mut(fresh.program())
                .unwrap()
                .set_context_tokens(300);
            assert_eq!(state.decisions[fresh.program()].completed_requests, 0);
            assert!(scheduler.repair_capacity(&mut state, now));
            assert!(!state.decisions[fresh.program()].pause_when_idle);
            assert_eq!(
                state.runtime.view(old.program()).unwrap().state,
                ProgramState::Paused
            );
        }
    }

    #[tokio::test]
    async fn repair_can_still_release_unobserved_candidates_to_reach_capacity() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(500);
        config.progress_ttl.capacity_repair_policy = CapacityRepairPolicy::RetentionValue;
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let first = scheduler
            .acquire(identity("first"), 100, std::slice::from_ref(&target), None)
            .await
            .unwrap();
        let second = scheduler
            .acquire(identity("second"), 100, &[target], None)
            .await
            .unwrap();
        let now = Instant::now();
        let mut state = scheduler.state.lock();
        state
            .decisions
            .get_mut(first.program())
            .unwrap()
            .set_context_tokens(300);
        state
            .decisions
            .get_mut(first.program())
            .unwrap()
            .segment_started_at = Some(now - Duration::from_secs(10));
        state
            .decisions
            .get_mut(second.program())
            .unwrap()
            .set_context_tokens(300);
        assert!(scheduler.repair_capacity(&mut state, now));
        assert!(state.decisions[first.program()].pause_when_idle);
        assert!(!state.decisions[second.program()].pause_when_idle);
    }

    #[tokio::test]
    async fn utility_snapshot_is_observational_in_shadow_active_and_override_paths() {
        use crate::program_scheduling::prediction_profile::ReturnTimeKey;
        for mode in [PredictionMode::Shadow, PredictionMode::Active] {
            for override_ttl in [None, Some(7.0)] {
                let mut config = ProgramSchedulerConfig::default();
                config.prediction_profile.mode = mode;
                config.prediction_profile.return_time_min_support = 1;
                let configured_ttl_cap = config.progress_ttl.max_acting_ttl.as_secs_f64();
                let scheduler = ProgramScheduler::new(config);
                let key = ReturnTimeKey {
                    workflow_profile_id: None,
                    profile_version: None,
                    model_pool: None,
                    agent_role: None,
                    spawn_reason: None,
                    blocks_parent: None,
                    expected_resume: None,
                    step_bucket: None,
                };
                scheduler
                    .state
                    .lock()
                    .prediction_profiles
                    .observe_return(&[key], 1.0);
                let mut hints =
                    serde_json::json!({"program_id":"utility-observation", "expected_resume":true});
                if let Some(ttl) = override_ttl {
                    hints["kv_retention_ttl_seconds"] = serde_json::json!(ttl);
                }
                let identity = ProgramIdentity::from_request(
                    None,
                    Some(&serde_json::json!({"vllm_xargs":{"agentic_context":hints}})),
                    Some("model"),
                )
                .unwrap()
                .unwrap();
                let target = ProgramTarget {
                    id: "rank-0".into(),
                    base_url: "http://rank-0".into(),
                    dp_rank: Some(0),
                };
                let dispatch = scheduler
                    .acquire(identity, 50_000, &[target], None)
                    .await
                    .unwrap();
                scheduler.complete(
                    &dispatch,
                    true,
                    false,
                    ProgramUsageObservation {
                        prompt_tokens: Some(50_000),
                        completion_tokens: Some(10),
                        cached_prompt_tokens: Some(0),
                    },
                    Some(0.1),
                );
                let snapshot = scheduler.diagnostics();
                let program = &snapshot.ranks[0].programs[0];
                let utility = program.return_prediction_utility.unwrap();
                assert_eq!(program.predicted_ttl_seconds, Some(1.0));
                assert_eq!(utility.ttl_seconds, 1.0);
                assert_eq!(utility.return_probability_within_ttl, 1.0);
                assert_eq!(utility.expected_retention_seconds, 1.0);
                assert_eq!(
                    utility.modeled_utility_seconds,
                    utility.modeled_cache_benefit_seconds - 1.0
                );
                let state = scheduler.state.lock();
                let decision = &state.decisions[dispatch.program()];
                let applied = override_ttl.unwrap_or(if mode == PredictionMode::Active {
                    1.0
                } else {
                    0.0
                });
                assert_eq!(decision.last_applied_acting_ttl.as_secs_f64(), applied);
                let serialized = serde_json::to_value(program).unwrap();
                assert_eq!(serialized["return_prediction_utility"]["ttl_seconds"], 1.0);
                assert_eq!(
                    serialized["return_prediction_utility"]["effective_ttl_cap_seconds"],
                    configured_ttl_cap.min(utility.cache_miss_impact_seconds)
                );
            }
        }
    }
}
