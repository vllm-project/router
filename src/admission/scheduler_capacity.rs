//! Read-only capacity checks shared by local admission, migration and shadow
//! estimates. Only a validated commit in scheduler_admission may charge a plan.

use super::runtime::RuntimeProgramViewRef;
use super::scheduler::Admission;
use super::scheduler_state::{ProgramDecisionState, ProgramSchedulerState};
use super::{BatchGainInputs, ProgramRef, ProgramState, ProgramStatus};
use std::time::Instant;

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

impl Admission {
    /// Without a mature batch-gain model, admitting another Program can
    /// only reduce the remaining capacity of a rank.
    pub(super) fn batch_gain_possible(&self, state: &ProgramSchedulerState, target: &str) -> bool {
        let config = &self.config.progress_ttl;
        !self.config.pd_mode
            && config.enable_batch_gain_admission
            && config.token_capacity.is_some()
            && state
                .rank_factors
                .get(target)
                .is_some_and(|factors| factors.request_window_complete(config.stats_window_size))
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
        let decision = state.runtime.decision(program)?;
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
        let forced = decision
            .wait
            .force_at
            .is_some_and(|deadline| deadline <= now);
        self.capacity_plan(state, program, target_id, now, context_override, forced)
    }

    /// Read-only gate shared by local and migration decisions. The caller
    /// checks lifecycle/placement eligibility and supplies the resume mode.
    pub(super) fn capacity_plan(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target_id: &str,
        now: Instant,
        context_override: Option<usize>,
        forced: bool,
    ) -> Option<RankAdmissionPlan> {
        if !self.rank_observations_allow(state, target_id, now) {
            return None;
        }
        let decision = state.runtime.decision(program)?;
        let demand = self.capacity_demand(state, program, decision, context_override, forced);
        let active = state
            .runtime
            .views_in(ProgramState::Active)
            .filter(|other| other.placement == Some(target_id))
            .collect::<Vec<_>>();
        let logical = || {
            active
                .iter()
                .filter_map(|p| state.runtime.decision(p.reference))
                .map(|d| {
                    d.budget
                        .private_tokens(self.config.progress_ttl.decode_buffer_tokens)
                })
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
        forced: bool,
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
                .unwrap_or(decision.budget.context.tokens())
        });
        let required_tokens = decision.budget.private_tokens_from_context(
            context_tokens,
            self.config.progress_ttl.decode_buffer_tokens,
            expected_output_tokens,
        );
        CapacityDemand {
            context_tokens,
            required_tokens,
            shared_prefix_tokens: decision.budget.shared_prefix_tokens,
            forced,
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
            if (!forced || self.config.pd_mode) && !count_fits(active_count) {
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
                state
                    .runtime
                    .decision(active.reference)
                    .map(|active_state| {
                        (target_rounds - active_state.rounds_since_activation as f64).max(0.0)
                    })
            });
            self.policy
                .continuous_growth_reserve_tokens(factors, active_remaining)
        });
        let reserve_fits = used_tokens + required_tokens + reserve_tokens <= low;
        if self.config.pd_mode && (!count_fits(active_count) || !immediate_fits) {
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
        if !self.batch_gain_possible(state, target_id) {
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
                let state = state.runtime.decision(active.reference)?;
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
                        .runtime
                        .decision(active.reference)
                        .map(|decision| decision.budget.context.tokens())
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
}
