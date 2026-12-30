//! Dynamic force-resume deadlines and segment-yield fairness.
//!
//! These mechanisms bound starvation while ordinary local resume remains
//! configurable as FCFS or MRU.

use super::scheduler::Admission;
use super::scheduler_state::{ProgramPauseReason, ProgramSchedulerState};
use super::{ProgramDispatch, ProgramRef, ProgramState, ProgramStatus};
use std::time::{Duration, Instant};

struct ForceResumeEstimate {
    timeout: Duration,
    active_remaining_rounds: f64,
    pool_remaining_rounds: f64,
    request_throughput_per_second: f64,
}

impl ForceResumeEstimate {
    fn fallback(timeout: Duration) -> Self {
        Self {
            timeout,
            active_remaining_rounds: 0.0,
            pool_remaining_rounds: 0.0,
            request_throughput_per_second: 0.0,
        }
    }
}

impl Admission {
    pub(super) fn enqueue(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target: Option<&str>,
    ) {
        let queue = if self.config.global_queue {
            state
                .global_queues
                .entry(program.model_pool().to_owned())
                .or_default()
        } else if let Some(rank) = target {
            state.rank_queues.entry(rank.to_owned()).or_default()
        } else {
            return;
        };
        if !queue.contains(program) {
            queue.push_back(program.clone());
        }
    }

    pub(super) fn queue_head(
        &self,
        state: &mut ProgramSchedulerState,
        candidate: &ProgramRef,
        now: Instant,
    ) {
        let decision = state
            .decisions
            .get_mut(candidate)
            .expect("retained Program");
        let arrived_at = if self.capacity_first() {
            let Some(at) = state.runtime.front_arrived_at(candidate) else {
                return;
            };
            decision.queued_at = Some(at);
            decision.force_resume_deadline = None;
            at
        } else {
            // Legacy arrivals refresh force-resume without moving the Program in FIFO.
            decision.queued_at.get_or_insert(now);
            now
        };
        let target = decision.last_target.clone();
        self.enqueue(state, candidate, target.as_deref());
        let Some(target) = target else {
            if self.capacity_first() {
                state.capacity_waiters.insert(candidate.clone());
            }
            return;
        };
        let estimate = if self.config.global_queue {
            self.global_force_resume_timeout(state, candidate, now)
        } else {
            self.force_resume_timeout(state, &target, candidate, now)
        };
        let timeout = state
            .runtime
            .front_request_hints(candidate)
            .and_then(|hints| hints.deadline)
            .unwrap_or(estimate.timeout)
            .min(self.config.queue_timeout);
        if let Some(decision) = state.decisions.get_mut(candidate) {
            decision.force_resume_deadline = Some(arrived_at + timeout);
            decision.force_resume_timeout = Some(timeout);
            decision.force_resume_active_remaining_rounds = estimate.active_remaining_rounds;
            decision.force_resume_pool_remaining_rounds = estimate.pool_remaining_rounds;
            decision.force_resume_request_throughput_per_second =
                estimate.request_throughput_per_second;
        }
    }

    fn global_force_resume_timeout(
        &self,
        state: &ProgramSchedulerState,
        candidate: &ProgramRef,
        now: Instant,
    ) -> ForceResumeEstimate {
        let Some(targets) = state.model_targets.get(candidate.model_pool()) else {
            return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
        };
        if targets.is_empty() {
            return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
        }
        let mut target_rounds = std::collections::HashMap::new();
        let mut aggregate_throughput = 0.0;
        for target in targets {
            let Some(factors) = state.rank_factors.get(target) else {
                return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
            };
            let rounds = self.policy.target_rounds(factors);
            let throughput = factors.request_throughput_per_second();
            if rounds <= 0.0 || throughput <= 0.0 {
                return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
            }
            target_rounds.insert(target.as_str(), rounds);
            aggregate_throughput += throughput;
        }
        if aggregate_throughput <= 0.0 {
            return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
        }
        let active_remaining = state
            .runtime
            .iter_views()
            .filter(|program| program.state == ProgramState::Active)
            .filter_map(|program| {
                let rounds = target_rounds.get(program.placement?)?;
                let decision = state.decisions.get(program.reference)?;
                let floor = usize::from(program.status == ProgramStatus::Reasoning) as f64;
                Some((*rounds - decision.rounds_since_activation as f64).max(floor))
            })
            .sum::<f64>();
        let fallback_rounds =
            target_rounds.values().sum::<f64>() / target_rounds.len().max(1) as f64;
        let pool_remaining = self
            .ordered_fairness_waiters(state, state.global_queues.get(candidate.model_pool()), now)
            .into_iter()
            .take_while(|&program| program != candidate)
            .filter_map(|program| state.decisions.get(program))
            .map(|decision| {
                decision
                    .last_target
                    .as_deref()
                    .and_then(|target| target_rounds.get(target))
                    .copied()
                    .unwrap_or(fallback_rounds)
                    .max(1.0)
            })
            .sum::<f64>();
        let maximum = self.config.force_resume_timeout.as_secs_f64();
        let minimum = 30.0_f64.min(maximum);
        ForceResumeEstimate {
            timeout: Duration::from_secs_f64(
                (3.0 * (active_remaining + pool_remaining) / aggregate_throughput)
                    .clamp(minimum, maximum),
            ),
            active_remaining_rounds: active_remaining,
            pool_remaining_rounds: pool_remaining,
            request_throughput_per_second: aggregate_throughput,
        }
    }

    fn force_resume_timeout(
        &self,
        state: &ProgramSchedulerState,
        target_id: &str,
        candidate: &ProgramRef,
        now: Instant,
    ) -> ForceResumeEstimate {
        let Some(factors) = state.rank_factors.get(target_id) else {
            return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
        };
        let throughput = factors.request_throughput_per_second();
        let target_rounds = self.policy.target_rounds(factors);
        if target_rounds <= 0.0 || throughput <= 0.0 {
            return ForceResumeEstimate::fallback(self.config.force_resume_timeout);
        }
        let active_remaining = state
            .runtime
            .iter_views()
            .filter(|program| {
                program.state == ProgramState::Active && program.placement == Some(target_id)
            })
            .filter_map(|program| {
                state.decisions.get(program.reference).map(|decision| {
                    let floor = usize::from(program.status == ProgramStatus::Reasoning) as f64;
                    (target_rounds - decision.rounds_since_activation as f64).max(floor)
                })
            })
            .sum::<f64>();
        let pool_remaining = self
            .ordered_fairness_waiters(state, state.rank_queues.get(target_id), now)
            .into_iter()
            .filter(|&program| state.decisions[program].last_target.as_deref() == Some(target_id))
            .take_while(|&program| program != candidate)
            .count() as f64
            * target_rounds.max(1.0);
        let maximum = self.config.force_resume_timeout.as_secs_f64();
        let minimum = 30.0_f64.min(maximum);
        ForceResumeEstimate {
            timeout: Duration::from_secs_f64(
                (3.0 * (active_remaining + pool_remaining) / throughput).clamp(minimum, maximum),
            ),
            active_remaining_rounds: active_remaining,
            pool_remaining_rounds: pool_remaining,
            request_throughput_per_second: throughput,
        }
    }

    /// Yield an idle Program at the soft segment limit only for a local waiter.
    pub(super) fn yield_completed_segment(
        &self,
        state: &mut ProgramSchedulerState,
        dispatch: &ProgramDispatch,
        now: Instant,
    ) -> bool {
        let program = dispatch.program();
        let Some(runtime) = state.runtime.view(program) else {
            return false;
        };
        let Some(decision) = state.decisions.get(program) else {
            return false;
        };
        if runtime.state != ProgramState::Active
            || runtime.status != ProgramStatus::Acting
            || decision.rounds_since_activation < self.config.progress_ttl.max_segment_rounds
        {
            return false;
        }
        let Some(target_id) = runtime.placement else {
            return false;
        };
        let queue = if self.config.global_queue {
            state.global_queues.get(program.model_pool())
        } else {
            state.rank_queues.get(&target_id)
        };
        // A paused head can retain its Decode binding while Prefill is unavailable.
        let waiter_required = self
            .ordered_fairness_waiters(state, queue, now)
            .into_iter()
            .find_map(|waiter| {
                let d = state.decisions.get(waiter)?;
                if !d.target_is_eligible(&target_id) {
                    return None;
                }
                if let Some(home) = &d.last_target {
                    return (home == &target_id)
                        .then(|| d.private_tokens(self.decode_buffer_tokens()));
                }
                // Only give up a colocated seat if an unbound head needs
                // this specific slot and can use it immediately.
                if self.config.pd_mode
                    || !state.capacity_waiters.contains(waiter)
                    || state.runtime.front_request_hints(waiter)?.priority
                        < dispatch.request_hints().priority
                {
                    return None;
                }
                let targets = state.model_targets.get(waiter.model_pool())?;
                let demand = self.capacity_demand(state, waiter, d, None, now);
                let plan = self.capacity_plan(state, program, &target_id, now, Some(demand))?;
                let fits_without_yield = targets.iter().any(|rank| {
                    self.rank_admission_plan(state, waiter, rank, now)
                        .is_some_and(|plan| {
                            self.binding_reservation_fits(state, rank, now, plan.required_tokens)
                        })
                });
                (!fits_without_yield).then_some(plan.required_tokens)
            });
        let Some(waiter_required) = waiter_required else {
            return false;
        };
        let future_relief = state
            .runtime
            .iter_views()
            .filter(|runtime| {
                runtime.state == ProgramState::Active
                    && runtime.status == ProgramStatus::Reasoning
                    && runtime.placement == Some(target_id.as_str())
            })
            .filter_map(|runtime| {
                state
                    .decisions
                    .get(runtime.reference)
                    .filter(|decision| decision.pause_when_idle)
            })
            .map(|decision| decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
            .sum::<f64>();
        waiter_required > future_relief
            && self.pause_idle(state, program, ProgramPauseReason::MaxSegmentYield, now)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::{ProgramIdentity, ProgramSchedulerConfig, ProgramTarget};
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;

    #[test]
    fn legacy_queue_preserves_priority_on_head_cancel() {
        for global_queue in [false, true] {
            let mut config = ProgramSchedulerConfig {
                global_queue,
                ..Default::default()
            };
            config.progress_ttl.token_capacity = Some(1);
            config.progress_ttl.stats_window_size = 2;
            let scheduler = ProgramScheduler::new(config);
            scheduler.sync_targets(
                "model",
                &[ProgramTarget {
                    id: "rank-0".into(),
                    base_url: "http://rank-0".into(),
                    dp_rank: Some(0),
                }],
            );
            let register = |context| {
                let id = ProgramIdentity::from_request(
                    None,
                    Some(&json!({"vllm_xargs":{"agentic_context":context}})),
                    Some("model"),
                )
                .unwrap()
                .unwrap();
                scheduler.register(id, 100.into(), None, None).unwrap()
            };
            let ledger = scheduler.test_ledger();
            let head = register(json!({"program_id":"p", "deadline_seconds":1}));
            let next = register(json!({"program_id":"p"}));
            let before =
                ledger.state.lock().decisions[head.handle().program()].force_resume_deadline;
            let arrival = ledger
                .state
                .lock()
                .runtime
                .front_arrived_at(head.handle().program());
            assert!(before.is_some());
            drop(head);
            let mut state = ledger.state.lock();
            let decision = &state.decisions[next.handle().program()];
            assert_eq!(decision.queued_at, arrival);
            assert_eq!(decision.force_resume_timeout, Some(Duration::from_secs(1)));
            assert_eq!(decision.force_resume_deadline, before);

            let expired = next.handle().program();
            let now =
                state.runtime.front_arrived_at(expired).unwrap() + ledger.config.queue_timeout;
            let later = ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context":{"program_id":"later"}}})),
                Some("model"),
            )
            .unwrap()
            .unwrap();
            let live = state.runtime.retain_request(&later, 100, None, now);
            scheduler.ensure_decision_state(
                &mut state,
                &later,
                live.program().clone(),
                100,
                now,
                Some("rank-0"),
            );
            ledger.enqueue(&mut state, live.program(), Some("rank-0"));
            let factors = state.rank_factors.get_mut("rank-0").unwrap();
            for seconds in [2, 1] {
                factors.push_request(
                    crate::admission::RequestSample {
                        prompt_tokens: 100,
                        completion_tokens: 10,
                        cached_prompt_tokens: 0,
                        context_growth_tokens: None,
                        e2e_seconds: 1.0,
                        decode_seconds: None,
                        queue_seconds: 0.0,
                        rounds_since_ttl_pause: 1,
                        finished_at: now - Duration::from_secs(seconds),
                    },
                    2,
                );
            }
            let estimate = if global_queue {
                ledger.global_force_resume_timeout(&state, live.program(), now)
            } else {
                ledger.force_resume_timeout(&state, "rank-0", live.program(), now)
            };
            assert_eq!(estimate.pool_remaining_rounds, 2.0);
            assert!(ledger
                .rank_admission_plan(&state, expired, "rank-0", now)
                .is_none());
        }
    }
}
