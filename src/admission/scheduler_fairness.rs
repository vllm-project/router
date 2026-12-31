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
    ) -> bool {
        let queue = if self.config.global_queue {
            state
                .global_queues
                .entry(program.model_pool().to_owned())
                .or_default()
        } else if let Some(rank) = target {
            state.rank_queues.entry(rank.to_owned()).or_default()
        } else {
            return false;
        };
        if !queue.contains(program) {
            queue.push_back(program.clone());
            true
        } else {
            false
        }
    }

    pub(super) fn queue_head(
        &self,
        state: &mut ProgramSchedulerState,
        candidate: &ProgramRef,
        now: Instant,
    ) {
        let (target, anchor, needs_deadline) = if self.capacity_first() {
            let Some(at) = state.runtime.front_arrived_at(candidate) else {
                return;
            };
            let decision = state
                .decisions
                .get_mut(candidate)
                .expect("retained Program");
            decision.queued_at = Some(at);
            decision.clear_force_resume_state();
            let target = decision.last_target.clone();
            self.enqueue(state, candidate, target.as_deref());
            let Some(target) = target else {
                state.capacity_waiters.insert(candidate.clone());
                return;
            };
            (target, at, true)
        } else {
            let target = state
                .decisions
                .get(candidate)
                .and_then(|decision| decision.last_target.clone());
            let entered_queue = self.enqueue(state, candidate, target.as_deref());
            let needs_deadline = state.decisions.get_mut(candidate).is_some_and(|decision| {
                decision.queued_at.get_or_insert(now);
                entered_queue || decision.force_resume_deadline.is_none()
            });
            let Some(target) = target else {
                return;
            };
            (target, now, needs_deadline)
        };
        if needs_deadline {
            self.set_force_resume_deadline_at(state, &target, candidate, anchor, now);
        }
    }

    /// Recompute a Program's force-resume deadline using `now` for queue-order
    /// estimation while anchoring the resulting deadline to `anchor`.
    pub(super) fn set_force_resume_deadline_at(
        &self,
        state: &mut ProgramSchedulerState,
        target_id: &str,
        candidate: &ProgramRef,
        anchor: Instant,
        now: Instant,
    ) {
        if let Some(decision) = state.decisions.get_mut(candidate) {
            decision.clear_force_resume_state();
        }
        let estimate = if self.config.global_queue {
            self.global_force_resume_timeout(state, candidate, now)
        } else {
            self.force_resume_timeout(state, target_id, candidate, now)
        };
        let timeout = state
            .runtime
            .front_request_hints(candidate)
            .and_then(|hints| hints.deadline)
            .unwrap_or(estimate.timeout)
            .min(self.config.queue_timeout);
        if let Some(decision) = state.decisions.get_mut(candidate) {
            decision.force_resume_deadline = Some(anchor + timeout);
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
                (!targets
                    .iter()
                    .any(|rank| self.rank_admission_plan(state, waiter, rank, now).is_some()))
                .then_some(plan.required_tokens)
            });
        let Some(waiter_required) = waiter_required else {
            return false;
        };
        let future_relief = state
            .runtime
            .iter_views()
            .filter(|runtime| runtime.placement == Some(target_id.as_str()))
            .filter_map(|runtime| {
                state
                    .decisions
                    .get(runtime.reference)
                    .filter(|decision| Self::has_deferred_pause_relief(&runtime, decision))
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
            assert_eq!(
                decision.force_resume_timeout,
                Some(ledger.config.force_resume_timeout)
            );
            assert_ne!(decision.force_resume_deadline, before);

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

    #[tokio::test]
    async fn yield_completed_segment_ignores_deferred_pause_relief_with_retained_successor() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.max_segment_rounds = 1;
        config.max_active_programs_per_target = 2;
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let identity_for = |name: &str, ttl: Option<f64>| {
            let mut ctx = json!({
                "program_id": name,
                "task_id": null,
                "expected_resume": true
            });
            if let Some(ttl) = ttl {
                ctx["kv_retention_ttl_seconds"] = json!(ttl);
            }
            ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context": ctx}})),
                Some("model"),
            )
            .unwrap()
            .unwrap()
        };

        let yielding = scheduler
            .acquire(
                identity_for("yielding", Some(30.0)),
                100,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let marked = scheduler
            .acquire(
                identity_for("marked", None),
                200,
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let _successor = scheduler
            .test_ledger()
            .arrive(
                identity_for("marked", None),
                crate::program_core::ContextTokens::estimated(200),
                None,
            )
            .register(Some(target.id.clone()))
            .unwrap();
        let _waiter = scheduler
            .test_ledger()
            .arrive(
                identity_for("waiter", None),
                crate::program_core::ContextTokens::estimated(150),
                None,
            )
            .register(Some(target.id.clone()))
            .unwrap();

        // Mark `marked` as `pause_when_idle` while it has a retained successor.
        // Its relief must be ignored by `yield_completed_segment`, so `yielding`
        // yields when completing its segment.
        scheduler
            .test_ledger()
            .state
            .lock()
            .decisions
            .get_mut(marked.program())
            .unwrap()
            .pause_when_idle = true;

        scheduler.complete(&yielding, true, false, Some(100), Some(0.1));
        {
            let state = scheduler.test_ledger().state.lock();
            assert_eq!(
                state.decisions[yielding.program()].last_pause_reason,
                Some(ProgramPauseReason::MaxSegmentYield)
            );
            assert_eq!(
                state.runtime.view(yielding.program()).unwrap().state,
                ProgramState::Paused
            );
        }
    }

    #[tokio::test]
    async fn head_promotion_clears_expired_deadline_before_estimating_pool_remaining_rounds() {
        use crate::program_core::{ContextTokens, ProgramResumeOrder, RequestSample};

        for global_queue in [false, true] {
            let mut config = ProgramSchedulerConfig {
                global_queue,
                max_active_programs_per_target: 1,
                resume_order: ProgramResumeOrder::Fcfs,
                queue_timeout: Duration::from_secs(600),
                force_resume_timeout: Duration::from_secs(300),
                ..Default::default()
            };
            config.progress_ttl.stats_window_size = 2;
            config.progress_ttl.max_segment_rounds = 20;
            let scheduler = ProgramScheduler::new(config);
            let target = ProgramTarget {
                id: "rank-0".into(),
                base_url: "http://rank-0".into(),
                dp_rank: Some(0),
            };
            let identity_for = |name: &str, deadline_seconds: Option<f64>| {
                let mut ctx = json!({
                    "program_id": name,
                    "task_id": null,
                    "expected_resume": true
                });
                if let Some(deadline) = deadline_seconds {
                    ctx["deadline_seconds"] = json!(deadline);
                }
                ProgramIdentity::from_request(
                    None,
                    Some(&json!({"vllm_xargs":{"agentic_context": ctx}})),
                    Some("model"),
                )
                .unwrap()
                .unwrap()
            };

            let blocker = scheduler
                .acquire(
                    identity_for("blocker", None),
                    100,
                    std::slice::from_ref(&target),
                    None,
                )
                .await
                .unwrap();

            let base = Instant::now();
            {
                let mut state = scheduler.test_ledger().state.lock();
                let factors = state.rank_factors.entry(target.id.clone()).or_default();
                // Two samples 2 seconds apart -> throughput = 0.5 req/s,
                // average_rounds_since_ttl_pause = 5 -> target_rounds = 10.
                for offset_secs in [0, 2] {
                    factors.push_request(
                        RequestSample {
                            prompt_tokens: 100,
                            completion_tokens: 10,
                            cached_prompt_tokens: 0,
                            context_growth_tokens: None,
                            e2e_seconds: 1.0,
                            decode_seconds: Some(0.5),
                            queue_seconds: 0.0,
                            rounds_since_ttl_pause: 5,
                            finished_at: base + Duration::from_secs(offset_secs),
                        },
                        2,
                    );
                }
            }

            let t_b = base + Duration::from_secs(10);
            let t_a_head = base + Duration::from_secs(15);
            let t_a_tail = base + Duration::from_secs(20);
            // Cancel A's head well after its 10s deadline (t_a_head + 10s = base + 25s) has expired.
            let t_cancel = base + Duration::from_secs(40);

            let b_turn = scheduler
                .test_ledger()
                .arrive_at(
                    identity_for("program-b", None),
                    ContextTokens::estimated(100),
                    None,
                    t_b,
                )
                .register(Some(target.id.clone()))
                .unwrap();
            let a_head = scheduler
                .test_ledger()
                .arrive_at(
                    identity_for("program-a", Some(10.0)),
                    ContextTokens::estimated(100),
                    None,
                    t_a_head,
                )
                .register(Some(target.id.clone()))
                .unwrap();
            let a_tail = scheduler
                .test_ledger()
                .arrive_at(
                    identity_for("program-a", None),
                    ContextTokens::estimated(100),
                    None,
                    t_a_tail,
                )
                .register(Some(target.id.clone()))
                .unwrap();
            let a_ref = a_head.handle().program().clone();

            {
                let state = scheduler.test_ledger().state.lock();
                assert_eq!(
                    state.decisions[&a_ref].force_resume_deadline,
                    Some(t_a_head + Duration::from_secs(10))
                );
            }

            scheduler
                .test_ledger()
                .cancel_retained_request_at(a_head.handle(), t_cancel);
            drop(a_head);

            {
                let state = scheduler.test_ledger().state.lock();
                let decision = &state.decisions[&a_ref];
                // Program B is an earlier ordinary waiter with target_rounds = 10.
                // Clearing A's expired head deadline before sorting ensures B is counted
                // in pool_remaining_rounds: 3 * (10 + 10) / 0.5 = 120s (not 60s).
                assert_eq!(decision.queued_at, Some(t_a_head));
                assert_eq!(decision.force_resume_pool_remaining_rounds, 10.0);
                assert_eq!(
                    decision.force_resume_timeout,
                    Some(Duration::from_secs(120))
                );
                assert_eq!(
                    decision.force_resume_deadline,
                    Some(t_a_tail + Duration::from_secs(120))
                );
            }

            drop(a_tail);
            drop(b_turn);
            scheduler.complete(&blocker, true, true, Some(100), Some(0.1));
        }
    }
}
