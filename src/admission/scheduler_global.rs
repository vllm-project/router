//! Local resume of bound Programs and optional cross-rank migration.
//!
//! Every cycle exhausts feasible cache-affine local resumes before considering
//! relocation. Initial Program binding is never rerun by this module.

use super::scheduler::Admission;
use super::scheduler_capacity::RankAdmissionPlan;
use super::scheduler_state::ProgramSchedulerState;
use super::{ProgramRef, ProgramState};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

impl Admission {
    /// Sort heads once across all pools sharing each physical rank. A new
    /// running request can make an earlier, reserve-limited head affordable
    /// through batch gain. Recheck that rank before advancing or migrating.
    pub(super) fn schedule_bound(&self, state: &mut ProgramSchedulerState, now: Instant) -> bool {
        let mut changed = false;
        let mut skipped: HashMap<String, Vec<ProgramRef>> = HashMap::new();
        for program in self.local_resume_order(state, now) {
            let Some(target) = state.runtime.scheduled(&program).last_target.as_deref() else {
                continue;
            };
            let Some(plan) = self.rank_admission_plan(state, &program, target, now) else {
                if self.batch_gain_possible(state, target) {
                    skipped.entry(target.to_owned()).or_default().push(program);
                }
                continue;
            };
            let target = target.to_owned();
            if self.commit_admission(state, &program, &target, plan, now) {
                changed = true;
                self.retry_local_heads(state, &target, &mut skipped, now);
            }
        }
        if !self.config.global_queue {
            return changed;
        }

        // Each move can change the headroom comparison for an earlier
        // waiter. Keep the original priority order and remove only the
        // chosen head. No new sort or notification is needed on a miss.
        let mut queued = VecDeque::from(self.cross_rank_order(state, now));
        while let Some((index, (target, plan))) =
            queued.iter().enumerate().find_map(|(i, program)| {
                self.select_cross_rank_admission(state, program, now)
                    .map(|plan| (i, plan))
            })
        {
            if self.commit_admission(state, &queued[index], &target, plan, now) {
                changed = true;
                // A migrant changes the destination batch just like a local
                // resume. Restore local precedence before the next move.
                self.retry_local_heads(state, &target, &mut skipped, now);
            }
            queued.remove(index);
        }
        changed
    }

    fn retry_local_heads(
        &self,
        state: &mut ProgramSchedulerState,
        target: &str,
        skipped: &mut HashMap<String, Vec<ProgramRef>>,
        now: Instant,
    ) {
        let Some(earlier) = skipped.get_mut(target) else {
            return;
        };
        // The plan checks the live queue head and Paused state, so a head
        // already migrated or admitted in this cycle cannot run twice.
        while let Some((index, plan)) = earlier.iter().enumerate().find_map(|(index, head)| {
            self.rank_admission_plan(state, head, target, now)
                .map(|plan| (index, plan))
        }) {
            self.commit_admission(state, &earlier.remove(index), target, plan, now);
        }
    }

    fn local_resume_order(&self, state: &ProgramSchedulerState, now: Instant) -> Vec<ProgramRef> {
        let mut queued: Vec<_> = state.waiters.bound().cloned().collect();
        self.order_resume_candidates(state, &mut queued, now);
        queued
    }

    /// Cross-rank escape preserves force, priority and one-shot yield tiers,
    /// then uses FCFS independently of the configured local resume order.
    fn cross_rank_order(&self, state: &ProgramSchedulerState, now: Instant) -> Vec<ProgramRef> {
        let mut queued: Vec<_> = state
            .waiters
            .bound()
            .filter(|p| state.runtime.scheduled(p).last_pause_reason.is_some())
            .cloned()
            .collect();
        self.order_cross_rank_candidates(state, &mut queued, now);
        queued
    }

    fn select_cross_rank_admission(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        now: Instant,
    ) -> Option<(String, RankAdmissionPlan)> {
        let decision = state.runtime.decision(program)?;
        decision.last_pause_reason?;
        let source_target = decision.last_target.as_deref()?;
        if !self.head_within_timeout(state, program, now)
            || !self.source_has_resume_pressure(state, program, now)
        {
            return None;
        }
        let targets = state.model_targets.get(program.model_pool())?;
        targets
            .iter()
            .filter(|target| target.as_str() != source_target)
            .filter(|target| self.cross_rank_candidate_is_mature(state, program, target, now))
            .filter(|target| self.destination_has_context_headroom(state, program, target, now))
            .filter_map(|target| {
                self.rank_admission_plan(state, program, target, now)
                    .map(|plan| (target, plan))
            })
            .min_by(|(left_id, left), (right_id, right)| {
                let waiting = |target_id: &str| {
                    state
                        .observations
                        .get(target_id)
                        .filter(|observation| self.observation_is_fresh(observation, now))
                        .and_then(|observation| observation.waiting_requests)
                        .unwrap_or(0)
                };
                let pressure = |target_id: &str, plan: &RankAdmissionPlan| {
                    plan.capacity_tokens.map_or_else(
                        || {
                            (self.active_program_count(state, target_id) + 1) as f64
                                / self.config.max_active_programs_per_target.max(1) as f64
                        },
                        |capacity| {
                            (plan.used_tokens + plan.required_tokens + plan.reserve_tokens)
                                / capacity.max(1) as f64
                        },
                    )
                };
                waiting(left_id)
                    .cmp(&waiting(right_id))
                    .then_with(|| pressure(left_id, left).total_cmp(&pressure(right_id, right)))
                    .then_with(|| {
                        self.active_program_count(state, left_id)
                            .cmp(&self.active_program_count(state, right_id))
                    })
                    .then_with(|| left_id.cmp(right_id))
            })
            .map(|(target, plan)| (target.clone(), plan))
    }

    fn cross_rank_candidate_is_mature(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        destination: &str,
        now: Instant,
    ) -> bool {
        let decision = state.runtime.scheduled(program);
        let Some(source) = decision.last_target.as_deref() else {
            return false;
        };
        let limit = self.config.progress_ttl.stats_window_size;
        let source_complete = state
            .rank_factors
            .get(source)
            .is_some_and(|factors| factors.request_window_complete(limit));
        let destination_complete = state
            .rank_factors
            .get(destination)
            .is_some_and(|factors| factors.request_window_complete(limit));
        let waited_for_observation = decision.wait.since.is_some_and(|queued_at| {
            now.saturating_duration_since(queued_at) >= self.config.metrics_interval
        });
        source_complete && destination_complete && waited_for_observation
    }

    fn source_has_resume_pressure(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        now: Instant,
    ) -> bool {
        let threshold = self.config.admission_waiting_request_threshold;
        if threshold == 0 {
            return true;
        }
        let Some(source) = state.runtime.scheduled(program).last_target.as_deref() else {
            return false;
        };
        let backend_waiting = state
            .observations
            .get(source)
            .filter(|observation| self.observation_is_fresh(observation, now))
            .and_then(|observation| observation.waiting_requests)
            .is_some_and(|waiting| waiting >= threshold);
        backend_waiting
            || state.waiters.group(program.model_pool()).any(|other| {
                if other == program || !self.head_within_timeout(state, other, now) {
                    return false;
                }
                let decision = state.runtime.scheduled(other);
                decision.last_target.as_deref() == Some(source)
                    && decision.wait.since.is_some_and(|queued_at| {
                        now.saturating_duration_since(queued_at) >= self.config.metrics_interval
                    })
                    && self.local_resume_cmp(state, other, program, now).is_lt()
            })
    }

    fn destination_has_context_headroom(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        destination: &str,
        now: Instant,
    ) -> bool {
        let Some(capacity) = self.config.progress_ttl.token_capacity else {
            return true;
        };
        let decision = state.runtime.scheduled(program);
        let Some(source) = decision.last_target.as_deref() else {
            return false;
        };
        let limit = capacity as f64 * self.config.progress_ttl.low_watermark_ratio;
        let destination_headroom = (limit - self.target_usage(state, destination, now)).max(0.0);
        let source_headroom = (limit - self.target_usage(state, source, now)).max(0.0);
        destination_headroom
            >= source_headroom
                + self.config.cross_rank_headroom_ratio * decision.budget.context.tokens() as f64
    }

    fn active_program_count(&self, state: &ProgramSchedulerState, target_id: &str) -> usize {
        state
            .runtime
            .views_in(ProgramState::Active)
            .filter(|program| program.placement == Some(target_id))
            .count()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::admission::scheduler_state::ProgramPauseReason;
    use crate::program_scheduling::ProgramScheduler;
    use crate::program_scheduling::{
        ProgramIdentity, ProgramResumeOrder, ProgramSchedulerConfig, ProgramTarget,
    };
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

    fn global(config: ProgramSchedulerConfig) -> ProgramScheduler {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            global_queue: true,
            metrics_interval: Duration::from_secs(1),
            queue_timeout: Duration::from_secs(10),
            ..config
        });
        scheduler.sync_targets(
            "model",
            &["src", "dst"].map(|id| ProgramTarget {
                id: id.to_owned(),
                base_url: id.to_owned(),
                dp_rank: None,
            }),
        );
        scheduler
    }

    fn queue(
        ledger: &Admission,
        state: &mut ProgramSchedulerState,
        name: &str,
        rank: &str,
        tokens: usize,
        at: Instant,
    ) -> ProgramRef {
        let id = identity(name);
        let context = crate::program_scheduling::ContextTokens::estimated(tokens);
        let h = state.runtime.retain_request(&id, context, None, at);
        let p = h.program().clone();
        ledger.ensure_decision_state(state, &id, p.clone(), context, at, Some(rank.into()));
        let decision = state.runtime.decision_mut(&p).unwrap();
        decision.last_pause_reason = Some(ProgramPauseReason::TtlExpired);
        decision.wait.since = Some(at);
        state.waiters.insert("model", &p);
        p
    }

    fn local_or_migrated(local_tokens: usize, expired: bool) -> String {
        let mut config = ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            admission_waiting_request_threshold: 0,
            ..Default::default()
        };
        config.progress_ttl.stats_window_size = 1;
        config.progress_ttl.token_capacity = Some(1000);
        config.progress_ttl.decode_buffer_tokens = 10;
        config.progress_ttl.low_watermark_ratio = 0.9;
        let scheduler = global(config);
        let ledger = scheduler.test_ledger();
        let mut state = ledger.state.lock();
        let start = Instant::now();
        let now = start + Duration::from_secs(10);
        let arrived = now - Duration::from_secs(2);
        for factors in state.rank_factors.values_mut() {
            factors.push_request(
                crate::program_scheduling::RequestSample {
                    prompt_tokens: 100,
                    completion_tokens: 10,
                    cached_prompt_tokens: 0,
                    context_growth_tokens: Some(0),
                    e2e_seconds: 1.0,
                    decode_seconds: None,
                    queue_seconds: 0.0,
                    rounds_since_ttl_pause: 1,
                    finished_at: start,
                },
                1,
            );
        }
        let busy = queue(ledger, &mut state, "busy", "src", 600, arrived);
        assert!(ledger.schedule_waiting(&mut state, arrived));
        assert_eq!(state.runtime.placement(&busy), Some("src"));
        let other = queue(ledger, &mut state, "other", "src", 100, arrived);
        let local = queue(
            ledger,
            &mut state,
            "local",
            "dst",
            local_tokens,
            if expired { start } else { arrived },
        );
        assert!(ledger.schedule_waiting(&mut state, now));
        let winners: Vec<_> = [other, local]
            .into_iter()
            .filter(|p| state.runtime.placement(p) == Some("dst"))
            .collect();
        assert_eq!(winners.len(), 1);
        winners[0].program_id().to_string()
    }

    #[test]
    fn feasible_local_head_precedes_a_migration() {
        assert_eq!(local_or_migrated(100, false), "local");
    }

    #[test]
    fn expired_local_head_does_not_block_a_migration() {
        assert_eq!(local_or_migrated(100, true), "other");
    }

    #[test]
    fn oversized_local_head_does_not_block_a_migration() {
        assert_eq!(local_or_migrated(1000, false), "other");
    }

    #[test]
    fn expired_head_stops_counting_as_migration_pressure() {
        let scheduler = global(ProgramSchedulerConfig {
            admission_waiting_request_threshold: 1,
            ..Default::default()
        });
        let ledger = scheduler.test_ledger();
        let mut state = ledger.state.lock();
        let start = Instant::now();
        queue(ledger, &mut state, "first", "src", 100, start);
        let next = queue(
            ledger,
            &mut state,
            "next",
            "src",
            100,
            start + Duration::from_secs(1),
        );
        assert!(ledger.source_has_resume_pressure(&state, &next, start + Duration::from_secs(9)));
        assert!(!ledger.source_has_resume_pressure(&state, &next, start + Duration::from_secs(10)));
    }

    #[test]
    fn new_program_remains_on_initial_binding_in_global_mode() {
        let scheduler = global(ProgramSchedulerConfig::default());
        let ledger = scheduler.test_ledger();
        let mut state = ledger.state.lock();
        let now = Instant::now();
        let p = queue(ledger, &mut state, "first", "src", 100, now);
        state.runtime.decision_mut(&p).unwrap().last_pause_reason = None;
        assert!(ledger.cross_rank_order(&state, now).is_empty());
        assert!(ledger
            .select_cross_rank_admission(&state, &p, now)
            .is_none());
        assert!(ledger.schedule_waiting(&mut state, now));
        assert_eq!(state.runtime.placement(&p), Some("src"));
    }

    fn check_resume_order(order: ProgramResumeOrder) {
        let scheduler = global(ProgramSchedulerConfig {
            resume_order: order,
            ..Default::default()
        });
        let ledger = scheduler.test_ledger();
        let mut state = ledger.state.lock();
        let start = Instant::now();
        let now = start + Duration::from_secs(10);
        let old = queue(
            ledger,
            &mut state,
            "old",
            "src",
            100,
            now - Duration::from_secs(2),
        );
        let recent = queue(
            ledger,
            &mut state,
            "recent",
            "src",
            100,
            now - Duration::from_secs(1),
        );
        state
            .runtime
            .decision_mut(&old)
            .unwrap()
            .last_request_finished_at = Some(start);
        state
            .runtime
            .decision_mut(&recent)
            .unwrap()
            .last_request_finished_at = Some(start + Duration::from_secs(5));
        let local = ledger.local_resume_order(&state, now);
        let cross = ledger.cross_rank_order(&state, now);
        assert_eq!(cross, [old, recent]);
        match order {
            ProgramResumeOrder::Mru => {
                assert_eq!(local, cross.into_iter().rev().collect::<Vec<_>>())
            }
            ProgramResumeOrder::Fcfs => assert_eq!(local, cross),
        }
    }

    #[test]
    fn cross_rank_order_is_fcfs_when_local_order_is_mru() {
        check_resume_order(ProgramResumeOrder::Mru);
    }

    #[test]
    fn cross_rank_order_remains_fcfs_when_local_order_is_fcfs() {
        check_resume_order(ProgramResumeOrder::Fcfs);
    }
}
