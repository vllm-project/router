//! Live backend headroom expressed in vLLM reference-token units.
//! This is not an exact candidate-specific admission oracle for **hybrid** models.
use super::scheduler_state::ProgramSchedulerState;
use super::{Admission, ProgramState, ProgramStatus};
use std::time::Instant;

/// Whether a target has a token limit, rather than whether it can admit now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetTokenCapacity {
    Unrestricted,
    Unknown,
    Limited(usize),
}

impl TargetTokenCapacity {
    pub(super) fn limit(self) -> Option<usize> {
        match self {
            Self::Limited(tokens) => Some(tokens),
            Self::Unrestricted | Self::Unknown => None,
        }
    }
}

impl Admission {
    pub(super) fn target_capacity_state(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        now: Instant,
    ) -> TargetTokenCapacity {
        match self.target_capacity(state, target, now) {
            Some(tokens) => TargetTokenCapacity::Limited(tokens),
            None if self.config.dynamic_token_capacity => TargetTokenCapacity::Unknown,
            None => TargetTokenCapacity::Unrestricted,
        }
    }

    pub(super) fn dynamic_headroom(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        now: Instant,
    ) -> Option<f64> {
        self.target_capacity(state, target, now)
            .map(|capacity| (capacity as f64 - self.target_usage(state, target, now)).max(0.0))
    }

    /// None retains legacy count-only behavior only when dynamic mode is disabled.
    pub(super) fn target_capacity(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        now: Instant,
    ) -> Option<usize> {
        if self.uses_tao_admission() {
            return self.tao_token_capacity(state, target, now);
        }
        if !self.config.dynamic_token_capacity {
            return self.config.progress_ttl.token_capacity;
        }
        let observation = state.observations.get(target)?;
        if !self.observation_is_fresh(observation, now) {
            return None;
        }
        observation
            .backend_available_tokens
            .map(|available| {
                // Physical usage already reflects idle Acting cache. Keep the full
                // logical ledger for policy scoring, but reserve execution capacity
                // only for programs with pending/in-flight model work. Backend
                // waiters must retain that reservation across metrics scrapes.
                let ledger = self.ledger_usage(state, target);
                let physical_limit = ledger + available - observation.admitted_token_debits;
                let limit = observation.backend_usable_token_capacity.map_or(
                    physical_limit,
                    |total| {
                        physical_limit
                            .min(ledger + total as f64 - self.reasoning_reservations(state, target))
                    },
                );
                limit.max(0.0).floor() as usize
            })
    }

    pub(super) fn capacity_ready(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        now: Instant,
    ) -> bool {
        self.target_capacity_state(state, target, now) != TargetTokenCapacity::Unknown
    }

    pub(super) fn reasoning_reservations(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
    ) -> f64 {
        state
            .runtime
            .iter_views()
            .filter(|v| v.state == ProgramState::Active && v.placement == Some(target))
            .filter(|v| {
                v.status == ProgramStatus::Reasoning
                    || v.waiting_requests > 0
                    || v.in_flight_requests > 0
            })
            .filter_map(|v| state.decisions.get(v.reference))
            .map(|d| d.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
            .sum()
    }

    /// An idle placement may retain affinity but cannot bypass execution capacity
    /// when a new turn arrives. Called after retention/size update, before dispatch.
    pub(super) fn recheck_idle_execution_capacity(
        &self,
        state: &mut ProgramSchedulerState,
        program: &super::ProgramRef,
        previous_tokens: f64,
        now: Instant,
    ) {
        if self.uses_tao_admission() {
            return;
        }
        if !self.config.dynamic_token_capacity || self.config.binding_only {
            return;
        }
        let Some(v) = state.runtime.view(program) else {
            return;
        };
        if v.state != ProgramState::Active || v.in_flight_requests > 0 {
            return;
        }
        let Some(target) = v.placement else {
            return;
        };
        let extra = (state.decisions[program]
            .private_tokens(self.config.progress_ttl.decode_buffer_tokens)
            - previous_tokens)
            .max(0.0);
        let fits = state.observations.get(&target).is_some_and(|o| {
            self.observation_is_fresh(o, now)
                && o.backend_available_tokens
                    .is_some_and(|available| extra <= (available - o.admitted_token_debits).max(0.0))
                && o.backend_usable_token_capacity
                    .is_some_and(|total| self.reasoning_reservations(state, &target) <= total as f64)
        });
        if !fits {
            self.pause_idle(
                state,
                program,
                super::scheduler_state::ProgramPauseReason::CapacityRepair,
                now,
            );
        }
    }

    pub(super) fn ledger_usage(&self, state: &ProgramSchedulerState, target: &str) -> f64 {
        state
            .runtime
            .iter_views()
            .filter(|v| v.state == ProgramState::Active && v.placement == Some(target))
            .filter_map(|v| state.decisions.get(v.reference))
            .map(|d| d.private_tokens(self.config.progress_ttl.decode_buffer_tokens))
            .sum()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::{
        BackendObservation, ProgramBindingStrategy, ProgramBindings, ProgramIdentity,
        ProgramResumeOrder, ProgramSchedulerConfig, ProgramTarget,
    };
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;
    use std::time::Duration;

    fn targets() -> Vec<ProgramTarget> {
        vec![ProgramTarget {
            id: "rank".into(),
            base_url: "http://worker".into(),
            dp_rank: None,
        }]
    }
    fn scheduler(order: ProgramResumeOrder) -> ProgramScheduler {
        let mut config = ProgramSchedulerConfig {
            dynamic_token_capacity: true,
            dp_capacity_quantum: 1, // Small exact-token test fixtures.
            resume_order: order,
            // Native MRU/FCFS use the same observed-headroom accounting.
            binding_strategy: ProgramBindingStrategy::ConsistentHash,
            ..Default::default()
        };
        config.progress_ttl.decode_buffer_tokens = 0;
        let s = ProgramScheduler::new(config);
        s.sync_targets("m", &targets());
        s
    }
    fn raw(target: &str, usage: f64) -> BackendObservation {
        BackendObservation {
            target_id: target.into(),
            base_url: "http://worker".into(),
            dp_rank: None,
            kv_cache_usage: Some(usage),
            token_capacity: Some(1000),
            num_gpu_blocks: Some(100),
            running_requests: Some(0),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }
    }
    fn observe(s: &ProgramScheduler, usage: f64) {
        s.apply_observations(s.begin_observation(&targets()), [raw("rank", usage)]);
    }
    fn enqueue(
        s: &ProgramScheduler,
        id: &str,
        tokens: usize,
    ) -> super::super::ProgramRequestHandle {
        let identity = ProgramIdentity::from_request(None,
            Some(&json!({"vllm_xargs":{"agentic_context":{"program_id":id,"expected_resume":true,"generation":0}}})),
            Some("m")).unwrap().unwrap();
        let mut state = s.test_ledger().state.lock();
        let now = Instant::now();
        let handle = state
            .runtime
            .retain_request(&identity, tokens, Some(id), now);
        s.ensure_decision_state(
            &mut state,
            &identity,
            handle.program().clone(),
            tokens,
            now,
            Some(id),
        );
        state
            .rank_queues
            .entry("rank".into())
            .or_default()
            .push_back(handle.program().clone());
        handle
    }

    #[test]
    fn cache_binding_distinguishes_unknown_dynamic_capacity_from_unrestricted() {
        for order in [ProgramResumeOrder::Mru, ProgramResumeOrder::Fcfs] {
            for stale in [false, true] {
                let mut s = scheduler(order);
                s.test_ledger_mut().config.binding_strategy = ProgramBindingStrategy::CacheAware;
                let mut ts = targets();
                ts.push(ProgramTarget {
                    id: "unknown".into(),
                    base_url: "http://unknown".into(),
                    dp_rank: None,
                });
                s.sync_targets("m", &ts);
                let identity = ProgramIdentity::from_request(
                    None,
                    Some(&json!({"vllm_xargs":{"agentic_context":{"program_id":"new"}}})),
                    Some("m"),
                )
                .unwrap()
                .unwrap();
                {
                    let mut st = s.test_ledger().state.lock();
                    st.runtime
                        .retain_request(&identity, 100, Some("new"), Instant::now());
                    let candidates = s.test_ledger().binding_candidates(&st, &identity, Instant::now());
                    assert_eq!(candidates.len(), 2);
                    assert!(candidates
                        .iter()
                        .all(|c| c.kv_pressure == 1.0 && !c.immediately_admissible));
                }
                if stale {
                    let mut o = raw("unknown", 0.0);
                    o.base_url = "http://unknown".into();
                    o.observed_at = Instant::now() - Duration::from_secs(4);
                    s.apply_observations(s.begin_observation(&ts), [o]);
                }
                s.apply_observations(s.begin_observation(&ts), [raw("rank", 1.0)]);
                {
                    let mut st = s.test_ledger().state.lock();
                    let candidates = s.test_ledger().binding_candidates(&st, &identity, Instant::now());
                    assert_eq!(candidates.len(), 1);
                    assert_eq!(candidates[0].target_id, "rank");
                    assert!(!candidates[0].immediately_admissible);
                    let mut bindings = ProgramBindings::new(ProgramBindingStrategy::CacheAware, 160);
                    assert_eq!(
                        bindings
                            .bind(&identity, &candidates, Some("new"))
                            .as_deref(),
                        Some("rank")
                    );
                    st.observations.clear();
                }
                s.test_ledger_mut().config.dynamic_token_capacity = false;
                s.test_ledger_mut().config.progress_ttl.token_capacity = None;
                let st = s.test_ledger().state.lock();
                let candidates = s.test_ledger().binding_candidates(&st, &identity, Instant::now());
                assert_eq!(candidates.len(), 2);
                assert!(candidates
                    .iter()
                    .all(|c| c.kv_pressure == 0.0 && c.immediately_admissible));
            }
        }
    }

    #[test]
    fn native_resume_orders_wait_for_backend_then_obey_changing_headroom() {
        for order in [ProgramResumeOrder::Mru, ProgramResumeOrder::Fcfs] {
            let s = scheduler(order);
            let a = enqueue(&s, "a", 300);
            let b = enqueue(&s, "b", 300);
            {
                let mut state = s.test_ledger().state.lock();
                assert!(!s.test_ledger().schedule_waiting(&mut state, Instant::now()));
            }
            observe(&s, 0.5); // floor(1000 * .5 * 99/100) = 495
            {
                let mut state = s.test_ledger().state.lock();
                assert!(s.test_ledger().schedule_waiting(&mut state, Instant::now()));
                assert_eq!(s.test_ledger().ledger_usage(&state, "rank"), 300.0);
                assert_eq!(
                    s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()),
                    Some(195.0)
                );
                assert!(!s.test_ledger().schedule_waiting(&mut state, Instant::now()));
            }
            observe(&s, 0.9); // only 98/99 equivalent tokens, not enough
            {
                let mut state = s.test_ledger().state.lock();
                assert!(!s.test_ledger().schedule_waiting(&mut state, Instant::now()));
                assert!(s.test_ledger().target_capacity(&state, "rank", Instant::now()).unwrap() < 400);
            }
            observe(&s, 0.0);
            {
                let mut state = s.test_ledger().state.lock();
                assert!(s.test_ledger().schedule_waiting(&mut state, Instant::now()));
                assert_eq!(s.test_ledger().ledger_usage(&state, "rank"), 600.0);
                for p in [a.program(), b.program()] {
                    assert_eq!(state.runtime.view(p).unwrap().state, ProgramState::Active);
                }
            }
        }
    }

    #[test]
    fn fresh_low_usage_does_not_readmit_reserved_backend_queue_capacity() {
        for order in [ProgramResumeOrder::Mru, ProgramResumeOrder::Fcfs] {
            let s = scheduler(order);
            let a = enqueue(&s, "a", 600);
            observe(&s, 0.0);
            {
                let mut state = s.test_ledger().state.lock();
                s.test_ledger().schedule_waiting(&mut state, Instant::now());
                assert_eq!(
                    state.runtime.view(a.program()).unwrap().state,
                    ProgramState::Active
                );
            }
            let b = enqueue(&s, "b", 600);
            // Backend has not allocated the admitted request's KV yet. Repeated
            // successful scrapes are not evidence that its reservation vanished.
            for _ in 0..3 {
                observe(&s, 0.0);
                let mut state = s.test_ledger().state.lock();
                s.test_ledger().schedule_waiting(&mut state, Instant::now());
                assert_eq!(
                    state.runtime.view(b.program()).unwrap().state,
                    ProgramState::Paused
                );
                assert!(s.test_ledger().ledger_usage(&state, "rank") <= 990.0);
                assert!(s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()).unwrap() <= 390.0);
            }
        }
    }

    #[test]
    fn idle_acting_context_does_not_consume_live_reasoning_reservation_twice() {
        for order in [ProgramResumeOrder::Mru, ProgramResumeOrder::Fcfs] {
            let s = scheduler(order);
            let a = enqueue(&s, "acting", 600);
            observe(&s, 0.0);
            s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
            let dispatch = s
                .test_ledger().state
                .lock()
                .runtime
                .admit_front(&a, "rank".to_string(), Instant::now())
                .unwrap();
            s.complete(
                &dispatch,
                true,
                false,
                super::super::ProgramUsageObservation::default(),
                None,
            );
            assert_eq!(
                s.test_ledger().state.lock().runtime.view(a.program()).unwrap().status,
                ProgramStatus::Acting
            );
            let b = enqueue(&s, "next", 600);
            // Idle does not mean physically free: full backend still blocks.
            observe(&s, 1.0);
            s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
            assert_eq!(
                s.test_ledger().state.lock().runtime.view(b.program()).unwrap().state,
                ProgramState::Paused
            );
            observe(&s, 0.0);
            {
                let mut state = s.test_ledger().state.lock();
                s.test_ledger().schedule_waiting(&mut state, Instant::now());
                assert_eq!(
                    state.runtime.view(b.program()).unwrap().state,
                    ProgramState::Active
                );
                assert_eq!(s.test_ledger().reasoning_reservations(&state, "rank"), 600.0);
            }
            // A subsequent turn of the old Active/Acting session must recheck
            // execution reservations, rather than directly forwarding 1200/990.
            let again = enqueue(&s, "acting", 600);
            let mut state = s.test_ledger().state.lock();
            s.test_ledger().recheck_idle_execution_capacity(&mut state, again.program(), 600.0, Instant::now());
            assert_eq!(
                state.runtime.view(again.program()).unwrap().state,
                ProgramState::Paused
            );
            assert_eq!(s.test_ledger().reasoning_reservations(&state, "rank"), 600.0);
        }
    }

    #[test]
    fn idle_return_growth_obeys_fresh_free_headroom() {
        for order in [ProgramResumeOrder::Mru, ProgramResumeOrder::Fcfs] {
            for (available, debits, expected) in [
                (0.0, 0.0, ProgramState::Paused),
                (99.0, 0.0, ProgramState::Paused),
                (100.0, 0.0, ProgramState::Active),
                (100.0, 1.0, ProgramState::Paused),
            ] {
                let s = scheduler(order);
                let first = enqueue(&s, "return", 600);
                observe(&s, 0.0);
                s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
                let dispatch = s
                    .test_ledger().state
                    .lock()
                    .runtime
                    .admit_front(&first, "rank".into(), Instant::now())
                    .unwrap();
                // Complete runtime state without running TTL/capacity repair, so
                // this test exercises the retained-return gate itself.
                assert!(s
                    .test_ledger().state
                    .lock()
                    .runtime
                    .complete_request(&dispatch, super::super::ProgramUsageObservation::default()));
                let again = enqueue(&s, "return", 700);
                let mut st = s.test_ledger().state.lock();
                assert_eq!(
                    st.runtime.view(again.program()).unwrap().state,
                    ProgramState::Active
                );
                let o = st.observations.get_mut("rank").unwrap();
                o.backend_available_tokens = Some(available);
                o.observed_at = Some(Instant::now());
                o.admitted_token_debits = debits;
                s.test_ledger().recheck_idle_execution_capacity(&mut st, again.program(), 600.0, Instant::now());
                assert_eq!(st.runtime.view(again.program()).unwrap().state, expected);
            }
        }
    }

    #[test]
    fn retained_active_turn_cannot_bypass_invalid_or_stale_usage() {
        for invalid in [true, false] {
            let s = scheduler(ProgramResumeOrder::Fcfs);
            let a = enqueue(&s, "a", 600);
            observe(&s, 0.0);
            s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
            if invalid {
                let mut observation = raw("rank", 0.0);
                observation.kv_cache_usage = None;
                s.apply_observations(s.begin_observation(&targets()), [observation]);
            }
            let now = if invalid {
                Instant::now()
            } else {
                Instant::now() + Duration::from_secs(60)
            };
            let mut state = s.test_ledger().state.lock();
            s.test_ledger().recheck_idle_execution_capacity(&mut state, a.program(), 600.0, now);
            assert_eq!(
                state.runtime.view(a.program()).unwrap().state,
                ProgramState::Paused
            );
        }
    }

    #[test]
    fn epoch_preserves_new_charges_and_does_not_credit_logical_releases() {
        let s = scheduler(ProgramResumeOrder::Fcfs);
        observe(&s, 0.0);
        {
            let mut state = s.test_ledger().state.lock();
            Admission::adjust_usage(&mut state, "rank", 100.0);
        }
        let epoch = s.begin_observation(&targets());
        {
            let mut state = s.test_ledger().state.lock();
            Admission::adjust_usage(&mut state, "rank", 200.0);
            Admission::adjust_usage(&mut state, "rank", -200.0);
        }
        s.apply_observations(epoch, [raw("rank", 0.0)]);
        let state = s.test_ledger().state.lock();
        assert_eq!(
            s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()),
            Some(790.0)
        );
    }

    #[test]
    fn missing_stale_invalid_and_full_observations_are_distinct_and_safe() {
        let s = scheduler(ProgramResumeOrder::Mru);
        let p = enqueue(&s, "forced", 1);
        observe(&s, 1.0);
        {
            let mut state = s.test_ledger().state.lock();
            state
                .decisions
                .get_mut(p.program())
                .unwrap()
                .force_resume_deadline = Some(Instant::now());
            assert_eq!(
                s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()),
                Some(0.0)
            );
            assert!(!s.test_ledger().schedule_waiting(&mut state, Instant::now())); // force never invents free KV
        }
        observe(&s, 0.0);
        {
            let mut state = s.test_ledger().state.lock();
            state
                .observations
                .get_mut("rank")
                .unwrap()
                .observed_at = Some(Instant::now() - Duration::from_secs(4));
            assert_eq!(s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()), None);
            assert!(!s.test_ledger().schedule_waiting(&mut state, Instant::now()));
        }
        let mut invalid = raw("rank", 0.0);
        invalid.token_capacity = None;
        s.apply_observations(s.begin_observation(&targets()), [invalid]);
        assert_eq!(
            s.test_ledger().dynamic_headroom(&s.test_ledger().state.lock(), "rank", Instant::now()),
            None
        );
        observe(&s, 0.0);
        assert!(s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now()));
    }

    #[test]
    fn overdraw_keeps_pressure_instead_of_inflating_capacity_to_current_usage() {
        let s = scheduler(ProgramResumeOrder::Fcfs);
        let _p = enqueue(&s, "active", 600);
        observe(&s, 0.0);
        let mut state = s.test_ledger().state.lock();
        assert!(s.test_ledger().schedule_waiting(&mut state, Instant::now()));
        assert_eq!(s.test_ledger().target_capacity(&state, "rank", Instant::now()), Some(990));
        Admission::adjust_usage(&mut state, "rank", 500.0);
        assert_eq!(
            s.test_ledger().dynamic_headroom(&state, "rank", Instant::now()),
            Some(0.0)
        );
        assert_eq!(s.test_ledger().target_capacity(&state, "rank", Instant::now()), Some(490));
        assert!(
            s.test_ledger().target_capacity(&state, "rank", Instant::now()).unwrap()
                < s.test_ledger().ledger_usage(&state, "rank") as usize
        );
    }

    #[test]
    fn independent_ranks_do_not_share_a_budget_or_static_override() {
        let s = scheduler(ProgramResumeOrder::Fcfs);
        let mut targets = targets();
        targets.push(ProgramTarget {
            id: "other".into(),
            base_url: "http://other".into(),
            dp_rank: Some(1),
        });
        s.sync_targets("m", &targets);
        let mut second = raw("other", 0.5);
        second.token_capacity = Some(2000);
        s.apply_observations(s.begin_observation(&targets), [raw("rank", 0.0), second]);
        let state = s.test_ledger().state.lock();
        assert_eq!(s.test_ledger().target_capacity(&state, "rank", Instant::now()), Some(990));
        assert_eq!(
            s.test_ledger().target_capacity(&state, "other", Instant::now()),
            Some(990)
        );
        assert_eq!(s.test_ledger().target_capacity(&state, "absent", Instant::now()), None);
    }

    #[test]
    fn stale_target_epoch_and_out_of_order_samples_cannot_restore_budget() {
        let s = scheduler(ProgramResumeOrder::Fcfs);
        let old = raw("rank", 0.0);
        observe(&s, 1.0);
        s.apply_observations(s.begin_observation(&targets()), [old]);
        assert_eq!(
            s.test_ledger().dynamic_headroom(&s.test_ledger().state.lock(), "rank", Instant::now()),
            Some(0.0)
        );
        let epoch = s.begin_observation(&targets());
        s.sync_targets("m", &[]);
        s.sync_targets("m", &targets());
        s.apply_observations(epoch, [raw("rank", 0.0)]);
        assert_eq!(
            s.test_ledger().dynamic_headroom(&s.test_ledger().state.lock(), "rank", Instant::now()),
            None
        );
    }
}
