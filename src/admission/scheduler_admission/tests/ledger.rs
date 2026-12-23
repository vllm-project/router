#![cfg(all(feature = "cpu", feature = "ready"))]

use super::*;

fn delta(scheduler: &ProgramScheduler) -> f64 {
    scheduler.test_ledger().state.lock().observations["rank-0"].active_program_token_delta
}

#[tokio::test]
async fn paused_fifo_reserves_successor_before_competing_admission() {
    for global_queue in [false, true] {
        let mut config = ProgramSchedulerConfig {
            global_queue,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1_000);
        config.progress_ttl.low_watermark_ratio = 1.0;
        let scheduler = ProgramScheduler::new(config);
        let blocker = scheduler
            .acquire(identity("blocker"), 800, &[target()], None)
            .await
            .unwrap();
        let front = scheduler.register(identity("p"), 100.into(), None).unwrap();
        let successor = scheduler.register(identity("p"), 600.into(), None).unwrap();
        let competitor = scheduler.register(identity("h"), 400.into(), None).unwrap();
        scheduler.complete(&blocker, true, true, None, None);
        assert_eq!(delta(&scheduler), 700.0);
        assert!(scheduler
            .test_ledger()
            .state
            .lock()
            .runtime
            .placement(competitor.handle().program())
            .is_none());
        let front = scheduler.wait_dispatch(front).await.unwrap();
        let successor = scheduler.wait_dispatch(successor).await.unwrap();
        assert_eq!(delta(&scheduler), 700.0);
        scheduler.complete(&front, true, false, Some(100), None);
        scheduler.complete(&successor, true, true, Some(600), None);
        let competitor = scheduler.wait_dispatch(competitor).await.unwrap();
        scheduler.complete(&competitor, true, true, None, None);
        assert_eq!(delta(&scheduler), 0.0);
    }
}

#[tokio::test]
async fn completion_and_dispatch_during_scrape_preserve_capacity() {
    for (first_prompt, next_prompt, sample_prompt) in
        [(1_000, 100, 100), (100, 200, 200), (100, 200, 100)]
    {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let rank = target();
        let first = scheduler
            .acquire(
                identity("p"),
                first_prompt,
                std::slice::from_ref(&rank),
                None,
            )
            .await
            .unwrap();
        let next = scheduler
            .register(identity("p"), ContextTokens::estimated(next_prompt), None)
            .unwrap();
        let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
        scheduler.complete(&first, true, false, Some(first_prompt), None);
        let next = scheduler.wait_dispatch(next).await.unwrap();
        scheduler.apply_observations(
            epoch,
            [crate::admission::BackendObservation {
                target_id: rank.id,
                base_url: rank.base_url,
                dp_rank: rank.dp_rank,
                kv_cache_usage: Some((sample_prompt + 100) as f64 / 10_000.0),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let ledger = scheduler.test_ledger();
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            (next_prompt + 100) as f64
        );
        scheduler.complete(&next, true, true, Some(next_prompt), None);
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            0.0
        );
    }
}

#[tokio::test]
async fn scrape_keeps_new_pending_growth_when_a_smaller_head_replaces_live_tokens() {
    for tail_prompt in [1_000, 1_200] {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let rank = target();
        let first = scheduler
            .acquire(identity("p"), 1_000, std::slice::from_ref(&rank), None)
            .await
            .unwrap();
        let next = scheduler.register(identity("p"), 100.into(), None).unwrap();
        let tail = scheduler
            .register(identity("p"), ContextTokens::estimated(tail_prompt), None)
            .unwrap();
        let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
        scheduler.complete(&first, true, false, Some(1_000), None);
        let next = scheduler.wait_dispatch(next).await.unwrap();
        scheduler.apply_observations(
            epoch,
            [crate::admission::BackendObservation {
                target_id: rank.id,
                base_url: rank.base_url,
                dp_rank: rank.dp_rank,
                kv_cache_usage: Some(0.02),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let ledger = scheduler.test_ledger();
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            (tail_prompt + 100) as f64
        );
        let tail = scheduler.wait_dispatch(tail).await.unwrap();
        scheduler.complete(&next, true, false, Some(100), None);
        scheduler.complete(&tail, true, true, Some(tail_prompt), None);
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            0.0
        );
    }
}

#[tokio::test]
async fn retained_regular_return_keeps_legacy_history_until_confirmed_shrink() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    let first = scheduler
        .acquire(retained_identity("p"), 5_000, &[target()], None)
        .await
        .unwrap();
    scheduler.complete(&first, true, false, Some(5_000), None);
    assert_eq!(delta(&scheduler), 5_100.0);
    let second = scheduler
        .register(retained_identity("p"), 100.into(), None)
        .unwrap();
    assert_eq!(delta(&scheduler), 5_100.0);
    let second = scheduler.wait_dispatch(second).await.unwrap();
    scheduler.complete(&second, true, false, Some(100), None);
    assert_eq!(delta(&scheduler), 5_100.0);
    let third = scheduler
        .acquire(retained_identity("p"), 100, &[target()], None)
        .await
        .unwrap();
    scheduler.complete(&third, true, true, Some(100), None);
    assert_eq!(delta(&scheduler), 0.0);
}

#[tokio::test]
async fn regular_overlap_reserves_growth_before_competing_admission() {
    for observed in [false, true] {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        config.progress_ttl.low_watermark_ratio = 0.9;
        let scheduler = ProgramScheduler::new(config);
        let first = scheduler
            .acquire(
                identity_with_expected_output("p", 900),
                100,
                &[target()],
                None,
            )
            .await
            .unwrap();
        let ledger = scheduler.test_ledger();
        if observed {
            let mut state = ledger.state.lock();
            let rank = state.observations.get_mut("rank-0").unwrap();
            rank.estimated_active_program_tokens = Some(0.0);
            rank.observed_at = Some(Instant::now());
        }
        assert_eq!(delta(&scheduler), 1_000.0);
        let second = scheduler
            .register(identity_with_expected_output("p", 10), 2_000.into(), None)
            .unwrap();
        let competitor = scheduler
            .register(identity("h"), 7_900.into(), None)
            .unwrap();
        let second = scheduler.wait_dispatch(second).await.unwrap();
        assert_eq!(delta(&scheduler), 2_900.0);
        assert!(ledger
            .state
            .lock()
            .runtime
            .placement(competitor.handle().program())
            .is_none());
        scheduler.complete(&second, true, false, Some(2_000), None);
        scheduler.complete(&first, true, true, Some(100), None);
        let next = scheduler.wait_dispatch(competitor).await.unwrap();
        assert_eq!(delta(&scheduler), 8_000.0);
        scheduler.complete(&next, true, true, None, None);
        assert_eq!(delta(&scheduler), 0.0);
    }
}

#[tokio::test]
async fn marked_overlap_releases_only_the_placement_charge() {
    for terminate in [false, true] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let first = scheduler
            .acquire(identity("marked"), 100, &[target()], None)
            .await
            .unwrap();
        assert_eq!(delta(&scheduler), 200.0);
        let second = scheduler
            .register(identity("marked"), 200.into(), None)
            .unwrap();
        scheduler
            .test_ledger()
            .state
            .lock()
            .runtime
            .decision_mut(first.program())
            .unwrap()
            .pause_when_idle = true;
        let second = scheduler.wait_dispatch(second).await.unwrap();
        scheduler.complete(&first, true, false, Some(100), None);
        scheduler.complete(&second, true, terminate, Some(200), None);
        assert_eq!(delta(&scheduler), 0.0);
    }
}

#[tokio::test]
async fn compacted_regular_return_retires_its_actual_charge_on_a_shared_rank() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    scheduler.sync_targets("other", &[target()]);
    let first = scheduler
        .acquire(identity("returning"), 1_000, &[target()], None)
        .await
        .unwrap();
    scheduler.complete(&first, false, false, None, None);
    assert_eq!(delta(&scheduler), 0.0);
    let second = scheduler
        .acquire(identity("returning"), 100, &[target()], None)
        .await
        .unwrap();
    assert_eq!(delta(&scheduler), 200.0);
    let overlap = scheduler
        .register(identity("returning"), 300.into(), None)
        .unwrap();
    assert_eq!(delta(&scheduler), 400.0);
    drop(overlap);
    assert_eq!(delta(&scheduler), 200.0);
    scheduler.sync_targets("model", &[]);
    assert_eq!(delta(&scheduler), 0.0);
    scheduler.complete(&second, true, true, Some(100), None);
    assert_eq!(delta(&scheduler), 0.0);
}

#[tokio::test]
async fn scrape_claim_cannot_consume_another_programs_pending_growth() {
    for cancel_pending in [false, true] {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let rank = target();
        let a_first = scheduler
            .acquire(identity("a"), 100, std::slice::from_ref(&rank), None)
            .await
            .unwrap();
        let a_next = scheduler.register(identity("a"), 600.into(), None).unwrap();
        let b_first = scheduler
            .acquire(identity("b"), 100, std::slice::from_ref(&rank), None)
            .await
            .unwrap();
        let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
        let b_next = scheduler
            .acquire(identity("b"), 600, std::slice::from_ref(&rank), None)
            .await
            .unwrap();
        let a_next = if cancel_pending {
            drop(a_next);
            None
        } else {
            Some(a_next)
        };
        scheduler.apply_observations(
            epoch,
            [crate::admission::BackendObservation {
                target_id: rank.id,
                base_url: rank.base_url,
                dp_rank: rank.dp_rank,
                kv_cache_usage: Some(0.34),
                running_requests: Some(2),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let ledger = scheduler.test_ledger();
        let used = ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        let expected = if cancel_pending { 3_900.0 } else { 4_400.0 };
        assert!(
            (used - expected).abs() < 1e-6,
            "expected {expected}, got {used}"
        );
        drop(a_next);
        scheduler.complete(&a_first, true, true, None, None);
        scheduler.complete(&b_first, true, false, None, None);
        scheduler.complete(&b_next, true, true, None, None);
    }
}

#[tokio::test]
async fn scrape_claim_cannot_consume_cancelled_pending_growth_of_same_program() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let rank = target();
    let first = scheduler
        .acquire(identity("p"), 100, std::slice::from_ref(&rank), None)
        .await
        .unwrap();
    let pending = scheduler.register(identity("p"), 600.into(), None).unwrap();
    let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
    drop(pending);
    let replacement = scheduler
        .acquire(identity("p"), 600, std::slice::from_ref(&rank), None)
        .await
        .unwrap();
    scheduler.apply_observations(
        epoch,
        [crate::admission::BackendObservation {
            target_id: rank.id,
            base_url: rank.base_url,
            dp_rank: rank.dp_rank,
            kv_cache_usage: Some(0.32),
            running_requests: Some(1),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }],
    );
    let ledger = scheduler.test_ledger();
    assert_eq!(
        ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
        3_700.0
    );
    scheduler.complete(&first, true, false, None, None);
    scheduler.complete(&replacement, true, true, None, None);
}

#[tokio::test]
async fn cancelling_a_runnable_overlap_reprices_only_the_next_head() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    let first = scheduler
        .acquire(
            identity_with_expected_output("p", 400),
            100,
            &[target()],
            None,
        )
        .await
        .unwrap();
    let pending = scheduler
        .register(identity_with_expected_output("p", 10), 2_000.into(), None)
        .unwrap();
    let tail = scheduler
        .register(identity_with_expected_output("p", 900), 50.into(), None)
        .unwrap();
    assert_eq!(delta(&scheduler), 2_400.0);
    drop(pending);
    assert_eq!(delta(&scheduler), 1_000.0);
    drop(tail);
    assert_eq!(delta(&scheduler), 500.0);
    scheduler.complete(&first, true, true, None, None);
    assert_eq!(delta(&scheduler), 0.0);
}

#[tokio::test]
async fn an_observation_rebases_the_rank_without_forgetting_the_live_charge() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let first = scheduler
        .acquire(identity("p"), 100, &[target()], None)
        .await
        .unwrap();
    let pending = scheduler.register(identity("p"), 200.into(), None).unwrap();
    assert_eq!(delta(&scheduler), 300.0);
    pd_observe(&scheduler, 0.0);
    assert_eq!(delta(&scheduler), 0.0);
    drop(pending);
    assert_eq!(delta(&scheduler), -100.0);
    let ledger = scheduler.test_ledger();
    let used = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
    assert_eq!(used(), 200.0);
    scheduler.complete(&first, true, true, None, None);
    assert_eq!(delta(&scheduler), -300.0);
    assert_eq!(used(), 0.0);
}

#[tokio::test]
async fn a_running_backend_sample_cannot_erase_unclaimed_growth() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let first = scheduler
        .acquire(identity("p"), 100, &[target()], None)
        .await
        .unwrap();
    let pending = scheduler.register(identity("p"), 200.into(), None).unwrap();
    let rank = target();
    let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
    scheduler.apply_observations(
        epoch,
        [crate::admission::BackendObservation {
            target_id: rank.id,
            base_url: rank.base_url,
            dp_rank: rank.dp_rank,
            kv_cache_usage: Some(0.02),
            running_requests: Some(1),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }],
    );
    let ledger = scheduler.test_ledger();
    let used = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
    assert_eq!(used(), 300.0);
    let second = scheduler.wait_dispatch(pending).await.unwrap();
    assert_eq!(used(), 300.0);
    scheduler.complete(&first, true, false, None, None);
    scheduler.complete(&second, true, true, None, None);
    assert_eq!(used(), 0.0);
}

#[tokio::test]
async fn compacted_head_replacement_uses_the_successors_own_demand() {
    for (cancel_before_claim, prompt, output) in [(true, 300, 100), (false, 250, 150)] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let old = scheduler
            .acquire(identity("p"), 1_000, &[target()], None)
            .await
            .unwrap();
        scheduler.complete(&old, false, false, None, None);
        let head = scheduler.register(identity("p"), 100.into(), None).unwrap();
        assert_eq!(delta(&scheduler), 200.0);
        let tail = scheduler
            .register(
                identity_with_expected_output("p", output),
                prompt.into(),
                None,
            )
            .unwrap();
        assert_eq!(delta(&scheduler), 400.0);
        if cancel_before_claim {
            drop(head);
        } else {
            let dispatch = scheduler.wait_dispatch(head).await.unwrap();
            scheduler.complete(&dispatch, true, false, Some(100), None);
        }
        assert_eq!(delta(&scheduler), 400.0);
        let next = scheduler.wait_dispatch(tail).await.unwrap();
        assert_eq!(delta(&scheduler), 400.0);
        scheduler.complete(&next, true, true, None, None);
        assert_eq!(delta(&scheduler), 0.0);
    }
}

#[tokio::test]
async fn promoted_growth_becomes_claimed_only_when_its_head_dispatches() {
    for cancel_front in [false, true] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets("model", &[target()]);
        let front = scheduler.register(identity("p"), 100.into(), None).unwrap();
        let successor = scheduler.register(identity("p"), 600.into(), None).unwrap();
        let tail = scheduler.register(identity("p"), 300.into(), None).unwrap();
        let program = front.handle().program().clone();
        if cancel_front {
            drop(front);
        } else {
            let front = scheduler.wait_dispatch(front).await.unwrap();
            scheduler.complete(&front, true, false, Some(100), None);
        }
        let ledger = scheduler.test_ledger();
        let check = |live, unclaimed, claimed| {
            let state = ledger.state.lock();
            let charge = state.runtime.scheduled(&program).charge;
            assert_eq!(charge.live, live);
            assert_eq!(charge.unclaimed_head_growth, unclaimed);
            assert_eq!(state.observations["rank-0"].claimed_overlap_growth, claimed);
        };
        check(700.0, 500.0, 0.0);
        // Replacing the promoted head with a smaller request keeps only the
        // growth still reserved for the remaining, undispatched head.
        drop(successor);
        check(400.0, 200.0, 0.0);
        let tail = scheduler.wait_dispatch(tail).await.unwrap();
        check(400.0, 0.0, 200.0);
        scheduler.complete(&tail, true, true, None, None);
        assert_eq!(delta(&scheduler), 0.0);
    }
}

fn retained_identity(name: &str) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":name,"expected_resume":true,"kv_retention_ttl_seconds":10.0
        }}})),
        Some("model"),
    )
    .unwrap()
    .unwrap()
}

#[tokio::test]
async fn queued_successor_cannot_promise_pause_relief_during_repair() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(1_000);
    let scheduler = ProgramScheduler::new(config);
    let first = scheduler
        .acquire(identity("p"), 100, &[target()], None)
        .await
        .unwrap();
    let other = scheduler
        .acquire(retained_identity("other"), 200, &[target()], None)
        .await
        .unwrap();
    scheduler.complete(&other, true, false, Some(200), None);
    assert_eq!(delta(&scheduler), 500.0);
    let ledger = scheduler.test_ledger();
    ledger
        .state
        .lock()
        .runtime
        .decision_mut(first.program())
        .unwrap()
        .pause_when_idle = true;
    // P grows to 800. Only the other Program can free its 300 tokens.
    let queued = scheduler.register(identity("p"), 700.into(), None).unwrap();
    assert_eq!(
        ledger
            .state
            .lock()
            .runtime
            .scheduled(other.program())
            .last_pause_reason,
        Some(ProgramPauseReason::CapacityRepair)
    );
    assert_eq!(
        scheduler.diagnostics().ranks[0].future_pause_relief_tokens,
        0
    );
    assert_eq!(delta(&scheduler), 800.0);
    scheduler.complete(&first, true, false, Some(100), None);
    let next = scheduler.wait_dispatch(queued).await.unwrap();
    assert_eq!(delta(&scheduler), 800.0);
    scheduler.complete(&next, true, true, None, None);
}

#[tokio::test]
async fn queued_successor_does_not_suppress_a_segment_yield() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(1_000);
    config.progress_ttl.max_segment_rounds = 1;
    let scheduler = ProgramScheduler::new(config);
    let first = scheduler
        .acquire(identity("p"), 100, &[target()], None)
        .await
        .unwrap();
    let ending = scheduler
        .acquire(retained_identity("ending"), 300, &[target()], None)
        .await
        .unwrap();
    let pending = scheduler.register(identity("p"), 400.into(), None).unwrap();
    let ledger = scheduler.test_ledger();
    ledger
        .state
        .lock()
        .runtime
        .decision_mut(first.program())
        .unwrap()
        .pause_when_idle = true;
    let waiter = scheduler
        .register(identity("waiter"), 200.into(), None)
        .unwrap();
    assert!(ledger
        .state
        .lock()
        .runtime
        .placement(waiter.handle().program())
        .is_none());
    scheduler.complete(&ending, true, false, Some(300), None);
    assert_eq!(
        ledger
            .state
            .lock()
            .runtime
            .scheduled(ending.program())
            .last_pause_reason,
        Some(ProgramPauseReason::MaxSegmentYield)
    );
    assert!(ledger
        .state
        .lock()
        .runtime
        .placement(waiter.handle().program())
        .is_some());
    drop(waiter);
    drop(pending);
    scheduler.complete(&first, true, true, None, None);
}

#[tokio::test]
async fn claim_during_a_scrape_counts_overlap_growth_once() {
    // The scrape may see the new dispatch or still report only the first request.
    for (native, running) in [(0.03, 2), (0.02, 1)] {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let first = scheduler
            .acquire(identity("p"), 100, &[target()], None)
            .await
            .unwrap();
        let second = scheduler.register(identity("p"), 200.into(), None).unwrap();
        let rank = target();
        let epoch = scheduler.begin_observation(std::slice::from_ref(&rank));
        let second = scheduler.wait_dispatch(second).await.unwrap();
        let tail =
            (running == 1).then(|| scheduler.register(identity("p"), 350.into(), None).unwrap());
        scheduler.apply_observations(
            epoch,
            [crate::admission::BackendObservation {
                target_id: rank.id,
                base_url: rank.base_url,
                dp_rank: rank.dp_rank,
                kv_cache_usage: Some(native),
                running_requests: Some(running),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        let ledger = scheduler.test_ledger();
        let used = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        // Reconciliation must preserve growth reserved after the checkpoint.
        if let Some(tail) = tail {
            assert_eq!(used(), 450.0);
            drop(tail);
        }
        assert_eq!(used(), 300.0);
        scheduler.complete(&first, true, false, None, None);
        scheduler.complete(&second, true, true, None, None);
        assert_eq!(used(), 0.0);
    }
}
