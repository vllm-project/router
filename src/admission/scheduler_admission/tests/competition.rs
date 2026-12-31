#![cfg(all(feature = "cpu", feature = "ready"))]

use super::*;

#[tokio::test(start_paused = true)]
async fn serial_successors_sleep_until_the_active_attempt_settles() {
    use futures::FutureExt;
    let mut scheduler = pd_scheduler(10_000);
    scheduler.test_ledger_mut().config.metrics_interval = Duration::from_secs(1);
    scheduler.test_ledger_mut().config.queue_timeout = Duration::from_secs(30);
    let register = || {
        scheduler
            .register(identity("pd"), 100.into(), None, None)
            .unwrap()
    };
    let first = register();
    let middle = register();
    let mut last = register();
    let active = scheduler.wait_dispatch(first, None).await.unwrap();
    drop(middle);
    let mut wake = Box::pin(last.wait_for_change());
    assert!(futures::poll!(&mut wake).is_pending());
    tokio::time::advance(Duration::from_secs(3)).await;
    assert!(futures::poll!(&mut wake).is_pending());
    scheduler.complete(&active, true, false, Some(100), None);
    wake.now_or_never()
        .expect("settlement signals the successor")
        .unwrap();
    let next = scheduler.wait_dispatch(last, None).await.unwrap();
    scheduler.complete(&next, true, true, None, None);
}

#[tokio::test]
async fn serial_successor_retries_on_replacement_without_a_periodic_tick() {
    for gap in [false, true] {
        let mut scheduler = pd_scheduler(1_000);
        let config = &mut scheduler.test_ledger_mut().config;
        config.metrics_interval = Duration::from_millis(40);
        config.queue_timeout = Duration::from_secs(2);
        config.force_resume_timeout = Duration::from_secs(3);
        let targets = [target()];
        let first = scheduler
            .acquire(identity("failover"), 100, &targets, None)
            .await
            .unwrap();
        let second = scheduler.acquire(identity("failover"), 110, &targets, None);
        tokio::pin!(second);
        assert!(futures::poll!(&mut second).is_pending());

        // The old attempt can no longer wake its serial successor, even
        // when discovery briefly reports an empty pool before recovery.
        if gap {
            scheduler.sync_targets("model", &[]);
        }
        let replacement = ProgramTarget {
            id: "rank-1".into(),
            base_url: "http://rank-1".into(),
            dp_rank: Some(1),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&replacement));
        assert!(futures::poll!(&mut second).is_pending());
        pd_observe(&scheduler, 0.0);
        scheduler.complete(&first, true, true, None, None);
        let next = tokio::time::timeout(Duration::from_secs(1), &mut second)
            .await
            .expect("replacement must not depend on another arrival or a tick")
            .unwrap();
        assert_eq!(next.program(), first.program());
        assert_eq!(next.target_id, replacement.id);
        assert_ne!(next.placement_epoch(), first.placement_epoch());
        scheduler.complete(&next, true, true, None, None);
    }
}

// Keep Decode fresh and drive the force timer while the head is waiting.
// A tick partway through the interval still sees the resource as busy.
async fn check_pd_fallback_after_tick(acting_ttl: bool) {
    let mut scheduler = pd_scheduler(1_000);
    let config = &mut scheduler.test_ledger_mut().config;
    config.metrics_interval = Duration::from_millis(300);
    config.force_resume_timeout = Duration::from_millis(20);
    config.queue_timeout = Duration::from_millis(540);
    config.max_active_programs_per_target = if acting_ttl { 1 } else { 2 };
    config.pd_prefill_permits = 1;
    config.pd_prefill_kv_high = 0.5;
    let targets = [target()];
    let first = scheduler
        .acquire(identity("first"), 100, &targets, None)
        .await
        .unwrap();
    if acting_ttl {
        scheduler.complete_with_pd_ttl(
            &first,
            true,
            false,
            Default::default(),
            None,
            Some(Duration::from_millis(230)),
        );
    } else {
        scheduler.observe_prefill_kv_usage(0.9);
    }
    let second = scheduler.acquire(identity("second"), 100, &targets, None);
    tokio::pin!(second);
    assert!(
        tokio::time::timeout(Duration::from_millis(140), &mut second)
            .await
            .is_err()
    );
    scheduler.tick();
    assert!(futures::poll!(&mut second).is_pending());
    if !acting_ttl {
        scheduler.observe_prefill_kv_usage(0.1);
    }
    let next = second
        .await
        .expect("the armed fallback must recheck current capacity before timeout");
    scheduler.complete(&next, true, true, None, None);
    if !acting_ttl {
        scheduler.complete(&first, true, true, None, None);
    }
}

#[tokio::test]
async fn relieving_prefill_pressure_wakes_unbound_heads_before_refresh() {
    let mut scheduler = pd_scheduler(1_000);
    let config = &mut scheduler.test_ledger_mut().config;
    config.capacity_first_binding = true;
    config.max_active_programs_per_target = 2;
    config.pd_prefill_permits = 1;
    config.pd_prefill_kv_high = 0.5;
    config.metrics_interval = Duration::from_secs(5);
    let first = scheduler
        .acquire(identity("first"), 100, &[target()], None)
        .await
        .unwrap();
    scheduler.observe_prefill_kv_usage(0.9);
    let second = register_turn(&scheduler, identity("second"), 100);
    assert!(second.binding_task().unwrap().is_none());
    scheduler.observe_prefill_kv_usage(0.1);
    assert!(futures::poll!(Box::pin(second.handle().notified())).is_ready());
    let next = scheduler.wait_dispatch(second, None).await.unwrap();
    scheduler.complete(&next, true, true, None, None);
    scheduler.complete(&first, true, true, None, None);
}

#[tokio::test]
async fn pd_fallback_after_tick_checks_prefill_pressure() {
    check_pd_fallback_after_tick(false).await;
}

#[tokio::test]
async fn pd_fallback_after_tick_checks_acting_expiry() {
    check_pd_fallback_after_tick(true).await;
}

#[tokio::test]
async fn pd_private_deadline_survives_a_delayed_poll_after_peer_cancellation() {
    let mut scheduler = pd_scheduler(1_000);
    let config = &mut scheduler.test_ledger_mut().config;
    config.metrics_interval = Duration::from_millis(300);
    config.queue_timeout = Duration::from_millis(540);
    config.force_resume_timeout = Duration::from_millis(400);
    config.max_active_programs_per_target = 2;
    config.pd_prefill_permits = 1;
    config.pd_prefill_kv_high = 0.5;
    let targets = [target()];
    let first = scheduler
        .acquire(identity("running"), 100, &targets, None)
        .await
        .unwrap();
    scheduler.observe_prefill_kv_usage(0.9);
    let mut cancelled = Box::pin(scheduler.acquire(identity("cancelled"), 100, &targets, None));
    let mut waiting = Box::pin(scheduler.acquire(identity("waiting"), 100, &targets, None));
    assert!(futures::poll!(&mut cancelled).is_pending());
    assert!(futures::poll!(&mut waiting).is_pending());
    // Only one head gets CPU at the first refresh. By the time the other
    // runs, its private promotion deadline has passed but it still has time.
    assert!(
        tokio::time::timeout(Duration::from_millis(340), &mut cancelled)
            .await
            .is_err()
    );
    drop(cancelled);
    scheduler.observe_prefill_kv_usage(0.1);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let next = waiting
        .await
        .expect("a peer cannot consume another head's retry");
    scheduler.complete(&next, true, true, None, None);
    scheduler.complete(&first, true, true, None, None);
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
async fn pd_private_deadline_takes_precedence_over_a_later_metrics_interval() {
    let mut scheduler = pd_scheduler(1_000);
    let config = &mut scheduler.test_ledger_mut().config;
    config.metrics_interval = Duration::from_secs(2);
    config.queue_timeout = Duration::from_secs(1);
    config.force_resume_timeout = Duration::from_millis(40);
    pd_observe(&scheduler, 1.0);
    let targets = [target()];
    let waiting = scheduler.acquire(identity("short"), 100, &targets, None);
    tokio::pin!(waiting);
    assert!(futures::poll!(&mut waiting).is_pending());
    pd_observe(&scheduler, 0.0);
    let next = waiting
        .await
        .expect("the force timer must recheck capacity before the next sample");
    scheduler.complete(&next, true, true, None, None);
}

#[tokio::test]
async fn batch_gain_reconsiders_skipped_heads_before_the_next_admission() {
    use futures::FutureExt;
    for (global_queue, migrate, capacity_first_binding, initial_waiting) in [
        (false, false, false, 1),
        (true, false, false, 1),
        (true, true, false, 1),
        (false, false, true, 1),
        (true, false, true, 1),
        (false, false, true, 0),
        (true, false, true, 0),
    ] {
        let mut config = ProgramSchedulerConfig {
            global_queue,
            capacity_first_binding,
            max_active_programs_per_target: 3,
            queue_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1_000);
        config.progress_ttl.stats_window_size = 1;
        let scheduler = ProgramScheduler::new(config);
        let request = |name: &str, priority: i64, output: usize, ttl: u64| {
            ProgramIdentity::from_request(
                None,
                Some(&json!({"vllm_xargs":{"agentic_context":{
                    "program_id":name, "priority":priority, "expected_output_length":output,
                    "kv_retention_ttl_seconds":ttl, "expected_resume":true
                }}})),
                Some("model"),
            )
            .unwrap()
            .unwrap()
        };
        // Keep First cold while Second and Third return to the same rank.
        if capacity_first_binding {
            for name in ["second", "third"] {
                let turn = scheduler
                    .acquire(request(name, 0, 10, 0), 30, &[target()], None)
                    .await
                    .unwrap();
                scheduler.complete(&turn, true, false, Some(30), Some(2.0));
            }
        }
        // One Acting Program uses 400 tokens. A 100-token growth sample
        // leaves a reserve of 300 for the first contender.
        for (prompt, cached, ttl) in [(200, 0, 0), (300, 200, 60)] {
            let turn = scheduler
                .acquire(request("owner", 0, 100, ttl), prompt, &[target()], None)
                .await
                .unwrap();
            scheduler.complete(
                &turn,
                true,
                false,
                ProgramUsageObservation {
                    prompt_tokens: Some(prompt),
                    cached_prompt_tokens: Some(cached),
                    completion_tokens: Some(0),
                },
                Some(2.0),
            );
        }

        let ledger = scheduler.test_ledger();
        let source = ProgramTarget {
            id: "rank-1".into(),
            base_url: "http://rank-1".into(),
            dp_rank: Some(1),
        };
        let home = if migrate { &source } else { &target() };
        let register = |name, priority, prompt: usize, output, rank: &ProgramTarget| {
            ledger
                .arrive(request(name, priority, output, 0), prompt.into(), None)
                .register((!capacity_first_binding).then(|| rank.id.clone()))
                .unwrap()
        };
        if migrate {
            // Give both visitors a paused history and mature the source rank.
            scheduler.sync_targets("model", &[target(), source.clone()]);
            for (name, priority) in [("second", 2), ("third", 1)] {
                let turn = scheduler
                    .wait_dispatch(register(name, priority, 30, 10, &source), None)
                    .await
                    .unwrap();
                scheduler.complete(&turn, true, false, Some(30), Some(2.0));
            }
        }
        let observe = |waiting| {
            let sample =
                |rank: &ProgramTarget, kv, running, waiting| crate::admission::BackendObservation {
                    target_id: rank.id.clone(),
                    base_url: rank.base_url.clone(),
                    dp_rank: rank.dp_rank,
                    kv_cache_usage: Some(kv),
                    running_requests: Some(running),
                    waiting_requests: Some(waiting),
                    observed_at: Instant::now(),
                };
            let mut targets = vec![target()];
            let mut samples = vec![sample(&target(), 0.0, 0, waiting)];
            if migrate {
                targets.push(source.clone());
                samples.push(sample(&source, 0.7, 1, 1));
            }
            scheduler.apply_observations(scheduler.begin_observation(&targets), samples);
        };
        observe(initial_waiting);
        let mut first = register("first", 3, 220, 100, &target());
        if initial_waiting == 0 {
            assert!(first.binding_task().unwrap().is_none());
        }
        // With no backend queue, Second unlocks a cold scorer without another scrape.
        let mut wake = Box::pin(first.wait_for_change());
        if initial_waiting == 0 {
            assert!(futures::poll!(&mut wake).is_pending());
        }
        let second = register("second", 2, 30, 10, home);
        if initial_waiting == 0 {
            wake.now_or_never().expect("skipped head asleep").unwrap();
        } else {
            drop(wake);
        }
        let third = register("third", 1, 30, 10, home);
        observe(0);
        // Migrants must have waited for at least one observation interval.
        let mut state = ledger.state.lock();
        ledger.schedule_waiting(&mut state, Instant::now() + ledger.config.metrics_interval);

        if capacity_first_binding {
            // Both returns are admitted by the existing resume queue. A new
            // Program cannot preempt either through a speculative KV score.
            for turn in [&second, &third] {
                assert_eq!(
                    state.runtime.placement(turn.handle().program()),
                    Some("rank-0")
                );
            }
            drop(state);
            assert!(first.binding_task().unwrap().is_none());
            continue;
        }

        if migrate {
            // A waiting local Program protects the destination from a migrant,
            // even if that local Program cannot yet clear its growth reserve.
            for turn in [&first, &second, &third] {
                assert_eq!(state.runtime.placement(turn.handle().program()), None);
            }
            continue;
        }

        // First needs 320 and cannot initially fit the reserve. Second
        // needs only 40. With a running batch, First now qualifies for
        // the last seat through batch gain, ahead of Third.
        let status =
            |turn: &WaitingTurn<'_>| state.runtime.state(turn.handle().program()).unwrap().0;
        assert_eq!(
            state.runtime.placement(second.handle().program()),
            Some("rank-0"),
            "global_queue={global_queue}, migrate={migrate}"
        );
        assert_eq!(
            status(&first),
            ProgramState::Active,
            "global_queue={global_queue}, migrate={migrate}"
        );
        assert_eq!(status(&third), ProgramState::Paused);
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
        .register(identity("live"), ContextTokens::estimated(100), None, None)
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
        scheduler.wait_dispatch(expired, None).await,
        Err(ScheduleError::QueueTimeout)
    ));
    let dispatch = scheduler.wait_dispatch(live, None).await.unwrap();
    scheduler.complete(&dispatch, true, true, None, None);
    assert_eq!(ledger.state.lock().runtime.retained_request_count(), 0);
}
