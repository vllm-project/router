#![cfg(all(feature = "cpu", feature = "ready"))]

use super::*;

fn delta(scheduler: &ProgramScheduler) -> f64 {
    scheduler.test_ledger().state.lock().observations["rank-0"].active_program_token_delta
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
