//! Public compatibility and binding order without access to the ledger.
#![cfg(all(feature = "cpu", feature = "ready"))]

use serde_json::json;
use std::time::{Duration, Instant};
use vllm_router_rs::program_scheduling::{
    BackendObservation, BackendObservationProvider, ContextTokens, ProgramBindingCandidate,
    ProgramBindingStrategy, ProgramBindings, ProgramIdentity, ProgramScheduler,
    ProgramSchedulerConfig, ProgramTarget, VllmMetricsObservationProvider,
};

fn identity(pool: &str, name: &str) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":name, "expected_resume":true
        }}})),
        Some(pool),
    )
    .unwrap()
    .unwrap()
}

fn identity_with_output_budget(pool: &str, name: &str, output: usize) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":name, "expected_resume":true,
            "expected_output_length":output
        }}})),
        Some(pool),
    )
    .unwrap()
    .unwrap()
}

fn targets() -> [ProgramTarget; 2] {
    ["b", "a"].map(|name| ProgramTarget {
        id: name.into(),
        base_url: format!("http://{name}"),
        dp_rank: None,
    })
}

#[tokio::test]
async fn legacy_round_robin_still_advances_for_a_cancelled_waiter() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
        binding_strategy: ProgramBindingStrategy::ProgramRoundRobin,
        max_active_programs_per_target: 1,
        ..Default::default()
    });
    let ranks = targets();
    let acquire = |name| {
        scheduler.acquire(
            identity("model", name),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
    };
    let first = acquire("one").await.unwrap();
    let second = acquire("two").await.unwrap();
    assert_eq!(
        (first.target_id.as_str(), second.target_id.as_str()),
        ("a", "b")
    );
    let mut blocked = Box::pin(acquire("blocked"));
    assert!(futures::poll!(&mut blocked).is_pending());
    drop(blocked);
    for turn in [first, second] {
        scheduler.complete(&turn, true, true, Some(100), None);
    }
    let next = acquire("next").await.unwrap();
    assert_eq!(next.target_id, "b");
    scheduler.complete(&next, true, true, Some(100), None);
}

#[test]
fn standalone_bindings_keep_legacy_imports_and_model_scoped_cursors() {
    let mut bindings = ProgramBindings::new(ProgramBindingStrategy::ProgramRoundRobin, 160);
    let candidates = targets().map(|rank| ProgramBindingCandidate {
        target_id: rank.id,
        accounted_programs: 0,
        accounted_tokens: 0.0,
        capacity_tokens: None,
        kv_pressure: 0.0,
        immediately_admissible: true,
    });
    let id = identity("pool", "one");
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("a"));
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("a"));
    let other = identity("other", "one");
    assert_eq!(
        bindings.bind(&other, &candidates, None).as_deref(),
        Some("a")
    );
    assert_eq!(bindings.release(&id).as_deref(), Some("a"));
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("b"));
    assert_eq!(bindings.binding(&other), Some("a"));
}

#[tokio::test]
async fn overlapping_turns_advance_round_robin_once_per_program() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
        binding_strategy: ProgramBindingStrategy::ProgramRoundRobin,
        ..Default::default()
    });
    let targets = targets();
    let acquire = |name| {
        scheduler.acquire(
            identity("pool", name),
            ContextTokens::estimated(100),
            &targets,
            None,
        )
    };
    let (first, second) = tokio::join!(acquire("one"), acquire("one"));
    let first = first.unwrap();
    let second = second.unwrap();
    let next = acquire("two").await.unwrap();
    assert_eq!(first.target_id, "a");
    assert_eq!(second.target_id, "a");
    assert_eq!(next.target_id, "b");
    for turn in [first, second, next] {
        scheduler.complete(&turn, true, true, None, None);
    }
}

// Public-interface traces shared with the pre-policy-change R2 reference
// (fc683f0). Each assertion describes a caller-observable scheduling result.
fn legacy_identity(name: &str, retain: bool) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id": name, "expected_resume": true,
            "kv_retention_ttl_seconds": if retain { 10 } else { 0 },
            "expected_output_length": 100
        }}})),
        Some("pool"),
    )
    .unwrap()
    .unwrap()
}

fn usage(scheduler: &ProgramScheduler) -> usize {
    scheduler.diagnostics().ranks[0].router_estimated_used_tokens
}

#[tokio::test]
async fn deferred_pause_keeps_live_growth_charged_until_idle() {
    for global_queue in [false, true] {
        let mut config = ProgramSchedulerConfig {
            global_queue,
            capacity_first_binding: true,
            max_active_programs_per_target: 2,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1_000);
        config.progress_ttl.low_watermark_ratio = 0.9;
        config.progress_ttl.high_watermark_ratio = 0.95;
        config.progress_ttl.enable_batch_gain_admission = false;
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];
        let get = |name, prompt| {
            scheduler.acquire(
                legacy_identity(name, false),
                ContextTokens::estimated(prompt),
                &ranks,
                None,
            )
        };
        let first = get("p", 100).await.unwrap();
        let sample = |kv| {
            scheduler.apply_observations(
                scheduler.begin_observation(&ranks),
                [BackendObservation {
                    target_id: ranks[0].id.clone(),
                    base_url: ranks[0].base_url.clone(),
                    dp_rank: ranks[0].dp_rank,
                    kv_cache_usage: Some(kv),
                    running_requests: Some(1),
                    waiting_requests: Some(0),
                    observed_at: Instant::now(),
                }],
            )
        };
        sample(0.99);
        scheduler.tick();
        assert!(scheduler.diagnostics().ranks[0].programs[0].pause_when_idle);
        sample(0.2);
        let other = get("p", 700).await.unwrap();
        assert_eq!(usage(&scheduler), 800);
        let mut peer = Box::pin(get("peer", 400));
        assert!(futures::poll!(&mut peer).is_pending());
        scheduler.complete(&first, true, false, None, None);
        scheduler.complete(&other, true, true, None, None);
        scheduler.complete(&peer.await.unwrap(), true, true, None, None);
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn legacy_trace_paused_fifo_and_competing_program() {
    for global_queue in [false, true] {
        let mut config = ProgramSchedulerConfig {
            global_queue,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1_000);
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker", false),
                ContextTokens::estimated(800),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut front = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut successor = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(600),
            &ranks,
            None,
        ));
        let mut competitor = Box::pin(scheduler.acquire(
            legacy_identity("h", false),
            ContextTokens::estimated(400),
            &ranks,
            None,
        ));
        for future in [&mut front, &mut successor, &mut competitor] {
            assert!(futures::poll!(future).is_pending());
        }
        scheduler.complete(&blocker, true, true, None, None);
        assert_eq!(usage(&scheduler), 700);
        assert!(futures::poll!(&mut competitor).is_pending());
        let front = front.await.unwrap();
        let successor = successor.await.unwrap();
        assert_eq!(usage(&scheduler), 700);
        scheduler.complete(&front, true, false, Some(100), None);
        scheduler.complete(&successor, true, true, Some(600), None);
        let competitor = competitor.await.unwrap();
        scheduler.complete(&competitor, true, true, None, None);
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn legacy_trace_retained_return_and_scrape_promotion() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let first = scheduler
        .acquire(
            legacy_identity("retained", true),
            ContextTokens::estimated(5_000),
            &ranks,
            None,
        )
        .await
        .unwrap();
    scheduler.complete(&first, true, false, Some(5_000), None);
    assert_eq!(usage(&scheduler), 5_100);
    let second = scheduler
        .acquire(
            legacy_identity("retained", true),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
        .await
        .unwrap();
    assert_eq!(usage(&scheduler), 5_100);
    scheduler.complete(&second, true, false, Some(100), None);
    assert_eq!(usage(&scheduler), 5_100);
    let last = scheduler
        .acquire(
            legacy_identity("retained", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
        .await
        .unwrap();
    scheduler.complete(&last, true, true, Some(100), None);
    assert_eq!(usage(&scheduler), 0);

    for (first_prompt, next_prompt) in [(100, 200), (1_000, 100)] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            progress_ttl: vllm_router_rs::program_scheduling::ProgressTtlConfig {
                token_capacity: Some(10_000),
                ..Default::default()
            },
            ..Default::default()
        });
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut first = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(first_prompt),
            &ranks,
            None,
        ));
        let mut next = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(next_prompt),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut next).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        let first = first.await.unwrap();
        let epoch = scheduler.begin_observation(&ranks);
        // Complete the predecessor and dispatch the already-retained
        // successor during the same observation I/O.
        scheduler.complete(&first, true, false, Some(first_prompt), None);
        let next = next.await.unwrap();
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: ranks[0].id.clone(),
                base_url: ranks[0].base_url.clone(),
                dp_rank: ranks[0].dp_rank,
                kv_cache_usage: Some((next_prompt + 100) as f64 / 10_000.0),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        assert_eq!(usage(&scheduler), next_prompt + 100);
        scheduler.complete(&next, true, true, Some(next_prompt), None);
    }
}

#[tokio::test]
async fn legacy_trace_rebound_head_retries_without_external_tick() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
        max_active_programs_per_target: 1,
        metrics_interval: Duration::from_millis(20),
        queue_timeout: Duration::from_secs(5),
        force_resume_timeout: Duration::from_secs(3),
        ..Default::default()
    });
    let [original, replacement] = targets();
    let originals = [original];
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(100),
            &originals,
            None,
        )
        .await
        .unwrap();
    let mut next = Box::pin(scheduler.acquire(
        legacy_identity("next", false),
        ContextTokens::estimated(100),
        &originals,
        None,
    ));
    assert!(futures::poll!(&mut next).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    scheduler.sync_targets("pool", std::slice::from_ref(&replacement));
    let next = tokio::time::timeout(Duration::from_millis(250), next)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(next.target_id, replacement.id);
    scheduler.complete(&next, true, true, None, None);
}

// These two traces also run against the main merge base (badbc0c). The
// native sample is deliberately lagging and includes non-Program traffic.
#[tokio::test]
async fn main_trace_overlap_reserved_and_dispatched_after_checkpoint() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let first = scheduler
        .acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let epoch = scheduler.begin_observation(&ranks);
    let sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.32), // First turn (200) and native traffic (3,000).
        running_requests: Some(2),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    let next = scheduler
        .acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(2_000),
            &ranks,
            None,
        )
        .await
        .unwrap();
    scheduler.apply_observations(epoch, [sample]);
    assert_eq!(usage(&scheduler), 5_100);

    // The additional 1,900 tokens cannot disappear from the admission gate.
    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(5_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    drop(competitor);
    scheduler.complete(&first, true, false, Some(100), None);
    scheduler.complete(&next, true, true, Some(2_000), None);
}

#[tokio::test]
async fn main_trace_overlap_promoted_then_cancelled_after_checkpoint() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut first = Box::pin(scheduler.acquire(
        legacy_identity("p", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut first).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let epoch = scheduler.begin_observation(&ranks);

    let mut successor = Box::pin(scheduler.acquire(
        legacy_identity("p", false),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut successor).is_pending());
    let first = first.await.unwrap();
    let sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.1), // First turn (200) and native traffic (800).
        running_requests: Some(2),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    scheduler.complete(&first, true, false, Some(100), None);
    drop(successor);
    scheduler.apply_observations(epoch, [sample]);
    assert_eq!(usage(&scheduler), 800);

    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(9_200),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
}

#[tokio::test]
async fn main_trace_another_program_cannot_consume_cancelled_overlap() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut a_first = Box::pin(scheduler.acquire(
        legacy_identity("a", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut a_first).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let mut a_next = Box::pin(scheduler.acquire(
        legacy_identity("a", false),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut a_next).is_pending());
    let a_first = a_first.await.unwrap();
    let b_first = scheduler
        .acquire(
            legacy_identity("b", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let epoch = scheduler.begin_observation(&ranks);
    let sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.34), // A1 + B1 (400) and ordinary traffic (3,000).
        running_requests: Some(2),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    let b_next = scheduler
        .acquire(
            legacy_identity("b", false),
            ContextTokens::estimated(600),
            &ranks,
            None,
        )
        .await
        .unwrap();
    drop(a_next);
    scheduler.apply_observations(epoch, [sample]);
    assert_eq!(usage(&scheduler), 3_900);

    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(6_100),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    drop(competitor);
    scheduler.complete(&a_first, true, true, Some(100), None);
    scheduler.complete(&b_first, true, false, Some(100), None);
    scheduler.complete(&b_next, true, true, Some(600), None);
}

#[tokio::test]
async fn checkpoint_promoted_growth_survives_later_head_repricing() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(100_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let acquire = |prompt| {
        scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(prompt),
            &ranks,
            None,
        )
    };
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(99_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut first = Box::pin(acquire(100));
    let mut head = Box::pin(acquire(600));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut head).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    drop(first);

    // Keep main's historical demand stable during the scrape by cancelling
    // a larger tail before the checkpoint. R2 keeps the promoted head at 700.
    let mut history = Box::pin(acquire(1_000));
    assert!(futures::poll!(&mut history).is_pending());
    drop(history);
    let epoch = scheduler.begin_observation(&ranks);

    // Promote later growth, then release it again before the actual claim.
    let mut larger = Box::pin(acquire(1_000));
    assert!(futures::poll!(&mut larger).is_pending());
    drop(head);
    let mut replacement = Box::pin(acquire(600));
    assert!(futures::poll!(&mut replacement).is_pending());
    drop(larger);
    let replacement = replacement.await.unwrap();
    scheduler.apply_observations(
        epoch,
        [BackendObservation {
            target_id: ranks[0].id.clone(),
            base_url: ranks[0].base_url.clone(),
            dp_rank: ranks[0].dp_rank,
            kv_cache_usage: Some(0.1),
            running_requests: Some(2),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }],
    );
    assert_eq!(usage(&scheduler), 10_000);
    scheduler.complete(&replacement, true, true, Some(600), None);
}

#[tokio::test]
async fn checkpoint_pending_growth_returns_from_live_repricing() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(100_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let acquire = |prompt| {
        scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(prompt),
            &ranks,
            None,
        )
    };
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(99_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut a = Box::pin(acquire(100));
    let mut b = Box::pin(acquire(100));
    let mut c = Box::pin(acquire(100));
    let mut d = Box::pin(acquire(100));
    let mut next = Box::pin(acquire(600));
    assert!(futures::poll!(&mut a).is_pending());
    assert!(futures::poll!(&mut b).is_pending());
    assert!(futures::poll!(&mut c).is_pending());
    assert!(futures::poll!(&mut d).is_pending());
    assert!(futures::poll!(&mut next).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let a = a.await.unwrap();
    let b = b.await.unwrap();
    let c = c.await.unwrap();
    let d = d.await.unwrap();
    let epoch = scheduler.begin_observation(&ranks);

    // Live grows by 200 and then shrinks after two smaller observations.
    // The same pending request's charge moves 500 -> 300 -> 500 while the
    // total logical reservation remains 700 throughout the scrape.
    scheduler.complete(&a, true, false, Some(300), None);
    scheduler.complete(&b, true, false, Some(100), None);
    scheduler.complete(&c, true, false, Some(100), None);
    let next = next.await.unwrap();
    scheduler.apply_observations(
        epoch,
        [BackendObservation {
            target_id: ranks[0].id.clone(),
            base_url: ranks[0].base_url.clone(),
            dp_rank: ranks[0].dp_rank,
            kv_cache_usage: Some(0.1),
            running_requests: Some(2),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }],
    );
    assert_eq!(usage(&scheduler), 10_000);
    scheduler.complete(&d, true, false, Some(100), None);
    scheduler.complete(&next, true, true, Some(600), None);
}

#[tokio::test]
async fn checkpoint_pending_credit_remains_claimable_after_live_repricing() {
    let mut estimates = Vec::new();
    for (observed_prompt, finish_predecessor) in
        [(300, false), (600, false), (300, true), (600, true)]
    {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(100_000);
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];
        let acquire = |prompt| {
            scheduler.acquire(
                legacy_identity("p", false),
                ContextTokens::estimated(prompt),
                &ranks,
                None,
            )
        };
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker", false),
                ContextTokens::estimated(99_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut a = Box::pin(acquire(100));
        let mut b = Box::pin(acquire(100));
        let mut next = Box::pin(acquire(600));
        assert!(futures::poll!(&mut a).is_pending());
        assert!(futures::poll!(&mut b).is_pending());
        assert!(futures::poll!(&mut next).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        let a = a.await.unwrap();
        let b = b.await.unwrap();
        let epoch = scheduler.begin_observation(&ranks);

        // Part or all of R's 500 checkpoint tokens are reclassified into
        // live when A settles. Its charge is unchanged and the later native
        // sample includes R after it has actually claimed its dispatch.
        scheduler.complete(&a, true, false, Some(observed_prompt), None);
        if finish_predecessor {
            scheduler.complete(&b, true, false, Some(100), None);
        }
        let next = next.await.unwrap();
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: ranks[0].id.clone(),
                base_url: ranks[0].base_url.clone(),
                dp_rank: ranks[0].dp_rank,
                kv_cache_usage: Some(0.1),
                running_requests: Some(2),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        estimates.push(usage(&scheduler));
        if !finish_predecessor {
            scheduler.complete(&b, true, false, Some(100), None);
        }
        scheduler.complete(&next, true, true, Some(600), None);
    }
    assert_eq!(estimates, [10_000; 4]);
}

#[tokio::test]
async fn compacted_return_resets_shared_rank_ledger_on_removal() {
    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    let [rank, _] = targets();
    let ranks = [rank];
    scheduler.sync_targets("other", &ranks);
    let first = scheduler
        .acquire(
            legacy_identity("returning", false),
            ContextTokens::estimated(1_000),
            &ranks,
            None,
        )
        .await
        .unwrap();
    scheduler.complete(&first, false, false, None, None);
    let delta = || {
        scheduler.diagnostics().ranks[0]
            .active_program_token_delta_since_observation
            .unwrap()
    };
    assert_eq!(delta(), 0.0);
    let second = scheduler
        .acquire(
            legacy_identity("returning", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
        .await
        .unwrap();
    assert_eq!(delta(), 200.0);
    scheduler.sync_targets("pool", &[]);
    assert_eq!(delta(), 0.0);
    scheduler.complete(&second, true, true, Some(100), None);
    assert_eq!(delta(), 0.0);
}

#[tokio::test]
async fn shared_rank_removal_rebases_sample_before_admitting_other_programs() {
    for global_queue in [false, true] {
        let mut config = ProgramSchedulerConfig {
            global_queue,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];
        let removed = scheduler
            .acquire(
                identity("removed", "a"),
                ContextTokens::estimated(1_000),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let remaining = scheduler
            .acquire(
                identity("remaining", "b"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let sample = |kv_cache_usage, running_requests| BackendObservation {
            target_id: ranks[0].id.clone(),
            base_url: ranks[0].base_url.clone(),
            dp_rank: ranks[0].dp_rank,
            kv_cache_usage: Some(kv_cache_usage),
            running_requests: Some(running_requests),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        };
        let epoch = scheduler.begin_observation(&ranks);
        // Native occupancy covers both prompts, but not their output budgets.
        scheduler.apply_observations(epoch, [sample(0.11, 2)]);
        assert_eq!(usage(&scheduler), 1_100);

        let stale_epoch = scheduler.begin_observation(&ranks);
        scheduler.sync_targets("removed", &[]);
        assert_eq!(usage(&scheduler), 200);
        assert!(!scheduler.diagnostics().ranks[0].observation_fresh);
        scheduler.apply_observations(stale_epoch, [sample(0.11, 2)]);
        assert_eq!(usage(&scheduler), 200);

        let mut competitor = Box::pin(scheduler.acquire(
            identity("remaining", "competitor"),
            ContextTokens::estimated(9_850),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut competitor).is_pending());
        scheduler.complete(&removed, true, true, Some(1_000), None);
        assert_eq!(usage(&scheduler), 200);

        // A sample taken against the new membership can resume accounting.
        let epoch = scheduler.begin_observation(&ranks);
        scheduler.apply_observations(epoch, [sample(0.02, 1)]);
        assert_eq!(usage(&scheduler), 200);
        assert!(scheduler.diagnostics().ranks[0].observation_fresh);
        assert!(futures::poll!(&mut competitor).is_pending());

        scheduler.complete(&remaining, true, true, Some(100), None);
        let competitor = competitor.await.unwrap();
        assert_eq!(usage(&scheduler), 9_950);
        scheduler.complete(&competitor, true, true, Some(9_850), None);
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn shared_pd_rank_removal_requires_a_new_native_sample() {
    for pd_exclusive_capacity_accounting in [false, true] {
        let mut config = ProgramSchedulerConfig {
            pd_mode: true,
            pd_exclusive_capacity_accounting,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];
        scheduler.sync_targets("removed", &ranks);
        scheduler.sync_targets("remaining", &ranks);
        let sample = || BackendObservation {
            target_id: ranks[0].id.clone(),
            base_url: ranks[0].base_url.clone(),
            dp_rank: ranks[0].dp_rank,
            kv_cache_usage: Some(0.0),
            running_requests: Some(0),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        };
        scheduler.apply_observations(scheduler.begin_observation(&ranks), [sample()]);
        let removed = scheduler
            .acquire(
                identity("removed", "a"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let remaining = scheduler
            .acquire(
                identity("remaining", "b"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let stale_epoch = scheduler.begin_observation(&ranks);
        scheduler.sync_targets("removed", &[]);
        assert!(!scheduler.dispatch_is_current(&removed));
        assert!(scheduler.dispatch_is_current(&remaining));
        assert!(!scheduler.diagnostics().ranks[0].observation_fresh);

        let mut competitor = Box::pin(scheduler.acquire(
            identity("remaining", "competitor"),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut competitor).is_pending());
        scheduler.apply_observations(stale_epoch, [sample()]);
        scheduler.tick();
        assert!(futures::poll!(&mut competitor).is_pending());

        scheduler.apply_observations(scheduler.begin_observation(&ranks), [sample()]);
        scheduler.tick();
        let competitor = competitor.await.unwrap();
        assert!(scheduler.dispatch_is_current(&remaining));
        scheduler.complete(&removed, true, true, None, None);
        scheduler.complete(&remaining, true, true, None, None);
        scheduler.complete(&competitor, true, true, None, None);
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn overlapping_turns_with_different_budgets_keep_attempt_fences() {
    for finish_first in [false, true] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let [rank, _] = targets();
        let ranks = [rank];
        let turn = |output| identity_with_output_budget("pool", "overlap", output);
        let first = scheduler
            .acquire(turn(900), ContextTokens::estimated(100), &ranks, None)
            .await
            .unwrap();
        let second = scheduler
            .acquire(turn(10), ContextTokens::estimated(2_000), &ranks, None)
            .await
            .unwrap();
        assert_eq!(first.target_id, second.target_id);
        assert!(scheduler.dispatch_is_current(&first));
        assert!(scheduler.dispatch_is_current(&second));
        let (finished, live) = if finish_first {
            (&first, &second)
        } else {
            (&second, &first)
        };
        scheduler.complete(finished, true, false, None, None);
        assert!(!scheduler.dispatch_is_current(finished));
        assert!(scheduler.dispatch_is_current(live));
        let before_duplicate = usage(&scheduler);
        scheduler.complete(finished, true, true, Some(9_000), None);
        assert!(scheduler.dispatch_is_current(live));
        assert_eq!(usage(&scheduler), before_duplicate);
        scheduler.complete(live, true, true, None, None);
        assert!(!scheduler.dispatch_is_current(live));
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn settling_overlapping_turns_after_sample_preserves_other_program_usage() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let remaining = scheduler
        .acquire(
            legacy_identity("remaining", false),
            ContextTokens::estimated(400),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let turn = |output| {
        scheduler.acquire(
            identity_with_output_budget("pool", "overlap", output),
            ContextTokens::estimated(100),
            &ranks,
            None,
        )
    };
    let first = turn(900).await.unwrap();
    let second = turn(10).await.unwrap();

    // If the engine has not yet started the requests, the legacy sample
    // estimator uses their current private budgets (500 + 110).
    let epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(
        epoch,
        [BackendObservation {
            target_id: ranks[0].id.clone(),
            base_url: ranks[0].base_url.clone(),
            dp_rank: ranks[0].dp_rank,
            kv_cache_usage: Some(0.0),
            running_requests: Some(0),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        }],
    );
    assert_eq!(usage(&scheduler), 610);
    scheduler.complete(&first, true, false, Some(100), None);
    scheduler.complete(&second, true, true, Some(100), None);
    assert_eq!(usage(&scheduler), 500);

    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(9_500),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    scheduler.complete(&remaining, true, true, Some(400), None);
    let competitor = competitor.await.unwrap();
    assert_eq!(usage(&scheduler), 9_600);
    scheduler.complete(&competitor, true, true, Some(9_500), None);
    assert_eq!(usage(&scheduler), 0);
}

fn bounded_scheduler(global_queue: bool, capacity_first_binding: bool) -> ProgramScheduler {
    let mut config = ProgramSchedulerConfig {
        global_queue,
        capacity_first_binding,
        max_active_programs_per_target: 2,
        admission_waiting_request_threshold: 1,
        ..Default::default()
    };
    config.progress_ttl.token_capacity = Some(1_000);
    ProgramScheduler::new(config)
}

// Compare against a set of independent one-turn owners. With no samples,
// retention or shared prefixes, the sum of their budgets is the exact debit.
#[tokio::test]
async fn seeded_rank_ledger_matches_live_owners_after_every_event() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let [rank, _] = targets();
    let ranks = [rank];
    for seed in 0..10_000 {
        let mut rng = StdRng::seed_from_u64(seed);
        let scheduler = bounded_scheduler(seed & 1 != 0, seed & 2 != 0);
        let mut owners = Vec::new();
        let mut used = 0;
        for step in 0..12 {
            if !owners.is_empty() && (step >= 10 || rng.random_bool(0.4)) {
                let (turn, charge) = owners.swap_remove(rng.random_range(0..owners.len()));
                scheduler.complete(&turn, true, true, None, None);
                used -= charge;
                assert_eq!(usage(&scheduler), used, "release {seed}:{step}");
                // A late duplicate callback has no ownership left.
                scheduler.complete(&turn, true, true, None, None);
            } else if step < 10 {
                let prompt = rng.random_range(1..=9) * 100;
                let output = rng.random_range(1..=4) * 50;
                let charge = prompt + output;
                let mut arrival = Box::pin(scheduler.acquire(
                    identity_with_output_budget("pool", &step.to_string(), output),
                    ContextTokens::estimated(prompt),
                    &ranks,
                    None,
                ));
                let result = futures::poll!(&mut arrival);
                let fits = owners.len() < 2 && used + charge <= 1_000;
                assert_eq!(result.is_ready(), fits, "admit {seed}:{step}");
                if let std::task::Poll::Ready(turn) = result {
                    owners.push((turn.unwrap(), charge));
                    used += charge;
                }
                // A blocked arrival is cancelled on drop.
            }
            let view = scheduler.diagnostics();
            let rank = &view.ranks[0];
            assert_eq!(
                rank.router_estimated_used_tokens, used,
                "debit {seed}:{step}"
            );
            assert_eq!(
                rank.router_in_flight_requests,
                owners.len(),
                "live {seed}:{step}"
            );
            assert_eq!(rank.router_queued_requests, 0, "queue {seed}:{step}");
        }
        assert_eq!(used, 0, "drain {seed}");
    }
}

#[tokio::test]
async fn repeated_short_completions_cannot_release_a_live_prompt() {
    for global in [false, true] {
        let scheduler = bounded_scheduler(global, true);
        let [rank, _] = targets();
        let ranks = [rank];
        let turn = |name, prompt| {
            scheduler.acquire(
                identity_with_output_budget("pool", name, 100),
                ContextTokens::estimated(prompt),
                &ranks,
                None,
            )
        };
        let long = turn("p", 800).await.unwrap();
        for interleave in [false, true] {
            let other = if interleave {
                Some(turn("p", 800).await.unwrap())
            } else {
                None
            };
            for _ in 0..2 {
                let short = turn("p", 100).await.unwrap();
                scheduler.complete(&short, true, false, Some(100), None);
                assert_eq!(usage(&scheduler), 900);
                assert!(futures::poll!(Box::pin(turn("peer", 700))).is_pending());
            }
            if let Some(other) = other {
                scheduler.complete(&other, true, false, Some(800), None);
            }
        }
        scheduler.complete(&long, true, true, Some(800), None);
        assert_eq!(usage(&scheduler), 0);
    }
}
#[tokio::test]
async fn mixed_traffic_terminal_release_before_native_sample() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let program = scheduler
        .acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(1_000),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let epoch = scheduler.begin_observation(&ranks);

    // Program terminates after the checkpoint and before vLLM is scraped, so
    // the native sample already reflects only the 3,000 ordinary traffic tokens.
    scheduler.complete(&program, true, true, Some(1_000), None);
    let sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.30),
        running_requests: Some(1),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    scheduler.apply_observations(epoch, [sample]);
    assert_eq!(usage(&scheduler), 3_000);

    // Ordinary traffic (3,000) must not be undercounted to 1,900: a competitor
    // requiring 7,100 tokens (7,000 prompt + 100 output) must stay queued.
    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(7_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    drop(competitor);
}

#[tokio::test]
async fn mixed_traffic_overlap_reserved_at_checkpoint() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    // Use a blocker to queue both `first` and `overlap` in FIFO order so
    // `first` claims dispatch while `overlap` remains retained and undispatched
    // at `begin_observation`.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut first = Box::pin(scheduler.acquire(
        legacy_identity("p", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut overlap = Box::pin(scheduler.acquire(
        legacy_identity("p", false),
        ContextTokens::estimated(2_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut overlap).is_pending());
    scheduler.complete(&blocker, true, true, None, None);

    // Claim `first` (200) while leaving `overlap` (+1,900) undispatched in
    // RequestPool.
    let first = first.await.unwrap();
    let epoch = scheduler.begin_observation(&ranks);
    let sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.32), // First turn (200) + ordinary traffic (3,000).
        running_requests: Some(2),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    scheduler.apply_observations(epoch, [sample]);
    assert_eq!(usage(&scheduler), 5_100);

    // A competitor needing 5,000 (4,900 prompt + 100 output) must stay queued.
    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(4_900),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    drop(competitor);

    // Once `overlap` dispatches and a fresh observation (5,100 native) arrives,
    // usage must remain 5,100 (no double-counting to 7,000).
    let overlap = overlap.await.unwrap();
    let fresh_epoch = scheduler.begin_observation(&ranks);
    let fresh_sample = BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(0.51), // First (200) + overlap (1,900) + ordinary (3,000).
        running_requests: Some(3),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    scheduler.apply_observations(fresh_epoch, [fresh_sample]);
    assert_eq!(usage(&scheduler), 5_100);

    scheduler.complete(&first, true, false, Some(100), None);
    scheduler.complete(&overlap, true, true, Some(2_000), None);
}

#[tokio::test]
async fn mixed_traffic_undispatched_promoted_head() {
    for (ordinary_ratio, expected_usage) in [(0.02, 900), (0.30, 3_700)] {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        let scheduler = ProgramScheduler::new(config);
        let [rank, _] = targets();
        let ranks = [rank];

        let blocker = scheduler
            .acquire(
                legacy_identity("blocker", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut head = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut successor = Box::pin(scheduler.acquire(
            legacy_identity("p", false),
            ContextTokens::estimated(600),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut head).is_pending());
        assert!(futures::poll!(&mut successor).is_pending());
        scheduler.complete(&blocker, true, true, None, None);

        // Cancel the undispatched head so `successor` (700) is the promoted
        // undispatched head (`in_flight == 0, waiting == 1`).
        drop(head);

        let epoch = scheduler.begin_observation(&ranks);
        scheduler.apply_observations(
            epoch,
            [BackendObservation {
                target_id: ranks[0].id.clone(),
                base_url: ranks[0].base_url.clone(),
                dp_rank: ranks[0].dp_rank,
                kv_cache_usage: Some(ordinary_ratio),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        assert_eq!(usage(&scheduler), expected_usage);

        // Dispatch the promoted head and verify a fresh sample including it
        // does not double-count.
        let successor = successor.await.unwrap();
        let fresh_epoch = scheduler.begin_observation(&ranks);
        scheduler.apply_observations(
            fresh_epoch,
            [BackendObservation {
                target_id: ranks[0].id.clone(),
                base_url: ranks[0].base_url.clone(),
                dp_rank: ranks[0].dp_rank,
                kv_cache_usage: Some(expected_usage as f64 / 10_000.0),
                running_requests: Some(2),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        assert_eq!(usage(&scheduler), expected_usage);

        scheduler.complete(&successor, true, true, Some(600), None);
    }
}

#[tokio::test]
async fn mixed_traffic_single_release_disconnect_cancel_and_error_cleanup() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // 1. Drop an undispatched promoted head after observation -> zero leak.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-1", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut head = Box::pin(scheduler.acquire(
        legacy_identity("p-head", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut promoted = Box::pin(scheduler.acquire(
        legacy_identity("p-head", false),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut head).is_pending());
    assert!(futures::poll!(&mut promoted).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    drop(head);

    let epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(epoch, [sample(0.0, 0)]);
    assert_eq!(usage(&scheduler), 700);
    drop(promoted);
    assert_eq!(usage(&scheduler), 0);

    // 2. Drop a queued overlap successor while first turn is in flight, then
    //    complete first turn with an error -> zero leak.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-2", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut first = Box::pin(scheduler.acquire(
        legacy_identity("p-overlap", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut overlap = Box::pin(scheduler.acquire(
        legacy_identity("p-overlap", false),
        ContextTokens::estimated(2_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut overlap).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let first = first.await.unwrap();

    let epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(epoch, [sample(0.02, 1)]);
    assert_eq!(usage(&scheduler), 2_100);

    drop(overlap);
    scheduler.complete(&first, false, false, None, None);
    assert_eq!(usage(&scheduler), 0);

    // 3. Full-capacity competitor is admitted immediately and releases cleanly
    //    on terminal completion.
    let competitor = scheduler
        .acquire(
            legacy_identity("full-cap", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    assert_eq!(usage(&scheduler), 10_000);
    scheduler.complete(&competitor, true, true, Some(9_900), None);
    assert_eq!(usage(&scheduler), 0);
}

#[tokio::test]
async fn mixed_traffic_mid_observation_dispatch_and_cancel() {
    let make_scheduler = || {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(10_000);
        ProgramScheduler::new(config)
    };
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // 1. Promoted undispatched head (`in_flight == 0, waiting == 1`) claims
    //    dispatch after the backend sample is taken (`begin_observation` ->
    //    scrape -> `claim_dispatch` -> `apply_observations`). Pre-dispatch
    //    native sample must retain the 700-token reservation, and the next
    //    fresh observation must not double-count.
    {
        let scheduler = make_scheduler();
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker-head", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut head = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-head", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut promoted = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-head", false),
            ContextTokens::estimated(600),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut head).is_pending());
        assert!(futures::poll!(&mut promoted).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        drop(head);

        let epoch = scheduler.begin_observation(&ranks);
        // Pre-dispatch scrape only saw 200 tokens of ordinary traffic.
        let pre_dispatch_sample = sample(0.02, 1);
        let promoted = promoted.await.unwrap();
        scheduler.apply_observations(epoch, [pre_dispatch_sample]);
        assert_eq!(usage(&scheduler), 900);

        // Subsequent fresh observation includes both ordinary traffic (200) and
        // `promoted` (700) -> must stay 900 with zero double-counting.
        let fresh_epoch = scheduler.begin_observation(&ranks);
        scheduler.apply_observations(fresh_epoch, [sample(0.09, 2)]);
        assert_eq!(usage(&scheduler), 900);
        scheduler.complete(&promoted, true, true, Some(600), None);
    }

    // 2. Overlapping waiter (`in_flight == 1, waiting == 1`) claims dispatch
    //    after the backend sample is taken. Pre-dispatch native sample must
    //    retain the +1,900 undispatched reservation, and the next fresh
    //    observation must not double-count.
    {
        let scheduler = make_scheduler();
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker-overlap", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut first = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-overlap", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut overlap = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-overlap", false),
            ContextTokens::estimated(2_000),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut overlap).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        let first = first.await.unwrap();

        let epoch = scheduler.begin_observation(&ranks);
        // Pre-dispatch scrape saw `first` (200) + ordinary traffic (3,000) = 3,200.
        let pre_dispatch_sample = sample(0.32, 2);
        let overlap = overlap.await.unwrap();
        scheduler.apply_observations(epoch, [pre_dispatch_sample]);
        assert_eq!(usage(&scheduler), 5_100);

        // Subsequent fresh observation sees `first` (200) + `overlap` (1,900) +
        // ordinary traffic (3,000) = 5,100 -> must stay 5,100 with no double-count.
        let fresh_epoch = scheduler.begin_observation(&ranks);
        scheduler.apply_observations(fresh_epoch, [sample(0.51, 3)]);
        assert_eq!(usage(&scheduler), 5_100);
        scheduler.complete(&first, true, false, Some(100), None);
        scheduler.complete(&overlap, true, true, Some(2_000), None);
    }

    // 3. Cancellation during the async observation window (without dispatch)
    //    must still drop the undispatched reservation immediately to 0.
    {
        let scheduler = make_scheduler();
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker-cancel", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut first = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-cancel", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut overlap = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-cancel", false),
            ContextTokens::estimated(2_000),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut overlap).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        let first = first.await.unwrap();

        let epoch = scheduler.begin_observation(&ranks);
        let pre_cancel_sample = sample(0.32, 2);
        drop(overlap);
        scheduler.apply_observations(epoch, [pre_cancel_sample]);
        assert_eq!(usage(&scheduler), 3_200);
        scheduler.complete(&first, true, true, Some(100), None);
    }

    // 4. Undispatched promoted head (`in_flight == 0, waiting == 1`, 700 tokens)
    //    is cancelled *after* `raw.observed_at` (ordinary traffic = 3,000) and
    //    *before* `apply_observations`. Must not double-subtract into ordinary
    //    non-Program traffic (`3_000`, not `2_300`).
    {
        let scheduler = make_scheduler();
        let blocker = scheduler
            .acquire(
                legacy_identity("blocker-head-cancel", false),
                ContextTokens::estimated(9_900),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let mut head = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-head-cancel", false),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        let mut promoted = Box::pin(scheduler.acquire(
            legacy_identity("p-mid-head-cancel", false),
            ContextTokens::estimated(600),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut head).is_pending());
        assert!(futures::poll!(&mut promoted).is_pending());
        scheduler.complete(&blocker, true, true, None, None);
        drop(head);

        let epoch = scheduler.begin_observation(&ranks);
        // Pre-cancel scrape saw 3,000 tokens of ordinary traffic.
        let pre_cancel_sample = sample(0.30, 1);
        drop(promoted);
        scheduler.apply_observations(epoch, [pre_cancel_sample]);
        assert_eq!(usage(&scheduler), 3_000);
    }
}

#[tokio::test]
async fn mixed_traffic_post_sample_dispatch_completing_into_acting() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // Set up an Active + Reasoning Program with an undispatched promoted head
    // (`in_flight == 0, waiting == 1`) and a nonzero Acting TTL (`retain = true`).
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-acting", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut head = Box::pin(scheduler.acquire(
        legacy_identity("p-acting", true),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut promoted = Box::pin(scheduler.acquire(
        legacy_identity("p-acting", true),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut head).is_pending());
    assert!(futures::poll!(&mut promoted).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    drop(head);

    let epoch = scheduler.begin_observation(&ranks);
    // Backend scrapes 3,000 tokens of ordinary traffic before `promoted` dispatches.
    let pre_dispatch_sample = sample(0.30, 1);
    let promoted = promoted.await.unwrap();
    // `promoted` completes into Active + Acting (nonzero Acting TTL) before
    // `apply_observations` runs, without changing its 700-token reservation.
    scheduler.complete(&promoted, true, false, Some(600), None);
    scheduler.apply_observations(epoch, [pre_dispatch_sample]);
    assert_eq!(usage(&scheduler), 3_700);

    // The next fresh observation must count the Acting Program once via
    // `active_acting_private_tokens` without double-counting.
    let fresh_epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(fresh_epoch, [sample(0.30, 1)]);
    assert_eq!(usage(&scheduler), 3_700);
}

#[tokio::test]
async fn mixed_traffic_overlapping_in_flight_recomputes_dispatched_demand() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // Queue a large turn R1 (2,100), a smaller turn R2 (200), and a medium turn
    // R3 (1,600) for the same Program behind a capacity blocker.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-recompute", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut r1 = Box::pin(scheduler.acquire(
        legacy_identity("p-recompute", false),
        ContextTokens::estimated(2_000),
        &ranks,
        None,
    ));
    let mut r2 = Box::pin(scheduler.acquire(
        legacy_identity("p-recompute", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut r3 = Box::pin(scheduler.acquire(
        legacy_identity("p-recompute", false),
        ContextTokens::estimated(1_500),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut r1).is_pending());
    assert!(futures::poll!(&mut r2).is_pending());
    assert!(futures::poll!(&mut r3).is_pending());

    scheduler.complete(&blocker, true, true, None, None);
    // Dispatch both R1 (2,100) and R2 (200); keep R3 (1,600) queued in RequestPool.
    let r1 = r1.await.unwrap();
    let r2 = r2.await.unwrap();
    // Large turn R1 settles while smaller turn R2 remains in flight.
    scheduler.complete(&r1, true, false, Some(2_000), None);

    // Native scrape sees R2 (200) + ordinary traffic (3,000) = 3,200 (2 running).
    // Queued R3 (1,600) must contribute `1,600 - 200 = 1,400` undispatched tokens
    // rather than `0` from R1's settled 2,100-token reservation.
    let epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(epoch, [sample(0.32, 2)]);
    assert_eq!(usage(&scheduler), 4_600);

    let r3 = r3.await.unwrap();
    scheduler.complete(&r2, true, false, Some(100), None);
    scheduler.complete(&r3, true, true, Some(1_500), None);
    // Terminal release must only subtract the Program's 1,600-token accounted
    // contribution in the rebased observation (`4,600 - 1,600 = 3,000`), not
    // R1's 2,100-token high-water mark which would debit 500 tokens from
    // unrelated ordinary traffic.
    assert_eq!(usage(&scheduler), 3_000);

    // Ordinary traffic (3,000) must still protect capacity: a competitor
    // needing 7,100 tokens (7,000 prompt + 100 output) must stay queued.
    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor-recompute", false),
        ContextTokens::estimated(7_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut competitor).is_pending());
    drop(competitor);

    let fresh_epoch = scheduler.begin_observation(&ranks);
    scheduler.apply_observations(fresh_epoch, [sample(0.30, 1)]);
    assert_eq!(usage(&scheduler), 3_000);
}

#[tokio::test]
async fn mixed_traffic_promoted_head_dispatched_before_sample_then_overlap_after_sample() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // Set up an undispatched promoted head (700 tokens) in the observation checkpoint.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-order", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut head = Box::pin(scheduler.acquire(
        legacy_identity("p-order", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut promoted = Box::pin(scheduler.acquire(
        legacy_identity("p-order", false),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut head).is_pending());
    assert!(futures::poll!(&mut promoted).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    drop(head);

    let epoch = scheduler.begin_observation(&ranks);
    // Promoted head (700) dispatches BEFORE the native sample is taken.
    let promoted = promoted.await.unwrap();
    // Native sample sees 3,000 ordinary + 700 promoted head = 3,700 (2 running).
    let pre_overlap_sample = sample(0.37, 2);
    // Later overlap (2,100 = 2,000 prompt + 100 output) arrives and dispatches
    // AFTER the native sample (`+1,400` delta).
    let overlap = scheduler
        .acquire(
            legacy_identity("p-order", false),
            ContextTokens::estimated(2_000),
            &ranks,
            None,
        )
        .await
        .unwrap();

    // Must not re-add the already-sampled 700-token head (`5,100`, not `5,800`).
    scheduler.apply_observations(epoch, [pre_overlap_sample]);
    assert_eq!(usage(&scheduler), 5_100);

    // A competitor needing 4,600 tokens (4,500 prompt + 100 output) must be
    // admitted immediately (`5,100 + 4,600 = 9,700 <= 10,000`).
    let competitor = scheduler
        .acquire(
            legacy_identity("competitor-order", false),
            ContextTokens::estimated(4_500),
            &ranks,
            None,
        )
        .await
        .unwrap();
    scheduler.complete(&competitor, true, true, Some(4_500), None);
    scheduler.complete(&promoted, true, false, Some(600), None);
    scheduler.complete(&overlap, true, true, Some(2_000), None);
}

#[tokio::test]
async fn mixed_traffic_queued_reservation_survives_in_flight_completion_during_scrape() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];

    let sample = |kv_cache_usage, running_requests| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_cache_usage),
        running_requests: Some(running_requests),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };

    // Queue R1 (2,100), R2 (200), and R3 (1,600) for the same Program.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-mid-settle", false),
            ContextTokens::estimated(9_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut r1 = Box::pin(scheduler.acquire(
        legacy_identity("p-mid-settle", false),
        ContextTokens::estimated(2_000),
        &ranks,
        None,
    ));
    let mut r2 = Box::pin(scheduler.acquire(
        legacy_identity("p-mid-settle", false),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut r3 = Box::pin(scheduler.acquire(
        legacy_identity("p-mid-settle", false),
        ContextTokens::estimated(1_500),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut r1).is_pending());
    assert!(futures::poll!(&mut r2).is_pending());
    assert!(futures::poll!(&mut r3).is_pending());

    scheduler.complete(&blocker, true, true, None, None);
    let r1 = r1.await.unwrap();
    let r2 = r2.await.unwrap();

    // Start observation BEFORE R1 completes: at checkpoint, R1 (2,100) covers
    // queued R3 (1,600), so checkpoint undispatched demand is 0.
    let epoch = scheduler.begin_observation(&ranks);
    // R1 settles before the native sample (no logical reservation change).
    scheduler.complete(&r1, true, false, Some(2_000), None);
    // Native sample sees 3,000 ordinary + 200 R2 = 3,200 (2 running).
    // Queued R3 (1,600) must still contribute `1,600 - 200 = 1,400` -> `4,600`.
    scheduler.apply_observations(epoch, [sample(0.32, 2)]);
    assert_eq!(usage(&scheduler), 4_600);

    let r3 = r3.await.unwrap();
    scheduler.complete(&r2, true, false, Some(100), None);
    scheduler.complete(&r3, true, true, Some(1_500), None);
    assert_eq!(usage(&scheduler), 3_000);
}

#[tokio::test]
async fn mixed_traffic_slow_second_worker_does_not_shift_fast_worker_scrape_boundary() {
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Notify;

    async fn spawn_metrics_server(
        body: &'static str,
        gate: Option<Arc<Notify>>,
        served: Option<Arc<Notify>>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            if let Some(gate) = gate {
                gate.notified().await;
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            let _ = stream.shutdown().await;
            if let Some(served) = served {
                served.notify_one();
            }
        });
        (format!("http://{addr}"), handle)
    }

    let worker_a_served = Arc::new(Notify::new());
    let release_worker_b = Arc::new(Notify::new());
    let (url_a, handle_a) = spawn_metrics_server(
        "vllm:kv_cache_usage_perc{engine=\"0\"} 0.02\n\
         vllm:num_requests_running{engine=\"0\"} 1\n\
         vllm:num_requests_waiting{engine=\"0\"} 0\n",
        None,
        Some(Arc::clone(&worker_a_served)),
    )
    .await;
    let (url_b, handle_b) = spawn_metrics_server(
        "vllm:kv_cache_usage_perc{engine=\"0\"} 0.0\n\
         vllm:num_requests_running{engine=\"0\"} 0\n\
         vllm:num_requests_waiting{engine=\"0\"} 0\n",
        Some(Arc::clone(&release_worker_b)),
        None,
    )
    .await;

    let worker_a = ProgramTarget {
        id: "worker-a".into(),
        base_url: url_a,
        dp_rank: Some(0),
    };
    let worker_b = ProgramTarget {
        id: "worker-b".into(),
        base_url: url_b,
        dp_rank: Some(0),
    };
    let all_targets = [worker_a.clone(), worker_b.clone()];
    let rank_a_only = [worker_a.clone()];

    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(10_000);
    let scheduler = ProgramScheduler::new(config);
    scheduler.sync_targets("pool", &all_targets);

    // Pin a 700-token undispatched promoted head onto worker-a.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker-slow-b", false),
            ContextTokens::estimated(9_900),
            &rank_a_only,
            None,
        )
        .await
        .unwrap();
    let mut head = Box::pin(scheduler.acquire(
        legacy_identity("p-slow-b", false),
        ContextTokens::estimated(100),
        &rank_a_only,
        None,
    ));
    let mut promoted = Box::pin(scheduler.acquire(
        legacy_identity("p-slow-b", false),
        ContextTokens::estimated(600),
        &rank_a_only,
        None,
    ));
    assert!(futures::poll!(&mut head).is_pending());
    assert!(futures::poll!(&mut promoted).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    drop(head);

    // Re-sync both targets before starting the multi-worker scrape.
    scheduler.sync_targets("pool", &all_targets);
    let epoch = scheduler.begin_observation(&all_targets);

    let provider = VllmMetricsObservationProvider::new(reqwest::Client::new(), None);
    let scrape_targets = all_targets.to_vec();
    let scrape_task = tokio::spawn(async move { provider.observe(&scrape_targets).await });

    // Wait until worker-a has already served its 200-token sample while
    // worker-b's scrape is still blocked.
    worker_a_served.notified().await;
    // Dispatch the 700-token promoted head onto worker-a during worker-b's delay.
    let promoted = promoted.await.unwrap();
    assert_eq!(promoted.target_id, "worker-a");

    // Now let worker-b finish and apply the collected observations.
    release_worker_b.notify_one();
    let (observations, failures) = scrape_task.await.unwrap();
    assert!(
        failures.is_empty(),
        "unexpected scrape failures: {failures:?}"
    );
    scheduler.apply_observations(epoch, observations);

    let worker_a_usage = scheduler
        .diagnostics()
        .ranks
        .into_iter()
        .find(|rank| rank.target_id == "worker-a")
        .unwrap()
        .router_estimated_used_tokens;
    assert_eq!(worker_a_usage, 900);

    scheduler.complete(&promoted, true, true, Some(600), None);
    handle_a.await.unwrap();
    handle_b.await.unwrap();
}
