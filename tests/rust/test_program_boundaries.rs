//! Public compatibility and binding order without access to the ledger.
#![cfg(all(feature = "cpu", feature = "ready"))]

use serde_json::json;
use std::time::{Duration, Instant};
use vllm_router_rs::program_scheduling::{
    BackendObservation, ContextTokens, ProgramBindingCandidate, ProgramBindingStrategy,
    ProgramBindings, ProgramIdentity, ProgramScheduler, ProgramSchedulerConfig, ProgramTarget,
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
async fn cancellation_distinguishes_legacy_selection_from_capacity_first_confirmation() {
    for (capacity_first_binding, expected) in [(false, "b"), (true, "a")] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            binding_strategy: ProgramBindingStrategy::ProgramRoundRobin,
            capacity_first_binding,
            max_active_programs_per_target: 1,
            ..Default::default()
        });
        let ranks = targets();
        let first = scheduler
            .acquire(
                identity("model", "one"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        let second = scheduler
            .acquire(
                identity("model", "two"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            (first.target_id.as_str(), second.target_id.as_str()),
            ("a", "b")
        );
        let mut blocked = Box::pin(scheduler.acquire(
            identity("model", "blocked"),
            ContextTokens::estimated(100),
            &ranks,
            None,
        ));
        assert!(futures::poll!(&mut blocked).is_pending());
        drop(blocked);
        scheduler.complete(&first, true, true, Some(100), None);
        scheduler.complete(&second, true, true, Some(100), None);
        // Only legacy selection consumed a position for the cancelled waiter.
        let next = scheduler
            .acquire(
                identity("model", "next"),
                ContextTokens::estimated(100),
                &ranks,
                None,
            )
            .await
            .unwrap();
        assert_eq!(next.target_id, expected);
        scheduler.complete(&next, true, true, Some(100), None);
    }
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

    for (first_prompt, next_prompt, sampled_prompt) in [
        (100, 200, 200),
        (1_000, 100, 100),
        // Even with no net growth, an older sample cannot erase prepaid KV.
        (100, 7_000, 100),
    ] {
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
                kv_cache_usage: Some((sampled_prompt + 100) as f64 / 10_000.0),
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
    for prequeued in [false, true] {
        check_cancelled_overlap(prequeued).await;
    }
}

async fn check_cancelled_overlap(prequeued: bool) {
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
    let mut a_next = Box::pin(scheduler.acquire(
        legacy_identity("a", false),
        ContextTokens::estimated(600),
        &ranks,
        None,
    ));
    // The tail may share a reservation when queued before admission,
    // or still be waiting for its own growth check when queued later.
    if !prequeued {
        scheduler.complete(&blocker, true, true, None, None);
    }
    assert!(futures::poll!(&mut a_next).is_pending());
    if prequeued {
        scheduler.complete(&blocker, true, true, None, None);
    }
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
    for (running, kv_usage, reverse) in [(0, 0.0, false), (3, 0.07, false), (3, 0.07, true)] {
        for capacity_first in [false, true] {
            check_overlap_sample(running, kv_usage, reverse, capacity_first).await;
        }
    }
}

async fn check_overlap_sample(running: usize, kv_usage: f64, reverse: bool, capacity_first: bool) {
    let mut config = ProgramSchedulerConfig {
        capacity_first_binding: capacity_first,
        ..Default::default()
    };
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
    let sample = |running, kv_usage| BackendObservation {
        target_id: ranks[0].id.clone(),
        base_url: ranks[0].base_url.clone(),
        dp_rank: ranks[0].dp_rank,
        kv_cache_usage: Some(kv_usage),
        running_requests: Some(running),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    };
    let first = turn(900).await.unwrap();
    // Single turns still use measured KV, even with a large output budget.
    scheduler.apply_observations(scheduler.begin_observation(&ranks), [sample(2, 0.07)]);
    assert_eq!(usage(&scheduler), 700);

    // A rejected overlap must neither spend the unobserved reservation
    // nor change the measured single-turn estimate.
    let mut too_large = Box::pin(turn(9_500));
    assert!(futures::poll!(&mut too_large).is_pending());
    assert_eq!(usage(&scheduler), 700);
    drop(too_large);
    assert_eq!(usage(&scheduler), 700);

    // An overlap can start after the last sample or during the next scrape.
    let epoch = scheduler.begin_observation(&ranks);
    let second = turn(10).await.unwrap();
    assert_eq!(usage(&scheduler), 1_500);
    scheduler.apply_observations(epoch, [sample(3, 0.07)]);
    assert_eq!(usage(&scheduler), 1_500);

    // A fresh sample must retain the largest live budget (500 + 1,000).
    scheduler.apply_observations(
        scheduler.begin_observation(&ranks),
        [sample(running, kv_usage)],
    );
    assert_eq!(usage(&scheduler), 1_500);
    let mut contender = Box::pin(scheduler.acquire(
        legacy_identity("contender", false),
        ContextTokens::estimated(9_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut contender).is_pending());
    drop(contender);
    let (done, live) = if reverse {
        (second, first)
    } else {
        (first, second)
    };
    scheduler.complete(&done, true, false, Some(100), None);
    if reverse {
        scheduler.apply_observations(scheduler.begin_observation(&ranks), [sample(2, 0.07)]);
    }
    assert_eq!(usage(&scheduler), if reverse { 1_500 } else { 610 });
    scheduler.complete(&live, true, true, Some(100), None);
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

#[tokio::test]
async fn legacy_fifo_head_can_run_without_reserving_an_impossible_overlap() {
    use futures::FutureExt;
    for global_queue in [false, true] {
        let scheduler = bounded_scheduler(global_queue, false);
        let [rank, _] = targets();
        let ranks = [rank];
        let turn = |name, prompt, output| {
            scheduler.acquire(
                identity_with_output_budget("pool", name, output),
                ContextTokens::estimated(prompt),
                &ranks,
                None,
            )
        };
        let owner = turn("owner", 800, 100).await.unwrap();
        let mut first = Box::pin(turn("p", 100, 800));
        let mut next = Box::pin(turn("p", 800, 100));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut next).is_pending());
        scheduler.complete(&owner, true, true, Some(800), None);
        // Each fits by itself. The two prompts and output budgets cannot
        // overlap, so the tail must wait without blocking the first claim.
        let first = first.now_or_never().expect("FIFO head fits").unwrap();
        assert_eq!(usage(&scheduler), 900);
        assert!(futures::poll!(&mut next).is_pending());
        assert_eq!(usage(&scheduler), 900);
        scheduler.complete(&first, true, false, Some(100), None);
        let next = next.now_or_never().expect("tail fits alone").unwrap();
        assert_eq!(usage(&scheduler), 900);
        scheduler.complete(&next, true, true, Some(800), None);
        assert_eq!(usage(&scheduler), 0);
    }
}

#[tokio::test]
async fn legacy_cancel_releases_only_the_unclaimed_prompt() {
    use futures::FutureExt;
    for global_queue in [false, true] {
        for cancel_at in ["queued", "admitted", "running", "sampled"] {
            let scheduler = bounded_scheduler(global_queue, false);
            let [rank, _] = targets();
            let ranks = [rank];
            scheduler.sync_targets("pool", &ranks);
            let observe = |waiting, running| {
                scheduler.apply_observations(
                    scheduler.begin_observation(&ranks),
                    [BackendObservation {
                        target_id: ranks[0].id.clone(),
                        base_url: ranks[0].base_url.clone(),
                        dp_rank: None,
                        kv_cache_usage: Some(0.1 * running as f64),
                        running_requests: Some(running),
                        waiting_requests: Some(waiting),
                        observed_at: Instant::now(),
                    }],
                );
            };
            let turn = |name, prompt| {
                scheduler.acquire(
                    legacy_identity(name, false),
                    ContextTokens::estimated(prompt),
                    &ranks,
                    None,
                )
            };
            observe(1, 0);
            let mut first = Box::pin(turn("p", 100));
            let mut tail = Some(Box::pin(turn("p", 600)));
            assert!(futures::poll!(&mut first).is_pending());
            assert!(futures::poll!(tail.as_mut().unwrap()).is_pending());
            if cancel_at == "queued" {
                drop(tail.take());
            }
            observe(0, 0);
            scheduler.tick();
            assert_eq!(usage(&scheduler), if tail.is_some() { 700 } else { 200 });
            if cancel_at == "admitted" {
                drop(tail.take());
            }
            let first = first.now_or_never().unwrap().unwrap();
            if cancel_at == "sampled" {
                // Only the live 100-token prompt has reached the backend.
                observe(0, 1);
            }
            drop(tail);
            assert_eq!(usage(&scheduler), 200, "{cancel_at}");
            let peer = turn("peer", 300)
                .now_or_never()
                .expect("peer fits")
                .unwrap();
            assert_eq!(usage(&scheduler), 600);
            scheduler.complete(&first, true, true, Some(100), None);
            assert_eq!(usage(&scheduler), 400);
            scheduler.complete(&peer, true, true, Some(300), None);
            assert_eq!(usage(&scheduler), 0);
        }
    }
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
        for capacity_first in [false, true] {
            let scheduler = bounded_scheduler(global, capacity_first);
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
}
