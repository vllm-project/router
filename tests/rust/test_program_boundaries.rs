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

fn targets() -> [ProgramTarget; 2] {
    ["b", "a"].map(|name| ProgramTarget {
        id: name.into(),
        base_url: format!("http://{name}"),
        dp_rank: None,
    })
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

fn overlap_identity(output: usize) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":"p", "expected_resume":true,
            "expected_output_length":output
        }}})),
        Some("pool"),
    )
    .unwrap()
    .unwrap()
}

#[tokio::test]
async fn checkpoint_pending_growth_survives_repricing() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(100_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    // Retain all four turns while the rank is full, so the final turn can
    // remain pending while the other three dispatch through the public API.
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(99_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let mut a = Box::pin(scheduler.acquire(
        overlap_identity(1_000),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut b = Box::pin(scheduler.acquire(
        overlap_identity(100),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut c = Box::pin(scheduler.acquire(
        overlap_identity(100),
        ContextTokens::estimated(100),
        &ranks,
        None,
    ));
    let mut next = Box::pin(scheduler.acquire(
        overlap_identity(2_000),
        ContextTokens::estimated(2_000),
        &ranks,
        None,
    ));
    assert!(futures::poll!(&mut a).is_pending());
    assert!(futures::poll!(&mut b).is_pending());
    assert!(futures::poll!(&mut c).is_pending());
    assert!(futures::poll!(&mut next).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let a = a.await.unwrap();
    let b = b.await.unwrap();
    let c = c.await.unwrap();
    // The final turn owns 2,900 pending tokens at the checkpoint. Settling
    // A grows that pending amount to 3,800; settling B restores it to 2,900.
    // Claiming the final turn must reconcile the entire original reservation.
    let epoch = scheduler.begin_observation(&ranks);
    scheduler.complete(&a, true, false, Some(100), None);
    scheduler.complete(&b, true, false, Some(1_000), None);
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
    scheduler.complete(&c, true, false, Some(100), None);
    scheduler.complete(&next, true, true, Some(2_000), None);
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
async fn checkpoint_credit_survives_partial_promotion() {
    let mut config = ProgramSchedulerConfig::default();
    config.progress_ttl.token_capacity = Some(100_000);
    let scheduler = ProgramScheduler::new(config);
    let [rank, _] = targets();
    let ranks = [rank];
    let blocker = scheduler
        .acquire(
            legacy_identity("blocker", false),
            ContextTokens::estimated(99_900),
            &ranks,
            None,
        )
        .await
        .unwrap();
    let acquire = |prompt, output| {
        scheduler.acquire(
            overlap_identity(output),
            ContextTokens::estimated(prompt),
            &ranks,
            None,
        )
    };
    let mut a = Box::pin(acquire(200, 1_000));
    let mut b = Box::pin(acquire(100, 100));
    let mut c = Box::pin(acquire(500, 100));
    let mut next = Box::pin(acquire(100, 2_000));
    assert!(futures::poll!(&mut a).is_pending());
    assert!(futures::poll!(&mut b).is_pending());
    assert!(futures::poll!(&mut c).is_pending());
    assert!(futures::poll!(&mut next).is_pending());
    scheduler.complete(&blocker, true, true, None, None);
    let a = a.await.unwrap();
    let b = b.await.unwrap();
    let c = c.await.unwrap();
    assert_eq!(usage(&scheduler), 2_500);
    let epoch = scheduler.begin_observation(&ranks);

    // Pending growth starts at 1,000, then increases to 1,900 during the
    // scrape. Promotion transfers 1,500 into the undispatched head, retaining
    // all 1,000 checkpoint tokens and 500 tokens of later growth.
    scheduler.complete(&a, true, false, Some(500), None);
    assert_eq!(usage(&scheduler), 2_500);
    scheduler.complete(&b, true, false, Some(100), None);
    scheduler.complete(&c, true, false, Some(1_000), None);
    assert_eq!(usage(&scheduler), 2_100);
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
    assert_eq!(usage(&scheduler), 9_600);

    // The 400-token overcount formerly prevented this request from fitting.
    let mut competitor = Box::pin(scheduler.acquire(
        legacy_identity("competitor", false),
        ContextTokens::estimated(90_100),
        &ranks,
        None,
    ));
    let std::task::Poll::Ready(competitor) = futures::poll!(&mut competitor) else {
        panic!("competitor should fit after the observation");
    };
    scheduler.complete(&competitor.unwrap(), true, true, None, None);
    scheduler.complete(&next, true, true, Some(100), None);
}
