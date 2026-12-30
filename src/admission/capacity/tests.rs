#![cfg(all(test, feature = "cpu", feature = "ready"))]

//! Exercise ledger decisions with plain target IDs. No router or policy is needed.
use super::*;
use crate::admission::WaitingTurn;
use crate::program_core::binding::{ProgramTargetEligibility, Recommendation};
use crate::program_core::ProgramDispatch;
use crate::program_scheduling::{ContextTokens, ProgramSchedulerConfig, ProgramTarget};
use crate::routers::program::ProgramScheduler;
use futures::FutureExt;
use serde_json::json;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug)]
struct EligibleRank(AtomicU8);
impl ProgramTargetEligibility for EligibleRank {
    fn allows(&self, target: &str) -> bool {
        match self.0.load(Ordering::Relaxed) {
            0 => target == "rank-0",
            1 => target == "rank-1",
            _ => false,
        }
    }
}

fn target(rank: usize) -> ProgramTarget {
    ProgramTarget {
        id: format!("rank-{rank}"),
        base_url: "http://worker".into(),
        dp_rank: Some(rank),
    }
}

fn enqueue(ledger: &Admission, id: ProgramIdentity, tokens: usize) -> WaitingTurn<'_> {
    ledger
        .arrive(id, tokens.into(), None)
        .register(None)
        .unwrap()
}

fn queue_named<'a>(ledger: &'a Admission, name: &str, output: Option<usize>) -> WaitingTurn<'a> {
    enqueue(ledger, named_identity(name, output), 100)
}

fn claim(ledger: &Admission, turn: &WaitingTurn<'_>) -> Option<ProgramDispatch> {
    ledger.transaction().claim_dispatch(turn.handle())
}

fn dispatch_new(ledger: &Admission, turn: WaitingTurn<'_>, rank: &str) -> ProgramDispatch {
    let task = turn.binding_task().unwrap().expect("head must fit");
    assert!(ledger.transaction().commit_binding(&task, rank));
    let dispatch = claim(ledger, &turn).expect("head can run");
    turn.finish(dispatch)
}

fn owner() -> ProgramIdentity {
    owner_with_budget(None)
}

fn owner_with_budget(output: Option<usize>) -> ProgramIdentity {
    retained_identity("owner", output)
}

fn retained_identity(name: &str, output: Option<usize>) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":name,"expected_resume":true,"kv_retention_ttl_seconds":60,
            "expected_output_length":output
        }}})),
        Some("model"),
    )
    .unwrap()
    .unwrap()
}

fn run_owner(ledger: &Admission, tokens: usize) -> ProgramDispatch {
    let turn = enqueue(ledger, owner(), tokens);
    dispatch_new(ledger, turn, "rank-0")
}

fn replace_targets<const N: usize>(ledger: &Admission, targets: [ProgramTarget; N]) {
    let mut tx = ledger.transaction();
    let change = tx.update_targets("model", targets.into()).unwrap();
    for item in change.affected {
        tx.detach(&item, &change.removed);
        tx.requeue(item, None);
    }
}

fn add_second_rank(ledger: &Admission) {
    ledger
        .transaction()
        .update_targets("model", Arc::from([target(0), target(1)]))
        .unwrap();
}

fn install(ledger: &Admission, model: &str) {
    let change = ledger
        .transaction()
        .update_targets(model, Arc::from([target(0)]))
        .unwrap();
    assert!(change.affected.is_empty() && change.removed.is_empty());
}

fn ledger() -> Admission {
    let mut config = ProgramSchedulerConfig {
        capacity_first_binding: true,
        max_active_programs_per_target: 1,
        ..Default::default()
    };
    config.progress_ttl.token_capacity = Some(10_000);
    config.progress_ttl.decode_buffer_tokens = 10;
    let ledger = Admission::new(config);
    install(&ledger, "model");
    ledger
}

fn identity(output: Option<usize>) -> ProgramIdentity {
    named_identity("p", output)
}

fn named_identity(name: &str, output: Option<usize>) -> ProgramIdentity {
    identity_in_pool(name, output, "model")
}

fn identity_in_pool(name: &str, output: Option<usize>, pool: &str) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id": name, "expected_resume":true, "expected_output_length":output
        }}})),
        Some(pool),
    )
    .unwrap()
    .unwrap()
}

fn retain(ledger: &Admission, output: Option<usize>) -> WaitingTurn<'_> {
    queue_named(ledger, "p", output)
}

#[test]
fn binding_and_dispatch_recheck_live_target_eligibility() {
    let ledger = ledger();
    add_second_rank(&ledger);
    let eligibility = Arc::new(EligibleRank(AtomicU8::new(0)));
    let turn = ledger
        .arrive(identity(None), ContextTokens::estimated(100), None)
        .with_target_eligibility(Some(eligibility.clone()))
        .register(None)
        .unwrap();
    let stale = turn.binding_task().unwrap().unwrap();
    assert_eq!(stale.candidates().len(), 1);
    assert_eq!(stale.candidates()[0].target_id, "rank-0");
    eligibility.0.store(1, Ordering::Relaxed);
    assert!(!ledger.transaction().commit_binding(&stale, "rank-0"));
    let fresh = turn.binding_task().unwrap().unwrap();
    assert!(ledger.transaction().commit_binding(&fresh, "rank-1"));

    eligibility.0.store(0, Ordering::Relaxed);
    assert!(claim(&ledger, &turn).is_none());
    let replacement = turn.binding_task().unwrap().unwrap();
    assert_eq!(replacement.candidates()[0].target_id, "rank-0");
    eligibility.0.store(1, Ordering::Relaxed);
    assert!(!ledger.transaction().commit_binding(&replacement, "rank-0"));
    let recovered = turn.binding_task().unwrap().unwrap();
    assert!(ledger.transaction().commit_binding(&recovered, "rank-1"));
    assert_eq!(claim(&ledger, &turn).unwrap().target_id, "rank-1");
}

#[tokio::test]
async fn bound_heads_recover_when_prefill_or_its_pair_disappears() {
    for global_queue in [false, true] {
        for (remove_decode, tail) in [(false, false), (true, false), (true, true)] {
            check_prefill_recovery(global_queue, remove_decode, tail).await;
        }
    }
}

async fn check_prefill_recovery(global_queue: bool, remove_decode: bool, tail: bool) {
    use crate::admission::BackendObservation;

    let mut config = ProgramSchedulerConfig {
        global_queue,
        capacity_first_binding: true,
        pd_mode: true,
        max_active_programs_per_target: 1,
        metrics_interval: Duration::from_millis(100),
        queue_timeout: Duration::from_secs(2),
        ..Default::default()
    };
    config.progress_ttl.token_capacity = Some(10_000);
    config.progress_ttl.max_segment_rounds = 1;
    let scheduler = ProgramScheduler::new(config);
    let targets = [target(0), target(1)];
    scheduler.sync_targets("model", &targets);
    let observe = |ranks: &[ProgramTarget]| {
        let samples = ranks.iter().map(|rank| BackendObservation {
            target_id: rank.id.clone(),
            base_url: rank.base_url.clone(),
            dp_rank: rank.dp_rank,
            kv_cache_usage: Some(0.0),
            running_requests: Some(0),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        });
        scheduler.apply_observations(scheduler.begin_observation(ranks), samples);
    };
    observe(&targets);
    let eligibility = Arc::new(EligibleRank(AtomicU8::new(0)));
    let register = || {
        scheduler
            .register(
                identity(None),
                ContextTokens::estimated(100),
                None,
                Some(eligibility.clone()),
            )
            .unwrap()
    };
    let first = scheduler.wait_dispatch(register(), None).await.unwrap();
    assert_eq!(first.target_id, "rank-0");
    let mut peer = Box::pin(scheduler.acquire(
        identity_in_pool("peer", None, "other"),
        100,
        &targets[..1],
        None,
    ));
    assert!(futures::poll!(&mut peer).is_pending());
    let waiting = register();
    eligibility.0.store(1, Ordering::Relaxed);
    assert!(scheduler.claim_dispatch(waiting.handle()).is_none());
    assert!(scheduler.dispatch_is_current(&first));
    scheduler.complete(&first, true, false, Some(100), None);

    eligibility.0.store(2, Ordering::Relaxed);
    assert!(futures::poll!(&mut peer).is_pending());
    assert!(scheduler.claim_dispatch(waiting.handle()).is_none());
    // The successor has no compatible Prefill. Another model can use its Decode.
    let peer = peer.now_or_never().expect("shared Decode freed").unwrap();
    if remove_decode {
        scheduler.complete(&peer, true, true, Some(100), None);
        scheduler.sync_targets("model", &targets[1..]);
    } else {
        // The stalled head cannot use this rank, so the peer keeps its TTL.
        let ttl = Some(Duration::from_secs(1));
        scheduler.complete_with_pd_ttl(&peer, true, false, Some(100).into(), None, ttl);
        let state = scheduler.test_ledger().state.lock();
        assert_eq!(state.runtime.placement(peer.program()), Some("rank-0"));
    }
    let mut dispatch = Box::pin(scheduler.wait_dispatch(waiting, None));
    assert!(
        tokio::time::timeout(Duration::from_millis(25), &mut dispatch)
            .await
            .is_err()
    );

    observe(&targets[1..]);
    eligibility.0.store(1, Ordering::Relaxed);
    // A later arrival can see the recovered Prefill before the head wakes.
    let _tail = tail.then(register);
    let resumed = tokio::time::timeout(Duration::from_secs(1), dispatch)
        .await
        .expect("Prefill recovery must not require another Decode topology change")
        .unwrap();
    assert_eq!(resumed.target_id, "rank-1");
    assert_eq!(resumed.program(), first.program());
    assert!(resumed.placement_start_request());
    let state = scheduler.test_ledger().state.lock();
    assert_eq!(state.bindings.binding(&identity(None)), Some("rank-1"));
    assert!(state.capacity_waiters.is_empty());
    for queues in [&state.rank_queues, &state.global_queues] {
        assert!(!queues
            .values()
            .any(|queue| queue.contains(resumed.program())));
    }
}

#[test]
fn detached_successor_charges_only_its_own_output_budget() {
    for (previous, next, expected) in [(500, None, 110.0), (2, None, 110.0), (500, Some(20), 120.0)]
    {
        let ledger = ledger();
        let first = retain(&ledger, Some(previous));
        let dispatch = dispatch_new(&ledger, first, "rank-0");
        let next = retain(&ledger, next);
        replace_targets(&ledger, [target(1)]);
        assert!(!ledger.dispatch_is_current(&dispatch));
        let fresh = next.binding_task().unwrap().unwrap();
        assert!(ledger.transaction().commit_binding(&fresh, "rank-1"));
        let state = ledger.state.lock();
        let decision = &state.decisions[next.handle().program()];
        assert_eq!(decision.private_tokens(10), expected);
        assert_eq!(
            state.observations["rank-1"].active_program_token_delta,
            expected
        );
    }
}

#[tokio::test]
async fn rejected_scoring_attempt_retries_without_changing_arrival() {
    use crate::program_scheduling::{ProgramBindingStrategy, SessionRankScorer};
    use std::sync::atomic::AtomicBool;

    struct Scorer {
        first: AtomicBool,
        missing: bool,
    }

    #[async_trait::async_trait]
    impl SessionRankScorer for Scorer {
        async fn recommend(
            &self,
            ranks: &[ProgramBindingCandidate],
        ) -> Result<Option<Recommendation>, ScheduleError> {
            if self.first.swap(false, Ordering::Relaxed) {
                return Ok((!self.missing)
                    .then(|| Recommendation::external("invalid-rank".into(), || true)));
            }
            Ok(Some(Recommendation::external(
                ranks[0].target_id.clone(),
                || true,
            )))
        }
    }

    for missing in [true, false] {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig {
            capacity_first_binding: true,
            binding_strategy: ProgramBindingStrategy::KvAware,
            metrics_interval: Duration::from_millis(5),
            queue_timeout: Duration::from_secs(2),
            ..Default::default()
        });
        let ledger = scheduler.test_ledger();
        install(ledger, "model");
        let scorer = Scorer {
            first: AtomicBool::new(true),
            missing,
        };
        let first = retain(ledger, None);
        let arrived = ledger
            .state
            .lock()
            .runtime
            .front_arrived_at(first.handle().program())
            .unwrap();
        let dispatch = scheduler.wait_dispatch(first, Some(&scorer)).await.unwrap();
        assert_eq!(dispatch.request_arrived_at(), arrived);
        assert!(ledger.state.lock().capacity_waiters.is_empty());
    }
}

#[test]
fn one_release_reaches_a_fitting_head_behind_partially_blocked_prompts() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    ledger.config.progress_ttl.token_capacity = Some(1000);
    ledger.config.progress_ttl.low_watermark_ratio = 0.95;
    let _active = run_owner(&ledger, 600);
    let other = dispatch_new(&ledger, queue_named(&ledger, "other", Some(100)), "rank-0");
    let large = (0..32)
        .map(|i| queue_named(&ledger, &i.to_string(), Some(600)))
        .collect::<Vec<_>>();
    let small = retain(&ledger, Some(100));
    ledger.tick();
    assert!(small.handle().notified().now_or_never().is_none());
    ledger.complete(&other, true, true, None, None);
    assert!(large[0].binding_task().unwrap().is_none());
    assert!(small.binding_task().unwrap().is_some());
    assert!(small.handle().notified().now_or_never().is_some());
}

#[test]
fn removing_a_shared_rank_from_one_pool_wakes_the_other_pool() {
    let ledger = ledger();
    install(&ledger, "other");
    let _owner = run_owner(&ledger, 100);
    let turn = enqueue(&ledger, identity_in_pool("other", None, "other"), 100);
    assert!(turn.binding_task().unwrap().is_none());
    assert!(turn.handle().notified().now_or_never().is_none());
    replace_targets(&ledger, []);
    assert!(turn.binding_task().unwrap().is_some());
    assert!(turn.handle().notified().now_or_never().is_some());
}

#[test]
fn pending_scores_neither_reserve_capacity_nor_delay_a_bound_resume() {
    for global_queue in [false, true] {
        let mut ledger = ledger();
        ledger.config.global_queue = global_queue;
        let queue = |name| queue_named(&ledger, name, Some(10));
        let returning = dispatch_new(&ledger, queue("returning"), "rank-0");
        ledger.complete(&returning, true, false, Some(100), None);
        let cold = queue("cold");
        let score = cold.binding_task().unwrap().unwrap();
        let resume = queue("returning");
        let dispatch = claim(&ledger, &resume).unwrap();
        assert_eq!(dispatch.target_id, "rank-0");
        assert!(!ledger.transaction().commit_binding(&score, "rank-0"));
        assert!(cold.binding_task().unwrap().is_none());
        ledger.complete(&dispatch, true, true, Some(100), None);
        assert!(cold.binding_task().unwrap().is_some());
    }
}

#[test]
fn independent_pool_snapshots_compete_only_at_physical_rank_commit() {
    for other_wins in [false, true] {
        let ledger = ledger();
        install(&ledger, "other");
        let first = retain(&ledger, None);
        let other = enqueue(&ledger, identity_in_pool("p", None, "other"), 100);
        let a = first.binding_task().unwrap().unwrap();
        let b = other.binding_task().unwrap().unwrap();
        let (winner, loser) = if other_wins { (&b, &a) } else { (&a, &b) };
        assert!(ledger.transaction().commit_binding(winner, "rank-0"));
        assert!(!ledger.transaction().commit_binding(loser, "rank-0"));
    }
}

#[test]
fn a_cold_head_in_a_disjoint_pool_preserves_mru_resume_order() {
    let mut ledger = ledger();
    ledger.config.resume_order = super::super::ProgramResumeOrder::Mru;
    ledger
        .transaction()
        .update_targets(
            "other",
            Arc::from([ProgramTarget {
                id: "other-rank".into(),
                base_url: "http://other-worker".into(),
                dp_rank: Some(0),
            }]),
        )
        .unwrap();

    let queue = |name| queue_named(&ledger, name, None);
    let run = |name| dispatch_new(&ledger, queue(name), "rank-0");
    ledger.complete(&run("older"), true, false, Some(100), None);
    ledger.complete(&run("recent"), true, false, Some(100), None);
    let holder = run("holder");
    let older = queue("older");
    let recent = queue("recent");
    let _cold = enqueue(&ledger, identity_in_pool("cold", None, "other"), 20_000);

    ledger.complete(&holder, true, true, Some(100), None);
    assert!(claim(&ledger, &older).is_none());
    assert!(claim(&ledger, &recent).is_some());
}

#[test]
fn another_model_pool_does_not_invalidate_pending_binding() {
    let ledger = ledger();
    let first = retain(&ledger, None);
    let task = first.binding_task().unwrap().unwrap();
    install(&ledger, "unrelated");
    assert!(ledger.transaction().commit_binding(&task, "rank-0"));
}

#[test]
fn rejected_target_and_cancelled_head_do_not_change_the_ledger() {
    let ledger = ledger();
    let first = retain(&ledger, Some(12));
    let task = first.binding_task().unwrap().unwrap();
    assert!(!ledger
        .transaction()
        .commit_binding(&task, "not-in-snapshot"));
    assert!(ledger
        .state
        .lock()
        .bindings
        .binding(&identity(None))
        .is_none());
    drop(first);
    let next = retain(&ledger, Some(13));
    assert!(!ledger.transaction().commit_binding(&task, "rank-0"));
    let live = next.binding_task().unwrap().unwrap();
    assert!(ledger.transaction().commit_binding(&live, "rank-0"));
    assert!(!ledger.transaction().commit_binding(&live, "rank-0"));
    drop(next);
    assert!(ledger.state.lock().runtime.request_pool_is_empty());
}

#[test]
fn global_queue_yields_one_segment_only_when_a_new_head_can_use_the_seat() {
    for (global, spare, output, priority, yields) in [
        (false, false, 100, 0, false),
        (true, true, 100, 0, false),
        (true, false, 20_000, 0, false),
        (true, false, 100, -1, false),
        (true, false, 100, 0, true),
        (true, false, 100, 1, true),
    ] {
        let mut ledger = ledger();
        ledger.config.global_queue = global;
        ledger.config.progress_ttl.max_segment_rounds = 1;
        let dispatch = run_owner(&ledger, 100);
        if spare {
            add_second_rank(&ledger);
        }
        let request = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"cold", "priority":priority, "expected_output_length":output
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let cold = enqueue(&ledger, request, 100);
        ledger.complete(&dispatch, true, false, Some(100), None);
        assert_eq!(
            ledger.state.lock().decisions[dispatch.program()].last_pause_reason,
            yields
                .then_some(crate::admission::scheduler_state::ProgramPauseReason::MaxSegmentYield)
        );
        if yields {
            let task = cold.binding_task().unwrap().unwrap();
            let returning = queue_named(&ledger, "owner", None);
            assert!(claim(&ledger, &returning).is_none());
            assert!(ledger.transaction().commit_binding(&task, "rank-0"));
            drop(cold);
            assert!(claim(&ledger, &returning).is_some());
        } else if spare {
            let task = cold.binding_task().unwrap().unwrap();
            assert!(ledger.transaction().commit_binding(&task, "rank-1"));
        } else {
            assert!(cold.binding_task().unwrap().is_none());
        }
    }
}

#[test]
fn running_counts_follow_worker_order_and_expire_with_the_sample() {
    let ledger = ledger();
    add_second_rank(&ledger);
    let mut stale = observation(0., 21);
    stale.target_id = "rank-1".into();
    stale.dp_rank = Some(1);
    stale.observed_at -= ledger.config.metrics_interval * 4;
    ledger.apply_observations(
        ledger.begin_observation(&[target(0), target(1)]),
        [observation(0., 20), stale],
    );
    assert_eq!(
        ledger.running_requests(["rank-1", "rank-0", "missing"].into_iter()),
        [0, 20, 0]
    );
}

fn reserve_two_rounds(ledger: &Admission) {
    let window = ledger.config.progress_ttl.stats_window_size;
    let mut state = ledger.state.lock();
    let factors = state.rank_factors.get_mut("rank-0").unwrap();
    for _ in 0..window {
        factors.push_request(
            crate::admission::RequestSample {
                prompt_tokens: 100,
                completion_tokens: 10,
                cached_prompt_tokens: 0,
                context_growth_tokens: Some(64),
                e2e_seconds: 1.,
                decode_seconds: Some(1.),
                queue_seconds: 0.,
                rounds_since_ttl_pause: 1,
                finished_at: Instant::now(),
            },
            window,
        );
    }
}

#[test]
fn retained_decode_growth_checks_native_usage_and_reserve_before_replacing_the_seat() {
    // One occupied seat holds 924 + 100 tokens. At an 8,192-token watermark,
    // exclusive accounting allows 7,040 native + 1,024 growth + 2 * 64 reserve.
    for queued in [false, true] {
        for (exclusive, native, prompt, output, allowed) in [
            (true, 7_040, 1_948, 100, true),
            (true, 7_041, 1_948, 100, false),
            (true, 7_041, 924, 1_124, false),
            (true, 8_000, 1_948, 100, false),
            (true, 1_024, 8_092, 100, false),
            (true, 8_000, 924, 100, true),
            (true, 8_000, 100, 100, true),
            (true, 8_193, 100, 100, false),
            (false, 6_016, 1_948, 100, true),
            (false, 6_017, 1_948, 100, false),
        ] {
            let mut ledger = ledger();
            ledger.config.pd_mode = true;
            ledger.config.pd_explicit_ttl = true;
            ledger.config.pd_exclusive_capacity_accounting = exclusive;
            ledger.config.progress_ttl.token_capacity = Some(16_384);
            ledger.config.progress_ttl.low_watermark_ratio = 0.5;
            ledger.config.progress_ttl.decode_buffer_tokens = 100;
            let observe = |tokens| {
                ledger.apply_observations(
                    ledger.begin_observation(&[target(0)]),
                    [observation(tokens as f64 / 16_384., 0)],
                );
            };
            observe(0);
            let first = run_owner(&ledger, 924);
            let register = || enqueue(&ledger, owner_with_budget(Some(output)), prompt);
            let turn = queued.then(register);
            ledger.complete(&first, true, false, Some(924), None);
            let turn = turn.unwrap_or_else(register);
            reserve_two_rounds(&ledger);
            observe(native);
            let next = claim(&ledger, &turn);
            assert_eq!(
                next.is_some(),
                allowed,
                "{queued} {exclusive} {native} {prompt} {output}"
            );
            let state = ledger.state.lock();
            if let Some(next) = next {
                assert_eq!(next.placement_epoch(), first.placement_epoch());
                assert_eq!(
                    state.decisions[first.program()].private_tokens(100),
                    (prompt + output) as f64
                );
            } else {
                assert!(state.runtime.placement(first.program()).is_none());
                assert_eq!(state.bindings.binding(&owner()), Some("rank-0"));
            }
        }
    }
}

#[test]
fn retained_growth_replays_ordinary_admission_without_rebinding() {
    // Only a larger reservation must pass ordinary admission.
    // A full rank still has room for its owner. Two rounds reserve 2 * 64.
    for (live, queued) in [(false, false), (false, true), (true, true)] {
        for (waiting, prompt, output, allowed) in [
            (2, 100, 10, true),
            (2, 101, 10, false),
            (2, 100, 11, false),
            (2, 90, 20, false),
            (1, 8_862, 10, true),
            (1, 8_863, 10, false),
        ] {
            let mut ledger = ledger();
            ledger.config.admission_waiting_request_threshold = 2;
            ledger.config.progress_ttl.low_watermark_ratio = 0.9;
            let first = if queued && !live {
                dispatch_new(&ledger, queue_named(&ledger, "owner", Some(500)), "rank-0")
            } else {
                run_owner(&ledger, 100)
            };
            let register = || enqueue(&ledger, owner_with_budget(Some(output)), prompt);
            let turn = queued.then(register);
            if !live {
                ledger.complete(&first, true, false, Some(100), None);
            }
            let turn = turn.unwrap_or_else(register);
            let sample = |waiting| {
                let mut metrics = observation(0.011, usize::from(live));
                metrics.waiting_requests = Some(waiting);
                ledger.apply_observations(ledger.begin_observation(&[target(0)]), [metrics]);
            };
            sample(waiting);
            reserve_two_rounds(&ledger);
            let mut next = claim(&ledger, &turn);
            assert_eq!(
                next.is_some(),
                allowed,
                "{live} {queued} {waiting} {prompt} {output}"
            );
            let yields = !allowed && !live && waiting < 2;
            if !allowed {
                assert!(turn.binding_task().unwrap().is_none());
                {
                    let mut state = ledger.state.lock();
                    assert_eq!(
                        state.runtime.placement(first.program()),
                        (!yields).then_some("rank-0")
                    );
                    assert_eq!(
                        ledger.target_usage(&state, "rank-0", Instant::now()),
                        if yields { 0. } else { 110. }
                    );
                    state.rank_factors.clear();
                }
                let _ = turn.handle().notified().now_or_never();
                if yields {
                    ledger.tick();
                } else {
                    sample(0);
                }
                assert!(turn.handle().notified().now_or_never().is_some());
                next = claim(&ledger, &turn);
            }
            let next = turn.finish(next.unwrap());
            let state = ledger.state.lock();
            assert!(state.capacity_waiters.is_empty());
            assert_eq!(next.target_id, first.target_id);
            assert_eq!(next.placement_epoch() != first.placement_epoch(), yields);
            assert_eq!(
                ledger.target_usage(&state, "rank-0", Instant::now()),
                (prompt.max(100) + output) as f64
            );
        }
    }
}

#[test]
fn retained_growth_does_not_hold_the_last_seat_needed_by_a_peer() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    ledger.config.progress_ttl.low_watermark_ratio = 0.9;
    let turn = |name, prompt| enqueue(&ledger, retained_identity(name, None), prompt);
    for name in ["a", "b"] {
        let first = dispatch_new(&ledger, turn(name, 3_990), "rank-0");
        ledger.complete(&first, true, false, Some(3_990), None);
    }
    let a = turn("a", 5_990);
    let b = turn("b", 5_990);
    assert!(claim(&ledger, &a).is_none());
    let second = claim(&ledger, &b);
    let first = claim(&ledger, &a);
    assert_ne!(
        first.is_some(),
        second.is_some(),
        "one turn must make progress"
    );
    let (running, next) = if let Some(dispatch) = first {
        (a.finish(dispatch), b)
    } else {
        (b.finish(second.unwrap()), a)
    };
    ledger.complete(&running, true, true, None, None);
    let last = claim(&ledger, &next).unwrap();
    ledger.complete(&next.finish(last), true, true, None, None);
    assert!(ledger.state.lock().capacity_waiters.is_empty());
}

#[test]
fn cancelling_a_prepaid_head_reclaims_only_its_own_reservation() {
    for cancel_head in [false, true] {
        let ledger = ledger();
        let first = dispatch_new(&ledger, queue_named(&ledger, "owner", None), "rank-0");
        ledger.complete(&first, true, false, Some(100), None);
        let peer = dispatch_new(&ledger, retain(&ledger, None), "rank-0");
        let head = enqueue(&ledger, owner_with_budget(Some(300)), 7000);
        let tail = queue_named(&ledger, "owner", None);
        ledger.complete(&peer, true, true, None, None);
        let usage = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        assert_eq!(usage(), 7300.);
        let next = if cancel_head {
            drop(head);
            tail
        } else {
            drop(tail);
            head
        };
        let paid = if cancel_head { 110. } else { 7300. };
        assert_eq!(usage(), paid);
        let turn = claim(&ledger, &next).unwrap();
        assert_eq!(usage(), paid);
        ledger.complete(&next.finish(turn), true, true, None, None);
        assert_eq!(usage(), 0.);
    }
}

#[test]
fn shorter_return_reuses_the_seat_without_waiting_for_a_tick() {
    use crate::program_scheduling::{TokenFacts, TokenizerFingerprint};
    let context = ContextTokens::from_prepared(
        TokenFacts::prepared_token_ids(100, TokenizerFingerprint::from_parts(&["next"])),
        120,
    );
    for queued in [false, true] {
        let ledger = ledger();
        let first = run_owner(&ledger, 9_800);
        let register = || {
            ledger
                .arrive(named_identity("owner", Some(300)), context, None)
                .register(None)
                .unwrap()
        };
        let waiting = queued.then(register);
        ledger.complete(&first, true, false, Some(9_800), None);
        let turn = waiting.unwrap_or_else(register);
        // The retained 9,800 plus 300 cannot fit. Yield, then re-admit
        // the actual 100 + 300 head immediately under its original binding.
        assert!(claim(&ledger, &turn).is_none());
        let next = claim(&ledger, &turn).expect("100 + 300 fits after re-admission");
        assert_eq!(next.target_id, first.target_id);
        assert_eq!(
            ledger.state.lock().decisions[first.program()].context,
            context
        );
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            400.0
        );
        ledger.complete(&turn.finish(next), true, true, None, None);
    }
}

#[test]
fn shorter_return_preserves_the_new_budget_across_a_partial_prefill_sample() {
    for queued in [false, true] {
        let mut ledger = ledger();
        ledger.config.max_active_programs_per_target = 2;
        let first = run_owner(&ledger, 9_800);
        let peer = dispatch_new(&ledger, retain(&ledger, None), "rank-0");
        let epoch = ledger.begin_observation(&[target(0)]);
        let sample = observation(0.2, 2);
        let register = || queue_named(&ledger, "owner", Some(300));
        let waiting = queued.then(register);
        let usage = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        let settle = || {
            ledger.complete(&peer, true, true, Some(100), None);
            if !queued {
                // A peer's completion preserves single-turn measured KV.
                assert_eq!(usage(), 1_890.0);
            }
            ledger.complete(&first, true, false, Some(9_800), None);
        };
        if queued {
            settle();
            ledger.apply_observations(epoch, [sample]);
        } else {
            ledger.apply_observations(epoch, [sample]);
            settle();
        }
        let turn = waiting.unwrap_or_else(register);
        assert!(claim(&ledger, &turn).is_none());
        let next = claim(&ledger, &turn).unwrap();
        assert_eq!(usage(), 400.0);
        ledger.complete(&turn.finish(next), true, true, None, None);
    }
}

#[test]
fn partial_prefill_yields_when_no_other_rank_has_room() {
    for (prefill_tokens, yields) in [(8_000, true), (6_000, false)] {
        let mut ledger = ledger();
        ledger.config.global_queue = true;
        ledger.config.max_active_programs_per_target = 2;
        ledger.config.progress_ttl.max_segment_rounds = 1;
        add_second_rank(&ledger);
        let owner = run_owner(&ledger, 8_000);
        let prefilling = dispatch_new(
            &ledger,
            enqueue(&ledger, named_identity("prefilling", None), prefill_tokens),
            "rank-1",
        );
        let mut sample = observation(0.2, 1);
        sample.target_id = "rank-1".into();
        sample.dp_rank = Some(1);
        ledger.apply_observations(ledger.begin_observation(&[target(1)]), [sample]);

        let next = enqueue(&ledger, identity(None), 3_000);
        assert_eq!(next.binding_task().unwrap().is_none(), yields);
        ledger.complete(&owner, true, false, Some(8_000), None);
        assert_eq!(
            ledger.state.lock().decisions[owner.program()].last_pause_reason,
            yields
                .then_some(crate::admission::scheduler_state::ProgramPauseReason::MaxSegmentYield)
        );

        let rank = if yields { "rank-0" } else { "rank-1" };
        let task = next.binding_task().unwrap().unwrap();
        assert_eq!(task.candidates().len(), 1);
        assert_eq!(task.candidates()[0].target_id, rank);
        let admitted = dispatch_new(&ledger, next, rank);
        ledger.complete(&admitted, true, true, None, None);
        ledger.complete(&prefilling, true, true, None, None);
    }
}

#[test]
fn partial_prefill_releases_yield_protection_when_head_grows() {
    let mut ledger = ledger();
    ledger.config.global_queue = true;
    ledger.config.max_active_programs_per_target = 2;
    ledger.config.progress_ttl.max_segment_rounds = 1;
    let first = run_owner(&ledger, 1_000);
    let prefilling = dispatch_new(
        &ledger,
        enqueue(&ledger, named_identity("prefilling", None), 8_000),
        "rank-0",
    );
    let head = enqueue(&ledger, identity(None), 1_000);
    let larger = enqueue(&ledger, identity(None), 3_000);
    ledger.complete(&first, true, false, Some(1_000), None);
    assert_eq!(
        ledger.state.lock().decisions[first.program()].last_pause_reason,
        Some(crate::admission::scheduler_state::ProgramPauseReason::MaxSegmentYield)
    );
    ledger.apply_observations(
        ledger.begin_observation(&[target(0)]),
        [observation(0.2, 1)],
    );

    let returning = enqueue(&ledger, owner(), 1_000);
    assert!(head.binding_task().unwrap().is_some());
    assert!(claim(&ledger, &returning).is_none());

    drop(head);
    assert!(larger.binding_task().unwrap().is_none());
    let resumed = claim(&ledger, &returning).expect("the larger head cannot use the yielded rank");
    assert_eq!(resumed.target_id, "rank-0");
    ledger.complete(&returning.finish(resumed), true, true, None, None);
    ledger.complete(&prefilling, true, true, None, None);
}

#[test]
fn partial_prefill_blocks_a_yielded_return_until_reservation_is_released() {
    let mut ledger = ledger();
    ledger.config.global_queue = true;
    ledger.config.max_active_programs_per_target = 2;
    ledger.config.progress_ttl.max_segment_rounds = 1;
    let first = run_owner(&ledger, 1_000);
    let prefilling = dispatch_new(
        &ledger,
        enqueue(&ledger, named_identity("prefilling", None), 8_000),
        "rank-0",
    );
    let head = enqueue(&ledger, identity(None), 1_000);
    ledger.complete(&first, true, false, Some(1_000), None);
    assert_eq!(
        ledger.state.lock().decisions[first.program()].last_pause_reason,
        Some(crate::admission::scheduler_state::ProgramPauseReason::MaxSegmentYield)
    );
    drop(head);
    ledger.apply_observations(
        ledger.begin_observation(&[target(0)]),
        [observation(0.2, 1)],
    );

    // The sample shows 2,000 resident tokens. The return needs 3,010 on top of 8,010 reserved.
    let returning = enqueue(&ledger, owner(), 3_000);
    assert!(claim(&ledger, &returning).is_none());

    ledger.complete(&prefilling, true, true, None, None);
    let resumed =
        claim(&ledger, &returning).expect("the return fits after the reservation release");
    assert_eq!(resumed.target_id, first.target_id);
    ledger.complete(&returning.finish(resumed), true, true, None, None);
}

#[test]
fn partial_prefill_excludes_a_rank_without_room_for_a_new_program() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    add_second_rank(&ledger);
    let first = run_owner(&ledger, 8_000);
    ledger.apply_observations(
        ledger.begin_observation(&[target(0)]),
        [observation(0.2, 1)],
    );

    // The first turn reserved 8,010 tokens, even though only 2,000 are resident.
    let next = enqueue(&ledger, identity(None), 3_000);
    let task = next.binding_task().unwrap().unwrap();
    assert_eq!(task.candidates().len(), 1);
    assert_eq!(task.candidates()[0].target_id, "rank-1");
    assert_eq!(
        ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
        2_000.0
    );
    let second = dispatch_new(&ledger, next, "rank-1");
    ledger.complete(&second, true, true, None, None);
    ledger.complete(&first, true, true, None, None);
}

#[test]
fn partial_prefill_rejects_a_stale_binding_and_releases_the_floor_on_completion() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    let next = enqueue(&ledger, identity(None), 3_000);
    let stale = next.binding_task().unwrap().unwrap();
    let first = run_owner(&ledger, 8_000);
    ledger.apply_observations(
        ledger.begin_observation(&[target(0)]),
        [observation(0.2, 1)],
    );

    assert!(!ledger.transaction().commit_binding(&stale, "rank-0"));
    ledger.complete(&first, true, true, None, None);
    // The release after the scrape also applies to the reservation floor.
    let second = dispatch_new(&ledger, next, "rank-0");
    ledger.complete(&second, true, true, None, None);
}

#[test]
fn partial_prefill_checks_reservations_without_changing_placement_usage() {
    for (usage, fits) in [(0.2, true), (0.9, false)] {
        let mut ledger = ledger();
        ledger.config.max_active_programs_per_target = 2;
        let first = run_owner(&ledger, 8_000);
        ledger.apply_observations(
            ledger.begin_observation(&[target(0)]),
            [observation(usage, 1)],
        );

        // 8,010 + 1,990 exactly fits, but a higher native measurement takes precedence.
        let next = enqueue(&ledger, identity(None), 1_980);
        let task = next.binding_task().unwrap();
        assert_eq!(task.is_some(), fits);
        if let Some(task) = task {
            assert_eq!(task.candidates()[0].kv_pressure, usage);
            {
                let state = ledger.state.lock();
                let plan = ledger
                    .capacity_plan(
                        &state,
                        next.handle().program(),
                        "rank-0",
                        Instant::now(),
                        None,
                    )
                    .unwrap();
                assert_eq!(plan.used_tokens, 2_000.0);
            }
            let second = dispatch_new(&ledger, next, "rank-0");
            ledger.complete(&second, true, true, None, None);
        }
        ledger.complete(&first, true, true, None, None);
    }
}

#[test]
fn partial_prefill_preserves_measured_usage_for_legacy_admission() {
    let mut ledger = ledger();
    ledger.config.capacity_first_binding = false;
    ledger.config.max_active_programs_per_target = 2;
    let run = |id, tokens: usize| {
        let turn = ledger
            .arrive(id, tokens.into(), None)
            .register(Some("rank-0".into()))
            .unwrap();
        let dispatch = claim(&ledger, &turn).unwrap();
        turn.finish(dispatch)
    };
    let first = run(owner(), 8_000);
    ledger.apply_observations(
        ledger.begin_observation(&[target(0)]),
        [observation(0.2, 1)],
    );
    let second = run(identity(None), 3_000);
    ledger.complete(&second, true, true, None, None);
    ledger.complete(&first, true, true, None, None);
}

fn observation(usage: f64, running: usize) -> crate::admission::BackendObservation {
    crate::admission::BackendObservation {
        target_id: "rank-0".into(),
        base_url: target(0).base_url,
        dp_rank: Some(0),
        kv_cache_usage: Some(usage),
        running_requests: Some(running),
        waiting_requests: Some(0),
        observed_at: Instant::now(),
    }
}

#[tokio::test]
async fn claim_releases_capacity_to_waiters_before_the_next_tick() {
    let mut config = ProgramSchedulerConfig {
        capacity_first_binding: true,
        max_active_programs_per_target: 2,
        ..Default::default()
    };
    config.progress_ttl.token_capacity = Some(1_000);
    config.progress_ttl.low_watermark_ratio = 0.9;
    config.progress_ttl.high_watermark_ratio = 1.0;
    config.progress_ttl.decode_buffer_tokens = 100;
    let scheduler = ProgramScheduler::new(config);
    let targets = [target(0)];
    let first = scheduler
        .acquire(owner(), 100, &targets, None)
        .await
        .unwrap();
    scheduler.complete(&first, true, false, Some(100), None);
    let mut peer = Box::pin(scheduler.acquire(identity(Some(650)), 100, &targets, None));
    assert!(futures::poll!(&mut peer).is_pending());
    let next = queue_named(scheduler.test_ledger(), "owner", Some(850));
    assert!(scheduler.claim_dispatch(next.handle()).is_none());
    let peer = peer.now_or_never().expect("peer notified").unwrap();
    scheduler.complete(&peer, true, true, Some(100), None);
}

#[tokio::test]
async fn arrival_expiring_a_ttl_wakes_the_older_head() {
    let ledger = ledger();
    let first = run_owner(&ledger, 100);
    ledger.complete(&first, true, false, Some(100), None);
    let peer = retain(&ledger, None);
    assert!(peer.binding_task().unwrap().is_none());
    ledger
        .state
        .lock()
        .decisions
        .get_mut(first.program())
        .unwrap()
        .ttl_deadline = Some(Instant::now());
    let _later = queue_named(&ledger, "later", None);
    assert!(peer.handle().notified().now_or_never().is_some());
    assert!(peer.binding_task().unwrap().is_some());
}

#[tokio::test]
async fn shorter_return_wakes_cold_waiters_before_the_next_tick() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    let first = run_owner(&ledger, 9_000);
    ledger.complete(&first, true, false, Some(9_000), None);
    let waiter = retain(&ledger, Some(898));
    assert!(waiter.binding_task().unwrap().is_none());
    let mut wake = Box::pin(waiter.handle().notified());
    assert!(futures::poll!(&mut wake).is_pending());
    // Only output shrinks immediately. The prompt keeps its high-water mark.
    let turn = queue_named(&ledger, "owner", Some(1));
    let next = claim(&ledger, &turn).unwrap();
    assert!(futures::poll!(&mut wake).is_ready());
    assert!(waiter.binding_task().unwrap().is_some());
    ledger.complete(&turn.finish(next), true, true, None, None);
}

#[test]
fn oversized_successor_keeps_its_own_budget_until_cancelled() {
    for (output, queued) in [(None, true), (Some(20), true), (Some(12), false)] {
        let ledger = ledger();
        let head = retain(&ledger, output);
        let oversized = || retain(&ledger, Some(20_000));
        let blocked = queued.then(oversized);
        let first = dispatch_new(&ledger, head, "rank-0");
        let blocked = blocked.unwrap_or_else(oversized);
        assert!(claim(&ledger, &blocked).is_none());
        let small = (!queued).then(|| retain(&ledger, Some(15)));
        ledger.complete(&first, true, false, Some(100), None);
        assert!(claim(&ledger, &blocked).is_none());
        drop(blocked);
        if let Some(small) = small {
            ledger.tick();
            let next = claim(&ledger, &small).unwrap();
            assert_eq!(next.target_id, first.target_id);
            ledger.complete(&small.finish(next), true, true, None, None);
        }
        assert!(ledger.state.lock().runtime.request_pool_is_empty());
    }
}

#[test]
fn removing_a_shared_rank_in_one_model_does_not_unbind_another_model() {
    let ledger = ledger();
    install(&ledger, "other");
    let first = retain(&ledger, None);
    let task = first.binding_task().unwrap().unwrap();
    assert!(ledger.transaction().commit_binding(&task, "rank-0"));
    let change = ledger
        .transaction()
        .update_targets("other", Arc::from([]))
        .unwrap();
    assert!(change.affected.is_empty());
    let state = ledger.state.lock();
    assert_eq!(state.bindings.binding(&identity(None)), Some("rank-0"));
    assert!(state.rank_queues.contains_key("rank-0"));
    assert!(state.observations.contains_key("rank-0"));
}

#[test]
fn invalidating_an_active_model_discards_stale_shared_rank_observations() {
    let ledger = ledger();
    install(&ledger, "other");
    let first = retain(&ledger, Some(20));
    let dispatch = dispatch_new(&ledger, first, "rank-0");
    {
        let mut state = ledger.state.lock();
        let observation = state.observations.get_mut("rank-0").unwrap();
        observation.observed_at = Some(Instant::now());
        observation.estimated_active_program_tokens = Some(75.0);
        assert_eq!(observation.active_program_token_delta, 120.0);
    }
    replace_targets(&ledger, []);
    assert!(!ledger.dispatch_is_current(&dispatch));
    ledger.complete(&dispatch, true, true, None, None);
    let state = ledger.state.lock();
    assert_eq!(state.observations["rank-0"].active_program_token_delta, 0.0);
    assert!(state.observations["rank-0"]
        .estimated_active_program_tokens
        .is_none());
    assert_eq!(ledger.target_usage(&state, "rank-0", Instant::now()), 0.0);
}

#[test]
fn out_of_order_completion_preserves_the_remaining_attempts_budget() {
    for smaller_first in [false, true] {
        let ledger = ledger();
        let first = retain(&ledger, Some(500));
        let large = dispatch_new(&ledger, first, "rank-0");
        let second = retain(&ledger, Some(20));
        let dispatch = claim(&ledger, &second).unwrap();
        let small = second.finish(dispatch);
        let usage = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        assert_eq!(usage(), 600.0);
        let (done, live, remaining) = if smaller_first {
            (small, large, 600.0)
        } else {
            (large, small, 120.0)
        };
        ledger.complete(&done, true, false, Some(100), None);
        assert!(ledger.dispatch_is_current(&live));
        assert_eq!(usage(), remaining);
        ledger.complete(&live, true, true, Some(100), None);
        assert_eq!(usage(), 0.0);
    }
}

#[test]
fn abandoned_or_rejected_arrivals_leave_no_generation_or_fifo_entry() {
    for capacity_first_binding in [false, true] {
        let ledger = Admission::new(ProgramSchedulerConfig {
            capacity_first_binding,
            ..Default::default()
        });
        install(&ledger, "model");
        let arrive = || ledger.arrive(identity(None), ContextTokens::estimated(100), None);
        drop(arrive());
        let invalid = if capacity_first_binding {
            "rank-0"
        } else {
            "absent"
        };
        assert!(matches!(
            arrive().register(Some(invalid.into())),
            Err(ScheduleError::NoTargets)
        ));
        let state = ledger.state.lock();
        assert!(state.runtime.current(&identity(None)).is_none());
        assert!(state.runtime.request_pool_is_empty());
        assert!(state.decisions.is_empty() && state.capacity_waiters.is_empty());
        assert!(state.bindings.binding(&identity(None)).is_none());
    }
}
