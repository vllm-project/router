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

fn queue_named<'a>(ledger: &'a Admission, name: &str, output: Option<usize>) -> WaitingTurn<'a> {
    ledger
        .arrive(named_identity(name, output), 100.into(), None)
        .register(None)
        .unwrap()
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
    let turn = ledger
        .arrive(owner(), tokens.into(), None)
        .register(None)
        .unwrap();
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
async fn detached_legacy_heads_rebind_when_only_prefill_recovers() {
    for global_queue in [false, true] {
        for tail in [false, true] {
            check_prefill_recovery(global_queue, false, true, tail).await;
        }
    }
}

#[tokio::test]
async fn bound_heads_switch_pairs_when_only_prefill_disappears() {
    for global_queue in [false, true] {
        for capacity_first in [true, false] {
            check_prefill_recovery(global_queue, capacity_first, false, false).await;
        }
    }
}

async fn check_prefill_recovery(
    global_queue: bool,
    capacity_first: bool,
    remove_decode: bool,
    tail: bool,
) {
    use crate::admission::BackendObservation;

    let mut config = ProgramSchedulerConfig {
        global_queue,
        capacity_first_binding: capacity_first,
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
    let turn = ledger
        .arrive(identity_in_pool("other", None, "other"), 100.into(), None)
        .register(None)
        .unwrap();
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
        let other = ledger
            .arrive(identity_in_pool("p", None, "other"), 100.into(), None)
            .register(None)
            .unwrap();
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
    let _cold = ledger
        .arrive(
            identity_in_pool("cold", None, "other"),
            ContextTokens::estimated(20_000),
            None,
        )
        .register(None)
        .unwrap();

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
fn only_global_waiters_needing_the_seat_trigger_segment_yield() {
    for (global, spare, output, priority, yields) in [
        (false, false, 100, 0, false),
        (true, true, 100, 0, false),
        (true, false, 20_000, 0, false),
        (true, false, 100, -1, false),
        (true, false, 100, 0, true),
    ] {
        let mut ledger = ledger();
        ledger.config.global_queue = global;
        ledger.config.progress_ttl.max_segment_rounds = 1;
        let dispatch = run_owner(&ledger, 100);
        if spare {
            add_second_rank(&ledger);
        }
        let id = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"cold","priority":priority,"expected_output_length":output
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let cold = ledger.arrive(id, 100.into(), None).register(None).unwrap();
        ledger.complete(&dispatch, true, false, Some(100), None);
        assert_eq!(
            ledger.state.lock().decisions[dispatch.program()].last_pause_reason,
            yields
                .then_some(crate::admission::scheduler_state::ProgramPauseReason::MaxSegmentYield)
        );
        if yields {
            let task = cold.binding_task().unwrap().unwrap();
            // Even if the owner returns while first placement is being scored,
            // the existing one-shot yield order still applies.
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
fn placement_uses_only_fresh_running_counts_in_worker_order() {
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

#[test]
fn unbound_heads_use_the_existing_force_deadline_for_growth_only() {
    for pd_mode in [false, true] {
        for global in [false, true] {
            let mut config = ProgramSchedulerConfig {
                capacity_first_binding: true,
                global_queue: global,
                pd_mode,
                admission_waiting_request_threshold: 2,
                ..Default::default()
            };
            config.progress_ttl.token_capacity = Some(10_000);
            config.progress_ttl.stats_window_size = 1;
            let ledger = Admission::new(config);
            install(&ledger, "model");
            let observe = |waiting| {
                let mut raw = observation(0., 0);
                raw.waiting_requests = Some(waiting);
                ledger.apply_observations(ledger.begin_observation(&[target(0)]), [raw]);
            };
            observe(0);
            ledger
                .state
                .lock()
                .rank_factors
                .get_mut("rank-0")
                .unwrap()
                .push_request(
                    crate::admission::RequestSample {
                        prompt_tokens: 8_100,
                        completion_tokens: 10,
                        cached_prompt_tokens: 4_100,
                        context_growth_tokens: Some(4_000),
                        e2e_seconds: 1.,
                        decode_seconds: Some(1.),
                        queue_seconds: 0.,
                        rounds_since_ttl_pause: 2,
                        finished_at: Instant::now(),
                    },
                    1,
                );
            let ordinary = retain(&ledger, Some(10));
            assert!(ordinary.binding_task().unwrap().is_none());
            let expired = |name, output| {
                let id = ProgramIdentity::from_request(
                    None,
                    Some(&json!({"vllm_xargs":{"agentic_context":{
                        "program_id":name,"deadline_seconds":0,"expected_output_length":output
                    }}})),
                    Some("model"),
                )
                .unwrap()
                .unwrap();
                ledger.arrive(id, 100.into(), None).register(None).unwrap()
            };
            let cold = expired("cold", 10);
            let oversized = expired("oversized", 20_000);
            assert!(oversized.binding_task().unwrap().is_none());
            let task = cold.binding_task().unwrap().unwrap();
            observe(2);
            assert!(!ledger.transaction().commit_binding(&task, "rank-0"));
            observe(0);
            assert!(ledger.transaction().commit_binding(&task, "rank-0"));
            assert!(claim(&ledger, &cold).is_some());
        }
    }
}

#[test]
fn retained_growth_replays_ordinary_admission_without_rebinding() {
    // Blog d6d2811e: only a larger reservation must pass ordinary admission.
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
            let register = || {
                ledger
                    .arrive(owner_with_budget(Some(output)), prompt.into(), None)
                    .register(None)
                    .unwrap()
            };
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
            let window = ledger.config.progress_ttl.stats_window_size;
            {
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
    let turn = |name: &str, prompt: usize| {
        ledger
            .arrive(retained_identity(name, None), prompt.into(), None)
            .register(None)
            .unwrap()
    };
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
        let head = ledger
            .arrive(owner_with_budget(Some(300)), 7000.into(), None)
            .register(None)
            .unwrap();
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

fn budget_scheduler(capacity_first_binding: bool, low: f64) -> ProgramScheduler {
    let mut config = ProgramSchedulerConfig {
        capacity_first_binding,
        max_active_programs_per_target: 2,
        ..Default::default()
    };
    config.progress_ttl.token_capacity = Some(1_000);
    config.progress_ttl.low_watermark_ratio = low;
    config.progress_ttl.high_watermark_ratio = 1.0;
    config.progress_ttl.decode_buffer_tokens = 100;
    ProgramScheduler::new(config)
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
async fn legacy_output_shrink_cannot_spend_an_unmeasured_reservation() {
    // A successor can take over at settlement, at claim or on cancellation.
    for (queued, cancel, late_sample) in [
        (false, false, false),
        (true, false, true),
        (false, true, false),
    ] {
        let scheduler = budget_scheduler(false, 1.0);
        let ledger = scheduler.test_ledger();
        let targets = [target(0)];
        // Also exercise an explicit budget shrinking to the default during TTL.
        let initial = owner_with_budget(cancel.then_some(500));
        let first = scheduler
            .acquire(initial, 100, &targets, None)
            .await
            .unwrap();
        let mut epoch = Some(ledger.begin_observation(&targets));
        let mut sample = || ledger.apply_observations(epoch.take().unwrap(), [observation(0.1, 1)]);
        if !late_sample {
            sample();
        }
        let register = || queue_named(ledger, "owner", Some(20));
        let waiting = queued.then(register);
        scheduler.complete(&first, true, false, Some(100), None);
        let mut peer = Box::pin(scheduler.acquire(identity(Some(850)), 100, &targets, None));
        assert!(futures::poll!(&mut peer).is_pending());
        let cancelled = cancel.then(|| queue_named(ledger, "owner", None));
        let turn = waiting.unwrap_or_else(register);
        drop(cancelled);
        let dispatch = claim(ledger, &turn).unwrap();
        if late_sample {
            sample();
        }
        // The successor needs 120. A 950-token peer must still wait.
        assert!(futures::poll!(&mut peer).is_pending());
        assert_eq!(
            ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now()),
            120.0
        );
        scheduler.complete(&turn.finish(dispatch), true, true, Some(100), None);
        let peer = peer.now_or_never().unwrap().unwrap();
        scheduler.complete(&peer, true, true, Some(100), None);
    }
}

#[tokio::test]
async fn legacy_readmission_releases_only_the_shorter_heads_charge() {
    for cancel in [false, true] {
        let scheduler = budget_scheduler(false, 1.0);
        let ledger = scheduler.test_ledger();
        let targets = [target(0)];
        scheduler.sync_targets("model", &targets);
        ledger.apply_observations(ledger.begin_observation(&targets), [observation(0.0, 0)]);
        let usage = || ledger.target_usage(&ledger.state.lock(), "rank-0", Instant::now());
        let peer = scheduler
            .acquire(identity(None), 200, &targets, None)
            .await
            .unwrap();
        let first = scheduler
            .acquire(owner(), 600, &targets, None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(600), None);
        let next = queue_named(ledger, "owner", Some(200));
        assert!(claim(ledger, &next).is_none());
        assert_eq!(usage(), 600.0);
        if cancel {
            drop(next);
        } else {
            let dispatch = claim(ledger, &next).unwrap();
            scheduler.complete(&next.finish(dispatch), true, true, Some(100), None);
        }
        assert_eq!(usage(), 300.0);
        scheduler.complete(&peer, true, true, Some(200), None);
        assert_eq!(usage(), 0.0);
    }
}

#[tokio::test]
async fn claim_releases_capacity_to_waiters_before_the_next_tick() {
    for capacity_first_binding in [false, true] {
        let scheduler = budget_scheduler(capacity_first_binding, 0.9);
        let targets = [target(0)];
        let first = scheduler
            .acquire(owner(), 100, &targets, None)
            .await
            .unwrap();
        scheduler.complete(&first, true, false, Some(100), None);
        // A 750-token peer cannot share the retained 200 tokens under a 900-token cap.
        let mut peer = Box::pin(scheduler.acquire(identity(Some(650)), 100, &targets, None));
        assert!(futures::poll!(&mut peer).is_pending());
        // Either pause a 950-token return or shrink its legacy reservation to 120.
        let output = if capacity_first_binding { 850 } else { 20 };
        let next = queue_named(scheduler.test_ledger(), "owner", Some(output));
        let claimed = scheduler.claim_dispatch(next.handle());
        assert_eq!(claimed.is_none(), capacity_first_binding);
        let peer = peer.now_or_never().expect("peer notified").unwrap();
        scheduler.complete(&peer, true, true, Some(100), None);
        if let Some(dispatch) = claimed {
            scheduler.complete(&next.finish(dispatch), true, true, Some(100), None);
        }
    }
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
fn a_later_budget_cannot_replace_the_head_or_bypass_the_next_capacity_check() {
    for output in [None, Some(20)] {
        let ledger = ledger();
        let head = retain(&ledger, output);
        let tail = retain(&ledger, Some(20_000));
        let dispatch = dispatch_new(&ledger, head, "rank-0");
        assert!(claim(&ledger, &tail).is_none());
        ledger.complete(&dispatch, true, false, Some(100), None);
        assert!(claim(&ledger, &tail).is_none());
        drop(tail);
        assert!(ledger.state.lock().runtime.request_pool_is_empty());
    }
}

#[test]
fn completing_an_overlapping_turn_does_not_erase_the_waiters_output_budget() {
    let ledger = ledger();
    let first = retain(&ledger, Some(12));
    let dispatch = dispatch_new(&ledger, first, "rank-0");
    let blocked = retain(&ledger, Some(20_000));
    assert!(claim(&ledger, &blocked).is_none());
    let small = retain(&ledger, Some(15));
    ledger.complete(&dispatch, true, false, Some(100), None);
    assert!(claim(&ledger, &blocked).is_none());
    drop(blocked);
    ledger.tick();
    let next = claim(&ledger, &small).unwrap();
    let next = small.finish(next);
    assert_eq!(next.target_id, dispatch.target_id);
    ledger.complete(&next, true, true, None, None);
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
