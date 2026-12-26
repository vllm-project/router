#![cfg(all(test, feature = "cpu", feature = "ready"))]

//! Exercise ledger decisions with plain target IDs. No router or policy is needed.
use super::*;
use crate::admission::WaitingTurn;
use crate::program_core::binding::ProgramTargetEligibility;
use crate::program_core::ProgramDispatch;
use crate::program_scheduling::{ContextTokens, ProgramSchedulerConfig, ProgramTarget};
use crate::routers::program::ProgramScheduler;
use futures::FutureExt;
use serde_json::json;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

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
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":"owner","expected_resume":true,"kv_retention_ttl_seconds":60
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
    scheduler.complete(&peer, true, true, Some(100), None);
    if remove_decode {
        scheduler.sync_targets("model", &targets[1..]);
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
async fn rejected_scoring_attempt_does_not_demote_the_next_attempt() {
    use crate::program_scheduling::{ProgramBindingStrategy, SessionRankScorer};
    use std::sync::atomic::AtomicBool;

    struct Scorer<'a> {
        ledger: &'a Admission,
        first: AtomicBool,
        missing: bool,
    }

    #[async_trait::async_trait]
    impl SessionRankScorer for Scorer<'_> {
        async fn recommend(
            &self,
            ranks: &[ProgramBindingCandidate],
        ) -> Result<Option<String>, ScheduleError> {
            let mut state = self.ledger.state.lock();
            let start = state.binding_started.values_mut().next().unwrap();
            if self.first.swap(false, Ordering::Relaxed) {
                *start = Instant::now() - Duration::from_secs(60);
                return Ok((!self.missing).then(|| "invalid-rank".to_owned()));
            }
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "stale scoring window"
            );
            Ok(Some(ranks[0].target_id.clone()))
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
            ledger,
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
        assert!(ledger.state.lock().binding_started.is_empty());
    }
}

#[test]
fn a_new_binding_and_a_resume_share_the_rank_by_head_arrival() {
    for new_first in [true, false] {
        let ledger = ledger();
        let queue = |name| queue_named(&ledger, name, Some(10));
        let run = |turn| dispatch_new(&ledger, turn, "rank-0");
        let returning = run(queue("returning"));
        ledger.complete(&returning, true, false, Some(100), None);
        let holder = run(queue("holder"));
        let (new, resume) = if new_first {
            let new = queue("new");
            (new, queue("returning"))
        } else {
            let resume = queue("returning");
            (queue("new"), resume)
        };
        ledger.complete(&holder, true, true, Some(100), None);
        let ready = claim(&ledger, &resume);
        assert_eq!(ready.is_none(), new_first);
        assert_eq!(new.binding_task().unwrap().is_some(), new_first);
    }
}

#[test]
fn cold_scoring_protects_one_rank_then_yields_to_ready_resumes() {
    let ledger = ledger();
    add_second_rank(&ledger);
    let queue = |name| queue_named(&ledger, name, None);
    let run = |name, rank| dispatch_new(&ledger, queue(name), rank);
    for (name, rank) in [("left", "rank-0"), ("right", "rank-1")] {
        ledger.complete(&run(name, rank), true, false, Some(100), None);
    }
    let left = run("hold-left", "rank-0");
    let right = run("hold-right", "rank-1");
    let cold = queue("cold");
    let resume_left = queue("left");
    let resume_right = queue("right");
    ledger.complete(&left, true, true, Some(100), None);
    let pending_score = cold.binding_task().unwrap().unwrap();
    ledger.complete(&right, true, true, Some(100), None);

    let dispatch = claim(&ledger, &resume_right).unwrap();
    assert_eq!(dispatch.target_id, "rank-1");
    assert!(claim(&ledger, &resume_left).is_none());
    {
        let mut state = ledger.state.lock();
        // Model an outstanding score that has used its protection window.
        state.binding_started.insert(
            cold.handle().program().clone(),
            Instant::now() - Duration::from_secs(60),
        );
        assert!(ledger.schedule_waiting(&mut state, Instant::now()));
    }
    let dispatch = claim(&ledger, &resume_left).unwrap();
    assert_eq!(dispatch.target_id, "rank-0");
    assert!(!ledger
        .transaction()
        .commit_binding(&pending_score, "rank-0"));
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
fn completed_segment_yields_only_for_a_cold_head_that_needs_and_can_use_the_slot() {
    use crate::admission::scheduler_state::ProgramPauseReason;
    for global_queue in [false, true] {
        for (tokens, alternative, should_yield) in [
            (100, false, true),
            (20_000, false, false),
            (100, true, false),
        ] {
            let mut ledger = ledger();
            ledger.config.global_queue = global_queue;
            ledger.config.progress_ttl.max_segment_rounds = 1;
            if alternative {
                add_second_rank(&ledger);
            }
            let dispatch = run_owner(&ledger, 100);
            let cold = retain(&ledger, Some(tokens));
            ledger.complete(&dispatch, true, false, Some(100), None);
            assert_eq!(
                ledger.state.lock().decisions[dispatch.program()].last_pause_reason,
                should_yield.then_some(ProgramPauseReason::MaxSegmentYield)
            );
            if should_yield {
                let next = cold.binding_task().unwrap().unwrap();
                assert!(ledger.transaction().commit_binding(&next, "rank-0"));
            }
        }
    }
}

#[test]
fn segment_yield_reprojects_a_forced_cold_head_before_smaller_waiters() {
    let mut ledger = ledger();
    ledger.config.max_active_programs_per_target = 2;
    ledger.config.progress_ttl.max_segment_rounds = 1;
    ledger.config.progress_ttl.token_capacity = Some(1_000);
    ledger.config.progress_ttl.low_watermark_ratio = 1.0;
    let dispatch = run_owner(&ledger, 490);
    let forced = retain(&ledger, Some(700));
    ledger
        .state
        .lock()
        .decisions
        .get_mut(forced.handle().program())
        .unwrap()
        .force_resume_deadline = Some(Instant::now());
    let small = queue_named(&ledger, "small", Some(200));
    assert!(forced.binding_task().unwrap().is_none());
    let stale = small.binding_task().unwrap().unwrap();
    ledger.complete(&dispatch, true, false, Some(490), None);
    assert!(!ledger.transaction().commit_binding(&stale, "rank-0"));
    let ready = forced.binding_task().unwrap().unwrap();
    assert!(ledger.transaction().commit_binding(&ready, "rank-0"));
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
        let next = claim(&ledger, &turn).expect("100 + 300 fits the retained seat");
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
        let sample = crate::admission::BackendObservation {
            target_id: "rank-0".into(),
            base_url: target(0).base_url,
            dp_rank: Some(0),
            kv_cache_usage: Some(0.2),
            running_requests: Some(2),
            waiting_requests: Some(0),
            observed_at: Instant::now(),
        };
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
        let next = claim(&ledger, &turn).unwrap();
        assert_eq!(usage(), 400.0);
        ledger.complete(&turn.finish(next), true, true, None, None);
    }
}

#[tokio::test]
async fn claim_releases_capacity_to_waiters_before_the_next_tick() {
    for capacity_first_binding in [false, true] {
        let mut config = ProgramSchedulerConfig {
            capacity_first_binding,
            max_active_programs_per_target: 2,
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1_000);
        config.progress_ttl.low_watermark_ratio = 0.9;
        config.progress_ttl.decode_buffer_tokens = 100;
        let scheduler = ProgramScheduler::new(config);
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
    let first = run_owner(&ledger, 9_800);
    ledger.complete(&first, true, false, Some(9_800), None);
    let waiter = retain(&ledger, Some(900));
    assert!(waiter.binding_task().unwrap().is_none());
    let mut wake = Box::pin(waiter.handle().notified());
    assert!(futures::poll!(&mut wake).is_pending());
    let turn = queue_named(&ledger, "owner", None);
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
