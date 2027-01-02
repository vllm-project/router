//! Tree-affinity DP admission with conservative backend-usage accounting.
//! Reserve each unfinished request's tree-estimated cost in addition to observed
//! backend occupancy; do not assume a metrics scrape has covered backend waiters.
//! The tree supplies pair values, never a binding or a native admission gate.
use super::resume_dp::{self, OptionValue};
use super::scheduler_admission::RankAdmissionPlan;
use super::scheduler_state::{ProgramPauseReason, ProgramSchedulerState};
use super::{Admission, ProgramResumeOrder, ProgramState, ProgramStatus};
use std::time::Instant;

// Bound prefix pricing and matrix allocation independently of the DP frontier.
const TAO_CANDIDATE_BATCH: usize = 128;

impl Admission {
    pub(crate) fn uses_tao_admission(&self) -> bool {
        self.config.resume_order == ProgramResumeOrder::DpAdmissionTAO
    }

    pub(super) fn tao_token_capacity(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        now: Instant,
    ) -> Option<usize> {
        let o = state.observations.get(target)?;
        (self.observation_is_fresh(o, now)
            && self.backend_unavailable_tokens(state, target).is_some())
        .then_some(o.backend_token_capacity)
        .flatten()
        .filter(|c| *c > 0)
    }

    // Freeze the selected cost until the request finishes. Inserting its prefix
    // into the tree must not turn its outstanding reservation into a zero cost.
    pub(super) fn tao_reserved_tokens(&self, state: &ProgramSchedulerState, target: &str) -> usize {
        state
            .runtime
            .iter_views()
            .filter(|v| {
                v.state == ProgramState::Active
                    && v.placement == Some(target)
                    && (v.in_flight_requests > 0 || v.waiting_requests > 0)
            })
            .filter_map(|v| state.decisions.get(v.reference)?.tao_reserved_tokens)
            .fold(0usize, usize::saturating_add)
    }

    /// Observed unavailable reference tokens, including the null-block correction
    /// already applied by the metrics converter. Missing/invalid usage is unknown,
    /// not an empty backend. Freshness is checked by tao_token_capacity.
    pub(super) fn backend_unavailable_tokens(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
    ) -> Option<usize> {
        let o = state.observations.get(target)?;
        let total = o.backend_token_capacity.filter(|c| *c > 0)?;
        let available = o.backend_available_tokens?;
        if !available.is_finite() || available < 0.0 || available > total as f64 {
            return None;
        }
        Some(total.saturating_sub(available.floor() as usize))
    }

    /// Accounted KV tokens on `target`.
    ///
    /// Default TAO (`tao_non_double_counting_accounting == false`) keeps every
    /// in-flight reservation added to `backend_unavailable_tokens` (2x conservative).
    /// When `tao_non_double_counting_accounting == true`, uses closed-loop
    /// post-observation delta accounting:
    /// - When the backend has no waiting queue (`waiting_requests == 0`) and
    ///   `kv_cache_usage < 0.85`, accounts `max(backend_unavailable + post_obs_debits, reserved)`
    ///   so physical KV already reflected in the scrape is counted once, not twice.
    /// - Under backend queueing (`waiting_requests > 0`) or high KV pressure
    ///   (`kv_cache_usage >= 0.85`), falls back to conservative
    ///   `backend_unavailable + reserved` so engine-queued waiters are never hidden.
    pub(super) fn tao_accounted_tokens(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
    ) -> usize {
        let backend_unavailable = self.backend_unavailable_tokens(state, target).unwrap_or(0);
        let reserved = self.tao_reserved_tokens(state, target);
        let backend_congested = state.observations.get(target).is_some_and(|o| {
            o.waiting_requests.unwrap_or(0) > 0 || o.kv_cache_usage.unwrap_or(0.0) >= 0.85
        });
        if !self.config.tao_non_double_counting_accounting || backend_congested {
            return backend_unavailable.saturating_add(reserved);
        }
        let post_obs_debits = state
            .observations
            .get(target)
            .map_or(0, |o| o.admitted_token_debits.max(0.0).ceil() as usize);
        backend_unavailable
            .saturating_add(post_obs_debits)
            .max(reserved)
    }

    /// Reserve half the batch for earliest overdue requests; rotate the rest
    /// so infeasible overdue requests cannot hide the rest of a deep queue.
    /// Queue discovery/sorting still visits the waiters; prefix pricing is bounded.
    fn tao_candidate_batch(
        &self,
        state: &mut ProgramSchedulerState,
        pool: &str,
        mut queued: Vec<super::ProgramRef>,
        now: Instant,
    ) -> Vec<super::ProgramRef> {
        queued.sort_by(|a, b| a.program_id().cmp(b.program_id()));
        if queued.len() <= TAO_CANDIDATE_BATCH {
            return queued;
        }
        let mut overdue: Vec<_> = queued
            .iter()
            .filter_map(|p| {
                state.decisions[p]
                    .force_resume_deadline
                    .filter(|deadline| *deadline <= now)
                    .map(|d| (d, p.clone()))
            })
            .collect();
        overdue.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.program_id().cmp(b.1.program_id()))
        });
        let mut selected: Vec<_> = overdue
            .into_iter()
            .take(TAO_CANDIDATE_BATCH / 2)
            .map(|(_, p)| p)
            .collect();
        let start = state.tao_batch_cursor.get(pool).map_or(0, |last| {
            queued.partition_point(|p| p.program_id() <= last.as_str()) % queued.len()
        });
        for p in queued.iter().cycle().skip(start).take(queued.len()) {
            if selected.contains(p) {
                continue;
            }
            selected.push(p.clone());
            state
                .tao_batch_cursor
                .insert(pool.to_string(), p.program_id().to_string());
            if selected.len() == TAO_CANDIDATE_BATCH {
                break;
            }
        }
        selected.sort_by(|a, b| a.program_id().cmp(b.program_id()));
        selected
    }

    pub(super) fn schedule_tao_admission(
        &self,
        state: &mut ProgramSchedulerState,
        now: Instant,
    ) -> bool {
        // Returning active placements retain continuity when their next turn fits.
        // Keep a selected-but-not-yet-dispatched turn active; serialize requests
        // of one program so one reservation cannot cover multiple forwards.
        let returning: Vec<_> = state
            .runtime
            .iter_views()
            .filter(|v| {
                v.state == ProgramState::Active
                    && v.in_flight_requests == 0
                    && v.waiting_requests > 0
                    && state
                        .decisions
                        .get(v.reference)
                        .is_some_and(|d| d.tao_reserved_tokens.is_none())
            })
            .map(|v| v.reference.clone())
            .collect();
        for p in returning {
            // A return can arrive between ticks, after retain_request changed
            // Acting to Reasoning. Do not revive an already expired lease.
            if state.decisions[&p]
                .ttl_deadline
                .is_some_and(|deadline| deadline <= now)
            {
                self.pause_idle(state, &p, ProgramPauseReason::TtlExpired, now);
                continue;
            }
            let target = state.runtime.view(&p).and_then(|v| v.placement).unwrap();
            let total = state.runtime.front_request_context(&p).unwrap_or(0);
            let text = state.runtime.front_routing_text(&p).unwrap_or_default();
            let cached =
                self.selector
                    .estimated_cached_tokens(p.model_pool(), text, &target, total);
            let cost = total - cached;
            let fits = self
                .tao_token_capacity(state, &target, now)
                .is_some_and(|capacity| {
                    cost <= capacity.saturating_sub(self.tao_accounted_tokens(state, &target))
                });
            if fits {
                let decision = state.decisions.get_mut(&p).unwrap();
                decision.tao_reserved_tokens = Some(cost);
                decision.ttl_deadline = None;
                if self.config.tao_non_double_counting_accounting {
                    Self::adjust_usage(state, &target, cost as f64);
                }
                state.runtime.notify_front(&p);
            } else {
                self.pause_idle(state, &p, ProgramPauseReason::CapacityRepair, now);
            }
        }
        let mut pools: Vec<_> = state.model_targets.keys().cloned().collect();
        pools.sort();
        let mut changed = false;
        for pool in pools {
            let targets: Vec<_> = state.model_targets[&pool]
                .iter()
                .filter(|t| {
                    state.targets.contains_key(*t)
                        && self.tao_token_capacity(state, t, now).is_some()
                })
                .cloned()
                .collect();
            let queued: Vec<_> = state
                .runtime
                .iter_views()
                .filter(|v| {
                    v.reference.model_pool() == pool
                        && v.state == ProgramState::Paused
                        && v.status == ProgramStatus::Reasoning
                        && v.waiting_requests > 0
                })
                .map(|v| v.reference.clone())
                .collect();
            let queued = self.tao_candidate_batch(state, &pool, queued, now);
            let mut budgets: Vec<_> = targets
                .iter()
                .map(|t| {
                    (
                        self.tao_token_capacity(state, t, now)
                            .unwrap()
                            .saturating_sub(self.tao_accounted_tokens(state, t)),
                        queued.len(),
                    )
                })
                .collect();
            let mut assignments = Vec::new();
            let mut options: Vec<Vec<OptionValue>> = queued
                .iter()
                .map(|p| {
                    let total = state.runtime.front_request_context(p).unwrap_or(0);
                    let text = state.runtime.front_routing_text(p).unwrap_or_default();
                    targets
                        .iter()
                        .enumerate()
                        .map(|(target_index, t)| {
                            let cached = self
                                .selector
                                .estimated_cached_tokens(&pool, text, t, total);
                            let cost = total - cached;
                            let index = assignments.len();
                            assignments.push((p.clone(), t.clone(), total, cached, cost));
                            OptionValue {
                                target: target_index,
                                tokens: cost,
                                value: (cached as u128, total as u128),
                                index,
                            }
                        })
                        .collect()
                })
                .collect();
            // Deadlines affect admission order, never permission to exceed
            // capacity. Choose the best feasible backend for each overdue
            // request, then optimize the remaining candidates and budget.
            let mut overdue: Vec<_> = queued
                .iter()
                .enumerate()
                .filter_map(|(index, program)| {
                    state.decisions[program]
                        .force_resume_deadline
                        .filter(|deadline| *deadline <= now)
                        .map(|deadline| (deadline, index))
                })
                .collect();
            overdue.sort_unstable();
            let mut selected = Vec::new();
            for (_, index) in overdue {
                let chosen = options[index]
                    .iter()
                    .filter(|option| {
                        let (tokens, slots) = budgets[option.target];
                        slots > 0 && option.tokens <= tokens
                    })
                    .max_by_key(|option| (option.value, std::cmp::Reverse(option.target)));
                if let Some(option) = chosen {
                    budgets[option.target].0 -= option.tokens;
                    budgets[option.target].1 -= 1;
                    selected.push((option.index, true));
                    options[index].clear();
                }
            }
            selected.extend(
                resume_dp::solve(&options, &budgets, &self.config)
                    .into_iter()
                    .map(|index| (index, false)),
            );
            for (index, overdue) in selected {
                let (p, t, total, cached, cost) = &assignments[index];
                let plan = RankAdmissionPlan {
                    used_tokens: self.tao_accounted_tokens(state, t) as f64,
                    required_tokens: *cost as f64,
                    reserve_tokens: 0.0,
                    capacity_tokens: self.tao_token_capacity(state, t, now),
                    forced: overdue,
                    batch_gain: false,
                };
                if self.commit_admission(state, p, t, plan, now) {
                    state.decisions.get_mut(p).unwrap().tao_reserved_tokens = Some(*cost);
                    tracing::info!(event="tao_admission",program=%p.redacted_id(),target=t,
                        total_tokens=total,estimated_cached_tokens=cached,reserved_tokens=cost,
                        backend_token_capacity=?self.tao_token_capacity(state,t,now),
                        backend_unavailable_tokens=?self.backend_unavailable_tokens(state,t),
                        router_reserved_tokens=self.tao_reserved_tokens(state,t),
                        admission_headroom_tokens=?self.dynamic_headroom(state,t,now),
                        "DP selected program/backend pair from prefix-tree value");
                    changed = true;
                }
            }
        }
        changed
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::super::{
        BackendObservation, ProgramIdentity, ProgramRequestHandle, ProgramSchedulerConfig,
        ProgramTarget, ProgramUsageObservation,
    };
    use super::*;
    use crate::program_core::ProgramBindingStrategy;
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;
    fn setup(capacities: &[usize]) -> ProgramScheduler {
        let mut cfg = ProgramSchedulerConfig {
            dynamic_token_capacity: true,
            global_queue: true,
            resume_order: ProgramResumeOrder::DpAdmissionTAO,
            binding_strategy: ProgramBindingStrategy::CacheAware,
            dp_capacity_quantum: 1,
            max_active_programs_per_target: 1,
            ..Default::default()
        };
        cfg.progress_ttl.decode_buffer_tokens = 99999; // Not an input to this cost.
        let s = ProgramScheduler::new(cfg);
        let targets: Vec<_> = capacities
            .iter()
            .enumerate()
            .map(|(i, _)| ProgramTarget {
                id: format!("t{i}"),
                base_url: format!("http://t{i}"),
                dp_rank: None,
            })
            .collect();
        s.sync_targets("m", &targets);
        s.apply_observations(
            s.begin_observation(&targets),
            capacities
                .iter()
                .enumerate()
                .map(|(i, c)| BackendObservation {
                    target_id: format!("t{i}"),
                    base_url: format!("http://t{i}"),
                    dp_rank: None,
                    token_capacity: Some(*c + 1),
                    num_gpu_blocks: Some(*c + 1),
                    kv_cache_usage: Some(0.0),
                    running_requests: Some(100),
                    waiting_requests: Some(100),
                    observed_at: Instant::now(),
                }),
        );
        s
    }
    fn identity(id: &str) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(
                &json!({"vllm_xargs":{"agentic_context":{"program_id":id,"expected_resume":true}}}),
            ),
            Some("m"),
        )
        .unwrap()
        .unwrap()
    }

    fn enqueue(
        s: &ProgramScheduler,
        id: &str,
        total: impl Into<super::super::ContextTokens>,
        text: &str,
    ) -> ProgramRequestHandle {
        let total = total.into();
        let identity = identity(id);
        let mut st = s.test_ledger().state.lock();
        let now = Instant::now();
        let h = st.runtime.retain_request(&identity, total, Some(text), now);
        s.ensure_decision_state(
            &mut st,
            &identity,
            h.program().clone(),
            total,
            now,
            Some(text),
        );
        h
    }
    fn seed(s: &ProgramScheduler, h: &ProgramRequestHandle, text: &str, target: &str) {
        s.test_ledger()
            .selector
            .dispatched(h.program().model_pool(), text, target);
    }
    #[tokio::test]
    async fn terminal_turn_cancels_tao_successors_and_releases_reservation() {
        use futures::FutureExt;
        let s = setup(&[100]);
        let targets = [ProgramTarget {
            id: "t0".into(),
            base_url: "http://t0".into(),
            dp_rank: None,
        }];
        let acquire = || s.acquire(identity("p"), 60, &targets, Some("prompt".into()));
        let first = acquire().await.unwrap();
        let mut next = std::pin::pin!(acquire());
        let mut tail = std::pin::pin!(acquire());
        assert!(futures::poll!(&mut next).is_pending());
        assert!(futures::poll!(&mut tail).is_pending());
        s.complete(&first, true, true, None, None);
        {
            let state = s.test_ledger().state.lock();
            assert!(state.runtime.request_pool_is_empty());
            assert!(state.runtime.view(first.program()).is_none());
            assert!(!state.decisions.contains_key(first.program()));
            assert_eq!(s.test_ledger().tao_reserved_tokens(&state, "t0"), 0);
        }
        let fresh = acquire().await.unwrap();
        assert_ne!(fresh.program(), first.program());
        for waiter in [next, tail] {
            assert!(matches!(
                waiter.now_or_never(),
                Some(Err(super::super::ScheduleError::ProgramTerminated))
            ));
        }
        s.complete(&fresh, true, true, None, None);
    }

    #[test]
    fn kv_admission_uses_the_applied_input_fact_not_the_original_estimate() {
        use crate::program_core::{ContextTokens, TokenFacts, TokenizerFingerprint};
        let fingerprint = TokenizerFingerprint::from_parts(&["model", "prepared"]);
        // Arrival resolution has already selected which fact is applicable.
        let exact =
            ContextTokens::from_prepared(TokenFacts::client_token_ids(60, fingerprint), 600);
        for (context, admitted) in [(exact, true), (ContextTokens::estimated(600), false)] {
            let s = setup(&[100]);
            let handle = enqueue(&s, "fact", context, "prompt");
            let mut state = s.test_ledger().state.lock();
            assert_eq!(s.test_ledger().schedule_waiting(&mut state, Instant::now()), admitted);
            assert_eq!(
                state.runtime.placement(handle.program()).is_some(),
                admitted
            );
            assert_eq!(
                state.decisions[handle.program()].tao_reserved_tokens,
                admitted.then_some(60),
            );
        }
    }

    #[test]
    fn overdue_requests_use_deadline_order_before_cache_value() {
        let s = setup(&[100]);
        let older = enqueue(&s, "z-older", 60, "older");
        let later = enqueue(&s, "a-later", 300, "abcdefghij");
        seed(&s, &later, "abcdefgh", "t0");
        let now = Instant::now();
        let mut st = s.test_ledger().state.lock();
        st.decisions
            .get_mut(older.program())
            .unwrap()
            .force_resume_deadline = Some(now - std::time::Duration::from_secs(2));
        st.decisions
            .get_mut(later.program())
            .unwrap()
            .force_resume_deadline = Some(now - std::time::Duration::from_secs(1));
        assert!(s.test_ledger().schedule_waiting(&mut st, now));
        assert_eq!(st.runtime.placement(older.program()), Some("t0"));
        assert_eq!(st.runtime.placement(later.program()), None);
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 60);
    }

    #[test]
    fn overdue_oversized_request_does_not_block_remaining_dp_budget() {
        let s = setup(&[100]);
        let oversized = enqueue(&s, "oversized", 101, "oversized");
        let due = enqueue(&s, "due", 60, "due");
        let hit = enqueue(&s, "hit", 200, "abcdefghij");
        let miss = enqueue(&s, "miss", 40, "other");
        seed(&s, &hit, "abcdefgh", "t0");
        let now = Instant::now();
        let mut st = s.test_ledger().state.lock();
        st.decisions
            .get_mut(oversized.program())
            .unwrap()
            .force_resume_deadline = Some(now - std::time::Duration::from_secs(2));
        st.decisions
            .get_mut(due.program())
            .unwrap()
            .force_resume_deadline = Some(now);
        st.decisions
            .get_mut(hit.program())
            .unwrap()
            .force_resume_deadline = Some(now + std::time::Duration::from_secs(1));
        assert!(s.test_ledger().schedule_waiting(&mut st, now));
        assert_eq!(st.runtime.placement(oversized.program()), None);
        assert_eq!(st.runtime.placement(due.program()), Some("t0"));
        assert_eq!(st.runtime.placement(hit.program()), Some("t0"));
        assert_eq!(st.runtime.placement(miss.program()), None);
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 100);
    }

    #[test]
    fn overdue_request_uses_best_feasible_backend_without_dp_quantization() {
        let mut s = setup(&[40, 80, 80]);
        s.test_ledger_mut().config.dp_capacity_quantum = 512;
        let due = enqueue(&s, "due", 100, "abcdefghij");
        seed(&s, &due, "abcde", "t0");
        seed(&s, &due, "abcd", "t1");
        seed(&s, &due, "abc", "t2");
        let now = Instant::now();
        let mut st = s.test_ledger().state.lock();
        st.decisions
            .get_mut(due.program())
            .unwrap()
            .force_resume_deadline = Some(now);
        assert!(s.test_ledger().schedule_waiting(&mut st, now));
        assert_eq!(st.runtime.placement(due.program()), Some("t1"));
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 0);
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t1"), 60);
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t2"), 0);
    }

    #[test]
    fn overdue_request_still_requires_fresh_backend_capacity() {
        let s = setup(&[100]);
        let due = enqueue(&s, "due", 60, "due");
        let now = Instant::now();
        let mut st = s.test_ledger().state.lock();
        st.decisions
            .get_mut(due.program())
            .unwrap()
            .force_resume_deadline = Some(now);
        assert!(!s.test_ledger().schedule_waiting(&mut st, now + s.test_ledger().config.metrics_interval * 4));
        assert_eq!(st.runtime.placement(due.program()), None);
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 0);
    }

    #[test]
    fn tree_cost_ignores_prior_cached_feedback_and_native_request_count_gates() {
        let s = setup(&[100]);
        let h = enqueue(&s, "p", 1000, "abcdefghij");
        seed(&s, &h, "abcdefghi", "t0");
        s.test_ledger().state
            .lock()
            .decisions
            .get_mut(h.program())
            .unwrap()
            .shared_prefix_tokens = 0;
        let mut st = s.test_ledger().state.lock();
        assert!(s.test_ledger().schedule_waiting(&mut st, Instant::now()));
        assert_eq!(st.decisions[h.program()].tao_reserved_tokens, Some(100));
        assert_eq!(s.test_ledger().target_capacity(&st, "t0", Instant::now()), Some(101));
        // Once dispatched, insertion of its full prefix cannot shrink its cost.
        s.test_ledger()
            .selector
            .dispatched(h.program().model_pool(), "abcdefghij", "t0");
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 100);
    }
    #[test]
    fn old_cached_feedback_cannot_admit_a_tree_miss() {
        let s = setup(&[100]);
        let h = enqueue(&s, "p", 1000, "miss");
        s.test_ledger().state
            .lock()
            .decisions
            .get_mut(h.program())
            .unwrap()
            .shared_prefix_tokens = 1000;
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(h.program()).unwrap().state,
            ProgramState::Paused
        );
    }
    #[test]
    fn waiting_program_can_use_another_backends_cached_prefix_before_and_after_deadline() {
        for overdue in [false, true] {
            let s = setup(&[40, 40]);
            let h = enqueue(&s, "p", 100, "abcdefghij");
            seed(&s, &h, "abcdefgh", "t1");
            let now = Instant::now();
            let mut st = s.test_ledger().state.lock();
            let decision = st.decisions.get_mut(h.program()).unwrap();
            decision.last_target = Some("t0".into());
            decision.force_resume_deadline = overdue.then_some(now);
            assert!(s.test_ledger().schedule_waiting(&mut st, now));
            assert_eq!(st.runtime.placement(h.program()), Some("t1"));
            assert_eq!(st.decisions[h.program()].tao_reserved_tokens, Some(20));
        }
    }

    #[test]
    fn dp_prefers_tree_hit_value_over_larger_total_and_ignores_count_gate() {
        let s = setup(&[100]);
        let hit = enqueue(&s, "z-hit", 500, "abcdefghij");
        let miss = enqueue(&s, "a-miss", 100, "0123456789");
        seed(&s, &hit, "abcdefgh", "t0");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(hit.program()).unwrap().state,
            ProgramState::Active
        );
        assert_eq!(
            st.runtime.view(miss.program()).unwrap().state,
            ProgramState::Paused
        );
        drop(st);
        let free = enqueue(&s, "free", 100, "abcdefgh");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(free.program()).unwrap().state,
            ProgramState::Active
        );
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 100);
    }
    #[test]
    fn completion_releases_frozen_cost_and_returning_turn_goes_through_dp() {
        let s = setup(&[100]);
        let a = enqueue(&s, "a", 100, "aaa");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let d = s
            .test_ledger().state
            .lock()
            .runtime
            .admit_front(&a, "t0".into(), Instant::now())
            .unwrap();
        let b = enqueue(&s, "b", 100, "bbb");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        assert_eq!(
            s.test_ledger().state.lock().runtime.view(b.program()).unwrap().state,
            ProgramState::Paused
        );
        s.complete(&d, true, false, ProgramUsageObservation::default(), None);
        assert_eq!(
            s.test_ledger().state.lock().runtime.view(b.program()).unwrap().state,
            ProgramState::Active
        );
        let again = enqueue(&s, "a", 100, "new");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(again.program()).unwrap().state,
            ProgramState::Paused
        );
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 100);
    }
    #[test]
    fn scheduling_prices_only_one_bounded_batch_per_pass() {
        let s = setup(&[1000]);
        let handles: Vec<_> = (0..TAO_CANDIDATE_BATCH + 1)
            .map(|i| enqueue(&s, &format!("p{i:04}"), 1, "miss"))
            .collect();
        let mut st = s.test_ledger().state.lock();
        assert!(s.test_ledger().schedule_waiting(&mut st, Instant::now()));
        assert_eq!(
            handles
                .iter()
                .filter(|h| st.runtime.placement(h.program()).is_some())
                .count(),
            TAO_CANDIDATE_BATCH
        );
        assert!(s.test_ledger().schedule_waiting(&mut st, Instant::now()));
        assert!(handles
            .iter()
            .all(|h| st.runtime.placement(h.program()).is_some()));
    }

    #[test]
    fn candidate_batches_are_bounded_and_rotate_past_infeasible_overdue_waiters() {
        let s = setup(&[100]);
        let handles: Vec<_> = (0..TAO_CANDIDATE_BATCH * 3)
            .map(|i| enqueue(&s, &format!("p{i:04}"), 200, "miss"))
            .collect();
        let now = Instant::now();
        let mut st = s.test_ledger().state.lock();
        st.decisions
            .get_mut(handles[0].program())
            .unwrap()
            .force_resume_deadline = Some(now);
        let queued: Vec<_> = handles.iter().map(|h| h.program().clone()).collect();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..4 {
            let batch = s.test_ledger().tao_candidate_batch(&mut st, "m", queued.clone(), now);
            assert_eq!(batch.len(), TAO_CANDIDATE_BATCH);
            assert!(batch.contains(handles[0].program()));
            assert_eq!(
                batch.iter().collect::<std::collections::HashSet<_>>().len(),
                batch.len()
            );
            seen.extend(batch);
        }
        assert_eq!(seen.len(), queued.len());
    }

    #[test]
    fn active_return_that_no_longer_fits_gets_queue_deadline() {
        for expired in [false, true] {
            let s = setup(&[100]);
            let first = enqueue(&s, "return", 40, "old");
            s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
            let dispatch = s
                .test_ledger().state
                .lock()
                .runtime
                .admit_front(&first, "t0".into(), Instant::now())
                .unwrap();
            let now = Instant::now();
            {
                let mut st = s.test_ledger().state.lock();
                assert!(st
                    .runtime
                    .complete_request(&dispatch, ProgramUsageObservation::default()));
                let d = st.decisions.get_mut(first.program()).unwrap();
                d.tao_reserved_tokens = None;
                d.ttl_deadline = Some(if expired {
                    now
                } else {
                    now + std::time::Duration::from_secs(10)
                });
                assert!(d.queued_at.is_none());
                assert!(d.force_resume_deadline.is_none());
            }
            let again = enqueue(&s, "return", 120, "new");
            let mut st = s.test_ledger().state.lock();
            s.test_ledger().schedule_waiting(&mut st, now);
            assert_eq!(st.runtime.placement(again.program()), None);
            assert_eq!(st.decisions[again.program()].queued_at, Some(now));
            let deadline = st.decisions[again.program()].force_resume_deadline.unwrap();
            assert!(deadline > now);
            s.test_ledger().schedule_waiting(&mut st, now + std::time::Duration::from_millis(1));
            assert_eq!(st.decisions[again.program()].queued_at, Some(now));
            assert_eq!(
                st.decisions[again.program()].force_resume_deadline,
                Some(deadline)
            );
            drop(st);
            let competitor = enqueue(&s, "competitor", 180, "abcdef");
            seed(&s, &competitor, "ab", "t0");
            let mut st = s.test_ledger().state.lock();
            st.decisions
                .get_mut(competitor.program())
                .unwrap()
                .force_resume_deadline = Some(deadline + std::time::Duration::from_secs(10));
            let backend = st.observations.get_mut("t0").unwrap();
            backend.backend_token_capacity = Some(121);
            backend.backend_available_tokens = Some(120.0);
            backend.observed_at = Some(deadline);
            assert!(s.test_ledger().schedule_waiting(&mut st, deadline));
            // The overdue return wins the only feasible slot over a higher-hit candidate.
            assert_eq!(st.runtime.placement(again.program()), Some("t0"));
            assert_eq!(st.runtime.placement(competitor.program()), None);
        }
    }

    #[test]
    fn active_return_keeps_backend_even_when_other_tree_has_more_hits() {
        let s = setup(&[200, 200]);
        let first = enqueue(&s, "p", 100, "old");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let target = s
            .test_ledger().state
            .lock()
            .runtime
            .view(first.program())
            .unwrap()
            .placement
            .unwrap();
        let other = if target == "t0" { "t1" } else { "t0" };
        let dispatch = s
            .test_ledger().state
            .lock()
            .runtime
            .admit_front(&first, target.clone(), Instant::now())
            .unwrap();
        // Complete only runtime state to isolate a live, unexpired Acting placement.
        {
            let mut st = s.test_ledger().state.lock();
            assert!(st
                .runtime
                .complete_request(&dispatch, ProgramUsageObservation::default()));
            let d = st.decisions.get_mut(first.program()).unwrap();
            d.tao_reserved_tokens = None;
            d.ttl_deadline = Some(Instant::now() + std::time::Duration::from_secs(10));
        }
        let again = enqueue(&s, "p", 100, "new");
        seed(&s, &again, "new", other);
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime
                .view(again.program())
                .unwrap()
                .placement
                .as_deref(),
            Some(target.as_str())
        );
        assert_eq!(st.decisions[again.program()].tao_reserved_tokens, Some(100));
        assert!(st.decisions[again.program()].last_pause_reason.is_none());
        assert!(st.decisions[again.program()].ttl_deadline.is_none());
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, &target), 100);
    }
    #[test]
    fn expired_acting_placement_still_reenters_dp() {
        let s = setup(&[200, 200]);
        let first = enqueue(&s, "p", 100, "old");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let target = s
            .test_ledger().state
            .lock()
            .runtime
            .view(first.program())
            .unwrap()
            .placement
            .unwrap();
        let other = if target == "t0" { "t1" } else { "t0" };
        let dispatch = s
            .test_ledger().state
            .lock()
            .runtime
            .admit_front(&first, target.clone(), Instant::now())
            .unwrap();
        {
            let mut st = s.test_ledger().state.lock();
            assert!(st
                .runtime
                .complete_request(&dispatch, ProgramUsageObservation::default()));
            let d = st.decisions.get_mut(first.program()).unwrap();
            d.tao_reserved_tokens = None;
            d.ttl_deadline = Some(Instant::now());
        }
        s.tick();
        assert_eq!(
            s.test_ledger().state.lock().runtime.view(first.program()).unwrap().state,
            ProgramState::Paused
        );
        let again = enqueue(&s, "p", 100, "new");
        seed(&s, &again, "new", other);
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime
                .view(again.program())
                .unwrap()
                .placement
                .as_deref(),
            Some(other)
        );
    }
    #[test]
    fn stale_capacity_blocks_even_full_tree_hit() {
        let s = setup(&[100]);
        let h = enqueue(&s, "p", 100, "abc");
        seed(&s, &h, "abc", "t0");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now() + std::time::Duration::from_secs(60));
        assert_eq!(
            st.runtime.view(h.program()).unwrap().state,
            ProgramState::Paused
        );
    }
    #[test]
    fn total_token_value_breaks_equal_hit_ties() {
        let s = setup(&[100]);
        let small = enqueue(&s, "a", 60, "aaa");
        let large = enqueue(&s, "z", 100, "zzz");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(small.program()).unwrap().state,
            ProgramState::Paused
        );
        assert_eq!(
            st.runtime.view(large.program()).unwrap().state,
            ProgramState::Active
        );
    }
    #[test]
    fn repeated_observations_do_not_erase_dp_reservations() {
        let s = setup(&[100]);
        let a = enqueue(&s, "a", 70, "aaa");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let b = enqueue(&s, "b", 60, "bbb");
        for usage in [0.0, 1.0] {
            let targets = vec![ProgramTarget {
                id: "t0".into(),
                base_url: "http://t0".into(),
                dp_rank: None,
            }];
            s.apply_observations(
                s.begin_observation(&targets),
                [BackendObservation {
                    target_id: "t0".into(),
                    base_url: "http://t0".into(),
                    dp_rank: None,
                    token_capacity: Some(101),
                    num_gpu_blocks: Some(101),
                    kv_cache_usage: Some(usage),
                    running_requests: Some(0),
                    waiting_requests: Some(0),
                    observed_at: Instant::now(),
                }],
            );
            let mut st = s.test_ledger().state.lock();
            s.test_ledger().schedule_waiting(&mut st, Instant::now());
            assert_eq!(
                st.runtime.view(a.program()).unwrap().state,
                ProgramState::Active
            );
            assert_eq!(
                st.runtime.view(b.program()).unwrap().state,
                ProgramState::Paused
            );
            assert_eq!(
                s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()),
                Some(if usage == 0.0 { 30.0 } else { 0.0 })
            );
        }
    }

    fn observe_usage(s: &ProgramScheduler, target: &str, capacity: usize, usage: Option<f64>) {
        let targets = [ProgramTarget {
            id: target.into(),
            base_url: format!("http://{target}"),
            dp_rank: None,
        }];
        s.apply_observations(
            s.begin_observation(&targets),
            [BackendObservation {
                target_id: target.into(),
                base_url: format!("http://{target}"),
                dp_rank: None,
                token_capacity: Some(capacity + 1),
                num_gpu_blocks: Some(capacity + 1),
                kv_cache_usage: usage,
                running_requests: Some(0),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
    }

    #[test]
    fn conservative_backend_usage_blocks_admission_without_router_reservations() {
        let s = setup(&[100]);
        observe_usage(&s, "t0", 100, Some(1.0));
        let h = enqueue(&s, "cold", 1, "cold");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(h.program()).unwrap().state,
            ProgramState::Paused
        );
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 0);
        assert_eq!(s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()), Some(0.0));
    }

    #[test]
    fn conservative_backend_usage_and_reservations_survive_scrapes() {
        let s = setup(&[100]);
        observe_usage(&s, "t0", 100, Some(0.5));
        let a = enqueue(&s, "a", 30, "aaa");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let b = enqueue(&s, "b", 30, "bbb");
        {
            let mut st = s.test_ledger().state.lock();
            s.test_ledger().schedule_waiting(&mut st, Instant::now());
            assert_eq!(
                st.runtime.view(a.program()).unwrap().state,
                ProgramState::Active
            );
            assert_eq!(
                st.runtime.view(b.program()).unwrap().state,
                ProgramState::Paused
            );
            assert_eq!(s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()), Some(20.0));
        }
        observe_usage(&s, "t0", 100, Some(0.75));
        let st = s.test_ledger().state.lock();
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 30);
        assert_eq!(s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()), Some(0.0));
    }

    #[test]
    fn conservative_backend_usage_is_target_specific() {
        let s = setup(&[100, 100]);
        observe_usage(&s, "t0", 100, Some(1.0));
        observe_usage(&s, "t1", 100, Some(0.0));
        let h = enqueue(&s, "p", 100, "fresh");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(h.program()).unwrap().placement.as_deref(),
            Some("t1")
        );
    }

    #[test]
    fn conservative_backend_usage_requires_usage_even_on_full_tree_hit() {
        for usage in [None, Some(f64::NAN), Some(-0.1), Some(1.1)] {
            let s = setup(&[100]);
            observe_usage(&s, "t0", 100, usage);
            let h = enqueue(&s, "p", 100, "prefix");
            seed(&s, &h, "prefix", "t0");
            let mut st = s.test_ledger().state.lock();
            s.test_ledger().schedule_waiting(&mut st, Instant::now());
            assert_eq!(
                st.runtime.view(h.program()).unwrap().state,
                ProgramState::Paused
            );
            assert_eq!(s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()), None);
        }
    }

    #[test]
    fn conservative_completion_releases_reservation_but_not_backend_usage() {
        let s = setup(&[100]);
        observe_usage(&s, "t0", 100, Some(0.5));
        let h = enqueue(&s, "a", 30, "aaa");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let dispatch = s
            .test_ledger().state
            .lock()
            .runtime
            .admit_front(&h, "t0".into(), Instant::now())
            .unwrap();
        assert_eq!(s.test_ledger().tao_reserved_tokens(&s.test_ledger().state.lock(), "t0"), 30);
        s.complete(
            &dispatch,
            true,
            false,
            ProgramUsageObservation::default(),
            None,
        );
        let st = s.test_ledger().state.lock();
        assert_eq!(s.test_ledger().tao_reserved_tokens(&st, "t0"), 0);
        assert_eq!(s.test_ledger().dynamic_headroom(&st, "t0", Instant::now()), Some(50.0));
    }

    #[test]
    fn conservative_returning_turn_cannot_bypass_backend_usage() {
        let s = setup(&[100]);
        observe_usage(&s, "t0", 100, Some(0.0));
        let h = enqueue(&s, "a", 30, "aaa");
        s.test_ledger().schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let dispatch = s
            .test_ledger().state
            .lock()
            .runtime
            .admit_front(&h, "t0".into(), Instant::now())
            .unwrap();
        {
            let mut st = s.test_ledger().state.lock();
            st.runtime
                .complete_request(&dispatch, ProgramUsageObservation::default());
            let d = st.decisions.get_mut(h.program()).unwrap();
            d.tao_reserved_tokens = None;
            d.ttl_deadline = Some(Instant::now() + std::time::Duration::from_secs(10));
        }
        observe_usage(&s, "t0", 100, Some(1.0));
        let next = enqueue(&s, "a", 30, "bbb");
        let mut st = s.test_ledger().state.lock();
        s.test_ledger().schedule_waiting(&mut st, Instant::now());
        assert_eq!(
            st.runtime.view(next.program()).unwrap().state,
            ProgramState::Paused
        );
        assert_eq!(
            st.decisions[next.program()].last_pause_reason,
            Some(ProgramPauseReason::CapacityRepair)
        );
    }

    #[test]
    fn tao_non_double_counting_avoids_post_scrape_lockout_and_keeps_congestion_guard() {
        let mut s = setup(&[1000]);
        s.test_ledger_mut().config.tao_non_double_counting_accounting = true;
        observe_usage(&s, "t0", 1000, Some(0.0));
        let h = enqueue(&s, "big-agent", 600, "big-prefix");
        s.test_ledger()
            .schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        let before_scrape = s
            .test_ledger()
            .tao_accounted_tokens(&s.test_ledger().state.lock(), "t0");
        assert!((600..=602).contains(&before_scrape));

        // After scrape reflects 60% KV usage with 0 waiters, post_obs_debits resets to 0.
        // Accounted tokens stay ~600 (1x instead of 2x=1200), allowing a second 350-token request.
        observe_usage(&s, "t0", 1000, Some(0.6));
        let after_scrape = s
            .test_ledger()
            .tao_accounted_tokens(&s.test_ledger().state.lock(), "t0");
        assert!((600..=602).contains(&after_scrape));
        let h2 = enqueue(&s, "second-agent", 350, "other-prefix");
        s.test_ledger()
            .schedule_waiting(&mut s.test_ledger().state.lock(), Instant::now());
        assert_eq!(
            s.test_ledger()
                .state
                .lock()
                .runtime
                .view(h2.program())
                .unwrap()
                .state,
            ProgramState::Active
        );

        // Once KV usage hits >=85% (congestion), accounting falls back to conservative 2x guard.
        observe_usage(&s, "t0", 1000, Some(0.86));
        let congested = s
            .test_ledger()
            .tao_accounted_tokens(&s.test_ledger().state.lock(), "t0");
        assert!(
            congested > 1500,
            "expected conservative sum under >=85% KV, got {congested}"
        );
        let _ = h;
    }
}
