//! Program generations, request retention, and accepted runtime transitions.
//!
//! ProgramRuntime mutates lifecycle facts but makes no scheduling decisions.
//! A policy decides when to call admit, resume, pause, or release.

use super::request_pool::RequestPool;
use super::scheduler_state::ProgramDecisionState;
use super::{
    ContextTokens, ProgramDispatch, ProgramIdentity, ProgramRef, ProgramRequestHandle,
    ProgramRequestHints, ProgramState, ProgramStatus, ProgramUsageObservation,
};
use std::collections::HashMap;
use std::time::Instant;

/// Mutable protocol-neutral Program runtime owned by ProgramScheduler.
#[derive(Debug, Default)]
pub struct ProgramRuntime {
    programs: HashMap<ProgramRef, Program>,
    last_generations: HashMap<RuntimeKey, u64>,
    released_generations_at: HashMap<RuntimeKey, Instant>,
    request_pool: RequestPool,
    next_placement_epoch: u64,
    next_attempt_id: u64,
}

impl ProgramRuntime {
    pub(super) fn current(&self, identity: &ProgramIdentity) -> Option<&ProgramRef> {
        let key = RuntimeKey::from(identity);
        let generation = *self.last_generations.get(&key)?;
        let reference = ProgramRef::new(key.model_pool, key.program_id, generation);
        self.programs.get_key_value(&reference).map(|(id, _)| id)
    }

    pub(super) fn decision(&self, program: &ProgramRef) -> Option<&ProgramDecisionState> {
        self.programs.get(program)?.decision.as_deref()
    }

    pub(super) fn decision_mut(
        &mut self,
        program: &ProgramRef,
    ) -> Option<&mut ProgramDecisionState> {
        self.programs.get_mut(program)?.decision.as_deref_mut()
    }

    pub(super) fn scheduled(&self, program: &ProgramRef) -> &ProgramDecisionState {
        self.scheduled_entry(program).1
    }

    /// Borrow the canonical ID as well as the decision, e.g. for stable
    /// ordering without cloning the strings of every queued Program.
    pub(super) fn scheduled_entry(
        &self,
        program: &ProgramRef,
    ) -> (&ProgramRef, &ProgramDecisionState) {
        let (id, record) = self.programs.get_key_value(program).expect("live Program");
        (
            id,
            record
                .decision
                .as_deref()
                .expect("admission owns this live Program"),
        )
    }

    pub(super) fn attach_decision(&mut self, program: &ProgramRef, decision: ProgramDecisionState) {
        let entry = self.programs.get_mut(program).expect("registered Program");
        debug_assert!(entry.decision.is_none());
        entry.decision = Some(Box::new(decision));
    }

    pub(super) fn decisions_mut(
        &mut self,
    ) -> impl Iterator<Item = (&ProgramRef, &mut ProgramDecisionState)> {
        self.programs
            .iter_mut()
            .filter_map(|(id, program)| Some((id, program.decision.as_deref_mut()?)))
    }

    /// Materialize or update a Program, then retain the arriving request.
    pub fn retain_request(
        &mut self,
        identity: &ProgramIdentity,
        context: impl Into<ContextTokens>,
        routing_text: Option<&str>,
        arrived_at: Instant,
    ) -> ProgramRequestHandle {
        let context = context.into();
        let key = RuntimeKey::from(identity);
        let released = self.released_generations_at.remove(&key).is_some();
        let generation = self.last_generations.entry(key).or_default();
        if released {
            *generation = generation.saturating_add(1);
        }
        let program_ref = ProgramRef::new(
            identity.model_pool().to_string(),
            identity.program_id().to_string(),
            *generation,
        );
        let program = self
            .programs
            .entry(program_ref.clone())
            .or_insert_with(|| Program {
                runtime: RuntimeState {
                    state: ProgramState::Paused,
                    status: ProgramStatus::Reasoning,
                    placement: None,
                    placement_epoch: 0,
                    placement_start_request_pending: false,
                    context,
                    active_attempts: HashMap::new(),
                },
                decision: None,
            });
        let runtime = &mut program.runtime;
        runtime.status = ProgramStatus::Reasoning;
        runtime.context = runtime.context.max_with(context);
        self.request_pool.retain(
            program_ref,
            arrived_at,
            context,
            routing_text,
            identity.request_hints().clone(),
        )
    }

    pub(super) fn has_in_flight(&self, program: &ProgramRef) -> bool {
        self.programs
            .get(program)
            .is_some_and(|p| !p.runtime.active_attempts.is_empty())
    }

    pub(super) fn is_front(&self, handle: &ProgramRequestHandle) -> bool {
        self.request_pool.front(handle).is_some()
    }

    pub(super) fn front_arrived_at(&self, program: &ProgramRef) -> Option<Instant> {
        self.request_pool.head(program).map(|head| head.arrived_at)
    }

    /// Commit the front retained request to `target_id`.
    ///
    /// A paused Program begins a new placement epoch. An active Program may
    /// dispatch only on its existing target and does not begin a new segment.
    pub fn admit_front(
        &mut self,
        handle: &ProgramRequestHandle,
        target_id: String,
        dispatched_at: Instant,
    ) -> Option<ProgramDispatch> {
        let dispatch = self.take_dispatch(handle, target_id, dispatched_at)?;
        self.notify_front(handle.program());
        Some(dispatch)
    }

    /// The coordinator decides when the new head is runnable. Serial PD
    /// successors receive their first signal at settlement.
    pub(super) fn take_dispatch(
        &mut self,
        handle: &ProgramRequestHandle,
        target_id: String,
        dispatched_at: Instant,
    ) -> Option<ProgramDispatch> {
        let program = &mut self.programs.get_mut(handle.program())?.runtime;
        if program.state == ProgramState::Active
            && program.placement.as_deref() != Some(target_id.as_str())
        {
            return None;
        }
        // A rejected tail or a cancelled handle must leave the placement and
        // its first-dispatch marker intact. All fallible checks precede mutation.
        let request = self.request_pool.take_front(handle)?;
        let starts_placement = match program.state {
            ProgramState::Paused => {
                self.next_placement_epoch = self.next_placement_epoch.saturating_add(1);
                program.state = ProgramState::Active;
                program.placement = Some(target_id.clone());
                program.placement_epoch = self.next_placement_epoch;
                true
            }
            ProgramState::Active => program.placement_start_request_pending,
        };
        program.placement_start_request_pending = false;
        program.status = ProgramStatus::Reasoning;
        self.next_attempt_id = self
            .next_attempt_id
            .checked_add(1)
            .expect("Program attempt ID exhausted");
        program
            .active_attempts
            .insert(self.next_attempt_id, request.hints.expected_output_tokens);
        Some(ProgramDispatch::new(
            self.next_attempt_id,
            handle.program().clone(),
            target_id,
            program.placement_epoch,
            request.arrived_at,
            dispatched_at,
            request.context,
            starts_placement,
            request.routing_text,
            request.hints,
        ))
    }

    /// Replace a failed pre-output transport attempt without opening a successor's
    /// serial slot. The scheduler independently rechecks the existing reservation.
    pub(crate) fn restart_attempt(
        &mut self,
        old: &ProgramDispatch,
        now: Instant,
    ) -> Option<ProgramDispatch> {
        if !self.is_live_attempt(old) {
            return None;
        }
        self.next_attempt_id = self.next_attempt_id.checked_add(1)?;
        let program = &mut self.programs.get_mut(old.program())?.runtime;
        let budget = program.active_attempts.remove(&old.attempt_id())?;
        program.active_attempts.insert(self.next_attempt_id, budget);
        let mut replacement = ProgramDispatch::new(
            self.next_attempt_id,
            old.program().clone(),
            old.target_id.clone(),
            old.placement_epoch(),
            old.request_arrived_at(),
            now,
            old.context_facts(),
            old.placement_start_request(),
            old.routing_text().map(str::to_string),
            old.request_hints().clone(),
        );
        replacement.attach_prediction_context(
            old.expected_resume(),
            old.pending_output_prediction().cloned(),
            old.return_time_keys().to_vec(),
        );
        Some(replacement)
    }

    /// Test an exact live attempt before accepting PD metadata.
    pub fn is_live_attempt(&self, dispatch: &ProgramDispatch) -> bool {
        self.programs
            .get(dispatch.program())
            .is_some_and(|program| {
                let p = &program.runtime;
                p.placement.as_deref() == Some(dispatch.target_id.as_str())
                    && p.placement_epoch == dispatch.placement_epoch()
                    && p.active_attempts.contains_key(&dispatch.attempt_id())
            })
    }

    /// Record one request completion if its generation and placement are current.
    pub fn complete_request(
        &mut self,
        dispatch: &ProgramDispatch,
        usage: ProgramUsageObservation,
    ) -> bool {
        let Some(Program {
            runtime: program, ..
        }) = self.programs.get_mut(dispatch.program())
        else {
            return false;
        };
        if program.placement_epoch != dispatch.placement_epoch()
            || program
                .active_attempts
                .remove(&dispatch.attempt_id())
                .is_none()
        {
            return false;
        }
        let prompt_tokens = usage.prompt_tokens.unwrap_or(dispatch.context_tokens());
        program.context = program
            .context
            .max_with(ContextTokens::estimated(prompt_tokens));
        if program.active_attempts.is_empty()
            && self.request_pool.program_len(dispatch.program()) == 0
        {
            program.status = ProgramStatus::Acting;
        }
        true
    }

    /// Cancel one retained request and report whether it was present.
    pub fn cancel_request(&mut self, handle: &ProgramRequestHandle) -> bool {
        let Some(was_front) = self.withdraw_request(handle) else {
            return false;
        };
        if was_front {
            self.notify_front(handle.program());
        }
        true
    }

    /// Admission decides whether the replacement head can make progress.
    pub(super) fn withdraw_request(&mut self, handle: &ProgramRequestHandle) -> Option<bool> {
        let was_front = self.request_pool.cancel(handle)?;
        if let Some(Program {
            runtime: program, ..
        }) = self.programs.get_mut(handle.program())
        {
            if program.active_attempts.is_empty()
                && self.request_pool.program_len(handle.program()) == 0
            {
                program.status = ProgramStatus::Acting;
                if program.state == ProgramState::Active {
                    program.state = ProgramState::Paused;
                    program.placement = None;
                }
            }
        }
        Some(was_front)
    }

    /// Pause an idle active Program and clear its runtime placement.
    pub fn pause_idle(&mut self, program_ref: &ProgramRef) -> bool {
        let Some(Program {
            runtime: program, ..
        }) = self.programs.get_mut(program_ref)
        else {
            return false;
        };
        if program.state != ProgramState::Active || !program.active_attempts.is_empty() {
            return false;
        }
        program.state = ProgramState::Paused;
        program.placement = None;
        true
    }

    /// Activate one paused Program without consuming its retained request.
    pub(crate) fn activate(&mut self, program_ref: &ProgramRef, target_id: String) -> bool {
        let Some(Program {
            runtime: program, ..
        }) = self.programs.get_mut(program_ref)
        else {
            return false;
        };
        if program.state != ProgramState::Paused || self.request_pool.program_len(program_ref) == 0
        {
            return false;
        }
        self.next_placement_epoch = self.next_placement_epoch.saturating_add(1);
        program.state = ProgramState::Active;
        program.status = ProgramStatus::Reasoning;
        program.placement = Some(target_id);
        program.placement_epoch = self.next_placement_epoch;
        program.placement_start_request_pending = true;
        true
    }

    /// Release an idle Program generation with no retained requests.
    pub fn release_idle(&mut self, program_ref: &ProgramRef, now: Instant) -> bool {
        if self
            .programs
            .get(program_ref)
            .is_none_or(|p| !p.runtime.active_attempts.is_empty())
            || self.request_pool.program_len(program_ref) != 0
        {
            return false;
        }
        self.programs.remove(program_ref);
        self.released_generations_at
            .insert(RuntimeKey::from(program_ref), now);
        true
    }

    /// Bound generation fencing history after released Programs age out.
    pub(crate) fn prune_released_generations(
        &mut self,
        now: Instant,
        retention: std::time::Duration,
    ) {
        let expired = self
            .released_generations_at
            .iter()
            .filter(|(_, released_at)| now.saturating_duration_since(**released_at) >= retention)
            .map(|(key, _)| key.clone())
            .collect::<Vec<_>>();
        for key in expired {
            self.released_generations_at.remove(&key);
            self.last_generations.remove(&key);
        }
    }

    /// Invalidate a placement whose backend disappeared from discovery.
    pub(crate) fn invalidate_placement(
        &mut self,
        program_ref: &ProgramRef,
        removed_targets: &[String],
    ) -> bool {
        let Some(Program {
            runtime: program, ..
        }) = self.programs.get_mut(program_ref)
        else {
            return false;
        };
        if program
            .placement
            .as_ref()
            .is_none_or(|target| !removed_targets.contains(target))
        {
            return false;
        }
        self.next_placement_epoch = self.next_placement_epoch.saturating_add(1);
        program.state = ProgramState::Paused;
        program.placement = None;
        program.placement_epoch = self.next_placement_epoch;
        program.placement_start_request_pending = false;
        program.active_attempts.clear();
        true
    }

    /// Current state and demand status for diagnostics and policy snapshots.
    pub fn state(&self, program_ref: &ProgramRef) -> Option<(ProgramState, ProgramStatus)> {
        self.programs
            .get(program_ref)
            .map(|p| &p.runtime)
            .map(|program| (program.state, program.status))
    }

    /// Current target that owns logical capacity for this Program.
    pub fn placement(&self, program_ref: &ProgramRef) -> Option<&str> {
        self.programs
            .get(program_ref)
            .map(|p| &p.runtime)
            .and_then(|program| program.placement.as_deref())
    }

    /// Overlapping regular turns share one logical reservation. Its output
    /// component must cover each live attempt, even if the newest one is small.
    pub(super) fn active_output_budget(
        &self,
        program: &ProgramRef,
        default: usize,
    ) -> Option<usize> {
        self.programs
            .get(program)?
            .runtime
            .active_attempts
            .values()
            .map(|hint| hint.unwrap_or(default))
            .max()
    }

    /// Number of requests currently retained in RequestPool.
    pub fn retained_request_count(&self) -> usize {
        self.request_pool.len()
    }

    /// Whether no request is currently retained for admission.
    pub fn request_pool_is_empty(&self) -> bool {
        self.request_pool.is_empty()
    }

    /// Request-scoped hints associated with the Program's front waiter.
    pub(crate) fn front_request_hints(
        &self,
        program_ref: &ProgramRef,
    ) -> Option<&ProgramRequestHints> {
        self.request_pool.front_hints(program_ref)
    }

    pub(super) fn front_facts(&self, program: &ProgramRef) -> Option<ContextTokens> {
        self.request_pool.head(program).map(|head| head.context)
    }

    /// The next overlapping turn when the first head already has a seat,
    /// or the current head when an attempt is in flight.
    pub(super) fn overlapping_request(
        &self,
        program: &ProgramRef,
    ) -> Option<(u64, usize, Option<usize>)> {
        let request = if self.has_in_flight(program) {
            self.request_pool.head(program)?
        } else {
            self.request_pool.successor(program)?
        };
        Some((
            request.id,
            request.context.tokens(),
            request.hints.expected_output_tokens,
        ))
    }

    /// Prompt estimate belonging to the Program's front retained turn.
    pub(crate) fn front_request_context(&self, program_ref: &ProgramRef) -> Option<usize> {
        self.request_pool.front_context_tokens(program_ref)
    }

    pub(crate) fn update_retained_contexts(
        &mut self,
        update: impl FnMut(&ProgramRef, ContextTokens) -> ContextTokens,
    ) -> Vec<(ProgramRef, ContextTokens)> {
        let changes = self.request_pool.update_contexts(update);
        for (reference, context) in &changes {
            if let Some(Program {
                runtime: program, ..
            }) = self.programs.get_mut(reference)
            {
                program.context = program.context.max_with(*context);
            }
        }
        changes
    }

    /// Immutable lifecycle view used by scheduling decisions under one lock.
    pub(crate) fn view(&self, program_ref: &ProgramRef) -> Option<RuntimeProgramView> {
        self.programs
            .get(program_ref)
            .map(|p| &p.runtime)
            .map(|program| RuntimeProgramView {
                state: program.state,
                status: program.status,
                placement: program.placement.clone(),
                in_flight_requests: program.active_attempts.len(),
                waiting_requests: self.request_pool.program_len(program_ref),
            })
    }

    /// Borrow all live Program lifecycle facts without imposing order.
    pub(crate) fn iter_views(&self) -> impl Iterator<Item = RuntimeProgramViewRef<'_>> {
        self.views_matching(None)
    }

    /// Filter before touching the RequestPool. In a full rank, checking
    /// active usage should not require a FIFO lookup per waiting Program.
    pub(super) fn views_in(
        &self,
        state: ProgramState,
    ) -> impl Iterator<Item = RuntimeProgramViewRef<'_>> {
        self.views_matching(Some(state))
    }

    fn views_matching(
        &self,
        state: Option<ProgramState>,
    ) -> impl Iterator<Item = RuntimeProgramViewRef<'_>> {
        self.programs
            .iter()
            .filter(move |(_, program)| state.is_none_or(|s| s == program.runtime.state))
            .map(
                |(
                    reference,
                    Program {
                        runtime: program, ..
                    },
                )| RuntimeProgramViewRef {
                    reference,
                    state: program.state,
                    status: program.status,
                    placement: program.placement.as_deref(),
                    estimated_context_tokens: program.context.tokens(),
                    in_flight_requests: program.active_attempts.len(),
                    waiting_requests: self.request_pool.program_len(reference),
                },
            )
    }

    /// Wake the front retained request after an accepted transition.
    pub(crate) fn notify_front(&self, program_ref: &ProgramRef) {
        self.request_pool.notify_front(program_ref);
    }
}

/// Immutable lifecycle facts consumed by Program scheduling policy modules.
#[derive(Debug, Clone)]
pub(crate) struct RuntimeProgramView {
    pub(crate) state: ProgramState,
    pub(crate) status: ProgramStatus,
    pub(crate) placement: Option<String>,
    pub(crate) in_flight_requests: usize,
    pub(crate) waiting_requests: usize,
}

/// Borrowed lifecycle facts for allocation-free scheduling scans.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RuntimeProgramViewRef<'a> {
    pub(crate) reference: &'a ProgramRef,
    pub(crate) state: ProgramState,
    pub(crate) status: ProgramStatus,
    pub(crate) placement: Option<&'a str>,
    pub(crate) estimated_context_tokens: usize,
    pub(crate) in_flight_requests: usize,
    pub(crate) waiting_requests: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RuntimeKey {
    model_pool: String,
    program_id: String,
}

impl From<&ProgramIdentity> for RuntimeKey {
    fn from(identity: &ProgramIdentity) -> Self {
        Self {
            model_pool: identity.model_pool().to_string(),
            program_id: identity.program_id().to_string(),
        }
    }
}

impl From<&ProgramRef> for RuntimeKey {
    fn from(reference: &ProgramRef) -> Self {
        Self {
            model_pool: reference.model_pool().to_string(),
            program_id: reference.program_id().to_string(),
        }
    }
}

#[derive(Debug)]
struct Program {
    runtime: RuntimeState,
    // The public standalone runtime does not perform scheduling. Admission
    // attaches its private state to the same generation during registration.
    decision: Option<Box<ProgramDecisionState>>,
}

#[derive(Debug)]
struct RuntimeState {
    state: ProgramState,
    status: ProgramStatus,
    placement: Option<String>,
    placement_epoch: u64,
    placement_start_request_pending: bool,
    context: ContextTokens,
    // Retain per-attempt demand so out-of-order completions cannot erase a
    // different live turn's estimate on the same logical seat.
    active_attempts: HashMap<u64, Option<usize>>,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::ContextTokens as CT;
    use serde_json::json;

    fn identity(program_id: &str) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({
                "vllm_xargs": {"agentic_context": {
                    "program_id": program_id,
                    "task_id": null,
                    "expected_resume": true
                }}
            })),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    #[test]
    fn retain_admit_complete_pause_and_release() {
        let mut runtime = ProgramRuntime::default();
        let handle =
            runtime.retain_request(&identity("p"), CT::estimated(100), None, Instant::now());
        assert_eq!(runtime.retained_request_count(), 1);
        let dispatch = runtime
            .admit_front(&handle, "rank-0".into(), Instant::now())
            .unwrap();
        assert!(dispatch.placement_start_request());
        assert_eq!(runtime.placement(dispatch.program()), Some("rank-0"));
        assert!(runtime.complete_request(
            &dispatch,
            ProgramUsageObservation {
                prompt_tokens: Some(100),
                completion_tokens: Some(10),
                cached_prompt_tokens: Some(0),
            }
        ));
        assert_eq!(
            runtime.state(dispatch.program()),
            Some((ProgramState::Active, ProgramStatus::Acting))
        );
        assert!(runtime.pause_idle(dispatch.program()));
        assert_eq!(runtime.placement(dispatch.program()), None);
        assert!(runtime.release_idle(dispatch.program(), Instant::now()));
    }

    #[test]
    fn stale_generation_cannot_mutate_replacement() {
        let mut runtime = ProgramRuntime::default();
        let old_handle =
            runtime.retain_request(&identity("p"), CT::estimated(100), None, Instant::now());
        let old_dispatch = runtime
            .admit_front(&old_handle, "rank-0".into(), Instant::now())
            .unwrap();
        assert!(runtime.complete_request(&old_dispatch, None.into()));
        assert!(runtime.pause_idle(old_dispatch.program()));
        assert!(runtime.release_idle(old_dispatch.program(), Instant::now()));

        let new_handle =
            runtime.retain_request(&identity("p"), CT::estimated(200), None, Instant::now());
        let new_dispatch = runtime
            .admit_front(&new_handle, "rank-1".into(), Instant::now())
            .unwrap();
        assert!(!runtime.complete_request(&old_dispatch, None.into()));
        assert_eq!(runtime.placement(new_dispatch.program()), Some("rank-1"));
        assert_eq!(old_dispatch.program().generation(), 0);
        assert_eq!(new_dispatch.program().generation(), 1);
    }

    #[test]
    fn released_generation_history_is_ttl_bounded() {
        let now = Instant::now();
        let mut runtime = ProgramRuntime::default();
        let identity = identity("bounded");
        let handle = runtime.retain_request(&identity, CT::estimated(10), None, now);
        let dispatch = runtime.admit_front(&handle, "rank-0".into(), now).unwrap();
        assert!(runtime.complete_request(&dispatch, Some(10).into()));
        assert!(runtime.pause_idle(dispatch.program()));
        assert!(runtime.release_idle(dispatch.program(), now));
        runtime.prune_released_generations(
            now + std::time::Duration::from_secs(61),
            std::time::Duration::from_secs(60),
        );
        assert!(runtime.last_generations.is_empty());
        assert!(runtime.released_generations_at.is_empty());
    }

    #[test]
    fn rejecting_a_tail_request_cannot_start_or_consume_a_placement() {
        for preactivated in [false, true] {
            let mut runtime = ProgramRuntime::default();
            let program = identity("fifo");
            let now = Instant::now();
            let first = runtime.retain_request(&program, CT::estimated(100), None, now);
            let tail = runtime.retain_request(&program, CT::estimated(110), None, now);
            if preactivated {
                assert!(runtime.activate(first.program(), "rank-0".into()));
            }
            assert!(runtime.admit_front(&tail, "rank-0".into(), now).is_none());
            assert_eq!(
                runtime.placement(first.program()),
                preactivated.then_some("rank-0")
            );
            assert_eq!(runtime.retained_request_count(), 2);
            let dispatch = runtime.admit_front(&first, "rank-0".into(), now).unwrap();
            assert!(dispatch.placement_start_request());
            assert_eq!(dispatch.placement_epoch(), 1);
        }
    }

    #[test]
    fn active_consecutive_request_keeps_placement_epoch() {
        let mut runtime = ProgramRuntime::default();
        let program = identity("p");
        let first = runtime.retain_request(&program, CT::estimated(100), None, Instant::now());
        let first_dispatch = runtime
            .admit_front(&first, "rank-0".into(), Instant::now())
            .unwrap();
        let second = runtime.retain_request(&program, CT::estimated(110), None, Instant::now());
        let second_dispatch = runtime
            .admit_front(&second, "rank-0".into(), Instant::now())
            .unwrap();
        assert!(!second_dispatch.placement_start_request());
        assert_eq!(
            first_dispatch.placement_epoch(),
            second_dispatch.placement_epoch()
        );
        assert!(runtime.complete_request(&first_dispatch, None.into()));
        assert!(runtime.complete_request(&second_dispatch, None.into()));
    }

    #[test]
    fn cancelling_only_waiter_releases_active_reasoning_placement() {
        let mut runtime = ProgramRuntime::default();
        let program = identity("p");
        let first = runtime.retain_request(&program, CT::estimated(100), None, Instant::now());
        let dispatch = runtime
            .admit_front(&first, "rank-0".into(), Instant::now())
            .unwrap();
        assert!(runtime.complete_request(&dispatch, None.into()));
        let waiting = runtime.retain_request(&program, CT::estimated(110), None, Instant::now());
        assert!(runtime.cancel_request(&waiting));
        assert_eq!(runtime.placement(dispatch.program()), None);
        assert_eq!(
            runtime.state(dispatch.program()),
            Some((ProgramState::Paused, ProgramStatus::Acting))
        );
    }
    #[test]
    fn duplicate_completion_cannot_settle_a_successor_in_the_same_epoch() {
        let mut runtime = ProgramRuntime::default();
        let program = identity("attempts");
        let a = runtime.retain_request(&program, 100, None, Instant::now());
        let first = runtime
            .admit_front(&a, "rank-0".into(), Instant::now())
            .unwrap();
        assert!(runtime.complete_request(&first, None.into()));
        let b = runtime.retain_request(&program, 110, None, Instant::now());
        let second = runtime
            .admit_front(&b, "rank-0".into(), Instant::now())
            .unwrap();
        assert_eq!(first.placement_epoch(), second.placement_epoch());
        assert_ne!(first.attempt_id(), second.attempt_id());
        assert!(!runtime.complete_request(&first, None.into()));
        assert_eq!(
            runtime.view(second.program()).unwrap().in_flight_requests,
            1
        );
        assert!(runtime.complete_request(&second, None.into()));
    }
}
