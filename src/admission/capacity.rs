//! Two-phase initial placement. A task holds a FIFO identity and a read-only
//! snapshot, never a reservation. Only commit can acquire logical capacity.

use super::transaction::AdmissionTransaction;
use super::{
    scheduler::CandidateScope, scheduler_state::ProgramSchedulerState, Admission,
    ProgramBindingCandidate, ProgramIdentity, ProgramRequestHandle, ProgramState, ScheduleError,
};
use std::{collections::HashMap, time::Instant};

pub(crate) struct BindingTask {
    handle: ProgramRequestHandle,
    topology: u64,
    deadline: Instant,
    identity: ProgramIdentity,
    candidates: Vec<ProgramBindingCandidate>,
}

impl BindingTask {
    pub(crate) fn identity(&self) -> &ProgramIdentity {
        &self.identity
    }
    pub(crate) fn candidates(&self) -> &[ProgramBindingCandidate] {
        &self.candidates
    }
    pub(crate) fn deadline(&self) -> Instant {
        self.deadline
    }
}

impl Admission {
    /// A full pool may still admit growth on an existing seat.
    pub(super) fn wake_capacity_waiters(&self, state: &ProgramSchedulerState) {
        if state.capacity_waiters.is_empty() {
            return;
        }
        let mut active = HashMap::new();
        for view in state
            .runtime
            .iter_views()
            .filter(|v| v.state == ProgramState::Active)
        {
            if let Some(rank) = view.placement {
                *active.entry(rank).or_insert(0usize) += 1;
            }
        }
        let cap = self.effective_active_cap(state);
        for program in &state.capacity_waiters {
            if state.runtime.placement(program).is_some()
                || state
                    .model_targets
                    .get(program.model_pool())
                    .is_none_or(|ranks| {
                        ranks.is_empty()
                            || ranks
                                .iter()
                                .any(|r| active.get(r.as_str()).copied().unwrap_or(0) < cap)
                    })
            {
                state.runtime.notify_front(program);
            }
        }
    }

    pub(crate) fn binding_task(
        &self,
        handle: &ProgramRequestHandle,
        expected_resume: bool,
        deadline: Instant,
    ) -> Result<Option<BindingTask>, ScheduleError> {
        let state = self.state.lock();
        let program = handle.program();
        if !state.capacity_waiters.contains(program)
            || !state.runtime.is_front(handle)
            || state.runtime.placement(program).is_some()
        {
            return Ok(None);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(ScheduleError::QueueTimeout);
        }
        // Keep the original placement keys even after a cancelled head or
        // lost target. Later turns carry their own demand and prediction keys.
        let decision = &state.decisions[program];
        let identity = ProgramIdentity::for_rebinding(
            program,
            decision.placement_hash_key.clone(),
            decision.placement_key.clone(),
            expected_resume,
        );
        if state
            .model_targets
            .get(program.model_pool())
            .is_none_or(|targets| targets.is_empty())
        {
            return Err(ScheduleError::NoTargets);
        }
        let demand = self.capacity_demand(&state, program, decision, None, now);
        let candidates =
            self.binding_candidates_for(&state, &identity, now, CandidateScope::Eligible(&demand));
        if candidates.is_empty() {
            return Ok(None);
        }
        let topology = state.target_pool_revisions[program.model_pool()];
        Ok(Some(BindingTask {
            handle: handle.clone(),
            topology,
            deadline,
            identity,
            candidates,
        }))
    }
}

impl AdmissionTransaction<'_> {
    pub(crate) fn commit_binding(&mut self, task: &BindingTask, target: &str) -> bool {
        let state = &mut self.state;
        let program = task.handle.program();
        let now = Instant::now();
        if now >= task.deadline
            || state.target_pool_revisions.get(program.model_pool()) != Some(&task.topology)
            || !state.capacity_waiters.contains(program)
            || !state.runtime.is_front(&task.handle)
            || !task.candidates.iter().any(|c| c.target_id == target)
            || !state
                .model_targets
                .get(program.model_pool())
                .is_some_and(|ranks| ranks.iter().any(|r| r == target))
            || state
                .decisions
                .get(program)
                .is_none_or(|d| d.last_target.is_some())
        {
            return false;
        }

        let Some(plan) = self.ledger.capacity_plan(state, program, target, now, None) else {
            return false;
        };
        if !self
            .ledger
            .binding_reservation_fits(state, target, now, plan.required_tokens)
            || !self
                .ledger
                .commit_admission(state, program, target, plan, now)
        {
            return false;
        }
        state.bindings.commit(&task.identity, target);
        state
            .decisions
            .get_mut(program)
            .expect("checked above")
            .home_target = Some(target.to_owned());
        state.capacity_waiters.remove(program);
        self.ledger.reschedule_waiters(state, now);
        true
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scan_tests;
