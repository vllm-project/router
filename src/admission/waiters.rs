//! Index Programs competing for a logical seat. The request FIFO and its
//! notification objects stay in RequestPool. All updates use the ledger lock.

use super::scheduler::Admission;
use super::scheduler_state::ProgramSchedulerState;
use super::ProgramRef;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// One continuous wait at Program level, with the current head's promotion
/// deadline and the frozen estimate used in diagnostics.
#[derive(Debug, Default, Clone)]
pub(super) struct WaitState {
    // The index key can outlive a target change during a continuous wait.
    pub(super) group: Option<String>,
    pub(super) since: Option<Instant>,
    pub(super) force_at: Option<Instant>,
    pub(super) force_after: Option<Duration>,
    pub(super) active_remaining_rounds: f64,
    pub(super) pool_remaining_rounds: f64,
    pub(super) request_throughput_per_second: f64,
}

/// The scheduling mode is fixed at construction. Each bound Program belongs
/// to one group, keyed by rank for local scheduling or by pool for migration.
/// Fairness, not insertion order, determines the order inside a group.
#[derive(Debug, Default)]
pub(super) struct AdmissionWaiters {
    bound: HashMap<String, HashSet<ProgramRef>>,
}

impl AdmissionWaiters {
    pub(super) fn bound(&self) -> impl Iterator<Item = &ProgramRef> {
        self.bound.values().flatten()
    }

    fn insert(&mut self, group: &str, program: &ProgramRef) {
        self.bound
            .entry(group.to_owned())
            .or_default()
            .insert(program.clone());
    }

    fn remove(&mut self, group: &str, program: &ProgramRef) {
        if let Some(members) = self.bound.get_mut(group) {
            members.remove(program);
            if members.is_empty() {
                self.bound.remove(group);
            }
        }
    }

    pub(super) fn group(&self, key: &str) -> impl Iterator<Item = &ProgramRef> {
        self.bound.get(key).into_iter().flatten()
    }
}

impl Admission {
    fn wait_group<'a>(&self, program: &'a ProgramRef, target: &'a str) -> &'a str {
        if self.config.global_queue {
            program.model_pool()
        } else {
            target
        }
    }

    pub(super) fn enqueue_bound(
        &self,
        state: &mut ProgramSchedulerState,
        program: &ProgramRef,
        target: &str,
        now: Instant,
    ) {
        let group = self.wait_group(program, target);
        let wait = &mut state
            .runtime
            .decision_mut(program)
            .expect("queued Program has decision state")
            .wait;
        if wait.group.as_deref() != Some(group) {
            if let Some(previous) = wait.group.replace(group.to_owned()) {
                state.waiters.remove(&previous, program);
            }
            state.waiters.insert(group, program);
        }
        wait.since.get_or_insert(now);
        self.set_force_resume_deadline(state, target, program, now);
    }

    /// Detaching a failed target keeps the age of a continuous wait.
    pub(super) fn detach_waiter(&self, state: &mut ProgramSchedulerState, program: &ProgramRef) {
        if let Some(group) = state
            .runtime
            .decision_mut(program)
            .and_then(|d| d.wait.group.take())
        {
            state.waiters.remove(&group, program);
        }
    }

    /// Admission, an empty FIFO and final release all end the wait.
    pub(super) fn finish_wait(&self, state: &mut ProgramSchedulerState, program: &ProgramRef) {
        self.detach_waiter(state, program);
        if let Some(decision) = state.runtime.decision_mut(program) {
            decision.wait = WaitState::default();
        }
    }
}
