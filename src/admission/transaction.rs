//! Synchronous admission operations. The router can order operations inside
//! one critical section, but cannot inspect the state or access the mutex.
//! No transaction is retained across a wait or an asynchronous recommendation.

use super::{
    scheduler_state::ProgramSchedulerState, Admission, ProgramBindingCandidate, ProgramIdentity,
};
use parking_lot::MutexGuard;
use std::time::Instant;

pub(crate) struct AdmissionTransaction<'a> {
    pub(super) ledger: &'a Admission,
    pub(super) state: MutexGuard<'a, ProgramSchedulerState>,
}

impl Admission {
    pub(crate) fn transaction(&self) -> AdmissionTransaction<'_> {
        AdmissionTransaction {
            ledger: self,
            state: self.state.lock(),
        }
    }
}

impl AdmissionTransaction<'_> {
    /// The pre-F1 path offers all targets in deterministic order. Its
    /// recommendation is consumed before releasing the transaction.
    pub(crate) fn legacy_candidates(
        &self,
        identity: &ProgramIdentity,
    ) -> Vec<ProgramBindingCandidate> {
        self.ledger
            .binding_candidates(&self.state, identity, Instant::now())
    }
}
