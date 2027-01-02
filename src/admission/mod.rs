//! Program admission owns home bindings, generation fences, logical capacity,
//! per-Program queues and TTLs. Routers operate on request handles, exact
//! dispatches and read-only snapshots. Transport and execution permits live
//! outside this module.

mod capacity;
mod diagnostics;
mod dynamic_capacity;
mod lineage;
mod request_pool;
mod resume_dp;
mod return_time;
mod runtime;
mod scheduler;
mod scheduler_admission;
mod scheduler_fairness;
mod scheduler_global;
mod scheduler_lifecycle;
mod scheduler_state;
mod scheduler_tokens;
mod tao_admission;
mod topology;
mod transaction;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::program_core::TokenFactFallback;
use crate::program_core::{
    output_length, prediction_profile, resolve_context_tokens, ArrivalTokenFacts,
    BackendObservation, BatchGainInputs, CapacityRepairPolicy, ContextTokens, ContinuitySample,
    ProgramBindingCandidate, ProgramDispatch, ProgramIdentity, ProgramRef, ProgramRequestHints,
    ProgramSchedulingEnableKey, ProgramState, ProgramStatus, ProgramTarget,
    ProgramUsageObservation, ProgressTtlFactors, ProgressTtlPolicyMath, RequestSample,
    ScheduleError, TokenCountMode, TokenFactSource, TokenizerFingerprint,
};

pub use crate::program_core::{ProgramResumeOrder, ProgramSchedulerConfig};
pub(crate) use capacity::BindingTask;
pub use diagnostics::{
    ProgramDiagnostic, ProgramSchedulerDiagnostic, RankDiagnostic, RankRollingDiagnostic,
};
pub use request_pool::ProgramRequestHandle;
pub use runtime::ProgramRuntime;
pub(crate) use scheduler::Admission;
pub use scheduler::BackendObservationEpoch;
pub(crate) use scheduler_admission::WaitingTurn;
// Preserve the historical public import without exposing the admission ledger.
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::routers::program::ProgramScheduler;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
impl ProgramScheduler {
    // Unit fixtures can seed a specific ledger under an already held test lock.
    fn ensure_decision_state(
        &self,
        state: &mut scheduler_state::ProgramSchedulerState,
        identity: &ProgramIdentity,
        reference: ProgramRef,
        context: impl Into<ContextTokens>,
        now: std::time::Instant,
        text: Option<&str>,
    ) {
        let home =
            if state.decisions.contains_key(&reference) || self.test_ledger().capacity_first() {
                None
            } else {
                self.select_legacy(
                    identity,
                    &self.test_ledger().binding_candidates(state, identity, now),
                    text,
                )
            };
        self.test_ledger()
            .ensure_decision_state(state, identity, reference, context, now, home);
    }
}
