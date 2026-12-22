//! Admission records the accepted home for each Program generation and owns
//! its request FIFO, logical capacity and TTL. The router asks a separate
//! policy for binding recommendations and owns transport and execution permits.
//! Standalone bindings and the scheduler API are available in `program_scheduling`.

mod diagnostics;
mod lineage;
mod request_pool;
mod return_time;
mod runtime;
mod scheduler;
mod scheduler_admission;
mod scheduler_capacity;
mod scheduler_fairness;
mod scheduler_global;
mod scheduler_lifecycle;
mod scheduler_prediction;
mod scheduler_state;
mod scheduler_tokens;
mod topology;
mod transaction;
mod waiters;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::program_core::TokenFactFallback;
use crate::program_core::{
    output_length, prediction_profile, resolve_context_tokens, ArrivalTokenFacts,
    BackendObservation, BatchGainInputs, CapacityRepairPolicy, ContextTokens, ContinuitySample,
    ProgramBindingCandidate, ProgramDispatch, ProgramIdentity, ProgramRef, ProgramRequestHints,
    ProgramResumeOrder, ProgramSchedulerConfig, ProgramSchedulingEnableKey, ProgramState,
    ProgramStatus, ProgramTarget, ProgramUsageObservation, ProgressTtlFactors,
    ProgressTtlPolicyMath, RequestSample, ScheduleError, TokenCountMode, TokenFactSource,
    TokenizerFingerprint,
};

pub use diagnostics::{
    ProgramDiagnostic, ProgramSchedulerDiagnostic, RankDiagnostic, RankRollingDiagnostic,
};
pub use request_pool::ProgramRequestHandle;
pub use runtime::ProgramRuntime;
pub(crate) use scheduler::Admission;
pub use scheduler::BackendObservationEpoch;
pub(crate) use scheduler_admission::WaitingTurn;
