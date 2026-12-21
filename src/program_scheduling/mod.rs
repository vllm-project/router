//! Protocol-neutral Program values and legacy paths for admission APIs.
//!
//! This module is opt-in. Merely linking it into the Router does not alter
//! request routing, worker selection, or request forwarding.

pub(crate) mod binding;
mod config;
mod contracts;
mod domain;
mod factors;
mod identity;
mod observations;
pub(crate) mod output_length;
pub mod pd_cost;
mod policy;
pub(crate) mod prediction_profile;
mod standalone;
mod token_facts;
pub use crate::routers::program::ProgramScheduler;
pub use standalone::ProgramBindings;

pub use binding::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramBindingStrategy};
pub use config::{ProgramResumeOrder, ProgramSchedulerConfig};
pub use contracts::ScheduleError;
pub use domain::{
    ProgramDispatch, ProgramRef, ProgramState, ProgramStatus, ProgramTarget,
    ProgramUsageObservation,
};
pub use factors::{ContinuitySample, ProgressTtlFactors, RequestSample};
pub use identity::{ProgramIdentity, ProgramRequestHints, ProgramSchedulingEnableKey};
pub(crate) use observations::{max_prometheus_gauge, sum_prometheus_gauge};
pub use observations::{
    BackendObservation, BackendObservationFailure, BackendObservationProvider,
    VllmMetricsObservationProvider,
};
pub use policy::{
    BatchGainEstimate, BatchGainInputs, CapacityRepairPolicy, DecodeThroughputModel,
    PrefillCostModel, ProgressTtlConfig, ProgressTtlPolicyMath,
};
// Compatibility for existing Rust consumers. Internal state is private to admission.
pub use crate::admission::{
    BackendObservationEpoch, ProgramDiagnostic, ProgramRequestHandle, ProgramRuntime,
    ProgramSchedulerDiagnostic, RankDiagnostic, RankRollingDiagnostic,
};
pub use token_facts::{
    resolve_context_tokens, ArrivalTokenFacts, ContextTokens, TokenCountMode, TokenFactFallback,
    TokenFactSource, TokenFacts, TokenizerFingerprint,
};
