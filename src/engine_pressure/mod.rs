//! Policy-independent, identity-validated engine KV occupancy observations.
//!
//! Collection and invalidation live here. Consumers decide how to use Known
//! samples; Unknown is never a fabricated zero or a routing recommendation.
//! Native HTTP PD is the first adapter; no KV event source is required.
pub(crate) mod parser;
mod runtime;
pub(crate) mod store;

pub use runtime::EnginePressureRuntime;
pub use store::{
    EngineKey, EngineSample, InvalidReason, PressureObservation, PressureSample, SchedulerQueue,
    StageSnapshot,
};

use crate::config::{
    EnginePressureConfig, MetricSelector, PressureMapping, PressureStage, StageObservationConfig,
    MAX_OBSERVATION_AGE, MAX_SCRAPE_DURATION,
};

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
