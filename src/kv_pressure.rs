//! Native HTTP PD policy over the shared engine observation service.
pub use crate::engine_pressure::{
    InvalidReason, MetricSelector, PressureMapping, PressureSample, PressureStage, StageSnapshot,
};
use crate::policies::DecodeFit;
use crate::{
    core::{Worker, WorkerRegistry},
    engine_pressure::EnginePressureRuntime,
};
use std::{sync::Arc, time::Instant};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureMode {
    #[default]
    Off,
    Shadow,
    On,
}

impl PressureMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }

    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

use crate::engine_pressure::{EnginePressureConfig, StageObservationConfig};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PdPressureConfig {
    pub prefill: StagePressureConfig,
    pub decode: StagePressureConfig,
}

impl PdPressureConfig {
    pub fn enabled(&self) -> bool {
        self.prefill.enabled() || self.decode.enabled()
    }

    pub fn stage(&self, stage: PressureStage) -> &StagePressureConfig {
        match stage {
            PressureStage::Prefill => &self.prefill,
            PressureStage::Decode => &self.decode,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.prefill.queue_routing || self.prefill.decode_fit.is_some() {
            return Err("queue_routing is supported on decode only".into());
        }
        self.prefill.validate()?;
        self.decode.validate()?;
        self.observation_config().validate()
    }

    pub(crate) fn observation_config(&self) -> EnginePressureConfig {
        EnginePressureConfig {
            prefill: self.prefill.observation_config(),
            decode: self.decode.observation_config(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StagePressureConfig {
    /// Homogeneous Decode dimensions supplied by the operator for the mapped engine layout.
    pub decode_fit: Option<DecodeFit>,
    pub mode: PressureMode,
    /// Use the engine scheduler's capacity wait and an idle peer on Decode.
    pub queue_routing: bool,
    pub high: f64,
    pub low: f64,
    pub poll_interval_ms: u64,
    pub timeout_ms: u64,
    pub max_age_ms: u64,
    pub max_skew_ms: u64,
    pub max_response_bytes: usize,
    pub max_concurrent_scrapes: usize,
    pub mappings: Vec<PressureMapping>,
}

impl Default for StagePressureConfig {
    fn default() -> Self {
        let observation = StageObservationConfig::default();
        Self {
            mode: PressureMode::Off,
            queue_routing: false,
            decode_fit: None,
            high: 0.85,
            low: 0.70,
            poll_interval_ms: observation.poll_interval_ms,
            timeout_ms: observation.timeout_ms,
            max_age_ms: observation.max_age_ms,
            max_skew_ms: observation.max_skew_ms,
            max_response_bytes: observation.max_response_bytes,
            max_concurrent_scrapes: observation.max_concurrent_scrapes,
            mappings: observation.mappings,
        }
    }
}

impl StagePressureConfig {
    pub fn enabled(&self) -> bool {
        self.mode.enabled()
    }

    fn validate(&self) -> Result<(), String> {
        if self.decode_fit.is_some() && !self.queue_routing {
            return Err("decode_fit requires queue_routing".into());
        }
        if !self.low.is_finite()
            || !self.high.is_finite()
            || !(0.0..self.high).contains(&self.low)
            || self.high > 1.0
        {
            return Err("require finite 0 <= low < high <= 1".into());
        }
        self.observation_config().validate()
    }

    pub(crate) fn observation_config(&self) -> StageObservationConfig {
        StageObservationConfig {
            enabled: self.enabled(),
            collect_queue: self.queue_routing,
            poll_interval_ms: self.poll_interval_ms,
            timeout_ms: self.timeout_ms,
            max_age_ms: self.max_age_ms,
            max_skew_ms: self.max_skew_ms,
            max_response_bytes: self.max_response_bytes,
            max_concurrent_scrapes: self.max_concurrent_scrapes,
            mappings: self.mappings.clone(),
        }
    }
}

/// Native PD consumer configuration over the shared engine observation service.
#[derive(Debug)]
pub struct KvPressureRuntime {
    config: PdPressureConfig,
    observations: Arc<EnginePressureRuntime>,
}

impl KvPressureRuntime {
    pub fn new(config: PdPressureConfig, client: reqwest::Client) -> Result<Arc<Self>, String> {
        config.validate()?;
        let observations = EnginePressureRuntime::new(config.observation_config(), client)?;
        Ok(Arc::new(Self {
            config,
            observations,
        }))
    }

    pub fn config(&self, stage: PressureStage) -> &StagePressureConfig {
        self.config.stage(stage)
    }
    pub fn observations(&self) -> &Arc<EnginePressureRuntime> {
        &self.observations
    }
    pub fn start(self: &Arc<Self>, registry: Arc<WorkerRegistry>) {
        for stage in [PressureStage::Prefill, PressureStage::Decode] {
            if self.config(stage).mode == PressureMode::On {
                // A measured zero distinguishes no overrides from a missing metric.
                metrics::counter!("vllm_router_pd_pressure_overrides_total", "stage" => stage.as_str())
                    .increment(0);
            }
        }
        self.observations.start(registry);
    }
    pub fn shutdown(&self) {
        self.observations.shutdown();
    }
    pub fn snapshot(
        &self,
        stage: PressureStage,
        workers: &[Arc<dyn Worker>],
        eligible: &[usize],
        now: Instant,
    ) -> Result<StageSnapshot, InvalidReason> {
        self.observations.snapshot(stage, workers, eligible, now)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn inject_for_test(
        &self,
        stage: PressureStage,
        worker: &Arc<dyn Worker>,
        usage: f64,
        started: Instant,
    ) {
        self.observations
            .inject_for_test(stage, worker, usage, started);
    }
}

impl Drop for KvPressureRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
