use super::{EnginePressureConfig, PressureMapping, PressureStage, StageObservationConfig};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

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

    pub(crate) fn validate(&self) -> Result<(), String> {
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

/// Effective scheduler dimensions for one Decode engine, in KV blocks and sequences.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeFit {
    pub block_size: NonZeroUsize,
    pub usable_blocks: NonZeroUsize,
    pub max_sequences: NonZeroUsize,
}

impl DecodeFit {
    /// Reserve room for the full prompt and the first output token.
    /// A missing or empty tokenization provides no admission estimate.
    pub fn required_blocks(&self, prompt_tokens: Option<usize>) -> Option<usize> {
        let tokens = prompt_tokens.filter(|&n| n > 0)?;
        (tokens / self.block_size.get()).checked_add(1)
    }

    /// The utilization gauge is a fraction of total blocks. Rounding recovers
    /// the integral free-block count from the engine's fractional measurement.
    pub fn has_space(&self, required_blocks: usize, usage: f64) -> bool {
        // Beyond this limit a fractional f64 gauge cannot resolve individual blocks.
        let total = self.usable_blocks.get();
        if total as u128 > (1_u128 << f64::MANTISSA_DIGITS)
            || required_blocks == 0
            || !(0.0..=1.0).contains(&usage)
        {
            return false;
        }
        let free_blocks = ((1.0 - usage) * total as f64).round() as usize;
        required_blocks <= free_blocks
    }

    /// A new request needs a scheduler slot as well as KV blocks on either worker.
    pub fn can_fit(&self, required_blocks: usize, usage: f64, running: u64) -> bool {
        usize::try_from(running).is_ok_and(|n| n < self.max_sequences.get())
            && self.has_space(required_blocks, usage)
    }

    /// Admit a peer only when there is a sequence slot and room for this prompt.
    /// A local dispatch absent from the engine snapshot makes its estimate stale.
    pub fn peer_can_admit(
        &self,
        required_blocks: usize,
        usage: f64,
        running: u64,
        waiting: u64,
        router_in_flight: Option<usize>,
    ) -> bool {
        waiting == 0
            && self.can_fit(required_blocks, usage, running)
            && router_in_flight.is_some_and(|local| usize::try_from(running) == Ok(local))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn layout() -> DecodeFit {
        serde_json::from_str(r#"{"block_size":16,"usable_blocks":10,"max_sequences":2}"#).unwrap()
    }

    #[test]
    fn includes_first_output_token_at_block_boundaries() {
        let layout = layout();
        assert_eq!(layout.required_blocks(None), None);
        assert_eq!(layout.required_blocks(Some(0)), None);
        assert_eq!(layout.required_blocks(Some(15)), Some(1));
        assert_eq!(layout.required_blocks(Some(16)), Some(2));
        assert_eq!(layout.required_blocks(Some(32)), Some(3));
        let single = DecodeFit {
            block_size: NonZeroUsize::MIN,
            ..layout
        };
        assert_eq!(single.required_blocks(Some(usize::MAX)), None);
    }

    #[test]
    fn equal_request_counts_can_leave_different_room() {
        let layout = layout();
        let blocks = layout.required_blocks(Some(24)).unwrap();
        assert!(!layout.peer_can_admit(blocks, 0.9, 1, 0, Some(1)));
        assert!(layout.peer_can_admit(blocks, 0.8, 1, 0, Some(1)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 1, Some(1)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 2, 0, Some(2)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 0, Some(2)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 0, None));
    }

    #[test]
    fn invalid_usage_or_dimensions_cannot_admit() {
        let layout = layout();
        for usage in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(!layout.has_space(1, usage));
        }
        assert!(!layout.has_space(0, 0.0));
        if let Ok(huge) = usize::try_from(9_007_199_254_740_995_u64) {
            let oversized = DecodeFit {
                usable_blocks: NonZeroUsize::new(huge).unwrap(),
                ..layout.clone()
            };
            assert!(!oversized.has_space(huge + 1, 0.0));
        }
        for field in ["block_size", "usable_blocks", "max_sequences"] {
            let mut json = serde_json::to_value(&layout).unwrap();
            json[field] = 0.into();
            assert!(serde_json::from_value::<DecodeFit>(json).is_err());
        }
    }
}
