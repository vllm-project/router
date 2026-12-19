//! Configuration and validation helpers for the standalone SMetric policy.

use crate::config::{ConfigError, ConfigResult};
use serde::{Deserialize, Serialize};

/// Maximum allowed background eviction interval (1 year).
pub(super) const MAX_EVICTION_INTERVAL_SECS: u64 = 31_536_000;
/// Maximum allowed TTFT SLO base or per-1k-token slope (1 day), preventing
/// `ttft_budget_secs` from overflowing to `+inf`.
pub(super) const MAX_TTFT_SLO_SECS: f64 = 86_400.0;
/// Minimum allowed prefix-tree character budget per tenant, ensuring the
/// route/scope header (up to 77 chars) always leaves room for prompt matching.
pub(super) const MIN_MAX_TREE_SIZE: usize = 256;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SMetricConfig {
    /// Base TTFT SLO in seconds (`ttft_slo(L) = ttft_slo_secs + ttft_slo_secs_per_1k_tokens * L / 1000`).
    #[serde(default)]
    pub ttft_slo_secs: f64,
    /// Additional TTFT SLO in seconds per 1,000 prompt tokens.
    #[serde(default)]
    pub ttft_slo_secs_per_1k_tokens: f64,
    /// Context length L_eq (tokens) where quadratic attention cost equals linear FFN/projection
    /// cost (`cost = n + n * (L - n / 2) / L_eq`). Defaults to 16384; 0 selects a pure linear model.
    #[serde(default = "default_attention_crossover_tokens")]
    pub attention_crossover_tokens: f64,
    /// Optional fixed processing rate in linear-token equivalents/second (> 0).
    /// Omit to learn a per-worker rolling P90 rate online from first-token latencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_rate: Option<f64>,
    #[serde(default = "default_max_tree_size")]
    pub max_tree_size: usize,
    #[serde(default = "default_eviction_interval_secs")]
    pub eviction_interval_secs: u64,
}

impl Default for SMetricConfig {
    fn default() -> Self {
        Self {
            ttft_slo_secs: 1.0,
            ttft_slo_secs_per_1k_tokens: 0.0625,
            attention_crossover_tokens: default_attention_crossover_tokens(),
            prefill_rate: None,
            max_tree_size: default_max_tree_size(),
            eviction_interval_secs: default_eviction_interval_secs(),
        }
    }
}

impl SMetricConfig {
    pub fn validate(&self) -> ConfigResult<()> {
        if let Some(rate) = self.prefill_rate {
            if !rate.is_finite() || rate <= 0.0 {
                return Err(ConfigError::InvalidValue {
                    field: "prefill_rate".into(),
                    value: rate.to_string(),
                    reason: "Must be finite and positive when configured".into(),
                });
            }
        }
        for (field, value) in [
            ("ttft_slo_secs", self.ttft_slo_secs),
            (
                "ttft_slo_secs_per_1k_tokens",
                self.ttft_slo_secs_per_1k_tokens,
            ),
        ] {
            if !value.is_finite() || !(0.0..=MAX_TTFT_SLO_SECS).contains(&value) {
                return Err(ConfigError::InvalidValue {
                    field: field.into(),
                    value: value.to_string(),
                    reason: format!("Must be finite and within [0.0, {MAX_TTFT_SLO_SECS}] seconds"),
                });
            }
        }
        let crossover = self.attention_crossover_tokens;
        if !crossover.is_finite() || crossover < 0.0 || (crossover > 0.0 && crossover < 1.0) {
            return Err(ConfigError::InvalidValue {
                field: "attention_crossover_tokens".into(),
                value: crossover.to_string(),
                reason: "Must be 0 (linear) or finite and >= 1.0 tokens".into(),
            });
        }
        if self.ttft_slo_secs == 0.0 && self.ttft_slo_secs_per_1k_tokens == 0.0 {
            return Err(ConfigError::ValidationFailed {
                reason: "SMetric requires ttft_slo_secs > 0 or ttft_slo_secs_per_1k_tokens > 0"
                    .into(),
            });
        }
        if self.max_tree_size < MIN_MAX_TREE_SIZE {
            return Err(ConfigError::InvalidValue {
                field: "max_tree_size".into(),
                value: self.max_tree_size.to_string(),
                reason: format!("Must be at least {MIN_MAX_TREE_SIZE} characters"),
            });
        }
        if self.eviction_interval_secs > MAX_EVICTION_INTERVAL_SECS {
            return Err(ConfigError::InvalidValue {
                field: "eviction_interval_secs".into(),
                value: self.eviction_interval_secs.to_string(),
                reason: format!("Must be <= {MAX_EVICTION_INTERVAL_SECS} seconds (1 year)"),
            });
        }
        Ok(())
    }
}

fn default_attention_crossover_tokens() -> f64 {
    16_384.0
}

fn default_eviction_interval_secs() -> u64 {
    30
}

fn default_max_tree_size() -> usize {
    67_108_864
}
