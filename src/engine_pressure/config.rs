use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

// These engine metrics count requests. Counts of zero or one can otherwise
// pass the numeric range check for KV occupancy.
pub(super) const RUNNING: &str = "vllm:num_requests_running";
pub(super) const WAITING: &str = "vllm:num_requests_waiting";
pub(super) const WAITING_BY_REASON: &str = "vllm:num_requests_waiting_by_reason";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureStage {
    Prefill,
    Decode,
}

impl PressureStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnginePressureConfig {
    pub prefill: StageObservationConfig,
    pub decode: StageObservationConfig,
}

impl EnginePressureConfig {
    pub fn enabled(&self) -> bool {
        self.prefill.enabled() || self.decode.enabled()
    }

    pub fn stage(&self, stage: PressureStage) -> &StageObservationConfig {
        match stage {
            PressureStage::Prefill => &self.prefill,
            PressureStage::Decode => &self.decode,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut response_budget = 0;
        let mut mappings: Vec<(&PressureMapping, bool)> = Vec::new();
        for stage in [PressureStage::Prefill, PressureStage::Decode] {
            self.stage(stage)
                .validate()
                .map_err(|error| format!("engine_pressure.{}: {error}", stage.as_str()))?;
            let config = self.stage(stage);
            if config.enabled() {
                let sources: HashSet<_> = config
                    .mappings
                    .iter()
                    .map(|mapping| (&mapping.metrics_url, &mapping.auth_token_env))
                    .collect();
                // Stage validation bounds each factor. P and D can scrape concurrently.
                response_budget +=
                    sources.len().min(config.max_concurrent_scrapes) * config.max_response_bytes;
            }
            let collect_queue = config.collect_queue;
            for mapping in &self.stage(stage).mappings {
                if mappings.iter().any(|(other, other_queue)| {
                    selectors_overlap(other, mapping, collect_queue || *other_queue)
                }) {
                    return Err(
                        "engine_pressure: usage or scheduler queue selectors may overlap within or across stages"
                            .into(),
                    );
                }
                mappings.push((mapping, collect_queue));
            }
        }
        if response_budget > 64 * 1024 * 1024 {
            return Err("engine_pressure: combined in-flight response limit exceeds 64 MiB; reduce scrape concurrency or max_response_bytes".into());
        }
        Ok(())
    }
}

fn selectors_overlap(left: &PressureMapping, right: &PressureMapping, collect_queue: bool) -> bool {
    // Equal selectors are not the only overlap: a less specific selector also
    // matches every series selected by its refinement. URL parsing normalizes
    // host case/default ports before comparing the explicit scrape endpoints.
    url::Url::parse(&left.metrics_url).ok() == url::Url::parse(&right.metrics_url).ok()
        // Queue metric names are fixed across engines, even when occupancy
        // gauges on the shared exporter have different names.
        && (collect_queue || left.usage.name == right.usage.name)
        && !left.usage.labels.iter().any(|(key, value)| {
            // Only a label required by both selectors can disambiguate them.
            let shared = !collect_queue || (left.is_queue_label(key) && right.is_queue_label(key));
            shared && right.usage.labels.get(key).is_some_and(|other| other != value)
        })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageObservationConfig {
    pub enabled: bool,
    pub collect_queue: bool,
    pub poll_interval_ms: u64,
    pub timeout_ms: u64,
    pub max_age_ms: u64,
    pub max_skew_ms: u64,
    pub max_response_bytes: usize,
    pub max_concurrent_scrapes: usize,
    pub mappings: Vec<PressureMapping>,
}

impl Default for StageObservationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            collect_queue: false,
            poll_interval_ms: 1_000,
            timeout_ms: 500,
            max_age_ms: 2_000,
            max_skew_ms: 1_500,
            max_response_bytes: 1_048_576,
            max_concurrent_scrapes: 4,
            mappings: Vec::new(),
        }
    }
}

impl StageObservationConfig {
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("poll_interval_ms", self.poll_interval_ms),
            ("timeout_ms", self.timeout_ms),
            ("max_age_ms", self.max_age_ms),
            ("max_skew_ms", self.max_skew_ms),
        ] {
            if !(1..=3_600_000).contains(&value) {
                return Err(format!("{name} must be in 1..=3600000"));
            }
        }
        if self.timeout_ms > super::MAX_SCRAPE_DURATION.as_millis() as u64
            || self.max_age_ms > super::MAX_OBSERVATION_AGE.as_millis() as u64
        {
            return Err(
                "timeout_ms must not exceed 500 and max_age_ms must not exceed 2000".into(),
            );
        }
        if self.timeout_ms > self.max_age_ms || self.max_skew_ms > self.max_age_ms {
            return Err("timeout_ms and max_skew_ms must not exceed max_age_ms".into());
        }
        if !(1..=16_777_216).contains(&self.max_response_bytes)
            || !(1..=64).contains(&self.max_concurrent_scrapes)
            || self.mappings.len() > 64
        {
            return Err(
                "require response limit 1..=16MiB, concurrency 1..=64, mappings <= 64".into(),
            );
        }
        let mut endpoints = HashSet::new();
        let mut series = HashSet::new();
        for mapping in &self.mappings {
            mapping.validate()?;
            if self.collect_queue && mapping.usage.labels.contains_key("reason") {
                return Err(
                    "queue observations reserve the reason label for scheduler wait reasons".into(),
                );
            }
            if !endpoints.insert((&mapping.inference_endpoint, mapping.dp_rank))
                || !series.insert((
                    &mapping.metrics_url,
                    &mapping.usage.name,
                    &mapping.usage.labels,
                ))
            {
                return Err(
                    "duplicate endpoint/rank or reused usage selector within a stage".into(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricSelector {
    pub name: String,
    pub labels: BTreeMap<String, String>,
}

/// The identity selector must name a deployment-verified exporter series.
/// Configuration declarations alone never validate a live vLLM engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureMapping {
    pub inference_endpoint: String,
    pub dp_rank: Option<usize>,
    pub metrics_url: String,
    #[serde(default)]
    pub auth_token_env: Option<String>,
    pub usage: MetricSelector,
    pub identity: MetricSelector,
    pub expected_engine_id: String,
    pub expected_instance_epoch: String,
    pub expected_layout_fingerprint: String,
}

impl PressureMapping {
    // Native scheduler gauges need not carry occupancy metadata. A rankless
    // selector must also match gauges without an explicit aggregate rank.
    pub(super) fn is_queue_label(&self, key: &str) -> bool {
        matches!(key, "engine" | "model_name") || (key == "dp_rank" && self.dp_rank.is_some())
    }

    pub fn validate(&self) -> Result<(), String> {
        for (value, metrics) in [(&self.inference_endpoint, false), (&self.metrics_url, true)] {
            let url = url::Url::parse(value).map_err(|_| "invalid explicit endpoint URL")?;
            let scheme_ok = matches!(url.scheme(), "http" | "https")
                || (!metrics && matches!(url.scheme(), "grpc" | "grpcs"));
            if !scheme_ok
                || url.host_str().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
            {
                return Err("explicit endpoint must have an allowed scheme/host and no credentials/query/fragment".into());
            }
        }
        for selector in [&self.usage, &self.identity] {
            if matches!(
                selector.name.as_str(),
                RUNNING | WAITING | WAITING_BY_REASON
            ) {
                return Err(
                    "scheduler counts cannot identify an engine or report KV occupancy".into(),
                );
            }
            if !metric_name(&selector.name)
                || selector.labels.len() > 32
                || selector
                    .labels
                    .iter()
                    .any(|(key, value)| !label_name(key) || value.len() > 1024)
            {
                return Err("invalid metric selector name, labels, or size".into());
            }
        }
        for label in ["engine", "model_name"] {
            if self
                .usage
                .labels
                .get(label)
                .is_none_or(|value| value.is_empty())
            {
                return Err(format!("usage selector requires explicit nonempty {label}"));
            }
        }
        if let Some(rank) = self.dp_rank {
            if self.usage.labels.get("dp_rank") != Some(&rank.to_string()) {
                return Err("ranked mapping requires an explicit usage dp_rank label matching the target rank".into());
            }
        }
        if [
            &self.expected_engine_id,
            &self.expected_instance_epoch,
            &self.expected_layout_fingerprint,
        ]
        .iter()
        .any(|value| value.trim().is_empty() || value.len() > 1024)
        {
            return Err(
                "expected engine, epoch and layout must be explicit nonempty values".into(),
            );
        }
        if self
            .auth_token_env
            .as_ref()
            .is_some_and(|name| !label_name(name))
        {
            return Err("auth_token_env must be an environment variable name".into());
        }
        Ok(())
    }
}

pub(super) fn label_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .enumerate()
            .all(|(i, c)| c == b'_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit()))
}

pub(super) fn metric_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name.bytes().enumerate().all(|(i, c)| {
            c == b':' || c == b'_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit())
        })
}
