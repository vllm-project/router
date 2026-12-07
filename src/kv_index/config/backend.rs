//! Placement-index backend selection and its `--kv-index-config` document.
//!
//! This module is the single place that decides *which* placement index backs
//! `kv_aware` (`local` or an external `conductor`) and validates the operator
//! document before anything touches a network. It deliberately carries no
//! client logic: the conductor adapter reads these resolved values.
//!
//! Validation is strict on purpose. Every rule here corresponds to a failure
//! that would otherwise run silently: a request that succeeds, a log with no
//! errors, and a routing decision that ignores the cache facts the operator
//! believed were in effect. Unknown fields are rejected for the same reason —
//! a misspelled `evidence_ttl` would otherwise fall back to the default.

use serde::{Deserialize, Serialize};
use url::Url;

/// Which placement index answers `kv_aware`'s cache questions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvIndexBackend {
    /// In-process, event-driven index fed by the router's own subscribers.
    #[default]
    Local,
    /// External Mooncake Conductor reached over HTTP/msgpack.
    Conductor,
}

impl KvIndexBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Conductor => "conductor",
        }
    }

    /// Parse the `--kv-index-backend` override.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "local" => Ok(Self::Local),
            "conductor" => Ok(Self::Conductor),
            other => Err(format!(
                "unknown kv index backend {other:?}; expected \"local\" or \"conductor\""
            )),
        }
    }
}

/// The `--kv-index-config` document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvIndexConfig {
    /// Document revision; bumping it is how an incompatible field change is
    /// announced instead of silently reinterpreted.
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub backend: KvIndexBackend,
    /// Required when `backend = "conductor"`, rejected otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductor: Option<ConductorBackendConfig>,
}

const fn default_schema_version() -> u32 {
    1
}

/// Everything the router needs to query and register against one Conductor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductorBackendConfig {
    /// Base URL of the Conductor HTTP endpoint, e.g. `http://conductor:13333`.
    pub url: String,
    /// Conductor context tenant; normalized to `"default"` when empty.
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    /// Whether the router drives `/register` and `/unregister` itself. Set to
    /// `false` when an operator or a sidecar owns the registrations.
    #[serde(default = "default_true")]
    pub register: bool,
    #[serde(default)]
    pub timeouts_ms: ConductorTimeouts,
    /// Re-registration period. Conductor has no lease, so this is failover
    /// replay, not renewal.
    #[serde(default = "default_heartbeat_secs")]
    pub heartbeat_secs: u64,
    /// How long one query's hits may be credited. Must outlive the query
    /// budget, or every hit expires before it can be used.
    #[serde(default = "default_evidence_ttl_ms")]
    pub evidence_ttl_ms: u64,
    /// Engine hash recipe. Omitted means "follow each worker's declaration".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<ConductorHashSettings>,
    /// `None` disables the breaker around `/query`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_breaker: Option<CircuitBreakerSettings>,
    /// Shared-pool event sources (Mooncake Store masters).
    ///
    /// A pool's residency is published by the Store master, not by a vLLM
    /// worker, so the router cannot discover it. Leaving this empty is a valid
    /// deployment: routing still works on engine-local tiers, but a
    /// `cpu_share` hit never earns credit because the Conductor never learns
    /// what the pool holds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_sources: Vec<SharedSourceConfig>,
}

/// One shared-pool publisher the router registers with the Conductor.
///
/// The context must match the engines that wrote the keys: the Conductor files
/// these events under `(tenant, model, block_size)`, and an event that lands in
/// a context no query reads is silently invisible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedSourceConfig {
    /// `tcp://host:port` the Store master publishes KV events on
    /// (`--kv_events_bind_endpoint` on the master).
    pub endpoint: String,
    /// Model name shared with the engines.
    pub model: String,
    /// Engine block size shared with the engines.
    pub block_size: u32,
    /// Optional ROUTER replay endpoint the master exposes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_endpoint: Option<String>,
}

/// Request-path and control-path budgets, kept separate because a `/register`
/// call creates or tears down a ZMQ subscription on the Conductor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductorTimeouts {
    #[serde(default = "default_connect_timeout_ms")]
    pub connect: u64,
    #[serde(default = "default_query_timeout_ms")]
    pub query: u64,
    #[serde(default = "default_register_timeout_ms")]
    pub register: u64,
}

impl Default for ConductorTimeouts {
    fn default() -> Self {
        Self {
            connect: default_connect_timeout_ms(),
            query: default_query_timeout_ms(),
            register: default_register_timeout_ms(),
        }
    }
}

/// The hash contract registered with Conductor. A wrong value is not an error
/// at registration time — it is a permanent zero-hit index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductorHashSettings {
    #[serde(default = "default_hash_strategy")]
    pub strategy: String,
    #[serde(default = "default_hash_algorithm")]
    pub algorithm: String,
    #[serde(default = "default_hash_projection")]
    pub index_projection: String,
    /// Raw `PYTHONHASHSEED` of the engines, or `"random"`. Absent means "read
    /// it from the worker's layout declaration instead".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_hash_seed: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitBreakerSettings {
    #[serde(default = "default_breaker_max_failures")]
    pub max_failures: u32,
    #[serde(default = "default_breaker_cooldown_ms")]
    pub cooldown_ms: u64,
    #[serde(default = "default_breaker_half_open_max")]
    pub half_open_max: u32,
}

const fn default_tenant_id() -> String {
    String::new()
}
const fn default_true() -> bool {
    true
}
const fn default_heartbeat_secs() -> u64 {
    10
}
const fn default_evidence_ttl_ms() -> u64 {
    50
}
const fn default_connect_timeout_ms() -> u64 {
    100
}
const fn default_query_timeout_ms() -> u64 {
    10
}
const fn default_register_timeout_ms() -> u64 {
    1000
}
const fn default_hash_strategy() -> String {
    String::new()
}
const fn default_hash_algorithm() -> String {
    String::new()
}
const fn default_hash_projection() -> String {
    String::new()
}
const fn default_breaker_max_failures() -> u32 {
    3
}
const fn default_breaker_cooldown_ms() -> u64 {
    5000
}
const fn default_breaker_half_open_max() -> u32 {
    1
}

impl KvIndexConfig {
    /// Reject every document shape that would change behaviour silently.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != default_schema_version() {
            return Err(format!(
                "unsupported kv index config schema_version {}; this build understands {}",
                self.schema_version,
                default_schema_version()
            ));
        }
        match self.backend {
            KvIndexBackend::Local => {
                if self.conductor.is_some() {
                    return Err(
                        "backend \"local\" must not carry a \"conductor\" block: it would be \
                         silently ignored while the router keeps using the in-process index"
                            .to_string(),
                    );
                }
                Ok(())
            }
            KvIndexBackend::Conductor => {
                let conductor = self.conductor.as_ref().ok_or_else(|| {
                    "backend \"conductor\" requires a \"conductor\" block with at least a \"url\""
                        .to_string()
                })?;
                conductor.validate()
            }
        }
    }

    /// Effective location of the Conductor HTTP endpoint, if any.
    pub fn conductor_url(&self) -> Option<&str> {
        self.conductor.as_ref().map(|config| config.url.as_str())
    }
}

impl ConductorBackendConfig {
    fn validate(&self) -> Result<(), String> {
        let parsed = Url::parse(&self.url)
            .map_err(|error| format!("conductor.url {:?} is not a URL: {error}", self.url))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(format!(
                "conductor.url {:?} must use http or https, not {:?}",
                self.url,
                parsed.scheme()
            ));
        }
        if parsed.host().is_none() || parsed.port_or_known_default().is_none() {
            return Err(format!(
                "conductor.url {:?} must name a host and a port (e.g. http://conductor:13333)",
                self.url
            ));
        }
        for (name, value) in [
            ("connect", self.timeouts_ms.connect),
            ("query", self.timeouts_ms.query),
            ("register", self.timeouts_ms.register),
        ] {
            if value == 0 {
                return Err(format!(
                    "conductor.timeouts_ms.{name} must be greater than zero"
                ));
            }
        }
        if self.timeouts_ms.query >= self.timeouts_ms.register {
            return Err(format!(
                "conductor.timeouts_ms.query ({}) must stay below conductor.timeouts_ms.register \
                 ({}): the query budget sits on the request path while register is control-path",
                self.timeouts_ms.query, self.timeouts_ms.register
            ));
        }
        if self.evidence_ttl_ms < self.timeouts_ms.query {
            return Err(format!(
                "conductor.evidence_ttl_ms ({}) must be at least conductor.timeouts_ms.query \
                 ({}), otherwise every hit expires before its query can return",
                self.evidence_ttl_ms, self.timeouts_ms.query
            ));
        }
        if let Some(hash) = &self.hash {
            hash.validate()?;
        }
        {
            let mut endpoints = std::collections::HashSet::new();
            for shared in &self.shared_sources {
                if shared.endpoint.trim().is_empty() {
                    return Err("conductor.shared_sources[].endpoint must not be empty".to_string());
                }
                if !endpoints.insert(shared.endpoint.as_str()) {
                    return Err(format!(
                        "conductor.shared_sources lists endpoint {:?} twice",
                        shared.endpoint
                    ));
                }
                if shared.model.trim().is_empty() {
                    return Err(format!(
                        "conductor.shared_sources {:?} needs the model the pool's keys belong to",
                        shared.endpoint
                    ));
                }
                if shared.block_size == 0 {
                    return Err(format!(
                        "conductor.shared_sources {:?} needs the engines' block_size",
                        shared.endpoint
                    ));
                }
            }
        }
        if let Some(breaker) = &self.circuit_breaker {
            if breaker.max_failures == 0 {
                return Err(
                    "conductor.circuit_breaker.max_failures must be greater than zero".to_string(),
                );
            }
            if breaker.half_open_max == 0 {
                return Err(
                    "conductor.circuit_breaker.half_open_max must be greater than zero: a zero \
                     budget can never close the circuit again"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

impl ConductorHashSettings {
    fn validate(&self) -> Result<(), String> {
        // Empty selectors mean "inherit from the worker declaration"; validate
        // only the values an operator actually pinned.
        if !self.strategy.is_empty() && self.strategy != "vllm_v1" {
            return Err(format!(
                "conductor.hash.strategy {:?} is unsupported; this build implements \"vllm_v1\"",
                self.strategy
            ));
        }
        // The router's own block chain is CBOR-only, and the index has to agree
        // with it or every query hashes different bytes than the engine emitted.
        // `sha256` (CPython pickle) is what vLLM defaults to, but it is not
        // accepted here: a deployment has to opt the engine into `sha256_cbor`
        // rather than have the router guess a serialization it cannot reproduce.
        if !self.algorithm.is_empty() && self.algorithm != "sha256_cbor" {
            return Err(format!(
                "conductor.hash.algorithm {:?} is unsupported; this build implements \
                 \"sha256_cbor\"",
                self.algorithm
            ));
        }
        if !self.index_projection.is_empty() && self.index_projection != "low64_be" {
            return Err(format!(
                "conductor.hash.index_projection {:?} is unsupported; this build implements \
                 \"low64_be\"",
                self.index_projection
            ));
        }
        if let Some(seed) = &self.python_hash_seed {
            validate_python_hash_seed(seed)?;
        }
        Ok(())
    }
}

/// Mirror of Conductor's `ValidatePythonHashSeed`
/// (`mooncake-conductor/src/prefixindex/hash_strategy.cpp`): `"random"` or bare
/// ASCII decimal in `0..=4294967295`. The message points at the actual fix
/// because the most common value, `"vllm-none-hash"`, is exactly what engines
/// report when `PYTHONHASHSEED` is unset — and this Conductor refuses it.
fn validate_python_hash_seed(seed: &str) -> Result<(), String> {
    if seed == "random" {
        return Ok(());
    }
    if seed.is_empty() {
        return Err(
            "conductor.hash.python_hash_seed must be \"random\" or an ASCII decimal in \
             0..=4294967295"
                .to_string(),
        );
    }
    if !seed.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!(
            "conductor.hash.python_hash_seed {seed:?} must be \"random\" or an ASCII decimal in \
             0..=4294967295. Engines started without PYTHONHASHSEED resolve their root from \
             \"vllm-none-hash\", which Conductor rejects: start the engines with \
             PYTHONHASHSEED=<decimal> (or pin hash.python_hash_seed to the value they use)"
        ));
    }
    match seed.parse::<u64>() {
        Ok(value) if value <= u64::from(u32::MAX) => Ok(()),
        _ => Err(format!(
            "conductor.hash.python_hash_seed {seed:?} is outside 0..=4294967295"
        )),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn minimal(backend: KvIndexBackend) -> KvIndexConfig {
        KvIndexConfig {
            schema_version: 1,
            backend,
            conductor: (backend == KvIndexBackend::Conductor).then(|| ConductorBackendConfig {
                url: "http://conductor:13333".to_string(),
                tenant_id: String::new(),
                register: true,
                timeouts_ms: ConductorTimeouts::default(),
                heartbeat_secs: default_heartbeat_secs(),
                evidence_ttl_ms: default_evidence_ttl_ms(),
                hash: None,
                circuit_breaker: None,
                shared_sources: Vec::new(),
            }),
        }
    }

    /// TC-028.1
    #[test]
    fn conductor_backend_without_a_block_is_rejected() {
        let config = KvIndexConfig {
            schema_version: 1,
            backend: KvIndexBackend::Conductor,
            conductor: None,
        };
        let error = config.validate().unwrap_err();
        assert!(error.contains("requires a \"conductor\" block"), "{error}");
    }

    /// TC-028.2 — the A/B trap: a leftover conductor block under `local` used
    /// to be accepted, so both arms of a comparison silently ran the same index.
    #[test]
    fn local_backend_carrying_a_conductor_block_is_rejected() {
        let config = KvIndexConfig {
            schema_version: 1,
            backend: KvIndexBackend::Local,
            conductor: minimal(KvIndexBackend::Conductor).conductor,
        };
        let error = config.validate().unwrap_err();
        assert!(error.contains("must not carry"), "{error}");
    }

    /// TC-028.3 — TTL shorter than the query budget means every hit expires
    /// before it can be credited.
    #[test]
    fn evidence_ttl_shorter_than_the_query_budget_is_rejected() {
        let mut config = minimal(KvIndexBackend::Conductor);
        {
            let conductor = config.conductor.as_mut().unwrap();
            conductor.timeouts_ms.query = 10;
            conductor.evidence_ttl_ms = 9;
        }
        let error = config.validate().unwrap_err();
        assert!(error.contains("evidence_ttl_ms"), "{error}");
        assert!(
            error.contains("expires before its query can return"),
            "{error}"
        );

        config.conductor.as_mut().unwrap().evidence_ttl_ms = 10;
        assert!(config.validate().is_ok());
    }

    /// TC-028.4 — the seed this Conductor version rejects, with a message that
    /// names the deployment fix rather than the field.
    #[test]
    fn the_engine_default_seed_is_rejected_with_an_actionable_message() {
        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().hash = Some(ConductorHashSettings {
            strategy: "vllm_v1".to_string(),
            algorithm: "sha256_cbor".to_string(),
            index_projection: "low64_be".to_string(),
            python_hash_seed: Some("vllm-none-hash".to_string()),
        });
        let error = config.validate().unwrap_err();
        assert!(error.contains("PYTHONHASHSEED"), "{error}");
        assert!(error.contains("vllm-none-hash"), "{error}");
    }

    /// TC-028.5 — Conductor's seed contract, value for value. `"00"` is legal
    /// and *is not* the same root as `"0"` (see the Conductor golden vectors),
    /// which is why the text is passed through unchanged.
    #[test]
    fn seed_values_follow_the_conductor_contract() {
        for seed in ["random", "0", "00", "4294967295"] {
            assert!(
                validate_python_hash_seed(seed).is_ok(),
                "{seed} must be accepted"
            );
        }
        for seed in ["", "4294967296", "-1", " 0", "0 ", "0x10", "vllm-none-hash"] {
            assert!(
                validate_python_hash_seed(seed).is_err(),
                "{seed} must be rejected"
            );
        }
    }

    /// TC-028.6
    #[test]
    fn the_endpoint_must_be_an_absolute_http_url() {
        for url in ["conductor:13333", "ftp://conductor:13333", ""] {
            let mut config = minimal(KvIndexBackend::Conductor);
            config.conductor.as_mut().unwrap().url = url.to_string();
            assert!(config.validate().is_err(), "{url} must be rejected");
        }
        for url in ["http://conductor:13333", "https://conductor"] {
            let mut config = minimal(KvIndexBackend::Conductor);
            config.conductor.as_mut().unwrap().url = url.to_string();
            assert!(config.validate().is_ok(), "{url} must be accepted");
        }
    }

    /// TC-028.7 — the silent-default trap: a misspelled field must not fall back
    /// to its default.
    #[test]
    fn unknown_fields_are_rejected_instead_of_defaulted() {
        let error = serde_json::from_str::<KvIndexConfig>(
            r#"{"backend":"conductor","conductor":{"url":"http://c:1","evidence_ttl":10}}"#,
        )
        .unwrap_err();
        assert!(error.to_string().contains("evidence_ttl"), "{error}");
    }

    /// Budget ordering: a query budget at or above the register budget can only
    /// mean the two were swapped.
    #[test]
    fn query_budget_must_stay_below_the_register_budget() {
        let mut config = minimal(KvIndexBackend::Conductor);
        let conductor = config.conductor.as_mut().unwrap();
        conductor.timeouts_ms.query = 1000;
        conductor.timeouts_ms.register = 1000;
        conductor.evidence_ttl_ms = 1000;
        assert!(config.validate().is_err());
    }

    /// A shared-pool master without a context is worse than absent: its events
    /// would be filed under a context no query reads, so routing would keep
    /// missing the pool with no error anywhere.
    #[test]
    fn shared_sources_need_a_complete_context() {
        let with = |shared: Vec<SharedSourceConfig>| {
            let mut config = minimal(KvIndexBackend::Conductor);
            config.conductor.as_mut().unwrap().shared_sources = shared;
            config
        };
        let good = SharedSourceConfig {
            endpoint: "tcp://store:9100".to_string(),
            model: "m".to_string(),
            block_size: 16,
            replay_endpoint: None,
        };
        assert!(with(vec![good.clone()]).validate().is_ok());

        for (label, source) in [
            (
                "empty endpoint",
                SharedSourceConfig {
                    endpoint: String::new(),
                    ..good.clone()
                },
            ),
            (
                "empty model",
                SharedSourceConfig {
                    model: String::new(),
                    ..good.clone()
                },
            ),
            (
                "zero block",
                SharedSourceConfig {
                    block_size: 0,
                    ..good.clone()
                },
            ),
        ] {
            let error = with(vec![source]).validate().unwrap_err();
            assert!(error.contains("shared_sources"), "{label}: {error}");
        }
        let error = with(vec![good.clone(), good]).validate().unwrap_err();
        assert!(error.contains("twice"), "{error}");
    }

    /// The document round-trips, so `--kv-index-config` can be emitted by a
    /// generator and re-read without reinterpretation.
    #[test]
    fn the_document_round_trips() {
        let config = minimal(KvIndexBackend::Conductor);
        let json = serde_json::to_string(&config).unwrap();
        let parsed: KvIndexConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, config);
        assert_eq!(parsed.conductor_url(), Some("http://conductor:13333"));
    }

    /// A local backend needs no conductor block at all, and `{}` is valid.
    #[test]
    fn an_empty_document_means_the_local_backend() {
        let config: KvIndexConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.backend, KvIndexBackend::Local);
        assert!(config.validate().is_ok());
    }
}
