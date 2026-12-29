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
//!
//! Both entry points (the Rust binary and the Python launcher) go through
//! [`KvIndexConfig::load`] and [`apply_kv_index_document`], so they accept and
//! reject exactly the same documents and attach them to the same policies.

use serde::{Deserialize, Serialize};
use url::Url;

use crate::config::{ConfigError, PolicyConfig, RoutingMode};

/// Largest supported heartbeat interval. Beyond this an `Instant` addition is
/// not worth guarding against; validation rejects the document instead.
pub(crate) const MAX_HEARTBEAT_SECS: u64 = 86_400;

/// Largest supported query/evidence budget. This bounds both the freshness
/// window and the per-call transport deadline.
pub(crate) const MAX_EVIDENCE_TTL_MS: u64 = 60_000;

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
}

/// The `--kv-index-config` document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvIndexConfig {
    #[serde(default)]
    pub backend: KvIndexBackend,
    /// Required when `backend = "conductor"`, rejected otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductor: Option<ConductorBackendConfig>,
}

/// Everything the router needs to query and register against one Conductor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductorBackendConfig {
    /// Base URL of the Conductor HTTP endpoint, e.g. `http://conductor:13333`.
    pub url: String,
    /// Conductor context tenant. Must be non-empty; omitted defaults to `"default"`.
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    /// Re-registration period. Conductor has no lease, so this is failover
    /// replay, not renewal.
    #[serde(default = "default_heartbeat_secs")]
    pub heartbeat_secs: u64,
    /// How long one query's hits may be credited. The query itself is bounded
    /// by this budget, so a hit can never arrive after it expired.
    #[serde(default = "default_evidence_ttl_ms")]
    pub evidence_ttl_ms: u64,
    /// Engine hash recipe the Conductor must reproduce.
    pub hash: ConductorHashSettings,
}

/// The hash contract registered with Conductor. The algorithm is fixed
/// (`sha256_cbor`), so only the engine's seed is operator input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductorHashSettings {
    /// Raw `PYTHONHASHSEED` of the engines, or `"random"`. Required: Conductor
    /// rejects `"vllm-none-hash"`, and guessing the seed yields zero hits.
    pub python_hash_seed: String,
}

fn default_tenant_id() -> String {
    "default".to_string()
}
const fn default_heartbeat_secs() -> u64 {
    10
}
const fn default_evidence_ttl_ms() -> u64 {
    50
}

impl KvIndexConfig {
    /// Read and validate a document. `None` means the default `local` backend.
    pub fn load(path: Option<&std::path::Path>) -> Result<Option<Self>, ConfigError> {
        let Some(path) = path else {
            return Ok(None);
        };
        let raw = std::fs::read_to_string(path).map_err(|error| ConfigError::ValidationFailed {
            reason: format!("kv_index_config {}: {error}", path.display()),
        })?;
        let document: Self =
            serde_json::from_str(&raw).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("kv_index_config {}: {error}", path.display()),
            })?;
        document
            .validate()
            .map_err(|reason| ConfigError::ValidationFailed {
                reason: format!("kv_index_config: {reason}"),
            })?;
        Ok(Some(document))
    }

    /// Attach this document to the `kv_aware` policy.
    fn attach_policy(&self, policy: PolicyConfig) -> (PolicyConfig, bool) {
        match policy {
            PolicyConfig::KvAware {
                router_temperature,
                kv_penalty_host,
                kv_penalty_external,
                kv_penalty_disk,
                static_kv_event_sources,
                ..
            } => (
                PolicyConfig::KvAware {
                    router_temperature,
                    kv_penalty_host,
                    kv_penalty_external,
                    kv_penalty_disk,
                    static_kv_event_sources,
                    kv_index: Some(Box::new(self.clone())),
                },
                true,
            ),
            other => (other, false),
        }
    }

    /// Attach this document to any P/D stage policy that is `kv_aware`.
    fn attach_mode(&self, mode: RoutingMode) -> (RoutingMode, bool) {
        let RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            prefill_policy,
            decode_policy,
            discovery_address,
        } = mode
        else {
            return (mode, false);
        };
        let (prefill_policy, prefill_attached) = prefill_policy
            .map(|policy| self.attach_policy(policy))
            .map(|(policy, attached)| (Some(policy), attached))
            .unwrap_or((None, false));
        let (decode_policy, decode_attached) = decode_policy
            .map(|policy| self.attach_policy(policy))
            .map(|(policy, attached)| (Some(policy), attached))
            .unwrap_or((None, false));
        (
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                discovery_address,
            },
            prefill_attached || decode_attached,
        )
    }

    /// Reject every document shape that would change behaviour silently.
    pub fn validate(&self) -> Result<(), String> {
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
}

/// Attach a placement-index document to every `kv_aware` policy it can reach:
/// the top-level policy and, in P/D mode, the stage policies. A document that
/// reaches no `kv_aware` policy is a configuration error — silently keeping the
/// in-process index would hide a selector the operator asked for.
pub fn apply_kv_index_document(
    document: Option<KvIndexConfig>,
    policy: PolicyConfig,
    mode: RoutingMode,
) -> Result<(PolicyConfig, RoutingMode), ConfigError> {
    let Some(document) = document else {
        return Ok((policy, mode));
    };
    let (policy, _) = document.attach_policy(policy);
    let (mode, _) = document.attach_mode(mode);
    let effective_attached = match &mode {
        RoutingMode::VllmPrefillDecode {
            prefill_policy,
            decode_policy,
            ..
        } => {
            let prefill = prefill_policy.as_ref().unwrap_or(&policy);
            let decode = decode_policy.as_ref().unwrap_or(&policy);
            matches!(prefill, PolicyConfig::KvAware { .. })
                || matches!(decode, PolicyConfig::KvAware { .. })
        }
        _ => matches!(policy, PolicyConfig::KvAware { .. }),
    };
    if !effective_attached {
        return Err(ConfigError::ValidationFailed {
            reason: "kv_index_config requires a kv_aware policy (--policy kv_aware, or a \
                     --prefill-policy / --decode-policy of kv_aware)"
                .to_string(),
        });
    }
    Ok((policy, mode))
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
        if self.tenant_id.trim().is_empty() {
            return Err(
                "conductor.tenant_id must not be empty; use \"default\" for the default tenant"
                    .to_string(),
            );
        }
        if self.heartbeat_secs == 0 {
            return Err("conductor.heartbeat_secs must be greater than zero".to_string());
        }
        if self.heartbeat_secs > MAX_HEARTBEAT_SECS {
            return Err(format!(
                "conductor.heartbeat_secs ({}) must not exceed {MAX_HEARTBEAT_SECS} seconds",
                self.heartbeat_secs
            ));
        }
        if self.evidence_ttl_ms == 0 {
            return Err(
                "conductor.evidence_ttl_ms must be greater than zero: a zero window never \
                 credits a hit"
                    .to_string(),
            );
        }
        if self.evidence_ttl_ms > MAX_EVIDENCE_TTL_MS {
            return Err(format!(
                "conductor.evidence_ttl_ms ({}) must not exceed {MAX_EVIDENCE_TTL_MS} milliseconds",
                self.evidence_ttl_ms
            ));
        }
        validate_python_hash_seed(&self.hash.python_hash_seed)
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

    fn hash() -> ConductorHashSettings {
        ConductorHashSettings {
            python_hash_seed: "0".to_string(),
        }
    }

    fn minimal(backend: KvIndexBackend) -> KvIndexConfig {
        KvIndexConfig {
            backend,
            conductor: (backend == KvIndexBackend::Conductor).then(|| ConductorBackendConfig {
                url: "http://conductor:13333".to_string(),
                tenant_id: default_tenant_id(),
                heartbeat_secs: default_heartbeat_secs(),
                evidence_ttl_ms: default_evidence_ttl_ms(),
                hash: hash(),
            }),
        }
    }

    #[test]
    fn conductor_backend_without_a_block_is_rejected() {
        let config = KvIndexConfig {
            backend: KvIndexBackend::Conductor,
            conductor: None,
        };
        let error = config.validate().unwrap_err();
        assert!(error.contains("requires a \"conductor\" block"), "{error}");
    }

    #[test]
    fn local_backend_carrying_a_conductor_block_is_rejected() {
        let config = KvIndexConfig {
            backend: KvIndexBackend::Local,
            conductor: minimal(KvIndexBackend::Conductor).conductor,
        };
        let error = config.validate().unwrap_err();
        assert!(error.contains("must not carry"), "{error}");
    }

    #[test]
    fn the_engine_default_seed_is_rejected_with_an_actionable_message() {
        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().hash.python_hash_seed = "vllm-none-hash".to_string();
        let error = config.validate().unwrap_err();
        assert!(error.contains("PYTHONHASHSEED"), "{error}");
        assert!(error.contains("vllm-none-hash"), "{error}");
    }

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

    #[test]
    fn zero_and_oversized_windows_are_rejected() {
        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().evidence_ttl_ms = 0;
        assert!(config.validate().is_err());

        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().heartbeat_secs = 0;
        assert!(config.validate().is_err());

        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().heartbeat_secs = MAX_HEARTBEAT_SECS + 1;
        assert!(config.validate().is_err());

        let mut config = minimal(KvIndexBackend::Conductor);
        config.conductor.as_mut().unwrap().evidence_ttl_ms = MAX_EVIDENCE_TTL_MS + 1;
        assert!(config.validate().is_err());
    }

    #[test]
    fn unknown_fields_are_rejected_instead_of_defaulted() {
        let error = serde_json::from_str::<KvIndexConfig>(
            r#"{"backend":"conductor","conductor":{"url":"http://c:1","evidence_ttl":10}}"#,
        )
        .unwrap_err();
        assert!(error.to_string().contains("evidence_ttl"), "{error}");
    }

    #[test]
    fn the_document_round_trips() {
        let config = minimal(KvIndexBackend::Conductor);
        let json = serde_json::to_string(&config).unwrap();
        let parsed: KvIndexConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, config);
    }

    #[test]
    fn an_empty_document_means_the_local_backend() {
        let config: KvIndexConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.backend, KvIndexBackend::Local);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn a_pd_document_is_rejected_when_both_effective_stages_are_not_kv_aware() {
        let document = minimal(KvIndexBackend::Conductor);
        let policy = PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
            kv_index: None,
        };
        let mode = RoutingMode::VllmPrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        };
        let error = apply_kv_index_document(Some(document), policy, mode).unwrap_err();
        assert!(error.to_string().contains("kv_aware"), "{error}");
    }

    #[test]
    fn a_document_reaches_kv_aware_policies_only() {
        let document = minimal(KvIndexBackend::Conductor);
        let policy = PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
            kv_index: None,
        };
        let (attached, mode) = apply_kv_index_document(
            Some(document.clone()),
            policy,
            RoutingMode::Regular {
                worker_urls: Vec::new(),
            },
        )
        .unwrap();
        assert!(matches!(
            attached,
            PolicyConfig::KvAware {
                kv_index: Some(_),
                ..
            }
        ));
        assert!(!mode.is_pd_mode());

        let round_robin = PolicyConfig::RoundRobin;
        let error = apply_kv_index_document(
            Some(document),
            round_robin,
            RoutingMode::Regular {
                worker_urls: Vec::new(),
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("kv_aware"), "{error}");
    }
}
