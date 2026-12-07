#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

use pyo3::prelude::*;
pub mod backend;
pub mod config;
pub mod logging;
use std::collections::HashMap;

pub mod core;
pub mod data_connector;
pub mod kv_index;
pub mod metrics;
pub mod middleware;
pub mod otel_http;
pub mod otel_trace;
pub mod policies;
pub mod program_scheduling;
pub mod protocols;
pub mod request_identity;
pub mod routers;
pub mod server;
pub mod service_discovery;
pub mod session_affinity;
mod token_estimator;
pub mod tokenizer;
pub mod tree;
pub mod wasm_middleware;
use crate::metrics::PrometheusConfig;

#[pyclass(eq)]
#[derive(Clone, PartialEq, Debug)]
pub enum PolicyType {
    Random,
    RoundRobin,
    CacheAware,
    KvAware,
    PowerOfTwo,
    ConsistentHash,
    StickyLeastLoaded,
    LeastLoad,
}

#[pyclass]
#[derive(Debug, Clone, PartialEq)]
struct Router {
    host: String,
    port: u16,
    worker_urls: Vec<String>,
    policy: PolicyType,
    router_temperature: f64,
    kv_penalty_host: f64,
    kv_penalty_external: f64,
    kv_penalty_disk: f64,
    kv_aware_session_affinity_ttl_secs: Option<u64>,
    session_affinity: config::SessionAffinityMode,
    session_affinity_ttl_secs: u64,
    prefix_preparation_timeout_ms: u64,
    pd_kv_events: Vec<String>,
    kv_event_source: Vec<String>,
    kv_event_replay_source: Vec<String>,
    kv_event_block_size: u32,
    kv_event_model: Option<String>,
    kv_event_strict_recovery: bool,
    kv_hybrid_layout: Option<std::path::PathBuf>,
    mooncake_store_events: Option<String>,
    kv_index_config: Option<std::path::PathBuf>,
    kv_index_backend: Option<String>,
    kv_event_topic: Vec<String>,
    pd_pair: Vec<String>,
    worker_startup_timeout_secs: u64,
    worker_startup_check_interval: u64,
    cache_threshold: f32,
    balance_abs_threshold: usize,
    balance_rel_threshold: f32,
    eviction_interval_secs: u64,
    max_tree_size: usize,
    max_payload_size: usize,
    wasm_middleware: Option<String>,
    wasm_middleware_sha256: Option<String>,
    wasm_middleware_routes: Vec<String>,
    intra_node_data_parallel_size: usize,
    api_key: Option<String>,
    api_key_validation_urls: Vec<String>,
    log_dir: Option<String>,

    log_level: Option<String>,
    service_discovery: bool,
    selector: HashMap<String, String>,
    service_discovery_port: u16,
    service_discovery_namespace: Option<String>,
    prefill_selector: HashMap<String, String>,
    decode_selector: HashMap<String, String>,
    bootstrap_port_annotation: String,
    prometheus_port: Option<u16>,
    prometheus_host: Option<String>,
    request_timeout_secs: u64,
    listen_backlog: u32,
    sse_forward_stall_timeout_secs: u64,
    request_id_headers: Option<Vec<String>>,
    vllm_pd_disaggregation: bool,
    vllm_discovery_address: Option<String>,
    prefill_urls: Option<Vec<(String, Option<u16>)>>,
    decode_urls: Option<Vec<String>>,
    prefill_policy: Option<PolicyType>,
    decode_policy: Option<PolicyType>,
    max_concurrent_requests: usize,
    cors_allowed_origins: Vec<String>,
    // Retry configuration
    retry_max_retries: u32,
    retry_initial_backoff_ms: u64,
    retry_max_backoff_ms: u64,
    retry_backoff_multiplier: f32,
    retry_jitter_factor: f32,
    disable_retries: bool,
    // Circuit breaker configuration
    cb_failure_threshold: u32,
    cb_success_threshold: u32,
    cb_timeout_duration_secs: u64,
    cb_window_duration_secs: u64,
    disable_circuit_breaker: bool,
    // Health check configuration
    health_failure_threshold: u32,
    health_success_threshold: u32,
    health_check_timeout_secs: u64,
    health_check_interval_secs: u64,
    health_check_endpoint: String,
    // IGW (Inference Gateway) configuration
    enable_igw: bool,
    queue_size: usize,
    queue_timeout_secs: u64,
    rate_limit_tokens_per_second: Option<usize>,
    // OpenTelemetry tracing
    enable_trace: bool,
    otlp_traces_endpoint: Option<String>,
    // KV connector for P/D disaggregation.
    kv_connector: String,
    // Explicit Program-level scheduling feature switch and optional overrides.
    enable_program_scheduling: bool,
    program_scheduling_config_json: Option<String>,
}

/// Read and validate the `kv_index_config` document handed in by Python.
fn load_kv_index_document(
    path: Option<&std::path::Path>,
    backend: Option<&str>,
) -> Result<Option<crate::kv_index::KvIndexConfig>, config::ConfigError> {
    use crate::kv_index::{KvIndexBackend, KvIndexConfig};
    let mut document = match path {
        Some(path) => {
            let raw = std::fs::read_to_string(path).map_err(|error| {
                config::ConfigError::ValidationFailed {
                    reason: format!("kv_index_config {}: {error}", path.display()),
                }
            })?;
            let parsed: KvIndexConfig = serde_json::from_str(&raw).map_err(|error| {
                config::ConfigError::ValidationFailed {
                    reason: format!("kv_index_config {}: {error}", path.display()),
                }
            })?;
            Some(parsed)
        }
        None => None,
    };
    if let Some(backend) = backend {
        let backend = KvIndexBackend::parse(backend).map_err(|reason| {
            config::ConfigError::ValidationFailed {
                reason: format!("kv_index_backend: {reason}"),
            }
        })?;
        document = Some(match document {
            Some(mut document) => {
                document.backend = backend;
                document
            }
            None => KvIndexConfig {
                schema_version: 1,
                backend,
                conductor: None,
            },
        });
    }
    if let Some(document) = &document {
        document
            .validate()
            .map_err(|reason| config::ConfigError::ValidationFailed {
                reason: format!("kv_index_config: {reason}"),
            })?;
    }
    Ok(document)
}

/// Attach a placement-index document to the P/D stage policies that are
/// themselves `kv_aware`; other policy kinds need no index and are untouched.
fn attach_kv_index_mode(
    mode: config::RoutingMode,
    kv_index: crate::kv_index::KvIndexConfig,
) -> Result<config::RoutingMode, config::ConfigError> {
    match mode {
        config::RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            prefill_policy,
            decode_policy,
            discovery_address,
        } => {
            let stage = |policy: Option<config::PolicyConfig>| -> Result<_, config::ConfigError> {
                match policy {
                    Some(policy @ config::PolicyConfig::KvAware { .. }) => {
                        Ok(Some(attach_kv_index(policy, kv_index.clone())?))
                    }
                    other => Ok(other),
                }
            };
            Ok(config::RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                discovery_address,
                prefill_policy: stage(prefill_policy)?,
                decode_policy: stage(decode_policy)?,
            })
        }
        other => Ok(other),
    }
}

/// Attach a placement-index document to the `kv_aware` policy.
fn attach_kv_index(
    policy: config::PolicyConfig,
    kv_index: crate::kv_index::KvIndexConfig,
) -> Result<config::PolicyConfig, config::ConfigError> {
    match policy {
        config::PolicyConfig::KvAware {
            router_temperature,
            kv_penalty_host,
            kv_penalty_external,
            kv_penalty_disk,
            static_kv_event_sources,
            ..
        } => Ok(config::PolicyConfig::KvAware {
            router_temperature,
            kv_penalty_host,
            kv_penalty_external,
            kv_penalty_disk,
            static_kv_event_sources,
            kv_index: Some(Box::new(kv_index)),
        }),
        // A placement index only matters to a policy that reads placement.
        // Selecting another policy is a legitimate way to A/B plain load
        // balancing, so say what was ignored instead of refusing to start.
        other => {
            tracing::warn!(
                policy = ?other,
                "kv-index-config is set but no stage policy is kv_aware; \
                 running on the in-process index"
            );
            Ok(other)
        }
    }
}

impl Router {
    /// Convert PyO3 Router to RouterConfig
    pub fn to_router_config(&self) -> config::ConfigResult<config::RouterConfig> {
        use config::{
            DiscoveryConfig, MetricsConfig, PolicyConfig as ConfigPolicyConfig, RoutingMode,
        };

        // Convert policy helper function
        let convert_policy = |policy: &PolicyType| -> ConfigPolicyConfig {
            match policy {
                PolicyType::Random => ConfigPolicyConfig::Random,
                PolicyType::RoundRobin => ConfigPolicyConfig::RoundRobin,
                PolicyType::CacheAware => ConfigPolicyConfig::CacheAware {
                    cache_threshold: self.cache_threshold,
                    balance_abs_threshold: self.balance_abs_threshold,
                    balance_rel_threshold: self.balance_rel_threshold,
                    eviction_interval_secs: self.eviction_interval_secs,
                    max_tree_size: self.max_tree_size,
                },
                PolicyType::KvAware => ConfigPolicyConfig::KvAware {
                    router_temperature: self.router_temperature,
                    kv_penalty_host: self.kv_penalty_host,
                    kv_penalty_external: self.kv_penalty_external,
                    kv_penalty_disk: self.kv_penalty_disk,
                    static_kv_event_sources: Box::default(),
                    kv_index: None,
                },
                PolicyType::PowerOfTwo => ConfigPolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 5, // Default value
                },
                PolicyType::ConsistentHash => ConfigPolicyConfig::ConsistentHash {
                    virtual_nodes: 160, // Default value
                },
                PolicyType::StickyLeastLoaded => ConfigPolicyConfig::StickyLeastLoaded,
                PolicyType::LeastLoad => ConfigPolicyConfig::LeastLoad,
            }
        };

        // Determine routing mode
        let mut mode = if self.enable_igw {
            // IGW mode - routing mode is not used in IGW, but we need to provide a placeholder
            RoutingMode::Regular {
                worker_urls: vec![],
            }
        } else if self.vllm_pd_disaggregation {
            RoutingMode::VllmPrefillDecode {
                prefill_urls: self.prefill_urls.clone().unwrap_or_default(),
                decode_urls: self.decode_urls.clone().unwrap_or_default(),
                prefill_policy: self.prefill_policy.as_ref().map(convert_policy),
                decode_policy: self.decode_policy.as_ref().map(convert_policy),
                discovery_address: self.vllm_discovery_address.clone(),
            }
        } else {
            RoutingMode::Regular {
                worker_urls: self.worker_urls.clone(),
            }
        };

        // Convert main policy and attach static regular-mode KV event sources.
        let mut policy = convert_policy(&self.policy);
        let sources = config::KvSourceOptions {
            layout: self.kv_hybrid_layout.as_deref(),
            publishers: &self.kv_event_source,
            pd_publishers: &self.pd_kv_events,
            replay: &self.kv_event_replay_source,
            topics: &self.kv_event_topic,
            block_size: self.kv_event_block_size,
            model: self.kv_event_model.as_deref(),
        }
        .load(&mode)?;
        if let ConfigPolicyConfig::KvAware {
            static_kv_event_sources,
            ..
        } = &mut policy
        {
            **static_kv_event_sources = sources.regular;
        } else if !sources.regular.is_empty() {
            return Err(config::ConfigError::IncompatibleConfig {
                reason: "--kv-event-source requires the kv_aware policy".to_string(),
            });
        }

        // Placement-index document. Read here rather than in the CLI so the
        // Python entry point and the binary share one code path.
        if let Some(kv_index) = load_kv_index_document(
            self.kv_index_config.as_deref(),
            self.kv_index_backend.as_deref(),
        )? {
            policy = attach_kv_index(policy, kv_index.clone())?;
            // P/D stage policies that are themselves `kv_aware` need the same
            // document; a stage policy of another kind is left alone.
            mode = attach_kv_index_mode(mode, kv_index)?;
        }

        // Service discovery configuration
        let discovery = if self.service_discovery {
            Some(DiscoveryConfig {
                enabled: true,
                namespace: self.service_discovery_namespace.clone(),
                port: self.service_discovery_port,
                check_interval_secs: 60,
                selector: self.selector.clone(),
                prefill_selector: self.prefill_selector.clone(),
                decode_selector: self.decode_selector.clone(),
                bootstrap_port_annotation: self.bootstrap_port_annotation.clone(),
            })
        } else {
            None
        };

        // Metrics configuration
        let metrics = match (self.prometheus_port, self.prometheus_host.as_ref()) {
            (Some(port), Some(host)) => Some(MetricsConfig {
                port,
                host: host.clone(),
            }),
            _ => None,
        };

        Ok(config::RouterConfig {
            epd: None,
            mode,
            pd_kv_event_sources: sources.pd,
            pd_worker_pairs: config::parse_pd_worker_pairs(&self.pd_pair)?,
            kv_event_strict_recovery: self.kv_event_strict_recovery,
            mooncake_store_events: self.mooncake_store_events.clone(),
            policy,
            host: self.host.clone(),
            port: self.port,
            connection_mode: config::ConnectionMode::Http,
            max_payload_size: self.max_payload_size,
            request_timeout_secs: self.request_timeout_secs,
            sse_forward_stall_timeout_secs: self.sse_forward_stall_timeout_secs,
            worker_startup_timeout_secs: self.worker_startup_timeout_secs,
            worker_startup_check_interval_secs: self.worker_startup_check_interval,
            intra_node_data_parallel_size: self.intra_node_data_parallel_size,
            api_key: self.api_key.clone(),
            api_key_validation_urls: self.api_key_validation_urls.clone(),
            discovery,
            metrics,
            log_dir: self.log_dir.clone(),
            log_level: self.log_level.clone(),
            request_id_headers: self.request_id_headers.clone(),
            max_concurrent_requests: self.max_concurrent_requests,
            queue_size: self.queue_size,
            queue_timeout_secs: self.queue_timeout_secs,
            rate_limit_tokens_per_second: self.rate_limit_tokens_per_second,
            cors_allowed_origins: self.cors_allowed_origins.clone(),
            retry: config::RetryConfig {
                max_retries: self.retry_max_retries,
                initial_backoff_ms: self.retry_initial_backoff_ms,
                max_backoff_ms: self.retry_max_backoff_ms,
                backoff_multiplier: self.retry_backoff_multiplier,
                jitter_factor: self.retry_jitter_factor,
            },
            circuit_breaker: config::CircuitBreakerConfig {
                failure_threshold: self.cb_failure_threshold,
                success_threshold: self.cb_success_threshold,
                timeout_duration_secs: self.cb_timeout_duration_secs,
                window_duration_secs: self.cb_window_duration_secs,
            },
            disable_retries: self.disable_retries,
            disable_circuit_breaker: self.disable_circuit_breaker,
            kv_aware_session_affinity_ttl_secs: self.kv_aware_session_affinity_ttl_secs,
            session_affinity: self.session_affinity,
            session_affinity_ttl_secs: self.session_affinity_ttl_secs,
            prefix_preparation_timeout_ms: self.prefix_preparation_timeout_ms,
            health_check: config::HealthCheckConfig {
                failure_threshold: self.health_failure_threshold,
                success_threshold: self.health_success_threshold,
                timeout_secs: self.health_check_timeout_secs,
                check_interval_secs: self.health_check_interval_secs,
                endpoint: self.health_check_endpoint.clone(),
            },
            enable_igw: self.enable_igw,
            history_backend: config::HistoryBackend::Memory,
            enable_profiling: false, // Profiling disabled in Python binding by default
            profile_timeout_secs: 10, // Default profiling timeout
            kv_connector: parse_kv_connector(&self.kv_connector)?,
            program_scheduling: config::ProgramSchedulingConfig::resolve(
                self.enable_program_scheduling,
                self.program_scheduling_config_json.as_deref(),
            )?,
        })
    }
}

fn parse_kv_connector(value: &str) -> config::ConfigResult<config::KvConnector> {
    use clap::ValueEnum;
    use config::{ConfigError, KvConnector};

    KvConnector::from_str(value, true).map_err(|_| {
        let choices = KvConnector::value_variants()
            .iter()
            .filter_map(KvConnector::to_possible_value)
            .map(|choice| choice.get_name().to_owned())
            .collect::<Vec<_>>()
            .join(", ");
        ConfigError::InvalidValue {
            field: "kv_connector".into(),
            value: value.into(),
            reason: format!("expected one of: {choices}"),
        }
    })
}

#[pymethods]
impl Router {
    #[new]
    #[pyo3(signature = (
        worker_urls,
        policy = PolicyType::RoundRobin,
        host = String::from("127.0.0.1"),
        port = 3001,
        worker_startup_timeout_secs = 600,
        worker_startup_check_interval = 30,
        cache_threshold = 0.3,
        balance_abs_threshold = 64,
        balance_rel_threshold = 1.5,
        eviction_interval_secs = 120,
        max_tree_size = 2usize.pow(25),
        max_payload_size = 512 * 1024 * 1024,  // 512MB default for large batches
        intra_node_data_parallel_size = 1,
        api_key = None,
        api_key_validation_urls = vec![],
        log_dir = None,
        log_level = None,
        service_discovery = false,
        selector = HashMap::new(),
        service_discovery_port = 80,
        service_discovery_namespace = None,
        prefill_selector = HashMap::new(),
        decode_selector = HashMap::new(),
        bootstrap_port_annotation = String::from("vllm.ai/bootstrap-port"),
        prometheus_port = None,
        prometheus_host = None,
        request_timeout_secs = 1800,  // Add configurable request timeout
        request_id_headers = None,  // Custom request ID headers
        vllm_pd_disaggregation = false,  // New flag for PD mode
        vllm_discovery_address = None,
        prefill_urls = None,
        decode_urls = None,
        prefill_policy = None,
        decode_policy = None,
        max_concurrent_requests = 32768,
        cors_allowed_origins = vec![],
        // Retry defaults
        retry_max_retries = 5,
        retry_initial_backoff_ms = 50,
        retry_max_backoff_ms = 30_000,
        retry_backoff_multiplier = 1.5,
        retry_jitter_factor = 0.2,
        disable_retries = false,
        // Circuit breaker defaults
        cb_failure_threshold = 10,
        cb_success_threshold = 3,
        cb_timeout_duration_secs = 60,
        cb_window_duration_secs = 120,
        disable_circuit_breaker = false,
        // Health check defaults
        health_failure_threshold = 3,
        health_success_threshold = 2,
        health_check_timeout_secs = 5,
        health_check_interval_secs = 60,
        health_check_endpoint = String::from("/health"),
        // IGW defaults
        enable_igw = false,
        queue_size = 100,
        queue_timeout_secs = 60,
        rate_limit_tokens_per_second = None,
        // Tracing defaults
        enable_trace = false,
        otlp_traces_endpoint = None,
        // KV connector default (PD disaggregation)
        kv_connector = String::from("nixl"),
        wasm_middleware = None,
        wasm_middleware_sha256 = None,
        wasm_middleware_routes = vec![],
        enable_program_scheduling = false,
        program_scheduling_config_json = None,
        router_temperature = 0.0,
        kv_penalty_host = 0.8,
        kv_penalty_external = 0.6,
        kv_penalty_disk = 0.3,
        kv_aware_session_affinity_ttl_secs = None,
        pd_kv_events = vec![],
        kv_event_source = vec![],
        kv_event_replay_source = vec![],
        kv_event_block_size = 16,
        kv_event_model = None,
        kv_event_strict_recovery = false,
        kv_hybrid_layout = None,
        kv_index_config = None,
        kv_index_backend = None,
        kv_event_topic = vec![],
        pd_pair = vec![],
        // Keep the upstream session-affinity options in their positional slots.
        session_affinity = String::from("off"),
        session_affinity_ttl_secs = 7200,
        prefix_preparation_timeout_ms = 1000,
        listen_backlog = server::DEFAULT_LISTEN_BACKLOG,
        mooncake_store_events = None,
        sse_forward_stall_timeout_secs = config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        worker_urls: Vec<String>,
        policy: PolicyType,
        host: String,
        port: u16,
        worker_startup_timeout_secs: u64,
        worker_startup_check_interval: u64,
        cache_threshold: f32,
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        eviction_interval_secs: u64,
        max_tree_size: usize,
        max_payload_size: usize,
        intra_node_data_parallel_size: usize,
        api_key: Option<String>,
        api_key_validation_urls: Vec<String>,
        log_dir: Option<String>,
        log_level: Option<String>,
        service_discovery: bool,
        selector: HashMap<String, String>,
        service_discovery_port: u16,
        service_discovery_namespace: Option<String>,
        prefill_selector: HashMap<String, String>,
        decode_selector: HashMap<String, String>,
        bootstrap_port_annotation: String,
        prometheus_port: Option<u16>,
        prometheus_host: Option<String>,
        request_timeout_secs: u64,
        request_id_headers: Option<Vec<String>>,
        vllm_pd_disaggregation: bool,
        vllm_discovery_address: Option<String>,
        prefill_urls: Option<Vec<(String, Option<u16>)>>,
        decode_urls: Option<Vec<String>>,
        prefill_policy: Option<PolicyType>,
        decode_policy: Option<PolicyType>,
        max_concurrent_requests: usize,
        cors_allowed_origins: Vec<String>,
        retry_max_retries: u32,
        retry_initial_backoff_ms: u64,
        retry_max_backoff_ms: u64,
        retry_backoff_multiplier: f32,
        retry_jitter_factor: f32,
        disable_retries: bool,
        cb_failure_threshold: u32,
        cb_success_threshold: u32,
        cb_timeout_duration_secs: u64,
        cb_window_duration_secs: u64,
        disable_circuit_breaker: bool,
        health_failure_threshold: u32,
        health_success_threshold: u32,
        health_check_timeout_secs: u64,
        health_check_interval_secs: u64,
        health_check_endpoint: String,
        enable_igw: bool,
        queue_size: usize,
        queue_timeout_secs: u64,
        rate_limit_tokens_per_second: Option<usize>,
        enable_trace: bool,
        otlp_traces_endpoint: Option<String>,
        kv_connector: String,
        wasm_middleware: Option<String>,
        wasm_middleware_sha256: Option<String>,
        wasm_middleware_routes: Vec<String>,
        enable_program_scheduling: bool,
        program_scheduling_config_json: Option<String>,
        router_temperature: f64,
        kv_penalty_host: f64,
        kv_penalty_external: f64,
        kv_penalty_disk: f64,
        kv_aware_session_affinity_ttl_secs: Option<u64>,
        pd_kv_events: Vec<String>,
        kv_event_source: Vec<String>,
        kv_event_replay_source: Vec<String>,
        kv_event_block_size: u32,
        kv_event_model: Option<String>,
        kv_event_strict_recovery: bool,
        kv_hybrid_layout: Option<std::path::PathBuf>,
        kv_index_config: Option<std::path::PathBuf>,
        kv_index_backend: Option<String>,
        kv_event_topic: Vec<String>,
        pd_pair: Vec<String>,
        session_affinity: String,
        session_affinity_ttl_secs: u64,
        prefix_preparation_timeout_ms: u64,
        listen_backlog: u32,
        mooncake_store_events: Option<String>,
        sse_forward_stall_timeout_secs: u64,
    ) -> PyResult<Self> {
        let session_affinity = match session_affinity.as_str() {
            "off" => config::SessionAffinityMode::Off,
            "hard" => config::SessionAffinityMode::Hard,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "session_affinity must be 'off' or 'hard', got {other:?}"
                )))
            }
        };
        if wasm_middleware_sha256
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .is_some()
            && wasm_middleware
                .as_deref()
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .is_none()
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "wasm_middleware_sha256 requires wasm_middleware",
            ));
        }
        Ok(Router {
            host,
            port,
            worker_urls,
            policy,
            router_temperature,
            kv_penalty_host,
            kv_penalty_external,
            kv_penalty_disk,
            kv_aware_session_affinity_ttl_secs,
            session_affinity,
            session_affinity_ttl_secs,
            prefix_preparation_timeout_ms,
            pd_kv_events,
            kv_event_source,
            kv_event_replay_source,
            kv_event_block_size,
            kv_event_model,
            kv_event_strict_recovery,
            kv_hybrid_layout,
            mooncake_store_events,
            kv_index_config,
            kv_index_backend,
            kv_event_topic,
            pd_pair,
            worker_startup_timeout_secs,
            worker_startup_check_interval,
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            eviction_interval_secs,
            max_tree_size,
            max_payload_size,
            wasm_middleware,
            wasm_middleware_sha256,
            wasm_middleware_routes,
            enable_program_scheduling,
            intra_node_data_parallel_size,
            api_key,
            api_key_validation_urls,
            log_dir,
            log_level,
            service_discovery,
            selector,
            service_discovery_port,
            service_discovery_namespace,
            prefill_selector,
            decode_selector,
            bootstrap_port_annotation,
            prometheus_port,
            prometheus_host,
            request_timeout_secs,
            listen_backlog,
            sse_forward_stall_timeout_secs,
            request_id_headers,
            vllm_pd_disaggregation,
            vllm_discovery_address,
            prefill_urls,
            decode_urls,
            prefill_policy,
            decode_policy,
            max_concurrent_requests,
            cors_allowed_origins,
            retry_max_retries,
            retry_initial_backoff_ms,
            retry_max_backoff_ms,
            retry_backoff_multiplier,
            retry_jitter_factor,
            disable_retries,
            cb_failure_threshold,
            cb_success_threshold,
            cb_timeout_duration_secs,
            cb_window_duration_secs,
            disable_circuit_breaker,
            health_failure_threshold,
            health_success_threshold,
            health_check_timeout_secs,
            health_check_interval_secs,
            health_check_endpoint,
            enable_igw,
            queue_size,
            queue_timeout_secs,
            rate_limit_tokens_per_second,
            enable_trace,
            otlp_traces_endpoint,
            kv_connector,
            program_scheduling_config_json,
        })
    }

    fn start(&self) -> PyResult<()> {
        // Convert to RouterConfig and validate
        let router_config = self.to_router_config().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Configuration error: {}", e))
        })?;

        // Validate the configuration
        router_config.validate().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Configuration validation failed: {}",
                e
            ))
        })?;

        // Create service discovery config if enabled
        let service_discovery_config = if self.service_discovery {
            Some(service_discovery::ServiceDiscoveryConfig {
                enabled: true,
                selector: self.selector.clone(),
                check_interval: std::time::Duration::from_secs(60),
                port: self.service_discovery_port,
                namespace: self.service_discovery_namespace.clone(),
                // HTTP service discovery only supports the vLLM PD router.
                pd_mode: self.vllm_pd_disaggregation,
                prefill_selector: self.prefill_selector.clone(),
                decode_selector: self.decode_selector.clone(),
                bootstrap_port_annotation: self.bootstrap_port_annotation.clone(),
            })
        } else {
            None
        };

        // Create Prometheus config if enabled
        let prometheus_config = Some(PrometheusConfig {
            port: self.prometheus_port.unwrap_or(29000),
            host: self
                .prometheus_host
                .clone()
                .unwrap_or_else(|| "127.0.0.1".to_string()),
        });

        // Use tokio runtime instead of actix-web System for better compatibility
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        // Block on the async startup function
        runtime.block_on(async move {
            server::startup(server::ServerConfig {
                host: self.host.clone(),
                port: self.port,
                router_config,
                max_payload_size: self.max_payload_size,
                wasm_middleware: self.wasm_middleware.clone(),
                wasm_middleware_sha256: self.wasm_middleware_sha256.clone(),
                wasm_middleware_routes: self.wasm_middleware_routes.clone(),
                log_dir: self.log_dir.clone(),
                log_level: self.log_level.clone(),
                service_discovery_config,
                prometheus_config,
                request_timeout_secs: self.request_timeout_secs,
                pool_idle_timeout_secs: server::DEFAULT_POOL_IDLE_TIMEOUT_SECS,
                listen_backlog: self.listen_backlog,
                request_id_headers: self.request_id_headers.clone(),
                trace_config: if self.enable_trace {
                    Some(config::TraceConfig {
                        otlp_traces_endpoint: self.otlp_traces_endpoint.clone(),
                        ..Default::default()
                    })
                } else {
                    None
                },
            })
            .await
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        })
    }
}

#[pymodule]
fn vllm_router_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PolicyType>()?;
    m.add_class::<Router>()?;
    Ok(())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use config::KvConnector;

    #[test]
    fn python_kv_connector_parsing_reports_valid_values() {
        assert_eq!(
            parse_kv_connector("mooncake-v2").unwrap(),
            KvConnector::MooncakeV2
        );
        assert_eq!(parse_kv_connector("NIXL").unwrap(), KvConnector::Nixl);
        let error = parse_kv_connector("bogus").unwrap_err().to_string();
        assert!(
            error.contains("Invalid value for field 'kv_connector': bogus")
                && error.contains("nixl, mooncake, mooncake-v2, moriio"),
            "{error}"
        );
    }
}
