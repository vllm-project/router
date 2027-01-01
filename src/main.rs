#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg(debug_assertions)]
mod debug_pause;

use clap::{ArgAction, Parser, ValueEnum};
use std::collections::HashMap;
use vllm_router_rs::config::{
    CircuitBreakerConfig, ConfigError, ConfigResult, ConnectionMode, DiscoveryConfig,
    HealthCheckConfig, HistoryBackend, KvConnector, MetricsConfig, PeerFetchConfig, PeerFetchMode,
    PolicyConfig, ProgramSchedulingConfig, RetryConfig, RouterConfig, RoutingMode, TraceConfig,
    WorkerMetricLabel,
};
use vllm_router_rs::metrics::PrometheusConfig;
use vllm_router_rs::server::{self, PdPrefillBypassConfig, PdPrefillBypassPolicy, ServerConfig};
use vllm_router_rs::service_discovery::ServiceDiscoveryConfig;

type PrefillArgs = (String, Option<u16>);

fn split_prefill_args_from_others(
    args: impl IntoIterator<Item = String>,
) -> Result<(Vec<PrefillArgs>, Vec<String>), String> {
    let mut args = args.into_iter().peekable();
    let mut prefill = vec![];
    let mut other = vec![];

    while let Some(arg) = args.next() {
        if arg != ("--prefill") {
            other.push(arg);
            continue;
        }
        // require a URL after we see the --prefill argument
        let url = args
            .next()
            .ok_or("--prefill requires a URL immediately after")?;
        if url.starts_with("-") {
            return Err(format!("Invalid url {url}"));
        }

        // optional port afterwards
        let port = match args.peek() {
            Some(arg) if arg.eq_ignore_ascii_case("none") => {
                args.next(); // consume it and ignore
                None
            }
            Some(arg) if !arg.starts_with("-") => match arg.parse::<u16>() {
                Ok(port) => {
                    args.next();
                    Some(port)
                }
                Err(_) => None,
            },
            _ => None,
        };
        prefill.push((url, port))
    }

    Ok((prefill, other))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum Backend {
    #[value(name = "vllm")]
    Vllm,
    #[value(name = "trtllm")]
    Trtllm,
    #[value(name = "openai")]
    Openai,
    #[value(name = "anthropic")]
    Anthropic,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Backend::Vllm => "vllm",
            Backend::Trtllm => "trtllm",
            Backend::Openai => "openai",
            Backend::Anthropic => "anthropic",
        };
        write!(f, "{}", s)
    }
}

#[derive(Parser, Debug)]
#[command(name = "vllm-router")]
#[command(version)]
#[command(about = "VLLM Router - High-performance request distribution across worker nodes")]
#[command(long_about = r#"
VLLM Router - High-performance request distribution across worker nodes

Usage:
This launcher enables starting a router with individual worker instances. It is useful for
multi-node setups or when you want to start workers and router separately.

Examples:
  # Regular mode (HTTP reverse-proxy of OpenAI messages)
  vllm-router --worker-urls http://worker1:8000 http://worker2:8000

  # Regular mode with a vLLM rust Inference worker (router sends token_ids)
  vllm-router --worker-urls grpc://worker1:50051

  # vLLM PD mode with pure service discovery (workers register themselves)
  vllm-router --vllm-pd-disaggregation \
    --vllm-discovery-address 0.0.0.0:30001 \
    --policy consistent_hash

  # Note: In vLLM mode, prefill/decode workers automatically register their
  # HTTP and ZMQ addresses via service discovery. No static --prefill or
  # --decode parameters are needed.

"#)]
struct CliArgs {
    /// E+PD or E/P/D encoder orchestration as JSON (encoder_urls, consumer_zmq_addrs).
    /// Rust gRPC EPD with Prompt.Media needs vLLM 0.36.0 or later. Startup
    /// and later worker adds refuse a gRPC encoder or consumer whose engine
    /// version is older, empty, or unreadable.
    #[arg(long)]
    epd_config: Option<String>,
    /// Host address to bind the router server
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port number to bind the router server
    #[arg(long, default_value_t = 30000)]
    port: u16,

    /// List of worker URLs (`http(s)://` reverse-proxy, or `grpc://` Inference)
    #[arg(long, num_args = 0..)]
    worker_urls: Vec<String>,

    /// Load balancing policy to use. kv_aware uses stage-specific load profiles in PD mode.
    #[arg(long, default_value = "cache_aware", value_parser = ["random", "round_robin", "cache_aware", "kv_aware", "power_of_two", "consistent_hash", "sticky_least_loaded", "least_load", "rendezvous_hash"])]
    policy: String,

    /// Enable Program-level scheduling independently of the request-level
    /// load-balancing policy. Defaults to verified exact counts with estimation fallback.
    #[arg(long, default_value_t = false)]
    enable_program_scheduling: bool,

    /// Optional JSON object overriding Program-level scheduling defaults.
    /// Requires --enable-program-scheduling. Use {"token_count_mode":"estimated"}
    /// for compatible byte-estimated counts; HTTP text tokenization is opt-in.
    #[arg(long)]
    program_scheduling_config_json: Option<String>,

    /// Enable vLLM PD (Prefill-Decode) disaggregated mode with vLLM-specific two-stage processing
    #[arg(long, default_value_t = false)]
    vllm_pd_disaggregation: bool,

    /// ZMQ service discovery address for vLLM P2P NCCL coordination (e.g., "0.0.0.0:30001")
    /// Required for --vllm-pd-disaggregation mode. Workers register their HTTP and ZMQ addresses here.
    #[arg(long)]
    vllm_discovery_address: Option<String>,

    /// Decode server URL (can be specified multiple times)
    #[arg(long, action = ArgAction::Append)]
    decode: Vec<String>,

    /// Restrict a Prefill worker to its compatible Decode workers in a mixed P/D pool.
    #[arg(long = "pd-pair", action = ArgAction::Append, value_name = "PREFILL=DECODE[,DECODE...]")]
    pd_pair: Vec<String>,

    /// Static KV event publishers for KV-aware prefill or decode workers.
    /// Specify "URL=ZMQ_PUB_ENDPOINT[,ENDPOINT...]" once per worker in DP-rank
    /// order. Block size defaults to 16.
    /// Use the shared KV event replay, block size and model options for static sources.
    #[arg(
        long = "pd-kv-events",
        action = ArgAction::Append,
        value_name = "URL=ENDPOINT[,ENDPOINT...]"
    )]
    pd_kv_events: Vec<String>,
    /// Prefill policy for the PD router, including IGW mode (defaults to --policy).
    /// kv_aware uses the prefill load profile.
    #[arg(long, value_parser = ["random", "round_robin", "cache_aware", "kv_aware", "power_of_two", "consistent_hash", "sticky_least_loaded", "least_load", "rendezvous_hash"])]
    prefill_policy: Option<String>,

    /// Decode policy for the PD router, including IGW mode (defaults to --policy).
    #[arg(long, value_parser = ["random", "round_robin", "cache_aware", "kv_aware", "power_of_two", "consistent_hash", "sticky_least_loaded", "least_load", "rendezvous_hash"])]
    decode_policy: Option<String>,

    /// Timeout in seconds for worker startup
    #[arg(long, default_value_t = 600)]
    worker_startup_timeout_secs: u64,

    /// Interval in seconds between checks for worker startup
    #[arg(long, default_value_t = 30)]
    worker_startup_check_interval: u64,

    /// Cache threshold (0.0-1.0) for cache-aware routing
    #[arg(long, default_value_t = 0.3)]
    cache_threshold: f32,

    /// Absolute threshold for load balancing
    #[arg(long, default_value_t = 64)]
    balance_abs_threshold: usize,

    /// Relative threshold for load balancing
    #[arg(long, default_value_t = 1.5)]
    balance_rel_threshold: f32,

    /// Interval in seconds between cache eviction operations
    #[arg(long, default_value_t = 120)]
    eviction_interval: u64,

    /// Per-worker character budget in each model tree (enforced at cache eviction)
    #[arg(long, default_value_t = 1 << 25)]
    max_tree_size: usize,

    /// Softmax temperature for kv_aware (0 selects the minimum cost).
    #[arg(long, default_value_t = 0.0)]
    router_temperature: f64,

    /// Enable kv_aware session affinity and set its idle TTL in seconds.
    /// P/D uses decode-only soft affinity based on pending plus active requests.
    /// Omit to disable session affinity while keeping KV-aware routing enabled.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=31_536_000))]
    kv_aware_session_affinity_ttl_secs: Option<u64>,

    /// Use bounded prefix history to break eligible Regular kv_aware ties.
    #[arg(long, default_value_t = false)]
    kv_aware_completion_history: bool,

    /// Pin a session to the worker that served it. `off` leaves every current
    /// launch line unchanged. `hard` never moves a pin because of load.
    /// `soft` keeps the pin while its load is below `ceil((sum(load)+1)/n)`
    /// and otherwise places again with `--policy`.
    /// `kv_aware`, `sticky_least_loaded`, `consistent_hash`, and
    /// `rendezvous_hash` keep their own placement. In P/D it sets both the
    /// prefill and the decode pin; a stage flag overrides one stage.
    #[arg(long, default_value = "off", value_parser = ["off", "hard", "soft"])]
    session_affinity: String,

    /// Idle seconds before a hard or soft session pin is forgotten. Bounded to
    /// 1..=31536000 by config validation, only when the pin is on.
    #[arg(long, default_value_t = 7200)]
    session_affinity_ttl_secs: u64,

    /// P/D prefill session pin. Unset inherits `--session-affinity`.
    /// Ignored with a warning without `--vllm-pd-disaggregation` or `--enable-igw`.
    #[arg(long, value_parser = ["off", "hard", "soft"])]
    prefill_session_affinity: Option<String>,

    /// P/D decode session pin. Unset inherits `--session-affinity`.
    /// Ignored with a warning without `--vllm-pd-disaggregation` or `--enable-igw`.
    #[arg(long, value_parser = ["off", "hard", "soft"])]
    decode_session_affinity: Option<String>,

    /// Idle seconds for the P/D prefill pin. Unset inherits
    /// `--session-affinity-ttl-secs`.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=31_536_000))]
    prefill_session_affinity_ttl_secs: Option<u64>,

    /// Idle seconds for the P/D decode pin. Unset inherits
    /// `--session-affinity-ttl-secs`.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=31_536_000))]
    decode_session_affinity_ttl_secs: Option<u64>,
    /// Deadline in milliseconds (1-60000) shared by one request's candidate
    /// HTTP workers to prepare token IDs (/render or /tokenize), used by
    /// cache_aware and kv_aware. A worker that has not answered by then has no
    /// prepared tokens for that request.
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u64).range(1..=60_000))]
    prefix_preparation_timeout_ms: u64,
    /// Exclusive threshold for estimated uncached tokens on D (minimum 2). Requires a cached prefix.
    #[arg(long, default_value_t = 2048)]
    pd_bypass_d_max_tokens: usize,
    /// Exclusive threshold for the estimated uncached prompt fraction on D in short-suffix checks.
    #[arg(long, default_value_t = 0.7)]
    pd_bypass_d_max_ratio: f64,
    /// Router bypass policy. Unset leaves bypass off.
    #[arg(long, value_enum)]
    pd_bypass_policy: Option<PdPrefillBypassPolicy>,
    /// P batch-budget ratio required by busy_prefill and short_suffix_or_busy_prefill.
    #[arg(long)]
    pd_bypass_p_busy_ratio: Option<f64>,
    /// Static KV event publishers for regular kv_aware workers.
    #[arg(long = "kv-event-source", action = ArgAction::Append, value_name = "WORKER_URL=ENDPOINT[,ENDPOINT...]")]
    kv_event_source: Vec<String>,
    /// Optional ZMQ replay endpoints, one per DP rank, keyed by worker URL.
    #[arg(long = "kv-event-replay-source", action = ArgAction::Append, value_name = "WORKER_URL=ENDPOINT[,ENDPOINT...]")]
    kv_event_replay_source: Vec<String>,
    /// Topics for static KV event publishers in DP-rank order.
    #[arg(long, action = ArgAction::Append, value_name = "WORKER_URL=TOPIC[,TOPIC...]")]
    kv_event_topic: Vec<String>,
    /// KV cache block size for static event publishers.
    #[arg(long, default_value_t = 16)]
    kv_event_block_size: u32,
    /// Shared model identity for workers using static event publishers.
    #[arg(long)]
    kv_event_model: Option<String>,
    /// Require complete KV event recovery or a worker KV clear to restore placement credit.
    #[arg(long, default_value_t = false)]
    kv_event_strict_recovery: bool,
    /// KV cache layouts for colocated or P/D workers, keyed by worker URL.
    #[arg(long)]
    kv_hybrid_layout: Option<std::path::PathBuf>,
    /// Mooncake Store event publisher for KV-aware routing.
    #[arg(long)]
    mooncake_store_events: Option<String>,
    /// Transfer credit for host-resident KV blocks.
    #[arg(long, default_value_t = 0.8)]
    kv_penalty_host: f64,
    #[arg(long, default_value_t = 0.6)]
    kv_penalty_external: f64,
    #[arg(long, default_value_t = 0.3)]
    kv_penalty_disk: f64,
    /// Peer fetch planner for kv_aware: off, shadow (plan and report only), or
    /// active (send kv_transfer_params so the destination engine fetches the prefix).
    #[arg(long, default_value = "off", value_parser = ["off", "shadow", "active"])]
    peer_fetch_mode: String,
    /// Minimum blocks the source must hold beyond the destination.
    #[arg(long, default_value_t = 64)]
    peer_fetch_min_prefix_blocks: u32,
    /// The source counts as busy at this many active requests.
    #[arg(long, default_value_t = 1)]
    peer_fetch_source_load_threshold: usize,
    /// Transfer must cost less than this fraction of the prefill it saves.
    #[arg(long, default_value_t = 0.8)]
    peer_fetch_margin: f64,
    /// Estimated prefill cost in microseconds per token.
    #[arg(long, default_value_t = 50.0)]
    peer_fetch_prefill_us_per_token: f64,
    /// Estimated fixed transfer cost in milliseconds.
    #[arg(long, default_value_t = 5.0)]
    peer_fetch_fixed_ms: f64,
    /// Estimated transfer cost in microseconds per token.
    #[arg(long, default_value_t = 5.0)]
    peer_fetch_us_per_token: f64,
    /// Shadow mode only: plan without checking worker capability, to measure
    /// what peer fetch would save once capabilities are declared.
    #[arg(long)]
    peer_fetch_ignore_capability: bool,
    /// Active mode: most peer fetches in flight against one source worker.
    #[arg(long, default_value_t = 4)]
    peer_fetch_max_inflight_per_source: usize,
    /// Declared peer-fetch capability for one worker; repeatable.
    #[arg(long = "peer-fetch-capability", action = ArgAction::Append, value_name = "WORKER_URL=JSON")]
    peer_fetch_capability: Vec<String>,

    /// Maximum payload size in bytes
    #[arg(long, default_value_t = 536870912)] // 512MB
    max_payload_size: usize,

    /// Path to a WASM Component Model OnRequest middleware artifact
    #[arg(long)]
    wasm_middleware: Option<String>,

    /// Optional SHA-256 hex digest that must match --wasm-middleware
    #[arg(long)]
    wasm_middleware_sha256: Option<String>,

    /// HTTP paths that invoke the WASM middleware (repeatable).
    /// Defaults to /v1/chat/completions when --wasm-middleware is set.
    #[arg(long = "wasm-middleware-route", action = ArgAction::Append)]
    wasm_middleware_routes: Vec<String>,

    /// Intra-node data parallel size (number of DP replicas per worker URL). When > 1, the router will create multiple worker instances per URL, one for each DP rank.
    #[arg(long, default_value_t = 1)]
    intra_node_data_parallel_size: usize,

    /// API key for worker authorization
    #[arg(long)]
    api_key: Option<String>,

    /// Allow the worker API key on configured plaintext gRPC transports
    #[arg(long)]
    allow_plaintext_grpc_worker_auth: bool,

    /// API key validation URLs (defaults to env file)
    #[arg(long, num_args = 0..)]
    api_key_validation_urls: Vec<String>,

    /// Backend to route requests to (vllm, trtllm, openai, anthropic)
    #[arg(long, value_enum, default_value_t = Backend::Vllm, alias = "runtime")]
    backend: Backend,

    /// Directory to store log files
    #[arg(long)]
    log_dir: Option<String>,

    /// Set the logging level
    #[arg(long, default_value = "info", value_parser = ["debug", "info", "warn", "error"])]
    log_level: String,

    /// Enable OpenTelemetry tracing
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Tracing (OpenTelemetry)"
    )]
    enable_trace: bool,

    /// OTLP collector endpoint (format: host:port). If omitted, respects OTEL_EXPORTER_OTLP_ENDPOINT.
    #[arg(long, help_heading = "Tracing (OpenTelemetry)")]
    otlp_traces_endpoint: Option<String>,

    /// Parent-based sampling ratio for OpenTelemetry traces.
    #[arg(long, default_value_t = 1.0, help_heading = "Tracing (OpenTelemetry)")]
    otel_sampling_ratio: f64,

    /// Exact HTTP paths to exclude from OpenTelemetry server spans.
    #[arg(long, num_args = 0.., help_heading = "Tracing (OpenTelemetry)")]
    otel_excluded_paths: Vec<String>,

    /// Enable Kubernetes service discovery
    #[arg(long, default_value_t = false)]
    service_discovery: bool,

    /// Label selector for Kubernetes service discovery (format: key1=value1 key2=value2)
    #[arg(long, num_args = 0..)]
    selector: Vec<String>,

    /// Port to use for discovered worker pods
    #[arg(long, default_value_t = 80)]
    service_discovery_port: u16,

    /// Kubernetes namespace to watch for pods
    #[arg(long)]
    service_discovery_namespace: Option<String>,

    /// Label selector for prefill server pods in PD mode
    #[arg(long, num_args = 0..)]
    prefill_selector: Vec<String>,

    /// Label selector for decode server pods in PD mode
    #[arg(long, num_args = 0..)]
    decode_selector: Vec<String>,

    /// Port to expose Prometheus metrics
    #[arg(long, default_value_t = 29000)]
    prometheus_port: u16,

    /// Host address to bind the Prometheus metrics server
    #[arg(long, default_value = "127.0.0.1")]
    prometheus_host: String,

    /// Label registered worker metrics by reusable slot or worker URL
    #[arg(long, value_enum, default_value = "slot")]
    worker_metric_label: WorkerMetricLabel,

    /// Custom HTTP headers to check for request IDs
    #[arg(long, num_args = 0..)]
    request_id_headers: Vec<String>,

    /// Request timeout in seconds
    #[arg(long, default_value_t = 1800)]
    request_timeout_secs: u64,

    /// Maximum time in seconds for an SSE frame to wait for downstream queue capacity
    #[arg(long, default_value_t = vllm_router_rs::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS)]
    sse_forward_stall_timeout_secs: u64,

    /// Idle timeout in seconds for pooled backend HTTP connections. Should be
    /// lower than the backend's keep-alive timeout (vLLM defaults to 5s); 0
    /// disables connection reuse entirely
    #[arg(long, default_value_t = vllm_router_rs::server::DEFAULT_POOL_IDLE_TIMEOUT_SECS)]
    pool_idle_timeout_secs: u64,

    /// `listen(2)` backlog of the client-facing socket: how many completed
    /// connections can wait to be accepted. The kernel caps it at
    /// net.core.somaxconn. Raise it for clients that open many connections at once
    #[arg(long, default_value_t = vllm_router_rs::server::DEFAULT_LISTEN_BACKLOG, value_parser = clap::value_parser!(u32).range(1..=2_147_483_647))]
    listen_backlog: u32,

    /// Maximum number of concurrent requests allowed
    #[arg(long, default_value_t = 32768)]
    max_concurrent_requests: usize,

    /// CORS allowed origins
    #[arg(long, num_args = 0..)]
    cors_allowed_origins: Vec<String>,

    // Retry configuration
    /// Maximum number of retries
    #[arg(long, default_value_t = 5)]
    retry_max_retries: u32,

    /// Initial backoff in milliseconds for retries
    #[arg(long, default_value_t = 50)]
    retry_initial_backoff_ms: u64,

    /// Maximum backoff in milliseconds for retries
    #[arg(long, default_value_t = 30000)]
    retry_max_backoff_ms: u64,

    /// Backoff multiplier for exponential backoff
    #[arg(long, default_value_t = 1.5)]
    retry_backoff_multiplier: f32,

    /// Jitter factor for retry backoff
    #[arg(long, default_value_t = 0.2)]
    retry_jitter_factor: f32,

    /// Disable retries
    #[arg(long, default_value_t = false)]
    disable_retries: bool,

    // Circuit breaker configuration
    /// Number of failures before circuit breaker opens
    #[arg(long, default_value_t = 10)]
    cb_failure_threshold: u32,

    /// Number of successes before circuit breaker closes
    #[arg(long, default_value_t = 3)]
    cb_success_threshold: u32,

    /// Timeout duration in seconds for circuit breaker
    #[arg(long, default_value_t = 60)]
    cb_timeout_duration_secs: u64,

    /// Window duration in seconds for circuit breaker
    #[arg(long, default_value_t = 120)]
    cb_window_duration_secs: u64,

    /// Disable circuit breaker
    #[arg(long, default_value_t = false)]
    disable_circuit_breaker: bool,

    // Health check configuration
    /// Number of consecutive health check failures before marking worker unhealthy
    #[arg(long, default_value_t = 3)]
    health_failure_threshold: u32,

    /// Number of consecutive health check successes before marking worker healthy
    #[arg(long, default_value_t = 2)]
    health_success_threshold: u32,

    /// Timeout in seconds for health check requests
    #[arg(long, default_value_t = 5)]
    health_check_timeout_secs: u64,

    /// Interval in seconds between runtime health checks
    #[arg(long, default_value_t = 60)]
    health_check_interval_secs: u64,

    /// Health check endpoint path
    #[arg(long, default_value = "/health")]
    health_check_endpoint: String,

    /// Probe idle standalone HTTP workers every N seconds (0 disables generation canaries)
    #[arg(long, default_value_t = 0)]
    worker_canary_interval_secs: u64,

    // IGW (Inference Gateway) configuration
    /// Enable Inference Gateway mode
    #[arg(long, default_value_t = false)]
    enable_igw: bool,

    /// History backend configuration (memory or none)
    #[arg(long, default_value = "memory", value_parser = ["memory", "none"])]
    history_backend: String,

    /// Enable profiling calls to vLLM workers
    #[arg(long, default_value_t = false)]
    profile: bool,

    /// KV connector type for PD disaggregation
    #[arg(long, value_enum, default_value_t = KvConnector::Nixl)]
    kv_connector: KvConnector,
}

/// Clap admits only `off`, `hard`, and `soft`.
fn session_affinity_mode(value: &str) -> vllm_router_rs::config::SessionAffinityMode {
    match value {
        "hard" => vllm_router_rs::config::SessionAffinityMode::Hard,
        "soft" => vllm_router_rs::config::SessionAffinityMode::Soft,
        _ => vllm_router_rs::config::SessionAffinityMode::Off,
    }
}

impl CliArgs {
    /// Parse selector strings into HashMap
    fn parse_selector(selector_list: &[String]) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for item in selector_list {
            if let Some(eq_pos) = item.find('=') {
                let key = item[..eq_pos].to_string();
                let value = item[eq_pos + 1..].to_string();
                map.insert(key, value);
            }
        }
        map
    }

    /// The `peer_fetch` block, or `None` when the mode is off so existing
    /// invocations build exactly the config they did before.
    fn peer_fetch_config(&self) -> Option<Box<PeerFetchConfig>> {
        let mode = match self.peer_fetch_mode.as_str() {
            "shadow" => PeerFetchMode::Shadow,
            "active" => PeerFetchMode::Active,
            _ => return None,
        };
        Some(Box::new(PeerFetchConfig {
            mode,
            min_prefix_blocks: self.peer_fetch_min_prefix_blocks,
            source_load_threshold: self.peer_fetch_source_load_threshold,
            margin: self.peer_fetch_margin,
            prefill_us_per_token: self.peer_fetch_prefill_us_per_token,
            transfer_fixed_ms: self.peer_fetch_fixed_ms,
            transfer_us_per_token: self.peer_fetch_us_per_token,
            ignore_capability: self.peer_fetch_ignore_capability,
            max_inflight_per_source: self.peer_fetch_max_inflight_per_source,
            capabilities: HashMap::new(),
        }))
    }

    /// Convert policy string to PolicyConfig
    fn parse_policy(&self, policy_str: &str) -> PolicyConfig {
        match policy_str {
            "random" => PolicyConfig::Random,
            "round_robin" => PolicyConfig::RoundRobin,
            "cache_aware" => PolicyConfig::CacheAware {
                cache_threshold: self.cache_threshold,
                balance_abs_threshold: self.balance_abs_threshold,
                balance_rel_threshold: self.balance_rel_threshold,
                eviction_interval_secs: self.eviction_interval,
                max_tree_size: self.max_tree_size,
            },
            "kv_aware" => PolicyConfig::KvAware {
                router_temperature: self.router_temperature,
                kv_penalty_host: self.kv_penalty_host,
                kv_penalty_external: self.kv_penalty_external,
                kv_penalty_disk: self.kv_penalty_disk,
                static_kv_event_sources: Box::default(),
                peer_fetch: self.peer_fetch_config(),
            },
            "power_of_two" => PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 5, // Default value
            },
            "consistent_hash" => PolicyConfig::ConsistentHash {
                virtual_nodes: 160, // Default value
            },
            "sticky_least_loaded" => PolicyConfig::StickyLeastLoaded,
            "least_load" => PolicyConfig::LeastLoad,
            "rendezvous_hash" => PolicyConfig::RendezvousHash,
            _ => PolicyConfig::RoundRobin, // Fallback
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn parse_pd_kv_events(
        specs: &[String],
    ) -> ConfigResult<HashMap<String, vllm_router_rs::config::PdKvEventSources>> {
        vllm_router_rs::config::parse_pd_kv_events(specs)
    }

    /// Convert CLI arguments to RouterConfig
    fn to_router_config(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<RouterConfig> {
        // Determine routing mode
        let mode = if self.enable_igw {
            // IGW mode - routing mode is not used in IGW, but we need to provide a placeholder
            RoutingMode::Regular {
                worker_urls: vec![],
            }
        } else if matches!(self.backend, Backend::Openai) {
            // OpenAI backend mode - use worker_urls as base(s)
            RoutingMode::OpenAI {
                worker_urls: self.worker_urls.clone(),
            }
        } else if self.vllm_pd_disaggregation {
            // Use decode URLs from CLI arguments (already parsed by clap)
            let decode_urls = &self.decode;

            // Support multiple discovery/configuration modes:
            // 1. Static URLs (--prefill/--decode)
            // 2. vLLM ZMQ discovery (--vllm-discovery-address)
            // 3. K8s service discovery (--service-discovery with --prefill-selector/--decode-selector)
            let use_static_urls = !prefill_urls.is_empty() || !decode_urls.is_empty();
            let use_vllm_discovery = self.vllm_discovery_address.is_some();
            let use_k8s_discovery = self.service_discovery
                && (!self.prefill_selector.is_empty() || !self.decode_selector.is_empty());

            if !use_static_urls && !use_vllm_discovery && !use_k8s_discovery {
                return Err(ConfigError::ValidationFailed {
                    reason: "vLLM PD disaggregation mode requires one of: --vllm-discovery-address, --prefill/--decode URLs, or --service-discovery with --prefill-selector/--decode-selector".to_string(),
                });
            }

            // Use decode URLs directly from CLI
            let final_decode_urls = decode_urls.clone();

            // Log the discovery/configuration mode being used
            if use_k8s_discovery {
                eprintln!("ℹ️  INFO: Using K8s service discovery mode for vLLM PD disaggregation.");
                eprintln!("   Prefill selector: {:?}", self.prefill_selector);
                eprintln!("   Decode selector: {:?}", self.decode_selector);
                if use_static_urls {
                    eprintln!(
                        "   Static fallback URLs - Prefill: {:?}, Decode: {:?}",
                        prefill_urls, final_decode_urls
                    );
                }
            } else if use_static_urls && use_vllm_discovery {
                eprintln!("ℹ️  INFO: Using hybrid mode - static URLs as fallback, vLLM ZMQ discovery for dynamic workers.");
                eprintln!("   Prefill URLs: {:?}", prefill_urls);
                eprintln!("   Decode URLs: {:?}", final_decode_urls);
                eprintln!("   Discovery address: {:?}", self.vllm_discovery_address);
            } else if use_static_urls {
                eprintln!("ℹ️  INFO: Using static URL mode without service discovery.");
                eprintln!("   Prefill URLs: {:?}", prefill_urls);
                eprintln!("   Decode URLs: {:?}", final_decode_urls);
            } else {
                eprintln!("ℹ️  INFO: Using vLLM ZMQ service discovery mode.");
                eprintln!("   Discovery address: {:?}", self.vllm_discovery_address);
            }

            RoutingMode::VllmPrefillDecode {
                prefill_urls: prefill_urls.clone(),
                decode_urls: final_decode_urls,
                prefill_policy: self.prefill_policy.as_ref().map(|p| self.parse_policy(p)),
                decode_policy: self.decode_policy.as_ref().map(|p| self.parse_policy(p)),
                discovery_address: self.vllm_discovery_address.clone(),
            }
        } else {
            // Regular mode
            if !self.service_discovery && self.worker_urls.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "Regular mode requires --worker-urls when not using service discovery"
                        .to_string(),
                });
            }
            RoutingMode::Regular {
                worker_urls: self.worker_urls.clone(),
            }
        };

        let kv_sources = vllm_router_rs::config::KvSourceOptions {
            layout: self.kv_hybrid_layout.as_deref(),
            publishers: &self.kv_event_source,
            pd_publishers: &self.pd_kv_events,
            replay: &self.kv_event_replay_source,
            topics: &self.kv_event_topic,
            block_size: self.kv_event_block_size,
            model: self.kv_event_model.as_deref(),
        }
        .load(&mode)?;

        // Main policy
        let mut policy = self.parse_policy(&self.policy);
        if let PolicyConfig::KvAware {
            static_kv_event_sources: configured,
            ..
        } = &mut policy
        {
            **configured = kv_sources.regular;
        } else if !kv_sources.regular.is_empty() {
            return Err(ConfigError::IncompatibleConfig {
                reason: "--kv-event-source and --kv-hybrid-layout require --policy kv_aware in regular mode".to_string(),
            });
        }

        if self.peer_fetch_mode != "off" && !matches!(policy, PolicyConfig::KvAware { .. }) {
            return Err(ConfigError::IncompatibleConfig {
                reason: "--peer-fetch-mode requires --policy kv_aware".to_string(),
            });
        }
        let capabilities = vllm_router_rs::config::parse_static_transfer_capabilities(
            &self.peer_fetch_capability,
        )?;
        if let PolicyConfig::KvAware {
            peer_fetch: Some(block),
            ..
        } = &mut policy
        {
            block.capabilities = capabilities;
        } else if !capabilities.is_empty() {
            return Err(ConfigError::IncompatibleConfig {
                reason: "--peer-fetch-capability requires --policy kv_aware and --peer-fetch-mode shadow or active".to_string(),
            });
        }

        // Service discovery configuration
        let discovery = if self.service_discovery {
            Some(DiscoveryConfig {
                enabled: true,
                namespace: self.service_discovery_namespace.clone(),
                port: self.service_discovery_port,
                check_interval_secs: 60,
                selector: Self::parse_selector(&self.selector),
                prefill_selector: Self::parse_selector(&self.prefill_selector),
                decode_selector: Self::parse_selector(&self.decode_selector),
                bootstrap_port_annotation: "vllm.ai/bootstrap-port".to_string(),
            })
        } else {
            None
        };

        // Metrics configuration
        let metrics = Some(MetricsConfig {
            worker_metric_label: self.worker_metric_label,
            port: self.prometheus_port,
            host: self.prometheus_host.clone(),
        });

        let connection_mode = ConnectionMode::Http;

        let api_key_validation_urls = if !self.api_key_validation_urls.is_empty() {
            self.api_key_validation_urls.clone()
        } else if let Ok(raw_urls) = std::env::var("API_KEY_VALIDATION_URLS") {
            raw_urls
                .split(',')
                .map(|url| url.trim().to_string())
                .filter(|url| !url.is_empty())
                .collect()
        } else {
            Vec::new()
        };

        let program_scheduling = ProgramSchedulingConfig::resolve(
            self.enable_program_scheduling,
            self.program_scheduling_config_json.as_deref(),
        )?;

        // Build RouterConfig
        Ok(RouterConfig {
            epd: self
                .epd_config
                .as_deref()
                .map(serde_json::from_str)
                .transpose()
                .map_err(|e| vllm_router_rs::config::ConfigError::ValidationFailed {
                    reason: format!("Invalid --epd-config: {e}"),
                })?,
            mode,
            pd_kv_event_sources: kv_sources.pd,
            pd_worker_pairs: vllm_router_rs::config::parse_pd_worker_pairs(&self.pd_pair)?,
            kv_event_strict_recovery: self.kv_event_strict_recovery,
            mooncake_store_events: self.mooncake_store_events.clone(),
            policy,
            prefill_policy: self.prefill_policy.as_ref().map(|p| self.parse_policy(p)),
            decode_policy: self.decode_policy.as_ref().map(|p| self.parse_policy(p)),
            connection_mode,
            host: self.host.clone(),
            port: self.port,
            max_payload_size: self.max_payload_size,
            request_timeout_secs: self.request_timeout_secs,
            sse_forward_stall_timeout_secs: self.sse_forward_stall_timeout_secs,
            worker_startup_timeout_secs: self.worker_startup_timeout_secs,
            worker_startup_check_interval_secs: self.worker_startup_check_interval,
            intra_node_data_parallel_size: self.intra_node_data_parallel_size,
            api_key: self.api_key.clone(),
            allow_plaintext_grpc_worker_auth: self.allow_plaintext_grpc_worker_auth,
            api_key_validation_urls,
            discovery,
            metrics,
            log_dir: self.log_dir.clone(),
            log_level: Some(self.log_level.clone()),
            request_id_headers: if self.request_id_headers.is_empty() {
                None
            } else {
                Some(self.request_id_headers.clone())
            },
            max_concurrent_requests: self.max_concurrent_requests,
            queue_size: 100,        // Default queue size
            queue_timeout_secs: 60, // Default timeout
            cors_allowed_origins: self.cors_allowed_origins.clone(),
            retry: RetryConfig {
                max_retries: self.retry_max_retries,
                initial_backoff_ms: self.retry_initial_backoff_ms,
                max_backoff_ms: self.retry_max_backoff_ms,
                backoff_multiplier: self.retry_backoff_multiplier,
                jitter_factor: self.retry_jitter_factor,
            },
            circuit_breaker: CircuitBreakerConfig {
                failure_threshold: self.cb_failure_threshold,
                success_threshold: self.cb_success_threshold,
                timeout_duration_secs: self.cb_timeout_duration_secs,
                window_duration_secs: self.cb_window_duration_secs,
            },
            disable_retries: self.disable_retries,
            disable_circuit_breaker: self.disable_circuit_breaker,
            kv_aware_session_affinity_ttl_secs: self.kv_aware_session_affinity_ttl_secs,
            kv_aware_completion_history: self.kv_aware_completion_history,
            session_affinity: session_affinity_mode(&self.session_affinity),
            session_affinity_ttl_secs: self.session_affinity_ttl_secs,
            prefill_session_affinity: self
                .prefill_session_affinity
                .as_deref()
                .map(session_affinity_mode),
            decode_session_affinity: self
                .decode_session_affinity
                .as_deref()
                .map(session_affinity_mode),
            prefill_session_affinity_ttl_secs: self.prefill_session_affinity_ttl_secs,
            decode_session_affinity_ttl_secs: self.decode_session_affinity_ttl_secs,
            prefix_preparation_timeout_ms: self.prefix_preparation_timeout_ms,
            health_check: HealthCheckConfig {
                failure_threshold: self.health_failure_threshold,
                success_threshold: self.health_success_threshold,
                timeout_secs: self.health_check_timeout_secs,
                check_interval_secs: self.health_check_interval_secs,
                endpoint: self.health_check_endpoint.clone(),
            },
            enable_igw: self.enable_igw,
            rate_limit_tokens_per_second: None,
            history_backend: match self.history_backend.as_str() {
                "none" => HistoryBackend::None,
                _ => HistoryBackend::Memory,
            },
            enable_profiling: self.profile,
            profile_timeout_secs: 10, // Default profiling timeout
            kv_connector: self.kv_connector,
            program_scheduling,
        })
    }

    /// Create ServerConfig from CLI args and RouterConfig
    fn to_server_config(&self, router_config: RouterConfig) -> ServerConfig {
        // Create service discovery config if enabled
        let service_discovery_config = if self.service_discovery {
            Some(ServiceDiscoveryConfig {
                enabled: true,
                selector: Self::parse_selector(&self.selector),
                check_interval: std::time::Duration::from_secs(60),
                port: self.service_discovery_port,
                namespace: self.service_discovery_namespace.clone(),
                // HTTP service discovery only supports the vLLM PD router.
                pd_mode: self.vllm_pd_disaggregation,
                prefill_selector: Self::parse_selector(&self.prefill_selector),
                decode_selector: Self::parse_selector(&self.decode_selector),
                bootstrap_port_annotation: "vllm.ai/bootstrap-port".to_string(),
            })
        } else {
            None
        };

        // Create Prometheus config
        let prometheus_config = Some(PrometheusConfig {
            port: self.prometheus_port,
            host: self.prometheus_host.clone(),
        });

        ServerConfig {
            host: self.host.clone(),
            port: self.port,
            router_config,
            max_payload_size: self.max_payload_size,
            wasm_middleware: self.wasm_middleware.clone(),
            wasm_middleware_sha256: self.wasm_middleware_sha256.clone(),
            wasm_middleware_routes: self.wasm_middleware_routes.clone(),
            log_dir: self.log_dir.clone(),
            log_level: Some(self.log_level.clone()),
            service_discovery_config,
            prometheus_config,
            request_timeout_secs: self.request_timeout_secs,
            pool_idle_timeout_secs: self.pool_idle_timeout_secs,
            listen_backlog: self.listen_backlog,
            request_id_headers: if self.request_id_headers.is_empty() {
                None
            } else {
                Some(self.request_id_headers.clone())
            },
            trace_config: if self.enable_trace {
                Some(TraceConfig {
                    otlp_traces_endpoint: self.otlp_traces_endpoint.clone(),
                    sampling_ratio: self.otel_sampling_ratio,
                    excluded_paths: if self.otel_excluded_paths.is_empty() {
                        TraceConfig::default_excluded_paths()
                    } else {
                        self.otel_excluded_paths.clone()
                    },
                })
            } else {
                None
            },
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(debug_assertions)]
    debug_pause::retain_symbols();
    dotenvy::dotenv().ok();
    println!("DEBUG: Main function started");

    // Parse prefill arguments manually before clap parsing
    println!("DEBUG: Parsing prefill arguments");
    let (prefill_urls, filtered_args) = split_prefill_args_from_others(std::env::args())?;
    println!("DEBUG: Prefill URLs parsed: {:?}", prefill_urls);
    // Parse CLI arguments with clap using filtered args
    println!("DEBUG: Parsing CLI arguments with clap");
    println!("DEBUG: Filtered args: {:?}", filtered_args);
    let cli_args = CliArgs::parse_from(filtered_args);
    println!("DEBUG: CLI args parsed successfully");
    println!(
        "DEBUG: vllm_pd_disaggregation: {}",
        cli_args.vllm_pd_disaggregation
    );

    // Print startup info
    println!("VLLM Router starting...");
    println!("Host: {}:{}", cli_args.host, cli_args.port);
    let mode_str = if cli_args.enable_igw {
        "IGW (Inference Gateway)".to_string()
    } else if matches!(cli_args.backend, Backend::Openai) {
        "OpenAI Backend".to_string()
    } else if cli_args.vllm_pd_disaggregation {
        "vLLM PD Disaggregated".to_string()
    } else {
        format!("Regular ({})", cli_args.backend)
    };
    println!("Mode: {}", mode_str);

    // Warn for runtimes that are parsed but not yet implemented
    match cli_args.backend {
        Backend::Trtllm | Backend::Anthropic => {
            println!(
                "WARNING: runtime '{}' not implemented yet; falling back to regular routing. \
Provide --worker-urls or PD flags as usual.",
                cli_args.backend
            );
        }
        Backend::Vllm | Backend::Openai => {}
    }

    if !cli_args.enable_igw {
        println!("Policy: {}", cli_args.policy);

        if cli_args.vllm_pd_disaggregation && !prefill_urls.is_empty() {
            println!("Prefill nodes: {:?}", prefill_urls);
            println!("Decode nodes: {:?}", cli_args.decode);
        }
    }

    // Convert to RouterConfig
    println!("DEBUG: Converting to RouterConfig");
    let router_config = cli_args.to_router_config(prefill_urls)?;
    println!("DEBUG: RouterConfig created successfully");

    // Validate configuration
    println!("DEBUG: Validating configuration");
    router_config.validate()?;
    println!("DEBUG: Configuration validated successfully");

    // Create ServerConfig
    println!("DEBUG: Creating ServerConfig");
    println!(
        "DEBUG: CLI host: {}, port: {}",
        cli_args.host, cli_args.port
    );
    let server_config = cli_args.to_server_config(router_config);
    let bypass = PdPrefillBypassConfig {
        max_tokens: cli_args.pd_bypass_d_max_tokens,
        max_ratio: cli_args.pd_bypass_d_max_ratio,
        policy: cli_args.pd_bypass_policy,
        p_busy_token_ratio: cli_args.pd_bypass_p_busy_ratio,
    };
    println!(
        "DEBUG: ServerConfig created successfully - host: {}, port: {}",
        server_config.host, server_config.port
    );

    // Create a new runtime for the server (like Python binding does)
    println!("DEBUG: Creating Tokio runtime");
    let runtime = tokio::runtime::Runtime::new()?;
    println!("DEBUG: Tokio runtime created successfully");

    // Block on the async startup function
    println!("DEBUG: Starting server startup function");
    runtime.block_on(async move {
        let interval = std::time::Duration::from_secs(cli_args.worker_canary_interval_secs);
        let result = server::startup_with_prefill_bypass(server_config, interval, bypass).await;
        // Shut down OTel while the Tokio runtime is still alive so the
        // BatchSpanProcessor can flush its final batch.
        if vllm_router_rs::otel_trace::is_otel_enabled() {
            vllm_router_rs::otel_trace::shutdown_otel();
        }
        result
    })?;

    Ok(())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn worker_canary_cli_defaults_off() {
        assert_eq!(
            CliArgs::parse_from(["vllm-router"]).worker_canary_interval_secs,
            0
        );
    }

    #[test]
    fn plaintext_grpc_worker_auth_requires_cli_opt_in() {
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "vllm-router",
                "--worker-urls",
                "grpc://worker:50051",
                "--api-key",
                "test-key",
            ];
            args.extend_from_slice(extra);
            CliArgs::try_parse_from(args)
                .unwrap()
                .to_router_config(vec![])
                .unwrap()
        };
        assert!(!parse(&[]).allow_plaintext_grpc_worker_auth);
        assert!(parse(&["--allow-plaintext-grpc-worker-auth"]).allow_plaintext_grpc_worker_auth);
    }

    #[test]
    fn cli_listen_backlog_default_and_range() {
        let parse = |extra: &[&str]| {
            let mut cli = vec!["vllm-router"];
            cli.extend_from_slice(extra);
            CliArgs::try_parse_from(cli)
        };
        assert_eq!(
            parse(&[]).unwrap().listen_backlog,
            vllm_router_rs::server::DEFAULT_LISTEN_BACKLOG
        );
        assert_eq!(
            parse(&["--listen-backlog", "4096"]).unwrap().listen_backlog,
            4096
        );
        // Same bounds as the Python launcher; the upper bound is i32::MAX because
        // tokio casts the backlog to i32 before calling listen(2).
        assert_eq!(
            parse(&["--listen-backlog", "2147483647"])
                .unwrap()
                .listen_backlog,
            2_147_483_647
        );
        assert!(parse(&["--listen-backlog", "0"]).is_err());
        assert!(parse(&["--listen-backlog", "2147483648"]).is_err());
    }

    #[test]
    fn cli_accepts_mooncake_v2() {
        let args =
            CliArgs::try_parse_from(["vllm-router", "--kv-connector", "mooncake-v2"]).unwrap();
        assert_eq!(args.kv_connector, KvConnector::MooncakeV2);
    }

    #[test]
    fn completion_history_is_opt_in() {
        for enabled in [false, true] {
            let mut argv = vec![
                "vllm-router",
                "--policy",
                "kv_aware",
                "--worker-urls",
                "http://127.0.0.1:8000",
            ];
            if enabled {
                argv.push("--kv-aware-completion-history");
            }
            let config = CliArgs::try_parse_from(argv)
                .unwrap()
                .to_router_config(vec![])
                .unwrap();
            assert_eq!(config.kv_aware_completion_history, enabled);
        }
    }

    #[test]
    fn documented_kv_layout_examples_pass_cli_validation() {
        let guide = include_str!("../docs/load_balancing/kv_aware.md").replace("\r\n", "\n");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("layout.json");
        let worker = "http://127.0.0.1:8000";
        let example = guide
            .split("\n```json\n")
            .skip(1)
            .map(|block| block.split_once("\n```").expect("unclosed JSON example").0)
            .find(|example| {
                serde_json::from_str::<serde_json::Value>(example)
                    .expect("invalid JSON example")
                    .get(worker)
                    .is_some_and(|layout| layout.get("ranks").is_some())
            })
            .expect("missing worker layout example");
        std::fs::write(&path, example).unwrap();
        for pd in [false, true] {
            let mut cli = vec![
                "vllm-router",
                "--policy",
                "kv_aware",
                "--kv-hybrid-layout",
                path.to_str().unwrap(),
            ];
            let prefill = if pd {
                cli.extend([
                    "--vllm-pd-disaggregation",
                    "--decode",
                    "http://127.0.0.1:8001",
                ]);
                vec![(worker.to_owned(), None)]
            } else {
                cli.extend(["--worker-urls", worker]);
                Vec::new()
            };
            let config = CliArgs::try_parse_from(cli)
                .unwrap()
                .to_router_config(prefill)
                .unwrap();
            config.validate().unwrap_or_else(|error| {
                panic!("invalid worker layout example: {error}\n{example}")
            });
            assert!(config.pd_worker_pairs.is_empty());
        }
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--vllm-pd-disaggregation",
            "--prefill-policy",
            "kv_aware",
            "--decode",
            "http://127.0.0.1:8001",
            "--pd-pair",
            "http://127.0.0.1:8000=http://127.0.0.1:8001",
        ])
        .unwrap();
        let config = args
            .to_router_config(vec![(worker.to_owned(), None)])
            .unwrap();
        config.validate().unwrap();
        assert_eq!(config.pd_worker_pairs[worker], ["http://127.0.0.1:8001"]);
        assert!(config.pd_kv_event_sources.is_empty());
    }

    #[test]
    fn static_event_options_admit_plain_attention_without_layout() {
        let worker = "http://127.0.0.1:8000";
        let store_endpoint = "tcp://127.0.0.1:5556";
        for pd in [false, true] {
            let mut cli = vec![
                "vllm-router",
                "--policy",
                "kv_aware",
                "--kv-event-topic",
                "http://127.0.0.1:8000=boot-1",
                "--kv-event-replay-source",
                "http://127.0.0.1:8000=tcp://127.0.0.1:5558",
                "--kv-event-model",
                "qwen3",
                "--mooncake-store-events",
                store_endpoint,
            ];
            let prefill = if pd {
                cli.extend([
                    "--vllm-pd-disaggregation",
                    "--decode",
                    "http://127.0.0.1:8001",
                    "--pd-kv-events",
                ]);
                vec![(worker.to_owned(), None)]
            } else {
                cli.extend(["--worker-urls", worker, "--kv-event-source"]);
                Vec::new()
            };
            cli.push("http://127.0.0.1:8000=tcp://127.0.0.1:5557");
            let config = CliArgs::try_parse_from(cli)
                .unwrap()
                .to_router_config(prefill)
                .unwrap();
            config.validate().unwrap();
            assert_eq!(
                config.mooncake_store_events.as_deref(),
                Some(store_endpoint)
            );
            let layout = if pd {
                config.pd_kv_event_sources[worker].hybrid.as_ref().unwrap()
            } else {
                let PolicyConfig::KvAware {
                    static_kv_event_sources,
                    ..
                } = &config.policy
                else {
                    unreachable!()
                };
                static_kv_event_sources[worker].hybrid.as_ref().unwrap()
            };
            assert_eq!(layout.ranks[0].publisher_topic.as_deref(), Some("boot-1"));
            assert_eq!(layout.ranks[0].groups[0].block_size, 16);
        }
    }

    #[test]
    fn sse_stall_timeout_can_be_tuned_independently() {
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--worker-urls",
            "http://127.0.0.1:8000",
            "--request-timeout-secs",
            "900",
            "--sse-forward-stall-timeout-secs",
            "75",
        ])
        .unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        assert_eq!(config.request_timeout_secs, 900);
        assert_eq!(config.sse_forward_stall_timeout_secs, 75);
        assert!(config.validate().is_ok());
        let zero_budget = RouterConfig {
            sse_forward_stall_timeout_secs: 0,
            ..config
        };
        assert!(matches!(
            zero_budget.validate(),
            Err(ConfigError::InvalidValue { field, .. })
                if field == "sse_forward_stall_timeout_secs"
        ));
    }

    #[test]
    fn parses_pd_kv_aware_with_affinity_ttl() {
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--prefill-policy",
            "kv_aware",
            "--decode-policy",
            "kv_aware",
            "--kv-aware-session-affinity-ttl-secs",
            "1800",
        ])
        .unwrap();
        assert_eq!(args.prefill_policy.as_deref(), Some("kv_aware"));
        assert_eq!(args.decode_policy.as_deref(), Some("kv_aware"));
        assert_eq!(args.kv_aware_session_affinity_ttl_secs, Some(1800));
    }

    #[test]
    fn session_affinity_ttl_is_bounded_only_when_the_pin_is_on() {
        let config = |mode: &str, ttl: &str| {
            CliArgs::try_parse_from([
                "vllm-router",
                "--worker-urls",
                "http://127.0.0.1:8000",
                "--session-affinity",
                mode,
                "--session-affinity-ttl-secs",
                ttl,
            ])
            .unwrap()
            .to_router_config(vec![])
            .unwrap()
        };
        config("off", "0").validate().unwrap();
        config("off", "31536001").validate().unwrap();
        config("hard", "31536000").validate().unwrap();
        config("soft", "31536000").validate().unwrap();
        assert!(config("hard", "0").validate().is_err());
        assert!(config("hard", "31536001").validate().is_err());
        assert!(config("soft", "0").validate().is_err());
        assert!(config("soft", "31536001").validate().is_err());
    }

    #[test]
    fn parses_stage_session_affinity_flags() {
        use vllm_router_rs::config::SessionAffinityMode::{Off, Soft};
        let config = |extra: &[&str]| {
            let args = ["vllm-router", "--worker-urls", "http://127.0.0.1:8000"];
            CliArgs::try_parse_from(args.iter().chain(extra))
                .unwrap()
                .to_router_config(vec![])
                .unwrap()
        };
        let unset = config(&[]);
        assert_eq!(unset.prefill_session_affinity, None);
        assert_eq!(unset.decode_session_affinity, None);
        assert_eq!(unset.prefill_session_affinity_ttl_secs, None);
        assert_eq!(unset.decode_session_affinity_ttl_secs, None);

        let set = config(&[
            "--prefill-session-affinity",
            "off",
            "--decode-session-affinity",
            "soft",
            "--prefill-session-affinity-ttl-secs",
            "60",
            "--decode-session-affinity-ttl-secs",
            "90",
        ]);
        assert_eq!(set.prefill_session_affinity, Some(Off));
        assert_eq!(set.decode_session_affinity, Some(Soft));
        assert_eq!(set.prefill_session_affinity_ttl_secs, Some(60));
        assert_eq!(set.decode_session_affinity_ttl_secs, Some(90));
    }

    #[test]
    fn parses_prefix_preparation_timeout() {
        let args = CliArgs::try_parse_from(["vllm-router"]).unwrap();
        assert_eq!(args.prefix_preparation_timeout_ms, 1000);
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--worker-urls",
            "http://worker:8000",
            "--prefix-preparation-timeout-ms",
            "2500",
        ])
        .unwrap();
        let config = args.to_router_config(vec![]).unwrap();
        assert_eq!(config.prefix_preparation_timeout_ms, 2500);
        for value in ["0", "60001"] {
            assert!(CliArgs::try_parse_from([
                "vllm-router",
                "--prefix-preparation-timeout-ms",
                value
            ])
            .is_err());
        }
    }

    #[test]
    fn parses_wasm_middleware_options() {
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--wasm-middleware",
            "/tmp/example.component.wasm",
            "--wasm-middleware-sha256",
            "0000000000000000000000000000000000000000000000000000000000000000",
            "--wasm-middleware-route",
            "/v1/chat/completions",
            "--wasm-middleware-route",
            "/v1/completions",
        ])
        .unwrap();
        assert_eq!(
            args.wasm_middleware.as_deref(),
            Some("/tmp/example.component.wasm")
        );
        assert_eq!(
            args.wasm_middleware_routes,
            vec!["/v1/chat/completions", "/v1/completions"]
        );
    }

    #[test]
    fn splits_prefill_args_and_preserves_other_args() {
        let args = [
            "vllm-router",
            "--port",
            "3000",
            "--prefill",
            "http://prefill-0:8000",
            "9000",
            "--policy",
            "random",
            "--prefill",
            "http://prefill-1:8000",
            "none",
            "--prefill",
            "http://prefill-2:8000",
            "-h",
        ]
        .map(String::from);

        let (prefill, other) = split_prefill_args_from_others(args).unwrap();

        assert_eq!(
            prefill,
            vec![
                ("http://prefill-0:8000".to_string(), Some(9000)),
                ("http://prefill-1:8000".to_string(), None),
                ("http://prefill-2:8000".to_string(), None),
            ]
        );
        assert_eq!(
            other,
            ["vllm-router", "--port", "3000", "--policy", "random", "-h"]
        );
    }

    #[test]
    fn rejects_missing_or_flag_prefill_urls() {
        let missing_url = ["vllm-router", "--prefill"].map(String::from);
        assert_eq!(
            split_prefill_args_from_others(missing_url).unwrap_err(),
            "--prefill requires a URL immediately after"
        );

        let flag_as_url = ["vllm-router", "--prefill", "--help"].map(String::from);
        assert_eq!(
            split_prefill_args_from_others(flag_as_url).unwrap_err(),
            "Invalid url --help"
        );
    }

    #[test]
    fn preserves_out_of_range_prefill_port_for_clap() {
        let args = ["vllm-router", "--prefill", "http://prefill:8000", "65536"].map(String::from);

        let (prefill, other) = split_prefill_args_from_others(args).unwrap();

        assert_eq!(prefill, vec![("http://prefill:8000".to_string(), None)]);
        assert_eq!(other, ["vllm-router", "65536"]);
    }

    #[test]
    fn parses_pd_kv_events_specs() {
        let specs = [
            "http://prefill:8000=tcp://prefill:5557".to_string(),
            "http://prefill2:8000=tcp://prefill2:5557, tcp://prefill2:5559".to_string(),
        ]
        .to_vec();
        let sources = CliArgs::parse_pd_kv_events(&specs).unwrap();
        assert_eq!(sources.len(), 2);
        assert_eq!(
            sources["http://prefill:8000"].endpoints,
            vec!["tcp://prefill:5557".to_string()]
        );
        assert_eq!(sources["http://prefill:8000"].block_size, 16);
        // The space after ',' is intentional: exercises endpoint trimming.
        assert_eq!(
            sources["http://prefill2:8000"].endpoints,
            vec![
                "tcp://prefill2:5557".to_string(),
                "tcp://prefill2:5559".to_string()
            ]
        );

        for bad in ["no-endpoint", "http://p:8000=", "=tcp://p:5557"] {
            assert!(
                CliArgs::parse_pd_kv_events(&[bad.to_string()]).is_err(),
                "should reject '{bad}'"
            );
        }
    }

    #[test]
    fn peer_fetch_flags_map_into_the_kv_aware_config() {
        let peer_fetch = |extra: &[&str]| {
            let mut argv = vec!["vllm-router", "--policy", "kv_aware"];
            argv.extend_from_slice(extra);
            let args = CliArgs::try_parse_from(argv).unwrap();
            match args.parse_policy("kv_aware") {
                PolicyConfig::KvAware { peer_fetch, .. } => peer_fetch,
                other => panic!("unexpected policy {other:?}"),
            }
        };
        assert!(peer_fetch(&[]).is_none());
        assert!(peer_fetch(&["--peer-fetch-mode", "off"]).is_none());

        let block = peer_fetch(&["--peer-fetch-mode", "shadow"]).unwrap();
        assert_eq!(
            *block,
            PeerFetchConfig {
                mode: PeerFetchMode::Shadow,
                ..Default::default()
            }
        );

        let block = peer_fetch(&[
            "--peer-fetch-mode",
            "shadow",
            "--peer-fetch-min-prefix-blocks",
            "8",
            "--peer-fetch-source-load-threshold",
            "3",
            "--peer-fetch-margin",
            "0.5",
            "--peer-fetch-prefill-us-per-token",
            "40",
            "--peer-fetch-fixed-ms",
            "2.5",
            "--peer-fetch-us-per-token",
            "7",
            "--peer-fetch-ignore-capability",
            "--peer-fetch-max-inflight-per-source",
            "2",
        ])
        .unwrap();
        assert_eq!(
            *block,
            PeerFetchConfig {
                mode: PeerFetchMode::Shadow,
                min_prefix_blocks: 8,
                source_load_threshold: 3,
                margin: 0.5,
                prefill_us_per_token: 40.0,
                transfer_fixed_ms: 2.5,
                transfer_us_per_token: 7.0,
                ignore_capability: true,
                max_inflight_per_source: 2,
                capabilities: HashMap::new(),
            }
        );

        // Active is parsed; validation checks the rest of the block.
        assert_eq!(
            peer_fetch(&["--peer-fetch-mode", "active"]).unwrap().mode,
            PeerFetchMode::Active
        );
        assert!(CliArgs::try_parse_from(["vllm-router", "--peer-fetch-mode", "loud"]).is_err());
    }

    #[test]
    fn peer_fetch_capability_flag_fills_the_capability_table() {
        let capability = r#"http://a:8000={"connector":"nixl","connector_version":"1","layout_fingerprint":"fp"}"#;
        let config = |extra: &[&str]| {
            let mut argv = vec!["vllm-router", "--worker-urls", "http://a:8000"];
            argv.extend_from_slice(extra);
            CliArgs::try_parse_from(argv)
                .unwrap()
                .to_router_config(vec![])
        };

        let router = config(&[
            "--policy",
            "kv_aware",
            "--peer-fetch-mode",
            "shadow",
            "--peer-fetch-capability",
            capability,
        ])
        .unwrap();
        match router.policy {
            PolicyConfig::KvAware {
                peer_fetch: Some(block),
                ..
            } => assert_eq!(block.capabilities["http://a:8000"].layout_fingerprint, "fp"),
            other => panic!("unexpected policy {other:?}"),
        }

        // Without a planner the table would be dropped silently, so refuse it.
        for extra in [
            &[
                "--policy",
                "kv_aware",
                "--peer-fetch-capability",
                capability,
            ][..],
            &[
                "--policy",
                "round_robin",
                "--peer-fetch-capability",
                capability,
            ][..],
        ] {
            let error = config(extra).unwrap_err().to_string();
            assert!(
                error.contains("--peer-fetch-capability requires"),
                "{error}"
            );
        }
        assert!(config(&[
            "--policy",
            "kv_aware",
            "--peer-fetch-mode",
            "shadow",
            "--peer-fetch-capability",
            "http://a:8000={}",
        ])
        .is_err());
    }

    #[test]
    fn igw_stage_policies_survive_config_conversion() {
        let args = CliArgs::try_parse_from([
            "vllm-router",
            "--enable-igw",
            "--prefill-policy",
            "cache_aware",
            "--decode-policy",
            "consistent_hash",
        ])
        .unwrap();
        let config = args.to_router_config(vec![]).unwrap();
        assert!(
            matches!(config.prefill_policy, Some(PolicyConfig::CacheAware { .. })),
            "prefill_policy must survive IGW config conversion"
        );
        assert!(
            matches!(
                config.decode_policy,
                Some(PolicyConfig::ConsistentHash { .. })
            ),
            "decode_policy must survive IGW config conversion"
        );
    }
}
