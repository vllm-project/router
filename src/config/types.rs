use super::ConfigResult;
use crate::config::validation::ConfigValidator;
pub use crate::kv_index::config::{PdKvEventSources, StaticKvEventSources};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap};

use crate::program_core::{
    CapacityRepairPolicy, DecodeThroughputModel, PrefillCostModel, ProgramBindingStrategy,
    ProgramResumeOrder, ProgramSchedulingEnableKey, TokenCountMode,
};

/// Session pin in front of `--policy`. `off` is the current behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SessionAffinityMode {
    #[default]
    Off,
    Hard,
    Soft,
}

fn default_session_affinity_ttl_secs() -> u64 {
    7200
}

/// Default maximum wait for downstream SSE queue capacity.
pub const DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS: u64 = 120;

fn default_sse_forward_stall_timeout_secs() -> u64 {
    DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS
}

/// Main router configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterConfig {
    /// Optional encoder orchestration for E+PD or E/P/D routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epd: Option<EpdConfig>,
    /// Routing mode configuration
    pub mode: RoutingMode,
    /// Statically configured KV event sources, keyed by prefill base URL.
    /// Workers listed here skip HTTP control-plane discovery and probing.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub pd_kv_event_sources: HashMap<String, PdKvEventSources>,
    /// Explicit routing pairs by Prefill base URL for a heterogeneous P/D pool.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub pd_worker_pairs: HashMap<String, Vec<String>>,
    /// Opt in to hiding KV placement until a complete authoritative recovery.
    #[serde(default)]
    pub kv_event_strict_recovery: bool,
    /// Operator-selected publisher for Mooncake Store residency events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mooncake_store_events: Option<String>,
    /// Worker connection mode
    #[serde(default)]
    pub connection_mode: ConnectionMode,
    /// Policy configuration
    pub policy: PolicyConfig,
    /// Optional separate policy for prefill workers (PD mode or IGW).
    /// Stored independently of `RoutingMode` so IGW mode can use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_policy: Option<PolicyConfig>,
    /// Optional separate policy for decode workers (PD mode or IGW).
    /// Stored independently of `RoutingMode` so IGW mode can use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_policy: Option<PolicyConfig>,
    /// Server host address
    pub host: String,
    /// Server port
    pub port: u16,
    /// Maximum payload size in bytes
    pub max_payload_size: usize,
    /// Request timeout in seconds
    pub request_timeout_secs: u64,
    /// Maximum time a single HTTP SSE frame may wait for downstream queue capacity.
    #[serde(default = "default_sse_forward_stall_timeout_secs")]
    pub sse_forward_stall_timeout_secs: u64,
    /// Worker startup timeout in seconds
    pub worker_startup_timeout_secs: u64,
    /// Worker health check interval in seconds
    pub worker_startup_check_interval_secs: u64,
    /// Intra-node data parallel size (number of DP replicas per worker URL). When > 1, the router will create multiple worker instances per URL, one for each DP rank.
    #[serde(default = "default_intra_node_data_parallel_size")]
    pub intra_node_data_parallel_size: usize,
    /// The api key used for the authorization with the worker
    pub api_key: Option<String>,
    /// Allow the configured worker key to be sent over plaintext gRPC.
    #[serde(default)]
    pub allow_plaintext_grpc_worker_auth: bool,
    /// API key validation URLs (if set, incoming requests must validate against them)
    #[serde(default)]
    pub api_key_validation_urls: Vec<String>,
    /// Service discovery configuration (optional)
    pub discovery: Option<DiscoveryConfig>,
    /// Metrics configuration (optional)
    pub metrics: Option<MetricsConfig>,
    /// Log directory (None = stdout only)
    pub log_dir: Option<String>,
    /// Log level (None = info)
    pub log_level: Option<String>,
    /// Custom request ID headers to check (defaults to common headers)
    pub request_id_headers: Option<Vec<String>>,
    /// Maximum concurrent requests allowed (for rate limiting)
    pub max_concurrent_requests: usize,
    /// Queue size for pending requests when max concurrent limit reached (0 = no queue, return 429 immediately)
    pub queue_size: usize,
    /// Maximum time (in seconds) a request can wait in queue before timing out
    pub queue_timeout_secs: u64,
    /// Token bucket refill rate (tokens per second). If not set, defaults to max_concurrent_requests
    pub rate_limit_tokens_per_second: Option<usize>,
    /// CORS allowed origins
    pub cors_allowed_origins: Vec<String>,
    /// Retry configuration
    pub retry: RetryConfig,
    /// Circuit breaker configuration
    pub circuit_breaker: CircuitBreakerConfig,
    /// Disable retries (overrides retry.max_retries to 1 when true)
    #[serde(default)]
    pub disable_retries: bool,
    /// Disable circuit breaker (overrides circuit_breaker.failure_threshold to u32::MAX when true)
    #[serde(default)]
    pub disable_circuit_breaker: bool,
    /// Enable stable-identity affinity in `kv_aware` and expire idle bindings after this TTL.
    /// P/D binds decode only, yielding above the decode pool's rounded-up request mean.
    /// `None` disables affinity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_aware_session_affinity_ttl_secs: Option<u64>,
    /// Use bounded prefix history to break eligible Regular kv_aware ties.
    /// This heuristic is separate from worker-reported KV events and session affinity.
    #[serde(default)]
    pub kv_aware_completion_history: bool,
    /// Pin in front of a stateless `--policy`. Off leaves current launch lines unchanged.
    /// In P/D it is the default for both stage pins.
    #[serde(default)]
    pub session_affinity: SessionAffinityMode,
    /// Idle seconds for a hard or soft pin. Ignored while the mode is off.
    #[serde(default = "default_session_affinity_ttl_secs")]
    pub session_affinity_ttl_secs: u64,
    /// P/D prefill session pin. Unset inherits [`Self::session_affinity`].
    /// Ignored with a warning without P/D or IGW.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_session_affinity: Option<SessionAffinityMode>,
    /// P/D decode session pin. Unset inherits [`Self::session_affinity`].
    /// Ignored with a warning without P/D or IGW.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_session_affinity: Option<SessionAffinityMode>,
    /// Idle seconds for the P/D prefill pin. Unset inherits
    /// [`Self::session_affinity_ttl_secs`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_session_affinity_ttl_secs: Option<u64>,
    /// Idle seconds for the P/D decode pin. Unset inherits
    /// [`Self::session_affinity_ttl_secs`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_session_affinity_ttl_secs: Option<u64>,
    /// Deadline, in milliseconds (1-60000), shared by one request's candidate
    /// HTTP workers to prepare token IDs (`/render` or `/tokenize`) for
    /// cache-aware and KV-aware selection. A worker that has not answered by
    /// then has no prepared tokens for that request.
    #[serde(default = "default_prefix_preparation_timeout_ms")]
    pub prefix_preparation_timeout_ms: u64,
    /// Health check configuration
    pub health_check: HealthCheckConfig,
    /// Enable Inference Gateway mode (false = proxy mode, true = IGW mode)
    #[serde(default)]
    pub enable_igw: bool,
    /// History backend configuration (memory or none, default: memory)
    #[serde(default = "default_history_backend")]
    pub history_backend: HistoryBackend,
    /// Enable profiling calls to vLLM workers
    #[serde(default)]
    pub enable_profiling: bool,
    /// Profiling timeout in seconds (for vLLM profiling endpoints)
    #[serde(default = "default_profile_timeout_secs")]
    pub profile_timeout_secs: u64,
    /// KV connector type for PD disaggregation
    #[serde(default)]
    pub kv_connector: KvConnector,
    /// Optional Program-level admission and continuity scheduling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_scheduling: Option<ProgramSchedulingConfig>,
}

fn default_profile_timeout_secs() -> u64 {
    10
}

pub const DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS: u64 = 1000;

fn default_prefix_preparation_timeout_ms() -> u64 {
    DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpdConfig {
    pub encoder_urls: Vec<String>,
    /// Mooncake consumer control addresses, keyed by the P or combined PD HTTP URL
    /// with an `@rank` suffix for DP replicas.
    /// Omit for pull-based NIXL or the shared-file example connector.
    #[serde(default)]
    pub consumer_zmq_addrs: HashMap<String, String>,
}

fn default_history_backend() -> HistoryBackend {
    HistoryBackend::Memory
}

fn default_intra_node_data_parallel_size() -> usize {
    1
}

/// Router-level Program scheduling configuration.
///
/// This is intentionally separate from request-level `PolicyConfig`. The
/// binding policy is evaluated once for a new Program generation; admission
/// and resume remain ProgramScheduler decisions.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PredictionMode {
    /// Disable workflow-profile prediction and online collection.
    Off,
    /// Collect and evaluate predictions without changing scheduling decisions.
    #[default]
    Shadow,
    /// Use mature return-time predictions for regular-HTTP acting TTL decisions.
    ///
    /// Output-length prediction remains observational in this mode.
    Active,
}

impl PredictionMode {
    /// Only Active predictions may alter acting TTLs, and only outside PD mode.
    pub(crate) fn applies_acting_ttl(self, pd_mode: bool) -> bool {
        self == Self::Active && !pd_mode
    }
}

/// Shared configuration for workflow-profile predictors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PredictionProfileConfig {
    #[serde(default)]
    pub mode: PredictionMode,
    /// Optional versioned offline seed consumed at Router startup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_path: Option<String>,
    /// Optional path used for periodic online-overlay snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_path: Option<String>,
    #[serde(default = "default_prediction_snapshot_interval_seconds")]
    pub snapshot_interval_seconds: f64,
    #[serde(default = "default_prediction_prior_weight")]
    pub prior_weight: f64,
    #[serde(default = "default_prediction_max_keys")]
    pub max_keys: usize,
    #[serde(default = "default_return_time_bucket_bounds_seconds")]
    pub return_time_bucket_bounds_seconds: Vec<f64>,
    #[serde(default = "default_return_time_min_support")]
    pub return_time_min_support: usize,
    #[serde(default = "default_return_time_horizon_seconds")]
    pub return_time_horizon_seconds: f64,
    #[serde(default = "default_prediction_step_bucket_size")]
    pub step_bucket_size: u64,
    #[serde(default = "default_output_length_bucket_bounds_tokens")]
    pub output_length_bucket_bounds_tokens: Vec<usize>,
    #[serde(default = "default_output_length_quantile")]
    pub output_length_quantile: f64,
    #[serde(default = "default_output_length_min_support")]
    pub output_length_min_support: usize,
    #[serde(default = "default_output_length_tail_samples")]
    pub output_length_tail_samples: usize,
    #[serde(default = "default_prediction_stability_window_size")]
    pub stability_window_size: usize,
    #[serde(default = "default_prediction_stability_tolerance")]
    pub stability_tolerance: f64,
}

impl Default for PredictionProfileConfig {
    fn default() -> Self {
        Self {
            mode: PredictionMode::Shadow,
            profile_path: None,
            snapshot_path: None,
            snapshot_interval_seconds: default_prediction_snapshot_interval_seconds(),
            prior_weight: default_prediction_prior_weight(),
            max_keys: default_prediction_max_keys(),
            return_time_bucket_bounds_seconds: default_return_time_bucket_bounds_seconds(),
            return_time_min_support: default_return_time_min_support(),
            return_time_horizon_seconds: default_return_time_horizon_seconds(),
            step_bucket_size: default_prediction_step_bucket_size(),
            output_length_bucket_bounds_tokens: default_output_length_bucket_bounds_tokens(),
            output_length_quantile: default_output_length_quantile(),
            output_length_min_support: default_output_length_min_support(),
            output_length_tail_samples: default_output_length_tail_samples(),
            stability_window_size: default_prediction_stability_window_size(),
            stability_tolerance: default_prediction_stability_tolerance(),
        }
    }
}

/// First rollout of RFC-PD-PROGRAM-SCHEDULING: one-way remote execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PdProgramSchedulingConfig {
    /// Event residency is advisory and never authorizes a warm transfer.
    pub kv_events: bool,
    pub kv_hash_mode: String,
    pub max_prefill_requests_per_target: usize,
    /// Maximum concurrently dispatched turns per bound Decode rank. Zero disables the gate.
    pub max_decode_requests_per_target: usize,
    /// Cost ordering with age-based FIFO protection. Zero selects FIFO.
    pub decode_priority_max_wait_seconds: u32,
    pub decode_priority_chunk_tokens: u32,
    /// Apply the configured prefill bypass policy to static gRPC Program turns
    /// when the Decode worker advertises the local-prefill guard.
    pub guarded_local_prefill: bool,
    /// Include queued work only when ranking Prefill for a Program.
    pub reserve_prefill_work: bool,
    /// Ranking multiplier only. The ledger always charges actual token estimates.
    pub prefill_recompute_weight: u32,
    /// Enable a bounded, explicit Acting TTL.
    pub explicit_ttl: bool,
    /// Continue to fit the existing Acting TTL for cold P/D turns.
    pub progress_ttl: bool,
    /// Treat native D occupancy and Program reservations as overlapping
    /// observations of the same KV instead of adding them. Enabled by default
    /// so a Program's KV is not charged twice.
    pub exclusive_capacity_accounting: bool,
    /// P KV-cache usage watermark at or above which the Program-count cap
    /// tightens back to the configured P prefill permit count. This keeps the
    /// exclusive accounting from over-admitting into a pressured P cache.
    /// Zero disables the guard.
    pub prefill_kv_high_watermark: f64,
    /// P KV-cache sampling window in seconds for the guard above.
    pub prefill_kv_window_seconds: f64,

    // Warm remote KV reuse (PD disaggregation): a Program turn may read the
    // source KV that its previous turn left on the same decode engine instead
    // of recomputing it on P.
    /// Engine feedback protocol spoken by the warm-read path.
    pub protocol_revision: String,
    /// Route a returning turn through the warm remote read when a verified
    /// candidate exists.
    pub warm_remote: bool,
    /// Keep the decode engine local when the source already holds the prefix.
    pub local_append: bool,
    /// Only report warm when P KV usage is at least this value (0 = always).
    pub warm_min_p_kv_usage: f64,
    /// Only report warm when P running requests are at most this value.
    pub warm_max_p_running: usize,
    /// Total prompt-prefix tokens retained across all candidates.
    pub max_candidate_tokens: usize,
    /// Candidate-count bound.
    pub max_candidates: usize,
    /// Router-side capability identity cache. 0 disables it; a restart at the
    /// same URL is otherwise re-probed within this window.
    pub capability_cache_seconds: f64,
    /// Largest verified prefix that may be published or pulled.
    pub max_prefix_tokens: usize,
    /// Bound on the `kv_transfer_params` metadata inspected per message.
    pub max_metadata_bytes: usize,
    /// Bound on a buffered non-streaming response body (text, token IDs,
    /// logprobs). Forwarded bodies are otherwise unbounded; this only limits
    /// what the Router must hold to inspect a completed response.
    pub max_response_bytes: usize,
    /// Safety margin before the source lease expires.
    pub lease_margin_seconds: f64,
    /// Local decode requests per target.
    pub max_local_requests_per_target: usize,
    /// Local decode miss budget per request.
    pub local_execution_budget_tokens: usize,

    // Automatic Acting TTL for the retained seat across tool gaps.
    /// Enable the automatic Acting TTL.
    pub automatic_ttl: bool,
    /// Fit the automatic TTL from online rank statistics when no versioned
    /// calibration table is supplied. Never exceeds the verified source lease.
    pub ttl_online: bool,
    /// Wait-cost weight in the TTL solver.
    pub ttl_gamma: f64,
    /// Interval samples required before the solver may return a positive TTL.
    pub ttl_min_samples: usize,
    /// Minimum utility for a positive TTL.
    pub ttl_min_gain_seconds: f64,
    /// Use measured residency probability in TTL keep/drop.
    pub feedback: bool,
    /// Offline-calibrated PD cost table (optional).
    pub calibration: Option<crate::program_core::pd_cost::PdCalibration>,
}

impl Default for PdProgramSchedulingConfig {
    fn default() -> Self {
        Self {
            kv_events: false,
            kv_hash_mode: "sha256".to_string(),
            max_prefill_requests_per_target: 1,
            max_decode_requests_per_target: 0,
            decode_priority_max_wait_seconds: 0,
            decode_priority_chunk_tokens: 0,
            guarded_local_prefill: false,
            reserve_prefill_work: false,
            prefill_recompute_weight: 1,
            explicit_ttl: false,
            progress_ttl: false,
            exclusive_capacity_accounting: true,
            prefill_kv_high_watermark: 0.85,
            prefill_kv_window_seconds: 10.0,
            protocol_revision: "vllm-0.28.0-pd-feedback-v1".into(),
            warm_remote: false,
            local_append: false,
            warm_min_p_kv_usage: 0.0,
            warm_max_p_running: usize::MAX,
            max_candidate_tokens: 2_097_152,
            max_candidates: 4096,
            capability_cache_seconds: 15.0,
            max_prefix_tokens: 32768,
            max_metadata_bytes: 262144,
            max_response_bytes: 8_388_608,
            lease_margin_seconds: 1.0,
            max_local_requests_per_target: 1,
            local_execution_budget_tokens: 512,
            automatic_ttl: false,
            ttl_online: false,
            ttl_gamma: 1.0,
            ttl_min_samples: 16,
            ttl_min_gain_seconds: 0.001,
            feedback: false,
            calibration: None,
        }
    }
}

impl PdProgramSchedulingConfig {
    /// True when a warm-read or automatic-TTL *master* switch is on.
    ///
    /// `feedback` and `ttl_online` are sub-knobs: on their own they must not
    /// enable the warm-remote executor, because it changes how every token-id
    /// Program completion is dispatched while the sub-knob itself has no effect.
    pub fn warm_remote_enabled(&self) -> bool {
        self.warm_remote || self.local_append || self.automatic_ttl
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.decode_priority_max_wait_seconds > 0 && self.max_decode_requests_per_target == 0 {
            return Err(
                "pd.decode_priority_max_wait_seconds requires max_decode_requests_per_target"
                    .into(),
            );
        }
        if self.decode_priority_chunk_tokens > 0 && self.decode_priority_max_wait_seconds == 0 {
            return Err(
                "pd.decode_priority_chunk_tokens requires decode_priority_max_wait_seconds".into(),
            );
        }

        if self.protocol_revision != "vllm-0.28.0-pd-feedback-v1"
            || !(1..=65536).contains(&self.max_candidates)
            || !(1..=1048576).contains(&self.max_prefix_tokens)
            || !(1024..=1048576).contains(&self.max_metadata_bytes)
            || self.max_response_bytes < self.max_metadata_bytes
            || self.max_response_bytes > 268_435_456
            || !(1..=128).contains(&self.max_local_requests_per_target)
            || self.local_execution_budget_tokens == 0
            || !(2..=10000).contains(&self.ttl_min_samples)
            || self.max_candidate_tokens < self.max_prefix_tokens
            || self.max_candidate_tokens > 67_108_864
            || !self.capability_cache_seconds.is_finite()
            || !(0.0..=600.0).contains(&self.capability_cache_seconds)
            || !self.warm_min_p_kv_usage.is_finite()
            || !(0.0..=1.0).contains(&self.warm_min_p_kv_usage)
        {
            return Err("Invalid bounded PD warm-remote configuration or unknown protocol".into());
        }
        if !self.lease_margin_seconds.is_finite()
            || self.lease_margin_seconds < 0.0
            || self.lease_margin_seconds > 86400.0
            || !self.ttl_gamma.is_finite()
            || self.ttl_gamma <= 0.0
            || !self.ttl_min_gain_seconds.is_finite()
            || self.ttl_min_gain_seconds < 0.0
        {
            return Err("PD warm-remote TTL/lease parameters must be finite".into());
        }
        if self.local_append && self.calibration.is_none() {
            return Err("LocalAppend requires a versioned PD calibration".into());
        }
        if self.automatic_ttl && self.calibration.is_none() && !self.ttl_online {
            return Err("automatic TTL requires a versioned PD calibration or ttl_online".into());
        }
        if let Some(c) = &self.calibration {
            c.validate()?;
        }
        if (self.feedback || self.ttl_online)
            && !(self.automatic_ttl || self.warm_remote || self.local_append)
        {
            return Err(
                "feedback/ttl_online are sub-knobs and require warm_remote, local_append or automatic_ttl"
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProgramSchedulingConfig {
    #[serde(default)]
    pub pd: PdProgramSchedulingConfig,
    /// Metadata source that opts an individual request into Program scheduling.
    #[serde(
        default,
        rename = "program_scheduling_enable_key",
        alias = "enable_key"
    )]
    pub enable_key: ProgramSchedulingEnableKey,
    #[serde(default)]
    pub binding_only: bool,
    /// Defer new home bindings until a target passes the full admission gate.
    pub capacity_first_binding: bool,
    #[serde(default)]
    pub global_queue: bool,
    #[serde(default)]
    pub resume_order: ProgramResumeOrder,
    #[serde(default = "default_program_cross_rank_headroom_ratio")]
    pub cross_rank_headroom_ratio: f64,
    #[serde(default)]
    pub binding_strategy: ProgramBindingStrategy,
    #[serde(default = "default_program_hash_virtual_nodes")]
    pub hash_virtual_nodes: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_capacity_per_dp_rank: Option<usize>,
    /// Input-token fact source used for admission, growth, and TTL cost.
    /// Defaults to `exact` with automatic verification and
    /// estimation fallback. `estimated` is a supported compatibility override;
    /// `shadow` records counterfactuals without applying prepared counts.
    #[serde(default)]
    pub token_count_mode: TokenCountMode,
    /// Model pools allowed to apply prepared exact counts. Empty means all.
    ///
    /// Entries may be plain model names (`model-a`) or internal pool keys
    /// (`program:model:model-a`, `program:all`,
    /// `program:fallback:unlabeled`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_count_model_pools: Vec<String>,
    /// Matching settlements required before a fingerprint is applied exactly.
    ///
    /// `0` restores the legacy trust-on-first-use behaviour. The default `1`
    /// uses an estimate until the first matching settlement. With
    /// `capacity_first_binding` in exact mode, eligible client ID prompts
    /// use the post-truncation ID count as that estimate.
    #[serde(default = "default_token_count_verification_settlements")]
    pub token_count_verification_settlements: usize,
    /// Optional text endpoints allowed to use Router-tokenized facts.
    /// Empty by default, including in `exact` mode, to avoid
    /// adding HTTP text tokenization unless the deployment explicitly opts in.
    ///
    /// Exactness for HTTP text requires verified tokenizer/template
    /// equivalence; deployments opt in per endpoint (for example
    /// `/v1/chat/completions`) and the Router revokes a fingerprint whose
    /// prepared count disagrees with Engine usage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exact_text_endpoints: Vec<String>,
    /// Metrics endpoint override keyed by Program target base URL.
    ///
    /// Required for `grpc://` targets: their base URL is not an HTTP metrics
    /// address, and an unmapped target keeps reporting a missing observation.
    #[serde(
        default,
        rename = "metrics_base_urls",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub metrics_base_urls: BTreeMap<String, String>,
    #[serde(default = "default_program_max_active_programs_per_target")]
    pub max_active_programs_per_target: usize,
    #[serde(default = "default_program_metrics_interval_seconds")]
    pub metrics_interval_seconds: f64,
    #[serde(default = "default_program_admission_waiting_request_threshold")]
    pub admission_waiting_request_threshold: usize,
    #[serde(default = "default_program_queue_timeout_seconds")]
    pub queue_timeout_seconds: f64,
    #[serde(default = "default_program_force_resume_timeout_seconds")]
    pub force_resume_timeout_seconds: f64,
    #[serde(default = "default_program_paused_retention_ttl_seconds")]
    pub paused_retention_ttl_seconds: f64,
    #[serde(default = "default_program_shared_prefix_freshness_warmup_seconds")]
    pub shared_prefix_freshness_warmup_seconds: f64,
    #[serde(default = "default_program_shared_prefix_freshness_kv_turnovers")]
    pub shared_prefix_freshness_kv_turnovers: f64,
    #[serde(default = "default_program_decode_buffer_tokens")]
    pub decode_buffer_tokens: usize,
    #[serde(default = "default_program_max_acting_ttl_seconds")]
    pub max_acting_ttl_seconds: f64,
    #[serde(default = "default_program_high_watermark_ratio")]
    pub high_watermark_ratio: f64,
    #[serde(default = "default_program_low_watermark_ratio")]
    pub low_watermark_ratio: f64,
    #[serde(default)]
    pub capacity_repair_policy: CapacityRepairPolicy,
    #[serde(default = "default_program_max_segment_rounds")]
    pub max_segment_rounds: usize,
    #[serde(default = "default_program_stats_window_size")]
    pub stats_window_size: usize,
    #[serde(default = "default_program_enable_batch_gain_admission")]
    pub enable_batch_gain_admission: bool,
    /// Offline-seeded, online-updated workflow prediction in off/shadow mode.
    #[serde(default)]
    pub prediction_profile: PredictionProfileConfig,
    /// Offline-calibrated cold-prefill cost and mixed-batch decode impact.
    #[serde(default)]
    pub prefill_cost_model: PrefillCostModel,
    /// Offline-calibrated aggregate decode-throughput surface.
    #[serde(default)]
    pub decode_throughput_model: DecodeThroughputModel,
    /// Tracks which offline calibration coefficients were explicitly supplied.
    #[serde(skip)]
    pub(crate) explicit_calibration_fields: ExplicitCalibrationFields,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExplicitCalibrationFields(u8);

impl PartialEq for ExplicitCalibrationFields {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

const PREFILL_INTERCEPT_EXPLICIT: u8 = 1 << 0;
const PREFILL_LINEAR_EXPLICIT: u8 = 1 << 1;
const PREFILL_QUADRATIC_EXPLICIT: u8 = 1 << 2;
const PREFILL_DECODE_ALPHA_EXPLICIT: u8 = 1 << 3;
const DECODE_FIXED_EXPLICIT: u8 = 1 << 4;
const DECODE_BATCH_EXPLICIT: u8 = 1 << 5;
const DECODE_CONTEXT_EXPLICIT: u8 = 1 << 6;
impl ProgramSchedulingConfig {
    /// Resolve the explicit feature switch and its optional JSON overrides.
    ///
    /// Supplying configuration without enabling Program scheduling is rejected
    /// so the configuration argument cannot act as a second, implicit switch.
    pub fn resolve(
        enabled: bool,
        config_json: Option<&str>,
    ) -> ConfigResult<Option<ProgramSchedulingConfig>> {
        match (enabled, config_json) {
            (false, None) => Ok(None),
            (false, Some(_)) => Err(super::ConfigError::ValidationFailed {
                reason: "program_scheduling_config_json requires enable_program_scheduling"
                    .to_string(),
            }),
            (true, None) => {
                let config = Self::default();
                Self::validate_token_count_config(&config)?;
                Ok(Some(config))
            }
            (true, Some(raw)) => {
                let config: Self = serde_json::from_str(raw).map_err(|error| {
                    super::ConfigError::ValidationFailed {
                        reason: format!("Invalid program_scheduling_config_json: {error}"),
                    }
                })?;
                Self::validate_token_count_config(&config)?;
                Ok(Some(config))
            }
        }
    }

    /// Validate the token-count knobs before they can silently degrade.
    pub(super) fn validate_token_count_config(config: &Self) -> ConfigResult<()> {
        const TEXT_ENDPOINTS: [&str; 2] = ["/v1/chat/completions", "/v1/completions"];
        for endpoint in &config.exact_text_endpoints {
            if !TEXT_ENDPOINTS.contains(&endpoint.as_str()) {
                return Err(super::ConfigError::ValidationFailed {
                    reason: format!(
                        "exact_text_endpoints entry {endpoint:?} is not a Router text endpoint ({})",
                        TEXT_ENDPOINTS.join(", ")
                    ),
                });
            }
        }
        for (target, metrics_url) in &config.metrics_base_urls {
            if target.trim().is_empty() {
                return Err(super::ConfigError::ValidationFailed {
                    reason: "metrics_base_urls contains an empty target base URL".to_string(),
                });
            }
            if !(metrics_url.starts_with("http://") || metrics_url.starts_with("https://")) {
                return Err(super::ConfigError::ValidationFailed {
                    reason: format!(
                        "metrics_base_urls value for {target} must be an HTTP(S) URL, got {metrics_url:?}"
                    ),
                });
            }
        }
        for pool in &config.token_count_model_pools {
            if pool.trim().is_empty() {
                return Err(super::ConfigError::ValidationFailed {
                    reason: "token_count_model_pools contains an empty entry".to_string(),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn defaulted_calibration_fields(&self) -> Vec<&'static str> {
        [
            (
                PREFILL_INTERCEPT_EXPLICIT,
                "prefill_cost_model.intercept_seconds",
            ),
            (
                PREFILL_LINEAR_EXPLICIT,
                "prefill_cost_model.linear_seconds_per_1k_tokens",
            ),
            (
                PREFILL_QUADRATIC_EXPLICIT,
                "prefill_cost_model.quadratic_seconds_per_1k_tokens_squared",
            ),
            (
                PREFILL_DECODE_ALPHA_EXPLICIT,
                "prefill_cost_model.decode_throughput_alpha",
            ),
            (
                DECODE_FIXED_EXPLICIT,
                "decode_throughput_model.fixed_step_seconds",
            ),
            (
                DECODE_BATCH_EXPLICIT,
                "decode_throughput_model.batch_step_seconds_per_request",
            ),
            (
                DECODE_CONTEXT_EXPLICIT,
                "decode_throughput_model.context_step_seconds_per_token",
            ),
        ]
        .into_iter()
        .filter_map(|(mask, name)| (self.explicit_calibration_fields.0 & mask == 0).then_some(name))
        .collect()
    }
}

impl Default for ProgramSchedulingConfig {
    fn default() -> Self {
        Self {
            pd: PdProgramSchedulingConfig::default(),
            enable_key: ProgramSchedulingEnableKey::default(),
            binding_only: false,
            capacity_first_binding: false,
            global_queue: false,
            resume_order: ProgramResumeOrder::default(),
            cross_rank_headroom_ratio: default_program_cross_rank_headroom_ratio(),
            binding_strategy: ProgramBindingStrategy::default(),
            hash_virtual_nodes: default_program_hash_virtual_nodes(),
            token_capacity_per_dp_rank: None,
            token_count_mode: TokenCountMode::default(),
            token_count_model_pools: Vec::new(),
            token_count_verification_settlements: default_token_count_verification_settlements(),
            exact_text_endpoints: Vec::new(),
            metrics_base_urls: BTreeMap::new(),
            max_active_programs_per_target: default_program_max_active_programs_per_target(),
            metrics_interval_seconds: default_program_metrics_interval_seconds(),
            admission_waiting_request_threshold:
                default_program_admission_waiting_request_threshold(),
            queue_timeout_seconds: default_program_queue_timeout_seconds(),
            force_resume_timeout_seconds: default_program_force_resume_timeout_seconds(),
            paused_retention_ttl_seconds: default_program_paused_retention_ttl_seconds(),
            shared_prefix_freshness_warmup_seconds:
                default_program_shared_prefix_freshness_warmup_seconds(),
            shared_prefix_freshness_kv_turnovers:
                default_program_shared_prefix_freshness_kv_turnovers(),
            decode_buffer_tokens: default_program_decode_buffer_tokens(),
            max_acting_ttl_seconds: default_program_max_acting_ttl_seconds(),
            high_watermark_ratio: default_program_high_watermark_ratio(),
            low_watermark_ratio: default_program_low_watermark_ratio(),
            capacity_repair_policy: CapacityRepairPolicy::default(),
            max_segment_rounds: default_program_max_segment_rounds(),
            stats_window_size: default_program_stats_window_size(),
            enable_batch_gain_admission: default_program_enable_batch_gain_admission(),
            prediction_profile: PredictionProfileConfig::default(),
            prefill_cost_model: PrefillCostModel::default(),
            decode_throughput_model: DecodeThroughputModel::default(),
            explicit_calibration_fields: ExplicitCalibrationFields::default(),
        }
    }
}

#[derive(Deserialize)]
struct ProgramSchedulingConfigInput {
    #[serde(default)]
    pd: PdProgramSchedulingConfig,
    #[serde(
        default,
        rename = "program_scheduling_enable_key",
        alias = "enable_key"
    )]
    enable_key: ProgramSchedulingEnableKey,
    #[serde(default)]
    binding_only: bool,
    #[serde(default)]
    capacity_first_binding: bool,
    #[serde(default)]
    global_queue: bool,
    #[serde(default)]
    resume_order: ProgramResumeOrder,
    #[serde(default = "default_program_cross_rank_headroom_ratio")]
    cross_rank_headroom_ratio: f64,
    #[serde(default)]
    binding_strategy: ProgramBindingStrategy,
    #[serde(default = "default_program_hash_virtual_nodes")]
    hash_virtual_nodes: u32,
    #[serde(default, alias = "token_capacity_per_target")]
    token_capacity_per_dp_rank: Option<usize>,
    #[serde(default)]
    token_count_mode: TokenCountMode,
    #[serde(default)]
    token_count_model_pools: Vec<String>,
    #[serde(default = "default_token_count_verification_settlements")]
    token_count_verification_settlements: usize,
    #[serde(default)]
    exact_text_endpoints: Vec<String>,
    #[serde(default, rename = "metrics_base_urls")]
    metrics_base_urls: BTreeMap<String, String>,
    #[serde(default = "default_program_max_active_programs_per_target")]
    max_active_programs_per_target: usize,
    #[serde(default = "default_program_metrics_interval_seconds")]
    metrics_interval_seconds: f64,
    #[serde(default = "default_program_admission_waiting_request_threshold")]
    admission_waiting_request_threshold: usize,
    #[serde(default = "default_program_queue_timeout_seconds")]
    queue_timeout_seconds: f64,
    #[serde(default = "default_program_force_resume_timeout_seconds")]
    force_resume_timeout_seconds: f64,
    #[serde(default = "default_program_paused_retention_ttl_seconds")]
    paused_retention_ttl_seconds: f64,
    #[serde(default = "default_program_shared_prefix_freshness_warmup_seconds")]
    shared_prefix_freshness_warmup_seconds: f64,
    #[serde(default = "default_program_shared_prefix_freshness_kv_turnovers")]
    shared_prefix_freshness_kv_turnovers: f64,
    #[serde(default = "default_program_decode_buffer_tokens")]
    decode_buffer_tokens: usize,
    #[serde(default = "default_program_max_acting_ttl_seconds")]
    max_acting_ttl_seconds: f64,
    #[serde(default = "default_program_high_watermark_ratio")]
    high_watermark_ratio: f64,
    #[serde(default = "default_program_low_watermark_ratio")]
    low_watermark_ratio: f64,
    #[serde(default)]
    capacity_repair_policy: CapacityRepairPolicy,
    #[serde(default = "default_program_max_segment_rounds")]
    max_segment_rounds: usize,
    #[serde(default = "default_program_stats_window_size")]
    stats_window_size: usize,
    #[serde(default = "default_program_enable_batch_gain_admission")]
    enable_batch_gain_admission: bool,
    #[serde(default)]
    prediction_profile: PredictionProfileConfig,
    #[serde(default)]
    prefill_cost_model: PrefillCostModelInput,
    #[serde(default)]
    decode_throughput_model: DecodeThroughputModelInput,
}

#[derive(Default, Deserialize)]
struct PrefillCostModelInput {
    intercept_seconds: Option<f64>,
    linear_seconds_per_1k_tokens: Option<f64>,
    quadratic_seconds_per_1k_tokens_squared: Option<f64>,
    decode_throughput_alpha: Option<f64>,
}

#[derive(Default, Deserialize)]
struct DecodeThroughputModelInput {
    fixed_step_seconds: Option<f64>,
    batch_step_seconds_per_request: Option<f64>,
    context_step_seconds_per_token: Option<f64>,
}

impl<'de> Deserialize<'de> for ProgramSchedulingConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let input = ProgramSchedulingConfigInput::deserialize(deserializer)?;
        let mut explicit_calibration_fields = 0;
        let prefill_defaults = PrefillCostModel::default();
        let decode_defaults = DecodeThroughputModel::default();

        macro_rules! configured_or_default {
            ($value:expr, $default:expr, $mask:expr) => {
                match $value {
                    Some(value) => {
                        explicit_calibration_fields |= $mask;
                        value
                    }
                    None => $default,
                }
            };
        }

        let prefill_cost_model = PrefillCostModel {
            intercept_seconds: configured_or_default!(
                input.prefill_cost_model.intercept_seconds,
                prefill_defaults.intercept_seconds,
                PREFILL_INTERCEPT_EXPLICIT
            ),
            linear_seconds_per_1k_tokens: configured_or_default!(
                input.prefill_cost_model.linear_seconds_per_1k_tokens,
                prefill_defaults.linear_seconds_per_1k_tokens,
                PREFILL_LINEAR_EXPLICIT
            ),
            quadratic_seconds_per_1k_tokens_squared: configured_or_default!(
                input
                    .prefill_cost_model
                    .quadratic_seconds_per_1k_tokens_squared,
                prefill_defaults.quadratic_seconds_per_1k_tokens_squared,
                PREFILL_QUADRATIC_EXPLICIT
            ),
            decode_throughput_alpha: configured_or_default!(
                input.prefill_cost_model.decode_throughput_alpha,
                prefill_defaults.decode_throughput_alpha,
                PREFILL_DECODE_ALPHA_EXPLICIT
            ),
        };
        let decode_throughput_model = DecodeThroughputModel {
            fixed_step_seconds: configured_or_default!(
                input.decode_throughput_model.fixed_step_seconds,
                decode_defaults.fixed_step_seconds,
                DECODE_FIXED_EXPLICIT
            ),
            batch_step_seconds_per_request: configured_or_default!(
                input.decode_throughput_model.batch_step_seconds_per_request,
                decode_defaults.batch_step_seconds_per_request,
                DECODE_BATCH_EXPLICIT
            ),
            context_step_seconds_per_token: configured_or_default!(
                input.decode_throughput_model.context_step_seconds_per_token,
                decode_defaults.context_step_seconds_per_token,
                DECODE_CONTEXT_EXPLICIT
            ),
        };

        Ok(Self {
            pd: input.pd,
            enable_key: input.enable_key,
            binding_only: input.binding_only,
            capacity_first_binding: input.capacity_first_binding,
            global_queue: input.global_queue,
            resume_order: input.resume_order,
            cross_rank_headroom_ratio: input.cross_rank_headroom_ratio,
            binding_strategy: input.binding_strategy,
            hash_virtual_nodes: input.hash_virtual_nodes,
            token_capacity_per_dp_rank: input.token_capacity_per_dp_rank,
            token_count_mode: input.token_count_mode,
            token_count_model_pools: input.token_count_model_pools,
            token_count_verification_settlements: input.token_count_verification_settlements,
            exact_text_endpoints: input.exact_text_endpoints,
            metrics_base_urls: input.metrics_base_urls,
            max_active_programs_per_target: input.max_active_programs_per_target,
            metrics_interval_seconds: input.metrics_interval_seconds,
            admission_waiting_request_threshold: input.admission_waiting_request_threshold,
            queue_timeout_seconds: input.queue_timeout_seconds,
            force_resume_timeout_seconds: input.force_resume_timeout_seconds,
            paused_retention_ttl_seconds: input.paused_retention_ttl_seconds,
            shared_prefix_freshness_warmup_seconds: input.shared_prefix_freshness_warmup_seconds,
            shared_prefix_freshness_kv_turnovers: input.shared_prefix_freshness_kv_turnovers,
            decode_buffer_tokens: input.decode_buffer_tokens,
            max_acting_ttl_seconds: input.max_acting_ttl_seconds,
            high_watermark_ratio: input.high_watermark_ratio,
            low_watermark_ratio: input.low_watermark_ratio,
            capacity_repair_policy: input.capacity_repair_policy,
            max_segment_rounds: input.max_segment_rounds,
            stats_window_size: input.stats_window_size,
            enable_batch_gain_admission: input.enable_batch_gain_admission,
            prediction_profile: input.prediction_profile,
            prefill_cost_model,
            decode_throughput_model,
            explicit_calibration_fields: ExplicitCalibrationFields(explicit_calibration_fields),
        })
    }
}

fn default_program_cross_rank_headroom_ratio() -> f64 {
    1.2
}

fn default_program_hash_virtual_nodes() -> u32 {
    160
}

fn default_token_count_verification_settlements() -> usize {
    1
}

fn default_program_max_active_programs_per_target() -> usize {
    // Zero means auto: two Programs per configured P prefill permit (the
    // configured proxy for decode slots), clamped to [4, 64].
    0
}

fn default_program_metrics_interval_seconds() -> f64 {
    1.0
}

fn default_program_admission_waiting_request_threshold() -> usize {
    // Zero means auto: `2 * max_prefill_requests_per_target`, clamped to
    // [4, 64]. Gating admission on an empty D engine queue moves the queue
    // from the engine into the Router; admit while the engine queue still has
    // headroom instead.
    0
}

fn default_program_queue_timeout_seconds() -> f64 {
    600.0
}

fn default_program_force_resume_timeout_seconds() -> f64 {
    300.0
}

fn default_program_paused_retention_ttl_seconds() -> f64 {
    1800.0
}

fn default_program_shared_prefix_freshness_warmup_seconds() -> f64 {
    100.0
}

fn default_program_shared_prefix_freshness_kv_turnovers() -> f64 {
    2.0
}

fn default_program_decode_buffer_tokens() -> usize {
    100
}

fn default_program_max_acting_ttl_seconds() -> f64 {
    10.0
}

fn default_program_high_watermark_ratio() -> f64 {
    1.0
}

fn default_program_low_watermark_ratio() -> f64 {
    1.0
}

fn default_program_max_segment_rounds() -> usize {
    14
}

fn default_program_stats_window_size() -> usize {
    100
}

fn default_program_enable_batch_gain_admission() -> bool {
    true
}

fn default_prediction_snapshot_interval_seconds() -> f64 {
    60.0
}

fn default_prediction_prior_weight() -> f64 {
    1.0
}

fn default_prediction_max_keys() -> usize {
    4096
}

fn default_return_time_bucket_bounds_seconds() -> Vec<f64> {
    vec![1.0, 2.0, 5.0, 10.0]
}

fn default_return_time_min_support() -> usize {
    20
}

fn default_return_time_horizon_seconds() -> f64 {
    5.0
}

fn default_prediction_step_bucket_size() -> u64 {
    4
}

fn default_output_length_bucket_bounds_tokens() -> Vec<usize> {
    vec![32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
}

fn default_output_length_quantile() -> f64 {
    0.95
}

fn default_output_length_min_support() -> usize {
    100
}

fn default_output_length_tail_samples() -> usize {
    5
}

fn default_prediction_stability_window_size() -> usize {
    100
}

fn default_prediction_stability_tolerance() -> f64 {
    0.15
}

/// History backend configuration
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum HistoryBackend {
    /// In-memory storage (default)
    Memory,
    /// No history storage
    None,
}

/// KV connector type for PD disaggregation
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum KvConnector {
    /// NIXL pull-based KV transfer (default)
    #[default]
    #[serde(rename = "nixl")]
    #[value(name = "nixl")]
    Nixl,
    /// Mooncake push-based KV transfer
    #[serde(rename = "mooncake")]
    #[value(name = "mooncake")]
    Mooncake,
    /// Ascend MooncakeConnectorV2, with handoff metadata in the Prefill response.
    #[serde(rename = "mooncake-v2")]
    #[value(name = "mooncake-v2")]
    MooncakeV2,
    /// MoRI-IO KV transfer
    #[serde(rename = "moriio")]
    #[value(name = "moriio")]
    MoriIO,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(tag = "type")]
pub enum ConnectionMode {
    #[default]
    #[serde(rename = "http")]
    Http,
    /// vLLM rust Inference (`grpc://` / `grpcs://` worker URLs)
    #[serde(rename = "grpc")]
    Grpc,
}

/// Routing mode configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RoutingMode {
    #[serde(rename = "regular")]
    Regular {
        /// Worker URLs: `http(s)://` or `grpc://`
        worker_urls: Vec<String>,
    },
    #[serde(rename = "openai")]
    OpenAI {
        /// OpenAI-compatible API base(s), provided via worker URLs
        worker_urls: Vec<String>,
    },
    #[serde(rename = "vllm_prefill_decode")]
    VllmPrefillDecode {
        /// Prefill worker URLs with optional bootstrap ports
        prefill_urls: Vec<(String, Option<u16>)>,
        /// Decode worker URLs
        decode_urls: Vec<String>,
        /// Optional separate policy for prefill workers
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill_policy: Option<PolicyConfig>,
        /// Optional separate policy for decode workers (defaults to the main policy)
        #[serde(skip_serializing_if = "Option::is_none")]
        decode_policy: Option<PolicyConfig>,
        /// ZMQ service discovery address (e.g., "0.0.0.0:30001")
        #[serde(skip_serializing_if = "Option::is_none")]
        discovery_address: Option<String>,
    },
}

impl RoutingMode {
    pub fn is_pd_mode(&self) -> bool {
        matches!(self, RoutingMode::VllmPrefillDecode { .. })
    }

    pub fn is_vllm_pd_mode(&self) -> bool {
        matches!(self, RoutingMode::VllmPrefillDecode { .. })
    }

    pub fn worker_count(&self) -> usize {
        match self {
            RoutingMode::Regular { worker_urls } => worker_urls.len(),
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                ..
            } => prefill_urls.len() + decode_urls.len(),
            // OpenAI mode represents a single upstream
            RoutingMode::OpenAI { .. } => 1,
        }
    }

    /// Get the effective prefill policy for PD mode
    /// Falls back to the main policy if no specific prefill policy is set
    pub fn get_prefill_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::VllmPrefillDecode { prefill_policy, .. } => {
                prefill_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// Get the effective decode policy for PD mode
    /// Falls back to the main policy if no specific decode policy is set.
    pub fn get_decode_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::VllmPrefillDecode { decode_policy, .. } => {
                decode_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }
}

/// Policy configuration for routing
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PolicyConfig {
    #[serde(rename = "random")]
    Random,

    #[serde(rename = "round_robin")]
    RoundRobin,

    #[serde(rename = "cache_aware")]
    CacheAware {
        /// Minimum prefix match ratio to use cache-based routing
        cache_threshold: f32,
        /// Absolute load difference threshold for load balancing
        balance_abs_threshold: usize,
        /// Relative load ratio threshold for load balancing
        balance_rel_threshold: f32,
        /// Interval between cache eviction cycles (seconds)
        eviction_interval_secs: u64,
        /// Maximum cache tree size per tenant
        max_tree_size: usize,
    },

    /// Event-driven, multi-tier KV placement plus live prefill/load scoring.
    #[serde(rename = "kv_aware")]
    KvAware {
        /// Zero selects the minimum cost; positive values softmax-sample.
        #[serde(default)]
        router_temperature: f64,
        /// Transfer credits in [0, 1]; lower means a costlier tier.
        #[serde(default = "default_kv_penalty_host")]
        kv_penalty_host: f64,
        #[serde(default = "default_kv_penalty_external")]
        kv_penalty_external: f64,
        #[serde(default = "default_kv_penalty_disk")]
        kv_penalty_disk: f64,
        /// Optional static KV event sources for workers whose HTTP control
        /// endpoint does not expose /kv_event_sources.
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        static_kv_event_sources: Box<HashMap<String, StaticKvEventSources>>,
        /// Optional KV transfer planning. Absent means off.
        ///
        /// YAML and JSON need no change: an absent block loads as `None`, and
        /// `None` is not serialized. Rust code that builds this variant must
        /// name the field (`peer_fetch: None` keeps today's behavior), and a
        /// pattern that lists every field needs `peer_fetch` or `..`. See
        /// "Upgrading" in `docs/load_balancing/peer_fetch.md`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        peer_fetch: Option<Box<PeerFetchConfig>>,
    },

    #[serde(rename = "power_of_two")]
    PowerOfTwo {
        /// Interval for load monitoring (seconds)
        load_check_interval_secs: u64,
    },

    #[serde(rename = "consistent_hash")]
    ConsistentHash {
        /// Number of virtual nodes per worker for better distribution
        virtual_nodes: u32,
    },

    /// Session-aware routing that combines session stickiness with load
    /// balancing: existing sessions stick to their assigned replica, new
    /// sessions are routed to the least-loaded replica (ties broken by
    /// consistent hashing). Session expiry is configured via the
    /// `VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S` environment variable.
    #[serde(rename = "sticky_least_loaded")]
    StickyLeastLoaded,

    /// Fewest in-flight requests. Does not pin a session.
    #[serde(rename = "least_load")]
    LeastLoad,

    #[serde(rename = "rendezvous_hash")]
    RendezvousHash,
}

/// KV transfer planner mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerFetchMode {
    /// No planner is built.
    #[default]
    Off,
    /// Plans are computed and reported; routing and requests are unchanged.
    Shadow,
    /// Plans are acted on: the request sent to the destination carries
    /// `kv_transfer_params` so its engine fetches the prefix from the source.
    /// Can be switched back to shadow at runtime (`POST /peer_fetch`, via
    /// `PolicyRegistry::set_peer_fetch_enabled_if_active`).
    Active,
}

/// Settings for the peer fetch planner. `PeerFetchRules::from(&config)` (in
/// `policies::peer_fetch`) is the only way to build a planner policy:
/// `enabled` is derived from `mode`. The planner checks worker capability in
/// both modes, so a default shadow run predicts active mode;
/// `ignore_capability` (shadow only) drops the check to measure what peer
/// fetch would save once capabilities are declared.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PeerFetchConfig {
    pub mode: PeerFetchMode,
    pub min_prefix_blocks: u32,
    pub source_load_threshold: usize,
    pub margin: f64,
    pub prefill_us_per_token: f64,
    pub transfer_fixed_ms: f64,
    pub transfer_us_per_token: f64,
    /// Shadow mode only: plan on a shared cache identity alone, without the
    /// capability check. Validation rejects it in active mode.
    pub ignore_capability: bool,
    /// Active mode: most peer fetches in flight against one source worker.
    /// Requests over the cap are sent without peer params.
    pub max_inflight_per_source: usize,
    /// Declared per-worker capability, keyed by worker URL.
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub capabilities: HashMap<String, StaticTransferCapability>,
}

impl Default for PeerFetchConfig {
    fn default() -> Self {
        Self {
            mode: PeerFetchMode::Off,
            min_prefix_blocks: 64,
            source_load_threshold: 1,
            margin: 0.8,
            prefill_us_per_token: 50.0,
            transfer_fixed_ms: 5.0,
            transfer_us_per_token: 5.0,
            ignore_capability: false,
            max_inflight_per_source: 4,
            capabilities: HashMap::new(),
        }
    }
}

impl PeerFetchConfig {
    /// True when the margin is in (0, 1] and every cost constant is finite and >= 0.
    pub fn cost_constants_valid(&self) -> bool {
        peer_fetch_cost_constants_valid(
            self.margin,
            self.prefill_us_per_token,
            self.transfer_fixed_ms,
            self.transfer_us_per_token,
        )
    }
}

/// The numeric rule shared by `PeerFetchConfig` and the planner policy built
/// from it.
pub fn peer_fetch_cost_constants_valid(
    margin: f64,
    prefill_us_per_token: f64,
    transfer_fixed_ms: f64,
    transfer_us_per_token: f64,
) -> bool {
    [
        prefill_us_per_token,
        transfer_fixed_ms,
        transfer_us_per_token,
    ]
    .into_iter()
    .all(|value| value.is_finite() && value >= 0.0)
        && margin.is_finite()
        && margin > 0.0
        && margin <= 1.0
}

/// One worker's declared KV transfer capability, as written in config.
///
/// Besides engine-reported capabilities, the operator can state one per worker
/// URL. Nothing here is verified against the engine: a wrong entry makes the
/// planner's `Incompatible` check wrong, so a fingerprint must be identical on
/// workers with the same model, KV dtype, TP/PP shape, block size and
/// quantization, and different otherwise. A shadow run with
/// `ignore_capability` does not need this at all.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StaticTransferCapability {
    #[serde(default = "default_true")]
    pub can_export: bool,
    #[serde(default = "default_true")]
    pub can_import: bool,
    /// Transport name, e.g. "nixl".
    pub connector: String,
    pub connector_version: String,
    /// Operator-chosen label; equal labels mean compatible KV layouts.
    pub layout_fingerprint: String,
    /// Active mode: the side-channel host this worker's engine may report, for
    /// a side channel on another address than the worker URL (e.g. a separate
    /// NIC). Without it, the reported host must be the worker URL's host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_channel_host: Option<String>,
}

fn default_true() -> bool {
    true
}

impl StaticTransferCapability {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("connector", &self.connector),
            ("connector_version", &self.connector_version),
            ("layout_fingerprint", &self.layout_fingerprint),
        ] {
            if value.trim().is_empty() {
                return Err(format!("{name} is empty"));
            }
        }
        if self
            .side_channel_host
            .as_deref()
            .is_some_and(|host| host.trim().is_empty())
        {
            return Err("side_channel_host is empty".into());
        }
        Ok(())
    }
}

impl PolicyConfig {
    pub fn name(&self) -> &'static str {
        match self {
            PolicyConfig::Random => "random",
            PolicyConfig::RoundRobin => "round_robin",
            PolicyConfig::CacheAware { .. } => "cache_aware",
            PolicyConfig::KvAware { .. } => "kv_aware",
            PolicyConfig::PowerOfTwo { .. } => "power_of_two",
            PolicyConfig::ConsistentHash { .. } => "consistent_hash",
            PolicyConfig::StickyLeastLoaded => "sticky_least_loaded",
            PolicyConfig::LeastLoad => "least_load",
            PolicyConfig::RendezvousHash => "rendezvous_hash",
        }
    }
}

fn default_kv_penalty_host() -> f64 {
    0.8
}

fn default_kv_penalty_external() -> f64 {
    0.6
}

fn default_kv_penalty_disk() -> f64 {
    0.3
}

/// Service discovery configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryConfig {
    /// Enable service discovery
    pub enabled: bool,
    /// Kubernetes namespace (None = all namespaces)
    pub namespace: Option<String>,
    /// Service discovery port
    pub port: u16,
    /// Check interval for service discovery
    pub check_interval_secs: u64,
    /// Regular mode selector
    pub selector: HashMap<String, String>,
    /// PD mode prefill selector
    pub prefill_selector: HashMap<String, String>,
    /// PD mode decode selector
    pub decode_selector: HashMap<String, String>,
    /// Bootstrap port annotation key
    pub bootstrap_port_annotation: String,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            namespace: None,
            port: 8000,
            check_interval_secs: 120,
            selector: HashMap::new(),
            prefill_selector: HashMap::new(),
            decode_selector: HashMap::new(),
            bootstrap_port_annotation: "vllm.ai/bootstrap-port".to_string(),
        }
    }
}

/// Retry configuration for request handling
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryConfig {
    /// Maximum number of retry attempts
    pub max_retries: u32,
    /// Initial backoff delay in milliseconds
    pub initial_backoff_ms: u64,
    /// Maximum backoff delay in milliseconds
    pub max_backoff_ms: u64,
    /// Backoff multiplier for exponential backoff
    pub backoff_multiplier: f32,
    /// Jitter factor applied to backoff (0.0 - 1.0)
    /// Effective delay D' = D * (1 + U[-j, +j])
    #[serde(default = "default_retry_jitter_factor")]
    pub jitter_factor: f32,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 5,
            initial_backoff_ms: 50,
            max_backoff_ms: 30000,
            backoff_multiplier: 1.5,
            jitter_factor: 0.2,
        }
    }
}

fn default_retry_jitter_factor() -> f32 {
    0.2
}

/// Health check configuration for worker monitoring
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheckConfig {
    /// Number of consecutive failures before marking unhealthy
    pub failure_threshold: u32,
    /// Number of consecutive successes before marking healthy
    pub success_threshold: u32,
    /// Timeout for health check requests in seconds
    pub timeout_secs: u64,
    /// Interval between health checks in seconds
    pub check_interval_secs: u64,
    /// Health check endpoint path
    pub endpoint: String,
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            success_threshold: 2,
            timeout_secs: 5,
            check_interval_secs: 60,
            endpoint: "/health".to_string(),
        }
    }
}

/// Circuit breaker configuration for worker reliability
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    /// Number of consecutive failures before opening circuit
    pub failure_threshold: u32,
    /// Number of consecutive successes before closing circuit
    pub success_threshold: u32,
    /// Time before attempting to recover from open state (in seconds)
    pub timeout_duration_secs: u64,
    /// Window duration for failure tracking (in seconds)
    pub window_duration_secs: u64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 10,
            success_threshold: 3,
            timeout_duration_secs: 60,
            window_duration_secs: 120,
        }
    }
}

/// How registry-backed workers identify themselves in Prometheus.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum WorkerMetricLabel {
    #[default]
    #[value(name = "slot")]
    Slot,
    #[value(name = "url")]
    Url,
}

/// Metrics configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsConfig {
    /// Prometheus metrics port
    pub port: u16,
    /// Prometheus metrics host
    pub host: String,
    /// Label used for registered workers in Prometheus metrics.
    #[serde(default)]
    pub worker_metric_label: WorkerMetricLabel,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            port: 29000,
            host: "127.0.0.1".to_string(),
            worker_metric_label: WorkerMetricLabel::default(),
        }
    }
}

/// OpenTelemetry tracing configuration.
///
/// Presence of `Some(TraceConfig)` means tracing is enabled;
/// `None` means tracing is disabled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceConfig {
    /// OTLP collector endpoint (format: host:port).
    /// When None, the SDK respects OTEL_EXPORTER_OTLP_ENDPOINT.
    #[serde(default)]
    pub otlp_traces_endpoint: Option<String>,
    /// Parent-based trace sampling ratio applied when there is no sampled parent.
    #[serde(default = "TraceConfig::default_sampling_ratio")]
    pub sampling_ratio: f64,
    /// Exact HTTP paths whose server spans should be skipped even when tracing is enabled.
    #[serde(default = "TraceConfig::default_excluded_paths")]
    pub excluded_paths: Vec<String>,
}

impl TraceConfig {
    pub fn default_sampling_ratio() -> f64 {
        1.0
    }

    pub fn default_excluded_paths() -> Vec<String> {
        vec![
            "/health".to_string(),
            "/health_generate".to_string(),
            "/liveness".to_string(),
            "/readiness".to_string(),
        ]
    }
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            otlp_traces_endpoint: None,
            sampling_ratio: Self::default_sampling_ratio(),
            excluded_paths: Self::default_excluded_paths(),
        }
    }
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Regular {
                worker_urls: vec![],
            },
            pd_kv_event_sources: HashMap::new(),
            pd_worker_pairs: Default::default(),
            kv_event_strict_recovery: false,
            mooncake_store_events: None,
            policy: PolicyConfig::Random,
            prefill_policy: None,
            decode_policy: None,
            host: "127.0.0.1".to_string(),
            port: 3001,
            max_payload_size: 536_870_912, // 512MB
            request_timeout_secs: 1800,    // 30 minutes
            sse_forward_stall_timeout_secs: DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            worker_startup_timeout_secs: 600,
            worker_startup_check_interval_secs: 30,
            intra_node_data_parallel_size: 1,
            api_key: None,
            allow_plaintext_grpc_worker_auth: false,
            api_key_validation_urls: vec![],
            discovery: None,
            metrics: None,
            log_dir: None,
            log_level: None,
            request_id_headers: None,
            max_concurrent_requests: 32768,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            cors_allowed_origins: vec![],
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            session_affinity: SessionAffinityMode::Off,
            session_affinity_ttl_secs: default_session_affinity_ttl_secs(),
            prefill_session_affinity: None,
            decode_session_affinity: None,
            prefill_session_affinity_ttl_secs: None,
            decode_session_affinity_ttl_secs: None,
            prefix_preparation_timeout_ms: DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
            health_check: HealthCheckConfig::default(),
            enable_igw: false,
            connection_mode: ConnectionMode::Http,
            history_backend: default_history_backend(),
            enable_profiling: false,
            profile_timeout_secs: default_profile_timeout_secs(),
            epd: None,
            kv_connector: KvConnector::default(),
            program_scheduling: None,
        }
    }
}

impl RouterConfig {
    /// The Program path enforces a pair allowlist only with a static gRPC
    /// topology. Warm HTTP handoff requires an independent compatibility check.
    pub(crate) fn supports_grpc_program_pairs(&self) -> bool {
        self.kv_connector == KvConnector::Nixl
            && self
                .program_scheduling
                .as_ref()
                .is_some_and(|program| !program.pd.warm_remote_enabled())
            && matches!(&self.mode, RoutingMode::VllmPrefillDecode {
                prefill_urls, decode_urls, discovery_address: None, ..
            } if !prefill_urls.is_empty() && !decode_urls.is_empty()
                && prefill_urls.iter().all(|(url, _)| crate::backend::is_grpc_url(url))
                && decode_urls.iter().all(|url| crate::backend::is_grpc_url(url)))
    }

    pub(crate) fn allows_hybrid_pd_sources(&self) -> bool {
        self.program_scheduling.is_none()
            || (self.supports_grpc_program_pairs() && !self.pd_worker_pairs.is_empty())
    }

    /// Configuration-only gates. An enabled flag does not qualify a request or registration.
    pub(crate) fn regular_history_support(&self) -> Result<(), &'static str> {
        if !matches!(self.mode, RoutingMode::Regular { .. }) {
            return Err("not_regular");
        }
        if self.enable_igw {
            return Err("inference_gateway");
        }
        if self.program_scheduling.is_some() {
            return Err("program_scheduling");
        }
        if self.intra_node_data_parallel_size != 1 {
            return Err("multi_rank");
        }
        match &self.policy {
            PolicyConfig::KvAware {
                router_temperature, ..
            } if *router_temperature == 0.0 => Ok(()),
            PolicyConfig::KvAware { .. } => Err("nonzero_router_temperature"),
            _ => Err("not_kv_aware"),
        }
    }

    /// Create a new configuration with mode and policy
    pub fn new(mode: RoutingMode, policy: PolicyConfig) -> Self {
        Self {
            mode,
            policy,
            ..Default::default()
        }
    }

    /// Time HTTP workers get to prepare a request's token IDs.
    pub fn prefix_preparation_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.prefix_preparation_timeout_ms)
    }

    /// Validate the configuration
    pub fn validate(&self) -> ConfigResult<()> {
        ConfigValidator::validate(self)
    }

    /// Get the routing mode type as a string
    pub fn mode_type(&self) -> &'static str {
        match self.mode {
            RoutingMode::Regular { .. } => "regular",
            RoutingMode::VllmPrefillDecode { .. } => "vllm_prefill_decode",
            RoutingMode::OpenAI { .. } => "openai",
        }
    }

    /// Check if service discovery is enabled
    pub fn has_service_discovery(&self) -> bool {
        self.discovery.as_ref().is_some_and(|d| d.enabled)
    }

    /// Check if metrics are enabled
    pub fn has_metrics(&self) -> bool {
        self.metrics.is_some()
    }

    /// Compute the effective retry config considering disable flag
    pub fn effective_retry_config(&self) -> RetryConfig {
        let mut cfg = self.retry.clone();
        if self.disable_retries {
            cfg.max_retries = 1;
        }
        cfg
    }

    /// Compute the effective circuit breaker config considering disable flag
    pub fn effective_circuit_breaker_config(&self) -> CircuitBreakerConfig {
        let mut cfg = self.circuit_breaker.clone();
        if self.disable_circuit_breaker {
            cfg.failure_threshold = u32::MAX;
        }
        cfg
    }

    /// Check if running in IGW (Inference Gateway) mode
    pub fn is_igw_mode(&self) -> bool {
        self.enable_igw
    }

    /// Whether this launch line serves P/D. IGW runs a P/D router next to the
    /// regular one, behind a placeholder `mode`.
    pub fn has_pd_stages(&self) -> bool {
        self.enable_igw || self.mode.is_pd_mode()
    }

    /// The prefill and decode policies. IGW keeps its overrides outside `mode`.
    /// `RouterFactory::create_igw_pd_router` reads this when it builds the P/D
    /// router.
    pub fn stage_policies(&self) -> (&PolicyConfig, &PolicyConfig) {
        if self.enable_igw {
            (
                self.prefill_policy.as_ref().unwrap_or(&self.policy),
                self.decode_policy.as_ref().unwrap_or(&self.policy),
            )
        } else {
            (
                self.mode.get_prefill_policy(&self.policy),
                self.mode.get_decode_policy(&self.policy),
            )
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    // ============= RouterConfig Tests =============

    #[test]
    fn token_count_knobs_fail_fast_on_unmatchable_values() {
        let invalid = [
            r#"{"exact_text_endpoints":["/v1/chat/completions/"]}"#,
            r#"{"metrics_base_urls":{"grpc://engine:1":"grpc://engine:2"}}"#,
            r#"{"token_count_model_pools":[""]}"#,
        ];
        for raw in invalid {
            assert!(
                ProgramSchedulingConfig::resolve(true, Some(raw)).is_err(),
                "expected {raw} to be rejected"
            );
        }
        let accepted = ProgramSchedulingConfig::resolve(
            true,
            Some(r#"{"exact_text_endpoints":["/v1/chat/completions"],"token_count_model_pools":["model-a","program:all"]}"#),
        )
        .unwrap()
        .unwrap();
        assert_eq!(accepted.exact_text_endpoints, ["/v1/chat/completions"]);
        assert_eq!(accepted.token_count_model_pools, ["model-a", "program:all"]);
    }

    #[test]
    fn program_token_count_mode_parses_and_defaults_to_exact() {
        for input in [None, Some("{}")] {
            let default = ProgramSchedulingConfig::resolve(true, input)
                .unwrap()
                .unwrap();
            assert_eq!(default.token_count_mode, TokenCountMode::Exact);
            assert_eq!(default.token_count_verification_settlements, 1);
            assert!(default.token_count_model_pools.is_empty());
            assert!(default.exact_text_endpoints.is_empty());
        }

        let estimated =
            ProgramSchedulingConfig::resolve(true, Some(r#"{"token_count_mode":"estimated"}"#))
                .unwrap()
                .unwrap();
        assert_eq!(estimated.token_count_mode, TokenCountMode::Estimated);

        for mode in ["exact", "exact_when_verified"] {
            let input = serde_json::json!({
                "token_count_mode": mode,
                "token_count_model_pools": ["model-a"]
            })
            .to_string();
            let configured = ProgramSchedulingConfig::resolve(true, Some(&input))
                .unwrap()
                .unwrap();
            assert_eq!(configured.token_count_mode, TokenCountMode::Exact);
            assert_eq!(configured.token_count_mode.as_str(), "exact");
            assert_eq!(
                serde_json::to_value(&configured).unwrap()["token_count_mode"],
                "exact"
            );
            assert_eq!(configured.token_count_model_pools, vec!["model-a"]);
        }

        let shadow =
            ProgramSchedulingConfig::resolve(true, Some(r#"{"token_count_mode":"shadow"}"#))
                .unwrap()
                .unwrap();
        assert_eq!(shadow.token_count_mode, TokenCountMode::Shadow);

        assert!(
            ProgramSchedulingConfig::resolve(true, Some(r#"{"token_count_mode":"bogus"}"#))
                .is_err()
        );
    }

    #[test]
    fn test_router_config_default() {
        let config = RouterConfig::default();

        assert!(
            matches!(config.mode, RoutingMode::Regular { worker_urls } if worker_urls.is_empty())
        );
        assert!(matches!(config.policy, PolicyConfig::Random));
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 3001);
        assert_eq!(config.max_payload_size, 536_870_912);
        assert_eq!(config.request_timeout_secs, 1800);
        assert_eq!(config.worker_startup_timeout_secs, 600);
        assert_eq!(config.worker_startup_check_interval_secs, 30);
        assert!(config.discovery.is_none());
        assert!(config.metrics.is_none());
        assert!(config.log_dir.is_none());
        assert!(config.log_level.is_none());
        assert!(!config.kv_aware_completion_history);
    }

    #[test]
    fn test_completion_history_serde_opt_in() {
        let mut value = serde_json::to_value(RouterConfig::default()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("kv_aware_completion_history");
        let omitted: RouterConfig = serde_json::from_value(value.clone()).unwrap();
        assert!(!omitted.kv_aware_completion_history);
        value["kv_aware_completion_history"] = serde_json::json!(true);
        let enabled: RouterConfig = serde_json::from_value(value).unwrap();
        assert!(enabled.kv_aware_completion_history);
        assert_eq!(
            serde_json::to_value(enabled).unwrap()["kv_aware_completion_history"],
            true
        );
    }

    #[test]
    fn plaintext_grpc_worker_auth_defaults_off_for_legacy_config() {
        let mut config = RouterConfig::default();
        assert!(!config.allow_plaintext_grpc_worker_auth);
        config.allow_plaintext_grpc_worker_auth = true;
        let mut json = serde_json::to_value(config).unwrap();
        assert!(
            serde_json::from_value::<RouterConfig>(json.clone())
                .unwrap()
                .allow_plaintext_grpc_worker_auth
        );
        json.as_object_mut()
            .unwrap()
            .remove("allow_plaintext_grpc_worker_auth");
        assert!(
            !serde_json::from_value::<RouterConfig>(json)
                .unwrap()
                .allow_plaintext_grpc_worker_auth
        );
    }

    #[test]
    fn test_pd_exclusive_capacity_accounting_defaults_and_parses() {
        let default = ProgramSchedulingConfig::default();
        assert!(default.pd.exclusive_capacity_accounting);
        assert_eq!(default.pd.prefill_kv_high_watermark, 0.85);
        assert_eq!(default.pd.prefill_kv_window_seconds, 10.0);

        let parsed: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"pd":{"exclusive_capacity_accounting":true}}"#).unwrap();
        assert!(parsed.pd.exclusive_capacity_accounting);
    }

    #[test]
    fn test_router_config_new() {
        let mode = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string(), "http://worker2".to_string()],
        };
        let policy = PolicyConfig::RoundRobin;

        let config = RouterConfig::new(mode, policy);

        match config.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 2);
                assert_eq!(worker_urls[0], "http://worker1");
                assert_eq!(worker_urls[1], "http://worker2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert!(matches!(config.policy, PolicyConfig::RoundRobin));
        // Other fields should be default
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 3001);
    }

    #[test]
    fn strict_recovery_is_explicit_and_old_configs_default_to_compatibility() {
        let mut config = RouterConfig::default();
        assert!(!config.kv_event_strict_recovery);
        config.kv_event_strict_recovery = true;
        let mut json = serde_json::to_value(&config).unwrap();
        assert!(
            serde_json::from_value::<RouterConfig>(json.clone())
                .unwrap()
                .kv_event_strict_recovery
        );
        json.as_object_mut()
            .unwrap()
            .remove("kv_event_strict_recovery");
        assert!(
            !serde_json::from_value::<RouterConfig>(json)
                .unwrap()
                .kv_event_strict_recovery
        );
    }

    #[test]
    fn test_pd_kv_event_sources_serde_roundtrip_and_defaults() {
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.4,
                static_kv_event_sources: Default::default(),
                peer_fetch: None,
            },
        );
        config.pd_kv_event_sources.insert(
            "http://prefill:8000".to_string(),
            PdKvEventSources {
                endpoints: vec!["tcp://prefill:5557".to_string()],
                replay_endpoints: Some(vec!["tcp://prefill:5558".to_string()]),
                block_size: 32,
                model: Some("m".to_string()),
                hybrid: None,
            },
        );
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(
            deserialized.pd_kv_event_sources["http://prefill:8000"].endpoints,
            vec!["tcp://prefill:5557".to_string()]
        );
        assert_eq!(
            deserialized.pd_kv_event_sources["http://prefill:8000"].block_size,
            32
        );

        // Omitted optional fields default: block_size 16, no replay, no model.
        let sources: PdKvEventSources =
            serde_json::from_str(r#"{"endpoints":["tcp://p:5557"]}"#).unwrap();
        assert_eq!(sources.block_size, 16);
        assert!(sources.replay_endpoints.is_none());
        assert!(sources.model.is_none());

        let bare = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::RoundRobin,
        );
        let json = serde_json::to_string(&bare).unwrap();
        assert!(!json.contains("pd_kv_event_sources"));
        let empty: RouterConfig = serde_json::from_str(&json).unwrap();
        assert!(empty.pd_kv_event_sources.is_empty());
    }

    #[test]
    fn test_router_config_serialization() {
        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec!["http://worker1".to_string()],
            },
            policy: PolicyConfig::Random,
            host: "0.0.0.0".to_string(),
            port: 8080,
            log_dir: Some("/var/log".to_string()),
            log_level: Some("debug".to_string()),
            ..Default::default()
        };

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(config.host, deserialized.host);
        assert_eq!(config.port, deserialized.port);
        assert_eq!(config.max_payload_size, deserialized.max_payload_size);
        assert_eq!(config.log_dir, deserialized.log_dir);
        assert_eq!(config.log_level, deserialized.log_level);
        // discovery and metrics are None in Default implementation
        assert!(deserialized.discovery.is_none());
        assert!(deserialized.metrics.is_none());
    }

    #[test]
    fn program_scheduling_enable_key_uses_the_roadmap_contract_name() {
        let default: ProgramSchedulingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(
            default.enable_key,
            ProgramSchedulingEnableKey::AgenticContext
        );
        let auto: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"program_scheduling_enable_key":"auto"}"#).unwrap();
        assert_eq!(auto.enable_key, ProgramSchedulingEnableKey::Auto);
        let serialized = serde_json::to_value(default).unwrap();
        assert_eq!(
            serialized["program_scheduling_enable_key"],
            "vllm_xargs.agentic_context"
        );
    }

    #[test]
    fn program_scheduling_requires_explicit_enablement() {
        assert!(ProgramSchedulingConfig::resolve(false, None)
            .unwrap()
            .is_none());

        let defaults = ProgramSchedulingConfig::resolve(true, None)
            .unwrap()
            .expect("the enable switch should select the default configuration");
        assert_eq!(defaults, ProgramSchedulingConfig::default());

        let configured = ProgramSchedulingConfig::resolve(true, Some(r#"{"binding_only":true}"#))
            .unwrap()
            .expect("enabled JSON overrides should be parsed");
        assert!(configured.binding_only);

        let missing_switch =
            ProgramSchedulingConfig::resolve(false, Some(r#"{"binding_only":true}"#))
                .unwrap_err()
                .to_string();
        assert!(missing_switch
            .contains("program_scheduling_config_json requires enable_program_scheduling"));

        let invalid = ProgramSchedulingConfig::resolve(true, Some("not-json"))
            .unwrap_err()
            .to_string();
        assert!(invalid.contains("Invalid program_scheduling_config_json"));
    }

    #[test]
    fn program_scheduling_capacity_is_named_per_dp_rank() {
        let current: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"token_capacity_per_dp_rank":123}"#).unwrap();
        assert_eq!(current.token_capacity_per_dp_rank, Some(123));

        let legacy: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"token_capacity_per_target":456}"#).unwrap();
        assert_eq!(legacy.token_capacity_per_dp_rank, Some(456));
        let serialized = serde_json::to_value(legacy).unwrap();
        assert_eq!(serialized["token_capacity_per_dp_rank"], 456);
        assert!(serialized.get("token_capacity_per_target").is_none());
    }

    #[test]
    fn program_scheduling_capacity_repair_policy_is_opt_in() {
        let defaults: ProgramSchedulingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(
            defaults.capacity_repair_policy,
            CapacityRepairPolicy::Legacy
        );

        let configured: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"capacity_repair_policy":"retention_value"}"#).unwrap();
        assert_eq!(
            configured.capacity_repair_policy,
            CapacityRepairPolicy::RetentionValue
        );
        assert_eq!(
            serde_json::to_value(configured).unwrap()["capacity_repair_policy"],
            "retention_value"
        );
    }

    #[test]
    fn program_scheduling_calibration_models_are_configurable() {
        let config: ProgramSchedulingConfig = serde_json::from_str(
            r#"{
                "prefill_cost_model": {
                    "intercept_seconds": 0.1,
                    "linear_seconds_per_1k_tokens": 0.2,
                    "quadratic_seconds_per_1k_tokens_squared": 0.3,
                    "decode_throughput_alpha": 0.4
                },
                "decode_throughput_model": {
                    "fixed_step_seconds": 0.5,
                    "batch_step_seconds_per_request": 0.6,
                    "context_step_seconds_per_token": 0.7
                }
            }"#,
        )
        .unwrap();
        assert_eq!(config.prefill_cost_model.intercept_seconds, 0.1);
        assert_eq!(
            config
                .prefill_cost_model
                .quadratic_seconds_per_1k_tokens_squared,
            0.3
        );
        assert_eq!(config.prefill_cost_model.decode_throughput_alpha, 0.4);
        assert_eq!(
            config
                .decode_throughput_model
                .batch_step_seconds_per_request,
            0.6
        );
        let scheduler = crate::program_core::ProgramSchedulerConfig::from(&config);
        assert_eq!(scheduler.progress_ttl.prefill, config.prefill_cost_model);
        assert_eq!(
            scheduler.progress_ttl.decode,
            config.decode_throughput_model
        );

        let partial: ProgramSchedulingConfig = serde_json::from_str(
            r#"{
                "prefill_cost_model": {"decode_throughput_alpha": 0.8},
                "decode_throughput_model": {"fixed_step_seconds": 0.25}
            }"#,
        )
        .unwrap();
        assert_eq!(partial.prefill_cost_model.decode_throughput_alpha, 0.8);
        assert_eq!(
            partial.prefill_cost_model.linear_seconds_per_1k_tokens,
            PrefillCostModel::default().linear_seconds_per_1k_tokens
        );
        assert_eq!(partial.decode_throughput_model.fixed_step_seconds, 0.25);
        assert_eq!(
            partial
                .decode_throughput_model
                .context_step_seconds_per_token,
            DecodeThroughputModel::default().context_step_seconds_per_token
        );
        assert_eq!(
            partial.defaulted_calibration_fields(),
            vec![
                "prefill_cost_model.intercept_seconds",
                "prefill_cost_model.linear_seconds_per_1k_tokens",
                "prefill_cost_model.quadratic_seconds_per_1k_tokens_squared",
                "decode_throughput_model.batch_step_seconds_per_request",
                "decode_throughput_model.context_step_seconds_per_token",
            ]
        );
        assert!(config.defaulted_calibration_fields().is_empty());

        let omitted: ProgramSchedulingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(omitted.defaulted_calibration_fields().len(), 7);
        assert_eq!(
            serde_json::to_value(&omitted).unwrap()["prefill_cost_model"]["intercept_seconds"],
            PrefillCostModel::default().intercept_seconds
        );
        let explicit_defaults: ProgramSchedulingConfig =
            serde_json::from_value(serde_json::to_value(&omitted).unwrap()).unwrap();
        assert!(explicit_defaults.defaulted_calibration_fields().is_empty());
        assert_eq!(explicit_defaults, omitted);
    }

    // ============= RoutingMode Tests =============

    #[test]
    fn test_routing_mode_is_pd_mode() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        assert!(!regular.is_pd_mode());

        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        assert!(pd.is_pd_mode());
    }

    #[test]
    fn test_routing_mode_worker_count() {
        let regular = RoutingMode::Regular {
            worker_urls: vec![
                "http://worker1".to_string(),
                "http://worker2".to_string(),
                "http://worker3".to_string(),
            ],
        };
        assert_eq!(regular.worker_count(), 3);

        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![
                ("http://prefill1".to_string(), Some(8001)),
                ("http://prefill2".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1".to_string(),
                "http://decode2".to_string(),
                "http://decode3".to_string(),
            ],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        assert_eq!(pd.worker_count(), 5);

        let empty_regular = RoutingMode::Regular {
            worker_urls: vec![],
        };
        assert_eq!(empty_regular.worker_count(), 0);
    }

    #[test]
    fn test_routing_mode_serialization() {
        // Test Regular mode
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        let json = serde_json::to_string(&regular).unwrap();
        assert!(json.contains("\"type\":\"regular\""));
        assert!(json.contains("\"worker_urls\""));

        // Test VllmPrefillDecode mode
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        let json = serde_json::to_string(&pd).unwrap();
        assert!(json.contains("\"type\":\"vllm_prefill_decode\""));
        assert!(json.contains("\"prefill_urls\""));
        assert!(json.contains("\"decode_urls\""));
    }

    // ============= PolicyConfig Tests =============

    #[test]
    fn test_policy_config_name() {
        assert_eq!(PolicyConfig::Random.name(), "random");
        assert_eq!(PolicyConfig::RoundRobin.name(), "round_robin");

        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.8,
            balance_abs_threshold: 10,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 1000,
        };
        assert_eq!(cache_aware.name(), "cache_aware");

        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        };
        assert_eq!(power_of_two.name(), "power_of_two");
    }

    #[test]
    fn test_policy_config_serialization() {
        // Test Random
        let random = PolicyConfig::Random;
        let json = serde_json::to_string(&random).unwrap();
        assert_eq!(json, r#"{"type":"random"}"#);

        // Test CacheAware with all parameters
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.8,
            balance_abs_threshold: 10,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 1000,
        };
        let json = serde_json::to_string(&cache_aware).unwrap();
        assert!(json.contains("\"type\":\"cache_aware\""));
        assert!(json.contains("\"cache_threshold\":0.8"));
        assert!(json.contains("\"balance_abs_threshold\":10"));

        // Test PowerOfTwo
        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        };
        let json = serde_json::to_string(&power_of_two).unwrap();
        assert!(json.contains("\"type\":\"power_of_two\""));
        assert!(json.contains("\"load_check_interval_secs\":60"));
    }

    #[test]
    fn test_cache_aware_parameters() {
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.75,
            balance_abs_threshold: 20,
            balance_rel_threshold: 2.0,
            eviction_interval_secs: 600,
            max_tree_size: 5000,
        };

        match cache_aware {
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                assert!((cache_threshold - 0.75).abs() < 0.0001);
                assert_eq!(balance_abs_threshold, 20);
                assert!((balance_rel_threshold - 2.0).abs() < 0.0001);
                assert_eq!(eviction_interval_secs, 600);
                assert_eq!(max_tree_size, 5000);
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_power_of_two_parameters() {
        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 120,
        };

        match power_of_two {
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs,
            } => {
                assert_eq!(load_check_interval_secs, 120);
            }
            _ => panic!("Expected PowerOfTwo"),
        }
    }

    // ============= DiscoveryConfig Tests =============

    #[test]
    fn test_discovery_config_default() {
        let config = DiscoveryConfig::default();

        assert!(!config.enabled);
        assert!(config.namespace.is_none());
        assert_eq!(config.port, 8000);
        assert_eq!(config.check_interval_secs, 120);
        assert!(config.selector.is_empty());
        assert!(config.prefill_selector.is_empty());
        assert!(config.decode_selector.is_empty());
        assert_eq!(config.bootstrap_port_annotation, "vllm.ai/bootstrap-port");
    }

    #[test]
    fn test_discovery_config_with_selectors() {
        let mut selector = HashMap::new();
        selector.insert("app".to_string(), "vllm".to_string());
        selector.insert("role".to_string(), "worker".to_string());

        let config = DiscoveryConfig {
            enabled: true,
            namespace: Some("default".to_string()),
            port: 9000,
            check_interval_secs: 30,
            selector: selector.clone(),
            prefill_selector: selector.clone(),
            decode_selector: selector.clone(),
            bootstrap_port_annotation: "custom.io/port".to_string(),
        };

        assert!(config.enabled);
        assert_eq!(config.namespace, Some("default".to_string()));
        assert_eq!(config.port, 9000);
        assert_eq!(config.selector.len(), 2);
        assert_eq!(config.selector.get("app"), Some(&"vllm".to_string()));
    }

    #[test]
    fn test_discovery_config_namespace() {
        // Test None namespace (all namespaces)
        let config = DiscoveryConfig {
            namespace: None,
            ..Default::default()
        };
        assert!(config.namespace.is_none());

        // Test specific namespace
        let config = DiscoveryConfig {
            namespace: Some("production".to_string()),
            ..Default::default()
        };
        assert_eq!(config.namespace, Some("production".to_string()));
    }

    // ============= MetricsConfig Tests =============

    #[test]
    fn test_metrics_config_default() {
        let config = MetricsConfig::default();

        assert_eq!(config.port, 29000);
        assert_eq!(config.host, "127.0.0.1");
        let legacy: MetricsConfig =
            serde_json::from_str(r#"{"host":"127.0.0.1","port":29000}"#).unwrap();
        assert_eq!(legacy.worker_metric_label, WorkerMetricLabel::Slot);
    }

    #[test]
    fn test_metrics_config_custom() {
        let config = MetricsConfig {
            port: 9090,
            host: "0.0.0.0".to_string(),
            ..Default::default()
        };

        assert_eq!(config.port, 9090);
        assert_eq!(config.host, "0.0.0.0");
    }

    // ============= RouterConfig Utility Methods Tests =============

    #[test]
    fn test_mode_type() {
        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec![],
            },
            ..Default::default()
        };
        assert_eq!(config.mode_type(), "regular");

        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            ..Default::default()
        };
        assert_eq!(config.mode_type(), "vllm_prefill_decode");
    }

    #[test]
    fn test_has_service_discovery() {
        let config = RouterConfig::default();
        assert!(!config.has_service_discovery());

        let config = RouterConfig {
            discovery: Some(DiscoveryConfig {
                enabled: false,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(!config.has_service_discovery());

        let config = RouterConfig {
            discovery: Some(DiscoveryConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(config.has_service_discovery());
    }

    #[test]
    fn test_has_metrics() {
        let config = RouterConfig::default();
        assert!(!config.has_metrics());

        let config = RouterConfig {
            metrics: Some(MetricsConfig::default()),
            ..Default::default()
        };
        assert!(config.has_metrics());
    }

    // ============= Edge Cases =============

    #[test]
    fn test_large_worker_lists() {
        let large_urls: Vec<String> = (0..1000).map(|i| format!("http://worker{}", i)).collect();

        let mode = RoutingMode::Regular {
            worker_urls: large_urls.clone(),
        };

        assert_eq!(mode.worker_count(), 1000);

        // Test serialization with large list
        let config = RouterConfig {
            mode,
            ..Default::default()
        };

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 1000);
            }
            _ => panic!("Expected Regular mode"),
        }
    }

    #[test]
    fn test_unicode_in_config() {
        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec!["http://работник1".to_string(), "http://工作者2".to_string()],
            },
            log_dir: Some("/日志/目录".to_string()),
            ..Default::default()
        };

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls[0], "http://работник1");
                assert_eq!(worker_urls[1], "http://工作者2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert_eq!(deserialized.log_dir, Some("/日志/目录".to_string()));
    }

    #[test]
    fn test_empty_string_fields() {
        let config = RouterConfig {
            host: "".to_string(),
            log_dir: Some("".to_string()),
            log_level: Some("".to_string()),
            ..Default::default()
        };

        assert_eq!(config.host, "");
        assert_eq!(config.log_dir, Some("".to_string()));
        assert_eq!(config.log_level, Some("".to_string()));
    }

    // ============= Complex Configuration Tests =============

    #[test]
    fn test_full_pd_mode_config() {
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![
                    ("http://prefill1:8000".to_string(), Some(8001)),
                    ("http://prefill2:8000".to_string(), None),
                ],
                decode_urls: vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            pd_kv_event_sources: Default::default(),
            pd_worker_pairs: Default::default(),
            kv_event_strict_recovery: false,
            mooncake_store_events: None,
            policy: PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 30,
            },
            prefill_policy: None,
            decode_policy: None,
            host: "0.0.0.0".to_string(),
            port: 3000,
            max_payload_size: 1048576,
            request_timeout_secs: 120,
            sse_forward_stall_timeout_secs: DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            worker_startup_timeout_secs: 60,
            worker_startup_check_interval_secs: 5,
            intra_node_data_parallel_size: 1,
            api_key: None,
            allow_plaintext_grpc_worker_auth: false,
            api_key_validation_urls: vec![],
            discovery: Some(DiscoveryConfig {
                enabled: true,
                namespace: Some("vllm".to_string()),
                ..Default::default()
            }),
            metrics: Some(MetricsConfig {
                port: 9090,
                host: "0.0.0.0".to_string(),
                ..Default::default()
            }),
            log_dir: Some("/var/log/vllm".to_string()),
            log_level: Some("info".to_string()),
            request_id_headers: None,
            max_concurrent_requests: 64,
            cors_allowed_origins: vec![],
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            session_affinity: SessionAffinityMode::Off,
            session_affinity_ttl_secs: default_session_affinity_ttl_secs(),
            prefill_session_affinity: None,
            decode_session_affinity: None,
            prefill_session_affinity_ttl_secs: None,
            decode_session_affinity_ttl_secs: None,
            prefix_preparation_timeout_ms: DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
            health_check: HealthCheckConfig::default(),
            enable_igw: false,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            connection_mode: ConnectionMode::Http,
            history_backend: default_history_backend(),
            enable_profiling: false,
            profile_timeout_secs: default_profile_timeout_secs(),
            epd: None,
            kv_connector: KvConnector::default(),
            program_scheduling: None,
        };

        assert!(config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 4);
        assert_eq!(config.policy.name(), "power_of_two");
        assert!(config.has_service_discovery());
        assert!(config.has_metrics());
    }

    #[test]
    fn test_full_regular_mode_config() {
        let mut selector = HashMap::new();
        selector.insert("app".to_string(), "vllm".to_string());

        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                    "http://worker3:8000".to_string(),
                ],
            },
            pd_kv_event_sources: Default::default(),
            pd_worker_pairs: Default::default(),
            kv_event_strict_recovery: false,
            mooncake_store_events: None,
            policy: PolicyConfig::CacheAware {
                cache_threshold: 0.9,
                balance_abs_threshold: 5,
                balance_rel_threshold: 1.2,
                eviction_interval_secs: 600,
                max_tree_size: 10000,
            },
            prefill_policy: None,
            decode_policy: None,
            host: "0.0.0.0".to_string(),
            port: 3001,
            max_payload_size: 536870912,
            request_timeout_secs: 300,
            sse_forward_stall_timeout_secs: DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            worker_startup_timeout_secs: 180,
            worker_startup_check_interval_secs: 15,
            intra_node_data_parallel_size: 1,
            api_key: None,
            allow_plaintext_grpc_worker_auth: false,
            api_key_validation_urls: vec![],
            discovery: Some(DiscoveryConfig {
                enabled: true,
                namespace: None,
                port: 8080,
                check_interval_secs: 45,
                selector,
                ..Default::default()
            }),
            metrics: Some(MetricsConfig::default()),
            log_dir: None,
            log_level: Some("debug".to_string()),
            request_id_headers: None,
            max_concurrent_requests: 64,
            cors_allowed_origins: vec![],
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            session_affinity: SessionAffinityMode::Off,
            session_affinity_ttl_secs: default_session_affinity_ttl_secs(),
            prefill_session_affinity: None,
            decode_session_affinity: None,
            prefill_session_affinity_ttl_secs: None,
            decode_session_affinity_ttl_secs: None,
            prefix_preparation_timeout_ms: DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
            health_check: HealthCheckConfig::default(),
            enable_igw: false,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            connection_mode: ConnectionMode::Http,
            history_backend: default_history_backend(),
            enable_profiling: false,
            profile_timeout_secs: default_profile_timeout_secs(),
            epd: None,
            kv_connector: KvConnector::default(),
            program_scheduling: None,
        };

        assert!(!config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 3);
        assert_eq!(config.policy.name(), "cache_aware");
        assert!(config.has_service_discovery());
        assert!(config.has_metrics());
    }

    #[test]
    fn test_config_with_all_options() {
        let mut selectors = HashMap::new();
        selectors.insert("env".to_string(), "prod".to_string());
        selectors.insert("version".to_string(), "v1".to_string());

        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec!["http://worker1".to_string()],
            },
            pd_kv_event_sources: Default::default(),
            pd_worker_pairs: Default::default(),
            kv_event_strict_recovery: false,
            mooncake_store_events: None,
            policy: PolicyConfig::RoundRobin,
            prefill_policy: None,
            decode_policy: None,
            host: "::1".to_string(), // IPv6
            port: 8888,
            max_payload_size: 1024 * 1024 * 512, // 512MB
            request_timeout_secs: 900,
            sse_forward_stall_timeout_secs: DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            worker_startup_timeout_secs: 600,
            worker_startup_check_interval_secs: 20,
            intra_node_data_parallel_size: 1,
            api_key: None,
            allow_plaintext_grpc_worker_auth: false,
            api_key_validation_urls: vec![],
            discovery: Some(DiscoveryConfig {
                enabled: true,
                namespace: Some("production".to_string()),
                port: 8443,
                check_interval_secs: 120,
                selector: selectors.clone(),
                prefill_selector: selectors.clone(),
                decode_selector: selectors,
                bootstrap_port_annotation: "mycompany.io/bootstrap".to_string(),
            }),
            metrics: Some(MetricsConfig {
                port: 9999,
                host: "::".to_string(), // IPv6 any
                ..Default::default()
            }),
            log_dir: Some("/opt/logs/vllm".to_string()),
            log_level: Some("trace".to_string()),
            request_id_headers: None,
            max_concurrent_requests: 64,
            cors_allowed_origins: vec![],
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            session_affinity: SessionAffinityMode::Off,
            session_affinity_ttl_secs: default_session_affinity_ttl_secs(),
            prefill_session_affinity: None,
            decode_session_affinity: None,
            prefill_session_affinity_ttl_secs: None,
            decode_session_affinity_ttl_secs: None,
            prefix_preparation_timeout_ms: DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
            health_check: HealthCheckConfig::default(),
            enable_igw: false,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            connection_mode: ConnectionMode::Http,
            history_backend: default_history_backend(),
            enable_profiling: false,
            profile_timeout_secs: default_profile_timeout_secs(),
            epd: None,
            kv_connector: KvConnector::default(),
            program_scheduling: None,
        };

        assert!(config.has_service_discovery());
        assert!(config.has_metrics());
        assert_eq!(config.mode_type(), "regular");

        // Test round-trip serialization
        let json = serde_json::to_string_pretty(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.host, "::1");
        assert_eq!(deserialized.port, 8888);
        assert_eq!(
            deserialized.discovery.unwrap().namespace,
            Some("production".to_string())
        );
    }

    // ============= Policy Fallback Tests =============

    #[test]
    fn test_pd_policy_fallback_both_specified() {
        // When both prefill and decode policies are specified, they should be used
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            }),
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            }),
            discovery_address: None,
        };

        let main_policy = PolicyConfig::Random;

        // Both specific policies should be used
        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {} // Success
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {} // Success
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_prefill() {
        // When only prefill is overridden, decode inherits the main policy.
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            }),
            decode_policy: None,
            discovery_address: None,
        };

        let main_policy = PolicyConfig::Random;

        // Prefill should use specific policy
        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {} // Success
            _ => panic!("Expected CacheAware for prefill"),
        }

        // Decode inherits the main policy when no decode override is set.
        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::Random => {}
            _ => panic!("Expected decode to inherit the main policy"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_decode() {
        // When only decode policy is specified, prefill should use main policy
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            }),
            discovery_address: None,
        };

        let main_policy = PolicyConfig::Random;

        // Prefill should fall back to main policy
        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::Random => {} // Success
            _ => panic!("Expected Random for prefill"),
        }

        // Decode should use specific policy
        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {} // Success
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_none_specified() {
        // When no specific policies are specified, both should use main policy
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };

        let main_policy = PolicyConfig::CacheAware {
            cache_threshold: 0.7,
            balance_abs_threshold: 20,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 2000,
        };

        // Both stages inherit the main policy.
        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for decode"),
        }
    }

    #[test]
    fn test_regular_mode_policy_fallback() {
        // For regular mode, the helper methods should just return the main policy
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };

        let main_policy = PolicyConfig::RoundRobin;

        // Both methods should return main policy for regular mode
        match regular.get_prefill_policy(&main_policy) {
            PolicyConfig::RoundRobin => {} // Success
            _ => panic!("Expected RoundRobin for regular mode"),
        }

        match regular.get_decode_policy(&main_policy) {
            PolicyConfig::RoundRobin => {} // Success
            _ => panic!("Expected RoundRobin for regular mode"),
        }
    }

    #[test]
    fn peer_fetch_is_off_by_default_and_round_trips() {
        let policy: PolicyConfig = serde_json::from_str(r#"{"type":"kv_aware"}"#).unwrap();
        let PolicyConfig::KvAware { peer_fetch, .. } = &policy else {
            panic!("expected kv_aware");
        };
        assert!(peer_fetch.is_none());
        // No block is emitted when absent, so old and new configs match.
        assert!(!serde_json::to_string(&policy)
            .unwrap()
            .contains("peer_fetch"));

        let defaults: PeerFetchConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(defaults, PeerFetchConfig::default());
        assert_eq!(defaults.mode, PeerFetchMode::Off);
        assert!(defaults.cost_constants_valid());

        let json = r#"{"type":"kv_aware","peer_fetch":{"mode":"shadow","min_prefix_blocks":8,
            "margin":0.5,"capabilities":{"http://a":{"connector":"nixl",
            "connector_version":"1","layout_fingerprint":"fp"}}}}"#;
        let parsed: PolicyConfig = serde_json::from_str(json).unwrap();
        let again: PolicyConfig =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        for config in [parsed, again] {
            let PolicyConfig::KvAware { peer_fetch, .. } = config else {
                panic!("expected kv_aware");
            };
            let block = peer_fetch.unwrap();
            assert_eq!(block.mode, PeerFetchMode::Shadow);
            assert_eq!((block.min_prefix_blocks, block.margin), (8, 0.5));
            assert_eq!(block.capabilities["http://a"].layout_fingerprint, "fp");
        }

        assert!(serde_json::from_str::<PeerFetchConfig>(r#"{"mode":"shadow","typo":1}"#).is_err());
        assert!(serde_json::from_str::<PeerFetchConfig>(r#"{"mode":"loud"}"#).is_err());
    }
}
