use crate::kv_index::observation::route_outcome;
use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::LazyLock;
use std::time::Duration;

const TOKEN_BUCKETS: &[f64] = &[
    0.0,
    128.0,
    256.0,
    512.0,
    1_024.0,
    2_048.0,
    4_096.0,
    8_192.0,
    16_384.0,
    32_768.0,
    65_536.0,
    131_072.0,
    262_144.0,
    524_288.0,
    1_048_576.0,
];

/// Metadata reused with the cached per-worker gauge key.
static WORKER_LOAD_METADATA: LazyLock<metrics::Metadata<'static>> =
    LazyLock::new(|| metrics::Metadata::new("vllm_router_worker_load", metrics::Level::INFO, None));

#[derive(Debug, Clone)]
pub struct PrometheusConfig {
    pub port: u16,
    pub host: String,
}

impl Default for PrometheusConfig {
    fn default() -> Self {
        Self {
            port: 29000,
            host: "0.0.0.0".to_string(),
        }
    }
}

pub fn init_metrics() {
    describe_gauge!(
        "vllm_router_mooncake_pools",
        "Mooncake Store pools with observed object coverage"
    );
    describe_gauge!(
        "vllm_router_mooncake_chunks",
        "Tracked Mooncake Store chunks"
    );
    describe_gauge!(
        "vllm_router_mooncake_last_gap_timestamp_seconds",
        "Unix time of the last Mooncake event sequence gap"
    );
    describe_counter!(
        "vllm_router_mooncake_events_total",
        "Mooncake Store event and stream errors by result"
    );
    // Request metrics
    describe_counter!(
        "vllm_router_requests_total",
        "Total number of requests by route and method"
    );
    describe_histogram!(
        "vllm_router_request_duration_seconds",
        "Request duration in seconds by route"
    );
    describe_counter!(
        "vllm_router_request_errors_total",
        "Total number of request errors by route and error type"
    );
    describe_counter!(
        "vllm_router_retries_total",
        "Total number of request retries by route"
    );
    describe_histogram!(
        "vllm_router_retry_backoff_duration_seconds",
        "Backoff duration in seconds by attempt index"
    );
    describe_counter!(
        "vllm_router_retries_exhausted_total",
        "Total number of requests that exhausted retries by route"
    );

    describe_counter!(
        "vllm_router_sse_forward_stops_total",
        "Downstream SSE forwarding stops by route and reason (client_gone/stall_timeout)"
    );

    // Circuit breaker metrics
    describe_gauge!(
        "vllm_router_cb_state",
        "Circuit breaker state per worker (0=closed, 1=open, 2=half_open)"
    );
    describe_counter!(
        "vllm_router_cb_state_transitions_total",
        "Total number of circuit breaker state transitions by worker"
    );
    describe_counter!(
        "vllm_router_cb_outcomes_total",
        "Total number of circuit breaker outcomes by worker and outcome type (success/failure)"
    );

    describe_counter!(
        "vllm_router_worker_canary_total",
        "One-token generation checks of idle HTTP workers by result"
    );
    describe_gauge!(
        "vllm_router_worker_idle_seconds",
        "Longest Router-observed idle duration among workers eligible for generation checks, in seconds"
    );
    // Worker metrics
    describe_gauge!(
        "vllm_router_active_workers",
        "Number of currently active workers"
    );
    describe_gauge!(
        "vllm_router_worker_health",
        "Worker health status (1=healthy, 0=unhealthy)"
    );
    describe_gauge!(
        "vllm_router_worker_load",
        "Current worker load; registered slots are listed by /list_workers"
    );
    describe_counter!(
        "vllm_router_unbound_worker_events_total",
        "Policy decisions and breaker outcomes from workers without a registry or discovery binding"
    );
    describe_counter!(
        "vllm_router_worker_inference_probe_total",
        "Observational one-token inference probes by worker and result \
         (result=fresh_traffic means the sweep was skipped because the worker \
         served a real generation within the interval). These probes never \
         affect routing health"
    );
    describe_gauge!(
        "vllm_router_worker_inference_ok",
        "Last observational inference probe result per worker (1=completed a generation or was \
         skipped as fresh_traffic, 0=failed)"
    );
    // Freshness signal for removed workers: the Prometheus side should alert
    // on `vllm_router_worker_inference_ok == 0` qualified by a recency window
    // on this gauge (e.g. `AND on(worker) vllm_router_worker_inference_last_probe_ts > time() - 5*interval`).
    // A worker dropped from the registry (e.g. service discovery replaced a
    // failed pod) stops being swept — and `retire_inference_probe` explicitly
    // zeroes this gauge on removal — so the alert stops firing on the orphaned
    // 0-value series.
    describe_gauge!(
        "vllm_router_worker_inference_last_probe_ts",
        "Unix timestamp (seconds) of the last probe or fresh traffic report. \
         Zero when the worker is removed or replaced"
    );
    describe_histogram!(
        "vllm_router_worker_inference_probe_latency_ms",
        "Latency of observational one-token inference probes in milliseconds"
    );
    describe_counter!(
        "vllm_router_processed_requests_total",
        "Total requests processed by each worker"
    );

    // Policy metrics
    describe_counter!(
        "vllm_router_history_decisions_total",
        "Advisory history eligibility and refinement reasons, separate from routing decisions"
    );
    describe_counter!(
        "vllm_router_kv_routing_inputs_total",
        "KV-aware token preparation by transport and result"
    );
    describe_counter!(
        "vllm_router_kv_placement_lookups_total",
        "KV-aware placement lookups and reasons for skipping them"
    );
    describe_counter!(
        "vllm_router_kv_events_total",
        "Indexed KV events by event type and admission outcome"
    );
    describe_counter!(
        "vllm_router_kv_batch_rejections_total",
        "KV batches rejected before event admission by reason"
    );
    describe_counter!(
        "vllm_router_kv_index_requests_total",
        "Completed index lookups by result, counting a shared miss once"
    );
    describe_histogram!(
        "vllm_router_kv_index_request_duration_seconds",
        "Time spent on completed placement lookups or shared prefix probes that require per-rank lookups, in seconds"
    );
    describe_counter!(
        "vllm_router_kv_event_warnings_total",
        "KV event ingestion warnings by bounded kind"
    );
    describe_gauge!("vllm_router_kv_source_last_event_age_seconds", "Seconds since Router read the last matching live KV frame, or since the subscriber started; NaN for inactive slots");
    describe_gauge!("vllm_router_kv_source_state", "Sampled recovery state of an indexed worker/rank subscription; 1 for its current state, 0 for inactive states and retired slots");
    describe_counter!(
        "vllm_router_kv_source_recovery_events_total",
        "KV event source recovery events by mode and reason"
    );
    describe_counter!(
        "vllm_router_kv_replay_outcomes_total",
        "KV event replay attempts aggregated by outcome"
    );
    route_outcome::describe_metrics();
    describe_counter!(
        "vllm_router_policy_decisions_total",
        "Total routing policy decisions by policy and worker"
    );
    describe_counter!(
        "vllm_router_prefix_routing_decisions_total",
        "Prefix routing decisions by policy, stage and outcome"
    );
    describe_counter!("vllm_router_cache_hits_total", "Total cache hits");
    describe_counter!("vllm_router_cache_misses_total", "Total cache misses");
    describe_gauge!(
        "vllm_router_tree_size",
        "Current tree size for cache-aware routing"
    );
    describe_counter!(
        "vllm_router_load_balancing_events_total",
        "Total load balancing trigger events"
    );
    describe_gauge!("vllm_router_max_load", "Maximum worker load");
    describe_gauge!("vllm_router_min_load", "Minimum worker load");

    describe_gauge!(
        "vllm_router_agent_aware_rank_queue_size",
        "Queued Programs attributed to each Program-scheduling target"
    );
    describe_gauge!(
        "vllm_router_agent_aware_rank_active_programs",
        "Active Programs on each Program-scheduling target"
    );
    describe_counter!(
        "vllm_router_agent_aware_transitions_total",
        "Committed Program scheduling transitions by target and reason"
    );
    describe_histogram!(
        "vllm_router_agent_aware_queue_wait_seconds",
        "Time retained in the Program RequestPool before dispatch"
    );
    describe_gauge!(
        "vllm_router_agent_aware_fitted_ttl_seconds",
        "Representative fitted acting TTL by target"
    );
    describe_gauge!(
        "vllm_router_agent_aware_context_growth_tokens",
        "Rolling mean Program context growth by target"
    );
    describe_gauge!(
        "vllm_router_agent_aware_rolling_samples",
        "Retained Program-scheduling samples by target and window"
    );
    describe_gauge!(
        "vllm_router_agent_aware_token_estimate_coefficient",
        "Current prompt tokens-per-byte coefficient by model pool and endpoint"
    );
    describe_counter!(
        "vllm_router_agent_aware_token_estimate_feedback_total",
        "Prompt-token estimator feedback outcomes"
    );
    describe_histogram!(
        "vllm_router_agent_aware_cache_miss_impact_seconds",
        "Estimated cache-miss recovery impact for completed Program requests"
    );
    describe_gauge!(
        "vllm_router_agent_aware_cache_miss_impact_rolling_mean_seconds",
        "Rolling mean cache-miss recovery impact by Program-scheduling target"
    );
    describe_gauge!(
        "vllm_router_agent_aware_capacity_observation_fresh",
        "Whether backend capacity accounting is fresh and usable by target"
    );
    describe_histogram!(
        "vllm_router_agent_aware_request_interval_seconds",
        "Program request intervals used by the Progress-TTL fit"
    );
    describe_histogram!(
        "vllm_router_agent_aware_armed_ttl_seconds",
        "Final acting TTL armed after a Program request"
    );
    describe_histogram!(
        "vllm_router_agent_aware_shared_prefix_observed_tokens",
        "Explicit cached-token observation used to refresh a Program shared prefix"
    );
    for (name, description) in [
        (
            "vllm_router_agent_aware_admission_used_tokens",
            "Managed target tokens before Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_required_tokens",
            "Candidate tokens required by a committed Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_growth_reserve_tokens",
            "Growth reserve included in a committed Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_capacity_pressure_ratio",
            "Managed capacity pressure before Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_projected_pressure_ratio",
            "Projected capacity pressure after Program admission and growth reserve",
        ),
        (
            "vllm_router_agent_aware_admission_backend_kv_usage_ratio",
            "Backend KV usage observed at Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_backend_running_requests",
            "Backend running requests observed at Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_backend_waiting_requests",
            "Backend waiting requests observed at Program admission",
        ),
        (
            "vllm_router_agent_aware_admission_capacity_observation_age_seconds",
            "Age of the backend capacity observation at Program admission",
        ),
    ] {
        describe_histogram!(name, description);
    }

    describe_counter!(
        "vllm_router_agent_aware_context_token_facts_total",
        "Applied Program context-token fact sources by model pool and endpoint"
    );
    describe_histogram!(
        "vllm_router_agent_aware_context_token_fact_tokens",
        "Applied Program context-token counts by fact source"
    );
    describe_counter!(
        "vllm_router_agent_aware_context_token_fallbacks_total",
        "Prepared context-token facts not applied, by fallback reason"
    );
    describe_counter!(
        "vllm_router_agent_aware_context_token_shadow_total",
        "Admission counterfactuals recorded by shadow token-count mode"
    );
    describe_histogram!(
        "vllm_router_agent_aware_context_token_observation_delta_ratio",
        "Relative difference between prepared and Engine-observed prompt tokens"
    );
    describe_counter!(
        "vllm_router_agent_aware_context_token_revocations_total",
        "Tokenizer fingerprints revoked after an Engine disagreement"
    );
    describe_gauge!(
        "vllm_router_agent_aware_context_token_revoked_fingerprints",
        "Fingerprints currently revoked in the bounded scheduler map"
    );
    describe_gauge!(
        "vllm_router_agent_aware_context_token_pool_saturated",
        "Whether exact token facts are saturated off for a model pool"
    );
    describe_counter!(
        "vllm_router_agent_aware_context_token_unobserved_total",
        "Prepared facts settled without an Engine prompt count to reconcile"
    );
    describe_gauge!(
        "vllm_router_agent_aware_context_token_usage_unavailable",
        "Whether optional token facts were disabled after missing Engine usage"
    );
    describe_counter!(
        "vllm_router_agent_aware_usage_filter_errors_total",
        "Injected-usage streams rejected for oversized lines or unsupported encoding"
    );
    describe_gauge!(
        "vllm_router_agent_aware_context_token_mode",
        "Active Program context-token count mode (1 for the selected mode)"
    );
    describe_histogram!(
        "vllm_router_agent_aware_token_prepare_seconds",
        "Router-side text tokenization time for prepared exact facts"
    );
    describe_counter!(
        "vllm_router_agent_aware_token_prepare_failures_total",
        "Prepared exact facts skipped because Router-side text preparation failed"
    );

    // PD-specific metrics
    describe_counter!(
        "vllm_router_pd_requests_total",
        "Total PD requests by route"
    );
    describe_counter!(
        "vllm_router_pd_prefill_requests_total",
        "Total prefill requests per worker"
    );
    describe_counter!(
        "vllm_router_pd_decode_requests_total",
        "Total decode requests per worker"
    );
    describe_counter!(
        "vllm_router_pd_errors_total",
        "Total PD errors by error type"
    );
    describe_counter!(
        "vllm_router_pd_prefill_errors_total",
        "Total prefill server errors"
    );
    describe_counter!(
        "vllm_router_pd_decode_errors_total",
        "Total decode server errors"
    );
    describe_counter!(
        "vllm_router_pd_stream_errors_total",
        "Total streaming errors per worker"
    );
    describe_histogram!(
        "vllm_router_pd_request_duration_seconds",
        "PD request duration by route"
    );
    for (name, help) in [
        (
            "vllm_router_pd_prefill_decisions_total",
            "Prefill routing decisions by fallback reason",
        ),
        (
            "vllm_router_pd_credited_prefix_tokens_total",
            "Prefix tokens credited by Prefill routing",
        ),
        (
            "vllm_router_pd_affinity_decisions_total",
            "P/D affinity decisions by stage and outcome",
        ),
        (
            "vllm_router_pd_decode_commit_total",
            "Decode commitment outcomes after Prefill",
        ),
    ] {
        describe_counter!(name, help);
    }
    describe_histogram!(
        "vllm_router_pd_new_prefill_tokens",
        "Uncached prompt tokens estimated at Prefill admission"
    );

    describe_counter!(
        "vllm_router_pd_phase_errors_total",
        "Returned P/D failures by phase and fixed error category"
    );
    // Service discovery metrics
    describe_counter!(
        "vllm_router_discovery_updates_total",
        "Total service discovery update events"
    );
    describe_gauge!(
        "vllm_router_discovery_workers_added",
        "Number of workers added in last discovery update"
    );
    describe_gauge!(
        "vllm_router_discovery_workers_removed",
        "Number of workers removed in last discovery update"
    );

    // Generate request specific metrics
    describe_histogram!(
        "vllm_router_generate_duration_seconds",
        "Generate request duration"
    );

    // Embedding request specific metrics
    describe_counter!("vllm_router_embeddings_total", "Total embedding requests");
    describe_histogram!(
        "vllm_router_embeddings_duration_seconds",
        "Embedding request duration"
    );
    describe_counter!(
        "vllm_router_embeddings_errors_total",
        "Embedding request errors"
    );
    describe_gauge!("vllm_router_embeddings_queue_size", "Embedding queue size");

    // Running requests gauge for cache-aware policy
    describe_gauge!(
        "vllm_router_running_requests",
        "Number of running requests per worker"
    );

    // Tokenizer metrics
    describe_histogram!(
        "vllm_tokenizer_encode_duration_seconds",
        "Time to encode text to tokens"
    );
    describe_histogram!(
        "vllm_tokenizer_decode_duration_seconds",
        "Time to decode tokens to text"
    );
    describe_histogram!(
        "vllm_tokenizer_encode_batch_duration_seconds",
        "Time to encode a batch of texts"
    );
    describe_counter!(
        "vllm_tokenizer_encode_requests_total",
        "Total number of encode requests by tokenizer type"
    );
    describe_counter!(
        "vllm_tokenizer_decode_requests_total",
        "Total number of decode requests by tokenizer type"
    );
    describe_counter!(
        "vllm_tokenizer_encode_errors_total",
        "Total number of encode errors by error type"
    );
    describe_counter!(
        "vllm_tokenizer_decode_errors_total",
        "Total number of decode errors by error type"
    );
    describe_histogram!(
        "vllm_tokenizer_tokens_per_encode",
        "Number of tokens produced per encode operation"
    );
    describe_histogram!(
        "vllm_tokenizer_chars_per_encode",
        "Number of characters in input text per encode"
    );
    describe_histogram!(
        "vllm_tokenizer_tokens_per_decode",
        "Number of tokens decoded per operation"
    );
    describe_gauge!(
        "vllm_tokenizer_vocab_size",
        "Vocabulary size of the loaded tokenizer"
    );

    // Stop sequence detection metrics
    describe_counter!(
        "vllm_tokenizer_stop_sequences_detected_total",
        "Total stop sequences detected by type"
    );
    describe_counter!(
        "vllm_tokenizer_partial_matches_total",
        "Total partial stop sequence matches (jailed text)"
    );
    describe_histogram!(
        "vllm_tokenizer_stop_detection_duration_seconds",
        "Time to check for stop sequences per token"
    );

    // Streaming decode metrics
    describe_counter!(
        "vllm_tokenizer_stream_tokens_total",
        "Total tokens processed in streaming decode"
    );
    describe_counter!(
        "vllm_tokenizer_stream_incomplete_utf8_total",
        "Total incomplete UTF-8 sequences detected"
    );
    describe_histogram!(
        "vllm_tokenizer_stream_step_duration_seconds",
        "Time per streaming decode step"
    );

    // Factory metrics
    describe_counter!(
        "vllm_tokenizer_factory_loads_total",
        "Total tokenizer loads by file type"
    );
    describe_counter!(
        "vllm_tokenizer_factory_errors_total",
        "Total tokenizer loading errors by type"
    );
    describe_histogram!(
        "vllm_tokenizer_factory_load_duration_seconds",
        "Time to load and initialize tokenizer"
    );

    // Tokenizer encode cache metrics
    describe_counter!(
        "vllm_tokenizer_cache_hits_total",
        "Total tokenizer encode calls served from the exact-match cache"
    );
    describe_counter!(
        "vllm_tokenizer_cache_misses_total",
        "Total tokenizer encode calls that ran the underlying tokenizer"
    );
    describe_counter!(
        "vllm_tokenizer_cache_evictions_total",
        "Total tokenizer cache entries evicted to satisfy the entry or byte budget"
    );
    describe_counter!(
        "vllm_tokenizer_cache_oversized_total",
        "Total tokenizer encode results not cached because they exceeded the per-entry byte limit"
    );
    describe_gauge!(
        "vllm_tokenizer_cache_entries",
        "Current number of entries in the tokenizer encode cache"
    );
    describe_gauge!(
        "vllm_tokenizer_cache_bytes",
        "Estimated bytes retained by the tokenizer encode cache"
    );

    // L1 prefix encoding cache metrics
    describe_counter!(
        "vllm_tokenizer_l1_lookups_total",
        "Total prompts encoded through the L1 cache"
    );
    describe_counter!(
        "vllm_tokenizer_l1_hits_total",
        "Total L1 lookups that reused at least one cached token"
    );
    describe_counter!(
        "vllm_tokenizer_l1_cached_tokens_total",
        "Total prompt tokens taken from the L1 cache"
    );
    describe_counter!(
        "vllm_tokenizer_l1_encoded_tokens_total",
        "Total prompt tokens encoded by the tokenizer on the L1 path"
    );
    describe_counter!(
        "vllm_tokenizer_l1_evictions_total",
        "Total L1 tree nodes evicted to satisfy the byte or node budget"
    );
    describe_counter!(
        "vllm_tokenizer_l1_verify_mismatches_total",
        "Total L1 verify-mode mismatches"
    );
    describe_counter!(
        "vllm_tokenizer_l1_bypasses_total",
        "Total prompts on an L1-enabled model that skipped L1, by reason"
    );
    describe_gauge!(
        "vllm_tokenizer_l1_nodes",
        "Current number of L1 prefix tree nodes"
    );
    describe_gauge!(
        "vllm_tokenizer_l1_bytes",
        "Estimated bytes retained by the L1 cache"
    );
}

pub fn start_prometheus(config: PrometheusConfig) {
    let duration_matcher = Matcher::Suffix(String::from("duration_seconds"));
    let duration_bucket = [
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
        60.0, 90.0, 120.0, 180.0, 240.0,
    ];

    let ip_addr: IpAddr = config
        .host
        .parse()
        .unwrap_or(IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)));
    let socket_addr = SocketAddr::new(ip_addr, config.port);

    let builder = PrometheusBuilder::new()
        .with_http_listener(socket_addr)
        .upkeep_timeout(Duration::from_secs(5 * 60));
    let builder =
        route_outcome::set_token_buckets(set_program_scheduling_buckets(builder), TOKEN_BUCKETS);
    builder
        .set_buckets_for_metric(duration_matcher, &duration_bucket)
        .expect("failed to set duration bucket")
        .install()
        .expect("failed to install Prometheus metrics exporter");
    init_metrics();
}

fn set_program_scheduling_buckets(builder: PrometheusBuilder) -> PrometheusBuilder {
    const CACHE_MISS_SECONDS: &[f64] =
        &[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0];
    const INTERVAL_SECONDS: &[f64] = &[
        0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
    ];
    const ARMED_TTL_SECONDS: &[f64] = &[
        0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
    ];
    const RATIO_BUCKETS: &[f64] = &[0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0];
    const REQUEST_BUCKETS: &[f64] = &[0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];

    let exact = |name: &str| Matcher::Full(name.to_string());
    let set = |builder: PrometheusBuilder, name: &str, buckets: &[f64]| {
        builder
            .set_buckets_for_metric(exact(name), buckets)
            .unwrap_or_else(|error| panic!("failed to set buckets for {name}: {error}"))
    };
    let builder = set(
        builder,
        "vllm_router_agent_aware_cache_miss_impact_seconds",
        CACHE_MISS_SECONDS,
    );
    let builder = set(
        builder,
        "vllm_router_agent_aware_request_interval_seconds",
        INTERVAL_SECONDS,
    );
    let builder = set(
        builder,
        "vllm_router_agent_aware_armed_ttl_seconds",
        ARMED_TTL_SECONDS,
    );
    let mut builder = set(
        builder,
        "vllm_router_agent_aware_shared_prefix_observed_tokens",
        TOKEN_BUCKETS,
    );
    for name in [
        "vllm_router_agent_aware_admission_used_tokens",
        "vllm_router_agent_aware_admission_required_tokens",
        "vllm_router_agent_aware_admission_growth_reserve_tokens",
        "vllm_router_pd_new_prefill_tokens",
    ] {
        builder = set(builder, name, TOKEN_BUCKETS);
    }
    for name in [
        "vllm_router_agent_aware_admission_capacity_pressure_ratio",
        "vllm_router_agent_aware_admission_projected_pressure_ratio",
        "vllm_router_agent_aware_admission_backend_kv_usage_ratio",
    ] {
        builder = set(builder, name, RATIO_BUCKETS);
    }
    for name in [
        "vllm_router_agent_aware_admission_backend_running_requests",
        "vllm_router_agent_aware_admission_backend_waiting_requests",
    ] {
        builder = set(builder, name, REQUEST_BUCKETS);
    }
    set(
        builder,
        "vllm_router_agent_aware_admission_capacity_observation_age_seconds",
        INTERVAL_SECONDS,
    )
}

pub(crate) struct AgentAwareAdmissionMetrics {
    pub(crate) used_tokens: f64,
    pub(crate) required_tokens: f64,
    pub(crate) reserve_tokens: f64,
    pub(crate) capacity_tokens: Option<usize>,
    pub(crate) backend_kv_usage_ratio: Option<f64>,
    pub(crate) backend_running_requests: Option<usize>,
    pub(crate) backend_waiting_requests: Option<usize>,
    pub(crate) observation_age: Option<Duration>,
}

/// Keep each lookup result bound to the current stage's recorder.
#[derive(Default)]
pub(crate) struct PlacementLookups {
    counters: smallvec::SmallVec<[(&'static str, metrics::Counter); 2]>,
}

impl PlacementLookups {
    pub(crate) fn record(&mut self, result: &'static str) {
        self.record_count(result, 1);
    }

    pub(crate) fn record_count(&mut self, result: &'static str, count: u64) {
        if let Some((_, counter)) = self.counters.iter().find(|(label, _)| *label == result) {
            counter.increment(count);
        } else {
            let counter = kv_placement_lookup_counter(result);
            counter.increment(count);
            self.counters.push((result, counter));
        }
    }
}

fn kv_placement_lookup_counter(result: &'static str) -> metrics::Counter {
    counter!("vllm_router_kv_placement_lookups_total", "result" => result)
}

pub struct RouterMetrics;

// Transparent proxy paths can contain request-specific IDs. Only publish the
// inference route names used by the regular and P/D routers.
fn metric_route(path: &str) -> &'static str {
    const ROUTES: &[&str] = &[
        "/generate",
        "/inference/v1/generate",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/rerank",
        "/v1/rerank",
    ];
    ROUTES
        .iter()
        .copied()
        .find(|&route| route == path)
        .unwrap_or("unmatched")
}

pub struct TokenizerMetrics;

// Transparent routing passes through raw paths. Keep this metric's label set
// fixed even when a fallback request uses an arbitrary path.
fn sse_forward_route_label(route: &str) -> &'static str {
    match route {
        "/generate" => "/generate",
        "/inference/v1/generate" => "/inference/v1/generate",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/completions" => "/v1/completions",
        "/v1/responses" => "/v1/responses",
        _ => "other",
    }
}

impl RouterMetrics {
    /// Fixed history phases and reasons; neither a routing-stage denominator nor APC hits.
    pub(crate) fn record_history_decision(phase: &'static str, reason: &'static str) {
        counter!("vllm_router_history_decisions_total", "phase" => phase, "reason" => reason)
            .increment(1);
    }

    /// Separates real prefix decisions, explicit binding, and load fallback.
    pub fn record_prefix_routing_decision(
        policy: &'static str,
        stage: &'static str,
        outcome: &'static str,
    ) {
        counter!("vllm_router_prefix_routing_decisions_total",
            "policy" => policy, "stage" => stage, "outcome" => outcome)
        .increment(1);
    }

    pub fn record_kv_placement_lookup(result: &'static str) {
        kv_placement_lookup_counter(result).increment(1);
    }

    /// Record one executed index lookup. Request-local memo hits reuse its result.
    /// A shared probe that settles a miss counts once, regardless of rank count.
    pub(crate) fn record_kv_index_lookup(hit: bool, duration: Duration) {
        let result = if hit { "hit" } else { "miss" };
        counter!("vllm_router_kv_index_requests_total", "result" => result).increment(1);
        Self::record_kv_index_duration("lookup", duration);
    }

    pub(crate) fn record_kv_index_duration(op: &'static str, duration: Duration) {
        histogram!("vllm_router_kv_index_request_duration_seconds", "op" => op)
            .record(duration.as_secs_f64());
    }

    pub(crate) fn record_kv_event_warning(kind: &'static str, count: u64) {
        counter!("vllm_router_kv_event_warnings_total", "kind" => kind).increment(count);
    }

    pub(crate) fn record_kv_batch_rejection(reason: &'static str) {
        counter!("vllm_router_kv_batch_rejections_total", "reason" => reason).increment(1);
    }

    pub(crate) fn record_kv_events(event_type: &'static str, status: &'static str, count: u64) {
        counter!("vllm_router_kv_events_total", "event_type" => event_type, "status" => status)
            .increment(count);
    }

    pub(crate) fn record_kv_source_recovery(strict: bool, reason: &'static str) {
        counter!("vllm_router_kv_source_recovery_events_total",
            "mode" => if strict { "strict" } else { "compatible" },
            "reason" => reason)
        .increment(1);
    }

    pub fn record_kv_replay_outcome(outcome: &'static str) {
        counter!("vllm_router_kv_replay_outcomes_total",
            "outcome" => outcome)
        .increment(1);
    }

    pub fn record_kv_routing_input(transport: &'static str, result: &'static str) {
        counter!("vllm_router_kv_routing_inputs_total", "transport" => transport, "result" => result).increment(1);
    }

    pub fn record_pd_kv_decision(work: Option<u64>, credit: Option<u64>, fallback: Option<&str>) {
        counter!("vllm_router_pd_prefill_decisions_total",
            "fallback" => fallback.unwrap_or("none").to_owned())
        .increment(1);
        if let Some(work) = work {
            histogram!("vllm_router_pd_new_prefill_tokens").record(work as f64);
        }
        if let Some(credit) = credit {
            counter!("vllm_router_pd_credited_prefix_tokens_total").increment(credit);
        }
    }

    /// Per-stage kv_aware session-affinity outcome: bind / sticky_hit / rebind /
    /// no_session / capacity_bypass.
    pub fn record_pd_affinity_decision(stage: &str, outcome: &str) {
        counter!("vllm_router_pd_affinity_decisions_total",
            "stage" => stage.to_owned(),
            "outcome" => outcome.to_owned())
        .increment(1);
    }

    /// Deferred decode commitment result: same / changed / empty.
    pub fn record_pd_decode_commit(result: &str) {
        counter!("vllm_router_pd_decode_commit_total",
            "result" => result.to_owned())
        .increment(1);
    }

    // Request metrics
    pub fn record_request(route: &str) {
        counter!("vllm_router_requests_total",
            "route" => metric_route(route)
        )
        .increment(1);
    }

    pub fn record_request_duration(route: &str, duration: Duration) {
        histogram!("vllm_router_request_duration_seconds",
            "route" => metric_route(route)
        )
        .record(duration.as_secs_f64());
    }

    pub fn record_request_error(route: &str, error_type: &str) {
        counter!("vllm_router_request_errors_total",
            "route" => metric_route(route),
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub(crate) fn record_sse_forward_stop(route: &str, reason: &'static str) {
        counter!("vllm_router_sse_forward_stops_total",
            "route" => sse_forward_route_label(route),
            "reason" => reason
        )
        .increment(1);
    }

    pub fn record_retry(route: &str) {
        counter!("vllm_router_retries_total",
            "route" => metric_route(route)
        )
        .increment(1);
    }

    pub fn record_retry_backoff_duration(duration: Duration, attempt: u32) {
        histogram!("vllm_router_retry_backoff_duration_seconds",
            "attempt" => attempt.to_string()
        )
        .record(duration.as_secs_f64());
    }

    pub fn record_retries_exhausted(route: &str) {
        counter!("vllm_router_retries_exhausted_total",
            "route" => metric_route(route)
        )
        .increment(1);
    }

    // Worker metrics
    pub fn set_active_workers(count: usize) {
        gauge!("vllm_router_active_workers").set(count as f64);
    }

    pub fn set_worker_health(worker_url: &str, healthy: bool) {
        gauge!("vllm_router_worker_health",
            "worker" => worker_url.to_string()
        )
        .set(if healthy { 1.0 } else { 0.0 });
    }

    pub(crate) fn clear_worker_status(label: &str) {
        let worker = label.to_owned();
        gauge!("vllm_router_worker_health", "worker" => worker.clone()).set(f64::NAN);
        gauge!("vllm_router_cb_state", "worker" => worker).set(f64::NAN);
    }

    /// Record the outcome of an observational inference probe.
    ///
    /// This is a report only: it deliberately does not touch
    /// `vllm_router_worker_health` or any routing state. `reason` is a short
    /// label-safe classifier, not the full error text.
    pub fn record_inference_probe(label: &str, ok: bool, reason: &str, latency_ms: u128) {
        let result = if ok { "ok" } else { reason };
        counter!("vllm_router_worker_inference_probe_total",
            "worker" => label.to_string(),
            "result" => result.to_string()
        )
        .increment(1);
        gauge!("vllm_router_worker_inference_ok",
            "worker" => label.to_string()
        )
        .set(if ok { 1.0 } else { 0.0 });
        stamp_inference_probe_freshness(label);
        if ok {
            histogram!("vllm_router_worker_inference_probe_latency_ms",
                "worker" => label.to_string()
            )
            .record(latency_ms as f64);
        }
    }

    /// Record a sweep that was skipped because the worker is demonstrably
    /// serving real traffic (see [`crate::core::generation_evidence`]).
    ///
    /// This is *not* a silent skip: the worker is reported as ok — its
    /// `vllm_router_worker_inference_ok` is set to `1` and its freshness
    /// timestamp is refreshed exactly as a passing probe would — while the
    /// counter's `result` label records `fresh_traffic` so a real probe result
    /// and a skip stay distinguishable.
    ///
    /// Skipping silently would give `last_probe_ts` a second meaning and could
    /// leave a stale `inference_ok=0` on a worker that failed a probe and then
    /// resumed serving.
    pub fn record_inference_probe_fresh_traffic(label: &str) {
        counter!("vllm_router_worker_inference_probe_total",
            "worker" => label.to_string(),
            "result" => "fresh_traffic"
        )
        .increment(1);
        gauge!("vllm_router_worker_inference_ok",
            "worker" => label.to_string()
        )
        .set(1.0);
        stamp_inference_probe_freshness(label);
    }

    /// Expire the inference-probe freshness signal for a worker that left the
    /// registry.
    ///
    /// `metrics-exporter-prometheus` 0.17 exposes no series-removal API, so an
    /// orphaned `vllm_router_worker_inference_ok == 0` cannot be deleted. It can
    /// be *retired*: zeroing the freshness timestamp takes the series out of
    /// the recency window the documented alert expression qualifies on, so a
    /// failed pod that was replaced stops paging immediately instead of after
    /// the alert's staleness grace period.
    pub fn retire_inference_probe(label: &str) {
        gauge!("vllm_router_worker_inference_last_probe_ts",
            "worker" => label.to_string()
        )
        .set(0.0);
    }

    /// Build a reusable gauge key from the literal `worker` label.
    /// Pass the current decimal slot in slot mode or the worker URL in URL mode.
    /// This helper does not look up slots in a registry.
    pub fn worker_load_key(label: &str) -> metrics::Key {
        metrics::Key::from_parts(
            "vllm_router_worker_load",
            vec![metrics::Label::new("worker", label.to_owned())],
        )
    }

    /// Publish a worker's in-flight load through a cached key.
    pub fn set_worker_load_by_key(key: &metrics::Key, load: usize) {
        metrics::with_recorder(|recorder| {
            recorder
                .register_gauge(key, &WORKER_LOAD_METADATA)
                .set(load as f64);
        });
    }

    /// Publish load using the literal `worker` label (see [`Self::worker_load_key`]).
    pub fn set_worker_load(label: &str, load: usize) {
        Self::set_worker_load_by_key(&Self::worker_load_key(label), load);
    }

    pub(crate) fn record_unbound_worker_event() {
        counter!("vllm_router_unbound_worker_events_total").increment(1);
    }

    /// Count a request using the literal `worker` label (see [`Self::worker_load_key`]).
    pub fn record_processed_request(label: &str) {
        counter!("vllm_router_processed_requests_total",
            "worker" => label.to_owned()
        )
        .increment(1);
    }

    /// Count a decision using the literal `worker` label (see [`Self::worker_load_key`]).
    pub fn record_policy_decision(policy: &str, worker: &str) {
        counter!("vllm_router_policy_decisions_total",
            "policy" => policy.to_string(),
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    pub fn record_cache_hit() {
        counter!("vllm_router_cache_hits_total").increment(1);
    }

    pub fn record_cache_miss() {
        counter!("vllm_router_cache_misses_total").increment(1);
    }

    pub fn set_tree_size(worker: &str, size: usize) {
        gauge!("vllm_router_tree_size",
            "worker" => worker.to_string()
        )
        .set(size as f64);
    }

    pub fn record_load_balancing_event() {
        counter!("vllm_router_load_balancing_events_total").increment(1);
    }

    pub fn set_load_range(max_load: usize, min_load: usize) {
        gauge!("vllm_router_max_load").set(max_load as f64);
        gauge!("vllm_router_min_load").set(min_load as f64);
    }

    pub fn set_agent_aware_rank_state(target: &str, queued: usize, active: usize) {
        gauge!(
            "vllm_router_agent_aware_rank_queue_size",
            "target" => target.to_string()
        )
        .set(queued as f64);
        gauge!(
            "vllm_router_agent_aware_rank_active_programs",
            "target" => target.to_string()
        )
        .set(active as f64);
    }

    pub fn record_agent_aware_transition(target: &str, reason: &'static str) {
        counter!(
            "vllm_router_agent_aware_transitions_total",
            "target" => target.to_string(),
            "reason" => reason
        )
        .increment(1);
    }

    pub fn record_agent_aware_queue_wait(target: &str, duration: Duration) {
        histogram!(
            "vllm_router_agent_aware_queue_wait_seconds",
            "target" => target.to_string()
        )
        .record(duration.as_secs_f64());
    }

    pub fn record_agent_aware_token_estimate_feedback(
        model_pool: &str,
        endpoint: &str,
        observed: bool,
        coefficient: Option<f64>,
    ) {
        counter!(
            "vllm_router_agent_aware_token_estimate_feedback_total",
            "model_pool" => model_pool.to_string(),
            "endpoint" => endpoint.to_string(),
            "outcome" => if observed { "observed" } else { "missing" }
        )
        .increment(1);
        if let Some(coefficient) = coefficient {
            gauge!(
                "vllm_router_agent_aware_token_estimate_coefficient",
                "model_pool" => model_pool.to_string(),
                "endpoint" => endpoint.to_string()
            )
            .set(coefficient);
        }
    }

    pub fn set_agent_aware_adaptive_state(
        target: &str,
        fitted_ttl: Duration,
        context_growth_tokens: f64,
        request_samples: usize,
        continuity_samples: usize,
        cache_miss_impact_rolling_mean_seconds: f64,
    ) {
        gauge!("vllm_router_agent_aware_fitted_ttl_seconds", "target" => target.to_string())
            .set(fitted_ttl.as_secs_f64());
        gauge!("vllm_router_agent_aware_context_growth_tokens", "target" => target.to_string())
            .set(context_growth_tokens);
        gauge!(
            "vllm_router_agent_aware_rolling_samples",
            "target" => target.to_string(),
            "window" => "request"
        )
        .set(request_samples as f64);
        gauge!(
            "vllm_router_agent_aware_rolling_samples",
            "target" => target.to_string(),
            "window" => "continuity"
        )
        .set(continuity_samples as f64);
        gauge!(
            "vllm_router_agent_aware_cache_miss_impact_rolling_mean_seconds",
            "target" => target.to_string()
        )
        .set(cache_miss_impact_rolling_mean_seconds);
    }

    pub fn set_agent_aware_capacity_observation_fresh(target: &str, fresh: bool) {
        gauge!(
            "vllm_router_agent_aware_capacity_observation_fresh",
            "target" => target.to_string()
        )
        .set(if fresh { 1.0 } else { 0.0 });
    }

    pub fn set_workflow_prediction_profile_keys(return_time: usize, output_length: usize) {
        gauge!(
            "vllm_router_workflow_prediction_profile_keys",
            "predictor" => "return_time"
        )
        .set(return_time as f64);
        gauge!(
            "vllm_router_workflow_prediction_profile_keys",
            "predictor" => "output_length"
        )
        .set(output_length as f64);
    }

    pub fn record_agent_aware_cache_miss_impact(target: &str, seconds: f64) {
        histogram!(
            "vllm_router_agent_aware_cache_miss_impact_seconds",
            "target" => target.to_string()
        )
        .record(seconds);
    }

    pub fn record_agent_aware_request_interval(target: &str, seconds: f64) {
        histogram!(
            "vllm_router_agent_aware_request_interval_seconds",
            "target" => target.to_string()
        )
        .record(seconds);
    }

    pub fn record_agent_aware_armed_ttl(target: &str, source: &'static str, ttl: Duration) {
        histogram!(
            "vllm_router_agent_aware_armed_ttl_seconds",
            "target" => target.to_string(),
            "source" => source
        )
        .record(ttl.as_secs_f64());
    }

    pub fn record_workflow_return_prediction(
        target: &str,
        source: &'static str,
        probability: f64,
        ttl_seconds: f64,
        support: usize,
        backoff_level: usize,
    ) {
        histogram!(
            "vllm_router_workflow_return_probability",
            "target" => target.to_string(),
            "source" => source
        )
        .record(probability);
        histogram!(
            "vllm_router_workflow_predicted_ttl_seconds",
            "target" => target.to_string(),
            "source" => source
        )
        .record(ttl_seconds);
        histogram!(
            "vllm_router_workflow_return_prediction_support",
            "target" => target.to_string(),
            "source" => source
        )
        .record(support as f64);
        counter!(
            "vllm_router_workflow_return_prediction_total",
            "target" => target.to_string(),
            "source" => source,
            "backoff_level" => backoff_level.to_string()
        )
        .increment(1);
    }

    pub fn record_workflow_return_observation(
        target: &str,
        actual_seconds: f64,
        probability: Option<f64>,
        horizon_seconds: f64,
    ) {
        histogram!(
            "vllm_router_workflow_return_actual_seconds",
            "target" => target.to_string()
        )
        .record(actual_seconds);
        if let Some(probability) = probability {
            let outcome = if actual_seconds <= horizon_seconds {
                1.0
            } else {
                0.0
            };
            let calibrated = probability.clamp(1e-9, 1.0 - 1e-9);
            histogram!(
                "vllm_router_workflow_return_brier_score",
                "target" => target.to_string()
            )
            .record((probability - outcome).powi(2));
            histogram!(
                "vllm_router_workflow_return_nll",
                "target" => target.to_string()
            )
            .record(if outcome > 0.0 {
                -calibrated.ln()
            } else {
                -(1.0 - calibrated).ln()
            });
        }
    }

    pub fn record_workflow_output_prediction(
        target: &str,
        source: &'static str,
        tokens: usize,
        support: usize,
        mature: bool,
        backoff_level: usize,
    ) {
        histogram!(
            "vllm_router_workflow_predicted_output_tokens",
            "target" => target.to_string(),
            "source" => source,
            "mature" => if mature { "true" } else { "false" }
        )
        .record(tokens as f64);
        histogram!(
            "vllm_router_workflow_output_prediction_support",
            "target" => target.to_string(),
            "source" => source
        )
        .record(support as f64);
        counter!(
            "vllm_router_workflow_output_prediction_total",
            "target" => target.to_string(),
            "source" => source,
            "backoff_level" => backoff_level.to_string()
        )
        .increment(1);
    }

    pub fn record_workflow_output_observation(
        target: &str,
        actual_tokens: usize,
        p95: Option<usize>,
        p99: Option<usize>,
    ) {
        histogram!(
            "vllm_router_workflow_output_actual_tokens",
            "target" => target.to_string()
        )
        .record(actual_tokens as f64);
        for (quantile, predicted) in [("p95", p95), ("p99", p99)] {
            if let Some(predicted) = predicted {
                let covered = actual_tokens <= predicted;
                counter!(
                    "vllm_router_workflow_output_coverage_total",
                    "target" => target.to_string(),
                    "quantile" => quantile,
                    "covered" => if covered { "true" } else { "false" }
                )
                .increment(1);
                histogram!(
                    "vllm_router_workflow_output_reservation_error_tokens",
                    "target" => target.to_string(),
                    "quantile" => quantile,
                    "direction" => if covered { "over_reserved" } else { "under_reserved" }
                )
                .record(predicted.abs_diff(actual_tokens) as f64);
            }
        }
    }

    pub fn record_agent_aware_shared_prefix_observation(target: &str, tokens: usize) {
        histogram!(
            "vllm_router_agent_aware_shared_prefix_observed_tokens",
            "target" => target.to_string()
        )
        .record(tokens as f64);
    }

    pub fn record_agent_aware_context_token_fact(
        model_pool: &str,
        endpoint: &str,
        source: &'static str,
        tokens: usize,
        fallback: Option<&'static str>,
    ) {
        counter!(
            "vllm_router_agent_aware_context_token_facts_total",
            "model_pool" => model_pool.to_string(),
            "endpoint" => endpoint.to_string(),
            "source" => source
        )
        .increment(1);
        histogram!(
            "vllm_router_agent_aware_context_token_fact_tokens",
            "model_pool" => model_pool.to_string(),
            "source" => source
        )
        .record(tokens as f64);
        if let Some(fallback) = fallback {
            counter!(
                "vllm_router_agent_aware_context_token_fallbacks_total",
                "model_pool" => model_pool.to_string(),
                "reason" => fallback
            )
            .increment(1);
        }
    }

    pub fn record_agent_aware_context_token_shadow(target: &str, outcome: &'static str) {
        counter!(
            "vllm_router_agent_aware_context_token_shadow_total",
            "target" => target.to_string(),
            "outcome" => outcome
        )
        .increment(1);
    }

    pub fn record_agent_aware_context_token_observation_delta(
        model_pool: &str,
        source: &'static str,
        delta_tokens: i64,
        observed_tokens: usize,
    ) {
        let ratio = if observed_tokens == 0 {
            0.0
        } else {
            delta_tokens as f64 / observed_tokens as f64
        };
        histogram!(
            "vllm_router_agent_aware_context_token_observation_delta_ratio",
            "model_pool" => model_pool.to_string(),
            "source" => source
        )
        .record(ratio);
    }

    pub fn record_agent_aware_context_token_revocation(reason: &'static str) {
        counter!(
            "vllm_router_agent_aware_context_token_revocations_total",
            "reason" => reason
        )
        .increment(1);
    }

    pub fn set_agent_aware_context_token_revoked(count: usize) {
        gauge!("vllm_router_agent_aware_context_token_revoked_fingerprints").set(count as f64);
    }

    pub fn set_agent_aware_context_token_pool_saturated(model_pool: &str, saturated: bool) {
        gauge!(
            "vllm_router_agent_aware_context_token_pool_saturated",
            "model_pool" => model_pool.to_string()
        )
        .set(if saturated { 1.0 } else { 0.0 });
    }

    pub fn record_agent_aware_context_token_unobserved(model_pool: &str, source: &'static str) {
        counter!(
            "vllm_router_agent_aware_context_token_unobserved_total",
            "model_pool" => model_pool.to_string(),
            "source" => source
        )
        .increment(1);
    }

    pub fn set_agent_aware_context_token_usage_unavailable(model_pool: &str) {
        gauge!("vllm_router_agent_aware_context_token_usage_unavailable", "model_pool" => model_pool.to_string()).set(1.0);
    }

    pub fn record_agent_aware_usage_filter_error() {
        counter!("vllm_router_agent_aware_usage_filter_errors_total").increment(1);
    }

    pub fn record_agent_aware_token_prepare(seconds: f64) {
        histogram!("vllm_router_agent_aware_token_prepare_seconds").record(seconds);
    }

    pub fn record_agent_aware_token_prepare_failure() {
        counter!("vllm_router_agent_aware_token_prepare_failures_total").increment(1);
    }

    pub fn set_agent_aware_context_token_mode(mode: &'static str) {
        for candidate in ["estimated", "shadow", "exact"] {
            gauge!(
                "vllm_router_agent_aware_context_token_mode",
                "mode" => candidate
            )
            .set(if candidate == mode { 1.0 } else { 0.0 });
        }
    }

    pub(crate) fn record_agent_aware_admission(target: &str, sample: AgentAwareAdmissionMetrics) {
        let record = |name, value| {
            histogram!(name, "target" => target.to_string()).record(value);
        };
        record(
            "vllm_router_agent_aware_admission_used_tokens",
            sample.used_tokens,
        );
        record(
            "vllm_router_agent_aware_admission_required_tokens",
            sample.required_tokens,
        );
        record(
            "vllm_router_agent_aware_admission_growth_reserve_tokens",
            sample.reserve_tokens,
        );
        if let Some(capacity) = sample.capacity_tokens.filter(|capacity| *capacity > 0) {
            let capacity = capacity as f64;
            record(
                "vllm_router_agent_aware_admission_capacity_pressure_ratio",
                sample.used_tokens / capacity,
            );
            record(
                "vllm_router_agent_aware_admission_projected_pressure_ratio",
                (sample.used_tokens + sample.required_tokens + sample.reserve_tokens) / capacity,
            );
        }
        if let Some(value) = sample.backend_kv_usage_ratio {
            record(
                "vllm_router_agent_aware_admission_backend_kv_usage_ratio",
                value,
            );
        }
        if let Some(value) = sample.backend_running_requests {
            record(
                "vllm_router_agent_aware_admission_backend_running_requests",
                value as f64,
            );
        }
        if let Some(value) = sample.backend_waiting_requests {
            record(
                "vllm_router_agent_aware_admission_backend_waiting_requests",
                value as f64,
            );
        }
        if let Some(value) = sample.observation_age {
            record(
                "vllm_router_agent_aware_admission_capacity_observation_age_seconds",
                value.as_secs_f64(),
            );
        }
    }

    // PD-specific metrics
    pub fn record_pd_request(route: &str) {
        counter!("vllm_router_pd_requests_total",
            "route" => metric_route(route)
        )
        .increment(1);
    }

    pub fn record_pd_request_duration(route: &str, duration: Duration) {
        histogram!("vllm_router_pd_request_duration_seconds",
            "route" => metric_route(route)
        )
        .record(duration.as_secs_f64());
    }

    pub fn record_pd_prefill_request(worker: &str) {
        counter!("vllm_router_pd_prefill_requests_total",
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    pub fn record_pd_decode_request(worker: &str) {
        counter!("vllm_router_pd_decode_requests_total",
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    pub fn record_pd_error(error_type: &str) {
        counter!("vllm_router_pd_errors_total",
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub fn record_pd_prefill_error(worker: &str) {
        counter!("vllm_router_pd_prefill_errors_total",
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    pub fn record_pd_decode_error(worker: &str) {
        counter!("vllm_router_pd_decode_errors_total",
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    /// A router-buffered stage body exceeded the fixed buffer cap and the
    /// request failed instead of buffering unbounded.
    pub fn record_pd_body_over_limit(stage: &str) {
        counter!("vllm_router_pd_body_over_limit_total",
            "stage" => stage.to_string()
        )
        .increment(1);
    }

    pub fn record_pd_stream_error(worker: &str) {
        counter!("vllm_router_pd_stream_errors_total",
            "worker" => worker.to_string()
        )
        .increment(1);
    }

    // Service discovery metrics
    pub fn record_discovery_update(added: usize, removed: usize) {
        counter!("vllm_router_discovery_updates_total").increment(1);
        gauge!("vllm_router_discovery_workers_added").set(added as f64);
        gauge!("vllm_router_discovery_workers_removed").set(removed as f64);
    }

    // Generate request metrics
    pub fn record_generate_duration(duration: Duration) {
        histogram!("vllm_router_generate_duration_seconds").record(duration.as_secs_f64());
    }

    // Embeddings metrics
    pub fn record_embeddings_request() {
        counter!("vllm_router_embeddings_total").increment(1);
    }

    pub fn record_embeddings_duration(duration: Duration) {
        histogram!("vllm_router_embeddings_duration_seconds").record(duration.as_secs_f64());
    }

    pub fn record_embeddings_error(error_type: &str) {
        counter!(
            "vllm_router_embeddings_errors_total",
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub fn set_embeddings_queue_size(size: usize) {
        gauge!("vllm_router_embeddings_queue_size").set(size as f64);
    }

    // Running requests for cache-aware policy
    pub fn set_running_requests(worker: &str, count: usize) {
        gauge!("vllm_router_running_requests",
            "worker" => worker.to_string()
        )
        .set(count as f64);
    }

    // Circuit breaker metrics
    pub fn set_cb_state(worker: &str, state_code: u8) {
        gauge!("vllm_router_cb_state",
            "worker" => worker.to_string()
        )
        .set(state_code as f64);
    }

    pub fn record_cb_state_transition(worker: &str, from: &str, to: &str) {
        counter!("vllm_router_cb_state_transitions_total",
            "worker" => worker.to_string(),
            "from" => from.to_string(),
            "to" => to.to_string()
        )
        .increment(1);
    }

    pub fn record_cb_outcome(worker: &str, outcome: &str) {
        counter!("vllm_router_cb_outcomes_total",
            "worker" => worker.to_string(),
            "outcome" => outcome.to_string()
        )
        .increment(1);
    }
}

/// Stamp the inference-probe freshness gauge for a worker.
///
/// This deliberately stays a Unix wall-clock timestamp: operators compare it
/// against Prometheus' `time()`, and `retire_inference_probe` uses `0` as the
/// "no longer swept" sentinel. The probe's *evidence* clock is monotonic and
/// lives in [`crate::core::generation_evidence`].
fn stamp_inference_probe_freshness(label: &str) {
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    gauge!("vllm_router_worker_inference_last_probe_ts",
        "worker" => label.to_string()
    )
    .set(now_secs as f64);
}

impl TokenizerMetrics {
    // Encoding metrics
    pub fn record_encode_request(tokenizer_type: &str) {
        counter!("vllm_tokenizer_encode_requests_total",
            "tokenizer_type" => tokenizer_type.to_string()
        )
        .increment(1);
    }

    pub fn record_encode_duration(duration: Duration) {
        histogram!("vllm_tokenizer_encode_duration_seconds").record(duration.as_secs_f64());
    }

    pub fn record_encode_error(error_type: &str) {
        counter!("vllm_tokenizer_encode_errors_total",
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub fn record_tokens_per_encode(token_count: usize) {
        histogram!("vllm_tokenizer_tokens_per_encode").record(token_count as f64);
    }

    pub fn record_chars_per_encode(char_count: usize) {
        histogram!("vllm_tokenizer_chars_per_encode").record(char_count as f64);
    }

    // Decoding metrics
    pub fn record_decode_request(tokenizer_type: &str) {
        counter!("vllm_tokenizer_decode_requests_total",
            "tokenizer_type" => tokenizer_type.to_string()
        )
        .increment(1);
    }

    pub fn record_decode_duration(duration: Duration) {
        histogram!("vllm_tokenizer_decode_duration_seconds").record(duration.as_secs_f64());
    }

    pub fn record_decode_error(error_type: &str) {
        counter!("vllm_tokenizer_decode_errors_total",
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub fn record_tokens_per_decode(token_count: usize) {
        histogram!("vllm_tokenizer_tokens_per_decode").record(token_count as f64);
    }

    // Batch encoding metrics
    pub fn record_encode_batch_duration(duration: Duration, batch_size: usize) {
        histogram!("vllm_tokenizer_encode_batch_duration_seconds",
            "batch_size" => batch_size.to_string()
        )
        .record(duration.as_secs_f64());
    }

    // Stop sequence detection metrics
    pub fn record_stop_sequence_detected(stop_type: &str) {
        counter!("vllm_tokenizer_stop_sequences_detected_total",
            "type" => stop_type.to_string()
        )
        .increment(1);
    }

    pub fn record_partial_match() {
        counter!("vllm_tokenizer_partial_matches_total").increment(1);
    }

    pub fn record_stop_detection_duration(duration: Duration) {
        histogram!("vllm_tokenizer_stop_detection_duration_seconds").record(duration.as_secs_f64());
    }

    // Streaming decode metrics
    pub fn record_stream_token() {
        counter!("vllm_tokenizer_stream_tokens_total").increment(1);
    }

    pub fn record_incomplete_utf8() {
        counter!("vllm_tokenizer_stream_incomplete_utf8_total").increment(1);
    }

    pub fn record_stream_step_duration(duration: Duration) {
        histogram!("vllm_tokenizer_stream_step_duration_seconds").record(duration.as_secs_f64());
    }

    // Factory metrics
    pub fn record_factory_load(file_type: &str) {
        counter!("vllm_tokenizer_factory_loads_total",
            "file_type" => file_type.to_string()
        )
        .increment(1);
    }

    pub fn record_factory_error(error_type: &str) {
        counter!("vllm_tokenizer_factory_errors_total",
            "error_type" => error_type.to_string()
        )
        .increment(1);
    }

    pub fn record_factory_load_duration(duration: Duration) {
        histogram!("vllm_tokenizer_factory_load_duration_seconds").record(duration.as_secs_f64());
    }

    // Vocabulary metrics
    pub fn set_vocab_size(tokenizer_type: &str, size: usize) {
        gauge!("vllm_tokenizer_vocab_size",
            "tokenizer_type" => tokenizer_type.to_string()
        )
        .set(size as f64);
    }

    // Encode cache metrics
    pub fn record_cache_hit() {
        counter!("vllm_tokenizer_cache_hits_total").increment(1);
    }

    pub fn record_cache_miss() {
        counter!("vllm_tokenizer_cache_misses_total").increment(1);
    }

    pub fn record_cache_evictions(count: u64) {
        counter!("vllm_tokenizer_cache_evictions_total").increment(count);
    }

    pub fn record_cache_oversized() {
        counter!("vllm_tokenizer_cache_oversized_total").increment(1);
    }

    pub fn set_cache_entries(entries: usize) {
        gauge!("vllm_tokenizer_cache_entries").set(entries as f64);
    }

    pub fn set_cache_bytes(bytes: usize) {
        gauge!("vllm_tokenizer_cache_bytes").set(bytes as f64);
    }

    // L1 prefix encoding cache metrics
    pub fn record_l1_lookup(cached_tokens: usize, encoded_tokens: usize) {
        counter!("vllm_tokenizer_l1_lookups_total").increment(1);
        if cached_tokens > 0 {
            counter!("vllm_tokenizer_l1_hits_total").increment(1);
        }
        counter!("vllm_tokenizer_l1_cached_tokens_total").increment(cached_tokens as u64);
        counter!("vllm_tokenizer_l1_encoded_tokens_total").increment(encoded_tokens as u64);
    }

    pub fn record_l1_evictions(count: u64) {
        counter!("vllm_tokenizer_l1_evictions_total").increment(count);
    }

    pub fn record_l1_verify_mismatch() {
        counter!("vllm_tokenizer_l1_verify_mismatches_total").increment(1);
    }

    pub fn record_l1_bypass(reason: &'static str) {
        counter!("vllm_tokenizer_l1_bypasses_total", "reason" => reason).increment(1);
    }

    pub fn set_l1_nodes(nodes: usize) {
        gauge!("vllm_tokenizer_l1_nodes").set(nodes as f64);
    }

    pub fn set_l1_bytes(bytes: usize) {
        gauge!("vllm_tokenizer_l1_bytes").set(bytes as f64);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn metric_route_matches_only_exact_builtin_paths() {
        for path in [
            "/generate",
            "/inference/v1/generate",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/responses",
            "/rerank",
            "/v1/rerank",
        ] {
            assert_eq!(metric_route(path), path);
        }
        assert_eq!(metric_route("/v1/completions/123"), "unmatched");
    }

    #[test]
    fn transparent_route_labels_do_not_grow_with_custom_paths() {
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            for path in ["/jobs/first", "/jobs/second", "/v1/completions"] {
                RouterMetrics::record_request(path);
                RouterMetrics::record_request_error(path, "backend_error");
                RouterMetrics::record_request_duration(path, Duration::ZERO);
                RouterMetrics::record_retry(path);
                RouterMetrics::record_retries_exhausted(path);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, Duration::ZERO);
            }
        });
        let scrape = recorder.handle().render();
        assert!(!scrape.contains("/jobs/"), "{scrape}");
        for family in [
            "vllm_router_requests_total",
            "vllm_router_request_errors_total",
            "vllm_router_request_duration_seconds_count",
            "vllm_router_retries_total",
            "vllm_router_retries_exhausted_total",
            "vllm_router_pd_requests_total",
            "vllm_router_pd_request_duration_seconds_count",
        ] {
            for (route, count) in [("unmatched", 2), ("/v1/completions", 1)] {
                assert!(
                    scrape
                        .lines()
                        .any(|line| line.starts_with(&format!("{family}{{"))
                            && line.contains(&format!("route=\"{route}\""))
                            && line.ends_with(&format!(" {count}"))),
                    "{family}: {scrape}"
                );
            }
        }
    }

    #[test]
    fn publishes_routing_metric_descriptions_and_buckets() {
        let recorder = set_program_scheduling_buckets(PrometheusBuilder::new()).build_recorder();
        metrics::with_local_recorder(&recorder, || {
            init_metrics();
            RouterMetrics::record_prefix_routing_decision("kv_aware", "regular", "hit");
            RouterMetrics::record_pd_kv_decision(Some(256), Some(16), None);
        });
        let rendered = recorder.handle().render();
        for name in [
            "vllm_router_prefix_routing_decisions_total",
            "vllm_router_pd_credited_prefix_tokens_total",
        ] {
            assert!(rendered.contains(&format!("# HELP {name} ")), "{rendered}");
        }
        assert!(
            rendered.contains("vllm_router_pd_new_prefill_tokens_bucket"),
            "{rendered}"
        );
    }

    #[test]
    fn sse_forward_route_labels_are_bounded() {
        assert_eq!(
            sse_forward_route_label("/v1/chat/completions"),
            "/v1/chat/completions"
        );
        assert_eq!(sse_forward_route_label("/v1/responses"), "/v1/responses");
        assert_eq!(sse_forward_route_label("/custom/route"), "other");
        assert_eq!(sse_forward_route_label("/another/custom/route"), "other");
    }

    // ============= PrometheusConfig Tests =============

    #[test]
    fn test_prometheus_config_default() {
        let config = PrometheusConfig::default();
        assert_eq!(config.port, 29000);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn test_prometheus_config_custom() {
        let config = PrometheusConfig {
            port: 8080,
            host: "127.0.0.1".to_string(),
        };
        assert_eq!(config.port, 8080);
        assert_eq!(config.host, "127.0.0.1");
    }

    #[test]
    fn test_prometheus_config_clone() {
        let config = PrometheusConfig {
            port: 9090,
            host: "192.168.1.1".to_string(),
        };
        let cloned = config.clone();
        assert_eq!(cloned.port, config.port);
        assert_eq!(cloned.host, config.host);
    }

    // ============= IP Address Parsing Tests =============

    #[test]
    fn test_valid_ipv4_parsing() {
        let test_cases = vec!["127.0.0.1", "192.168.1.1", "0.0.0.0"];

        for ip_str in test_cases {
            let config = PrometheusConfig {
                port: 29000,
                host: ip_str.to_string(),
            };

            let ip_addr: IpAddr = config.host.parse().unwrap();
            assert!(matches!(ip_addr, IpAddr::V4(_)));
        }
    }

    #[test]
    fn test_valid_ipv6_parsing() {
        let test_cases = vec!["::1", "2001:db8::1", "::"];

        for ip_str in test_cases {
            let config = PrometheusConfig {
                port: 29000,
                host: ip_str.to_string(),
            };

            let ip_addr: IpAddr = config.host.parse().unwrap();
            assert!(matches!(ip_addr, IpAddr::V6(_)));
        }
    }

    #[test]
    fn test_invalid_ip_parsing() {
        let test_cases = vec!["invalid", "256.256.256.256", "hostname"];

        for ip_str in test_cases {
            let config = PrometheusConfig {
                port: 29000,
                host: ip_str.to_string(),
            };

            let ip_addr: IpAddr = config
                .host
                .parse()
                .unwrap_or(IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)));

            // Should fall back to 0.0.0.0
            assert_eq!(ip_addr, IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)));
        }
    }

    // ============= Socket Address Creation Tests =============

    #[test]
    fn test_socket_addr_creation() {
        let test_cases = vec![("127.0.0.1", 8080), ("0.0.0.0", 29000), ("::1", 9090)];

        for (host, port) in test_cases {
            let config = PrometheusConfig {
                port,
                host: host.to_string(),
            };

            let ip_addr: IpAddr = config.host.parse().unwrap();
            let socket_addr = SocketAddr::new(ip_addr, config.port);

            assert_eq!(socket_addr.port(), port);
            assert_eq!(socket_addr.ip().to_string(), host);
        }
    }

    #[test]
    fn test_socket_addr_with_different_ports() {
        let ports = vec![0, 80, 8080, 65535];

        for port in ports {
            let config = PrometheusConfig {
                port,
                host: "127.0.0.1".to_string(),
            };

            let ip_addr: IpAddr = config.host.parse().unwrap();
            let socket_addr = SocketAddr::new(ip_addr, config.port);

            assert_eq!(socket_addr.port(), port);
        }
    }

    // ============= Duration Bucket Tests =============

    #[test]
    fn test_duration_bucket_coverage() {
        let test_cases: [(f64, &str); 7] = [
            (0.0005, "sub-millisecond"),
            (0.005, "5ms"),
            (0.05, "50ms"),
            (1.0, "1s"),
            (10.0, "10s"),
            (60.0, "1m"),
            (240.0, "4m"),
        ];

        let buckets: [f64; 20] = [
            0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
            60.0, 90.0, 120.0, 180.0, 240.0,
        ];

        for (duration, label) in test_cases {
            let bucket_found = buckets
                .iter()
                .any(|&b| (b - duration).abs() < 0.0001 || b > duration);
            assert!(bucket_found, "No bucket found for {} ({})", duration, label);
        }
    }

    // ============= Matcher Configuration Tests =============

    #[test]
    fn test_duration_suffix_matcher() {
        let matcher = Matcher::Suffix(String::from("duration_seconds"));

        // Test matching behavior
        let _matching_metrics = [
            "request_duration_seconds",
            "response_duration_seconds",
            "vllm_router_request_duration_seconds",
        ];

        let _non_matching_metrics = ["duration_total", "duration_seconds_total", "other_metric"];

        // Note: We can't directly test Matcher matching without the internals,
        // but we can verify the matcher is created correctly
        match matcher {
            Matcher::Suffix(suffix) => assert_eq!(suffix, "duration_seconds"),
            _ => panic!("Expected Suffix matcher"),
        }
    }

    // ============= Builder Configuration Tests =============

    #[test]
    fn test_prometheus_builder_configuration() {
        // This test verifies the builder configuration without actually starting Prometheus
        let _config = PrometheusConfig::default();

        let duration_matcher = Matcher::Suffix(String::from("duration_seconds"));
        let duration_bucket = [
            0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
            60.0, 90.0, 120.0, 180.0, 240.0,
        ];

        // Verify bucket configuration
        assert_eq!(duration_bucket.len(), 20);

        // Verify matcher is suffix type
        match duration_matcher {
            Matcher::Suffix(s) => assert_eq!(s, "duration_seconds"),
            _ => panic!("Expected Suffix matcher"),
        }
    }

    // ============= Upkeep Timeout Tests =============

    #[test]
    fn test_upkeep_timeout_duration() {
        let timeout = Duration::from_secs(5 * 60);
        assert_eq!(timeout.as_secs(), 300);
    }

    // ============= Custom Bucket Tests =============

    #[test]
    fn test_custom_buckets_for_different_metrics() {
        // Test that we can create different bucket configurations
        let request_buckets = [0.001, 0.01, 0.1, 1.0, 10.0];
        let generate_buckets = [0.1, 0.5, 1.0, 5.0, 30.0, 60.0];

        assert_eq!(request_buckets.len(), 5);
        assert_eq!(generate_buckets.len(), 6);

        // Verify each set is sorted
        for i in 1..request_buckets.len() {
            assert!(request_buckets[i] > request_buckets[i - 1]);
        }

        for i in 1..generate_buckets.len() {
            assert!(generate_buckets[i] > generate_buckets[i - 1]);
        }
    }

    // ============= RouterMetrics Tests =============

    #[test]
    fn test_metrics_static_methods() {
        // Test that all static methods can be called without panic
        RouterMetrics::record_request("/generate");
        RouterMetrics::record_request_duration("/generate", Duration::from_millis(100));
        RouterMetrics::record_request_error("/generate", "timeout");
        RouterMetrics::record_retry("/generate");

        RouterMetrics::set_active_workers(5);
        RouterMetrics::set_worker_health("http://worker1", true);
        RouterMetrics::set_worker_load("http://worker1", 10);
        RouterMetrics::record_processed_request("http://worker1");

        RouterMetrics::record_policy_decision("random", "http://worker1");
        RouterMetrics::record_cache_hit();
        RouterMetrics::record_cache_miss();
        RouterMetrics::set_tree_size("http://worker1", 1000);
        RouterMetrics::record_load_balancing_event();
        RouterMetrics::set_load_range(20, 5);

        RouterMetrics::record_pd_request("/v1/chat/completions");
        RouterMetrics::record_pd_request_duration("/v1/chat/completions", Duration::from_secs(1));
        RouterMetrics::record_pd_prefill_request("http://prefill1");
        RouterMetrics::record_pd_decode_request("http://decode1");
        RouterMetrics::record_pd_error("invalid_request");
        RouterMetrics::record_pd_prefill_error("http://prefill1");
        RouterMetrics::record_pd_decode_error("http://decode1");
        RouterMetrics::record_pd_stream_error("http://decode1");

        RouterMetrics::record_discovery_update(3, 1);
        RouterMetrics::record_generate_duration(Duration::from_secs(2));
        RouterMetrics::set_running_requests("http://worker1", 15);
    }

    #[test]
    fn test_tokenizer_metrics_static_methods() {
        // Test that all tokenizer metric methods can be called without panic

        // Encoding metrics
        TokenizerMetrics::record_encode_request("huggingface");
        TokenizerMetrics::record_encode_duration(Duration::from_millis(10));
        TokenizerMetrics::record_encode_error("invalid_input");
        TokenizerMetrics::record_tokens_per_encode(100);
        TokenizerMetrics::record_chars_per_encode(500);

        // Decoding metrics
        TokenizerMetrics::record_decode_request("huggingface");
        TokenizerMetrics::record_decode_duration(Duration::from_millis(5));
        TokenizerMetrics::record_decode_error("invalid_tokens");
        TokenizerMetrics::record_tokens_per_decode(50);

        // Batch encoding
        TokenizerMetrics::record_encode_batch_duration(Duration::from_millis(100), 10);

        // Stop sequence detection
        TokenizerMetrics::record_stop_sequence_detected("token");
        TokenizerMetrics::record_stop_sequence_detected("string");
        TokenizerMetrics::record_partial_match();
        TokenizerMetrics::record_stop_detection_duration(Duration::from_micros(100));

        // Streaming decode
        TokenizerMetrics::record_stream_token();
        TokenizerMetrics::record_incomplete_utf8();
        TokenizerMetrics::record_stream_step_duration(Duration::from_micros(50));

        // Factory metrics
        TokenizerMetrics::record_factory_load("json");
        TokenizerMetrics::record_factory_error("unsupported_format");
        TokenizerMetrics::record_factory_load_duration(Duration::from_millis(200));

        // Vocabulary metrics
        TokenizerMetrics::set_vocab_size("huggingface", 50000);
    }

    // ============= Port Availability Tests =============

    #[test]
    fn test_port_already_in_use() {
        // Skip this test if we can't bind to the port
        let port = 29123; // Use a different port to avoid conflicts

        if let Ok(_listener) = TcpListener::bind(("127.0.0.1", port)) {
            // Port is available, we can test
            let config = PrometheusConfig {
                port,
                host: "127.0.0.1".to_string(),
            };

            // Just verify config is created correctly
            assert_eq!(config.port, port);
        }
    }

    // ============= Integration Test Helpers =============

    #[test]
    fn test_metrics_endpoint_accessibility() {
        // This would be an integration test in practice
        // Here we just verify the configuration
        let config = PrometheusConfig {
            port: 29000,
            host: "127.0.0.1".to_string(),
        };

        let ip_addr: IpAddr = config.host.parse().unwrap();
        let socket_addr = SocketAddr::new(ip_addr, config.port);

        assert_eq!(socket_addr.to_string(), "127.0.0.1:29000");
    }

    #[test]
    fn test_concurrent_metric_updates() {
        // Test that metric updates can be called concurrently
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::thread;

        let done = Arc::new(AtomicBool::new(false));
        let mut handles = vec![];

        for i in 0..3 {
            let done_clone = done.clone();
            let handle = thread::spawn(move || {
                let worker = format!("http://worker{}", i);
                while !done_clone.load(Ordering::Relaxed) {
                    RouterMetrics::set_worker_load(&worker, i * 10);
                    RouterMetrics::record_processed_request(&worker);
                    thread::sleep(Duration::from_millis(1));
                }
            });
            handles.push(handle);
        }

        // Let threads run briefly
        thread::sleep(Duration::from_millis(10));
        done.store(true, Ordering::Relaxed);

        // Wait for all threads
        for handle in handles {
            handle.join().unwrap();
        }
    }

    // ============= Edge Cases Tests =============

    #[test]
    fn test_empty_string_metrics() {
        // Test that empty strings don't cause issues
        RouterMetrics::record_request("");
        RouterMetrics::set_worker_health("", true);
        RouterMetrics::record_policy_decision("", "");
    }

    #[test]
    fn test_very_long_metric_labels() {
        let long_label = "a".repeat(1000);

        RouterMetrics::record_request(&long_label);
        RouterMetrics::set_worker_health(&long_label, false);
    }

    #[test]
    fn test_special_characters_in_labels() {
        let special_labels = [
            "test/with/slashes",
            "test-with-dashes",
            "test_with_underscores",
            "test.with.dots",
            "test:with:colons",
        ];

        for label in special_labels {
            RouterMetrics::record_request(label);
            RouterMetrics::set_worker_health(label, true);
        }
    }

    #[test]
    fn test_extreme_metric_values() {
        // Test extreme values
        RouterMetrics::set_active_workers(0);
        RouterMetrics::set_active_workers(usize::MAX);

        RouterMetrics::set_worker_load("worker", 0);
        RouterMetrics::set_worker_load("worker", usize::MAX);

        RouterMetrics::record_request_duration("route", Duration::from_nanos(1));
        // 24 hours
        RouterMetrics::record_request_duration("route", Duration::from_secs(86400));
    }
}
