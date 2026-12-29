use super::worker_canary::CanaryState;
use super::{CircuitBreaker, CircuitBreakerConfig, WorkerError, WorkerResult};
use crate::config::WorkerMetricLabel;
use crate::metrics::RouterMetrics;
use async_trait::async_trait;
use futures;
use serde_json;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

// Shared HTTP client for worker operations (health checks, server info, etc.)
static WORKER_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30)) // Default timeout, overridden per request
        .build()
        .expect("Failed to create worker HTTP client")
});

pub(crate) const UNLABELED_WORKER_MODEL_ID: &str = "unknown";

/// GET request to a worker, with the router's API key as a bearer token when
/// one is configured.
pub(crate) fn worker_get(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    worker_http_auth(client.get(url), api_key)
}

fn worker_http_auth(
    request: reqwest::RequestBuilder,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    match api_key {
        Some(key) => request.bearer_auth(key),
        None => request,
    }
}

/// Flush the cache at one HTTP worker endpoint.
pub(crate) async fn flush_worker_cache(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<(), String> {
    let request = client.post(format!("{base_url}/flush_cache"));
    let response = crate::otel_http::send_request(worker_http_auth(request, api_key))
        .await
        .map_err(|error| format!("error: {error}"))?;
    let status = response.status();
    if status.is_success() {
        Ok(())
    } else {
        Err(format!("returned status: {status}"))
    }
}

/// Read the load reported by an HTTP worker after the caller resolves its DP URL.
pub(crate) async fn fetch_worker_load(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Option<isize> {
    // Normalize like the cache flush path so a configured trailing slash
    // does not produce `//load`. vLLM serves GET /load as {"server_load": N}.
    let url = worker_load_endpoint(base_url);
    let request = worker_get(client, &url, api_key);
    let response = match crate::otel_http::send_request(request).await {
        Ok(response) if response.status().is_success() => response,
        Ok(response) => {
            tracing::debug!(%base_url, status = %response.status(), "Worker load request failed");
            return None;
        }
        Err(error) => {
            tracing::debug!(%base_url, %error, "Failed to request worker load");
            return None;
        }
    };
    match response.bytes().await {
        Ok(bytes) => match parse_reported_server_load(&bytes) {
            Some(load) => Some(load),
            None => {
                tracing::debug!(%base_url, "no integer server_load in load response");
                None
            }
        },
        Err(error) => {
            tracing::debug!(%base_url, %error, "Failed to read worker load");
            None
        }
    }
}

/// vLLM `GET /load` URL after the caller has stripped a DP `@rank` suffix.
pub(crate) fn worker_load_endpoint(base_url: &str) -> String {
    format!("{}/load", base_url.trim_end_matches('/'))
}

/// vLLM `GET /load` body. A negative count is not a sample; keep the local counter.
pub(crate) fn parse_reported_server_load(bytes: &[u8]) -> Option<isize> {
    let data: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let load = data.get("server_load").and_then(|v| v.as_i64())?;
    (load >= 0).then_some(load as isize)
}

/// Core worker abstraction that represents a backend service
#[async_trait]
pub trait Worker: Send + Sync + fmt::Debug {
    /// Get the worker's URL
    fn url(&self) -> &str;

    /// Get the worker's type (Regular, Prefill, or Decode)
    fn worker_type(&self) -> WorkerType;

    /// Get the worker's connection mode
    fn connection_mode(&self) -> ConnectionMode;

    /// Check if the worker is currently healthy
    fn is_healthy(&self) -> bool;

    /// Set the worker's health status
    fn set_healthy(&self, healthy: bool);

    #[doc(hidden)]
    fn canary_state(&self) -> Option<&CanaryState> {
        None
    }

    /// Attach credentials bound to this registration. The caller constructs
    /// an unauthenticated request to this worker's HTTP endpoint.
    #[doc(hidden)]
    fn authorize_http_probe(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        request
    }

    /// Perform an async health check on the worker
    async fn check_health_async(&self) -> WorkerResult<()>;

    /// Synchronous health check wrapper (for compatibility)
    fn check_health(&self) -> WorkerResult<()> {
        // Use a small runtime for synchronous contexts
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| WorkerError::HealthCheckFailed {
                url: self.url().to_string(),
                reason: format!("Failed to create runtime: {}", e),
            })?
            .block_on(self.check_health_async())
    }

    /// Get the current load (number of active requests)
    fn load(&self) -> usize;

    /// Increment the load counter
    fn increment_load(&self);

    /// Decrement the load counter
    fn decrement_load(&self);

    /// Reset the load counter to 0 for explicit recovery after active requests drain.
    /// Health checks must not call this: active guards still own their reservations.
    fn reset_load(&self) {
        // Default implementation - does nothing
        // Workers that track load should override this
    }

    /// Return the load state used for registry metrics in both slot and URL mode.
    /// Wrappers around a [`BasicWorker`] should forward this method and the load
    /// operations to the same inner worker.
    ///
    /// The default `None` allows routing but provides no slot or per-worker gauges.
    /// The default decision and outcome methods then record counters under
    /// `worker="unregistered"` and increment `vllm_router_unbound_worker_events_total`.
    fn load_state(&self) -> Option<&WorkerLoad> {
        None
    }

    /// Attribute the choice to the worker's metric label.
    fn record_policy_decision(&self, policy: &'static str) {
        with_metric_label(self, |label| {
            RouterMetrics::record_policy_decision(policy, label.counter_label());
        });
    }

    /// For policies that count a processed request as well as a decision,
    /// attribute both increments to the same live registration.
    fn record_processed_policy_decision(&self, policy: &'static str) {
        with_metric_label(self, |label| {
            let label = label.counter_label();
            RouterMetrics::record_processed_request(label);
            RouterMetrics::record_policy_decision(policy, label);
        });
    }

    /// Get the number of processed requests
    fn processed_requests(&self) -> usize;

    /// Increment the processed requests counter
    fn increment_processed(&self);

    /// Get worker-specific metadata
    fn metadata(&self) -> &WorkerMetadata;

    /// Get the circuit breaker for this worker
    fn circuit_breaker(&self) -> &CircuitBreaker;

    /// Monotonic timestamp (milliseconds since this process started) of the last
    /// generation this worker completed for a real proxied request, or `0` when
    /// none has been observed.
    ///
    /// Used by the observational inference probe to skip a worker that is
    /// demonstrably serving (see [`crate::core::generation_evidence`]).
    fn last_generation_ts(&self) -> u64 {
        self.load_state()
            .and_then(WorkerLoad::generation_evidence)
            .map_or(0, |evidence| evidence.last_generation_ts())
    }

    /// Record that this worker just returned generated tokens for a real
    /// request. This is evidence for the inference probe's skip rule; it is not
    /// a circuit-breaker outcome, a health change, or load accounting.
    fn note_generation_evidence(&self) {
        if let Some(evidence) = self.load_state().and_then(WorkerLoad::generation_evidence) {
            evidence.note_generation_evidence();
        }
    }

    /// Whether this worker produced real output within the last `window_ms`.
    ///
    /// A hung stream or a stalled worker stops calling
    /// [`Self::note_generation_evidence`], so its evidence ages out and the
    /// inference probe picks it up again on a later sweep.
    fn has_fresh_generation_evidence(&self, window_ms: u64) -> bool {
        let last = self.last_generation_ts();
        last != 0 && crate::core::generation_evidence::now_millis().saturating_sub(last) < window_ms
    }

    /// Check if the worker is available (healthy + circuit closed/half-open)
    fn is_available(&self) -> bool {
        self.is_healthy() && self.circuit_breaker().can_execute()
    }

    /// Record the outcome of a request to this worker
    fn record_outcome(&self, success: bool) {
        with_metric_label(self, |label| {
            let worker = label.counter_label();
            let (before, after) = {
                let _status = self.load_state().map(|load| load.status.lock());
                let breaker = self.circuit_breaker();
                let before = breaker.state();
                breaker.record_outcome(success);
                let after = breaker.state();
                if matches!(label, MetricTarget::Active(_)) {
                    RouterMetrics::set_cb_state(worker, after.metric_code());
                }
                (before, after)
            };
            RouterMetrics::record_cb_outcome(worker, if success { "success" } else { "failure" });
            if before != after {
                RouterMetrics::record_cb_state_transition(
                    worker,
                    before.metric_label(),
                    after.metric_label(),
                );
            }
        });
    }

    // === DP-aware methods ===

    /// Check if this worker is DP-aware
    fn is_dp_aware(&self) -> bool {
        false
    }

    /// Get the base URL without any DP rank suffix
    fn base_url(&self) -> &str {
        self.url()
    }

    /// Get DP rank if this is a DP-aware worker
    fn dp_rank(&self) -> Option<usize> {
        None
    }

    /// Get DP size if this worker is part of a DP group
    fn dp_size(&self) -> Option<usize> {
        None
    }

    /// Transform a request for DP-aware routing
    async fn prepare_request(&self, req: serde_json::Value) -> WorkerResult<serde_json::Value> {
        Ok(req)
    }

    /// Get the actual endpoint URL for requests
    fn endpoint_url(&self, route: &str) -> String {
        format!("{}{}", self.base_url(), route)
    }

    /// Check if this worker can handle a specific request
    fn can_handle(&self, _req: &serde_json::Value) -> bool {
        true
    }

    // === Multi-router support ===

    // TODO: - Enhanced Worker Discovery
    // The Worker trait should handle async discovery of metadata from the worker itself
    // rather than having service discovery or other components query /get_server_info.
    // This keeps service discovery decoupled from worker-specific APIs.
    //
    // Proposed additions:
    // - async fn discover_metadata(&mut self) -> Result<(), Error>
    //   Query /get_server_info and populate metadata labels with model_id, priority, cost, etc.
    // - async fn validate_configuration(&self) -> Result<(), Error>
    //   Ensure worker has required configuration for its mode
    // - Make worker creation async to allow metadata discovery during initialization
    //
    // This way service discovery just calls router.add_worker() and the worker
    // handles its own metadata discovery internally.

    /// Get the model ID this worker serves
    fn model_id(&self) -> &str {
        self.metadata()
            .labels
            .get("model_id")
            .map(|s| s.as_str())
            .unwrap_or(UNLABELED_WORKER_MODEL_ID)
    }

    /// Get the priority of this worker (higher value = higher priority)
    fn priority(&self) -> u32 {
        self.metadata()
            .labels
            .get("priority")
            .and_then(|s| s.parse().ok())
            .unwrap_or(50) // Default priority is 50 (mid-range)
    }

    /// Get the cost factor of this worker (1.0 = baseline)
    fn cost(&self) -> f32 {
        self.metadata()
            .labels
            .get("cost")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1.0)
    }
}

/// Connection mode for worker communication
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConnectionMode {
    /// HTTP/REST connection
    Http,
    /// vLLM rust Inference gRPC (`grpc://host:port`)
    Grpc,
}

impl fmt::Display for ConnectionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConnectionMode::Http => write!(f, "HTTP"),
            ConnectionMode::Grpc => write!(f, "gRPC"),
        }
    }
}

/// Worker type classification
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WorkerType {
    /// Regular worker for standard routing
    Regular,
    /// Prefill worker for PD disaggregated mode
    Prefill {
        /// Bootstrap port for communication with decode workers
        bootstrap_port: Option<u16>,
    },
    /// Decode worker for PD disaggregated mode
    Decode,
}

impl fmt::Display for WorkerType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkerType::Regular => write!(f, "Regular"),
            WorkerType::Prefill { bootstrap_port } => match bootstrap_port {
                Some(port) => write!(f, "Prefill(bootstrap:{})", port),
                None => write!(f, "Prefill"),
            },
            WorkerType::Decode => write!(f, "Decode"),
        }
    }
}

/// Health check configuration
#[derive(Debug, Clone)]
pub struct HealthConfig {
    /// Timeout for health checks in seconds
    pub timeout_secs: u64,
    /// Interval between health checks in seconds
    pub check_interval_secs: u64,
    /// Health check endpoint path, fetched with `GET`
    pub endpoint: String,
    /// Number of consecutive failures before marking unhealthy
    pub failure_threshold: u32,
    /// Number of consecutive successes before marking healthy
    pub success_threshold: u32,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            timeout_secs: 5,
            check_interval_secs: 30,
            endpoint: "/health".to_string(),
            failure_threshold: 3,
            success_threshold: 2,
        }
    }
}

/// Metadata associated with a worker
#[derive(Debug, Clone)]
pub struct WorkerMetadata {
    /// Worker URL
    pub url: String,
    /// Worker type
    pub worker_type: WorkerType,
    /// Connection mode
    pub connection_mode: ConnectionMode,
    /// Additional labels/tags
    pub labels: std::collections::HashMap<String, String>,
    /// Health check configuration
    pub health_config: HealthConfig,
}

enum MetricTarget<'a> {
    Active(&'a str),
    Retired,
    Unbound,
}

impl<'a> MetricTarget<'a> {
    // Only count decisions and outcomes. Health can be set before registration.
    fn counter_label(&self) -> &'a str {
        match self {
            Self::Active(label) => label,
            Self::Retired => "unregistered",
            Self::Unbound => {
                RouterMetrics::record_unbound_worker_event();
                "unregistered"
            }
        }
    }
}

fn with_metric_label(worker: &(impl Worker + ?Sized), record: impl FnOnce(MetricTarget<'_>)) {
    with_load_label(worker, Some(worker.circuit_breaker()), record);
}

fn with_load_label(
    worker: &(impl Worker + ?Sized),
    breaker: Option<&CircuitBreaker>,
    record: impl FnOnce(MetricTarget<'_>),
) {
    if let Some(load) = worker.load_state() {
        // Pin this generation for the duration of the write. Independent
        // counters can run concurrently without blocking load transitions.
        let attached = load.gauge.lock().clone();
        if let Some(binding) = attached {
            let generation = binding.gauge.generation.read();
            if *generation == binding.generation
                && breaker.is_none_or(|cb| cb.shares_state_with(&binding.breaker))
            {
                return record(MetricTarget::Active(&binding.gauge.label));
            }
            drop(generation);
            return record(MetricTarget::Retired);
        }
        if load.discovery_load_key.is_some() {
            record(MetricTarget::Active(worker.url()));
            return;
        }
    }
    record(MetricTarget::Unbound);
}

// A clone with an independent breaker can still share the health flag.
pub(super) fn publish_worker_health(worker: &dyn Worker) {
    with_load_label(worker, None, |label| {
        if let MetricTarget::Active(label) = label {
            let _status = worker.load_state().map(|load| load.status.lock());
            RouterMetrics::set_worker_health(label, worker.is_healthy());
        }
    });
}

#[derive(Debug, Default)]
struct SlotState {
    total: usize,
    reports_running: bool,
}

#[derive(Debug, Clone)]
struct WorkerMetricBinding {
    gauge: Arc<WorkerLoadGauge>,
    generation: u64,
    breaker: CircuitBreaker,
    evidence: GenerationEvidence,
}

/// Each registration owns its own clock. A response still in flight can only
/// update the clock it captured at dispatch, even if the worker is reused.
#[derive(Clone, Debug, Default)]
pub(crate) struct GenerationEvidence(Arc<AtomicU64>);

impl GenerationEvidence {
    pub(crate) fn last_generation_ts(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn note_generation_evidence(&self) {
        self.0.fetch_max(
            crate::core::generation_evidence::now_millis(),
            Ordering::Release,
        );
    }
}

/// One registration's metric slot. Replacing a worker at the same URL keeps
/// this gauge alive; removing the URL fences all its outstanding writers.
#[derive(Debug)]
pub(super) struct WorkerLoadGauge {
    pub(super) slot: usize,
    pub(super) label: String,
    key: metrics::Key,
    // Registration takes instance gauge -> generation -> load state.
    // Event readers never reacquire the instance gauge while holding generation.
    // Zero before the first registration and after removal.
    generation: parking_lot::RwLock<u64>,
    state: parking_lot::Mutex<Option<SlotState>>,
}

impl WorkerLoadGauge {
    pub(super) fn new(slot: usize, label: String) -> Self {
        Self {
            slot,
            key: RouterMetrics::worker_load_key(&label),
            label,
            generation: parking_lot::RwLock::new(0),
            state: parking_lot::Mutex::new(Some(SlotState::default())),
        }
    }

    fn publish_load(&self, state: &SlotState) {
        RouterMetrics::set_worker_load_by_key(&self.key, state.total);
        if state.reports_running {
            RouterMetrics::set_running_requests(&self.label, state.total);
        }
    }

    pub(super) fn retire(&self, label_mode: WorkerMetricLabel) {
        *self.generation.write() = 0;
        let mut active = self.state.lock();
        if active.take().is_some_and(|s| s.reports_running) {
            RouterMetrics::set_running_requests(&self.label, 0);
        }
        RouterMetrics::set_worker_load_by_key(&self.key, 0);
        // Only reusable slots need a vacancy marker. URL series keep their last status.
        if label_mode == WorkerMetricLabel::Slot {
            RouterMetrics::clear_worker_status(&self.label);
        }
    }
}

/// Per-instance load state exposed by [`Worker::load_state`].
/// The registry attaches the worker's metric binding at registration.
#[derive(Default)]
pub struct WorkerLoad {
    counter: AtomicUsize,
    gauge: parking_lot::Mutex<Option<Arc<WorkerMetricBinding>>>,
    // Keep concurrent status publishers ordered without serializing counters.
    status: parking_lot::Mutex<()>,
    discovery_load_key: Option<metrics::Key>,
}

impl WorkerLoad {
    pub(crate) fn generation_evidence(&self) -> Option<GenerationEvidence> {
        self.gauge
            .lock()
            .as_ref()
            .map(|binding| binding.evidence.clone())
    }

    fn current(&self) -> usize {
        self.counter.load(Ordering::Relaxed)
    }

    fn update(&self, change: impl FnOnce(usize) -> Option<usize>) {
        let gauge = self.gauge.lock();
        let previous = self.current();
        if let Some(load) = change(previous) {
            self.counter.store(load, Ordering::Relaxed);
            if let Some(binding) = gauge.as_ref() {
                if let Some(active) = binding.gauge.state.lock().as_mut() {
                    // A replaced instance still owns its outstanding load.
                    active.total = active.total - previous + load;
                    binding.gauge.publish_load(active);
                }
            } else if let Some(key) = &self.discovery_load_key {
                RouterMetrics::set_worker_load_by_key(key, load);
            }
        }
    }

    pub(super) fn register(&self, gauge: &Arc<WorkerLoadGauge>, breaker: &CircuitBreaker) {
        let mut attached = self.gauge.lock();
        let mut generation = gauge.generation.write();
        let mut state = gauge.state.lock();
        let active = state.as_mut().expect("registry owns an active slot");
        if !attached
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(&old.gauge, gauge))
        {
            active.total += self.current();
            gauge.publish_load(active);
        }
        // Publish before this generation can receive its first outcome.
        RouterMetrics::set_cb_state(&gauge.label, breaker.observed_state().metric_code());
        *generation += 1;
        // A clone can share load and health but have a separately configured breaker.
        *attached = Some(Arc::new(WorkerMetricBinding {
            gauge: gauge.clone(),
            generation: *generation,
            breaker: breaker.clone(),
            evidence: GenerationEvidence::default(),
        }));
    }

    pub(crate) fn track_running_requests(&self) {
        let attached = self.gauge.lock();
        let Some(binding) = attached.as_ref() else {
            return;
        };
        let gauge = &binding.gauge;
        let generation = gauge.generation.read();
        // A reservation can outlive a same-URL handoff.
        if *generation != binding.generation && self.current() == 0 {
            return;
        }
        let mut state = gauge.state.lock();
        if let Some(active) = state.as_mut().filter(|s| !s.reports_running) {
            active.reports_running = true;
            RouterMetrics::set_running_requests(&gauge.label, active.total);
        }
    }
}

/// Basic worker implementation
#[derive(Clone)]
pub struct BasicWorker {
    metadata: WorkerMetadata,
    dp_size: Option<usize>,
    http_api_key: Option<Arc<str>>,
    grpc_health_api_key: Option<Arc<str>>,
    load: Arc<WorkerLoad>,
    processed_counter: Arc<AtomicUsize>,
    healthy: Arc<AtomicBool>,
    canary: CanaryState,
    consecutive_failures: Arc<AtomicUsize>,
    consecutive_successes: Arc<AtomicUsize>,
    circuit_breaker: CircuitBreaker,
}

impl fmt::Debug for BasicWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BasicWorker")
            .field("metadata", &self.metadata)
            .field("dp_size", &self.dp_size)
            .field("healthy", &self.healthy.load(Ordering::Relaxed))
            .field("circuit_breaker", &self.circuit_breaker)
            .finish()
    }
}

impl BasicWorker {
    pub fn new(url: String, worker_type: WorkerType) -> Self {
        let connection_mode = crate::backend::connection_mode_from_url(&url);
        Self::with_connection_mode(url, worker_type, connection_mode)
    }

    pub fn with_connection_mode(
        url: String,
        worker_type: WorkerType,
        connection_mode: ConnectionMode,
    ) -> Self {
        let metadata = WorkerMetadata {
            url: url.clone(),
            worker_type,
            connection_mode,
            labels: std::collections::HashMap::new(),
            health_config: HealthConfig::default(),
        };

        Self {
            metadata,
            dp_size: None,
            http_api_key: None,
            grpc_health_api_key: None,
            load: Arc::default(),
            processed_counter: Arc::new(AtomicUsize::new(0)),
            healthy: Arc::new(AtomicBool::new(true)),
            canary: CanaryState::default(),
            consecutive_failures: Arc::new(AtomicUsize::new(0)),
            consecutive_successes: Arc::new(AtomicUsize::new(0)),
            circuit_breaker: CircuitBreaker::new(),
        }
    }

    pub fn with_labels(mut self, labels: std::collections::HashMap<String, String>) -> Self {
        self.metadata.labels = labels;
        self
    }

    /// Attach a known DP group size when this worker represents a single-rank endpoint.
    pub fn with_dp_size(mut self, dp_size: usize) -> Self {
        self.dp_size = Some(dp_size.max(1));
        self
    }

    /// Engine-discovered P/D workers are built outside WorkerRegistry.
    pub(crate) fn with_discovery_metrics(mut self) -> Self {
        self.load = Arc::new(WorkerLoad {
            discovery_load_key: Some(RouterMetrics::worker_load_key(self.url())),
            ..WorkerLoad::default()
        });
        self
    }

    pub fn with_health_config(mut self, config: HealthConfig) -> Self {
        self.metadata.health_config = config;
        self
    }

    /// Bind a bearer credential to this worker's HTTP health and generation probes.
    pub fn with_worker_api_key(mut self, api_key: Option<Arc<str>>) -> Self {
        self.http_api_key = api_key;
        self
    }

    /// Use only the key selected by WorkerAuth for this worker's transport.
    pub(crate) fn with_selected_worker_api_key(mut self, api_key: Option<Arc<str>>) -> Self {
        match self.metadata.connection_mode {
            ConnectionMode::Http => self.http_api_key = api_key,
            ConnectionMode::Grpc => self.grpc_health_api_key = api_key,
        }
        self
    }

    pub fn with_circuit_breaker_config(mut self, config: CircuitBreakerConfig) -> Self {
        self.circuit_breaker = CircuitBreaker::with_config(config);
        self
    }

    pub fn normalised_url(&self) -> WorkerResult<&str> {
        if self.url().contains("@") {
            // Need to extract the URL from "http://host:port@dp_rank"
            let parts: Vec<&str> = self.url().split('@').collect();
            if parts.len() != 2 {
                return Err(WorkerError::InvalidUrl {
                    url: self.url().to_string(),
                });
            }
            // Ensure the second part (the dp_rank) can be parsed as an integer
            match parts[1].parse::<usize>() {
                Ok(_) => Ok(parts[0]),
                Err(_) => Err(WorkerError::InvalidUrl {
                    url: self.url().to_string(),
                }),
            }
        } else {
            Ok(self.url())
        }
    }

    async fn check_health_with_rank(&self, rank: Option<usize>) -> WorkerResult<()> {
        use std::time::Duration;

        let health_result: Result<(), String> = match &self.metadata.connection_mode {
            ConnectionMode::Http => {
                // Perform HTTP health check
                let url = self.normalised_url()?;
                let health_url = format!("{}{}", url, self.metadata.health_config.endpoint);
                let timeout = Duration::from_secs(self.metadata.health_config.timeout_secs);

                let request =
                    super::dp_headers::add_dp_rank_header(WORKER_CLIENT.get(&health_url), rank);
                match self
                    .authorize_http_probe(request)
                    .timeout(timeout)
                    .send()
                    .await
                {
                    Ok(response) if response.status().is_success() => Ok(()),
                    Ok(response) => Err(format!("HTTP health status {}", response.status())),
                    Err(error) => Err(error.to_string()),
                }
            }
            ConnectionMode::Grpc => {
                let timeout = Duration::from_secs(self.metadata.health_config.timeout_secs);
                crate::backend::health::check_grpc_health_with_auth(
                    self.url(),
                    self.grpc_health_api_key.as_deref(),
                    timeout,
                )
                .await
            }
        };

        match health_result {
            Ok(()) => {
                // Health check succeeded
                self.consecutive_failures.store(0, Ordering::Release);
                let successes = self.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1;

                // Mark healthy if we've reached the success threshold
                if !self.healthy.load(Ordering::Acquire)
                    && successes >= self.metadata.health_config.success_threshold as usize
                {
                    self.set_healthy(true);
                    self.consecutive_successes.store(0, Ordering::Release);
                }
                Ok(())
            }
            Err(reason) => {
                // Health check failed
                self.consecutive_successes.store(0, Ordering::Release);
                let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;

                // Mark unhealthy if we've reached the failure threshold
                if self.healthy.load(Ordering::Acquire)
                    && failures >= self.metadata.health_config.failure_threshold as usize
                {
                    // Logged once per transition; a rejected key shows as 401.
                    tracing::warn!("Worker {} marked unhealthy: {}", self.metadata.url, reason);
                    self.set_healthy(false);
                    self.consecutive_failures.store(0, Ordering::Release);
                }

                Err(WorkerError::HealthCheckFailed {
                    url: self.metadata.url.clone(),
                    reason: format!("{} (consecutive failures: {})", reason, failures),
                })
            }
        }
    }
}

#[async_trait]
impl Worker for BasicWorker {
    fn url(&self) -> &str {
        &self.metadata.url
    }

    fn worker_type(&self) -> WorkerType {
        self.metadata.worker_type.clone()
    }

    fn connection_mode(&self) -> ConnectionMode {
        self.metadata.connection_mode.clone()
    }

    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.canary.healthy()
    }

    fn set_healthy(&self, healthy: bool) {
        self.canary.update_passive_health(|| {
            self.healthy.store(healthy, Ordering::Release);
            publish_worker_health(self);
        });
    }

    fn canary_state(&self) -> Option<&CanaryState> {
        Some(&self.canary)
    }

    fn authorize_http_probe(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        worker_http_auth(request, self.http_api_key.as_deref())
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.check_health_with_rank(None).await
    }

    fn load(&self) -> usize {
        self.load.current()
    }

    fn increment_load(&self) {
        self.load.update(|load| Some(load + 1));
    }

    fn decrement_load(&self) {
        self.load.update(|load| load.checked_sub(1));
    }

    fn reset_load(&self) {
        self.load.update(|_| Some(0));
    }

    fn load_state(&self) -> Option<&WorkerLoad> {
        Some(&self.load)
    }

    fn processed_requests(&self) -> usize {
        self.processed_counter.load(Ordering::Relaxed)
    }

    fn increment_processed(&self) {
        self.processed_counter.fetch_add(1, Ordering::Relaxed);
    }

    fn metadata(&self) -> &WorkerMetadata {
        &self.metadata
    }

    fn circuit_breaker(&self) -> &CircuitBreaker {
        &self.circuit_breaker
    }

    fn dp_size(&self) -> Option<usize> {
        self.dp_size
    }
}

/// A DP-aware worker that handles data-parallel routing
#[derive(Debug, Clone)]
pub struct DPAwareWorker {
    /// The underlying basic worker
    base_worker: BasicWorker,
    /// DP rank for this worker
    dp_rank: usize,
    /// Total DP size
    dp_size: usize,
    /// Base URL without DP suffix
    base_url: String,
}

impl DPAwareWorker {
    /// Create a new DP-aware worker of any type
    pub fn new(base_url: String, dp_rank: usize, dp_size: usize, worker_type: WorkerType) -> Self {
        // Create URL with DP rank suffix for identification
        let worker_url = format!("{}@{}", base_url, dp_rank);
        let base_worker = BasicWorker::new(worker_url, worker_type);

        Self {
            base_worker,
            dp_rank,
            dp_size,
            base_url,
        }
    }

    pub(crate) fn with_discovery_metrics(mut self) -> Self {
        self.base_worker = self.base_worker.with_discovery_metrics();
        self
    }

    /// Configure the circuit breaker for this worker
    pub fn with_circuit_breaker_config(mut self, config: CircuitBreakerConfig) -> Self {
        self.base_worker = self.base_worker.with_circuit_breaker_config(config);
        self
    }

    /// Configure health check settings for this worker
    pub fn with_health_config(mut self, config: HealthConfig) -> Self {
        self.base_worker = self.base_worker.with_health_config(config);
        self
    }

    /// Bind a bearer credential to this worker's HTTP health and generation probes.
    pub fn with_worker_api_key(mut self, api_key: Option<Arc<str>>) -> Self {
        self.base_worker = self.base_worker.with_worker_api_key(api_key);
        self
    }

    pub(crate) fn with_selected_worker_api_key(mut self, api_key: Option<Arc<str>>) -> Self {
        self.base_worker = self.base_worker.with_selected_worker_api_key(api_key);
        self
    }

    /// Copy the served-model labels of the base URL onto every DP rank: the
    /// ranks share one engine, so they serve the same names.
    pub fn with_labels(mut self, labels: std::collections::HashMap<String, String>) -> Self {
        self.base_worker.metadata.labels.extend(labels);
        self
    }
}

#[async_trait]
impl Worker for DPAwareWorker {
    fn url(&self) -> &str {
        self.base_worker.url()
    }

    fn worker_type(&self) -> WorkerType {
        self.base_worker.worker_type()
    }

    fn connection_mode(&self) -> ConnectionMode {
        self.base_worker.connection_mode()
    }

    fn is_healthy(&self) -> bool {
        self.base_worker.is_healthy()
    }

    fn set_healthy(&self, healthy: bool) {
        self.base_worker.set_healthy(healthy);
    }

    fn canary_state(&self) -> Option<&CanaryState> {
        self.base_worker.canary_state()
    }

    fn authorize_http_probe(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        self.base_worker.authorize_http_probe(request)
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.base_worker
            .check_health_with_rank(self.dp_rank())
            .await
    }

    fn load(&self) -> usize {
        self.base_worker.load()
    }

    fn increment_load(&self) {
        self.base_worker.increment_load();
    }

    fn decrement_load(&self) {
        self.base_worker.decrement_load();
    }

    fn reset_load(&self) {
        self.base_worker.reset_load();
    }

    fn load_state(&self) -> Option<&WorkerLoad> {
        self.base_worker.load_state()
    }

    fn processed_requests(&self) -> usize {
        self.base_worker.processed_requests()
    }

    fn increment_processed(&self) {
        self.base_worker.increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        self.base_worker.metadata()
    }

    fn circuit_breaker(&self) -> &CircuitBreaker {
        self.base_worker.circuit_breaker()
    }

    // DP-aware specific implementations

    fn is_dp_aware(&self) -> bool {
        true
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn dp_rank(&self) -> Option<usize> {
        Some(self.dp_rank)
    }

    fn dp_size(&self) -> Option<usize> {
        Some(self.dp_size)
    }

    async fn prepare_request(&self, req: serde_json::Value) -> WorkerResult<serde_json::Value> {
        // DP-aware routing now uses X-data-parallel-rank header instead of request body modification
        // The header is added at the HTTP client level in router.rs
        Ok(req)
    }

    fn endpoint_url(&self, route: &str) -> String {
        // Use base URL for actual requests
        format!("{}{}", self.base_url, route)
    }
}

/// Worker factory for creating workers of different types
pub struct WorkerFactory;

impl WorkerFactory {
    /// Create a regular worker
    pub fn create_regular(url: String) -> Box<dyn Worker> {
        Box::new(BasicWorker::new(url, WorkerType::Regular))
    }

    /// Create a regular worker with custom circuit breaker configuration
    pub fn create_regular_with_config(
        url: String,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        Box::new(
            BasicWorker::new(url, WorkerType::Regular)
                .with_circuit_breaker_config(circuit_breaker_config),
        )
    }

    /// Create a prefill worker with optional bootstrap port
    pub fn create_prefill(url: String, bootstrap_port: Option<u16>) -> Box<dyn Worker> {
        Box::new(BasicWorker::new(
            url,
            WorkerType::Prefill { bootstrap_port },
        ))
    }

    /// Create a prefill worker with custom circuit breaker configuration
    pub fn create_prefill_with_config(
        url: String,
        bootstrap_port: Option<u16>,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        Box::new(
            BasicWorker::new(url, WorkerType::Prefill { bootstrap_port })
                .with_circuit_breaker_config(circuit_breaker_config),
        )
    }

    /// Create a decode worker
    pub fn create_decode(url: String) -> Box<dyn Worker> {
        Box::new(BasicWorker::new(url, WorkerType::Decode))
    }

    /// Create a decode worker with custom circuit breaker configuration
    pub fn create_decode_with_config(
        url: String,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        Box::new(
            BasicWorker::new(url, WorkerType::Decode)
                .with_circuit_breaker_config(circuit_breaker_config),
        )
    }

    /// Create workers from URLs with automatic type detection
    #[allow(clippy::type_complexity)]
    pub fn create_from_urls(
        regular_urls: Vec<String>,
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
    ) -> (
        Vec<Box<dyn Worker>>,
        Vec<Box<dyn Worker>>,
        Vec<Box<dyn Worker>>,
    ) {
        let regular_workers: Vec<Box<dyn Worker>> =
            regular_urls.into_iter().map(Self::create_regular).collect();

        let prefill_workers: Vec<Box<dyn Worker>> = prefill_urls
            .into_iter()
            .map(|(url, port)| Self::create_prefill(url, port))
            .collect();

        let decode_workers: Vec<Box<dyn Worker>> =
            decode_urls.into_iter().map(Self::create_decode).collect();

        (regular_workers, prefill_workers, decode_workers)
    }

    /// Create a regular worker with custom labels (for multi-router support)
    pub fn create_regular_with_labels(
        url: String,
        labels: std::collections::HashMap<String, String>,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        Self::create_regular_with_labels_and_dp_size(url, labels, circuit_breaker_config, 1)
    }

    pub(crate) fn create_regular_with_labels_and_dp_size(
        url: String,
        labels: std::collections::HashMap<String, String>,
        circuit_breaker_config: CircuitBreakerConfig,
        dp_size: usize,
    ) -> Box<dyn Worker> {
        let mut worker = BasicWorker::new(url, WorkerType::Regular)
            .with_labels(labels)
            .with_circuit_breaker_config(circuit_breaker_config);
        if dp_size > 1 {
            worker = worker.with_dp_size(dp_size);
        }
        Box::new(worker)
    }

    /// Create a prefill worker with labels
    pub fn create_prefill_with_labels(
        url: String,
        bootstrap_port: Option<u16>,
        labels: std::collections::HashMap<String, String>,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        let mut worker = BasicWorker::new(url.clone(), WorkerType::Prefill { bootstrap_port })
            .with_circuit_breaker_config(circuit_breaker_config);

        // Add labels to metadata
        worker.metadata.labels = labels;

        Box::new(worker)
    }

    /// Create a decode worker with labels
    pub fn create_decode_with_labels(
        url: String,
        labels: std::collections::HashMap<String, String>,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> Box<dyn Worker> {
        let mut worker = BasicWorker::new(url.clone(), WorkerType::Decode)
            .with_circuit_breaker_config(circuit_breaker_config);

        // Add labels to metadata
        worker.metadata.labels = labels;

        Box::new(worker)
    }

    /// Create a DP-aware worker of specified type
    pub fn create_dp_aware(
        base_url: String,
        dp_rank: usize,
        dp_size: usize,
        worker_type: WorkerType,
    ) -> Box<dyn Worker> {
        Box::new(DPAwareWorker::new(base_url, dp_rank, dp_size, worker_type))
    }

    /// Create workers based on configuration, expanding to DP replicas if data_parallel_size > 1
    pub fn create_workers(urls: Vec<String>, data_parallel_size: usize) -> Vec<Box<dyn Worker>> {
        if data_parallel_size > 1 {
            // Create DP-aware workers: one worker per URL per DP rank
            urls.into_iter()
                .flat_map(|url| {
                    (0..data_parallel_size).map(move |rank| {
                        Self::create_dp_aware(
                            url.clone(),
                            rank,
                            data_parallel_size,
                            WorkerType::Regular,
                        )
                    })
                })
                .collect()
        } else {
            // Create regular workers (one per URL)
            urls.into_iter()
                .map(|url| Self::create_regular(url))
                .collect()
        }
    }
}

/// Helper trait for collections of workers
pub trait WorkerCollection {
    fn healthy_workers(&self) -> Vec<&dyn Worker>;
    fn total_load(&self) -> usize;
    fn find_worker(&self, url: &str) -> Option<&dyn Worker>;
    fn find_worker_mut(&mut self, url: &str) -> Option<&mut Box<dyn Worker>>;
}

impl WorkerCollection for Vec<Box<dyn Worker>> {
    fn healthy_workers(&self) -> Vec<&dyn Worker> {
        self.iter()
            .filter(|w| w.is_healthy())
            .map(|w| w.as_ref())
            .collect()
    }

    fn total_load(&self) -> usize {
        self.iter().map(|w| w.load()).sum()
    }

    fn find_worker(&self, url: &str) -> Option<&dyn Worker> {
        self.iter().find(|w| w.url() == url).map(|w| w.as_ref())
    }

    fn find_worker_mut(&mut self, url: &str) -> Option<&mut Box<dyn Worker>> {
        self.iter_mut().find(|w| w.url() == url)
    }
}

/// Convert a list of worker URLs to worker trait objects
pub fn urls_to_workers(urls: Vec<String>) -> Vec<Box<dyn Worker>> {
    urls.into_iter()
        .map(WorkerFactory::create_regular)
        .collect()
}

/// Convert worker trait objects back to URLs
pub fn workers_to_urls(workers: &[Box<dyn Worker>]) -> Vec<String> {
    workers.iter().map(|w| w.url().to_string()).collect()
}

/// RAII guard for worker load management
pub struct WorkerLoadGuard<'a> {
    workers: Vec<&'a dyn Worker>,
}

impl<'a> WorkerLoadGuard<'a> {
    /// Create a new load guard for a single worker
    pub fn new(worker: &'a dyn Worker) -> Self {
        worker.increment_load();
        Self {
            workers: vec![worker],
        }
    }

    /// Create a new load guard for multiple workers
    pub fn new_multi(workers: Vec<&'a dyn Worker>) -> Self {
        // Increment load counters for all workers
        for worker in &workers {
            worker.increment_load();
        }
        Self { workers }
    }
}

impl<'a> Drop for WorkerLoadGuard<'a> {
    fn drop(&mut self) {
        // Decrement load counters for all workers
        for worker in &self.workers {
            worker.decrement_load();
        }
    }
}

/// Health checker handle with graceful shutdown
pub struct HealthChecker {
    handle: tokio::task::JoinHandle<()>,
    shutdown: Arc<AtomicBool>,
}

impl fmt::Debug for HealthChecker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HealthChecker")
            .field("shutdown", &self.shutdown.load(Ordering::Relaxed))
            .finish()
    }
}

impl HealthChecker {
    /// Create a new HealthChecker
    pub fn new(handle: tokio::task::JoinHandle<()>, shutdown: Arc<AtomicBool>) -> Self {
        Self { handle, shutdown }
    }

    /// Shutdown the health checker gracefully
    pub async fn shutdown(self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.handle.await;
    }
}

/// Start an async background health checker for a collection of workers
pub fn start_health_checker(
    workers: std::sync::Arc<std::sync::RwLock<Vec<std::sync::Arc<dyn Worker>>>>,
    check_interval_secs: u64,
) -> HealthChecker {
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = shutdown.clone();

    let handle = tokio::spawn(async move {
        let mut interval =
            tokio::time::interval(tokio::time::Duration::from_secs(check_interval_secs));

        loop {
            interval.tick().await;

            // Check for shutdown signal
            if shutdown_clone.load(Ordering::Acquire) {
                tracing::debug!("Health checker shutting down");
                break;
            }

            // Check health of all workers
            let workers_to_check = match workers.read() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => {
                    tracing::error!("Worker lock poisoned: {}", poisoned);
                    continue;
                }
            };

            // Perform health checks concurrently
            let health_checks = workers_to_check.iter().map(|worker| {
                let worker_url = worker.url().to_string();
                let was_healthy = worker.is_healthy();

                async move {
                    match worker.check_health_async().await {
                        Ok(_) => {
                            if !was_healthy {
                                tracing::info!("Worker {} is now healthy", worker_url);
                            }
                        }
                        Err(e) => {
                            if was_healthy {
                                tracing::warn!("Worker {} health check failed: {}", worker_url, e);
                            } else {
                                // Worker was already unhealthy, log at debug level
                                tracing::debug!("Worker {} remains unhealthy: {}", worker_url, e);
                            }
                        }
                    }
                }
            });

            // Execute all health checks concurrently
            futures::future::join_all(health_checks).await;
        }
    });

    HealthChecker { handle, shutdown }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    struct BlockingGauge {
        value: AtomicUsize,
        blocked_once: AtomicBool,
        first_entered: std::sync::mpsc::SyncSender<()>,
        second_entered: std::sync::mpsc::SyncSender<()>,
        release_first: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl metrics::GaugeFn for BlockingGauge {
        fn increment(&self, _: f64) {
            unreachable!()
        }
        fn decrement(&self, _: f64) {
            unreachable!()
        }
        fn set(&self, value: f64) {
            if value == 1.0 && !self.blocked_once.swap(true, Ordering::SeqCst) {
                self.first_entered.send(()).unwrap();
                self.release_first
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            } else if value == 2.0 {
                self.second_entered.send(()).unwrap();
            }
            self.value.store(value as usize, Ordering::SeqCst);
        }
    }
    struct Recorder(Arc<BlockingGauge>);
    impl metrics::Recorder for Recorder {
        fn describe_counter(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn describe_gauge(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn describe_histogram(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn register_counter(
            &self,
            _: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Counter {
            metrics::Counter::noop()
        }
        fn register_histogram(
            &self,
            _: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Histogram {
            metrics::Histogram::noop()
        }
        fn register_gauge(&self, key: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Gauge {
            if key.name() == "vllm_router_worker_load" {
                metrics::Gauge::from_arc(self.0.clone())
            } else {
                metrics::Gauge::noop()
            }
        }
    }

    /// The load gauge is the only externally visible signal for load-accounting
    /// drift; it must follow every transition of the counter.
    #[test]
    fn worker_load_gauge_tracks_every_transition() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);

        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://gauge-worker:8000".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let rendered_load = |handle: &metrics_exporter_prometheus::PrometheusHandle| {
            handle
                .render()
                .lines()
                .find(|line| line.starts_with("vllm_router_worker_load{"))
                .map(str::to_string)
        };

        assert!(
            rendered_load(&handle).is_none(),
            "an untouched worker must not publish a load sample"
        );

        worker.decrement_load();
        assert!(
            rendered_load(&handle).is_none(),
            "decrement at zero must not publish"
        );
        worker.increment_load();
        assert!(rendered_load(&handle).is_none());
        let registry = super::super::WorkerRegistry::new();
        registry.register(worker.clone());
        worker.increment_load();
        assert_eq!(
            rendered_load(&handle).as_deref(),
            Some("vllm_router_worker_load{worker=\"0\"} 2")
        );

        worker.decrement_load();
        assert_eq!(
            rendered_load(&handle).as_deref(),
            Some("vllm_router_worker_load{worker=\"0\"} 1")
        );

        worker.decrement_load();
        assert_eq!(
            rendered_load(&handle).as_deref(),
            Some("vllm_router_worker_load{worker=\"0\"} 0")
        );

        // A saturating decrement at zero releases nothing and must keep the
        // published load at zero rather than going negative.
        worker.decrement_load();
        assert_eq!(
            rendered_load(&handle).as_deref(),
            Some("vllm_router_worker_load{worker=\"0\"} 0")
        );
        assert_eq!(worker.load(), 0);
        worker.increment_load();
        worker.reset_load();
        assert_eq!(worker.load(), 0);
        assert_eq!(
            rendered_load(&handle).as_deref(),
            Some("vllm_router_worker_load{worker=\"0\"} 0")
        );
    }

    #[test]
    fn worker_load_gauge_stays_current_when_clones_publish_concurrently() {
        let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
        let (second_tx, second_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let gauge = Arc::new(BlockingGauge {
            value: AtomicUsize::new(0),
            blocked_once: AtomicBool::new(false),
            first_entered: first_tx,
            second_entered: second_tx,
            release_first: std::sync::Mutex::new(release_rx),
        });
        let recorder = Recorder(gauge.clone());
        let worker = BasicWorker::new("http://concurrent-gauge:8000".into(), WorkerType::Regular);
        let registry = super::super::WorkerRegistry::new();
        registry.register(Arc::new(worker.clone()));
        let worker_clone = worker.clone();
        std::thread::scope(|scope| {
            let first =
                scope.spawn(|| metrics::with_local_recorder(&recorder, || worker.increment_load()));
            first_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let second = scope.spawn(|| {
                metrics::with_local_recorder(&recorder, || worker_clone.increment_load())
            });
            // Without publication ordering the second sample overtakes the blocked
            // first one. With ordering, it waits until the first is released.
            let _ = second_rx.recv_timeout(Duration::from_millis(100));
            release_tx.send(()).unwrap();
            first.join().unwrap();
            second.join().unwrap();
        });
        assert_eq!(worker.load(), 2);
        assert_eq!(gauge.value.load(Ordering::SeqCst), worker.load());
    }

    #[test]
    fn worker_replacement_waits_for_in_progress_load_publication() {
        let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
        let (second_tx, _) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let gauge = Arc::new(BlockingGauge {
            value: AtomicUsize::new(0),
            blocked_once: AtomicBool::new(false),
            first_entered: first_tx,
            second_entered: second_tx,
            release_first: std::sync::Mutex::new(release_rx),
        });
        let recorder = Recorder(gauge.clone());
        let registry = super::super::WorkerRegistry::new();
        let old = Arc::new(BasicWorker::new(
            "http://replacement-gauge:8000".into(),
            WorkerType::Regular,
        ));
        registry.register(old.clone());
        // The next release publishes 1 and blocks inside the recorder.
        old.increment_load();
        old.increment_load();
        let current = Arc::new(BasicWorker::new(old.url().into(), WorkerType::Regular));
        let (registered_tx, registered_rx) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            let release =
                scope.spawn(|| metrics::with_local_recorder(&recorder, || old.decrement_load()));
            first_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let replace = scope.spawn(|| {
                metrics::with_local_recorder(&recorder, || {
                    registry.register(current.clone());
                    registered_tx.send(()).unwrap();
                })
            });
            let completed_while_old_write_blocked =
                registered_rx.recv_timeout(Duration::from_millis(100));
            release_tx.send(()).unwrap();
            release.join().unwrap();
            replace.join().unwrap();
            assert!(completed_while_old_write_blocked.is_err());
        });
        assert_eq!(old.load(), 1);
        assert_eq!(current.load(), 0);
        assert_eq!(gauge.value.load(Ordering::SeqCst), 1);
        // A later old release subtracts only its own reservation.
        metrics::with_local_recorder(&recorder, || old.decrement_load());
        assert_eq!(old.load(), 0);
        assert_eq!(gauge.value.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn slow_policy_recorder_does_not_block_load_updates() {
        let registry = super::super::WorkerRegistry::new();
        let worker = Arc::new(BasicWorker::new("http://busy".into(), WorkerType::Regular));
        registry.register(worker.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            with_metric_label(worker.as_ref(), |target| {
                assert_eq!(target.counter_label(), "0");
                scope.spawn(|| {
                    worker.increment_load();
                    worker.decrement_load();
                    tx.send(()).unwrap();
                });
                rx.recv_timeout(Duration::from_secs(5)).unwrap();
            });
        });
        assert_eq!(worker.load(), 0);
    }

    #[test]
    fn same_worker_metadata_replacement_keeps_indexes_visible() {
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (unused_tx, _) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let recorder = Recorder(Arc::new(BlockingGauge {
            value: AtomicUsize::new(0),
            blocked_once: AtomicBool::new(false),
            first_entered: entered_tx,
            second_entered: unused_tx,
            release_first: std::sync::Mutex::new(release_rx),
        }));
        let registry = super::super::WorkerRegistry::new();
        let decode_worker = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorker::new(url.into(), WorkerType::Decode).with_labels(
                    std::collections::HashMap::from([("model_id".into(), "model-a".into())]),
                ),
            )
        };
        let old = decode_worker("http://replacement:8000");
        let current = decode_worker(old.url());
        let id = registry.register(old.clone());
        registry.register(Arc::new(
            BasicWorker::with_connection_mode(
                "grpc://other:8000".into(),
                WorkerType::Regular,
                ConnectionMode::Grpc,
            )
            .with_labels(std::collections::HashMap::from([(
                "model_id".into(),
                "model-b".into(),
            )])),
        ));
        current.increment_load();

        std::thread::scope(|scope| {
            let replace = scope.spawn(|| {
                metrics::with_local_recorder(&recorder, || registry.register(current.clone()))
            });
            // Inspect the routing pools while initial load publication is blocked.
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let has_model = registry.has_model("model-a");
            let model_workers = registry.get_by_model_fast("model-a");
            let decode_workers = registry.get_decode_workers();
            let http_workers = registry.get_by_connection(&ConnectionMode::Http);
            release_tx.send(()).unwrap();
            assert_eq!(replace.join().unwrap(), id);
            assert!(has_model, "routing must not fall back to the global pool");
            assert_eq!(model_workers.len(), 1);
            assert!(Arc::ptr_eq(&model_workers[0], &old));
            assert_eq!(
                decode_workers.len(),
                1,
                "readiness must see a Decode worker"
            );
            assert!(Arc::ptr_eq(&decode_workers[0], &old));
            assert_eq!(http_workers.len(), 1, "the HTTP pool must stay visible");
            assert!(Arc::ptr_eq(&http_workers[0], &old));
        });

        for indexed in [
            registry.get_by_model_fast("model-a"),
            registry.get_decode_workers(),
            registry.get_by_connection(&ConnectionMode::Http),
        ] {
            assert_eq!(indexed.len(), 1);
            assert!(Arc::ptr_eq(&indexed[0], &current));
        }
    }

    #[test]
    fn model_change_keeps_old_worker_routable_and_counts_admission_during_replacement() {
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (second_tx, _second_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let gauge = Arc::new(BlockingGauge {
            value: AtomicUsize::new(0),
            blocked_once: AtomicBool::new(false),
            first_entered: entered_tx,
            second_entered: second_tx,
            release_first: std::sync::Mutex::new(release_rx),
        });
        let recorder = Recorder(gauge.clone());
        let registry = super::super::WorkerRegistry::new();
        let worker = |url: &str, model: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorker::new(url.into(), WorkerType::Decode).with_labels(
                    std::collections::HashMap::from([("model_id".into(), model.into())]),
                ),
            )
        };
        let old = worker("http://model-handoff:8000", "a");
        let replacement = worker(old.url(), "b");
        let id = registry.register(old.clone());
        registry.register(worker("http://other:8000", "unrelated"));
        replacement.increment_load();

        std::thread::scope(|scope| {
            let replace = scope.spawn(|| {
                metrics::with_local_recorder(&recorder, || registry.register(replacement.clone()))
            });
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let has_old_model = registry.has_model("a");
            let explicit = registry.get_by_model_fast("a");
            let indexed_by_model = registry.get_by_model("a");
            let active = registry.get(&id).unwrap();
            let has_new_model = registry.has_model("b");
            // Admit on the worker selected during the pause. A publication
            // can wait on the recorder, but the reservation must survive cutover.
            let selected = explicit.first().unwrap_or(&active).clone();
            let recorder = &recorder;
            let admit = scope.spawn(move || {
                metrics::with_local_recorder(recorder, || selected.increment_load());
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while old.load() == 0 && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            let admitted_before_cutover = old.load();
            release_tx.send(()).unwrap();
            assert_eq!(replace.join().unwrap(), id);
            admit.join().unwrap();
            assert!(
                has_old_model,
                "model A must not fall back to the global pool"
            );
            assert!(!has_new_model, "model B must not route before cutover");
            assert!(Arc::ptr_eq(&active, &old));
            for workers in [explicit, indexed_by_model] {
                assert_eq!(workers.len(), 1);
                assert!(Arc::ptr_eq(&workers[0], &old));
            }
            assert_eq!(admitted_before_cutover, 1);
        });
        assert!(!registry.has_model("a"));
        let workers = registry.get_by_model_fast("b");
        assert_eq!(workers.len(), 1);
        assert!(Arc::ptr_eq(&workers[0], &replacement));
        assert_eq!(old.load(), 1);
        assert_eq!(replacement.load(), 1);
        assert_eq!(gauge.value.load(Ordering::SeqCst), 2);
        metrics::with_local_recorder(&recorder, || old.decrement_load());
        assert_eq!(gauge.value.load(Ordering::SeqCst), 1);
        metrics::with_local_recorder(&recorder, || replacement.decrement_load());
        assert_eq!(gauge.value.load(Ordering::SeqCst), 0);
    }

    // Test WorkerType
    #[test]
    fn test_worker_type_display() {
        assert_eq!(WorkerType::Regular.to_string(), "Regular");
        assert_eq!(
            WorkerType::Prefill {
                bootstrap_port: Some(8080)
            }
            .to_string(),
            "Prefill(bootstrap:8080)"
        );
        assert_eq!(
            WorkerType::Prefill {
                bootstrap_port: None
            }
            .to_string(),
            "Prefill"
        );
        assert_eq!(WorkerType::Decode.to_string(), "Decode");
    }

    #[test]
    fn test_worker_type_equality() {
        assert_eq!(WorkerType::Regular, WorkerType::Regular);
        assert_ne!(WorkerType::Regular, WorkerType::Decode);
        assert_eq!(
            WorkerType::Prefill {
                bootstrap_port: Some(8080)
            },
            WorkerType::Prefill {
                bootstrap_port: Some(8080)
            }
        );
        assert_ne!(
            WorkerType::Prefill {
                bootstrap_port: Some(8080)
            },
            WorkerType::Prefill {
                bootstrap_port: Some(8081)
            }
        );
    }

    #[test]
    fn test_worker_type_clone() {
        let original = WorkerType::Prefill {
            bootstrap_port: Some(8080),
        };
        let cloned = original.clone();
        assert_eq!(original, cloned);
    }

    // Test HealthConfig
    #[test]
    fn test_health_config_default() {
        let config = HealthConfig::default();
        assert_eq!(config.timeout_secs, 5);
        assert_eq!(config.check_interval_secs, 30);
        assert_eq!(config.endpoint, "/health");
        assert_eq!(config.failure_threshold, 3);
        assert_eq!(config.success_threshold, 2);
    }

    #[test]
    fn test_health_config_custom() {
        let config = HealthConfig {
            timeout_secs: 10,
            check_interval_secs: 60,
            endpoint: "/healthz".to_string(),
            failure_threshold: 5,
            success_threshold: 3,
        };
        assert_eq!(config.timeout_secs, 10);
        assert_eq!(config.check_interval_secs, 60);
        assert_eq!(config.endpoint, "/healthz");
        assert_eq!(config.failure_threshold, 5);
        assert_eq!(config.success_threshold, 3);
    }

    // Test BasicWorker
    #[test]
    fn test_basic_worker_creation() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);
        assert_eq!(worker.url(), "http://test:8080");
        assert_eq!(worker.worker_type(), WorkerType::Regular);
        assert!(worker.is_healthy());
        assert_eq!(worker.load(), 0);
        assert_eq!(worker.processed_requests(), 0);
    }

    #[test]
    fn test_worker_with_labels() {
        let mut labels = std::collections::HashMap::new();
        labels.insert("env".to_string(), "prod".to_string());
        labels.insert("zone".to_string(), "us-west".to_string());

        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular)
            .with_labels(labels.clone());

        assert_eq!(worker.metadata().labels, labels);
    }

    #[test]
    fn test_worker_with_health_config() {
        let custom_config = HealthConfig {
            timeout_secs: 15,
            check_interval_secs: 45,
            endpoint: "/custom-health".to_string(),
            failure_threshold: 4,
            success_threshold: 2,
        };

        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular)
            .with_health_config(custom_config.clone());

        assert_eq!(worker.metadata().health_config.timeout_secs, 15);
        assert_eq!(worker.metadata().health_config.check_interval_secs, 45);
        assert_eq!(worker.metadata().health_config.endpoint, "/custom-health");
    }

    #[test]
    fn test_worker_api_key_is_redacted_from_debug_output() {
        let api_key = "worker-secret";
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular)
            .with_worker_api_key(Some(Arc::from(api_key)));
        let dp_worker =
            DPAwareWorker::new("http://test:8080".to_string(), 0, 2, WorkerType::Regular)
                .with_worker_api_key(Some(Arc::from(api_key)));

        assert!(!format!("{:?}", worker).contains(api_key));
        assert!(!format!("{:?}", dp_worker).contains(api_key));
    }

    // Test Worker trait implementation
    #[test]
    fn test_worker_url() {
        let worker = BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular);
        assert_eq!(worker.url(), "http://worker1:8080");
    }

    #[test]
    fn test_worker_type_getter() {
        let regular = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);
        assert_eq!(regular.worker_type(), WorkerType::Regular);

        let prefill = BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Prefill {
                bootstrap_port: Some(9090),
            },
        );
        assert_eq!(
            prefill.worker_type(),
            WorkerType::Prefill {
                bootstrap_port: Some(9090)
            }
        );

        let decode = BasicWorker::new("http://test:8080".to_string(), WorkerType::Decode);
        assert_eq!(decode.worker_type(), WorkerType::Decode);
    }

    #[test]
    fn test_health_status() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);

        // Initial state is healthy
        assert!(worker.is_healthy());

        // Set unhealthy
        worker.set_healthy(false);
        assert!(!worker.is_healthy());

        // Set healthy again
        worker.set_healthy(true);
        assert!(worker.is_healthy());
    }

    #[test]
    fn test_load_counter_operations() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);

        // Initial load is 0
        assert_eq!(worker.load(), 0);

        // Increment once
        worker.increment_load();
        assert_eq!(worker.load(), 1);

        // Increment twice more
        worker.increment_load();
        worker.increment_load();
        assert_eq!(worker.load(), 3);

        // Decrement once
        worker.decrement_load();
        assert_eq!(worker.load(), 2);

        // Decrement to 0
        worker.decrement_load();
        worker.decrement_load();
        assert_eq!(worker.load(), 0);

        // Decrement below 0 should stay at 0
        worker.decrement_load();
        assert_eq!(worker.load(), 0);
    }

    #[test]
    fn test_processed_counter() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);

        // Initial count is 0
        assert_eq!(worker.processed_requests(), 0);

        // Increment multiple times
        for i in 1..=100 {
            worker.increment_processed();
            assert_eq!(worker.processed_requests(), i);
        }
    }

    // Test concurrent operations
    #[tokio::test]
    async fn test_concurrent_load_increments() {
        let worker = Arc::new(BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Regular,
        ));

        let mut handles = vec![];

        // Spawn 100 tasks incrementing load
        for _ in 0..100 {
            let worker_clone = Arc::clone(&worker);
            let handle = tokio::spawn(async move {
                worker_clone.increment_load();
            });
            handles.push(handle);
        }

        // Wait for all tasks
        for handle in handles {
            handle.await.unwrap();
        }

        // Final count should be 100
        assert_eq!(worker.load(), 100);
    }

    #[tokio::test]
    async fn test_concurrent_load_decrements() {
        let worker = Arc::new(BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Regular,
        ));

        // Set initial load to 100
        for _ in 0..100 {
            worker.increment_load();
        }
        assert_eq!(worker.load(), 100);

        let mut handles = vec![];

        // Spawn 100 tasks decrementing load
        for _ in 0..100 {
            let worker_clone = Arc::clone(&worker);
            let handle = tokio::spawn(async move {
                worker_clone.decrement_load();
            });
            handles.push(handle);
        }

        // Wait for all tasks
        for handle in handles {
            handle.await.unwrap();
        }

        // Final count should be 0
        assert_eq!(worker.load(), 0);
    }

    #[tokio::test]
    async fn test_concurrent_health_updates() {
        let worker = Arc::new(BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Regular,
        ));

        let mut handles = vec![];

        // Spawn threads randomly setting health status
        for i in 0..100 {
            let worker_clone = Arc::clone(&worker);
            let handle = tokio::spawn(async move {
                worker_clone.set_healthy(i % 2 == 0);
                tokio::time::sleep(Duration::from_micros(10)).await;
            });
            handles.push(handle);
        }

        // Wait for all tasks
        for handle in handles {
            handle.await.unwrap();
        }
    }

    // Test WorkerFactory
    #[test]
    fn test_create_regular_worker() {
        let worker = WorkerFactory::create_regular("http://regular:8080".to_string());
        assert_eq!(worker.url(), "http://regular:8080");
        assert_eq!(worker.worker_type(), WorkerType::Regular);
    }

    #[test]
    fn test_create_prefill_worker() {
        // With bootstrap port
        let worker1 = WorkerFactory::create_prefill("http://prefill:8080".to_string(), Some(9090));
        assert_eq!(worker1.url(), "http://prefill:8080");
        assert_eq!(
            worker1.worker_type(),
            WorkerType::Prefill {
                bootstrap_port: Some(9090)
            }
        );

        // Without bootstrap port
        let worker2 = WorkerFactory::create_prefill("http://prefill:8080".to_string(), None);
        assert_eq!(
            worker2.worker_type(),
            WorkerType::Prefill {
                bootstrap_port: None
            }
        );
    }

    #[test]
    fn test_create_decode_worker() {
        let worker = WorkerFactory::create_decode("http://decode:8080".to_string());
        assert_eq!(worker.url(), "http://decode:8080");
        assert_eq!(worker.worker_type(), WorkerType::Decode);
    }

    #[test]
    fn test_create_from_urls() {
        let regular_urls = vec![
            "http://regular1:8080".to_string(),
            "http://regular2:8080".to_string(),
        ];
        let prefill_urls = vec![
            ("http://prefill1:8080".to_string(), Some(9090)),
            ("http://prefill2:8080".to_string(), None),
        ];
        let decode_urls = vec![
            "http://decode1:8080".to_string(),
            "http://decode2:8080".to_string(),
        ];

        let (regular, prefill, decode) =
            WorkerFactory::create_from_urls(regular_urls, prefill_urls, decode_urls);

        assert_eq!(regular.len(), 2);
        assert_eq!(prefill.len(), 2);
        assert_eq!(decode.len(), 2);

        assert_eq!(regular[0].url(), "http://regular1:8080");
        assert_eq!(prefill[0].url(), "http://prefill1:8080");
        assert_eq!(decode[0].url(), "http://decode1:8080");
    }

    // Test WorkerCollection trait
    #[test]
    fn test_healthy_workers_filter() {
        let workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
            WorkerFactory::create_regular("http://w3:8080".to_string()),
        ];

        // Set some workers unhealthy
        workers[0].set_healthy(false);
        workers[2].set_healthy(false);

        let healthy = workers.healthy_workers();
        assert_eq!(healthy.len(), 1);
        assert_eq!(healthy[0].url(), "http://w2:8080");
    }

    #[test]
    fn test_total_load_calculation() {
        let workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
            WorkerFactory::create_regular("http://w3:8080".to_string()),
        ];

        // Set different loads
        workers[0].increment_load();
        workers[0].increment_load(); // load = 2

        workers[1].increment_load();
        workers[1].increment_load();
        workers[1].increment_load(); // load = 3

        workers[2].increment_load(); // load = 1

        assert_eq!(workers.total_load(), 6);
    }

    #[test]
    fn test_find_worker() {
        let workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
            WorkerFactory::create_regular("http://w3:8080".to_string()),
        ];

        // Found case
        let found = workers.find_worker("http://w2:8080");
        assert!(found.is_some());
        assert_eq!(found.unwrap().url(), "http://w2:8080");

        // Not found case
        let not_found = workers.find_worker("http://w4:8080");
        assert!(not_found.is_none());
    }

    #[test]
    fn test_find_worker_mut() {
        let mut workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
        ];

        // Find and modify
        if let Some(worker) = workers.find_worker_mut("http://w1:8080") {
            worker.set_healthy(false);
        }

        // Verify modification
        assert!(!workers[0].is_healthy());
        assert!(workers[1].is_healthy());
    }

    // Test WorkerLoadGuard
    #[test]
    fn test_load_guard_single_worker() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);
        assert_eq!(worker.load(), 0);

        {
            let _guard = WorkerLoadGuard::new(&worker);
            assert_eq!(worker.load(), 1);
        }

        // Guard dropped, load decremented
        assert_eq!(worker.load(), 0);
    }

    #[test]
    fn test_load_guard_multiple_workers() {
        let workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
            WorkerFactory::create_regular("http://w3:8080".to_string()),
        ];

        let worker_refs: Vec<&dyn Worker> = workers.iter().map(|w| w.as_ref()).collect();

        {
            let _guard = WorkerLoadGuard::new_multi(worker_refs);
            // All loads incremented
            assert_eq!(workers[0].load(), 1);
            assert_eq!(workers[1].load(), 1);
            assert_eq!(workers[2].load(), 1);
        }

        // All loads decremented
        assert_eq!(workers[0].load(), 0);
        assert_eq!(workers[1].load(), 0);
        assert_eq!(workers[2].load(), 0);
    }

    #[test]
    fn test_load_guard_panic_safety() {
        let worker = Arc::new(BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Regular,
        ));
        assert_eq!(worker.load(), 0);

        // Clone for use inside catch_unwind
        let worker_clone = Arc::clone(&worker);

        // Use AssertUnwindSafe wrapper for the test
        // This is safe because we're only testing the load counter behavior.
        use std::panic::AssertUnwindSafe;

        // This will panic, but the guard should still clean up
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = WorkerLoadGuard::new(worker_clone.as_ref());
            assert_eq!(worker_clone.load(), 1);
            panic!("Test panic");
        }));

        // Verify panic occurred
        assert!(result.is_err());

        // Load should be decremented even after panic
        assert_eq!(worker.load(), 0);
    }

    // Test helper functions
    #[test]
    fn test_urls_to_workers() {
        let urls = vec!["http://w1:8080".to_string(), "http://w2:8080".to_string()];

        let workers = urls_to_workers(urls);
        assert_eq!(workers.len(), 2);
        assert_eq!(workers[0].url(), "http://w1:8080");
        assert_eq!(workers[1].url(), "http://w2:8080");
        assert_eq!(workers[0].worker_type(), WorkerType::Regular);
    }

    #[test]
    fn test_workers_to_urls() {
        let workers: Vec<Box<dyn Worker>> = vec![
            WorkerFactory::create_regular("http://w1:8080".to_string()),
            WorkerFactory::create_regular("http://w2:8080".to_string()),
        ];

        let urls = workers_to_urls(&workers);
        assert_eq!(urls, vec!["http://w1:8080", "http://w2:8080"]);
    }

    // Test synchronous health check wrapper
    #[test]
    fn test_check_health_sync_wrapper() {
        // We can't easily test the actual HTTP call without mocking,
        // but we can verify the sync wrapper works
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);

        // This will fail because there's no server at this URL,
        // but it tests that the sync wrapper doesn't panic
        let result = worker.check_health();
        assert!(result.is_err());
    }

    // Performance test for load counter
    #[test]
    fn test_load_counter_performance() {
        use std::time::Instant;

        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);
        let iterations = 1_000_000;

        let start = Instant::now();
        for _ in 0..iterations {
            worker.increment_load();
        }
        let duration = start.elapsed();

        let ops_per_sec = iterations as f64 / duration.as_secs_f64();
        println!("Load counter operations per second: {:.0}", ops_per_sec);

        // Should be well over 1M ops/sec
        assert!(ops_per_sec > 1_000_000.0);
    }

    // ===== Tests for DPAwareWorker =====

    #[test]
    fn test_dp_aware_worker_creation() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 2, 4, WorkerType::Regular);

        assert_eq!(dp_worker.url(), "http://worker1:8080@2");
        assert_eq!(dp_worker.base_url(), "http://worker1:8080");
        assert!(dp_worker.is_dp_aware());
        assert_eq!(dp_worker.dp_rank(), Some(2));
        assert_eq!(dp_worker.dp_size(), Some(4));
        assert_eq!(dp_worker.worker_type(), WorkerType::Regular);
    }

    #[test]
    fn test_dp_aware_worker_creation_prefill() {
        let dp_worker = DPAwareWorker::new(
            "http://worker1:8080".to_string(),
            1,
            2,
            WorkerType::Prefill {
                bootstrap_port: Some(9090),
            },
        );

        assert_eq!(dp_worker.url(), "http://worker1:8080@1");
        assert!(dp_worker.is_dp_aware());
        assert_eq!(
            dp_worker.worker_type(),
            WorkerType::Prefill {
                bootstrap_port: Some(9090)
            }
        );
    }

    #[test]
    fn test_dp_aware_worker_creation_decode() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 0, 4, WorkerType::Decode);

        assert_eq!(dp_worker.url(), "http://worker1:8080@0");
        assert!(dp_worker.is_dp_aware());
        assert_eq!(dp_worker.worker_type(), WorkerType::Decode);
    }

    #[tokio::test]
    async fn test_dp_aware_prepare_request() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 3, 8, WorkerType::Regular);

        let original_req = serde_json::json!({
            "prompt": "Hello",
            "max_tokens": 100
        });

        let prepared_req = dp_worker.prepare_request(original_req).await.unwrap();

        assert_eq!(prepared_req["prompt"], "Hello");
        assert_eq!(prepared_req["max_tokens"], 100);
        // data_parallel_rank is no longer added to request body, it's sent as X-data-parallel-rank header
        assert!(prepared_req["data_parallel_rank"].is_null());
    }

    #[tokio::test]
    async fn test_dp_aware_prepare_request_passthrough() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 0, 4, WorkerType::Regular);

        // Any JSON should pass through unchanged
        let req = serde_json::json!("not an object");
        let result = dp_worker.prepare_request(req.clone()).await;

        assert!(result.is_ok());
        assert_eq!(result.unwrap(), req);
    }

    #[test]
    fn test_dp_aware_endpoint_url() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 1, 4, WorkerType::Regular);

        assert_eq!(
            dp_worker.endpoint_url("/generate"),
            "http://worker1:8080/generate"
        );
        assert_eq!(
            dp_worker.endpoint_url("/health"),
            "http://worker1:8080/health"
        );
    }

    #[test]
    fn test_dp_aware_endpoint_url_ipv6() {
        let dp_worker = DPAwareWorker::new(
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009".to_string(),
            2,
            4,
            WorkerType::Regular,
        );

        // url() includes the @rank suffix (used for worker identification/registry)
        assert_eq!(
            dp_worker.url(),
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009@2"
        );

        // base_url() strips the @rank suffix (used for actual HTTP requests)
        assert_eq!(
            dp_worker.base_url(),
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009"
        );

        // endpoint_url() uses base_url, not url(), to construct request URLs
        assert_eq!(
            dp_worker.endpoint_url("/inference/v1/generate"),
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009/inference/v1/generate"
        );

        assert_eq!(dp_worker.dp_rank(), Some(2));
        assert_eq!(dp_worker.dp_size(), Some(4));
        assert!(dp_worker.is_dp_aware());
    }

    #[test]
    fn test_dp_aware_endpoint_url_hostname_port() {
        // Regression test: hostname:port URLs with @rank suffix must NOT be parsed
        // as HTTP userinfo (user:pass@host). Using DPAwareWorker ensures that
        // endpoint_url() uses the clean base_url without @rank.
        let dp_worker =
            DPAwareWorker::new("http://node1:8087".to_string(), 1, 4, WorkerType::Regular);

        // url() includes @rank for identification
        assert_eq!(dp_worker.url(), "http://node1:8087@1");

        // base_url() is clean — no @rank suffix
        assert_eq!(dp_worker.base_url(), "http://node1:8087");

        // endpoint_url() must produce a URL without @rank to avoid userinfo parsing
        // (http://node1:8087@1/v1/completions would be parsed as user=node1, pass=8087, host=1)
        assert_eq!(
            dp_worker.endpoint_url("/v1/completions"),
            "http://node1:8087/v1/completions"
        );

        assert_eq!(dp_worker.dp_rank(), Some(1));
        assert_eq!(dp_worker.dp_size(), Some(4));
        assert!(dp_worker.is_dp_aware());
    }

    #[test]
    fn test_dp_aware_worker_with_configs() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            success_threshold: 1,
            timeout_duration: std::time::Duration::from_secs(30),
            window_duration: std::time::Duration::from_secs(60),
        };
        let health = HealthConfig {
            timeout_secs: 10,
            check_interval_secs: 5,
            endpoint: "/health".to_string(),
            failure_threshold: 3,
            success_threshold: 1,
        };

        let dp_worker =
            DPAwareWorker::new("http://node1:8087".to_string(), 2, 4, WorkerType::Decode)
                .with_circuit_breaker_config(config)
                .with_health_config(health);

        assert_eq!(dp_worker.base_url(), "http://node1:8087");
        assert_eq!(
            dp_worker.endpoint_url("/v1/completions"),
            "http://node1:8087/v1/completions"
        );
        assert_eq!(dp_worker.dp_rank(), Some(2));
        assert_eq!(dp_worker.metadata().health_config.timeout_secs, 10);
        assert!(dp_worker.is_available());
    }

    #[test]
    fn test_dp_aware_worker_delegated_methods() {
        let dp_worker =
            DPAwareWorker::new("http://worker1:8080".to_string(), 0, 2, WorkerType::Regular);

        // Test health status
        assert!(dp_worker.is_healthy());
        dp_worker.set_healthy(false);
        assert!(!dp_worker.is_healthy());

        // Test load tracking
        assert_eq!(dp_worker.load(), 0);
        dp_worker.increment_load();
        assert_eq!(dp_worker.load(), 1);
        dp_worker.decrement_load();
        assert_eq!(dp_worker.load(), 0);

        // Test processed tracking
        assert_eq!(dp_worker.processed_requests(), 0);
        dp_worker.increment_processed();
        assert_eq!(dp_worker.processed_requests(), 1);
    }

    /// A DP-aware worker's health check must pin the logical rank it stands for.
    ///
    /// Without `X-data-parallel-rank` the probe lands on whichever engine the
    /// worker happens to pick, so one bad rank can be reported as healthy (or a
    /// good one as failing) and the health checker flips the wrong unit. The
    /// threshold bookkeeping that acts on the probe is asserted alongside it,
    /// because pinning the rank must not change when health flips.
    #[tokio::test]
    async fn test_dp_aware_health_check_pins_rank_and_applies_thresholds() {
        use axum::response::IntoResponse;
        use axum::{
            extract::State,
            http::{HeaderMap, StatusCode},
            routing::get,
            Router,
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::Arc as StdArc;

        /// Sentinel for "the probe carried no rank header at all".
        const NO_RANK: usize = usize::MAX;

        struct MockHealth {
            healthy: AtomicBool,
            rank_header: AtomicUsize,
            hits: AtomicUsize,
        }

        async fn health_handler(
            State(mock): State<StdArc<MockHealth>>,
            headers: HeaderMap,
        ) -> axum::response::Response {
            mock.hits.fetch_add(1, Ordering::SeqCst);
            assert_eq!(headers["authorization"], "Bearer test-key");
            let rank = headers
                .get(crate::core::dp_headers::DP_RANK_HEADER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(NO_RANK);
            mock.rank_header.store(rank, Ordering::SeqCst);

            if mock.healthy.load(Ordering::SeqCst) {
                StatusCode::OK.into_response()
            } else {
                StatusCode::SERVICE_UNAVAILABLE.into_response()
            }
        }

        let mock = StdArc::new(MockHealth {
            healthy: AtomicBool::new(true),
            rank_header: AtomicUsize::new(NO_RANK),
            hits: AtomicUsize::new(0),
        });
        let app = Router::new()
            .route("/health", get(health_handler))
            .with_state(mock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        const RANK: usize = 3;
        let worker = DPAwareWorker::new(
            format!("http://127.0.0.1:{}", port),
            RANK,
            4,
            WorkerType::Regular,
        )
        .with_worker_api_key(Some(StdArc::from("test-key")))
        .with_health_config(HealthConfig {
            timeout_secs: 5,
            check_interval_secs: 1,
            endpoint: "/health".to_string(),
            failure_threshold: 2,
            success_threshold: 2,
        });
        assert!(worker.is_healthy(), "a worker starts healthy");

        // (a) The probe reaches `/health` and carries this worker's rank.
        assert!(worker.check_health_async().await.is_ok());
        assert_eq!(
            mock.rank_header.load(Ordering::SeqCst),
            RANK,
            "the DP-aware health probe must pin X-data-parallel-rank to its rank"
        );

        // (b) Threshold bookkeeping still flips health exactly at the
        // configured thresholds.
        mock.healthy.store(false, Ordering::SeqCst);
        assert!(worker.check_health_async().await.is_err());
        assert!(
            worker.is_healthy(),
            "one failure must not flip health at failure_threshold=2"
        );
        assert!(worker.check_health_async().await.is_err());
        assert!(
            !worker.is_healthy(),
            "two consecutive failures must mark the worker unhealthy"
        );

        mock.healthy.store(true, Ordering::SeqCst);
        assert!(worker.check_health_async().await.is_ok());
        assert!(
            !worker.is_healthy(),
            "one success must not flip health at success_threshold=2"
        );
        assert!(worker.check_health_async().await.is_ok());
        assert!(
            worker.is_healthy(),
            "two consecutive successes must mark the worker healthy again"
        );
        assert!(
            mock.hits.load(Ordering::SeqCst) >= 5,
            "every probe must reach /health"
        );
    }

    /// The inference probe's skip rule depends on this contract: no evidence
    /// until a real generation is noted, fresh evidence while inside the window,
    /// and expiry once the window passes — that expiry is what lets a stalled
    /// worker be probed again instead of being skipped forever.
    #[tokio::test]
    async fn test_generation_evidence_is_fresh_only_while_it_is_recent() {
        let worker = Arc::new(BasicWorker::new(
            "http://test:8080".to_string(),
            WorkerType::Regular,
        ));
        let registry = super::super::WorkerRegistry::new();
        registry.register(worker.clone());

        assert_eq!(worker.last_generation_ts(), 0, "no generation seen yet");
        assert!(
            !worker.has_fresh_generation_evidence(60_000),
            "a worker that never served must not be skipped by the probe"
        );

        worker.note_generation_evidence();
        assert!(worker.last_generation_ts() > 0);
        assert!(
            worker.has_fresh_generation_evidence(60_000),
            "evidence inside the window must qualify the worker for a skip"
        );
        assert!(
            !worker.has_fresh_generation_evidence(0),
            "a zero-length window must not count anything as fresh"
        );

        // Recording again must not move the evidence clock backwards.
        let first = worker.last_generation_ts();
        worker.note_generation_evidence();
        assert!(worker.last_generation_ts() >= first);
    }

    // ===== Tests for WorkerFactory async methods =====

    #[tokio::test]
    async fn test_factory_create_dp_aware() {
        let worker = WorkerFactory::create_dp_aware(
            "http://worker1:8080".to_string(),
            1,
            4,
            WorkerType::Regular,
        );

        assert_eq!(worker.url(), "http://worker1:8080@1");
        assert!(worker.is_dp_aware());
        assert_eq!(worker.dp_rank(), Some(1));
        assert_eq!(worker.dp_size(), Some(4));
        assert_eq!(worker.worker_type(), WorkerType::Regular);
    }

    #[tokio::test]
    async fn test_factory_create_dp_aware_prefill() {
        let worker = WorkerFactory::create_dp_aware(
            "http://worker1:8080".to_string(),
            0,
            2,
            WorkerType::Prefill {
                bootstrap_port: Some(8090),
            },
        );

        assert_eq!(worker.url(), "http://worker1:8080@0");
        assert!(worker.is_dp_aware());
        assert_eq!(
            worker.worker_type(),
            WorkerType::Prefill {
                bootstrap_port: Some(8090)
            }
        );
    }

    #[test]
    fn test_factory_create_workers_regular() {
        let urls = vec!["http://w1:8080".to_string(), "http://w2:8080".to_string()];

        // Test with data_parallel_size=1 (no DP expansion)
        let workers = WorkerFactory::create_workers(urls, 1);

        assert_eq!(workers.len(), 2);
        assert!(!workers[0].is_dp_aware());
        assert!(!workers[1].is_dp_aware());
        assert_eq!(workers[0].url(), "http://w1:8080");
        assert_eq!(workers[1].url(), "http://w2:8080");
    }

    #[test]
    fn test_factory_create_workers_with_dp() {
        let urls = vec!["http://w1:8080".to_string(), "http://w2:8080".to_string()];

        // Test with data_parallel_size=4 (should create 4 replicas per URL)
        let workers = WorkerFactory::create_workers(urls, 4);

        assert_eq!(workers.len(), 8); // 2 URLs × 4 replicas = 8 workers

        // First 4 workers should be for w1:8080
        for (i, worker) in workers.iter().enumerate().take(4) {
            assert!(worker.is_dp_aware());
            assert_eq!(worker.base_url(), "http://w1:8080");
            assert_eq!(worker.dp_rank(), Some(i));
            assert_eq!(worker.dp_size(), Some(4));
        }

        // Next 4 workers should be for w2:8080
        for (idx, worker) in workers.iter().enumerate().skip(4).take(4) {
            assert!(worker.is_dp_aware());
            assert_eq!(worker.base_url(), "http://w2:8080");
            assert_eq!(worker.dp_rank(), Some(idx - 4));
            assert_eq!(worker.dp_size(), Some(4));
        }
    }

    // ===== Circuit Breaker Integration Tests =====

    #[test]
    fn test_worker_circuit_breaker() {
        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular);

        // Initial state should be available
        assert!(worker.is_available());
        assert_eq!(
            worker.circuit_breaker().state(),
            crate::core::CircuitState::Closed
        );

        // Record some failures
        worker.record_outcome(false);
        worker.record_outcome(false);

        // Still available (default threshold is 5)
        assert!(worker.is_available());

        // Record more failures to open circuit
        worker.record_outcome(false);
        worker.record_outcome(false);
        worker.record_outcome(false);

        // Circuit should be open, worker not available
        assert!(!worker.is_available());
        assert!(worker.is_healthy()); // Still healthy
        assert!(!worker.circuit_breaker().can_execute()); // But circuit is open
    }

    #[test]
    fn test_worker_with_circuit_breaker_config() {
        let config = crate::core::CircuitBreakerConfig {
            failure_threshold: 2,
            success_threshold: 1,
            timeout_duration: Duration::from_millis(100),
            window_duration: Duration::from_secs(60),
        };

        let worker = BasicWorker::new("http://test:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(config);

        // Should open after 2 failures
        worker.record_outcome(false);
        assert!(worker.is_available());
        worker.record_outcome(false);
        assert!(!worker.is_available());

        // Wait for timeout
        thread::sleep(Duration::from_millis(150));

        // Should be half-open
        assert!(worker.is_available());
        assert_eq!(
            worker.circuit_breaker().state(),
            crate::core::CircuitState::HalfOpen
        );

        // Success should close it
        worker.record_outcome(true);
        assert_eq!(
            worker.circuit_breaker().state(),
            crate::core::CircuitState::Closed
        );
    }

    #[test]
    fn test_dp_aware_worker_circuit_breaker() {
        let dp_worker =
            DPAwareWorker::new("http://worker:8080".to_string(), 0, 2, WorkerType::Regular);

        // Should have circuit breaker
        assert!(dp_worker.is_available());

        // Record failures
        for _ in 0..5 {
            dp_worker.record_outcome(false);
        }

        // Should not be available
        assert!(!dp_worker.is_available());
        assert_eq!(
            dp_worker.circuit_breaker().state(),
            crate::core::CircuitState::Open
        );
    }

    // ===== Integration tests =====

    #[tokio::test]
    async fn test_mixed_worker_types() {
        // Create a mix of worker types
        let regular = WorkerFactory::create_regular("http://regular:8080".to_string());
        let prefill = WorkerFactory::create_prefill("http://prefill:8080".to_string(), Some(9090));
        let decode = WorkerFactory::create_decode("http://decode:8080".to_string());
        let dp_aware_regular =
            WorkerFactory::create_dp_aware("http://dp:8080".to_string(), 0, 2, WorkerType::Regular);
        let dp_aware_prefill = WorkerFactory::create_dp_aware(
            "http://dp-prefill:8080".to_string(),
            1,
            2,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let dp_aware_decode = WorkerFactory::create_dp_aware(
            "http://dp-decode:8080".to_string(),
            0,
            4,
            WorkerType::Decode,
        );

        let workers: Vec<Box<dyn Worker>> = vec![
            regular,
            prefill,
            decode,
            dp_aware_regular,
            dp_aware_prefill,
            dp_aware_decode,
        ];

        // Test that they all implement Worker trait properly
        for worker in &workers {
            assert!(worker.is_healthy());
            assert_eq!(worker.load(), 0);
            assert_eq!(worker.processed_requests(), 0);
        }

        // Test specific behaviors
        assert!(!workers[0].is_dp_aware()); // regular
        assert!(!workers[1].is_dp_aware()); // prefill
        assert!(!workers[2].is_dp_aware()); // decode
        assert!(workers[3].is_dp_aware()); // dp_aware_regular
        assert!(workers[4].is_dp_aware()); // dp_aware_prefill
        assert!(workers[5].is_dp_aware()); // dp_aware_decode

        // Test worker types
        assert_eq!(workers[0].worker_type(), WorkerType::Regular);
        assert_eq!(
            workers[1].worker_type(),
            WorkerType::Prefill {
                bootstrap_port: Some(9090)
            }
        );
        assert_eq!(workers[2].worker_type(), WorkerType::Decode);
        assert_eq!(workers[3].worker_type(), WorkerType::Regular);
        assert_eq!(
            workers[4].worker_type(),
            WorkerType::Prefill {
                bootstrap_port: None
            }
        );
        assert_eq!(workers[5].worker_type(), WorkerType::Decode);
    }

    #[test]
    fn dp_aware_workers_keep_their_served_model_labels() {
        // Every rank of a DP endpoint answers for the same engine, so the
        // served-model labels probed from the base URL must survive onto each
        // rank. Without them model_id stays "unknown" and an adapter name in
        // `model` is mistaken for the base model.
        let mut labels = std::collections::HashMap::new();
        labels.insert("model_id".to_string(), "Qwen3.5-4B".to_string());
        labels.insert("served_model_aliases".to_string(), "qwen".to_string());
        let worker = DPAwareWorker::new("http://host:8000".to_string(), 1, 2, WorkerType::Regular)
            .with_labels(std::collections::HashMap::from([(
                "pool".into(),
                "test".into(),
            )]))
            .with_labels(labels);
        assert_eq!(worker.metadata().labels["pool"], "test");

        assert_eq!(worker.model_id(), "Qwen3.5-4B");
        assert_eq!(worker.metadata().labels["served_model_aliases"], "qwen");
    }
}
