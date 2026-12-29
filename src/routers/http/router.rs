mod dispatch;
mod membership;
mod placement;
mod program_placement;
mod runtime;
mod typed_placement;

use super::completion_route::{prepare_completion_route, reject_full_report, CompletionRoute};
use super::kv_aware_history::HistoryAttempt;
use super::program_adapter::{prepare_stream_usage_body, ProgramCompletion};
use crate::backend::health::check_grpc_health_within;
use crate::backend::preprocess::{http_cache_read_fallback, prepare_http_kv_inputs};
use crate::backend::token_count::{
    client_token_ids_fingerprint, exact_prompt_tokens_from_json, prepared_chat_fingerprint,
};
use crate::backend::{stream_output::OutputFrameProducer, PrepareError};
use crate::config::types::RetryConfig;
use crate::core::worker::{
    fetch_worker_load, flush_worker_cache, worker_get, UNLABELED_WORKER_MODEL_ID,
};
use crate::core::worker_canary::UserTraffic;
use crate::core::{
    is_retryable_status, BasicWorker, CircuitBreakerConfig, DPAwareWorker, HealthConfig,
    RetryExecutor, Worker, WorkerRegistry, WorkerType,
};
use crate::kv_index::{discovery::inferred_lora_name, KvIndexSupervisor};
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::kv_index::{discovery::WorkerRegistration, WorkerKvInfo};
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::regular::{LegacyText, RegularRequest};
use crate::policies::KvRequestTokens;
use crate::policies::{kv_aware_ops, HistoryPlugin, LoadBalancingPolicy, PolicyRegistry};
use crate::program_core::{
    ArrivalTokenFacts, BackendObservationProvider, ProgramIdentity, ProgramSchedulerConfig,
    ProgramTarget, ScheduleError, TokenFacts, VllmMetricsObservationProvider,
};
use crate::protocols::anthropic::MessagesRequest;
use crate::protocols::spec::{
    ChatCompletionRequest, CompletionRequest, EmbeddingRequest, GenerateRequest, GenerationRequest,
    GrpcRequestRef, InferenceGenerateRequest, RerankRequest, RerankResponse, RerankResult,
    ResponsesRequest,
};
use crate::request_identity::{resolve_affinity_identity, IdentityFields};
use crate::routers::header_utils;
use crate::routers::http::dp_utils;
use crate::routers::program::ProgramScheduler;
use crate::routers::{RouterTrait, WorkerManagement};
use crate::token_estimator::{MomentumTokenEstimator, TokenEstimateScope};
use axum::body::to_bytes;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{Stream, StreamExt};
use parking_lot::Mutex;
use placement::Destination;
use program_placement::ProgramPlacement;
use reqwest::Client;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use runtime::hold_load_until_body_done;
use runtime::WorkerAttempt;
use runtime::{hold_request_load_until_body_done, RequestLoadGuard};
use std::borrow::Cow;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, info, warn, Instrument};

/// Number of upstream body chunks the Router is willing to hold on behalf of a
/// client that is not reading.
///
/// The forwarding task hands bytes over one chunk at a time, so this queue is
/// the only Router-owned buffer on a streaming response. When it is unbounded
/// the task pulls from the worker as fast as the worker produces, no matter how
/// fast the client reads, and a stalled reader turns into unbounded memory.
///
/// This bounds the number of held chunks, not bytes: Router-owned memory on a
/// stalled stream is up to `SSE_FORWARD_QUEUE_CHUNKS * max_chunk_size` plus the
/// socket buffers, and nothing here caps how large a single upstream chunk can
/// be. Size it as a queue depth, not as an RSS ceiling.
const SSE_FORWARD_QUEUE_CHUNKS: usize = 8;

/// The forwarding outcome, shared by the producer and the response body.
///
/// The forwarder can be parked on a full queue when the worker's stream fails,
/// and it must not wait for a slot: the request is over, so its accounting has
/// to finish. Recording the failure in a slot that never blocks lets the
/// forwarder end immediately while the body still reports a truncated stream
/// rather than a clean end of body. The body reads the slot only once the queue
/// is drained, so the frames already handed over still reach the client first.
/// `fail()` must be followed by dropping `SseForward`: closing its sender wakes
/// the body, which does not have a separate waker for this slot.
struct SseForwardState {
    terminal: Mutex<Option<String>>,
    route: String,
    stop_recorded: AtomicBool,
}

impl SseForwardState {
    fn set_error(&self, message: String) {
        let mut slot = self.terminal.lock();
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    fn take_error(&self) -> Option<String> {
        self.terminal.lock().take()
    }

    fn record_stop(&self, reason: &'static str) {
        if !self.stop_recorded.swap(true, Ordering::Relaxed) {
            RouterMetrics::record_sse_forward_stop(&self.route, reason);
        }
    }
}

/// Result of handing a frame to the downstream response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HandOff {
    Sent,
    ClientGone,
    StallTimeout,
}

/// Hand-off from a forwarding task to the body of a streaming response: data
/// goes through the bounded queue, the terminal error goes around it.
pub(crate) struct SseForward {
    tx: tokio::sync::mpsc::Sender<bytes::Bytes>,
    state: Arc<SseForwardState>,
    /// Maximum wait for capacity on each hand-off, independent of stream age.
    /// This does not replace the HTTP client's upstream request timeout.
    stall_timeout: Duration,
    worker: String,
    bytes_enqueued: AtomicU64,
}

impl SseForward {
    // Detached producers must release the traffic guard even if the worker
    // goes silent. Prefer upstream EOF to a simultaneous client disconnect.
    async fn next_chunk<S: Stream + Unpin>(
        &self,
        stream: &mut S,
        traffic: Option<&UserTraffic>,
        succeeded: &mut bool,
    ) -> Option<S::Item> {
        if traffic.is_none() {
            return stream.next().await;
        }
        tokio::select! {
            biased;
            chunk = stream.next() => chunk,
            _ = self.tx.closed() => {
                *succeeded = false;
                None
            }
        }
    }

    /// Waits for capacity for at most `stall_timeout`. Stop forwarding on either
    /// `ClientGone` or `StallTimeout`; only the latter produces a terminal error.
    pub(crate) async fn send(&self, chunk: bytes::Bytes) -> HandOff {
        let len = chunk.len();
        self.wait_for_capacity(async { self.tx.send(chunk).await.is_ok() }, len)
            .await
    }

    pub(crate) async fn send_with_output(
        &self,
        chunk: bytes::Bytes,
        output_frame: Option<&mut OutputFrameProducer>,
        has_output: bool,
    ) -> HandOff {
        match output_frame {
            Some(frame) => {
                let len = chunk.len();
                // Cancelling mid-reservation leaves the output marker unpublished.
                self.wait_for_capacity(frame.send_bounded(&self.tx, chunk, has_output), len)
                    .await
            }
            None => self.send(chunk).await,
        }
    }

    async fn wait_for_capacity(&self, send: impl Future<Output = bool>, len: usize) -> HandOff {
        tokio::select! {
            // Prefer a ready send (or receiver closure) when the timer and the
            // channel both become ready before the task is polled again.
            biased;
            sent = send => self.record_send(sent, len),
            _ = tokio::time::sleep(self.stall_timeout) => self.expire(),
        }
    }

    fn record_send(&self, sent: bool, len: usize) -> HandOff {
        if sent {
            self.bytes_enqueued.fetch_add(len as u64, Ordering::Relaxed);
            HandOff::Sent
        } else {
            self.state.record_stop("client_gone");
            HandOff::ClientGone
        }
    }

    /// Records the error without waiting for capacity. The caller must then
    /// return and drop this forwarder so the body wakes to read the error.
    pub(crate) fn fail(&self, message: String) {
        self.state.set_error(message);
    }

    fn expire(&self) -> HandOff {
        self.state.record_stop("stall_timeout");
        warn!(
            worker = %self.worker,
            route = %self.state.route,
            bytes_enqueued = self.bytes_enqueued.load(Ordering::Relaxed),
            stall_timeout_secs = self.stall_timeout.as_secs_f64(),
            "SSE forwarding stopped while waiting for downstream capacity",
        );
        self.fail("Stream error: downstream queue stalled past the hand-off timeout".to_string());
        HandOff::StallTimeout
    }
}

/// Body of a forwarded streaming response: every frame the worker produced,
/// then the error that ended it, if there was one.
pub(crate) struct SseForwardBody {
    rx: ReceiverStream<bytes::Bytes>,
    state: Arc<SseForwardState>,
    read_terminal: bool,
}

impl Stream for SseForwardBody {
    type Item = Result<bytes::Bytes, String>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.rx).poll_next(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(chunk))),
            // The queue is drained, which is the first moment the client can be
            // told the stream failed without losing frames it is owed.
            Poll::Ready(None) if !this.read_terminal => {
                this.read_terminal = true;
                Poll::Ready(this.state.take_error().map(Err))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for SseForwardBody {
    fn drop(&mut self) {
        let rx = self.rx.as_ref();
        // The HTTP server may drop a fully delivered body without polling EOF.
        if !self.read_terminal && (!rx.is_closed() || !rx.is_empty()) {
            self.state.record_stop("client_gone");
        }
    }
}

pub(crate) fn sse_forward_channel(
    stall_timeout: Duration,
    worker: &str,
    route: &str,
) -> (SseForward, SseForwardBody) {
    let (tx, rx) = tokio::sync::mpsc::channel(SSE_FORWARD_QUEUE_CHUNKS);
    let state = Arc::new(SseForwardState {
        terminal: Mutex::new(None),
        route: route.to_owned(),
        stop_recorded: AtomicBool::new(false),
    });
    (
        SseForward {
            tx,
            state: state.clone(),
            stall_timeout,
            worker: worker.to_owned(),
            bytes_enqueued: AtomicU64::new(0),
        },
        SseForwardBody {
            rx: ReceiverStream::new(rx),
            state,
            read_terminal: false,
        },
    )
}

pub(super) fn prepare_error_status(error: &PrepareError) -> StatusCode {
    match error {
        PrepareError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        PrepareError::Invalid(_) => StatusCode::BAD_REQUEST,
    }
}

fn insert_router_stages(headers: &mut HeaderMap, stages: &serde_json::Value) {
    if let Ok(value) = HeaderValue::from_str(&stages.to_string()) {
        headers.insert("x-router-stages", value);
    }
}

// Diagnostic only. For HTTP this measures router -> worker header wait and
// first SSE byte; `engine_ms` is a residual, not EngineCore telemetry.
fn http_stages_json(http_ttfb_ms: f64, first_sse_ms: f64) -> serde_json::Value {
    serde_json::json!({
        "path": "http_proxy",
        "http_ttfb_ms": http_ttfb_ms,
        "http_first_sse_ms": first_sse_ms,
        "xfer_ms": http_ttfb_ms,
        "first_token_ms": first_sse_ms,
        "engine_ms": first_sse_ms - http_ttfb_ms,
    })
}

async fn emit_http_first_sse(
    forward: &SseForward,
    stages: &serde_json::Value,
    output_frame: Option<&mut OutputFrameProducer>,
) -> HandOff {
    let comment = bytes::Bytes::from(format!(": router-stages {stages}\n\n"));
    info!(%stages, "http proxy stages");
    forward.send_with_output(comment, output_frame, false).await
}

struct TypedDispatch<'a> {
    headers: Option<&'a HeaderMap>,
    route: &'a str,
    worker_url: &'a str,
    is_stream: bool,
    worker_key_overrides_auth: bool,
    completion: Option<&'a CompletionRoute>,
    load: RequestLoadGuard,
    prepared: Option<crate::backend::PreparedRequest>,
    history: Option<HistoryAttempt>,
    /// Body to forward instead of `typed_req` (usage-injected HTTP stream).
    request_body: Option<serde_json::Value>,
    traffic: Option<UserTraffic>,
}

/// Lowercase name of the header that carries the router-selected DP rank.
const DP_RANK_HEADER: &str = "x-data-parallel-rank";

/// Regular router that uses injected load balancing policies
#[derive(Debug)]
pub struct Router {
    epd: Option<super::epd::EncoderStage>,
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: Client,
    /// Maximum time a single SSE hand-off can wait for downstream capacity.
    sse_forward_stall_timeout: Duration,
    worker_startup_timeout_secs: u64,
    worker_startup_check_interval_secs: u64,
    intra_node_data_parallel_size: usize,
    api_key: Option<String>,
    retry_config: RetryConfig,
    circuit_breaker_config: CircuitBreakerConfig,
    kv_aware_session_affinity_ttl_secs: Option<u64>,
    completion_history: Option<HistoryPlugin>,
    prefix_preparation_timeout: Duration,
    health_config: HealthConfig,
    frontend: crate::backend::EngineFrontend,
    _worker_loads: Arc<tokio::sync::watch::Receiver<HashMap<String, isize>>>,
    _load_monitor_handle: Option<Arc<tokio::task::JoinHandle<()>>>,
    kv_index_supervisor: Option<Arc<KvIndexSupervisor>>,
    /// External placement index and this router's registrations with it, when
    /// `--kv-index-config` selects `conductor`. Its provider replaces the
    /// per-worker local one; registration is driven from the same handle.
    conductor: Option<Arc<crate::kv_index::provider::conductor::ExternalRegistrations>>,
    _conductor_reconcile: Option<tokio::task::JoinHandle<()>>,
    kv_reconcile_handle: Option<tokio::task::JoinHandle<()>>,
    // Serialize rank publication with last-sibling retirement, never network probes.
    kv_membership: Arc<Mutex<membership::PendingAdds>>,
    program_scheduler: Option<Arc<ProgramScheduler>>,
    _program_observation_handle: Option<Arc<tokio::task::JoinHandle<()>>>,
    program_targets_cache: Mutex<HashMap<String, ProgramTargetCacheEntry>>,
    program_token_estimator: Arc<MomentumTokenEstimator>,
}

#[derive(Debug, Clone)]
struct ProgramTargetCacheEntry {
    registry_revision: u64,
    targets: Arc<[ProgramTarget]>,
}

const PROGRAM_MODEL_POOL_ALL: &str = "program:all";
const PROGRAM_MODEL_POOL_FALLBACK: &str = "program:fallback:unlabeled";
const PROGRAM_MODEL_POOL_NAMED_PREFIX: &str = "program:model:";

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedProgramModelPool {
    scheduler_key: String,
}

impl ResolvedProgramModelPool {
    /// Native routing only selects a named policy on an exact registry match.
    fn routing_model(&self) -> Option<&str> {
        self.scheduler_key
            .strip_prefix(PROGRAM_MODEL_POOL_NAMED_PREFIX)
    }

    fn registry_model(&self) -> Option<&str> {
        if self.scheduler_key == PROGRAM_MODEL_POOL_FALLBACK {
            Some(UNLABELED_WORKER_MODEL_ID)
        } else {
            self.routing_model()
        }
    }
}

enum ProgramIdentityLookup<'a> {
    ResolveOnAdmission,
    Resolved(Option<&'a ProgramIdentity>),
}

#[derive(Clone, Copy)]
struct ProgramTokenEvidence {
    prepared: Option<TokenFacts>,
    observable: bool,
}

struct ProgramArrival<'a> {
    model_pool: &'a ResolvedProgramModelPool,
    grpc_tokens: Option<&'a [u32]>,
    identity: ProgramIdentityLookup<'a>,
    tokens: ProgramTokenEvidence,
}

/// Deadline of the startup wait and `add_worker`: probes and retry sleeps
/// stop at the worker startup timeout.
struct StartupBudget {
    start: Instant,
    startup: Duration,
    interval: Duration,
}

impl StartupBudget {
    fn new(startup_timeout_secs: u64, check_interval_secs: u64) -> Self {
        Self {
            start: Instant::now(),
            startup: Duration::from_secs(startup_timeout_secs),
            interval: Duration::from_secs(check_interval_secs),
        }
    }

    /// Time left before the startup timeout.
    fn remaining(&self) -> Duration {
        self.startup.saturating_sub(self.start.elapsed())
    }

    /// Timeout for a probe that may take up to `cap`.
    fn probe(&self, cap: Duration) -> Duration {
        cap.min(self.remaining())
    }

    /// Sleep before the next probe.
    fn backoff(&self) -> Duration {
        self.interval.min(self.remaining())
    }
}

impl Drop for Router {
    fn drop(&mut self) {
        if let Some(task) = &self.kv_reconcile_handle {
            task.abort();
        }
        if let Some(task) = &self._conductor_reconcile {
            task.abort();
        }
    }
}

/// The placement-index document from the top-level policy or, in P/D mode,
/// from a stage policy that is `kv_aware`. All attached copies are equal.
fn kv_index_document(
    config: &crate::config::RouterConfig,
) -> Option<&crate::kv_index::KvIndexConfig> {
    fn of_policy(policy: &crate::config::PolicyConfig) -> Option<&crate::kv_index::KvIndexConfig> {
        match policy {
            crate::config::PolicyConfig::KvAware { kv_index, .. } => kv_index.as_deref(),
            _ => None,
        }
    }
    if let Some(document) = of_policy(&config.policy) {
        return Some(document);
    }
    match &config.mode {
        crate::config::RoutingMode::VllmPrefillDecode {
            prefill_policy,
            decode_policy,
            ..
        } => [prefill_policy, decode_policy]
            .into_iter()
            .flatten()
            .find_map(of_policy),
        _ => None,
    }
}

/// Build the external placement index selected by `--kv-index-config`.
///
/// `None` means the document selects `local` (the default). Construction is
/// offline, so an unreachable Conductor still starts the router and its
/// queries degrade to misses. A document that selects `conductor` but cannot be
/// built is an error: silently keeping the in-process index would contradict
/// what the operator asked for.
pub(super) fn conductor_runtime(
    config: &crate::config::RouterConfig,
) -> Result<Option<Arc<crate::kv_index::provider::conductor::ExternalRegistrations>>, String> {
    use crate::kv_index::provider::conductor::ExternalRegistrations;
    use crate::kv_index::KvIndexBackend;

    let Some(document) = kv_index_document(config) else {
        info!("no kv-index-config document: running on the in-process index");
        return Ok(None);
    };
    if document.backend != KvIndexBackend::Conductor {
        info!(
            backend = document.backend.as_str(),
            "running on the in-process index"
        );
        return Ok(None);
    }
    let conductor = document.conductor.as_ref().ok_or_else(|| {
        "kv-index-config selects conductor but carries no conductor block".to_string()
    })?;
    let registrations = ExternalRegistrations::from_document(conductor)
        .map_err(|error| format!("conductor placement cannot start: {error}"))?;
    info!(
        url = %conductor.url,
        tenant = %conductor.tenant_id,
        "external Conductor placement enabled"
    );
    Ok(Some(Arc::new(registrations)))
}

pub(crate) fn validate_http_rank(url: &str, dp_size: usize) -> Result<(), String> {
    if dp_size <= 1 && !crate::backend::is_grpc_url(url) && dp_utils::extract_dp_rank(url).is_ok() {
        return Err(
            "Use a plain HTTP worker URL without @rank when intra-node DP size is 1".into(),
        );
    }
    Ok(())
}

fn kv_discovery_urls(urls: &[String], dp_size: usize) -> Vec<String> {
    // Registration and reconciliation use Worker::base_url(). Only
    // DPAwareWorker removes the rank suffix from the configured URL.
    if dp_size <= 1 {
        return urls.to_vec();
    }
    let mut seen = std::collections::HashSet::new();
    urls.iter()
        .map(|url| crate::backend::strip_dp_suffix(url))
        .filter(|origin| seen.insert(*origin))
        .map(str::to_owned)
        .collect()
}

impl Router {
    /// Create a new router with injected policy and client
    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        worker_urls: Vec<String>,
        ctx: &Arc<crate::server::AppContext>,
    ) -> Result<Self, String> {
        // Update active workers gauge
        RouterMetrics::set_active_workers(worker_urls.len());

        // All-http or all-grpc. Mixed schemes fail here (not a silent fallback).
        let pool_kind = crate::backend::classify_worker_urls(&worker_urls)?;
        for url in &worker_urls {
            validate_http_rank(url, ctx.router_config.intra_node_data_parallel_size)?;
        }
        let worker_auth = crate::backend::WorkerAuth::new(
            ctx.router_config.api_key.as_deref(),
            worker_urls.iter().map(String::as_str),
            ctx.router_config.allow_plaintext_grpc_worker_auth,
        )?;
        let default_policy = ctx.policy_registry.get_default_policy();
        // One runtime per router: building it twice would spawn a second
        // transport pool and repeat its startup work.
        let conductor = conductor_runtime(&ctx.router_config)?;
        // Static declarations are read here because both the local supervisor
        // and the Conductor registration need the same resolved endpoints.
        let static_kv_sources = match &ctx.router_config.policy {
            crate::config::PolicyConfig::KvAware {
                static_kv_event_sources,
                ..
            } => static_kv_event_sources.as_ref().clone(),
            _ => HashMap::new(),
        };
        let completion_history = HistoryPlugin::for_router(&ctx.router_config, pool_kind);
        let pending_kv_supervisor = if kv_aware_ops(default_policy.as_ref()).is_some() {
            let (mut supervisor, signals) =
                crate::kv_index::KvIndexSupervisor::new_http_full_attention(ctx.client.clone());
            supervisor.set_worker_auth(worker_auth.clone());
            supervisor.set_strict_recovery(ctx.router_config.kv_event_strict_recovery);
            let mut supervisor = supervisor.with_static_sources(static_kv_sources.clone());
            supervisor.set_mooncake_endpoint(ctx.router_config.mooncake_store_events.clone());
            // conductor-only: the external index owns placement facts, so this
            // supervisor must publish endpoints and cache identity only -- it is
            // switched off before any worker is registered below.
            if conductor.is_some() {
                supervisor.set_external_placement_only(true);
                info!(
                    "kv_index: conductor-only mode -- local residency index disabled, \
                     endpoints still published for Conductor registration"
                );
            }
            Some((supervisor, signals))
        } else {
            None
        };
        let request_timeout = Duration::from_secs(ctx.router_config.request_timeout_secs);
        // HTTP pools are transparent proxies unless exact text counting is
        // enabled; only then does the Router tokenize, so only then are the
        // encoding caches relevant (and the warning below wrong).
        let exact_text_tokenization =
            ctx.router_config
                .program_scheduling
                .as_ref()
                .is_some_and(|config| {
                    config.token_count_mode.uses_prepared_facts()
                        && !config.exact_text_endpoints.is_empty()
                });
        let frontend = if pool_kind == Some(crate::backend::WorkerPoolKind::Http) {
            if exact_text_tokenization {
                crate::backend::EngineFrontend::from_env(request_timeout)
                    .map_err(|error| format!("tokenizer cache: {error}"))?
            } else {
                crate::backend::frontend::warn_ignored_encoding_caches();
                crate::backend::EngineFrontend::with_request_timeout(request_timeout)
            }
        } else {
            crate::backend::EngineFrontend::from_env(request_timeout)
                .map_err(|error| format!("tokenizer cache: {error}"))?
        }
        .with_worker_auth(worker_auth.clone());
        // Wait for workers to be healthy (skip if empty - for service discovery mode)
        if !worker_urls.is_empty() {
            Self::wait_for_healthy_workers_with_auth(
                &worker_urls,
                ctx.router_config.worker_startup_timeout_secs,
                ctx.router_config.worker_startup_check_interval_secs,
                |url| worker_auth.key_for(url),
            )
            .await?;
        }

        let dp_size = ctx.router_config.intra_node_data_parallel_size;
        let kv_discovery_urls = kv_discovery_urls(&worker_urls, dp_size);

        // Automatically expand to DP-aware workers when intra_node_data_parallel_size > 1
        let worker_urls = if dp_size > 1 {
            // worker address now in the format of "http://host:port@dp_rank"
            dp_utils::get_dp_aware_workers(&worker_urls, &ctx.router_config.api_key, dp_size)
                .await
                .map_err(|e| format!("Failed to get dp-aware workers: {}", e))?
        } else {
            worker_urls
        };

        // Convert config CircuitBreakerConfig to core CircuitBreakerConfig
        let circuit_breaker_config = ctx.router_config.effective_circuit_breaker_config();
        let core_cb_config = CircuitBreakerConfig {
            failure_threshold: circuit_breaker_config.failure_threshold,
            success_threshold: circuit_breaker_config.success_threshold,
            timeout_duration: Duration::from_secs(circuit_breaker_config.timeout_duration_secs),
            window_duration: Duration::from_secs(circuit_breaker_config.window_duration_secs),
        };

        // Register workers in the registry
        // In IGW mode, we need to fetch model info from workers
        let health_config = HealthConfig {
            timeout_secs: ctx.router_config.health_check.timeout_secs,
            check_interval_secs: ctx.router_config.health_check.check_interval_secs,
            endpoint: ctx.router_config.health_check.endpoint.clone(),
            failure_threshold: ctx.router_config.health_check.failure_threshold,
            success_threshold: ctx.router_config.health_check.success_threshold,
        };
        let mut kv_worker_info = HashMap::new();
        let kv_index_supervisor = if let Some((supervisor, signals)) = pending_kv_supervisor {
            drop(signals);
            let supervisor = Arc::new(supervisor);
            for worker_url in &kv_discovery_urls {
                match supervisor.on_worker_added_with_models(worker_url).await {
                    Ok(discovery) => {
                        kv_worker_info.insert(worker_url.clone(), discovery);
                    }
                    Err(error) => warn!(
                        worker_url,
                        %error,
                        "kv_aware discovery failed; worker will use load-only scoring"
                    ),
                }
            }
            Some(supervisor)
        } else {
            None
        };
        // Register the discovered workers with the external index. The
        // supervisor resolves discovered endpoints first and the static
        // declaration second; a worker with neither cannot earn placement
        // credit and says so.
        if let (Some(registrations), Some(supervisor)) =
            (&conductor, kv_index_supervisor.as_ref())
        {
            for (url, (info, _models)) in &kv_worker_info {
                Self::schedule_conductor_registration(
                    registrations,
                    supervisor,
                    url,
                    url,
                    Some(info),
                );
            }
        }
        // Failover replay: a Conductor restart forgets every dynamic
        // registration and nothing else would notice.
        let conductor_reconcile = conductor.as_ref().and_then(|registrations| {
            let interval = registrations.runtime().reconcile_interval;
            if interval.is_zero() {
                return None;
            }
            let registrations = registrations.clone();
            Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(interval);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                interval.tick().await; // the first tick fires immediately
                loop {
                    interval.tick().await;
                    let registrations = registrations.clone();
                    match tokio::task::spawn_blocking(move || registrations.reconcile()).await {
                        Ok(Ok(0)) => {}
                        Ok(Ok(restored)) => warn!(
                            restored,
                            "conductor reconciliation re-registered forgotten sources"
                        ),
                        Ok(Err(error)) => warn!(%error, "conductor reconciliation failed"),
                        Err(error) => warn!(%error, "conductor reconciliation task failed"),
                    }
                }
            }))
        });
        for url in &worker_urls {
            let (base_url, dp_rank) = dp_utils::parse_worker_url(url);
            let worker_api_key = worker_auth.key_for(url);
            // KV-aware placement distinguishes base aliases from adapter names.
            // Other policies retain the original unlabeled worker behavior.
            let labels = if kv_aware_ops(default_policy.as_ref()).is_some() {
                let base_models = kv_worker_info
                    .get(&base_url)
                    .filter(|_| dp_rank.is_none())
                    .and_then(|(_, models)| models.clone());
                crate::kv_index::discovery::served_model_labels(
                    &ctx.client,
                    &base_url,
                    ctx.router_config.api_key.as_deref(),
                    dp_rank,
                    base_models,
                )
                .await
            } else {
                HashMap::new()
            };
            let worker_arc: Arc<dyn Worker> = if dp_size > 1 {
                Arc::new(
                    DPAwareWorker::new(
                        base_url,
                        dp_rank.unwrap_or(0),
                        dp_size,
                        WorkerType::Regular,
                    )
                    .with_labels(labels)
                    .with_circuit_breaker_config(core_cb_config.clone())
                    .with_health_config(health_config.clone())
                    .with_selected_worker_api_key(worker_api_key.clone()),
                )
            } else {
                Arc::new(
                    BasicWorker::new(url.clone(), WorkerType::Regular)
                        .with_labels(labels)
                        .with_circuit_breaker_config(core_cb_config.clone())
                        .with_health_config(health_config.clone())
                        .with_selected_worker_api_key(worker_api_key.clone()),
                )
            };
            ctx.worker_registry.register(worker_arc.clone());

            let model_id = worker_arc.model_id();
            let policy = ctx.policy_registry.on_worker_added(model_id, None);
            let info = kv_worker_info
                .get(worker_arc.base_url())
                .map(|(info, _)| info);
            let registration = kv_index_supervisor
                .as_ref()
                .and_then(|s| s.worker_registration_for_worker(worker_arc.base_url()));
            let registration = Self::conductor_registration(
                registration.as_ref(),
                info,
                conductor.as_ref(),
                kv_index_supervisor.as_deref(),
                worker_arc.as_ref(),
            );
            Self::attach_kv_provider(
                &ctx.policy_registry,
                &worker_arc,
                registration.as_ref(),
                info,
                completion_history,
            );

            // If this is a cache-aware policy and it's the first worker for this model,
            // initialize it with the worker
            if policy.needs_cache_routing_key() {
                if let Some(cache_aware) = policy
                    .as_any()
                    .downcast_ref::<crate::policies::CacheAwarePolicy>()
                {
                    let worker_dyn: Arc<dyn Worker> = worker_arc.clone();
                    cache_aware.init_workers(std::slice::from_ref(&worker_dyn));
                }
            }
        }

        if let Some(config) = &ctx.router_config.epd {
            super::epd::EncoderStage::validate_consumers(
                config,
                ctx.worker_registry
                    .get_by_type(&WorkerType::Regular)
                    .iter()
                    .map(|worker| worker.url()),
            )?;
        }

        // Setup load monitoring for PowerOfTwo policy
        let (tx, rx) = tokio::sync::watch::channel(HashMap::new());
        let worker_loads = Arc::new(rx);

        // Check if default policy is power_of_two for load monitoring
        let load_monitor_handle = if default_policy.name() == "power_of_two" {
            let monitor_urls = worker_urls.clone();
            let monitor_interval = ctx.router_config.worker_startup_check_interval_secs;
            let policy_clone = default_policy.clone();
            let client_clone = ctx.client.clone();
            let monitor_api_key = ctx.router_config.api_key.clone();

            let monitor_workers = ctx.worker_registry.clone();
            Some(Arc::new(tokio::spawn(async move {
                Self::monitor_worker_loads(
                    monitor_urls,
                    tx,
                    monitor_interval,
                    policy_clone,
                    client_clone,
                    monitor_api_key,
                    monitor_workers,
                )
                .await;
            })))
        } else {
            None
        };

        if let Some(config) = ctx.router_config.program_scheduling.as_ref() {
            Self::warn_on_default_program_calibration(config);
        }
        let program_scheduler = ctx
            .router_config
            .program_scheduling
            .as_ref()
            .map(ProgramSchedulerConfig::from)
            .map(ProgramScheduler::new)
            .inspect(|scheduler| {
                scheduler.publish_token_count_mode();
                if scheduler.exact_text_enabled() {
                    let tokenizer_override = std::env::var("VLLM_ROUTER_TOKENIZER").unwrap_or_default();
                    let model_override = std::env::var("VLLM_ROUTER_MODEL").unwrap_or_default();
                    if tokenizer_override.is_empty() && model_override.is_empty() {
                        warn!(
                            event = "exact_text_tokenizer_unset",
                            "Program scheduling will tokenize HTTP text for exact facts, but neither \
                             VLLM_ROUTER_TOKENIZER nor VLLM_ROUTER_MODEL is set; request-model \
                             resolution may download from Hugging Face. Point \
                             VLLM_ROUTER_TOKENIZER at the deployed model directory so the Router \
                             count matches the Engine's chat template."
                        );
                    }
                }
            })
            .map(Arc::new);
        let program_observation_handle = program_scheduler.as_ref().map(|scheduler| {
            let scheduler = scheduler.clone();
            let worker_registry = ctx.worker_registry.clone();
            let provider = VllmMetricsObservationProvider::new(
                ctx.client.clone(),
                ctx.router_config.api_key.clone(),
            )
            .with_metrics_base_urls(scheduler.metrics_base_urls());
            Arc::new(tokio::spawn(async move {
                let mut interval = tokio::time::interval(scheduler.metrics_interval());
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut last_failed = std::collections::BTreeSet::new();
                loop {
                    interval.tick().await;
                    Self::sync_program_targets_from_registry(&scheduler, &worker_registry);
                    let targets = scheduler.all_targets();
                    if targets.is_empty() {
                        continue;
                    }
                    let mut epoch = scheduler.begin_observation(&targets);
                    if scheduler.capacity_first() {
                        super::program_adapter::guard_registered_samples(
                            &mut epoch,
                            &worker_registry,
                            WorkerType::Regular,
                        );
                    }
                    let (observations, failures) = provider.observe(&targets).await;
                    let failed_now = failures
                        .iter()
                        .map(|failure| failure.base_url.clone())
                        .collect::<std::collections::BTreeSet<_>>();
                    for failure in &failures {
                        if last_failed.contains(&failure.base_url) {
                            debug!(
                                base_url = failure.base_url,
                                error = failure.error,
                                "Program scheduling backend observation still failing"
                            );
                        } else {
                            warn!(
                                base_url = failure.base_url,
                                error = failure.error,
                                "Program scheduling backend observation failed"
                            );
                        }
                    }
                    for recovered in last_failed.difference(&failed_now) {
                        info!(
                            base_url = recovered,
                            "Program scheduling backend observation recovered"
                        );
                    }
                    last_failed = failed_now;
                    scheduler.apply_observations(epoch, observations);
                    scheduler.tick();
                    if let Some((path, revision, snapshot)) =
                        scheduler.take_prediction_profile_snapshot()
                    {
                        match serde_json::to_vec_pretty(&snapshot) {
                            Ok(bytes) => {
                                let destination = std::path::PathBuf::from(&path);
                                let temporary = destination.with_extension("tmp");
                                if let Some(parent) = destination
                                    .parent()
                                    .filter(|parent| !parent.as_os_str().is_empty())
                                {
                                    if let Err(error) = tokio::fs::create_dir_all(parent).await {
                                        warn!(
                                            event = "prediction_profile_snapshot_failed",
                                            path,
                                            %error,
                                            "Failed to create prediction snapshot directory"
                                        );
                                        continue;
                                    }
                                }
                                if let Err(error) = tokio::fs::write(&temporary, bytes).await {
                                    warn!(
                                        event = "prediction_profile_snapshot_failed",
                                        path,
                                        %error,
                                        "Failed to write prediction profile snapshot"
                                    );
                                } else if let Err(error) =
                                    tokio::fs::rename(&temporary, &destination).await
                                {
                                    warn!(
                                        event = "prediction_profile_snapshot_failed",
                                        path,
                                        %error,
                                        "Failed to atomically replace prediction profile snapshot"
                                    );
                                } else {
                                    scheduler.mark_prediction_profile_snapshotted(revision);
                                }
                            }
                            Err(error) => warn!(
                                event = "prediction_profile_snapshot_failed",
                                path,
                                %error,
                                "Failed to serialize prediction profile snapshot"
                            ),
                        }
                    }
                }
            }))
        });

        let kv_membership = Arc::new(Mutex::new(membership::PendingAdds::default()));
        let conductor_for_task = conductor.clone();
        let kv_reconcile_handle = kv_index_supervisor.as_ref().map(|supervisor| {
            let membership = kv_membership.clone();
            let supervisor = Arc::downgrade(supervisor);
            let workers = ctx.worker_registry.clone();
            let policies = ctx.policy_registry.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(crate::kv_index::discovery::CONTROL_TIMEOUT).await;
                    let Some(supervisor) = supervisor.upgrade() else {
                        break;
                    };
                    let registrations = supervisor.refresh_discovered_workers().await;
                    if registrations.is_empty() {
                        continue;
                    }
                    let _guard = membership.lock();
                    Self::publish_kv_changes_with_conductor(
                        &supervisor,
                        &workers,
                        &policies,
                        conductor_for_task.as_ref(),
                        completion_history,
                        |url| registrations.contains_key(url),
                    );
                }
            })
        });

        Ok(Router {
            epd: ctx
                .router_config
                .epd
                .clone()
                .map(super::epd::EncoderStage::new),
            worker_registry: ctx.worker_registry.clone(),
            policy_registry: ctx.policy_registry.clone(),
            client: ctx.client.clone(),
            sse_forward_stall_timeout: Duration::from_secs(
                ctx.router_config.sse_forward_stall_timeout_secs,
            ),
            worker_startup_timeout_secs: ctx.router_config.worker_startup_timeout_secs,
            worker_startup_check_interval_secs: ctx
                .router_config
                .worker_startup_check_interval_secs,
            intra_node_data_parallel_size: ctx.router_config.intra_node_data_parallel_size,
            api_key: ctx.router_config.api_key.clone(),
            retry_config: ctx.router_config.effective_retry_config(),
            circuit_breaker_config: core_cb_config,
            kv_aware_session_affinity_ttl_secs: ctx
                .router_config
                .kv_aware_session_affinity_ttl_secs,
            completion_history,
            prefix_preparation_timeout: ctx.router_config.prefix_preparation_timeout(),
            health_config,
            frontend,
            _worker_loads: worker_loads,
            _load_monitor_handle: load_monitor_handle,
            kv_index_supervisor,
            conductor,
            _conductor_reconcile: conductor_reconcile,
            kv_reconcile_handle,
            kv_membership,
            program_scheduler,
            _program_observation_handle: program_observation_handle,
            program_targets_cache: Mutex::new(HashMap::new()),
            program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
        })
    }

    /// Test hook: pin token ids so gRPC e2e does not load a model.
    pub fn pin_test_token_ids(&self, token_ids: Vec<u32>) {
        self.frontend.pin_test_token_ids(token_ids);
    }

    fn warn_on_default_program_calibration(config: &crate::config::types::ProgramSchedulingConfig) {
        if config.binding_only {
            return;
        }
        let defaulted_fields = config.defaulted_calibration_fields();
        if defaulted_fields.is_empty() {
            return;
        }

        const REFERENCE_PROMPT_TOKENS: f64 = 50_000.0;
        const REFERENCE_DECODE_BATCH_SIZE: f64 = 4.0;
        const REFERENCE_DECODE_CONTEXT_TOKENS_PER_REQUEST: f64 = 50_000.0;
        const REFERENCE_DECODE_CONTEXT_TOKENS: f64 = 200_000.0;
        let prompt_1k = REFERENCE_PROMPT_TOKENS / 1_000.0;
        let prefill = config.prefill_cost_model;
        let reference_prefill_seconds = prefill.intercept_seconds
            + prefill.linear_seconds_per_1k_tokens * prompt_1k
            + prefill.quadratic_seconds_per_1k_tokens_squared * prompt_1k * prompt_1k;
        let decode = config.decode_throughput_model;
        let reference_decode_throughput_tokens_per_second = REFERENCE_DECODE_BATCH_SIZE
            / (decode.fixed_step_seconds
                + decode.batch_step_seconds_per_request * REFERENCE_DECODE_BATCH_SIZE
                + decode.context_step_seconds_per_token * REFERENCE_DECODE_CONTEXT_TOKENS);

        warn!(
            event = "program_scheduling_reference_calibration",
            defaulted_fields = %defaulted_fields.join(","),
            reference_prefill_tokens = REFERENCE_PROMPT_TOKENS as u64,
            reference_prefill_seconds,
            reference_decode_batch_size = REFERENCE_DECODE_BATCH_SIZE as u64,
            reference_decode_context_tokens_per_request = REFERENCE_DECODE_CONTEXT_TOKENS_PER_REQUEST as u64,
            reference_decode_context_tokens = REFERENCE_DECODE_CONTEXT_TOKENS as u64,
            reference_decode_throughput_tokens_per_second,
            calibration_docs = "docs/program_scheduling/program-scheduling.md#offline-calibration-models",
            "Program scheduling is using one or more reference calibration coefficients; deployment-specific performance differences may degrade scheduling decisions"
        );
    }

    fn program_targets(workers: &[Arc<dyn Worker>]) -> Vec<ProgramTarget> {
        workers
            .iter()
            .filter(|worker| worker.is_available())
            .map(|worker| {
                let (base_url, parsed_rank) = dp_utils::parse_worker_url(worker.url());
                ProgramTarget {
                    id: worker.url().to_string(),
                    base_url,
                    dp_rank: worker.dp_rank().or(parsed_rank),
                }
            })
            .collect()
    }

    /// Refresh every tracked model pool from one revision-stable registry view.
    fn sync_program_targets_from_registry(
        scheduler: &ProgramScheduler,
        worker_registry: &WorkerRegistry,
    ) {
        Self::sync_program_targets_from_registry_with_hook(scheduler, worker_registry, || {});
    }

    fn sync_program_targets_from_registry_with_hook(
        scheduler: &ProgramScheduler,
        worker_registry: &WorkerRegistry,
        mut after_collection: impl FnMut(),
    ) {
        let model_pools = scheduler.model_pools();
        if model_pools.is_empty() {
            return;
        }
        loop {
            let revision = worker_registry.revision();
            let snapshots = model_pools
                .iter()
                .map(|model_pool| {
                    let workers = Self::workers_for_program_model_pool(
                        worker_registry,
                        model_pool,
                        scheduler.uses_kv_aware_binding(),
                    );
                    let targets: Arc<[ProgramTarget]> = Self::program_targets(&workers).into();
                    (model_pool.clone(), targets)
                })
                .collect::<Vec<_>>();
            if worker_registry.revision() != revision {
                continue;
            }
            after_collection();
            scheduler.sync_target_snapshots(snapshots);
            if worker_registry.revision() != revision {
                continue;
            }
            return;
        }
    }

    fn resolved_program_model_pool(&self, model_id: Option<&str>) -> ResolvedProgramModelPool {
        let scheduler_key = match model_id {
            None => PROGRAM_MODEL_POOL_ALL.into(),
            Some(model) if self.worker_registry.has_model(model) => {
                format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}{model}")
            }
            Some(_) => PROGRAM_MODEL_POOL_FALLBACK.into(),
        };
        ResolvedProgramModelPool { scheduler_key }
    }

    fn workers_for_program_model_pool(
        worker_registry: &WorkerRegistry,
        model_pool: &str,
        kv_program: bool,
    ) -> Vec<Arc<dyn Worker>> {
        let named = model_pool.strip_prefix(PROGRAM_MODEL_POOL_NAMED_PREFIX);
        let mut workers = if let Some(model) = named {
            worker_registry.get_by_model_fast(model)
        } else if model_pool == PROGRAM_MODEL_POOL_ALL {
            worker_registry.get_all()
        } else if model_pool == PROGRAM_MODEL_POOL_FALLBACK {
            worker_registry.get_by_model_fast(UNLABELED_WORKER_MODEL_ID)
        } else {
            return Vec::new();
        };
        // IGW shares this registry with PD. A PD rank cannot serve a whole turn.
        if kv_program {
            workers.retain(|worker| worker.worker_type() == WorkerType::Regular);
        }
        workers
    }

    fn program_targets_for_model(
        &self,
        model_pool: &ResolvedProgramModelPool,
    ) -> Arc<[ProgramTarget]> {
        loop {
            let registry_revision = self.worker_registry.revision();
            let cache_key = model_pool.scheduler_key.clone();
            if let Some(entry) = self.program_targets_cache.lock().get(&cache_key) {
                if entry.registry_revision == registry_revision {
                    return entry.targets.clone();
                }
            }
            let workers = Self::workers_for_program_model_pool(
                &self.worker_registry,
                &cache_key,
                self.program_scheduler
                    .as_ref()
                    .is_some_and(|s| s.uses_kv_aware_binding()),
            );
            let targets: Arc<[ProgramTarget]> = Self::program_targets(&workers).into();
            if self.worker_registry.revision() != registry_revision {
                continue;
            }
            self.program_targets_cache.lock().insert(
                cache_key,
                ProgramTargetCacheEntry {
                    registry_revision,
                    targets: targets.clone(),
                },
            );
            return targets;
        }
    }

    fn schedule_error_response(error: ScheduleError) -> Response {
        match error {
            ScheduleError::InvalidIdentity(_) => {
                (StatusCode::BAD_REQUEST, error.to_string()).into_response()
            }
            ScheduleError::NoTargets => {
                (StatusCode::SERVICE_UNAVAILABLE, error.to_string()).into_response()
            }
            ScheduleError::QueueTimeout => {
                (StatusCode::TOO_MANY_REQUESTS, error.to_string()).into_response()
            }
        }
    }

    fn program_target_unavailable_response(route: &str) -> Response {
        RouterMetrics::record_request_error(route, "program_target_unavailable");
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "Program-bound worker is unavailable",
        )
            .into_response()
    }

    /// Whether this request would create a Program completion at all.
    ///
    /// Router-side exact counting is a second tokenization, so it must not run
    /// for identity-free requests: `acquire_program_completion` would discard
    /// the fact after paying the tokenizer and possible cold model load.
    fn resolved_program_identity<T: GenerationRequest>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        model_pool: &ResolvedProgramModelPool,
    ) -> Result<Option<ProgramIdentity>, ScheduleError> {
        let Some(scheduler) = self.program_scheduler.as_ref() else {
            return Ok(None);
        };
        let request = typed_req.extract_program_identity_payload();
        ProgramIdentity::from_request_with_enable_key(
            headers,
            request.as_ref(),
            Some(&model_pool.scheduler_key),
            scheduler.enable_key(),
        )
    }

    async fn acquire_program_completion<T: GenerationRequest + serde::Serialize>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        model_id: Option<&str>,
        endpoint: &str,
        arrival: &ProgramArrival<'_>,
    ) -> Result<Option<ProgramCompletion>, ScheduleError> {
        let Some(scheduler) = &self.program_scheduler else {
            return Ok(None);
        };
        let kv_binding = scheduler.uses_kv_aware_binding();
        // Keep KV retries in the original pool. Legacy retries resolve the
        // current pool again so a removed model can use the existing fallback.
        let legacy_pool = (!kv_binding).then(|| self.resolved_program_model_pool(model_id));
        let model_pool = legacy_pool.as_ref().unwrap_or(arrival.model_pool);
        let identity = match arrival.identity {
            ProgramIdentityLookup::ResolveOnAdmission => {
                self.resolved_program_identity(headers, typed_req, model_pool)?
            }
            ProgramIdentityLookup::Resolved(identity) => identity.cloned(),
        };
        let Some(identity) = identity else {
            return Ok(None);
        };
        let input_text = typed_req.extract_text_for_program_scheduling();
        let scorer = if kv_binding {
            let (lora_name, cache_salt) = typed_req.cache_identity();
            Some(ProgramPlacement {
                router: self,
                model_pool,
                lora_name,
                cache_salt,
                ids: arrival.grpc_tokens.ok_or(ScheduleError::NoTargets)?,
            })
        } else {
            None
        };
        self.acquire_program_completion_for_identity(
            scheduler,
            identity,
            model_pool,
            endpoint,
            &input_text,
            arrival.tokens,
            scorer.as_ref(),
        )
        .await
    }

    async fn acquire_program_completion_from_payload(
        &self,
        headers: Option<&HeaderMap>,
        request: Option<&serde_json::Value>,
        model_id: Option<&str>,
        endpoint: &str,
        input_text: &str,
    ) -> Result<Option<ProgramCompletion>, ScheduleError> {
        let Some(scheduler) = &self.program_scheduler else {
            return Ok(None);
        };
        let model_pool = self.resolved_program_model_pool(model_id);
        let Some(identity) = ProgramIdentity::from_request_with_enable_key(
            headers,
            request,
            Some(&model_pool.scheduler_key),
            scheduler.enable_key(),
        )?
        else {
            return Ok(None);
        };
        let prepared_facts = self.prepared_token_facts(
            exact_prompt_tokens_from_json(request),
            None,
            model_id,
            &model_pool.scheduler_key,
            endpoint,
        );
        // A transparent proxy only observes Engine usage on the wire: a
        // streaming body without `stream_options.include_usage` cannot verify
        // a prepared fact, so exact mode must keep the estimate.
        let observable = request.is_none_or(|body| {
            body.get("stream").and_then(serde_json::Value::as_bool) != Some(true)
                || body
                    .pointer("/stream_options/include_usage")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
        });
        self.acquire_program_completion_for_identity(
            scheduler,
            identity,
            &model_pool,
            endpoint,
            input_text,
            ProgramTokenEvidence {
                prepared: prepared_facts,
                observable,
            },
            None,
        )
        .await
    }

    /// Build the pre-dispatch input-token fact for one attempt.
    ///
    /// A prepared chat carries the exact IDs the Engine will receive. A
    /// token-ID prompt already *is* the Engine input, so the client array
    /// length is the exact fact even on the transparent HTTP path. Every other
    /// shape returns `None` and keeps the byte estimator.
    fn prepared_token_facts(
        &self,
        typed_exact_tokens: Option<usize>,
        prepared: Option<&crate::backend::PreparedRequest>,
        model_id: Option<&str>,
        model_pool: &str,
        endpoint: &str,
    ) -> Option<TokenFacts> {
        // Explicit `estimated` mode and excluded pools discard the fact, so do
        // not pay for canonical JSON + SHA-256 (or env lookups) to build it.
        let Some(scheduler) = &self.program_scheduler else {
            return None;
        };
        if !scheduler.prepared_token_pool_enabled(model_pool) {
            return None;
        }
        if let Some(prepared) = prepared {
            let tokens = prepared.tokenized.token_ids.len();
            if tokens > 0 {
                let fingerprint = prepared_chat_fingerprint(
                    prepared.request.as_ref(),
                    prepared.tokenized.encode_backend,
                );
                return Some(TokenFacts::prepared_token_ids(tokens, fingerprint));
            }
        }
        let tokens = typed_exact_tokens?;
        Some(TokenFacts::client_token_ids(
            tokens,
            client_token_ids_fingerprint(model_id, model_pool, endpoint),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn acquire_program_completion_for_identity(
        &self,
        scheduler: &Arc<ProgramScheduler>,
        identity: ProgramIdentity,
        model_pool: &ResolvedProgramModelPool,
        endpoint: &str,
        input_text: &str,
        tokens: ProgramTokenEvidence,
        scorer: Option<&ProgramPlacement<'_>>,
    ) -> Result<Option<ProgramCompletion>, ScheduleError> {
        if scheduler.uses_kv_aware_binding() && scorer.is_none() {
            return Err(ScheduleError::NoTargets);
        }
        let (estimated_context_tokens, calibration) = self.program_token_estimator.estimate(
            TokenEstimateScope::new(&model_pool.scheduler_key, endpoint),
            input_text,
        );
        let arrival = ArrivalTokenFacts::new(estimated_context_tokens, tokens.prepared)
            .with_observability(tokens.observable);
        let context = scheduler.resolve_arrival_tokens(&model_pool.scheduler_key, arrival);
        RouterMetrics::record_agent_aware_context_token_fact(
            &model_pool.scheduler_key,
            endpoint,
            context.source().as_str(),
            context.tokens(),
            context.fallback().map(|reason| reason.as_str()),
        );
        let targets = self.program_targets_for_model(model_pool);
        let routing_text = scheduler
            .uses_cache_aware_binding()
            .then(|| input_text.to_string());
        scheduler.sync_target_snapshot(identity.model_pool(), targets.clone());
        let dispatch = scheduler
            .acquire_with_scorer(
                identity,
                context,
                &targets,
                routing_text,
                scorer.map(|s| s as &dyn crate::program_scheduling::SessionRankScorer),
                scheduler.capacity_first().then(|| {
                    Arc::new(placement::RegularEligibility {
                        registry: self.worker_registry.clone(),
                        model: model_pool.registry_model().map(str::to_owned),
                    })
                        as Arc<dyn crate::program_core::binding::ProgramTargetEligibility>
                }),
            )
            .await?;
        Ok(Some(ProgramCompletion::new(
            scheduler.clone(),
            dispatch,
            self.program_token_estimator.clone(),
            calibration,
        )))
    }

    /// Get the current list of worker URLs
    pub fn get_worker_urls(&self) -> Vec<String> {
        self.worker_registry.get_all_urls()
    }

    /// Get worker URLs for a specific model
    pub fn get_worker_urls_for_model(&self, model_id: Option<&str>) -> Vec<String> {
        let workers = match model_id {
            Some(model) => self.worker_registry.get_by_model_fast(model),
            None => self.worker_registry.get_all(),
        };
        workers.iter().map(|w| w.url().to_string()).collect()
    }

    /// Wait until at least one of `worker_urls` passes its health check.
    ///
    /// Use the same bearer token for all of these workers.
    pub(crate) async fn wait_for_healthy_workers(
        worker_urls: &[String],
        worker_startup_timeout_secs: u64,
        worker_startup_check_interval_secs: u64,
        api_key: Option<&str>,
    ) -> Result<(), String> {
        let api_key = api_key.map(Arc::<str>::from);
        Self::wait_for_healthy_workers_with_auth(
            worker_urls,
            worker_startup_timeout_secs,
            worker_startup_check_interval_secs,
            |_| api_key.clone(),
        )
        .await
    }

    pub(super) async fn wait_for_healthy_workers_with_auth(
        worker_urls: &[String],
        worker_startup_timeout_secs: u64,
        worker_startup_check_interval_secs: u64,
        key_for: impl Fn(&str) -> Option<Arc<str>>,
    ) -> Result<(), String> {
        if worker_urls.is_empty() {
            return Err(
                "Timeout waiting for workers to become healthy: no workers provided".to_string(),
            );
        }
        // Extract unique base URLs (hosts) for health checks
        // This deduplicates DP-aware URLs like http://host:8081@0, @1, @2, @3
        // to only check http://host:8081 once
        use std::collections::HashSet;
        let mut unique_hosts = HashSet::new();
        let mut host_to_workers: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();

        for url in worker_urls {
            let base_url = crate::backend::strip_dp_suffix(url).to_owned();

            unique_hosts.insert(base_url.clone());
            host_to_workers
                .entry(base_url)
                .or_default()
                .push(url.clone());
        }

        let unique_hosts_vec: Vec<String> = unique_hosts.into_iter().collect();

        info!(
            "Waiting for {} unique hosts (representing {} workers) to become healthy (timeout: {}s)",
            unique_hosts_vec.len(),
            worker_urls.len(),
            worker_startup_timeout_secs
        );

        let budget = StartupBudget::new(
            worker_startup_timeout_secs,
            worker_startup_check_interval_secs,
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .map_err(|e| format!("Failed to create HTTP client: {}", e))?;
        let mut unhealthy_hosts: Vec<(String, String)> = Vec::new();

        loop {
            if budget.remaining().is_zero() {
                let message = format!(
                    "Timeout {}s waiting for hosts {:?} to become healthy (last health check: {:?}). Please set --router-worker-startup-timeout-secs (vllm_router.launch_server) or --worker-startup-timeout-secs (vllm_worker.router) to a larger value",
                    worker_startup_timeout_secs, unique_hosts_vec, unhealthy_hosts
                );
                error!("{}", message);
                return Err(message);
            }

            // No test covers this limit: it shortens a 2 s probe, so a test
            // would hinge on a sub-second wall-clock bound.
            let probe_timeout = budget.probe(Duration::from_secs(2));

            // Perform health checks only on unique hosts (not per DP rank)
            let mut health_checks = Vec::new();
            for base_url in &unique_hosts_vec {
                let client_clone = client.clone();
                let url_clone = base_url.clone();
                let api_key = key_for(base_url);

                let check_health = tokio::spawn(async move {
                    if crate::backend::is_grpc_url(&url_clone) {
                        match check_grpc_health_within(
                            &url_clone,
                            api_key.as_deref(),
                            probe_timeout,
                        )
                        .await
                        {
                            Ok(()) => None,
                            Err(e) => Some((url_clone, e)),
                        }
                    } else {
                        let health_url = format!("{}/health", url_clone);
                        match worker_get(&client_clone, &health_url, api_key.as_deref())
                            .timeout(probe_timeout)
                            .send()
                            .await
                        {
                            Ok(res) => {
                                if res.status().is_success() {
                                    None
                                } else {
                                    Some((url_clone, format!("status: {}", res.status())))
                                }
                            }
                            Err(_) => Some((url_clone, "not ready".to_string())),
                        }
                    }
                });

                health_checks.push(check_health);
            }

            // Wait for all health checks to complete
            let results = futures::future::join_all(health_checks).await;

            unhealthy_hosts.clear();
            let mut healthy_host_count = 0;

            for result in results {
                match result {
                    Ok(None) => {
                        healthy_host_count += 1;
                        // Host is healthy
                    }
                    Ok(Some((url, reason))) => {
                        unhealthy_hosts.push((url, reason));
                    }
                    Err(e) => {
                        unhealthy_hosts.push(("unknown".to_string(), format!("task error: {}", e)));
                    }
                }
            }

            if healthy_host_count > 0 {
                info!(
                    "{} out of {} unique hosts are healthy (representing {} workers)",
                    healthy_host_count,
                    unique_hosts_vec.len(),
                    worker_urls.len()
                );
                return Ok(());
            } else {
                debug!(
                   "Waiting for at least 1 of {} unique hosts to become healthy ({} unhealthy: {:?})",
                    unique_hosts_vec.len(),
                    unhealthy_hosts.len(),
                    unhealthy_hosts
                );
                tokio::time::sleep(budget.backoff()).await;
            }
        }
    }

    fn select_first_worker(&self) -> Result<String, String> {
        // Prefer an available worker so proxy GETs (e.g. /v1/models) don't 500
        // when an arbitrary registered worker is temporarily down or its
        // circuit breaker is open.
        let workers = self.worker_registry.get_all();
        match workers.into_iter().find(|w| w.is_available()) {
            Some(worker) => Ok(worker.url().to_string()),
            None => Err("No workers are currently available".to_string()),
        }
    }

    #[allow(dead_code)]
    fn select_first_worker_for_model(&self, model_id: Option<&str>) -> Result<String, String> {
        let workers = match model_id {
            Some(model) => self.worker_registry.get_by_model_fast(model),
            None => self.worker_registry.get_all(),
        };
        if workers.is_empty() {
            Err(format!(
                "No workers are available for model: {:?}",
                model_id
            ))
        } else {
            Ok(workers[0].url().to_string())
        }
    }

    /// Send a health check to `worker_url` and relay the answer.
    ///
    /// An HTTP check applies no timeout of its own and inherits the client's
    /// `--request-timeout-secs`. A gRPC check is limited to 2 s.
    pub async fn send_health_check(&self, worker_url: &str) -> Response {
        let health_url = if self.intra_node_data_parallel_size > 1 {
            // Need to extract the URL from "http://host:port@dp_rank"
            match dp_utils::extract_dp_rank(worker_url) {
                Ok((worker_url_prefix, _dp_rank)) => worker_url_prefix,
                Err(e) => {
                    error!("Failed to extract dp_rank for health check: {}", e);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Failed to extract dp_rank: {}", e),
                    )
                        .into_response();
                }
            }
        } else {
            worker_url
        };

        if crate::backend::is_grpc_url(health_url) {
            return match check_grpc_health_within(
                health_url,
                self.frontend.worker_key(health_url).as_deref(),
                Duration::from_secs(2),
            )
            .await
            {
                Ok(()) => StatusCode::OK.into_response(),
                Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
            };
        }

        let request_builder = worker_get(
            &self.client,
            &format!("{}/health", health_url),
            self.api_key.as_deref(),
        );

        let response = match otel_http::send_request(request_builder).await {
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

                match res.bytes().await {
                    Ok(body) => (status, body).into_response(),
                    Err(e) => {
                        error!(
                            worker_url = %health_url,
                            error = %e,
                            "Failed to read health response body"
                        );
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to read response body: {}", e),
                        )
                            .into_response()
                    }
                }
            }
            Err(e) => {
                error!(
                    worker_url = %health_url,
                    error = %e,
                    "Failed to send health request to worker"
                );
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed to send request to worker {}: {}", health_url, e),
                )
                    .into_response()
            }
        };

        // Don't record metrics for health checks
        response
    }

    // Helper method to proxy GET requests to the first available worker
    async fn proxy_get_request(&self, req: Request<Body>, endpoint: &str) -> Response {
        let incoming_headers = req.headers();
        let headers = header_utils::copy_request_headers(&req);

        match self.select_first_worker() {
            Ok(worker_url) => {
                let (base_url, dp_rank) = dp_utils::parse_worker_url(&worker_url);
                let url = format!("{}/{}", base_url, endpoint);
                let route_name = format!("/{}", endpoint);
                let mut request_builder =
                    dp_utils::add_dp_rank_header(self.client.get(&url), dp_rank);

                for (name, value) in headers {
                    let name_lc = name.to_lowercase();
                    // When the router selects a DP rank, it owns the
                    // X-data-parallel-rank header: skip any client-supplied
                    // value so the worker sees exactly one rank (ours).
                    if name_lc != "content-type"
                        && name_lc != "content-length"
                        && !(dp_rank.is_some() && name_lc == DP_RANK_HEADER)
                        && !header_utils::TRACE_HEADER_NAMES.contains(&name_lc.as_str())
                    {
                        request_builder = request_builder.header(name, value);
                    }
                }

                match otel_http::send_client_request(
                    request_builder,
                    Some(incoming_headers),
                    ClientRequestOptions {
                        method: "GET",
                        url: &url,
                        route: Some(&route_name),
                        request_phase: None,
                    },
                )
                .await
                {
                    Ok(res) => {
                        let status = StatusCode::from_u16(res.status().as_u16())
                            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

                        // Preserve headers from backend
                        let response_headers =
                            header_utils::preserve_response_headers(res.headers());

                        match res.bytes().await {
                            Ok(body) => {
                                let mut response = Response::new(axum::body::Body::from(body));
                                *response.status_mut() = status;
                                *response.headers_mut() = response_headers;
                                response
                            }
                            Err(e) => (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("Failed to read response: {}", e),
                            )
                                .into_response(),
                        }
                    }
                    Err(e) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Request failed: {}", e),
                    )
                        .into_response(),
                }
            }
            Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
        }
    }

    pub async fn route_typed_request<T: GenerationRequest + serde::Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        route: &str,
        model_id: Option<&str>,
    ) -> Response {
        self.route_prepared_request(headers, typed_req, route, model_id, None, false)
            .await
    }

    async fn route_prepared_request<T: GenerationRequest + serde::Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        route: &str,
        model_id: Option<&str>,
        raw_body: Option<axum::body::Bytes>,
        worker_key_overrides_auth: bool,
    ) -> Response {
        if self.kv_index_supervisor.is_some() {
            // Check the bytes actually forwarded by the raw completion path.
            // Typed requests can borrow their passthrough fields without
            // serializing long prompts or multimodal payloads.
            let raw_request = raw_body
                .as_ref()
                .and_then(|raw| serde_json::from_slice::<serde_json::Value>(raw).ok());
            let identity = typed_req.affinity_identity();
            let args = match raw_request.as_ref() {
                Some(body) => body.get("vllm_xargs"),
                None => identity.other.and_then(|other| other.get("vllm_xargs")),
            };
            if let Some(response) = reject_full_report(true, args) {
                return response;
            }
        }
        let start = Instant::now();
        let is_stream = typed_req.is_stream();
        let requested_model = model_id.or_else(|| typed_req.get_model());
        let kv_program = self
            .program_scheduler
            .as_ref()
            .is_some_and(|s| s.uses_kv_aware_binding());
        let model_id = requested_model.filter(|model| self.worker_registry.has_model(model));
        let program_model = if kv_program {
            requested_model
        } else {
            model_id
        };
        let model_pool = self.resolved_program_model_pool(program_model);

        // Re-check live URLs. Mix is rejected at init / add_worker; this
        // catches a registry that somehow became mixed.
        let pool = match crate::backend::classify_worker_urls(&self.get_worker_urls()) {
            Ok(kind) => kind,
            Err(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, e).into_response();
            }
        };
        let is_http = matches!(pool, Some(crate::backend::WorkerPoolKind::Http));
        let raw_body = if is_http {
            raw_body
        } else {
            drop(raw_body);
            None
        };

        // Reject unsupported gRPC routes before admitting a request or
        // incrementing the selected worker's load.
        if matches!(pool, Some(crate::backend::WorkerPoolKind::Grpc))
            && !matches!(route, "/v1/chat/completions" | "/v1/completions")
        {
            return (
                StatusCode::BAD_REQUEST,
                format!("gRPC backend currently supports /v1/chat/completions and /v1/completions, not {route}"),
            )
                .into_response();
        }

        let history = self.completion_history.and_then(|plugin| {
            plugin.capture(
                pool,
                typed_req,
                model_id,
                || self.policy_for_model(model_id),
                || self.available_workers(model_id),
            )
        });

        // Prepare gRPC once before retries. HTTP text preparation is optional:
        // resolve identity once and gate the extra tokenization by mode, pool
        // and endpoint. Inject upstream usage only for eligible Program streams;
        // the response adapter hides it again if the client did not request it.
        let resolve_identity_early = is_http
            && self.program_scheduler.as_ref().is_some_and(|scheduler| {
                scheduler.prepared_token_pool_enabled(&model_pool.scheduler_key)
                    && (scheduler.exact_text_endpoint_enabled(route)
                        || typed_req.exact_input_token_count().is_some())
            });
        let resolved_identity;
        let identity = if resolve_identity_early {
            resolved_identity =
                match self.resolved_program_identity(headers, typed_req, &model_pool) {
                    Ok(identity) => identity,
                    Err(error) => return Self::schedule_error_response(error),
                };
            ProgramIdentityLookup::Resolved(resolved_identity.as_ref())
        } else {
            ProgramIdentityLookup::ResolveOnAdmission
        };
        let has_resolved_identity = matches!(identity, ProgramIdentityLookup::Resolved(Some(_)));
        // A resolved identity already passed the HTTP/mode/pool gates above.
        let exact_text_chat = has_resolved_identity
            && route == "/v1/chat/completions"
            && self
                .program_scheduler
                .as_ref()
                .is_some_and(|scheduler| scheduler.exact_text_endpoint_enabled(route));
        let prepared = match (pool, typed_req.grpc_request()) {
            (Some(crate::backend::WorkerPoolKind::Grpc), Some(GrpcRequestRef::Chat(chat)))
                if route == "/v1/chat/completions" =>
            {
                match self.frontend.prepare(chat.clone()).await {
                    Ok(prepared) => Some(prepared),
                    Err(error) => {
                        return (prepare_error_status(&error), error.to_string()).into_response();
                    }
                }
            }
            (
                Some(crate::backend::WorkerPoolKind::Grpc),
                Some(GrpcRequestRef::Completion(completion)),
            ) if route == "/v1/completions" => {
                // Count sequences from the raw prompt, without lowering:
                // lowering allocates the text or token ids just to count
                // them, then `prepare_completions` below would lower the
                // same request again. A batch is rejected before any
                // tokenization — dispatching more than one sequence is
                // Stage 3's fan-out — and a tokenizer error can no longer
                // mask the 400.
                if completion.prompt.len() != 1 {
                    return (
                        StatusCode::BAD_REQUEST,
                        "gRPC /v1/completions does not support batched prompts yet",
                    )
                        .into_response();
                }
                match self.frontend.prepare_completions(completion).await {
                    Ok(mut prepared) => {
                        // The count check above guarantees exactly one.
                        Some(prepared.pop().unwrap())
                    }
                    Err(error) => {
                        return (prepare_error_status(&error), error.to_string()).into_response();
                    }
                }
            }
            (Some(crate::backend::WorkerPoolKind::Grpc), _) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("gRPC backend received a request body that does not match {route}"),
                )
                    .into_response();
            }
            (Some(crate::backend::WorkerPoolKind::Http), Some(GrpcRequestRef::Chat(chat)))
                if exact_text_chat =>
            {
                let started = Instant::now();
                match self.frontend.prepare_for_token_count(chat.clone()).await {
                    Ok(prepared) => {
                        RouterMetrics::record_agent_aware_token_prepare(
                            started.elapsed().as_secs_f64(),
                        );
                        Some(prepared)
                    }
                    Err(error) => {
                        RouterMetrics::record_agent_aware_token_prepare_failure();
                        debug!(
                            event = "exact_text_prepare_failed",
                            endpoint = route,
                            error = %error,
                            "falling back to the byte estimator for Program context tokens"
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        // Build the token fact once per request, not per retry attempt. Only
        // request extra Engine usage when there is an actual fact to verify;
        // failed optional preparation must leave the HTTP stream untouched.
        let prepared_facts = self.prepared_token_facts(
            typed_req.exact_input_token_count(),
            prepared.as_ref(),
            program_model,
            &model_pool.scheduler_key,
            route,
        );
        let injected_body = if is_http
            && is_stream
            && !typed_req.settlement_reports_usage()
            && has_resolved_identity
            && prepared_facts.is_some()
        {
            prepare_stream_usage_body(raw_body.as_deref(), typed_req)
        } else {
            None
        };
        let arrival = ProgramArrival {
            model_pool: &model_pool,
            grpc_tokens: prepared
                .as_ref()
                .filter(|_| !is_http)
                .map(|prepared| prepared.tokenized.token_ids.as_ref()),
            identity,
            tokens: ProgramTokenEvidence {
                prepared: prepared_facts,
                observable: !is_http
                    || typed_req.settlement_reports_usage()
                    || injected_body.is_some(),
            },
        };
        let completion = match (pool, typed_req.grpc_request()) {
            (
                Some(crate::backend::WorkerPoolKind::Http),
                Some(GrpcRequestRef::Completion(request)),
            ) if route == "/v1/completions" => Some(prepare_completion_route(request, raw_body)),
            _ => {
                drop(raw_body);
                None
            }
        };
        let prepared = &prepared;
        let injected_body = &injected_body;
        let completion = completion.as_ref();
        let placement = typed_placement::TypedPlacement::new(
            self,
            typed_req,
            headers,
            route,
            model_id,
            arrival.grpc_tokens,
            completion,
        );
        let placement = &placement;
        let expected_model = if kv_program {
            model_pool.registry_model()
        } else {
            model_id
        };
        let history = history.as_ref();
        // KV-aware retries may bypass a target without rewriting its binding.
        let failed_workers = Mutex::new(Vec::new());
        let failed_workers = &failed_workers;
        let arrival = &arrival;
        let response = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            // operation per attempt
            |attempt: u32| async move {
                // Each backend attempt is a fresh scheduling arrival. The
                // previous ProgramCompletion finishes exactly once before a
                // retry invokes this closure again.
                let program_completion = match self
                    .acquire_program_completion(headers, typed_req, model_id, route, arrival)
                    .await
                {
                    Ok(completion) => completion,
                    Err(ScheduleError::QueueTimeout) if kv_program => {
                        let mut response =
                            Self::schedule_error_response(ScheduleError::QueueTimeout);
                        response
                            .extensions_mut()
                            .insert(ScheduleError::QueueTimeout);
                        return response;
                    }
                    Err(error) => return Self::schedule_error_response(error),
                };
                let forced_worker_url = program_completion
                    .as_ref()
                    .map(|completion| completion.dispatch().target_id.as_str());
                let policy = if program_completion.is_some() && kv_program {
                    self.kv_program_policy(model_id)
                } else {
                    self.policy_for_model(model_id)
                };
                let pin = self.session_pin(policy.as_ref());
                let excluded = failed_workers.lock().clone();
                let selected_worker = placement
                    .select(
                        policy.as_ref(),
                        pin.as_deref(),
                        forced_worker_url.map(|target| (target, expected_model)),
                        &excluded,
                        attempt,
                        history.map(|capture| &capture.request),
                    )
                    .await;
                let selection = match selected_worker {
                    Some(selection) => selection,
                    None if forced_worker_url.is_some() => {
                        return Self::program_target_unavailable_response(route)
                    }
                    None => {
                        RouterMetrics::record_request_error(route, "no_available_workers");
                        return (
                            StatusCode::SERVICE_UNAVAILABLE,
                            "No available workers (all circuits open or unhealthy)",
                        )
                            .into_response();
                    }
                };

                let WorkerAttempt {
                    worker,
                    load,
                    decision_trace,
                    history: observation,
                } = WorkerAttempt::start(
                    selection,
                    policy.as_ref(),
                    program_completion.is_some(),
                    pin.as_ref()
                        .is_some_and(|pin| pin.needs_request_load(policy.name())),
                );
                let history = history.zip(observation).map(|(capture, observation)| {
                    capture.bind(
                        observation,
                        policy.clone(),
                        self.worker_registry.clone(),
                        worker.url(),
                    )
                });
                let response = self
                    .send_typed_request(
                        typed_req,
                        TypedDispatch {
                            headers,
                            route,
                            worker_url: worker.url(),
                            is_stream,
                            worker_key_overrides_auth,
                            completion,
                            load,
                            prepared: (*prepared).clone(),
                            history,
                            request_body: injected_body.clone(),
                            traffic: UserTraffic::begin(worker.as_ref()),
                        },
                        program_completion,
                    )
                    .instrument(runtime::dispatch_span(decision_trace.as_ref()))
                    .await;

                // Client errors (4xx) are not worker failures - only server errors (5xx)
                // should count against the circuit breaker.
                let status = response.status();
                self.record_worker_outcome(worker.as_ref(), status);
                if is_retryable_status(status)
                    && (kv_aware_ops(policy.as_ref()).is_some() || pin.is_some())
                {
                    failed_workers.lock().push(worker.url().to_string());
                }

                response
            },
            // Do not restart the KV admission deadline after a local timeout.
            |res, _| {
                is_retryable_status(res.status())
                    && res.extensions().get::<ScheduleError>().is_none()
            },
            // on_backoff hook
            |delay, attempt| {
                RouterMetrics::record_retry(route);
                RouterMetrics::record_retry_backoff_duration(delay, attempt);
            },
            // on_exhausted hook
            || RouterMetrics::record_retries_exhausted(route),
        )
        .await;

        if response.status().is_success() {
            let duration = start.elapsed();
            RouterMetrics::record_request(route);
            RouterMetrics::record_generate_duration(duration);
        } else if !is_retryable_status(response.status()) {
            RouterMetrics::record_request_error(route, "non_retryable_error");
        }

        response
    }

    // Helper: return base worker URL (strips DP suffix when enabled)
    fn worker_base_url(&self, worker_url: &str) -> String {
        if self.intra_node_data_parallel_size > 1 {
            if let Ok((prefix, _)) = dp_utils::extract_dp_rank(worker_url) {
                return prefix.to_string();
            }
        }
        worker_url.to_string()
    }

    // Generic simple routing for GET/POST without JSON body
    async fn route_simple_request(
        &self,
        headers: Option<&HeaderMap>,
        endpoint: &str,
        method: Method,
    ) -> Response {
        // TODO: currently the vllm worker is using in-memory state management, so this implementation has to fan out to all workers.
        // Eventually, we need to have router to manage the chat history with a proper database, will update this implementation accordingly.
        let worker_urls = self.get_worker_urls();
        if worker_urls.is_empty() {
            return (StatusCode::SERVICE_UNAVAILABLE, "No available workers").into_response();
        }

        let mut last_response: Option<Response> = None;
        for worker_url in worker_urls {
            let base = self.worker_base_url(&worker_url);

            let url = format!("{}/{}", base, endpoint);
            let route_name = format!("/{}", endpoint);
            let method_name = method.as_str().to_string();
            let mut request_builder = match method.clone() {
                Method::GET => self.client.get(&url),
                Method::POST => self.client.post(&url),
                _ => {
                    return (
                        StatusCode::METHOD_NOT_ALLOWED,
                        "Unsupported method for simple routing",
                    )
                        .into_response()
                }
            };

            if let Some(hdrs) = headers {
                let forwarded = header_utils::sanitize_request_headers(hdrs);
                for (name, value) in &forwarded {
                    let name_lc = name.as_str().to_lowercase();
                    if name_lc != "content-type"
                        && name_lc != "content-length"
                        && !header_utils::TRACE_HEADER_NAMES.contains(&name_lc.as_str())
                    {
                        request_builder = request_builder.header(name, value);
                    }
                }
            }

            match otel_http::send_client_request(
                request_builder,
                headers,
                ClientRequestOptions {
                    method: &method_name,
                    url: &url,
                    route: Some(&route_name),
                    request_phase: None,
                },
            )
            .await
            {
                Ok(res) => {
                    let status = StatusCode::from_u16(res.status().as_u16())
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    let response_headers = header_utils::preserve_response_headers(res.headers());
                    match res.bytes().await {
                        Ok(body) => {
                            let mut response = Response::new(axum::body::Body::from(body));
                            *response.status_mut() = status;
                            *response.headers_mut() = response_headers;
                            if status.is_success() {
                                return response;
                            }
                            last_response = Some(response);
                        }
                        Err(e) => {
                            last_response = Some(
                                (
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("Failed to read response: {}", e),
                                )
                                    .into_response(),
                            );
                        }
                    }
                }
                Err(e) => {
                    last_response = Some(
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Request failed: {}", e),
                        )
                            .into_response(),
                    );
                }
            }
        }

        last_response
            .unwrap_or_else(|| (StatusCode::BAD_GATEWAY, "No worker response").into_response())
    }

    // Route a GET request with provided headers to a specific endpoint
    async fn route_get_request(&self, headers: Option<&HeaderMap>, endpoint: &str) -> Response {
        self.route_simple_request(headers, endpoint, Method::GET)
            .await
    }

    // Route a POST request with empty body to a specific endpoint
    async fn route_post_empty_request(
        &self,
        headers: Option<&HeaderMap>,
        endpoint: &str,
    ) -> Response {
        self.route_simple_request(headers, endpoint, Method::POST)
            .await
    }

    pub async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        validate_http_rank(worker_url, self.intra_node_data_parallel_size)?;
        if self
            .program_scheduler
            .as_ref()
            .is_some_and(|s| s.uses_kv_aware_binding())
            && !crate::backend::is_grpc_url(worker_url)
        {
            return Err("kv_aware Program binding requires gRPC workers".into());
        }
        let base = self.worker_base_url(worker_url);
        let mut urls = self.get_worker_urls();
        urls.push(worker_url.to_string());
        crate::backend::classify_worker_urls(&urls)?;

        let budget = StartupBudget::new(
            self.worker_startup_timeout_secs,
            self.worker_startup_check_interval_secs,
        );
        let health_timeout = Duration::from_secs(self.health_config.timeout_secs);
        let client = reqwest::Client::builder()
            .timeout(health_timeout)
            .build()
            .map_err(|e| format!("Failed to create HTTP client: {}", e))?;
        let worker_api_key = self.frontend.worker_key(worker_url);
        let mut last_health_error = String::from("none");

        loop {
            if budget.remaining().is_zero() {
                let message = format!(
                    "Timeout {}s waiting for worker {} to become healthy (last health check: {}). Please set --router-worker-startup-timeout-secs (vllm_router.launch_server) or --worker-startup-timeout-secs (vllm_worker.router) to a larger value",
                    self.worker_startup_timeout_secs, worker_url, last_health_error
                );
                error!("{}", message);
                return Err(message);
            }

            let health_result = if crate::backend::is_grpc_url(worker_url) {
                // No test covers this limit: it shortens a 2 s probe, so a test
                // would hinge on a sub-second wall-clock bound.
                check_grpc_health_within(
                    worker_url,
                    worker_api_key.as_deref(),
                    budget.probe(Duration::from_secs(2)),
                )
                .await
            } else {
                let health_url = format!("{base}/health");
                let request = worker_get(&client, &health_url, self.api_key.as_deref())
                    .timeout(budget.probe(health_timeout));
                match otel_http::send_request(request).await {
                    Ok(res) if res.status().is_success() => Ok(()),
                    Ok(res) => Err(format!("HTTP health status {}", res.status())),
                    Err(error) => Err(error.to_string()),
                }
            };

            match health_result {
                Ok(()) => {
                    if self.intra_node_data_parallel_size > 1 {
                        // Expand worker URL into multiple DP-aware URLs based on configured intra_node_data_parallel_size
                        // (e.g., "http://host:8000" → "http://host:8000@0", "@1", etc.)
                        // without querying the worker
                        let url_vec = vec![String::from(worker_url)];
                        let dp_url_vec = dp_utils::get_dp_aware_workers(
                            &url_vec,
                            &self.api_key,
                            self.intra_node_data_parallel_size,
                        )
                        .await
                        .map_err(|e| format!("Failed to get dp-aware workers: {}", e))?;
                        let mut worker_added: bool = false;
                        let mut conductor_registered = false;
                        for dp_url in &dp_url_vec {
                            if self.worker_registry.get_by_url(dp_url).is_some() {
                                warn!("Worker {} already exists", dp_url);
                                continue;
                            }
                            info!("Added worker: {}", dp_url);
                            let (base_url, dp_rank) = dp_utils::parse_worker_url(dp_url);
                            let policy = self.policy_registry.get_default_policy();
                            let labels = if kv_aware_ops(policy.as_ref()).is_some() {
                                crate::kv_index::discovery::served_model_labels(
                                    &self.client,
                                    &base_url,
                                    self.api_key.as_deref(),
                                    dp_rank,
                                    None,
                                )
                                .await
                            } else {
                                HashMap::new()
                            };
                            // The last sibling may disappear while fetching labels.
                            // Only decide whether we can reuse its registration now.
                            let discover = self
                                .kv_index_supervisor
                                .as_ref()
                                .is_some_and(|s| s.match_provider_for_worker(&base).is_none());
                            if discover {
                                self.discover_kv_worker(&base).await;
                            }
                            let new_worker = DPAwareWorker::new(
                                base_url,
                                dp_rank.unwrap_or(0),
                                self.intra_node_data_parallel_size,
                                WorkerType::Regular,
                            )
                            .with_labels(labels)
                            .with_circuit_breaker_config(self.circuit_breaker_config.clone())
                            .with_health_config(self.health_config.clone())
                            .with_selected_worker_api_key(worker_api_key.clone());

                            let _membership = self.kv_membership.lock();
                            if self.worker_registry.get_by_url(dp_url).is_some() {
                                continue;
                            }
                            // A sibling may have installed the registration during discovery.
                            // Read metadata and provider together after the last await.
                            let registration = self
                                .kv_index_supervisor
                                .as_ref()
                                .and_then(|s| s.worker_registration_for_worker(&base));
                            // Removing the last rank also retires an in-flight probe.
                            // Do not advertise a worker with no lifecycle to refresh it.
                            if self.kv_index_supervisor.is_some() && registration.is_none() {
                                return Err(format!("KV registration for {base} was removed during discovery; retry the add"));
                            }
                            let worker_arc: Arc<dyn Worker> = Arc::new(new_worker);
                            self.worker_registry.register(worker_arc.clone());
                            let info = registration.as_ref().and_then(|r| r.info.as_ref());
                            if let Some(conductor) = &self.conductor {
                                if !conductor_registered {
                                    if let Some(supervisor) = self.kv_index_supervisor.as_ref() {
                                        Self::schedule_conductor_registration(
                                            conductor,
                                            supervisor,
                                            &base,
                                            worker_arc.url(),
                                            info,
                                        );
                                        conductor_registered = true;
                                    }
                                }
                            }
                            let model_id = worker_arc.model_id();
                            let policy = self.policy_registry.on_worker_added(model_id, None);
                            let attach = |worker: &Arc<dyn Worker>| {
                                let effective = Self::conductor_registration(
                                    registration.as_ref(),
                                    info,
                                    self.conductor.as_ref(),
                                    self.kv_index_supervisor.as_deref(),
                                    worker.as_ref(),
                                );
                                Self::attach_kv_provider(
                                    &self.policy_registry,
                                    worker,
                                    effective.as_ref(),
                                    info,
                                    self.completion_history,
                                )
                            };
                            attach(&worker_arc);
                            // A retry can restore a subscriber for earlier, load-only ranks.
                            if discover
                                && (self.conductor.is_some()
                                    || registration.as_ref().is_some_and(|r| r.provider.is_some()))
                            {
                                for sibling in
                                    self.worker_registry.get_by_type(&WorkerType::Regular)
                                {
                                    if sibling.base_url() == base
                                        && sibling.url() != worker_arc.url()
                                    {
                                        attach(&sibling);
                                    }
                                }
                            }

                            // If this is a cache-aware policy, update it with all workers for this model
                            if policy.needs_cache_routing_key() {
                                if let Some(cache_aware) = policy
                                    .as_any()
                                    .downcast_ref::<crate::policies::CacheAwarePolicy>(
                                ) {
                                    let model_workers =
                                        self.worker_registry.get_by_model_fast(model_id);
                                    cache_aware.init_workers(&model_workers);
                                }
                            }

                            worker_added = true;
                        }
                        if !worker_added {
                            return Err(format!("No worker added for {}", worker_url));
                        }
                    } else {
                        let (worker, policy) = self
                            .add_regular_worker(worker_url, worker_api_key.clone())
                            .await?;
                        let model_id = worker.model_id();
                        info!("Added worker: {}", worker_url);

                        // If this is a cache-aware policy, add this worker to it
                        if policy.needs_cache_routing_key() {
                            if let Some(cache_aware) = policy
                                .as_any()
                                .downcast_ref::<crate::policies::CacheAwarePolicy>(
                            ) {
                                // Get all workers for this model
                                let model_workers =
                                    self.worker_registry.get_by_model_fast(model_id);
                                cache_aware.init_workers(&model_workers);
                            }
                        }
                    }

                    RouterMetrics::set_active_workers(self.worker_registry.get_all().len());

                    return Ok(format!("Successfully added worker: {}", worker_url));
                }
                Err(e) => {
                    debug!("Worker {} health check pending - error: {}", worker_url, e);
                    last_health_error = e;

                    if !worker_url.starts_with("http://")
                        && !worker_url.starts_with("https://")
                        && !crate::backend::is_grpc_url(worker_url)
                    {
                        warn!("The worker url {} does not have http or https prefix. Please add the prefix to the url.", worker_url);
                    }

                    tokio::time::sleep(budget.backoff()).await;
                    continue;
                }
            }
        }
    }

    pub fn remove_worker(&self, worker_url: &str) {
        if self.intra_node_data_parallel_size > 1 && dp_utils::extract_dp_rank(worker_url).is_err()
        {
            let prefix = format!("{worker_url}@");
            let removed = {
                let _membership = self.kv_membership.lock();
                let removed: Vec<_> = self
                    .worker_registry
                    .get_all()
                    .iter()
                    .filter(|w| w.url().starts_with(&prefix))
                    .filter_map(|w| self.remove_worker_locked(w.url()))
                    .collect();
                if let Some(first) = removed.first() {
                    self.retire_unshared_source(first.base_url(), None);
                }
                removed
            };
            for worker in removed {
                info!("Removed worker: {}", worker.url());
            }
        } else if self.remove_registered_worker(worker_url).is_some() {
            info!("Removed worker: {}", worker_url);
        } else {
            warn!("Worker {} not found, skipping removal", worker_url);
            return;
        }
        RouterMetrics::set_active_workers(self.worker_registry.get_all().len());
    }

    async fn get_worker_load(&self, worker_url: &str) -> Option<isize> {
        Self::get_worker_load_static(&self.client, worker_url, self.api_key.as_deref()).await
    }

    // Background task to monitor worker loads
    async fn monitor_worker_loads(
        worker_urls: Vec<String>,
        tx: tokio::sync::watch::Sender<HashMap<String, isize>>,
        interval_secs: u64,
        policy: Arc<dyn LoadBalancingPolicy>,
        client: Client,
        api_key: Option<String>,
        workers: Arc<WorkerRegistry>,
    ) {
        let mut interval = tokio::time::interval(Duration::from_secs(interval_secs));

        loop {
            interval.tick().await;

            let mut loads = HashMap::new();
            for url in &worker_urls {
                super::worker_load::insert_probe(
                    &mut loads,
                    url.clone(),
                    Self::get_worker_load_static(&client, url, api_key.as_deref()).await,
                );
            }

            // An all-zero poll is tracking disabled. An all-error poll must
            // not keep the previous ranking. Both publish an empty map.
            let loads = super::worker_load::loads_for_policy(loads);
            let locals = super::worker_load::local_loads(&workers);
            policy.on_sampled_loads(&loads, &locals);
            if tx.send(loads).is_err() {
                break;
            }
        }
    }

    // Static version of get_worker_load for use in monitoring task
    async fn get_worker_load_static(
        client: &reqwest::Client,
        worker_url: &str,
        api_key: Option<&str>,
    ) -> Option<isize> {
        let worker_url = if worker_url.contains("@") {
            // Need to extract the URL from "http://host:port@dp_rank"
            let (worker_url_prefix, _dp_rank) = match dp_utils::extract_dp_rank(worker_url) {
                Ok(tup) => tup,
                Err(e) => {
                    debug!("Failed to extract dp_rank: {}", e);
                    return None;
                }
            };
            worker_url_prefix
        } else {
            worker_url
        };

        fetch_worker_load(client, worker_url, api_key).await
    }

    async fn build_rerank_response(
        req: &RerankRequest,
        response: Response,
    ) -> anyhow::Result<Response> {
        let (_, response_body) = response.into_parts();
        let body_bytes = to_bytes(response_body, usize::MAX).await?;
        let rerank_results = serde_json::from_slice::<Vec<RerankResult>>(&body_bytes)?;
        let mut rerank_response =
            RerankResponse::new(rerank_results, req.model.clone(), req.rid.clone());
        rerank_response.sort_by_score();
        if let Some(top_k) = req.top_k {
            rerank_response.apply_top_k(top_k);
        }
        if !req.return_documents {
            rerank_response.drop_documents();
        }
        Ok(Json(rerank_response).into_response())
    }
}

use async_trait::async_trait;

#[async_trait]
impl WorkerManagement for Router {
    async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        Router::add_worker(self, worker_url).await
    }

    fn remove_worker(&self, worker_url: &str) {
        Router::remove_worker(self, worker_url)
    }

    fn get_worker_urls(&self) -> Vec<String> {
        Router::get_worker_urls(self)
    }

    fn list_workers_with_slots(&self) -> (Vec<String>, std::collections::HashMap<String, usize>) {
        self.worker_registry.list_with_load_slots()
    }
}

#[async_trait]
impl RouterTrait for Router {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn scheduling_diagnostics(&self) -> Option<serde_json::Value> {
        let scheduler = self.program_scheduler.as_ref()?;
        let mut diagnostics = serde_json::to_value(scheduler.diagnostics()).ok()?;
        diagnostics["token_estimation"] =
            serde_json::to_value(self.program_token_estimator.diagnostics()).ok()?;
        Some(diagnostics)
    }

    async fn health(&self, _req: Request<Body>) -> Response {
        let workers = self.worker_registry.get_all();
        let unhealthy_servers: Vec<_> = workers
            .iter()
            .filter(|w| !w.is_healthy())
            .map(|w| w.url().to_string())
            .collect();

        if unhealthy_servers.is_empty() {
            (StatusCode::OK, "All servers healthy").into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Unhealthy servers: {:?}", unhealthy_servers),
            )
                .into_response()
        }
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        match self.select_first_worker() {
            Ok(worker_url) if crate::backend::is_grpc_url(&worker_url) => {
                // vLLM Rust gRPC exposes canonical grpc.health.v1 for
                // readiness. That is not equivalent to /health_generate,
                // which router HTTP/PD paths treat as a generation-capability
                // probe, so all-gRPC mode returns an explicit 501.
                return (
                    StatusCode::NOT_IMPLEMENTED,
                    "/health_generate is not implemented for gRPC workers; use /health for gRPC readiness",
                )
                    .into_response();
            }
            Ok(_) => {}
            Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
        }
        self.proxy_get_request(req, "health_generate").await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        match self.select_first_worker() {
            Ok(worker_url) if crate::backend::is_grpc_url(&worker_url) => {
                return match crate::backend::control::get_grpc_server_info_with_auth(
                    &worker_url,
                    self.frontend.worker_key(&worker_url).as_deref(),
                    Duration::from_secs(2),
                )
                .await
                {
                    Ok(info) => (
                        StatusCode::OK,
                        Json(crate::backend::server_info_json(&info)),
                    )
                        .into_response(),
                    Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
                };
            }
            Ok(_) => {}
            Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
        }
        self.proxy_get_request(req, "get_server_info").await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        match self.select_first_worker() {
            Ok(worker_url) if crate::backend::is_grpc_url(&worker_url) => {
                return match crate::backend::control::get_grpc_model_info_with_auth(
                    &worker_url,
                    self.frontend.worker_key(&worker_url).as_deref(),
                    Duration::from_secs(2),
                )
                .await
                {
                    Ok(info) => (
                        StatusCode::OK,
                        Json(crate::backend::openai_models_json(&info)),
                    )
                        .into_response(),
                    Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
                };
            }
            Ok(_) => {}
            Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
        }
        self.proxy_get_request(req, "v1/models").await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        match self.select_first_worker() {
            Ok(worker_url) if crate::backend::is_grpc_url(&worker_url) => {
                return match crate::backend::control::get_grpc_model_info_with_auth(
                    &worker_url,
                    self.frontend.worker_key(&worker_url).as_deref(),
                    Duration::from_secs(2),
                )
                .await
                {
                    Ok(info) => (StatusCode::OK, Json(crate::backend::model_info_json(&info)))
                        .into_response(),
                    Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
                };
            }
            Ok(_) => {}
            Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
        }
        self.proxy_get_request(req, "get_model_info").await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/generate", model_id)
            .await
    }

    async fn route_inference_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &InferenceGenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/inference/v1/generate", model_id)
            .await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/chat/completions", model_id)
            .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_prepared_request(headers, body, "/v1/completions", model_id, None, false)
            .await
    }

    async fn route_completion_raw(
        &self,
        headers: Option<&HeaderMap>,
        body: Arc<CompletionRequest>,
        raw: axum::body::Bytes,
        model_id: Option<&str>,
    ) -> Response {
        // DP rewrites and non-KV routes preserve their pre-existing typed wire.
        let effective_model_id = model_id
            .or_else(|| body.get_model())
            .filter(|model| self.worker_registry.has_model(model));
        let policy = self.policy_for_model(effective_model_id);
        let preserve_raw =
            self.intra_node_data_parallel_size == 1 && kv_aware_ops(policy.as_ref()).is_some();
        let raw = if preserve_raw {
            Some(raw)
        } else {
            drop(raw);
            None
        };
        self.route_prepared_request(
            headers,
            body.as_ref(),
            "/v1/completions",
            model_id,
            raw,
            false,
        )
        .await
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        body: &ResponsesRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/responses", model_id)
            .await
    }

    async fn get_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        let endpoint = format!("v1/responses/{}", response_id);
        self.route_get_request(headers, &endpoint).await
    }

    async fn cancel_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        let endpoint = format!("v1/responses/{}/cancel", response_id);
        self.route_post_empty_request(headers, &endpoint).await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        body: &MessagesRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_prepared_request(headers, body, "/v1/messages", model_id, None, true)
            .await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        // Record embeddings-specific metrics in addition to general request metrics
        let start = Instant::now();
        let res = self
            .route_typed_request(headers, body, "/v1/embeddings", model_id)
            .await;

        // Embedding specific metrics
        if res.status().is_success() {
            RouterMetrics::record_embeddings_request();
            RouterMetrics::record_embeddings_duration(start.elapsed());
        } else {
            let error_type = format!("http_{}", res.status().as_u16());
            RouterMetrics::record_embeddings_error(&error_type);
        }

        res
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &RerankRequest,
        model_id: Option<&str>,
    ) -> Response {
        if let Err(e) = body.validate() {
            return (StatusCode::BAD_REQUEST, e).into_response();
        }
        let response = self
            .route_typed_request(headers, body, "/v1/rerank", model_id)
            .await;
        if response.status().is_success() {
            match Self::build_rerank_response(body, response).await {
                Ok(rerank_response) => rerank_response,
                Err(e) => {
                    error!("Failed to build rerank response: {}", e);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Failed to build rerank response".to_string(),
                    )
                        .into_response();
                }
            }
        } else {
            response
        }
    }

    async fn flush_cache(&self) -> Response {
        // Get all worker URLs
        let worker_urls = self.get_worker_urls();

        // Send one flush per physical endpoint, concurrently.
        let mut endpoints = std::collections::HashSet::new();
        let mut tasks = Vec::new();
        for worker_url in &worker_urls {
            let base_url = match dp_utils::extract_dp_rank(worker_url) {
                Ok((base_url, _)) => base_url,
                Err(e) if self.intra_node_data_parallel_size > 1 => {
                    error!("Failed to extract dp_rank: {}", e);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Failed to extract dp_rank: {}", e),
                    )
                        .into_response();
                }
                Err(_) => worker_url,
            }
            .trim_end_matches('/');
            if endpoints.insert(base_url) {
                tasks.push(flush_worker_cache(
                    &self.client,
                    base_url,
                    self.api_key.as_deref(),
                ));
            }
        }

        // Wait for all responses
        let results = futures_util::future::join_all(tasks).await;

        // Check if all succeeded
        let all_success = results.iter().all(Result::is_ok);

        if all_success {
            (StatusCode::OK, "Cache flushed on all servers").into_response()
        } else {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Cache flush failed on one or more servers",
            )
                .into_response()
        }
    }

    async fn get_worker_loads(&self) -> Response {
        let urls = self.get_worker_urls();
        let mut loads = Vec::new();

        // Get loads from all workers
        for url in &urls {
            let load = self.get_worker_load(url).await.unwrap_or(-1);
            loads.push(serde_json::json!({
                "worker": url,
                "load": load
            }));
        }

        Json(serde_json::json!({
            "workers": loads
        }))
        .into_response()
    }

    fn monitors_kv_events(&self) -> bool {
        self.kv_index_supervisor.is_some()
    }

    fn router_type(&self) -> &'static str {
        "regular"
    }

    fn readiness(&self) -> Response {
        // Regular router is ready if it has at least one healthy worker
        let workers = self.worker_registry.get_all();
        let healthy_count = workers.iter().filter(|w| w.is_healthy()).count();
        let total_workers = workers.len();

        if healthy_count > 0 {
            Json(serde_json::json!({
                "status": "ready",
                "healthy_workers": healthy_count,
                "total_workers": total_workers
            }))
            .into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "status": "not_ready",
                    "reason": "no healthy workers available",
                    "total_workers": total_workers
                })),
            )
                .into_response()
        }
    }

    /// Route a transparent proxy request to a backend worker
    /// Forwards the request as-is to a selected worker
    async fn route_transparent(
        &self,
        headers: Option<&HeaderMap>,
        path: &str,
        method: &Method,
        body: serde_json::Value,
    ) -> Response {
        if let Some(response) =
            reject_full_report(self.kv_index_supervisor.is_some(), body.get("vllm_xargs"))
        {
            return response;
        }
        debug!("Transparent proxy: routing {} {} to backend", method, path);
        let start = Instant::now();

        let model_id = body.get("model").and_then(serde_json::Value::as_str);
        let routing_model = model_id.filter(|model| self.worker_registry.has_model(model));
        let workers = self.available_workers(routing_model);
        if workers.is_empty() {
            RouterMetrics::record_request_error(path, "no_available_workers");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                "No available workers".to_string(),
            )
                .into_response();
        }

        let policy = self.policy_for_model(routing_model);
        let kv_ops = kv_aware_ops(policy.as_ref());
        // Serializing the whole body is expensive when it carries base64
        // media; only consumers that actually read the text pay for it.
        let request_text = if (policy.needs_request_text() && !policy.needs_cache_routing_key())
            || self.program_scheduler.is_some()
        {
            serde_json::to_string(&body).ok()
        } else {
            None
        };
        let is_stream = body
            .get("stream")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let lora_name = body
            .get("lora_name")
            .and_then(serde_json::Value::as_str)
            .filter(|name| !name.is_empty())
            .or_else(|| {
                kv_ops?;
                inferred_lora_name(&workers, model_id?)
            });
        let cache_salt = body
            .get("cache_salt")
            .and_then(serde_json::Value::as_str)
            .filter(|salt| !salt.is_empty());
        let pin = self.session_pin(policy.as_ref());
        let keys = self.placement_keys(
            policy.as_ref(),
            pin.is_some(),
            || {
                resolve_affinity_identity(headers, IdentityFields::from_body(&body))
                    .ok()
                    .flatten()
            },
            routing_model,
            model_id,
        );
        let http_inputs = if *method == Method::POST
            && (kv_ops.is_some() || policy.needs_cache_routing_key())
            && !keys.kv.as_ref().is_some_and(|key| {
                kv_ops.is_some_and(|ops| ops.has_affinity(&workers, lora_name, cache_salt, key))
            }) {
            Some(
                prepare_http_kv_inputs(
                    &self.client,
                    &workers,
                    headers,
                    &body,
                    path,
                    self.api_key.as_deref(),
                    self.prefix_preparation_timeout,
                    kv_ops.is_some(),
                )
                .await,
            )
        } else {
            None
        };
        let request_tokens = http_inputs
            .as_ref()
            .map(KvRequestTokens::PerWorker)
            .unwrap_or(KvRequestTokens::Shared(None));
        let cache_read_fallback = kv_ops.and_then(|_| http_cache_read_fallback(&body));
        if let Some(reason) = cache_read_fallback {
            RouterMetrics::record_kv_placement_lookup(reason);
        }
        let program_completion = if *method == Method::POST {
            match self
                .acquire_program_completion_from_payload(
                    headers,
                    Some(&body),
                    model_id,
                    path,
                    request_text.as_deref().unwrap_or_default(),
                )
                .await
            {
                Ok(completion) => completion,
                Err(error) => {
                    RouterMetrics::record_request_error(path, "program_scheduling_error");
                    return Self::schedule_error_response(error);
                }
            }
        } else {
            None
        };
        let request = RegularRequest {
            history: None,
            policy: policy.as_ref(),
            model_id,
            tokens: request_tokens,
            lora_name,
            cache_salt,
            affinity_key: keys.kv.as_ref(),
            cache_read_fallback,
        };
        let destination = match &program_completion {
            Some(completion) => Destination::Program {
                target: &completion.dispatch().target_id,
                // The transparent proxy permits aliases outside the registry.
                expected_model: None,
            },
            None => Destination::Native {
                workers: &workers,
                excluded: &[],
                pin: pin.as_deref(),
                session: keys.session.as_deref(),
            },
        };
        let selection = self.place(
            request,
            destination,
            model_id,
            headers,
            None,
            |text| match text {
                LegacyText::CacheKey => Some(Cow::Owned(
                    crate::protocols::spec::cache_routing::for_route(&body, path),
                )),
                LegacyText::Request => request_text.as_deref().map(Cow::Borrowed),
            },
        );
        let Some(selection) = selection else {
            if let Some(completion) = &program_completion {
                completion.finish(false);
            }
            RouterMetrics::record_request_error(path, "no_available_workers");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                "Failed to select the Program target".to_string(),
            )
                .into_response();
        };
        let attempt = WorkerAttempt::start(
            selection,
            policy.as_ref(),
            program_completion.is_some(),
            pin.as_ref()
                .is_some_and(|pin| pin.needs_request_load(policy.name())),
        );
        self.send_transparent_request(
            dispatch::TransparentDispatch {
                headers,
                path,
                method,
                body,
                is_stream,
                start,
            },
            attempt,
            program_completion,
        )
        .await
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
