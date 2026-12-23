use super::completion_route::{prepare_completion_route, reject_full_report, CompletionRoute};
use super::kv_aware_history::{HistoryAttempt, HistoryCapture};
use super::program_adapter::{
    prepare_stream_usage_body, settle_grpc_response, ProgramCompletion, SseUsageStripper, StreamEnd,
};
use super::response_usage::{observe_json_response, observe_json_stream, observe_unavailable};
use crate::backend::health::check_grpc_health_within;
use crate::backend::preprocess::{
    http_cache_read_fallback, prepare_completion_direct_inputs, prepare_http_kv_inputs,
};
use crate::backend::token_count::{
    client_token_ids_fingerprint, exact_prompt_tokens_from_json, prepared_chat_fingerprint,
};
use crate::backend::{
    stream_output::{output_frame_tracking, OutputFrameConsumer, OutputFrameProducer},
    PrepareError,
};
use crate::config::types::RetryConfig;
use crate::core::worker::{
    fetch_worker_load, flush_worker_cache, worker_get, UNLABELED_WORKER_MODEL_ID,
};
use crate::core::worker_canary::UserTraffic;
use crate::core::{
    is_retryable_status, BasicWorker, CircuitBreakerConfig, DPAwareWorker, HealthConfig,
    RetryExecutor, Worker, WorkerRegistry, WorkerType,
};
use crate::kv_decision::KvDecisionStage;
use crate::kv_index::{
    discovery::{inferred_lora_name, WorkerRegistration},
    observation::{KvRouteAttempt, UnavailableReason},
    KvIndexSupervisor, WorkerKvInfo,
};
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::{
    kv_aware_ops, register_kv_target_for_policy, select_with_kv_observation,
    select_with_kv_observation_and_history, AffinityKey, KvRequestSlot, KvRequestTokens,
    LoadBalancingPolicy, ObservedKvSelection, PolicyRegistry, QualifiedKvInput, SelectionIdentity,
};
use crate::program_scheduling::{
    ArrivalTokenFacts, BackendObservationProvider, ProgramIdentity, ProgramScheduler,
    ProgramSchedulerConfig, ProgramTarget, ScheduleError, TokenFacts,
    VllmMetricsObservationProvider,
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
use crate::routers::{RouterTrait, WorkerManagement};
use crate::token_estimator::{MomentumTokenEstimator, TokenEstimateScope};
use axum::body::to_bytes;
use axum::{
    body::Body,
    extract::Request,
    http::{
        header::CONTENT_LENGTH, header::CONTENT_TYPE, HeaderMap, HeaderValue, Method, StatusCode,
    },
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{Stream, StreamExt};
use parking_lot::Mutex;
use reqwest::Client;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, info, warn, Instrument, Span};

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

struct LoadTrackedBody {
    inner: Pin<
        Box<dyn futures_util::Stream<Item = Result<bytes::Bytes, axum::Error>> + Send + 'static>,
    >,
    // Fields drop in declaration order. Let the SSE body observe the live
    // sender on disconnect before cancellation can close it.
    producer_abort: AbortProducerOnDrop,
    load: RequestLoadGuard,
    /// gRPC and Completion streams report the frame containing model output.
    /// Other HTTP streams retain their first-frame behavior.
    output_frame: Option<OutputFrameConsumer>,
}

struct AbortProducerOnDrop(Option<tokio::task::AbortHandle>);

impl Drop for AbortProducerOnDrop {
    fn drop(&mut self) {
        if let Some(abort) = self.0.take() {
            abort.abort();
        }
    }
}

struct RequestLoadState {
    worker: Option<Arc<dyn Worker>>,
    kv_slot: Option<KvRequestSlot>,
    kv_attempt: Option<Arc<KvRouteAttempt>>,
    released: AtomicBool,
}

/// Owns an admitted attempt across dispatch and response consumption. Any
/// cancellation or completion releases the shared counters exactly once.
#[derive(Clone)]
pub(super) struct RequestLoadGuard {
    state: Arc<RequestLoadState>,
}

impl RequestLoadGuard {
    pub(super) fn new(worker: Option<Arc<dyn Worker>>, kv_slot: Option<KvRequestSlot>) -> Self {
        Self::with_attempt(worker, kv_slot, None)
    }

    fn with_attempt(
        worker: Option<Arc<dyn Worker>>,
        kv_slot: Option<KvRequestSlot>,
        kv_attempt: Option<Arc<KvRouteAttempt>>,
    ) -> Self {
        if let Some(load) = worker.as_ref().and_then(|w| w.load_state()) {
            load.track_running_requests();
        }
        Self {
            state: Arc::new(RequestLoadState {
                worker,
                kv_slot,
                kv_attempt,
                released: AtomicBool::new(false),
            }),
        }
    }

    fn from_selection(
        worker: Arc<dyn Worker>,
        receipt: Option<(
            crate::policies::KvSelectionReceipt,
            Option<crate::kv_index::KvRoutePrediction>,
        )>,
        tracked: bool,
    ) -> Self {
        let tracked = tracked || receipt.is_some();
        if tracked && receipt.is_none() {
            worker.increment_load();
        }
        let (kv_slot, kv_attempt) = match receipt {
            Some((receipt, prediction)) => {
                let attempt = KvRouteAttempt::for_http(prediction, worker.url());
                (receipt.slot, attempt)
            }
            None => (None, None),
        };
        Self::with_attempt(tracked.then_some(worker), kv_slot, kv_attempt)
    }

    fn tracks_worker(&self) -> bool {
        self.state.worker.is_some()
    }

    fn kv_attempt(&self) -> Option<Arc<KvRouteAttempt>> {
        self.state.kv_attempt.clone()
    }

    fn response_observation(
        &self,
        status: StatusCode,
        sent_to: &str,
        program_target: Option<&str>,
    ) -> Option<Arc<KvRouteAttempt>> {
        let attempt = self.kv_attempt()?;
        let unattributed = program_target.is_some_and(|bound| {
            bound != sent_to
                || !self.state.worker.as_ref().is_some_and(|worker| {
                    worker.url() == sent_to && worker.worker_type() == WorkerType::Regular
                })
        });
        if unattributed {
            observe_unavailable(&attempt, status, UnavailableReason::PdUsageNotComparable);
            None
        } else {
            Some(attempt)
        }
    }

    fn begin_decode(&self) {
        if let Some(slot) = &self.state.kv_slot {
            slot.begin_decode();
        }
    }

    fn release(&self) {
        if self.state.released.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(slot) = &self.state.kv_slot {
            slot.release();
        }
        if let Some(worker) = &self.state.worker {
            worker.decrement_load();
        }
    }
}

impl Drop for RequestLoadGuard {
    fn drop(&mut self) {
        self.release();
    }
}

impl futures_util::Stream for LoadTrackedBody {
    type Item = Result<bytes::Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = self.inner.as_mut().poll_next(cx);
        if matches!(&item, Poll::Ready(Some(Ok(_)))) {
            let output_started = self
                .output_frame
                .as_mut()
                .is_none_or(OutputFrameConsumer::on_frame);
            if output_started {
                self.load.begin_decode();
            }
        }
        if matches!(item, Poll::Ready(None)) {
            self.load.release();
            self.producer_abort.0.take();
        }
        item
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
fn hold_load_until_body_done(
    response: Response,
    worker: Arc<dyn Worker>,
    kv_slot: Option<KvRequestSlot>,
) -> Response {
    hold_request_load_until_body_done(response, RequestLoadGuard::new(Some(worker), kv_slot))
}

/// Keeps `load` until the body ends or is dropped. A dropped body also aborts
/// the gRPC producer, which cancels the RPC instead of waiting for its next output.
pub(super) fn hold_request_load_until_body_done(
    mut response: Response,
    load: RequestLoadGuard,
) -> Response {
    let task = response
        .extensions_mut()
        .remove::<crate::backend::grpc::GrpcStreamTask>();
    let output_frame = task.as_ref().and_then(|task| task.output_frame());
    let producer = task.and_then(|task| task.take());
    hold_request_load_with_output_frame(response, load, producer, output_frame)
}

fn hold_request_load_with_output_frame(
    response: Response,
    load: RequestLoadGuard,
    producer: Option<tokio::task::JoinHandle<()>>,
    output_frame: Option<OutputFrameConsumer>,
) -> Response {
    let producer_abort = producer.as_ref().map(tokio::task::JoinHandle::abort_handle);
    if let Some(producer) = producer {
        let producer_load = load.clone();
        tokio::spawn(async move {
            let _ = producer.await;
            producer_load.release();
        });
    }
    let (parts, body) = response.into_parts();
    let stream = LoadTrackedBody {
        inner: Box::pin(body.into_data_stream()),
        load,
        output_frame,
        producer_abort: AbortProducerOnDrop(producer_abort),
    };
    Response::from_parts(parts, Body::from_stream(stream))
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

// Typed KV dispatch binds history to this attempt. Raw dispatch carries
// the ordinary receipt, prediction and trace.
struct SelectedWorker<Kv = (ObservedKvSelection, Option<HistoryAttempt>)> {
    worker: Arc<dyn Worker>,
    kv_receipt: Option<Kv>,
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
    kv_aware_completion_history: bool,
    prefix_preparation_timeout: Duration,
    health_config: HealthConfig,
    frontend: crate::backend::EngineFrontend,
    _worker_loads: Arc<tokio::sync::watch::Receiver<HashMap<String, isize>>>,
    _load_monitor_handle: Option<Arc<tokio::task::JoinHandle<()>>>,
    kv_index_supervisor: Option<Arc<KvIndexSupervisor>>,
    kv_reconcile_handle: Option<tokio::task::JoinHandle<()>>,
    // Serialize rank publication with last-sibling retirement, never network probes.
    kv_membership: Arc<Mutex<()>>,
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
    registry_model: Option<String>,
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
    }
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
        let kv_aware_completion_history = ctx.router_config.kv_aware_completion_history
            && ctx.router_config.regular_history_support().is_ok();
        if kv_aware_completion_history {
            match pool_kind {
                Some(_) => info!(
                    "Completion history enabled for eligible Regular requests; every feasible worker needs a registered KV event source"
                ),
                None => info!("Completion history pending until a worker pool is resolved"),
            }
        }
        let pending_kv_supervisor = if kv_aware_ops(default_policy.as_ref()).is_some() {
            let (mut supervisor, signals) =
                crate::kv_index::KvIndexSupervisor::new_http_full_attention(ctx.client.clone());
            supervisor.set_worker_auth(worker_auth.clone());
            supervisor.set_strict_recovery(ctx.router_config.kv_event_strict_recovery);
            let static_sources = match &ctx.router_config.policy {
                crate::config::PolicyConfig::KvAware {
                    static_kv_event_sources,
                    ..
                } => static_kv_event_sources.as_ref().clone(),
                _ => HashMap::new(),
            };
            let mut supervisor = supervisor.with_static_sources(static_sources);
            supervisor.set_mooncake_endpoint(ctx.router_config.mooncake_store_events.clone());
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
            Self::attach_kv_provider(
                &ctx.policy_registry,
                &worker_arc,
                registration.as_ref(),
                info,
                kv_aware_completion_history,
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

            Some(Arc::new(tokio::spawn(async move {
                Self::monitor_worker_loads(
                    monitor_urls,
                    tx,
                    monitor_interval,
                    policy_clone,
                    client_clone,
                    monitor_api_key,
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
                    let epoch = scheduler.begin_observation(&targets);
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

        let kv_membership = Arc::new(Mutex::new(()));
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
                    Self::publish_kv_changes(
                        &supervisor,
                        &workers,
                        &policies,
                        kv_aware_completion_history,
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
            kv_aware_completion_history,
            prefix_preparation_timeout: ctx.router_config.prefix_preparation_timeout(),
            health_config,
            frontend,
            _worker_loads: worker_loads,
            _load_monitor_handle: load_monitor_handle,
            kv_index_supervisor,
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

    fn discover_kv_worker<'a>(
        &'a self,
        worker_url: &'a str,
    ) -> impl Future<Output = Option<(WorkerKvInfo, Option<std::collections::HashSet<String>>)>> + 'a
    {
        let probe = self
            .kv_index_supervisor
            .as_ref()
            .map(|supervisor| supervisor.on_worker_added_with_models(worker_url));
        async move {
            match probe?.await {
                Ok(info) => Some(info),
                Err(error) => {
                    warn!(worker_url, %error, "kv_aware discovery failed; worker will use load-only scoring");
                    None
                }
            }
        }
    }

    pub(crate) async fn register_managed_worker(
        &self,
        worker: &Arc<dyn Worker>,
        policy_hint: Option<&str>,
    ) -> (crate::core::WorkerId, Arc<dyn LoadBalancingPolicy>) {
        let (id, policy, probe) = {
            let _membership = self.kv_membership.lock();
            // Retire the old publisher before the registry exposes its successor.
            self.retire_unshared_source(worker.base_url(), Some(worker.url()));
            let id = self.worker_registry.register(worker.clone());
            let policy = self
                .policy_registry
                .on_worker_added(worker.model_id(), policy_hint);
            (id, policy, self.discover_kv_worker(worker.base_url()))
        };
        let info = probe.await;
        let _membership = self.kv_membership.lock();
        if self
            .worker_registry
            .get_by_url(worker.url())
            .is_some_and(|current| Arc::ptr_eq(&current, worker))
        {
            self.register_kv_target(worker, info.as_ref().map(|(info, _)| info));
        }
        (id, policy)
    }

    // A completed probe only tells us which bases changed. Membership and the
    // provider may both have changed before we acquired the publication lock.
    fn publish_kv_changes(
        supervisor: &crate::kv_index::KvIndexSupervisor,
        workers: &WorkerRegistry,
        policies: &PolicyRegistry,
        history_enabled: bool,
        changed: impl Fn(&str) -> bool,
    ) {
        let current = supervisor.worker_registrations();
        for worker in workers.get_by_type(&WorkerType::Regular) {
            if !changed(worker.base_url()) {
                continue;
            }
            if let Some(registration) = current.get(worker.base_url()) {
                Self::attach_kv_provider(
                    policies,
                    &worker,
                    Some(registration),
                    None,
                    history_enabled,
                );
            }
        }
    }

    // Under kv_membership, after the last await. A retry may already have
    // recovered this admission, even if its first probe was load-only.
    fn register_kv_target(&self, worker: &Arc<dyn Worker>, info: Option<&WorkerKvInfo>) {
        let registration = self
            .kv_index_supervisor
            .as_ref()
            .and_then(|s| s.worker_registration_for_worker(worker.base_url()));
        Self::attach_kv_provider(
            &self.policy_registry,
            worker,
            registration.as_ref(),
            info,
            self.kv_aware_completion_history,
        );
    }

    // Register the model first so its policy, not just the default, receives the binding.
    fn attach_kv_provider(
        policies: &PolicyRegistry,
        worker: &Arc<dyn Worker>,
        registration: Option<&WorkerRegistration>,
        fallback_info: Option<&WorkerKvInfo>,
        history_enabled: bool,
    ) {
        let policy = policies.get_policy_or_default(worker.model_id());
        let default = policies.get_default_policy();
        register_kv_target_for_policy(
            policy.as_ref(),
            worker,
            registration,
            fallback_info,
            history_enabled,
        );
        if !Arc::ptr_eq(&policy, &default) {
            register_kv_target_for_policy(
                default.as_ref(),
                worker,
                registration,
                fallback_info,
                history_enabled,
            );
        }
    }

    // Under kv_membership. An empty slot can still have a retiring source or
    // an in-flight probe. Other ranks sharing the base retain their publisher.
    fn retire_unshared_source(&self, base: &str, outgoing: Option<&str>) {
        let Some(supervisor) = &self.kv_index_supervisor else {
            return;
        };
        // A fresh base has no publisher or in-flight probe to retire.
        if supervisor.worker_admission(base).is_none() {
            return;
        }
        if !self
            .worker_registry
            .get_by_type(&WorkerType::Regular)
            .iter()
            .any(|worker| worker.base_url() == base && Some(worker.url()) != outgoing)
        {
            supervisor.on_worker_removed(base);
        }
    }

    pub(crate) fn remove_kv_workers(&self, removed: &[Arc<dyn Worker>]) {
        let Some(first) = removed.first() else { return };
        let _membership = self.kv_membership.lock();
        self.retire_unshared_source(first.base_url(), None);
        for worker in removed {
            if self.worker_registry.get_by_url(worker.url()).is_none() {
                Self::unregister_kv_target(&self.policy_registry, worker.as_ref());
            }
        }
    }

    pub(crate) fn unregister_kv_target(policies: &PolicyRegistry, worker: &dyn Worker) {
        let policy = policies.get_policy_or_default(worker.model_id());
        let default = policies.get_default_policy();
        if let Some(kv_aware) = kv_aware_ops(policy.as_ref()) {
            kv_aware.unregister_worker(worker.url());
        }
        if !Arc::ptr_eq(&policy, &default) {
            if let Some(kv_aware) = kv_aware_ops(default.as_ref()) {
                kv_aware.unregister_worker(worker.url());
            }
        }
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
                    let workers = Self::workers_for_program_model_pool(worker_registry, model_pool);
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
        match model_id {
            Some(model) if self.worker_registry.has_model(model) => ResolvedProgramModelPool {
                scheduler_key: format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}{model}"),
                registry_model: Some(model.to_string()),
            },
            Some(_) => ResolvedProgramModelPool {
                scheduler_key: PROGRAM_MODEL_POOL_FALLBACK.to_string(),
                registry_model: Some(UNLABELED_WORKER_MODEL_ID.to_string()),
            },
            None => ResolvedProgramModelPool {
                scheduler_key: PROGRAM_MODEL_POOL_ALL.to_string(),
                registry_model: None,
            },
        }
    }

    fn workers_for_program_model_pool(
        worker_registry: &WorkerRegistry,
        model_pool: &str,
    ) -> Vec<Arc<dyn Worker>> {
        if model_pool == PROGRAM_MODEL_POOL_ALL {
            worker_registry.get_all()
        } else if model_pool == PROGRAM_MODEL_POOL_FALLBACK {
            worker_registry.get_by_model_fast(UNLABELED_WORKER_MODEL_ID)
        } else if let Some(model) = model_pool.strip_prefix(PROGRAM_MODEL_POOL_NAMED_PREFIX) {
            worker_registry.get_by_model_fast(model)
        } else {
            Vec::new()
        }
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
            let workers = match model_pool.registry_model.as_deref() {
                Some(model) => self.worker_registry.get_by_model_fast(model),
                None => self.worker_registry.get_all(),
            };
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

    fn should_buffer_transparent_response(is_stream: bool, tracked: bool) -> bool {
        !is_stream && tracked
    }

    fn should_proxy_transparent_directly(tracked: bool) -> bool {
        !tracked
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

    async fn acquire_program_completion<T: GenerationRequest>(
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
        let model_pool = self.resolved_program_model_pool(model_id);
        let identity = match arrival.identity {
            ProgramIdentityLookup::ResolveOnAdmission => {
                self.resolved_program_identity(headers, typed_req, &model_pool)?
            }
            ProgramIdentityLookup::Resolved(identity) => identity.cloned(),
        };
        let Some(identity) = identity else {
            return Ok(None);
        };
        let input_text = typed_req.extract_text_for_program_scheduling();
        self.acquire_program_completion_for_identity(
            scheduler,
            identity,
            &model_pool,
            endpoint,
            &input_text,
            arrival.tokens,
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

    async fn acquire_program_completion_for_identity(
        &self,
        scheduler: &Arc<ProgramScheduler>,
        identity: ProgramIdentity,
        model_pool: &ResolvedProgramModelPool,
        endpoint: &str,
        input_text: &str,
        tokens: ProgramTokenEvidence,
    ) -> Result<Option<ProgramCompletion>, ScheduleError> {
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
        let dispatch = scheduler
            .acquire_from_snapshot(identity, context, targets, routing_text)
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

    /// Convert axum HeaderMap to policy RequestHeaders (HashMap<String, String>)
    fn headers_to_request_headers(
        headers: Option<&HeaderMap>,
    ) -> Option<crate::policies::RequestHeaders> {
        headers.map(|h| {
            h.iter()
                .filter_map(|(name, value)| {
                    value
                        .to_str()
                        .ok()
                        .map(|v| (name.as_str().to_lowercase(), v.to_string()))
                })
                .collect()
        })
    }

    fn policy_for_model(&self, model_id: Option<&str>) -> Arc<dyn LoadBalancingPolicy> {
        match model_id {
            Some(model) => self.policy_registry.get_policy_or_default(model),
            None => self.policy_registry.get_default_policy(),
        }
    }

    /// Add a body level session key (for example Anthropic
    /// `metadata.user_id`) to the policy view of the headers, only when no
    /// session header is present. Headers always win, and nothing is added
    /// to the headers forwarded to the worker.
    fn apply_session_key(
        request_headers: Option<crate::policies::RequestHeaders>,
        session_key: Option<&str>,
    ) -> Option<crate::policies::RequestHeaders> {
        let Some(key) = session_key else {
            return request_headers;
        };
        let mut map = request_headers.unwrap_or_default();
        if crate::routing_key::extract_hash_key_from_headers(&map).is_none() {
            map.insert("x-user-id".to_string(), key.to_string());
        }
        Some(map)
    }

    fn available_workers(&self, model_id: Option<&str>) -> Vec<Arc<dyn Worker>> {
        let workers = match model_id {
            Some(model) => self.worker_registry.get_by_model_fast(model),
            None => self.worker_registry.get_all(),
        };
        workers
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect()
    }

    fn kv_placement_eligibility(
        &self,
        workers: &[Arc<dyn Worker>],
        model: Option<&str>,
        lora_name: Option<&str>,
        skip_read: bool,
    ) -> Option<Vec<bool>> {
        if skip_read {
            return Some(vec![false; workers.len()]);
        }
        let supervisor = self.kv_index_supervisor.as_ref()?;
        let model = model?;
        if lora_name.is_some()
            || workers
                .first()
                .is_none_or(|worker| crate::backend::is_grpc_url(worker.base_url()))
        {
            return None;
        }
        supervisor.cache_eligible_workers(workers, model)
    }

    /// First pick for the session module. An excluded URL is a failed retry
    /// target: skip it here, and leave the stored pin where it is.
    #[allow(clippy::too_many_arguments)]
    fn affinity_first_pick(
        policy: &dyn LoadBalancingPolicy,
        available: &[Arc<dyn Worker>],
        excluded: &[String],
        counts: Option<&crate::session_affinity::SessionCounts>,
        text: Option<&str>,
        headers: Option<&crate::policies::RequestHeaders>,
        token_ids: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Option<usize> {
        // Same rule as kv_aware: once every healthy worker has failed this
        // request, retry them all instead of returning no worker.
        let every_healthy_failed = crate::policies::get_healthy_worker_indices(available)
            .iter()
            .all(|&idx| excluded.iter().any(|item| item == available[idx].url()));
        let excluded = if every_healthy_failed { &[] } else { excluded };
        let allowed = |url: &str| !excluded.iter().any(|item| item == url);
        if let Some(counts) = counts.filter(|_| policy.ranks_by_load()) {
            let loads: Vec<(usize, usize)> = crate::policies::get_healthy_worker_indices(available)
                .into_iter()
                .filter(|&idx| allowed(available[idx].url()))
                .map(|idx| (idx, counts.get(available[idx].as_ref())))
                .collect();
            return policy.select_by_loads(available, &loads);
        }
        if excluded.is_empty() {
            if let Some(cache) = policy
                .as_any()
                .downcast_ref::<crate::policies::CacheAwarePolicy>()
            {
                return cache.select_worker_with_inputs(
                    available, token_ids, model_id, lora_name, cache_salt, "regular",
                );
            }
            return policy.select_worker_with_headers(available, text, headers);
        }
        let candidates: Vec<usize> = available
            .iter()
            .enumerate()
            .filter(|(_, worker)| allowed(worker.url()))
            .map(|(idx, _)| idx)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let subset: Vec<Arc<dyn Worker>> = candidates
            .iter()
            .map(|&idx| Arc::clone(&available[idx]))
            .collect();
        let chosen = if let Some(cache) = policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
        {
            cache.select_worker_with_inputs(
                &subset, token_ids, model_id, lora_name, cache_salt, "regular",
            )?
        } else {
            policy.select_worker_with_headers(&subset, text, headers)?
        };
        candidates.get(chosen).copied()
    }

    /// Hard session pin in front of `policy`, shared by the typed and
    /// transparent paths. A sticky hit skips the policy, so `cache_aware`
    /// still records the prompt on the pinned worker.
    #[allow(clippy::too_many_arguments)]
    fn select_with_session_affinity(
        affinity: &crate::session_affinity::SessionAffinity,
        policy: &dyn LoadBalancingPolicy,
        session_key: Option<&str>,
        available: &[Arc<dyn Worker>],
        excluded: &[String],
        text: Option<&str>,
        headers: Option<&crate::policies::RequestHeaders>,
        token_ids: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Option<Arc<dyn Worker>> {
        let (idx, outcome) = affinity.route(
            session_key,
            available,
            excluded,
            policy.ranks_by_load(),
            |counts| {
                Self::affinity_first_pick(
                    policy, available, excluded, counts, text, headers, token_ids, model_id,
                    lora_name, cache_salt,
                )
            },
        )?;
        let worker = available.get(idx)?.clone();
        if outcome == crate::session_affinity::AffinityOutcome::StickyHit {
            if let Some(cache) = policy
                .as_any()
                .downcast_ref::<crate::policies::CacheAwarePolicy>()
            {
                cache.record_prompt(&worker, token_ids, model_id, lora_name, cache_salt);
            }
            worker.record_processed_policy_decision(policy.name());
        }
        Some(worker)
    }

    /// Select worker for a specific model considering circuit breaker state.
    /// `body_session_key` is a body level key for header keyed policies (for
    /// example Anthropic `metadata.user_id`); `affinity_key` is KV-aware
    /// session affinity; `session_key` is the session module's pin key.
    #[allow(clippy::too_many_arguments)]
    fn select_worker_for_model(
        &self,
        model_id: Option<&str>,
        available: &[Arc<dyn Worker>],
        text: Option<&str>,
        headers: Option<&HeaderMap>,
        input: QualifiedKvInput<'_>,
        history: Option<&HistoryCapture>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        body_session_key: Option<&str>,
        excluded_workers: &[String],
        session_key: Option<&str>,
    ) -> Option<SelectedWorker> {
        if available.is_empty() {
            return None;
        }

        let policy = self.policy_for_model(model_id);
        if kv_aware_ops(policy.as_ref()).is_some() {
            // The policy sees the full list: a retry exclusion must not
            // rewrite a still-valid binding.
            let (receipt, prediction, observation, trace) = select_with_kv_observation_and_history(
                policy.as_ref(),
                available,
                input,
                SelectionIdentity {
                    lora_name,
                    cache_salt,
                    affinity_key,
                },
                excluded_workers,
                history.map(|capture| &capture.request),
            )?;
            let worker = available.get(receipt.worker_index)?.clone();
            let attempt = history.zip(observation).map(|(capture, observation)| {
                capture.bind(
                    observation,
                    policy,
                    self.worker_registry.clone(),
                    worker.url(),
                )
            });
            return Some(SelectedWorker {
                worker,
                kv_receipt: Some(((receipt, prediction, trace), attempt)),
            });
        }

        // Convert headers for policies that need them (e.g., consistent_hash)
        let request_headers =
            Self::apply_session_key(Self::headers_to_request_headers(headers), body_session_key);

        let affinity = self.policy_registry.session_affinity();
        if affinity.is_enabled() && crate::session_affinity::SessionAffinity::applies(policy.name())
        {
            let worker = Self::select_with_session_affinity(
                &affinity,
                policy.as_ref(),
                session_key,
                available,
                excluded_workers,
                text,
                request_headers.as_ref(),
                input.tokens,
                model_id,
                lora_name,
                cache_salt,
            )?;
            return Some(SelectedWorker {
                worker,
                kv_receipt: None,
            });
        }

        let idx = if let Some(cache) = policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
        {
            cache.select_worker_with_inputs(
                available,
                input.tokens,
                model_id,
                lora_name,
                cache_salt,
                "regular",
            )?
        } else {
            policy.select_worker_with_headers(available, text, request_headers.as_ref())?
        };
        Some(SelectedWorker {
            worker: available.get(idx)?.clone(),
            kv_receipt: None,
        })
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

    #[allow(clippy::too_many_arguments)]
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
        let model_id = model_id
            .or_else(|| typed_req.get_model())
            .filter(|model| self.worker_registry.has_model(model));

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

        let history = HistoryCapture::capture(
            self.kv_aware_completion_history,
            pool,
            typed_req,
            model_id,
            || self.policy_for_model(model_id),
            || self.available_workers(model_id),
        );

        // Prepare gRPC once before retries. HTTP text preparation is optional:
        // resolve identity once and gate the extra tokenization by mode, pool
        // and endpoint. Inject upstream usage only for eligible Program streams;
        // the response adapter hides it again if the client did not request it.
        let model_pool = self.resolved_program_model_pool(model_id);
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
            model_id,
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
        // Built on first use: only the policies that route on text read it, and for
        // /v1/messages it is the whole conversation.
        let text = std::sync::OnceLock::new();
        let text = &text;
        let prepared = &prepared;
        let injected_body = &injected_body;
        let completion = completion.as_ref();
        let cache_key = std::sync::OnceLock::new();
        let cache_key = &cache_key;

        let http_inputs = tokio::sync::OnceCell::new();

        // KV-aware retries may bypass a target without rewriting its binding.
        let failed_workers = Mutex::new(Vec::new());
        let (declared_lora, cache_salt) = typed_req.cache_identity();
        let cache_read_fallback =
            kv_aware_ops(self.policy_for_model(model_id).as_ref()).and_then(|_| match completion {
                Some(completion) => completion.cache_read_fallback,
                None => serde_json::to_value(typed_req)
                    .map(|body| http_cache_read_fallback(&body))
                    .unwrap_or(Some("unsupported_cache_read")),
            });
        if let Some(reason) = cache_read_fallback {
            RouterMetrics::record_kv_placement_lookup(reason);
        }
        let history = history.filter(|_| cache_read_fallback.is_none());
        let history = history.as_ref();

        // One parse per request serves whichever key the policy uses: the
        // kv_aware binding or the session pin.
        let request_policy = self.policy_for_model(model_id);
        let wants_kv_key = self.kv_aware_session_affinity_ttl_secs.is_some()
            && kv_aware_ops(request_policy.as_ref()).is_some();
        let wants_session_key = self.policy_registry.session_affinity().is_enabled()
            && crate::session_affinity::SessionAffinity::applies(request_policy.name());
        let affinity_identity = (wants_kv_key || wants_session_key)
            .then(|| {
                resolve_affinity_identity(headers, typed_req.affinity_identity())
                    .ok()
                    .flatten()
            })
            .flatten();
        let session_key = affinity_identity
            .as_ref()
            .filter(|_| wants_session_key)
            .map(|identity| {
                crate::session_affinity::pin_key(
                    identity.source.as_str(),
                    &identity.program_id,
                    model_id.unwrap_or(""),
                )
            });
        let affinity_key = affinity_identity.filter(|_| wants_kv_key).map(|identity| {
            AffinityKey::from_identity(
                identity,
                model_id
                    .or_else(|| typed_req.get_model())
                    .unwrap_or("default"),
            )
        });
        let session_key = &session_key;

        let http_inputs = &http_inputs;

        let failed_workers = &failed_workers;
        let affinity_key = &affinity_key;
        let arrival = &arrival;
        let response = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            // operation per attempt
            |attempt: u32| async move {
                // Each backend attempt is a fresh scheduling arrival. The
                // previous ProgramCompletion finishes exactly once before a
                // retry invokes this closure again.
                let program_completion = match self
                    .acquire_program_completion(
                        headers,
                        typed_req,
                        model_id,
                        route,
                        arrival,
                    )
                    .await
                {
                    Ok(completion) => completion,
                    Err(error) => return Self::schedule_error_response(error),
                };
                let forced_worker_url = program_completion
                    .as_ref()
                    .map(|completion| completion.dispatch().target_id.as_str());
                let policy = self.policy_for_model(model_id);
                let kv_ops = kv_aware_ops(policy.as_ref());
                let workers = self.available_workers(model_id);
                let lora_name = declared_lora.or_else(|| {
                    if kv_ops.is_none() || pool == Some(crate::backend::WorkerPoolKind::Grpc) {
                        return None;
                    }
                    inferred_lora_name(&workers, typed_req.get_model()?)
                });
                let excluded_workers = failed_workers.lock().clone();
                // Router-rendered token IDs are an exact-token fact, not a
                // replacement for the Engine's own KV-aware input. On an HTTP
                // pool the policy keeps using the Engine `/tokenize` path even
                // when exact-text preparation produced IDs; only gRPC dispatch
                // already owns the token IDs it sends.
                let prepared_for_kv = prepared.is_some()
                    && matches!(pool, Some(crate::backend::WorkerPoolKind::Grpc));
                let needs_http_input = !prepared_for_kv
                    && (kv_ops.is_some() || policy.needs_cache_routing_key());
                let binding_skips_rpc = needs_http_input && excluded_workers.is_empty()
                    && affinity_key.as_ref().is_some_and(|key| {
                        kv_ops.is_some_and(|ops| {
                            ops.has_affinity(&workers, lora_name, cache_salt, key)
                        })
                    });
                if needs_http_input && binding_skips_rpc && http_inputs.get().is_none()
                    && route == "/v1/completions"
                {
                    if let Some(GrpcRequestRef::Completion(request)) = typed_req.grpc_request() {
                        if request.prompt.is_token_based() {
                            if let Some(direct) = prepare_completion_direct_inputs(request, &workers) {
                                http_inputs.get_or_init(|| async { Some(direct) }).await;
                            }
                        }
                    }
                }
                let inputs = if !needs_http_input {
                    None
                } else if binding_skips_rpc {
                    http_inputs.get().and_then(Option::as_ref)
                } else {
                    http_inputs
                        .get_or_init(|| async {
                            match serde_json::to_value(typed_req) {
                                Ok(body) => Some(
                                    prepare_http_kv_inputs(
                                        &self.client,
                                        &workers,
                                        headers,
                                        &body,
                                        route,
                                        self.api_key.as_deref(),
                                        self.prefix_preparation_timeout,
                                        kv_ops.is_some(),
                                    )
                                    .await,
                                ),
                                Err(_) => None,
                            }
                        })
                        .await
                        .as_ref()
                };
                let request_tokens = if prepared_for_kv {
                    let Some(prepared) = prepared.as_ref() else {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "prepared gRPC input missing before dispatch",
                        )
                            .into_response();
                    };
                    if kv_ops.is_some() {
                        RouterMetrics::record_kv_routing_input("grpc", "prepared");
                    }
                    KvRequestTokens::Shared(Some(prepared.tokenized.token_ids.as_ref()))
                } else {
                    inputs
                        .map(KvRequestTokens::PerWorker)
                        .unwrap_or(KvRequestTokens::Shared(None))
                };
                let selected_worker = if let Some(target) = forced_worker_url {
                    let worker = self
                        .worker_registry
                        .get_by_url(target)
                        .filter(|worker| worker.is_available());
                    let Some(worker) = worker else {
                        return Self::program_target_unavailable_response(route);
                    };
                    if model_id.is_some_and(|model| {
                        worker.model_id() != model && worker.model_id() != UNLABELED_WORKER_MODEL_ID
                    }) {
                        return Self::program_target_unavailable_response(route);
                    }
                    let kv_receipt = kv_ops.and_then(|_| {
                        let eligibility = self.kv_placement_eligibility(
                            std::slice::from_ref(&worker),
                            typed_req.get_model(),
                            lora_name,
                            cache_read_fallback.is_some(),
                        );
                        select_with_kv_observation(
                            policy.as_ref(),
                            std::slice::from_ref(&worker),
                            QualifiedKvInput {
                                tokens: request_tokens,
                                eligibility: eligibility.as_deref(),
                                cache_read_fallback,
                            },
                            lora_name,
                            cache_salt,
                            affinity_key.as_ref(),
                            &[],
                        )
                    });
                    Some(SelectedWorker {
                        worker,
                        kv_receipt: kv_receipt.map(|selection| (selection, None)),
                    })
                } else {
                    let eligibility = kv_ops.and_then(|_| self.kv_placement_eligibility(
                        &workers,
                        typed_req.get_model(),
                        lora_name,
                        cache_read_fallback.is_some(),
                    ));
                    self.select_worker_for_model(
                        model_id,
                        &workers,
                        // Only policies that read the text pay for building it.
                        if policy.needs_cache_routing_key() {
                            Some(cache_key.get_or_init(|| typed_req.extract_cache_routing_key()))
                        } else if policy.needs_request_text() {
                            Some(text.get_or_init(|| match (pool, typed_req.grpc_request()) {
                                (
                                    Some(crate::backend::WorkerPoolKind::Grpc),
                                    Some(GrpcRequestRef::Completion(completion)),
                                ) if route == "/v1/completions" => {
                                    completion.extract_text_for_grpc_routing()
                                }
                                _ => typed_req.extract_text_for_routing(),
                            }))
                        } else {
                            None
                        },
                        headers,
                        QualifiedKvInput {
                            tokens: request_tokens,
                            eligibility: eligibility.as_deref(),
                            cache_read_fallback,
                        },
                        history,
                        lora_name,
                        cache_salt,
                        affinity_key.as_ref(),
                        typed_req.session_affinity_key(),
                        &excluded_workers,
                        session_key.as_deref(),
                    )
                };
                let SelectedWorker { worker, kv_receipt } = match selected_worker {
                    Some(selection) => selection,
                    None => {
                        RouterMetrics::record_request_error(route, "no_available_workers");
                        return (
                            StatusCode::SERVICE_UNAVAILABLE,
                            "No available workers (all circuits open or unhealthy)",
                        )
                            .into_response();
                    }
                };

                let (kv_receipt, history) = kv_receipt
                    .map_or((None, None), |(receipt, history)| (Some(receipt), history));
                if let Some((receipt, _, _)) = &kv_receipt {
                    let input_tokens = match request_tokens {
                        KvRequestTokens::Shared(ids) => ids.map(<[u32]>::len),
                        KvRequestTokens::PerWorker(_) => None,
                    };
                    debug!(attempt, worker_url = worker.url(), target = %receipt.decision.target.instance_id, rank = receipt.decision.target.dp_rank, new_prefill_tokens = receipt.new_prefill_tokens, input_known = input_tokens.is_some(), input_tokens, "KV request selected");
                }
                let decision_trace = kv_receipt.as_ref().map(|(_, _, trace)| trace.clone());
                let kv_receipt = kv_receipt.map(|(receipt, prediction, _)| (receipt, prediction));
                let dispatch_span = decision_trace.as_ref().map_or_else(Span::none, |trace| {
                    trace.dispatch_span(KvDecisionStage::Regular)
                });
                let load = RequestLoadGuard::from_selection(
                    worker.clone(),
                    kv_receipt,
                    policy.tracks_request_load() || program_completion.is_some(),
                );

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
                        program_completion.clone(),
                    )
                    .instrument(dispatch_span)
                    .await;

                // Client errors (4xx) are not worker failures - only server errors (5xx)
                // should count against the circuit breaker.
                let status = response.status();
                let was_available = worker.is_available();
                worker.record_outcome(status.is_success() || status.is_client_error());
                if was_available != worker.is_available() {
                    self.worker_registry.notify_worker_state_change();
                }
                if is_retryable_status(status)
                    && (kv_ops.is_some()
                        || (self.policy_registry.session_affinity().is_enabled()
                            && crate::session_affinity::SessionAffinity::applies(policy.name())))
                {
                    failed_workers.lock().push(worker.url().to_string());
                }

                response
            },
            // should_retry predicate
            |res, _attempt| is_retryable_status(res.status()),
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

    // Send typed request directly without conversion
    #[allow(clippy::too_many_arguments)]
    async fn send_typed_request<T: serde::Serialize>(
        &self,
        typed_req: &T,
        dispatch: TypedDispatch<'_>,
        program_completion: Option<ProgramCompletion>,
    ) -> Response {
        let TypedDispatch {
            headers,
            route,
            worker_url,
            is_stream,
            worker_key_overrides_auth,
            completion,
            load,
            prepared,
            history,
            request_body,
            traffic,
        } = dispatch;
        let completion_echo = completion.map(|input| input.echo);
        let load_incremented = load.tracks_worker();
        if crate::backend::is_grpc_url(worker_url) {
            // gRPC workers currently support only the chat and completions
            // endpoints. Treat all other routes as client errors so they do not
            // count against healthy workers in circuit-breaker accounting.
            if !matches!(route, "/v1/chat/completions" | "/v1/completions") {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("gRPC backend currently supports /v1/chat/completions and /v1/completions, not {route}"),
                )
                    .into_response();
            }
            let Some(prepared) = prepared else {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "gRPC chat requires Frontend.prepare before dispatch",
                )
                    .into_response();
            };
            // Streams change phase at the output frame. Dropping either
            // callback must not release the outer request load guard.
            let slot = load.state.kv_slot.as_ref();
            let decode_slot = slot.filter(|_| !is_stream).cloned();
            let on_first_output = (decode_slot.is_some() || history.is_some()).then(|| {
                Box::new(move || {
                    if let Some(slot) = decode_slot {
                        slot.begin_decode();
                    }
                    if let Some(attempt) = history {
                        attempt.commit();
                    }
                }) as crate::backend::grpc::FirstOutputCallback
            });
            let on_progress = slot.cloned().map(|slot| {
                Box::new(move |remaining| slot.apply_prefill_progress(remaining))
                    as crate::backend::grpc::PrefillProgressCallback
            });
            let engine_observer = program_completion
                .as_ref()
                .map(|completion| completion.engine_observer());
            let mut response = self
                .frontend
                .dispatch_with_callbacks(
                    worker_url,
                    prepared,
                    on_first_output,
                    on_progress,
                    engine_observer,
                )
                .await;
            if let Some(completion) = program_completion {
                // Settlement follows the true terminal state, including usage
                // and cancellation, instead of the response header.
                response = settle_grpc_response(response, is_stream, completion);
            }
            if is_stream && response.status().is_success() {
                response = hold_request_load_until_body_done(response, load);
            }
            return response;
        }

        let kv_attempt = load.kv_attempt();
        let strip_usage = request_body.is_some();
        if history.is_some() {
            debug_assert!(
                !strip_usage,
                "Program usage stripping cannot accompany a KV-aware history attempt"
            );
        }
        let stream_end = StreamEnd::for_http_route(route);
        let (mut request_builder, extracted_dp_rank, request_url) =
            if self.intra_node_data_parallel_size > 1 {
                let (worker_url_prefix, dp_rank) = match dp_utils::extract_dp_rank(worker_url) {
                    Ok(tup) => tup,
                    Err(e) => {
                        error!("Failed to extract dp_rank: {}", e);
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to extract dp_rank: {}", e),
                        )
                            .into_response();
                    }
                };

                // Parse the request body (or reuse the usage-injected body).
                let json_val = match request_body
                    .clone()
                    .map(Ok)
                    .unwrap_or_else(|| serde_json::to_value(typed_req))
                {
                    Ok(j) => j,
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            format!("Convert into serde_json::Value failed: {}", e),
                        )
                            .into_response();
                    }
                };

                // Use the original json_val without modification

                let request_url = format!("{}{}", worker_url_prefix, route);
                (
                    self.client.post(&request_url).json(&json_val),
                    Some(dp_rank),
                    request_url,
                )
            } else {
                let request_url = format!("{}{}", worker_url, route);
                (
                    if let Some(body) = request_body.as_ref() {
                        self.client.post(&request_url).json(body)
                    } else if let Some(completion) = completion {
                        completion.forward_request(&self.client, &request_url, headers, typed_req)
                    } else {
                        self.client.post(&request_url).json(typed_req)
                    },
                    None,
                    request_url,
                )
            };

        // Copy all headers from original request if provided, skipping
        // Content-Type/Content-Length (.json() sets them) and trace headers
        // (propagate_trace_headers below injects fresh context).
        // sanitize_request_headers drops host and hop-by-hop headers. With
        // worker_key_overrides_auth a configured worker api_key also wins
        // over the client's Authorization, matching route_transparent.
        let worker_key = if worker_key_overrides_auth {
            self.api_key.as_deref()
        } else {
            None
        };
        if let Some(headers) = headers {
            let forwarded = header_utils::sanitize_request_headers(headers);
            for (name, value) in &forwarded {
                if *name != CONTENT_TYPE
                    && *name != CONTENT_LENGTH
                    && !(strip_usage && *name == http::header::ACCEPT_ENCODING)
                    && !header_utils::TRACE_HEADER_NAMES
                        .iter()
                        .any(|&th| name.as_str().eq_ignore_ascii_case(th))
                    && !(worker_key.is_some() && *name == http::header::AUTHORIZATION)
                    // The router owns X-data-parallel-rank when it picked a
                    // rank: reqwest appends and vLLM reads the first value,
                    // so a client copy would override our choice.
                    && !(extracted_dp_rank.is_some() && name.as_str() == DP_RANK_HEADER)
                {
                    request_builder = request_builder.header(name, value);
                }
            }
        }
        if let Some(key) = worker_key {
            request_builder = request_builder.header("Authorization", format!("Bearer {}", key));
        }

        // Add X-data-parallel-rank header for DP-aware routing
        if let Some(dp_rank) = extracted_dp_rank {
            request_builder = request_builder.header("X-data-parallel-rank", dp_rank.to_string());
        }

        if strip_usage {
            // The usage filter consumes SSE text. Negotiate an identity body
            // even when the original client accepts compressed responses.
            request_builder = request_builder.header(http::header::ACCEPT_ENCODING, "identity");
        }

        // Opt-in: VLLM_ROUTER_STAGES=1. HTTP remains a transparent proxy; the
        // stage split reports worker header wait and first SSE byte only.
        let stages_on = crate::backend::stages_enabled();

        let t_send = Instant::now();
        let res = match otel_http::send_client_request(
            request_builder,
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &request_url,
                route: Some(route),
                request_phase: Some("inference"),
            },
        )
        .await
        {
            Ok(res) => res,
            Err(e) => {
                if let Some(attempt) = &kv_attempt {
                    observe_unavailable(
                        attempt,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        UnavailableReason::RequestError,
                    );
                }
                error!(
                    "Failed to send typed request worker_url={} route={} error={}",
                    worker_url, route, e
                );

                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Request failed: {}", e),
                )
                    .into_response();
            }
        };

        let status = StatusCode::from_u16(res.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let history = history.and_then(|attempt| {
            attempt.for_http_response(
                route,
                is_stream,
                status,
                res.headers(),
                completion_echo == Some(false),
            )
        });
        let kv_attempt = load.response_observation(
            status,
            worker_url,
            program_completion
                .as_ref()
                .map(|c| c.dispatch().target_id.as_str()),
        );
        let http_ttfb_ms = t_send.elapsed().as_secs_f64() * 1000.0;

        if strip_usage
            && res
                .headers()
                .get_all(http::header::CONTENT_ENCODING)
                .iter()
                .any(|value| !value.as_bytes().eq_ignore_ascii_case(b"identity"))
        {
            RouterMetrics::record_agent_aware_usage_filter_error();
            if let Some(attempt) = &kv_attempt {
                observe_unavailable(attempt, status, UnavailableReason::ResponseError);
            }
            if let Some(completion) = &program_completion {
                completion.finish(false);
            }
            return (
                StatusCode::BAD_GATEWAY,
                "upstream ignored Accept-Encoding: identity for an observed SSE stream",
            )
                .into_response();
        }

        // A worker can reject a streaming `/v1/messages` request with a plain
        // json error before any sse is sent; pass that through with its own
        // status, body and content type instead of proxying it as an event
        // stream. Other routes keep streaming errors so completion load
        // accounting holds until the body is done.
        if !is_stream || (route == "/v1/messages" && !status.is_success()) {
            // For non-streaming requests, preserve headers
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            let first_ms = t_send.elapsed().as_secs_f64() * 1000.0;
            if stages_on {
                let http_stages = http_stages_json(http_ttfb_ms, first_ms);
                insert_router_stages(&mut response_headers, &http_stages);
                info!(stages = %http_stages, "http proxy stages");
            }

            let response = match res.bytes().await {
                Ok(body) => {
                    if let Some(attempt) = &kv_attempt {
                        observe_json_response(attempt, status, &body);
                    }
                    if let Some(completion) = &program_completion {
                        completion.observe_json(&body);
                    }
                    if let Some(mut attempt) = history.filter(|attempt| attempt.observe_body(&body))
                    {
                        attempt.commit();
                    }
                    let mut response = Response::new(axum::body::Body::from(body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                        .extensions_mut()
                        .insert(crate::routers::WorkerResponse);
                    response
                }
                Err(e) => {
                    if let Some(attempt) = &kv_attempt {
                        observe_unavailable(attempt, status, UnavailableReason::ResponseError);
                    }
                    let error_msg = format!("Failed to get response body: {}", e);
                    (StatusCode::INTERNAL_SERVER_ERROR, error_msg).into_response()
                }
            };

            if let Some(completion) = &program_completion {
                completion.finish(response.status().is_success());
            }

            response
        } else if load_incremented {
            let mut completion_output = completion
                .filter(|_| history.is_none())
                .map(|input| input.output_observer(status));
            let mut history = history;
            // The forwarding task and response body share one cleanup receipt.
            let completion = if status.is_success() {
                program_completion
            } else {
                None
            };

            // Preserve headers for streaming response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            if strip_usage {
                // Filtering the injected usage changes the body length. Let
                // the HTTP server frame the stream instead of forwarding the
                // upstream length for a body we no longer send verbatim.
                response_headers.remove(CONTENT_LENGTH);
            }
            // Ensure we set the correct content-type for SSE
            response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            if stages_on {
                let header_stages = http_stages_json(http_ttfb_ms, http_ttfb_ms);
                insert_router_stages(&mut response_headers, &header_stages);
            }

            let stream =
                super::usage_stream::observe_sse_stream(res.bytes_stream(), kv_attempt, status);
            let (forward, body_stream) =
                sse_forward_channel(self.sse_forward_stall_timeout, worker_url, route);
            let (mut producer_output_frame, output_frame) = if completion_echo.is_some() {
                let (producer, consumer) = output_frame_tracking();
                (Some(producer), Some(consumer))
            } else {
                (None, None)
            };

            // Spawn task to forward stream and detect completion
            let producer_load = load.clone();
            let producer = tokio::spawn(async move {
                let mut stream = stream;
                let mut usage_stripper = strip_usage.then(SseUsageStripper::default);
                let mut first_sse = true;
                let mut stream_succeeded = true;
                while let Some(chunk) = forward
                    .next_chunk(&mut stream, traffic.as_ref(), &mut stream_succeeded)
                    .await
                {
                    match chunk {
                        Ok(bytes) => {
                            if completion_echo.is_none() {
                                producer_load.begin_decode();
                            }
                            if first_sse {
                                first_sse = false;
                                let first_ms = t_send.elapsed().as_secs_f64() * 1000.0;
                                if stages_on {
                                    let stages = http_stages_json(http_ttfb_ms, first_ms);
                                    if emit_http_first_sse(
                                        &forward,
                                        &stages,
                                        producer_output_frame.as_mut(),
                                    )
                                    .await
                                        != HandOff::Sent
                                    {
                                        stream_succeeded = false;
                                        break;
                                    }
                                }
                            }
                            if let Some(completion) = &completion {
                                completion.observe_sse_chunk(&bytes);
                            }
                            // Check for stream end marker
                            if completion_echo.is_none()
                                && bytes
                                    .as_ref()
                                    .windows(12)
                                    .any(|window| window == b"data: [DONE]")
                            {
                                producer_load.release();
                            }
                            // History and Program stripping are mutually exclusive,
                            // so history sees exactly the bytes we send.
                            let (has_output, history_ready) = match history.as_mut() {
                                Some(attempt) => attempt.observe(Some(&bytes)),
                                None => (
                                    completion_output
                                        .as_mut()
                                        .is_some_and(|observer| observer.observe(Some(&bytes))),
                                    false,
                                ),
                            };
                            let outgoing = match usage_stripper.as_mut() {
                                Some(stripper) => match stripper.push(&bytes) {
                                    Ok(Some(bytes)) => bytes,
                                    Ok(None) => {
                                        if has_output {
                                            producer_load.begin_decode();
                                        }
                                        continue;
                                    }
                                    Err(error) => {
                                        RouterMetrics::record_agent_aware_usage_filter_error();
                                        warn!(event = "token_fact_usage_filter_failed", error);
                                        stream_succeeded = false;
                                        forward.fail(error.to_string());
                                        break;
                                    }
                                },
                                None => bytes,
                            };
                            let sent = forward
                                .send_with_output(
                                    outgoing,
                                    producer_output_frame.as_mut(),
                                    has_output,
                                )
                                .await;
                            if sent != HandOff::Sent {
                                stream_succeeded = false;
                                break;
                            }
                            if let Some(attempt) = history.as_mut().filter(|_| history_ready) {
                                attempt.commit();
                            }
                            if has_output {
                                producer_load.begin_decode();
                            }
                        }
                        Err(e) => {
                            stream_succeeded = false;
                            forward.fail(format!("Stream error: {}", e));
                            break;
                        }
                    }
                }
                if let Some(tail) = usage_stripper
                    .as_mut()
                    .filter(|_| stream_succeeded)
                    .and_then(SseUsageStripper::finish)
                {
                    stream_succeeded = forward.send(tail).await == HandOff::Sent;
                }
                // No extra frame: the pending delimiter was already forwarded.
                if stream_succeeded && !forward.tx.is_closed() {
                    let output = if let Some(attempt) = &mut history {
                        let (output, ready) = attempt.observe(None);
                        if ready {
                            attempt.commit();
                        }
                        output
                    } else {
                        completion_output
                            .as_mut()
                            .is_some_and(|observer| observer.observe(None))
                    };
                    if output {
                        producer_load.begin_decode();
                    }
                }
                if let Some(completion) = &completion {
                    completion.finish_http_stream(stream_succeeded, stream_end);
                }
            });

            let body = Body::from_stream(body_stream);

            let mut response = Response::new(body);
            *response.status_mut() = status;
            *response.headers_mut() = response_headers;
            hold_request_load_with_output_frame(response, load, Some(producer), output_frame)
        } else {
            // For requests without load tracking, just stream
            // Preserve headers for streaming response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            // Ensure we set the correct content-type for SSE
            response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            if stages_on {
                let header_stages = http_stages_json(http_ttfb_ms, http_ttfb_ms);
                insert_router_stages(&mut response_headers, &header_stages);
            }

            let stream = res.bytes_stream();
            let (forward, body_stream) =
                sse_forward_channel(self.sse_forward_stall_timeout, worker_url, route);
            let completion = if status.is_success() {
                program_completion
            } else {
                None
            };

            // Spawn task to forward stream
            tokio::spawn(async move {
                let mut stream = stream;
                let mut first_sse = true;
                let mut stream_succeeded = true;
                while let Some(chunk) = forward
                    .next_chunk(&mut stream, traffic.as_ref(), &mut stream_succeeded)
                    .await
                {
                    match chunk {
                        Ok(bytes) => {
                            if first_sse {
                                first_sse = false;
                                let first_ms = t_send.elapsed().as_secs_f64() * 1000.0;
                                if stages_on {
                                    let stages = http_stages_json(http_ttfb_ms, first_ms);
                                    if emit_http_first_sse(&forward, &stages, None).await
                                        != HandOff::Sent
                                    {
                                        stream_succeeded = false;
                                        break;
                                    }
                                }
                            }
                            if let Some(completion) = &completion {
                                completion.observe_sse_chunk(&bytes);
                            }
                            if forward.send(bytes).await != HandOff::Sent {
                                stream_succeeded = false;
                                break;
                            }
                        }
                        Err(e) => {
                            stream_succeeded = false;
                            forward.fail(format!("Stream error: {}", e));
                            break;
                        }
                    }
                }
                if let Some(completion) = &completion {
                    completion.finish_http_stream(stream_succeeded, stream_end);
                }
            });

            let body = Body::from_stream(body_stream);

            let mut response = Response::new(body);
            *response.status_mut() = status;
            *response.headers_mut() = response_headers;
            response
        }
    }

    pub async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        validate_http_rank(worker_url, self.intra_node_data_parallel_size)?;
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
                            let model_id = worker_arc.model_id();
                            let policy = self.policy_registry.on_worker_added(model_id, None);
                            let attach = |worker: &Arc<dyn Worker>| {
                                Self::attach_kv_provider(
                                    &self.policy_registry,
                                    worker,
                                    registration.as_ref(),
                                    None,
                                    self.kv_aware_completion_history,
                                )
                            };
                            attach(&worker_arc);
                            // A retry can restore a subscriber for earlier, load-only ranks.
                            if discover
                                && registration.as_ref().is_some_and(|r| r.provider.is_some())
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
                        let current_admission = || {
                            self.kv_index_supervisor
                                .as_ref()
                                .and_then(|s| s.worker_admission(&base))
                        };
                        let (probe, admission) = {
                            let _membership = self.kv_membership.lock();
                            if self.worker_registry.get_by_url(worker_url).is_some() {
                                return Err(format!("Worker {} already exists", worker_url));
                            }
                            self.retire_unshared_source(&base, None);
                            let probe = self.discover_kv_worker(worker_url);
                            (probe, current_admission())
                        };
                        let kv_info = probe.await;

                        // The registered name is what the engine serves, so an
                        // adapter selected through `model` stays distinguishable
                        // from a base-model alias.
                        let policy = self.policy_registry.get_default_policy();
                        let labels = if kv_aware_ops(policy.as_ref()).is_some() {
                            let (_, dp_rank) = dp_utils::parse_worker_url(worker_url);
                            let base_models = kv_info
                                .as_ref()
                                .filter(|_| dp_rank.is_none())
                                .and_then(|(_, models)| models.clone());
                            crate::kv_index::discovery::served_model_labels(
                                &self.client,
                                worker_url,
                                self.api_key.as_deref(),
                                dp_rank,
                                base_models,
                            )
                            .await
                        } else {
                            HashMap::new()
                        };
                        let new_worker =
                            BasicWorker::new(worker_url.to_string(), WorkerType::Regular)
                                .with_labels(labels)
                                .with_circuit_breaker_config(self.circuit_breaker_config.clone())
                                .with_health_config(self.health_config.clone())
                                .with_selected_worker_api_key(worker_api_key.clone());

                        let worker_arc: Arc<dyn Worker> = Arc::new(new_worker);
                        let _membership = self.kv_membership.lock();
                        if self.worker_registry.get_by_url(worker_url).is_some() {
                            return Err(format!("Worker {} already exists", worker_url));
                        }
                        // Two direct adds can both be awaiting metadata while the URL is free.
                        if admission != current_admission() {
                            return Err(format!(
                                "Worker {worker_url} was replaced during discovery"
                            ));
                        }
                        self.worker_registry.register(worker_arc.clone());
                        let model_id = worker_arc.model_id();
                        let policy = self.policy_registry.on_worker_added(model_id, None);
                        self.register_kv_target(
                            &worker_arc,
                            kv_info.as_ref().map(|(info, _)| info),
                        );
                        drop(_membership);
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
            // remove dp-aware workers in a prefix-matching fashion
            // without contacting the remote worker
            let mut removed_workers = Vec::new();
            let worker_url_prefix = format!("{}@", worker_url);

            // Find and remove all workers with matching prefix
            let all_workers = self.worker_registry.get_all();
            for w in all_workers.iter() {
                if w.url().starts_with(&worker_url_prefix) {
                    let removed_url = w.url().to_string();
                    // Get model_id before removing
                    let model_id = w.model_id().to_string();

                    if let Some(removed) = self.worker_registry.remove_by_url(&removed_url) {
                        self.frontend.remove_worker(&removed_url);
                        info!("Removed worker: {}", removed_url);
                        removed_workers.push(removed);

                        // Notify PolicyRegistry about the removed worker
                        self.policy_registry.on_worker_removed(&model_id);
                    } else {
                        warn!("Worker {} not found, skipping removal", w.url());
                    }
                }
            }

            RouterMetrics::set_active_workers(self.worker_registry.get_all().len());
            self.remove_kv_workers(&removed_workers);

            // If any models are using cache aware policy, remove the workers from the tree
            // Check each removed worker's model and get its policy
            for removed in &removed_workers {
                let dp_url = removed.url();
                if let Some(worker) = self.worker_registry.get_by_url(dp_url) {
                    let model_id = worker.model_id();
                    if let Some(policy) = self.policy_registry.get_policy(model_id) {
                        if let Some(cache_aware) = policy
                            .as_any()
                            .downcast_ref::<crate::policies::CacheAwarePolicy>()
                        {
                            cache_aware.remove_worker_by_url(dp_url);
                            info!("Removed worker from cache-aware tree: {}", dp_url);
                        }
                    }
                }
            }
        } else {
            // Get the worker first to extract model_id
            let model_id = if let Some(worker) = self.worker_registry.get_by_url(worker_url) {
                worker.model_id().to_string()
            } else {
                warn!("Worker {} not found, skipping removal", worker_url);
                return;
            };

            if let Some(removed) = self.worker_registry.remove_by_url(worker_url) {
                self.frontend.remove_worker(worker_url);
                info!("Removed worker: {}", worker_url);

                // Notify PolicyRegistry about the removed worker
                self.policy_registry.on_worker_removed(&model_id);

                RouterMetrics::set_active_workers(self.worker_registry.get_all().len());
                self.remove_kv_workers(std::slice::from_ref(&removed));
            }

            // If the model is using cache aware policy, remove the worker from the tree
            if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                if let Some(cache_aware) = policy
                    .as_any()
                    .downcast_ref::<crate::policies::CacheAwarePolicy>()
                {
                    cache_aware.remove_worker_by_url(worker_url);
                    info!("Removed worker from cache-aware tree: {}", worker_url);
                }
            }
        }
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
    ) {
        let mut interval = tokio::time::interval(Duration::from_secs(interval_secs));

        loop {
            interval.tick().await;

            let mut loads = HashMap::new();
            for url in &worker_urls {
                if let Some(load) =
                    Self::get_worker_load_static(&client, url, api_key.as_deref()).await
                {
                    loads.insert(url.clone(), load);
                }
            }

            // An empty poll clears the last samples so selection uses local load.
            policy.update_loads(&loads);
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

        // Select a worker (filter by availability like select_worker_for_model)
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
        // One parse serves whichever key this request's policy uses: the
        // kv_aware binding or the session pin.
        let wants_kv_key = self.kv_aware_session_affinity_ttl_secs.is_some() && kv_ops.is_some();
        let wants_session_key = self.policy_registry.session_affinity().is_enabled()
            && crate::session_affinity::SessionAffinity::applies(policy.name());
        let affinity_identity = (wants_kv_key || wants_session_key)
            .then(|| {
                resolve_affinity_identity(headers, IdentityFields::from_body(&body))
                    .ok()
                    .flatten()
            })
            .flatten();
        let affinity_key = affinity_identity
            .clone()
            .filter(|_| wants_kv_key)
            .map(|identity| AffinityKey::from_identity(identity, model_id.unwrap_or("default")));
        let http_inputs = if *method == Method::POST
            && (kv_ops.is_some() || policy.needs_cache_routing_key())
            && !affinity_key.as_ref().is_some_and(|key| {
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
        let selection = if let Some(completion) = &program_completion {
            self.worker_registry
                .get_by_url(&completion.dispatch().target_id)
                .filter(|worker| worker.is_available())
                .map(|worker| {
                    let kv_receipt = kv_ops.and_then(|_| {
                        let eligibility = self.kv_placement_eligibility(
                            std::slice::from_ref(&worker),
                            model_id,
                            lora_name,
                            cache_read_fallback.is_some(),
                        );
                        select_with_kv_observation(
                            policy.as_ref(),
                            std::slice::from_ref(&worker),
                            QualifiedKvInput {
                                tokens: request_tokens,
                                eligibility: eligibility.as_deref(),
                                cache_read_fallback,
                            },
                            lora_name,
                            cache_salt,
                            affinity_key.as_ref(),
                            &[],
                        )
                    });
                    SelectedWorker { worker, kv_receipt }
                })
        } else if self.policy_registry.session_affinity().is_enabled()
            && crate::session_affinity::SessionAffinity::applies(policy.name())
        {
            let session_key = affinity_identity.as_ref().map(|identity| {
                crate::session_affinity::pin_key(
                    identity.source.as_str(),
                    &identity.program_id,
                    routing_model.unwrap_or(""),
                )
            });
            let request_headers = Self::headers_to_request_headers(headers);
            Self::select_with_session_affinity(
                &self.policy_registry.session_affinity(),
                policy.as_ref(),
                session_key.as_deref(),
                &workers,
                &[],
                request_text.as_deref(),
                request_headers.as_ref(),
                request_tokens,
                model_id,
                lora_name,
                cache_salt,
            )
            .map(|worker| SelectedWorker {
                worker,
                kv_receipt: None,
            })
        } else if kv_ops.is_some() {
            let eligibility = self.kv_placement_eligibility(
                &workers,
                model_id,
                lora_name,
                cache_read_fallback.is_some(),
            );
            select_with_kv_observation(
                policy.as_ref(),
                &workers,
                QualifiedKvInput {
                    tokens: request_tokens,
                    eligibility: eligibility.as_deref(),
                    cache_read_fallback,
                },
                lora_name,
                cache_salt,
                affinity_key.as_ref(),
                &[],
            )
            .map(|receipt| SelectedWorker {
                worker: workers[receipt.0.worker_index].clone(),
                kv_receipt: Some(receipt),
            })
        } else if let Some(cache) = policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
        {
            cache
                .select_worker_with_inputs(
                    &workers,
                    request_tokens,
                    model_id,
                    lora_name,
                    cache_salt,
                    "regular",
                )
                .map(|index| SelectedWorker {
                    worker: workers[index].clone(),
                    kv_receipt: None,
                })
        } else {
            let cache_key = (policy.needs_cache_routing_key())
                .then(|| crate::protocols::spec::cache_routing::for_route(&body, path));
            let request_headers = Self::headers_to_request_headers(headers);
            policy
                .select_worker_with_headers(
                    &workers,
                    cache_key.as_deref().or(request_text.as_deref()),
                    request_headers.as_ref(),
                )
                .and_then(|index| workers.get(index).cloned())
                .map(|worker| SelectedWorker {
                    worker,
                    kv_receipt: None,
                })
        };
        let Some(SelectedWorker { worker, kv_receipt }) = selection else {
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
        let url = worker.endpoint_url(path);

        let decision_trace = kv_receipt.as_ref().map(|(_, _, trace)| trace.clone());
        let kv_receipt = kv_receipt.map(|(receipt, prediction, _)| (receipt, prediction));
        let load_tracked =
            policy.tracks_request_load() || program_completion.is_some() || kv_receipt.is_some();
        let load = load_tracked
            .then(|| RequestLoadGuard::from_selection(worker.clone(), kv_receipt, true));
        let kv_attempt = load.as_ref().and_then(RequestLoadGuard::kv_attempt);

        let (body, mut transfers) = if let Some(epd) = &self.epd {
            if *method == Method::POST && path == "/v1/chat/completions" {
                match epd
                    .prepare(
                        &self.client,
                        body,
                        worker.url(),
                        headers,
                        self.api_key.as_deref(),
                    )
                    .await
                {
                    Ok(value) => value,
                    Err(error) => {
                        RouterMetrics::record_request_error(path, "encoder_error");
                        return error.into_response();
                    }
                }
            } else {
                (body, None)
            }
        } else {
            (body, None)
        };

        debug!("Transparent proxy: forwarding to {}", url);

        // Build the request
        let mut request_builder = match *method {
            Method::GET => self.client.get(&url),
            Method::POST => self.client.post(&url),
            Method::PUT => self.client.put(&url),
            Method::DELETE => self.client.delete(&url),
            Method::PATCH => self.client.patch(&url),
            Method::HEAD => self.client.head(&url),
            _ => {
                RouterMetrics::record_request_error(path, "unsupported_method");
                return (
                    StatusCode::METHOD_NOT_ALLOWED,
                    format!("Method {} not supported", method),
                )
                    .into_response();
            }
        };

        // Add X-data-parallel-rank header for DP-aware routing
        request_builder = dp_utils::add_dp_rank_header(request_builder, worker.dp_rank());

        // Add JSON body if not null/empty
        if !body.is_null() {
            request_builder = request_builder.json(&body);
        }

        // Add authorization if configured
        if self.epd.is_some() {
            if let Some(headers) = headers {
                // The same connection-aware filter the other forwarding paths
                // use, so a field named by `Connection` or any other hop-by-hop
                // field cannot reach the worker here either.
                let sanitized = header_utils::sanitize_request_headers(headers);
                for (name, value) in &sanitized {
                    // When a backend api_key is configured it must win:
                    // RequestBuilder::header appends, and vLLM reads the
                    // first Authorization value.
                    if self.api_key.is_some() && name == http::header::AUTHORIZATION {
                        continue;
                    }
                    // reqwest derives these from the body and URL it sends.
                    if name == http::header::CONTENT_LENGTH
                        || name == http::header::CONTENT_TYPE
                        || (worker.dp_rank().is_some() && name == "x-data-parallel-rank")
                        || header_utils::TRACE_HEADER_NAMES.contains(&name.as_str())
                    {
                        continue;
                    }
                    request_builder = request_builder.header(name, value);
                }
            }
        }
        if let Some(ref key) = self.api_key {
            request_builder = request_builder.header("Authorization", format!("Bearer {}", key));
        }

        // Send request
        let traffic = UserTraffic::begin(worker.as_ref());
        let mut streaming_producer = None;
        let response = match otel_http::send_client_request(
            request_builder,
            headers,
            ClientRequestOptions {
                method: method.as_str(),
                url: &url,
                route: Some(path),
                request_phase: Some("inference"),
            },
        )
        .instrument(decision_trace.as_ref().map_or_else(Span::none, |trace| {
            trace.dispatch_span(KvDecisionStage::Regular)
        }))
        .await
        {
            Ok(response) => {
                let status = response.status();
                let kv_attempt = load.as_ref().and_then(|guard| {
                    guard.response_observation(
                        status,
                        worker.url(),
                        program_completion
                            .as_ref()
                            .map(|c| c.dispatch().target_id.as_str()),
                    )
                });
                // Keep the circuit breaker informed, as the typed path does:
                // 2xx/4xx count as success, 5xx as worker failure.
                let was_available = worker.is_available();
                worker.record_outcome(status.is_success() || status.is_client_error());
                if was_available != worker.is_available() {
                    self.worker_registry.notify_worker_state_change();
                }
                if status.is_success() {
                    if let Some(transfers) = transfers.as_mut() {
                        transfers.disarm();
                    }
                }
                let headers = header_utils::preserve_response_headers(response.headers());
                let mut response_builder = Response::builder().status(status.as_u16());

                for (name, value) in headers.iter() {
                    if name != "transfer-encoding" && name != "content-length" {
                        response_builder = response_builder.header(name, value);
                    }
                }

                if !status.is_success() {
                    if let Some(completion) = &program_completion {
                        completion.finish(false);
                    }
                }

                // Only Program completion needs a full JSON buffer. Ordinary KV
                // observation stays on the forwarding stream with a bounded copy.
                if Self::should_proxy_transparent_directly(program_completion.is_some()) {
                    let stream = response.bytes_stream();
                    let body = match kv_attempt {
                        Some(attempt) if is_stream => Body::from_stream(
                            super::usage_stream::observe_sse_stream(stream, Some(attempt), status),
                        ),
                        Some(attempt) => {
                            Body::from_stream(observe_json_stream(stream, Some(attempt), status))
                        }
                        None => Body::from_stream(stream),
                    };
                    let body = if traffic.is_some() {
                        Body::from_stream(UserTraffic::track(traffic, body.into_data_stream()))
                    } else {
                        body
                    };
                    response_builder.body(body).unwrap_or_else(|error| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to build response: {error}"),
                        )
                            .into_response()
                    })
                } else if Self::should_buffer_transparent_response(
                    is_stream,
                    program_completion.is_some(),
                ) {
                    match response.bytes().await {
                        Ok(bytes) => {
                            if let Some(attempt) = &kv_attempt {
                                observe_json_response(attempt, status, &bytes);
                            }
                            if status.is_success() {
                                if let Some(completion) = &program_completion {
                                    completion.observe_json(&bytes);
                                    completion.finish(true);
                                }
                            }
                            response_builder
                                .body(Body::from(bytes))
                                .unwrap_or_else(|error| {
                                    (
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        format!("Failed to build response: {error}"),
                                    )
                                        .into_response()
                                })
                        }
                        Err(error) => {
                            if let Some(attempt) = &kv_attempt {
                                observe_unavailable(
                                    attempt,
                                    status,
                                    UnavailableReason::ResponseError,
                                );
                            }
                            if status.is_success() {
                                if let Some(completion) = &program_completion {
                                    completion.finish(false);
                                }
                            }
                            (
                                StatusCode::BAD_GATEWAY,
                                format!("Failed to read backend response: {error}"),
                            )
                                .into_response()
                        }
                    }
                } else {
                    let stream = super::usage_stream::observe_sse_stream(
                        response.bytes_stream(),
                        kv_attempt,
                        status,
                    );
                    let (forward, body_stream) =
                        sse_forward_channel(self.sse_forward_stall_timeout, worker.url(), path);
                    let completion = status.is_success().then_some(program_completion).flatten();
                    let stream_end = StreamEnd::for_http_route(path);
                    streaming_producer = Some(tokio::spawn(async move {
                        let mut stream = stream;
                        let mut stream_ok = true;
                        while let Some(chunk) = forward
                            .next_chunk(&mut stream, traffic.as_ref(), &mut stream_ok)
                            .await
                        {
                            match chunk {
                                Ok(bytes) => {
                                    if let Some(completion) = &completion {
                                        completion.observe_sse_chunk(&bytes);
                                    }
                                    if forward.send(bytes).await != HandOff::Sent {
                                        stream_ok = false;
                                        break;
                                    }
                                }
                                Err(error) => {
                                    stream_ok = false;
                                    forward.fail(format!("Stream error: {error}"));
                                    break;
                                }
                            }
                        }
                        if let Some(completion) = completion {
                            completion.finish_http_stream(stream_ok, stream_end);
                        }
                    }));
                    response_builder
                        .body(Body::from_stream(body_stream))
                        .unwrap_or_else(|error| {
                            (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("Failed to build response: {error}"),
                            )
                                .into_response()
                        })
                }
            }
            Err(error) => {
                // The 502 response below still flows through
                if let Some(attempt) = &kv_attempt {
                    observe_unavailable(
                        attempt,
                        StatusCode::BAD_GATEWAY,
                        UnavailableReason::RequestError,
                    );
                }
                // hold_load_until_body_done, which releases the load once
                // its body finishes or is dropped — do not decrement here.
                if let Some(completion) = &program_completion {
                    completion.finish(false);
                }
                // Transport failure: the worker never produced a response.
                let was_available = worker.is_available();
                worker.record_outcome(false);
                if was_available != worker.is_available() {
                    self.worker_registry.notify_worker_state_change();
                }
                (
                    StatusCode::BAD_GATEWAY,
                    format!("Backend request failed: {error}"),
                )
                    .into_response()
            }
        };
        if response.status().is_success() {
            RouterMetrics::record_request(path);
            RouterMetrics::record_generate_duration(start.elapsed());
        } else {
            RouterMetrics::record_request_error(path, "backend_error");
        }
        if load_tracked {
            hold_request_load_with_output_frame(
                response,
                load.expect("tracked requests must own a load guard"),
                streaming_producer,
                None,
            )
        } else {
            response
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[test]
    fn discover_pinned_workers_once_per_origin() {
        assert!(super::validate_http_rank("http://host:8000@0", 1).is_err());
        assert!(super::validate_http_rank("http://host:8000@0", 2).is_ok());
        assert!(super::validate_http_rank("grpc://host:8000@0", 1).is_ok());
        let urls = [
            "http://p:80@0",
            "http://p:80@1",
            "http://d:81",
            "http://p:80",
        ];
        assert_eq!(
            super::kv_discovery_urls(&urls.map(String::from), 2),
            ["http://p:80", "http://d:81"]
        );
        let url = "grpc://host:9000@0".to_owned();
        let worker = BasicWorker::new(url.clone(), WorkerType::Regular);
        assert_eq!(super::kv_discovery_urls(&[url], 1), [worker.base_url()]);
    }

    use super::*;
    use crate::backend::outcome::EngineUsage;
    use crate::kv_index::KvRoutePrediction;
    use crate::policies::{kv_aware_policy, KvAwarePolicy, LoadSample};
    use crate::routers::http::program_adapter::MAX_SSE_LINE_BYTES;
    use crate::routers::test_support::start_admin_auth_mock_server;
    use std::collections::HashMap;
    use tokio_stream::wrappers::UnboundedReceiverStream;

    /// A delayed upstream and a continuously reading client may outlive the
    /// per-hand-off budget. Only an individual wait for capacity may expire.
    #[tokio::test]
    async fn sse_forward_slow_reader_outlives_the_stall_budget() {
        let budget = Duration::from_millis(500);
        let (forward, mut body) = sse_forward_channel(budget, "worker", "/slow");
        let start = tokio::time::Instant::now();
        tokio::time::sleep(budget + Duration::from_millis(100)).await;
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"a")).await,
                HandOff::Sent
            );
        }
        let producer = async move {
            for _ in 0..24 {
                assert_eq!(
                    forward.send(bytes::Bytes::from_static(b"b")).await,
                    HandOff::Sent
                );
            }
        };
        let consumer = async move {
            let mut received = Vec::new();
            while let Some(chunk) = body.next().await {
                received.extend_from_slice(&chunk.expect("a reading client was timed out"));
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            received
        };
        let (_, received) = tokio::join!(producer, consumer);
        assert!(start.elapsed() > budget * 2);
        assert_eq!(
            received,
            [vec![b'a'; SSE_FORWARD_QUEUE_CHUNKS], vec![b'b'; 24]].concat()
        );
    }

    #[tokio::test]
    async fn sse_forward_distinguishes_disconnect_from_stall() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (forward, body) = sse_forward_channel(Duration::from_millis(50), "worker", "/stall");
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"a")).await,
                HandOff::Sent
            );
        }
        assert_eq!(
            forward.send(bytes::Bytes::from_static(b"b")).await,
            HandOff::StallTimeout
        );
        drop(forward);
        let frames: Vec<_> = body.collect().await;
        assert_eq!(frames.len(), SSE_FORWARD_QUEUE_CHUNKS + 1);
        assert!(frames[..SSE_FORWARD_QUEUE_CHUNKS].iter().all(Result::is_ok));
        assert!(frames
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .contains("hand-off timeout"));

        let (forward, body) = sse_forward_channel(Duration::from_secs(5), "worker", "/gone");
        drop(body);
        assert_eq!(
            forward.send(bytes::Bytes::from_static(b"a")).await,
            HandOff::ClientGone
        );
        assert!(forward.state.take_error().is_none());
        let rendered = handle.render();
        assert!(rendered.contains(
            "vllm_router_sse_forward_stops_total{route=\"other\",reason=\"client_gone\"} 1\n"
        ));
        assert!(rendered.contains(
            "vllm_router_sse_forward_stops_total{route=\"other\",reason=\"stall_timeout\"} 1\n"
        ));
    }

    #[tokio::test]
    async fn sse_forward_timeout_does_not_publish_output_marker() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (forward, body) = sse_forward_channel(Duration::from_millis(50), "worker", "/output");
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"metadata")).await,
                HandOff::Sent
            );
        }
        let (mut producer, _consumer) = output_frame_tracking();
        assert_eq!(
            forward
                .send_with_output(
                    bytes::Bytes::from_static(b"output"),
                    Some(&mut producer),
                    true
                )
                .await,
            HandOff::StallTimeout
        );
        assert_eq!(producer.first_output_frame_index(), 0);
        // The queue is still full when the response is dropped after a stall.
        drop(Response::new(Body::from_stream(body)).into_body());
        let rendered = handle.render();
        assert!(rendered.contains("reason=\"stall_timeout\"} 1\n"));
        assert!(!rendered.contains("reason=\"client_gone\""));
    }

    const NO_KV_INPUT: QualifiedKvInput<'static> = QualifiedKvInput {
        tokens: KvRequestTokens::Shared(None),
        eligibility: None,
        cache_read_fallback: None,
    };

    #[tokio::test]
    async fn non_kv_policy_does_not_probe_model_metadata_on_worker_add() {
        use crate::config::{PolicyConfig, RouterConfig};
        use axum::routing::get;

        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = requests.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .fallback(get(move |request: Request| {
                let captured = captured.clone();
                async move {
                    captured.lock().push(request.uri().path().to_owned());
                    StatusCode::NOT_FOUND
                }
            }));
        let mut servers = Vec::new();
        let mut urls = Vec::new();
        for _ in 0..2 {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            urls.push(format!("http://{}", listener.local_addr().unwrap()));
            let app = app.clone();
            servers.push(tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap()
            }));
        }
        let config = RouterConfig {
            policy: PolicyConfig::RoundRobin,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = Router::new(vec![urls[0].clone()], &ctx).await.unwrap();
        router.add_worker(&urls[1]).await.unwrap();
        assert_eq!(router.worker_registry.get_all().len(), 2);
        assert!(router
            .worker_registry
            .get_all()
            .iter()
            .all(|worker| worker.model_id() == "unknown"));
        let paths = requests.lock();
        assert!(paths.is_empty(), "non-health requests: {paths:?}");
        for server in servers {
            server.abort();
        }
    }

    struct CompletionResponseFixture {
        router: Arc<Router>,
        worker: Arc<dyn Worker>,
        requests: tokio::sync::mpsc::UnboundedReceiver<bytes::Bytes>,
        responses: tokio::sync::mpsc::UnboundedSender<Response>,
        server: tokio::task::JoinHandle<()>,
    }

    impl Drop for CompletionResponseFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    #[test]
    fn grpc_selection_tracks_load_without_creating_a_kv_observation() {
        use crate::policies::KvSelectionReceipt;
        let url = "grpc://worker:8000";
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
        worker.increment_load();
        let receipt = KvSelectionReceipt {
            worker_index: 0,
            new_prefill_tokens: 4,
            decision: crate::policies::CostDecision {
                target: crate::kv_index::RoutableTarget {
                    instance_id: url.into(),
                    dp_rank: 0,
                },
                cost: 4.0,
                components: Default::default(),
            },
            slot: None,
        };
        let prediction = Some(KvRoutePrediction::Single {
            target: receipt.decision.target.clone(),
            cached_tokens: 16,
        });
        let guard =
            RequestLoadGuard::from_selection(worker.clone(), Some((receipt, prediction)), false);
        assert!(guard.kv_attempt().is_none());
        assert_eq!(worker.load(), 1);
        drop(guard);
        assert_eq!(worker.load(), 0);
    }

    #[test]
    fn program_observation_requires_the_bound_regular_worker() {
        use crate::policies::KvSelectionReceipt;
        let url = "http://worker-a:8000";
        for (kind, bound, comparable) in [
            (WorkerType::Regular, url, true),
            (WorkerType::Regular, "http://worker-b:8000", false),
            (WorkerType::Decode, url, false),
        ] {
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.into(), kind));
            worker.increment_load();
            let guard = RequestLoadGuard::from_selection(
                worker,
                Some((
                    KvSelectionReceipt {
                        worker_index: 0,
                        new_prefill_tokens: 4,
                        slot: None,
                        decision: crate::policies::CostDecision {
                            target: crate::kv_index::RoutableTarget {
                                instance_id: url.into(),
                                dp_rank: 0,
                            },
                            cost: 4.0,
                            components: Default::default(),
                        },
                    },
                    Some(KvRoutePrediction::Single {
                        target: crate::kv_index::RoutableTarget {
                            instance_id: url.into(),
                            dp_rank: 0,
                        },
                        cached_tokens: 16,
                    }),
                )),
                true,
            );
            assert_eq!(
                guard
                    .response_observation(StatusCode::OK, url, Some(bound))
                    .is_some(),
                comparable
            );
        }
    }

    async fn spawn_mock_http_worker(app: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, server)
    }

    async fn completion_response_fixture() -> CompletionResponseFixture {
        let (captured, requests) = tokio::sync::mpsc::unbounded_channel();
        let (responses, pending) = tokio::sync::mpsc::unbounded_channel::<Response>();
        let pending = Arc::new(tokio::sync::Mutex::new(pending));
        let app = axum::Router::new()
            .route(
                "/v1/completions/render",
                axum::routing::post(|| async { StatusCode::SERVICE_UNAVAILABLE }),
            )
            .route(
                "/v1/completions",
                axum::routing::post(move |body: bytes::Bytes| {
                    let (captured, pending) = (captured.clone(), pending.clone());
                    async move {
                        captured.send(body).unwrap();
                        pending.lock().await.recv().await.unwrap()
                    }
                }),
            );
        let (url, server) = spawn_mock_http_worker(app).await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        let mut router = create_test_kv_router();
        router.worker_registry.register(worker.clone());
        router.retry_config.max_retries = 0;
        CompletionResponseFixture {
            router: Arc::new(router),
            worker,
            requests,
            responses,
            server,
        }
    }

    #[tokio::test]
    async fn unauthenticated_metadata_does_not_register_a_provider() {
        use crate::config::RouterConfig;
        use axum::routing::get;

        let requests = Arc::new(Mutex::new(Vec::new()));
        let metadata_requests = requests.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .fallback(get(move |request: Request| {
                let requests = metadata_requests.clone();
                async move {
                    let authorization = request
                        .headers()
                        .get("authorization")
                        .map(|value| value.to_str().unwrap().to_owned());
                    requests
                        .lock()
                        .push((request.uri().path().to_owned(), authorization));
                    StatusCode::UNAUTHORIZED
                }
            }));
        let (worker, server) = spawn_mock_http_worker(app).await;
        let config = RouterConfig {
            policy: test_kv_policy_config(),
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = Router::new(vec![worker.clone()], &ctx).await.unwrap();
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        assert!(supervisor.match_provider_for_worker(&worker).is_none());
        supervisor.shutdown();
        if let Some(task) = &router._load_monitor_handle {
            task.abort();
        }
        server.abort();
        let requests = requests.lock();
        // Discovery asks every metadata source before giving up, and none of the
        // probes may carry an Authorization header the operator did not configure.
        for path in [
            "/get_server_info",
            "/kv_event_sources",
            "/kv_routing_capabilities",
            "/metrics",
            "/server_info",
            "/v1/models",
        ] {
            assert!(requests.iter().any(|(actual, _)| actual == path));
        }
        assert!(requests
            .iter()
            .all(|(_, authorization)| authorization.is_none()));
    }

    fn history_context(config: crate::config::RouterConfig) -> Arc<crate::server::AppContext> {
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap())
    }

    #[tokio::test]
    async fn completion_history_http_without_event_source_stays_ordinary() {
        use crate::config::RouterConfig;
        use serde_json::json;

        let mut urls = Vec::new();
        let mut servers = Vec::new();
        for (index, instance) in ["no-source-a", "no-source-b"].into_iter().enumerate() {
            // Model and block metadata are available, but /kv_event_sources is unsupported.
            let app = axum::Router::new().fallback(move |uri: axum::http::Uri| async move {
                match uri.path() {
                    "/health" => StatusCode::OK.into_response(),
                    "/v1/models" => Json(json!({"data": [{"id": "model"}]})).into_response(),
                    "/get_server_info" => Json(json!({
                        "model_id": "model", "block_size": 16, "instance_id": instance
                    }))
                    .into_response(),
                    "/v1/completions" => Json(json!({
                        "worker": index, "choices": [{"text": "ok"}]
                    }))
                    .into_response(),
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            });
            let (url, server) = spawn_mock_http_worker(app).await;
            urls.push(url);
            servers.push(server);
        }
        let config = RouterConfig {
            policy: test_kv_policy_config(),
            kv_aware_completion_history: true,
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = history_context(config);
        let router = Router::new(urls.clone(), &ctx).await.unwrap();
        assert!(router.kv_aware_completion_history);
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        let request: CompletionRequest =
            serde_json::from_value(json!({"model": "model", "prompt": vec![42; 33]})).unwrap();
        let model_id = request
            .get_model()
            .filter(|m| router.worker_registry.has_model(m));
        let workers = router.available_workers(model_id);
        assert_eq!(workers.len(), 2);
        let policy = router.policy_for_model(model_id);
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        for worker in &workers {
            let registration = supervisor
                .worker_registration_for_worker(worker.url())
                .unwrap();
            assert!(registration.provider.is_none() && registration.current.is_none());
            assert!(supervisor.match_provider_for_worker(worker.url()).is_none());
            let target = kv.target_for_worker(worker.as_ref());
            assert_eq!(target.instance_id.as_ref(), worker.url());
        }
        let a = router.worker_registry.get_by_url(&urls[0]).unwrap();
        let b = router.worker_registry.get_by_url(&urls[1]).unwrap();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        // First neither worker qualifies. Seed A on real output, then restore B.
        for (seed, reason, count) in [
            (false, "missing_evidence", 1),
            (true, "no_tie", 1),
            (false, "missing_evidence", 2),
        ] {
            if seed {
                register_history_target(kv, &a, kv.target_for_worker(a.as_ref()), "model", 16);
            }
            b.set_healthy(!seed);
            let response = router.route_completion(None, &request, None).await;
            let selected = selected_http_worker(response).await;
            assert!(selected < 2);
            if seed {
                assert_eq!(selected, 0);
                assert_eq!(kv.observed_completion_prefix(a.as_ref(), &[42; 33]), 32);
            }
            assert_history_idle(kv, &workers);
            let metrics = recorder.handle().render();
            assert!(
                metrics.lines().any(|line| {
                    line.starts_with("vllm_router_history_decisions_total{")
                        && line.contains("phase=\"regular_history\"")
                        && line.contains(&format!("reason=\"{reason}\""))
                        && line.ends_with(&format!(" {count}"))
                }),
                "{metrics}"
            );
        }
        let metrics = recorder.handle().render();
        assert!(
            !metrics.contains("reason=\"override\"")
                && !metrics.contains("outcome=\"history_hint\"")
        );
        supervisor.shutdown();
        if let Some(task) = &router._load_monitor_handle {
            task.abort();
        }
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn regular_history_startup_respects_policy_temperature_and_opt_in() {
        use crate::config::{PolicyConfig, RouterConfig};
        let kv = test_kv_policy_config;
        let hot = serde_json::from_value(serde_json::json!({
            "type": "kv_aware", "router_temperature": 1.0
        }))
        .unwrap();
        for (policy, requested, program_configured, enabled) in [
            (PolicyConfig::Random, true, false, false),
            (hot, true, false, false),
            (kv(), false, false, false),
            (kv(), true, false, true),
            (kv(), true, true, false),
        ] {
            let config = RouterConfig {
                policy,
                kv_aware_completion_history: requested,
                program_scheduling: program_configured.then(Default::default),
                ..Default::default()
            };
            if program_configured {
                assert_eq!(config.regular_history_support(), Err("program_scheduling"));
            }
            let ctx = history_context(config);
            let router = Router::new(vec![], &ctx).await.unwrap();
            assert_eq!(router.kv_aware_completion_history, enabled);
            assert!(
                crate::backend::classify_worker_urls(&router.get_worker_urls())
                    .unwrap()
                    .is_none()
            );
            // Discovery starts empty. Resolve actual registered transports,
            // rather than inferring an HTTP pool from an empty URL list.
            for url in ["http://discovered:8000", "grpc://discovered:8000"] {
                let worker: Arc<dyn Worker> =
                    Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular));
                let id = router.worker_registry.register(worker);
                let pool =
                    crate::backend::classify_worker_urls(&router.worker_registry.get_all_urls())
                        .unwrap();
                assert!(pool.is_some(), "{url}");
                assert_eq!(router.kv_aware_completion_history, enabled, "{url}");
                router.worker_registry.remove(&id);
            }
        }
    }

    #[tokio::test]
    async fn app_context_rejects_invalid_static_source_config() {
        use crate::config::RouterConfig;
        let config = RouterConfig {
            policy: serde_json::from_value(serde_json::json!({
                "type": "kv_aware",
                "static_kv_event_sources": {
                    "http://127.0.0.1:1": {
                        "endpoints": ["tcp://127.0.0.1:5557"],
                        "block_size": 8, "model": ""
                    }
                }
            }))
            .unwrap(),
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let error = crate::server::AppContext::new(config, Client::new(), 10, None, vec![])
            .err()
            .expect("invalid static configuration");
        assert!(error.contains("model identity"), "{error}");
    }
    struct NativePublisher {
        live: zmq::Socket,
        replay: zmq::Socket,
    }

    impl NativePublisher {
        fn new() -> Self {
            let context = zmq::Context::new();
            let socket = |kind| {
                let socket = context.socket(kind).unwrap();
                socket.set_linger(0).unwrap();
                socket.bind("tcp://127.0.0.1:*").unwrap();
                socket
            };
            Self {
                live: socket(zmq::XPUB),
                replay: socket(zmq::ROUTER),
            }
        }

        fn sources(&self, rank: u32, topic: &str) -> serde_json::Value {
            serde_json::json!({(rank.to_string()): {
                "endpoint": self.live.get_last_endpoint().unwrap().unwrap(),
                "replay_endpoint": self.replay.get_last_endpoint().unwrap().unwrap(),
                "topic": topic, "publisher": "zmq", "encoding": "msgpack",
                "schema_version": 1, "enable_kv_cache_events": true
            }})
        }

        async fn replay_request(&self, start: u64) -> Vec<Vec<u8>> {
            let request = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    match self.replay.recv_multipart(zmq::DONTWAIT) {
                        Ok(request) => break request,
                        Err(zmq::Error::EAGAIN) => {
                            tokio::time::sleep(Duration::from_millis(2)).await;
                        }
                        Err(error) => panic!("KV replay request: {error}"),
                    }
                }
            })
            .await
            .unwrap();
            assert_eq!(request.last().unwrap(), &start.to_be_bytes());
            request
        }

        fn reply(&self, request: &[Vec<u8>], topic: &str, frames: &[(i64, &[u8])]) {
            for (seq, payload) in frames.iter().copied().chain([(-1, &[][..])]) {
                self.replay
                    .send_multipart(
                        [
                            request[0].as_slice(),
                            &[],
                            if seq == -1 { &[] } else { topic.as_bytes() },
                            &seq.to_be_bytes(),
                            payload,
                        ],
                        0,
                    )
                    .unwrap();
            }
        }

        async fn bootstrap(&self, topic: &str) {
            let mut subscription = None;
            wait_for_kv(|| {
                subscription = self.live.recv_bytes(zmq::DONTWAIT).ok();
                subscription.is_some()
            })
            .await;
            assert_eq!(
                subscription.unwrap(),
                [b"\x01".as_slice(), topic.as_bytes()].concat()
            );
            let request = self.replay_request(0).await;
            self.reply(&request, topic, &[]);
        }

        fn send(&self, topic: &str, seq: i64, payload: &[u8]) {
            self.live
                .send_multipart([topic.as_bytes(), &seq.to_be_bytes(), payload], 0)
                .unwrap();
        }
    }

    async fn wait_for_kv(mut ready: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !ready() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("KV state did not converge");
    }

    fn plain_native_layout(
        model: &str,
        rank: u32,
        block_size: u32,
        topic: &str,
    ) -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1, "adapters": [],
            "ranks": [{
                "rank": rank, "declared_groups": 1, "model": model, "weight_version": "default",
                "publisher_topic": topic, "instance_topic": true, "hash_algorithm": "sha256_cbor",
                "hash_seed": "0", "full_hashes": true, "hash_block_size": block_size,
                "partial_hash_hits": false, "hash_lookahead_tokens": 0, "speculative_tokens": 0,
                "prefix_caching": true, "transfer": null,
                "groups": [{
                    "group_idx": 0, "kind": "full_attention", "spec_type": "FullAttentionSpec",
                    "block_size": block_size, "prefix_cacheable": true, "prefix_replay_tokens": 0
                }]
            }]
        })
    }

    #[tokio::test]
    async fn empty_router_retains_static_mapping_for_future_http_add_worker() {
        for managed in [false, true] {
            exercise_future_http_worker(managed, true).await;
        }
    }

    #[tokio::test]
    async fn failed_rediscovery_must_not_reuse_live_credit_without_history() {
        exercise_future_http_worker(false, false).await;
    }

    #[tokio::test]
    async fn dynamic_add_binds_only_the_current_workers_recovered_source() {
        use crate::kv_index::source::test_support::{event_payload, full_store};
        use crate::kv_index::KVEvent;
        use crate::routers::router_manager::{RouterId, RouterManager};
        use serde_json::json;

        let topic = "kv/add";
        let sources = Arc::new(Mutex::new(None::<serde_json::Value>));
        // Hold just the requested metadata response, not the retry's own probes.
        let pause = Arc::new(Mutex::new(Some("/v1/models")));
        let (paused, mut gates) = tokio::sync::mpsc::unbounded_channel();
        let app = axum::Router::new().fallback({
            let sources = sources.clone();
            let pause = pause.clone();
            move |uri: axum::http::Uri| async move {
                let path = uri.path();
                let response = match path {
                    "/health" => StatusCode::OK.into_response(),
                    "/get_server_info" => Json(json!({
                        "model_id": "model", "instance_id": "source", "kv_block_size": 8
                    }))
                    .into_response(),
                    "/v1/models" => Json(json!({"data": []})).into_response(),
                    "/kv_routing_capabilities" => {
                        Json(plain_native_layout("model", 0, 8, topic)).into_response()
                    }
                    "/kv_event_sources" => sources.lock().clone().map_or_else(
                        || StatusCode::SERVICE_UNAVAILABLE.into_response(),
                        |value| Json(value).into_response(),
                    ),
                    _ => StatusCode::NOT_FOUND.into_response(),
                };
                let hold = pause.lock().take_if(|expected| *expected == path).is_some();
                if hold {
                    let (release, wait) = tokio::sync::oneshot::channel();
                    paused.send(release).unwrap();
                    wait.await.unwrap();
                }
                response
            }
        });
        let (url, server) = spawn_mock_http_worker(app).await;
        let config = crate::config::RouterConfig {
            policy: test_kv_policy_config(),
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = history_context(config);
        let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
        router.kv_reconcile_handle.as_ref().unwrap().abort();
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        let policy = ctx.policy_registry.get_default_policy();
        let kv = kv_aware_ops(policy.as_ref()).unwrap();
        let cost = |token| {
            let worker = ctx.worker_registry.get_by_url(&url).unwrap();
            kv.estimate_prefill_work(
                &[(worker.as_ref(), &[vec![token; 9]], true)],
                &mut crate::policies::PromptHashes::new(),
            )[0]
            .new_prefill_tokens
        };
        let publish = |changed: &HashMap<String, WorkerRegistration>| {
            let _guard = router.kv_membership.lock();
            Router::publish_kv_changes(
                supervisor,
                &ctx.worker_registry,
                &ctx.policy_registry,
                false,
                |base| changed.contains_key(base),
            );
        };
        let recover = async |publisher: &NativePublisher, token| {
            *sources.lock() = Some(publisher.sources(0, topic));
            let changed = supervisor.refresh_discovered_workers().await;
            assert!(changed.contains_key(&url));
            publish(&changed);
            publisher.bootstrap(topic).await;
            let store = KVEvent::BlockStored(full_store(&[token; 8], 8, None));
            publisher.send(topic, 0, &event_payload(1.0, &[store], Some(0)));
            let provider = supervisor.match_provider_for_worker(&url).unwrap();
            wait_for_kv(|| !provider.matches(&[token; 9], 8, None, 0).is_empty()).await;
            changed
        };
        let (a, b) = (NativePublisher::new(), NativePublisher::new());
        let timeout = Duration::from_secs(5);
        let mut paused_response = async || {
            tokio::time::timeout(timeout, gates.recv())
                .await
                .unwrap()
                .unwrap()
        };
        // A superseded add must not claim the empty slot while A is probing.
        let mut old = std::pin::pin!(router.add_worker(&url));
        let old_labels = tokio::select! {
            result = &mut old => panic!("expected a pending add, got {result:?}"),
            release = paused_response() => release,
        };
        *pause.lock() = Some("/v1/models");
        let (added, changed) = tokio::join!(router.add_worker(&url), async {
            let release = paused_response().await;
            old_labels.send(()).unwrap();
            assert!(old.await.unwrap_err().contains("replaced during discovery"));
            // A's retry publishes before the direct add can bind a target.
            assert!(ctx.worker_registry.get_by_url(&url).is_none());
            let changed = recover(&a, 1).await;
            release.send(()).unwrap();
            changed
        });
        added.unwrap();
        let recovered = cost(1);
        assert!(supervisor.refresh_discovered_workers().await.is_empty());
        let stable = cost(1);

        // Publish A once it is visible, then delay a second publication until
        // the manager has replaced it with B at the same URL.
        publish(&changed);
        assert_eq!(cost(1), 1);
        let manager = RouterManager::new(
            ctx.router_config.clone(),
            ctx.client.clone(),
            ctx.worker_registry.clone(),
            ctx.policy_registry.clone(),
        );
        manager.register_router(RouterId::new("http-regular".into()), router.clone());
        let config = serde_json::from_value(json!({"url": url, "model_id": "model"})).unwrap();
        *sources.lock() = None;
        *pause.lock() = Some("/kv_event_sources");
        let (added, during) = tokio::join!(manager.add_worker(config), async {
            let release = paused_response().await;
            let during = cost(1);
            release.send(()).unwrap();
            during
        });
        added.unwrap();
        let failed = cost(1);
        publish(&changed);
        assert_eq!(
            (recovered, stable, during, failed, cost(1)),
            (1, 1, 9, 9, 9)
        );
        recover(&b, 2).await;
        assert_eq!((cost(1), cost(2)), (9, 1));
        supervisor.shutdown();
        server.abort();
    }

    async fn exercise_future_http_worker(managed: bool, history: bool) {
        use crate::config::{PolicyConfig, RouterConfig};
        use crate::kv_index::source::test_support::{event_payload, full_store, gpu_remove};
        use crate::kv_index::KVEvent;
        use crate::protocols::worker_spec::WorkerConfigRequest;
        use crate::routers::router_manager::{RouterId, RouterManager};
        use axum::routing::get;
        use serde_json::json;

        let publisher = NativePublisher::new();
        let topic = "kv/future";
        let sources = publisher.sources(0, topic);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = format!("http://{}", listener.local_addr().unwrap());
        let config = RouterConfig {
            enable_igw: managed,
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Box::new(
                    serde_json::from_value(json!({&worker: {
                        "endpoints": [sources["0"]["endpoint"]],
                        "replay_endpoints": [sources["0"]["replay_endpoint"]],
                        "block_size": 8, "model": "future-model",
                        "hybrid": plain_native_layout("future-model", 0, 8, topic)
                    }}))
                    .unwrap(),
                ),
            },
            kv_event_strict_recovery: true,
            kv_aware_completion_history: history,
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = history_context(config);
        let policy = ctx.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let slots = kv.slot_manager().unwrap();
        let target = crate::kv_index::RoutableTarget {
            instance_id: worker.clone().into(),
            dp_rank: 0,
        };
        // The saved mapping supplies discovery; both cold and history-warmed
        // requests must reserve their full input through the actual HTTP caller.
        // The later worker has no discovery endpoints.
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/v1/completions",
                axum::routing::post({
                    let (slots, target) = (slots.clone(), target.clone());
                    move || {
                        assert_eq!(slots.sample(&target), prefill_sample(9));
                        async { Json(json!({"choices": [{"text": "generated"}]})) }
                    }
                }),
            );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
        assert_eq!(router.kv_aware_completion_history, history && !managed);
        let reconcile = router.kv_reconcile_handle.as_ref().unwrap().abort_handle();
        let manager = managed.then(|| {
            let manager = RouterManager::new(
                ctx.router_config.clone(),
                ctx.client.clone(),
                ctx.worker_registry.clone(),
                ctx.policy_registry.clone(),
            );
            manager.register_router(RouterId::new("http-regular".into()), router.clone());
            manager
        });
        if let Some(manager) = &manager {
            let registration: WorkerConfigRequest = serde_json::from_value(json!({
                "url": worker, "model_id": "future-model", "labels": {"policy": "kv_aware"}
            }))
            .unwrap();
            manager.add_worker(registration.clone()).await.unwrap();
            let mut other = registration;
            other.url = format!("{worker}/other");
            other.model_id = Some("other-model".into());
            manager.add_worker(other).await.unwrap();
        } else {
            router.add_worker(&worker).await.unwrap();
        }
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        let provider = supervisor.match_provider_for_worker(&worker).unwrap();
        publisher.bootstrap(topic).await;
        let store = full_store(&[1; 8], 8, None);
        let mut pool_store = full_store(&[77; 8], 8, None);
        pool_store.ownership = Some("pool".into());
        let payload = event_payload(
            1.0,
            &[
                KVEvent::BlockStored(store.clone()),
                KVEvent::BlockStored(pool_store),
            ],
            Some(0),
        );
        let lookup = || provider.matches(&[1; 9], 8, None, 0);
        publisher.send(topic, 0, &payload);
        wait_for_kv(|| !lookup().is_empty()).await;
        let hits = lookup();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].target.instance_id.as_ref(), worker);
        assert_eq!(hits[0].segments, [(0, 1)]);
        // The device hit proves the same batch containing the pool-owned page
        // was consumed. The extra token leaves a full block eligible to match.
        assert!(provider.matches(&[77; 9], 8, None, 0).is_empty());

        let prompts = [vec![1; 9]];
        let remaining = |policy: &Arc<dyn LoadBalancingPolicy>, worker: &dyn Worker| {
            kv_aware_ops(policy.as_ref())
                .unwrap()
                .estimate_prefill_work(
                    &[(worker, &prompts, true)],
                    &mut crate::policies::PromptHashes::new(),
                )[0]
            .new_prefill_tokens
        };
        if !history {
            let old = router.worker_registry.get_by_url(&worker).unwrap();
            assert_eq!(remaining(&policy, old.as_ref()), 1);
            let registration = supervisor.worker_registration_for_worker(&worker).unwrap();
            let info = registration.info.unwrap();
            // Keep the publisher alive while replacing only the local Worker.
            router.worker_registry.remove_by_url(&worker).unwrap();
            let replacement: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(worker.clone(), WorkerType::Regular));
            router.worker_registry.register(replacement.clone());
            Router::attach_kv_provider(&ctx.policy_registry, &replacement, None, None, history);
            assert!(!lookup().is_empty());
            assert_eq!(remaining(&policy, replacement.as_ref()), 9);
            router.register_kv_target(&replacement, Some(&info));
            assert_eq!(remaining(&policy, replacement.as_ref()), 1);
        } else if let Some(manager) = &manager {
            let target = router.available_workers(Some("future-model"));
            let other = router.available_workers(Some("other-model"));
            assert_eq!(target.len(), 1);
            assert_eq!(other.len(), 1);
            assert_eq!(target[0].url(), worker);
            assert_ne!(target[0].url(), other[0].url());
            let model = ctx.policy_registry.get_policy_or_default("future-model");
            let default = ctx.policy_registry.get_default_policy();
            assert!(!Arc::ptr_eq(&model, &default));
            for policy in [&model, &default] {
                assert_eq!(remaining(policy, target[0].as_ref()), 1);
                assert_eq!(remaining(policy, other[0].as_ref()), 9);
            }
            assert_eq!(
                Arc::weak_count(&target[0]),
                0,
                "IGW keeps ordinary cache credit without a history witness"
            );
            let removed = event_payload(2.0, &[gpu_remove(Some(0), store.block_hashes)], Some(0));
            publisher.send(topic, 1, &removed);
            wait_for_kv(|| lookup().is_empty()).await;
            for policy in [&model, &default] {
                assert_eq!(remaining(policy, target[0].as_ref()), 9);
            }
            publisher.send(topic, 2, &payload);
            wait_for_kv(|| !lookup().is_empty()).await;
            manager.remove_worker_from_registry(&worker).unwrap();
            assert!(supervisor.match_provider_for_worker(&worker).is_none());
            assert!(lookup().is_empty());
            assert!(router.available_workers(Some("future-model")).is_empty());
            assert_eq!(router.available_workers(Some("other-model")).len(), 1);
            for policy in [&model, &default] {
                assert_eq!(remaining(policy, target[0].as_ref()), 9);
            }
        } else {
            let req: CompletionRequest =
                serde_json::from_value(json!({"model":"future-model","prompt":vec![77;9]}))
                    .unwrap();
            let registered = router.worker_registry.get_by_url(&worker).unwrap();
            assert_eq!(Arc::weak_count(&registered), 1);
            let prefix = || kv.observed_completion_prefix(registered.as_ref(), &[77; 9]);
            let dispatch = async |expected| {
                assert_eq!(prefix(), 0);
                let response = router.route_completion(None, &req, None).await;
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), usize::MAX).await.unwrap();
                assert_eq!(prefix(), expected);
                assert_eq!(slots.sample(&target), LoadSample::default());
            };
            dispatch(8).await;
            {
                let _guard = router.kv_membership.lock();
                Router::publish_kv_changes(
                    supervisor,
                    &ctx.worker_registry,
                    &ctx.policy_registry,
                    router.kv_aware_completion_history,
                    |url| url == worker,
                );
            }
            dispatch(8).await;
            // A retired source cannot contribute or learn while its HTTP worker remains live.
            supervisor.on_worker_removed(&worker);
            assert!(supervisor.match_provider_for_worker(&worker).is_none());
            assert!(lookup().is_empty());
            assert!(Arc::ptr_eq(
                &router.worker_registry.get_by_url(&worker).unwrap(),
                &registered
            ));
            dispatch(0).await;

            // Reinstall the source to isolate registration across transports.
            let info = supervisor.on_worker_added(&worker).await.unwrap();
            assert!(info.cache_key.is_some());
            assert!(supervisor.match_provider_for_worker(&worker).is_some());
            router.worker_registry.remove_by_url(&worker).unwrap();
            let grpc: Arc<dyn Worker> = Arc::new(BasicWorker::with_connection_mode(
                worker.clone(),
                WorkerType::Regular,
                crate::core::ConnectionMode::Grpc,
            ));
            router.worker_registry.register(grpc.clone());
            assert!(!Arc::ptr_eq(&registered, &grpc));
            let degraded = WorkerKvInfo {
                instance_id: "degraded-worker".into(),
                cache_key: None,
                ..info.clone()
            };
            for (discovery, target) in [
                (None, worker.as_str()),
                (Some(&degraded), degraded.instance_id.as_str()),
            ] {
                Router::attach_kv_provider(&ctx.policy_registry, &grpc, None, discovery, history);
                assert_eq!(Arc::weak_count(&grpc), 0, "{target}");
                let candidates = std::slice::from_ref(&grpc);
                let history = kv.capture_history_registrations(candidates, "future-model");
                let (receipt, _, observation, _) = select_with_kv_observation_and_history(
                    kv,
                    candidates,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::Shared(Some(&[77; 9])),
                        ..NO_KV_INPUT
                    },
                    SelectionIdentity::default(),
                    &[],
                    Some(&history),
                )
                .unwrap();
                assert!(observation.is_none(), "{target}");
                assert_eq!(receipt.new_prefill_tokens, 9, "{target}");
                // The HTTP origin remains the local load key even with a different publisher.
                assert_eq!(
                    receipt.decision.target.instance_id.as_ref(),
                    worker.as_str()
                );
                drop(RequestLoadGuard::from_selection(
                    grpc.clone(),
                    Some((receipt, None)),
                    true,
                ));
                assert_history_idle(kv, candidates);
            }
            router.register_kv_target(&grpc, Some(&info));
            // The verified gRPC registration replaces the HTTP witness.
            assert_eq!(Arc::weak_count(&grpc), 1);
            assert_eq!(Arc::weak_count(&registered), 0);
        }
        supervisor.shutdown();
        task.abort();
        drop(manager);
        drop(router);
        wait_for_kv(|| reconcile.is_finished()).await;
    }

    #[test]
    fn regular_worker_removal_clears_both_policy_bindings() {
        use crate::kv_index::source::test_support::full_binding;
        use crate::kv_index::{CacheKey, RoutableTarget};

        let router = create_test_kv_router();
        let workers: [Arc<dyn Worker>; 2] = ["http://one", "http://two"].map(|url| {
            Arc::new(
                BasicWorker::new(url.into(), WorkerType::Regular)
                    .with_labels(HashMap::from([("model_id".into(), "m".into())])),
            ) as Arc<dyn Worker>
        });
        for worker in &workers {
            router.worker_registry.register(worker.clone());
            router
                .policy_registry
                .on_worker_added("m", Some("kv_aware"));
        }
        let model = router.policy_registry.get_policy("m").unwrap();
        let default = router.policy_registry.get_default_policy();
        assert!(!Arc::ptr_eq(&default, &model));
        let worker = workers[0].as_ref();
        let target = RoutableTarget {
            instance_id: "cached-source".into(),
            dp_rank: 0,
        };
        let policies = [
            kv_aware_policy(default.as_ref()).unwrap(),
            kv_aware_policy(model.as_ref()).unwrap(),
        ];
        for policy in policies {
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: "m".into(),
                    block_size: 4,
                },
                Arc::new(full_binding(target.clone(), 4)),
            );
            assert_eq!(policy.target_for_worker(worker), target);
        }
        router.remove_worker(worker.url());
        assert_eq!(router.worker_registry.get_by_model_fast("m").len(), 1);
        for policy in policies {
            assert_eq!(
                policy.target_for_worker(worker).instance_id.as_ref(),
                worker.url()
            );
        }
    }

    #[test]
    fn inferred_adapter_requires_a_complete_pool_of_base_model_names() {
        let worker = |url: &str, model: &str, aliases: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorker::new(url.into(), WorkerType::Regular).with_labels(HashMap::from([
                    ("model_id".into(), model.into()),
                    ("served_model_aliases".into(), aliases.into()),
                ])),
            )
        };
        let base = worker("http://known", "base", "alias");
        let unknown = worker("http://unknown", "unknown", "");
        let workers = [base.clone(), unknown];
        assert_eq!(inferred_lora_name(&workers, "other"), None);
        assert_eq!(
            inferred_lora_name(std::slice::from_ref(&base), "alias"),
            None
        );
        assert_eq!(inferred_lora_name(&[base], "adapter"), Some("adapter"));
        let mut router = create_test_kv_router();
        let (supervisor, _) =
            crate::kv_index::KvIndexSupervisor::new_http_full_attention(Client::new());
        router.kv_index_supervisor = Some(Arc::new(supervisor));
        assert_eq!(
            router.kv_placement_eligibility(&workers, Some("alias"), None, false),
            Some(vec![true, false])
        );
        assert_eq!(
            router.kv_placement_eligibility(&workers, Some("other"), None, false),
            Some(vec![false, false])
        );
    }

    #[tokio::test]
    async fn sequential_pinned_adds_keep_warm_siblings_and_remove_exactly_one_rank() {
        check_pinned_adds(AddOrder::Sequential).await;
    }

    #[tokio::test]
    async fn concurrent_pinned_adds_share_the_winning_registration() {
        check_pinned_adds(AddOrder::Concurrent).await;
    }

    #[tokio::test]
    async fn pinned_add_rediscovers_after_last_sibling_removed_during_labels() {
        check_pinned_adds(AddOrder::Replace).await;
    }

    #[tokio::test]
    async fn second_rank_restores_load_only_sibling_after_a_failed_probe() {
        check_pinned_adds(AddOrder::Retry).await;
    }

    #[tokio::test]
    async fn removed_registration_rejects_late_probe_and_allows_retry() {
        check_pinned_adds(AddOrder::RemoveDuringRetry).await;
    }

    #[tokio::test]
    async fn single_worker_recovers_from_first_source_503_without_another_add() {
        check_pinned_adds(AddOrder::BackgroundRetry).await;
    }

    enum AddOrder {
        BackgroundRetry,
        Sequential,
        Concurrent,
        Replace,
        Retry,
        RemoveDuringRetry,
    }

    async fn check_pinned_adds(order: AddOrder) {
        let interrupted = matches!(order, AddOrder::RemoveDuringRetry);
        let background = matches!(order, AddOrder::BackgroundRetry);
        let retry = interrupted || matches!(order, AddOrder::Retry);
        let concurrent = matches!(order, AddOrder::Concurrent);
        let replace = matches!(order, AddOrder::Replace);
        use crate::kv_index::source::test_support::{event_payload, full_store};
        use crate::kv_index::KVEvent;
        use axum::{routing::get, Json};
        use serde_json::json;

        let publishers = [NativePublisher::new(), NativePublisher::new()];
        let topic = "kv/slots";
        let endpoints = |pair: &[NativePublisher; 2]| {
            let mut sources = pair[0].sources(0, topic);
            sources["1"] = pair[1].sources(1, topic)["1"].take();
            sources
        };
        let sources = endpoints(&publishers);
        // Isolate the retired subscriber's pending replay from the new one.
        let retired = replace.then(|| [NativePublisher::new(), NativePublisher::new()]);
        let original = retired.as_ref().map(endpoints);
        let first = Arc::new(std::sync::atomic::AtomicBool::new(replace));
        let mut layout = plain_native_layout("router-dense", 0, 8, topic);
        layout["ranks"]
            .as_array_mut()
            .unwrap()
            .push(plain_native_layout("router-dense", 1, 8, topic)["ranks"][0].take());
        let fail_once = Arc::new(std::sync::atomic::AtomicBool::new(retry || background));
        let labels = Arc::new(tokio::sync::Notify::new());
        let resume = Arc::new(tokio::sync::Notify::new());
        let gates = (labels.clone(), resume.clone());
        let probe_gates = gates.clone();
        let pause = Arc::new(std::sync::atomic::AtomicBool::new(interrupted));
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(move |headers: axum::http::HeaderMap| async move {
                    if replace
                        && headers
                            .get("x-data-parallel-rank")
                            .is_some_and(|h| h == "1")
                    {
                        gates.0.notify_one();
                        gates.1.notified().await;
                    }
                    Json(json!({"data":[]}))
                }),
            )
            .route("/health", get(|| async { "ok" }))
            .route(
                "/get_server_info",
                get(|| async {
                    Json(json!({
                        "model_id": "router-dense", "instance_id": "shared", "kv_block_size": 8
                    }))
                }),
            )
            .route(
                "/kv_event_sources",
                get(move || async move {
                    if first.swap(false, std::sync::atomic::Ordering::Relaxed) {
                        return Json(original.unwrap()).into_response();
                    }
                    if fail_once.swap(false, std::sync::atomic::Ordering::Relaxed) {
                        return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    if pause.swap(false, std::sync::atomic::Ordering::Relaxed) {
                        probe_gates.0.notify_one();
                        probe_gates.1.notified().await;
                    }
                    Json(sources).into_response()
                }),
            )
            .route(
                "/kv_routing_capabilities",
                get(move || async move { Json(layout) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = crate::config::RouterConfig {
            intra_node_data_parallel_size: 2,
            policy: crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = Router::new(vec![], &ctx).await.unwrap();
        let zero = format!("{base}@0");
        let one = format!("{base}@1");
        if concurrent {
            let (a, b) = tokio::join!(router.add_worker(&zero), router.add_worker(&one));
            a.unwrap();
            b.unwrap();
        } else if !replace {
            router.add_worker(&zero).await.unwrap();
        }
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        if replace || interrupted {
            let remove = async {
                tokio::time::timeout(std::time::Duration::from_secs(5), labels.notified())
                    .await
                    .unwrap();
                router.remove_worker(&zero);
                assert!(supervisor.match_provider_for_worker(&base).is_none());
                resume.notify_one();
            };
            let target = if interrupted { &one } else { &base };
            let (add, ()) = tokio::join!(router.add_worker(target), remove);
            if interrupted {
                assert!(add.unwrap_err().contains("removed during discovery"));
                assert!(router.get_worker_urls().is_empty());
            } else {
                add.unwrap();
            }
        }
        if background {
            assert!(supervisor.match_provider_for_worker(&base).is_none());
            // Only the router's periodic refresh can make progress.
            wait_for_kv(|| supervisor.match_provider_for_worker(&base).is_some()).await;
        }
        if retry {
            assert!(supervisor.match_provider_for_worker(&base).is_none());
            let stale = supervisor.worker_registrations();
            router.add_worker(&one).await.unwrap();
            if !interrupted {
                assert!(stale[&base].provider.is_none());
                let _guard = router.kv_membership.lock();
                Router::publish_kv_changes(
                    supervisor,
                    &ctx.worker_registry,
                    &ctx.policy_registry,
                    router.kv_aware_completion_history,
                    |url| stale.contains_key(url),
                );
            }
        }
        let provider = supervisor.match_provider_for_worker(&base).unwrap();
        for (rank, publisher) in publishers.iter().enumerate() {
            publisher.bootstrap(topic).await;
            let token = rank as u32 + 1;
            let store = full_store(&[token; 8], 8, None);
            let warm = event_payload(1.0, &[KVEvent::BlockStored(store)], Some(rank as u32));
            publisher.send(topic, 0, &warm);
            wait_for_kv(|| {
                !provider
                    .matches(&[token; 9], 8, None, rank as u32)
                    .is_empty()
            })
            .await;
        }
        if matches!(order, AddOrder::Sequential) {
            router.add_worker(&one).await.unwrap();
        }
        let policy = ctx.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let check = |url: &str, token| {
            let worker = ctx.worker_registry.get_by_url(url).unwrap();
            let receipt = kv
                .select_worker_with_receipt(
                    std::slice::from_ref(&worker),
                    Some(&[token; 9]),
                    None,
                    None,
                    None,
                    &[],
                )
                .unwrap();
            assert_eq!(receipt.new_prefill_tokens, 1);
            receipt.slot.unwrap().release();
            worker.decrement_load();
        };
        if background {
            check(&zero, 1);
            router.remove_worker(&zero);
            assert!(supervisor.match_provider_for_worker(&base).is_none());
            server.abort();
            return;
        }
        if !replace && !interrupted {
            check(&zero, 1);
            check(&one, 2);
            router.remove_worker(&zero);
        }
        assert!(ctx.worker_registry.get_by_url(&zero).is_none());
        check(&one, 2);
        let old = ctx.worker_registry.get_by_url(&one).unwrap();
        router.add_worker(&zero).await.unwrap();
        check(&zero, 1);
        // Delayed removal cleanup must leave a replacement at the same URL bound.
        router.remove_worker(&one);
        router.add_worker(&one).await.unwrap();
        router.remove_kv_workers(&[old]);
        check(&one, 2);
        router.remove_worker(&base);
        assert!(router.get_worker_urls().is_empty());
        assert!(supervisor.match_provider_for_worker(&base).is_none());
        server.abort();
    }

    #[tokio::test]
    async fn discovered_http_sources_use_full_attention_admission_through_router_startup_and_add() {
        use crate::config::{PolicyConfig, RouterConfig};
        use crate::kv_index::source::test_support::{event_payload, full_store};
        use crate::kv_index::{BlockRemoved, KVEvent, StorageTier};
        use axum::{routing::get, Json};
        use serde_json::json;

        let topic = "kv/router";
        for (empty_start, pinned) in [(false, false), (true, false), (false, true), (true, true)] {
            let publisher = NativePublisher::new();
            let sources = publisher.sources(3, topic);
            let layout = plain_native_layout("router-dense", 3, 8, topic);
            let requests = Arc::new(Mutex::new(Vec::new()));
            let metadata_requests = requests.clone();
            let app = axum::Router::new()
                .route("/health", get(|| async { "ok" }))
                .route(
                    "/v1/completions",
                    axum::routing::post(|headers: HeaderMap| async move {
                        assert_eq!(headers["X-data-parallel-rank"], "0");
                        Json(json!({"choices": []}))
                    }),
                )
                .fallback(get(move |request: Request| {
                    let (sources, layout, requests) =
                        (sources.clone(), layout.clone(), metadata_requests.clone());
                    async move {
                        let authorization = request
                            .headers()
                            .get("authorization")
                            .and_then(|value| value.to_str().ok());
                        let path = request.uri().path();
                        requests
                            .lock()
                            .push((path.to_owned(), authorization.map(str::to_owned)));
                        if authorization != Some("Bearer backend-key") {
                            return StatusCode::UNAUTHORIZED.into_response();
                        }
                        match path {
                            "/get_server_info" => Json(json!({
                                "model_id": "router-dense", "instance_id": "router-source",
                                "kv_block_size": 8
                            }))
                            .into_response(),
                            "/metrics" if pinned => r#"vllm:cache_config_info{engine="3",prefix_caching_hash_algo="sha256_cbor"} 1"#.into_response(),
                            "/kv_event_sources" => Json(sources).into_response(),
                            "/kv_routing_capabilities" => Json(layout).into_response(),
                            _ => StatusCode::NOT_FOUND.into_response(),
                        }
                    }
                }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker = format!("http://{}", listener.local_addr().unwrap());
            let http_task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let config = RouterConfig {
                intra_node_data_parallel_size: if pinned { 2 } else { 1 },
                api_key: Some("backend-key".to_owned()),
                mooncake_store_events: Some("tcp://127.0.0.1:5556".into()),
                policy: PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                },
                worker_startup_timeout_secs: 5,
                worker_startup_check_interval_secs: 1,
                ..Default::default()
            };
            let ctx = Arc::new(
                crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
            );
            let configured = if pinned {
                format!("{worker}@0")
            } else {
                worker.clone()
            };
            let urls = if empty_start {
                vec![]
            } else {
                vec![configured.clone()]
            };
            let router = Router::new(urls, &ctx).await.unwrap();
            if empty_start {
                router.add_worker(&configured).await.unwrap();
            }
            if pinned {
                let slot = ctx.worker_registry.get_by_url(&configured).unwrap();
                assert_eq!(slot.dp_rank(), Some(0));
                let policy = ctx.policy_registry.get_default_policy();
                assert_eq!(
                    kv_aware_policy(policy.as_ref())
                        .unwrap()
                        .target_for_worker(slot.as_ref())
                        .dp_rank,
                    0
                );
            }
            let supervisor = router.kv_index_supervisor.as_ref().unwrap();
            assert_eq!(supervisor.mooncake_endpoint(), Some("tcp://127.0.0.1:5556"));
            let provider = supervisor.match_provider_for_worker(&worker).unwrap();
            {
                let requests = requests.lock();
                assert!(requests.iter().all(|(_, authorization)| {
                    authorization.as_deref() == Some("Bearer backend-key")
                }));
                for path in [
                    "/get_server_info",
                    "/kv_event_sources",
                    "/kv_routing_capabilities",
                    "/v1/models",
                ] {
                    assert!(
                        requests.iter().any(|(actual, _)| actual == path),
                        "missing authenticated {path}: {requests:?}"
                    );
                }
            }
            publisher.bootstrap(topic).await;
            let mut store = full_store(&[1; 8], 8, None);
            store.medium = Some("CPU".into());
            let warm = event_payload(1.0, &[KVEvent::BlockStored(store.clone())], Some(3));
            let lookup = |token| provider.matches(&[token; 9], 8, None, 3);
            let check_hit = |token| {
                let hits = lookup(token);
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].target.instance_id.as_ref(), "router-source");
                assert_eq!(hits[0].target.dp_rank, 3);
                assert_eq!(hits[0].tier, StorageTier::HostPinned);
                assert_eq!(hits[0].segments, [(0, 1)]);
            };
            publisher.send(topic, 0, &warm);
            wait_for_kv(|| !lookup(1).is_empty()).await;
            check_hit(1);

            if pinned {
                assert_eq!(provider.index_rank(0), Some(3));
                // The KV lookup uses publisher rank 3, but the worker serves local rank 0.
                let request: CompletionRequest = serde_json::from_value(json!({
                    "model": "router-dense", "prompt": vec![1; 9]
                }))
                .unwrap();
                let response = router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
            }

            if empty_start {
                let removed = KVEvent::BlockRemoved(BlockRemoved {
                    block_hashes: store.block_hashes,
                    medium: Some("CPU".into()),
                    group_idx: Some(0),
                    locality: None,
                    ownership: None,
                });
                let remove = event_payload(2.0, &[removed], Some(3));
                let mut new = full_store(&[3; 8], 8, None);
                new.medium = Some("CPU".into());
                let fresh = event_payload(3.0, &[KVEvent::BlockStored(new)], Some(3));
                publisher.send(topic, 2, &fresh);
                let request = publisher.replay_request(1).await;
                assert!(lookup(1).is_empty(), "gap must hide the source");
                publisher.reply(&request, topic, &[(1, &remove), (2, &fresh)]);
                wait_for_kv(|| !lookup(3).is_empty()).await;
                check_hit(3);
                assert!(lookup(1).is_empty());
            } else {
                let mut bad = full_store(&[2; 8], 8, None);
                bad.group_idx = Some(1);
                let invalid = event_payload(2.0, &[KVEvent::BlockStored(bad)], Some(3));
                publisher.send(topic, 1, &invalid);
                wait_for_kv(|| lookup(1).is_empty()).await;
                assert!(lookup(2).is_empty());
            }
            supervisor.shutdown();
            if let Some(task) = &router._load_monitor_handle {
                task.abort();
            }
            http_task.abort();
        }
    }

    #[tokio::test]
    async fn completion_cancelled_worker_preparation_never_dispatches() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let (started, mut preparing) = tokio::sync::mpsc::unbounded_channel();
        let (finished, mut prepared) = tokio::sync::mpsc::unbounded_channel();
        let (release, held) = tokio::sync::oneshot::channel();
        let held = Arc::new(Mutex::new(Some(held)));
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        let app = axum::Router::new()
            .route(
                "/v1/completions/render",
                axum::routing::post(move || {
                    let held = held.lock().take().unwrap();
                    let (started, finished) = (started.clone(), finished.clone());
                    async move {
                        // The Worker job can outlive its cancelled HTTP connection.
                        tokio::spawn(async move {
                            started.send(()).unwrap();
                            held.await.unwrap();
                            finished.send(()).unwrap();
                            Json(serde_json::json!([{"token_ids":[1,2],"features":null}]))
                        })
                        .await
                        .unwrap()
                    }
                }),
            )
            .route(
                "/v1/completions",
                axum::routing::post(move || {
                    seen.fetch_add(1, Ordering::Relaxed);
                    async { Json(serde_json::json!({"choices":[]})) }
                }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let router = create_test_kv_router();
        router.worker_registry.register(worker.clone());
        let router = Arc::new(router);
        let dispatch = tokio::spawn({
            let router = router.clone();
            async move {
                let raw = bytes::Bytes::from_static(b"{\"prompt\":\"hello\"}");
                router
                    .route_completion_raw(
                        None,
                        Arc::new(serde_json::from_slice(&raw).unwrap()),
                        raw,
                        None,
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), preparing.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(worker.load(), 0, "preparation precedes reservation");
        let health = tokio::time::timeout(
            Duration::from_secs(5),
            router.health(Request::new(Body::empty())),
        )
        .await
        .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        dispatch.abort();
        assert!(dispatch.await.unwrap_err().is_cancelled());
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), prepared.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            0,
            "cancelled preparation cannot dispatch later"
        );
        assert_eq!(worker.load(), 0);
        server.abort();
    }

    #[tokio::test]
    async fn completion_worker_errors_preserve_raw_and_release_only_current_load() {
        let mut fixture = completion_response_fixture().await;
        let policy = fixture.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let manager = kv.slot_manager().unwrap();
        let target = kv.target_for_worker(fixture.worker.as_ref());
        manager.begin_prefill(&target, 7);
        fixture.worker.increment_load();
        for (case, raw, status, tokens) in [
            (
                "invalid_ids",
                b" {\"prompt\":[-1]} ".as_slice(),
                StatusCode::BAD_REQUEST,
                0,
            ),
            (
                "invalid_worker_options",
                b"{\"prompt\":[1,2],\"add_special_tokens\":\"invalid\"}".as_slice(),
                StatusCode::BAD_REQUEST,
                2,
            ),
            (
                "preparation_unavailable",
                b"{\"prompt\":\"hello\"}".as_slice(),
                StatusCode::SERVICE_UNAVAILABLE,
                0,
            ),
        ] {
            let raw = bytes::Bytes::from_static(raw);
            let dispatch = tokio::spawn({
                let (router, raw) = (fixture.router.clone(), raw.clone());
                async move {
                    router
                        .route_completion_raw(
                            None,
                            Arc::new(serde_json::from_slice(&raw).unwrap()),
                            raw,
                            None,
                        )
                        .await
                }
            });
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
                    .await
                    .unwrap()
                    .unwrap(),
                raw,
                "{case}"
            );
            assert_eq!(fixture.worker.load(), 2, "{case}");
            assert_eq!(
                manager.sample(&target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 7 + tokens,
                    active_requests: 2
                },
                "{case}"
            );
            fixture
                .responses
                .send((status, "worker validation or service error").into_response())
                .unwrap();
            let response = tokio::time::timeout(Duration::from_secs(5), dispatch)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(response.status(), status, "{case}");
            assert_eq!(
                to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                "worker validation or service error",
                "{case}"
            );
            assert_eq!(fixture.worker.load(), 1, "{case}");
            assert_eq!(
                manager.sample(&target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 7,
                    active_requests: 1
                },
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn completion_retry_reselects_another_worker_and_preserves_active_request() {
        let mut router = create_test_kv_router();
        router.kv_aware_completion_history = true;
        router.retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 0,
            max_backoff_ms: 0,
            jitter_factor: 0.0,
            ..Default::default()
        };
        let mut servers = Vec::new();
        for _ in 0..2 {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                format!("http://{}", listener.local_addr().unwrap()),
                WorkerType::Regular,
            ));
            router.worker_registry.register(worker.clone());
            let (captured, requests) = tokio::sync::mpsc::unbounded_channel();
            let preparations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let prepare = preparations.clone();
            let app = axum::Router::new()
                .route(
                    "/v1/completions/render",
                    axum::routing::post(move || {
                        prepare.fetch_add(1, Ordering::Relaxed);
                        async { Json(serde_json::json!([{"token_ids":[1,3,4],"features":null}])) }
                    }),
                )
                .route(
                    "/v1/completions",
                    axum::routing::post(move |body: bytes::Bytes| {
                        let (reply, response) = tokio::sync::oneshot::channel::<Response>();
                        captured.send((body, reply)).unwrap();
                        async move { response.await.unwrap() }
                    }),
                );
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            servers.push((worker, requests, preparations, server));
        }
        let (first, mut first_requests, first_preparations, first_server) = servers.remove(0);
        let (second, mut second_requests, second_preparations, second_server) = servers.remove(0);
        second.set_healthy(false);
        let policy = router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let manager = kv.slot_manager().unwrap();
        let first_target = kv.target_for_worker(first.as_ref());
        let second_target = kv.target_for_worker(second.as_ref());
        for (worker, target) in [(&first, &first_target), (&second, &second_target)] {
            register_history_target(kv, worker, target.clone(), "qwen3", 2);
        }
        let router = Arc::new(router);
        let dispatch = |raw: bytes::Bytes| {
            let router = router.clone();
            tokio::spawn(async move {
                let request = Arc::new(serde_json::from_slice(&raw).unwrap());
                let response = router.route_completion_raw(None, request, raw, None).await;
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), usize::MAX).await.unwrap();
            })
        };
        // Keep a real request active on A throughout the foreground request's retry.
        let background = dispatch(bytes::Bytes::from_static(
            b"{\"model\":\"qwen3\",\"prompt\":[1,2]}",
        ));
        let (_, background_reply) =
            tokio::time::timeout(Duration::from_secs(5), first_requests.recv())
                .await
                .unwrap()
                .unwrap();
        assert_eq!(first.load(), 1);
        assert_eq!(
            manager.sample(&first_target),
            crate::policies::LoadSample {
                active_prefill_tokens: 2,
                active_requests: 1,
            }
        );
        manager.begin_prefill(&second_target, 64);
        second.increment_load();
        let second_background = RequestLoadGuard::new(
            Some(second.clone()),
            Some(KvRequestSlot::new(
                manager.clone(),
                second_target.clone(),
                64,
                None,
            )),
        );
        second.set_healthy(true);
        let raw =
            bytes::Bytes::from_static(b" { \"model\":\"qwen3\", \"prompt\":\"hello world\" }\n");
        let foreground = dispatch(raw.clone());
        let (body, reply) = tokio::time::timeout(Duration::from_secs(5), first_requests.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body, raw);
        assert_eq!(first.load(), 2);
        assert_eq!(
            manager.sample(&first_target),
            crate::policies::LoadSample {
                active_prefill_tokens: 5,
                active_requests: 2,
            }
        );
        drop(second_background);
        first.set_healthy(false);
        reply
            .send(StatusCode::INTERNAL_SERVER_ERROR.into_response())
            .unwrap();
        let (body, reply) = tokio::time::timeout(Duration::from_secs(5), second_requests.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body, raw);
        assert_eq!((first.load(), second.load()), (1, 1));
        assert_eq!(
            manager.sample(&first_target),
            crate::policies::LoadSample {
                active_prefill_tokens: 2,
                active_requests: 1,
            }
        );
        assert_eq!(
            manager.sample(&second_target),
            crate::policies::LoadSample {
                active_prefill_tokens: 3,
                active_requests: 1,
            }
        );
        reply
            .send(Json(serde_json::json!({"choices":[{"text":"ok"}]})).into_response())
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), foreground)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                first_preparations.load(Ordering::Relaxed),
                second_preparations.load(Ordering::Relaxed),
            ),
            (1, 1),
            "prepare each target once across retries"
        );
        assert_eq!((first.load(), second.load()), (1, 0));
        // A returned 500 and the outstanding request has not seen headers.
        // Only the successful attempt on B learned a complete two-token block.
        assert_eq!(kv.observed_completion_prefix(first.as_ref(), &[1, 3, 4]), 0);
        assert_eq!(
            kv.observed_completion_prefix(second.as_ref(), &[1, 3, 4]),
            2
        );
        assert_eq!(
            manager.sample(&first_target),
            crate::policies::LoadSample {
                active_prefill_tokens: 2,
                active_requests: 1,
            }
        );
        assert_eq!(
            manager.sample(&second_target),
            crate::policies::LoadSample::default()
        );
        background_reply
            .send(Json(serde_json::json!({"choices":[]})).into_response())
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), background)
            .await
            .unwrap()
            .unwrap();
        assert_eq!((first.load(), second.load()), (0, 0));
        assert_eq!(
            manager.sample(&first_target),
            crate::policies::LoadSample::default()
        );
        assert_eq!(
            manager.sample(&second_target),
            crate::policies::LoadSample::default()
        );
        first_server.abort();
        second_server.abort();
    }

    #[tokio::test]
    async fn load_only_worker_serves_alias_after_one_model_list_request() {
        use axum::routing::{get, post};
        use serde_json::json;
        use std::sync::atomic::AtomicUsize;

        let publisher = NativePublisher::new();
        let sources = publisher.sources(0, "kv/load-only-alias");
        let model_requests = Arc::new(AtomicUsize::new(0));
        let requests = model_requests.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/get_server_info", get(|| async {
                Json(json!({"model_id": "mock-model", "kv_block_size": 16}))
            }))
            .route("/kv_event_sources", get(move || {
                let sources = sources.clone();
                async move { Json(sources) }
            }))
            .route("/metrics", get(|| async {
                "vllm:cache_config_info{engine=\"0\",prefix_caching_hash_algo=\"sha256\"} 1.0\n"
            }))
            .route("/v1/models", get(move || {
                requests.fetch_add(1, Ordering::Relaxed);
                async { Json(json!({"data":[{"id":"mock-model"},{"id":"mock-alias"},{"id":"adapter","parent":"mock-model"}]})) }
            }))
            .route("/v1/completions", post(|Json(body): Json<serde_json::Value>| async move {
                assert_eq!(body["model"], "mock-alias");
                Json(json!({"choices":[]}))
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            worker_startup_timeout_secs: 5,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = Router::new(vec![url.clone()], &ctx).await.unwrap();
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        assert!(supervisor.match_provider_for_worker(&url).is_none());
        let registered = ctx.worker_registry.get_by_url(&url).unwrap();
        let serves =
            |name| crate::kv_index::discovery::worker_serves_base_model(registered.as_ref(), name);
        assert!(serves("mock-alias"));
        assert!(!serves("adapter"));

        let raw =
            bytes::Bytes::from_static(br#"{"model":"mock-alias","prompt":[1,2,3],"max_tokens":1}"#);
        let request = Arc::new(serde_json::from_slice(&raw).unwrap());
        let response = router.route_completion_raw(None, request, raw, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(model_requests.load(Ordering::Relaxed), 1);
        server.abort();
    }

    #[tokio::test]
    async fn completion_registered_source_credits_prepared_alias_and_preserves_raw() {
        use crate::kv_index::source::test_support::{event_payload, full_store};
        use crate::kv_index::KVEvent;
        const SERVED_ALIAS: &str = "other-alias";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new(
                format!("http://{}", listener.local_addr().unwrap()),
                WorkerType::Regular,
            )
            .with_labels(HashMap::from([(
                "served_model_aliases".into(),
                SERVED_ALIAS.into(),
            )])),
        );
        let mut router = create_test_kv_router();
        router.worker_registry.register(worker.clone());
        let policy = router.policy_registry.get_default_policy();
        let kv = policy
            .as_any()
            .downcast_ref::<crate::policies::KvAwarePolicy>()
            .unwrap();
        let manager = kv.slot_manager().unwrap();
        let target = kv.target_for_worker(worker.as_ref());
        let publisher = NativePublisher::new();
        let topic = "kv/completion-alias";
        let sources = publisher.sources(0, topic);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let bodies = captured.clone();
        let (inflight_manager, inflight_target, inflight_worker) =
            (manager.clone(), target.clone(), worker.clone());
        let preparations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let prepare = preparations.clone();
        let source_url = worker.url().to_owned();
        let app = axum::Router::new()
            .route("/v1/completions/render", axum::routing::post(move || {
                prepare.fetch_add(1, Ordering::Relaxed);
                async move {
                    Json(serde_json::json!([{"token_ids":[1,3,4,3,4,3,4,3,4],"features":null}]))
                }
            }))
            .route("/get_server_info", axum::routing::get(move || {
                let source_url = source_url.clone();
                async move { Json(serde_json::json!({"model_id":"qwen3","instance_id":source_url,"kv_block_size":4})) }
            }))
            .route("/v1/models", axum::routing::get(|| async {
                Json(serde_json::json!({"data":[{"id":SERVED_ALIAS,"parent":null}]}))
            }))
            .route("/kv_event_sources", axum::routing::get(move || {
                let sources = sources.clone();
                async move { Json(sources) }
            }))
            .route("/kv_routing_capabilities", axum::routing::get(move || async move {
                Json(plain_native_layout("qwen3", 0, 4, topic))
            }))
            .route("/v1/completions", axum::routing::post(move |body: axum::body::Bytes| {
                let (bodies, manager, target, worker) = (bodies.clone(), inflight_manager.clone(), inflight_target.clone(), inflight_worker.clone());
                async move {
                    assert_eq!(manager.sample(&target), crate::policies::LoadSample {active_prefill_tokens:8,active_requests:2}, "prepared alias receives registered source credit");
                    assert_eq!(worker.load(), 2);
                    bodies.lock().push(body);
                    Json(serde_json::json!({"choices":[{"text":"ok","finish_reason":"stop"}]}))
                }
            }));
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let labels = crate::kv_index::discovery::served_model_labels(
            &Client::new(),
            worker.url(),
            None,
            None,
            None,
        )
        .await;
        assert_eq!(
            labels.get("served_model_aliases"),
            worker.metadata().labels.get("served_model_aliases")
        );
        let (supervisor, _signals) =
            crate::kv_index::KvIndexSupervisor::new_http_full_attention(Client::new());
        let supervisor = Arc::new(supervisor);
        let info = supervisor.on_worker_added(worker.url()).await.unwrap();
        let provider = supervisor.match_provider_for_worker(worker.url()).unwrap();
        kv_aware_ops(policy.as_ref()).unwrap().register_worker(
            worker.as_ref(),
            Some(&info),
            Some(provider.clone()),
        );
        router.kv_index_supervisor = Some(supervisor.clone());
        publisher.bootstrap(topic).await;
        let tokens = [1, 3, 4, 3, 4, 3, 4, 3, 4];
        let event = KVEvent::BlockStored(full_store(&tokens[..8], 4, None));
        publisher.send(topic, 0, &event_payload(1.0, &[event], Some(0)));
        wait_for_kv(|| !provider.matches(&tokens, 4, None, 0).is_empty()).await;
        manager.begin_prefill(&target, 7);
        worker.increment_load();
        let raw = bytes::Bytes::from_static(
            b" { \"model\":\"other-alias\", \"prompt\":\"hello world hello world hello world hello world\", \"priority\":0 } ",
        );
        let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            router.route_completion_raw(None, Arc::new(request), raw.clone(), None),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(captured.lock().as_slice(), &[raw]);
        assert_eq!(worker.load(), 1);
        assert_eq!(
            manager.sample(&target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1
            }
        );
        assert_eq!(
            preparations.load(Ordering::Relaxed),
            1,
            "the alias request is prepared once"
        );
        supervisor.shutdown();
        server.abort();
    }
    #[tokio::test]
    async fn completion_non_kv_drops_unused_raw_before_backend_wait() {
        struct RawOwner {
            bytes: Vec<u8>,
            dropped: Arc<AtomicBool>,
        }
        impl AsRef<[u8]> for RawOwner {
            fn as_ref(&self) -> &[u8] {
                &self.bytes
            }
        }
        impl Drop for RawOwner {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let mut fixture = completion_response_fixture().await;
        let router = Arc::get_mut(&mut fixture.router).unwrap();
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));
        let dropped = Arc::new(AtomicBool::new(false));
        let raw = bytes::Bytes::from_owner(RawOwner {
            bytes: serde_json::to_vec(
                &serde_json::json!({"prompt":"hello", "padding":"x".repeat(32768)}),
            )
            .unwrap(),
            dropped: dropped.clone(),
        });
        let request = Arc::new(serde_json::from_slice(&raw).unwrap());
        let router = fixture.router.clone();
        let task =
            tokio::spawn(
                async move { router.route_completion_raw(None, request, raw, None).await },
            );
        let captured = tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&captured).unwrap()["prompt"],
            "hello"
        );
        let dropped_while_backend_waits = dropped.load(Ordering::SeqCst);
        fixture
            .responses
            .send(Json(serde_json::json!({"choices":[{"text":"ok"}]})).into_response())
            .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            dropped_while_backend_waits,
            "a typed backend must not retain the unused ingress buffer"
        );
    }

    #[tokio::test]
    async fn completion_raw_forwarding_uses_effective_model_policy() {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let bodies = captured.clone();
        let app = axum::Router::new().route(
            "/v1/completions",
            axum::routing::post(move |headers: HeaderMap, body: axum::body::Bytes| {
                let bodies = bodies.clone();
                async move {
                    bodies.lock().push((headers, body));
                    Json(serde_json::json!({"choices":[]}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new(
                format!("http://{}", listener.local_addr().unwrap()),
                WorkerType::Regular,
            )
            .with_labels(HashMap::from([("model_id".into(), "qwen3".into())])),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let raw = bytes::Bytes::from_static(
            b" { \"model\":\"qwen3\", \"prompt\":[3], \"custom\":null } ",
        );
        let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/problem+json; charset=utf-8"),
        );
        for model_kv in [false, true] {
            let mut router = create_test_regular_router();
            router.worker_registry = Arc::new(WorkerRegistry::new());
            router.worker_registry.register(worker.clone());
            router.policy_registry = Arc::new(PolicyRegistry::new(if model_kv {
                crate::config::PolicyConfig::RoundRobin
            } else {
                crate::config::PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                }
            }));
            router.policy_registry.on_worker_added(
                "qwen3",
                Some(if model_kv { "kv_aware" } else { "round_robin" }),
            );
            for model_id in [Some("qwen3"), None] {
                let response = router
                    .route_completion_raw(
                        Some(&headers),
                        Arc::new(request.clone()),
                        raw.clone(),
                        model_id,
                    )
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let bodies = captured.lock();
                let (sent_headers, sent) = bodies.last().unwrap();
                let expected = if model_kv {
                    raw.clone()
                } else {
                    bytes::Bytes::from(serde_json::to_vec(&request).unwrap())
                };
                assert_eq!(
                    sent, &expected,
                    "model_kv={model_kv}, model_id={model_id:?}"
                );
                assert_eq!(
                    sent_headers[CONTENT_TYPE],
                    if model_kv {
                        "application/problem+json; charset=utf-8"
                    } else {
                        "application/json"
                    },
                    "model_kv={model_kv}, model_id={model_id:?}",
                );
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn test_transparent_response_preserves_encoding_and_filters_connection() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = axum::Router::new().fallback(|| async {
            Response::builder()
                .header("content-encoding", "gzip")
                .header("connection", "X-Internal")
                .header("x-internal", "private")
                .header("set-cookie", "a=1")
                .header("set-cookie", "b=2")
                .body(Body::from(vec![0x1f, 0x8b, 0x08, 0x00, 0xff]))
                .unwrap()
        });
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(Arc::new(BasicWorker::new(
            format!("http://{address}"),
            WorkerType::Regular,
        )));
        let response = router
            .route_transparent(None, "/custom", &Method::GET, serde_json::Value::Null)
            .await;
        assert_eq!(response.headers().get("content-encoding").unwrap(), "gzip");
        assert!(!response.headers().contains_key("connection"));
        assert!(!response.headers().contains_key("x-internal"));
        assert_eq!(response.headers().get_all("set-cookie").iter().count(), 2);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(bytes.as_ref(), &[0x1f, 0x8b, 0x08, 0x00, 0xff]);
        server.abort();
    }

    #[tokio::test]
    async fn test_inference_and_get_paths_strip_connection_headers() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let worker_url = format!("http://{address}");
        let app = axum::Router::new().fallback(|headers: HeaderMap| async move {
            let echoed: HashMap<String, String> = headers
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_string()))
                .collect();
            Json(echoed)
        });
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(Arc::new(BasicWorker::new(
            worker_url.clone(),
            WorkerType::Regular,
        )));
        let mut headers = HeaderMap::new();
        headers.append("connection", "X-Internal, traceparent".parse().unwrap());
        headers.append("connection", " X-Second".parse().unwrap());
        headers.insert("host", "client-controlled.example".parse().unwrap());
        headers.insert("x-internal", "private".parse().unwrap());
        headers.insert("x-second", "private".parse().unwrap());
        headers.insert("trailer", "x-checksum".parse().unwrap());
        headers.insert(
            "traceparent",
            "00-11111111111111111111111111111111-2222222222222222-01"
                .parse()
                .unwrap(),
        );
        headers.insert("x-public", "keep".parse().unwrap());
        headers.insert("authorization", "Bearer token".parse().unwrap());
        let request = Request::builder().body(Body::empty()).unwrap();
        let (mut parts, body) = request.into_parts();
        parts.headers = headers.clone();
        let get_response = router
            .proxy_get_request(Request::from_parts(parts, body), "v1/models")
            .await;
        let post_response = router
            .send_typed_request(
                &serde_json::json!({"model": "test", "messages": []}),
                TypedDispatch {
                    headers: Some(&headers),
                    route: "/v1/chat/completions",
                    worker_url: &worker_url,
                    is_stream: false,
                    worker_key_overrides_auth: false,
                    completion: None,
                    // No worker is tracked, so this dispatch does not count against
                    // a worker's load — the same state the old `load_incremented:
                    // false` expressed before the field became a guard.
                    load: RequestLoadGuard::new(None, None),
                    prepared: None,
                    history: None,
                    request_body: None,
                    traffic: None,
                },
                None,
            )
            .await;
        for response in [get_response, post_response] {
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let echoed: HashMap<String, String> = serde_json::from_slice(&bytes).unwrap();
            for name in [
                "connection",
                "x-internal",
                "x-second",
                "trailer",
                "traceparent",
            ] {
                assert!(
                    !echoed.contains_key(name),
                    "{name} leaked to the worker: {echoed:?}"
                );
            }
            assert_eq!(echoed["host"], address.to_string());
            assert_eq!(echoed["x-public"], "keep");
            assert_eq!(echoed["authorization"], "Bearer token");
        }
        server.abort();
    }

    struct HttpKvFixture {
        router: Router,
        workers: Vec<Arc<dyn Worker>>,
        servers: Vec<tokio::task::JoinHandle<()>>,
        calls: Arc<Mutex<Vec<(usize, String, serde_json::Value)>>>,
        loads: Arc<Mutex<Vec<(usize, crate::policies::LoadSample)>>>,
        fail_first: Arc<AtomicBool>,
        hold_json_open: Arc<AtomicBool>,
    }

    impl Drop for HttpKvFixture {
        fn drop(&mut self) {
            for server in &self.servers {
                server.abort();
            }
        }
    }

    async fn http_kv_fixture(
        inputs: [Vec<Vec<u32>>; 2],
        warm: usize,
        render_available: bool,
    ) -> HttpKvFixture {
        http_kv_fixture_with_media(inputs, warm, render_available, false).await
    }

    async fn http_kv_fixture_with_media(
        inputs: [Vec<Vec<u32>>; 2],
        warm: usize,
        render_available: bool,
        with_image: bool,
    ) -> HttpKvFixture {
        use crate::kv_index::source::test_support::{warm_full, warm_test_image, TEST_IMAGE_HASH};
        use crate::kv_index::RoutableTarget;
        use axum::{extract::OriginalUri, routing::post};
        let block_size = if with_image { 64 } else { 2 };
        let router = create_test_kv_router();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let loads = Arc::new(Mutex::new(Vec::new()));
        let fail_first = Arc::new(AtomicBool::new(false));
        let hold_json_open = Arc::new(AtomicBool::new(false));
        let mut servers = Vec::new();
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for (worker_index, prompts) in inputs.iter().cloned().enumerate() {
            let captured = calls.clone();
            let dispatch_loads = loads.clone();
            let fail_first = fail_first.clone();
            let hold_json_open = hold_json_open.clone();
            let policy = router.policy_registry.get_default_policy();
            let app = axum::Router::new().fallback(post(move |OriginalUri(uri): OriginalUri, headers: HeaderMap, Json(body): Json<serde_json::Value>| {
                let prompts = prompts.clone(); let captured = captured.clone();
                let (dispatch_loads, policy) = (dispatch_loads.clone(), policy.clone());
                let fail_first = fail_first.clone();
                let hold_json_open = hold_json_open.clone();
                async move {
                    let path = uri.path().to_string();
                    let stream = body["stream"] == true;
                    let usage_response = body["model"] == "kv-observation-test"
                        || hold_json_open.load(Ordering::SeqCst);
                    captured.lock().push((worker_index, path.clone(), body));
                    if path.ends_with("/render") {
                        if prompts.is_empty() {
                            tokio::time::sleep(Duration::from_secs(3)).await;
                            return StatusCode::SERVICE_UNAVAILABLE.into_response();
                        }
                        if !render_available { return StatusCode::NOT_FOUND.into_response(); }
                        let features = if with_image {
                            serde_json::json!({
                                "mm_hashes": {"image": [TEST_IMAGE_HASH]},
                                "mm_placeholders": {"image": [{"offset": 60, "length": 8}]},
                            })
                        } else {
                            serde_json::Value::Null
                        };
                        let values: Vec<_> = prompts.iter().map(|ids| serde_json::json!({"token_ids": ids, "features": features})).collect();
                        return Json(if path == "/v1/completions/render" { serde_json::json!(values) } else { values[0].clone() }).into_response();
                    }
                    if path == "/tokenize" { return Json(serde_json::json!({"tokens": prompts[0], "count": prompts[0].len()})).into_response(); }
                    let kv = kv_aware_policy(policy.as_ref()).unwrap();
                    dispatch_loads.lock().push((worker_index, kv.slot_manager().unwrap().sample(&RoutableTarget {
                        instance_id: Arc::from(format!("http://{}", headers[http::header::HOST].to_str().unwrap())), dp_rank: 0,
                    })));
                    if worker_index == 0 && fail_first.swap(false, Ordering::SeqCst) {
                        return StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    if usage_response {
                        let response = serde_json::json!({"worker": worker_index, "choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 4}}});
                        if stream {
                            return ([(CONTENT_TYPE, "text/event-stream")], format!("data: {response}\n\ndata: [DONE]\n\n")).into_response();
                        }
                        if hold_json_open.load(Ordering::SeqCst) {
                            let source = futures_util::stream::iter([Ok::<_, std::io::Error>(bytes::Bytes::from(serde_json::to_vec(&response).unwrap()))])
                                .chain(futures_util::stream::pending());
                            return ([(CONTENT_TYPE, "application/json")], Body::from_stream(source)).into_response();
                        }
                        return Json(response).into_response();
                    }
                    if stream {
                        let event = if path == "/v1/chat/completions" { serde_json::json!({"delta":{"content":"x"}}) } else { serde_json::json!({"text":"x"}) };
                        let frame = serde_json::json!({"choices":[event],"worker":worker_index});
                        return ([(CONTENT_TYPE, "text/event-stream")], format!("data: {frame}\n\ndata: [DONE]\n\n")).into_response();
                    }
                    let choice = if path == "/v1/chat/completions" {
                        serde_json::json!({"message":{"role":"assistant","content":"x"}})
                    } else {
                        serde_json::json!({"text":"x"})
                    };
                    Json(serde_json::json!({"worker": worker_index, "choices": [choice]})).into_response()
                }
            }));
            let (url, server) = spawn_mock_http_worker(app).await;
            servers.push(server);
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
            router.worker_registry.register(worker.clone());
            let policy = router.policy_registry.get_default_policy();
            let policy = policy.as_any().downcast_ref::<KvAwarePolicy>().unwrap();
            let target = RoutableTarget {
                instance_id: Arc::from(format!("worker-{worker_index}")),
                dp_rank: 0,
            };
            let index = register_history_target(policy, &worker, target, "model", block_size);
            if worker_index == warm {
                worker.increment_load();
                if with_image {
                    warm_test_image(&index);
                } else {
                    for (prompt_index, ids) in inputs[warm].iter().enumerate() {
                        warm_full(&index, prompt_index as u64, &ids[..4]);
                    }
                }
            }
            workers.push(worker);
        }
        HttpKvFixture {
            router,
            workers,
            servers,
            calls,
            loads,
            fail_first,
            hold_json_open,
        }
    }

    async fn selected_http_worker(response: Response) -> usize {
        assert_eq!(response.status(), StatusCode::OK);
        let streaming = response.headers()[CONTENT_TYPE] == "text/event-stream";
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let payload = if streaming {
            let body = std::str::from_utf8(without_router_stages(&bytes)).unwrap();
            let frame = body
                .strip_prefix("data: ")
                .and_then(|frame| frame.strip_suffix("\n\ndata: [DONE]\n\n"))
                .expect("fixture SSE must contain a JSON data frame followed by [DONE]");
            serde_json::from_str::<serde_json::Value>(frame).unwrap()
        } else {
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        payload["worker"].as_u64().unwrap() as usize
    }

    fn register_history_target(
        kv: &KvAwarePolicy,
        worker: &Arc<dyn Worker>,
        target: crate::kv_index::RoutableTarget,
        model: &str,
        block_size: u32,
    ) -> Arc<crate::kv_index::SourceBinding> {
        use crate::kv_index::{source::test_support::full_binding, CacheKey};
        let binding = Arc::new(full_binding(target.clone(), block_size));
        binding.begin_empty(0);
        kv.register_history_worker(
            worker,
            Some(&crate::kv_index::WorkerKvInfo {
                instance_id: target.instance_id.to_string(),
                ranks: vec![0],
                cache_key: Some(CacheKey {
                    model: Arc::from(model),
                    block_size,
                }),
                ..Default::default()
            }),
            Some(binding.clone()),
            Some(crate::kv_index::source::test_support::current_registration()),
        );
        binding
    }

    fn assert_history_idle(kv: &KvAwarePolicy, workers: &[Arc<dyn Worker>]) {
        let slots = kv.slot_manager().unwrap();
        for worker in workers {
            assert_eq!(worker.load(), 0);
            assert_eq!(
                slots.sample(&kv.target_for_worker(worker.as_ref())),
                LoadSample::default()
            );
        }
    }

    /// `/v1/messages` prepares tokens through each worker's
    /// `/v1/messages/render`, or `/tokenize` on the translated chat body when
    /// render is not served. Repeated conversation prefixes then populate and
    /// hit the cache aware tree instead of the least loaded fallback.
    #[tokio::test]
    async fn messages_cache_aware_routing_uses_prepared_prefixes() {
        for render_available in [true, false] {
            use axum::{extract::OriginalUri, routing::post};
            let mut router = create_test_regular_router();
            router.worker_registry = Arc::new(WorkerRegistry::new());
            router.policy_registry = Arc::new(PolicyRegistry::new(
                crate::config::PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 20,
                    balance_rel_threshold: 10.0,
                    eviction_interval_secs: 0,
                    max_tree_size: 1 << 20,
                },
            ));
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut servers = Vec::new();
            let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
            for worker_index in 0..2usize {
                let captured = calls.clone();
                let app = axum::Router::new().fallback(post(
                    move |OriginalUri(uri): OriginalUri, Json(body): Json<serde_json::Value>| {
                        let captured = captured.clone();
                        async move {
                            let path = uri.path().to_string();
                            captured
                                .lock()
                                .push((worker_index, path.clone(), body.clone()));
                            if path == "/v1/messages/render" && !render_available {
                                return StatusCode::NOT_FOUND.into_response();
                            }
                            if path == "/tokenize" || path == "/v1/messages/render" {
                                // One token per byte of the conversation text.
                                let mut text = if path == "/tokenize" {
                                    String::new()
                                } else {
                                    body["system"].to_string()
                                };
                                for m in body["messages"].as_array().unwrap() {
                                    text.push_str(&format!("{}:{}|", m["role"], m["content"]));
                                }
                                let tokens: Vec<u32> = text.bytes().map(u32::from).collect();
                                return Json(if path == "/tokenize" {
                                    serde_json::json!({"tokens": tokens, "count": tokens.len()})
                                } else {
                                    serde_json::json!({"token_ids": tokens, "features": null})
                                })
                                .into_response();
                            }
                            Json(serde_json::json!({"worker": worker_index, "content": []}))
                                .into_response()
                        }
                    },
                ));
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}", listener.local_addr().unwrap());
                servers.push(tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap()
                }));
                let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
                router.worker_registry.register(worker.clone());
                workers.push(worker);
            }
            let policy = router.policy_registry.get_default_policy();
            policy
                .as_any()
                .downcast_ref::<crate::policies::CacheAwarePolicy>()
                .unwrap()
                .init_workers(&workers);
            let system = "you are a careful assistant; ".repeat(8);
            let first: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 8, "system": system,
                "messages": [{"role": "user", "content": "first question"}],
            }))
            .unwrap();
            let warm = selected_http_worker(router.route_messages(None, &first, None).await).await;
            {
                let calls = calls.lock();
                let count = |path: &str| calls.iter().filter(|(_, p, _)| p == path).count();
                assert_eq!(
                    count("/v1/messages/render"),
                    2,
                    "each worker renders its own prompt"
                );
                if render_available {
                    assert_eq!(count("/tokenize"), 0);
                } else {
                    let tokenize: Vec<_> =
                        calls.iter().filter(|(_, p, _)| p == "/tokenize").collect();
                    assert_eq!(tokenize.len(), 2);
                    assert_eq!(
                        tokenize[0].2["messages"],
                        serde_json::json!([
                            {"role": "system", "content": system},
                            {"role": "user", "content": "first question"},
                        ])
                    );
                }
            }
            // Least loaded would now pick the other worker; only a cache hit on
            // the shared prefix keeps the next turn on the warm worker.
            for _ in 0..3 {
                workers[warm].increment_load();
            }
            let second: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 8, "system": system,
                "messages": [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                    {"role": "user", "content": "next"},
                ],
            }))
            .unwrap();
            assert_eq!(
                selected_http_worker(router.route_messages(None, &second, None).await).await,
                warm
            );
            // An unrelated conversation has no prefix credit and goes least loaded.
            let other: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 8,
                "messages": [{"role": "user", "content": "a different conversation entirely"}],
            }))
            .unwrap();
            assert_eq!(
                selected_http_worker(router.route_messages(None, &other, None).await).await,
                1 - warm
            );
            // A text-only turn can still carry top-level tools. /tokenize cannot
            // render their schemas, so without render the fallback is declined
            // rather than giving different tool lists the same prepared prefix.
            let tokenize_calls = || {
                calls
                    .lock()
                    .iter()
                    .filter(|(_, p, _)| p == "/tokenize")
                    .count()
            };
            let before = tokenize_calls();
            let with_tools: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 8, "system": system,
                "messages": [{"role": "user", "content": "first question"}],
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            }))
            .unwrap();
            selected_http_worker(router.route_messages(None, &with_tools, None).await).await;
            assert_eq!(tokenize_calls(), before);
            for server in servers {
                server.abort();
            }
        }
    }

    #[tokio::test]
    async fn http_chat_uses_rendered_image_for_prefix_placement() {
        let ids: Vec<u32> = (0..129).collect();
        let mut fixture =
            http_kv_fixture_with_media([vec![ids.clone()], vec![ids.clone()]], 0, true, true).await;
        fixture.router.kv_aware_completion_history = true;
        let body = serde_json::json!({"model": "model", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
        ]}]});
        let request = serde_json::from_value(body.clone()).unwrap();
        for transparent in [false, true] {
            let response = if transparent {
                fixture
                    .router
                    .route_transparent(None, "/v1/chat/completions", &Method::POST, body.clone())
                    .await
            } else {
                fixture.router.route_chat(None, &request, None).await
            };
            assert_eq!(selected_http_worker(response).await, 0);
        }
        assert_eq!(
            fixture.loads.lock().as_slice(),
            &[(
                0,
                crate::policies::LoadSample {
                    active_prefill_tokens: 1,
                    active_requests: 1
                }
            ); 2]
        );
        let policy = fixture.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        for worker in &fixture.workers {
            assert_eq!(kv.observed_completion_prefix(worker.as_ref(), &ids), 0);
        }
    }

    #[tokio::test]
    async fn http_completion_ids_use_real_prefix_placement() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        for (prompt, expected) in [
            (serde_json::json!([1, 2, 3, 4, 5, 6]), 0),
            (serde_json::json!([11, 12, 13, 14, 15, 16]), 1),
            (serde_json::json!([1, 2, 3, 4, 99, 100]), 0),
            (
                serde_json::json!([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]]),
                0,
            ),
        ] {
            let request: CompletionRequest =
                serde_json::from_value(serde_json::json!({"prompt":prompt})).unwrap();
            assert_eq!(
                selected_http_worker(
                    fixture
                        .router
                        .route_typed_request(None, &request, "/v1/completions", None)
                        .await
                )
                .await,
                expected
            );
        }
        assert!(fixture
            .calls
            .lock()
            .iter()
            .all(|(_, path, _)| !path.ends_with("/render") && path != "/tokenize"));
        assert_eq!(fixture.workers[0].load(), 1);
        assert_eq!(fixture.workers[1].load(), 0);
    }

    #[tokio::test]
    async fn completion_history_http_tie_preserves_full_cost() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let count = |metric: &str| -> u64 {
            handle
                .render()
                .lines()
                .filter(|line| line.starts_with(metric))
                .map(|line| {
                    line.split_whitespace()
                        .last()
                        .unwrap()
                        .parse::<u64>()
                        .unwrap()
                })
                .sum()
        };
        let mut f =
            http_kv_fixture([vec![vec![1, 2, 3, 4]], vec![vec![5, 6, 7, 8]]], 0, true).await;
        f.workers[0].decrement_load();
        let policy = f.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        // Seed worker 1 via direct IDs. On the tie, echo may use the stored
        // prefix but cannot extend it or discount the extra block.
        for (enabled, echo, tokens, prefix) in [
            (false, false, 33, 0),
            (true, false, 33, 32),
            (true, true, 35, 32),
        ] {
            f.router.kv_aware_completion_history = enabled;
            f.workers[0].set_healthy(echo);
            let ids = vec![42u32; tokens];
            let request = serde_json::from_value(serde_json::json!({
                "model": "model", "prompt": ids, "echo": echo
            }))
            .unwrap();
            let decisions = count("vllm_router_prefix_routing_decisions_total{");
            let reasons = count("vllm_router_history_decisions_total{");
            let response = f.router.route_completion(None, &request, None).await;
            assert_eq!(selected_http_worker(response).await, 1);
            assert_eq!(
                kv.observed_completion_prefix(f.workers[1].as_ref(), &ids),
                prefix
            );
            assert_eq!(
                count("vllm_router_prefix_routing_decisions_total{") - decisions,
                1
            );
            assert_eq!(
                count("vllm_router_history_decisions_total{") - reasons,
                u64::from(enabled)
            );
            assert_history_idle(kv, &f.workers);
        }
        assert_eq!(
            f.loads.lock().as_slice(),
            &[33, 33, 35].map(|tokens| (1, prefill_sample(tokens)))
        );
        let metrics = handle.render();
        assert!(!metrics.contains("stage=\"regular_history\""));
        assert!(metrics.lines().any(|line| line
            .starts_with("vllm_router_history_decisions_total{")
            && line.contains("phase=\"regular_history\"")
            && line.contains("reason=\"no_tie\"")));
        assert!(f
            .calls
            .lock()
            .iter()
            .all(|(_, path, _)| path == "/v1/completions"));
    }

    #[tokio::test]
    async fn regular_history_uses_effective_inputs_across_http_routes() {
        use serde_json::json;
        use tower::ServiceExt;
        const COMPLETION: &str = "/v1/completions";
        const CHAT: &str = "/v1/chat/completions";
        let chat = |field: &str, value| {
            let mut body = json!({
                "model":"model", "messages":[{"role":"user","content":"hello"}]
            });
            body[field] = value;
            body
        };
        let completion = |stream: bool| json!({"model":"model","stream":stream,"prompt":"hello"});
        // Both workers are eligible. Only the selected worker's rendered IDs may commit.
        let ids = [vec![8; 33], vec![7; 33]];
        let inputs = ids.clone().map(|tokens| vec![tokens]);
        let mut f = http_kv_fixture(inputs, usize::MAX, true).await;
        f.router.kv_aware_completion_history = true;
        let router = Arc::new(std::mem::replace(&mut f.router, create_test_kv_router()));
        let app = crate::server::build_app(
            Arc::new(crate::server::AppState {
                router: router.clone(),
                context: history_context(Default::default()),
                concurrency_queue_tx: None,
                router_manager: None,
            }),
            1024 * 1024,
            vec![],
            vec![],
            true,
        );
        let policy = router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        for (path, raw, prefix, charge) in [
            (COMPLETION, completion(false), 32, 33),
            (COMPLETION, completion(true), 32, 33),
            (CHAT, chat("stream", json!(false)), 32, 33),
            (CHAT, chat("stream", json!(true)), 32, 33),
            (CHAT, chat("prompt_adapter_request", json!({"id":7})), 0, 0),
            (CHAT, chat("lora_name", json!("adapter")), 0, 0),
            (CHAT, chat("cache_salt", json!("tenant")), 0, 33),
            (CHAT, chat("echo", json!(true)), 0, 33),
        ] {
            for w in &f.workers {
                register_history_target(kv, w, kv.target_for_worker(w.as_ref()), "model", 16);
            }
            let request = Request::post(path)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(raw.to_string()))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            let selected = selected_http_worker(response).await;
            let worker = f.workers[selected].as_ref();
            assert_eq!(
                kv.observed_completion_prefix(worker, &ids[selected]),
                prefix,
                "{raw}"
            );
            let other = 1 - selected;
            assert_eq!(kv.observed_completion_prefix(worker, &ids[other]), 0);
            assert_eq!(
                f.loads.lock().last().copied(),
                Some((selected, prefill_sample(charge))),
                "{raw}"
            );
            if prefix == 0 {
                // Typed forwarding retains the exact identity, including defaults.
                let typed: ChatCompletionRequest = serde_json::from_value(raw).unwrap();
                assert_eq!(
                    f.calls.lock().last().unwrap().2,
                    serde_json::to_value(typed).unwrap()
                );
            }
            assert_history_idle(kv, &f.workers);
        }
    }

    fn prefill_sample(active_prefill_tokens: u64) -> LoadSample {
        LoadSample {
            active_prefill_tokens,
            active_requests: 1,
        }
    }

    async fn completion_history_response_fixture() -> CompletionResponseFixture {
        let mut f = completion_response_fixture().await;
        Arc::get_mut(&mut f.router)
            .unwrap()
            .kv_aware_completion_history = true;
        let policy = f.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        register_history_target(
            kv,
            &f.worker,
            kv.target_for_worker(f.worker.as_ref()),
            "model",
            16,
        );
        f
    }

    async fn history_timeout<T>(future: impl Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("history fixture timed out")
    }

    impl CompletionResponseFixture {
        fn dispatch_history(
            &self,
            id: u32,
            stream: bool,
            echo: bool,
        ) -> tokio::task::JoinHandle<Response> {
            let router = self.router.clone();
            let request = serde_json::from_value(serde_json::json!({
                "model": "model", "prompt": vec![id; 16], "stream": stream, "echo": echo
            }))
            .unwrap();
            tokio::spawn(async move { router.route_completion(None, &request, None).await })
        }

        fn history_prefix(&self, id: u32) -> usize {
            let policy = self.router.policy_registry.get_default_policy();
            let kv = kv_aware_policy(policy.as_ref()).unwrap();
            kv.observed_completion_prefix(self.worker.as_ref(), &[id; 16])
        }

        fn assert_load(&self, expected: LoadSample) {
            let policy = self.router.policy_registry.get_default_policy();
            let kv = kv_aware_policy(policy.as_ref()).unwrap();
            let target = kv.target_for_worker(self.worker.as_ref());
            assert_eq!(kv.slot_manager().unwrap().sample(&target), expected);
            assert_eq!(self.worker.load(), expected.active_requests);
        }

        // Leave the upstream open after the headers and keepalive, with no generated text.
        async fn open_history_stream(
            &mut self,
            id: u32,
        ) -> (
            tokio::sync::mpsc::UnboundedSender<Result<bytes::Bytes, std::io::Error>>,
            axum::body::BodyDataStream,
        ) {
            let dispatch = self.dispatch_history(id, true, false);
            history_timeout(self.requests.recv()).await.unwrap();
            assert_eq!(self.history_prefix(id), 0);
            let (send, chunks) = tokio::sync::mpsc::unbounded_channel();
            self.responses
                .send(Response::new(Body::from_stream(
                    UnboundedReceiverStream::new(chunks),
                )))
                .unwrap();
            send.send(Ok(bytes::Bytes::from_static(HISTORY_TEST_KEEPALIVE)))
                .unwrap();
            let response = history_timeout(dispatch).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.into_body().into_data_stream();
            let mut first = next_history_chunk(&mut body).await.unwrap();
            if first.starts_with(b": router-stages ") {
                first = next_history_chunk(&mut body).await.unwrap();
            }
            assert_eq!(first, HISTORY_TEST_KEEPALIVE);
            assert_eq!(self.history_prefix(id), 0, "headers and keepalive");
            (send, body)
        }
    }

    async fn next_history_chunk(
        body: &mut axum::body::BodyDataStream,
    ) -> Result<bytes::Bytes, axum::Error> {
        history_timeout(body.next()).await.unwrap()
    }

    const HISTORY_TEST_OUTPUT: &[u8] = b"data: {\"choices\":[{\"text\":\"generated\"}]}\n\n";
    const HISTORY_TEST_KEEPALIVE: &[u8] = b": worker keepalive\n\n";

    fn without_router_stages(body: &[u8]) -> &[u8] {
        if body.starts_with(b": router-stages ") {
            let end = body
                .windows(2)
                .position(|part| part == b"\n\n")
                .expect("router-stages comment must be a complete SSE frame");
            &body[end + 2..]
        } else {
            body
        }
    }

    #[tokio::test]
    async fn completion_history_observes_first_generated_output_before_eof() {
        use bytes::Bytes;
        let mut f = completion_history_response_fixture().await;
        let (send, mut body) = f.open_history_stream(7).await;
        let (_pending, cancelled) = f.open_history_stream(9).await;
        f.assert_load(LoadSample {
            active_prefill_tokens: 32,
            active_requests: 2,
        });
        drop(cancelled);
        assert_eq!(f.history_prefix(9), 0);
        f.assert_load(prefill_sample(16));

        for (part, observed, prefill) in [
            (
                b"data: {\"error\":null,\"choices\":[{\"text\":\"gen".as_slice(),
                0,
                16,
            ),
            (b"erated\"}]}\n\n".as_slice(), 16, 16),
            (HISTORY_TEST_OUTPUT, 16, 0),
            (
                b"data: {\"choices\":[{\"text\":\"tail\",\"finish_reason\":\"abort\"}]}\n\n"
                    .as_slice(),
                16,
                0,
            ),
        ] {
            send.send(Ok(Bytes::from_static(part))).unwrap();
            let forwarded = next_history_chunk(&mut body).await.unwrap();
            assert_eq!(forwarded.as_ref(), part);
            // Neither forwarding nor history waits for EOF.
            assert_eq!(f.history_prefix(7), observed, "history after {part:?}");
            f.assert_load(prefill_sample(prefill));
        }
        send.send(Err(std::io::Error::other("truncated test response")))
            .unwrap();
        assert!(next_history_chunk(&mut body).await.is_err());
        drop(body);
        assert_eq!(f.history_prefix(7), 16);
        f.assert_load(LoadSample::default());

        // No next chunk: only a clean EOF rules out an over-limit final LF.
        let mut event = HISTORY_TEST_OUTPUT[..HISTORY_TEST_OUTPUT.len() - 2].to_vec();
        event.resize(1024 * 1024 - 2, b' ');
        event.extend_from_slice(b"\r\r");
        f.responses
            .send(Response::new(Body::from(event.clone())))
            .unwrap();
        let response = history_timeout(f.dispatch_history(11, true, false))
            .await
            .unwrap();
        let forwarded = to_bytes(response.into_body(), event.len() + 1024)
            .await
            .unwrap();
        assert!(without_router_stages(&forwarded) == event);
        assert_eq!(f.history_prefix(11), 16);
        f.assert_load(LoadSample::default());
    }

    #[tokio::test]
    async fn completion_history_and_usage_observe_independent_milestones() {
        use crate::kv_index::observation::test_helpers::has_outcome;
        use bytes::Bytes;

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let mut f = completion_history_response_fixture().await;
        let (send, mut body) = f.open_history_stream(7).await;
        send.send(Ok(Bytes::from_static(HISTORY_TEST_OUTPUT)))
            .unwrap();
        assert_eq!(
            next_history_chunk(&mut body).await.unwrap(),
            HISTORY_TEST_OUTPUT
        );
        assert_eq!(f.history_prefix(7), 16);
        assert!(!handle
            .render()
            .contains("vllm_router_kv_route_outcomes_total"));

        let tail = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\ndata: [DONE]\n\n";
        send.send(Ok(Bytes::from_static(tail))).unwrap();
        drop(send);
        let remaining = history_timeout(to_bytes(Body::from_stream(body), 4096))
            .await
            .unwrap();
        assert_eq!(remaining, tail.as_slice());
        let metrics = handle.render();
        assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
        assert!(
            metrics
                .lines()
                .any(|line| line == "vllm_router_kv_predicted_cached_tokens_sum 0"),
            "{metrics}"
        );
        assert!(
            metrics
                .lines()
                .any(|line| line == "vllm_router_kv_actual_cached_tokens_sum 4"),
            "{metrics}"
        );
        assert_eq!(f.worker.load(), 0);
    }

    #[tokio::test]
    async fn completion_history_rejections_preserve_http_responses() {
        // gzip-compressed HISTORY_TEST_OUTPUT, with no filename or timestamp.
        const GZIP_OUTPUT: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x4b\x49\x2c\x49\xb4\x52\xa8\x56\x4a\xce\
            \xc8\xcf\x4c\x4e\x2d\x56\xb2\x8a\xae\x56\x2a\x49\xad\x28\x51\xb2\x52\x4a\x4f\xcd\
            \x4b\x2d\x4a\x2c\x49\x4d\x51\xaa\x8d\xad\xe5\xe2\x02\x00\x2c\xe7\x28\xd1\x2a\x00\x00\x00";
        let mut f = completion_history_response_fixture().await;
        Arc::get_mut(&mut f.router).unwrap().client = reqwest::Client::builder()
            .no_proxy()
            .no_gzip()
            .build()
            .unwrap();
        let terminal = |event: &[u8]| [event, HISTORY_TEST_OUTPUT].concat();
        let done = concat!(
            ": keepalive\n\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16}}\n\n",
            "data: [DONE]\n\n"
        );
        let abort = b"data: {\"choices\":[{\"text\":\"x\",\"finish_reason\":\"abort\"}]}\n\n";
        let error = b"data: {\"error\":{\"message\":\"failed\"}}\n\n";
        let generated = br#"{"choices":[{"text":"generated"}]}"#;
        let empty = br#"{"choices":[]}"#;
        let malformed = br#"{"choices":[{"text":"partial"}"#;
        let ok = StatusCode::OK;
        let bad = StatusCode::BAD_REQUEST;
        let gzip = Some("gzip");
        let text = HISTORY_TEST_OUTPUT;
        for (id, (case, status, stream, echo, encoding, data)) in [
            ("done", ok, true, false, None, terminal(done.as_bytes())),
            ("abort", ok, true, false, None, terminal(abort)),
            ("error", ok, true, false, None, terminal(error)),
            ("echo", ok, true, true, None, text.to_vec()),
            ("gzip", ok, true, false, gzip, GZIP_OUTPUT.to_vec()),
            ("declared gzip", ok, true, false, gzip, text.to_vec()),
            ("empty choices", ok, false, false, None, empty.to_vec()),
            ("malformed", ok, false, false, None, malformed.to_vec()),
            ("non-2xx", bad, false, false, None, generated.to_vec()),
        ]
        .into_iter()
        .enumerate()
        {
            let id = id as u32 + 1;
            let content_type = if stream {
                "text/event-stream"
            } else {
                "application/json"
            };
            let mut upstream = Response::builder()
                .status(status)
                .header(CONTENT_TYPE, content_type);
            if let Some(encoding) = encoding {
                upstream = upstream.header(http::header::CONTENT_ENCODING, encoding);
            }
            f.responses
                .send(upstream.body(Body::from(data.clone())).unwrap())
                .unwrap();
            let response = history_timeout(f.dispatch_history(id, stream, echo))
                .await
                .unwrap();
            assert_eq!(response.status(), status, "{case}");
            assert_eq!(response.headers()[CONTENT_TYPE], content_type, "{case}");
            assert_eq!(
                response
                    .headers()
                    .get(http::header::CONTENT_ENCODING)
                    .map(|value| value.to_str().unwrap()),
                encoding,
                "{case}"
            );
            let forwarded = history_timeout(to_bytes(response.into_body(), 4096))
                .await
                .unwrap();
            assert_eq!(without_router_stages(&forwarded), data, "{case}");
            let sent: serde_json::Value =
                serde_json::from_slice(&f.requests.try_recv().unwrap()).unwrap();
            assert_eq!(sent["echo"], echo, "{case}");
            assert_eq!(f.history_prefix(id), 0, "{case}");
            f.assert_load(LoadSample::default());
        }
    }

    #[tokio::test]
    async fn completion_history_rejects_nonstream_body_io_error() {
        use bytes::Bytes;
        let f = completion_history_response_fixture().await;
        let (started, body_started) = tokio::sync::oneshot::channel();
        let (close, closed) = tokio::sync::oneshot::channel();
        let body = futures_util::stream::iter([Ok(Bytes::from_static(
            br#"{"choices":[{"text":"generated"}]}"#,
        ))])
        .chain(futures_util::stream::once(async move {
            started.send(()).unwrap();
            closed.await.unwrap();
            Err(std::io::Error::other("truncated test response"))
        }));
        f.responses
            .send(Response::new(Body::from_stream(body)))
            .unwrap();
        let dispatch = f.dispatch_history(7, false, false);
        history_timeout(body_started).await.unwrap();
        assert_eq!(f.history_prefix(7), 0);
        assert!(!dispatch.is_finished(), "nonstream waits for the full body");
        close.send(()).unwrap();
        let response = history_timeout(dispatch).await.unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(to_bytes(response.into_body(), 4096)
            .await
            .unwrap()
            .starts_with(b"Failed to get response body:"));
        assert_eq!(f.history_prefix(7), 0);
        f.assert_load(LoadSample::default());
    }

    #[tokio::test]
    async fn completion_history_checks_worker_again_at_output() {
        use bytes::Bytes;
        let mut f = completion_history_response_fixture().await;
        let (send, body) = f.open_history_stream(7).await;
        f.assert_load(prefill_sample(16));
        // Keep the old policy binding while the registry has the new worker.
        // A commit using a worker saved at headers could still train that old binding.
        let registry = &f.router.worker_registry;
        assert!(Arc::ptr_eq(
            &registry.remove_by_url(f.worker.url()).unwrap(),
            &f.worker
        ));
        let replacement: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            f.worker.url().to_string(),
            WorkerType::Regular,
        ));
        registry.register(replacement.clone());
        send.send(Ok(Bytes::from_static(HISTORY_TEST_OUTPUT)))
            .unwrap();
        drop(send);
        let forwarded = history_timeout(to_bytes(Body::from_stream(body), 4096))
            .await
            .unwrap();
        assert_eq!(forwarded, HISTORY_TEST_OUTPUT);
        assert_eq!(f.history_prefix(7), 0);
        let policy = f.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        assert_eq!(
            kv.observed_completion_prefix(replacement.as_ref(), &[7; 16]),
            0
        );
        f.assert_load(LoadSample::default());
        assert_eq!(replacement.load(), 0);
    }

    #[tokio::test]
    async fn completion_worker_inputs_preserve_identity_and_binding_cost() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids.clone()]], 0, true).await;
        fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-session-id",
            HeaderValue::from_static("completion-session"),
        );
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"model":"local","prompt":[1]})).unwrap();
        let key = AffinityKey::from_identity(
            resolve_affinity_identity(Some(&headers), request.affinity_identity())
                .unwrap()
                .unwrap(),
            "local",
        );
        let policy = fixture.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let receipt = kv
            .select_worker_with_receipt(&fixture.workers, Some(&ids), None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 0);
        drop(RequestLoadGuard::from_selection(
            fixture.workers[0].clone(),
            Some((receipt, None)),
            true,
        ));
        assert!(kv_aware_ops(policy.as_ref()).unwrap().has_affinity(
            &fixture.workers,
            None,
            None,
            &key
        ));

        for (body, selected, rpc, prefill) in [
            (
                serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6]]}),
                0,
                false,
                2,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail"}),
                0,
                true,
                2,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"truncate_prompt_tokens":6}),
                0,
                true,
                2,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"private_adapter":"unknown"}),
                1,
                false,
                6,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail","truncate_prompt_tokens":6,"private_adapter":"unknown"}),
                1,
                true,
                6,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"cache_salt":"tenant"}),
                1,
                false,
                6,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"lora_path":"adapter"}),
                1,
                false,
                0,
            ),
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"features":{}}),
                1,
                false,
                0,
            ),
        ] {
            fixture.calls.lock().clear();
            fixture.loads.lock().clear();
            let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
            let response = fixture
                .router
                .route_completion_raw(
                    None,
                    Arc::new(serde_json::from_slice(&raw).unwrap()),
                    raw,
                    None,
                )
                .await;
            assert_eq!(selected_http_worker(response).await, selected);
            let calls = fixture.calls.lock();
            assert_eq!(calls.len(), if rpc { 3 } else { 1 });
            assert_eq!(
                calls.last().unwrap(),
                &(selected, "/v1/completions".into(), body)
            );
            assert_eq!(
                fixture.loads.lock().as_slice(),
                &[(
                    selected,
                    crate::policies::LoadSample {
                        active_prefill_tokens: prefill,
                        active_requests: 1,
                    }
                )]
            );
        }
        for (body, prefill) in [
            (
                serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6]}),
                2,
            ),
            (
                serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6]]}),
                2,
            ),
            (
                serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6],[1,2,3,4,5,6]],"private_adapter":"unknown"}),
                12,
            ),
        ] {
            fixture.calls.lock().clear();
            fixture.loads.lock().clear();
            assert!(kv_aware_ops(policy.as_ref()).unwrap().has_affinity(
                &fixture.workers,
                None,
                None,
                &key
            ));
            let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
            let response = fixture
                .router
                .route_completion_raw(
                    Some(&headers),
                    Arc::new(serde_json::from_slice(&raw).unwrap()),
                    raw,
                    None,
                )
                .await;
            assert_eq!(
                selected_http_worker(response).await,
                0,
                "the valid session binding is retained"
            );
            assert_eq!(
                fixture.calls.lock().as_slice(),
                &[(0, "/v1/completions".into(), body)]
            );
            assert_eq!(
                fixture.loads.lock().as_slice(),
                &[(
                    0,
                    crate::policies::LoadSample {
                        active_prefill_tokens: prefill,
                        active_requests: 1,
                    }
                )],
                "a binding skips RPC, not the known input cost"
            );
        }

        // A non-Direct bound plan must leave preparation available for retry.
        fixture.router.retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 0,
            max_backoff_ms: 0,
            jitter_factor: 0.0,
            ..Default::default()
        };
        fixture.fail_first.store(true, Ordering::SeqCst);
        fixture.calls.lock().clear();
        fixture.loads.lock().clear();
        let body = serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail"});
        let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
        let response = fixture
            .router
            .route_completion_raw(
                Some(&headers),
                Arc::new(serde_json::from_slice(&raw).unwrap()),
                raw,
                None,
            )
            .await;
        assert_eq!(selected_http_worker(response).await, 1);
        let calls = fixture.calls.lock();
        assert_eq!(calls.len(), 4);
        assert_eq!(
            calls.first().unwrap(),
            &(0, "/v1/completions".into(), body.clone())
        );
        assert_eq!(calls.last().unwrap(), &(1, "/v1/completions".into(), body));
        assert!(calls[1..3]
            .iter()
            .all(|(_, path, _)| path == "/v1/completions/render"));
        assert_eq!(
            fixture.loads.lock().as_slice(),
            &[
                (
                    0,
                    crate::policies::LoadSample {
                        active_prefill_tokens: 0,
                        active_requests: 1
                    }
                ),
                (
                    1,
                    crate::policies::LoadSample {
                        active_prefill_tokens: 6,
                        active_requests: 1
                    }
                ),
            ]
        );
        assert_eq!(
            (fixture.workers[0].load(), fixture.workers[1].load()),
            (1, 0)
        );
        for worker in &fixture.workers {
            assert_eq!(
                crate::policies::LoadProvider::sample(
                    kv.slot_manager().unwrap().as_ref(),
                    &kv.target_for_worker(worker.as_ref()),
                ),
                crate::policies::LoadSample::default(),
            );
        }
    }

    #[tokio::test]
    async fn http_affinity_hits_skip_render_on_typed_and_transparent_paths() {
        for transparent in [false, true] {
            let ids = vec![1, 2, 3, 4, 5, 6];
            let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
            fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
            let body = serde_json::json!({"messages":[{"role":"user","content":"hello"}], "session_params":{"session_id":"session"}});
            let request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
            for turn in 0..2 {
                let response = if transparent {
                    fixture
                        .router
                        .route_transparent(
                            None,
                            "/v1/chat/completions",
                            &Method::POST,
                            body.clone(),
                        )
                        .await
                } else {
                    fixture
                        .router
                        .route_typed_request(None, &request, "/v1/chat/completions", None)
                        .await
                };
                assert_eq!(selected_http_worker(response).await, 0);
                let calls = fixture.calls.lock();
                assert_eq!(
                    calls
                        .iter()
                        .filter(|(_, path, _)| path.ends_with("/render"))
                        .count(),
                    if turn == 0 { 2 } else { 0 }
                );
                drop(calls);
                fixture.calls.lock().clear();
                if turn == 0 {
                    for _ in 0..8 {
                        fixture.workers[0].increment_load();
                    }
                }
            }
            // An unavailable binding must return to preparation and fresh selection.
            fixture.workers[0].set_healthy(false);
            let response = fixture
                .router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(selected_http_worker(response).await, 1);
            assert_eq!(
                fixture
                    .calls
                    .lock()
                    .iter()
                    .filter(|(_, path, _)| path.ends_with("/render"))
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn http_chat_shapes_preserve_full_render_and_dispatch_payloads() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        let requests = [
            serde_json::json!({"messages":[{"role":"user","content":"hello"}]}),
            serde_json::json!({"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"stream":true}),
            serde_json::json!({"messages":[{"role":"user","content":"call f"},{"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call-1","content":"done"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto","chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"},"reasoning_effort":"low"}),
        ];
        for body in requests {
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let forwarded = serde_json::to_value(&request).unwrap();
            let response = fixture
                .router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            if request.stream {
                assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
            }
            assert_eq!(selected_http_worker(response).await, 0);
            let calls = fixture.calls.lock();
            for (_, _, payload) in calls.iter().rev().take(3) {
                assert_eq!(*payload, forwarded);
            }
        }
        assert_eq!(fixture.workers[0].load(), 1);
    }

    #[tokio::test]
    async fn http_render_uses_each_workers_own_tokens_and_batch_prefixes() {
        let a = vec![1, 2, 3, 4, 5, 6];
        let b = vec![11, 12, 13, 14, 15, 16];
        let fixture = http_kv_fixture([vec![a.clone(), a], vec![b.clone(), b]], 1, true).await;
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt":["one","two"]})).unwrap();
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            1
        );
        assert_eq!(fixture.workers[1].load(), 1);
    }

    #[tokio::test]
    async fn multi_prompt_json_and_sse_do_not_report_prediction_error() {
        use crate::kv_index::observation::test_helpers::has_outcome;
        for transparent in [false, true] {
            for streaming in [false, true] {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let handle = recorder.handle();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                let ids = vec![1, 2, 3, 4, 5, 6];
                let fixture = http_kv_fixture(
                    [vec![ids.clone(), ids.clone()], vec![ids.clone(), ids]],
                    0,
                    true,
                )
                .await;
                let value = serde_json::json!({
                    "model": "kv-observation-test", "prompt": ["one", "two"], "stream": streaming
                });
                let response = if transparent {
                    fixture
                        .router
                        .route_transparent(None, "/v1/completions", &Method::POST, value)
                        .await
                } else {
                    let request: CompletionRequest = serde_json::from_value(value).unwrap();
                    fixture
                        .router
                        .route_typed_request(None, &request, "/v1/completions", None)
                        .await
                };
                assert!(response.status().is_success());
                if streaming {
                    assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
                }
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                if streaming {
                    assert!(std::str::from_utf8(&body).unwrap().contains("data: [DONE]"));
                } else {
                    assert_eq!(
                        serde_json::from_slice::<serde_json::Value>(&body).unwrap()["usage"]
                            ["prompt_tokens_details"]["cached_tokens"],
                        4
                    );
                }
                let metrics = handle.render();
                assert!(
                    has_outcome(&metrics, "unavailable", "multi_prompt_usage_not_aggregate"),
                    "transparent={transparent}, streaming={streaming}: {metrics}"
                );
                assert!(!metrics.contains("vllm_router_kv_cached_token_absolute_error"));
            }
        }
    }

    #[tokio::test]
    async fn transparent_kv_json_forwards_without_waiting_for_backend_eof() {
        use crate::kv_index::observation::test_helpers::has_outcome;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids.clone()]], 0, true).await;
        fixture.hold_json_open.store(true, Ordering::SeqCst);
        let initial_load = fixture.workers[0].load();
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            fixture.router.route_transparent(
                None,
                "/v1/completions",
                &Method::POST,
                serde_json::json!({"prompt": ids}),
            ),
        )
        .await
        .expect("response headers must not wait for the complete backend body");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(fixture.workers[0].load(), initial_load + 1);
        let mut body = response.into_body().into_data_stream();
        let bytes = tokio::time::timeout(Duration::from_secs(2), body.next())
            .await
            .expect("forward the first JSON chunk before backend EOF")
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["usage"]
                ["prompt_tokens_details"]["cached_tokens"],
            4
        );
        assert!(!handle
            .render()
            .contains("vllm_router_kv_actual_cached_tokens_count"));
        drop(body);
        assert_eq!(fixture.workers[0].load(), initial_load);
        let metrics = handle.render();
        assert!(
            has_outcome(&metrics, "unavailable", "attempt_cancelled"),
            "{metrics}"
        );
        assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
    }

    #[tokio::test]
    async fn http_preparation_fallback_and_cache_salt_do_not_claim_hits() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, false).await;
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            0
        );
        let request: CompletionRequest = serde_json::from_value(
            serde_json::json!({"prompt":[1,2,3,4,5,6],"cache_salt":"private"}),
        )
        .unwrap();
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            1
        );
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto"})).unwrap();
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/chat/completions", None)
                    .await
            )
            .await,
            1
        );
    }

    #[tokio::test]
    async fn failed_or_slow_render_keeps_other_workers_placement() {
        for slow in [false, true] {
            let ids = vec![1, 2, 3, 4, 5, 6];
            let cold = if slow { vec![] } else { vec![ids.clone()] };
            let fixture = http_kv_fixture([vec![ids], cold], 0, true).await;
            if !slow {
                fixture.servers[1].abort();
            }
            let request: CompletionRequest =
                serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
            let response = tokio::time::timeout(
                Duration::from_secs(2),
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None),
            )
            .await
            .expect("optional rendering must not wait for the slow worker");
            assert_eq!(selected_http_worker(response).await, 0);
        }
    }

    #[tokio::test]
    async fn cache_aware_keeps_prefix_placement_when_a_slow_render_fits_the_budget() {
        use axum::{extract::OriginalUri, routing::post};
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 0,
                max_tree_size: 1 << 20,
            },
        ));
        // Worker 0 renders slowly, as a busy vLLM server does; worker 1 is fast.
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        let mut servers = Vec::new();
        for (index, delay) in [(0usize, 300u64), (1, 0)] {
            let app = axum::Router::new().fallback(post(
                move |OriginalUri(uri): OriginalUri| async move {
                    if uri.path().ends_with("/render") {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                        return Json(serde_json::json!([{"token_ids":[1,2,3,4,5,6]}]))
                            .into_response();
                    }
                    Json(serde_json::json!({"worker": index, "choices": []})).into_response()
                },
            ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            servers.push(tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap()
            }));
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
            router.worker_registry.register(worker.clone());
            workers.push(worker);
        }
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
        // The first request has no history and load ties break at random, so
        // keep worker 1 busy to place the prompt on worker 0.
        workers[1].increment_load();
        assert_eq!(
            selected_http_worker(
                router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            0
        );
        workers[1].decrement_load();
        // Make worker 1 the least loaded worker for the repeated prompt.
        workers[0].increment_load();
        // With a budget shorter than the slow render, worker 0 has no tokens,
        // so its cached prefix cannot be compared and load decides.
        router.prefix_preparation_timeout = Duration::from_millis(100);
        assert_eq!(
            selected_http_worker(
                router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            1
        );
        // A budget that covers the slow render restores the prefix placement.
        router.prefix_preparation_timeout = Duration::from_secs(2);
        assert_eq!(
            selected_http_worker(
                router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            0
        );
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn http_preparation_only_contacts_the_selected_model_pool() {
        for transparent in [false, true] {
            let ids = vec![1, 2, 3, 4, 5, 6];
            let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
            fixture
                .router
                .worker_registry
                .remove_by_url(fixture.workers[1].url());
            fixture.router.worker_registry.register(Arc::new(
                BasicWorker::new(fixture.workers[1].url().into(), WorkerType::Regular)
                    .with_labels(HashMap::from([("model_id".into(), "other-model".into())])),
            ));
            let response = if transparent {
                fixture
                    .router
                    .route_transparent(
                        None,
                        "/v1/responses",
                        &Method::POST,
                        serde_json::json!({"model":fixture.workers[0].model_id(),"input":"hello"}),
                    )
                    .await
            } else {
                let request: CompletionRequest = serde_json::from_value(
                    serde_json::json!({"model":fixture.workers[0].model_id(), "prompt":"hello"}),
                )
                .unwrap();
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            };
            assert_eq!(selected_http_worker(response).await, 0);
            assert!(fixture
                .calls
                .lock()
                .iter()
                .all(|(worker, _, _)| *worker == 0));
        }
    }

    #[tokio::test]
    async fn transparent_responses_and_native_tokens_use_prefix_placement() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        for (path, body, expected) in [
            (
                "/v1/responses",
                serde_json::json!({"model":"served-model","input":"hello"}),
                0,
            ),
            (
                "/inference/v1/generate",
                serde_json::json!({"token_ids":[1,2,3,4,5,6]}),
                0,
            ),
            (
                "/generate",
                serde_json::json!({"input_ids":[1,2,3,4,5,6]}),
                0,
            ),
            (
                "/v1/responses",
                serde_json::json!({"input":"hello","previous_response_id":"previous"}),
                1,
            ),
        ] {
            assert_eq!(
                selected_http_worker(
                    fixture
                        .router
                        .route_transparent(None, path, &Method::POST, body)
                        .await
                )
                .await,
                expected
            );
        }
        assert_eq!(fixture.workers[0].load(), 1);
    }

    #[tokio::test]
    async fn transparent_completion_uses_prefix_receipt_and_releases_load() {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_transparent(
                        None,
                        "/v1/completions",
                        &Method::POST,
                        serde_json::json!({"prompt":[1,2,3,4,5,6]})
                    )
                    .await
            )
            .await,
            0
        );
        assert_eq!(fixture.workers[0].load(), 1);
    }

    fn test_kv_policy_config() -> crate::config::PolicyConfig {
        crate::config::PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        }
    }

    fn create_test_kv_router() -> Router {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = Arc::new(PolicyRegistry::new(test_kv_policy_config()));
        router
    }

    #[tokio::test]
    async fn stream_error_frame_settles_the_attempt_as_failed() {
        let (scheduler, dispatch) = settlement_scheduler(100).await;
        let completion = program_completion(&scheduler, dispatch);
        let observed = completion.clone();
        let chunks = vec![Ok::<_, axum::Error>(axum::body::Bytes::from(
            "data: {\"error\":\"gRPC stream closed before finish_info\"}\n\n",
        ))];
        let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
        let settled = settle_grpc_response(response, true, completion);
        let _ = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
        assert!(!observed.finished_success());
    }

    #[tokio::test]
    async fn producer_error_outcome_settles_the_attempt_as_failed() {
        let (scheduler, dispatch) = settlement_scheduler(100).await;
        let completion = program_completion(&scheduler, dispatch);
        completion.engine_observer().record_error();
        let observed = completion.clone();
        let chunks = vec![Ok::<_, axum::Error>(axum::body::Bytes::from(
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        ))];
        let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
        let settled = settle_grpc_response(response, true, completion);
        let _ = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
        assert!(!observed.finished_success());
    }

    async fn settlement_scheduler(
        estimated_tokens: usize,
    ) -> (
        Arc<ProgramScheduler>,
        crate::program_scheduling::ProgramDispatch,
    ) {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        let target = crate::program_scheduling::ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        };
        let identity = crate::program_scheduling::ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({
                "vllm_xargs": {"agentic_context": {
                    "program_id": "program-a",
                    "expected_resume": true
                }}
            })),
            Some("model-a"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(
                identity,
                crate::program_scheduling::ContextTokens::estimated(estimated_tokens),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        (scheduler, dispatch)
    }

    fn program_completion(
        scheduler: &Arc<ProgramScheduler>,
        dispatch: crate::program_scheduling::ProgramDispatch,
    ) -> ProgramCompletion {
        let estimator = Arc::new(crate::token_estimator::MomentumTokenEstimator::default());
        let (_, calibration) = estimator.estimate(
            crate::token_estimator::TokenEstimateScope::new("model-a", "/v1/chat/completions"),
            &"x".repeat(400),
        );
        ProgramCompletion::new(scheduler.clone(), dispatch, estimator, calibration)
    }

    #[tokio::test]
    async fn streaming_program_attempt_settles_after_the_last_chunk() {
        let (scheduler, dispatch) = settlement_scheduler(100).await;
        let completion = program_completion(&scheduler, dispatch);
        let chunks = vec![
            Ok::<_, axum::Error>(axum::body::Bytes::from(
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            )),
            Ok(axum::body::Bytes::from(
                "data: {\"usage\":{\"prompt_tokens\":123,\"completion_tokens\":7}}\n\n",
            )),
            Ok(axum::body::Bytes::from("data: [DONE]\n\n")),
        ];
        let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
        let settled = settle_grpc_response(response, true, completion);
        let body = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
        assert!(body.ends_with(b"data: [DONE]\n\n"));
        // The Engine's own prompt count replaces the arrival estimate.
        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 123);
    }

    #[tokio::test]
    async fn buffered_program_attempt_settles_at_header_time_with_producer_usage() {
        let (scheduler, dispatch) = settlement_scheduler(100).await;
        let completion = program_completion(&scheduler, dispatch);
        // The gRPC collect path recorded the Engine counts before returning.
        completion.engine_observer().record_usage(EngineUsage {
            prompt_tokens: Some(177),
            completion_tokens: 3,
        });
        let response = Response::new(Body::from(
            "{\"usage\":{\"prompt_tokens\":177,\"completion_tokens\":3}}",
        ));
        let settled = settle_grpc_response(response, false, completion);
        let body = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("\"prompt_tokens\":177"));
        // Growth is applied immediately; a smaller estimated observation would
        // keep the two-observation shrink rule instead.
        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 177);
    }

    fn create_test_regular_router() -> Router {
        // Create registries
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::types::PolicyConfig::RoundRobin,
        ));

        // Register test workers
        let worker1 = BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://worker2:8080".to_string(), WorkerType::Regular);
        worker_registry.register(Arc::new(worker1));
        worker_registry.register(Arc::new(worker2));

        let (_, rx) = tokio::sync::watch::channel(HashMap::new());
        Router {
            epd: None,
            worker_registry,
            policy_registry,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            intra_node_data_parallel_size: 1,
            api_key: None,
            client: Client::new(),
            sse_forward_stall_timeout: Duration::from_secs(
                crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            ),
            retry_config: RetryConfig::default(),
            circuit_breaker_config: CircuitBreakerConfig::default(),
            health_config: HealthConfig::default(),
            frontend: crate::backend::EngineFrontend::new(),
            _worker_loads: Arc::new(rx),
            _load_monitor_handle: None,
            kv_index_supervisor: None,
            kv_reconcile_handle: None,
            kv_membership: Default::default(),
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            prefix_preparation_timeout: Duration::from_secs(1),
            program_scheduler: None,
            _program_observation_handle: None,
            program_targets_cache: Mutex::new(HashMap::new()),
            program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
        }
    }

    fn create_test_grpc_router() -> Router {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::types::PolicyConfig::RoundRobin,
        ));

        let worker = BasicWorker::new("grpc://127.0.0.1:15002".to_string(), WorkerType::Regular);
        worker_registry.register(Arc::new(worker));

        let (_, rx) = tokio::sync::watch::channel(HashMap::new());
        Router {
            worker_registry,
            policy_registry,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            intra_node_data_parallel_size: 1,
            api_key: None,
            client: Client::new(),
            sse_forward_stall_timeout: Duration::from_secs(
                crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            ),
            retry_config: RetryConfig::default(),
            circuit_breaker_config: CircuitBreakerConfig::default(),
            health_config: HealthConfig::default(),
            frontend: crate::backend::EngineFrontend::new(),
            epd: None,
            _worker_loads: Arc::new(rx),
            _load_monitor_handle: None,
            kv_index_supervisor: None,
            kv_reconcile_handle: None,
            kv_membership: Default::default(),
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            prefix_preparation_timeout: Duration::from_secs(1),
            program_scheduler: None,
            _program_observation_handle: None,
            program_targets_cache: Mutex::new(HashMap::new()),
            program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
        }
    }

    #[tokio::test]
    async fn discovered_served_names_keep_transparent_program_fallback() {
        use axum::{routing::get, Json};
        use std::sync::atomic::{AtomicBool, Ordering};

        let models_available = Arc::new(AtomicBool::new(true));
        let available = models_available.clone();
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(move |headers: HeaderMap| {
                    let available = available.clone();
                    async move {
                        assert_eq!(headers["authorization"], "Bearer secret");
                        assert_eq!(headers["X-data-parallel-rank"], "1");
                        let status = if available.load(Ordering::Relaxed) {
                            StatusCode::OK
                        } else {
                            StatusCode::SERVICE_UNAVAILABLE
                        };
                        (
                            status,
                            Json(serde_json::json!({"data": [
                                {"id": "adapter", "parent": "base-model"},
                                {"id": "base-model", "parent": null},
                                {"id": "served-alias"}
                            ]})),
                        )
                    }
                }),
            )
            .route(
                "/get_server_info",
                get(|| async {
                    Json(serde_json::json!({
                        "kv_block_size": 16, "served_model_aliases": ["metadata-alias"]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let labels = crate::kv_index::discovery::served_model_labels(
            &reqwest::Client::new(),
            &url,
            Some("secret"),
            Some(1),
            None,
        )
        .await;
        let worker = BasicWorker::new(url.clone(), WorkerType::Regular).with_labels(labels);
        assert_eq!(worker.model_id(), "unknown");
        assert!(crate::kv_index::discovery::worker_serves_base_model(
            &worker,
            "base-model"
        ));
        assert!(crate::kv_index::discovery::worker_serves_base_model(
            &worker,
            "served-alias"
        ));
        assert!(crate::kv_index::discovery::worker_serves_base_model(
            &worker,
            "metadata-alias"
        ));
        assert!(!crate::kv_index::discovery::worker_serves_base_model(
            &worker, "adapter"
        ));

        let router = create_test_regular_router();
        router.worker_registry.register(Arc::new(worker));
        for name in ["base-model", "served-alias", "adapter"] {
            let pool = router.resolved_program_model_pool(Some(name));
            assert_eq!(pool.scheduler_key, PROGRAM_MODEL_POOL_FALLBACK);
            assert_eq!(router.program_targets_for_model(&pool).len(), 3);
        }
        models_available.store(false, Ordering::Relaxed);
        let labels = crate::kv_index::discovery::served_model_labels(
            &reqwest::Client::new(),
            &url,
            Some("secret"),
            Some(1),
            None,
        )
        .await;
        let worker = BasicWorker::new(url, WorkerType::Regular).with_labels(labels);
        assert!(crate::kv_index::discovery::worker_serves_base_model(
            &worker,
            "metadata-alias"
        ));
        assert!(!crate::kv_index::discovery::worker_serves_base_model(
            &worker, "adapter"
        ));
        server.abort();
    }

    #[tokio::test]
    async fn served_model_alias_probe_queries_the_model_list_only_once() {
        use axum::{routing::get, Json};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let requests = Arc::new(AtomicUsize::new(0));
        let count = requests.clone();
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(move || async move {
                    count.fetch_add(1, Ordering::Relaxed);
                    Json(serde_json::json!({"data": [{"id": "model"}]}))
                }),
            )
            .route(
                "/metrics",
                get(|| async { "vllm:cache_config_info{block_size=\"16\",engine=\"0\"} 1.0\n" }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let labels =
            crate::kv_index::discovery::served_model_labels(&Client::new(), &url, None, None, None)
                .await;
        assert_eq!(labels["served_model_aliases"], "model");
        assert_eq!(requests.load(Ordering::Relaxed), 1);
        server.abort();
    }

    #[tokio::test]
    async fn monitored_routes_reject_full_before_forwarding() {
        let mut fixture =
            http_kv_fixture([vec![vec![1, 2, 3, 4]], vec![vec![1, 2, 3, 4]]], 0, true).await;
        let (supervisor, _signals) =
            crate::kv_index::KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
        fixture.router.kv_index_supervisor = Some(Arc::new(supervisor));
        let chat = serde_json::json!({
            "model": "local", "messages": [],
            "vllm_xargs": {"kv_cache_report_mode": "full"}
        });
        let response = fixture
            .router
            .route_typed_request(
                None,
                &serde_json::from_value::<ChatCompletionRequest>(chat.clone()).unwrap(),
                "/v1/chat/completions",
                None,
            )
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let completion = serde_json::json!({
            "model": "local", "prompt": [1, 2, 3, 4],
            "vllm_xargs": {"kv_cache_report_mode": "full"}
        });
        let raw = bytes::Bytes::from(serde_json::to_vec(&completion).unwrap());
        let response = fixture
            .router
            .route_completion_raw(
                None,
                Arc::new(serde_json::from_slice(&raw).unwrap()),
                raw,
                None,
            )
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = fixture
            .router
            .route_transparent(None, "/custom", &Method::POST, chat.clone())
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(fixture.calls.lock().is_empty());

        fixture.router.kv_index_supervisor = None;
        let response = fixture
            .router
            .route_transparent(None, "/custom", &Method::POST, chat)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!fixture.calls.lock().is_empty());
    }

    #[test]
    fn program_targets_cache_tracks_worker_registry_revision() {
        let router = create_test_regular_router();
        let all_pool = router.resolved_program_model_pool(None);
        let first = router.program_targets_for_model(&all_pool);
        let second = router.program_targets_for_model(&all_pool);
        assert!(Arc::ptr_eq(&first, &second));

        let first_missing_pool = router.resolved_program_model_pool(Some("missing-a"));
        let second_missing_pool = router.resolved_program_model_pool(Some("missing-b"));
        assert_eq!(
            first_missing_pool.scheduler_key,
            PROGRAM_MODEL_POOL_FALLBACK
        );
        assert_eq!(first_missing_pool, second_missing_pool);
        let first_miss = router.program_targets_for_model(&first_missing_pool);
        let second_miss = router.program_targets_for_model(&second_missing_pool);
        assert!(Arc::ptr_eq(&first_miss, &second_miss));
        assert_eq!(first_miss.len(), 2);

        let literal_unknown = router.resolved_program_model_pool(Some("unknown"));
        assert_eq!(
            literal_unknown.scheduler_key,
            format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}unknown")
        );
        assert_ne!(
            literal_unknown.scheduler_key,
            first_missing_pool.scheduler_key
        );
        assert_eq!(router.program_targets_for_model(&literal_unknown).len(), 2);

        router.worker_registry.register(Arc::new(BasicWorker::new(
            "http://worker3:8080".to_string(),
            WorkerType::Regular,
        )));
        let third = router.program_targets_for_model(&all_pool);
        assert!(!Arc::ptr_eq(&first, &third));
        assert_eq!(third.len(), 3);
    }

    #[test]
    fn observation_refreshes_tracked_pools_without_request_arrival() {
        let registry = WorkerRegistry::new();
        let mut labels = HashMap::new();
        labels.insert("model_id".to_string(), "model-a".to_string());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new("http://worker-a:8080".to_string(), WorkerType::Regular)
                .with_labels(labels),
        );
        registry.register(worker.clone());

        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let named_model_a = format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}model-a");
        scheduler.sync_targets(PROGRAM_MODEL_POOL_ALL, &[]);
        scheduler.sync_targets(&named_model_a, &[]);
        scheduler.sync_targets(PROGRAM_MODEL_POOL_FALLBACK, &[]);
        Router::sync_program_targets_from_registry(&scheduler, &registry);

        assert_eq!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).len(), 1);
        assert_eq!(scheduler.targets(&named_model_a).len(), 1);
        assert!(scheduler.targets(PROGRAM_MODEL_POOL_FALLBACK).is_empty());

        worker.set_healthy(false);
        registry.notify_worker_state_change();
        Router::sync_program_targets_from_registry(&scheduler, &registry);
        assert!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).is_empty());
        assert!(scheduler.targets(&named_model_a).is_empty());

        registry.remove_by_url("http://worker-a:8080");
        Router::sync_program_targets_from_registry(&scheduler, &registry);
        assert!(scheduler.all_targets().is_empty());
    }

    #[test]
    fn observation_refresh_retries_registry_change_across_install_boundary() {
        let registry = WorkerRegistry::new();
        let worker_url = "http://worker-a:8080";
        registry.register(Arc::new(BasicWorker::new(
            worker_url.to_string(),
            WorkerType::Regular,
        )));

        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        scheduler.sync_targets(PROGRAM_MODEL_POOL_ALL, &[]);

        let mut removed = false;
        Router::sync_program_targets_from_registry_with_hook(&scheduler, &registry, || {
            if !removed {
                registry.remove_by_url(worker_url);
                removed = true;
            }
        });

        assert!(removed);
        assert!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).is_empty());
        assert!(scheduler.all_targets().is_empty());
    }

    #[test]
    fn test_router_get_worker_urls_regular() {
        let router = create_test_regular_router();
        let urls = router.get_worker_urls();

        assert_eq!(urls.len(), 2);
        assert!(urls.contains(&"http://worker1:8080".to_string()));
        assert!(urls.contains(&"http://worker2:8080".to_string()));
    }

    #[test]
    fn test_select_first_worker_regular() {
        let router = create_test_regular_router();
        let result = router.select_first_worker();

        assert!(result.is_ok());
        let url = result.unwrap();
        // DashMap doesn't guarantee order, so just check we get one of the workers
        assert!(url == "http://worker1:8080" || url == "http://worker2:8080");
    }

    #[test]
    fn test_select_first_worker_skips_unhealthy() {
        let router = create_test_regular_router();
        // Mark worker1 unhealthy; select_first_worker must not return it.
        for w in router.worker_registry.get_all() {
            if w.url() == "http://worker1:8080" {
                w.set_healthy(false);
            }
        }
        let result = router.select_first_worker();
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "http://worker2:8080");
    }

    #[test]
    fn test_select_first_worker_skips_circuit_open() {
        let router = create_test_regular_router();
        // Worker1 stays healthy but its circuit is forced open.
        for w in router.worker_registry.get_all() {
            if w.url() == "http://worker1:8080" {
                for _ in 0..5 {
                    w.record_outcome(false);
                }
                assert!(w.is_healthy()); // Still healthy
                assert!(!w.is_available()); // But circuit is open
            }
        }
        let result = router.select_first_worker();
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "http://worker2:8080");
    }

    #[test]
    fn test_select_first_worker_all_unhealthy() {
        let router = create_test_regular_router();
        for w in router.worker_registry.get_all() {
            w.set_healthy(false);
        }
        let result = router.select_first_worker();
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_grpc_health_generate_is_explicitly_not_implemented() {
        let router = create_test_grpc_router();
        let response = router.health_generate(Request::new(Body::empty())).await;
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(body.contains("not implemented for gRPC workers"));
    }

    #[tokio::test]
    async fn test_add_worker_rejects_mixed_scheme() {
        let router = create_test_regular_router();
        let err = router
            .add_worker("grpc://127.0.0.1:50051")
            .await
            .unwrap_err();
        assert!(err.contains("mixed"), "{err}");
    }

    /// An axum backend that echoes the header names and values it received, so a
    /// test can assert on what actually reached the worker.
    async fn spawn_header_echo_backend() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        use axum::Json;
        let app = axum::Router::new().fallback(|headers: HeaderMap| async move {
            let mut echoed: HashMap<String, Vec<String>> = HashMap::new();
            for (name, value) in headers.iter() {
                if let Ok(value) = value.to_str() {
                    echoed
                        .entry(name.to_string())
                        .or_default()
                        .push(value.to_string());
                }
            }
            Json(echoed)
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (address, server)
    }

    fn router_pointing_at(address: std::net::SocketAddr) -> Router {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(Arc::new(BasicWorker::new(
            format!("http://{address}"),
            WorkerType::Regular,
        )));
        router
    }

    /// The transparent path with EPD enabled has to apply the same header policy
    /// as every other forwarding path. Its own skip list only covered
    /// host/content-length/content-type/connection/transfer-encoding, so
    /// `keep-alive`, `te`, `upgrade`, `proxy-authorization` and whatever the
    /// client's `Connection` named still went through to the worker.
    #[tokio::test]
    async fn transparent_epd_path_sanitizes_client_headers() {
        let (address, server) = spawn_header_echo_backend().await;
        let mut router = router_pointing_at(address);
        router.epd = Some(super::super::epd::EncoderStage::new(
            crate::config::EpdConfig {
                encoder_urls: vec!["http://unused".into()],
                consumer_zmq_addrs: Default::default(),
            },
        ));
        let mut headers = HeaderMap::new();
        headers.insert("keep-alive", "timeout=5".parse().unwrap());
        headers.insert("te", "trailers".parse().unwrap());
        headers.insert("upgrade", "websocket".parse().unwrap());
        headers.insert("proxy-authorization", "Basic c2VjcmV0".parse().unwrap());
        headers.insert("connection", "X-Internal".parse().unwrap());
        headers.insert("x-internal", "must-not-leak".parse().unwrap());
        headers.insert("x-session-id", "sticky-1".parse().unwrap());

        // /v1/responses is not handed to the encoder, so this exercises the
        // forwarding loop itself.
        let response = router
            .route_transparent(
                Some(&headers),
                "/v1/responses",
                &Method::POST,
                serde_json::json!({"model": "m"}),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
        for name in [
            "keep-alive",
            "te",
            "upgrade",
            "proxy-authorization",
            "connection",
            "x-internal",
        ] {
            assert!(
                !echoed.contains_key(name),
                "{name} reached the worker: {echoed:?}"
            );
        }
        assert_eq!(echoed["x-session-id"], vec!["sticky-1"]);
        server.abort();
    }

    fn dp_router_pointing_at(address: std::net::SocketAddr, dp_rank: usize) -> Router {
        let mut router = create_test_regular_router();
        router.intra_node_data_parallel_size = 2;
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router
            .worker_registry
            .register(Arc::new(crate::core::DPAwareWorker::new(
                format!("http://{address}"),
                dp_rank,
                2,
                WorkerType::Regular,
            )));
        router
    }

    /// With DP size > 1 the router owns X-data-parallel-rank. reqwest appends
    /// headers and vLLM reads the first value, so a client copy must not be
    /// forwarded on the Messages typed-dispatch path.
    #[tokio::test]
    async fn messages_dp_rank_header_is_router_owned() {
        let (address, server) = spawn_header_echo_backend().await;
        let router = dp_router_pointing_at(address, 1);
        let mut headers = HeaderMap::new();
        headers.insert("x-data-parallel-rank", "7".parse().unwrap());
        headers.insert("x-session-id", "sticky-1".parse().unwrap());
        let body: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();

        let response = router.route_messages(Some(&headers), &body, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(echoed["x-data-parallel-rank"], vec!["1"], "{echoed:?}");
        assert_eq!(echoed["x-session-id"], vec!["sticky-1"]);
        server.abort();
    }

    /// The transparent EPD path forwards client headers too, so it applies the
    /// same rule for the worker's DP rank.
    #[tokio::test]
    async fn transparent_epd_dp_rank_header_is_router_owned() {
        let (address, server) = spawn_header_echo_backend().await;
        let mut router = dp_router_pointing_at(address, 1);
        router.epd = Some(super::super::epd::EncoderStage::new(
            crate::config::EpdConfig {
                encoder_urls: vec!["http://unused".into()],
                consumer_zmq_addrs: Default::default(),
            },
        ));
        let mut headers = HeaderMap::new();
        headers.insert("x-data-parallel-rank", "7".parse().unwrap());

        let response = router
            .route_transparent(
                Some(&headers),
                "/v1/responses",
                &Method::POST,
                serde_json::json!({"model": "m"}),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(echoed["x-data-parallel-rank"], vec!["1"], "{echoed:?}");
        server.abort();
    }

    #[tokio::test]
    async fn transparent_epd_records_request_metrics() {
        use axum::{routing::post, Json};
        use serde_json::{json, Value};

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                if body["fail"] == true {
                    (StatusCode::BAD_REQUEST, "invalid request").into_response()
                } else if body["stream"] == true {
                    ([("content-type", "text/event-stream")], "data: [DONE]\n\n").into_response()
                } else {
                    Json(json!({"choices": []})).into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router
            .worker_registry
            .register(Arc::new(BasicWorker::new(url, WorkerType::Regular)));
        router.epd = Some(super::super::epd::EncoderStage::new(
            crate::config::EpdConfig {
                encoder_urls: vec!["http://unused".into()],
                consumer_zmq_addrs: Default::default(),
            },
        ));
        for (body, status) in [
            (json!({"messages": []}), StatusCode::OK),
            (json!({"messages": [], "stream": true}), StatusCode::OK),
            (
                json!({"messages": [], "fail": true}),
                StatusCode::BAD_REQUEST,
            ),
            (json!({"messages": null}), StatusCode::BAD_REQUEST),
        ] {
            let response = router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, body)
                .await;
            assert_eq!(response.status(), status);
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
        }
        let exported = handle.render();
        assert!(exported.contains("vllm_router_requests_total{route=\"/v1/chat/completions\"} 2"));
        assert!(exported.contains("vllm_router_generate_duration_seconds_count 2"));
        for error in ["encoder_error", "backend_error"] {
            assert!(
                exported
                    .lines()
                    .any(|line| line.starts_with("vllm_router_request_errors_total{")
                        && line.contains(&format!("error_type=\"{error}\""))
                        && line.ends_with(" 1")),
                "{exported}"
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn grpc_completion_transport_failure_releases_load() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("grpc://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        drop(listener);
        let mut router = create_test_kv_router();
        router.worker_registry.register(worker.clone());
        router.retry_config.max_retries = 0;
        router.pin_test_token_ids(vec![9]);
        let raw = bytes::Bytes::from_static(b"{\"model\":\"qwen3\",\"prompt\":[1,2,3]}");
        let request = serde_json::from_slice(&raw).unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            router.route_completion_raw(None, Arc::new(request), raw, None),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        drop(response);
        assert_eq!(worker.load(), 0);
    }

    #[tokio::test]
    async fn unsupported_grpc_route_does_not_leak_tracked_load() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://127.0.0.1:1".into(),
            WorkerType::Regular,
        ));
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }));
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        for _ in 0..3 {
            let response = router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(worker.load(), 0);
        }
    }

    #[tokio::test]
    async fn cancelled_transparent_backend_header_wait_releases_worker_load() {
        use axum::routing::post;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let request_started = Arc::new(tokio::sync::Notify::new());
        let handler_started = request_started.clone();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let request_started = handler_started.clone();
                async move {
                    request_started.notify_one();
                    std::future::pending::<Response>().await
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }));

        let request = serde_json::json!({"messages": []});
        let dispatch = tokio::spawn(async move {
            router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
                .await
        });
        request_started.notified().await;
        assert_eq!(
            worker.load(),
            1,
            "admitted request must count while awaiting headers"
        );

        dispatch.abort();
        assert!(dispatch.await.unwrap_err().is_cancelled());
        assert_eq!(
            worker.load(),
            0,
            "cancellation must release the admission load"
        );
        server.abort();
    }

    #[tokio::test]
    async fn streaming_body_holds_load_until_consumed_or_dropped() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://worker:50051".to_string(),
            WorkerType::Regular,
        ));

        worker.increment_load();
        let response =
            hold_load_until_body_done(Response::new(Body::from("complete")), worker.clone(), None);
        assert_eq!(worker.load(), 1);
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(worker.load(), 0);

        worker.increment_load();
        let response =
            hold_load_until_body_done(Response::new(Body::from("cancelled")), worker.clone(), None);
        assert_eq!(worker.load(), 1);
        drop(response);
        assert_eq!(worker.load(), 0);
    }

    #[test]
    fn first_tracked_request_survives_same_url_handoff() {
        use crate::config::WorkerMetricLabel;
        use crate::core::{BasicWorker, WorkerRegistry, WorkerType};

        let url = "http://same";
        for (mode, label) in [
            (WorkerMetricLabel::Slot, "0"),
            (WorkerMetricLabel::Url, url),
        ] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let registry = WorkerRegistry::with_metric_label(mode);
            let worker = || Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
            let old = worker();
            registry.register(old.clone());
            // Replace between reservation and guard construction in from_selection.
            old.increment_load();
            registry.register(worker());
            let request = RequestLoadGuard::new(Some(old), None);
            let check = |n: usize| {
                let text = handle.render();
                for metric in ["worker_load", "running_requests"] {
                    let sample = format!(r#"vllm_router_{metric}{{worker="{label}"}} {n}"#);
                    assert!(text.lines().any(|line| line == sample), "{text}");
                }
            };
            check(1);
            drop(request);
            check(0);
        }
    }

    fn admitted_kv_load(
        worker: Arc<dyn Worker>,
        manager: Arc<crate::policies::InMemorySlotManager>,
        target: crate::kv_index::RoutableTarget,
    ) -> RequestLoadGuard {
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 64);
        worker.increment_load();
        RequestLoadGuard::new(
            Some(worker),
            Some(KvRequestSlot::new(manager, target, 64, None)),
        )
    }

    #[tokio::test]
    async fn unsupported_completion_stream_keeps_raw_body_and_output_lifecycle() {
        let mut fixture = completion_response_fixture().await;
        let policy = fixture.router.policy_registry.get_default_policy();
        assert_eq!(policy.name(), "kv_aware");
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let manager = kv.slot_manager().unwrap();
        let target = kv.target_for_worker(fixture.worker.as_ref());
        for echo in [false, true] {
            let raw = bytes::Bytes::from(format!(
                " {{ \"model\": \"qwen3\", \"prompt\": \"hello world\", \"cache_salt\": \"tenant\", \"stream\": true, \"echo\": {echo} }}\n"
            ));
            let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
            let (tx, rx) =
                tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
            fixture
                .responses
                .send(Response::new(Body::from_stream(
                    UnboundedReceiverStream::new(rx),
                )))
                .unwrap();
            let response = tokio::time::timeout(
                Duration::from_secs(5),
                fixture
                    .router
                    .route_completion_raw(None, Arc::new(request), raw.clone(), None),
            )
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
                    .await
                    .unwrap()
                    .unwrap(),
                raw
            );
            let mut body = response.into_body().into_data_stream();
            for chunk in [
                b": comment containing data: [DONE]\n\n".as_slice(),
                b"data: {\"choices\":[{\"text\":\"output or echo\"}]}\n\n".as_slice(),
            ] {
                tx.send(Ok(bytes::Bytes::from_static(chunk))).unwrap();
                let received = tokio::time::timeout(Duration::from_secs(5), body.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert!(received.ends_with(chunk));
                assert_eq!(
                    fixture.worker.load(),
                    1,
                    "fallback must retain Completion observation"
                );
                assert_eq!(
                    manager.sample(&target),
                    crate::policies::LoadSample {
                        active_prefill_tokens: 0,
                        active_requests: 1,
                    },
                    "Unsupported has no token credit, but its request remains active"
                );
            }
            drop(body);
            drop(tx);
            assert_eq!(fixture.worker.load(), 0);
            assert_eq!(
                manager.sample(&target),
                crate::policies::LoadSample::default()
            );
        }
    }

    #[tokio::test]
    async fn http_completion_stream_requires_complete_model_output() {
        let fixture = completion_response_fixture().await;
        let worker = fixture.worker.clone();
        let (tx, rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
        fixture
            .responses
            .send(Response::new(Body::from_stream(
                UnboundedReceiverStream::new(rx),
            )))
            .unwrap();
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from(worker.url()),
            dp_rank: 0,
        };
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
        worker.increment_load();
        let unrelated = RequestLoadGuard::new(
            Some(worker.clone()),
            Some(KvRequestSlot::new(manager.clone(), target.clone(), 7, None)),
        );
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "prompt": [1], "stream": true, "echo": false,
        }))
        .unwrap();
        let completion = CompletionRoute {
            cache_read_fallback: None,
            raw_body: None,
            echo: request.echo,
        };
        let response = fixture
            .router
            .send_typed_request(
                &request,
                TypedDispatch {
                    headers: None,
                    route: "/v1/completions",
                    worker_url: worker.url(),
                    is_stream: true,
                    worker_key_overrides_auth: false,
                    completion: Some(&completion),
                    load,
                    prepared: None,
                    history: None,
                    request_body: None,
                    traffic: None,
                },
                None,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        for chunk in [
            ": heartbeat\r\n\r\n",
            "\n\n",
            "data: {\"choices\":[{\"text\":\"\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":0}}\n\n",
            "data: {\"choices\":[{\"text\":\"generated",
        ] {
            tx.send(Ok(bytes::Bytes::from_static(chunk.as_bytes())))
                .unwrap();
            let bytes = tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(
                bytes.ends_with(chunk.as_bytes()),
                "raw backend bytes must be forwarded"
            );
            assert_eq!(
                crate::policies::LoadProvider::sample(manager.as_ref(), &target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 71,
                    active_requests: 2
                },
                "non-output chunk must retain prefill: {chunk:?}",
            );
            assert_eq!(worker.load(), 2);
        }
        tx.send(Ok(bytes::Bytes::from_static(b"\"}]}\r\n\r\n")))
            .unwrap();
        body.next().await.unwrap().unwrap();
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 2
            },
        );
        for chunk in [
            "data: {\"choices\":[{\"text\":\"again\"}]}\n\n",
            ": keepalive containing data: [DONE]\n\n",
            "data: [DONE]\n\n",
        ] {
            tx.send(Ok(bytes::Bytes::from_static(chunk.as_bytes())))
                .unwrap();
            body.next().await.unwrap().unwrap();
            assert_eq!(worker.load(), 2, "only EOF/drop releases the request");
            assert_eq!(
                crate::policies::LoadProvider::sample(manager.as_ref(), &target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 7,
                    active_requests: 2
                },
            );
        }
        drop(tx);
        assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .is_none());
        assert_eq!(worker.load(), 1);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1
            },
        );
        drop(unrelated);
        assert_eq!(worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
    }

    #[tokio::test]
    async fn http_completion_output_frame_marker_prevents_first_byte_decode() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://completion-marker".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from(worker.url()),
            dp_rank: 0,
        };
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let (mut producer, consumer) = crate::backend::stream_output::output_frame_tracking();
        let (forward, body_stream) =
            sse_forward_channel(Duration::from_secs(5), worker.url(), "/v1/completions");
        assert_eq!(
            emit_http_first_sse(&forward, &serde_json::json!({}), Some(&mut producer)).await,
            HandOff::Sent
        );
        assert!(
            producer
                .send_bounded(
                    &forward.tx,
                    bytes::Bytes::from_static(b"data: {\"choices\":[{\"text\":\"output\"}]}\n\n"),
                    true
                )
                .await
        );
        let response = hold_request_load_with_output_frame(
            Response::new(Body::from_stream(body_stream)),
            load,
            None,
            Some(consumer),
        );
        let mut body = response.into_body().into_data_stream();
        body.next().await.unwrap().unwrap();
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 64,
                active_requests: 1
            }
        );
        body.next().await.unwrap().unwrap();
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 0,
                active_requests: 1
            }
        );
        assert_eq!(worker.load(), 1);
        drop(body);
        assert_eq!(worker.load(), 0);
    }

    #[tokio::test]
    async fn dropping_load_tracked_sse_response_records_client_gone_once() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let fixture = completion_response_fixture().await;
        let metric =
            "vllm_router_sse_forward_stops_total{route=\"/v1/completions\",reason=\"client_gone\"}";
        let disconnect_count = || {
            handle
                .render()
                .lines()
                .find_map(|line| {
                    line.strip_prefix(metric)
                        .map(|value| value.trim().parse::<u64>().unwrap())
                })
                .unwrap_or_default()
        };

        for disconnect in [false, true] {
            let (tx, rx) =
                tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
            fixture
                .responses
                .send(Response::new(Body::from_stream(
                    UnboundedReceiverStream::new(rx),
                )))
                .unwrap();
            let raw =
                bytes::Bytes::from_static(br#"{"model":"qwen3","prompt":"hello","stream":true}"#);
            let request = serde_json::from_slice(&raw).unwrap();
            let response = tokio::time::timeout(
                Duration::from_secs(5),
                fixture
                    .router
                    .route_completion_raw(None, Arc::new(request), raw, None),
            )
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.into_body().into_data_stream();
            tx.send(Ok(bytes::Bytes::from_static(
                b"data: {\"choices\":[{\"text\":\"first frame\"}]}\n\n",
            )))
            .unwrap();
            tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();

            if disconnect {
                assert_eq!(fixture.worker.load(), 1);
                // Keep the upstream stream open. The producer is waiting for
                // input and cannot observe a failed send before it is aborted.
                drop(body);
                assert_eq!(fixture.worker.load(), 0);
                assert_eq!(disconnect_count(), 1);
                tokio::time::timeout(Duration::from_secs(5), tx.closed())
                    .await
                    .expect("dropping the response must cancel the upstream stream");
                assert_eq!(disconnect_count(), 1);
            } else {
                drop(tx);
                assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
                    .await
                    .unwrap()
                    .is_none());
                drop(body);
                assert_eq!(disconnect_count(), 0);
            }
        }
    }

    #[tokio::test]
    async fn http_completion_nonoutput_cancel_and_error_isolate_admitted_load() {
        let mut fixture = completion_response_fixture().await;
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from(fixture.worker.url()),
            dp_rank: 0,
        };
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
        fixture.worker.increment_load();
        let unrelated = RequestLoadGuard::new(
            Some(fixture.worker.clone()),
            Some(KvRequestSlot::new(manager.clone(), target.clone(), 7, None)),
        );
        for (case, echo, fail_body, status) in [
            ("cancel", false, false, StatusCode::OK),
            ("read_error", false, true, StatusCode::OK),
            ("echo", true, false, StatusCode::OK),
            ("http_error", false, false, StatusCode::BAD_REQUEST),
        ] {
            let (tx, rx) =
                tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
            let mut backend_response =
                Response::new(Body::from_stream(UnboundedReceiverStream::new(rx)));
            *backend_response.status_mut() = status;
            fixture.responses.send(backend_response).unwrap();
            let load = admitted_kv_load(fixture.worker.clone(), manager.clone(), target.clone());
            let request: CompletionRequest = serde_json::from_value(
                serde_json::json!({ "prompt": [1], "stream": true, "echo": echo }),
            )
            .unwrap();
            let completion = CompletionRoute {
                cache_read_fallback: None,
                raw_body: None,
                echo,
            };
            let response = fixture
                .router
                .send_typed_request(
                    &request,
                    TypedDispatch {
                        headers: None,
                        route: "/v1/completions",
                        worker_url: fixture.worker.url(),
                        is_stream: true,
                        worker_key_overrides_auth: false,
                        completion: Some(&completion),
                        load,
                        prepared: None,
                        history: None,
                        request_body: None,
                        traffic: None,
                    },
                    None,
                )
                .await;
            tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
                .await
                .unwrap()
                .unwrap();
            let mut body = response.into_body().into_data_stream();
            let chunk = if echo || !status.is_success() {
                b"data: {\"choices\":[{\"text\":\"not proven generated output\"}]}\n\n".as_slice()
            } else {
                b": comment containing data: [DONE]\n\n".as_slice()
            };
            tx.send(Ok(bytes::Bytes::from_static(chunk))).unwrap();
            tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(fixture.worker.load(), 2, "{case}");
            assert_eq!(
                crate::policies::LoadProvider::sample(manager.as_ref(), &target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 71,
                    active_requests: 2
                },
                "{case}"
            );
            if fail_body {
                tx.send(Err(std::io::Error::other("broken backend body")))
                    .unwrap();
                assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .is_err());
            }
            drop(body);
            drop(tx);
            assert_eq!(fixture.worker.load(), 1, "{case}");
            assert_eq!(
                crate::policies::LoadProvider::sample(manager.as_ref(), &target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 7,
                    active_requests: 1
                },
                "{case}"
            );
        }
        drop(unrelated);
        assert_eq!(fixture.worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
    }

    async fn check_health_preserves_guarded_load(registry_checker: bool) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let checks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let checked = Arc::new(tokio::sync::Notify::new());
        let handler_checks = checks.clone();
        let handler_checked = checked.clone();
        let app = axum::Router::new().route(
            "/health",
            axum::routing::get(move || {
                let checks = handler_checks.clone();
                let checked = handler_checked.clone();
                async move {
                    checks.fetch_add(1, Ordering::Release);
                    checked.notify_one();
                    StatusCode::OK
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from(worker.url()),
            dp_rank: 0,
        };
        let old_request = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let health_checker = if registry_checker {
            let registry = WorkerRegistry::new();
            registry.register(worker.clone());
            registry.start_health_checker(1)
        } else {
            crate::core::start_health_checker(
                Arc::new(std::sync::RwLock::new(vec![worker.clone()])),
                1,
            )
        };

        // The next completed health check is after the old tenth-cycle reset,
        // without invoking reset_load directly or relying on a guessed sleep.
        let completed = tokio::time::timeout(Duration::from_secs(14), async {
            while checks.load(Ordering::Acquire) < 11 {
                checked.notified().await;
            }
        })
        .await;
        let load_after_checks = worker.load();
        let new_request = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        drop(old_request);
        let load_after_old_release = worker.load();
        let remaining = crate::policies::LoadProvider::sample(manager.as_ref(), &target);
        drop(new_request);
        health_checker.shutdown().await;
        server.abort();

        completed.expect("health checker must execute more than ten cycles");
        assert_eq!(
            load_after_checks, 1,
            "health checks cannot erase active load"
        );
        assert_eq!(
            load_after_old_release, 1,
            "an older request cannot release a newer request's load"
        );
        assert_eq!(remaining.active_requests, 1);
        assert_eq!(remaining.active_prefill_tokens, 64);
        assert_eq!(worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target).active_requests,
            0
        );
    }

    #[tokio::test]
    async fn registry_health_checker_preserves_guarded_load() {
        check_health_preserves_guarded_load(true).await;
    }

    #[tokio::test]
    async fn collection_health_checker_preserves_guarded_load() {
        check_health_preserves_guarded_load(false).await;
    }

    #[tokio::test]
    async fn cancelled_dispatch_releases_only_its_prefill_and_worker_load() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://cancel:50051".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("cancel"),
            dp_rank: 0,
        };
        // An unrelated in-flight request makes duplicate decrement visible.
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
        worker.increment_load();
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let dispatch = tokio::spawn(async move {
            let _load = load;
            started_tx.send(()).unwrap();
            std::future::pending::<Response>().await
        });
        started_rx.await.unwrap();
        assert_eq!(worker.load(), 2);
        dispatch.abort();
        assert!(dispatch.await.unwrap_err().is_cancelled());
        assert_eq!(worker.load(), 1);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1,
            }
        );
    }

    #[tokio::test]
    async fn cancelled_nonstream_body_read_releases_prefill_and_worker_load() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://body:50051".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("body"),
            dp_rank: 0,
        };
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let dispatch = tokio::spawn(async move {
            let _load = load;
            let body = Body::from_stream(futures_util::stream::once(async move {
                started_tx.send(()).unwrap();
                std::future::pending::<Result<bytes::Bytes, std::io::Error>>().await
            }));
            to_bytes(body, usize::MAX).await
        });
        started_rx.await.unwrap();
        dispatch.abort();
        assert!(dispatch.await.unwrap_err().is_cancelled());
        assert_eq!(worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
    }

    #[tokio::test]
    async fn response_transfer_keeps_load_through_decode_and_releases_on_drop() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://transfer:50051".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("transfer"),
            dp_rank: 0,
        };
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let stream = futures_util::stream::once(async {
            Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"first token"))
        })
        .chain(futures_util::stream::pending());
        let response =
            hold_request_load_until_body_done(Response::new(Body::from_stream(stream)), load);
        assert_eq!(worker.load(), 1);
        let mut body = response.into_body().into_data_stream();
        body.next().await.unwrap().unwrap();
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 0,
                active_requests: 1,
            }
        );
        assert_eq!(worker.load(), 1);
        drop(body);
        assert_eq!(worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
    }

    #[tokio::test]
    async fn grpc_prompt_info_chunk_keeps_kv_load_in_prefill_until_model_output() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://prompt-info:50051".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("prompt-info"),
            dp_rank: 0,
        };
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let (mut producer_output_frame, output_frame) =
            crate::backend::stream_output::output_frame_tracking();
        let (body_tx, body_rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
        let (queued_tx, queued_rx) = tokio::sync::oneshot::channel();
        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
        let producer = tokio::spawn(async move {
            assert!(producer_output_frame.send(
                &body_tx,
                bytes::Bytes::from_static(b"data: prompt_info_only\n\n"),
                false,
            ));
            // Model the gRPC producer getting ahead of the client: by the
            // time the first body frame is polled, it has already queued the
            // generated-output frame too.
            assert!(producer_output_frame.send(
                &body_tx,
                bytes::Bytes::from_static(b"data: generated_token\n\n"),
                true,
            ));
            queued_tx.send(()).unwrap();
            let _ = finish_rx.await;
        });
        queued_rx.await.unwrap();
        let mut response = Response::new(Body::from_stream(UnboundedReceiverStream::new(body_rx)));
        response
            .extensions_mut()
            .insert(crate::backend::grpc::GrpcStreamTask::with_output_frame(
                producer,
                output_frame,
            ));
        let response = hold_request_load_until_body_done(response, load);
        let mut body = response.into_body().into_data_stream();

        assert_eq!(
            body.next().await.unwrap().unwrap(),
            bytes::Bytes::from_static(b"data: prompt_info_only\n\n")
        );
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 64,
                active_requests: 1,
            }
        );

        assert_eq!(
            body.next().await.unwrap().unwrap(),
            bytes::Bytes::from_static(b"data: generated_token\n\n")
        );
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 0,
                active_requests: 1,
            }
        );

        finish_tx.send(()).unwrap();
        assert!(body.next().await.is_none());
        assert_eq!(worker.load(), 0);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
    }

    #[tokio::test]
    async fn producer_completion_and_body_drop_release_shared_load_once() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://producer:50051".into(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("producer"),
            dp_rank: 0,
        };
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
        worker.increment_load();
        for cancel in [false, true] {
            let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
            let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
            let producer = tokio::spawn(async move {
                let _ = finish_rx.await;
            });
            let response = hold_request_load_with_output_frame(
                Response::new(Body::from("buffered")),
                load,
                Some(producer),
                None,
            );
            if cancel {
                drop(response);
                assert_eq!(worker.load(), 1, "body cancellation releases synchronously");
                drop(finish_tx);
            } else {
                finish_tx.send(()).unwrap();
                tokio::time::timeout(Duration::from_secs(1), async {
                    while worker.load() != 1 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .unwrap();
                drop(response);
            }
            assert_eq!(worker.load(), 1);
            assert_eq!(
                crate::policies::LoadProvider::sample(manager.as_ref(), &target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 7,
                    active_requests: 1,
                }
            );
        }
    }

    #[tokio::test]
    async fn malformed_identity_is_not_forwarded_on_the_exact_text_path() {
        let mut router = create_test_regular_router();
        let config = ProgramSchedulerConfig {
            token_count_mode: crate::program_scheduling::TokenCountMode::Shadow,
            exact_text_endpoints: vec!["/v1/chat/completions".to_string()],
            ..ProgramSchedulerConfig::default()
        };
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(config)));

        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "model-a",
            "messages": [{"role": "user", "content": "hello"}],
            "vllm_xargs": {
                "agentic_context": {
                    "program_id": "p",
                    "parent_program_id": "p"
                }
            }
        }))
        .unwrap();
        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains("parent_program_id must differ from program_id"),
            "unexpected body: {body}"
        );
    }

    #[tokio::test]
    async fn typed_request_cancellation_before_headers_or_during_body_releases_load() {
        use axum::routing::post;
        for (headers_ready, streaming) in [(false, false), (false, true), (true, false)] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                format!("http://{}", listener.local_addr().unwrap()),
                WorkerType::Regular,
            ));
            let started = Arc::new(tokio::sync::Notify::new());
            let handler_started = started.clone();
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                post(move || {
                    let started = handler_started.clone();
                    async move {
                        if headers_ready {
                            let stream = futures_util::stream::once(async move {
                                started.notify_one();
                                std::future::pending::<Result<bytes::Bytes, std::io::Error>>().await
                            });
                            Response::new(Body::from_stream(stream))
                        } else {
                            started.notify_one();
                            std::future::pending::<Response>().await
                        }
                    }
                }),
            );
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut router = create_test_regular_router();
            router.worker_registry = Arc::new(WorkerRegistry::new());
            router.worker_registry.register(worker.clone());
            router.policy_registry =
                Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                }));
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": "hello"}], "stream": streaming,
            }))
            .unwrap();
            let mut future =
                Box::pin(router.route_typed_request(None, &request, "/v1/chat/completions", None));
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::select! {
                    _ = started.notified() => {},
                    _ = &mut future => panic!("request completed before cancellation"),
                }
            })
            .await
            .unwrap();
            assert_eq!(worker.load(), 1);
            drop(future);
            assert_eq!(
                worker.load(),
                0,
                "headers_ready={headers_ready}, streaming={streaming}"
            );
            server.abort();
        }
    }

    #[tokio::test]
    async fn typed_request_success_and_errors_release_only_the_current_attempt() {
        use axum::routing::post;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let mode = Arc::new(Mutex::new((StatusCode::OK, false)));
        let handler_mode = mode.clone();
        let fail_stream = Arc::new(tokio::sync::Notify::new());
        let handler_signal = fail_stream.clone();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let (status, fail_body) = *handler_mode.lock();
                let signal = handler_signal.clone();
                async move {
                    let body = if fail_body {
                        Body::from_stream(futures_util::stream::once(async move {
                            signal.notified().await;
                            Err::<bytes::Bytes, _>(std::io::Error::other("broken backend body"))
                        }))
                    } else {
                        Body::from("{}")
                    };
                    let mut response = Response::new(body);
                    *response.status_mut() = status;
                    response
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }));
        router.retry_config.max_retries = 0;
        worker.increment_load(); // An unrelated request must remain counted.
        for (status, fail_body) in [
            (StatusCode::OK, false),
            (StatusCode::BAD_REQUEST, false),
            (StatusCode::INTERNAL_SERVER_ERROR, false),
            (StatusCode::OK, true),
        ] {
            *mode.lock() = (status, fail_body);
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": fail_body
            }))
            .unwrap();
            let response = router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), status);
            if fail_body {
                assert_eq!(worker.load(), 2);
                fail_stream.notify_one();
                assert!(to_bytes(response.into_body(), usize::MAX).await.is_err());
            } else {
                to_bytes(response.into_body(), usize::MAX).await.unwrap();
            }
            assert_eq!(worker.load(), 1);
        }
        worker.decrement_load();
        server.abort();
    }

    #[tokio::test]
    async fn truncated_nonstreaming_body_releases_the_selected_worker() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            assert!(socket.read(&mut buf).await.unwrap() > 0);
            // EOF after valid HTTP headers but before the advertised body length.
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{")
                .await
                .unwrap();
            socket.shutdown().await.unwrap();
            while socket.read(&mut buf).await.unwrap_or(0) != 0 {}
        });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.retry_config.max_retries = 0;
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("Failed to get response body"));
        assert_eq!(worker.load(), 0);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn streaming_body_releases_kv_slot_lifecycle() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://worker:50051".to_string(),
            WorkerType::Regular,
        ));
        let manager = Arc::new(crate::policies::InMemorySlotManager::new());
        let target = crate::kv_index::RoutableTarget {
            instance_id: Arc::from("worker"),
            dp_rank: 0,
        };
        crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 64);
        worker.increment_load();
        let response = hold_load_until_body_done(
            Response::new(Body::from("first token")),
            worker.clone(),
            Some(KvRequestSlot::new(
                manager.clone(),
                target.clone(),
                64,
                None,
            )),
        );
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 64,
                active_requests: 1,
            }
        );
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample::default()
        );
        assert_eq!(worker.load(), 0);
    }

    #[tokio::test]
    async fn grpc_stream_load_follows_producer_and_drop_cancels_it() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "grpc://worker:50051".to_string(),
            WorkerType::Regular,
        ));

        worker.increment_load();
        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
        let producer = tokio::spawn(async move {
            let _ = finish_rx.await;
        });
        let mut response = Response::new(Body::from("buffered"));
        response
            .extensions_mut()
            .insert(crate::backend::grpc::GrpcStreamTask::new(producer));
        let response = hold_load_until_body_done(response, worker.clone(), None);
        finish_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while worker.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        // The body is still buffered, but backend generation has finished.
        assert_eq!(worker.load(), 0);
        drop(response);

        worker.increment_load();
        let producer = tokio::spawn(std::future::pending::<()>());
        let mut response = Response::new(Body::from("buffered"));
        response
            .extensions_mut()
            .insert(crate::backend::grpc::GrpcStreamTask::new(producer));
        let response = hold_load_until_body_done(response, worker.clone(), None);
        drop(response);
        tokio::time::timeout(Duration::from_secs(1), async {
            while worker.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_empty_list() {
        // Empty list will return error immediately
        let result = Router::wait_for_healthy_workers(&[], 1, 1, None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no workers provided"));
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_invalid_urls() {
        // This test will timeout quickly since the URLs are invalid
        let result =
            Router::wait_for_healthy_workers(&["http://nonexistent:8080".to_string()], 1, 1, None)
                .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Timeout"));
    }

    // =============================
    // Tests for transparent proxy header/availability fixes
    // =============================

    /// Create a test router with ConsistentHash policy instead of RoundRobin
    fn create_test_consistent_hash_router() -> Router {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::types::PolicyConfig::ConsistentHash { virtual_nodes: 100 },
        ));

        let worker1 = BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://worker2:8080".to_string(), WorkerType::Regular);
        let worker3 = BasicWorker::new("http://worker3:8080".to_string(), WorkerType::Regular);
        worker_registry.register(Arc::new(worker1));
        worker_registry.register(Arc::new(worker2));
        worker_registry.register(Arc::new(worker3));

        let (_, rx) = tokio::sync::watch::channel(HashMap::new());
        Router {
            worker_registry,
            policy_registry,
            epd: None,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            intra_node_data_parallel_size: 1,
            api_key: None,
            client: Client::new(),
            sse_forward_stall_timeout: Duration::from_secs(
                crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            ),
            retry_config: RetryConfig::default(),
            circuit_breaker_config: CircuitBreakerConfig::default(),
            health_config: HealthConfig::default(),
            frontend: crate::backend::EngineFrontend::new(),
            _worker_loads: Arc::new(rx),
            _load_monitor_handle: None,
            kv_index_supervisor: None,
            kv_reconcile_handle: None,
            kv_membership: Default::default(),
            kv_aware_session_affinity_ttl_secs: None,
            kv_aware_completion_history: false,
            prefix_preparation_timeout: Duration::from_secs(1),
            program_scheduler: None,
            _program_observation_handle: None,
            program_targets_cache: Mutex::new(HashMap::new()),
            program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
        }
    }

    #[test]
    fn test_headers_to_request_headers_basic() {
        // Test that headers_to_request_headers correctly converts HeaderMap to HashMap
        let mut header_map = HeaderMap::new();
        header_map.insert("x-session-id", HeaderValue::from_static("session-123"));
        header_map.insert("content-type", HeaderValue::from_static("application/json"));
        header_map.insert("X-Custom-Header", HeaderValue::from_static("custom-value"));

        let result = Router::headers_to_request_headers(Some(&header_map));
        assert!(result.is_some());
        let headers = result.unwrap();

        // All keys should be lowercased
        assert_eq!(headers.get("x-session-id").unwrap(), "session-123");
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
        assert_eq!(headers.get("x-custom-header").unwrap(), "custom-value");
    }

    #[test]
    fn test_headers_to_request_headers_none() {
        // Test that None headers produce None output
        let result = Router::headers_to_request_headers(None);
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn program_target_unavailable_has_distinct_retryable_response() {
        let response = Router::program_target_unavailable_response("/v1/chat/completions");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(body, "Program-bound worker is unavailable");
    }

    #[test]
    fn test_headers_to_request_headers_empty() {
        // Test that empty HeaderMap produces empty HashMap
        let header_map = HeaderMap::new();
        let result = Router::headers_to_request_headers(Some(&header_map));
        assert!(result.is_some());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_select_worker_for_model_with_consistent_hash_uses_headers() {
        // Verify that select_worker_for_model passes headers through to the policy,
        // producing consistent routing for the same session ID
        let router = create_test_consistent_hash_router();

        let mut header_map = HeaderMap::new();
        header_map.insert("x-session-id", HeaderValue::from_static("sticky-session-1"));

        // Make multiple selections with the same headers - should all pick the same worker
        let mut selected_urls: Vec<String> = Vec::new();
        for _ in 0..10 {
            let worker = router
                .select_worker_for_model(
                    None,
                    &router.available_workers(None),
                    Some(r#"{"prompt": "test"}"#),
                    Some(&header_map),
                    NO_KV_INPUT,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &[],
                    None,
                )
                .expect("Should select a worker");
            selected_urls.push(worker.worker.url().to_string());
        }

        // All selections should go to the same worker (sticky routing)
        let first = &selected_urls[0];
        for (i, url) in selected_urls.iter().enumerate() {
            assert_eq!(
                url, first,
                "Request {} routed to {}, expected {} (session stickiness broken)",
                i, url, first
            );
        }
    }

    #[test]
    fn test_select_worker_for_model_filters_unavailable_workers() {
        // Verify that select_worker_for_model skips unhealthy workers
        let router = create_test_consistent_hash_router();

        // Mark worker1 and worker2 as unhealthy, leaving only worker3
        let all_workers = router.worker_registry.get_all();
        for w in &all_workers {
            if w.url() == "http://worker1:8080" || w.url() == "http://worker2:8080" {
                w.set_healthy(false);
            }
        }

        let worker = router
            .select_worker_for_model(
                None,
                &router.available_workers(None),
                Some(r#"{"prompt": "test"}"#),
                None,
                NO_KV_INPUT,
                None,
                None,
                None,
                None,
                None,
                &[],
                None,
            )
            .expect("Should select the remaining healthy worker");

        assert_eq!(
            worker.worker.url(),
            "http://worker3:8080",
            "Should only select the healthy worker"
        );
    }

    #[test]
    fn test_select_worker_for_model_returns_none_when_all_unavailable() {
        // Verify that when all workers are unhealthy, None is returned
        let router = create_test_consistent_hash_router();

        // Mark all workers as unhealthy
        let all_workers = router.worker_registry.get_all();
        for w in &all_workers {
            w.set_healthy(false);
        }

        let result = router.select_worker_for_model(
            None,
            &router.available_workers(None),
            Some(r#"{"prompt": "test"}"#),
            None,
            NO_KV_INPUT,
            None,
            None,
            None,
            None,
            None,
            &[],
            None,
        );
        assert!(
            result.is_none(),
            "Should return None when all workers are unavailable"
        );
    }

    #[test]
    fn test_retry_exclusion_does_not_change_other_policies() {
        let router = create_test_consistent_hash_router();
        let select = |excluded: &[String]| {
            router
                .select_worker_for_model(
                    None,
                    &router.available_workers(None),
                    Some(r#"{"prompt": "test"}"#),
                    None,
                    NO_KV_INPUT,
                    None,
                    None,
                    None,
                    None,
                    None,
                    excluded,
                    None,
                )
                .expect("Should select a worker")
                .worker
                .url()
                .to_string()
        };
        let first = select(&[]);
        assert_eq!(select(std::slice::from_ref(&first)), first);
    }

    #[test]
    fn test_consistent_hash_different_sessions_can_route_differently() {
        // Verify that different session IDs can route to different workers
        let router = create_test_consistent_hash_router();

        let mut worker_urls_seen = std::collections::HashSet::new();
        for i in 0..50 {
            let mut header_map = HeaderMap::new();
            let session_id = format!("session-{}", i);
            header_map.insert("x-session-id", HeaderValue::from_str(&session_id).unwrap());

            if let Some(worker) = router.select_worker_for_model(
                None,
                &router.available_workers(None),
                Some(r#"{"prompt": "test"}"#),
                Some(&header_map),
                NO_KV_INPUT,
                None,
                None,
                None,
                None,
                None,
                &[],
                None,
            ) {
                worker_urls_seen.insert(worker.worker.url().to_string());
            }
        }

        // With 50 different sessions and 3 workers, we should see at least 2 workers used
        assert!(
            worker_urls_seen.len() >= 2,
            "Expected distribution across workers, only used: {:?}",
            worker_urls_seen
        );
    }

    #[test]
    fn test_inline_header_conversion_matches_headers_to_request_headers() {
        // Verify that the inline header conversion pattern used in vllm_pd_router
        // produces the same result as Router::headers_to_request_headers.
        let mut header_map = HeaderMap::new();
        header_map.insert("X-Session-Id", HeaderValue::from_static("session-abc"));
        header_map.insert("Content-Type", HeaderValue::from_static("application/json"));
        header_map.insert("x-user-id", HeaderValue::from_static("user-42"));

        // Method 1: Router::headers_to_request_headers (used in router.rs)
        let method1 = Router::headers_to_request_headers(Some(&header_map)).unwrap();

        // Method 2: Inline conversion (used in vllm_pd_router.rs)
        let method2: HashMap<String, String> = header_map
            .iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|v| (name.as_str().to_lowercase(), v.to_string()))
            })
            .collect();

        assert_eq!(
            method1, method2,
            "Both header conversion methods should produce identical results"
        );
    }

    async fn spawn_chat_worker(
        status: StatusCode,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use axum::{routing::get, routing::post, Router as AxumRouter};
        use std::sync::atomic::AtomicUsize;
        use tokio::net::TcpListener;

        let hits = Arc::new(AtomicUsize::new(0));
        let counted = hits.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = AxumRouter::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post(move || {
                    let counted = counted.clone();
                    async move {
                        counted.fetch_add(1, Ordering::SeqCst);
                        status.into_response()
                    }
                }),
            );
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (url, hits, server)
    }

    fn hard_round_robin_config() -> crate::config::RouterConfig {
        use crate::config::{PolicyConfig, RetryConfig, RouterConfig, SessionAffinityMode};
        RouterConfig {
            policy: PolicyConfig::RoundRobin,
            session_affinity: SessionAffinityMode::Hard,
            disable_circuit_breaker: true,
            retry: RetryConfig {
                max_retries: 3,
                initial_backoff_ms: 0,
                max_backoff_ms: 0,
                jitter_factor: 0.0,
                ..RetryConfig::default()
            },
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..RouterConfig::default()
        }
    }

    fn pins_on(router: &Router, ctx: &crate::server::AppContext, url: &str) -> usize {
        let worker = router.worker_registry.get_by_url(url).unwrap();
        ctx.policy_registry
            .session_affinity()
            .active_sessions(worker.as_ref())
    }

    fn session_header(id: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", id.parse().unwrap());
        headers
    }

    fn chat_request() -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }

    #[test]
    fn hard_affinity_follows_policy_and_mode() {
        use crate::config::{PolicyConfig, RouterConfig, RoutingMode, SessionAffinityMode};

        let regular = RouterConfig {
            policy: PolicyConfig::RoundRobin,
            session_affinity: SessionAffinityMode::Hard,
            ..RouterConfig::default()
        };
        let ctx = crate::server::AppContext::new(regular, Client::new(), 10, None, vec![]).unwrap();
        assert!(ctx.policy_registry.session_affinity().is_enabled());

        let owned = RouterConfig {
            policy: PolicyConfig::StickyLeastLoaded,
            session_affinity: SessionAffinityMode::Hard,
            ..RouterConfig::default()
        };
        let ctx = crate::server::AppContext::new(owned, Client::new(), 10, None, vec![]).unwrap();
        assert!(ctx.policy_registry.session_affinity().is_enabled());
        assert!(!crate::session_affinity::SessionAffinity::applies(
            ctx.policy_registry.get_default_policy().name()
        ));

        let openai = RouterConfig {
            mode: RoutingMode::OpenAI {
                worker_urls: vec!["https://api.example.com".to_string()],
            },
            policy: PolicyConfig::RoundRobin,
            session_affinity: SessionAffinityMode::Hard,
            ..RouterConfig::default()
        };
        let ctx = crate::server::AppContext::new(openai, Client::new(), 10, None, vec![]).unwrap();
        assert!(!ctx.policy_registry.session_affinity().is_enabled());

        let pd = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::RoundRobin,
            session_affinity: SessionAffinityMode::Hard,
            ..RouterConfig::default()
        };
        let ctx = crate::server::AppContext::new(pd, Client::new(), 10, None, vec![]).unwrap();
        assert!(!ctx.policy_registry.session_affinity().is_enabled());
    }

    #[tokio::test]
    async fn typed_path_keeps_one_session_on_one_worker() {
        let (first_url, first_hits, first_server) = spawn_chat_worker(StatusCode::OK).await;
        let (second_url, second_hits, second_server) = spawn_chat_worker(StatusCode::OK).await;
        let (router, ctx) = start_router(
            hard_round_robin_config(),
            vec![first_url.clone(), second_url.clone()],
        )
        .await;
        let headers = session_header("s1");
        let request = chat_request();
        for _ in 0..2 {
            let response = router
                .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        let hits = [
            (first_url.as_str(), first_hits.load(Ordering::SeqCst)),
            (second_url.as_str(), second_hits.load(Ordering::SeqCst)),
        ];
        assert_eq!(hits.iter().map(|(_, hits)| *hits).sum::<usize>(), 2);
        let pinned = hits.iter().find(|(_, hits)| *hits == 2).unwrap().0;
        let other = hits.iter().find(|(_, hits)| *hits == 0).unwrap().0;
        assert_eq!(pins_on(&router, &ctx, pinned), 1);
        assert_eq!(pins_on(&router, &ctx, other), 0);
        ctx.policy_registry.finish_session("s1");
        assert_eq!(pins_on(&router, &ctx, pinned), 0);
        first_server.abort();
        second_server.abort();
    }

    #[tokio::test]
    async fn a_stateless_model_is_pinned_under_an_owning_default_policy() {
        let (first_url, first_hits, first_server) = spawn_chat_worker(StatusCode::OK).await;
        let (second_url, second_hits, second_server) = spawn_chat_worker(StatusCode::OK).await;
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::StickyLeastLoaded,
            ..hard_round_robin_config()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let model_policy = ctx
            .policy_registry
            .on_worker_added(UNLABELED_WORKER_MODEL_ID, Some("round_robin"));
        assert_eq!(model_policy.name(), "round_robin");
        let router = Router::new(vec![first_url.clone(), second_url.clone()], &ctx)
            .await
            .unwrap();
        let headers = session_header("s1");
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": UNLABELED_WORKER_MODEL_ID,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        for _ in 0..4 {
            let response = router
                .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        let hits = [
            first_hits.load(Ordering::SeqCst),
            second_hits.load(Ordering::SeqCst),
        ];
        assert!(hits == [4, 0] || hits == [0, 4], "{hits:?}");
        assert_eq!(
            pins_on(&router, &ctx, &first_url) + pins_on(&router, &ctx, &second_url),
            1
        );
        first_server.abort();
        second_server.abort();
    }

    #[tokio::test]
    async fn typed_retry_leaves_the_pin_and_uses_another_worker() {
        let (failed_url, failed_hits, failed_server) =
            spawn_chat_worker(StatusCode::SERVICE_UNAVAILABLE).await;
        let (router, ctx) = start_router(hard_round_robin_config(), vec![failed_url.clone()]).await;
        let headers = session_header("s1");
        let request = chat_request();
        let first = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
        // With no other worker, every attempt still reaches the pinned one.
        assert_eq!(failed_hits.load(Ordering::SeqCst), 3);
        assert_eq!(pins_on(&router, &ctx, &failed_url), 1);

        let (healthy_url, healthy_hits, healthy_server) = spawn_chat_worker(StatusCode::OK).await;
        router.add_worker(&healthy_url).await.unwrap();
        let second = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(second.status(), StatusCode::OK);
        assert_eq!(failed_hits.load(Ordering::SeqCst), 4);
        assert_eq!(healthy_hits.load(Ordering::SeqCst), 1);
        assert_eq!(pins_on(&router, &ctx, &failed_url), 1);
        assert_eq!(pins_on(&router, &ctx, &healthy_url), 0);
        failed_server.abort();
        healthy_server.abort();
    }

    #[test]
    fn a_pinned_cache_aware_turn_still_records_its_prompt() {
        use crate::core::{BasicWorker, WorkerType};
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let registry = crate::core::WorkerRegistry::new();
        for worker in &workers {
            registry.register(worker.clone());
        }
        let affinity = crate::session_affinity::SessionAffinity::hard(7200);
        let pick = |key: &str, ids: &[u32]| {
            Router::select_with_session_affinity(
                &affinity,
                &policy,
                Some(key),
                &workers,
                &[],
                None,
                None,
                KvRequestTokens::Shared(Some(ids)),
                Some("m"),
                None,
                None,
            )
            .unwrap()
            .url()
            .to_string()
        };
        let first: Vec<u32> = (1..=8).collect();
        let second: Vec<u32> = (1..=16).collect();
        let pinned = pick("a", &first);
        assert_eq!(pick("a", &second), pinned);
        let slot = registry.list_with_load_slots().1[&pinned];
        let scrape = handle.render();
        assert!(scrape
            .lines()
            .any(|line| line
                == format!(r#"vllm_router_processed_requests_total{{worker="{slot}"}} 2"#)));
        assert!(scrape.lines().any(|line| line
            == format!(
                r#"vllm_router_policy_decisions_total{{policy="cache_aware",worker="{slot}"}} 2"#
            )));
        assert!(!scrape.lines().any(|line| {
            line.starts_with("vllm_router_policy_decisions_total{")
                && line.contains(r#"worker="unregistered""#)
        }));
        // The other worker is idle: only the second turn's recorded prefix
        // sends a new session that shares it to the pinned worker.
        workers
            .iter()
            .find(|worker| worker.url() == pinned)
            .unwrap()
            .increment_load();
        let mut fresh = second.clone();
        fresh.extend([17, 18]);
        assert_eq!(pick("b", &fresh), pinned);
    }

    /// Helper: start a minimal mock server that responds 200 on /health.
    async fn start_healthy_mock_server() -> (String, tokio::task::JoinHandle<()>) {
        use axum::{routing::get, Router as AxumRouter};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = AxumRouter::new().route("/health", get(|| async { "ok" }));
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_all_healthy() {
        let (url, _handle) = start_healthy_mock_server().await;
        let result = Router::wait_for_healthy_workers(&[url], 5, 1, None).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_preserves_host_after_userinfo() {
        let (url, server) = start_healthy_mock_server().await;
        let url = url.replacen("http://", "http://@", 1);
        Router::wait_for_healthy_workers(&[url], 5, 1, None)
            .await
            .unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_partial_health() {
        // One healthy server + one unreachable URL.
        // The new behaviour succeeds when at least one host is healthy.
        let (healthy_url, _handle) = start_healthy_mock_server().await;
        let unreachable_url = "http://127.0.0.1:1".to_string(); // port 1 is unreachable

        let result =
            Router::wait_for_healthy_workers(&[healthy_url, unreachable_url], 5, 1, None).await;
        assert!(result.is_ok());
    }

    /// Helper: start a mock server that returns 503 on /health for a given
    /// duration, then switches to 200. Simulates a worker with a slow startup.
    async fn start_delayed_healthy_mock_server(
        delay: std::time::Duration,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use axum::{extract::State, http::StatusCode, routing::get, Router as AxumRouter};
        use std::sync::Arc;
        use tokio::net::TcpListener;

        // Start the delay on the first health request, not when the task is
        // spawned. Under a loaded test runner, spawn-to-request scheduling can
        // otherwise exceed the delay and make the first assertion flaky.
        let first_request = Arc::new(std::sync::OnceLock::<std::time::Instant>::new());
        let ready_after = Arc::new(delay);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let app = AxumRouter::new()
            .route(
                "/health",
                get(
                    move |State((first_request, ready_after)): State<(
                        Arc<std::sync::OnceLock<std::time::Instant>>,
                        Arc<std::time::Duration>,
                    )>| async move {
                        let start = first_request.get_or_init(std::time::Instant::now);
                        if start.elapsed() >= *ready_after {
                            StatusCode::OK
                        } else {
                            StatusCode::SERVICE_UNAVAILABLE
                        }
                    },
                ),
            )
            .with_state((first_request, ready_after));

        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_dp_aware_dedup() {
        // DP-aware URLs like http://host:port@0, @1, @2 should be deduplicated
        // to a single /health check on http://host:port.
        let (base_url, _handle) = start_healthy_mock_server().await;
        let dp_urls: Vec<String> = (0..4)
            .map(|rank| format!("{}@{}", base_url, rank))
            .collect();

        let result = Router::wait_for_healthy_workers(&dp_urls, 5, 1, None).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_delayed_worker_becomes_routable_via_health_checker() {
        use crate::core::{BasicWorker, HealthConfig, WorkerRegistry, WorkerType};
        use std::sync::Arc;

        // Two workers: one immediately healthy, one delayed (503 for 2s, then 200).
        let (healthy_url, _h1) = start_healthy_mock_server().await;
        let (delayed_url, _h2) =
            start_delayed_healthy_mock_server(std::time::Duration::from_secs(2)).await;

        // Verify the delayed worker is genuinely unhealthy right now.
        let client = reqwest::Client::new();
        let resp = client
            .get(format!("{}/health", delayed_url))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 503);

        // ── Step 1: wait_for_healthy_workers (mirrors PdRouterBase::new startup) ──
        // This succeeds because the healthy worker responds immediately,
        // even though the delayed worker is still returning 503.
        let result = Router::wait_for_healthy_workers(
            &[healthy_url.clone(), delayed_url.clone()],
            10,
            1,
            None,
        )
        .await;
        assert!(
            result.is_ok(),
            "Startup should succeed with at least one healthy worker"
        );

        // ── Step 2: register workers in the registry (mirrors PdRouterBase::new) ──
        let registry = Arc::new(WorkerRegistry::new());

        let healthy_worker = Arc::new(
            BasicWorker::new(healthy_url, WorkerType::Decode).with_health_config(HealthConfig {
                timeout_secs: 2,
                check_interval_secs: 1,
                endpoint: "/health".to_string(),
                failure_threshold: 3,
                success_threshold: 1,
            }),
        );
        registry.register(healthy_worker);

        let delayed_worker = Arc::new(
            BasicWorker::new(delayed_url, WorkerType::Decode).with_health_config(HealthConfig {
                timeout_secs: 2,
                check_interval_secs: 1,
                endpoint: "/health".to_string(),
                failure_threshold: 3,
                success_threshold: 1,
            }),
        );
        delayed_worker.set_healthy(false); // starts unhealthy
        registry.register(delayed_worker.clone());

        // Only the immediately-healthy worker should be available for routing.
        let healthy = registry.get_workers_filtered(None, None, None, true);
        assert_eq!(
            healthy.len(),
            1,
            "Only 1 worker should be healthy initially, got {}",
            healthy.len()
        );

        // ── Step 3: start background health checker (mirrors PdRouterBase::new) ──
        let revision_before_recovery = registry.revision();
        let health_checker = registry.start_health_checker(1);

        // ── Step 4: wait for delayed worker to recover ──
        // The mock server switches to 200 at t≈2s. With a 1s check interval
        // and success_threshold=1, the worker should be healthy by t≈3-4s.
        tokio::time::sleep(std::time::Duration::from_secs(4)).await;

        // Both workers should now be available for routing.
        let healthy = registry.get_workers_filtered(None, None, None, true);
        assert_eq!(
            healthy.len(),
            2,
            "Both workers should be healthy after recovery, got {}",
            healthy.len()
        );
        assert!(
            delayed_worker.is_healthy(),
            "Delayed worker should have transitioned to healthy via health checker"
        );
        assert!(registry.revision() > revision_before_recovery);

        health_checker.shutdown().await;
    }
    #[tokio::test]
    async fn streaming_response_pulls_from_the_worker_only_as_the_client_reads() {
        use axum::routing::post;
        use std::sync::atomic::AtomicUsize;

        const CHUNK_BYTES: usize = 8 * 1024;
        const CHUNKS: usize = 8192;

        let produced = Arc::new(AtomicUsize::new(0));
        let counter = produced.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let counter = counter.clone();
                async move {
                    let stream = futures_util::stream::iter(0..CHUNKS).map(move |_| {
                        counter.fetch_add(1, Ordering::Relaxed);
                        Ok::<_, std::io::Error>(bytes::Bytes::from(vec![b'a'; CHUNK_BYTES]))
                    });
                    Response::new(Body::from_stream(stream))
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker);
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }));
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}], "stream": true,
        }))
        .unwrap();

        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        // Hold the response without reading a single byte of the body.
        //
        // The bar is "production stopped", not an absolute byte count. Loopback
        // TCP buffers absorb whatever the host's sysctls allow (12-16 MiB per
        // direction on some machines, ~1 MiB on others) before the queue becomes
        // the only thing left, so an absolute threshold here would measure the
        // kernel configuration instead of this bound. Waiting for a plateau and
        // then requiring that the plateau is short of the whole response keeps the
        // check meaningful on both: an unbounded hand-off drains all of it.
        let mut last = produced.load(Ordering::Relaxed);
        let mut stable = 0;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        while stable < 5 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let now = produced.load(Ordering::Relaxed);
            stable = if now == last { stable + 1 } else { 0 };
            last = now;
        }
        assert!(last > 0, "the response never started streaming");
        assert_eq!(
            stable, 5,
            "the router was still pulling from the worker while the client read nothing"
        );
        assert!(
            last < CHUNKS,
            "the router pulled all {} chunks of a {} byte response while the client read nothing",
            CHUNKS,
            CHUNKS * CHUNK_BYTES
        );

        // Reading the body still yields every byte the worker produced.
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.len(), CHUNKS * CHUNK_BYTES);
        assert!(body.iter().all(|byte| *byte == b'a'));
        server.abort();
    }

    /// A worker that hands over exactly one frame per queue slot and only then
    /// fails its stream, so the forwarder reaches the error arm with every slot
    /// occupied.
    ///
    /// `reached` fires when the forwarder polls the failing chunk, which it can
    /// only do after every data hand-off that does not need a reader has
    /// completed. `release` keeps the failure back until the test asks for it,
    /// so the error always lands on a full queue.
    struct FailingStreamWorker {
        url: String,
        worker: Arc<dyn Worker>,
        reached: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        server: tokio::task::JoinHandle<()>,
    }

    /// One frame per queue slot. Frames are kept small on purpose: a large
    /// frame can be split across reads and would fill the queue before the
    /// error is reached, turning these tests into plain back-pressure checks.
    const FAILING_STREAM_CHUNK_BYTES: usize = 64;

    async fn spawn_worker_that_fails_on_a_full_queue() -> FailingStreamWorker {
        use axum::routing::post;

        const CHUNKS: usize = SSE_FORWARD_QUEUE_CHUNKS;

        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let (handler_reached, handler_release) = (reached.clone(), release.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular));
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let reached = handler_reached.clone();
                let release = handler_release.clone();
                async move {
                    let body = futures_util::stream::iter(0..CHUNKS)
                        .map(|_| {
                            Ok::<_, std::io::Error>(bytes::Bytes::from(vec![
                                b'a';
                                FAILING_STREAM_CHUNK_BYTES
                            ]))
                        })
                        .chain(futures_util::stream::once(async move {
                            reached.notify_one();
                            release.notified().await;
                            Err(std::io::Error::other("backend died mid-stream"))
                        }));
                    Response::new(Body::from_stream(body))
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        FailingStreamWorker {
            url,
            worker,
            reached,
            release,
            server,
        }
    }

    /// Dispatches one streaming request at `worker` and returns the response
    /// with the body still unread.
    async fn stalled_stream_response(worker: &FailingStreamWorker) -> Response {
        let router = create_test_regular_router();

        // Admission: the dispatch owns a guard on the worker, and this path
        // releases it when the forwarding task ends — not when the body is
        // dropped, so keep the body alive through the cleanup check.
        worker.worker.increment_load();
        let response = router
            .send_typed_request(
                &serde_json::json!({"model": "test", "messages": [], "stream": true}),
                TypedDispatch {
                    headers: None,
                    route: "/v1/chat/completions",
                    worker_url: &worker.url,
                    is_stream: true,
                    completion: None,
                    load: RequestLoadGuard::new(Some(worker.worker.clone()), None),
                    prepared: None,
                    history: None,
                    request_body: None,
                    worker_key_overrides_auth: false,
                    traffic: None,
                },
                None,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            worker.worker.load(),
            1,
            "the request was never accounted for"
        );
        response
    }

    /// A worker that fails mid-stream must not keep the request accounted for
    /// just because the client stopped reading.
    #[tokio::test]
    async fn worker_error_with_a_stalled_client_reaches_the_client() {
        let worker = spawn_worker_that_fails_on_a_full_queue().await;
        let response = stalled_stream_response(&worker).await;

        tokio::time::timeout(Duration::from_secs(10), worker.reached.notified())
            .await
            .expect("the forwarder never reached the failing chunk");
        // The client has read nothing and the queue is full. Release the failure
        // and wait for the forwarder to finish before touching the body: reading
        // first would free slots, and an implementation that drops the error on a
        // full queue would then deliver it through the freed slot and pass.
        assert_eq!(
            worker.worker.load(),
            1,
            "the live producer must hold worker load"
        );
        worker.release.notify_one();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while worker.worker.load() != 0 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            worker.worker.load(),
            0,
            "the forwarder never finished after the worker failed"
        );

        let mut frames = response.into_body().into_data_stream();
        let mut delivered = 0;
        let terminal = loop {
            match tokio::time::timeout(Duration::from_secs(5), frames.next()).await {
                Ok(Some(Ok(_))) => delivered += 1,
                Ok(Some(Err(error))) => break Some(error.to_string()),
                Ok(None) => break None,
                Err(_) => panic!("the body neither produced a frame nor ended"),
            }
        };

        assert_eq!(
            delivered, SSE_FORWARD_QUEUE_CHUNKS,
            "queued frames were lost"
        );
        let error = terminal.expect("the body ended cleanly after the worker failed mid-stream");
        // reqwest wraps the worker's own message ("error decoding response
        // body"), so what is asserted here is the forwarder's error, not the
        // text the mock backend returned.
        assert!(
            error.contains("Stream error"),
            "the body ended with something other than the forwarder's error: {error}"
        );

        worker.server.abort();
    }

    /// A full queue starts a timer for the pending hand-off. Expiry releases
    /// worker load even though the forwarder cannot poll the upstream body.
    #[tokio::test]
    async fn stalled_client_is_cut_off_at_the_hand_off_timeout() {
        assert_stalled_client_is_cut_off(false).await;
    }

    #[tokio::test]
    async fn transparent_stalled_client_releases_worker_at_the_hand_off_timeout() {
        assert_stalled_client_is_cut_off(true).await;
    }

    async fn assert_stalled_client_is_cut_off(transparent: bool) {
        use axum::routing::post;

        const CHUNKS: usize = SSE_FORWARD_QUEUE_CHUNKS * 2;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular));
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || async move {
                // More frames than the queue holds, then a body that stays open
                // long past the deadline without producing anything.
                let body = futures_util::stream::iter(0..CHUNKS)
                    .map(|_| {
                        Ok::<_, std::io::Error>(bytes::Bytes::from(vec![
                            b'a';
                            FAILING_STREAM_CHUNK_BYTES
                        ]))
                    })
                    .chain(futures_util::stream::once(async {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        Ok(bytes::Bytes::from_static(b"\n\n"))
                    }));
                Response::new(Body::from_stream(body))
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let mut router = create_test_regular_router();
        router.client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap();
        router.sse_forward_stall_timeout = Duration::from_secs(1);

        let response = if transparent {
            router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
                ProgramSchedulerConfig::default(),
            )));
            router.worker_registry = Arc::new(WorkerRegistry::new());
            router.worker_registry.register(worker.clone());
            router.policy_registry = Arc::new(PolicyRegistry::new(
                crate::config::PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 60,
                },
            ));
            router
                .route_transparent(
                    None,
                    "/v1/chat/completions",
                    &Method::POST,
                    serde_json::json!({"model": "test", "messages": [], "stream": true,
                        "vllm_xargs": {"agentic_context": {"program_id": "stalled", "expected_resume": true}}}),
                )
                .await
        } else {
            worker.increment_load();
            router
                .send_typed_request(
                    &serde_json::json!({"model": "test", "messages": [], "stream": true}),
                    TypedDispatch {
                        headers: None,
                        route: "/v1/chat/completions",
                        worker_url: &url,
                        is_stream: true,
                        completion: None,
                        load: RequestLoadGuard::new(Some(worker.clone()), None),
                        prepared: None,
                        history: None,
                        request_body: None,
                        worker_key_overrides_auth: false,
                        traffic: None,
                    },
                    None,
                )
                .await
        };
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(worker.load(), 1, "the request was never accounted for");

        // Keep the body unread while waiting for the producer to release load.
        tokio::time::timeout(Duration::from_secs(5), async {
            while worker.load() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the stalled producer did not release its load");
        assert_eq!(
            worker.load(),
            0,
            "a client that never reads kept the worker counted past the hand-off timeout"
        );

        // The body still reports the failure instead of ending cleanly.
        let mut frames = response.into_body().into_data_stream();
        let mut delivered = 0;
        let terminal = loop {
            match tokio::time::timeout(Duration::from_secs(5), frames.next()).await {
                Ok(Some(Ok(_))) => delivered += 1,
                Ok(Some(Err(error))) => break Some(error.to_string()),
                Ok(None) => break None,
                Err(_) => panic!("the body neither produced a frame nor ended"),
            }
        };
        assert_eq!(
            delivered, SSE_FORWARD_QUEUE_CHUNKS,
            "the frames the queue already held were lost"
        );
        let error = terminal.expect("the body ended cleanly after the hand-off timeout");
        assert!(
            error.contains("hand-off timeout"),
            "the body ended with something other than the hand-off timeout error: {error}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn missing_http_usage_stops_injection_and_optional_preparation() {
        check_missing_http_usage(true).await;
    }

    #[tokio::test]
    async fn incomplete_http_sse_does_not_disable_usage_injection() {
        check_missing_http_usage(false).await;
    }

    #[tokio::test]
    async fn incomplete_transparent_openai_sse_does_not_disable_verification() {
        let mut fixture = completion_response_fixture().await;
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        Arc::get_mut(&mut fixture.router).unwrap().program_scheduler = Some(scheduler.clone());
        let request = serde_json::json!({
            "model": "m", "prompt": [1, 2, 3], "add_special_tokens": false,
            "stream": true, "stream_options": {"include_usage": true},
            "vllm_xargs": {"agentic_context": {"program_id": "p", "expected_resume": false}}
        });
        let delta = "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n";
        let completed =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3}}\n\ndata: [DONE]\n\n";
        for sse in [delta, delta, delta, completed] {
            fixture
                .responses
                .send(Response::new(Body::from(sse)))
                .unwrap();
            let response = fixture
                .router
                .route_transparent(None, "/v1/completions", &Method::POST, request.clone())
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let response_body = to_bytes(response.into_body(), 10_000).await.unwrap();
            assert_eq!(response_body.as_ref(), sse.as_bytes());
        }
        let diagnostic = scheduler.diagnostics();
        assert!(diagnostic.usage_unavailable_model_pools.is_empty());
        assert_eq!(diagnostic.verified_token_fingerprints, 1);
    }

    async fn check_missing_http_usage(complete: bool) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let capture = captured.clone();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |Json(body): Json<serde_json::Value>| {
                capture.lock().push(body);
                async move {
                    let delta = concat!(
                        "data: ",
                        r#"{"choices":[{"delta":{"content":"hello"}}]}"#,
                        "\n\n"
                    );
                    let body = if complete {
                        format!("{delta}data: [DONE]\n\n")
                    } else {
                        delta.to_owned()
                    };
                    Response::new(Body::from(body))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = router_pointing_at(address);
        router.frontend.pin_test_token_ids(vec![1; 10]);
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            token_count_mode: crate::program_scheduling::TokenCountMode::Exact,
            exact_text_endpoints: vec!["/v1/chat/completions".into()],
            ..Default::default()
        })));
        let request: ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({"model":"m",
                "messages":[{"role":"user","content":"hello"}], "stream":true,
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
            }))
            .unwrap();
        for _ in 0..5 {
            let response = router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
            assert_eq!(bytes.ends_with(b"data: [DONE]\n\n"), complete);
        }
        let injected: Vec<_> = captured
            .lock()
            .iter()
            .map(|body| {
                body.pointer("/stream_options/include_usage")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
            })
            .collect();
        assert_eq!(
            injected,
            if complete {
                [true, true, true, false, false]
            } else {
                [true; 5]
            }
        );
        let diagnostic = router.program_scheduler.as_ref().unwrap().diagnostics();
        assert_eq!(
            diagnostic.usage_unavailable_model_pools.len(),
            if complete { 1 } else { 0 }
        );
        assert_eq!(diagnostic.verified_token_fingerprints, 0);
        server.abort();
    }

    #[tokio::test]
    async fn failed_http_token_preparation_does_not_inject_or_filter_usage() {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let capture = captured.clone();
        let sse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10}}\n\ndata: [DONE]\n\n";
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |Json(body): Json<serde_json::Value>| {
                capture.lock().push(body);
                async move {
                    Response::builder()
                        .header(CONTENT_LENGTH, sse.len())
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = router_pointing_at(address);
        router.frontend.pin_test_token_ids(vec![1; 10]);
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            exact_text_endpoints: vec!["/v1/chat/completions".into()],
            ..Default::default()
        })));
        // Count preparation rejects this truncation option; the HTTP proxy
        // still forwards it to the Engine without needing a tokenizer asset.
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"m", "messages":[{"role":"user","content":"hello"}],
            "stream":true, "truncate_prompt_tokens":-1,
            "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
        }))
        .unwrap();
        for _ in 0..4 {
            let response = router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[CONTENT_LENGTH], sse.len().to_string());
            let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
            assert_eq!(bytes.as_ref(), sse.as_bytes());
        }
        for body in captured.lock().iter() {
            assert!(body.pointer("/stream_options/include_usage").is_none());
            assert_eq!(body["truncate_prompt_tokens"], -1);
        }
        server.abort();
    }

    /// Helper: start a server that accepts connections and never answers.
    /// Also returns the number of connections it has accepted.
    async fn start_silent_mock_server() -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let counter = accepted.clone();
        let handle = tokio::spawn(async move {
            let mut connections = Vec::new();
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                counter.fetch_add(1, Ordering::SeqCst);
                connections.push(stream);
            }
        });
        (format!("http://{}", addr), accepted, handle)
    }

    /// Helper: build a regular router over `worker_urls`.
    async fn start_router(
        config: crate::config::RouterConfig,
        worker_urls: Vec<String>,
    ) -> (Router, Arc<crate::server::AppContext>) {
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = Router::new(worker_urls, &ctx).await.unwrap();
        (router, ctx)
    }

    /// Run the startup wait, add_worker, the periodic check and
    /// send_health_check against workers that accept only `api_key`.
    async fn assert_health_checks_pass(api_key: Option<&str>, dp_size: usize) {
        use crate::config::RouterConfig;

        let (startup_url, startup_server, _) = start_admin_auth_mock_server(api_key).await;
        let (added_url, added_server, _) = start_admin_auth_mock_server(api_key).await;
        let config = RouterConfig {
            api_key: api_key.map(str::to_owned),
            intra_node_data_parallel_size: dp_size,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };

        let (router, ctx) = start_router(config, vec![startup_url.clone()]).await;
        router.add_worker(&added_url).await.unwrap();

        for base_url in [&startup_url, &added_url] {
            for rank in 0..dp_size {
                let url = if dp_size > 1 {
                    format!("{base_url}@{rank}")
                } else {
                    base_url.clone()
                };
                let worker = ctx
                    .worker_registry
                    .get_by_url(&url)
                    .unwrap_or_else(|| panic!("{url} is not registered"));
                worker.check_health_async().await.unwrap();
                let response = router.send_health_check(worker.url()).await;
                assert_eq!(response.status(), StatusCode::OK);
            }
        }

        startup_server.abort();
        added_server.abort();
    }

    #[tokio::test]
    async fn test_health_checks_send_api_key() {
        assert_health_checks_pass(Some("worker-key"), 1).await;
    }

    #[tokio::test]
    async fn test_health_checks_send_no_authorization_without_api_key() {
        assert_health_checks_pass(None, 1).await;
    }

    #[tokio::test]
    async fn test_health_checks_send_api_key_dp_aware() {
        assert_health_checks_pass(Some("worker-key"), 2).await;
    }

    #[tokio::test]
    async fn test_wait_for_healthy_workers_reports_rejected_api_key() {
        use crate::config::RouterConfig;

        let (url, server, _) = start_admin_auth_mock_server(Some("worker-key")).await;

        let error =
            Router::wait_for_healthy_workers(std::slice::from_ref(&url), 5, 1, Some("other-key"))
                .await
                .unwrap_err();
        assert!(error.contains("401"), "{error}");

        // add_worker reports the rejected key the same way.
        let config = RouterConfig {
            api_key: Some("other-key".to_string()),
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let (router, _ctx) = start_router(config, vec![]).await;
        let error = router.add_worker(&url).await.unwrap_err();
        assert!(error.contains("401"), "{error}");

        // So does the periodic check.
        let worker = BasicWorker::new(url, WorkerType::Regular)
            .with_worker_api_key(Some(Arc::from("other-key")));
        let error = worker.check_health_async().await.unwrap_err().to_string();
        assert!(error.contains("401"), "{error}");

        server.abort();
    }

    async fn assert_admin_requests_use_api_key(api_key: Option<&str>, dp_size: usize) {
        use crate::config::RouterConfig;

        let (url, server, requests) = start_admin_auth_mock_server(api_key).await;
        let config = RouterConfig {
            api_key: api_key.map(str::to_owned),
            intra_node_data_parallel_size: dp_size,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let (router, _ctx) = start_router(config, vec![url.clone()]).await;

        let flush = router.flush_cache().await;
        assert_eq!(flush.status(), StatusCode::OK, "flush_cache");
        assert_eq!(
            requests
                .borrow()
                .iter()
                .filter(|(path, _)| path == "/flush_cache")
                .count(),
            1
        );

        let loads = router.get_worker_loads().await;
        assert_eq!(loads.status(), StatusCode::OK, "get_loads");
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let workers = payload["workers"].as_array().unwrap();
        assert_eq!(workers.len(), dp_size);
        assert!(
            workers.iter().all(|worker| worker["load"] == 7),
            "{payload}"
        );
        assert_eq!(
            Router::get_worker_load_static(&Client::new(), &url, api_key).await,
            Some(7)
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_flush_cache_and_get_load_send_api_key() {
        assert_admin_requests_use_api_key(Some("worker-key"), 2).await;
    }

    #[tokio::test]
    async fn test_flush_cache_and_get_load_send_no_authorization_without_api_key() {
        assert_admin_requests_use_api_key(None, 1).await;
    }

    #[tokio::test]
    async fn test_get_load_normalizes_trailing_slash() {
        use crate::config::RouterConfig;

        let (url, server, requests) = start_admin_auth_mock_server(Some("worker-key")).await;
        let config = RouterConfig {
            api_key: Some("worker-key".to_string()),
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let (router, ctx) = start_router(config, vec![]).await;
        ctx.worker_registry.register(Arc::new(
            BasicWorker::new(format!("{url}/"), WorkerType::Regular)
                .with_worker_api_key(Some(Arc::from("worker-key"))),
        ));
        let load_probes = || {
            requests
                .borrow()
                .iter()
                .filter(|(path, _)| path.ends_with("get_load"))
                .cloned()
                .collect::<Vec<_>>()
        };

        // The background monitor uses get_worker_load_static directly.
        let slash_url = format!("{url}/");
        assert_eq!(
            Router::get_worker_load_static(&Client::new(), &slash_url, Some("worker-key")).await,
            Some(7)
        );
        let loads = router.get_worker_loads().await;
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["workers"][0]["load"], 7, "{payload}");
        assert_eq!(
            load_probes(),
            [
                ("/get_load".to_string(), StatusCode::OK),
                ("/get_load".to_string(), StatusCode::OK)
            ]
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_flush_cache_and_get_load_fail_without_matching_api_key() {
        use crate::config::RouterConfig;

        let (url, server, _) = start_admin_auth_mock_server(Some("worker-key")).await;
        let config = RouterConfig {
            api_key: Some("other-key".to_string()),
            worker_startup_timeout_secs: 1,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let (router, ctx) = start_router(config, vec![]).await;
        ctx.worker_registry.register(Arc::new(
            BasicWorker::new(url.clone(), WorkerType::Regular)
                .with_worker_api_key(Some(Arc::from("other-key"))),
        ));

        let flush = router.flush_cache().await;
        assert_eq!(flush.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let loads = router.get_worker_loads().await;
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["workers"][0]["load"], -1, "{payload}");

        server.abort();
    }

    #[tokio::test]
    async fn test_load_poll_clears_stale_samples_after_rejected_key() {
        let (expected_key, key) = tokio::sync::watch::channel("Bearer worker-key");
        let app = axum::Router::new().route(
            "/get_load",
            axum::routing::get(move |headers: HeaderMap| {
                let authorized = headers.get("authorization").and_then(|v| v.to_str().ok())
                    == Some(*key.borrow());
                async move {
                    if authorized {
                        Ok(Json(serde_json::json!({"load": 4})))
                    } else {
                        Err(StatusCode::UNAUTHORIZED)
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://peer".into(), WorkerType::Regular)),
        ];
        // A positive report plus the local load favors the peer before the
        // failed poll. Local in-flight counts favor the first worker afterward.
        workers[0].increment_load();
        workers[1].increment_load();
        workers[1].increment_load();
        let policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let (tx, mut monitored) = tokio::sync::watch::channel(HashMap::new());
        let monitor = tokio::spawn(Router::monitor_worker_loads(
            vec![url.clone()],
            tx,
            1,
            policy.clone(),
            Client::new(),
            Some("worker-key".into()),
        ));

        tokio::time::timeout(Duration::from_secs(3), monitored.changed())
            .await
            .expect("successful poll must publish the worker's load")
            .unwrap();
        assert_eq!(*monitored.borrow(), HashMap::from([(url, 4)]));
        assert_eq!(policy.select_worker(&workers, None), Some(1));

        expected_key.send("Bearer rotated-key").unwrap();
        drop(
            tokio::time::timeout(
                Duration::from_secs(3),
                monitored.wait_for(HashMap::is_empty),
            )
            .await
            .expect("failed poll must publish an empty map")
            .unwrap(),
        );
        assert_eq!(policy.select_worker(&workers, None), Some(0));

        monitor.abort();
        server.abort();
    }

    #[tokio::test]
    async fn usage_filter_preserves_stream_framing_across_token_modes() {
        use crate::program_scheduling::TokenCountMode;
        for mode in [
            None,
            Some(TokenCountMode::Estimated),
            Some(TokenCountMode::Shadow),
            Some(TokenCountMode::Exact),
        ] {
            for (identified, client_usage) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let captured = Arc::new(Mutex::new(None::<serde_json::Value>));
                let capture = captured.clone();
                let app = axum::Router::new().route(
                    "/v1/chat/completions",
                    axum::routing::post(move |Json(body): Json<serde_json::Value>| {
                        let capture = capture.clone();
                        async move {
                            let include = body.pointer("/stream_options/include_usage")
                                .and_then(serde_json::Value::as_bool) == Some(true);
                            *capture.lock() = Some(body);
                            let mut sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n".to_string();
                            if include {
                                sse.push_str("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\n");
                            }
                            sse.push_str("data: [DONE]\n\n");
                            Response::builder()
                                .header(CONTENT_TYPE, "text/event-stream")
                                .header(CONTENT_LENGTH, sse.len())
                                .body(Body::from(sse)).unwrap()
                        }
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
                let mut router = router_pointing_at(address);
                router.frontend.pin_test_token_ids(vec![1; 10]);
                router.program_scheduler = mode.map(|token_count_mode| {
                    Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                        token_count_mode,
                        token_count_verification_settlements: 0,
                        exact_text_endpoints: vec!["/v1/chat/completions".into()],
                        ..Default::default()
                    }))
                });
                let mut body = serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}],"stream":true});
                if identified {
                    body["vllm_xargs"] = serde_json::json!({"agentic_context":{"program_id":"p","expected_resume":false}});
                }
                if client_usage {
                    body["stream_options"] = serde_json::json!({"include_usage":true});
                }
                let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
                let response = router
                    .route_typed_request(None, &request, "/v1/chat/completions", None)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                let declared = response
                    .headers()
                    .get(CONTENT_LENGTH)
                    .map(|value| value.to_str().unwrap().parse::<usize>().unwrap());
                let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
                let inject = identified
                    && !client_usage
                    && mode.is_some_and(|mode| mode.uses_prepared_facts());
                assert_eq!(
                    captured
                        .lock()
                        .as_ref()
                        .unwrap()
                        .pointer("/stream_options/include_usage")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true),
                    client_usage || inject
                );
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.contains("hello"));
                assert!(text.ends_with("data: [DONE]\n\n"));
                assert_eq!(text.contains("\"usage\""), client_usage);
                // A changed body must not advertise the upstream byte count;
                // ordinary streams and explicitly requested usage stay intact.
                assert_eq!(
                    declared,
                    if inject { None } else { Some(bytes.len()) },
                    "mode={mode:?}, identity={identified}, client_usage={client_usage}"
                );
                server.abort();
            }
        }
    }

    #[tokio::test]
    async fn grpc_token_verification_uses_only_engine_prompt_info() {
        use crate::program_scheduling::{
            ArrivalTokenFacts, TokenCountMode, TokenFacts, TokenizerFingerprint,
        };
        for prompt_info in [None, Some(10), Some(12)] {
            let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                token_count_mode: TokenCountMode::Exact,
                ..Default::default()
            }));
            let fp = TokenizerFingerprint::from_parts(&["prompt-info"]);
            let arrival = ArrivalTokenFacts::new(100, Some(TokenFacts::prepared_token_ids(10, fp)));
            let context = scheduler.resolve_arrival_tokens("model-a", arrival);
            let identity = ProgramIdentity::from_request(
                None,
                Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                    "program_id":"p","expected_resume":true
                }}})),
                Some("model-a"),
            )
            .unwrap()
            .unwrap();
            let target = crate::program_scheduling::ProgramTarget {
                id: "rank-0".into(),
                base_url: "grpc://worker".into(),
                dp_rank: None,
            };
            let dispatch = scheduler
                .acquire(identity, context, &[target], None)
                .await
                .unwrap();
            let completion = program_completion(&scheduler, dispatch);
            completion.engine_observer().record_usage(EngineUsage {
                prompt_tokens: prompt_info,
                completion_tokens: 1,
            });
            // The gRPC producer fills wire usage with prepared IDs when the
            // Engine omitted prompt_info. That fallback is client-visible but
            // must never become independent verification evidence.
            let wire = format!("data: {{\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":1}}}}\n\ndata: [DONE]\n\n",prompt_info.unwrap_or(10));
            let response = Response::new(Body::from(wire.clone()));
            let response = settle_grpc_response(response, true, completion);
            let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
            assert_eq!(bytes.as_ref(), wire.as_bytes());
            let diagnostic = scheduler.diagnostics();
            assert_eq!(
                diagnostic.verified_token_fingerprints,
                usize::from(prompt_info == Some(10))
            );
            assert_eq!(
                diagnostic.revoked_token_fingerprints,
                usize::from(prompt_info == Some(12))
            );
            assert_eq!(
                scheduler
                    .resolve_arrival_tokens("model-a", arrival)
                    .source()
                    .is_prepared(),
                prompt_info == Some(10)
            );
        }
    }

    #[tokio::test]
    async fn exact_counts_leave_http_kv_inputs_on_engine_preparation() {
        use crate::program_scheduling::TokenCountMode;
        for mode in [
            TokenCountMode::Estimated,
            TokenCountMode::Shadow,
            TokenCountMode::Exact,
        ] {
            for identified in [false, true] {
                let ids = vec![1, 2, 3, 4, 5, 6];
                let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
                fixture.router.frontend.pin_test_token_ids(vec![9; 100]);
                fixture.router.program_scheduler =
                    Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                        token_count_mode: mode,
                        token_count_verification_settlements: 0,
                        exact_text_endpoints: vec!["/v1/chat/completions".into()],
                        ..Default::default()
                    })));
                let mut body =
                    serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}]});
                if identified {
                    body["vllm_xargs"] = serde_json::json!({"agentic_context":{"program_id":"p","expected_resume":false}});
                }
                let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
                let response = fixture
                    .router
                    .route_typed_request(None, &request, "/v1/chat/completions", None)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), 10000).await.unwrap();
                assert!(
                    fixture
                        .calls
                        .lock()
                        .iter()
                        .any(|(_, path, _)| path.ends_with("/render")),
                    "{mode:?}: skipped Engine input preparation"
                );
                let loads = fixture.loads.lock();
                assert_eq!(loads.len(), 1);
                assert!(
                    loads[0].1.active_prefill_tokens <= 6,
                    "{mode:?}: Router-only 100 IDs leaked into KV routing: {:?}",
                    loads[0]
                );
            }
        }
    }

    #[tokio::test]
    async fn exact_counting_preserves_dp_and_public_headers() {
        use crate::program_scheduling::TokenCountMode;
        for mode in [
            None,
            Some(TokenCountMode::Estimated),
            Some(TokenCountMode::Shadow),
            Some(TokenCountMode::Exact),
        ] {
            let (address, server) = spawn_header_echo_backend().await;
            let mut router = create_test_regular_router();
            router.worker_registry = Arc::new(WorkerRegistry::new());
            router.worker_registry.register(Arc::new(BasicWorker::new(
                format!("http://{address}@1"),
                WorkerType::Regular,
            )));
            router.intra_node_data_parallel_size = 2;
            router.frontend.pin_test_token_ids(vec![1; 10]);
            router.program_scheduler = mode.map(|token_count_mode| {
                Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode,
                    token_count_verification_settlements: 0,
                    exact_text_endpoints: vec!["/v1/chat/completions".into()],
                    ..Default::default()
                }))
            });
            let request:ChatCompletionRequest=serde_json::from_value(serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}],"vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}})).unwrap();
            let mut headers = HeaderMap::new();
            headers.insert("authorization", "Bearer test-token".parse().unwrap());
            headers.insert("x-public", "keep".parse().unwrap());
            let response = router
                .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), 10000).await.unwrap();
            let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&body).unwrap();
            assert_eq!(echoed["x-data-parallel-rank"], vec!["1"]);
            assert_eq!(echoed["authorization"], vec!["Bearer test-token"]);
            assert_eq!(echoed["x-public"], vec!["keep"]);
            server.abort();
        }
    }
    #[tokio::test]
    async fn usage_injection_preserves_raw_completion_options() {
        for exact in [false, true] {
            let mut fixture = completion_response_fixture().await;
            if exact {
                Arc::get_mut(&mut fixture.router).unwrap().program_scheduler =
                    Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                        token_count_mode: crate::program_scheduling::TokenCountMode::Exact,
                        ..Default::default()
                    })));
            }
            let raw = bytes::Bytes::from_static(
                br#"{
                "model":"m", "prompt":[1,2,3], "add_special_tokens":false,
                "stream":true, "max_tokens":null,
                "stream_options":{"include_usage":false,"continuous_usage_stats":true},
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
            }"#,
            );
            let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
            fixture
                .responses
                .send(Response::new(Body::from("data: [DONE]\n\n")))
                .unwrap();
            let response = fixture
                .router
                .route_completion_raw(None, Arc::new(request), raw, None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), 10_000).await.unwrap();
            let received = fixture.requests.recv().await.unwrap();
            let wire: serde_json::Value = serde_json::from_slice(&received).unwrap();
            assert_eq!(
                wire.pointer("/stream_options/continuous_usage_stats"),
                Some(&serde_json::json!(!exact)),
                "exact={exact}: injected usage must disable continuous statistics: {wire}"
            );
            assert_eq!(
                wire.get("max_tokens"),
                Some(&serde_json::Value::Null),
                "exact={exact}: explicit null must survive forwarding"
            );
        }
    }

    #[tokio::test]
    async fn injected_program_usage_is_observed_before_client_filtering() {
        use crate::kv_index::observation::test_helpers::has_outcome;
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::program_scheduling::TokenCountMode;

        for encoded in [false, true] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _recorder = metrics::set_default_local_recorder(&recorder);
            let mut fixture = completion_response_fixture().await;
            let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                token_count_mode: TokenCountMode::Exact,
                token_count_verification_settlements: 1,
                enable_key: crate::program_scheduling::ProgramSchedulingEnableKey::Auto,
                ..Default::default()
            }));
            Arc::get_mut(&mut fixture.router).unwrap().program_scheduler = Some(scheduler.clone());
            let policy = fixture.router.policy_registry.get_default_policy();
            let kv = kv_aware_policy(policy.as_ref()).unwrap();
            let target = RoutableTarget {
                instance_id: Arc::from(fixture.worker.url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 1));
            binding.begin_empty(0);
            warm_full(&binding, 0, &[1, 2]);
            kv.register_target_with_cache_identity(
                fixture.worker.url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("m"),
                    block_size: 1,
                },
                binding,
            );
            let raw = bytes::Bytes::from_static(
                br#"{"model":"m","prompt":[1,2,3],"add_special_tokens":false,"stream":true,
                    "stream_options":{"include_usage":false}}"#,
            );
            // Header identity preserves the qualified Completion cache contract.
            let mut headers = HeaderMap::new();
            headers.insert("x-session-id", HeaderValue::from_static("p"));
            let request = Arc::new(serde_json::from_slice::<CompletionRequest>(&raw).unwrap());
            let mut upstream = Response::builder();
            if encoded {
                upstream = upstream.header(http::header::CONTENT_ENCODING, "gzip");
            }
            fixture
                .responses
                .send(upstream.body(Body::from(concat!(
                    "data: {\"choices\":[{\"text\":\"hello\",\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n",
                    "data: [DONE]\n\n"
                ))).unwrap())
                .unwrap();
            let response = fixture
                .router
                .route_completion_raw(Some(&headers), request, raw, None)
                .await;
            assert_eq!(
                response.status(),
                if encoded {
                    StatusCode::BAD_GATEWAY
                } else {
                    StatusCode::OK
                }
            );
            let bytes = to_bytes(response.into_body(), 10_000).await.unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            if !encoded {
                assert!(text.contains("hello"));
                assert!(text.ends_with("data: [DONE]\n\n"));
                assert!(!text.contains("\"usage\""));
            }
            let received = fixture.requests.recv().await.unwrap();
            let wire: serde_json::Value = serde_json::from_slice(&received).unwrap();
            assert_eq!(
                wire.pointer("/stream_options/include_usage"),
                Some(&serde_json::json!(true))
            );

            let metrics = handle.render();
            let diagnostics = scheduler.diagnostics();
            if encoded {
                assert!(
                    has_outcome(&metrics, "unavailable", "response_error"),
                    "{metrics}"
                );
                assert!(
                    !metrics.contains("vllm_router_kv_predicted_cached_tokens_count"),
                    "{metrics}"
                );
                assert!(
                    !metrics.contains("vllm_router_kv_actual_cached_tokens_count"),
                    "{metrics}"
                );
                assert_eq!(diagnostics.verified_token_fingerprints, 0);
                for program in diagnostics.ranks.iter().flat_map(|rank| &rank.programs) {
                    assert_eq!(program.in_flight_requests, 0);
                    assert_eq!(program.segment_served_rounds, 0);
                }
            } else {
                // Both observers consume the original usage before the client filter.
                assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
                for kind in ["predicted", "actual"] {
                    let expected = format!("vllm_router_kv_{kind}_cached_tokens_sum 2");
                    assert!(metrics.lines().any(|line| line == expected), "{metrics}");
                }
                assert_eq!(diagnostics.verified_token_fingerprints, 1);
                assert_eq!(diagnostics.revoked_token_fingerprints, 0);
                assert_eq!(diagnostics.ranks[0].programs[0].context_tokens, 3);
            }
            assert_eq!(fixture.worker.load(), 0);
            assert_eq!(
                kv.slot_manager().unwrap().sample(&target),
                crate::policies::LoadSample::default()
            );
        }
    }

    #[tokio::test]
    async fn injected_usage_preserves_content_deltas_and_client_usage_opt_in() {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let capture = captured.clone();
        let app = axum::Router::new().route("/v1/completions", axum::routing::post(
            move |Json(body): Json<serde_json::Value>| {
                let include = body.pointer("/stream_options/include_usage") == Some(&serde_json::json!(true));
                let continuous = body.pointer("/stream_options/continuous_usage_stats") == Some(&serde_json::json!(true));
                capture.lock().push(body);
                async move {
                    let usage = serde_json::json!({"prompt_tokens":3,"completion_tokens":1});
                    let mut delta = serde_json::json!({"choices":[{"index":0,"text":"hello","finish_reason":"stop"}]});
                    if include && continuous { delta["usage"] = usage.clone(); }
                    let mut sse = format!("data: {delta}\n\n");
                    if include { sse.push_str(&format!("data: {{\"choices\":[],\"usage\":{usage}}}\n\n")); }
                    sse.push_str("data: [DONE]\n\n");
                    Response::new(Body::from(sse))
                }
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        for exact in [false, true] {
            for client_usage in [false, true] {
                let mut router = router_pointing_at(address);
                // Raw completion forwarding is the KV-aware path; ordinary
                // typed forwarding intentionally drops unknown stream options.
                router.policy_registry = create_test_kv_router().policy_registry.clone();
                if exact {
                    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
                        ProgramSchedulerConfig::default(),
                    )));
                }
                let body = serde_json::json!({
                    "model":"m", "prompt":[1,2,3], "add_special_tokens":false,
                    "stream":true, "max_tokens":null,
                    "stream_options":{"include_usage":client_usage,"continuous_usage_stats":true},
                    "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
                });
                let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
                let request = Arc::new(serde_json::from_value::<CompletionRequest>(body).unwrap());
                let response = router.route_completion_raw(None, request, raw, None).await;
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), 10_000).await.unwrap();
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                let delta: serde_json::Value = serde_json::from_str(
                    text.lines()
                        .find_map(|line| line.strip_prefix("data: "))
                        .unwrap(),
                )
                .unwrap();
                let mut expected = serde_json::json!({"choices":[{"index":0,"text":"hello","finish_reason":"stop"}]});
                if client_usage {
                    expected["usage"] =
                        serde_json::json!({"prompt_tokens":3,"completion_tokens":1});
                }
                assert_eq!(
                    delta, expected,
                    "exact={exact}, client_usage={client_usage}"
                );
                assert_eq!(text.contains("\"usage\""), client_usage);
                assert!(text.ends_with("data: [DONE]\n\n"));
                let wire = captured.lock().last().unwrap().clone();
                assert_eq!(
                    wire.pointer("/stream_options/include_usage"),
                    Some(&serde_json::json!(exact || client_usage))
                );
                assert_eq!(
                    wire.pointer("/stream_options/continuous_usage_stats"),
                    Some(&serde_json::json!(!exact || client_usage))
                );
                assert_eq!(wire["max_tokens"], serde_json::Value::Null);
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn usage_filter_failure_releases_the_program_attempt() {
        for encoded in [false, true] {
            let mut fixture = completion_response_fixture().await;
            Arc::get_mut(&mut fixture.router).unwrap().program_scheduler =
                Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode: crate::program_scheduling::TokenCountMode::Exact,
                    ..Default::default()
                })));
            let request: CompletionRequest = serde_json::from_value(serde_json::json!({
                "model":"m", "prompt":[1,2,3], "add_special_tokens":false, "stream":true,
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":true}}
            }))
            .unwrap();
            let mut upstream = Response::builder();
            if encoded {
                upstream = upstream.header(http::header::CONTENT_ENCODING, "gzip");
            }
            fixture
                .responses
                .send(
                    upstream
                        .body(Body::from(vec![b'x'; MAX_SSE_LINE_BYTES + 1]))
                        .unwrap(),
                )
                .unwrap();
            let response = fixture.router.route_completion(None, &request, None).await;
            if encoded {
                assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            } else {
                assert_eq!(response.status(), StatusCode::OK);
                assert!(to_bytes(response.into_body(), 2 * MAX_SSE_LINE_BYTES)
                    .await
                    .is_err());
            }
            let snapshot = fixture
                .router
                .program_scheduler
                .as_ref()
                .unwrap()
                .diagnostics();
            let programs: Vec<_> = snapshot
                .ranks
                .iter()
                .flat_map(|rank| &rank.programs)
                .collect();
            assert!(!programs.is_empty());
            for program in programs {
                assert_eq!(program.in_flight_requests, 0);
                assert_eq!(program.segment_served_rounds, 0);
            }
        }
    }
    #[tokio::test]
    async fn usage_filter_negotiates_identity_and_preserves_stream_progress() {
        const PREFIX: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x13\x4a\x49\x2c\x49\xb4\x52\xa8\x56\x4a\xce\xc8\xcf\x4c\x4e\x2d\x56\xb2\x8a\xae\x56\x4a\x49\xcd\x29\x49\x54\xb2\xaa\x56\x4a\xce\xcf\x2b\x49\xcd\x2b\x51\xb2\x52\xca\x48\xcd\xc9\xc9\x37\x50\xaa\xad\x8d\xad\xe5\xe2\x02\x00\x00\x00\xff\xff";
        const TAIL: &[u8] = b"\x4b\xc1\xd0\x13\xab\xa3\x54\x5a\x9c\x98\x9e\xaa\x64\x55\xad\x54\x50\x94\x9f\x5b\x50\x12\x5f\x92\x9f\x9d\x9a\x57\xac\x64\x65\x68\xa0\xa3\x94\x9c\x9f\x5b\x90\x93\x5a\x92\x99\x9f\x87\x10\xae\x85\x1b\x14\xed\xe2\xef\xe7\x1a\xcb\xc5\x05\x00\x3f\x1c\xa3\xe7\x8b\x00\x00\x00";
        for exact in [false, true] {
            let release = Arc::new(tokio::sync::Notify::new());
            let gate = release.clone();
            let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move |headers: HeaderMap| {
                let gate = gate.clone();
                async move {
                    let identity = headers.get(http::header::ACCEPT_ENCODING).is_some_and(|value| value == "identity");
                    let first = futures_util::stream::once(async move { Ok::<_, std::io::Error>(bytes::Bytes::from_static(if identity {
                        b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"
                    } else { PREFIX })) });
                    let rest = futures_util::stream::once(async move {
                        gate.notified().await;
                        Ok::<_, std::io::Error>(bytes::Bytes::from_static(if identity {
                            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n"
                        } else { TAIL }))
                    });
                    let mut response = Response::builder().header(CONTENT_TYPE, "text/event-stream");
                    if !identity { response = response.header(http::header::CONTENT_ENCODING, "gzip"); }
                    response.body(Body::from_stream(first.chain(rest))).unwrap()
                }
            }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut router = router_pointing_at(address);
            router.client = reqwest::Client::builder()
                .no_proxy()
                .no_gzip()
                .build()
                .unwrap();
            router.frontend.pin_test_token_ids(vec![1; 10]);
            if exact {
                router.program_scheduler =
                    Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                        token_count_mode: crate::program_scheduling::TokenCountMode::Exact,
                        exact_text_endpoints: vec!["/v1/chat/completions".into()],
                        ..Default::default()
                    })));
            }
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model":"m", "messages":[{"role":"user","content":"hello"}], "stream":true,
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
            }))
            .unwrap();
            let mut headers = HeaderMap::new();
            headers.insert(
                http::header::ACCEPT_ENCODING,
                HeaderValue::from_static("gzip"),
            );
            let response = router
                .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response
                    .headers()
                    .contains_key(http::header::CONTENT_ENCODING),
                !exact
            );
            let mut body = response.into_body().into_data_stream();
            let first = tokio::time::timeout(Duration::from_millis(200), body.next()).await;
            let progressed = matches!(first, Ok(Some(Ok(_))));
            release.notify_one();
            while let Some(chunk) = body.next().await {
                chunk.unwrap();
            }
            server.abort();
            assert!(progressed, "exact={exact}: enabling exact counting buffered a complete gzip SSE event until the end of generation");
        }
    }

    #[tokio::test]
    async fn test_add_worker_probes_at_health_check_timeout() {
        use crate::config::{HealthCheckConfig, RouterConfig};
        use std::sync::atomic::Ordering;

        let (startup_url, startup_server) = start_healthy_mock_server().await;
        let (silent_url, probes, silent_server) = start_silent_mock_server().await;
        let config = RouterConfig {
            worker_startup_timeout_secs: 30,
            worker_startup_check_interval_secs: 1,
            health_check: HealthCheckConfig {
                timeout_secs: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let (router, _ctx) = start_router(config, vec![startup_url]).await;

        // Wall-clock: the second probe starts about 2 s in. A probe that waited
        // for the startup timeout would still be the only one when add_worker returns.
        let second_probe = async {
            while probes.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        tokio::select! {
            _ = second_probe => {}
            result = router.add_worker(&silent_url) => {
                panic!("add_worker returned before a second probe: {result:?}")
            }
        }

        startup_server.abort();
        silent_server.abort();
    }

    #[tokio::test]
    async fn test_health_waits_stop_at_startup_timeout() {
        use crate::config::{HealthCheckConfig, RouterConfig};

        let (silent_url, _probes, silent_server) = start_silent_mock_server().await;
        let limit = Duration::from_secs(10);

        // Startup wait: the check interval exceeds the startup timeout.
        tokio::time::timeout(
            limit,
            Router::wait_for_healthy_workers(std::slice::from_ref(&silent_url), 1, 30, None),
        )
        .await
        .expect("the startup wait outlived the startup timeout")
        .unwrap_err();

        // add_worker: the health check timeout and the check interval both exceed it.
        let config = RouterConfig {
            worker_startup_timeout_secs: 1,
            worker_startup_check_interval_secs: 30,
            health_check: HealthCheckConfig {
                timeout_secs: 30,
                ..Default::default()
            },
            ..Default::default()
        };
        let (router, _ctx) = start_router(config, vec![]).await;
        tokio::time::timeout(limit, router.add_worker(&silent_url))
            .await
            .expect("add_worker outlived the startup timeout")
            .unwrap_err();

        silent_server.abort();
    }
}
