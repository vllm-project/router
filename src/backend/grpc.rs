//! tonic client for vLLM rust `Inference.GenerateStream`.
//!
//! Tokenize on the router, send `token_ids`, detok the returned ids.
//! Channel cache is per connect URI.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    body::Body,
    http::{HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use dashmap::DashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_util::{Stream, StreamExt, TryStreamExt};
use tokio::sync::{mpsc, watch};
use tonic::{metadata::AsciiMetadataValue, transport::Channel};
use tracing::{debug, info, instrument::WithSubscriber, warn, Instrument};
use uuid::Uuid;

use super::auth::set_bearer_metadata;
use super::convert::{
    chat_to_generate_request, finish_transfer_object, limit_to_prefill,
    requires_worker_output_text, set_kv_transfer_params,
};
use super::detect::{grpc_connect_uri, parse_dp_rank};
use super::frontend::{PreparedRequest, ResponseShape};
use super::openai::{
    completion_final_response, final_response, finish_reason_name, now_secs, sse_chunk,
    sse_usage_chunk, SSE_DONE,
};
use super::outcome::{EngineOutcomeObserver, EngineUsage};
use super::pb::control_client::ControlClient;
use super::pb::finish_info::FinishReason;
use super::pb::inference_client::InferenceClient;
use super::pb::{AbortRequest, FinishInfo, GenerateResponse};
use super::stream_output::{output_frame_tracking, OutputFrameConsumer, OutputFrameProducer};
use super::vllm_frontend::{decode_stream, emit_detok, DynTokenizer, IncrementalDecoderTrait};
use crate::protocols::spec::Usage;

mod capabilities;
mod chat_output;

const DP_RANK_METADATA: &str = "x-data-parallel-rank";
const ENGINE_ABORT_RETRY_DELAY: Duration = Duration::from_millis(500);
/// SSE chunks queued between `GenerateStream` and the HTTP client.
///
/// The same depth the HTTP forwarder uses. It is a hand-off bound, not a
/// process RSS cap. A client that keeps up finds a free slot immediately.
const GRPC_SSE_QUEUE_CHUNKS: usize = 8;
/// Emitted after the chunks that already fit, when the client stays connected
/// and does not read within `request_timeout`. Not a normal token frame, and
/// not `data: [DONE]`.
const GRPC_SSE_STALL_ERROR: &str =
    "data: {\"error\":\"gRPC stream stalled because the client stopped reading\"}\n\n";

#[derive(Clone, Copy)]
pub(super) struct ChannelTaskExecutor {
    otel_enabled: fn() -> bool,
}

impl Default for ChannelTaskExecutor {
    fn default() -> Self {
        Self {
            otel_enabled: crate::otel_trace::is_otel_enabled,
        }
    }
}

impl<F> hyper::rt::Executor<F> for ChannelTaskExecutor
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    fn execute(&self, future: F) {
        if (self.otel_enabled)() {
            // Connections and their buffer workers outlive individual RPCs.
            // Inheriting the current span would keep a request's dispatch and
            // decision alive until the cached channel closes, also on reconnect.
            // Keep ordinary connection logs on the caller's dispatcher.
            tokio::spawn(future.with_current_subscriber());
        } else {
            // kube-client enables hyper-util/tracing in the unified dependency
            // graph. Its TokioExecutor inherits the span even when Router OTel
            // is off, so preserve that behavior for ordinary logs.
            tokio::spawn(future.in_current_span());
        }
    }
}

pub(crate) type FirstOutputCallback = Box<dyn FnOnce() + Send + Sync + 'static>;
pub(crate) type PrefillProgressCallback = Box<dyn Fn(u64) + Send + Sync>;

/// What the prefill leg hands to the decode leg.
#[derive(Clone, Debug, Default)]
pub struct PrefillReply {
    pub kv_transfer_params: Option<serde_json::Value>,
    /// Set when P took raw media: D needs P's features instead.
    pub media: Option<super::frontend::GrpcMedia>,
}

/// P/D fields layered on a prepared chat. Default is a colocated request.
#[derive(Clone, Debug, Default)]
pub(crate) struct KvHandoff {
    /// Engine `GenerateRequest.request_id`; the OpenAI response id is separate.
    pub engine_request_id: Option<String>,
    pub kv_transfer_params: Option<serde_json::Value>,
}

tokio::task_local! {
    static LEG_DONE: std::cell::Cell<Option<tokio::sync::oneshot::Sender<()>>>;
}

/// Follow one RPC through its stream task and any bounded Control.Abort retries.
/// The sender closes on every exit, including cancellation before dispatch.
pub(crate) fn track_leg<F: std::future::Future>(
    rpc: F,
) -> (
    impl std::future::Future<Output = F::Output>,
    tokio::sync::oneshot::Receiver<()>,
) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    (LEG_DONE.scope(std::cell::Cell::new(Some(tx)), rpc), rx)
}

/// Sends `Control.Abort` for a P/D engine request if dropped before
/// [`disarm`](Self::disarm). A vLLM worker notices a cancelled RPC only at its
/// next send, so one waiting on KV would otherwise keep the request running.
///
/// vLLM registers a request before it answers the RPC, and an Abort for an
/// unregistered id is a no-op. A leg dropped before its answer may race its
/// own registration, so it gets a second Abort after a short delay.
#[cfg_attr(test, derive(Default))]
struct EngineAbortGuard {
    #[cfg(test)]
    abort_probe: Option<tokio::sync::oneshot::Sender<()>>,
    target: Option<(Channel, String)>,
    timeout: Duration,
    authorization: Option<AsciiMetadataValue>,
    answered: bool,
    done: Option<tokio::sync::oneshot::Sender<()>>,
}

impl EngineAbortGuard {
    fn new(
        channel: &Channel,
        engine_request_id: Option<&str>,
        timeout: Duration,
        authorization: Option<AsciiMetadataValue>,
    ) -> Self {
        Self {
            #[cfg(test)]
            abort_probe: None,
            target: engine_request_id.map(|id| (channel.clone(), id.to_string())),
            timeout,
            authorization,
            answered: false,
            done: LEG_DONE.try_with(std::cell::Cell::take).ok().flatten(),
        }
    }

    fn answered(&mut self) {
        self.answered = true;
    }

    fn disarm(mut self) {
        self.target = None;
    }
}

impl Drop for EngineAbortGuard {
    fn drop(&mut self) {
        let Some((channel, request_id)) = self.target.take() else {
            return;
        };
        #[cfg(test)]
        if let Some(probe) = self.abort_probe.take() {
            let _ = probe.send(());
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let timeout = self.timeout;
        let authorization = self.authorization.take();
        let retry = !self.answered;
        let done = self.done.take();
        runtime.spawn(async move {
            let _done = done;
            send_engine_abort(&channel, authorization.clone(), &request_id, timeout).await;
            if retry {
                tokio::time::sleep(ENGINE_ABORT_RETRY_DELAY).await;
                send_engine_abort(&channel, authorization, &request_id, timeout).await;
            }
        });
    }
}

/// A schema or parser mismatch prevents this request from using the worker.
/// The regular pool may still use the worker for unconstrained traffic.
#[derive(Clone, Copy)]
pub(crate) struct ChatCapabilityMismatch;

/// The router refused the request itself, so the response says nothing about
/// the worker it was meant for.
#[derive(Clone, Copy)]
pub(crate) struct WorkerNotCalled;

pub(crate) fn refuse_before_call(status: StatusCode, reason: impl Into<String>) -> Response {
    (status, axum::Extension(WorkerNotCalled), reason.into()).into_response()
}

async fn send_engine_abort(
    channel: &Channel,
    authorization: Option<AsciiMetadataValue>,
    request_id: &str,
    timeout: Duration,
) {
    let mut request = tonic::Request::new(AbortRequest {
        request_ids: vec![request_id.to_string()],
    });
    set_bearer_metadata(&mut request, authorization);
    let result =
        tokio::time::timeout(timeout, ControlClient::new(channel.clone()).abort(request)).await;
    match result {
        Ok(Ok(_)) => debug!(%request_id, "grpc Control.Abort sent"),
        Ok(Err(status)) => {
            debug!(%request_id, code = ?status.code(), msg = %status.message(), "grpc Control.Abort failed")
        }
        Err(_) => debug!(%request_id, "grpc Control.Abort timed out"),
    }
}

/// When the worker last produced output, set also for output that is not sent to
/// the client, such as reasoning the request asked to leave out.
pub(crate) type LastOutput = Arc<parking_lot::Mutex<Option<tokio::time::Instant>>>;

#[derive(Clone)]
pub struct GrpcStreamTask {
    handle: Arc<std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>>,
    output_frame: Option<OutputFrameConsumer>,
    failed: Option<watch::Receiver<bool>>,
    client_ended: Arc<AtomicBool>,
    last_output: LastOutput,
}

impl GrpcStreamTask {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn new(handle: tokio::task::JoinHandle<()>) -> Self {
        Self {
            handle: Arc::new(std::sync::Mutex::new(Some(handle))),
            output_frame: None,
            failed: None,
            client_ended: Arc::default(),
            last_output: LastOutput::default(),
        }
    }

    pub(crate) fn with_output_frame(
        handle: tokio::task::JoinHandle<()>,
        output_frame: OutputFrameConsumer,
    ) -> Self {
        Self {
            handle: Arc::new(std::sync::Mutex::new(Some(handle))),
            output_frame: Some(output_frame),
            failed: None,
            client_ended: Arc::default(),
            last_output: LastOutput::default(),
        }
    }

    pub(crate) fn with_failure(mut self, failed: watch::Receiver<bool>) -> Self {
        self.failed = Some(failed);
        self
    }

    pub(crate) fn with_client_ended(mut self, client_ended: Arc<AtomicBool>) -> Self {
        self.client_ended = client_ended;
        self
    }

    pub(crate) fn with_last_output(mut self, last_output: LastOutput) -> Self {
        self.last_output = last_output;
        self
    }

    /// Resolves when the producer reports failure, even if the body queue is full.
    /// Stays pending for a stream that finishes cleanly.
    pub(crate) fn failure(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let outcome = self.outcome();
        async move {
            if !outcome.await {
                std::future::pending::<()>().await
            }
        }
    }

    /// Returns `true` when the producer reports failure and `false` when
    /// it finishes cleanly or is dropped without reporting failure.
    pub(crate) fn outcome(&self) -> impl std::future::Future<Output = bool> + Send + 'static {
        let failed = self.failed.clone();
        async move {
            match failed {
                Some(mut failed) => failed.wait_for(|failed| *failed).await.is_ok(),
                None => false,
            }
        }
    }

    /// Whether the stream failed. The producer sets this before it queues the
    /// frame that reports the failure.
    pub(crate) fn has_failed(&self) -> bool {
        self.failed.as_ref().is_some_and(|failed| *failed.borrow())
    }

    /// Whether the stream ended because the client stopped reading or left,
    /// which says nothing about the worker. Set before the body ends, and
    /// before [`Self::has_failed`] where that is set too.
    pub(crate) fn client_ended(&self) -> bool {
        self.client_ended.load(Ordering::Acquire)
    }

    /// See [`LastOutput`]. `None` if the producer does not report it.
    pub(crate) fn last_output(&self) -> Option<tokio::time::Instant> {
        *self.last_output.lock()
    }

    pub fn take(&self) -> Option<tokio::task::JoinHandle<()>> {
        self.handle.lock().ok()?.take()
    }

    pub(crate) fn output_frame(&self) -> Option<OutputFrameConsumer> {
        self.output_frame.clone()
    }
}

async fn send_stream_chunk(
    tx: &mpsc::Sender<Result<String, std::io::Error>>,
    output: &mut OutputFrameProducer,
    chunk: String,
    has_generated_output: bool,
) -> bool {
    output
        .send_bounded(tx, Ok(chunk), has_generated_output)
        .await
}

enum Enqueue {
    Queued,
    Closed,
    /// The client stayed connected and did not read within `request_timeout`.
    /// The chunk was not queued. The body emits a stall error after the
    /// chunks that already fit, instead of ending on this token.
    Stalled,
}

struct GrpcSseSender {
    tx: mpsc::Sender<Result<String, std::io::Error>>,
    output: OutputFrameProducer,
    terminal: watch::Sender<Option<String>>,
    timeout: Duration,
    stall_arm: watch::Receiver<HandoffState>,
}

#[derive(Clone, Copy)]
enum HandoffState {
    Waiting,
    Staging,
    Armed,
}

/// Concurrent parsed Decode can be polled internally before Prefill finishes.
/// In that case the replay stream owns the first client poll.
#[derive(Clone)]
pub(crate) struct GrpcSseHandoff(watch::Sender<HandoffState>);

impl GrpcSseHandoff {
    pub(crate) fn defer(response: &mut Response) -> Option<Self> {
        let handoff = response.extensions_mut().remove::<Self>()?;
        handoff.0.send_replace(HandoffState::Staging);
        Some(handoff)
    }

    pub(crate) fn arm(self) {
        self.0.send_replace(HandoffState::Armed);
    }
}

fn grpc_sse_channel(timeout: Duration) -> (GrpcSseSender, GrpcSseBody, OutputFrameConsumer) {
    let (tx, rx) = mpsc::channel(GRPC_SSE_QUEUE_CHUNKS);
    let (terminal, terminal_rx) = watch::channel(None);
    let (arm, stall_arm) = watch::channel(HandoffState::Waiting);
    let (output, consumer) = output_frame_tracking();
    let sender = GrpcSseSender {
        tx,
        output,
        terminal,
        timeout,
        stall_arm,
    };
    let body = GrpcSseBody {
        rx,
        terminal: terminal_rx,
        finished: false,
        stall_arm: Some(GrpcSseHandoff(arm)),
    };
    (sender, body, consumer)
}

impl GrpcSseSender {
    async fn enqueue(&mut self, chunk: String, generated: bool) -> Enqueue {
        tokio::select! {
            biased;
            sent = send_stream_chunk(&self.tx, &mut self.output, chunk, generated) => {
                if sent { Enqueue::Queued } else { Enqueue::Closed }
            }
            _ = client_stall(&mut self.stall_arm, self.timeout) => {
                publish_terminal(&self.terminal, GRPC_SSE_STALL_ERROR.to_string());
                Enqueue::Stalled
            }
        }
    }
}
/// The stall timeout starts only after handoff. A dropped arm, from a held
/// response that never reached the client, does not become a stall.
async fn client_stall(arm: &mut watch::Receiver<HandoffState>, request_timeout: Duration) {
    if arm
        .wait_for(|state| matches!(state, HandoffState::Armed))
        .await
        .is_err()
    {
        std::future::pending::<()>().await;
    }
    tokio::time::sleep(request_timeout).await;
}

/// An upstream terminal error must not wait for a free SSE slot. A full queue
/// would otherwise spend another `request_timeout` and replace this line with
/// the client-stall error.
fn publish_terminal(terminal: &watch::Sender<Option<String>>, line: String) {
    terminal.send_replace(Some(line));
}

// tonic enforces grpc-timeout too. Its timer can win the race with Tokio's
// timeout and report Cancelled. Neither expiry confirms engine completion.
fn generation_timed_out(status: &tonic::Status, deadline: tokio::time::Instant) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        || (status.code() == tonic::Code::Cancelled && tokio::time::Instant::now() >= deadline)
}

async fn collect_prefill<S>(
    open: impl std::future::Future<Output = Result<S, tonic::Status>>,
    mut on_progress: impl FnMut(u64),
    deadline: tokio::time::Instant,
) -> Result<(Option<super::pb::PromptInfo>, FinishInfo), tonic::Status>
where
    S: Stream<Item = Result<GenerateResponse, tonic::Status>> + Unpin,
{
    // Opening the RPC and reading every frame share one deadline.
    tokio::time::timeout_at(deadline, async {
        let mut stream = open.await?;
        let mut prompt = None;
        let mut finish = None;
        while let Some(message) = stream.try_next().await? {
            if let Some(progress) = message.prefill_progress {
                on_progress(progress.remaining_prefill_tokens);
            }
            prompt = message.prompt_info.or(prompt);
            if let Some(info) = message.outputs.and_then(|output| output.finish_info) {
                finish = Some(info);
            }
        }
        let finish = finish.ok_or_else(|| {
            tonic::Status::internal("prefill stream ended without a finish frame")
        })?;
        Ok((prompt, finish))
    })
    .await
    .map_err(|_| tonic::Status::deadline_exceeded("prefill timeout"))?
}

pub(super) fn grpc_status_code(status: &tonic::Status) -> StatusCode {
    match status.code() {
        tonic::Code::InvalidArgument
        | tonic::Code::FailedPrecondition
        | tonic::Code::OutOfRange => StatusCode::BAD_REQUEST,
        tonic::Code::NotFound => StatusCode::NOT_FOUND,
        tonic::Code::AlreadyExists | tonic::Code::Aborted => StatusCode::CONFLICT,
        tonic::Code::ResourceExhausted => StatusCode::TOO_MANY_REQUESTS,
        tonic::Code::DeadlineExceeded => StatusCode::GATEWAY_TIMEOUT,
        tonic::Code::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::BAD_GATEWAY,
    }
}

#[derive(Clone)]
pub struct GrpcEngineBackend {
    clients: Arc<DashMap<String, Channel>>,
    gated: Arc<capabilities::GatedChannels>,
    pub(super) sse_stall_timeout: Duration,
    channel_executor: ChannelTaskExecutor,
    connect_timeout: Duration,
    request_timeout: Duration,
    pub(super) auth: super::WorkerAuth,
}

impl std::fmt::Debug for GrpcEngineBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrpcEngineBackend")
            .field("cached_channels", &self.clients.len())
            .finish()
    }
}

impl Default for GrpcEngineBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl GrpcEngineBackend {
    pub fn new() -> Self {
        Self::with_timeouts(Duration::from_secs(10), Duration::from_secs(1800))
    }

    pub fn with_connect_timeout(connect_timeout: Duration) -> Self {
        Self::with_timeouts(connect_timeout, Duration::from_secs(1800))
    }

    pub fn with_timeouts(connect_timeout: Duration, request_timeout: Duration) -> Self {
        Self {
            clients: Arc::new(DashMap::new()),
            gated: Arc::default(),
            sse_stall_timeout: Duration::from_secs(
                crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
            ),
            channel_executor: ChannelTaskExecutor::default(),
            connect_timeout,
            request_timeout,
            auth: Default::default(),
        }
    }

    async fn channel_for(&self, worker_url: &str) -> Result<Channel, String> {
        let uri = grpc_connect_uri(worker_url)?;
        if let Some(hit) = self.clients.get(&uri) {
            return Ok(hit.clone());
        }
        let channel = Channel::from_shared(uri.clone())
            .map_err(|e| format!("invalid grpc uri {uri}: {e}"))?
            .connect_timeout(self.connect_timeout)
            .executor(self.channel_executor)
            .connect()
            .await
            .map_err(|e| format!("grpc connect {uri}: {e}"))?;
        self.clients.insert(uri, channel.clone());
        Ok(channel)
    }

    pub(crate) async fn checked_channel(
        &self,
        url: &str,
        prepared: &PreparedRequest,
    ) -> Result<Channel, Response> {
        if let Some(channels) = &prepared.handle.checked_channels {
            if let Some((_, channel)) = channels.iter().find(|(worker, _)| worker == url) {
                return Ok(channel.clone());
            }
        }
        if prepared.requires_chat_preflight() {
            let uri =
                grpc_connect_uri(url).map_err(|e| (StatusCode::BAD_GATEWAY, e).into_response())?;
            return self
                .gated
                .checked(
                    uri,
                    prepared,
                    self.connect_timeout,
                    self.channel_executor,
                    self.auth.grpc_bearer_for(url),
                )
                .await;
        }
        self.channel_for(url)
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, e).into_response())
    }

    pub fn remove_client(&self, worker_url: &str) {
        if let Ok(uri) = grpc_connect_uri(worker_url) {
            self.clients.remove(&uri);
            self.gated.remove(&uri);
        }
    }

    /// Unary `Generate`; `Err(Err(_))` means the worker was never reached.
    pub(crate) async fn generate(
        &self,
        worker_url: &str,
        request: super::pb::GenerateRequest,
    ) -> Result<super::pb::GenerateResponse, Result<tonic::Status, String>> {
        let channel = self.channel_for(worker_url).await.map_err(Err)?;
        // A dropped or timed-out unary RPC (the encoder call) otherwise keeps
        // running: vLLM notices cancellation only at its next send.
        let engine_request_id = Some(request.request_id.as_str()).filter(|id| !id.is_empty());
        let authorization = self.auth.grpc_bearer_for(worker_url).cloned();
        let mut abort = EngineAbortGuard::new(
            &channel,
            engine_request_id,
            self.connect_timeout,
            authorization.clone(),
        );
        let mut client = InferenceClient::new(channel);
        let mut tonic_req = tonic::Request::new(request);
        tonic_req.set_timeout(self.request_timeout);
        if let Some(rank) = parse_dp_rank(worker_url) {
            tonic_req
                .metadata_mut()
                .insert(DP_RANK_METADATA, rank.to_string().parse().unwrap());
        }
        set_bearer_metadata(&mut tonic_req, authorization);
        match tokio::time::timeout(self.request_timeout, client.generate(tonic_req)).await {
            Ok(Ok(response)) => {
                abort.disarm();
                Ok(response.into_inner())
            }
            // A cancelled or broken RPC can leave the request running. The
            // server has answered, so one Abort is enough; it is a no-op for
            // a request vLLM rejected or finished.
            Ok(Err(status)) => {
                abort.answered();
                Err(Ok(status))
            }
            Err(_) => Err(Ok(tonic::Status::deadline_exceeded(
                "grpc Generate exceeded request timeout",
            ))),
        }
    }

    /// Use `GenerateStream` for progress reports, otherwise unary `Generate`.
    /// Both return the KV transfer parameters for the decode leg, plus P's
    /// media features when P was sent raw media.
    #[allow(clippy::result_large_err)]
    pub(crate) async fn prefill_prepared(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
        on_progress: Option<impl FnMut(u64)>,
    ) -> Result<PrefillReply, Response> {
        let mut proto = chat_to_generate_request(
            prepared.request.as_ref(),
            prepared.tokenized.token_ids.as_ref().to_vec(),
            engine_request_id.clone(),
        )
        .map_err(|error| (StatusCode::BAD_REQUEST, error).into_response())?;
        proto.engine_reasoning_gate = prepared.handle.engine_reasoning_gate.as_deref().cloned();
        if let Some(media) = prepared.media() {
            media
                .apply(&mut proto)
                .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error).into_response())?;
        }
        let raw_items = prepared.needs_prefill_media().then_some(proto.media.len());
        if raw_items.is_some() {
            let options = proto.response.get_or_insert_default();
            options.prompt_token_ids = true;
            options.prompt_media = true;
        }
        limit_to_prefill(&mut proto);
        set_kv_transfer_params(&mut proto, kv_transfer_params)
            .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error).into_response())?;

        let channel = self.checked_channel(worker_url, prepared).await?;
        let authorization = self.auth.grpc_bearer_for(worker_url).cloned();
        let mut abort = EngineAbortGuard::new(
            &channel,
            Some(&engine_request_id),
            self.connect_timeout,
            authorization.clone(),
        );
        let mut client = InferenceClient::new(channel);
        let mut tonic_req = tonic::Request::new(proto);
        tonic_req.set_timeout(self.request_timeout);
        if let Some(rank) = parse_dp_rank(worker_url) {
            tonic_req
                .metadata_mut()
                .insert(DP_RANK_METADATA, rank.to_string().parse().unwrap());
        }
        set_bearer_metadata(&mut tonic_req, authorization);
        let deadline = tokio::time::Instant::now() + self.request_timeout;
        let result = if let Some(report) = on_progress {
            let open = async {
                let stream = client.generate_stream(tonic_req).await?.into_inner();
                abort.answered();
                Ok(stream)
            };
            collect_prefill(open, report, deadline)
                .await
                .map(|(prompt, finish)| (prompt, Some(finish)))
        } else {
            match tokio::time::timeout_at(deadline, client.generate(tonic_req)).await {
                Ok(response) => response.map(|r| {
                    let reply = r.into_inner();
                    (reply.prompt_info, reply.outputs.and_then(|o| o.finish_info))
                }),
                Err(_) => Err(tonic::Status::deadline_exceeded("prefill timeout")),
            }
        };
        let (prompt, finish) = match result {
            Ok(reply) => {
                abort.disarm();
                reply
            }
            Err(status) if !generation_timed_out(&status, deadline) => {
                // A rejected RPC has no live stream to abort. A read error can leave one.
                if !abort.answered {
                    abort.disarm();
                }
                warn!(code = ?status.code(), msg = %status.message(), "prefill Generate failed");
                return Err((
                    grpc_status_code(&status),
                    format!("grpc Generate: {}", status.message()),
                )
                    .into_response());
            }
            Err(_) => {
                return Err((
                    StatusCode::GATEWAY_TIMEOUT,
                    "grpc Generate exceeded request timeout",
                )
                    .into_response());
            }
        };
        if finish
            .as_ref()
            .is_some_and(|finish| finish.finish_reason == FinishReason::Aborted as i32)
        {
            warn!(%engine_request_id, "prefill Generate finished aborted");
            return Err((StatusCode::BAD_GATEWAY, "grpc Generate: prefill aborted").into_response());
        }
        let media = raw_items
            .map(|items| {
                super::frontend::GrpcMedia::from_prefill(prompt.unwrap_or_default(), items)
            })
            .transpose()
            .map_err(|error| {
                warn!(%engine_request_id, %error, "prefill cannot hand its media to decode");
                (StatusCode::BAD_GATEWAY, error).into_response()
            })?;
        let kv_transfer_params = finish.and_then(|finish| {
            let present =
                finish.kv_transfer_params_json.is_some() || finish.kv_transfer_params.is_some();
            present.then(|| {
                serde_json::Value::Object(finish_transfer_object(
                    finish.kv_transfer_params_json.as_deref(),
                    finish.kv_transfer_params.as_ref(),
                ))
            })
        });
        Ok(PrefillReply {
            kv_transfer_params,
            media,
        })
    }

    pub(crate) async fn dispatch_prepared(
        &self,
        worker_url: &str,
        prepared: PreparedRequest,
        on_first_output: Option<FirstOutputCallback>,
        on_progress: Option<PrefillProgressCallback>,
        handoff: KvHandoff,
        observer: Option<std::sync::Arc<EngineOutcomeObserver>>,
    ) -> Response {
        let PreparedRequest {
            request,
            tokenized,
            handle,
            resolve_ms,
            t_req,
            shape,
            emit_token_ids,
        } = &prepared;
        let request = request.as_ref();
        let detok_prompt_ids = prepared.shared_prompt_ids().clone();
        let n_prompt_tokens = detok_prompt_ids.len();
        let adapt_ms = tokenized.adapt_ms;
        let template_ms = tokenized.template_ms;
        let encode_ms = tokenized.encode_ms;
        let frontend_ms = tokenized.frontend_ms();
        let encode_backend = tokenized.encode_backend;
        let cached_tokens = tokenized.cached_tokens;

        let request_id = match shape {
            ResponseShape::Chat => format!("chatcmpl-{}", Uuid::new_v4()),
            ResponseShape::Completion => format!("cmpl-{}", Uuid::new_v4()),
        };
        let model = request.model.clone().unwrap_or_else(|| "unknown".into());
        let created = now_secs();
        let skip_special = request.skip_special_tokens;
        let detok_tokenizer = handle.tokenizer();
        let abort_request_id = handoff.engine_request_id.clone();
        let guarded_local_prefill = handoff
            .kv_transfer_params
            .as_ref()
            .is_some_and(|params| params.get("max_local_prefill_tokens").is_some());
        let mut proto = match chat_to_generate_request(
            request,
            tokenized.token_ids.as_ref().to_vec(),
            handoff
                .engine_request_id
                .unwrap_or_else(|| request_id.clone()),
        ) {
            Ok(proto) => proto,
            Err(error) => return refuse_before_call(StatusCode::BAD_REQUEST, error),
        };
        proto.engine_reasoning_gate = handle.engine_reasoning_gate.as_deref().cloned();
        if let Some(media) = prepared.media() {
            if let Err(error) = media.apply(&mut proto) {
                return refuse_before_call(StatusCode::INTERNAL_SERVER_ERROR, error);
            }
        }
        if let Some(params) = &handoff.kv_transfer_params {
            if let Err(error) = set_kv_transfer_params(&mut proto, params) {
                return refuse_before_call(StatusCode::INTERNAL_SERVER_ERROR, error);
            }
        }

        let output_processor = match handle
            .output_chat
            .as_ref()
            .map(|chat| handle.chat_output_processor(chat.as_ref().clone(), &detok_prompt_ids))
            .transpose()
        {
            Ok(processor) => processor,
            Err(error) => {
                return refuse_before_call(
                    StatusCode::BAD_REQUEST,
                    format!("chat output parser: {error}"),
                )
            }
        };
        let t_connect = Instant::now();
        let channel = match self.checked_channel(worker_url, &prepared).await {
            Ok(channel) => channel,
            Err(response) => return response,
        };
        let grpc_connect_ms = t_connect.elapsed().as_secs_f64() * 1000.0;
        let authorization = self.auth.grpc_bearer_for(worker_url).cloned();
        let mut abort = EngineAbortGuard::new(
            &channel,
            abort_request_id.as_deref(),
            self.connect_timeout,
            authorization.clone(),
        );
        let mut client = InferenceClient::new(channel);

        let mut tonic_req = tonic::Request::new(proto);
        tonic_req.set_timeout(self.request_timeout);
        if let Some(rank) = parse_dp_rank(worker_url) {
            tonic_req
                .metadata_mut()
                .insert(DP_RANK_METADATA, rank.to_string().parse().unwrap());
        }
        set_bearer_metadata(&mut tonic_req, authorization);

        let t_invoke = Instant::now();
        let deadline = tokio::time::Instant::now() + self.request_timeout;
        let mut stream =
            match tokio::time::timeout_at(deadline, client.generate_stream(tonic_req)).await {
                Ok(Ok(s)) => {
                    abort.answered();
                    s.into_inner()
                }
                Ok(Err(status)) if !generation_timed_out(&status, deadline) => {
                    abort.disarm();
                    warn!(code = ?status.code(), msg = %status.message(), "GenerateStream failed");
                    return opening_error(status, guarded_local_prefill);
                }
                Ok(Err(_)) | Err(_) => {
                    return (
                        StatusCode::GATEWAY_TIMEOUT,
                        "grpc GenerateStream exceeded request timeout",
                    )
                        .into_response();
                }
            };
        let opening = if guarded_local_prefill {
            // Give the scheduler the worker's explicit refusal before publishing
            // a response body. Once any frame arrives, the attempt owns the stream.
            match read_generation(&mut stream, self.request_timeout, deadline).await {
                Ok(frame) => frame,
                Err(status) => {
                    if local_prefill_refused(&status) {
                        abort.disarm();
                    }
                    return opening_error(status, true);
                }
            }
        } else {
            None
        };
        let grpc_invoke_ms = t_invoke.elapsed().as_secs_f64() * 1000.0;

        let xfer_ms = grpc_connect_ms + grpc_invoke_ms;
        let stages = serde_json::json!({
            "path": "grpc",
            "encode_backend": encode_backend,
            "n_prompt_tokens": n_prompt_tokens,
            "resolve_ms": resolve_ms,
            "adapt_ms": adapt_ms,
            "template_ms": template_ms,
            "encode_ms": encode_ms,
            "encode_cached_tokens": cached_tokens,
            "frontend_ms": frontend_ms,
            "xfer_ms": xfer_ms,
            "grpc_connect_ms": grpc_connect_ms,
            "grpc_invoke_ms": grpc_invoke_ms,
        });

        let reply = ChatReply {
            request_id,
            model,
            created,
            tok: detok_tokenizer,
            prompt_ids: detok_prompt_ids,
            skip_special,
            prefer_worker_text: requires_worker_output_text(request),
            no_stop_trim: request.no_stop_trim,
            is_named_tool_choice: matches!(
                request.tool_choice,
                Some(crate::protocols::spec::ToolChoice::Function { .. })
            ),
            include_reasoning: request.include_reasoning
                && (!request.stream || request.stream_reasoning),
            include_usage: request
                .stream_options
                .as_ref()
                .and_then(|options| options.include_usage)
                .unwrap_or(false),
            shape: *shape,
            emit_token_ids: *emit_token_ids,
            request_timeout: self.request_timeout,
            deadline,
            stages,
            t_req: *t_req,
            on_first_output,
            on_progress,
            fail_on_abort: abort_request_id.is_some(),
            abort,
            observer,
            last_output: LastOutput::default(),
        };
        if let Some(processor) = output_processor {
            let stall_timeout = request.stream.then_some(self.sse_stall_timeout);
            return chat_output::respond(stream, opening, reply, processor, stall_timeout).await;
        }
        if request.stream {
            stream_openai(stream, opening, reply, n_prompt_tokens).await
        } else {
            collect_openai(stream, opening, reply).await
        }
    }
}

#[derive(Clone)]
pub(crate) struct LocalPrefillRefused;

fn local_prefill_refused(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::FailedPrecondition
        && status
            .metadata()
            .get("x-vllm-error-code")
            .is_some_and(|value| value == "local_prefill_limit_exceeded")
}

fn opening_error(status: tonic::Status, guarded: bool) -> Response {
    let mut response = (
        grpc_status_code(&status),
        format!("grpc GenerateStream: {}", status.message()),
    )
        .into_response();
    if guarded && local_prefill_refused(&status) {
        response.extensions_mut().insert(LocalPrefillRefused);
    }
    response
}

fn stages_header(stages: &serde_json::Value) -> HeaderValue {
    HeaderValue::from_str(&stages.to_string()).unwrap_or_else(|_| HeaderValue::from_static("{}"))
}

struct ChatReply {
    request_id: String,
    model: String,
    created: u64,
    tok: Option<DynTokenizer>,
    prompt_ids: Arc<[u32]>,
    skip_special: bool,
    prefer_worker_text: bool,
    no_stop_trim: bool,
    is_named_tool_choice: bool,
    include_reasoning: bool,
    include_usage: bool,
    shape: ResponseShape,
    emit_token_ids: bool,
    request_timeout: Duration,
    deadline: tokio::time::Instant,
    stages: serde_json::Value,
    t_req: Instant,
    on_first_output: Option<FirstOutputCallback>,
    on_progress: Option<PrefillProgressCallback>,
    /// A P/D decode leg reports an `abort` finish as an error, so the push
    /// path can cancel P instead of returning an aborted reply as success.
    fail_on_abort: bool,
    abort: EngineAbortGuard,
    observer: Option<std::sync::Arc<EngineOutcomeObserver>>,
    last_output: LastOutput,
}

fn fill_engine_ms(stages: &mut serde_json::Value) {
    // Diagnostic residual only. This subtracts router frontend and gRPC
    // invoke spans from first output; it is not direct EngineCore telemetry.
    let first = stages.get("first_token_ms").and_then(|v| v.as_f64());
    let pre = stages
        .get("resolve_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        + stages
            .get("frontend_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
        + stages
            .get("xfer_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
    if let Some(first) = first {
        stages["engine_ms"] = serde_json::json!(first - pre);
    }
}

/// Settle the producer's terminal `finish_reason` for a streaming attempt.
///
/// The body ends normally after `finish_reason="abort"`, so the attempt must
/// record an error (and therefore settle as failed) rather than succeeding on
/// EOF.
fn record_finish_outcome(observer: Option<&EngineOutcomeObserver>, finish: Option<&str>) -> bool {
    let aborted = finish == Some("abort");
    if aborted {
        if let Some(observer) = observer {
            observer.record_error();
        }
    }
    !aborted
}

// Each read has an idle timeout. For worker cancellations use the original
// grpc-timeout deadline, even when earlier frames have reset the idle timer.
async fn read_generation(
    stream: &mut (impl futures_util::TryStream<Ok = super::pb::GenerateResponse, Error = tonic::Status>
              + Unpin),
    idle_timeout: Duration,
    deadline: tokio::time::Instant,
) -> Result<Option<super::pb::GenerateResponse>, tonic::Status> {
    match tokio::time::timeout(idle_timeout, stream.try_next()).await {
        Ok(Ok(msg)) => Ok(msg),
        Ok(Err(status)) if !generation_timed_out(&status, deadline) => Err(status),
        Ok(Err(_)) | Err(_) => Err(tonic::Status::deadline_exceeded(
            "gRPC stream exceeded request timeout",
        )),
    }
}

/// Progress can precede prompt info. It must not emit a chat role chunk or
/// hide an output if a worker includes both fields in the same message.
fn progress_only(
    msg: &super::pb::GenerateResponse,
    callback: Option<&PrefillProgressCallback>,
) -> bool {
    let Some(progress) = &msg.prefill_progress else {
        return false;
    };
    if let Some(report) = callback {
        report(progress.remaining_prefill_tokens);
    }
    msg.prompt_info.is_none() && msg.outputs.is_none()
}

async fn stream_openai<S>(
    mut stream: S,
    mut opening: Option<super::pb::GenerateResponse>,
    reply: ChatReply,
    n_prompt_tokens: usize,
) -> Response
where
    S: Stream<Item = Result<super::pb::GenerateResponse, tonic::Status>> + Unpin + Send + 'static,
{
    let ChatReply {
        request_id,
        model,
        created,
        tok,
        prompt_ids,
        skip_special,
        prefer_worker_text,
        no_stop_trim: _,
        is_named_tool_choice: _,
        include_reasoning: _,
        include_usage,
        shape,
        emit_token_ids,
        request_timeout,
        deadline,
        mut stages,
        t_req,
        mut on_first_output,
        on_progress,
        fail_on_abort: _,
        abort,
        observer,
        last_output: _,
    } = reply;
    let header_stages = stages.clone();
    let stages_on = crate::backend::stages_enabled();
    let (mut sender, body, output_frame) = grpc_sse_channel(request_timeout);
    // Set before the frame that reports the failure is queued, so a reader of
    // that frame already sees it.
    let (failed_tx, failed_rx) = watch::channel(false);
    let client_ended = Arc::new(AtomicBool::new(false));
    let producer_client_ended = client_ended.clone();
    let producer = tokio::spawn(async move {
        let finished = async {
            let mut detok = tok
                .as_ref()
                .map(|t| decode_stream(&**t, prompt_ids.as_ref(), skip_special));
            let mut first = true;
            let mut first_token_logged = false;
            let mut prompt_tokens = n_prompt_tokens as u32;
            let mut engine_prompt_tokens: Option<u32> = None;
            let mut completion_tokens = 0u32;
            loop {
                let frame = match opening.take() {
                    Some(frame) => Ok(Some(frame)),
                    None => match tokio::time::timeout(request_timeout, stream.next()).await {
                        Ok(Some(Ok(msg))) => Ok(Some(msg)),
                        Ok(Some(Err(status))) if !generation_timed_out(&status, deadline) => {
                            Err(status)
                        }
                        Ok(None) => Ok(None),
                        Ok(Some(Err(_))) | Err(_) => Err(tonic::Status::deadline_exceeded(
                            "gRPC stream exceeded request timeout",
                        )),
                    },
                };
                match frame {
                    Ok(None) => break,
                    Ok(Some(msg)) => {
                        if progress_only(&msg, on_progress.as_ref()) {
                            continue;
                        }
                        if stages.get("first_grpc_msg_ms").is_none() {
                            stages["first_grpc_msg_ms"] =
                                serde_json::json!(t_req.elapsed().as_secs_f64() * 1000.0);
                        }
                        if let Some(info) = &msg.prompt_info {
                            prompt_tokens = info.num_prompt_tokens;
                            engine_prompt_tokens = Some(info.num_prompt_tokens);
                        }
                        if let Some(outputs) = &msg.outputs {
                            completion_tokens =
                                completion_tokens.saturating_add(outputs.num_tokens);
                        }
                        let (text, finish) =
                            match output_text_and_finish(&msg, &mut detok, prefer_worker_text) {
                                Ok(output) => output,
                                Err(error) => {
                                    if let Some(observer) = &observer {
                                        observer.record_error();
                                    }
                                    failed_tx.send_replace(true);
                                    publish_terminal(
                                        &sender.terminal,
                                        format!(
                                            "data: {{\"error\":{}}}\n\n",
                                            serde_json::to_string(&error).unwrap_or_default()
                                        ),
                                    );
                                    return false;
                                }
                            };
                        if finish.as_deref() == Some("abort") {
                            failed_tx.send_replace(true);
                        }
                        let generated_output = has_generated_output(&msg, &text);
                        if !first_token_logged && !text.is_empty() {
                            stages["first_token_ms"] =
                                serde_json::json!(t_req.elapsed().as_secs_f64() * 1000.0);
                            stages["first_detok_ms"] = stages["first_token_ms"].clone();
                            fill_engine_ms(&mut stages);
                            if stages_on {
                                info!(%stages, "grpc generate stages");
                                if matches!(
                                    sender
                                        .enqueue(format!(": router-stages {stages}\n\n"), false)
                                        .await,
                                    Enqueue::Stalled
                                ) {
                                    return false;
                                }
                            }
                            first_token_logged = true;
                        }
                        // Ids alone qualify: the decoder buffers byte-fallback
                        // fragments, so text can be empty while the frame holds
                        // tokens a token-exact client still needs.
                        let output_token_ids = if emit_token_ids {
                            msg.outputs
                                .as_ref()
                                .map(|outputs| outputs.token_ids.clone())
                                .filter(|ids| !ids.is_empty())
                        } else {
                            None
                        };
                        if !text.is_empty()
                            || output_token_ids.is_some()
                            || finish.is_some()
                            || (first && shape == ResponseShape::Chat)
                        {
                            let line = sse_chunk(
                                shape,
                                &request_id,
                                &model,
                                created,
                                &text,
                                first,
                                finish.clone(),
                                output_token_ids,
                            );
                            if !matches!(
                                sender.enqueue(line, generated_output).await,
                                Enqueue::Queued
                            ) {
                                return false;
                            }
                            first = false;
                        }
                        if on_first_output.is_some() && !sender.tx.is_closed() {
                            notify_first_output(&msg, generated_output, &mut on_first_output);
                        }
                        if finish.is_some() {
                            if let Some(observer) = &observer {
                                observer.record_usage(EngineUsage {
                                    prompt_tokens: engine_prompt_tokens
                                        .map(|tokens| tokens as usize),
                                    completion_tokens: completion_tokens as usize,
                                });
                            }
                            if include_usage {
                                let usage = Usage {
                                    prompt_tokens,
                                    completion_tokens,
                                    total_tokens: prompt_tokens + completion_tokens,
                                    completion_tokens_details: None,
                                };
                                let line =
                                    sse_usage_chunk(shape, &request_id, &model, created, usage);
                                if matches!(sender.enqueue(line, false).await, Enqueue::Stalled) {
                                    // Finish already reached the client. A stall
                                    // on the usage frame is backpressure, not a
                                    // worker failure, so the abort guard drops.
                                    return record_finish_outcome(
                                        observer.as_deref(),
                                        finish.as_deref(),
                                    );
                                }
                            }
                            if matches!(
                                sender.enqueue(SSE_DONE.to_string(), false).await,
                                Enqueue::Stalled
                            ) {
                                return record_finish_outcome(
                                    observer.as_deref(),
                                    finish.as_deref(),
                                );
                            }
                            return record_finish_outcome(observer.as_deref(), finish.as_deref());
                        }
                    }
                    Err(status) => {
                        if let Some(observer) = &observer {
                            observer.record_error();
                        }
                        failed_tx.send_replace(true);
                        publish_terminal(
                            &sender.terminal,
                            format!(
                                "data: {{\"error\":{}}}\n\n",
                                serde_json::to_string(status.message()).unwrap_or_default()
                            ),
                        );
                        return false;
                    }
                }
            }
            if let Some(observer) = &observer {
                observer.record_error();
            }
            failed_tx.send_replace(true);
            publish_terminal(
                &sender.terminal,
                "data: {\"error\":\"gRPC stream closed before finish_info\"}\n\n".to_string(),
            );
            false
        }
        .await;
        if finished {
            abort.disarm();
        } else {
            // A worker failure is already set at this point.
            if !*failed_tx.borrow() {
                producer_client_ended.store(true, Ordering::Release);
            }
            failed_tx.send_replace(true);
        }
    });

    let body = Body::from_stream(body);
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache");
    if stages_on {
        builder = builder.header("x-router-stages", stages_header(&header_stages));
    }
    let mut response = builder
        .body(body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    response.extensions_mut().insert(
        GrpcStreamTask::with_output_frame(producer, output_frame)
            .with_failure(failed_rx)
            .with_client_ended(client_ended),
    );
    response
}

/// Bounded SSE body. Chunks already queued are delivered first. If the
/// producer stopped because the client was not reading, the stall error
/// follows those chunks. The frame that was waiting for a slot is not
/// emitted as a normal token, and the body does not end with `[DONE]`.
struct GrpcSseBody {
    rx: mpsc::Receiver<Result<String, std::io::Error>>,
    terminal: watch::Receiver<Option<String>>,
    finished: bool,
    /// The first poll hands off to the client unless P/D is staging a prefix.
    stall_arm: Option<GrpcSseHandoff>,
}

impl Stream for GrpcSseBody {
    type Item = Result<String, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(arm) = this.stall_arm.take() {
            if matches!(*arm.0.borrow(), HandoffState::Waiting) {
                arm.arm();
            }
        }
        if this.finished {
            return Poll::Ready(None);
        }
        match this.rx.poll_recv(cx) {
            Poll::Ready(Some(item)) => Poll::Ready(Some(item)),
            Poll::Ready(None) => {
                this.finished = true;
                match this.terminal.borrow().clone() {
                    Some(line) => Poll::Ready(Some(Ok(line))),
                    None => Poll::Ready(None),
                }
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn collect_openai(
    mut stream: tonic::Streaming<super::pb::GenerateResponse>,
    mut opening: Option<super::pb::GenerateResponse>,
    reply: ChatReply,
) -> Response {
    let ChatReply {
        request_id,
        model,
        created,
        tok,
        prompt_ids,
        skip_special,
        prefer_worker_text,
        no_stop_trim: _,
        is_named_tool_choice: _,
        include_reasoning: _,
        include_usage: _,
        shape,
        emit_token_ids,
        request_timeout,
        deadline,
        mut stages,
        t_req,
        mut on_first_output,
        on_progress,
        fail_on_abort,
        abort,
        observer,
        last_output: _,
    } = reply;
    let mut detok = tok
        .as_ref()
        .map(|t| decode_stream(&**t, prompt_ids.as_ref(), skip_special));
    let mut text = String::new();
    let mut token_ids: Vec<u32> = Vec::new();
    let mut finish = None;
    let mut prompt_tokens = prompt_ids.len() as u32;
    let mut engine_prompt_tokens: Option<u32> = None;
    let mut completion_tokens = 0u32;
    loop {
        let frame = match opening.take() {
            Some(frame) => Ok(Some(frame)),
            None => read_generation(&mut stream, request_timeout, deadline).await,
        };
        match frame {
            Ok(None) => break,
            Ok(Some(msg)) => {
                if progress_only(&msg, on_progress.as_ref()) {
                    continue;
                }
                if stages.get("first_grpc_msg_ms").is_none() {
                    stages["first_grpc_msg_ms"] =
                        serde_json::json!(t_req.elapsed().as_secs_f64() * 1000.0);
                }
                if let Some(info) = &msg.prompt_info {
                    prompt_tokens = info.num_prompt_tokens;
                    engine_prompt_tokens = Some(info.num_prompt_tokens);
                }
                let (delta, reason) =
                    match output_text_and_finish(&msg, &mut detok, prefer_worker_text) {
                        Ok(output) => output,
                        Err(error) => {
                            if let Some(observer) = &observer {
                                observer.record_error();
                            }
                            return (StatusCode::BAD_GATEWAY, error).into_response();
                        }
                    };
                if on_first_output.is_some() {
                    notify_first_output(
                        &msg,
                        has_generated_output(&msg, &delta),
                        &mut on_first_output,
                    );
                }
                if stages.get("first_token_ms").is_none() && !delta.is_empty() {
                    stages["first_token_ms"] =
                        serde_json::json!(t_req.elapsed().as_secs_f64() * 1000.0);
                    stages["first_detok_ms"] = stages["first_token_ms"].clone();
                    fill_engine_ms(&mut stages);
                }
                text.push_str(&delta);
                if let Some(outputs) = &msg.outputs {
                    completion_tokens = completion_tokens.saturating_add(outputs.num_tokens);
                    if emit_token_ids {
                        token_ids.extend_from_slice(&outputs.token_ids);
                    }
                }
                if reason.is_some() {
                    finish = reason;
                }
            }
            Err(status) => {
                if let Some(observer) = &observer {
                    observer.record_error();
                }
                if status.code() == tonic::Code::DeadlineExceeded {
                    return (StatusCode::GATEWAY_TIMEOUT, status.message().to_owned())
                        .into_response();
                }
                return (
                    StatusCode::BAD_GATEWAY,
                    format!("grpc stream: {}", status.message()),
                )
                    .into_response();
            }
        }
    }
    if finish.is_none() {
        if let Some(observer) = &observer {
            observer.record_error();
        }
        return (
            StatusCode::BAD_GATEWAY,
            "gRPC stream closed before finish_info",
        )
            .into_response();
    }
    if let Some(observer) = &observer {
        observer.record_usage(EngineUsage {
            prompt_tokens: engine_prompt_tokens.map(|tokens| tokens as usize),
            completion_tokens: completion_tokens as usize,
        });
    }
    abort.disarm();
    // Program settlement must see aborts even when this adapter preserves the
    // regular (non-PD) HTTP response status for compatibility.
    let succeeded = record_finish_outcome(observer.as_deref(), finish.as_deref());
    if fail_on_abort && !succeeded {
        warn!(%request_id, "gRPC decode finished aborted");
        return (StatusCode::BAD_GATEWAY, "gRPC decode finished aborted").into_response();
    }
    let mut resp = match shape {
        ResponseShape::Chat => axum::Json(final_response(
            &request_id,
            &model,
            created,
            text,
            finish,
            prompt_tokens,
            completion_tokens,
        ))
        .into_response(),
        ResponseShape::Completion => axum::Json(completion_final_response(
            &request_id,
            &model,
            created,
            text,
            finish,
            prompt_tokens,
            completion_tokens,
            emit_token_ids.then_some(token_ids),
            emit_token_ids.then(|| prompt_ids.to_vec()),
        ))
        .into_response(),
    };
    if crate::backend::stages_enabled() {
        resp.headers_mut()
            .insert("x-router-stages", stages_header(&stages));
        info!(%stages, "grpc generate stages");
    }
    resp
}

fn notify_first_output(
    msg: &super::pb::GenerateResponse,
    generated_output: bool,
    callback: &mut Option<FirstOutputCallback>,
) {
    let aborted = msg
        .outputs
        .as_ref()
        .and_then(|output| output.finish_info.as_ref())
        .is_some_and(|finish| finish.finish_reason == FinishReason::Aborted as i32);
    if aborted {
        // Non-streaming collection drains the RPC. Late messages cannot
        // establish first output after an abort, even a tokenless one.
        *callback = None;
    } else if let Some(callback) = callback.take_if(|_| generated_output) {
        callback();
    }
}

fn output_text_and_finish(
    msg: &super::pb::GenerateResponse,
    detok: &mut Option<Box<dyn IncrementalDecoderTrait + '_>>,
    prefer_worker_text: bool,
) -> Result<(String, Option<String>), String> {
    let Some(outputs) = &msg.outputs else {
        return Ok((String::new(), None));
    };
    let finish = outputs
        .finish_info
        .as_ref()
        .and_then(|info| finish_reason_name(info.finish_reason));
    if prefer_worker_text {
        return Ok((outputs.text.clone(), finish));
    }
    let has_decoder = detok.is_some();
    let mut decoded = String::new();
    if !outputs.token_ids.is_empty() {
        if let Some(decoder) = detok.as_deref_mut() {
            decoded = emit_detok(decoder, &outputs.token_ids)
                .map_err(|error| format!("detokenization failed: {error}"))?;
        }
    }
    // vLLM may send finish_info in a separate response with no token_ids.
    // Always flush on terminal output so buffered UTF-8/special-token state
    // cannot be silently dropped.
    if finish.is_some() {
        if let Some(decoder) = detok.as_deref_mut() {
            let (last, _) = decoder
                .flush(None)
                .map_err(|error| format!("detokenization flush failed: {error}"))?;
            if let Some(last) = last {
                decoded.push_str(&last.text);
            }
        }
    }
    let text = if outputs.token_ids.is_empty() || !has_decoder {
        outputs.text.clone()
    } else {
        decoded
    };
    Ok((text, finish))
}

fn has_generated_output(msg: &super::pb::GenerateResponse, text: &str) -> bool {
    msg.outputs.as_ref().is_some_and(|outputs| {
        outputs.num_tokens > 0 || !outputs.token_ids.is_empty() || !text.is_empty()
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::backend::pb::{GenerateResponse, PromptInfo, SequenceOutput};
    use futures_util::{Stream, StreamExt};
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};

    #[tokio::test(flavor = "current_thread")]
    async fn enabled_channel_task_keeps_local_subscriber_without_retaining_span() {
        use tracing_subscriber::{layer::SubscriberExt, Layer};

        struct CountEvents(Arc<std::sync::atomic::AtomicUsize>);
        impl<S: tracing::Subscriber> Layer<S> for CountEvents {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                if event.metadata().target() == "grpc_executor_subscriber" {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let events = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let subscriber = tracing_subscriber::registry().with(CountEvents(events.clone()));
        let subscriber_guard = tracing::subscriber::set_default(subscriber);
        let request = tracing::info_span!("local_grpc_request");
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        {
            let _entered = request.enter();
            hyper::rt::Executor::execute(
                &ChannelTaskExecutor {
                    otel_enabled: || true,
                },
                async move {
                    tracing::info!(target: "grpc_executor_subscriber", "connection task still logs");
                    let _ = finished_tx.send(tracing::Span::current().is_none());
                },
            );
        }
        drop(request);
        // A current-thread runtime cannot poll the spawned task before this
        // scope ends. Its dispatcher must survive independently of the caller.
        drop(subscriber_guard);
        assert!(tokio::time::timeout(Duration::from_secs(5), finished_rx)
            .await
            .unwrap()
            .unwrap());
        assert_eq!(
            events.load(Ordering::SeqCst),
            1,
            "detached tasks retain the dispatcher for ordinary connection logs"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn channel_executor_detaches_enabled_tasks_and_preserves_disabled_context() {
        use tracing_subscriber::{
            layer::{Context, SubscriberExt},
            registry::LookupSpan,
            Layer,
        };

        struct CloseRequest(Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>);

        impl<S> Layer<S> for CloseRequest
        where
            S: tracing::Subscriber + for<'lookup> LookupSpan<'lookup>,
        {
            fn on_close(&self, id: tracing::span::Id, context: Context<'_, S>) {
                if context
                    .span(&id)
                    .is_none_or(|span| span.name() != "grpc_channel_request")
                {
                    return;
                }
                if let Some(closed) = self.0.lock().unwrap().take() {
                    let _ = closed.send(());
                }
            }
        }

        for enabled in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("grpc://{}", listener.local_addr().unwrap());
            let (_, health) = tonic_health::server::health_reporter();
            let server = tokio::spawn(
                tonic::transport::Server::builder()
                    .add_service(health)
                    .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
            );
            // Avoid changing process-global OTel state in parallel library tests.
            let backend = GrpcEngineBackend {
                channel_executor: ChannelTaskExecutor {
                    otel_enabled: if enabled { || true } else { || false },
                },
                ..Default::default()
            };
            let (closed_tx, mut closed_rx) = tokio::sync::oneshot::channel();
            let close = CloseRequest(Arc::new(std::sync::Mutex::new(Some(closed_tx))));
            let _subscriber =
                tracing::subscriber::set_default(tracing_subscriber::registry().with(close));
            let request = tracing::info_span!(target: "otel_trace", "grpc_channel_request");
            let channel = backend.channel_for(&url).instrument(request).await.unwrap();
            let mut client = tonic_health::pb::health_client::HealthClient::new(channel);
            client
                .check(tonic_health::pb::HealthCheckRequest::default())
                .await
                .unwrap();
            drop(client);
            assert_eq!(backend.clients.len(), 1);
            if !enabled {
                assert!(matches!(
                    closed_rx.try_recv(),
                    Err(tokio::sync::oneshot::error::TryRecvError::Empty)
                ));
                backend.remove_client(&url);
            }
            tokio::time::timeout(Duration::from_secs(5), closed_rx)
                .await
                .expect("only disabled tracing may retain the request until eviction")
                .unwrap();
            server.abort();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_progress_does_not_restart_the_deadline() {
        use crate::backend::pb::PrefillProgress;
        use tokio_stream::StreamExt;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let open = async {
            tokio::time::sleep(Duration::from_secs(6)).await;
            let frames = [8, 4].map(|remaining| {
                Ok(GenerateResponse {
                    prefill_progress: Some(PrefillProgress {
                        remaining_prefill_tokens: remaining,
                    }),
                    ..Default::default()
                })
            });
            Ok(Box::pin(
                tokio_stream::iter(frames).throttle(Duration::from_secs(6)),
            ))
        };
        let mut reports = Vec::new();
        let err = collect_prefill(open, |n| reports.push(n), deadline)
            .await
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(reports, [8]);
    }

    #[tokio::test]
    async fn prefill_keeps_the_last_finish_and_requires_one() {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let collect = |counts: Vec<u32>| {
            let frames = counts.into_iter().map(|num_output_tokens| {
                Ok(GenerateResponse {
                    outputs: Some(SequenceOutput {
                        finish_info: Some(FinishInfo {
                            num_output_tokens,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
            });
            collect_prefill(
                async move { Ok(tokio_stream::iter(frames)) },
                |_| {},
                deadline,
            )
        };
        assert_eq!(collect(vec![1, 2]).await.unwrap().1.num_output_tokens, 2);
        assert!(collect(vec![]).await.is_err());
    }

    #[test]
    fn generation_deadline_distinguishes_tonic_expiry_from_early_cancellation() {
        let now = tokio::time::Instant::now();
        let later = now + Duration::from_secs(60);
        let cancelled = tonic::Status::from_error(Box::new(tonic::TimeoutExpired(())));
        assert_eq!(cancelled.code(), tonic::Code::Cancelled);
        assert!(generation_timed_out(&cancelled, now));
        assert!(!generation_timed_out(
            &tonic::Status::cancelled("worker cancelled"),
            later
        ));
        assert!(generation_timed_out(
            &tonic::Status::deadline_exceeded("worker deadline"),
            later
        ));
        assert!(!generation_timed_out(
            &tonic::Status::unavailable("worker down"),
            now
        ));
    }

    #[test]
    fn prompt_info_does_not_count_as_generated_output() {
        let prompt_info = GenerateResponse {
            prefill_progress: None,
            prompt_info: Some(PromptInfo {
                num_prompt_tokens: 32,
                ..Default::default()
            }),
            outputs: None,
        };
        assert!(!has_generated_output(&prompt_info, ""));

        let decode_started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let decode_started_callback = decode_started.clone();
        let callback: FirstOutputCallback = Box::new(move || {
            decode_started_callback.fetch_add(1, Ordering::Relaxed);
        });
        let mut pending = Some(callback);
        notify_first_output(
            &prompt_info,
            has_generated_output(&prompt_info, ""),
            &mut pending,
        );
        assert_eq!(decode_started.load(Ordering::Relaxed), 0);

        let output = GenerateResponse {
            prefill_progress: None,
            prompt_info: None,
            outputs: Some(SequenceOutput {
                num_tokens: 1,
                token_ids: vec![42],
                ..Default::default()
            }),
        };
        assert!(has_generated_output(&output, ""));
        notify_first_output(&output, has_generated_output(&output, ""), &mut pending);
        notify_first_output(&output, has_generated_output(&output, ""), &mut pending);
        assert_eq!(decode_started.load(Ordering::Relaxed), 1);
    }

    /// The first output must not be reported once the client is gone: the
    /// callback commits routing history and releases the EC transfer guard.
    #[tokio::test]
    async fn first_output_after_client_disconnect_is_not_reported() {
        use prost::Message;
        use tonic::codec::Codec;

        for disconnect in [false, true] {
            let output = GenerateResponse {
                outputs: Some(SequenceOutput {
                    text: "hi".into(),
                    num_tokens: 1,
                    token_ids: vec![42],
                    ..Default::default()
                }),
                ..Default::default()
            }
            .encode_to_vec();
            let mut frame = vec![0];
            frame.extend_from_slice(&(output.len() as u32).to_be_bytes());
            frame.extend_from_slice(&output);
            let stream = tonic::Streaming::new_response(
                tonic_prost::ProstCodec::<GenerateResponse, GenerateResponse>::default().decoder(),
                Body::from(frame),
                StatusCode::OK,
                None,
                None,
            );
            let reported = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let callback = reported.clone();
            let timeout = Duration::from_secs(5);
            let reply = ChatReply {
                request_id: "r".into(),
                model: "m".into(),
                created: 0,
                tok: None,
                prompt_ids: Arc::from([1]),
                skip_special: true,
                prefer_worker_text: true,
                no_stop_trim: false,
                is_named_tool_choice: false,
                include_reasoning: true,
                include_usage: false,
                shape: ResponseShape::Chat,
                emit_token_ids: false,
                request_timeout: timeout,
                deadline: tokio::time::Instant::now() + timeout,
                stages: serde_json::json!({}),
                t_req: Instant::now(),
                on_first_output: Some(Box::new(move || callback.store(true, Ordering::Relaxed))),
                on_progress: None,
                fail_on_abort: false,
                abort: EngineAbortGuard::default(),
                observer: None,
                last_output: LastOutput::default(),
            };
            // The producer has not run yet on this single-threaded runtime.
            let (parts, body) = stream_openai(stream, None, reply, 1).await.into_parts();
            let body = (!disconnect).then_some(body);
            let outcome = parts.extensions.get::<GrpcStreamTask>().unwrap().outcome();
            // The stream has no finish frame, so the producer ends as failed.
            assert!(tokio::time::timeout(timeout, outcome).await.unwrap());
            assert_eq!(reported.load(Ordering::Relaxed), !disconnect);
            drop(body);
        }
    }

    #[test]
    fn aborted_response_does_not_notify_first_output() {
        for token_ids in [vec![], vec![42]] {
            let aborted = GenerateResponse {
                outputs: Some(SequenceOutput {
                    num_tokens: token_ids.len() as u32,
                    token_ids,
                    finish_info: Some(super::super::pb::FinishInfo {
                        finish_reason: FinishReason::Aborted as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let callback: FirstOutputCallback = Box::new(|| panic!("output after abort"));
            let mut pending = Some(callback);
            notify_first_output(&aborted, has_generated_output(&aborted, ""), &mut pending);
            assert!(pending.is_none());
        }
    }

    #[tokio::test]
    async fn output_frame_latches_to_the_first_generated_response() {
        let (tx, _rx) = mpsc::channel(4);
        let (mut producer, mut consumer) = output_frame_tracking();

        assert!(send_stream_chunk(&tx, &mut producer, "prompt info".into(), false).await);
        assert!(!consumer.on_frame());

        assert!(send_stream_chunk(&tx, &mut producer, "first token".into(), true).await);
        assert!(consumer.on_frame());

        assert!(send_stream_chunk(&tx, &mut producer, "second token".into(), true).await);
        assert!(consumer.on_frame());
    }

    fn token_frame(index: usize, last: bool) -> GenerateResponse {
        use crate::backend::pb::finish_info::FinishReason;
        use crate::backend::pb::FinishInfo;

        let text = format!("tok-{index}");
        GenerateResponse {
            prompt_info: None,
            outputs: Some(SequenceOutput {
                index: 0,
                text,
                num_tokens: 1,
                token_ids: vec![],
                finish_info: last.then(|| FinishInfo {
                    num_output_tokens: (index as u32) + 1,
                    finish_reason: FinishReason::Stop as i32,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// Every `poll_next` is ready, so an unbounded reader would drain `total`
    /// before the client touched the body.
    struct ReadyFrames {
        left: usize,
        total: usize,
        pulled: Arc<AtomicUsize>,
    }

    impl Stream for ReadyFrames {
        type Item = Result<GenerateResponse, tonic::Status>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            let this = self.get_mut();
            if this.left == 0 {
                return Poll::Ready(None);
            }
            let index = this.total - this.left;
            this.left -= 1;
            this.pulled.fetch_add(1, Ordering::Relaxed);
            Poll::Ready(Some(Ok(token_frame(index, this.left == 0))))
        }
    }

    fn reply_for(timeout: Duration) -> ChatReply {
        ChatReply {
            request_id: "req".into(),
            model: "m".into(),
            created: 1,
            tok: None,
            prompt_ids: Arc::from([]),
            skip_special: false,
            prefer_worker_text: false,
            no_stop_trim: false,
            is_named_tool_choice: false,
            include_reasoning: true,
            deadline: tokio::time::Instant::now() + Duration::from_secs(60),
            include_usage: false,
            shape: ResponseShape::Chat,
            emit_token_ids: false,
            request_timeout: timeout,
            stages: serde_json::json!({}),
            t_req: Instant::now(),
            on_first_output: None,
            on_progress: None,
            fail_on_abort: false,
            abort: EngineAbortGuard::default(),
            observer: None,
            last_output: LastOutput::default(),
        }
    }

    async fn stream_ready<S>(stream: S, timeout: Duration) -> Response
    where
        S: Stream<Item = Result<GenerateResponse, tonic::Status>> + Unpin + Send + 'static,
    {
        stream_openai(stream, None, reply_for(timeout), 0).await
    }

    #[tokio::test]
    async fn stalled_client_stops_pulling_generate_stream() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let total = 100;
        let stream = ReadyFrames {
            left: total,
            total,
            pulled: pulled.clone(),
        };
        let response = stream_ready(stream, Duration::from_millis(200)).await;
        let mut body = response.into_body().into_data_stream();
        let _first = body.next().await.expect("handoff").expect("chunk");
        tokio::time::sleep(Duration::from_millis(500)).await;
        let after_stall = pulled.load(Ordering::Relaxed);
        // Unread, the producer holds a full queue plus one blocked send.
        // The handoff read frees that slot, so one more frame is pulled and
        // then blocks until the stall timer fires.
        assert_eq!(
            after_stall,
            GRPC_SSE_QUEUE_CHUNKS + 2,
            "one handed-off frame, a full queue of {GRPC_SSE_QUEUE_CHUNKS}, and the frame waiting for the next slot; pulled {after_stall} of {total}"
        );
        drop(body);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            pulled.load(Ordering::Relaxed),
            after_stall,
            "GenerateStream kept being polled after the hand-off stalled"
        );
    }

    #[tokio::test]
    async fn resumed_reader_sees_a_stall_error_after_buffered_frames() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let total = 100;
        let stream = ReadyFrames {
            left: total,
            total,
            pulled: pulled.clone(),
        };
        let response = stream_ready(stream, Duration::from_millis(200)).await;
        let mut body = response.into_body().into_data_stream();
        let first = body.next().await.expect("handoff").expect("chunk");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(pulled.load(Ordering::Relaxed) > GRPC_SSE_QUEUE_CHUNKS);

        let mut text = String::from_utf8(first.to_vec()).unwrap();
        while let Some(chunk) = body.next().await {
            text.push_str(core::str::from_utf8(&chunk.expect("chunk")).unwrap());
        }
        // The handoff read admits the frame that was blocked on the full
        // queue. The following pull is the one the stall replaces.
        for index in 0..=GRPC_SSE_QUEUE_CHUNKS {
            assert!(
                text.contains(&format!("tok-{index}")),
                "missing buffered tok-{index} in {text}"
            );
        }
        let last_buffered = text
            .rfind(&format!("tok-{GRPC_SSE_QUEUE_CHUNKS}"))
            .expect("last buffered token");
        let error_at = text
            .find("gRPC stream stalled because the client stopped reading")
            .expect("stall error");
        assert!(
            error_at > last_buffered,
            "the stall error must follow the buffered frames"
        );
        assert!(
            !text.contains(&format!("tok-{}", GRPC_SSE_QUEUE_CHUNKS + 1)),
            "the frame that was waiting for a slot was emitted as a normal token: {text}"
        );
        assert!(!text.contains("[DONE]"), "{text}");
        assert!(pulled.load(Ordering::Relaxed) > GRPC_SSE_QUEUE_CHUNKS);
    }

    /// A client that stops reading ends the stream, unless the worker had
    /// already failed: a stall after an abort does not hide the abort.
    #[tokio::test]
    async fn a_client_stall_is_told_apart_from_a_worker_failure() {
        for (case, frames, client_ended) in [
            ("stall", GRPC_SSE_QUEUE_CHUNKS + 2, true),
            ("upstream timeout", GRPC_SSE_QUEUE_CHUNKS, false),
            ("abort, then stall", GRPC_SSE_QUEUE_CHUNKS + 1, false),
        ] {
            let aborts = case.starts_with("abort");
            let stream = futures_util::stream::iter((0..frames).map(move |index| {
                let last = aborts && index + 1 == frames;
                let mut frame = token_frame(index, last);
                if let Some(info) = frame.outputs.as_mut().unwrap().finish_info.as_mut() {
                    info.finish_reason =
                        crate::backend::pb::finish_info::FinishReason::Aborted as i32;
                }
                Ok(frame)
            }))
            .chain(futures_util::stream::pending());
            let response = stream_ready(stream, Duration::from_millis(200)).await;
            let task = response.extensions().get::<GrpcStreamTask>().cloned();
            let task = task.expect("stream task");
            let mut body = response.into_body().into_data_stream();
            body.next().await.expect("handoff").expect("chunk");
            let producer = task.take().expect("producer");
            tokio::time::timeout(Duration::from_secs(10), producer)
                .await
                .expect("the stream ends while the body stays unread")
                .unwrap();
            assert!(task.has_failed(), "{case}");
            assert_eq!(task.client_ended(), client_ended, "{case}");
        }
    }

    /// Finish is already queued. Only `[DONE]` is waiting on a full queue.
    /// That stall is client backpressure, so the failure watch stays clear.
    #[tokio::test]
    async fn done_frame_stall_is_not_a_worker_failure() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let total = GRPC_SSE_QUEUE_CHUNKS + 1;
        let stream = ReadyFrames {
            left: total,
            total,
            pulled: pulled.clone(),
        };
        let response = stream_ready(stream, Duration::from_millis(200)).await;
        let failed = response
            .extensions()
            .get::<GrpcStreamTask>()
            .expect("stream task")
            .failure();
        tokio::pin!(failed);
        let mut body = response.into_body().into_data_stream();
        let _first = body.next().await.expect("handoff").expect("chunk");
        tokio::select! {
            _ = &mut failed => panic!("a finished generation was reported as a worker failure"),
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
        let mut text = String::new();
        while let Some(chunk) = body.next().await {
            text.push_str(core::str::from_utf8(&chunk.expect("chunk")).unwrap());
        }
        assert!(
            text.contains("gRPC stream stalled because the client stopped reading"),
            "{text}"
        );
        assert!(!text.contains("[DONE]"), "{text}");
    }

    #[tokio::test]
    async fn reading_the_body_receives_every_frame() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let total = 20;
        let stream = ReadyFrames {
            left: total,
            total,
            pulled: pulled.clone(),
        };
        let response = stream_ready(stream, Duration::from_secs(30)).await;
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("sse body");
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        for index in 0..total {
            assert!(
                text.contains(&format!("tok-{index}")),
                "missing tok-{index} in {text}"
            );
        }
        assert!(text.contains("[DONE]"), "{text}");
        assert_eq!(pulled.load(Ordering::Relaxed), total);
    }

    #[tokio::test]
    async fn held_response_does_not_stall_before_handoff() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let total = 100;
        let stream = ReadyFrames {
            left: total,
            total,
            pulled: pulled.clone(),
        };
        let response = stream_ready(stream, Duration::from_millis(200)).await;
        let failed = response
            .extensions()
            .get::<GrpcStreamTask>()
            .expect("stream task")
            .failure();
        tokio::pin!(failed);
        tokio::select! {
            _ = &mut failed => panic!("held decode failed before the response was returned"),
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
        assert_eq!(pulled.load(Ordering::Relaxed), GRPC_SSE_QUEUE_CHUNKS + 1);
        let mut body = response.into_body().into_data_stream();
        let _first = body.next().await.expect("handoff").expect("chunk");
        tokio::time::timeout(Duration::from_secs(2), failed)
            .await
            .expect("stall after handoff");
    }

    /// Eight ready frames fill the queue. The next pull stays pending, so
    /// `GenerateStream` hits `request_timeout` with no free SSE slot.
    struct FramesThenPending {
        left: usize,
        pulled: Arc<AtomicUsize>,
    }

    impl Stream for FramesThenPending {
        type Item = Result<GenerateResponse, tonic::Status>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            let this = self.get_mut();
            if this.left == 0 {
                return Poll::Pending;
            }
            let index = GRPC_SSE_QUEUE_CHUNKS - this.left;
            this.left -= 1;
            this.pulled.fetch_add(1, Ordering::Relaxed);
            Poll::Ready(Some(Ok(token_frame(index, false))))
        }
    }

    #[tokio::test]
    async fn upstream_timeout_is_not_replaced_by_a_client_stall() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let stream = FramesThenPending {
            left: GRPC_SSE_QUEUE_CHUNKS,
            pulled: pulled.clone(),
        };
        let started = tokio::time::Instant::now();
        let response = stream_ready(stream, Duration::from_millis(400)).await;
        let failed = response
            .extensions()
            .get::<GrpcStreamTask>()
            .expect("stream task")
            .failure();
        tokio::time::timeout(Duration::from_millis(700), failed)
            .await
            .expect("upstream timeout while the body stays unread");
        let elapsed = started.elapsed();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("sse body");
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            elapsed < Duration::from_millis(700),
            "a full queue must not wait a second timeout, elapsed {elapsed:?}: {text}"
        );
        assert!(
            text.contains("gRPC stream exceeded request timeout"),
            "{text}"
        );
        assert!(!text.contains("stopped reading"), "{text}");
        assert!(!text.contains("[DONE]"), "{text}");
        for index in 0..GRPC_SSE_QUEUE_CHUNKS {
            assert!(text.contains(&format!("tok-{index}")), "{text}");
        }
    }

    #[test]
    fn abort_finish_records_an_error_and_fails_the_round() {
        let observer = EngineOutcomeObserver::default();
        assert!(!record_finish_outcome(Some(&observer), Some("abort")));
        assert!(observer.failed());

        let observer = EngineOutcomeObserver::default();
        assert!(record_finish_outcome(Some(&observer), Some("stop")));
        assert!(!observer.failed());

        // No observer still reports the aborted round as failed.
        assert!(!record_finish_outcome(None, Some("abort")));
    }
}
