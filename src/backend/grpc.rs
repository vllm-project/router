//! tonic client for vLLM rust `Inference.GenerateStream`.
//!
//! Tokenize on the router, send `token_ids`, detok the returned ids.
//! Channel cache is per connect URI.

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

use futures_util::{Stream, StreamExt};
use tokio::sync::{mpsc, watch};
use tonic::transport::Channel;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use super::convert::{
    chat_to_generate_request, limit_to_prefill, proto_struct_to_json, requires_worker_output_text,
    set_kv_transfer_params,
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
use super::pb::AbortRequest;
use super::stream_output::{output_frame_tracking, OutputFrameConsumer, OutputFrameProducer};
use super::vllm_frontend::{decode_stream, emit_detok, DynTokenizer, IncrementalDecoderTrait};
use crate::protocols::spec::Usage;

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

pub(crate) type FirstOutputCallback = Arc<dyn Fn() + Send + Sync + 'static>;

/// P/D fields layered on a prepared chat. Default is a colocated request.
#[derive(Clone, Debug, Default)]
pub(crate) struct KvHandoff {
    /// Engine `GenerateRequest.request_id`; the OpenAI response id is separate.
    pub engine_request_id: Option<String>,
    pub kv_transfer_params: Option<serde_json::Value>,
}

/// Sends `Control.Abort` for a P/D engine request if dropped before
/// [`disarm`](Self::disarm). A vLLM worker notices a cancelled RPC only at its
/// next send, so one waiting on KV would otherwise keep the request running.
///
/// vLLM registers a request before it answers the RPC, and an Abort for an
/// unregistered id is a no-op. A leg dropped before its answer may race its
/// own registration, so it gets a second Abort after a short delay.
struct EngineAbortGuard {
    target: Option<(Channel, String)>,
    timeout: Duration,
    answered: bool,
}

impl EngineAbortGuard {
    fn new(channel: &Channel, engine_request_id: Option<&str>, timeout: Duration) -> Self {
        Self {
            target: engine_request_id.map(|id| (channel.clone(), id.to_string())),
            timeout,
            answered: false,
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
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let timeout = self.timeout;
        let retry = !self.answered;
        runtime.spawn(async move {
            send_engine_abort(&channel, &request_id, timeout).await;
            if retry {
                tokio::time::sleep(ENGINE_ABORT_RETRY_DELAY).await;
                send_engine_abort(&channel, &request_id, timeout).await;
            }
        });
    }
}

async fn send_engine_abort(channel: &Channel, request_id: &str, timeout: Duration) {
    let request = AbortRequest {
        request_ids: vec![request_id.to_string()],
    };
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

#[derive(Clone)]
pub struct GrpcStreamTask {
    handle: Arc<std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>>,
    output_frame: Option<OutputFrameConsumer>,
    failed: Option<watch::Receiver<bool>>,
}

impl GrpcStreamTask {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn new(handle: tokio::task::JoinHandle<()>) -> Self {
        Self {
            handle: Arc::new(std::sync::Mutex::new(Some(handle))),
            output_frame: None,
            failed: None,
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
        }
    }

    fn with_failure(mut self, failed: watch::Receiver<bool>) -> Self {
        self.failed = Some(failed);
        self
    }

    /// Resolves once the producer has queued an error frame and stopped.
    /// Stays pending for a stream that finishes cleanly.
    pub(crate) fn failure(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let outcome = self.outcome();
        async move {
            if !outcome.await {
                std::future::pending::<()>().await
            }
        }
    }

    /// Resolves once the producer stops: `true` if it queued an error frame,
    /// `false` if it finished cleanly or was dropped.
    pub(crate) fn outcome(&self) -> impl std::future::Future<Output = bool> + Send + 'static {
        let failed = self.failed.clone();
        async move {
            match failed {
                Some(mut failed) => failed.wait_for(|failed| *failed).await.is_ok(),
                None => false,
            }
        }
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

async fn enqueue_sse(
    tx: &mpsc::Sender<Result<String, std::io::Error>>,
    output: &mut OutputFrameProducer,
    terminal: &watch::Sender<Option<String>>,
    chunk: String,
    has_generated_output: bool,
    request_timeout: Duration,
    stall_arm: &mut watch::Receiver<bool>,
) -> Enqueue {
    tokio::select! {
        biased;
        sent = send_stream_chunk(tx, output, chunk, has_generated_output) => {
            if sent {
                Enqueue::Queued
            } else {
                Enqueue::Closed
            }
        }
        _ = client_stall(stall_arm, request_timeout) => {
            terminal.send_replace(Some(GRPC_SSE_STALL_ERROR.to_string()));
            Enqueue::Stalled
        }
    }
}

/// The stall timeout starts only after handoff. A dropped arm, from a held
/// response that never reached the client, does not become a stall.
async fn client_stall(arm: &mut watch::Receiver<bool>, request_timeout: Duration) {
    if !*arm.borrow() && arm.wait_for(|armed| *armed).await.is_err() {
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

fn grpc_status_code(status: &tonic::Status) -> StatusCode {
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
    connect_timeout: Duration,
    request_timeout: Duration,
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
            connect_timeout,
            request_timeout,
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
            .connect()
            .await
            .map_err(|e| format!("grpc connect {uri}: {e}"))?;
        self.clients.insert(uri, channel.clone());
        Ok(channel)
    }

    pub fn remove_client(&self, worker_url: &str) {
        if let Ok(uri) = grpc_connect_uri(worker_url) {
            self.clients.remove(&uri);
        }
    }

    /// P/D prefill leg as unary `Generate`. Returns the engine's
    /// `FinishInfo.kv_transfer_params`, which the decode leg consumes.
    pub(crate) async fn prefill_prepared(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
    ) -> Result<Option<serde_json::Value>, Response> {
        let mut proto = chat_to_generate_request(
            prepared.request.as_ref(),
            prepared.tokenized.token_ids.as_ref().to_vec(),
            engine_request_id.clone(),
        )
        .map_err(|error| (StatusCode::BAD_REQUEST, error).into_response())?;
        limit_to_prefill(&mut proto);
        set_kv_transfer_params(&mut proto, kv_transfer_params)
            .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error).into_response())?;

        let channel = self.channel_for(worker_url).await.map_err(|error| {
            error!(error = %error, "grpc prefill connect failed");
            (StatusCode::BAD_GATEWAY, error).into_response()
        })?;
        let abort = EngineAbortGuard::new(&channel, Some(&engine_request_id), self.connect_timeout);
        let mut client = InferenceClient::new(channel);
        let mut tonic_req = tonic::Request::new(proto);
        tonic_req.set_timeout(self.request_timeout);
        if let Some(rank) = parse_dp_rank(worker_url) {
            tonic_req
                .metadata_mut()
                .insert(DP_RANK_METADATA, rank.to_string().parse().unwrap());
        }
        let response = match tokio::time::timeout(self.request_timeout, client.generate(tonic_req))
            .await
        {
            Ok(Ok(response)) => {
                abort.disarm();
                response.into_inner()
            }
            Ok(Err(status)) => {
                abort.disarm();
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
        let finish = response.outputs.and_then(|outputs| outputs.finish_info);
        if finish
            .as_ref()
            .is_some_and(|finish| finish.finish_reason == FinishReason::Aborted as i32)
        {
            warn!(%engine_request_id, "prefill Generate finished aborted");
            return Err((StatusCode::BAD_GATEWAY, "grpc Generate: prefill aborted").into_response());
        }
        Ok(finish
            .and_then(|finish| finish.kv_transfer_params)
            .map(|params| proto_struct_to_json(&params)))
    }

    pub(crate) async fn dispatch_prepared(
        &self,
        worker_url: &str,
        prepared: PreparedRequest,
        on_first_output: Option<FirstOutputCallback>,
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
        } = prepared;
        let request = request.as_ref();
        let n_prompt_tokens = tokenized.token_ids.len();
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
        let detok_prompt_ids = tokenized.token_ids.clone();
        let abort_request_id = handoff.engine_request_id.clone();
        let mut proto = match chat_to_generate_request(
            request,
            tokenized.token_ids.as_ref().to_vec(),
            handoff
                .engine_request_id
                .unwrap_or_else(|| request_id.clone()),
        ) {
            Ok(proto) => proto,
            Err(error) => return (StatusCode::BAD_REQUEST, error).into_response(),
        };
        if let Some(params) = &handoff.kv_transfer_params {
            if let Err(error) = set_kv_transfer_params(&mut proto, params) {
                return (StatusCode::INTERNAL_SERVER_ERROR, error).into_response();
            }
        }

        let t_connect = Instant::now();
        let channel = match self.channel_for(worker_url).await {
            Ok(c) => c,
            Err(e) => {
                error!(error = %e, "grpc backend connect failed");
                return (StatusCode::BAD_GATEWAY, e).into_response();
            }
        };
        let mut abort =
            EngineAbortGuard::new(&channel, abort_request_id.as_deref(), self.connect_timeout);
        let mut client = InferenceClient::new(channel);
        let grpc_connect_ms = t_connect.elapsed().as_secs_f64() * 1000.0;

        let mut tonic_req = tonic::Request::new(proto);
        tonic_req.set_timeout(self.request_timeout);
        if let Some(rank) = parse_dp_rank(worker_url) {
            tonic_req
                .metadata_mut()
                .insert(DP_RANK_METADATA, rank.to_string().parse().unwrap());
        }

        let t_invoke = Instant::now();
        let stream =
            match tokio::time::timeout(self.request_timeout, client.generate_stream(tonic_req))
                .await
            {
                Ok(Ok(s)) => {
                    abort.answered();
                    s.into_inner()
                }
                Ok(Err(status)) => {
                    abort.disarm();
                    warn!(code = ?status.code(), msg = %status.message(), "GenerateStream failed");
                    return (
                        grpc_status_code(&status),
                        format!("grpc GenerateStream: {}", status.message()),
                    )
                        .into_response();
                }
                Err(_) => {
                    return (
                        StatusCode::GATEWAY_TIMEOUT,
                        "grpc GenerateStream exceeded request timeout",
                    )
                        .into_response();
                }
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
            include_usage: request
                .stream_options
                .as_ref()
                .and_then(|options| options.include_usage)
                .unwrap_or(false),
            shape,
            emit_token_ids,
            request_timeout: self.request_timeout,
            stages,
            t_req,
            on_first_output,
            fail_on_abort: abort_request_id.is_some(),
            abort,
            observer,
        };
        if request.stream {
            stream_openai(stream, reply, n_prompt_tokens).await
        } else {
            collect_openai(stream, reply).await
        }
    }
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
    include_usage: bool,
    shape: ResponseShape,
    emit_token_ids: bool,
    request_timeout: Duration,
    stages: serde_json::Value,
    t_req: Instant,
    on_first_output: Option<FirstOutputCallback>,
    /// A P/D decode leg reports an `abort` finish as an error, so the push
    /// path can cancel P instead of returning an aborted reply as success.
    fail_on_abort: bool,
    abort: EngineAbortGuard,
    observer: Option<std::sync::Arc<EngineOutcomeObserver>>,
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

async fn stream_openai<S>(mut stream: S, reply: ChatReply, n_prompt_tokens: usize) -> Response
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
        include_usage,
        shape,
        emit_token_ids,
        request_timeout,
        mut stages,
        t_req,
        on_first_output: _,
        fail_on_abort: _,
        abort,
        observer,
    } = reply;
    let header_stages = stages.clone();
    let stages_on = crate::backend::stages_enabled();
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(GRPC_SSE_QUEUE_CHUNKS);
    let (terminal_tx, terminal_rx) = watch::channel(None::<String>);
    let (mut producer_output_frame, output_frame) = output_frame_tracking();
    let (failed_tx, failed_rx) = watch::channel(false);
    let (stall_arm_tx, stall_arm_rx) = watch::channel(false);
    let producer = tokio::spawn(async move {
        let mut stall_arm = stall_arm_rx;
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
                let item = match tokio::time::timeout(request_timeout, stream.next()).await {
                    Ok(Some(item)) => item,
                    Ok(None) => break,
                    Err(_) => {
                        if let Some(observer) = &observer {
                            observer.record_error();
                        }
                        publish_terminal(
                            &terminal_tx,
                            "data: {\"error\":\"gRPC stream exceeded request timeout\"}\n\n"
                                .to_string(),
                        );
                        return false;
                    }
                };
                match item {
                    Ok(msg) => {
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
                                    publish_terminal(
                                        &terminal_tx,
                                        format!(
                                            "data: {{\"error\":{}}}\n\n",
                                            serde_json::to_string(&error).unwrap_or_default()
                                        ),
                                    );
                                    return false;
                                }
                            };
                        let generated_output = has_generated_output(&msg, &text);
                        if !first_token_logged && !text.is_empty() {
                            stages["first_token_ms"] =
                                serde_json::json!(t_req.elapsed().as_secs_f64() * 1000.0);
                            stages["first_detok_ms"] = stages["first_token_ms"].clone();
                            fill_engine_ms(&mut stages);
                            if stages_on {
                                info!(%stages, "grpc generate stages");
                                if matches!(
                                    enqueue_sse(
                                        &tx,
                                        &mut producer_output_frame,
                                        &terminal_tx,
                                        format!(": router-stages {stages}\n\n"),
                                        false,
                                        request_timeout,
                                        &mut stall_arm,
                                    )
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
                                enqueue_sse(
                                    &tx,
                                    &mut producer_output_frame,
                                    &terminal_tx,
                                    line,
                                    generated_output,
                                    request_timeout,
                                    &mut stall_arm,
                                )
                                .await,
                                Enqueue::Queued
                            ) {
                                return false;
                            }
                            first = false;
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
                                if matches!(
                                    enqueue_sse(
                                        &tx,
                                        &mut producer_output_frame,
                                        &terminal_tx,
                                        line,
                                        false,
                                        request_timeout,
                                        &mut stall_arm,
                                    )
                                    .await,
                                    Enqueue::Stalled
                                ) {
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
                                enqueue_sse(
                                    &tx,
                                    &mut producer_output_frame,
                                    &terminal_tx,
                                    SSE_DONE.to_string(),
                                    false,
                                    request_timeout,
                                    &mut stall_arm,
                                )
                                .await,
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
                        publish_terminal(
                            &terminal_tx,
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
            publish_terminal(
                &terminal_tx,
                "data: {\"error\":\"gRPC stream closed before finish_info\"}\n\n".to_string(),
            );
            false
        }
        .await;
        if finished {
            abort.disarm();
        } else {
            failed_tx.send_replace(true);
        }
    });

    let body = Body::from_stream(GrpcSseBody {
        rx,
        terminal: terminal_rx,
        finished: false,
        stall_arm: Some(stall_arm_tx),
    });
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
    response
        .extensions_mut()
        .insert(GrpcStreamTask::with_output_frame(producer, output_frame).with_failure(failed_rx));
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
    /// Armed on the first poll, which is the handoff toward the client.
    /// A held concurrent P/D response is not polled until prefill returns.
    stall_arm: Option<watch::Sender<bool>>,
}

impl Stream for GrpcSseBody {
    type Item = Result<String, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(arm) = this.stall_arm.take() {
            arm.send_replace(true);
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
        include_usage: _,
        shape,
        emit_token_ids,
        request_timeout,
        mut stages,
        t_req,
        on_first_output,
        fail_on_abort,
        abort,
        observer,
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
    let mut first_output_seen = false;
    loop {
        let item = match tokio::time::timeout(request_timeout, stream.next()).await {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(_) => {
                if let Some(observer) = &observer {
                    observer.record_error();
                }
                return (
                    StatusCode::GATEWAY_TIMEOUT,
                    "gRPC stream exceeded request timeout",
                )
                    .into_response();
            }
        };
        match item {
            Ok(msg) => {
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
                notify_first_output(
                    &msg,
                    &delta,
                    &mut first_output_seen,
                    on_first_output.as_ref(),
                );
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
    text: &str,
    first_output_seen: &mut bool,
    callback: Option<&FirstOutputCallback>,
) {
    let aborted = msg
        .outputs
        .as_ref()
        .and_then(|output| output.finish_info.as_ref())
        .is_some_and(|finish| finish.finish_reason == FinishReason::Aborted as i32);
    if !*first_output_seen && !aborted && has_generated_output(msg, text) {
        *first_output_seen = true;
        if let Some(callback) = callback {
            callback();
        }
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

    #[test]
    fn prompt_info_does_not_count_as_generated_output() {
        let prompt_info = GenerateResponse {
            prompt_info: Some(PromptInfo {
                num_prompt_tokens: 32,
                ..Default::default()
            }),
            outputs: None,
        };
        assert!(!has_generated_output(&prompt_info, ""));

        let decode_started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let decode_started_callback = decode_started.clone();
        let callback: FirstOutputCallback = Arc::new(move || {
            decode_started_callback.fetch_add(1, Ordering::Relaxed);
        });
        let mut first_output_seen = false;
        notify_first_output(&prompt_info, "", &mut first_output_seen, Some(&callback));
        assert_eq!(decode_started.load(Ordering::Relaxed), 0);

        let output = GenerateResponse {
            prompt_info: None,
            outputs: Some(SequenceOutput {
                num_tokens: 1,
                token_ids: vec![42],
                ..Default::default()
            }),
        };
        assert!(has_generated_output(&output, ""));
        notify_first_output(&output, "", &mut first_output_seen, Some(&callback));
        notify_first_output(&output, "", &mut first_output_seen, Some(&callback));
        assert_eq!(decode_started.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn aborted_response_does_not_notify_first_output() {
        let aborted = GenerateResponse {
            outputs: Some(SequenceOutput {
                num_tokens: 1,
                token_ids: vec![42],
                finish_info: Some(super::super::pb::FinishInfo {
                    finish_reason: FinishReason::Aborted as i32,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            prompt_info: None,
        };
        let decode_started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let decode_started_callback = decode_started.clone();
        let callback: FirstOutputCallback = Arc::new(move || {
            decode_started_callback.fetch_add(1, Ordering::Relaxed);
        });
        let mut first_output_seen = false;
        notify_first_output(&aborted, "", &mut first_output_seen, Some(&callback));
        assert!(!first_output_seen);
        assert_eq!(decode_started.load(Ordering::Relaxed), 0);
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
            include_usage: false,
            shape: ResponseShape::Chat,
            emit_token_ids: false,
            request_timeout: timeout,
            stages: serde_json::json!({}),
            t_req: Instant::now(),
            on_first_output: None,
            fail_on_abort: false,
            abort: EngineAbortGuard {
                target: None,
                timeout: Duration::from_secs(1),
                answered: true,
            },
            observer: None,
        }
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
        let response = stream_openai(stream, reply_for(Duration::from_millis(200)), 0).await;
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
        let response = stream_openai(stream, reply_for(Duration::from_millis(200)), 0).await;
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
        let response = stream_openai(stream, reply_for(Duration::from_millis(200)), 0).await;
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
        let response = stream_openai(stream, reply_for(Duration::from_secs(30)), 0).await;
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
        let response = stream_openai(stream, reply_for(Duration::from_millis(200)), 0).await;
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
        let response = stream_openai(stream, reply_for(Duration::from_millis(400)), 0).await;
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
