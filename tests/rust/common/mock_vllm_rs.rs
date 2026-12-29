//! In-process vLLM `Inference` gRPC worker for router tests.
//!
//! Also serves `grpc.health.v1` as `SERVING` so `Router::new` startup
//! probes pass, and records `Control.Abort` calls. Used by
//! `tests/rust/grpc_vs_http_e2e.rs`. Records `token_ids`
//! vs text prompt on each `GenerateStream`. Not Python EngineCore.

#![allow(dead_code)]

use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::watch;

use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::Stream;
use tonic::{transport::Server, Request, Response, Status};
use vllm_router_rs::backend::control::KvEventSourcesResponse;
use vllm_router_rs::backend::convert::{json_to_proto_struct, proto_struct_to_json};
use vllm_router_rs::backend::pb::{
    self,
    control_server::{Control, ControlServer},
    finish_info, generate_request,
    inference_server::{Inference, InferenceServer},
    kv_cache_parameters::KvTransferParamsEncoding::{KvTransferParams, KvTransferParamsJson},
    FinishInfo, GenerateRequest, GenerateResponse, PrefillProgress, PromptInfo, SequenceOutput,
    TokenIds,
};

#[derive(Clone, Default)]
pub struct CapturedGrpcGenerate {
    /// The whole request, for fields without a shortcut below.
    pub request: GenerateRequest,
    pub token_ids: Vec<u32>,
    pub had_text_prompt: bool,
    pub model: String,
    pub cache_salt: String,
    pub request_id: String,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub kv_transfer_params: Option<serde_json::Value>,
    /// Unary `Generate` rather than `GenerateStream`.
    pub unary: bool,
    /// `x-data-parallel-rank` request metadata.
    pub dp_rank: Option<String>,
    /// `authorization` request metadata (`Bearer <key>` when the router
    /// sends its API key, absent otherwise).
    pub authorization: Option<String>,
    pub received_at: Option<Instant>,
}

/// What a mock worker checks on the `authorization` metadata of every RPC,
/// mirroring how an engine started with `--api-key` answers.
#[derive(Clone, Default, PartialEq)]
pub enum AuthorizationCheck {
    /// Accept any request, with or without credentials.
    #[default]
    Any,
    /// The `authorization` metadata must be absent.
    Absent,
    /// The `authorization` metadata must be `Bearer <key>`.
    Bearer(String),
}

impl AuthorizationCheck {
    fn verify<T>(&self, request: &Request<T>) -> Result<(), Status> {
        let value = request.metadata().get("authorization");
        let ok = match self {
            Self::Any => true,
            Self::Absent => value.is_none(),
            Self::Bearer(key) => {
                value.and_then(|value| value.to_str().ok())
                    == Some(format!("Bearer {key}").as_str())
            }
        };
        ok.then_some(())
            .ok_or_else(|| Status::unauthenticated("missing or wrong authorization metadata"))
    }
}

type GenerateReply = Result<Vec<Result<GenerateResponse, Status>>, Status>;

#[derive(Clone)]
pub struct MockVllmRs {
    pub captured: Arc<Mutex<Vec<CapturedGrpcGenerate>>>,
    pub reply_text: String,
    /// `(text, token_ids)` per streamed frame; the last one carries
    /// `finish_info`. `None` sends a single frame: `reply_text` + `[7, 8, 9]`.
    /// Empty text with non-empty ids reproduces a buffered decoder fragment.
    pub frames: Option<Vec<(String, Vec<u32>)>>,
    pub capture_limit: usize,
    pub failures_remaining: Arc<AtomicUsize>,
    /// Returned in `FinishInfo.kv_transfer_params`, as a P/D prefill engine does.
    pub finish_kv_transfer_params: Option<serde_json::Value>,
    /// Wait before sending any output, as a long prefill would.
    pub reply_delay: Duration,
    /// Streams the client cancelled before their first output.
    pub cancelled: Arc<AtomicUsize>,
    /// Streams to fail with a gRPC error after their prompt info, i.e.
    /// after the stream has opened.
    pub stream_failures_remaining: Arc<AtomicUsize>,
    /// Requests to finish with `FinishReason::Aborted` instead of `Stop`.
    pub aborted_finishes_remaining: Arc<AtomicUsize>,
    /// Request ids received by `Control.Abort`.
    pub aborts: Arc<Mutex<Vec<String>>>,
    pub abort_gate: Option<Arc<tokio::sync::Semaphore>>,
    /// After `hold_after` recorded requests, wait until [`HoldGate::release`].
    pub hold: Option<HoldGate>,
    /// Credential gate applied to Health, Inference and Control RPCs.
    /// Default accepts everything.
    pub authorization: AuthorizationCheck,
    /// Discovery RPC name and whether its metadata matched the credential gate.
    pub(crate) control_calls: Arc<Mutex<Vec<(&'static str, bool)>>>,
    pub server_info: pb::ServerInfo,
    /// Transient GetServerInfo failures before a successful reply. Health
    /// still reports SERVING so startup can pass the shared host probe.
    pub server_info_failures_remaining: Arc<AtomicUsize>,
    pub served_model_name: String,
    pub served_model_aliases: Vec<String>,
    pub supports_token_ids_input: bool,
    pub next_generate: Arc<Mutex<Option<GenerateReply>>>,
    /// Keep answering with `next_generate` instead of using it once.
    pub repeat_generate: bool,
    /// Remaining prefill tokens to stream before the output frames.
    pub progress: Vec<u64>,
    /// Hold the output until the test has observed the progress frames.
    pub progress_gate: Option<HoldGate>,
    /// When set, answer as a gRPC EPD encoder / PD / P / D. `None` keeps the
    /// stock Generate reply used by L1 and the in-process router tests.
    pub epd_role: Option<EpdMockRole>,
    /// Encoder: mark every handle `unavailable` and omit kwargs.
    pub epd_unavailable: bool,
    /// Prefill / PD: omit `FinishInfo.kv_transfer_params`.
    pub epd_no_kv: bool,
    /// Append one JSONL capture row per Generate. `None` writes nothing.
    pub capture_path: Option<PathBuf>,
}

/// Standalone EPD mock role. Unset on the default worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpdMockRole {
    Encoder,
    Pd,
    Prefill,
    Decode,
}

impl EpdMockRole {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "encoder" => Some(Self::Encoder),
            "pd" => Some(Self::Pd),
            "prefill" => Some(Self::Prefill),
            "decode" => Some(Self::Decode),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Pd => "pd",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// Blocks requests after the first `hold_after` ones until [`HoldGate::release`].
///
/// The request is recorded before the wait, so a test can see the admission
/// while the worker is still occupied.
#[derive(Clone)]
pub struct HoldGate {
    hold_after: usize,
    seen: Arc<AtomicUsize>,
    released: Arc<watch::Sender<bool>>,
}

impl HoldGate {
    pub fn hold_all() -> Self {
        let gate = Self::new(1);
        gate.seen.store(1, Ordering::SeqCst);
        gate
    }

    pub fn new(hold_after: usize) -> Self {
        let (released, _) = watch::channel(false);
        Self {
            hold_after,
            seen: Arc::new(AtomicUsize::new(0)),
            released: Arc::new(released),
        }
    }

    pub fn release(&self) {
        self.released.send_replace(true);
    }

    pub async fn wait(&self) {
        let seen = self.seen.fetch_add(1, Ordering::SeqCst);
        if self.hold_after == 0 || seen < self.hold_after {
            return;
        }
        let mut released = self.released.subscribe();
        while !*released.borrow() {
            if released.changed().await.is_err() {
                return;
            }
        }
    }
}

impl Default for MockVllmRs {
    fn default() -> Self {
        Self {
            captured: Arc::new(Mutex::new(Vec::new())),
            reply_text: "hello from worker".to_string(),
            frames: None,
            capture_limit: usize::MAX,
            failures_remaining: Arc::new(AtomicUsize::new(0)),
            finish_kv_transfer_params: None,
            reply_delay: Duration::ZERO,
            cancelled: Arc::new(AtomicUsize::new(0)),
            stream_failures_remaining: Arc::new(AtomicUsize::new(0)),
            aborted_finishes_remaining: Arc::new(AtomicUsize::new(0)),
            aborts: Arc::new(Mutex::new(Vec::new())),
            abort_gate: None,
            progress: Vec::new(),
            progress_gate: None,
            hold: None,
            authorization: AuthorizationCheck::default(),
            control_calls: Default::default(),
            server_info: pb::ServerInfo {
                engine_version: "0.30.0".into(),
                ..Default::default()
            },
            server_info_failures_remaining: Arc::new(AtomicUsize::new(0)),
            served_model_name: String::new(),
            served_model_aliases: Vec::new(),
            supports_token_ids_input: true,
            next_generate: Default::default(),
            repeat_generate: false,
            epd_role: None,
            epd_unavailable: false,
            epd_no_kv: false,
            capture_path: None,
        }
    }
}

/// `grpc.health.v1` applies the mock's [`AuthorizationCheck`] and reports
/// `SERVING` for the empty service name. The router uses only `check`.
struct AuthHealth(MockVllmRs);

#[tonic::async_trait]
impl tonic_health::pb::health_server::Health for AuthHealth {
    type WatchStream =
        Pin<Box<dyn Stream<Item = Result<tonic_health::pb::HealthCheckResponse, Status>> + Send>>;

    async fn check(
        &self,
        request: Request<tonic_health::pb::HealthCheckRequest>,
    ) -> Result<Response<tonic_health::pb::HealthCheckResponse>, Status> {
        self.0.authorization.verify(&request)?;
        if !request.get_ref().service.is_empty() {
            return Err(Status::not_found("unknown health service"));
        }
        Ok(Response::new(tonic_health::pb::HealthCheckResponse {
            status: tonic_health::pb::health_check_response::ServingStatus::Serving as i32,
        }))
    }

    async fn watch(
        &self,
        _request: Request<tonic_health::pb::HealthCheckRequest>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        Err(Status::unimplemented("watch"))
    }
}

pub struct MockVllmRsServer {
    pub addr: String,
    pub grpc_url: String,
    pub state: MockVllmRs,
    _handle: tokio::task::JoinHandle<()>,
}

impl MockVllmRsServer {
    pub fn assert_control_authorization(&self, expected: &[&str]) {
        let calls = self.state.control_calls.lock().unwrap();
        for (method, authorized) in calls.iter() {
            assert!(
                authorized,
                "{method} received unexpected authorization metadata"
            );
        }
        for method in expected {
            assert!(
                calls.iter().any(|(name, _)| name == method),
                "{method} was never called"
            );
        }
    }

    pub async fn spawn() -> Self {
        Self::spawn_with_state(MockVllmRs::default()).await
    }

    pub async fn spawn_with_state(state: MockVllmRs) -> Self {
        Self::spawn_with_control(state, None).await
    }

    pub async fn spawn_with_kv_event_sources(
        kv_block_size: u32,
        served_model_name: &str,
        sources: KvEventSourcesResponse,
    ) -> Self {
        let mut state = MockVllmRs {
            served_model_name: served_model_name.into(),
            ..Default::default()
        };
        state.server_info.kv_block_size = kv_block_size;
        Self::spawn_with_control(state, Some(sources)).await
    }

    pub async fn spawn_with_control(
        state: MockVllmRs,
        kv_event_sources: Option<KvEventSourcesResponse>,
    ) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
        let health_service =
            tonic_health::pb::health_server::HealthServer::new(AuthHealth(state.clone()));
        let svc = InferenceServer::new(state.clone());
        let control = ControlServer::new(state.clone());
        let routes = tonic::service::Routes::new(health_service)
            .add_service(svc)
            .add_service(control);
        let routes = if let Some(sources) = kv_event_sources {
            // Keep the stock Control services. Override only the additive RPC
            // response while the published protobuf still has the old fields.
            let control_state = state.clone();
            routes
                .into_axum_router()
                .route(
                    "/vllm.Control/GetKvEventSources",
                    axum::routing::post(move |request: http::Request<axum::body::Body>| {
                        let sources = sources.clone();
                        let control_state = control_state.clone();
                        async move {
                            let mut grpc = tonic::server::Grpc::new(tonic_prost::ProstCodec::<
                                KvEventSourcesResponse,
                                pb::GetKvEventSourcesRequest,
                            >::default(
                            ));
                            let describe = tower::service_fn(move |request| {
                                let result = control_state
                                    .verify_control("GetKvEventSources", &request)
                                    .map(|()| Response::new(sources.clone()));
                                std::future::ready(result)
                            });
                            grpc.unary(describe, request).await
                        }
                    }),
                )
                .into()
        } else {
            routes
        };
        let handle = tokio::spawn(async move {
            Server::builder()
                .add_routes(routes)
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        // Let the acceptor start.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        Self {
            addr: addr.to_string(),
            grpc_url: format!("grpc://{addr}"),
            state,
            _handle: handle,
        }
    }

    pub fn captured(&self) -> Vec<CapturedGrpcGenerate> {
        self.state.captured.lock().unwrap().clone()
    }

    pub fn aborts(&self) -> Vec<String> {
        self.state.aborts.lock().unwrap().clone()
    }
}

type ResponseStream = Pin<Box<dyn Stream<Item = Result<GenerateResponse, Status>> + Send>>;

#[tonic::async_trait]
impl Inference for MockVllmRs {
    type GenerateStreamStream = ResponseStream;

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<GenerateResponse>, Status> {
        let mut stream = self.generate_stream(request).await?.into_inner();
        if let Some(last) = self.captured.lock().unwrap().last_mut() {
            last.unary = true;
        }
        let mut text = String::new();
        let mut prompt_info = None;
        let mut finish = None;
        use futures_util::StreamExt;
        while let Some(item) = stream.next().await {
            let msg = item?;
            if msg.prompt_info.is_some() {
                prompt_info = msg.prompt_info;
            }
            if let Some(out) = msg.outputs {
                text.push_str(&out.text);
                if out.finish_info.is_some() {
                    finish = out.finish_info;
                }
            }
        }
        Ok(Response::new(GenerateResponse {
            prefill_progress: None,
            prompt_info,
            outputs: Some(SequenceOutput {
                index: 0,
                text,
                num_tokens: 3,
                finish_info: finish,
                ..Default::default()
            }),
        }))
    }

    async fn generate_stream(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStreamStream>, Status> {
        let dp_rank = request
            .metadata()
            .get("x-data-parallel-rank")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let authorization = request
            .metadata()
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        self.authorization.verify(&request)?;
        let req = request.into_inner();
        // Keep a full copy for CapturedGrpcGenerate, JSONL capture, and EPD replies.
        let request = req.clone();
        let (token_ids, had_text_prompt) = match req.prompt {
            Some(generate_request::Prompt::TokenIds(TokenIds { ids })) => (ids, false),
            Some(generate_request::Prompt::Text(_)) => (Vec::new(), true),
            None => (Vec::new(), false),
        };
        {
            let mut captured = self.captured.lock().unwrap();
            if captured.len() < self.capture_limit {
                let stopping = req.stopping.unwrap_or_default();
                captured.push(CapturedGrpcGenerate {
                    request: request.clone(),
                    token_ids: token_ids.clone(),
                    had_text_prompt,
                    model: req.model,
                    cache_salt: req
                        .kv
                        .as_ref()
                        .map(|kv| kv.cache_salt.clone())
                        .unwrap_or_default(),
                    request_id: req.request_id,
                    max_new_tokens: stopping.max_new_tokens,
                    min_new_tokens: stopping.min_new_tokens,
                    kv_transfer_params: req.kv.and_then(|kv| kv.kv_transfer_params_encoding).map(
                        |params| match params {
                            KvTransferParams(s) => proto_struct_to_json(&s),
                            KvTransferParamsJson(s) => serde_json::from_str(&s).unwrap(),
                        },
                    ),
                    unary: false,
                    dp_rank,
                    authorization,
                    received_at: Some(Instant::now()),
                });
            }
        }
        self.write_capture(&request, &token_ids);

        if self
            .failures_remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(Status::unavailable("retry test"));
        }
        let reply = {
            let mut next = self.next_generate.lock().unwrap();
            if self.repeat_generate {
                next.clone()
            } else {
                next.take()
            }
        };
        if let Some(reply) = reply {
            return Ok(Response::new(Box::pin(tokio_stream::iter(reply?))));
        }
        if let Some(hold) = &self.hold {
            hold.wait().await;
        }

        if let Some(role) = self.epd_role {
            return Ok(Response::new(Box::pin(tokio_stream::iter(
                self.epd_frames(role, &request, &token_ids)
                    .into_iter()
                    .map(Ok),
            ))));
        }

        let (tx, rx) = mpsc::channel(4);
        let frames = self
            .frames
            .clone()
            .unwrap_or_else(|| vec![(self.reply_text.clone(), vec![7, 8, 9])]);
        let n_prompt = token_ids.len() as u32;
        let finish_kv = self
            .finish_kv_transfer_params
            .as_ref()
            .map(|params| json_to_proto_struct(params).expect("JSON object"));
        let reply_delay = self.reply_delay;
        let progress = self.progress.clone();
        let progress_gate = self.progress_gate.clone();
        let cancelled = self.cancelled.clone();
        let fail_stream = self
            .stream_failures_remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok();
        let finish_reason = if self
            .aborted_finishes_remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            finish_info::FinishReason::Aborted
        } else {
            finish_info::FinishReason::Stop
        };
        tokio::spawn(async move {
            tokio::select! {
                _ = tokio::time::sleep(reply_delay) => {}
                _ = tx.closed() => {
                    cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            for remaining in progress {
                let _ = tx
                    .send(Ok(GenerateResponse {
                        prefill_progress: Some(PrefillProgress {
                            remaining_prefill_tokens: remaining,
                        }),
                        prompt_info: None,
                        outputs: None,
                    }))
                    .await;
            }
            if let Some(gate) = progress_gate {
                tokio::select! {
                    _ = gate.wait() => {}
                    _ = tx.closed() => return,
                }
            }
            let _ = tx
                .send(Ok(GenerateResponse {
                    prefill_progress: None,
                    prompt_info: Some(PromptInfo {
                        num_prompt_tokens: n_prompt,
                        ..Default::default()
                    }),
                    outputs: None,
                }))
                .await;
            if fail_stream {
                let _ = tx.send(Err(Status::internal("decode failed"))).await;
                return;
            }
            let last = frames.len().saturating_sub(1);
            let total: u32 = frames.iter().map(|(_, ids)| ids.len() as u32).sum();
            let mut finish_kv = finish_kv;
            for (index, (text, token_ids)) in frames.into_iter().enumerate() {
                let finish_info = (index == last).then(|| FinishInfo {
                    num_output_tokens: total,
                    finish_reason: finish_reason as i32,
                    kv_transfer_params: finish_kv.take(),
                    ..Default::default()
                });
                let sent = tx
                    .send(Ok(GenerateResponse {
                        prefill_progress: None,
                        prompt_info: None,
                        outputs: Some(SequenceOutput {
                            index: 0,
                            text,
                            num_tokens: token_ids.len() as u32,
                            token_ids,
                            finish_info,
                            ..Default::default()
                        }),
                    }))
                    .await;
                if sent.is_err() {
                    break;
                }
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

const EPD_FEATURE_LEN: usize = 16;

impl MockVllmRs {
    fn write_capture(&self, request: &GenerateRequest, token_ids: &[u32]) {
        let Some(path) = &self.capture_path else {
            return;
        };
        let mut sources = Vec::new();
        let mut n_features = 0usize;
        let mut n_raw = 0usize;
        for item in &request.media {
            match &item.source {
                Some(pb::media_item::Source::Features(_)) => {
                    sources.push("features");
                    n_features += 1;
                }
                Some(pb::media_item::Source::Url(_)) => {
                    sources.push("url");
                    n_raw += 1;
                }
                Some(pb::media_item::Source::DataUri(_)) => {
                    sources.push("data_uri");
                    n_raw += 1;
                }
                Some(pb::media_item::Source::RawBytes(_)) => {
                    sources.push("raw_bytes");
                    n_raw += 1;
                }
                None => sources.push(""),
            }
        }
        let ec = request
            .kv
            .as_ref()
            .and_then(|kv| kv.ec_transfer_params_encoding.as_ref())
            .map(|params| match params {
                pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParams(s) => {
                    proto_struct_to_json(s)
                }
                pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(s) => {
                    serde_json::from_str(s).unwrap_or(serde_json::Value::Null)
                }
            })
            .unwrap_or(serde_json::Value::Null);
        let kv = request
            .kv
            .as_ref()
            .and_then(|kv| kv.kv_transfer_params_encoding.as_ref())
            .map(|params| match params {
                KvTransferParams(s) => proto_struct_to_json(s),
                KvTransferParamsJson(s) => {
                    serde_json::from_str(s).unwrap_or(serde_json::Value::Null)
                }
            })
            .unwrap_or(serde_json::Value::Null);
        let row = serde_json::json!({
            "role": self.epd_role.map(EpdMockRole::as_str),
            "n_media": request.media.len(),
            "n_raw": n_raw,
            "n_features": n_features,
            "sources": sources,
            "n_token_ids": token_ids.len(),
            "token_ids": token_ids,
            "prompt_media": request.response.as_ref().is_some_and(|r| r.prompt_media),
            "has_consumer_zmq": ec.get("consumer_zmq").is_some(),
            "consumer_zmq": ec.get("consumer_zmq"),
            "has_ec_items": ec.get("ec_items").is_some(),
            "has_ec_transfer_params": !ec.is_null() && ec.as_object().is_some_and(|o| !o.is_empty()),
            "has_kv": !kv.is_null() && kv.as_object().is_some_and(|o| !o.is_empty()),
        });
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{row}");
        }
    }

    fn epd_frames(
        &self,
        role: EpdMockRole,
        request: &GenerateRequest,
        token_ids: &[u32],
    ) -> Vec<GenerateResponse> {
        if role == EpdMockRole::Encoder {
            return vec![self.encoder_reply(request)];
        }
        let ids = if token_ids.is_empty() {
            vec![1, 2, 3]
        } else {
            token_ids.to_vec()
        };
        let finish_kv = if matches!(role, EpdMockRole::Prefill | EpdMockRole::Pd) && !self.epd_no_kv
        {
            json_to_proto_struct(&serde_json::json!({
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_engine_id": "P",
                "remote_host": "127.0.0.1",
                "remote_port": 9100,
            }))
            .ok()
        } else {
            None
        };
        vec![
            GenerateResponse {
                prompt_info: Some(PromptInfo {
                    num_prompt_tokens: ids.len() as u32,
                    token_ids: ids,
                    media: request.media.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            GenerateResponse {
                outputs: Some(SequenceOutput {
                    text: self.reply_text.clone(),
                    num_tokens: 3,
                    token_ids: vec![7, 8, 9],
                    finish_info: Some(FinishInfo {
                        num_output_tokens: 3,
                        finish_reason: finish_info::FinishReason::Stop as i32,
                        kv_transfer_params: finish_kv,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ]
    }

    fn encoder_reply(&self, request: &GenerateRequest) -> GenerateResponse {
        let mut token_ids = Vec::new();
        let mut media = Vec::new();
        let mut params = serde_json::Map::new();
        for (index, item) in request.media.iter().enumerate() {
            let identifier = if item.uuid.is_empty() {
                match &item.source {
                    Some(pb::media_item::Source::Url(url)) => format!("hash-{url}"),
                    Some(pb::media_item::Source::DataUri(_)) => format!("hash-data-{index}"),
                    _ => format!("mm-{index}"),
                }
            } else {
                item.uuid.clone()
            };
            let offset = token_ids.len() as u64;
            token_ids.extend(std::iter::repeat_n(900_000 + index as u32, EPD_FEATURE_LEN));
            media.push(pb::MediaItem {
                modality: item.modality,
                uuid: identifier.clone(),
                source: Some(pb::media_item::Source::Features(
                    pb::PreprocessedMediaFeatures {
                        kwargs: (!self.epd_unavailable).then(|| b"grid".to_vec()),
                        identifier: identifier.clone(),
                        offset,
                        length: EPD_FEATURE_LEN as u64,
                        mm_hash: Some(format!("mm-{identifier}")),
                        is_embed: vec![true; EPD_FEATURE_LEN],
                        ..Default::default()
                    },
                )),
                ..Default::default()
            });
            params.insert(
                identifier,
                serde_json::json!({
                    "metadata": {"image_grid_thw": [1, 2, 6]},
                    "item_indices": [index],
                    "unavailable": self.epd_unavailable,
                }),
            );
        }
        GenerateResponse {
            prompt_info: Some(PromptInfo {
                num_prompt_tokens: token_ids.len() as u32,
                token_ids,
                media,
                ..Default::default()
            }),
            outputs: Some(SequenceOutput {
                num_tokens: 1,
                token_ids: vec![7],
                finish_info: Some(FinishInfo {
                    num_output_tokens: 1,
                    finish_reason: finish_info::FinishReason::Stop as i32,
                    ec_transfer_params: json_to_proto_struct(&serde_json::Value::Object(params))
                        .ok(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn verify_control<T>(&self, method: &'static str, request: &Request<T>) -> Result<(), Status> {
        let result = self.authorization.verify(request);
        self.control_calls
            .lock()
            .unwrap()
            .push((method, result.is_ok()));
        result
    }
}

macro_rules! mock_control {
    ($($method:ident($request:ident) -> $response:ident;)*) => {
        /// Records `Abort` and serves model/server info. Other Control RPCs
        /// remain unimplemented unless the server installs a custom response.
        #[tonic::async_trait]
        impl Control for MockVllmRs {
            async fn abort(
                &self,
                request: Request<pb::AbortRequest>,
            ) -> Result<Response<pb::AbortResponse>, Status> {
                self.authorization.verify(&request)?;
                self.aborts
                    .lock()
                    .unwrap()
                    .extend(request.into_inner().request_ids);
                if let Some(gate) = &self.abort_gate { gate.acquire().await.unwrap().forget(); }
                Ok(Response::new(pb::AbortResponse {}))
            }

            async fn get_model_info(
                &self,
                request: Request<pb::GetModelInfoRequest>,
            ) -> Result<Response<pb::ModelInfo>, Status> {
                self.verify_control("GetModelInfo", &request)?;
                Ok(Response::new(pb::ModelInfo {
                    model_id: "mock-model".into(),
                    served_model_name: self.served_model_name.clone(),
                    served_model_aliases: self.served_model_aliases.clone(),
                    supports_token_ids_input: self.supports_token_ids_input,
                    ..Default::default()
                }))
            }

            async fn get_server_info(
                &self,
                request: Request<pb::GetServerInfoRequest>,
            ) -> Result<Response<pb::ServerInfo>, Status> {
                self.verify_control("GetServerInfo", &request)?;
                if self
                    .server_info_failures_remaining
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
                {
                    return Err(Status::unavailable("encoder still loading"));
                }
                Ok(Response::new(self.server_info.clone()))
            }

            async fn get_kv_event_sources(
                &self,
                request: Request<pb::GetKvEventSourcesRequest>,
            ) -> Result<Response<pb::GetKvEventSourcesResponse>, Status> {
                self.verify_control("GetKvEventSources", &request)?;
                // An empty successful report would contradict static KV sources.
                Err(Status::unimplemented("get_kv_event_sources"))
            }

            $(
                async fn $method(
                    &self,
                    _request: Request<pb::$request>,
                ) -> Result<Response<pb::$response>, Status> {
                    Err(Status::unimplemented(stringify!($method)))
                }
            )*
        }
    };
}

mock_control! {
    shutdown(ShutdownRequest) -> ShutdownResponse;
    load_lora(LoadLoraRequest) -> LoadLoraResponse;
    unload_lora(UnloadLoraRequest) -> UnloadLoraResponse;
    list_loras(ListLorasRequest) -> ListLorasResponse;
    pause_generation(PauseGenerationRequest) -> PauseGenerationResponse;
    resume_generation(ResumeGenerationRequest) -> ResumeGenerationResponse;
    is_paused(IsPausedRequest) -> IsPausedResponse;
    sleep(SleepRequest) -> SleepResponse;
    wake_up(WakeUpRequest) -> WakeUpResponse;
    is_sleeping(IsSleepingRequest) -> IsSleepingResponse;
    init_weight_transfer_engine(InitWeightTransferEngineRequest) -> InitWeightTransferEngineResponse;
    start_weight_update(StartWeightUpdateRequest) -> StartWeightUpdateResponse;
    start_draft_weight_update(StartDraftWeightUpdateRequest) -> StartDraftWeightUpdateResponse;
    update_weights(UpdateWeightsRequest) -> UpdateWeightsResponse;
    finish_weight_update(FinishWeightUpdateRequest) -> FinishWeightUpdateResponse;
    update_weight_version(UpdateWeightVersionRequest) -> UpdateWeightVersionResponse;
    get_weight_version(GetWeightVersionRequest) -> GetWeightVersionResponse;
    reset_prefix_cache(ResetPrefixCacheRequest) -> ResetPrefixCacheResponse;
    start_profile(StartProfileRequest) -> StartProfileResponse;
    stop_profile(StopProfileRequest) -> StopProfileResponse;
}
