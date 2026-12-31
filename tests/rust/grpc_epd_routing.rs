#![cfg(all(feature = "cpu", feature = "ready"))]

//! Encoder disaggregation over `grpc://` encoder, E+PD and E→P→D pools.
//!
//! In-process `Inference` mocks stand in for vLLM Rust workers, and a ZMQ REP
//! socket for the consumer's EC control address. No GPU is involved.
//!
//!   cargo test --features cpu,ready --test grpc_epd_routing

mod common;
#[path = "grpc_epd_routing/matrix.rs"]
mod matrix;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::Response;
use common::create_test_context;
use common::mock_vllm_rs::{HoldGate, MockVllmRs, MockVllmRsServer};
use serde_json::{json, Value};
use vllm_router_rs::backend::convert::{json_to_proto_struct, proto_struct_to_json};
use vllm_router_rs::backend::pb::{
    self, finish_info::FinishReason, generate_request::Prompt, media_item::Source,
};
use vllm_router_rs::config::{
    CircuitBreakerConfig, EpdConfig, PolicyConfig, RouterConfig, RoutingMode,
};
use vllm_router_rs::core::CircuitState;
use vllm_router_rs::protocols::spec::ChatCompletionRequest;
use vllm_router_rs::routers::http::router::Router;
use vllm_router_rs::routers::http::vllm_pd_router::VllmPDRouter;
use vllm_router_rs::routers::RouterTrait;

/// The pinned prompt: text, one video pad (2), text.
const PROMPT: [u32; 3] = [50, 2, 51];
/// The same prompt once the video pad expanded to three tokens.
const EXPANDED: [u32; 5] = [50, 2, 2, 2, 51];

/// A video request with an explicit sampling rate.
fn text_chat() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "describe"}],
        "max_tokens": 8,
    }))
    .unwrap()
}

fn video_at(url: &str, stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "text", "text": "describe"},
        ]}],
        "media_io_kwargs": {"video": {"fps": 2.0}},
        "max_tokens": 8,
        "stream": stream,
    }))
    .unwrap()
}

fn video_chat(stream: bool) -> ChatCompletionRequest {
    video_at("http://x/a.mp4", stream)
}

/// A finished reply that describes `token_ids` with one expanded video.
fn described(
    token_ids: Vec<u32>,
    offset: u64,
    finish_reason: FinishReason,
    kv_transfer_params: Option<Value>,
) -> pb::GenerateResponse {
    pb::GenerateResponse {
        prefill_progress: None,
        prompt_info: Some(pb::PromptInfo {
            num_prompt_tokens: token_ids.len() as u32,
            token_ids,
            media: vec![pb::MediaItem {
                modality: pb::Modality::Video as i32,
                source: Some(Source::Features(pb::PreprocessedMediaFeatures {
                    kwargs: Some(b"grid".to_vec()),
                    identifier: "vid".into(),
                    offset,
                    length: 3,
                    mm_hash: Some("mm-vid".into()),
                    ..Default::default()
                })),
                ..Default::default()
            }],
            ..Default::default()
        }),
        outputs: Some(pb::SequenceOutput {
            num_tokens: 1,
            token_ids: vec![7],
            finish_info: Some(pb::FinishInfo {
                num_output_tokens: 1,
                finish_reason: finish_reason as i32,
                ec_transfer_params: json_to_proto_struct(
                    &json!({"vid": {"metadata": {}, "item_indices": [0]}}),
                )
                .ok(),
                kv_transfer_params: kv_transfer_params
                    .map(|params| json_to_proto_struct(&params).unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        }),
    }
}

fn answer_next(server: &MockVllmRsServer, reply: pb::GenerateResponse) {
    *server.state.next_generate.lock().unwrap() = Some(Ok(vec![Ok(reply)]));
}

fn encode_next(encoder: &MockVllmRsServer, finish_reason: FinishReason) {
    answer_next(encoder, described(vec![2; 3], 0, finish_reason, None));
}

fn encode_identity(encoder: &MockVllmRsServer, identity: &str) {
    let mut reply = described(vec![2; 3], 0, FinishReason::Length, None);
    if let Some(info) = reply.prompt_info.as_mut() {
        if let Some(Source::Features(feature)) = &mut info.media[0].source {
            feature.identifier = identity.into();
            feature.mm_hash = Some(identity.into());
        }
    }
    answer_next(encoder, reply);
}

fn fail_next(server: &MockVllmRsServer) {
    server.state.failures_remaining.store(1, Ordering::SeqCst);
}

fn epd_config(encoder: &MockVllmRsServer, control: Option<(&str, &str)>) -> RouterConfig {
    RouterConfig {
        policy: PolicyConfig::RoundRobin,
        // Allow for parallel loopback server startup on high-core CI hosts.
        worker_startup_timeout_secs: 15,
        disable_retries: true,
        epd: Some(EpdConfig {
            encoder_urls: vec![encoder.grpc_url.clone()],
            consumer_zmq_addrs: control
                .map(|(worker, address)| (worker.to_string(), address.to_string()))
                .into_iter()
                .collect(),
        }),
        ..Default::default()
    }
}

async fn combined_router(
    encoder: &MockVllmRsServer,
    pd: &MockVllmRsServer,
    control: Option<&str>,
) -> Router {
    let config = epd_config(
        encoder,
        control.map(|address| (pd.grpc_url.as_str(), address)),
    );
    let router = Router::new(vec![pd.grpc_url.clone()], &create_test_context(config))
        .await
        .unwrap();
    router.pin_test_token_ids(PROMPT.to_vec());
    router
}

async fn split_router(
    encoder: &MockVllmRsServer,
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
) -> VllmPDRouter {
    split_router_with(epd_config(encoder, None), prefill, decode).await
}

async fn split_router_with(
    config: RouterConfig,
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
) -> VllmPDRouter {
    let prefill_urls = vec![(prefill.grpc_url.clone(), None)];
    let decode_urls = vec![decode.grpc_url.clone()];
    let config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: decode_urls.clone(),
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        ..config
    };
    vllm_router_rs::config::ConfigValidator::validate(&config).unwrap();
    let context = create_test_context(config);
    let router = VllmPDRouter::new(prefill_urls, decode_urls, None, &context)
        .await
        .unwrap();
    router.pin_test_token_ids(PROMPT.to_vec());
    router
}

async fn read(response: Response) -> (StatusCode, String) {
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn send(router: &dyn RouterTrait, stream: bool) -> (StatusCode, String) {
    read(router.route_chat(None, &video_chat(stream), None).await).await
}

async fn send_video(router: &dyn RouterTrait, url: &str) -> (StatusCode, String) {
    read(router.route_chat(None, &video_at(url, false), None).await).await
}

fn last_request(server: &MockVllmRsServer) -> pb::GenerateRequest {
    server
        .captured()
        .last()
        .expect("no request")
        .request
        .clone()
}

fn prompt_ids(request: &pb::GenerateRequest) -> &[u32] {
    match &request.prompt {
        Some(Prompt::TokenIds(ids)) => &ids.ids,
        other => panic!("token ids expected, got {other:?}"),
    }
}

/// vLLM rejects `media_io_kwargs` next to preprocessed features.
#[track_caller]
fn assert_features(request: &pb::GenerateRequest) {
    assert_eq!(request.media.len(), 1);
    let Some(Source::Features(feature)) = &request.media[0].source else {
        panic!("features expected, got {:?}", request.media[0].source);
    };
    assert_eq!((feature.offset, feature.length), (1, 3));
    assert_eq!(prompt_ids(request), EXPANDED);
    assert!(request.media_io_kwargs.is_none());
}

/// The worker preprocesses this one, so it needs the sampling rate.
#[track_caller]
fn assert_raw(request: &pb::GenerateRequest) {
    assert_eq!(request.media.len(), 1);
    assert!(matches!(&request.media[0].source, Some(Source::Url(url)) if url == "http://x/a.mp4"));
    assert_eq!(prompt_ids(request), PROMPT);
    assert_eq!(
        proto_struct_to_json(request.media_io_kwargs.as_ref().expect("media_io_kwargs")),
        json!({"video": {"fps": 2}})
    );
}

fn has_ec_params(request: &pb::GenerateRequest) -> bool {
    request
        .kv
        .as_ref()
        .is_some_and(|kv| kv.ec_transfer_params_encoding.is_some())
}

/// One encoder per item so each reply has a distinct identity regardless of
/// the order in which the three Generate calls arrive.
async fn mixed_handoff(split: bool) {
    use pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson;
    use pb::Modality::{Audio, Image, Video};

    let encoder = || {
        MockVllmRsServer::spawn_with_state(MockVllmRs {
            repeat_generate: true,
            ..mock_reporting("0.36.0")
        })
    };
    let encoders = [encoder().await, encoder().await, encoder().await];
    let mut config = epd_config(&encoders[0], None);
    config.epd.as_mut().unwrap().encoder_urls =
        encoders.iter().map(|e| e.grpc_url.clone()).collect();
    let kv = json!({
        "do_remote_prefill": true, "do_remote_decode": false,
        "remote_engine_id": "P", "remote_block_ids": [[7, 8]],
        "remote_host": "prefill", "remote_port": 5600, "tp_size": 1,
    });
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: split.then_some(kv.clone()),
        ..mock_reporting("0.36.0")
    })
    .await;
    let decode = spawn_epd().await;
    // Text tokens surround the image, video and audio markers respectively.
    let prompt = vec![50, 1, 51, 2, 52, 3, 53];
    let router: Box<dyn RouterTrait> = if split {
        let router = split_router_with(config, &worker, &decode).await;
        router.pin_test_token_ids(prompt.clone());
        Box::new(router)
    } else {
        let router = Router::new(vec![worker.grpc_url.clone()], &create_test_context(config))
            .await
            .unwrap();
        router.pin_test_token_ids(prompt.clone());
        Box::new(router)
    };

    let audio = if split {
        json!({"type": "input_audio", "input_audio": {"format": "wav", "data": "AAAA"}})
    } else {
        json!({"type": "audio_url", "audio_url": {"url": "http://x/a.wav"}})
    };
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model", "max_tokens": 8, "stream": split,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": "with"},
            {"type": "video_url", "video_url": {"url": "http://x/a.mp4"}},
            {"type": "text", "text": "and"},
            audio,
            {"type": "text", "text": "please"}
        ]}]
    }))
    .unwrap();
    let sources = [
        Source::DataUri("data:image/png;base64,AA==".into()),
        Source::Url("http://x/a.mp4".into()),
        if split {
            Source::DataUri("data:audio/wav;base64,AAAA".into())
        } else {
            Source::Url("http://x/a.wav".into())
        },
    ];
    let items = [
        (Image, "img", 11, 2, 1),
        (Video, "vid", 22, 3, 4),
        (Audio, "aud", 33, 4, 8),
    ];
    for (encoder, (modality, id, token, len, _)) in encoders.iter().zip(items) {
        let mut reply = described(vec![token; len], 0, FinishReason::Length, None);
        let media = &mut reply.prompt_info.as_mut().unwrap().media[0];
        media.modality = modality as i32;
        let Some(Source::Features(feature)) = &mut media.source else {
            unreachable!()
        };
        feature.identifier = id.into();
        feature.mm_hash = Some(format!("mm-{id}"));
        feature.length = len as u64;
        feature.is_embed = vec![true; len];
        reply
            .outputs
            .as_mut()
            .unwrap()
            .finish_info
            .as_mut()
            .unwrap()
            .ec_transfer_params = Some(
            json_to_proto_struct(&json!({(id): {"metadata": {}, "item_indices": [0]}})).unwrap(),
        );
        answer_next(encoder, reply);
    }

    let (status, body) = read(router.route_chat(None, &chat, None).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    if split {
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    } else {
        assert!(serde_json::from_str::<Value>(&body).unwrap()["choices"][0].is_object());
    }
    let sent = last_request(&worker);
    assert_eq!(
        prompt_ids(&sent),
        [50, 11, 11, 51, 22, 22, 22, 52, 33, 33, 33, 33, 53]
    );
    assert_eq!(sent.media.len(), items.len());
    let Some(EcTransferParamsJson(params)) = &sent.kv.as_ref().unwrap().ec_transfer_params_encoding
    else {
        panic!("missing EC handoff");
    };
    let ec: Value = serde_json::from_str(params).unwrap();
    assert_eq!(ec["ec_items"].as_array().unwrap().len(), items.len());
    for (i, (modality, id, _, len, offset)) in items.into_iter().enumerate() {
        let raw = last_request(&encoders[i]);
        assert_eq!(encoders[i].captured().len(), 1);
        assert_eq!(raw.media.len(), 1);
        assert_eq!(raw.media[0].modality, modality as i32);
        assert_eq!(raw.media[0].source.as_ref(), Some(&sources[i]));
        assert_eq!(sent.media[i].modality, modality as i32);
        let Some(Source::Features(feature)) = &sent.media[i].source else {
            panic!("expected features for {id}");
        };
        assert_eq!(feature.identifier, id);
        assert_eq!(feature.mm_hash, Some(format!("mm-{id}")));
        assert_eq!((feature.offset, feature.length), (offset, len as u64));
        assert_eq!(feature.is_embed, vec![true; len]);
        assert_eq!(ec["ec_items"][i]["mm_hash"], id);
        assert!(ec[id].is_object());
    }
    if split {
        assert_eq!(decode.captured().len(), 1);
        let decoded = last_request(&decode);
        assert_eq!(prompt_ids(&decoded), prompt_ids(&sent));
        assert_eq!(decoded.media, sent.media);
        assert!(!has_ec_params(&decoded));
        assert_eq!(decode.captured()[0].kv_transfer_params.as_ref(), Some(&kv));
    } else {
        // Losing just one encoding must discard every feature and EC handle.
        fail_next(&encoders[2]);
        let (status, body) = read(router.route_chat(None, &chat, None).await).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let fallback = last_request(&worker);
        assert_eq!(worker.captured().len(), 2);
        for encoder in &encoders {
            assert_eq!(encoder.captured().len(), 2);
        }
        assert_eq!(prompt_ids(&fallback), prompt);
        assert!(!has_ec_params(&fallback));
        assert_eq!(fallback.media.len(), sources.len());
        for (media, source) in fallback.media.iter().zip(sources) {
            assert_eq!(media.source, Some(source));
        }
    }
}

#[tokio::test]
async fn mixed_media_pd_falls_back_as_a_unit() {
    mixed_handoff(false).await;
}

#[tokio::test]
async fn mixed_media_decode_gets_features_and_kv_only() {
    mixed_handoff(true).await;
}

#[tokio::test]
async fn combined_worker_gets_video_fps_only_with_raw_media() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;

    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert!(last_request(&encoder).media_io_kwargs.is_some());
    assert_features(&last_request(&pd));

    fail_next(&encoder);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert_raw(&last_request(&pd));
}

/// A producer that could not keep the embedding still describes the item, but
/// marks its handle `unavailable`. PD then has nothing to load, so it must get
/// the raw media, without the handle.
#[tokio::test]
async fn unavailable_embedding_sends_raw_media() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;

    let mut reply = described(vec![2; 3], 0, FinishReason::Length, None);
    let outputs = reply.outputs.as_mut().unwrap();
    outputs.finish_info.as_mut().unwrap().ec_transfer_params = json_to_proto_struct(
        &json!({"vid": {"metadata": {}, "item_indices": [0], "unavailable": true}}),
    )
    .ok();
    answer_next(&encoder, reply);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert_raw(&last_request(&pd));
    assert!(!has_ec_params(&last_request(&pd)));
}

/// P's KV parameters carry a NIXL push identity, so the first request lets
/// later ones start both legs together. The fallback must still wait for P.
#[tokio::test]
async fn decode_never_receives_raw_media() {
    let push_identity = json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_engine_id": "P",
        "remote_block_ids": [[7, 8]],
        "remote_host": "prefill",
        "remote_port": 5600,
        "tp_size": 1,
        "transfer_mode": "push",
    });
    let encoder = spawn_epd().await;
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_identity.clone()),
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    })
    .await;
    let decode = spawn_epd().await;
    let router = split_router(&encoder, &prefill, &decode).await;

    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert_features(&last_request(&prefill));
    assert_features(&last_request(&decode));

    fail_next(&encoder);
    answer_next(
        &prefill,
        described(
            EXPANDED.to_vec(),
            1,
            FinishReason::Length,
            Some(push_identity),
        ),
    );
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    let sent = last_request(&prefill);
    assert_raw(&sent);
    let options = sent.response.unwrap();
    assert!(options.prompt_token_ids && options.prompt_media);
    let sent = last_request(&decode);
    assert_features(&sent);
    assert!(!has_ec_params(&sent));

    // P describes no media, so D has nothing it could accept.
    fail_next(&encoder);
    let (status, body) = send(&router, false).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert!(body.contains("0 media features"), "{body}");
    assert_eq!((prefill.captured().len(), decode.captured().len()), (3, 2));
}

/// The consumer's EC control address, recording the transfers it cancels.
struct EcControl {
    address: String,
    cancelled: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
}

impl EcControl {
    fn start() -> Self {
        let socket = zmq::Context::new().socket(zmq::REP).unwrap();
        socket.set_linger(0).unwrap();
        socket.set_rcvtimeo(20).unwrap();
        socket.bind("tcp://127.0.0.1:*").unwrap();
        let address = socket.get_last_endpoint().unwrap().unwrap();
        let port: u16 = address.rsplit_once(':').unwrap().1.parse().unwrap();
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        std::thread::spawn({
            let (cancelled, stop) = (cancelled.clone(), stop.clone());
            move || {
                while !stop.load(Ordering::Relaxed) {
                    let Ok(message) = socket.recv_bytes(0) else {
                        continue;
                    };
                    let message: Value = serde_json::from_slice(&message).unwrap();
                    let result = if message["op"] == "peers" {
                        json!({"ports": [port]})
                    } else {
                        let id = message["transfer_id"].as_str().unwrap().to_string();
                        cancelled.lock().unwrap().push(id);
                        json!({"cancelled": true})
                    };
                    let reply = json!({"ok": true, "result": result}).to_string();
                    socket.send(reply.as_bytes(), 0).unwrap();
                }
            }
        });
        Self {
            address,
            cancelled,
            stop,
        }
    }

    fn cancelled(&self) -> Vec<String> {
        self.cancelled.lock().unwrap().clone()
    }

    async fn wait_for_cancels(&self, count: usize) -> Vec<String> {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while self.cancelled().len() < count && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.cancelled()
    }
}

impl Drop for EcControl {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// The transfer the last encoder call was told to push.
fn pushed_transfer(encoder: &MockVllmRsServer) -> String {
    pushed_to(&last_request(encoder)).1
}

/// The control address and transfer id an encoder request pushes to.
fn pushed_to(request: &pb::GenerateRequest) -> (String, String) {
    use pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson;
    let Some(EcTransferParamsJson(params)) =
        &request.kv.as_ref().unwrap().ec_transfer_params_encoding
    else {
        panic!("encoder request carries EC parameters as JSON");
    };
    let params: Value = serde_json::from_str(params).unwrap();
    let text = |value: &Value| value.as_str().unwrap().to_string();
    (
        text(&params["consumer_zmq"]),
        text(&params["ec_items"][0]["transfer_id"]),
    )
}

#[tokio::test]
async fn streaming_ec_push_is_cancelled_unless_the_worker_generates() {
    let control = EcControl::start();
    let encoder = spawn_epd().await;
    // A progress frame comes before the failure and proves nothing consumed.
    let pd = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress: vec![4],
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    })
    .await;
    let router = combined_router(&encoder, &pd, Some(&control.address)).await;

    encode_next(&encoder, FinishReason::Length);
    let (status, body) = send(&router, true).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("hello from worker"), "{body}");
    let consumed = pushed_transfer(&encoder);

    encode_next(&encoder, FinishReason::Length);
    pd.state
        .stream_failures_remaining
        .store(1, Ordering::SeqCst);
    let (status, body) = send(&router, true).await;
    assert_eq!(status, StatusCode::OK, "the error follows the headers");
    assert!(body.contains("decode failed"), "{body}");
    let abandoned = pushed_transfer(&encoder);

    assert_ne!(consumed, abandoned);
    assert_eq!(control.wait_for_cancels(1).await, [abandoned]);
}

#[tokio::test]
async fn aborted_encoder_reply_is_discarded_and_its_push_cancelled() {
    let control = EcControl::start();
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, Some(&control.address)).await;

    encode_next(&encoder, FinishReason::Aborted);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    let sent = last_request(&pd);
    assert_raw(&sent);
    assert!(!has_ec_params(&sent));
    assert_eq!(
        control.wait_for_cancels(1).await,
        [pushed_transfer(&encoder)]
    );
}

#[tokio::test]
async fn failed_encoder_rpc_aborts_its_engine_request() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;

    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    fail_next(&encoder);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);

    let failed = last_request(&encoder).request_id;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while encoder.aborts().is_empty() && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(encoder.aborts(), [failed]);
}

#[tokio::test]
async fn empty_pool_accepts_only_the_encoder_transport() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    // Healthy, so only its scheme can keep it out.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route("/health", axum::routing::get(|| async { "ok" }));
    let http = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let context = create_test_context(epd_config(&encoder, None));
    let router = Router::new(vec![], &context).await.unwrap();

    let error = router.add_worker(&http_url).await.unwrap_err();
    assert!(error.contains("need a grpc:// worker"), "{error}");
    router.add_worker(&pd.grpc_url).await.unwrap();

    let mut config = epd_config(&encoder, None);
    config.epd.as_mut().unwrap().encoder_urls = vec![http_url];
    let router = Router::new(vec![], &create_test_context(config))
        .await
        .unwrap();
    let error = router.add_worker(&pd.grpc_url).await.unwrap_err();
    assert!(error.contains("need an http(s):// worker"), "{error}");
    http.abort();
}

fn mock_reporting(version: &str) -> MockVllmRs {
    let mut server_info = MockVllmRs::default().server_info;
    server_info.engine_version = version.into();
    MockVllmRs {
        server_info,
        ..Default::default()
    }
}

/// The default mock reports 0.30.0, which the EPD version gate refuses.
async fn spawn_epd() -> MockVllmRsServer {
    MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await
}

fn mock_requiring_key(key: &str) -> MockVllmRs {
    MockVllmRs {
        authorization: common::mock_vllm_rs::AuthorizationCheck::Bearer(key.into()),
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    }
}

/// `--epd-config` must not start against a worker that cannot return
/// `PromptInfo.media`. A 0.30 encoder would otherwise encode every request
/// only for it to be sent raw.
#[tokio::test]
async fn epd_startup_refuses_an_encoder_older_than_0_36() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_reporting("0.30.0")).await;
    let pd = spawn_epd().await;
    let error = Router::new(
        vec![pd.grpc_url.clone()],
        &create_test_context(epd_config(&encoder, None)),
    )
    .await
    .unwrap_err();
    assert!(error.contains("0.36.0"), "{error}");
    assert!(error.contains("PromptInfo.media"), "{error}");
    assert!(error.contains("0.30.0"), "{error}");
}

#[tokio::test]
async fn epd_startup_refuses_a_consumer_older_than_0_36() {
    let encoder = spawn_epd().await;
    let pd = MockVllmRsServer::spawn_with_state(mock_reporting("0.35.0")).await;
    let error = Router::new(
        vec![pd.grpc_url.clone()],
        &create_test_context(epd_config(&encoder, None)),
    )
    .await
    .unwrap_err();
    assert!(error.contains("0.36.0"), "{error}");
    assert!(error.contains(&pd.grpc_url), "{error}");
}

#[tokio::test]
async fn epd_startup_refuses_an_empty_engine_version() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_reporting("")).await;
    let pd = spawn_epd().await;
    let error = Router::new(
        vec![pd.grpc_url.clone()],
        &create_test_context(epd_config(&encoder, None)),
    )
    .await
    .unwrap_err();
    assert!(error.contains("0.36.0"), "{error}");
    assert!(error.contains(&encoder.grpc_url), "{error}");
}

/// v0.36.0 reports that version and is the build that returns the handoff.
#[tokio::test]
async fn epd_startup_accepts_v0_36_workers() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let pd = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let router = combined_router(&encoder, &pd, None).await;
    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert_features(&last_request(&pd));
}

/// Encoder URLs are operator-configured gRPC transports, so they receive the
/// shared worker API key the same way P/PD/D do.
#[tokio::test]
async fn epd_encoder_receives_the_configured_api_key() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_requiring_key("secret")).await;
    let pd = MockVllmRsServer::spawn_with_state(mock_requiring_key("secret")).await;
    let mut config = epd_config(&encoder, None);
    config.api_key = Some("secret".into());
    config.allow_plaintext_grpc_worker_auth = true;
    let router = Router::new(vec![pd.grpc_url.clone()], &create_test_context(config))
        .await
        .unwrap();
    router.pin_test_token_ids(PROMPT.to_vec());
    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    encoder.assert_control_authorization(&["GetServerInfo"]);
    pd.assert_control_authorization(&["GetServerInfo"]);
}

/// A PD worker added after an empty-pool start still has to speak
/// `PromptInfo.media`. Deleting the `add_worker` version check lets 0.30 in.
#[tokio::test]
async fn epd_add_worker_refuses_a_consumer_older_than_0_36() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let old = MockVllmRsServer::spawn_with_state(mock_reporting("0.30.0")).await;
    let current = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let router = Router::new(vec![], &create_test_context(epd_config(&encoder, None)))
        .await
        .unwrap();
    let error = router.add_worker(&old.grpc_url).await.unwrap_err();
    assert!(error.contains("0.36.0"), "{error}");
    assert!(error.contains("0.30.0"), "{error}");
    router.add_worker(&current.grpc_url).await.unwrap();
    router.pin_test_token_ids(PROMPT.to_vec());
    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(&router, false).await.0, StatusCode::OK);
    assert_features(&last_request(&current));
}

/// Separate P/D add paths use the same 0.36 gate as startup.
#[tokio::test]
async fn epd_add_pd_server_refuses_a_consumer_older_than_0_36() {
    let encoder = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let prefill = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let decode = MockVllmRsServer::spawn_with_state(mock_reporting("0.36.0")).await;
    let old = MockVllmRsServer::spawn_with_state(mock_reporting("0.30.0")).await;
    let router = split_router(&encoder, &prefill, &decode).await;
    let error = router
        .add_decode_server(old.grpc_url.clone())
        .await
        .unwrap_err();
    let error = error.to_string();
    assert!(error.contains("0.36.0"), "{error}");
    let error = router
        .add_prefill_server(old.grpc_url.clone(), None)
        .await
        .unwrap_err();
    let error = error.to_string();
    assert!(error.contains("0.36.0"), "{error}");
}

/// An HTTP worker cannot take the gRPC handoff, so the add must fail before
/// the worker is probed or registered.
#[tokio::test]
async fn epd_add_pd_server_refuses_an_http_worker() {
    let encoder = spawn_epd().await;
    let prefill = spawn_epd().await;
    let decode = spawn_epd().await;
    let router = split_router(&encoder, &prefill, &decode).await;
    let url = "http://127.0.0.1:1".to_string();
    for error in [
        router.add_decode_server(url.clone()).await.unwrap_err(),
        router
            .add_prefill_server(url.clone(), None)
            .await
            .unwrap_err(),
    ] {
        let error = error.to_string();
        assert!(error.contains("need a grpc:// worker"), "{error}");
    }
}

/// Mooncake has no push address for a consumer outside the map, so its media
/// requests would fail after it joined the pool. D receives no embeddings.
#[tokio::test]
async fn epd_add_refuses_an_unmapped_mooncake_consumer() {
    let (encoder, pd, other) = (spawn_epd().await, spawn_epd().await, spawn_epd().await);
    let router = combined_router(&encoder, &pd, Some("tcp://127.0.0.1:1")).await;
    let error = router.add_worker(&other.grpc_url).await.unwrap_err();
    assert!(
        error.contains("consumer_zmq_addrs has no address"),
        "{error}"
    );

    let config = epd_config(&encoder, Some((&pd.grpc_url, "tcp://127.0.0.1:1")));
    let router = split_router_with(config, &pd, &spawn_epd().await).await;
    let error = router
        .add_prefill_server(other.grpc_url.clone(), None)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("consumer_zmq_addrs has no address"),
        "{error}"
    );
    router
        .add_decode_server(other.grpc_url.clone())
        .await
        .unwrap();
}

/// A retried E+PD request reaches the next PD featured. Mooncake encodes per
/// attempt and pushes to that attempt's worker, and the failed attempt's push
/// is cancelled. Otherwise the first encode is reused.
#[tokio::test]
async fn retried_combined_request_encodes_again_only_for_mooncake() {
    for mooncake in [false, true] {
        let encoder = MockVllmRsServer::spawn_with_state(MockVllmRs {
            repeat_generate: true,
            ..mock_reporting("0.36.0")
        })
        .await;
        // One shared counter: whichever PD is tried first fails.
        let failures = Arc::new(std::sync::atomic::AtomicUsize::new(1));
        let spawn_pd = || {
            MockVllmRsServer::spawn_with_state(MockVllmRs {
                failures_remaining: failures.clone(),
                ..mock_reporting("0.36.0")
            })
        };
        let pds = [spawn_pd().await, spawn_pd().await];
        let controls = [EcControl::start(), EcControl::start()];
        let mut config = epd_config(&encoder, None);
        config.disable_retries = false;
        config.retry.initial_backoff_ms = 1;
        if mooncake {
            config.epd.as_mut().unwrap().consumer_zmq_addrs = pds
                .iter()
                .zip(&controls)
                .map(|(pd, control)| (pd.grpc_url.clone(), control.address.clone()))
                .collect();
        }
        let urls = pds.iter().map(|pd| pd.grpc_url.clone()).collect();
        let router = Router::new(urls, &create_test_context(config))
            .await
            .unwrap();
        router.pin_test_token_ids(PROMPT.to_vec());
        encode_next(&encoder, FinishReason::Length);
        let (status, body) = send(&router, false).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        for pd in &pds {
            assert_eq!(pd.captured().len(), 1);
            assert_features(&last_request(pd));
        }
        let encodes = encoder.captured();
        if !mooncake {
            assert_eq!(encodes.len(), 1);
            continue;
        }
        let pushes: Vec<_> = encodes.iter().map(|e| pushed_to(&e.request)).collect();
        assert_eq!(pushes.len(), 2);
        // The first push went to the PD that failed, and only it is cancelled.
        let failed = usize::from(pushes[0].0 != controls[0].address);
        assert_eq!(pushes[0].0, controls[failed].address);
        assert_eq!(pushes[1].0, controls[1 - failed].address);
        assert_eq!(
            controls[failed].wait_for_cancels(1).await,
            [pushes[0].1.clone()]
        );
        assert!(controls[1 - failed].cancelled().is_empty());
    }
}

/// Mooncake encodes after the worker was admitted. A request the encoder
/// rejects never reaches the worker, so as the half-open probe it decides
/// nothing and frees the slot for the next request.
#[tokio::test]
async fn encoder_rejection_frees_the_half_open_probe_undecided() {
    for stream in [false, true] {
        let encoder = spawn_epd().await;
        let pd = spawn_epd().await;
        let control = EcControl::start();
        let mut config = epd_config(&encoder, Some((&pd.grpc_url, &control.address)));
        config.disable_circuit_breaker = false;
        config.circuit_breaker = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration_secs: 1,
            window_duration_secs: 60,
        };
        let context = create_test_context(config);
        let router = Router::new(vec![pd.grpc_url.clone()], &context)
            .await
            .unwrap();
        router.pin_test_token_ids(PROMPT.to_vec());
        let circuit = || {
            let worker = context.worker_registry.get_by_url(&pd.grpc_url).unwrap();
            worker.circuit_breaker().state()
        };

        // Open the circuit, then wait until it is half-open.
        encode_next(&encoder, FinishReason::Length);
        fail_next(&pd);
        assert!(!send(&router, stream).await.0.is_success());
        assert_eq!(circuit(), CircuitState::Open);
        tokio::time::sleep(Duration::from_millis(1100)).await;

        *encoder.state.next_generate.lock().unwrap() =
            Some(Err(tonic::Status::invalid_argument("bad video")));
        let (status, body) = send(&router, stream).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(pd.captured().len(), 1, "the worker was not called");
        assert_eq!(circuit(), CircuitState::HalfOpen);

        encode_next(&encoder, FinishReason::Length);
        let (status, body) = send(&router, stream).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(pd.captured().len(), 2);
        assert_eq!(circuit(), CircuitState::Closed);
    }
}

#[tokio::test]
async fn split_request_is_not_replayed() {
    let encoder = spawn_epd().await;
    let prefill = spawn_epd().await;
    let decode = spawn_epd().await;
    let mut config = epd_config(&encoder, None);
    config.disable_retries = false;
    config.retry.initial_backoff_ms = 1;
    let router = split_router_with(config, &prefill, &decode).await;
    encode_next(&encoder, FinishReason::Length);
    fail_next(&prefill);
    assert!(!send(&router, false).await.0.is_success());
    assert_eq!(encoder.captured().len(), 1);
    assert_eq!(prefill.captured().len(), 1);
    assert!(decode.captured().is_empty());
}

fn cache_aware_decode() -> PolicyConfig {
    PolicyConfig::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        eviction_interval_secs: 3600,
        max_tree_size: 1 << 16,
    }
}

/// Encoder unavailable: P returns the expanded prompt. The deferred Decode
/// commit must score that prompt, so the worker that already holds the
/// expansion is chosen. Scoring the marker prompt would keep the other worker.
#[tokio::test]
async fn decode_commit_scores_prefill_expansion_after_raw_fallback() {
    let encoder = spawn_epd().await;
    // Pull-style handoff so the first featured request is 200 (metadata-only
    // Decode requires KV params) without caching a NIXL push identity. A push
    // identity would pin Decode to the admission pick and hide whether commit
    // scored P's expansion.
    let kv_handoff = json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_engine_id": "P",
        "remote_block_ids": [[7, 8]],
        "remote_host": "prefill",
        "remote_port": 5600,
        "tp_size": 1,
    });
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(kv_handoff.clone()),
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    })
    .await;
    let hold = HoldGate::new(1);
    let marker_decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(hold.clone()),
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    })
    .await;
    let expanded_decode = spawn_epd().await;
    let prefill_urls = vec![(prefill.grpc_url.clone(), None)];
    let decode_urls = vec![marker_decode.grpc_url.clone()];
    let config = RouterConfig {
        policy: cache_aware_decode(),
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: decode_urls.clone(),
            prefill_policy: None,
            decode_policy: Some(cache_aware_decode()),
            discovery_address: None,
        },
        ..epd_config(&encoder, None)
    };
    vllm_router_rs::config::ConfigValidator::validate(&config).unwrap();
    let router = Arc::new(
        VllmPDRouter::new(
            prefill_urls,
            decode_urls,
            None,
            &create_test_context(config),
        )
        .await
        .unwrap(),
    );
    router.pin_test_token_ids(PROMPT.to_vec());

    assert_eq!(
        read(router.route_chat(None, &text_chat(), None).await)
            .await
            .0,
        StatusCode::OK
    );
    router
        .add_decode_server(expanded_decode.grpc_url.clone())
        .await
        .unwrap();

    let held = {
        let router = Arc::clone(&router);
        tokio::spawn(async move { router.route_chat(None, &text_chat(), None).await })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while marker_decode.captured().len() < 2 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(marker_decode.captured().len(), 2);

    encode_next(&encoder, FinishReason::Length);
    assert_eq!(send(router.as_ref(), false).await.0, StatusCode::OK);
    assert_eq!(expanded_decode.captured().len(), 1);
    hold.release();
    assert_eq!(read(held.await.unwrap()).await.0, StatusCode::OK);

    fail_next(&encoder);
    answer_next(
        &prefill,
        described(EXPANDED.to_vec(), 1, FinishReason::Length, Some(kv_handoff)),
    );
    assert_eq!(send(router.as_ref(), false).await.0, StatusCode::OK);
    assert_eq!(
        expanded_decode.captured().len(),
        2,
        "Decode commit must follow P's expanded prompt"
    );
    assert_features(&last_request(&expanded_decode));
}

/// Two videos can expand to the same pad ids. `cache_aware` must not credit
/// the second item as a prefix of the first. Scoring the pads alone sends
/// both to the warmed worker; tagging the media identity sends the second
/// to the idle worker.
#[tokio::test]
async fn cache_aware_does_not_credit_shared_media_pads() {
    let encoder = spawn_epd().await;
    let hold = HoldGate::new(1);
    let worker_a = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(hold.clone()),
        server_info: mock_reporting("0.36.0").server_info,
        ..Default::default()
    })
    .await;
    let worker_b = spawn_epd().await;
    let config = RouterConfig {
        policy: cache_aware_decode(),
        ..epd_config(&encoder, None)
    };
    vllm_router_rs::config::ConfigValidator::validate(&config).unwrap();
    let router = Arc::new(
        Router::new(
            vec![worker_a.grpc_url.clone()],
            &create_test_context(config),
        )
        .await
        .unwrap(),
    );
    router.pin_test_token_ids(PROMPT.to_vec());

    encode_identity(&encoder, "vid-a");
    assert_eq!(
        send_video(router.as_ref(), "http://x/a.mp4").await.0,
        StatusCode::OK
    );
    assert_eq!(worker_a.captured().len(), 1);

    encode_identity(&encoder, "vid-a");
    let held = {
        let router = Arc::clone(&router);
        tokio::spawn(async move {
            router
                .route_chat(None, &video_at("http://x/a.mp4", false), None)
                .await
        })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while worker_a.captured().len() < 2 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(worker_a.captured().len(), 2);
    router.add_worker(&worker_b.grpc_url).await.unwrap();

    encode_identity(&encoder, "vid-b");
    assert_eq!(
        send_video(router.as_ref(), "http://x/b.mp4").await.0,
        StatusCode::OK
    );
    assert_eq!(
        worker_b.captured().len(),
        1,
        "different media identity must not stick to the warmed worker's pads"
    );
    hold.release();
    assert_eq!(read(held.await.unwrap()).await.0, StatusCode::OK);
}

/// The proto has no `video.num_frames` field. Dropping it would sample with
/// the encoder default, so gRPC EPD returns 400 and does not call the encoder.
#[tokio::test]
async fn video_num_frames_is_client_error_without_encoder_call() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "http://x/a.mp4", "num_frames": 8}},
            {"type": "text", "text": "describe"},
        ]}],
        "max_tokens": 8,
    }))
    .unwrap();
    let (status, body) = read(router.route_chat(None, &request, None).await).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("video.num_frames"), "{body}");
    assert!(encoder.captured().is_empty());
    assert!(pd.captured().is_empty());
}

/// A field the worker request cannot carry must not cost an encode.
#[tokio::test]
async fn unsupported_sampling_is_client_error_without_encoder_call() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;
    let mut request = video_chat(false);
    request.top_k = Some(-1);
    let (status, body) = read(router.route_chat(None, &request, None).await).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("top_k=-1"), "{body}");
    assert!(encoder.captured().is_empty());
    assert!(pd.captured().is_empty());
}

/// EPD option limits apply to media. A text request keeps the ordinary path.
#[tokio::test]
async fn text_request_keeps_media_options_on_an_epd_pool() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "media_io_kwargs": {"image": {"mode": "RGB"}},
        "max_tokens": 8,
    }))
    .unwrap();
    let (status, body) = read(router.route_chat(None, &request, None).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(encoder.captured().is_empty());
    assert!(last_request(&pd).media_io_kwargs.is_some());
}

/// `media_io_kwargs.video.num_frames` is the other spelling of the same knob.
#[tokio::test]
async fn media_io_kwargs_num_frames_is_client_error_without_encoder_call() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let router = combined_router(&encoder, &pd, None).await;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "http://x/a.mp4"}},
            {"type": "text", "text": "describe"},
        ]}],
        "media_io_kwargs": {"video": {"num_frames": 8}},
        "max_tokens": 8,
    }))
    .unwrap();
    let (status, body) = read(router.route_chat(None, &request, None).await).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.contains("media_io_kwargs") || body.contains("video.fps"),
        "{body}"
    );
    assert!(encoder.captured().is_empty());
    assert!(pd.captured().is_empty());
}

/// Featured media on the serial NIXL path needs P's KV handoff. Decode with
/// metadata only and no transfer is a 502, not a mock 200.
#[tokio::test]
async fn serial_nixl_refuses_metadata_decode_without_kv_handoff() {
    let encoder = spawn_epd().await;
    let prefill = spawn_epd().await;
    let decode = spawn_epd().await;
    let router = split_router(&encoder, &prefill, &decode).await;
    encode_next(&encoder, FinishReason::Length);
    let (status, body) = send(&router, false).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert!(body.contains("KV transfer"), "{body}");
    assert_eq!(decode.captured().len(), 0, "Decode must not be called");
    assert_eq!(prefill.captured().len(), 1);

    let (status, body) = read(router.route_chat(None, &text_chat(), None).await).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(decode.captured().len(), 1);
}

/// A base PD URL expands to every DP rank. One mapped sibling is not enough.
#[tokio::test]
async fn epd_add_refuses_a_bare_url_when_a_rank_is_unmapped() {
    let encoder = spawn_epd().await;
    let pd = spawn_epd().await;
    let mapped = format!("{}@0", pd.grpc_url);
    let mut config = epd_config(&encoder, Some((&mapped, "tcp://127.0.0.1:1")));
    config.intra_node_data_parallel_size = 2;
    let router = Router::new(vec![mapped.clone()], &create_test_context(config))
        .await
        .unwrap();
    let error = router.add_worker(&pd.grpc_url).await.unwrap_err();
    assert!(error.contains("@1"), "{error}");
    assert!(
        error.contains("consumer_zmq_addrs has no address"),
        "{error}"
    );
}

/// `wait_for_healthy_workers` returns once one encoder is up. GetServerInfo
/// for a sibling still loading must retry inside the startup budget.
#[tokio::test]
async fn epd_startup_retries_a_late_encoder_get_server_info() {
    let ready = spawn_epd().await;
    let late = MockVllmRsServer::spawn_with_state(MockVllmRs {
        server_info: mock_reporting("0.36.0").server_info,
        server_info_failures_remaining: Arc::new(AtomicUsize::new(2)),
        ..Default::default()
    })
    .await;
    let pd = spawn_epd().await;
    let mut config = epd_config(&ready, None);
    config.epd.as_mut().unwrap().encoder_urls = vec![ready.grpc_url.clone(), late.grpc_url.clone()];
    config.worker_startup_check_interval_secs = 0;
    Router::new(vec![pd.grpc_url.clone()], &create_test_context(config))
        .await
        .unwrap();
}

/// Nightly and `.dev` strings are not a Prompt.Media release.
#[tokio::test]
async fn epd_startup_refuses_unparsable_and_prerelease_versions() {
    for version in ["2026-nightly", "0.36.0.dev1"] {
        let encoder = MockVllmRsServer::spawn_with_state(mock_reporting(version)).await;
        let pd = spawn_epd().await;
        let error = Router::new(
            vec![pd.grpc_url.clone()],
            &create_test_context(epd_config(&encoder, None)),
        )
        .await
        .unwrap_err();
        assert!(error.contains("0.36.0"), "{version}: {error}");
        assert!(error.contains(&encoder.grpc_url), "{version}: {error}");
    }
}
