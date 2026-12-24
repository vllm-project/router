use super::*;
use crate::config::EpdConfig;
use crate::routers::http::epd::EncoderStage;
use axum::{extract::State, routing::post, Json, Router};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone)]
struct MockEncoder {
    mode: &'static str,
    seen: Arc<Mutex<Vec<Value>>>,
}

async fn encode(
    State(state): State<MockEncoder>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    {
        let mut seen = state.seen.lock().unwrap();
        seen.push(body.clone());
    }
    if state.mode == "fail" {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":"unavailable"})),
        );
    }
    // Batched requests carry several media parts; dedupe identical media
    // into one entry and report positions via item_indices, like vLLM.
    let content = body["messages"][0]["content"].as_array().unwrap();
    let mut positions: Vec<(String, Vec<usize>)> = Vec::new();
    for (index, part) in content.iter().enumerate() {
        let uuid = part["uuid"].as_str().unwrap().to_owned();
        match positions.iter_mut().find(|(u, _)| *u == uuid) {
            Some((_, indices)) => indices.push(index),
            None => positions.push((uuid, vec![index])),
        }
    }
    let mut params = Map::new();
    for (uuid, mut indices) in positions {
        if state.mode == "mixed" {
            // Report only the later item of a batch, leaving the first
            // unreported (e.g. an encoder-side processor cache hit).
            indices = indices.into_iter().skip(1).collect();
        }
        if indices.is_empty() {
            continue;
        }
        let metadata = match state.mode {
            "empty" => json!({}),
            "invalid" => json!({"image_grid_thw": ["invalid"]}),
            _ => json!({"image_grid_thw": [[1, 2, 3]]}),
        };
        params.insert(
            format!("engine-{uuid}"),
            json!({
                "metadata": metadata,
                "item_indices": indices,
                "peer_host": "encoder",
                "peer_port": 4321,
                "size_bytes": 128,
            }),
        );
    }
    if state.mode == "unused-bad" {
        params.insert(
            "unused".into(),
            json!({"metadata": {"image_grid_thw": "not-an-array"}}),
        );
    }
    (StatusCode::OK, Json(json!({"ec_transfer_params": params})))
}

async fn mock(
    mode: &'static str,
) -> (
    EncoderStage,
    Arc<Mutex<Vec<Value>>>,
    tokio::task::JoinHandle<()>,
) {
    let state = MockEncoder {
        mode,
        seen: Arc::new(Mutex::new(Vec::new())),
    };
    let seen = state.seen.clone();
    let app = Router::new()
        .route("/v1/chat/completions", post(encode))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![url],
        consumer_zmq_addrs: Default::default(),
    });
    (stage, seen, server)
}

fn request() -> Value {
    json!({
        "model": "test",
        "stream": true,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": false},
        "mm_processor_kwargs": {"min_pixels": 64},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        }],
    })
}

#[tokio::test]
async fn duplicate_images_keep_positions_and_distinct_transfers() {
    let (stage, seen, server) = mock("normal").await;
    let mut input = request();
    input["ec_transfer_params"] = json!({
        "opaque": {"backend_field": 42},
        "ec_items": [{"mm_hash": "existing", "transfer_id": "existing-transfer"}],
    });
    let (body, pending) = stage
        .prepare(&Client::new(), input.clone(), "pd", None, None)
        .await
        .unwrap();
    assert!(pending.is_none());
    let content = &body["messages"][0]["content"];
    assert_eq!(
        content[0]["image_embeds"]["image_grid_thw"],
        json!([1, 2, 3])
    );
    assert_eq!(content[1], input["messages"][0]["content"][1]);
    assert_eq!(content[0]["uuid"], content[2]["uuid"]);
    let transfers = &body["ec_transfer_params"]["ec_items"];
    assert_eq!(transfers.as_array().unwrap().len(), 3);
    assert_eq!(transfers[0], input["ec_transfer_params"]["ec_items"][0]);
    assert_eq!(
        body["ec_transfer_params"]["opaque"],
        input["ec_transfer_params"]["opaque"]
    );
    assert_eq!(transfers[1]["mm_hash"], transfers[2]["mm_hash"]);
    assert_ne!(transfers[1]["transfer_id"], transfers[2]["transfer_id"]);
    assert_eq!(
        transfers[1]["mm_hash"],
        format!("engine-{}", content[0]["uuid"].as_str().unwrap())
    );
    assert_eq!(
        body["ec_transfer_params"][transfers[1]["mm_hash"].as_str().unwrap()]["peer_port"],
        4321
    );
    assert!(body["ec_transfer_params"]
        .get(content[0]["uuid"].as_str().unwrap())
        .is_none());
    assert_eq!(body["stream"], true);
    assert_eq!(body["chat_template_kwargs"], input["chat_template_kwargs"]);
    let requests = seen.lock().unwrap();
    // Both images round-robin onto the single encoder and are batched
    // into one request.
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert!(request["stream"] == false && request.get("max_tokens").is_none());
    assert_eq!(request["mm_processor_kwargs"], input["mm_processor_kwargs"]);
    let sent = request["messages"][0]["content"].as_array().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|part| part["uuid"].is_string()));
    server.abort();
}

#[tokio::test]
async fn ec_items_follow_media_order_across_encoders() {
    // Images [A, B, A] round-robin onto two encoders: E0 gets [A, A]
    // batched, E1 gets [B]. ec_items must stay in media order
    // [A, B, A] so the consumer's positional transfer mapping cancels
    // every reservation on request finish.
    let spawn = || async {
        let state = MockEncoder {
            mode: "normal",
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let seen = state.seen.clone();
        let app = Router::new()
            .route("/v1/chat/completions", post(encode))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, seen, server)
    };
    let (url0, seen0, server0) = spawn().await;
    let (url1, seen1, server1) = spawn().await;
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![url0, url1],
        consumer_zmq_addrs: Default::default(),
    });
    let input = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,def"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        }],
    });
    let (body, _) = stage
        .prepare(&Client::new(), input, "pd", None, None)
        .await
        .unwrap();
    // The split across two encoders actually happened.
    assert_eq!(seen0.lock().unwrap().len(), 1);
    assert_eq!(seen1.lock().unwrap().len(), 1);
    assert_eq!(
        seen0.lock().unwrap()[0]["messages"][0]["content"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let content = &body["messages"][0]["content"];
    let uuid_a = content[0]["uuid"].as_str().unwrap();
    let uuid_b = content[1]["uuid"].as_str().unwrap();
    assert_ne!(uuid_a, uuid_b);
    assert_eq!(content[2]["uuid"].as_str().unwrap(), uuid_a);
    let hashes: Vec<String> = body["ec_transfer_params"]["ec_items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["mm_hash"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        hashes,
        [
            format!("engine-{uuid_a}"),
            format!("engine-{uuid_b}"),
            format!("engine-{uuid_a}"),
        ]
    );
    server0.abort();
    server1.abort();
}

#[tokio::test]
async fn existing_and_new_transfers_follow_content_order() {
    let (stage, _, server) = mock("normal").await;
    let embed = json!({
        "type": "image_embeds",
        "image_embeds": {"image_grid_thw": [1, 2, 3]},
        "uuid": "cached",
    });
    let raw = json!({"type": "image_url", "image_url": {"url": "new-image"}});
    let cached = json!({"mm_hash": "cached-hash", "transfer_id": "cached-transfer"});
    for content in [json!([raw, embed]), json!([embed, raw])] {
        let raw_index = usize::from(content[0]["type"] == "image_embeds");
        let input = json!({
            "messages": [{"role": "user", "content": content}],
            "ec_transfer_params": {
                "cached-hash": {"peer_port": 42},
                "ec_items": [cached],
            },
        });
        let (body, _) = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .unwrap();
        let transfers = body["ec_transfer_params"]["ec_items"].as_array().unwrap();
        assert_eq!(transfers.len(), 2);
        assert_eq!(transfers[1 - raw_index], cached);
        assert_ne!(transfers[raw_index]["transfer_id"], cached["transfer_id"]);
        assert_eq!(body["messages"][0]["content"][1 - raw_index], embed);
        assert_eq!(body["ec_transfer_params"]["cached-hash"]["peer_port"], 42);
    }
    server.abort();
}

#[tokio::test]
async fn missing_metadata_keeps_raw_media_with_uuid_and_forwards_transfers() {
    let (stage, seen, server) = mock("empty").await;
    let mut input = request();
    input["ec_transfer_params"] = json!({
        "opaque": {"backend_field": 42},
        "ec_items": [{"mm_hash": "existing", "transfer_id": "existing-transfer"}],
    });
    let (body, _) = stage
        .prepare(&Client::new(), input.clone(), "pd", None, None)
        .await
        .unwrap();
    // Raw media is kept with the content-derived uuid pinned, so the
    // consumer derives the same mm_hash and can reuse the embedding.
    let seen = seen.lock().unwrap();
    let uuid = seen[0]["messages"][0]["content"][0]["uuid"]
        .as_str()
        .unwrap()
        .to_owned();
    let content = &body["messages"][0]["content"];
    for index in [0, 2] {
        let mut expected = input["messages"][0]["content"][index].clone();
        expected["uuid"] = json!(uuid);
        assert_eq!(content[index], expected);
    }
    assert_eq!(content[1], input["messages"][0]["content"][1]);
    assert_eq!(
        body["ec_transfer_params"]["opaque"],
        input["ec_transfer_params"]["opaque"]
    );
    // Raw-fallback transfers are forwarded to the consumer, not abandoned.
    let transfers = body["ec_transfer_params"]["ec_items"].as_array().unwrap();
    assert_eq!(transfers.len(), 3);
    assert_eq!(transfers[0], input["ec_transfer_params"]["ec_items"][0]);
    assert_eq!(transfers[1]["mm_hash"], format!("engine-{uuid}"));
    assert_ne!(transfers[1]["transfer_id"], transfers[2]["transfer_id"]);
    let handle = &body["ec_transfer_params"][format!("engine-{uuid}")];
    assert_eq!(handle["metadata"], json!({}));
    assert_eq!(handle["peer_port"], 4321);
    server.abort();
}

#[tokio::test]
async fn encoder_failure_does_not_forward_metadata_only_input() {
    let (stage, _, server) = mock("fail").await;
    let error = stage
        .prepare(&Client::new(), request(), "pd", None, None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
    server.abort();
}

#[tokio::test]
async fn failed_encoder_cancels_a_blocked_sibling() {
    let gate = CancelGate::new();
    let slow = Router::new()
        .route("/v1/chat/completions", post(slow_encode))
        .with_state(gate.clone());
    let fail = Router::new()
        .route("/v1/chat/completions", post(fail_encode))
        .with_state(gate.clone());
    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fail_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
    let fail_url = format!("http://{}", fail_listener.local_addr().unwrap());
    let slow_server = tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
    let fail_server = tokio::spawn(async move { axum::serve(fail_listener, fail).await.unwrap() });
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![fail_url, slow_url],
        consumer_zmq_addrs: Default::default(),
    });
    let input = json!({
        "model": "test",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
            ],
        }],
    });
    let started = Instant::now();
    let error = stage
        .prepare(&Client::new(), input, "pd", None, None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
    assert!(started.elapsed() < Duration::from_secs(2));
    let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
        while !gate.cancelled.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(became_cancelled.is_ok());
    slow_server.abort();
    fail_server.abort();
}

#[tokio::test]
async fn failed_encoder_cancels_a_blocked_sibling_past_join_all_limit() {
    // 31 singleton groups used to cross futures-util's try_join_all
    // threshold of 30, where a later error waited for every earlier
    // group. `FuturesUnordered` has no such threshold. This fails if the
    // fan-out is switched back to `try_join_all`. Group 0 blocks on the
    // first encoder. Group 1 returns 503. The stage must return without
    // waiting out the blocked call.
    let gate = CancelGate::new();
    let slow = Router::new()
        .route("/v1/chat/completions", post(slow_encode))
        .with_state(gate.clone());
    let fail = Router::new()
        .route("/v1/chat/completions", post(fail_encode))
        .with_state(gate.clone());
    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fail_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
    let fail_url = format!("http://{}", fail_listener.local_addr().unwrap());
    let slow_server = tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
    let fail_server = tokio::spawn(async move { axum::serve(fail_listener, fail).await.unwrap() });
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![slow_url, fail_url],
        consumer_zmq_addrs: Default::default(),
    });
    let content: Vec<_> = (0..31)
        .map(|index| {
            json!({
                "type": "audio_url",
                "audio_url": {"url": format!("http://example.test/{index}.wav")},
            })
        })
        .collect();
    let input = json!({
        "model": "test",
        "messages": [{"role": "user", "content": content}],
    });
    let started = Instant::now();
    let error = stage
        .prepare(&Client::new(), input, "pd", None, None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
    assert!(started.elapsed() < Duration::from_secs(2));
    let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
        while !gate.cancelled.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(became_cancelled.is_ok());
    slow_server.abort();
    fail_server.abort();
}

#[tokio::test]
async fn duplicate_item_index_cancels_a_blocked_sibling() {
    // Three images on two encoders: the first batches two items and
    // returns 200 with a repeated item index. That reply is already a
    // 502, so the blocked sibling must be cancelled rather than awaited.
    let gate = CancelGate::new();
    let slow = Router::new()
        .route("/v1/chat/completions", post(slow_encode))
        .with_state(gate.clone());
    let duplicate = Router::new()
        .route("/v1/chat/completions", post(duplicate_index_encode))
        .with_state(gate.clone());
    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let duplicate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
    let duplicate_url = format!("http://{}", duplicate_listener.local_addr().unwrap());
    let slow_server = tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
    let duplicate_server =
        tokio::spawn(async move { axum::serve(duplicate_listener, duplicate).await.unwrap() });
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![duplicate_url, slow_url],
        consumer_zmq_addrs: Default::default(),
    });
    let input = json!({
        "model": "test",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
                {"type": "image_url", "image_url": {"url": "http://example.test/c.png"}},
            ],
        }],
    });
    let started = Instant::now();
    let error = stage
        .prepare(&Client::new(), input, "pd", None, None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::BAD_GATEWAY);
    assert_eq!(error.1, "Duplicate encoder item index");
    assert!(started.elapsed() < Duration::from_secs(2));
    let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
        while !gate.cancelled.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(became_cancelled.is_ok());
    slow_server.abort();
    duplicate_server.abort();
}

#[tokio::test]
async fn malformed_matched_metadata_cancels_a_blocked_sibling() {
    // Two singleton image groups. The fast encoder's only report is the
    // match, and its metadata is not a numeric array. The sibling is
    // already inside its handler, so the 502 must cancel it.
    let gate = CancelGate::new();
    let slow = Router::new()
        .route("/v1/chat/completions", post(slow_encode))
        .with_state(gate.clone());
    let malformed = Router::new()
        .route("/v1/chat/completions", post(malformed_metadata_encode))
        .with_state(gate.clone());
    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let malformed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
    let malformed_url = format!("http://{}", malformed_listener.local_addr().unwrap());
    let slow_server = tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
    let malformed_server =
        tokio::spawn(async move { axum::serve(malformed_listener, malformed).await.unwrap() });
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![malformed_url, slow_url],
        consumer_zmq_addrs: Default::default(),
    });
    let input = json!({
        "model": "test",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
            ],
        }],
    });
    let started = Instant::now();
    let error = stage
        .prepare(&Client::new(), input, "pd", None, None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::BAD_GATEWAY);
    assert_eq!(error.1, "Encoder metadata must contain numeric arrays");
    assert!(started.elapsed() < Duration::from_secs(2));
    let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
        while !gate.cancelled.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(became_cancelled.is_ok());
    slow_server.abort();
    malformed_server.abort();
}

#[tokio::test]
async fn unused_metadata_does_not_reject_a_matched_group() {
    let (stage, _, server) = mock("unused-bad").await;
    let (body, _) = stage
        .prepare(&Client::new(), request(), "pd", None, None)
        .await
        .unwrap();
    let content = &body["messages"][0]["content"];
    assert_eq!(
        content[0]["image_embeds"]["image_grid_thw"],
        json!([1, 2, 3])
    );
    assert_eq!(
        content[2]["image_embeds"]["image_grid_thw"],
        json!([1, 2, 3])
    );
    server.abort();
}

struct CancelGate {
    cancelled: AtomicBool,
    started: tokio::sync::Notify,
}

impl CancelGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cancelled: AtomicBool::new(false),
            started: tokio::sync::Notify::new(),
        })
    }
}

struct CancelOnDrop(Arc<CancelGate>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
    }
}

async fn slow_encode(State(gate): State<Arc<CancelGate>>) -> StatusCode {
    let _mark = CancelOnDrop(gate.clone());
    gate.started.notify_one();
    tokio::time::sleep(Duration::from_secs(30)).await;
    StatusCode::OK
}

async fn fail_encode(State(gate): State<Arc<CancelGate>>) -> StatusCode {
    gate.started.notified().await;
    StatusCode::SERVICE_UNAVAILABLE
}

async fn duplicate_index_encode(State(gate): State<Arc<CancelGate>>) -> Json<Value> {
    gate.started.notified().await;
    Json(json!({
        "ec_transfer_params": {
            "engine-dup": {
                "metadata": {"image_grid_thw": [[1, 2, 3]]},
                "item_indices": [0, 0],
            }
        }
    }))
}

async fn malformed_metadata_encode(State(gate): State<Arc<CancelGate>>) -> Json<Value> {
    gate.started.notified().await;
    Json(json!({
        "ec_transfer_params": {
            "matched": {
                "metadata": {"image_grid_thw": "not-an-array"},
            }
        }
    }))
}

#[tokio::test]
async fn existing_embeds_bypass_encoders() {
    let (stage, seen, server) = mock("normal").await;
    let input = json!({
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image_embeds",
                "image_embeds": {"image_grid_thw": [1, 2, 3]},
                "uuid": "known",
            }],
        }],
    });
    let (body, _) = stage
        .prepare(&Client::new(), input.clone(), "pd", None, None)
        .await
        .unwrap();
    assert_eq!(input, body);
    assert!(seen.lock().unwrap().is_empty());
    server.abort();
}

#[tokio::test]
async fn abandoned_pushes_cancel_all_consumer_shards() {
    for mode in [
        "normal",
        "empty",
        "mixed",
        "invalid",
        "fail",
        "cancel_error",
    ] {
        let (mut stage, seen, server) = mock(mode).await;
        let (send_address, recv_address) = tokio::sync::oneshot::channel();
        let control = tokio::task::spawn_blocking(move || {
            let context = zmq::Context::new();
            let sockets = [0, 1].map(|_| {
                let socket = context.socket(zmq::REP).unwrap();
                socket.set_rcvtimeo(5000).unwrap();
                socket.set_sndtimeo(5000).unwrap();
                socket.set_linger(0).unwrap();
                socket.bind("tcp://127.0.0.1:*").unwrap();
                socket
            });
            let addresses = sockets
                .each_ref()
                .map(|s| s.get_last_endpoint().unwrap().unwrap());
            let ports = addresses
                .each_ref()
                .map(|a| a.rsplit_once(':').unwrap().1.parse::<u16>().unwrap());
            send_address.send(addresses[0].clone()).unwrap();
            let discovery: Value =
                serde_json::from_slice(&sockets[0].recv_bytes(0).unwrap()).unwrap();
            assert_eq!(discovery, json!({"op": "peers"}));
            sockets[0]
                .send(
                    json!({"ok": true, "result": {"ports": ports}})
                        .to_string()
                        .as_bytes(),
                    0,
                )
                .unwrap();
            let mut cancelled = [Vec::new(), Vec::new()];
            // "mixed" leaves the unreported item's transfer abandoned while
            // the reported one is disarmed below.
            let expected = if mode == "mixed" { 1 } else { 2 };
            for (rank, socket) in sockets.iter().enumerate() {
                for _ in 0..expected {
                    let message: Value =
                        serde_json::from_slice(&socket.recv_bytes(0).unwrap()).unwrap();
                    cancelled[rank].push(message);
                    let response = if mode == "cancel_error" && rank == 0 {
                        json!({"ok": false, "error": "injected failure"})
                    } else {
                        json!({"ok": true, "result": {"cancelled": true}})
                    };
                    socket.send(response.to_string().as_bytes(), 0).unwrap();
                }
            }
            cancelled
        });
        let address = recv_address.await.unwrap();
        stage
            .config
            .consumer_zmq_addrs
            .insert("selected-pd".into(), address.clone());
        let result = stage
            .prepare(&Client::new(), request(), "selected-pd", None, None)
            .await;
        let ids: Vec<Value> = seen
            .lock()
            .unwrap()
            .iter()
            .flat_map(|r| {
                assert_eq!(r["ec_transfer_params"]["consumer_zmq"], address);
                r["ec_transfer_params"]["ec_items"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|entry| entry["transfer_id"].clone())
                    .collect::<Vec<_>>()
            })
            .collect();
        if matches!(mode, "invalid" | "fail") {
            assert!(result.is_err());
        } else {
            let (_, mut pending) = result.unwrap();
            if mode == "mixed" {
                let pending = pending.as_mut().unwrap();
                assert_eq!(pending.transfer_ids.len(), 1);
                pending.disarm();
            }
            drop(pending);
        }
        let cancelled = control.await.unwrap();
        assert_eq!(cancelled[0], cancelled[1]);
        assert!(cancelled[0].iter().all(|r| r["op"] == "cancel"
            && r["abandon"] == true
            && ids.contains(&r["transfer_id"])));
        if mode == "mixed" {
            assert_eq!(cancelled[0][0]["transfer_id"], ids[0]);
        } else {
            assert_ne!(
                cancelled[0][0]["transfer_id"],
                cancelled[0][1]["transfer_id"]
            );
        }
        server.abort();
    }
}
