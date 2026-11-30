#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
    response::Response,
};
use common::{
    create_test_context,
    mock_vllm_rs::{HoldGate, MockVllmRs, MockVllmRsServer},
    test_app::create_test_app,
};
use serde_json::{json, Value};
use tokio::sync::Notify;
use tower::ServiceExt;
use vllm_router_rs::{
    backend::{control::KvEventSourcesResponse, pb},
    config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode},
    kv_index::{
        request_hash::BlockKeyGenerator,
        wire::{BlockRemoved, ExternalBlockHash},
        AllBlocksCleared, BlockStored, KVEvent,
    },
    policies::PolicyFactory,
    protocols::spec::ChatCompletionRequest,
    routers::{http::router::Router, http::vllm_pd_router::VllmPDRouter, RouterTrait},
    server::AppContext,
};

const TOPIC: &str = "kv-events";
const REPLAY_END: i64 = -1;
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct ReplayState {
    frames: BTreeMap<u64, Vec<u8>>,
    served: usize,
}

struct EventWorker {
    url: String,
    server: MockVllmRsServer,
    publisher: zmq::Socket,
    replay_state: Arc<Mutex<ReplayState>>,
    replay_notify: Arc<Notify>,
    replay_stop: Arc<AtomicBool>,
    replay_thread: Option<std::thread::JoinHandle<()>>,
}

fn bind_zmq(ctx: &zmq::Context, kind: zmq::SocketType) -> (zmq::Socket, String) {
    let sock = ctx.socket(kind).unwrap();
    sock.set_linger(0).unwrap();
    if kind == zmq::XPUB {
        sock.set_xpub_verbose(true).unwrap();
    }
    sock.bind("tcp://127.0.0.1:*").unwrap();
    let ep = sock.get_last_endpoint().unwrap().unwrap();
    (sock, ep)
}

impl EventWorker {
    async fn spawn(instance: &str) -> Self {
        Self::spawn_with_delay(instance, Duration::ZERO).await
    }

    async fn spawn_with_delay(instance: &str, reply_delay: Duration) -> Self {
        let context = zmq::Context::new();
        let (publisher, endpoint) = bind_zmq(&context, zmq::XPUB);
        let (replay, replay_endpoint) = bind_zmq(&context, zmq::ROUTER);

        let replay_state = Arc::new(Mutex::new(ReplayState::default()));
        let replay_notify = Arc::new(Notify::new());
        let replay_stop = Arc::new(AtomicBool::new(false));
        let (state_bg, notify_bg, stop_bg) = (
            Arc::clone(&replay_state),
            Arc::clone(&replay_notify),
            Arc::clone(&replay_stop),
        );
        let replay_thread = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                if replay.poll(zmq::POLLIN, 10).unwrap_or(0) == 0 {
                    continue;
                }
                while let Ok(frames) = replay.recv_multipart(zmq::DONTWAIT) {
                    if frames.len() < 3 || frames[2].len() != 8 {
                        continue;
                    }
                    let id = frames[0].as_slice();
                    let mut cur = u64::from_be_bytes(frames[2].as_slice().try_into().unwrap());
                    let mut guard = state_bg.lock().unwrap();
                    while let Some(p) = guard.frames.get(&cur) {
                        let seq = (cur as i64).to_be_bytes();
                        let _ = replay.send_multipart([id, b"", TOPIC.as_bytes(), &seq, p], 0);
                        cur += 1;
                    }
                    let end = REPLAY_END.to_be_bytes();
                    let _ = replay.send_multipart([id, b"", b"", &end, b""], 0);
                    guard.served += 1;
                    drop(guard);
                    notify_bg.notify_waiters();
                }
            }
        });

        let src = pb::KvEventSource {
            transport: "zmq".into(),
            endpoint,
            replay_endpoint,
            topic: TOPIC.into(),
            data_parallel_rank: Some(0),
            encoding: "msgpack".into(),
            schema_version: 1,
            hwm: 1000,
            ..Default::default()
        };
        let state = MockVllmRs {
            reply_text: instance.into(),
            instance_id: instance.into(),
            model_id: "test-model".into(),
            kv_block_size: 4,
            data_parallel_size: Some(1),
            reply_delay,
            ..Default::default()
        };
        let sources = KvEventSourcesResponse {
            sources: vec![src],
            kv_routing_capabilities: None,
        };
        let server = MockVllmRsServer::spawn_with_control(state, Some(sources)).await;
        Self {
            url: server.grpc_url.clone(),
            server,
            publisher,
            replay_state,
            replay_notify,
            replay_stop,
            replay_thread: Some(replay_thread),
        }
    }

    fn record_batch(&self, seq: u64, events: &[KVEvent]) -> Vec<u8> {
        let payload = rmp_serde::to_vec_named(&(0.0_f64, events, 0_u32)).unwrap();
        self.replay_state
            .lock()
            .unwrap()
            .frames
            .insert(seq, payload.clone());
        payload
    }

    fn record(&self, seq: u64, event: KVEvent) {
        self.record_batch(seq, &[event]);
    }

    fn drop_from_replay(&self, seq: u64) {
        self.replay_state.lock().unwrap().frames.remove(&seq);
    }

    fn publish_batch(&self, seq: u64, events: &[KVEvent]) {
        let payload = self.record_batch(seq, events);
        let seq_bytes = (seq as i64).to_be_bytes();
        self.publisher
            .send_multipart([TOPIC.as_bytes(), &seq_bytes, &payload], 0)
            .unwrap();
    }

    fn publish(&self, seq: u64, event: KVEvent) {
        self.publish_batch(seq, &[event]);
    }

    async fn wait_for_subscription(&self) {
        wait_until(|| match self.publisher.recv_bytes(zmq::DONTWAIT) {
            Ok(msg) => msg.first() == Some(&1),
            Err(zmq::Error::EAGAIN) => false,
            Err(err) => panic!("publisher failed: {err}"),
        })
        .await;
    }

    async fn wait_for_bootstrap(&self, handoff_seq: u64) {
        self.wait_for_subscription().await;
        tokio::time::timeout(TEST_TIMEOUT, async {
            loop {
                let notified = self.replay_notify.notified();
                if self.replay_state.lock().unwrap().served >= 2 {
                    break;
                }
                notified.await;
            }
        })
        .await
        .unwrap();
        self.publish_batch(handoff_seq, &[]);
    }
}

impl Drop for EventWorker {
    fn drop(&mut self) {
        self.replay_stop.store(true, Ordering::Release);
        if let Some(handle) = self.replay_thread.take() {
            let _ = handle.join();
        }
    }
}

async fn wait_until(mut cond: impl FnMut() -> bool) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while !cond() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
}

fn block_hashes(tokens: &[u32]) -> Vec<ExternalBlockHash> {
    BlockKeyGenerator::from_seed(4, "vllm-none-hash")
        .generate_block_keys(tokens)
        .into_iter()
        .map(|h| ExternalBlockHash::Bytes(h.to_vec()))
        .collect()
}

fn block_stored(tokens: &[u32]) -> KVEvent {
    KVEvent::BlockStored(BlockStored {
        block_hashes: block_hashes(tokens),
        parent_block_hash: None,
        token_ids: tokens.to_vec(),
        block_size: 4,
        medium: Some("GPU".into()),
        extra_keys: None,
        lora_id: None,
        lora_name: None,
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".into()),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        lookahead_token_ids: None,
    })
}

fn block_removed(tokens: &[u32]) -> KVEvent {
    KVEvent::BlockRemoved(BlockRemoved {
        block_hashes: block_hashes(tokens),
        medium: Some("GPU".into()),
        group_idx: Some(0),
        locality: None,
        ownership: None,
    })
}

fn smetric_cfg(json_str: &str) -> PolicyConfig {
    PolicyConfig::SMetric {
        config: serde_json::from_str(json_str).unwrap(),
        static_kv_event_sources: Default::default(),
    }
}

async fn start_grpc_router(
    urls: Vec<String>,
    policy: PolicyConfig,
    pinned_tokens: Vec<u32>,
) -> (axum::Router, Arc<Router>, Arc<AppContext>) {
    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: urls.clone(),
        },
        policy,
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    };
    let ctx = create_test_context(config.clone());
    let router = Arc::new(Router::new(urls, &ctx).await.unwrap());
    router.pin_test_token_ids(pinned_tokens);
    let app = create_test_app(router.clone(), reqwest::Client::new(), &config);
    (app, router, ctx)
}

fn chat_json(messages: Value, stream: bool) -> Value {
    json!({"model": "test-model", "messages": messages, "max_tokens": 2, "stream": stream})
}

async fn post_chat(app: &axum::Router, turn: Option<&str>, body: Value) -> Response {
    let mut b = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    if let Some(t) = turn {
        b = b.header("x-session-turn", t);
    }
    app.clone()
        .oneshot(b.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
}

async fn body_text(resp: Response) -> String {
    assert_eq!(resp.status(), StatusCode::OK);
    String::from_utf8_lossy(&to_bytes(resp.into_body(), 1 << 20).await.unwrap()).into_owned()
}

async fn chat_content(app: &axum::Router, turn: Option<&str>, body: Value) -> String {
    let v: Value =
        serde_json::from_str(&body_text(post_chat(app, turn, body).await).await).unwrap();
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned()
}

async fn selected_worker(app: &axum::Router) -> String {
    let msgs = json!([
        {"role": "user", "content": "same history"},
        {"role": "assistant", "content": "previous output"},
        {"role": "user", "content": "next turn"}
    ]);
    chat_content(app, None, chat_json(msgs, false)).await
}

async fn wait_for_target(app: &axum::Router, expected: &str) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while selected_worker(app).await != expected {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn smetric_grpc_placement_tracks_events_gaps_and_worker_removal() {
    let cfg = json!({"ttft_slo_secs": 10, "attention_crossover_tokens": 0, "prefill_rate": 1000000, "eviction_interval_secs": 0});
    let standalone: PolicyConfig =
        serde_json::from_value(json!({"type": "smetric", "config": cfg})).unwrap();
    let alias: PolicyConfig =
        serde_json::from_value(json!({"type": "kv_aware", "smetric": cfg})).unwrap();
    assert_eq!(
        serde_json::to_value(&standalone).unwrap(),
        serde_json::to_value(&alias).unwrap()
    );

    let (cold, hot) = (
        EventWorker::spawn("cold").await,
        EventWorker::spawn("hot").await,
    );
    let prefix = [1, 2, 3, 4, 5, 6, 7, 8];
    let stored = block_stored(&prefix);
    cold.record(0, block_stored(&[90, 91, 92, 93]));
    cold.record(1, KVEvent::AllBlocksCleared(AllBlocksCleared {}));
    hot.record(0, stored.clone());

    let urls = vec![cold.url.clone(), hot.url.clone()];
    let (app, router, ctx) = start_grpc_router(urls, standalone, (1..=9).collect()).await;
    cold.wait_for_bootstrap(2).await;
    hot.wait_for_bootstrap(1).await;

    let hot_worker = ctx.worker_registry.get_by_url(&hot.url).unwrap();
    for _ in 0..20 {
        hot_worker.increment_load();
    }

    wait_for_target(&app, "hot").await;
    hot.publish(2, block_removed(&prefix));
    wait_for_target(&app, "cold").await;
    hot.publish(3, stored.clone());
    wait_for_target(&app, "hot").await;
    hot.publish(4, KVEvent::AllBlocksCleared(AllBlocksCleared {}));
    wait_for_target(&app, "cold").await;

    hot.record(5, stored.clone());
    hot.publish(6, block_stored(&[30, 31, 32, 33]));
    wait_for_target(&app, "hot").await;

    hot.drop_from_replay(7);
    hot.publish(8, block_stored(&[20, 21, 22, 23]));
    wait_for_target(&app, "cold").await;
    hot.wait_for_subscription().await;
    hot.publish(9, stored);
    wait_for_target(&app, "hot").await;

    router.remove_worker(&hot.url);
    assert!(ctx.worker_registry.get_by_url(&hot.url).is_none());
    assert_eq!(
        (selected_worker(&app).await.as_str(), hot_worker.load()),
        ("cold", 20)
    );
    for w in [&cold, &hot] {
        for req in w.server.captured() {
            assert_eq!(
                (req.token_ids, req.had_text_prompt),
                ((1..=9).collect(), false)
            );
        }
    }
    for _ in 0..20 {
        hot_worker.decrement_load();
    }
}

#[tokio::test]
async fn smetric_grpc_cold_worker_is_ready_and_calibrates_ttft_rate() {
    let cold = EventWorker::spawn_with_delay("cold", Duration::from_millis(12)).await;
    let backup = EventWorker::spawn("backup").await;
    for w in [&cold, &backup] {
        w.record(0, block_stored(&[90, 91, 92, 93]));
        w.record(1, KVEvent::AllBlocksCleared(AllBlocksCleared {}));
    }
    let policy = smetric_cfg(
        r#"{"ttft_slo_secs": 0.001, "attention_crossover_tokens": 0, "eviction_interval_secs": 0}"#,
    );
    let urls = vec![cold.url.clone(), backup.url.clone()];
    let (app, _router, ctx) = start_grpc_router(urls, policy, (1..=9).collect()).await;
    cold.wait_for_bootstrap(2).await;
    backup.wait_for_bootstrap(2).await;

    let backup_worker = ctx.worker_registry.get_by_url(&backup.url).unwrap();
    backup_worker.set_healthy(false);
    let sample = chat_json(
        json!([{"role": "user", "content": "cold miss sample"}]),
        true,
    );
    for _ in 0..8 {
        let _ = body_text(post_chat(&app, None, sample.clone()).await).await;
    }

    backup_worker.set_healthy(true);
    for _ in 0..5 {
        backup_worker.increment_load();
    }
    assert_eq!(selected_worker(&app).await, "backup");
    for _ in 0..5 {
        backup_worker.decrement_load();
    }
}

#[tokio::test]
async fn smetric_grpc_aborted_finish_pre_eof_first_output_and_disconnect_clean_up() {
    let (prefill_gate, finish_gate) = (HoldGate::new(3), HoldGate::hold_once());
    let w0 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_text: "w0".into(),
        model_id: "test-model".into(),
        frames: Some(vec![("w0".into(), vec![7]), ("-eof".into(), vec![8])]),
        hold: Some(prefill_gate.clone()),
        hold_finish: Some(finish_gate.clone()),
        ..Default::default()
    })
    .await;
    let w1 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_text: "w1".into(),
        model_id: "test-model".into(),
        ..Default::default()
    })
    .await;

    let policy = || {
        smetric_cfg(
            r#"{"ttft_slo_secs": 100, "attention_crossover_tokens": 0, "prefill_rate": 1, "eviction_interval_secs": 0}"#,
        )
    };
    let urls = vec![w0.grpc_url.clone(), w1.grpc_url.clone()];
    let (app, _router, ctx) = start_grpc_router(urls, policy(), (1..=90).collect()).await;
    let w0_worker = ctx.worker_registry.get_by_url(&w0.grpc_url).unwrap();
    let w1_worker = ctx.worker_registry.get_by_url(&w1.grpc_url).unwrap();

    // 1. `FinishReason::Aborted` does not commit prefix affinity or leak load.
    w1_worker.set_healthy(false);
    w0.state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);
    let aborted_hist = "aborted history must never stick ".repeat(8);
    let aborted = post_chat(
        &app,
        Some("1"),
        chat_json(json!([{"role": "user", "content": aborted_hist}]), true),
    )
    .await;
    assert!(body_text(aborted)
        .await
        .contains("\"finish_reason\":\"abort\""));
    wait_until(|| w0_worker.load() == 0).await;

    w1_worker.set_healthy(true);
    w0_worker.increment_load();
    let cont = json!([{"role": "user", "content": aborted_hist}, {"role": "assistant", "content": "p"}, {"role": "user", "content": "next"}]);
    assert_eq!(
        chat_content(&app, Some("2"), chat_json(cont, false)).await,
        "w1"
    );
    w0_worker.decrement_load();

    // 2. Multi-chunk held stream: frame 0 releases 90-token prefill load BEFORE stream EOF
    //    and BEFORE `held` body is polled, while `w0_worker.load()` stays 1 until EOF.
    w1_worker.set_healthy(false);
    let shared = "s".repeat(300);
    let held = post_chat(
        &app,
        Some("1"),
        chat_json(json!([{"role": "user", "content": shared}]), true),
    )
    .await;
    assert_eq!(held.status(), StatusCode::OK);
    w1.state
        .aborted_finishes_remaining
        .store(usize::MAX, Ordering::Relaxed);
    w1_worker.set_healthy(true);
    let probe = chat_json(
        json!([{"role": "user", "content": shared}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "f".repeat(120)}]),
        true,
    );
    let deadline = tokio::time::Instant::now() + TEST_TIMEOUT;
    loop {
        if body_text(post_chat(&app, Some("2"), probe.clone()).await)
            .await
            .contains("-eof")
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "pre-EOF first output did not release prefill"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(w0_worker.load(), 1);
    finish_gate.release();
    let held_text = body_text(held).await;
    assert!(held_text.contains("w0") && held_text.contains("-eof"));
    wait_until(|| w0_worker.load() == 0).await;

    // 3. Mid-prefill client disconnect (`seen = 3 >= hold_after = 3`) cleans up worker load.
    w1_worker.set_healthy(false);
    let app_bg = app.clone();
    let inflight = tokio::spawn(async move {
        post_chat(
            &app_bg,
            None,
            chat_json(json!([{"role": "user", "content": "held"}]), true),
        )
        .await
    });
    wait_until(|| w0.captured().len() >= 4).await;
    assert_eq!(w0_worker.load(), 1);
    inflight.abort();
    let _ = inflight.await;
    prefill_gate.release();
    wait_until(|| w0_worker.load() == 0).await;

    // 4. Disaggregated gRPC P/D (`VllmPDRouter`) mid-prefill disconnect & `FinishReason::Aborted`.
    let pd_gate = HoldGate::hold_all();
    let kvt = json!({"do_remote_prefill": true, "do_remote_decode": false, "remote_engine_id": "p0", "remote_block_ids": [[1, 2]], "remote_host": "prefill", "remote_port": 5600, "tp_size": 1});
    let p0 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_text: "p0".into(),
        model_id: "test-model".into(),
        hold: Some(pd_gate.clone()),
        finish_kv_transfer_params: Some(kvt),
        ..Default::default()
    })
    .await;
    let d0 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_text: "d0".into(),
        model_id: "test-model".into(),
        ..Default::default()
    })
    .await;

    let (pd_prefills, pd_decodes) = (vec![(p0.grpc_url.clone(), None)], vec![d0.grpc_url.clone()]);
    let pd_policy = policy();
    let pd_config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: pd_prefills.clone(),
            decode_urls: pd_decodes.clone(),
            prefill_policy: Some(pd_policy.clone()),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        kv_connector: KvConnector::Nixl,
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        ..RouterConfig::default()
    };
    let pd_ctx = create_test_context(pd_config);
    let aff = pd_ctx.policy_registry.kv_affinity_table();
    pd_ctx
        .policy_registry
        .set_prefill_policy(PolicyFactory::create_from_config(&pd_policy, Some(&aff)));
    pd_ctx
        .policy_registry
        .set_decode_policy(PolicyFactory::create_from_config(
            &PolicyConfig::RoundRobin,
            Some(&aff),
        ));
    let pd_router = Arc::new(
        VllmPDRouter::new(pd_prefills, pd_decodes, None, &pd_ctx)
            .await
            .unwrap(),
    );
    pd_router.pin_test_token_ids((1..=12).collect());
    let p0_worker = pd_ctx.worker_registry.get_by_url(&p0.grpc_url).unwrap();
    let d0_worker = pd_ctx.worker_registry.get_by_url(&d0.grpc_url).unwrap();

    let chat_req: ChatCompletionRequest =
        serde_json::from_value(chat_json(json!([{"role": "user", "content": "dc"}]), true))
            .unwrap();
    let pd_bg = Arc::clone(&pd_router);
    let pd_inflight = tokio::spawn(async move { pd_bg.route_chat(None, &chat_req, None).await });
    wait_until(|| !p0.captured().is_empty()).await;
    assert_eq!(p0_worker.load(), 1);
    let req_id = p0.captured()[0].request_id.clone();

    pd_inflight.abort();
    let _ = pd_inflight.await;
    pd_gate.release();
    wait_until(|| p0.aborts().contains(&req_id) && p0_worker.load() == 0 && d0_worker.load() == 0)
        .await;

    p0.state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);
    let aborted_pd: ChatCompletionRequest = serde_json::from_value(chat_json(
        json!([{"role": "user", "content": "abort"}]),
        true,
    ))
    .unwrap();
    assert_eq!(
        pd_router.route_chat(None, &aborted_pd, None).await.status(),
        StatusCode::BAD_GATEWAY
    );
    assert_eq!((p0_worker.load(), d0_worker.load()), (0, 0));
}
