#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;
#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

use std::{
    collections::HashMap,
    future::ready,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    extract::{Json, State},
    http::{Method, Request, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router as AxumRouter,
};
use common::{
    create_test_context,
    mock_vllm_rs::{MockVllmRs, MockVllmRsServer},
    test_app::{create_test_app, create_test_app_with_context},
};
use futures_util::{stream, StreamExt};
use kv_fixture::KvPublisher;
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::Notify};
use tower::ServiceExt;
use vllm_router_rs::{
    config::{
        ConfigValidator, KvConnector, PdKvEventSources, PolicyConfig, RouterConfig, RoutingMode,
    },
    policies::PolicyFactory,
    protocols::spec::{ChatCompletionRequest, CompletionRequest},
    routers::{
        http::{router::Router, vllm_pd_router::VllmPDRouter},
        RouterFactory, RouterTrait,
    },
    server::AppContext,
};

#[derive(Clone)]
struct BackendState {
    id: String,
    pd_push: Option<bool>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    stop_ms: Arc<AtomicU64>,
}

struct Backend {
    url: String,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    stop_ms: Arc<AtomicU64>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn sse(body: Body) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(body)
        .unwrap()
}

async fn backend_reply(
    State(st): State<BackendState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let is_chat = uri.path() == "/v1/chat/completions";
    let is_echo = body.get("echo").and_then(Value::as_bool) == Some(true)
        || body.pointer("/extra_body/echo") == Some(&json!(true));
    if let Some(ms) = body.get("delay_ms").and_then(Value::as_u64) {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    if body.get("fail").and_then(Value::as_bool) == Some(true) {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    if let Some(push) = st.pd_push {
        if let Some(ms) = body.get("prefill_delay_ms").and_then(Value::as_u64) {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        }
        if let Some(bad) = body.get("bad_receipt").and_then(Value::as_str) {
            let payload = match bad {
                "null" => Value::Null,
                "err" => json!({"error": {"message": "aborted"}}),
                _ => json!({"object": "error", "message": "aborted"}),
            };
            return Json(payload).into_response();
        }
        if body.get("hold_prefill").and_then(Value::as_bool) == Some(true) {
            hold_gate(&st).await;
        }
        let mut kvt = json!({"remote_engine_id": st.id, "do_remote_prefill": true});
        if push {
            (kvt["remote_host"], kvt["remote_port"], kvt["transfer_mode"]) =
                (json!("127.0.0.1"), json!(9100), json!("push"));
        }
        return Json(json!({"kv_transfer_params": kvt, "usage": {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21}})).into_response();
    }
    if let Some(kind) = body.get("sse_error").and_then(Value::as_str) {
        let err = if kind == "event" {
            "event: error\ndata: {\"message\":\"prefill failed\"}\n\n"
        } else {
            "data: {\"object\":\"error\",\"message\":\"prefill failed\"}\n\n"
        };
        return sse(Body::from(format!(
            "data: {{\"choices\":[{{\"index\":0,\"text\":\"echoed prompt\"}}]}}\n\n{err}"
        )));
    }
    if body.get("hold").and_then(Value::as_bool) == Some(true) {
        if body.get("silent").and_then(Value::as_bool) == Some(true) {
            return sse(Body::from_stream(stream::pending::<
                Result<bytes::Bytes, std::io::Error>,
            >()));
        }
        let first: &'static [u8] = if !is_chat && is_echo {
            b"data: {\"choices\":[{\"index\":0,\"text\":\"echoed prompt\"}]}\n\n"
        } else if is_chat {
            b"data: {\"choices\":[{\"delta\":{\"content\":\"token\"}}]}\n\n"
        } else {
            b"data: {\"choices\":[{\"text\":\"token\"}]}\n\n"
        };
        let held = stream::once(ready(Ok::<_, std::io::Error>(bytes::Bytes::from_static(
            first,
        ))))
        .chain(stream::pending());
        return sse(Body::from_stream(held));
    }
    let id = body
        .pointer("/kv_transfer_params/remote_engine_id")
        .and_then(Value::as_str)
        .unwrap_or(&st.id);
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        let (obj, choice) = if is_chat {
            (
                "chat.completion.chunk",
                json!({"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}),
            )
        } else {
            (
                "text_completion",
                json!({"index": 0, "text": "done", "finish_reason": "stop"}),
            )
        };
        return sse(Body::from(format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"id": id, "object": obj, "choices": [choice]})
        )));
    }
    let (obj, choice) = if is_chat {
        (
            "chat.completion",
            json!({"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}),
        )
    } else {
        (
            "text_completion",
            json!({"index": 0, "text": "done", "finish_reason": "stop"}),
        )
    };
    Json(json!({
        "id": id, "object": obj, "created": 1, "model": "test-model", "choices": [choice],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    }))
    .into_response()
}

async fn hold_gate(st: &BackendState) {
    let release = st.release.notified();
    tokio::pin!(release);
    release.as_mut().enable();
    st.entered.notify_waiters();
    release.await;
}

async fn stop_profile(State(st): State<BackendState>) -> StatusCode {
    match st
        .stop_ms
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |ms| {
            Some(if ms == u64::MAX { 0 } else { ms })
        }) {
        Ok(u64::MAX) => hold_gate(&st).await,
        Ok(ms) if ms > 0 => tokio::time::sleep(Duration::from_millis(ms)).await,
        _ => {}
    }
    StatusCode::OK
}

async fn spawn_backend(id: &str, pd_push: Option<bool>) -> Backend {
    let (entered, release, stop_ms) = (
        Arc::new(Notify::new()),
        Arc::new(Notify::new()),
        Arc::new(AtomicU64::new(0)),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let st = BackendState {
        id: id.to_owned(),
        pd_push,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        stop_ms: Arc::clone(&stop_ms),
    };
    let app = AxumRouter::new()
        .route("/health", get(|| async { "ok" }))
        .route("/start_profile", post(|| async { StatusCode::OK }))
        .route("/stop_profile", post(stop_profile))
        .route("/v1/chat/completions", post(backend_reply))
        .route("/v1/completions", post(backend_reply))
        .route("/v1/messages", post(backend_reply))
        .with_state(st);
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Backend {
        url: format!("http://{addr}"),
        entered,
        release,
        stop_ms,
        task,
    }
}

fn smetric() -> PolicyConfig {
    smetric_cfg(include_str!("../../examples/configs/smetric.json"))
}

fn smetric_cfg(json_str: &str) -> PolicyConfig {
    PolicyConfig::SMetric {
        config: serde_json::from_str(json_str).unwrap(),
        static_kv_event_sources: Default::default(),
    }
}

async fn setup(policy: PolicyConfig) -> (AxumRouter, Arc<Router>, Arc<AppContext>, Vec<Backend>) {
    setup_with_program(policy, false).await
}

async fn setup_with_program(
    policy: PolicyConfig,
    program: bool,
) -> (AxumRouter, Arc<Router>, Arc<AppContext>, Vec<Backend>) {
    let workers = vec![
        spawn_backend("worker-0", None).await,
        spawn_backend("worker-1", None).await,
    ];
    let urls: Vec<_> = workers.iter().map(|w| w.url.clone()).collect();
    let config = RouterConfig {
        policy,
        program_scheduling: program
            .then(|| serde_json::from_value(json!({"binding_only": true})).unwrap()),
        mode: RoutingMode::Regular {
            worker_urls: urls.clone(),
        },
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    };
    let ctx = create_test_context(config.clone());
    let router = Arc::new(Router::new(urls, &ctx).await.unwrap());
    let app = create_test_app(router.clone(), reqwest::Client::new(), &config);
    (app, router, ctx, workers)
}

fn pd_config(
    prefill_urls: Vec<(String, Option<u16>)>,
    decode_urls: Vec<String>,
    prefill_policy: PolicyConfig,
    pd_kv_event_sources: HashMap<String, PdKvEventSources>,
) -> RouterConfig {
    let config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            prefill_policy: Some(prefill_policy),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        pd_kv_event_sources,
        kv_connector: KvConnector::Nixl,
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    };
    ConfigValidator::validate(&config).unwrap();
    config
}

async fn post_resp(app: &AxumRouter, route: &str, turn: &str, body: Value) -> Response {
    let req = Request::builder()
        .method("POST")
        .uri(route)
        .header("content-type", "application/json")
        .header("x-session-turn", turn)
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(req).await.unwrap()
}

async fn post_comp(app: &AxumRouter, turn: &str, body: Value) -> Response {
    post_resp(app, "/v1/completions", turn, body).await
}

async fn drain_ok(resp: Response) {
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
}

async fn post_id(app: &AxumRouter, route: &str, turn: &str, body: Value) -> String {
    let resp = post_resp(app, route, turn, body).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let val: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    val["id"].as_str().unwrap().to_owned()
}

async fn comp_id(app: &AxumRouter, turn: &str, prompt: impl AsRef<str>) -> String {
    post_id(
        app,
        "/v1/completions",
        turn,
        json!({"model": "test-model", "prompt": prompt.as_ref(), "max_tokens": 2}),
    )
    .await
}

async fn chat_id(app: &AxumRouter, turn: &str, model: &str, messages: Value) -> String {
    post_id(
        app,
        "/v1/chat/completions",
        turn,
        json!({"model": model, "messages": messages, "max_tokens": 4}),
    )
    .await
}

async fn wait_until_idle(ctx: &AppContext) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while ctx.worker_registry.get_all().iter().any(|w| w.load() != 0) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn forced_program_target_keeps_smetric_work_until_request_cleanup() {
    let policy = serde_json::from_value(json!({
        "type": "kv_aware",
        "smetric": {"ttft_slo_secs": 100, "attention_crossover_tokens": 0, "prefill_rate": 1, "eviction_interval_secs": 0}
    }))
    .unwrap();
    let (app, _router, ctx, workers) = setup_with_program(policy, true).await;
    let id = json!({"agentic_context": {"program_id": "pinned-smetric", "expected_resume": true}});
    let prefix = "history ".repeat(6);
    let first = post_id(
        &app,
        "/v1/completions",
        "1",
        json!({"model": "test-model", "prompt": prefix, "max_tokens": 1, "vllm_xargs": id}),
    )
    .await;
    let held = post_comp(&app, "1", json!({"model": "test-model", "prompt": "z".repeat(500), "stream": true, "hold": true, "silent": true, "vllm_xargs": id})).await;
    assert_eq!(held.status(), StatusCode::OK);
    assert_eq!(
        ctx.worker_registry
            .get_by_url(&workers[usize::from(first != "worker-0")].url)
            .unwrap()
            .load(),
        1
    );
    assert_ne!(comp_id(&app, "2", format!("{prefix}next")).await, first);
    drop(held);
    wait_until_idle(&ctx).await;
}

#[tokio::test]
async fn smetric_continuation_reuses_the_warmed_worker_and_ignores_5xx() {
    let PolicyConfig::SMetric { ref config, .. } = smetric() else {
        unreachable!()
    };
    let alias: PolicyConfig =
        serde_json::from_value(json!({"type": "kv_aware", "smetric": config})).unwrap();

    for policy in [smetric(), alias] {
        let (app, _router, ctx, workers) = setup(policy).await;
        let failed_prefix = "failed prefix never cached ".repeat(20);
        let failed = post_comp(
            &app,
            "1",
            json!({"model": "test-model", "prompt": failed_prefix, "max_tokens": 1, "fail": true}),
        )
        .await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        wait_until_idle(&ctx).await;

        let w0 = ctx.worker_registry.get_by_url(&workers[0].url).unwrap();
        w0.increment_load();
        assert_eq!(
            comp_id(&app, "2", format!("{failed_prefix}next")).await,
            "worker-1"
        );
        w0.decrement_load();

        let prefix = "shared conversation history ".repeat(20);
        let first = comp_id(&app, "1", &prefix).await;
        let warmed = ctx
            .worker_registry
            .get_by_url(&workers[usize::from(first != "worker-0")].url)
            .unwrap();
        warmed.increment_load();
        assert_eq!(
            comp_id(&app, "2", format!("{prefix}next turn")).await,
            first
        );
        assert_eq!(warmed.load(), 1);
        warmed.decrement_load();
        wait_until_idle(&ctx).await;
    }
}

#[tokio::test]
async fn smetric_chat_continuation_and_scoped_cross_route_isolation() {
    let (app, _router, ctx, workers) = setup(smetric()).await;
    let sys = "You are a helpful coding assistant with deep Rust expertise. ".repeat(6);
    let user1 = "Explain ownership, borrowing, and lifetimes in detail. ".repeat(4);
    let cont_msgs = json!([
        {"role": "system", "content": sys}, {"role": "user", "content": user1},
        {"role": "assistant", "content": "Ownership ensures single-owner memory safety."},
        {"role": "user", "content": "Now show an example with Pin."}
    ]);

    let turn1 = chat_id(
        &app,
        "1",
        "test-model",
        json!([{"role": "system", "content": sys}, {"role": "user", "content": user1}]),
    )
    .await;
    let chat_idx = usize::from(turn1 != "worker-0");
    let other_id = format!("worker-{}", 1 - chat_idx);
    let chat_warmed = ctx
        .worker_registry
        .get_by_url(&workers[chat_idx].url)
        .unwrap();
    chat_warmed.increment_load();

    assert_eq!(
        chat_id(&app, "2", "test-model", cont_msgs.clone()).await,
        turn1
    );

    let sys_line = serde_json::to_string(&json!({"role": "system", "content": sys})).unwrap();
    let user_line = serde_json::to_string(&json!({"role": "user", "content": user1})).unwrap();
    assert_eq!(
        comp_id(&app, "2", format!("{sys_line}\n{user_line}\ncontinuation")).await,
        other_id
    );
    assert_eq!(chat_id(&app, "2", "other-model", cont_msgs).await, other_id);
    chat_warmed.decrement_load();

    let comp_warmed = ctx
        .worker_registry
        .get_by_url(&workers[1 - chat_idx].url)
        .unwrap();
    comp_warmed.increment_load();
    let fresh = json!([{"role": "user", "content": "distinct chat ".repeat(12)}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]);
    assert_eq!(chat_id(&app, "2", "test-model", fresh).await, turn1);
    comp_warmed.decrement_load();
    wait_until_idle(&ctx).await;
}

#[tokio::test]
async fn smetric_echo_completions_release_load_and_skip_rate_sampling_on_typed_and_transparent() {
    let policy = smetric_cfg(
        r#"{"ttft_slo_secs": 0.001, "attention_crossover_tokens": 0, "eviction_interval_secs": 0}"#,
    );
    let (app, router, ctx, workers) = setup(policy).await;
    let w0 = ctx.worker_registry.get_by_url(&workers[0].url).unwrap();
    let w1 = ctx.worker_registry.get_by_url(&workers[1].url).unwrap();
    w1.set_healthy(false);

    // 1. Slow `echo: true` (top-level & `extra_body.echo`) across typed and transparent paths.
    for i in 0..8 {
        for stream in [true, false] {
            let mut body = json!({"model": "test-model", "prompt": format!("typed-echo-{i}-{}", "x".repeat(200)), "max_tokens": 1, "stream": stream, "delay_ms": 15});
            if i % 2 == 0 {
                body["echo"] = json!(true);
            } else {
                body["extra_body"] = json!({"echo": true});
            }
            drain_ok(post_comp(&app, "1", body).await).await;
        }
        let trans = json!({"model": "test-model", "prompt": format!("trans-echo-{i}-{}", "y".repeat(200)), "max_tokens": 1, "echo": true, "stream": true, "delay_ms": 15});
        drain_ok(
            router
                .route_transparent(None, "/v1/completions", &Method::POST, trans)
                .await,
        )
        .await;
    }
    wait_until_idle(&ctx).await;

    let shared = "shared echo-safe history ".repeat(40);
    assert_eq!(comp_id(&app, "1", &shared).await, "worker-0");

    // 2. Streaming `echo: true` ending with SSE error (`event: error` or `{"object":"error"}`)
    //    without `[DONE]` must NOT commit the prompt to `Tree`.
    let err_typed = "typed echo sse error prefix ".repeat(40);
    let err_trans = "transparent echo sse error prefix ".repeat(40);
    drain_ok(post_comp(&app, "1", json!({"model": "test-model", "prompt": err_typed, "max_tokens": 2, "echo": true, "stream": true, "sse_error": "event"})).await).await;
    let trans_err = json!({"model": "test-model", "prompt": err_trans, "max_tokens": 2, "echo": true, "stream": true, "sse_error": "object"});
    drain_ok(
        router
            .route_transparent(None, "/v1/completions", &Method::POST, trans_err)
            .await,
    )
    .await;
    wait_until_idle(&ctx).await;

    // 3. Held `echo: true` stream keeps `w0.load() == 1` and warm affinity on uncalibrated `w0`,
    //    while `prompt_logprobs` bypasses affinity and failed `echo` streams stay uncommitted.
    let held_echo1 = post_comp(&app, "1", json!({"model": "test-model", "prompt": format!("{shared}{}", "a".repeat(800)), "echo": true, "stream": true, "hold": true})).await;
    let mut held_s1 = held_echo1.into_body().into_data_stream();
    let chunk1 = held_s1.next().await.unwrap().unwrap();
    assert!(std::str::from_utf8(&chunk1)
        .unwrap()
        .contains("echoed prompt"));
    assert_eq!(w0.load(), 1);
    w1.set_healthy(true);
    assert_eq!(
        comp_id(&app, "2", format!("{shared}check-1")).await,
        "worker-0"
    );
    let logprobs = json!({"model": "test-model", "prompt": format!("{shared}lp"), "max_tokens": 1, "prompt_logprobs": 1});
    assert_eq!(
        post_id(&app, "/v1/completions", "2", logprobs).await,
        "worker-1"
    );
    assert_eq!(
        comp_id(&app, "2", format!("{err_typed}retry")).await,
        "worker-1"
    );
    assert_eq!(
        comp_id(&app, "2", format!("{err_trans}retry")).await,
        "worker-1"
    );
    drop(held_s1);
    wait_until_idle(&ctx).await;

    // 4. Positive control: 8 `echo: false` turns calibrate `worker-0`'s slow TTFT rate, migrating
    //    both a long continuation and a short continuation during a held `echo: true` prefill.
    w1.set_healthy(false);
    for i in 0..8 {
        let cal = json!({"model": "test-model", "prompt": format!("cal-{i}-{}", "c".repeat(200)), "max_tokens": 1, "echo": false, "stream": true, "delay_ms": 15});
        drain_ok(post_comp(&app, "1", cal).await).await;
    }
    w1.set_healthy(true);
    assert_eq!(
        comp_id(&app, "2", format!("{shared}{}", "m".repeat(400))).await,
        "worker-1"
    );
    wait_until_idle(&ctx).await;

    w1.set_healthy(false);
    let held_echo2 = post_comp(&app, "1", json!({"model": "test-model", "prompt": format!("{shared}{}", "h".repeat(4000)), "echo": true, "stream": true, "hold": true})).await;
    let mut held_s2 = held_echo2.into_body().into_data_stream();
    let _ = held_s2.next().await.unwrap().unwrap();
    assert_eq!(w0.load(), 1);
    w1.set_healthy(true);
    assert_eq!(comp_id(&app, "2", format!("{shared}s")).await, "worker-1");
    drop(held_s2);
    wait_until_idle(&ctx).await;
}

#[tokio::test]
async fn smetric_unsupported_input_uses_the_idle_worker() {
    let (app, _router, ctx, workers) = setup(smetric()).await;
    let total_load = || -> usize { ctx.worker_registry.get_all().iter().map(|w| w.load()).sum() };

    let silent_req = json!({"model": "test-model", "prompt": "pending", "stream": true, "hold": true, "silent": true});
    let silent = tokio::time::timeout(Duration::from_secs(5), post_comp(&app, "1", silent_req))
        .await
        .unwrap();
    assert_eq!((silent.status(), total_load()), (StatusCode::OK, 1));
    drop(silent);
    wait_until_idle(&ctx).await;

    let held = post_comp(
        &app,
        "1",
        json!({"model": "test-model", "prompt": "hold", "stream": true, "hold": true}),
    )
    .await;
    assert_eq!(held.status(), StatusCode::OK);
    let busy = workers
        .iter()
        .position(|w| ctx.worker_registry.get_by_url(&w.url).unwrap().load() == 1)
        .unwrap();
    let tok_res = post_id(
        &app,
        "/v1/completions",
        "2",
        json!({"model": "test-model", "prompt": [1, 2, 3], "max_tokens": 1}),
    )
    .await;
    assert_eq!(tok_res, format!("worker-{}", 1 - busy));
    drop(held);
    wait_until_idle(&ctx).await;
}

#[tokio::test]
async fn transparent_stream_load_tracking_is_policy_opt_in() {
    let ca = PolicyConfig::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.5,
        eviction_interval_secs: 120,
        max_tree_size: 67108864,
    };
    for (policy, expected_load) in [(ca, 1), (PolicyConfig::RoundRobin, 0), (smetric(), 1)] {
        let (app, _router, ctx, _workers) = setup(policy).await;
        let resp = post_resp(
            &app,
            "/v1/messages",
            "1",
            json!({"model": "test-model", "messages": [], "stream": true, "hold": true}),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let load: usize = ctx.worker_registry.get_all().iter().map(|w| w.load()).sum();
        assert_eq!(load, expected_load);
        drop(resp);
        wait_until_idle(&ctx).await;
    }
}

async fn setup_http_pd(
    push: bool,
    enable_profiling: bool,
    policy: PolicyConfig,
) -> (AxumRouter, Arc<AppContext>, [Backend; 2], Backend) {
    let prefills = [
        spawn_backend("p0", Some(push)).await,
        spawn_backend("p1", Some(push)).await,
    ];
    let decode = spawn_backend("decode", None).await;
    let mut config = pd_config(
        prefills.iter().map(|p| (p.url.clone(), None)).collect(),
        vec![decode.url.clone()],
        policy,
        HashMap::new(),
    );
    config.enable_profiling = enable_profiling;
    let ctx = create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> = Arc::from(RouterFactory::create_router(&ctx).await.unwrap());
    let app = create_test_app_with_context(router, Arc::clone(&ctx), &config);
    (app, ctx, prefills, decode)
}

async fn route_pd_while_held(
    app: &AxumRouter,
    ctx: &AppContext,
    prefills: &[Backend; 2],
    held_idx: usize,
    held_chars: usize,
    probe_prompt: String,
) -> String {
    let muted = ctx
        .worker_registry
        .get_by_url(&prefills[1 - held_idx].url)
        .unwrap();
    muted.set_healthy(false);
    let entered = prefills[held_idx].entered.notified();
    tokio::pin!(entered);
    entered.as_mut().enable();
    static HOLD_SEQ: AtomicU64 = AtomicU64::new(0);
    let hold_prompt = format!(
        "hold-{}-{}",
        HOLD_SEQ.fetch_add(1, Ordering::Relaxed),
        "h".repeat(held_chars)
    );
    let app_hold = app.clone();
    let held_task = tokio::spawn(async move {
        post_comp(&app_hold, "1", json!({"model": "test-model", "prompt": hold_prompt, "max_tokens": 2, "hold_prefill": true})).await
    });
    tokio::time::timeout(Duration::from_secs(10), entered)
        .await
        .unwrap();
    muted.set_healthy(true);

    let got = comp_id(app, "2", probe_prompt).await;
    prefills[held_idx].release.notify_one();
    assert_eq!(held_task.await.unwrap().status(), StatusCode::OK);
    tokio::time::timeout(Duration::from_secs(10), async {
        while ctx
            .worker_registry
            .get_prefill_workers()
            .iter()
            .any(|w| w.load() != 0)
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    got
}

#[tokio::test]
async fn smetric_http_pd_sequential_and_nixl_push_affinity_overflow_and_5xx() {
    for push in [false, true] {
        let policy = smetric_cfg(
            r#"{"ttft_slo_secs": 100, "attention_crossover_tokens": 0, "prefill_rate": 1, "eviction_interval_secs": 0}"#,
        );
        let (app, ctx, prefills, _decode) = setup_http_pd(push, false, policy).await;

        let p0 = ctx.worker_registry.get_by_url(&prefills[0].url).unwrap();
        let p1 = ctx.worker_registry.get_by_url(&prefills[1].url).unwrap();
        if push {
            for (mute, prompt) in [(&p1, "init-p0"), (&p0, "init-p1")] {
                mute.set_healthy(false);
                let _ = comp_id(&app, "1", prompt).await;
                mute.set_healthy(true);
            }
            wait_until_idle(&ctx).await;
        }

        p1.set_healthy(false);
        let failed_prefix = "pd stage1 failed prefix ".repeat(8);
        let failed = post_comp(
            &app,
            "1",
            json!({"model": "test-model", "prompt": failed_prefix, "max_tokens": 2, "fail": true}),
        )
        .await;
        assert_eq!(
            failed.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "push={push}"
        );
        p1.set_healthy(true);
        wait_until_idle(&ctx).await;
        assert_eq!(
            route_pd_while_held(
                &app,
                &ctx,
                &prefills,
                0,
                80,
                format!("{failed_prefix}retry")
            )
            .await,
            "p1"
        );

        let prefix = "disaggregated pd conversation prefix ".repeat(5);
        let turn1 = comp_id(&app, "1", &prefix).await;
        let warmed_idx = usize::from(turn1 != "p0");
        let other_id = if warmed_idx == 0 { "p1" } else { "p0" };
        assert_eq!(
            route_pd_while_held(&app, &ctx, &prefills, warmed_idx, 80, format!("{prefix}t2")).await,
            turn1
        );
        assert_eq!(
            route_pd_while_held(
                &app,
                &ctx,
                &prefills,
                warmed_idx,
                600,
                format!("{prefix}t3")
            )
            .await,
            other_id
        );
        wait_until_idle(&ctx).await;
    }
}

#[tokio::test]
async fn smetric_http_pd_validates_prefill_receipts_and_settles_before_stop_profile() {
    let policy = smetric_cfg(
        r#"{"ttft_slo_secs": 0.005, "attention_crossover_tokens": 0, "eviction_interval_secs": 0}"#,
    );
    let (app, ctx, prefills, _decode) = setup_http_pd(true, false, policy).await;
    let p0 = ctx.worker_registry.get_by_url(&prefills[0].url).unwrap();
    let p1 = ctx.worker_registry.get_by_url(&prefills[1].url).unwrap();
    let warm_p0 = "concurrent warm history ".repeat(20);
    for (mute, prompt) in [(&p1, warm_p0.as_str()), (&p0, "init-p1")] {
        mute.set_healthy(false);
        let _ = comp_id(&app, "1", prompt).await;
        mute.set_healthy(true);
    }
    p1.set_healthy(false);
    let bad_cases = [
        ("null receipt prefix ".repeat(10), "null"),
        ("error receipt prefix ".repeat(10), "err"),
        ("object error receipt prefix ".repeat(10), "obj"),
    ];
    for _ in 0..3 {
        for (prompt, bad) in &bad_cases {
            let body = json!({"model": "test-model", "prompt": prompt, "max_tokens": 2, "prefill_delay_ms": 15, "bad_receipt": bad});
            assert_eq!(post_id(&app, "/v1/completions", "1", body).await, "p0");
        }
    }
    p1.set_healthy(true);
    wait_until_idle(&ctx).await;
    for (prompt, _) in &bad_cases {
        assert_eq!(
            route_pd_while_held(&app, &ctx, &prefills, 0, 80, format!("{prompt}retry")).await,
            "p1"
        );
    }
    assert_eq!(
        comp_id(&app, "2", format!("{warm_p0}{}", "x".repeat(200))).await,
        "p0"
    );
    wait_until_idle(&ctx).await;

    let policy = smetric_cfg(
        r#"{"ttft_slo_secs": 0.06, "attention_crossover_tokens": 0, "eviction_interval_secs": 0}"#,
    );
    let (app, ctx, prefills, _decode) = setup_http_pd(false, true, policy).await;
    let p0 = ctx.worker_registry.get_by_url(&prefills[0].url).unwrap();
    let p1 = ctx.worker_registry.get_by_url(&prefills[1].url).unwrap();
    prefills[0].stop_ms.store(100, Ordering::Release);
    p1.set_healthy(false);
    let prof_prefix = "sequential profiled history ".repeat(20);
    assert_eq!(comp_id(&app, "1", &prof_prefix).await, "p0");
    for i in 1..8 {
        assert_eq!(
            comp_id(&app, "1", format!("prof-{i}-{}", "p".repeat(200))).await,
            "p0"
        );
    }
    prefills[0].stop_ms.store(0, Ordering::Release);
    p1.set_healthy(true);
    wait_until_idle(&ctx).await;
    assert_eq!(
        comp_id(&app, "2", format!("{prof_prefix}{}", "w".repeat(212))).await,
        "p0"
    );

    p1.set_healthy(false);
    prefills[0].stop_ms.store(u64::MAX, Ordering::Release);
    let stop_in = prefills[0].entered.notified();
    tokio::pin!(stop_in);
    stop_in.as_mut().enable();
    let gate_prefix = "gated stop_profile prefix ".repeat(20);
    let (app_gate, gp) = (app.clone(), gate_prefix.clone());
    let gated = tokio::spawn(async move { comp_id(&app_gate, "1", gp).await });
    tokio::time::timeout(Duration::from_secs(10), stop_in)
        .await
        .unwrap();
    assert_eq!(p0.load(), 0);
    p1.set_healthy(true);
    assert_eq!(
        route_pd_while_held(&app, &ctx, &prefills, 1, 80, "cold while stop held".into()).await,
        "p0"
    );
    for sfx in ["a", "b"] {
        assert_eq!(
            comp_id(&app, "2", format!("{gate_prefix}{sfx}")).await,
            "p0"
        );
    }
    assert!(!gated.is_finished());
    prefills[0].release.notify_one();
    assert_eq!(gated.await.unwrap(), "p0");
    wait_until_idle(&ctx).await;
}

#[tokio::test]
async fn smetric_grpc_pd_kv_events_and_token_id_completions() {
    let spawn_prefill = |id: &str| {
        let id = id.to_owned();
        async move {
            let kvt = json!({"do_remote_prefill": true, "do_remote_decode": false, "remote_engine_id": id, "remote_block_ids": [[7, 8]], "remote_host": "prefill", "remote_port": 5600, "tp_size": 1});
            MockVllmRsServer::spawn_with_state(MockVllmRs {
                instance_id: id,
                model_id: "mock-model".into(),
                kv_block_size: 16,
                data_parallel_size: Some(1),
                finish_kv_transfer_params: Some(kvt),
                ..Default::default()
            })
            .await
        }
    };

    for warm_index in [0, 1] {
        let prefills = [spawn_prefill("p0").await, spawn_prefill("p1").await];
        let publishers = [KvPublisher::bind(), KvPublisher::bind()];
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            model_id: "mock-model".into(),
            ..Default::default()
        })
        .await;

        let sources: HashMap<String, PdKvEventSources> = prefills
            .iter()
            .zip(&publishers)
            .map(|(p, pub_)| {
                let src = PdKvEventSources {
                    endpoints: vec![pub_.endpoint.clone()],
                    replay_endpoints: Some(vec![pub_.replay_endpoint.clone()]),
                    block_size: 16,
                    model: Some("mock-model".into()),
                    hybrid: Some(pub_.layout("mock-model", 16)),
                };
                (p.grpc_url.clone(), src)
            })
            .collect();

        let prefill_policy = smetric_cfg(
            r#"{"ttft_slo_secs": 10, "attention_crossover_tokens": 0, "prefill_rate": 1000000, "eviction_interval_secs": 0}"#,
        );
        let prefill_urls: Vec<_> = prefills
            .iter()
            .map(|p| (p.grpc_url.clone(), None))
            .collect();
        let decode_urls = vec![decode.grpc_url.clone()];
        let config = pd_config(
            prefill_urls.clone(),
            decode_urls.clone(),
            prefill_policy.clone(),
            sources,
        );
        let ctx = create_test_context(config);
        let aff = ctx.policy_registry.kv_affinity_table();
        ctx.policy_registry
            .set_prefill_policy(PolicyFactory::create_from_config(
                &prefill_policy,
                Some(&aff),
            ));
        ctx.policy_registry
            .set_decode_policy(PolicyFactory::create_from_config(
                &PolicyConfig::RoundRobin,
                Some(&aff),
            ));
        let router = VllmPDRouter::new(prefill_urls, decode_urls, None, &ctx)
            .await
            .unwrap();

        let prompt: Vec<u32> = (0..33).collect();
        router.pin_test_token_ids(prompt.clone());
        publishers[warm_index].restore(&prompt[..32], 16).await;
        publishers[1 - warm_index].restore(&[], 16).await;

        let chat_req: ChatCompletionRequest = serde_json::from_value(json!({"model": "mock-model", "messages": [{"role": "user", "content": "Hello KV P/D"}], "max_tokens": 4, "stream": false})).unwrap();
        for _ in 0..4 {
            drain_ok(router.route_chat(None, &chat_req, None).await).await;
        }
        let (warm, cold) = (&prefills[warm_index], &prefills[1 - warm_index]);
        assert_eq!((warm.captured().len(), cold.captured().len()), (4, 0));

        for stream in [false, true] {
            let comp_req: CompletionRequest = serde_json::from_value(
                json!({"model": "mock-model", "prompt": prompt, "max_tokens": 4, "stream": stream}),
            )
            .unwrap();
            drain_ok(router.route_completion(None, &comp_req, None).await).await;
        }
        assert_eq!((warm.captured().len(), cold.captured().len()), (6, 0));
        assert!(warm.captured().iter().all(|c| c.token_ids == prompt));
        wait_until_idle(&ctx).await;
    }
}
