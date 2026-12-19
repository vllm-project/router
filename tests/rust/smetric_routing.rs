#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;

use std::{
    future::{ready, Future},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    extract::{Json, State},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router as AxumRouter,
};
use common::{
    create_test_context,
    mock_vllm_rs::{MockVllmRs, MockVllmRsServer},
    test_app::create_test_app_with_context,
};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::Notify,
};
use tower::ServiceExt;
use vllm_router_rs::{
    backend::pb::{
        control_server::ControlServer,
        inference_server::{Inference, InferenceServer},
        GenerateRequest, GenerateResponse, PromptInfo, SequenceOutput,
    },
    config::{
        ConfigValidator, ConnectionMode, KvConnector, PolicyConfig, RetryConfig, RouterConfig,
        RoutingMode, SMetricConfig,
    },
    core::Worker,
    routers::{
        http::{router::Router, vllm_pd_router::VllmPDRouter},
        router_manager::{RouterId, RouterManager},
        RouterFactory, RouterTrait,
    },
    server::AppContext,
};

#[derive(Clone, Default)]
struct BackendState {
    id: String,
    pd_push: Option<bool>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    fail_once: Arc<AtomicBool>,
    last_accept_encoding: Arc<Mutex<Option<String>>>,
    flush_count: Arc<AtomicU64>,
}

struct Backend {
    url: String,
    st: BackendState,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn sse(body: impl Into<Body>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(body.into())
        .unwrap()
}

fn sse_done(payload: Value) -> Response {
    sse(format!("data: {payload}\n\ndata: [DONE]\n\n"))
}

async fn hold_notify(entered: &Notify, release: &Notify) {
    let released = release.notified();
    tokio::pin!(released);
    released.as_mut().enable();
    entered.notify_waiters();
    released.await;
}

fn flag(body: &Value, key: &str) -> bool {
    body.get(key).and_then(Value::as_bool) == Some(true)
}

async fn backend_reply(
    State(st): State<BackendState>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    *st.last_accept_encoding.lock().unwrap() = headers
        .get(axum::http::header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    if st.fail_once.swap(false, Ordering::AcqRel) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let path = uri.path();
    if path == "/v1/embeddings" {
        return Json(json!({
            "id": st.id, "object": "list", "model": "test-model",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "usage": {"prompt_tokens": 3, "total_tokens": 3}
        }))
        .into_response();
    }
    let is_chat = path == "/v1/chat/completions";
    let is_echo = flag(&body, "echo") || body.pointer("/extra_body/echo") == Some(&json!(true));
    if let Some(ms) = body.get("delay_ms").and_then(Value::as_u64) {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    if flag(&body, "fail") {
        return (StatusCode::INTERNAL_SERVER_ERROR, st.id).into_response();
    }
    if let Some(push) = st.pd_push {
        if flag(&body, "hold_prefill") {
            hold_notify(&st.entered, &st.release).await;
        }
        let mut kvt = json!({"remote_engine_id": st.id, "do_remote_prefill": true});
        if push {
            (kvt["remote_host"], kvt["remote_port"], kvt["transfer_mode"]) =
                (json!("127.0.0.1"), json!(9100), json!("push"));
        }
        let usage = json!({"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21});
        return Json(json!({"kv_transfer_params": kvt, "usage": usage})).into_response();
    }
    if flag(&body, "hold_non_stream") {
        hold_notify(&st.entered, &st.release).await;
    }
    if flag(&body, "empty_sse") {
        return sse(Body::empty());
    }
    if flag(&body, "done_only_sse") {
        return sse("data: [DONE]\n\n");
    }
    if let Some(kind) = body.get("sse_error").and_then(Value::as_str) {
        let err = if kind == "event" {
            "event: error\ndata: {\"message\":\"prefill failed\"}\n\n"
        } else {
            "data: {\"object\":\"error\",\"message\":\"prefill failed\"}\n\n"
        };
        return sse(format!(
            "data: {{\"choices\":[{{\"index\":0,\"text\":\"echoed prompt\"}}]}}\n\n{err}"
        ));
    }
    if flag(&body, "hold") {
        if flag(&body, "silent") {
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
    if path == "/generate" {
        return if flag(&body, "stream") {
            sse_done(json!({"id": id, "text": "done"}))
        } else {
            Json(json!({"id": id, "text": "done", "meta_info": {"prompt_tokens": 10, "completion_tokens": 1}}))
                .into_response()
        };
    }
    let streaming = flag(&body, "stream");
    let (obj, choice) = match (is_chat, streaming) {
        (true, true) => (
            "chat.completion.chunk",
            json!({"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}),
        ),
        (true, false) => (
            "chat.completion",
            json!({"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}),
        ),
        (false, _) => (
            "text_completion",
            json!({"index": 0, "text": "done", "finish_reason": "stop"}),
        ),
    };
    if streaming {
        let mut resp = sse_done(json!({"id": id, "object": obj, "choices": [choice]}));
        if flag(&body, "force_gzip") {
            resp.headers_mut().insert(
                axum::http::header::CONTENT_ENCODING,
                HeaderValue::from_static("gzip"),
            );
        }
        return resp;
    }
    Json(json!({
        "id": id, "object": obj, "created": 1, "model": "test-model", "choices": [choice],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    }))
    .into_response()
}

async fn flush_cache_backend(State(st): State<BackendState>) -> StatusCode {
    st.flush_count.fetch_add(1, Ordering::AcqRel);
    StatusCode::OK
}

async fn spawn_backend(id: &str, pd_push: Option<bool>) -> Backend {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let st = BackendState {
        id: id.to_owned(),
        pd_push,
        ..Default::default()
    };
    let app = AxumRouter::new()
        .route("/health", get(|| async { "ok" }))
        .route("/flush_cache", post(flush_cache_backend))
        .route("/generate", post(backend_reply))
        .route("/v1/chat/completions", post(backend_reply))
        .route("/v1/completions", post(backend_reply))
        .route("/v1/embeddings", post(backend_reply))
        .route("/v1/messages", post(backend_reply))
        .with_state(st.clone());
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Backend {
        url: format!("http://{addr}"),
        st,
        task,
    }
}

fn smetric_policy(config: SMetricConfig) -> PolicyConfig {
    config.validate().unwrap();
    PolicyConfig::SMetric {
        config: Box::new(config),
    }
}

fn smetric() -> PolicyConfig {
    smetric_policy(
        serde_json::from_str(include_str!("../../examples/configs/smetric.json")).unwrap(),
    )
}

fn smetric_linear(ttft_slo_secs: f64, prefill_rate: Option<f64>) -> PolicyConfig {
    smetric_policy(SMetricConfig {
        ttft_slo_secs,
        ttft_slo_secs_per_1k_tokens: 0.0,
        attention_crossover_tokens: 0.0,
        prefill_rate,
        eviction_interval_secs: 0,
        ..SMetricConfig::default()
    })
}

fn base_config(mode: RoutingMode, policy: PolicyConfig) -> RouterConfig {
    RouterConfig {
        mode,
        policy,
        kv_connector: KvConnector::Nixl,
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    }
}

fn pd_config(
    prefill_urls: Vec<(String, Option<u16>)>,
    decode_urls: Vec<String>,
    prefill_policy: PolicyConfig,
) -> RouterConfig {
    let config = base_config(
        RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            prefill_policy: Some(prefill_policy),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        },
        PolicyConfig::RoundRobin,
    );
    ConfigValidator::validate(&config).unwrap();
    config
}

fn worker_by_url(ctx: &AppContext, url: &str) -> Arc<dyn Worker> {
    ctx.worker_registry.get_by_url(url).unwrap()
}

async fn with_muted<T>(worker: &Arc<dyn Worker>, fut: impl Future<Output = T>) -> T {
    worker.set_healthy(false);
    let out = fut.await;
    worker.set_healthy(true);
    out
}

async fn warm_on<T>(ctx: &AppContext, mute: &Arc<dyn Worker>, fut: impl Future<Output = T>) -> T {
    let out = with_muted(mute, fut).await;
    wait_until_idle(ctx).await;
    out
}

async fn with_load_idle<T>(
    ctx: &AppContext,
    worker: &Arc<dyn Worker>,
    fut: impl Future<Output = T>,
) -> T {
    worker.increment_load();
    let out = fut.await;
    worker.decrement_load();
    wait_until_idle(ctx).await;
    out
}

macro_rules! poll_until {
    ($msg:expr, $cond:expr) => {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if $cond {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect($msg)
    };
}

fn user_msg(s: impl Into<String>) -> Value {
    json!([{"role": "user", "content": s.into()}])
}

fn chat_t1(sys: &str, user: &str) -> Value {
    json!([{"role": "system", "content": sys}, {"role": "user", "content": user}])
}

fn chat_t2(sys: &str, user: &str, asst: &str, follow: &str) -> Value {
    json!([
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
        {"role": "assistant", "content": asst},
        {"role": "user", "content": follow}
    ])
}

async fn post_resp_with_headers(
    app: &AxumRouter,
    route: &str,
    turn: &str,
    extra: &[(&str, &str)],
    body: Value,
) -> Response {
    let mut b = Request::builder()
        .method("POST")
        .uri(route)
        .header("content-type", "application/json")
        .header("x-session-turn", turn);
    for &(k, v) in extra {
        b = b.header(k, v);
    }
    let req = b.body(Body::from(body.to_string())).unwrap();
    app.clone().oneshot(req).await.unwrap()
}

async fn post_resp(app: &AxumRouter, route: &str, turn: &str, body: Value) -> Response {
    post_resp_with_headers(app, route, turn, &[], body).await
}

async fn post_comp(app: &AxumRouter, turn: &str, body: Value) -> Response {
    post_resp(app, "/v1/completions", turn, body).await
}

async fn body_bytes(resp: Response) -> bytes::Bytes {
    to_bytes(resp.into_body(), usize::MAX).await.unwrap()
}

async fn body_json(resp: Response) -> Value {
    assert_eq!(resp.status(), StatusCode::OK);
    serde_json::from_slice(&body_bytes(resp).await).unwrap()
}

/// Non-committing routing probe: sends `fail: true` (500 with worker id body) so
/// polling neither writes to either worker's prefix tree nor calibrates TTFT rate.
async fn probe_fail_id(app: &AxumRouter, turn: &str, prompt: impl AsRef<str>) -> String {
    let body =
        json!({"model": "test-model", "prompt": prompt.as_ref(), "max_tokens": 1, "fail": true});
    let resp = post_comp(app, turn, body).await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    String::from_utf8(body_bytes(resp).await.to_vec()).unwrap()
}

async fn drain_ok(resp: Response) {
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = body_bytes(resp).await;
}

async fn json_id(resp: Response) -> String {
    body_json(resp).await["id"].as_str().unwrap().to_owned()
}

async fn post_id(app: &AxumRouter, route: &str, turn: &str, body: Value) -> String {
    json_id(post_resp(app, route, turn, body).await).await
}

async fn post_stream_id(app: &AxumRouter, route: &str, turn: &str, body: Value) -> String {
    let resp = post_resp(app, route, turn, body).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = body_bytes(resp).await;
    let text = std::str::from_utf8(&bytes).unwrap();
    text.lines()
        .filter_map(|l| l.strip_prefix("data: ").filter(|d| *d != "[DONE]"))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| panic!("missing SSE JSON id in streaming response: {text:?}"))
}

async fn comp_id(app: &AxumRouter, turn: &str, prompt: impl AsRef<str>) -> String {
    let body = json!({"model": "test-model", "prompt": prompt.as_ref(), "max_tokens": 2});
    post_id(app, "/v1/completions", turn, body).await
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

struct HttpCluster {
    app: AxumRouter,
    router: Arc<Router>,
    ctx: Arc<AppContext>,
    config: RouterConfig,
    workers: [Backend; 2],
    w0: Arc<dyn Worker>,
    w1: Arc<dyn Worker>,
}

impl HttpCluster {
    async fn new(policy: PolicyConfig) -> Self {
        Self::with_retries(policy, true).await
    }

    async fn with_retries(policy: PolicyConfig, disable_retries: bool) -> Self {
        let workers = [
            spawn_backend("worker-0", None).await,
            spawn_backend("worker-1", None).await,
        ];
        let urls: Vec<_> = workers.iter().map(|w| w.url.clone()).collect();
        let mut config = base_config(
            RoutingMode::Regular {
                worker_urls: urls.clone(),
            },
            policy,
        );
        config.disable_retries = disable_retries;
        config.retry = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 5,
            ..RetryConfig::default()
        };
        ConfigValidator::validate(&config).unwrap();
        let ctx = create_test_context(config.clone());
        let router = Arc::new(Router::new(urls, &ctx).await.unwrap());
        let app = create_test_app_with_context(router.clone(), Arc::clone(&ctx), &config);
        let (w0, w1) = (
            worker_by_url(&ctx, &workers[0].url),
            worker_by_url(&ctx, &workers[1].url),
        );
        Self {
            app,
            router,
            ctx,
            config,
            workers,
            w0,
            w1,
        }
    }

    fn worker(&self, idx: usize) -> Arc<dyn Worker> {
        worker_by_url(&self.ctx, &self.workers[idx].url)
    }

    async fn idle(&self) {
        wait_until_idle(&self.ctx).await;
    }

    async fn warm<T>(&self, mute: &Arc<dyn Worker>, fut: impl Future<Output = T>) -> T {
        warm_on(&self.ctx, mute, fut).await
    }

    async fn with_load<T>(&self, worker: &Arc<dyn Worker>, fut: impl Future<Output = T>) -> T {
        with_load_idle(&self.ctx, worker, fut).await
    }

    async fn comp(&self, turn: &str, prompt: impl AsRef<str>) -> String {
        comp_id(&self.app, turn, prompt).await
    }

    async fn post_id(&self, route: &str, turn: &str, body: Value) -> String {
        post_id(&self.app, route, turn, body).await
    }

    async fn post_empty(&self, uri: &str) -> StatusCode {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        self.app.clone().oneshot(req).await.unwrap().status()
    }

    fn last_ae(&self, idx: usize) -> Option<String> {
        self.workers[idx]
            .st
            .last_accept_encoding
            .lock()
            .unwrap()
            .clone()
    }

    async fn tr(&self, turn: &'static str, body: Value) -> Response {
        let mut h = HeaderMap::new();
        h.insert("x-session-turn", HeaderValue::from_static(turn));
        self.router
            .route_transparent(Some(&h), "/v1/completions", &Method::POST, body)
            .await
    }

    async fn tr_id(&self, turn: &'static str, prompt: impl AsRef<str>) -> String {
        let body = json!({"model": "test-model", "prompt": prompt.as_ref(), "max_tokens": 2});
        json_id(self.tr(turn, body).await).await
    }

    async fn comp_s(&self, turn: &str, prompt: impl AsRef<str>) -> String {
        let body = json!({"model": "test-model", "prompt": prompt.as_ref(), "max_tokens": 2, "stream": true});
        post_stream_id(&self.app, "/v1/completions", turn, body).await
    }

    async fn chat(&self, turn: &str, model: &str, messages: Value) -> String {
        let body = json!({"model": model, "messages": messages, "max_tokens": 4});
        post_id(&self.app, "/v1/chat/completions", turn, body).await
    }

    async fn chat_s(&self, turn: &str, model: &str, messages: Value) -> String {
        let body = json!({"model": model, "messages": messages, "max_tokens": 4, "stream": true});
        post_stream_id(&self.app, "/v1/chat/completions", turn, body).await
    }

    async fn hold_stream(
        &self,
        target: &Arc<dyn Worker>,
        mute: &Arc<dyn Worker>,
        prompt: impl AsRef<str>,
        silent: bool,
    ) -> Response {
        with_muted(mute, async {
            let mut body = json!({
                "model": "test-model", "prompt": prompt.as_ref(),
                "max_tokens": 2, "stream": true, "hold": true
            });
            if silent {
                body["silent"] = json!(true);
            }
            let r = tokio::time::timeout(Duration::from_secs(5), post_comp(&self.app, "1", body))
                .await
                .unwrap();
            assert_eq!((r.status(), target.load()), (StatusCode::OK, 1));
            r
        })
        .await
    }

    async fn hold_non_stream(&self, prompt: String) -> tokio::task::JoinHandle<Response> {
        self.w1.set_healthy(false);
        let entered = self.workers[0].st.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        let app = self.app.clone();
        let task = tokio::spawn(async move {
            let body = json!({"model": "test-model", "prompt": prompt, "max_tokens": 2, "hold_non_stream": true});
            post_comp(&app, "1", body).await
        });
        tokio::time::timeout(Duration::from_secs(10), entered)
            .await
            .unwrap();
        assert_eq!(self.w0.load(), 1);
        self.w1.set_healthy(true);
        task
    }
}

#[tokio::test]
async fn smetric_continuation_reuses_warmed_worker_and_ignores_5xx() {
    let c = HttpCluster::new(smetric()).await;

    // 1. A 5xx failure on worker-0 must not commit its prompt to the prefix tree.
    let fail_p = "failed prefix never cached ".repeat(20);
    c.warm(&c.w1, async {
        let body = json!({"model": "test-model", "prompt": fail_p, "max_tokens": 1, "fail": true});
        let status = post_comp(&c.app, "1", body).await.status();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    })
    .await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{fail_p}next")).await, "worker-1");
    })
    .await;

    // 2. Non-streaming completion warms a worker; turn-2 reuses it while turn-1 disables affinity.
    let p = "shared conversation history ".repeat(20);
    let first = c.comp("1", &p).await;
    let idx = usize::from(first != "worker-0");
    let other = format!("worker-{}", 1 - idx);
    let warmed = c.worker(idx);
    c.with_load(&warmed, async {
        assert_eq!(c.comp("2", format!("{p}next turn")).await, first);
        assert_eq!(c.comp_s("2", format!("{p}streaming turn")).await, first);
        assert_eq!(c.comp("1", format!("{p}fresh turn")).await, other);
        assert_eq!(warmed.load(), 1);
    })
    .await;

    // 3. Streaming turn-1 completion also commits on first output.
    let sp = "streaming completion prefix ".repeat(20);
    let s1 = c.comp_s("1", &sp).await;
    c.with_load(&c.worker(usize::from(s1 != "worker-0")), async {
        assert_eq!(c.comp("2", format!("{sp}follow-ns")).await, s1);
        assert_eq!(c.comp_s("2", format!("{sp}follow-s")).await, s1);
    })
    .await;

    // 4. Empty 200 SSE stream skips commit while `[DONE]`-only SSE commits cleanly.
    let (empty_p, done_p) = (
        "empty sse 200 never commits ".repeat(20),
        "terminated done sse commits ".repeat(20),
    );
    c.warm(&c.w1, async {
        for (prompt, key) in [(&empty_p, "empty_sse"), (&done_p, "done_only_sse")] {
            let mut body =
                json!({"model": "test-model", "prompt": prompt, "max_tokens": 2, "stream": true});
            body[key] = json!(true);
            drain_ok(post_comp(&c.app, "1", body).await).await;
        }
    })
    .await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{empty_p}follow")).await, "worker-1");
        assert_eq!(c.comp("2", format!("{done_p}follow")).await, "worker-0");
    })
    .await;
}

#[tokio::test]
async fn smetric_chat_continuation_and_cross_format_isolation() {
    let c = HttpCluster::new(smetric()).await;
    let sys = "You are a helpful coding assistant with deep Rust expertise. ".repeat(6);
    let u1 = "Explain ownership, borrowing, and lifetimes in detail. ".repeat(4);
    let cont = chat_t2(&sys, &u1, "Ownership ensures memory safety.", "Show Pin.");

    let t1 = c.chat("1", "test-model", chat_t1(&sys, &u1)).await;
    let idx = usize::from(t1 != "worker-0");
    let other = format!("worker-{}", 1 - idx);
    c.with_load(&c.worker(idx), async {
        assert_eq!(c.chat("2", "test-model", cont.clone()).await, t1);
        assert_eq!(c.chat_s("2", "test-model", cont.clone()).await, t1);

        // Cross-format isolation: `/v1/completions` must not steal chat affinity.
        let s_line = serde_json::to_string(&json!({"role": "system", "content": sys})).unwrap();
        let u_line = serde_json::to_string(&json!({"role": "user", "content": u1})).unwrap();
        let raw = format!("{s_line}\n{u_line}\ncontinuation");
        assert_eq!(c.comp("2", raw).await, other);

        // Model-scope isolation: a different model name must not match `test-model`'s prefix.
        assert_eq!(c.chat("2", "other-model", cont).await, other);
    })
    .await;

    // Streaming chat turn-1 also warms the prefix tree for subsequent turns.
    let s_sys = "Streaming chat assistant instructions for verification. ".repeat(6);
    let s_u = "Describe async executors and wakers concisely. ".repeat(4);
    let s_cont = chat_t2(&s_sys, &s_u, "Executors poll futures.", "Add a snippet.");
    let st1 = c.chat_s("1", "test-model", chat_t1(&s_sys, &s_u)).await;
    c.with_load(&c.worker(usize::from(st1 != "worker-0")), async {
        assert_eq!(c.chat("2", "test-model", s_cont.clone()).await, st1);
        assert_eq!(c.chat_s("2", "test-model", s_cont).await, st1);
    })
    .await;

    // `"role": "developer"` + long assistant reply preserve multi-turn chat affinity.
    let dev = format!("Developer instructions: {}", "d".repeat(96));
    let du = format!("Initial user question: {}", "u".repeat(57));
    let dt1 = json!([{"role": "developer", "content": dev}, {"role": "user", "content": du}]);
    assert_eq!(
        c.warm(&c.w1, c.chat("1", "test-model", dt1)).await,
        "worker-0"
    );
    let dt2 = json!([
        {"role": "developer", "content": dev}, {"role": "user", "content": du},
        {"role": "assistant", "content": "Detailed explanation of the design. ".repeat(40)},
        {"role": "user", "content": "next"}
    ]);
    c.with_load(&c.w0, async {
        assert_eq!(c.chat("2", "test-model", dt2.clone()).await, "worker-0");
        assert_eq!(c.chat_s("2", "test-model", dt2).await, "worker-0");
    })
    .await;
}

#[tokio::test]
async fn smetric_ttft_budget_spills_when_home_worker_is_overloaded() {
    // Budget = 100s * 1 tok/s = 100 linear tokens.
    let c = HttpCluster::new(smetric_linear(100.0, Some(1.0))).await;
    let p = "ttft spill test conversation history ".repeat(8); // ~296 chars -> ~74 tokens
    let home = c.comp("1", &p).await;
    let idx = usize::from(home != "worker-0");
    let spill = format!("worker-{}", 1 - idx);
    let (home_w, other_w) = (c.worker(idx), c.worker(1 - idx));

    // 1. Small queued prefill on home (80 chars = 20 tokens): stays within budget (<= 100).
    let small = c.hold_stream(&home_w, &other_w, "a".repeat(80), true).await;
    assert_eq!(c.comp("2", format!("{p}fits-home-only-tail")).await, home);
    drop(small);
    c.idle().await;

    // 2. Large queued prefill on home (600 chars = 150 tokens > 100 budget): spills to idle worker.
    let large = c
        .hold_stream(&home_w, &other_w, "b".repeat(600), true)
        .await;
    assert_eq!(c.comp("2", format!("{p}spills")).await, spill);
    drop(large);
    c.idle().await;

    // 3. Once overload clears, home worker still holds its deeper warm prefix and regains affinity.
    c.with_load(&home_w, async {
        assert_eq!(
            c.comp("2", format!("{p}fits-home-only-tail-recovered"))
                .await,
            home
        );
    })
    .await;
}

#[tokio::test]
async fn smetric_echo_completions_skip_rate_sampling_and_online_p90_spills() {
    let c = HttpCluster::new(smetric_linear(0.01, None)).await;
    let shared = "shared echo-safe history ".repeat(40);
    let err_ev = "typed echo sse event error prefix ".repeat(40);
    let err_obj = "typed echo sse object error prefix ".repeat(40);

    // 1. Slow `echo: true` (top-level & `extra_body.echo`) must not train worker-0's rate,
    //    and streaming `echo: true` ending with SSE error must not commit to the prefix tree.
    c.warm(&c.w1, async {
        for i in 0..8 {
            for stream in [true, false] {
                let mut body = json!({
                    "model": "test-model", "prompt": format!("typed-echo-{i}-{}", "x".repeat(200)),
                    "max_tokens": 1, "stream": stream, "delay_ms": 40
                });
                if i % 2 == 0 {
                    body["echo"] = json!(true);
                } else {
                    body["extra_body"] = json!({"echo": true});
                }
                drain_ok(post_comp(&c.app, "1", body).await).await;
            }
        }
        assert_eq!(c.comp("1", &shared).await, "worker-0");
        for (prompt, kind) in [(&err_ev, "event"), (&err_obj, "object")] {
            let body = json!({"model": "test-model", "prompt": prompt, "max_tokens": 2, "echo": true, "stream": true, "sse_error": kind});
            drain_ok(post_comp(&c.app, "1", body).await).await;
        }
    })
    .await;

    // 2. Held `echo: true` keeps `w0.load() == 1` and warm affinity on uncalibrated `w0`,
    //    while `prompt_logprobs` bypasses affinity and failed `echo` streams stay uncommitted.
    async fn hold_echo(c: &HttpCluster, prompt: String) -> axum::body::BodyDataStream {
        with_muted(&c.w1, async {
            let body = json!({"model": "test-model", "prompt": prompt, "echo": true, "stream": true, "hold": true});
            let mut s = post_comp(&c.app, "1", body)
                .await
                .into_body()
                .into_data_stream();
            let chunk = s.next().await.unwrap().unwrap();
            assert!(std::str::from_utf8(&chunk)
                .unwrap()
                .contains("echoed prompt"));
            assert_eq!(c.w0.load(), 1);
            s
        })
        .await
    }
    let held_s1 = hold_echo(&c, format!("{shared}{}", "a".repeat(800))).await;
    assert_eq!(c.comp("2", format!("{shared}check-1")).await, "worker-0");
    let lp = json!({"model": "test-model", "prompt": format!("{shared}lp"), "max_tokens": 1, "prompt_logprobs": 1});
    assert_eq!(c.post_id("/v1/completions", "2", lp).await, "worker-1");
    assert_eq!(c.comp("2", format!("{err_ev}retry")).await, "worker-1");
    assert_eq!(c.comp("2", format!("{err_obj}retry")).await, "worker-1");
    drop(held_s1);
    c.idle().await;

    // 3. Positive control: 8 `echo: false` turns calibrate `worker-0`'s slow TTFT rate, spilling
    //    both a long continuation and a short continuation during a held `echo: true` prefill.
    c.warm(&c.w1, async {
        for i in 0..8 {
            let body = json!({
                "model": "test-model", "prompt": format!("cal-{i}-{}", "c".repeat(200)),
                "max_tokens": 1, "echo": false, "stream": true, "delay_ms": 40
            });
            drain_ok(post_comp(&c.app, "1", body).await).await;
        }
    })
    .await;
    assert_eq!(
        c.comp("2", format!("{shared}{}", "m".repeat(400))).await,
        "worker-1"
    );
    c.idle().await;

    let held_s2 = hold_echo(&c, format!("{shared}{}", "h".repeat(4000))).await;
    assert_eq!(c.comp("2", format!("{shared}s")).await, "worker-1");
    drop(held_s2);
    c.idle().await;
}

#[tokio::test]
async fn smetric_unsupported_inputs_fallback_to_least_inflight() {
    let c = HttpCluster::new(smetric()).await;

    // Warm chat prefix and hold a stream on w0 (`load == 1`) so unsupported inputs fall back to w1.
    let sys = "System prompt for fallback verification. ".repeat(6);
    let user = "User prompt for fallback verification. ".repeat(4);
    let warm = c.chat("1", "test-model", chat_t1(&sys, &user));
    assert_eq!(c.warm(&c.w1, warm).await, "worker-0");
    let held = c.hold_stream(&c.w0, &c.w1, "hold", false).await;

    // 1. Embeddings endpoint falls back to least-inflight.
    let emb = json!({"model": "test-model", "input": "embed this text"});
    assert_eq!(c.post_id("/v1/embeddings", "2", emb).await, "worker-1");

    // 2. Token-ID completions exercise `may_have_text_prefix` rejection and fall back.
    let tok = json!({"model": "test-model", "prompt": [1, 2, 3], "max_tokens": 1});
    assert_eq!(c.post_id("/v1/completions", "2", tok).await, "worker-1");

    // 3. Multimodal chat `image_url` falls back even with warm assistant history on worker-0.
    let mm = json!([
        {"role": "system", "content": sys}, {"role": "user", "content": user},
        {"role": "assistant", "content": "Sure, send the image."},
        {"role": "user", "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        ]}
    ]);
    assert_eq!(c.chat("2", "test-model", mm).await, "worker-1");

    drop(held);
    c.idle().await;
}

#[tokio::test]
async fn smetric_disconnect_before_first_output_releases_work_and_skips_tree_commit() {
    // Budget = 100s * 1 tok/s = 100 linear tokens.
    let c = HttpCluster::new(smetric_linear(100.0, Some(1.0))).await;
    let sp_s = "spill prefix while silent sse ".repeat(7);
    let rc_s = "recover prefix after silent sse ".repeat(7);
    let sp_n = "spill prefix while non-stream ".repeat(7);
    let rc_n = "recover prefix after non-stream ".repeat(7);
    c.warm(&c.w1, async {
        for p in [&sp_s, &rc_s, &sp_n, &rc_n] {
            assert_eq!(c.comp("1", p).await, "worker-0");
        }
    })
    .await;

    // Part A: Silent SSE dropped before first output releases load & pending work without commit.
    let ab_s = "aborted silent stream prefix ".repeat(22); // 638 chars -> 160 tokens > 100
    let silent = c.hold_stream(&c.w0, &c.w1, &ab_s, true).await;
    assert_eq!(c.comp("2", format!("{sp_s}while")).await, "worker-1");
    drop(silent);
    c.idle().await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{rc_s}after")).await, "worker-0");
        assert_eq!(c.comp("2", format!("{ab_s}retry")).await, "worker-1");
    })
    .await;

    // Part B: Non-streaming disconnect before headers releases load & pending work without commit.
    let ab_n = "aborted non-stream prefill ".repeat(24); // 648 chars -> 162 tokens
    let held = c.hold_non_stream(ab_n.clone()).await;
    assert_eq!(c.comp("2", format!("{sp_n}while")).await, "worker-1");
    held.abort();
    let _ = held.await;
    c.workers[0].st.release.notify_one();
    c.idle().await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{rc_n}after")).await, "worker-0");
        assert_eq!(c.comp("2", format!("{ab_n}retry")).await, "worker-1");
    })
    .await;
}

#[tokio::test]
async fn smetric_non_streaming_prefill_release_timer_keeps_worker_load_until_response() {
    let hp = "non-stream timer home history ".repeat(14); // 420 chars -> 105 tokens

    // Part A: Before estimated prefill expires (5.0s), pending work (500 > 200) stays reserved.
    let c = HttpCluster::new(smetric_linear(2.0, Some(100.0))).await;
    assert_eq!(c.warm(&c.w1, c.comp("1", &hp)).await, "worker-0");
    let held_long = c.hold_non_stream("L".repeat(2000)).await;
    assert_eq!(c.comp("2", format!("{hp}before-timer")).await, "worker-1");
    c.workers[0].st.release.notify_one();
    assert_eq!(held_long.await.unwrap().status(), StatusCode::OK);
    c.idle().await;

    // Part B: Past `est_prefill` (~41ms), timer releases pending work WITHOUT releasing
    // `worker.load()` early, and the prompt still commits when 2xx completes.
    let c = HttpCluster::new(smetric_linear(0.03, Some(12500.0))).await;
    let held_p = "non-stream deferred commit prompt ".repeat(60); // 2040 chars -> 510 tokens
    assert_eq!(c.warm(&c.w1, c.comp("1", &hp)).await, "worker-0");
    let held_short = c.hold_non_stream(held_p.clone()).await;

    poll_until!(
        "non-streaming prefill release timer did not release pending work within 2s",
        probe_fail_id(&c.app, "2", format!("{hp}timer-probe")).await == "worker-0"
    );
    assert_eq!(c.w0.load(), 1, "timer must not release worker load early");
    assert_eq!(c.comp("2", format!("{hp}after-timer")).await, "worker-0");
    assert_eq!(c.w0.load(), 1);
    let emb = json!({"model": "test-model", "input": "load-check"});
    assert_eq!(c.post_id("/v1/embeddings", "2", emb).await, "worker-1");

    c.workers[0].st.release.notify_one();
    assert_eq!(held_short.await.unwrap().status(), StatusCode::OK);
    c.idle().await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{held_p}follow")).await, "worker-0");
    })
    .await;
}

#[tokio::test]
async fn smetric_worker_removal_cleans_up_state_via_router_and_router_manager() {
    let c = HttpCluster::new(smetric()).await;
    let w0_url = c.workers[0].url.clone();
    let manager = RouterManager::new(
        c.config.clone(),
        reqwest::Client::new(),
        Arc::clone(&c.ctx.worker_registry),
        Arc::clone(&c.ctx.policy_registry),
    );
    manager.register_router(RouterId::new("http-regular".into()), c.router.clone());

    for (tag, via_http) in [("http", true), ("mgr", false)] {
        let p = format!("worker removal {tag} cleanup prefix ").repeat(20);
        assert_eq!(c.warm(&c.w1, c.comp("1", &p)).await, "worker-0");
        c.with_load(&worker_by_url(&c.ctx, &w0_url), async {
            assert_eq!(c.comp("2", format!("{p}before")).await, "worker-0");
        })
        .await;

        if via_http {
            assert_eq!(
                c.post_empty(&format!("/remove_worker?url={w0_url}")).await,
                StatusCode::OK
            );
        } else {
            manager.remove_worker_from_registry(&w0_url).unwrap();
        }
        assert!(c.ctx.worker_registry.get_by_url(&w0_url).is_none());
        assert_eq!(c.comp("2", format!("{p}only-w1")).await, "worker-1");

        c.router.add_worker(&w0_url).await.unwrap();
        c.with_load(&worker_by_url(&c.ctx, &w0_url), async {
            assert_eq!(c.comp("2", format!("{p}after-readd")).await, "worker-1");
        })
        .await;
    }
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
        let c = HttpCluster::new(policy).await;
        let body = json!({"model": "test-model", "messages": [], "stream": true, "hold": true});
        let resp = post_resp(&c.app, "/v1/messages", "1", body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let load: usize = c
            .ctx
            .worker_registry
            .get_all()
            .iter()
            .map(|w| w.load())
            .sum();
        assert_eq!(load, expected_load);
        drop(resp);
        c.idle().await;
    }
}

async fn setup_http_pd(
    push: bool,
    policy: PolicyConfig,
) -> (AxumRouter, Arc<AppContext>, [Backend; 2], Backend) {
    let prefills = [
        spawn_backend("p0", Some(push)).await,
        spawn_backend("p1", Some(push)).await,
    ];
    let decode = spawn_backend("decode", None).await;
    let config = pd_config(
        prefills.iter().map(|p| (p.url.clone(), None)).collect(),
        vec![decode.url.clone()],
        policy,
    );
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
    probe: String,
) -> String {
    let muted = worker_by_url(ctx, &prefills[1 - held_idx].url);
    static HOLD_SEQ: AtomicU64 = AtomicU64::new(0);
    let hold_p = format!(
        "hold-{}-{}",
        HOLD_SEQ.fetch_add(1, Ordering::Relaxed),
        "h".repeat(held_chars)
    );
    muted.set_healthy(false);
    let entered = prefills[held_idx].st.entered.notified();
    tokio::pin!(entered);
    entered.as_mut().enable();
    let app_h = app.clone();
    let held_task = tokio::spawn(async move {
        let body =
            json!({"model": "test-model", "prompt": hold_p, "max_tokens": 2, "hold_prefill": true});
        post_comp(&app_h, "1", body).await
    });
    tokio::time::timeout(Duration::from_secs(10), entered)
        .await
        .unwrap();
    muted.set_healthy(true);

    let got = comp_id(app, "2", probe).await;
    prefills[held_idx].st.release.notify_one();
    assert_eq!(held_task.await.unwrap().status(), StatusCode::OK);
    wait_until_idle(ctx).await;
    got
}

#[tokio::test]
async fn smetric_http_pd_sequential_and_nixl_push_affinity_overflow_and_5xx() {
    for push in [false, true] {
        let (app, ctx, prefills, _decode) =
            setup_http_pd(push, smetric_linear(100.0, Some(1.0))).await;
        let (p0, p1) = (
            worker_by_url(&ctx, &prefills[0].url),
            worker_by_url(&ctx, &prefills[1].url),
        );
        if push {
            for (mute, prompt) in [(&p1, "init-p0"), (&p0, "init-p1")] {
                let _ = warm_on(&ctx, mute, comp_id(&app, "1", prompt)).await;
            }
        }

        // 5xx prefill failure must not commit prefix to p0.
        let fail_p = "pd stage1 failed prefix ".repeat(8);
        warm_on(&ctx, &p1, async {
            let body =
                json!({"model": "test-model", "prompt": fail_p, "max_tokens": 2, "fail": true});
            assert_eq!(
                post_comp(&app, "1", body).await.status(),
                StatusCode::INTERNAL_SERVER_ERROR,
                "push={push}"
            );
        })
        .await;
        let got = route_pd_while_held(&app, &ctx, &prefills, 0, 80, format!("{fail_p}retry")).await;
        assert_eq!(got, "p1");

        // Warm affinity stays within TTFT budget (20 <= 100) and spills when overloaded (150 > 100).
        let p = "disaggregated pd conversation prefix ".repeat(5);
        let t1 = comp_id(&app, "1", &p).await;
        let idx = usize::from(t1 != "p0");
        let other = if idx == 0 { "p1" } else { "p0" };
        assert_eq!(
            route_pd_while_held(&app, &ctx, &prefills, idx, 80, format!("{p}t2")).await,
            t1
        );
        assert_eq!(
            route_pd_while_held(&app, &ctx, &prefills, idx, 600, format!("{p}t3")).await,
            other
        );
        wait_until_idle(&ctx).await;
    }
}

#[tokio::test]
async fn smetric_stream_accept_encoding_identity_and_stalled_client_isolation() {
    // Budget = 100s * 1 tok/s = 100 linear tokens.
    let c = HttpCluster::new(smetric_linear(100.0, Some(1.0))).await;

    // Part A: Client sends `Accept-Encoding: gzip` on a stream; upstream receives `identity` & commits.
    let gz_p = "gzip client streaming prefix ".repeat(12);
    c.warm(&c.w1, async {
        let body = json!({"model": "test-model", "prompt": gz_p, "max_tokens": 2, "stream": true});
        let hdr = [("accept-encoding", "gzip")];
        drain_ok(post_resp_with_headers(&c.app, "/v1/completions", "1", &hdr, body).await).await;
        assert_eq!(c.last_ae(0).as_deref(), Some("identity"));
    })
    .await;
    c.with_load(&c.w0, async {
        assert_eq!(c.comp("2", format!("{gz_p}after-gzip")).await, "worker-0");
    })
    .await;

    // Part B: Upstream returning `Content-Encoding: gzip` forwards cleanly without committing prefix.
    let comp_p = "compressed sse never commits ".repeat(10);
    with_muted(&c.w1, async {
        let body = json!({
            "model": "test-model", "prompt": comp_p,
            "max_tokens": 2, "stream": true, "force_gzip": true
        });
        let resp = post_comp(&c.app, "1", body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(c.last_ae(0).as_deref(), Some("identity"));
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_ENCODING)
                .and_then(|v| v.to_str().ok()),
            Some("gzip")
        );
        let text = String::from_utf8(body_bytes(resp).await.to_vec()).unwrap();
        assert!(text.contains("\"worker-0\"") && text.contains("data: [DONE]"));
    })
    .await;
    c.idle().await;
    assert_eq!((c.w0.load(), c.w1.load()), (0, 0));
    c.with_load(&c.w0, async {
        assert_eq!(
            c.comp("2", format!("{comp_p}after-force-gzip")).await,
            "worker-1"
        );
    })
    .await;

    // Part C: Unread 600-char stream releases pending work immediately while `w0.load()` stays 1.
    let wp = "stalled client isolation history ".repeat(8); // 264 chars -> 66 tokens
    assert_eq!(c.warm(&c.w1, c.comp("1", &wp)).await, "worker-0");
    let stalled = c.hold_stream(&c.w0, &c.w1, "S".repeat(600), false).await;

    poll_until!(
        "upstream producer did not release pending prefill work for stalled client within 2s",
        probe_fail_id(&c.app, "2", format!("{wp}probe")).await == "worker-0"
    );
    assert_eq!(c.w0.load(), 1, "unread stream must keep worker load pinned");
    assert_eq!(c.comp("2", format!("{wp}while-stalled")).await, "worker-0");
    assert_eq!(c.w0.load(), 1);

    drop(stalled);
    c.idle().await;
    assert_eq!(c.w0.load(), 0);
}

#[tokio::test]
async fn smetric_retry_excludes_failed_worker_and_commits_only_winner() {
    let c = HttpCluster::with_retries(smetric(), false).await;
    let p = "retry exclusion commits only winner ".repeat(16);
    c.workers[0].st.fail_once.store(true, Ordering::Release);
    c.with_load(&c.w1, async {
        assert_eq!(c.comp("1", &p).await, "worker-1");
        assert!(!c.workers[0].st.fail_once.load(Ordering::Acquire));
    })
    .await;
    assert_eq!((c.w0.load(), c.w1.load()), (0, 0));

    // Turn-2 continuation sticks to w1 under load, proving w1 committed and failed w0 did not.
    c.with_load(&c.w1, async {
        assert_eq!(c.comp("2", format!("{p}follow")).await, "worker-1");
    })
    .await;
}

#[tokio::test]
async fn smetric_generate_route_and_flush_cache_clears_prefix_tree() {
    let c = HttpCluster::new(smetric()).await;
    let gp = "native generate route warm prefix ".repeat(20);
    assert_eq!(
        c.warm(&c.w1, c.post_id("/generate", "1", json!({"text": gp})))
            .await,
        "worker-0"
    );
    c.with_load(&c.w0, async {
        let body = json!({"text": format!("{gp}continue")});
        assert_eq!(c.post_id("/generate", "2", body).await, "worker-0");
        assert_eq!(c.comp("2", format!("{gp}cross-format")).await, "worker-1");
    })
    .await;

    assert_eq!(c.post_empty("/flush_cache").await, StatusCode::OK);
    assert_eq!(c.workers[0].st.flush_count.load(Ordering::Acquire), 1);
    assert_eq!(c.workers[1].st.flush_count.load(Ordering::Acquire), 1);

    // After `/flush_cache`, SMetric's prefix tree is cleared so continuation routes to idle w1.
    c.with_load(&c.w0, async {
        let body = json!({"text": format!("{gp}after-flush")});
        assert_eq!(c.post_id("/generate", "2", body).await, "worker-1");
    })
    .await;
}

fn chat_req(messages: Value, stream: bool) -> Value {
    json!({"model": "test-model", "messages": messages, "max_tokens": 4, "stream": stream})
}

async fn post_chat(app: &AxumRouter, turn: &str, messages: Value, stream: bool) -> Response {
    let body = chat_req(messages, stream);
    post_resp(app, "/v1/chat/completions", turn, body).await
}

async fn chat_ok(app: &AxumRouter, turn: &str, messages: Value) {
    drain_ok(post_chat(app, turn, messages, false).await).await;
}

async fn grpc_chat(app: &AxumRouter, turn: &str, messages: Value, stream: bool) -> String {
    let resp = post_chat(app, turn, messages, stream).await;
    if !stream {
        return body_json(resp).await["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_owned();
    }
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = body_bytes(resp).await;
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("data: [DONE]"), "missing [DONE]: {text}");
    text.lines()
        .filter_map(|l| l.strip_prefix("data: ").filter(|d| *d != "[DONE]"))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| {
            v.pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

fn mock_grpc(reply: &str) -> MockVllmRs {
    MockVllmRs {
        reply_text: reply.into(),
        ..Default::default()
    }
}

#[derive(Clone, Default)]
struct TestGrpc {
    inner: MockVllmRs,
    hold_next_req: Arc<AtomicBool>,
    hold_next_tail: Arc<AtomicBool>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl TestGrpc {
    async fn maybe_hold(&self) {
        if self.hold_next_req.swap(false, Ordering::AcqRel) {
            hold_notify(&self.entered, &self.release).await;
        }
    }
}

#[tonic::async_trait]
impl Inference for TestGrpc {
    type GenerateStreamStream =
        Pin<Box<dyn tokio_stream::Stream<Item = Result<GenerateResponse, tonic::Status>> + Send>>;

    async fn generate(
        &self,
        request: tonic::Request<GenerateRequest>,
    ) -> Result<tonic::Response<GenerateResponse>, tonic::Status> {
        self.maybe_hold().await;
        self.inner.generate(request).await
    }

    async fn generate_stream(
        &self,
        request: tonic::Request<GenerateRequest>,
    ) -> Result<tonic::Response<Self::GenerateStreamStream>, tonic::Status> {
        self.maybe_hold().await;
        if self.hold_next_tail.swap(false, Ordering::AcqRel) {
            let prompt = PromptInfo {
                num_prompt_tokens: 3,
                ..Default::default()
            };
            let out = SequenceOutput {
                index: 0,
                text: self.inner.reply_text.clone(),
                num_tokens: 1,
                token_ids: vec![7],
                ..Default::default()
            };
            let items: Vec<Result<GenerateResponse, tonic::Status>> = vec![
                Ok(GenerateResponse {
                    prompt_info: Some(prompt),
                    outputs: None,
                }),
                Ok(GenerateResponse {
                    prompt_info: None,
                    outputs: Some(out),
                }),
            ];
            return Ok(tonic::Response::new(Box::pin(
                stream::iter(items).chain(stream::pending()),
            )));
        }
        self.inner.generate_stream(request).await
    }
}

struct TestGrpcServer {
    grpc_url: String,
    st: TestGrpc,
    handle: tokio::task::JoinHandle<()>,
}

impl TestGrpcServer {
    async fn spawn(inner: MockVllmRs) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
        let (reporter, health_service) = tonic_health::server::health_reporter();
        reporter.set_serving::<InferenceServer<TestGrpc>>().await;
        reporter
            .set_service_status("", tonic_health::ServingStatus::Serving)
            .await;
        let st = TestGrpc {
            inner: inner.clone(),
            ..Default::default()
        };
        let routes = tonic::service::Routes::new(health_service)
            .add_service(InferenceServer::new(st.clone()))
            .add_service(ControlServer::new(inner));
        let handle = tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_routes(routes)
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        poll_until!(
            "gRPC test server did not accept TCP connections",
            TcpStream::connect(addr).await.is_ok()
        );
        Self {
            grpc_url: format!("grpc://{addr}"),
            st,
            handle,
        }
    }

    fn captured_len(&self) -> usize {
        self.st.inner.captured.lock().unwrap().len()
    }

    async fn hold(
        &self,
        app: &AxumRouter,
        mute: &Arc<dyn Worker>,
        messages: Value,
        stream: bool,
    ) -> tokio::task::JoinHandle<Response> {
        mute.set_healthy(false);
        let entered = self.st.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        self.st.hold_next_req.store(true, Ordering::Release);
        let app_h = app.clone();
        let task = tokio::spawn(async move { post_chat(&app_h, "1", messages, stream).await });
        tokio::time::timeout(Duration::from_secs(10), entered)
            .await
            .unwrap();
        mute.set_healthy(true);
        task
    }

    async fn release_ok(&self, ctx: &AppContext, task: tokio::task::JoinHandle<Response>) {
        self.st.release.notify_one();
        drain_ok(task.await.unwrap()).await;
        wait_until_idle(ctx).await;
    }
}

impl Drop for TestGrpcServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn grpc_prefill_mock(engine_id: &str, push: bool) -> MockVllmRs {
    let mut kv = json!({
        "do_remote_prefill": true, "do_remote_decode": false,
        "remote_engine_id": engine_id, "remote_block_ids": [[7, 8]],
        "remote_host": "127.0.0.1", "remote_port": 5600, "tp_size": 1,
    });
    if push {
        kv["transfer_mode"] = json!("push");
    }
    MockVllmRs {
        finish_kv_transfer_params: Some(kv),
        ..Default::default()
    }
}

type GrpcReg = (
    AxumRouter,
    Arc<AppContext>,
    TestGrpcServer,
    MockVllmRsServer,
    Arc<dyn Worker>,
    Arc<dyn Worker>,
);

async fn setup_grpc_regular(policy: PolicyConfig, g0_st: MockVllmRs, g1_st: MockVllmRs) -> GrpcReg {
    let g0 = TestGrpcServer::spawn(g0_st).await;
    let g1 = MockVllmRsServer::spawn_with_state(g1_st).await;
    let urls = vec![g0.grpc_url.clone(), g1.grpc_url.clone()];
    let mut config = base_config(
        RoutingMode::Regular {
            worker_urls: urls.clone(),
        },
        policy,
    );
    config.connection_mode = ConnectionMode::Grpc;
    ConfigValidator::validate(&config).unwrap();
    let ctx = create_test_context(config.clone());
    let router = Arc::new(Router::new(urls, &ctx).await.unwrap());
    router.pin_test_token_ids(vec![1, 2, 3]);
    let app = create_test_app_with_context(router, Arc::clone(&ctx), &config);
    let (w0, w1) = (
        worker_by_url(&ctx, &g0.grpc_url),
        worker_by_url(&ctx, &g1.grpc_url),
    );
    (app, ctx, g0, g1, w0, w1)
}

type GrpcPd = (
    AxumRouter,
    Arc<AppContext>,
    TestGrpcServer,
    MockVllmRsServer,
    MockVllmRsServer,
    Arc<dyn Worker>,
    Arc<dyn Worker>,
);

async fn setup_grpc_pd(push: bool, policy: PolicyConfig) -> GrpcPd {
    let p0 = TestGrpcServer::spawn(grpc_prefill_mock("p0", push)).await;
    let p1 = MockVllmRsServer::spawn_with_state(grpc_prefill_mock("p1", push)).await;
    let decode = MockVllmRsServer::spawn().await;
    let config = pd_config(
        vec![(p0.grpc_url.clone(), None), (p1.grpc_url.clone(), None)],
        vec![decode.grpc_url.clone()],
        policy,
    );
    let ctx = create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> = Arc::from(RouterFactory::create_router(&ctx).await.unwrap());
    router
        .as_any()
        .downcast_ref::<VllmPDRouter>()
        .unwrap()
        .pin_test_token_ids(vec![1, 2, 3]);
    let app = create_test_app_with_context(router, Arc::clone(&ctx), &config);
    let (p0_w, p1_w) = (
        worker_by_url(&ctx, &p0.grpc_url),
        worker_by_url(&ctx, &p1.grpc_url),
    );
    (app, ctx, p0, p1, decode, p0_w, p1_w)
}

#[tokio::test]
async fn smetric_regular_grpc_affinity_ttft_spill_and_aborted_no_commit() {
    // Part 1: Streaming & non-streaming warm affinity, TTFT spill, and stalled-client isolation.
    // Budget = 200s * 1 tok/s = 200 linear tokens.
    let (app, ctx, g0, g1, w0, w1) = setup_grpc_regular(
        smetric_linear(200.0, Some(1.0)),
        mock_grpc("grpc-0"),
        mock_grpc("grpc-1"),
    )
    .await;

    let sys = "Regular gRPC SMetric system prompt for warm prefix. ".repeat(3);
    let u1 = "Explain gRPC prefill budgeting concisely. ".repeat(2);
    let t2 = chat_t2(&sys, &u1, "SMetric bounds queued work.", "Next detail.");

    let w = grpc_chat(&app, "1", chat_t1(&sys, &u1), false);
    assert_eq!(warm_on(&ctx, &w1, w).await, "grpc-0");
    with_load_idle(&ctx, &w0, async {
        assert_eq!(grpc_chat(&app, "2", t2.clone(), false).await, "grpc-0");
        assert_eq!(grpc_chat(&app, "2", t2.clone(), true).await, "grpc-0");
    })
    .await;
    assert_eq!((g0.captured_len(), g1.captured().len()), (3, 0));

    // Hold a 1200-char (~310-token > 200-budget) streaming request on g0 -> Turn 2 spills to g1.
    let held = g0.hold(&app, &w1, user_msg("G".repeat(1200)), true).await;
    assert_eq!(w0.load(), 1);
    assert_eq!(grpc_chat(&app, "2", t2, false).await, "grpc-1");
    assert_eq!(g1.captured().len(), 1);
    g0.release_ok(&ctx, held).await;

    // Streaming Turn 1 commits to g0's prefix tree.
    let s_sys = "Streaming regular gRPC warm prompt. ".repeat(4);
    let s_u = "Confirm streaming commits cleanly. ".repeat(2);
    let st2 = chat_t2(&s_sys, &s_u, "Confirmed.", "Follow up.");
    let sw = grpc_chat(&app, "1", chat_t1(&s_sys, &s_u), true);
    assert_eq!(warm_on(&ctx, &w1, sw).await, "grpc-0");
    with_load_idle(&ctx, &w0, async {
        assert_eq!(grpc_chat(&app, "2", st2.clone(), false).await, "grpc-0");
    })
    .await;

    // Stalled-client isolation: g0 emits 1 output frame then holds tail while HTTP SSE stays unread;
    // producer releases w0's pending prefill work while `w0.load()` stays 1.
    let stalled = with_muted(&w1, async {
        g0.st.hold_next_tail.store(true, Ordering::Release);
        let r = post_chat(&app, "1", user_msg("S".repeat(1200)), true).await;
        assert_eq!((r.status(), w0.load()), (StatusCode::OK, 1));
        r
    })
    .await;
    poll_until!(
        "gRPC streaming producer did not release pending work for stalled client within 2s",
        {
            g1.state.failures_remaining.store(1, Ordering::Relaxed);
            let probe = post_chat(&app, "2", st2.clone(), false).await;
            if probe.status() == StatusCode::OK {
                assert_eq!(
                    body_json(probe).await["choices"][0]["message"]["content"],
                    "grpc-0"
                );
                true
            } else {
                assert_eq!(probe.status(), StatusCode::SERVICE_UNAVAILABLE);
                false
            }
        }
    );
    g1.state.failures_remaining.store(0, Ordering::Relaxed);
    assert_eq!(w0.load(), 1, "unread gRPC stream must keep load pinned");
    drop(stalled);
    wait_until_idle(&ctx).await;
    assert_eq!(w0.load(), 0);

    // Part 2: 0-token non-streaming gRPC `FinishReason::Aborted` (HTTP 200) must NOT commit.
    let abort_state = MockVllmRs {
        reply_text: "grpc-abort-0".into(),
        frames: Some(vec![(String::new(), vec![])]),
        aborted_finishes_remaining: Arc::new(AtomicUsize::new(1)),
        ..Default::default()
    };
    let (app, ctx, g0_ab, g1_ok, w0, w1) =
        setup_grpc_regular(smetric(), abort_state, mock_grpc("grpc-ok-1")).await;
    let ab_sys = "Aborted zero-token gRPC system prompt. ".repeat(5);
    let ab_u = "Must not commit when aborted before output. ".repeat(3);
    warm_on(&ctx, &w1, async {
        let val = body_json(post_chat(&app, "1", chat_t1(&ab_sys, &ab_u), false).await).await;
        assert_eq!(val["choices"][0]["finish_reason"], "abort");
        assert_eq!(val["usage"]["completion_tokens"], 0);
        assert_eq!(g0_ab.captured_len(), 1);
    })
    .await;
    let ab_t2 = chat_t2(&ab_sys, &ab_u, "Retry turn.", "Continue.");
    with_load_idle(&ctx, &w0, async {
        assert_eq!(grpc_chat(&app, "2", ab_t2, false).await, "grpc-ok-1");
        assert_eq!((g0_ab.captured_len(), g1_ok.captured().len()), (1, 1));
    })
    .await;
}

#[tokio::test]
async fn smetric_pd_grpc_affinity_ttft_spill_and_failed_prefill_no_commit() {
    let w_sys = "gRPC PD warm prefill system history. ".repeat(4);
    let w_u = "Preserve prefill affinity under light load. ".repeat(2);
    let (wt1, wt2) = (
        chat_t1(&w_sys, &w_u),
        chat_t2(&w_sys, &w_u, "Prefill cached on p0.", "Next step."),
    );

    for push in [false, true] {
        let (app, ctx, p0, p1, decode, p0_w, p1_w) =
            setup_grpc_pd(push, smetric_linear(200.0, Some(1.0))).await;
        let counts = || (p0.captured_len(), p1.captured().len());
        if push {
            for (mute, tag) in [(&p1_w, "init-p0"), (&p0_w, "init-p1")] {
                warm_on(&ctx, mute, chat_ok(&app, "1", user_msg(tag))).await;
            }
        }

        // 1. Warm prefill affinity keeps Turn 2 on p0 while a small prefill is held.
        let ((c0, c1), cd) = (counts(), decode.captured().len());
        warm_on(&ctx, &p1_w, chat_ok(&app, "1", wt1.clone())).await;
        assert_eq!(p0.captured_len(), c0 + 1, "push={push}");

        let holder = p0.hold(&app, &p1_w, user_msg("s".repeat(80)), false).await;
        if push {
            // In NIXL push mode (`process_grpc_concurrent`), decode starts while p0 is held.
            poll_until!(
                "concurrent decode did not start while p0 was held",
                decode.captured().len() >= cd + 2
            );
        }
        chat_ok(&app, "2", wt2.clone()).await;
        assert_eq!((counts(), p0_w.load()), ((c0 + 2, c1), 1), "push={push}");
        p0.release_ok(&ctx, holder).await;
        assert_eq!(
            (counts(), decode.captured().len()),
            ((c0 + 3, c1), cd + 3),
            "push={push}"
        );

        // 2. Overloaded p0 (1200-char ~310-token > 200-budget prefill held) spills to p1.
        let (c0, c1) = counts();
        let holder = p0
            .hold(&app, &p1_w, user_msg("L".repeat(1200)), false)
            .await;
        chat_ok(&app, "2", wt2.clone()).await;
        assert_eq!(counts(), (c0, c1 + 1), "push={push}");
        p0.release_ok(&ctx, holder).await;
        assert_eq!(p0.captured_len(), c0 + 1, "push={push}");

        // 3. Failed (503) and aborted (502) gRPC prefills must not commit to p0's tree.
        let ((c0, c1), cd) = (counts(), decode.captured().len());
        let fail_s = "gRPC PD failed prefill system prompt. ".repeat(4);
        let ab_s = "gRPC PD aborted prefill system prompt. ".repeat(4);

        for (i, (counter, sys, user, status)) in [
            (
                &p0.st.inner.failures_remaining,
                &fail_s,
                "failing prefill",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                &p0.st.inner.aborted_finishes_remaining,
                &ab_s,
                "aborted prefill",
                StatusCode::BAD_GATEWAY,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            counter.store(1, Ordering::Relaxed);
            warm_on(&ctx, &p1_w, async {
                let r = post_chat(&app, "1", chat_t1(sys, user), false).await;
                assert_eq!(r.status(), status, "push={push}");
            })
            .await;
            assert_eq!(p0.captured_len(), c0 + i + 1, "push={push}");
            if !push {
                assert_eq!(decode.captured().len(), cd);
            }
        }

        let holder = p0.hold(&app, &p1_w, user_msg("h".repeat(80)), false).await;
        for (i, (sys, u)) in [(fail_s, "failing prefill"), (ab_s, "aborted prefill")]
            .into_iter()
            .enumerate()
        {
            chat_ok(&app, "2", chat_t2(&sys, u, "none", "retry")).await;
            assert_eq!(counts(), (c0 + 2, c1 + i + 1), "push={push}");
        }
        p0.release_ok(&ctx, holder).await;
    }
}

#[tokio::test]
async fn smetric_route_transparent_non_stream_and_stalled_stream() {
    // Budget = 100s * 1 tok/s = 100 linear tokens.
    let c = HttpCluster::new(smetric_linear(100.0, Some(1.0))).await;

    // 1. Direct non-stream 200 OK holds load until body EOF, commits prefix, and releases load.
    let dir_p = "transparent direct non-stream prefix ".repeat(8); // 296 chars -> 74 tokens
    c.warm(&c.w1, async {
        let body = json!({"model": "test-model", "prompt": dir_p, "max_tokens": 2});
        let resp = c.tr("1", body).await;
        assert_eq!((resp.status(), c.w0.load()), (StatusCode::OK, 1));
        assert_eq!(json_id(resp).await, "worker-0");
    })
    .await;
    assert_eq!(c.w0.load(), 0);
    c.with_load(&c.w0, async {
        assert_eq!(c.tr_id("2", format!("{dir_p}follow")).await, "worker-0");
    })
    .await;

    // 2. Direct non-stream 5xx releases load and does not commit.
    let fail_p = "transparent direct failed prefix ".repeat(8);
    c.warm(&c.w1, async {
        let body = json!({"model": "test-model", "prompt": fail_p, "max_tokens": 2, "fail": true});
        let resp = c.tr("1", body).await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = body_bytes(resp).await;
    })
    .await;
    assert_eq!(c.w0.load(), 0);
    c.with_load(&c.w0, async {
        assert_eq!(c.tr_id("2", format!("{fail_p}retry")).await, "worker-1");
    })
    .await;

    // 3. Stalled streaming client through `route_transparent`: upstream producer releases pending
    //    work on first SSE token while `w0.load()` stays 1 until dropped.
    let stalled = with_muted(&c.w1, async {
        let body = json!({"model": "test-model", "prompt": "T".repeat(600), "max_tokens": 2, "stream": true, "hold": true});
        let r = c.tr("1", body).await;
        assert_eq!((r.status(), c.w0.load()), (StatusCode::OK, 1));
        assert_eq!(c.last_ae(0).as_deref(), Some("identity"));
        r
    })
    .await;

    poll_until!(
        "transparent streaming producer did not release pending work for stalled client within 2s",
        {
            let body = json!({"model": "test-model", "prompt": format!("{dir_p}probe"), "max_tokens": 1, "fail": true});
            let probe = c.tr("2", body).await;
            assert_eq!(probe.status(), StatusCode::INTERNAL_SERVER_ERROR);
            body_bytes(probe).await.as_ref() == b"worker-0"
        }
    );
    assert_eq!(c.w0.load(), 1, "unread stream must keep worker load pinned");
    assert_eq!(c.tr_id("2", format!("{dir_p}stalled")).await, "worker-0");
    assert_eq!(c.w0.load(), 1);

    drop(stalled);
    c.idle().await;
    assert_eq!(c.w0.load(), 0);
}
