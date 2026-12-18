#![cfg(all(feature = "cpu", feature = "ready"))]

use std::{sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{header::CONTENT_TYPE, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post as axum_post},
    Json, Router,
};
use metrics_exporter_prometheus::PrometheusHandle;
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use tokio_stream::wrappers::ReceiverStream;
use vllm_router_rs::{
    config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode},
    metrics::install_prometheus_recorder,
    middleware::QueuedRequest,
    routers::{RouterFactory, RouterTrait},
    server::{build_app, AppContext, AppState},
};

const COMPLETIONS: &str = "/v1/completions";
const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";

struct Server {
    url: String,
    task: JoinHandle<()>,
}

impl Server {
    async fn start(app: Router) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { url, task }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Call {
    request: Value,
    respond: oneshot::Sender<Response>,
}

struct Worker {
    server: Server,
    calls: mpsc::Receiver<Call>,
}

impl Worker {
    async fn start() -> Self {
        let (tx, calls) = mpsc::channel(8);
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/query",
                get(|| async { Json(json!({"0":{"engine_id":"mock-p"}})) }),
            )
            .route(
                "/get_server_info",
                get(|| async { Json(json!({"model_id":"test-model","data_parallel_size":1})) }),
            )
            .route(
                "/metrics",
                get(|| async {
                    concat!(
                        "vllm:kv_cache_usage_perc{engine=\"0\"} 0\n",
                        "vllm:num_requests_running{engine=\"0\"} 0\n",
                        "vllm:num_requests_waiting{engine=\"0\"} 0\n",
                    )
                }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"object":"list","data":[{"id":"test-model","object":"model"}]}))
                }),
            )
            .route(COMPLETIONS, axum_post(mock))
            .route(CHAT, axum_post(mock))
            .route(RESPONSES, axum_post(mock))
            .route("/generate", axum_post(mock))
            .route("/v1/completions/render", axum_post(mock))
            .with_state(tx);
        Self {
            server: Server::start(app).await,
            calls,
        }
    }

    async fn call(&mut self) -> Call {
        self.calls.recv().await.unwrap()
    }
}

async fn mock(State(tx): State<mpsc::Sender<Call>>, Json(request): Json<Value>) -> Response {
    let (respond, rx) = oneshot::channel();
    tx.send(Call { request, respond }).await.unwrap();
    rx.await
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn router(config: RouterConfig, queue: Option<mpsc::Sender<QueuedRequest>>) -> Server {
    let context = Arc::new(
        AppContext::new(
            config.clone(),
            reqwest::Client::builder()
                .timeout(Duration::from_secs(20))
                .build()
                .unwrap(),
            config.max_concurrent_requests,
            Some(1),
            vec![],
        )
        .unwrap(),
    );
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&context).await.unwrap());
    Server::start(build_app(
        Arc::new(AppState {
            router,
            context,
            concurrency_queue_tx: queue,
            router_manager: None,
        }),
        1024 * 1024,
        vec![],
        vec![],
        false,
    ))
    .await
}

fn config(mode: RoutingMode) -> RouterConfig {
    RouterConfig {
        mode,
        policy: PolicyConfig::RoundRobin,
        worker_startup_timeout_secs: 5,
        retry: vllm_router_rs::config::RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            jitter_factor: 0.,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn post(server: &Server, path: &str, body: Value) -> JoinHandle<reqwest::Response> {
    let url = format!("{}{path}", server.url);
    tokio::spawn(async move {
        reqwest::Client::new()
            .post(url)
            .json(&body)
            .send()
            .await
            .unwrap()
    })
}

type SseTx = mpsc::Sender<Result<Bytes, std::io::Error>>;

fn stream_reply(call: Call) -> SseTx {
    let (tx, rx) = mpsc::channel(8);
    call.respond
        .send(
            (
                [(CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(ReceiverStream::new(rx)),
            )
                .into_response(),
        )
        .unwrap();
    tx
}

async fn send(tx: &SseTx, bytes: &'static str) {
    tx.send(Ok(Bytes::from_static(bytes.as_bytes())))
        .await
        .unwrap();
}

async fn read_until(response: &mut reqwest::Response, until: &str) {
    let mut content = Vec::new();
    while !content.ends_with(until.as_bytes()) {
        content.extend(response.chunk().await.unwrap().expect("SSE data"));
    }
}

fn sample(scrape: &str, suffix: &str, labels: &[(&str, &str)]) -> f64 {
    let metric = format!("vllm_router_{suffix}");
    scrape
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(' ')?;
            if key.split('{').next() != Some(metric.as_str())
                || !labels
                    .iter()
                    .all(|(label, value)| key.contains(&format!("{label}=\"{value}\"")))
            {
                return None;
            }
            Some(value.parse::<f64>().unwrap())
        })
        .sum()
}

struct Metrics(PrometheusHandle);

impl Metrics {
    fn start() -> Self {
        Self(install_prometheus_recorder())
    }

    fn scrape(&self) -> String {
        self.0.render()
    }

    async fn wait(&self, cond: impl Fn(&str) -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if cond(&self.scrape()) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }
}

async fn expect_cancel(metrics: &Metrics, stage: &str, stage_total: f64, all: f64) {
    metrics
        .wait(|scrape| {
            sample(scrape, "active_requests", &[]) == 0.
                && sample(scrape, "requests_cancelled_total", &[("stage", stage)]) == stage_total
        })
        .await;
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), all);
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);
}

async fn ordinary(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(
        config(RoutingMode::Regular {
            worker_urls: vec![worker.server.url.clone()],
        }),
        None,
    )
    .await;

    // Streaming happy path: bounded model label, TTFT on first complete output event, usage buckets.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"user-generated-label","prompt":"hi","stream":true,"stream_options":{"include_usage":true}}),
    );
    let call = worker.call().await;
    assert_eq!(call.request["stream"], true);
    let tx = stream_reply(call);
    let mut response = request.await.unwrap();

    send(&tx, "data: {\"choices\":[{\"index\":0,\"text\":\"f").await;
    read_until(&mut response, "\"f").await;
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "active_requests", &[("model", "unknown")]),
        1.
    );
    assert!(!scrape.contains("model=\"user-generated-label\""));
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[]), 0.);

    send(&tx, "irst\"}]}\r\n\r\n").await;
    read_until(&mut response, "}]}\r\n\r\n").await;
    let route = ("route", COMPLETIONS);
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "ttft_seconds_bucket", &[route, ("le", "120")]),
        1.
    );

    send(
        &tx,
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":4}}\n\ndata: [DONE]\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "input_tokens_bucket", &[route, ("le", "16")]),
        0.
    );
    assert_eq!(
        sample(&scrape, "input_tokens_bucket", &[route, ("le", "32")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "output_tokens_bucket", &[route, ("le", "4")]),
        1.
    );

    // Non-streaming retry: one logical active request across retry, no non-stream TTFT.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi"}),
    );
    worker
        .call()
        .await
        .respond
        .send(StatusCode::SERVICE_UNAVAILABLE.into_response())
        .unwrap();
    let call = worker.call().await;
    assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
    call.respond
        .send(
            Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}))
                .into_response(),
        )
        .unwrap();
    let response = request.await.unwrap();
    assert!(response.status().is_success());
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 2.);

    // Streaming client disconnect attributes once to `streaming`.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi","stream":true}),
    );
    let _tx = stream_reply(worker.call().await);
    drop(request.await.unwrap());
    expect_cancel(metrics, "streaming", 1., 1.).await;
}

async fn chat_and_responses(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(
        config(RoutingMode::Regular {
            worker_urls: vec![worker.server.url.clone()],
        }),
        None,
    )
    .await;

    // Chat SSE: metadata does not trigger TTFT; reasoning/content delta does.
    let request = post(
        &router,
        CHAT,
        json!({
            "model":"test-model", "messages":[{"role":"user","content":"hello"}], "stream":true,
            "stream_options":{"include_usage":true},
        }),
    );
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    )
    .await;
    read_until(&mut response, "\"assistant\"}}]}\n\n").await;
    let route = ("route", CHAT);
    assert_eq!(
        sample(&metrics.scrape(), "ttft_seconds_count", &[route]),
        0.
    );
    send(
        &tx,
        concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Think\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 1.);

    // Responses SSE happy path.
    let request = post(
        &router,
        RESPONSES,
        json!({"model":"test-model","input":"hello","stream":true}),
    );
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\"}}\n\n",
    )
    .await;
    read_until(&mut response, "\"message\"}}\n\n").await;
    let route = ("route", RESPONSES);
    assert_eq!(
        sample(&metrics.scrape(), "ttft_seconds_count", &[route]),
        0.
    );
    send(
        &tx,
        concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":8,\"output_tokens\":1}}}\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "output_tokens_bucket", &[route, ("le", "1")]),
        1.
    );
}

async fn queue_and_routing_cancellation(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let mode = RoutingMode::Regular {
        worker_urls: vec![worker.server.url.clone()],
    };
    let (queue, mut pending) = mpsc::channel(1);
    let queued_router = router(
        RouterConfig {
            max_concurrent_requests: 0,
            ..config(mode.clone())
        },
        Some(queue),
    )
    .await;

    let request = post(
        &queued_router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"queued"}),
    );
    let _queued = pending.recv().await.unwrap();
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "queued", 1., 2.).await;

    // Cache-aware render RPC holds routing open before worker dispatch.
    let routing_router = router(
        RouterConfig {
            policy: PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 10,
                balance_rel_threshold: 2.,
                eviction_interval_secs: 120,
                max_tree_size: 1000,
            },
            ..config(mode)
        },
        None,
    )
    .await;
    let request = post(
        &routing_router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"routing"}),
    );
    let _render = worker.call().await;
    assert_eq!(
        sample(&metrics.scrape(), "stage_requests", &[("stage", "route")]),
        1.
    );
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "routing", 1., 3.).await;
}

fn completion_reply() -> Response {
    Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":6,"completion_tokens":2}}))
        .into_response()
}

fn prefill_reply() -> Response {
    Json(json!({
        "choices":[{"text":"p"}],
        "kv_transfer_params":{
            "transfer_mode":"push","do_remote_prefill":true,
            "remote_engine_id":"mock-P","remote_host":"127.0.0.1","remote_port":1234,"tp_size":1
        }
    }))
    .into_response()
}

fn pd_mode(prefill: &Worker, decode: &Worker) -> RoutingMode {
    RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![(prefill.server.url.clone(), None)],
        decode_urls: vec![decode.server.url.clone()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    }
}

async fn pd(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let mut cfg = config(pd_mode(&prefill, &decode));
    cfg.kv_connector = KvConnector::Nixl;
    let router = router(cfg, None).await;
    let request_body = || json!({"model":"test-model","prompt":"hi","stream":false});

    // Serial P/D: stalled P raises `prefill_dispatch` while `route` stays flat.
    let request = post(&router, COMPLETIONS, request_body());
    let p = prefill.call().await;
    assert!(p.request.get("kv_transfer_params").is_some());
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "prefill_dispatch")]),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[("stage", "route")]), 0.);
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "decode_dispatch")]),
        0.
    );
    assert!(decode.calls.try_recv().is_err());
    p.respond.send(prefill_reply()).unwrap();
    let d = decode.call().await;
    assert!(d.request["kv_transfer_params"].is_object());
    d.respond.send(completion_reply()).unwrap();
    request
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 1.);
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_bucket",
            &[("stage", "prefill_dispatch"), ("le", "240")]
        ),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    // Concurrent NIXL push: P and D stages overlap under one logical request.
    let mut streaming = request_body();
    streaming["stream"] = json!(true);
    let request = post(&router, COMPLETIONS, streaming);
    let (p, d) = tokio::join!(prefill.call(), decode.call());
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 1.);
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "prefill_dispatch")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "decode_dispatch")]),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[("stage", "route")]), 0.);
    p.respond.send(prefill_reply()).unwrap();
    let tx = stream_reply(d);
    let response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "data: {\"choices\":[{\"index\":0,\"text\":\"ok\"}]}\n\ndata: [DONE]\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 2.);
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[("route", COMPLETIONS)]),
        2.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    // Cancellation while both P and D are active attributes to `prefill`.
    let request = post(&router, COMPLETIONS, request_body());
    let (_p, _d) = tokio::join!(prefill.call(), decode.call());
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "prefill", 1., 4.).await;

    // Cancellation after P completes attributes to `decode`.
    let request = post(&router, COMPLETIONS, request_body());
    let (p, _d) = tokio::join!(prefill.call(), decode.call());
    p.respond.send(prefill_reply()).unwrap();
    metrics
        .wait(|scrape| {
            sample(scrape, "stage_requests", &[("stage", "prefill_dispatch")]) == 0.
                && sample(scrape, "stage_requests", &[("stage", "decode_dispatch")]) == 1.
        })
        .await;
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "decode", 1., 5.).await;

    // Native /generate P/D route settles clean non-empty responses as handoff `ok`.
    let before_gen = metrics.scrape();
    let request = post(
        &router,
        "/generate",
        json!({"text":"hi","sampling_params":{"max_new_tokens":4}}),
    );
    let (p, d) = tokio::join!(prefill.call(), decode.call());
    p.respond.send(prefill_reply()).unwrap();
    d.respond
        .send(Json(json!({"text":"ok"})).into_response())
        .unwrap();
    request
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let after_gen = metrics.scrape();
    assert_eq!(
        sample(&after_gen, "pd_handoff_total", &[("result", "ok")])
            - sample(&before_gen, "pd_handoff_total", &[("result", "ok")]),
        1.
    );
    assert_eq!(sample(&after_gen, "active_requests", &[]), 0.);

    // Handoff error outcomes do not count as cancellations.
    for (status, result) in [
        (StatusCode::BAD_REQUEST, "rejected"),
        (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        (StatusCode::INTERNAL_SERVER_ERROR, "failed"),
    ] {
        let request = post(&router, COMPLETIONS, request_body());
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        p.respond.send(prefill_reply()).unwrap();
        d.respond.send(status.into_response()).unwrap();
        request.await.unwrap().bytes().await.unwrap();
        let scrape = metrics.scrape();
        assert_eq!(
            sample(&scrape, "pd_handoff_total", &[("result", result)]),
            1.
        );
        assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 5.);
        assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    }

    // A 200 decode response can carry usage without a valid completion.
    let chat =
        json!({"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":false});
    let usage = json!({"prompt_tokens":6,"completion_tokens":2});
    for (path, body) in [(COMPLETIONS, request_body()), (CHAT, chat)] {
        for reply in [json!({"usage":usage}), json!({"choices":{},"usage":usage})] {
            let before = metrics.scrape();
            let request = post(&router, path, body.clone());
            let (p, d) = tokio::join!(prefill.call(), decode.call());
            p.respond.send(prefill_reply()).unwrap();
            d.respond.send(Json(reply.clone()).into_response()).unwrap();
            let response = request.await.unwrap().error_for_status().unwrap();
            assert_eq!(response.json::<Value>().await.unwrap(), reply);

            let after = metrics.scrape();
            for (result, delta) in [("ok", 0.), ("failed", 1.)] {
                let labels = [("result", result)];
                assert_eq!(
                    sample(&after, "pd_handoff_total", &labels),
                    sample(&before, "pd_handoff_total", &labels) + delta,
                    "{path} {reply} {result}"
                );
            }
            for key in ["input_tokens_count", "output_tokens_count"] {
                assert_eq!(sample(&after, key, &[]), sample(&before, key, &[]));
            }
        }
    }
}

async fn program_queue_pauses_route_stage(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let mut cfg = config(pd_mode(&prefill, &decode));
    cfg.program_scheduling = Some(
        serde_json::from_value(json!({
            "token_capacity_per_dp_rank": 64,
            "max_active_programs_per_target": 1,
            "enable_batch_gain_admission": false,
            "decode_buffer_tokens": 8,
            "metrics_interval_seconds": 0.05,
            "queue_timeout_seconds": 20,
            "force_resume_timeout_seconds": 15,
            "pd": {"explicit_ttl": true, "max_prefill_requests_per_target": 1}
        }))
        .unwrap(),
    );
    let router = router(cfg, None).await;
    let body = |program_id| {
        json!({
            "model": "test-model",
            "prompt": (1..=44).collect::<Vec<u32>>(),
            "max_tokens": 8,
            "vllm_xargs": {"agentic_context": {"program_id": program_id, "expected_resume": false}}
        })
    };

    let first = post(&router, COMPLETIONS, body("holding-capacity"));
    prefill.call().await.respond.send(prefill_reply()).unwrap();
    let first_decode = decode.call().await;

    let before = metrics.scrape();
    let queued_before = sample(&before, "requests_cancelled_total", &[("stage", "queued")]);
    let second = post(&router, COMPLETIONS, body("queued-program"));
    metrics
        .wait(|s| {
            sample(s, "active_requests", &[]) == 2.
                && sample(s, "stage_requests", &[("stage", "route")]) == 0.
        })
        .await;
    assert!(prefill.calls.try_recv().is_err());
    second.abort();
    let _ = second.await;
    metrics
        .wait(|s| {
            sample(s, "active_requests", &[]) == 1.
                && sample(s, "requests_cancelled_total", &[("stage", "queued")])
                    == queued_before + 1.
        })
        .await;

    first_decode.respond.send(completion_reply()).unwrap();
    first
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 0.);
}

async fn igw_http_with_unrelated_grpc_worker(metrics: &Metrics) {
    use vllm_router_rs::routers::router_manager::{RouterId, RouterManager};

    let mut http = Worker::start().await;
    let cfg = RouterConfig {
        enable_igw: true,
        ..config(RoutingMode::Regular {
            worker_urls: vec![],
        })
    };
    let client = reqwest::Client::new();
    let context = Arc::new(
        AppContext::new(
            cfg.clone(),
            client.clone(),
            cfg.max_concurrent_requests,
            Some(1),
            vec![],
        )
        .unwrap(),
    );
    let manager = Arc::new(RouterManager::new(
        cfg,
        client.clone(),
        context.worker_registry.clone(),
        context.policy_registry.clone(),
    ));
    manager.register_router(
        RouterId::new("http-regular".into()),
        Arc::from(
            RouterFactory::create_regular_router(&[], &context)
                .await
                .unwrap(),
        ),
    );
    let app = Server::start(build_app(
        Arc::new(AppState {
            router: manager.clone(),
            context: context.clone(),
            concurrency_queue_tx: None,
            router_manager: Some(manager),
        }),
        1024 * 1024,
        vec![],
        vec![],
        false,
    ))
    .await;
    for (url, model) in [
        (http.server.url.clone(), "test-model"),
        ("grpc://127.0.0.1:1".into(), "other-model"),
    ] {
        client
            .post(format!("{}/workers", app.url))
            .json(&json!({"url":url,"model_id":model,"worker_type":"regular"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
    }

    let before = metrics.scrape();
    let pending = post(
        &app,
        RESPONSES,
        json!({"model":"test-model","input":"hello"}),
    );
    let call = http.call().await;
    assert_eq!(
        sample(
            &metrics.scrape(),
            "active_requests",
            &[("model", "test-model")]
        ),
        1.
    );
    call.respond
        .send(
            Json(json!({"object":"response","status":"completed","usage":{"input_tokens":4,"output_tokens":2}}))
                .into_response(),
        )
        .unwrap();
    pending
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let after = metrics.scrape();
    assert_eq!(
        sample(&after, "input_tokens_count", &[("route", RESPONSES)])
            - sample(&before, "input_tokens_count", &[("route", RESPONSES)]),
        1.
    );
    assert_eq!(sample(&after, "active_requests", &[]), 0.);

    // A request dispatched to the gRPC worker in the same mixed IGW pool must
    // disable metrics without leaking gauges or recording a `route` duration.
    let route_before = sample(
        &after,
        "stage_duration_seconds_count",
        &[("stage", "route")],
    );
    let grpc_reply = post(
        &app,
        RESPONSES,
        json!({"model":"other-model","input":"hello"}),
    )
    .await
    .unwrap();
    let _ = grpc_reply.bytes().await;
    let after_grpc = metrics.scrape();
    assert_eq!(sample(&after_grpc, "active_requests", &[]), 0.);
    assert_eq!(sample(&after_grpc, "stage_requests", &[]), 0.);
    assert_eq!(
        sample(
            &after_grpc,
            "stage_duration_seconds_count",
            &[("stage", "route")]
        ),
        route_before
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn scrape_http_inference_metrics() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let metrics = Metrics::start();
        ordinary(&metrics).await;
        queue_and_routing_cancellation(&metrics).await;
        pd(&metrics).await;
        chat_and_responses(&metrics).await;
        program_queue_pauses_route_stage(&metrics).await;
        igw_http_with_unrelated_grpc_worker(&metrics).await;
    })
    .await
    .unwrap();
}
