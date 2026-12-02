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
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use tokio_stream::wrappers::ReceiverStream;
use vllm_router_rs::{
    config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode},
    metrics::{start_prometheus, PrometheusConfig},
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

struct Metrics(String);

impl Metrics {
    fn start() -> Self {
        let port = portpicker::pick_unused_port().unwrap();
        start_prometheus(PrometheusConfig {
            port,
            host: "127.0.0.1".into(),
        });
        Self(format!("http://127.0.0.1:{port}/metrics"))
    }

    async fn scrape(&self) -> String {
        reqwest::get(&self.0)
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap()
    }

    async fn wait(&self, cond: impl Fn(&str) -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if cond(&self.scrape().await) {
                    return;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
}

async fn igw_http_responses_with_unrelated_grpc_worker(metrics: &Metrics) {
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
    let add = |url: String, model| {
        client
            .post(format!("{}/workers", app.url))
            .json(&json!({"url":url,"model_id":model,"worker_type":"regular"}))
            .send()
    };
    add(http.server.url.clone(), "test-model")
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let body = json!({"object":"response","status":"completed","usage":{"input_tokens":4,"output_tokens":2}});
    let usage = |scrape: &str| sample(scrape, "input_tokens_count", &[("route", RESPONSES)]);
    for grpc in [false, true] {
        if grpc {
            add("grpc://127.0.0.1:1".into(), "other-model")
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            assert_eq!(
                context
                    .worker_registry
                    .get_by_connection(&vllm_router_rs::core::ConnectionMode::Grpc)
                    .len(),
                1
            );
        }
        let before = metrics.scrape().await;
        let pending = post(
            &app,
            RESPONSES,
            json!({"model":"test-model","input":"hello"}),
        );
        let call = http.call().await;
        assert_eq!(call.request["model"], "test-model");
        let in_flight = sample(
            &metrics.scrape().await,
            "active_requests",
            &[("model", "test-model")],
        );
        call.respond
            .send(Json(body.clone()).into_response())
            .unwrap();
        let forwarded: Value = pending
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(forwarded, body);
        assert_eq!(in_flight, 1., "unrelated gRPC worker registered: {grpc}");
        let after = metrics.scrape().await;
        assert_eq!(usage(&after) - usage(&before), 1.);
        assert_eq!(sample(&after, "active_requests", &[]), 0.);
    }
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
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "active_requests", &[]), 1.);
    assert!(!scrape.contains("model=\"user-generated-label\""));
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[]), 0.);

    send(&tx, "irst\",\"token_ids\":[42]}]}\r\n\r\n").await;
    read_until(&mut response, "}]}\r\n\r\n").await;
    let scrape = metrics.scrape().await;
    let route = ("route", COMPLETIONS);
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
        "data: {\"choices\":[{\"index\":0,\"text\":\"two\",\"token_ids\":[43]}]}\n\n",
    )
    .await;
    read_until(&mut response, "\n\n").await;
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "itl_seconds_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "itl_seconds_bucket", &[route, ("le", "5")]),
        1.
    );

    send(
        &tx,
        concat!(
            "data: {\"choices\":[{\"index\":0,\"text\":\"a\",\"token_ids\":[44]}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"text\":\"b\",\"token_ids\":[45]}]}\n\n",
        ),
    )
    .await;
    read_until(&mut response, "[45]}]}\n\n").await;
    send(&tx, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":4}}\n\ndata: [DONE]\n\n").await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "itl_seconds_count", &[route]), 1.);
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

    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi","stream":true}),
    );
    let tx = stream_reply(worker.call().await);
    // A success-looking payload, even a terminal marker, is not enough until EOF.
    send(&tx, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":99,\"completion_tokens\":9}}\n\ndata: [DONE]\n\n").await;
    let mut response = request.await.unwrap();
    read_until(&mut response, "[DONE]\n\n").await;
    send(
        &tx,
        "event: error\ndata: {\"error\":{\"message\":\"failed\"}}\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 0.);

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
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "active_requests", &[]), 1.);
    call.respond.send(Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":5,"completion_tokens":1}})).into_response()).unwrap();
    let response = request.await.unwrap();
    assert!(response.status().is_success());
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 2.);

    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi","stream":true}),
    );
    let _tx = stream_reply(worker.call().await);
    drop(request.await.unwrap());
    metrics
        .wait(|scrape| sample(scrape, "active_requests", &[]) == 0.)
        .await;
    let scrape = metrics.scrape().await;
    assert_eq!(
        sample(
            &scrape,
            "requests_cancelled_total",
            &[("stage", "streaming")]
        ),
        1.
    );
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 1.);
}

async fn expect_cancel(metrics: &Metrics, stage: &str, stage_total: f64, all: f64) {
    metrics
        .wait(|scrape| {
            sample(scrape, "active_requests", &[]) == 0.
                && sample(scrape, "requests_cancelled_total", &[("stage", stage)]) == stage_total
        })
        .await;
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), all);
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);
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

    // The real HTTP cache-aware prepare RPC holds routing open until its
    // response. It is not yet a generation request to a selected worker.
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
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "stage_requests", &[("stage", "route")]), 1.);
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "routing", 1., 3.).await;
}

fn completion_reply() -> Response {
    Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":6,"completion_tokens":2}}))
        .into_response()
}

fn prefill_payload() -> Value {
    json!({
        "choices":[{"text":"p"}],
        "kv_transfer_params":{
            "transfer_mode":"push","do_remote_prefill":true,
            "remote_engine_id":"mock-P","remote_host":"127.0.0.1","remote_port":1234,"tp_size":1
        }
    })
}

fn prefill_reply() -> Response {
    Json(prefill_payload()).into_response()
}

async fn pd(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    let request_body = || json!({"model":"test-model","prompt":"hi","stream":false});

    let request = post(&router, COMPLETIONS, request_body());
    let p = prefill.call().await;
    assert!(p.request.get("kv_transfer_params").is_some());
    let scrape = metrics.scrape().await;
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
    let response = request.await.unwrap().error_for_status().unwrap();
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 1.);
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_count",
            &[("stage", "prefill_dispatch")]
        ),
        1.
    );
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_bucket",
            &[("stage", "prefill_dispatch"), ("le", "240")]
        ),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    // The preceding P response learned a NIXL push address. Both workers
    // now receive the same logical request before either replies.
    let mut streaming = request_body();
    streaming["stream"] = json!(true);
    let request = post(&router, COMPLETIONS, streaming);
    let (p, d) = tokio::join!(prefill.call(), decode.call());
    let scrape = metrics.scrape().await;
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
    let mut response = request.await.unwrap().error_for_status().unwrap();
    // The P/D usage rewriter yields one frame per SSE event even if both
    // arrived together. That rewrite must not invent a token interval.
    send(
        &tx,
        concat!(
            "data: {\"choices\":[{\"index\":0,\"text\":\"co\",\"token_ids\":[8]}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"text\":\"alesced\",\"token_ids\":[9]}]}\n\n",
        ),
    )
    .await;
    read_until(&mut response, "[9]}]}\n\n").await;
    let route = ("route", COMPLETIONS);
    assert_eq!(
        sample(&metrics.scrape().await, "itl_seconds_count", &[route]),
        1.
    );
    for (token, frame) in [
        (
            "[10]}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"text\":\" next\",\"token_ids\":[10]}]}\n\n",
        ),
        (
            "[11]}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"text\":\" single\",\"token_ids\":[11]}]}\n\n",
        ),
    ] {
        send(&tx, frame).await;
        read_until(&mut response, token).await;
    }
    send(&tx, "data: [DONE]\n\n").await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "itl_seconds_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 2.);
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[("route", COMPLETIONS)]),
        2.
    );
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_count",
            &[("stage", "prefill_dispatch")]
        ),
        2.
    );
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_count",
            &[("stage", "decode_dispatch")]
        ),
        2.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    let request = post(&router, COMPLETIONS, request_body());
    let (_p, _d) = tokio::join!(prefill.call(), decode.call());
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "prefill", 1., 4.).await;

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
        let scrape = metrics.scrape().await;
        assert_eq!(
            sample(&scrape, "pd_handoff_total", &[("result", result)]),
            1.
        );
        assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 2.);
        assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 5.);
        assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    }
}

async fn parallel_pd_failure_settlement(metrics: &Metrics) {
    let mut p = Worker::start().await;
    let mut d = Worker::start().await;
    let app = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(p.server.url.clone(), None)],
            decode_urls: vec![d.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    let request = || {
        post(
            &app,
            COMPLETIONS,
            json!({"model":"test-model","prompt":"hi"}),
        )
    };
    let handoff = |s: &str, result| sample(s, "pd_handoff_total", &[("result", result)]);
    let seed = request();
    p.call().await.respond.send(prefill_reply()).unwrap();
    d.call().await.respond.send(completion_reply()).unwrap();
    seed.await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();

    let p_dispatch = [("stage", "prefill_dispatch")];
    let d_dispatch = [("stage", "decode_dispatch")];
    for (status, result) in [
        (StatusCode::TOO_MANY_REQUESTS, "rejected"),
        (StatusCode::GATEWAY_TIMEOUT, "timeout"),
    ] {
        let before = metrics.scrape().await;
        let pending = request();
        let (_held_prefill, decode) = tokio::join!(p.call(), d.call());
        decode.respond.send(status.into_response()).unwrap();
        // D headers have reached the Router, but P still gates its response.
        metrics
            .wait(|s| {
                sample(s, "stage_requests", &p_dispatch) == 1.
                    && sample(s, "stage_requests", &d_dispatch) == 0.
                    && sample(s, "active_requests", &[]) == 1.
            })
            .await;
        pending.abort();
        let _ = pending.await;
        metrics
            .wait(|s| {
                sample(s, "active_requests", &[]) == 0. && sample(s, "stage_requests", &[]) == 0.
            })
            .await;
        let after = metrics.scrape().await;
        assert_eq!(handoff(&after, result) - handoff(&before, result), 1.);
        assert_eq!(
            sample(&after, "pd_handoff_total", &[]) - sample(&before, "pd_handoff_total", &[]),
            1.
        );
        assert_eq!(
            sample(&after, "requests_cancelled_total", &[]),
            sample(&before, "requests_cancelled_total", &[])
        );
    }

    // If both legs failed, preserve the existing Prefill error priority and
    // emit only one result, even when Decode headers arrived first.
    let before = metrics.scrape().await;
    let pending = request();
    let (prefill, decode) = tokio::join!(p.call(), d.call());
    decode
        .respond
        .send(StatusCode::GATEWAY_TIMEOUT.into_response())
        .unwrap();
    metrics
        .wait(|s| {
            sample(s, "stage_requests", &p_dispatch) == 1.
                && sample(s, "stage_requests", &d_dispatch) == 0.
        })
        .await;
    prefill
        .respond
        .send(StatusCode::BAD_REQUEST.into_response())
        .unwrap();
    let reply = pending.await.unwrap();
    assert_eq!(reply.status(), StatusCode::BAD_REQUEST);
    reply.bytes().await.unwrap();
    let after = metrics.scrape().await;
    assert_eq!(
        handoff(&after, "rejected") - handoff(&before, "rejected"),
        1.
    );
    assert_eq!(
        sample(&after, "pd_handoff_total", &[]) - sample(&before, "pd_handoff_total", &[]),
        1.
    );

    for bad_prefill in [
        ([(CONTENT_TYPE, "application/json")], "{").into_response(),
        Json(json!({"error":{"message":"Prefill could not complete"}})).into_response(),
    ] {
        let before = metrics.scrape().await;
        let pending = request();
        let (prefill, decode) = tokio::join!(p.call(), d.call());
        prefill.respond.send(bad_prefill).unwrap();
        decode.respond.send(completion_reply()).unwrap();
        let body: Value = pending
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(body["choices"][0]["text"], "ok");
        let after = metrics.scrape().await;
        assert_eq!(handoff(&after, "failed") - handoff(&before, "failed"), 1.);
        assert_eq!(
            sample(&after, "pd_handoff_total", &[]) - sample(&before, "pd_handoff_total", &[]),
            1.
        );
    }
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
    send(&tx, concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"function\":{\"name\":\"weather\",\"arguments\":\"\"}}]}}]}\n\n",
    )).await;
    read_until(&mut response, "\"arguments\":\"\"}}]}}]}\n\n").await;
    let route = ("route", CHAT);
    assert_eq!(
        sample(&metrics.scrape().await, "ttft_seconds_count", &[route]),
        0.
    );
    send(&tx, "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Think\"},\"token_ids\":[7]}]}\n\n").await;
    read_until(&mut response, "[7]}]}\n\n").await;
    send(&tx, "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\"}}]},\"token_ids\":[8]}]}\n\n").await;
    read_until(&mut response, "[8]}]}\n\n").await;
    send(&tx, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n").await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "itl_seconds_count", &[route]), 1.);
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

    let request = post(
        &router,
        CHAT,
        json!({
            "model":"test-model", "messages":[{"role":"user","content":"echo me"}],
            "stream":true, "echo":true,
        }),
    );
    let tx = stream_reply(worker.call().await);
    send(&tx, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"echo me\"},\"token_ids\":[9]}]}\n\ndata: [DONE]\n\n").await;
    drop(tx);
    request
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);

    // A worker can send SSE with Content-Length instead of chunked
    // framing. Hyper must still let the Router observe the terminal poll.
    let request = post(
        &router,
        CHAT,
        json!({
            "model":"test-model", "messages":[{"role":"user","content":"hello"}], "stream":true,
            "stream_options":{"include_usage":true},
        }),
    );
    worker
        .call()
        .await
        .respond
        .send(
            (
                [(CONTENT_TYPE, "text/event-stream")],
                concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        ),
            )
                .into_response(),
        )
        .unwrap();
    request
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 2.);

    let responses_request = || json!({"model":"test-model","input":"hello","stream":true});
    let request = post(&router, RESPONSES, responses_request());
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(&tx, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\"}}\n\n").await;
    read_until(&mut response, "\"message\"}}\n\n").await;
    let route = ("route", RESPONSES);
    assert_eq!(
        sample(&metrics.scrape().await, "ttft_seconds_count", &[route]),
        0.
    );
    send(&tx, concat!(
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":8,\"output_tokens\":1}}}\n\n",
    )).await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape().await;
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "itl_seconds_count", &[route]), 0.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "output_tokens_bucket", &[route, ("le", "1")]),
        1.
    );

    // An incomplete upstream HTTP body after a success-looking terminal
    // usage frame must not count as successful usage or client cancellation.
    let request = post(&router, RESPONSES, responses_request());
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(&tx, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":98,\"output_tokens\":99}}}\n\n").await;
    read_until(&mut response, "99}}}\n\n").await;
    tx.send(Err(std::io::Error::other(
        "worker dropped its response body",
    )))
    .await
    .unwrap();
    drop(tx);
    assert!(response.bytes().await.is_err());
    let scrape = metrics.scrape().await;
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 5.);
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
}

async fn pd_responses_terminal(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    let route = ("route", RESPONSES);
    let before = metrics.scrape().await;
    let handoff = |scrape: &str, result| sample(scrape, "pd_handoff_total", &[("result", result)]);
    let mut ok = handoff(&before, "ok");
    let mut failed = handoff(&before, "failed");
    let mut usage = sample(&before, "input_tokens_count", &[route]);
    for (event, success, has_usage) in [
        (r#"{"type":"response.completed"}"#, false, false),
        (
            r#"{"type":"response.completed","response":null}"#,
            false,
            false,
        ),
        (
            r#"{"type":"response.completed","response":"not an object"}"#,
            false,
            false,
        ),
        (
            r#"{"type":"response.completed","response":[]}"#,
            false,
            false,
        ),
        (
            r#"{"type":"response.completed","response":{"status":"queued","usage":{"input_tokens":4,"output_tokens":1}}}"#,
            false,
            false,
        ),
        (
            r#"{"type":"response.completed","response":{"status":"in_progress","usage":{"input_tokens":4,"output_tokens":1}}}"#,
            false,
            false,
        ),
        (
            r#"{"type":"response.completed","response":{"status":"completed"}}"#,
            true,
            false,
        ),
        (
            r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":4,"output_tokens":1}}}"#,
            true,
            true,
        ),
    ] {
        let request = post(
            &router,
            RESPONSES,
            json!({"model":"test-model","input":"hello","stream":true}),
        );
        prefill.call().await.respond.send(prefill_reply()).unwrap();
        let tx = stream_reply(decode.call().await);
        // A genuine progress event is allowed before the terminal event.
        send(&tx, "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"status\":\"in_progress\"}}\n\n").await;
        tx.send(Ok(Bytes::from(format!(
            "event: response.completed\ndata: {event}\n\n"
        ))))
        .await
        .unwrap();
        drop(tx);
        request
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
        ok += f64::from(u8::from(success));
        failed += f64::from(u8::from(!success));
        usage += f64::from(u8::from(has_usage));
        let scrape = metrics.scrape().await;
        assert_eq!(handoff(&scrape, "ok"), ok, "{event}");
        assert_eq!(handoff(&scrape, "failed"), failed, "{event}");
        assert_eq!(
            sample(&scrape, "input_tokens_count", &[route]),
            usage,
            "{event}"
        );
        assert_eq!(
            sample(&scrape, "output_tokens_count", &[route]),
            usage,
            "{event}"
        );
        assert_eq!(
            sample(&scrape, "requests_cancelled_total", &[]),
            sample(&before, "requests_cancelled_total", &[]),
            "{event}"
        );
    }
}

async fn pd_responses_output_cap(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    let capped = json!({
        "id":"resp-d","object":"response","status":"incomplete",
        "incomplete_details":{"reason":"max_output_tokens"},
        "output":[{"id":"msg","type":"message","role":"assistant","status":"incomplete",
            "content":[{"type":"output_text","text":"two tokens","annotations":[]}]}],
        "usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}
    });
    let mut filtered = capped.clone();
    filtered["incomplete_details"]["reason"] = json!("content_filter");
    let mut without_reason = capped.clone();
    without_reason["incomplete_details"] = Value::Null;
    let mut without_usage = capped.clone();
    without_usage["usage"] = Value::Null;
    let mut with_error = capped.clone();
    with_error["error"] = json!({"code":"server_error","message":"generation failed"});
    // vLLM sends response.completed with the actual status inside response.
    // Other Responses implementations may emit response.incomplete.
    for (event, response, trailing_error, success, usage) in [
        (None, &capped, false, true, true),
        (None, &with_error, false, false, false),
        (None, &without_reason, false, false, false),
        (Some("response.completed"), &capped, false, true, true),
        (Some("response.incomplete"), &capped, false, true, true),
        (
            Some("response.incomplete"),
            &without_usage,
            false,
            true,
            false,
        ),
        (Some("response.incomplete"), &filtered, false, false, false),
        (Some("response.completed"), &capped, true, false, false),
    ] {
        let before = metrics.scrape().await;
        let request = post(
            &router,
            RESPONSES,
            json!({"model":"test-model","input":"hello","max_output_tokens":2,"stream":event.is_some()}),
        );
        let p = prefill.call().await;
        p.respond.send(prefill_reply()).unwrap();
        let d = decode.call().await;
        assert_eq!(d.request["max_output_tokens"], 2);
        assert!(d.request["kv_transfer_params"].is_object());
        if let Some(event) = event {
            let tx = stream_reply(d);
            send(&tx, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"two tokens\"}\n\n").await;
            tx.send(Ok(Bytes::from(format!(
                "event: {event}\ndata: {}\n\n",
                json!({"type":event,"response":response})
            ))))
            .await
            .unwrap();
            if trailing_error {
                send(&tx, "event: error\ndata: {\"type\":\"error\",\"message\":\"generation failed\"}\n\n").await;
            }
        } else {
            d.respond
                .send(Json(response.clone()).into_response())
                .unwrap();
        }
        let body = request
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap();
        let result: Value = if let Some(event) = event {
            let header = format!("event: {event}");
            let terminal = body
                .lines()
                .skip_while(|line| *line != header)
                .nth(1)
                .and_then(|line| line.strip_prefix("data: "))
                .expect("the terminal event must reach the client");
            assert!(!trailing_error || body.contains("event: error"));
            serde_json::from_str::<Value>(terminal).unwrap()["response"].clone()
        } else {
            serde_json::from_str(&body).unwrap()
        };
        assert_eq!(result, *response);
        let after = metrics.scrape().await;
        let delta =
            |metric, labels| sample(&after, metric, labels) - sample(&before, metric, labels);
        assert_eq!(
            (
                delta("pd_handoff_total", &[("result", "ok")]),
                delta("pd_handoff_total", &[("result", "failed")]),
                delta("input_tokens_count", &[("route", RESPONSES)]),
                delta("output_tokens_count", &[("route", RESPONSES)]),
                delta("requests_cancelled_total", &[]),
            ),
            (
                f64::from(u8::from(success)),
                f64::from(u8::from(!success)),
                f64::from(u8::from(usage)),
                f64::from(u8::from(usage)),
                0.
            ),
            "{event:?}: {response}, trailing error: {trailing_error}"
        );
    }
}

async fn pd_background_responses(metrics: &Metrics, connector: KvConnector) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let concurrent = matches!(connector, KvConnector::Nixl);
    let bootstrap_port = (!concurrent).then(|| {
        url::Url::parse(&prefill.server.url)
            .unwrap()
            .port()
            .unwrap()
    });
    let mut cfg = config(RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![(prefill.server.url.clone(), bootstrap_port)],
        decode_urls: vec![decode.server.url.clone()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    });
    cfg.kv_connector = connector;
    let router = router(cfg, None).await;
    if concurrent {
        // Learn the NIXL engine's push identity on a foreground request.
        let seed = post(
            &router,
            COMPLETIONS,
            json!({"model":"test-model","prompt":"seed"}),
        );
        prefill.call().await.respond.send(prefill_reply()).unwrap();
        decode
            .call()
            .await
            .respond
            .send(completion_reply())
            .unwrap();
        seed.await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
    }

    for (p_status, d_status, ok, failed, usage) in [
        ("queued", "queued", 0., 0., 0.),
        ("completed", "queued", 0., 0., 0.),
        ("completed", "in_progress", 0., 0., 0.),
        ("queued", "completed", 0., 0., 1.),
        ("queued", "failed", 0., 1., 0.),
        ("completed", "completed", 1., 0., 1.),
        ("completed", "failed", 0., 1., 0.),
        ("cancelled", "completed", 0., 1., 1.),
        ("cancelled", "failed", 0., 1., 0.),
    ] {
        let before = metrics.scrape().await;
        let background = p_status == "queued" || matches!(d_status, "queued" | "in_progress");
        let request = post(
            &router,
            RESPONSES,
            json!({"model":"test-model","input":"hello","background":background,"store":true}),
        );
        let p = prefill.call().await;
        assert_eq!(p.request["background"], background);
        // NIXL push reaches D before P replies. Mooncake dispatches D after P
        // and uses its bootstrap metadata even if P returns a queued ack.
        let concurrent_decode = if concurrent {
            Some(decode.call().await)
        } else {
            None
        };
        let reply = |id, status| {
            let mut body = json!({
                "id":id,"object":"response","status":status,"error":null,"background":background,"output":[],"usage":null
            });
            if status == "completed" {
                body["usage"] = json!({"input_tokens":4,"output_tokens":2});
            }
            Json(body).into_response()
        };
        p.respond.send(reply("resp-p", p_status)).unwrap();
        let d = match concurrent_decode {
            Some(call) => call,
            None => decode.call().await,
        };
        assert_eq!(d.request["background"], background);
        assert!(d.request["kv_transfer_params"].is_object());
        d.respond.send(reply("resp-d", d_status)).unwrap();
        let body: Value = request
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(body["status"], d_status);
        let after = metrics.scrape().await;
        let delta = |metric, labels: &[(&str, &str)]| {
            sample(&after, metric, labels) - sample(&before, metric, labels)
        };
        assert_eq!(
            delta("pd_handoff_total", &[("result", "ok")]),
            ok,
            "P={p_status}, D={d_status}"
        );
        assert_eq!(
            delta("pd_handoff_total", &[("result", "failed")]),
            failed,
            "P={p_status}, D={d_status}"
        );
        for metric in ["input_tokens_count", "output_tokens_count"] {
            assert_eq!(
                delta(metric, &[("route", RESPONSES)]),
                usage,
                "P={p_status}, D={d_status}"
            );
        }
    }
}

async fn pd_aborted_choices(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    for (path, body, normal_finish) in [
        (
            COMPLETIONS,
            json!({"model":"test-model","prompt":"hello","n":2,"stream":true,"stream_options":{"include_usage":true}}),
            "length",
        ),
        (
            CHAT,
            json!({"model":"test-model","messages":[{"role":"user","content":"hello"}],"n":2,"stream":true,"stream_options":{"include_usage":true}}),
            "stop",
        ),
    ] {
        let choice = |index: u32, text: &str, finish: Option<&str>| {
            if path == CHAT {
                json!({"index":index,"delta":{"content":text},"finish_reason":finish})
            } else {
                json!({"index":index,"text":text,"finish_reason":finish})
            }
        };
        let route = [("route", path)];
        for reason in ["abort", normal_finish] {
            let before = metrics.scrape().await;
            let request = post(&router, path, body.clone());
            prefill.call().await.respond.send(prefill_reply()).unwrap();
            let call = decode.call().await;
            assert!(call.request["kv_transfer_params"].is_object());
            let tx = stream_reply(call);
            let mut response = request.await.unwrap().error_for_status().unwrap();
            let partial = json!({"choices":[choice(1, "partial", None)]});
            let last = json!({"choices":[
                choice(0, "", Some(normal_finish)),
                choice(1, "", Some(reason)),
            ]});
            for event in [partial, last] {
                tx.send(Ok(Bytes::from(format!("data: {event}\n\n"))))
                    .await
                    .unwrap();
                read_until(&mut response, "\n\n").await;
            }
            assert_eq!(sample(&metrics.scrape().await, "active_requests", &[]), 1.);
            send(&tx, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n").await;
            drop(tx);
            let tail = response.text().await.unwrap();
            assert!(tail.contains("\"usage\"") && tail.contains("[DONE]"));

            let after = metrics.scrape().await;
            let delta = |metric, labels: &[(&str, &str)]| {
                sample(&after, metric, labels) - sample(&before, metric, labels)
            };
            let (ok, failed) = if reason == "abort" {
                (0., 1.)
            } else {
                (1., 0.)
            };
            assert_eq!(
                delta("pd_handoff_total", &[("result", "ok")]),
                ok,
                "{path} {reason}"
            );
            assert_eq!(
                delta("pd_handoff_total", &[("result", "failed")]),
                failed,
                "{path} {reason}"
            );
            for metric in ["input_tokens_count", "output_tokens_count"] {
                assert_eq!(delta(metric, &route), ok, "{path} {reason}");
            }
            assert_eq!(delta("ttft_seconds_count", &route), 1.);
            assert_eq!(delta("requests_cancelled_total", &[]), 0.);
            assert_eq!(sample(&after, "active_requests", &[]), 0.);
        }
    }
}

async fn pd_json_aborted_choices(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    for path in [COMPLETIONS, CHAT] {
        let normal = if path == COMPLETIONS {
            "length"
        } else {
            "stop"
        };
        for (prefill_aborted, reason, expected) in [
            (false, normal, (1., 0., 1., 1.)),
            (false, "abort", (0., 1., 0., 0.)),
            (true, normal, (0., 1., 1., 1.)),
            (true, "abort", (0., 1., 0., 0.)),
        ] {
            let before = metrics.scrape().await;
            let body = if path == COMPLETIONS {
                json!({"model":"test-model","prompt":"hello","n":2,"stream":false})
            } else {
                json!({"model":"test-model","messages":[{"role":"user","content":"hello"}],"n":2,"stream":false})
            };
            let request = post(&router, path, body);
            let choice = |index, finish| {
                if path == COMPLETIONS {
                    json!({"index":index,"text":"partial output","finish_reason":finish})
                } else {
                    json!({"index":index,"message":{"role":"assistant","content":"partial output"},"finish_reason":finish})
                }
            };
            let mut prefill_body = prefill_payload();
            if prefill_aborted {
                prefill_body["choices"] = json!([choice(0, "abort")]);
            }
            prefill
                .call()
                .await
                .respond
                .send(Json(prefill_body).into_response())
                .unwrap();
            let call = decode.call().await;
            assert!(call.request["kv_transfer_params"].is_object());
            assert_eq!(call.request["stream"], false);
            call.respond
                .send(
                    Json(json!({
                        "object":if path == CHAT {"chat.completion"} else {"text_completion"},
                        "choices":[choice(0,normal),choice(1,reason)],
                        "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}
                    }))
                    .into_response(),
                )
                .unwrap();
            let response = request.await.unwrap().error_for_status().unwrap();
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["choices"][1]["finish_reason"], reason);
            let after = metrics.scrape().await;
            let delta = |metric, labels: &[(&str, &str)]| {
                sample(&after, metric, labels) - sample(&before, metric, labels)
            };
            let observed = (
                delta("pd_handoff_total", &[("result", "ok")]),
                delta("pd_handoff_total", &[("result", "failed")]),
                delta("input_tokens_count", &[("route", path)]),
                delta("output_tokens_count", &[("route", path)]),
            );
            assert_eq!(
                observed, expected,
                "{path}, Prefill aborted: {prefill_aborted}, Decode: {reason}"
            );
        }
    }
}

async fn pd_sse_error_settlement(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let router = router(
        config(RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(prefill.server.url.clone(), None)],
            decode_urls: vec![decode.server.url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }),
        None,
    )
    .await;
    for (upstream_error, read_to_eof) in [(true, false), (true, true), (false, false)] {
        let before = metrics.scrape().await;
        let cancellations = sample(&before, "requests_cancelled_total", &[]);
        let request = post(
            &router,
            COMPLETIONS,
            json!({"model":"test-model","prompt":"hello","stream":true}),
        );
        prefill.call().await.respond.send(prefill_reply()).unwrap();
        let call = decode.call().await;
        assert!(call.request["kv_transfer_params"].is_object());
        let tx = stream_reply(call);
        let mut response = request.await.unwrap().error_for_status().unwrap();
        let event = if upstream_error {
            "event: error\ndata: {\"error\":{\"message\":\"upstream failed\"}}\n\n"
        } else {
            "data: {\"choices\":[{\"index\":0,\"text\":\"partial\"}]}\n\n"
        };
        send(&tx, event).await;
        read_until(&mut response, event).await;
        assert_eq!(sample(&metrics.scrape().await, "active_requests", &[]), 1.);
        if read_to_eof {
            drop(tx);
            response.bytes().await.unwrap();
        } else {
            // Keep the worker side open until the client drop has released
            // the request. The Router cannot have observed EOF.
            drop(response);
            metrics
                .wait(|scrape| {
                    sample(scrape, "active_requests", &[]) == 0.
                        && (upstream_error
                            || sample(scrape, "requests_cancelled_total", &[])
                                == cancellations + 1.)
                })
                .await;
            drop(tx);
        }
        let after = metrics.scrape().await;
        let delta = |metric, labels: &[(&str, &str)]| {
            sample(&after, metric, labels) - sample(&before, metric, labels)
        };
        assert_eq!(
            delta("pd_handoff_total", &[("result", "failed")]),
            f64::from(u8::from(upstream_error))
        );
        assert_eq!(delta("pd_handoff_total", &[("result", "ok")]), 0.);
        let cancelled = f64::from(u8::from(!upstream_error));
        assert_eq!(
            delta("requests_cancelled_total", &[("stage", "streaming")]),
            cancelled
        );
        assert_eq!(delta("requests_cancelled_total", &[]), cancelled);
        assert_eq!(sample(&after, "active_requests", &[]), 0.);
    }
}

async fn wait_for_program_queue(router: &Server, pd: bool) {
    let (endpoint, field) = if pd {
        (
            "/get_loads",
            "/program_scheduling/scheduler/ranks/0/router_queued_requests",
        )
    } else {
        ("/scheduling/diagnostics", "/ranks/0/router_queued_requests")
    };
    let url = format!("{}{endpoint}", router.url);
    let client = reqwest::Client::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let state = client
                .get(&url)
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json::<Value>()
                .await
                .unwrap();
            if state.pointer(field) == Some(&json!(1)) {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("Program scheduler must report the waiting request");
}

async fn program_queue(metrics: &Metrics) {
    for (pd, path) in [
        (true, COMPLETIONS),
        (false, COMPLETIONS),
        (false, RESPONSES),
    ] {
        let mut prefill = if pd {
            Some(Worker::start().await)
        } else {
            None
        };
        let mut decode = Worker::start().await;
        let mut cfg = config(match &prefill {
            Some(p) => RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(p.server.url.clone(), None)],
                decode_urls: vec![decode.server.url.clone()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            None => RoutingMode::Regular {
                worker_urls: vec![decode.server.url.clone()],
            },
        });
        cfg.program_scheduling = Some(
            serde_json::from_value(json!({
                "token_capacity_per_dp_rank": if pd { 64 } else { 4096 },
                "max_active_programs_per_target": 1,
                "enable_batch_gain_admission": false,
                "decode_buffer_tokens": 8,
                "metrics_interval_seconds": 0.05,
                "queue_timeout_seconds": 20,
                "force_resume_timeout_seconds": 15,
                "pd": {"explicit_ttl": true}
            }))
            .unwrap(),
        );
        let router = router(cfg, None).await;
        let request = |program_id| {
            let mut body = if path == RESPONSES {
                json!({"model":"test-model","input":"hello","max_output_tokens":8})
            } else {
                json!({"model":"test-model","prompt":(1..=44).collect::<Vec<u32>>(),"max_tokens":8})
            };
            body["vllm_xargs"] = json!({"agentic_context": {
                "program_id":program_id,"expected_resume":false
            }});
            body
        };
        let first = post(&router, path, request("holding-capacity"));
        if let Some(p) = &mut prefill {
            p.call().await.respond.send(prefill_reply()).unwrap();
        }
        let first_decode = decode.call().await;
        let before = metrics.scrape().await;
        let route = [("stage", "route")];
        let queued = [("stage", "queued")];
        let decoding = [("stage", "decode")];
        let route_count = sample(&before, "stage_duration_seconds_count", &route);
        let queued_cancel = sample(&before, "requests_cancelled_total", &queued);
        let decode_cancel = sample(&before, "requests_cancelled_total", &decoding);
        let total_cancel = sample(&before, "requests_cancelled_total", &[]);
        let second = post(&router, path, request("cancel-in-queue"));
        wait_for_program_queue(&router, pd).await;
        metrics
            .wait(|s| {
                sample(s, "active_requests", &[]) == 2. && sample(s, "stage_requests", &route) == 0.
            })
            .await;
        assert_eq!(
            sample(
                &metrics.scrape().await,
                "stage_duration_seconds_count",
                &route
            ),
            route_count
        );
        assert!(decode.calls.try_recv().is_err());
        if let Some(p) = &mut prefill {
            assert!(p.calls.try_recv().is_err());
        }
        second.abort();
        let _ = second.await;
        metrics
            .wait(|s| {
                sample(s, "active_requests", &[]) == 1.
                    && sample(s, "requests_cancelled_total", &queued) == queued_cancel + 1.
            })
            .await;
        let cancelled = metrics.scrape().await;
        assert_eq!(
            sample(&cancelled, "requests_cancelled_total", &[]),
            total_cancel + 1.
        );
        assert_eq!(
            sample(&cancelled, "stage_duration_seconds_count", &route),
            route_count + 1.
        );
        assert_eq!(sample(&cancelled, "stage_requests", &route), 0.);

        let third = post(&router, path, request("cancel-after-grant"));
        wait_for_program_queue(&router, pd).await;
        first_decode.respond.send(completion_reply()).unwrap();
        first
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
        if let Some(p) = &mut prefill {
            p.call().await.respond.send(prefill_reply()).unwrap();
        }
        let _third_decode = decode.call().await;
        if pd {
            metrics
                .wait(|s| {
                    sample(s, "stage_requests", &[("stage", "prefill_dispatch")]) == 0.
                        && sample(s, "stage_requests", &[("stage", "decode_dispatch")]) == 1.
                })
                .await;
        }
        third.abort();
        let _ = third.await;
        metrics
            .wait(|s| {
                sample(s, "active_requests", &[]) == 0.
                    && sample(s, "requests_cancelled_total", &decoding) == decode_cancel + 1.
            })
            .await;
        let after = metrics.scrape().await;
        assert_eq!(
            sample(&after, "requests_cancelled_total", &queued),
            queued_cancel + 1.
        );
        assert_eq!(
            sample(&after, "requests_cancelled_total", &[]),
            total_cancel + 2.
        );
        assert_eq!(sample(&after, "stage_requests", &route), 0.);
    }
}

async fn program_prefill_permit_queue(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let mut cfg = config(RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![(prefill.server.url.clone(), None)],
        decode_urls: vec![decode.server.url.clone()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    });
    cfg.program_scheduling = Some(
        serde_json::from_value(json!({
            "token_capacity_per_dp_rank": 4096,
            "max_active_programs_per_target": 4,
            "enable_batch_gain_admission": false,
            "metrics_interval_seconds": 0.05,
            "queue_timeout_seconds": 20,
            "force_resume_timeout_seconds": 15,
            "pd": {"explicit_ttl": true, "max_prefill_requests_per_target": 1}
        }))
        .unwrap(),
    );
    let router = router(cfg, None).await;
    let request = |program_id| {
        json!({
            "model":"test-model","prompt":[1,2,3],"max_tokens":8,
            "vllm_xargs":{"agentic_context":{"program_id":program_id,"expected_resume":false}}
        })
    };
    let route = [("stage", "route")];
    let prefill_dispatch = [("stage", "prefill_dispatch")];
    let baseline = metrics.scrape().await;
    let before = |stage| sample(&baseline, "requests_cancelled_total", stage);
    let first = post(&router, COMPLETIONS, request("holding-prefill"));
    let first_p = prefill.call().await;
    let url = format!("{}/get_loads", router.url);
    let wait_for_decode_admission = || async {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let state: Value = reqwest::get(&url)
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                let rank = &state["program_scheduling"]["scheduler"]["ranks"][0];
                if rank["router_in_flight_requests"] == 2 && rank["router_queued_requests"] == 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both requests must already have Decode admission");
        metrics
            .wait(|s| {
                sample(s, "active_requests", &[]) == 2. && sample(s, "stage_requests", &route) == 0.
            })
            .await;
    };

    let second = post(&router, COMPLETIONS, request("cancel-before-prefill"));
    wait_for_decode_admission().await;
    assert!(prefill.calls.try_recv().is_err());
    assert!(decode.calls.try_recv().is_err());
    assert_eq!(
        sample(&metrics.scrape().await, "stage_requests", &prefill_dispatch),
        1.
    );
    second.abort();
    let _ = second.await;
    metrics
        .wait(|s| {
            sample(s, "active_requests", &[]) == 1.
                && sample(s, "requests_cancelled_total", &[]) == before(&[]) + 1.
        })
        .await;
    let queued = [("stage", "queued")];
    let routing = [("stage", "routing")];
    let after = metrics.scrape().await;
    assert_eq!(
        sample(&after, "requests_cancelled_total", &queued),
        before(&queued) + 1.
    );
    assert_eq!(
        sample(&after, "requests_cancelled_total", &routing),
        before(&routing)
    );

    let third = post(
        &router,
        COMPLETIONS,
        request("cancel-after-prefill-dispatch"),
    );
    wait_for_decode_admission().await;
    // Use pull metadata so the mock Decode call remains serial and belongs
    // to the first request, even after the next holder dispatches Prefill.
    first_p
        .respond
        .send(
            Json(json!({
                "choices":[{"text":"p"}],
                "kv_transfer_params":{
                    "transfer_mode":"pull","do_remote_prefill":true,
                    "remote_engine_id":"mock-p","remote_block_ids":[1]
                }
            }))
            .into_response(),
        )
        .unwrap();
    let (_third_p, first_d) = tokio::join!(prefill.call(), decode.call());
    first_d.respond.send(completion_reply()).unwrap();
    first
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    third.abort();
    let _ = third.await;
    let prefill_cancel = [("stage", "prefill")];
    metrics
        .wait(|s| {
            sample(s, "active_requests", &[]) == 0.
                && sample(s, "stage_requests", &prefill_dispatch) == 0.
                && sample(s, "requests_cancelled_total", &prefill_cancel)
                    == before(&prefill_cancel) + 1.
        })
        .await;
    let after = metrics.scrape().await;
    assert_eq!(
        sample(&after, "requests_cancelled_total", &[]),
        before(&[]) + 2.
    );
    assert_eq!(
        sample(&after, "requests_cancelled_total", &queued),
        before(&queued) + 1.
    );
    assert_eq!(sample(&after, "stage_requests", &route), 0.);
}

async fn logprob_itl_respects_hidden_tokens(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(
        config(RoutingMode::Regular {
            worker_urls: vec![worker.server.url.clone()],
        }),
        None,
    )
    .await;
    for (path, field) in [(COMPLETIONS, "text"), (CHAT, "content"), (CHAT, "refusal")] {
        let itl = |scrape: &str| sample(scrape, "itl_seconds_count", &[("route", path)]);
        let before = itl(&metrics.scrape().await);
        let body = if path == COMPLETIONS {
            json!({"model":"test-model","prompt":"hello","stream":true,"logprobs":1})
        } else {
            json!({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":true,"logprobs":true})
        };
        let request = post(&router, path, body);
        let tx = stream_reply(worker.call().await);
        let mut response = request.await.unwrap().error_for_status().unwrap();
        // Read each event before sending the next to rule out coalescing.
        for (text, tokens, samples) in [
            ("A", vec!["A"], 0.),
            ("", vec!["hidden"], 0.),
            ("B", vec!["B"], 0.),
            ("", vec![], 0.),
            ("C", vec!["C"], 1.),
        ] {
            let choice = if path == COMPLETIONS {
                json!({"index":0,"text":text,"logprobs":{"tokens":tokens}})
            } else {
                let entries = tokens
                    .iter()
                    .map(|token| json!({"token":token,"logprob":-0.1,"top_logprobs":[]}))
                    .collect::<Vec<_>>();
                json!({"index":0,"delta":{(field):text},"logprobs":{(field):entries}})
            };
            let event = json!({"choices":[choice]});
            tx.send(Ok(Bytes::from(format!("data: {event}\n\n"))))
                .await
                .unwrap();
            read_until(&mut response, "\n\n").await;
            assert_eq!(
                itl(&metrics.scrape().await),
                before + samples,
                "{path}: {event}"
            );
        }
        send(&tx, "data: [DONE]\n\n").await;
        drop(tx);
        response.bytes().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn scrape_http_inference_metrics() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let metrics = Metrics::start();
        ordinary(&metrics).await;
        queue_and_routing_cancellation(&metrics).await;
        pd(&metrics).await;
        chat_and_responses(&metrics).await;
        pd_responses_terminal(&metrics).await;
        pd_background_responses(&metrics, KvConnector::Nixl).await;
        pd_background_responses(&metrics, KvConnector::Mooncake).await;
        logprob_itl_respects_hidden_tokens(&metrics).await;
        pd_aborted_choices(&metrics).await;
        pd_sse_error_settlement(&metrics).await;
        program_queue(&metrics).await;
        program_prefill_permit_queue(&metrics).await;
        pd_responses_output_cap(&metrics).await;
        parallel_pd_failure_settlement(&metrics).await;
        pd_json_aborted_choices(&metrics).await;
        igw_http_responses_with_unrelated_grpc_worker(&metrics).await;
    })
    .await
    .unwrap();
}
