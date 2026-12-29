#![cfg(all(feature = "cpu", feature = "ready"))]

#[path = "common/metrics.rs"]
mod metrics_test;
#[path = "common/mock_vllm_rs.rs"]
mod mock_vllm_rs;
use metrics_test::{run_scenario, sample, Metrics};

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
    middleware::{QueueProcessor, QueuedRequest, TokenBucket},
    routers::{RouterFactory, RouterTrait},
    server::{build_app, AppContext, AppState},
};

const COMPLETIONS: &str = "/v1/completions";
const MESSAGES: &str = "/v1/messages";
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
            .route(MESSAGES, axum_post(mock))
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

async fn router(config: RouterConfig) -> Server {
    router_with_queue(config, None).await
}

async fn router_with_queue(
    config: RouterConfig,
    queue: Option<mpsc::Sender<QueuedRequest>>,
) -> Server {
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

#[tokio::test]
async fn only_generation_routes_count_while_queued() {
    run_scenario(async |metrics| {
        let worker = Worker::start().await;
        let mut cfg = config(RoutingMode::Regular {
            worker_urls: vec![worker.server.url.clone()],
        });
        cfg.max_concurrent_requests = 0;
        let (queue, mut rx) = mpsc::channel(1);
        let app = router_with_queue(cfg, Some(queue)).await;

        for (path, expected) in [
            ("/generate", 1.),
            ("/inference/v1/generate", 1.),
            (CHAT, 1.),
            (COMPLETIONS, 1.),
            (RESPONSES, 1.),
            (MESSAGES, 1.),
            ("/rerank", 0.),
            ("/v1/rerank", 0.),
            ("/v1/embeddings", 0.),
            ("/v1/responses/id/cancel", 0.),
        ] {
            let request = post(&app, path, json!({}));
            let queued = rx.recv().await.unwrap();
            assert_eq!(
                sample(&metrics.scrape(), "active_requests", &[]),
                expected,
                "{path}"
            );
            drop(queued);
            request.await.unwrap();
        }
    })
    .await;
}

#[tokio::test]
async fn http_gauge_follows_grpc_to_http_replacement() {
    run_scenario(async |metrics| {
        let grpc = mock_vllm_rs::MockVllmRsServer::spawn().await;
        let mut http = Worker::start().await;
        let mut cfg = config(RoutingMode::Regular {
            worker_urls: vec![grpc.grpc_url.clone()],
        });
        // Hold admission until the live pool has changed transport.
        cfg.max_concurrent_requests = 0;
        let (queue, mut rx) = mpsc::channel(2);
        let app = router_with_queue(cfg, Some(queue)).await;
        let submit = || {
            post(
                &app,
                COMPLETIONS,
                json!({"model":"test-model","prompt":"hi"}),
            )
        };
        let queued = submit();
        let before = metrics
            .wait("request queued on gRPC", |_| !rx.is_empty())
            .await;
        assert_eq!(sample(&before, "active_requests", &[]), 0.);

        let client = reqwest::Client::new();
        for (path, url) in [
            ("remove_worker", &grpc.grpc_url),
            ("add_worker", &http.server.url),
        ] {
            client
                .post(format!("{}/{path}?url={url}", app.url))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
        }

        let fresh = submit();
        let after = metrics
            .wait("request queued on HTTP", |_| rx.len() == 2)
            .await;
        assert_eq!(sample(&after, "active_requests", &[]), 1.);
        assert_eq!(
            sample(&after, "active_requests", &[("model", "unresolved")]),
            1.
        );

        rx.close();
        QueueProcessor::new(Arc::new(TokenBucket::new(2, 1)), rx, Duration::from_secs(5))
            .run()
            .await;
        let first = http.call().await;
        let second = http.call().await;
        let active = metrics.scrape();
        assert_eq!(
            sample(&active, "active_requests", &[("model", "unknown")]),
            2.
        );
        assert_eq!(sample(&active, "active_requests", &[]), 2.);
        first.respond.send(completion_reply()).unwrap();
        metrics
            .wait("first response drained", |s| {
                sample(s, "active_requests", &[]) == 1.
            })
            .await;
        second.respond.send(completion_reply()).unwrap();
        for request in [queued, fresh] {
            request
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .bytes()
                .await
                .unwrap();
        }
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 0.);
    })
    .await;
}

async fn ordinary(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(config(RoutingMode::Regular {
        worker_urls: vec![worker.server.url.clone()],
    }))
    .await;

    // The label comes from the selected worker, never the user payload.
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

    send(&tx, "irst\"}]}\r\n\r\n").await;
    read_until(&mut response, "}]}\r\n\r\n").await;
    send(
        &tx,
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":4}}\n\ndata: [DONE]\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);

    // The retry is still one request.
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

    // Dropping a live stream releases the request.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi","stream":true}),
    );
    let _tx = stream_reply(worker.call().await);
    drop(request.await.unwrap());
    metrics
        .wait("stream disconnect", |s| {
            sample(s, "active_requests", &[]) == 0.
        })
        .await;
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

fn messages_body() -> Value {
    json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
        "stream": true,
    })
}

#[tokio::test]
async fn messages_stream_counts_until_disconnect() {
    run_scenario(async |metrics| {
        let mut worker = Worker::start().await;
        let router = router(config(RoutingMode::Regular {
            worker_urls: vec![worker.server.url.clone()],
        }))
        .await;
        let request = post(&router, MESSAGES, messages_body());
        let tx = stream_reply(worker.call().await);
        let mut response = request.await.unwrap().error_for_status().unwrap();
        send(&tx, "event: message_start\ndata: {}\n\n").await;
        read_until(&mut response, "{}\n\n").await;
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
        drop(response);
        metrics
            .wait("Messages disconnect", |s| {
                sample(s, "active_requests", &[]) == 0.
            })
            .await;
    })
    .await;
}

#[tokio::test]
async fn messages_pd_counts_once_across_prefill_and_decode() {
    run_scenario(async |metrics| {
        let mut prefill = Worker::start().await;
        let mut decode = Worker::start().await;
        let mut cfg = config(pd_mode(&prefill, &decode));
        cfg.kv_connector = KvConnector::Nixl;
        let router = router(cfg).await;
        let request = post(&router, MESSAGES, messages_body());
        let p = prefill.call().await;
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
        p.respond.send(prefill_reply()).unwrap();
        let d = decode.call().await;
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
        let tx = stream_reply(d);
        send(&tx, "event: message_stop\ndata: {}\n\n").await;
        drop(tx);
        let response = request.await.unwrap().error_for_status().unwrap();
        response.bytes().await.unwrap();
        metrics
            .wait("P/D Messages completion", |s| {
                sample(s, "active_requests", &[]) == 0.
            })
            .await;
    })
    .await;
}

#[tokio::test]
async fn parallel_dispatch_counts_one_request() {
    run_scenario(async |metrics| {
        let mut prefill = Worker::start().await;
        let mut decode = Worker::start().await;
        let mut cfg = config(pd_mode(&prefill, &decode));
        cfg.kv_connector = KvConnector::Nixl;
        let router = router(cfg).await;
        let request_body = || json!({"model":"test-model","prompt":"hi","stream":false});

        // NIXL learns the push identity from a serial prefill before it can overlap both legs.
        let request = post(&router, COMPLETIONS, request_body());
        let p = prefill.call().await;
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
        assert!(decode.calls.try_recv().is_err());
        p.respond.send(prefill_reply()).unwrap();
        let d = decode.call().await;
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
        d.respond.send(completion_reply()).unwrap();
        request
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
        metrics
            .wait("serial P/D response", |s| {
                sample(s, "active_requests", &[]) == 0.
            })
            .await;

        // Concurrent NIXL push: P and D stages overlap under one logical request.
        let mut streaming = request_body();
        streaming["stream"] = json!(true);
        let request = post(&router, COMPLETIONS, streaming);
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        let scrape = metrics.scrape();
        assert_eq!(sample(&scrape, "active_requests", &[]), 1.);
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
        metrics
            .wait("P/D response", |s| sample(s, "active_requests", &[]) == 0.)
            .await;
    })
    .await;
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
    assert_eq!(sample(&after, "active_requests", &[]), 0.);

    // Ignore a gRPC worker in the same pool.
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
}

#[tokio::test]
async fn completion_stream_retry_and_disconnect() {
    run_scenario(ordinary).await;
}

#[tokio::test]
async fn mixed_igw_pool_measures_only_http() {
    run_scenario(igw_http_with_unrelated_grpc_worker).await;
}
