#![cfg(all(test, feature = "cpu", feature = "ready"))]

mod recovery;
mod replacement;

use super::runtime::hold_request_load_with_output_frame;
use super::*;
use crate::backend::outcome::EngineUsage;
use crate::backend::sse::SSE_FORWARD_QUEUE_CHUNKS;
use crate::kv_index::KvRoutePrediction;
use crate::policies::{
    kv_aware_policy, regular::SelectedWorker, select_with_kv_observation_and_history, AffinityKey,
    KvAwarePolicy, KvRequestSlot, LoadSample, QualifiedKvInput, SelectionIdentity,
};
use crate::request_identity::resolve_affinity_identity;
use crate::routers::http::program_adapter::settle_grpc_response;
use crate::routers::http::program_adapter::MAX_SSE_LINE_BYTES;
use crate::routers::test_support::start_admin_auth_mock_server;
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use futures_util::StreamExt;
use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio_stream::wrappers::UnboundedReceiverStream;

#[test]
fn discover_pinned_workers_once_per_origin() {
    assert!(super::validate_http_rank("http://host:8000@0", 1).is_err());
    assert!(super::validate_http_rank("http://host:8000@0", 2).is_ok());
    assert!(super::validate_http_rank("grpc://host:8000@0", 1).is_ok());
    let urls = [
        "http://p:80@0",
        "http://p:80@1",
        "http://d:81",
        "http://p:80",
    ];
    assert_eq!(
        super::kv_discovery_urls(&urls.map(String::from), 2),
        ["http://p:80", "http://d:81"]
    );
    let url = "grpc://host:9000@0".to_owned();
    let worker = BasicWorker::new(url.clone(), WorkerType::Regular);
    assert_eq!(super::kv_discovery_urls(&[url], 1), [worker.base_url()]);
}

const NO_KV_INPUT: QualifiedKvInput<'static> = QualifiedKvInput {
    tokens: KvRequestTokens::Shared(None),
    eligibility: None,
    cache_read_fallback: None,
};

#[tokio::test]
async fn non_kv_policy_does_not_probe_model_metadata_on_worker_add() {
    use crate::config::{PolicyConfig, RouterConfig};
    use axum::routing::get;

    let requests = Arc::new(Mutex::new(Vec::new()));
    let captured = requests.clone();
    let app = axum::Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .fallback(get(move |request: Request| {
            let captured = captured.clone();
            async move {
                captured.lock().push(request.uri().path().to_owned());
                StatusCode::NOT_FOUND
            }
        }));
    let mut servers = Vec::new();
    let mut urls = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        urls.push(format!("http://{}", listener.local_addr().unwrap()));
        let app = app.clone();
        servers.push(tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap()
        }));
    }
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let router = Router::new(vec![urls[0].clone()], &ctx).await.unwrap();
    router.add_worker(&urls[1]).await.unwrap();
    assert_eq!(router.worker_registry.get_all().len(), 2);
    assert!(router
        .worker_registry
        .get_all()
        .iter()
        .all(|worker| worker.model_id() == "unknown"));
    let paths = requests.lock();
    assert!(paths.is_empty(), "non-health requests: {paths:?}");
    for server in servers {
        server.abort();
    }
}

struct CompletionResponseFixture {
    router: Arc<Router>,
    worker: Arc<dyn Worker>,
    requests: tokio::sync::mpsc::UnboundedReceiver<bytes::Bytes>,
    responses: tokio::sync::mpsc::UnboundedSender<Response>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for CompletionResponseFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

#[test]
fn grpc_selection_tracks_load_without_creating_a_kv_observation() {
    use crate::policies::KvSelectionReceipt;
    let url = "grpc://worker:8000";
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
    worker.increment_load();
    let receipt = KvSelectionReceipt {
        worker_index: 0,
        new_prefill_tokens: 4,
        decision: crate::policies::CostDecision {
            target: crate::kv_index::RoutableTarget {
                instance_id: url.into(),
                dp_rank: 0,
            },
            cost: 4.0,
            components: Default::default(),
        },
        slot: None,
    };
    let prediction = Some(KvRoutePrediction::Single {
        target: receipt.decision.target.clone(),
        cached_tokens: 16,
    });
    let guard =
        RequestLoadGuard::from_selection(worker.clone(), Some((receipt, prediction)), false);
    assert!(guard.kv_attempt().is_none());
    assert_eq!(worker.load(), 1);
    drop(guard);
    assert_eq!(worker.load(), 0);
}

#[test]
fn program_observation_requires_the_bound_regular_worker() {
    use crate::policies::KvSelectionReceipt;
    let url = "http://worker-a:8000";
    for (kind, bound, comparable) in [
        (WorkerType::Regular, url, true),
        (WorkerType::Regular, "http://worker-b:8000", false),
        (WorkerType::Decode, url, false),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.into(), kind));
        worker.increment_load();
        let guard = RequestLoadGuard::from_selection(
            worker,
            Some((
                KvSelectionReceipt {
                    worker_index: 0,
                    new_prefill_tokens: 4,
                    slot: None,
                    decision: crate::policies::CostDecision {
                        target: crate::kv_index::RoutableTarget {
                            instance_id: url.into(),
                            dp_rank: 0,
                        },
                        cost: 4.0,
                        components: Default::default(),
                    },
                },
                Some(KvRoutePrediction::Single {
                    target: crate::kv_index::RoutableTarget {
                        instance_id: url.into(),
                        dp_rank: 0,
                    },
                    cached_tokens: 16,
                }),
            )),
            true,
        );
        assert_eq!(
            guard
                .response_observation(StatusCode::OK, url, Some(bound))
                .is_some(),
            comparable
        );
    }
}

async fn spawn_mock_http_worker(app: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, server)
}

async fn completion_response_fixture() -> CompletionResponseFixture {
    completion_response_fixture_for_model(None).await
}

async fn completion_response_fixture_for_model(model: Option<&str>) -> CompletionResponseFixture {
    let (captured, requests) = tokio::sync::mpsc::unbounded_channel();
    let (responses, pending) = tokio::sync::mpsc::unbounded_channel::<Response>();
    let pending = Arc::new(tokio::sync::Mutex::new(pending));
    let app = axum::Router::new()
        .route(
            "/v1/completions/render",
            axum::routing::post(|| async { StatusCode::SERVICE_UNAVAILABLE }),
        )
        .route(
            "/v1/completions",
            axum::routing::post(move |body: bytes::Bytes| {
                let (captured, pending) = (captured.clone(), pending.clone());
                async move {
                    captured.send(body).unwrap();
                    pending.lock().await.recv().await.unwrap()
                }
            }),
        );
    let (url, server) = spawn_mock_http_worker(app).await;
    let mut worker = BasicWorker::new(url, WorkerType::Regular);
    if let Some(model) = model {
        worker = worker.with_labels(HashMap::from([("model_id".into(), model.into())]));
    }
    let worker: Arc<dyn Worker> = Arc::new(worker);
    let mut router = create_test_kv_router();
    router.worker_registry.register(worker.clone());
    router.retry_config.max_retries = 0;
    CompletionResponseFixture {
        router: Arc::new(router),
        worker,
        requests,
        responses,
        server,
    }
}

#[tokio::test]
async fn unauthenticated_metadata_does_not_register_a_provider() {
    use crate::config::RouterConfig;
    use axum::routing::get;

    let requests = Arc::new(Mutex::new(Vec::new()));
    let metadata_requests = requests.clone();
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .fallback(get(move |request: Request| {
            let requests = metadata_requests.clone();
            async move {
                let authorization = request
                    .headers()
                    .get("authorization")
                    .map(|value| value.to_str().unwrap().to_owned());
                requests
                    .lock()
                    .push((request.uri().path().to_owned(), authorization));
                StatusCode::UNAUTHORIZED
            }
        }));
    let (worker, server) = spawn_mock_http_worker(app).await;
    let config = RouterConfig {
        policy: test_kv_policy_config(),
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let router = Router::new(vec![worker.clone()], &ctx).await.unwrap();
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    assert!(supervisor.match_provider_for_worker(&worker).is_none());
    supervisor.shutdown();
    if let Some(task) = &router._load_monitor_handle {
        task.abort();
    }
    server.abort();
    let requests = requests.lock();
    // Discovery asks every metadata source before giving up, and none of the
    // probes may carry an Authorization header the operator did not configure.
    for path in [
        "/get_server_info",
        "/kv_event_sources",
        "/kv_routing_capabilities",
        "/metrics",
        "/server_info",
        "/v1/models",
    ] {
        assert!(requests.iter().any(|(actual, _)| actual == path));
    }
    assert!(requests
        .iter()
        .all(|(_, authorization)| authorization.is_none()));
}

fn history_context(config: crate::config::RouterConfig) -> Arc<crate::server::AppContext> {
    Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap())
}

#[tokio::test]
async fn completion_history_http_without_event_source_stays_ordinary() {
    use crate::config::RouterConfig;
    use serde_json::json;

    let mut urls = Vec::new();
    let mut servers = Vec::new();
    for (index, instance) in ["no-source-a", "no-source-b"].into_iter().enumerate() {
        // Model and block metadata are available, but /kv_event_sources is unsupported.
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri| async move {
            match uri.path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(json!({"data": [{"id": "model"}]})).into_response(),
                "/get_server_info" => Json(json!({
                    "model_id": "model", "block_size": 16, "instance_id": instance
                }))
                .into_response(),
                "/v1/completions" => Json(json!({
                    "worker": index, "choices": [{"text": "ok"}]
                }))
                .into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        });
        let (url, server) = spawn_mock_http_worker(app).await;
        urls.push(url);
        servers.push(server);
    }
    let config = RouterConfig {
        policy: test_kv_policy_config(),
        kv_aware_completion_history: true,
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx = history_context(config);
    let router = Router::new(urls.clone(), &ctx).await.unwrap();
    assert!(router.completion_history.is_some());
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let request: CompletionRequest =
        serde_json::from_value(json!({"model": "model", "prompt": vec![42; 33]})).unwrap();
    let model_id = request
        .get_model()
        .filter(|m| router.worker_registry.has_model(m));
    let workers = router.available_workers(model_id);
    assert_eq!(workers.len(), 2);
    let policy = router.policy_for_model(model_id);
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    for worker in &workers {
        let registration = supervisor
            .worker_registration_for_worker(worker.url())
            .unwrap();
        assert!(registration.provider.is_none() && registration.current.is_none());
        assert!(supervisor.match_provider_for_worker(worker.url()).is_none());
        let target = kv.target_for_worker(worker.as_ref());
        assert_eq!(target.instance_id.as_ref(), worker.url());
    }
    let a = router.worker_registry.get_by_url(&urls[0]).unwrap();
    let b = router.worker_registry.get_by_url(&urls[1]).unwrap();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    // First neither worker qualifies. Seed A on real output, then restore B.
    for (seed, reason, count) in [
        (false, "missing_evidence", 1),
        (true, "no_tie", 1),
        (false, "missing_evidence", 2),
    ] {
        if seed {
            register_history_target(kv, &a, kv.target_for_worker(a.as_ref()), "model", 16);
        }
        b.set_healthy(!seed);
        let response = router.route_completion(None, &request, None).await;
        let selected = selected_http_worker(response).await;
        assert!(selected < 2);
        if seed {
            assert_eq!(selected, 0);
            assert_eq!(kv.observed_completion_prefix(a.as_ref(), &[42; 33]), 32);
        }
        assert_history_idle(kv, &workers);
        let metrics = recorder.handle().render();
        assert!(
            metrics.lines().any(|line| {
                line.starts_with("vllm_router_history_decisions_total{")
                    && line.contains("phase=\"regular_history\"")
                    && line.contains(&format!("reason=\"{reason}\""))
                    && line.ends_with(&format!(" {count}"))
            }),
            "{metrics}"
        );
    }
    let metrics = recorder.handle().render();
    assert!(
        !metrics.contains("reason=\"override\"") && !metrics.contains("outcome=\"history_hint\"")
    );
    supervisor.shutdown();
    if let Some(task) = &router._load_monitor_handle {
        task.abort();
    }
    for server in servers {
        server.abort();
    }
}

#[tokio::test]
async fn regular_history_startup_respects_policy_temperature_and_opt_in() {
    use crate::config::{PolicyConfig, RouterConfig};
    let kv = test_kv_policy_config;
    let hot = serde_json::from_value(serde_json::json!({
        "type": "kv_aware", "router_temperature": 1.0
    }))
    .unwrap();
    for (policy, requested, program_configured, enabled) in [
        (PolicyConfig::Random, true, false, false),
        (hot, true, false, false),
        (kv(), false, false, false),
        (kv(), true, false, true),
        (kv(), true, true, false),
    ] {
        let config = RouterConfig {
            policy,
            kv_aware_completion_history: requested,
            program_scheduling: program_configured.then(Default::default),
            ..Default::default()
        };
        if program_configured {
            assert_eq!(config.regular_history_support(), Err("program_scheduling"));
        }
        let ctx = history_context(config);
        let router = Router::new(vec![], &ctx).await.unwrap();
        assert_eq!(router.completion_history.is_some(), enabled);
        assert!(
            crate::backend::classify_worker_urls(&router.get_worker_urls())
                .unwrap()
                .is_none()
        );
        // Discovery starts empty. Resolve actual registered transports,
        // rather than inferring an HTTP pool from an empty URL list.
        for url in ["http://discovered:8000", "grpc://discovered:8000"] {
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular));
            let id = router.worker_registry.register(worker);
            let pool = crate::backend::classify_worker_urls(&router.worker_registry.get_all_urls())
                .unwrap();
            assert!(pool.is_some(), "{url}");
            assert_eq!(router.completion_history.is_some(), enabled, "{url}");
            router.worker_registry.remove(&id);
        }
    }
}

#[tokio::test]
async fn app_context_rejects_invalid_static_source_config() {
    use crate::config::RouterConfig;
    let config = RouterConfig {
        policy: serde_json::from_value(serde_json::json!({
            "type": "kv_aware",
            "static_kv_event_sources": {
                "http://127.0.0.1:1": {
                    "endpoints": ["tcp://127.0.0.1:5557"],
                    "block_size": 8, "model": ""
                }
            }
        }))
        .unwrap(),
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let error = crate::server::AppContext::new(config, Client::new(), 10, None, vec![])
        .err()
        .expect("invalid static configuration");
    assert!(error.contains("model identity"), "{error}");
}
struct NativePublisher {
    live: zmq::Socket,
    replay: zmq::Socket,
}

impl NativePublisher {
    fn new() -> Self {
        let context = zmq::Context::new();
        let socket = |kind| {
            let socket = context.socket(kind).unwrap();
            socket.set_linger(0).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            socket
        };
        Self {
            live: socket(zmq::XPUB),
            replay: socket(zmq::ROUTER),
        }
    }

    fn sources(&self, rank: u32, topic: &str) -> serde_json::Value {
        serde_json::json!({(rank.to_string()): {
            "endpoint": self.live.get_last_endpoint().unwrap().unwrap(),
            "replay_endpoint": self.replay.get_last_endpoint().unwrap().unwrap(),
            "topic": topic, "publisher": "zmq", "encoding": "msgpack",
            "schema_version": 1, "enable_kv_cache_events": true
        }})
    }

    async fn replay_request(&self, start: u64) -> Vec<Vec<u8>> {
        let (cursor, request) = self.recv_replay_request().await;
        assert_eq!(cursor, start);
        request
    }

    async fn recv_replay_request(&self) -> (u64, Vec<Vec<u8>>) {
        let request = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match self.replay.recv_multipart(zmq::DONTWAIT) {
                    Ok(request) => break request,
                    Err(zmq::Error::EAGAIN) => {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                    Err(error) => panic!("KV replay request: {error}"),
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(request.len(), 3);
        assert!(request[1].is_empty());
        let cursor = u64::from_be_bytes(request[2].as_slice().try_into().unwrap());
        (cursor, request)
    }

    fn reply(&self, request: &[Vec<u8>], topic: &str, frames: &[(i64, &[u8])]) {
        for (seq, payload) in frames.iter().copied().chain([(-1, &[][..])]) {
            self.replay
                .send_multipart(
                    [
                        request[0].as_slice(),
                        &[],
                        if seq == -1 { &[] } else { topic.as_bytes() },
                        &seq.to_be_bytes(),
                        payload,
                    ],
                    0,
                )
                .unwrap();
        }
    }

    async fn subscribed(&self, topic: &str) {
        let expected = [b"\x01".as_slice(), topic.as_bytes()].concat();
        wait_for_kv(|| match self.live.recv_bytes(zmq::DONTWAIT) {
            // Replacing a SUB can emit an unsubscribe before its successor.
            Ok(frame) if frame.first() == Some(&0) => false,
            Ok(frame) => {
                assert_eq!(frame, expected);
                true
            }
            Err(zmq::Error::EAGAIN) => false,
            Err(error) => panic!("KV subscription: {error}"),
        })
        .await;
    }

    async fn bootstrap(&self, topic: &str) {
        self.subscribed(topic).await;
        let request = self.replay_request(0).await;
        self.reply(&request, topic, &[]);
    }

    fn send(&self, topic: &str, seq: i64, payload: &[u8]) {
        self.live
            .send_multipart([topic.as_bytes(), &seq.to_be_bytes(), payload], 0)
            .unwrap();
    }
}

async fn wait_for_kv(mut ready: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("KV state did not converge");
}

fn plain_native_layout(model: &str, rank: u32, block_size: u32, topic: &str) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "adapters": [],
        "ranks": [{
            "rank": rank, "declared_groups": 1, "model": model, "weight_version": "default",
            "publisher_topic": topic, "instance_topic": true, "hash_algorithm": "sha256_cbor",
            "hash_seed": "0", "full_hashes": true, "hash_block_size": block_size,
            "partial_hash_hits": false, "hash_lookahead_tokens": 0, "speculative_tokens": 0,
            "prefix_caching": true, "transfer": null,
            "groups": [{
                "group_idx": 0, "kind": "full_attention", "spec_type": "FullAttentionSpec",
                "block_size": block_size, "prefix_cacheable": true, "prefix_replay_tokens": 0
            }]
        }]
    })
}

#[tokio::test]
async fn empty_router_retains_static_mapping_for_future_http_add_worker() {
    for managed in [false, true] {
        exercise_future_http_worker(managed, true).await;
    }
}

#[tokio::test]
async fn failed_rediscovery_must_not_reuse_live_credit_without_history() {
    exercise_future_http_worker(false, false).await;
}

#[tokio::test]
async fn superseding_a_pending_add_preserves_the_known_layout() {
    use serde_json::json;
    let publisher = NativePublisher::new();
    let topic = "kv/tail";
    let sources = publisher.sources(0, topic);
    let mut layout = plain_native_layout("model", 0, 8, topic);
    layout["ranks"][0]["speculative_tokens"] = json!(1);
    layout["ranks"][0]["tail_drop_groups"] = json!([0]);
    let layout = Arc::new(Mutex::new(Some(layout)));
    let (paused, wait) = tokio::sync::oneshot::channel();
    let paused = Arc::new(Mutex::new(Some(paused)));
    let app = axum::Router::new().fallback(move |uri: axum::http::Uri| async move {
        match uri.path() {
            "/health" => StatusCode::OK.into_response(),
            "/get_server_info" => Json(json!({
                "model_id": "model", "instance_id": "same", "kv_block_size": 8
            }))
            .into_response(),
            "/kv_event_sources" => Json(sources).into_response(),
            "/kv_routing_capabilities" => layout.lock().take().map_or_else(
                || StatusCode::NOT_FOUND.into_response(),
                |value| Json(value).into_response(),
            ),
            "/v1/models" => {
                let first = paused.lock().take();
                if let Some(first) = first {
                    let (resume, wait) = tokio::sync::oneshot::channel();
                    first.send(resume).unwrap();
                    wait.await.unwrap();
                }
                Json(json!({"data": []})).into_response()
            }
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    });
    let (url, server) = spawn_mock_http_worker(app).await;
    let ctx = history_context(crate::config::RouterConfig {
        policy: test_kv_policy_config(),
        worker_startup_timeout_secs: 5,
        ..Default::default()
    });
    let router = Router::new(vec![], &ctx).await.unwrap();
    router.kv_reconcile_handle.as_ref().unwrap().abort();
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    // The first add has installed a source but has not published the worker.
    let mut old = std::pin::pin!(router.add_worker(&url));
    let resume = tokio::select! {
        result = &mut old => panic!("expected a pending add, got {result:?}"),
        resume = wait => resume.unwrap(),
    };
    assert!(supervisor.match_provider_for_worker(&url).is_some());
    assert!(ctx.worker_registry.get_by_url(&url).is_none());
    router.add_worker(&url).await.unwrap();
    resume.send(()).unwrap();
    assert!(old.await.is_err());
    assert!(ctx.worker_registry.get_by_url(&url).is_some());
    // The same boot now returns 404. Do not synthesize plain attention.
    assert!(supervisor.match_provider_for_worker(&url).is_none());
    server.abort();
}

#[tokio::test]
async fn dynamic_add_binds_only_the_current_workers_recovered_source() {
    use crate::kv_index::source::test_support::{event_payload, full_store};
    use crate::kv_index::KVEvent;
    use crate::routers::router_manager::{RouterId, RouterManager};
    use serde_json::json;

    let topic = "kv/add";
    let sources = Arc::new(Mutex::new(None::<serde_json::Value>));
    // Hold just the requested metadata response, not the retry's own probes.
    let pause = Arc::new(Mutex::new(Some("/v1/models")));
    let (paused, mut gates) = tokio::sync::mpsc::unbounded_channel();
    let app = axum::Router::new().fallback({
        let sources = sources.clone();
        let pause = pause.clone();
        move |uri: axum::http::Uri| async move {
            let path = uri.path();
            let response = match path {
                "/health" => StatusCode::OK.into_response(),
                "/get_server_info" => Json(json!({
                    "model_id": "model", "instance_id": "source", "kv_block_size": 8
                }))
                .into_response(),
                "/v1/models" => Json(json!({"data": []})).into_response(),
                "/kv_routing_capabilities" => {
                    Json(plain_native_layout("model", 0, 8, topic)).into_response()
                }
                "/kv_event_sources" => sources.lock().clone().map_or_else(
                    || StatusCode::SERVICE_UNAVAILABLE.into_response(),
                    |value| Json(value).into_response(),
                ),
                _ => StatusCode::NOT_FOUND.into_response(),
            };
            let hold = pause.lock().take_if(|expected| *expected == path).is_some();
            if hold {
                let (release, wait) = tokio::sync::oneshot::channel();
                paused.send(release).unwrap();
                wait.await.unwrap();
            }
            response
        }
    });
    let (url, server) = spawn_mock_http_worker(app).await;
    let config = crate::config::RouterConfig {
        policy: test_kv_policy_config(),
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx = history_context(config);
    let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
    router.kv_reconcile_handle.as_ref().unwrap().abort();
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let policy = ctx.policy_registry.get_default_policy();
    let kv = kv_aware_ops(policy.as_ref()).unwrap();
    let cost = |token| {
        let worker = ctx.worker_registry.get_by_url(&url).unwrap();
        kv.estimate_prefill_work(
            &[(worker.as_ref(), &[vec![token; 9]], true)],
            &mut crate::policies::PromptHashes::new(),
        )[0]
        .new_prefill_tokens
    };
    let publish = |changed: &HashMap<String, WorkerRegistration>| {
        let _guard = router.kv_membership.lock();
        Router::publish_kv_changes(
            supervisor,
            &ctx.worker_registry,
            &ctx.policy_registry,
            None,
            |base| changed.contains_key(base),
        );
    };
    let recover = async |publisher: &NativePublisher, token| {
        *sources.lock() = Some(publisher.sources(0, topic));
        let changed = supervisor.refresh_discovered_workers().await;
        assert!(changed.contains_key(&url));
        publish(&changed);
        publisher.bootstrap(topic).await;
        let store = KVEvent::BlockStored(full_store(&[token; 8], 8, None));
        publisher.send(topic, 0, &event_payload(1.0, &[store], Some(0)));
        let provider = supervisor.match_provider_for_worker(&url).unwrap();
        wait_for_kv(|| !provider.matches(&[token; 9], 8, None, 0).is_empty()).await;
        changed
    };
    let (a, b) = (NativePublisher::new(), NativePublisher::new());
    let timeout = Duration::from_secs(5);
    let mut paused_response = async || {
        tokio::time::timeout(timeout, gates.recv())
            .await
            .unwrap()
            .unwrap()
    };
    // A superseded add must not claim the empty slot while A is probing.
    let mut old = std::pin::pin!(router.add_worker(&url));
    let old_labels = tokio::select! {
        result = &mut old => panic!("expected a pending add, got {result:?}"),
        release = paused_response() => release,
    };
    *pause.lock() = Some("/v1/models");
    let (added, changed) = tokio::join!(router.add_worker(&url), async {
        let release = paused_response().await;
        old_labels.send(()).unwrap();
        assert!(old.await.unwrap_err().contains("replaced during discovery"));
        // A's retry publishes before the direct add can bind a target.
        assert!(ctx.worker_registry.get_by_url(&url).is_none());
        let changed = recover(&a, 1).await;
        release.send(()).unwrap();
        changed
    });
    added.unwrap();
    let recovered = cost(1);
    assert!(supervisor.refresh_discovered_workers().await.is_empty());
    let stable = cost(1);

    // Publish A once it is visible, then delay a second publication until
    // the manager has replaced it with B at the same URL.
    publish(&changed);
    assert_eq!(cost(1), 1);
    let manager = RouterManager::new(
        ctx.router_config.clone(),
        ctx.client.clone(),
        ctx.worker_registry.clone(),
        ctx.policy_registry.clone(),
    );
    manager.register_router(RouterId::new("http-regular".into()), router.clone());
    let config = serde_json::from_value(json!({"url": url, "model_id": "model"})).unwrap();
    *sources.lock() = None;
    *pause.lock() = Some("/kv_event_sources");
    let (added, during) = tokio::join!(manager.add_worker(config), async {
        let release = paused_response().await;
        let during = cost(1);
        release.send(()).unwrap();
        during
    });
    added.unwrap();
    let failed = cost(1);
    publish(&changed);
    assert_eq!(
        (recovered, stable, during, failed, cost(1)),
        (1, 1, 9, 9, 9)
    );
    recover(&b, 2).await;
    assert_eq!((cost(1), cost(2)), (9, 1));

    // The manager and direct path share the same admission. Stale publications
    // cannot retire or attach the previous source while a new add is probing.
    manager.remove_worker_from_registry(&url).unwrap();
    assert!(supervisor.worker_admission(&url).is_none());
    *sources.lock() = None;
    *pause.lock() = Some("/kv_event_sources");
    let (added, ()) = tokio::join!(router.add_worker(&url), async {
        let release = paused_response().await;
        assert!(ctx.worker_registry.get_by_url(&url).is_none());
        assert!(supervisor.worker_admission(&url).is_some());
        publish(&changed);
        release.send(()).unwrap();
    });
    added.unwrap();
    assert_eq!(cost(2), 9);
    router.remove_worker(&url);
    assert!(supervisor.worker_admission(&url).is_none());
    supervisor.shutdown();
    server.abort();
}

async fn exercise_future_http_worker(managed: bool, history: bool) {
    use crate::config::{PolicyConfig, RouterConfig};
    use crate::kv_index::source::test_support::{event_payload, full_store, gpu_remove};
    use crate::kv_index::KVEvent;
    use crate::protocols::worker_spec::WorkerConfigRequest;
    use crate::routers::router_manager::{RouterId, RouterManager};
    use axum::routing::get;
    use serde_json::json;

    let publisher = NativePublisher::new();
    let topic = "kv/future";
    let sources = publisher.sources(0, topic);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker = format!("http://{}", listener.local_addr().unwrap());
    let config = RouterConfig {
        enable_igw: managed,
        policy: PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Box::new(
                serde_json::from_value(json!({&worker: {
                    "endpoints": [sources["0"]["endpoint"]],
                    "replay_endpoints": [sources["0"]["replay_endpoint"]],
                    "block_size": 8, "model": "future-model",
                    "hybrid": plain_native_layout("future-model", 0, 8, topic)
                }}))
                .unwrap(),
            ),
        },
        kv_event_strict_recovery: true,
        kv_aware_completion_history: history,
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx = history_context(config);
    let policy = ctx.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let slots = kv.slot_manager().unwrap();
    let target = crate::kv_index::RoutableTarget {
        instance_id: worker.clone().into(),
        dp_rank: 0,
    };
    // The saved mapping supplies discovery; both cold and history-warmed
    // requests must reserve their full input through the actual HTTP caller.
    // The later worker has no discovery endpoints.
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route(
            "/v1/completions",
            axum::routing::post({
                let (slots, target) = (slots.clone(), target.clone());
                move || {
                    assert_eq!(slots.sample(&target), prefill_sample(9));
                    async { Json(json!({"choices": [{"text": "generated"}]})) }
                }
            }),
        );
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
    assert_eq!(router.completion_history.is_some(), history && !managed);
    let reconcile = router.kv_reconcile_handle.as_ref().unwrap().abort_handle();
    let manager = managed.then(|| {
        let manager = RouterManager::new(
            ctx.router_config.clone(),
            ctx.client.clone(),
            ctx.worker_registry.clone(),
            ctx.policy_registry.clone(),
        );
        manager.register_router(RouterId::new("http-regular".into()), router.clone());
        manager
    });
    if let Some(manager) = &manager {
        let registration: WorkerConfigRequest = serde_json::from_value(json!({
            "url": worker, "model_id": "future-model", "labels": {"policy": "kv_aware"}
        }))
        .unwrap();
        manager.add_worker(registration.clone()).await.unwrap();
        let mut other = registration;
        other.url = format!("{worker}/other");
        other.model_id = Some("other-model".into());
        manager.add_worker(other).await.unwrap();
    } else {
        router.add_worker(&worker).await.unwrap();
    }
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let provider = supervisor.match_provider_for_worker(&worker).unwrap();
    publisher.bootstrap(topic).await;
    let store = full_store(&[1; 8], 8, None);
    let mut pool_store = full_store(&[77; 8], 8, None);
    pool_store.ownership = Some("pool".into());
    let payload = event_payload(
        1.0,
        &[
            KVEvent::BlockStored(store.clone()),
            KVEvent::BlockStored(pool_store),
        ],
        Some(0),
    );
    let lookup = || provider.matches(&[1; 9], 8, None, 0);
    publisher.send(topic, 0, &payload);
    wait_for_kv(|| !lookup().is_empty()).await;
    let hits = lookup();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].target.instance_id.as_ref(), worker);
    assert_eq!(hits[0].segments, [(0, 1)]);
    // The device hit proves the same batch containing the pool-owned page
    // was consumed. The extra token leaves a full block eligible to match.
    assert!(provider.matches(&[77; 9], 8, None, 0).is_empty());

    let prompts = [vec![1; 9]];
    let remaining = |policy: &Arc<dyn LoadBalancingPolicy>, worker: &dyn Worker| {
        kv_aware_ops(policy.as_ref())
            .unwrap()
            .estimate_prefill_work(
                &[(worker, &prompts, true)],
                &mut crate::policies::PromptHashes::new(),
            )[0]
        .new_prefill_tokens
    };
    if !history {
        let old = router.worker_registry.get_by_url(&worker).unwrap();
        assert_eq!(remaining(&policy, old.as_ref()), 1);
        let registration = supervisor.worker_registration_for_worker(&worker).unwrap();
        let info = registration.info.unwrap();
        // Keep the publisher alive while replacing only the local Worker.
        router.worker_registry.remove_by_url(&worker).unwrap();
        let replacement: Arc<dyn Worker> =
            Arc::new(BasicWorker::new(worker.clone(), WorkerType::Regular));
        router.worker_registry.register(replacement.clone());
        Router::attach_kv_provider(
            &ctx.policy_registry,
            &replacement,
            None,
            None,
            history.then_some(HistoryPlugin),
        );
        assert!(!lookup().is_empty());
        assert_eq!(remaining(&policy, replacement.as_ref()), 9);
        router.register_kv_target(&replacement, Some(&info));
        assert_eq!(remaining(&policy, replacement.as_ref()), 1);
    } else if let Some(manager) = &manager {
        let target = router.available_workers(Some("future-model"));
        let other = router.available_workers(Some("other-model"));
        assert_eq!(target.len(), 1);
        assert_eq!(other.len(), 1);
        assert_eq!(target[0].url(), worker);
        assert_ne!(target[0].url(), other[0].url());
        let model = ctx.policy_registry.get_policy_or_default("future-model");
        let default = ctx.policy_registry.get_default_policy();
        assert!(!Arc::ptr_eq(&model, &default));
        for policy in [&model, &default] {
            assert_eq!(remaining(policy, target[0].as_ref()), 1);
            assert_eq!(remaining(policy, other[0].as_ref()), 9);
        }
        assert_eq!(
            Arc::weak_count(&target[0]),
            0,
            "IGW keeps ordinary cache credit without a history witness"
        );
        let removed = event_payload(2.0, &[gpu_remove(Some(0), store.block_hashes)], Some(0));
        publisher.send(topic, 1, &removed);
        wait_for_kv(|| lookup().is_empty()).await;
        for policy in [&model, &default] {
            assert_eq!(remaining(policy, target[0].as_ref()), 9);
        }
        publisher.send(topic, 2, &payload);
        wait_for_kv(|| !lookup().is_empty()).await;
        manager.remove_worker_from_registry(&worker).unwrap();
        assert!(supervisor.match_provider_for_worker(&worker).is_none());
        assert!(lookup().is_empty());
        assert!(router.available_workers(Some("future-model")).is_empty());
        assert_eq!(router.available_workers(Some("other-model")).len(), 1);
        for policy in [&model, &default] {
            assert_eq!(remaining(policy, target[0].as_ref()), 9);
        }
    } else {
        let req: CompletionRequest =
            serde_json::from_value(json!({"model":"future-model","prompt":vec![77;9]})).unwrap();
        let registered = router.worker_registry.get_by_url(&worker).unwrap();
        assert_eq!(Arc::weak_count(&registered), 1);
        let prefix = || kv.observed_completion_prefix(registered.as_ref(), &[77; 9]);
        let dispatch = async |expected| {
            assert_eq!(prefix(), 0);
            let response = router.route_completion(None, &req, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
            assert_eq!(prefix(), expected);
            assert_eq!(slots.sample(&target), LoadSample::default());
        };
        dispatch(8).await;
        {
            let _guard = router.kv_membership.lock();
            Router::publish_kv_changes(
                supervisor,
                &ctx.worker_registry,
                &ctx.policy_registry,
                router.completion_history,
                |url| url == worker,
            );
        }
        dispatch(8).await;
        // A retired source cannot contribute or learn while its HTTP worker remains live.
        supervisor.on_worker_removed(&worker);
        assert!(supervisor.match_provider_for_worker(&worker).is_none());
        assert!(lookup().is_empty());
        assert!(Arc::ptr_eq(
            &router.worker_registry.get_by_url(&worker).unwrap(),
            &registered
        ));
        dispatch(0).await;

        // Reinstall the source to isolate registration across transports.
        let info = supervisor.on_worker_added(&worker).await.unwrap();
        assert!(info.cache_key.is_some());
        assert!(supervisor.match_provider_for_worker(&worker).is_some());
        router.worker_registry.remove_by_url(&worker).unwrap();
        let grpc: Arc<dyn Worker> = Arc::new(BasicWorker::with_connection_mode(
            worker.clone(),
            WorkerType::Regular,
            crate::core::ConnectionMode::Grpc,
        ));
        router.worker_registry.register(grpc.clone());
        assert!(!Arc::ptr_eq(&registered, &grpc));
        let degraded = WorkerKvInfo {
            instance_id: "degraded-worker".into(),
            cache_key: None,
            ..info.clone()
        };
        for (discovery, target) in [
            (None, worker.as_str()),
            (Some(&degraded), degraded.instance_id.as_str()),
        ] {
            Router::attach_kv_provider(
                &ctx.policy_registry,
                &grpc,
                None,
                discovery,
                history.then_some(HistoryPlugin),
            );
            assert_eq!(Arc::weak_count(&grpc), 0, "{target}");
            let candidates = std::slice::from_ref(&grpc);
            let history = kv.capture_history_registrations(candidates, "future-model");
            let (receipt, _, observation, _) = select_with_kv_observation_and_history(
                kv,
                candidates,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(&[77; 9])),
                    ..NO_KV_INPUT
                },
                SelectionIdentity::default(),
                &[],
                Some(&history),
            )
            .unwrap();
            assert!(observation.is_none(), "{target}");
            assert_eq!(receipt.new_prefill_tokens, 9, "{target}");
            // The HTTP origin remains the local load key even with a different publisher.
            assert_eq!(
                receipt.decision.target.instance_id.as_ref(),
                worker.as_str()
            );
            drop(RequestLoadGuard::from_selection(
                grpc.clone(),
                Some((receipt, None)),
                true,
            ));
            assert_history_idle(kv, candidates);
        }
        router.register_kv_target(&grpc, Some(&info));
        // The verified gRPC registration replaces the HTTP witness.
        assert_eq!(Arc::weak_count(&grpc), 1);
        assert_eq!(Arc::weak_count(&registered), 0);
    }
    supervisor.shutdown();
    task.abort();
    drop(manager);
    drop(router);
    wait_for_kv(|| reconcile.is_finished()).await;
}

#[test]
fn regular_worker_removal_clears_both_policy_bindings() {
    use crate::kv_index::source::test_support::full_binding;
    use crate::kv_index::{CacheKey, RoutableTarget};

    let router = create_test_kv_router();
    let workers: [Arc<dyn Worker>; 2] = ["http://one", "http://two"].map(|url| {
        Arc::new(
            BasicWorker::new(url.into(), WorkerType::Regular)
                .with_labels(HashMap::from([("model_id".into(), "m".into())])),
        ) as Arc<dyn Worker>
    });
    for worker in &workers {
        router.worker_registry.register(worker.clone());
        router
            .policy_registry
            .on_worker_added("m", Some("kv_aware"));
    }
    let model = router.policy_registry.get_policy("m").unwrap();
    let default = router.policy_registry.get_default_policy();
    assert!(!Arc::ptr_eq(&default, &model));
    let worker = workers[0].as_ref();
    let target = RoutableTarget {
        instance_id: "cached-source".into(),
        dp_rank: 0,
    };
    let policies = [
        kv_aware_policy(default.as_ref()).unwrap(),
        kv_aware_policy(model.as_ref()).unwrap(),
    ];
    for policy in policies {
        policy.register_target_with_cache_identity(
            worker.url(),
            target.clone(),
            CacheKey {
                model: "m".into(),
                block_size: 4,
            },
            Arc::new(full_binding(target.clone(), 4)),
        );
        assert_eq!(policy.target_for_worker(worker), target);
    }
    router.remove_worker(worker.url());
    assert_eq!(router.worker_registry.get_by_model_fast("m").len(), 1);
    for policy in policies {
        assert_eq!(
            policy.target_for_worker(worker).instance_id.as_ref(),
            worker.url()
        );
    }
}

#[test]
fn inferred_adapter_requires_a_complete_pool_of_base_model_names() {
    let worker = |url: &str, model: &str, aliases: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorker::new(url.into(), WorkerType::Regular).with_labels(HashMap::from([
                ("model_id".into(), model.into()),
                ("served_model_aliases".into(), aliases.into()),
            ])),
        )
    };
    let base = worker("http://known", "base", "alias");
    let unknown = worker("http://unknown", "unknown", "");
    let workers = [base.clone(), unknown];
    assert_eq!(inferred_lora_name(&workers, "other"), None);
    assert_eq!(
        inferred_lora_name(std::slice::from_ref(&base), "alias"),
        None
    );
    assert_eq!(inferred_lora_name(&[base], "adapter"), Some("adapter"));
    let unlabeled_with_alias = [worker("http://aliased", UNLABELED_WORKER_MODEL_ID, "alias")];
    assert!(!crate::kv_index::discovery::worker_serves_base_model(
        unlabeled_with_alias[0].as_ref(),
        UNLABELED_WORKER_MODEL_ID,
    ));
    assert_eq!(
        inferred_lora_name(&unlabeled_with_alias, UNLABELED_WORKER_MODEL_ID),
        None
    );
    assert_eq!(
        inferred_lora_name(&unlabeled_with_alias, "adapter"),
        Some("adapter")
    );
    let unlabeled_only = [worker(
        "http://unclassified",
        UNLABELED_WORKER_MODEL_ID,
        UNLABELED_WORKER_MODEL_ID,
    )];
    assert_eq!(inferred_lora_name(&unlabeled_only, "adapter"), None);
    let mut router = create_test_kv_router();
    let (supervisor, _) =
        crate::kv_index::KvIndexSupervisor::new_http_full_attention(Client::new());
    router.kv_index_supervisor = Some(Arc::new(supervisor));
    assert_eq!(
        router.kv_placement_eligibility(&workers, Some("alias"), None, false),
        Some(vec![true, false])
    );
    assert_eq!(
        router.kv_placement_eligibility(&workers, Some("other"), None, false),
        Some(vec![false, false])
    );
}

#[tokio::test]
async fn sequential_pinned_adds_keep_warm_siblings_and_remove_exactly_one_rank() {
    check_pinned_adds(AddOrder::Sequential).await;
}

#[tokio::test]
async fn concurrent_pinned_adds_share_the_winning_registration() {
    check_pinned_adds(AddOrder::Concurrent).await;
}

#[tokio::test]
async fn pinned_add_rediscovers_after_last_sibling_removed_during_labels() {
    check_pinned_adds(AddOrder::Replace).await;
}

#[tokio::test]
async fn second_rank_restores_load_only_sibling_after_a_failed_probe() {
    check_pinned_adds(AddOrder::Retry).await;
}

#[tokio::test]
async fn removed_registration_rejects_late_probe_and_allows_retry() {
    check_pinned_adds(AddOrder::RemoveDuringRetry).await;
}

#[tokio::test]
async fn single_worker_recovers_from_first_source_503_without_another_add() {
    check_pinned_adds(AddOrder::BackgroundRetry).await;
}

enum AddOrder {
    BackgroundRetry,
    Sequential,
    Concurrent,
    Replace,
    Retry,
    RemoveDuringRetry,
}

async fn check_pinned_adds(order: AddOrder) {
    let interrupted = matches!(order, AddOrder::RemoveDuringRetry);
    let background = matches!(order, AddOrder::BackgroundRetry);
    let retry = interrupted || matches!(order, AddOrder::Retry);
    let concurrent = matches!(order, AddOrder::Concurrent);
    let replace = matches!(order, AddOrder::Replace);
    use crate::kv_index::source::test_support::{event_payload, full_store};
    use crate::kv_index::KVEvent;
    use axum::{routing::get, Json};
    use serde_json::json;

    let publishers = [NativePublisher::new(), NativePublisher::new()];
    let topic = "kv/slots";
    let endpoints = |pair: &[NativePublisher; 2]| {
        let mut sources = pair[0].sources(0, topic);
        sources["1"] = pair[1].sources(1, topic)["1"].take();
        sources
    };
    let sources = endpoints(&publishers);
    // Isolate the retired subscriber's pending replay from the new one.
    let retired = replace.then(|| [NativePublisher::new(), NativePublisher::new()]);
    let original = retired.as_ref().map(endpoints);
    let first = Arc::new(std::sync::atomic::AtomicBool::new(replace));
    let mut layout = plain_native_layout("router-dense", 0, 8, topic);
    layout["ranks"]
        .as_array_mut()
        .unwrap()
        .push(plain_native_layout("router-dense", 1, 8, topic)["ranks"][0].take());
    let fail_once = Arc::new(std::sync::atomic::AtomicBool::new(retry || background));
    let labels = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let gates = (labels.clone(), resume.clone());
    let probe_gates = gates.clone();
    let pause = Arc::new(std::sync::atomic::AtomicBool::new(interrupted));
    let app = axum::Router::new()
        .route(
            "/v1/models",
            get(move |headers: axum::http::HeaderMap| async move {
                if replace
                    && headers
                        .get("x-data-parallel-rank")
                        .is_some_and(|h| h == "1")
                {
                    gates.0.notify_one();
                    gates.1.notified().await;
                }
                Json(json!({"data":[]}))
            }),
        )
        .route("/health", get(|| async { "ok" }))
        .route(
            "/get_server_info",
            get(|| async {
                Json(json!({
                    "model_id": "router-dense", "instance_id": "shared", "kv_block_size": 8
                }))
            }),
        )
        .route(
            "/kv_event_sources",
            get(move || async move {
                if first.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    return Json(original.unwrap()).into_response();
                }
                if fail_once.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                if pause.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    probe_gates.0.notify_one();
                    probe_gates.1.notified().await;
                }
                Json(sources).into_response()
            }),
        )
        .route(
            "/kv_routing_capabilities",
            get(move || async move { Json(layout) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = crate::config::RouterConfig {
        intra_node_data_parallel_size: 2,
        policy: crate::config::PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let router = Router::new(vec![], &ctx).await.unwrap();
    let zero = format!("{base}@0");
    let one = format!("{base}@1");
    if concurrent {
        let (a, b) = tokio::join!(router.add_worker(&zero), router.add_worker(&one));
        a.unwrap();
        b.unwrap();
    } else if !replace {
        router.add_worker(&zero).await.unwrap();
    }
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    if replace || interrupted {
        let remove = async {
            tokio::time::timeout(std::time::Duration::from_secs(5), labels.notified())
                .await
                .unwrap();
            router.remove_worker(&zero);
            assert!(supervisor.match_provider_for_worker(&base).is_none());
            resume.notify_one();
        };
        let target = if interrupted { &one } else { &base };
        let (add, ()) = tokio::join!(router.add_worker(target), remove);
        if interrupted {
            assert!(add.unwrap_err().contains("removed during discovery"));
            assert!(router.get_worker_urls().is_empty());
        } else {
            add.unwrap();
        }
    }
    if background {
        assert!(supervisor.match_provider_for_worker(&base).is_none());
        // Only the router's periodic refresh can make progress.
        wait_for_kv(|| supervisor.match_provider_for_worker(&base).is_some()).await;
    }
    if retry {
        assert!(supervisor.match_provider_for_worker(&base).is_none());
        let stale = supervisor.worker_registrations();
        router.add_worker(&one).await.unwrap();
        if !interrupted {
            assert!(stale[&base].provider.is_none());
            let _guard = router.kv_membership.lock();
            Router::publish_kv_changes(
                supervisor,
                &ctx.worker_registry,
                &ctx.policy_registry,
                router.completion_history,
                |url| stale.contains_key(url),
            );
        }
    }
    let provider = supervisor.match_provider_for_worker(&base).unwrap();
    for (rank, publisher) in publishers.iter().enumerate() {
        publisher.bootstrap(topic).await;
        let token = rank as u32 + 1;
        let store = full_store(&[token; 8], 8, None);
        let warm = event_payload(1.0, &[KVEvent::BlockStored(store)], Some(rank as u32));
        publisher.send(topic, 0, &warm);
        wait_for_kv(|| {
            !provider
                .matches(&[token; 9], 8, None, rank as u32)
                .is_empty()
        })
        .await;
    }
    if matches!(order, AddOrder::Sequential) {
        router.add_worker(&one).await.unwrap();
    }
    let policy = ctx.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let check = |url: &str, token| {
        let worker = ctx.worker_registry.get_by_url(url).unwrap();
        let receipt = kv
            .select_worker_with_receipt(
                std::slice::from_ref(&worker),
                Some(&[token; 9]),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        assert_eq!(receipt.new_prefill_tokens, 1);
        receipt.slot.unwrap().release();
        worker.decrement_load();
    };
    if background {
        check(&zero, 1);
        router.remove_worker(&zero);
        assert!(supervisor.match_provider_for_worker(&base).is_none());
        server.abort();
        return;
    }
    if !replace && !interrupted {
        check(&zero, 1);
        check(&one, 2);
        router.remove_worker(&zero);
    }
    assert!(ctx.worker_registry.get_by_url(&zero).is_none());
    check(&one, 2);
    router.add_worker(&zero).await.unwrap();
    check(&zero, 1);
    // Removing one rank must leave the shared publisher available to a replacement.
    router.remove_worker(&one);
    router.add_worker(&one).await.unwrap();
    check(&one, 2);
    router.remove_worker(&base);
    assert!(router.get_worker_urls().is_empty());
    assert!(supervisor.match_provider_for_worker(&base).is_none());
    server.abort();
}

#[tokio::test]
async fn discovered_http_sources_use_full_attention_admission_through_router_startup_and_add() {
    use crate::config::{PolicyConfig, RouterConfig};
    use crate::kv_index::source::test_support::{event_payload, full_store};
    use crate::kv_index::{BlockRemoved, KVEvent, StorageTier};
    use axum::{routing::get, Json};
    use serde_json::json;

    let topic = "kv/router";
    for (empty_start, pinned) in [(false, false), (true, false), (false, true), (true, true)] {
        let publisher = NativePublisher::new();
        let sources = publisher.sources(3, topic);
        let layout = plain_native_layout("router-dense", 3, 8, topic);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let metadata_requests = requests.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/v1/completions",
                axum::routing::post(|headers: HeaderMap| async move {
                    assert_eq!(headers["X-data-parallel-rank"], "0");
                    Json(json!({"choices": []}))
                }),
            )
            .fallback(get(move |request: Request| {
                let (sources, layout, requests) =
                    (sources.clone(), layout.clone(), metadata_requests.clone());
                async move {
                    let authorization = request
                        .headers()
                        .get("authorization")
                        .and_then(|value| value.to_str().ok());
                    let path = request.uri().path();
                    requests
                        .lock()
                        .push((path.to_owned(), authorization.map(str::to_owned)));
                    if authorization != Some("Bearer backend-key") {
                        return StatusCode::UNAUTHORIZED.into_response();
                    }
                    match path {
                        "/get_server_info" => Json(json!({
                            "model_id": "router-dense", "instance_id": "router-source",
                            "kv_block_size": 8
                        }))
                        .into_response(),
                        "/metrics" if pinned => r#"vllm:cache_config_info{engine="3",prefix_caching_hash_algo="sha256_cbor"} 1"#.into_response(),
                        "/kv_event_sources" => Json(sources).into_response(),
                        "/kv_routing_capabilities" => Json(layout).into_response(),
                        _ => StatusCode::NOT_FOUND.into_response(),
                    }
                }
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = format!("http://{}", listener.local_addr().unwrap());
        let http_task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = RouterConfig {
            intra_node_data_parallel_size: if pinned { 2 } else { 1 },
            api_key: Some("backend-key".to_owned()),
            mooncake_store_events: Some("tcp://127.0.0.1:5556".into()),
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let configured = if pinned {
            format!("{worker}@0")
        } else {
            worker.clone()
        };
        let urls = if empty_start {
            vec![]
        } else {
            vec![configured.clone()]
        };
        let router = Router::new(urls, &ctx).await.unwrap();
        if empty_start {
            router.add_worker(&configured).await.unwrap();
        }
        if pinned {
            let slot = ctx.worker_registry.get_by_url(&configured).unwrap();
            assert_eq!(slot.dp_rank(), Some(0));
            let policy = ctx.policy_registry.get_default_policy();
            assert_eq!(
                kv_aware_policy(policy.as_ref())
                    .unwrap()
                    .target_for_worker(slot.as_ref())
                    .dp_rank,
                0
            );
        }
        let supervisor = router.kv_index_supervisor.as_ref().unwrap();
        assert_eq!(supervisor.mooncake_endpoint(), Some("tcp://127.0.0.1:5556"));
        let provider = supervisor.match_provider_for_worker(&worker).unwrap();
        {
            let requests = requests.lock();
            assert!(requests.iter().all(|(_, authorization)| {
                authorization.as_deref() == Some("Bearer backend-key")
            }));
            for path in [
                "/get_server_info",
                "/kv_event_sources",
                "/kv_routing_capabilities",
                "/v1/models",
            ] {
                assert!(
                    requests.iter().any(|(actual, _)| actual == path),
                    "missing authenticated {path}: {requests:?}"
                );
            }
        }
        publisher.bootstrap(topic).await;
        let mut store = full_store(&[1; 8], 8, None);
        store.medium = Some("CPU".into());
        let warm = event_payload(1.0, &[KVEvent::BlockStored(store.clone())], Some(3));
        let lookup = |token| provider.matches(&[token; 9], 8, None, 3);
        let check_hit = |token| {
            let hits = lookup(token);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].target.instance_id.as_ref(), "router-source");
            assert_eq!(hits[0].target.dp_rank, 3);
            assert_eq!(hits[0].tier, StorageTier::HostPinned);
            assert_eq!(hits[0].segments, [(0, 1)]);
        };
        publisher.send(topic, 0, &warm);
        wait_for_kv(|| !lookup(1).is_empty()).await;
        check_hit(1);

        if pinned {
            assert_eq!(provider.index_rank(0), Some(3));
            // The KV lookup uses publisher rank 3, but the worker serves local rank 0.
            let request: CompletionRequest = serde_json::from_value(json!({
                "model": "router-dense", "prompt": vec![1; 9]
            }))
            .unwrap();
            let response = router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }

        if empty_start {
            let removed = KVEvent::BlockRemoved(BlockRemoved {
                block_hashes: store.block_hashes,
                medium: Some("CPU".into()),
                group_idx: Some(0),
                locality: None,
                ownership: None,
            });
            let remove = event_payload(2.0, &[removed], Some(3));
            let mut new = full_store(&[3; 8], 8, None);
            new.medium = Some("CPU".into());
            let fresh = event_payload(3.0, &[KVEvent::BlockStored(new)], Some(3));
            publisher.send(topic, 2, &fresh);
            let request = publisher.replay_request(1).await;
            assert!(lookup(1).is_empty(), "gap must hide the source");
            publisher.reply(&request, topic, &[(1, &remove), (2, &fresh)]);
            wait_for_kv(|| !lookup(3).is_empty()).await;
            check_hit(3);
            assert!(lookup(1).is_empty());
        } else {
            let mut bad = full_store(&[2; 8], 8, None);
            bad.group_idx = Some(1);
            let invalid = event_payload(2.0, &[KVEvent::BlockStored(bad)], Some(3));
            publisher.send(topic, 1, &invalid);
            wait_for_kv(|| lookup(1).is_empty()).await;
            assert!(lookup(2).is_empty());
        }
        supervisor.shutdown();
        if let Some(task) = &router._load_monitor_handle {
            task.abort();
        }
        http_task.abort();
    }
}

#[tokio::test]
async fn completion_cancelled_worker_preparation_never_dispatches() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let (started, mut preparing) = tokio::sync::mpsc::unbounded_channel();
    let (finished, mut prepared) = tokio::sync::mpsc::unbounded_channel();
    let (release, held) = tokio::sync::oneshot::channel();
    let held = Arc::new(Mutex::new(Some(held)));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = calls.clone();
    let app = axum::Router::new()
        .route(
            "/v1/completions/render",
            axum::routing::post(move || {
                let held = held.lock().take().unwrap();
                let (started, finished) = (started.clone(), finished.clone());
                async move {
                    // The Worker job can outlive its cancelled HTTP connection.
                    tokio::spawn(async move {
                        started.send(()).unwrap();
                        held.await.unwrap();
                        finished.send(()).unwrap();
                        Json(serde_json::json!([{"token_ids":[1,2],"features":null}]))
                    })
                    .await
                    .unwrap()
                }
            }),
        )
        .route(
            "/v1/completions",
            axum::routing::post(move || {
                seen.fetch_add(1, Ordering::Relaxed);
                async { Json(serde_json::json!({"choices":[]})) }
            }),
        );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let router = create_test_kv_router();
    router.worker_registry.register(worker.clone());
    let router = Arc::new(router);
    let dispatch = tokio::spawn({
        let router = router.clone();
        async move {
            let raw = bytes::Bytes::from_static(b"{\"prompt\":\"hello\"}");
            router
                .route_completion_raw(
                    None,
                    Arc::new(serde_json::from_slice(&raw).unwrap()),
                    raw,
                    None,
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), preparing.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(worker.load(), 0, "preparation precedes reservation");
    let health = tokio::time::timeout(
        Duration::from_secs(5),
        router.health(Request::new(Body::empty())),
    )
    .await
    .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    dispatch.abort();
    assert!(dispatch.await.unwrap_err().is_cancelled());
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(5), prepared.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "cancelled preparation cannot dispatch later"
    );
    assert_eq!(worker.load(), 0);
    server.abort();
}

#[tokio::test]
async fn completion_worker_errors_preserve_raw_and_release_only_current_load() {
    let mut fixture = completion_response_fixture().await;
    let policy = fixture.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let manager = kv.slot_manager().unwrap();
    let target = kv.target_for_worker(fixture.worker.as_ref());
    manager.begin_prefill(&target, 7);
    fixture.worker.increment_load();
    for (case, raw, status, tokens) in [
        (
            "invalid_ids",
            b" {\"prompt\":[-1]} ".as_slice(),
            StatusCode::BAD_REQUEST,
            0,
        ),
        (
            "invalid_worker_options",
            b"{\"prompt\":[1,2],\"add_special_tokens\":\"invalid\"}".as_slice(),
            StatusCode::BAD_REQUEST,
            2,
        ),
        (
            "preparation_unavailable",
            b"{\"prompt\":\"hello\"}".as_slice(),
            StatusCode::SERVICE_UNAVAILABLE,
            0,
        ),
    ] {
        let raw = bytes::Bytes::from_static(raw);
        let dispatch = tokio::spawn({
            let (router, raw) = (fixture.router.clone(), raw.clone());
            async move {
                router
                    .route_completion_raw(
                        None,
                        Arc::new(serde_json::from_slice(&raw).unwrap()),
                        raw,
                        None,
                    )
                    .await
            }
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
                .await
                .unwrap()
                .unwrap(),
            raw,
            "{case}"
        );
        assert_eq!(fixture.worker.load(), 2, "{case}");
        assert_eq!(
            manager.sample(&target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7 + tokens,
                active_requests: 2
            },
            "{case}"
        );
        fixture
            .responses
            .send((status, "worker validation or service error").into_response())
            .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(5), dispatch)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), status, "{case}");
        assert_eq!(
            to_bytes(response.into_body(), usize::MAX).await.unwrap(),
            "worker validation or service error",
            "{case}"
        );
        assert_eq!(fixture.worker.load(), 1, "{case}");
        assert_eq!(
            manager.sample(&target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1
            },
            "{case}"
        );
    }
}

#[tokio::test]
async fn program_retry_settles_before_readmission_and_cancellation_frees_worker() {
    for remove_named_worker in [false, true] {
        check_program_retry(remove_named_worker).await;
    }
}

async fn check_program_retry(remove_named_worker: bool) {
    let mut fixture =
        completion_response_fixture_for_model(remove_named_worker.then_some("m")).await;
    let mut fallback = if remove_named_worker {
        Some(completion_response_fixture().await)
    } else {
        None
    };
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
    let router = Arc::get_mut(&mut fixture.router).unwrap();
    router.program_scheduler = Some(scheduler.clone());
    router.retry_config = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        jitter_factor: 0.0,
        ..Default::default()
    };
    if let Some(fallback) = &fallback {
        router.worker_registry.register(fallback.worker.clone());
    }
    let policy = router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let slots = kv.slot_manager().unwrap();
    let registry = router.worker_registry.clone();
    let router = fixture.router.clone();
    let mut task = tokio::spawn(async move {
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"m", "prompt":[1,2,3],
            "vllm_xargs":{"agentic_context":{"program_id":"retry","expected_resume":false}}
        }))
        .unwrap();
        router
            .route_typed_request(None, &request, "/v1/completions", None)
            .await
    });
    // expected_resume=false closes the previous generation even on failure.
    // A single active generation and one slot must be visible on each dispatch.
    let mut generations = vec![];
    for attempt in 0..2 {
        let active = if attempt == 1 {
            fallback.as_mut().unwrap_or(&mut fixture)
        } else {
            &mut fixture
        };
        tokio::select! {
            request = tokio::time::timeout(Duration::from_secs(5), active.requests.recv()) => {
                request.expect("worker dispatch timed out").expect("worker stopped");
            }
            response = &mut task => {
                panic!("attempt {attempt} ended without dispatch: {}", response.unwrap().status());
            }
        }
        assert_eq!(active.worker.load(), 1);
        assert_eq!(
            slots
                .sample(&kv.target_for_worker(active.worker.as_ref()))
                .active_requests,
            1
        );
        let snapshot = scheduler.diagnostics();
        assert_eq!(
            snapshot
                .ranks
                .iter()
                .map(|r| r.router_in_flight_requests)
                .sum::<usize>(),
            1
        );
        let rank = snapshot
            .ranks
            .iter()
            .find(|r| r.target_id == active.worker.url())
            .unwrap();
        assert_eq!(rank.router_in_flight_requests, 1);
        assert_eq!(rank.programs.len(), 1);
        generations.push(rank.programs[0].generation);
        if attempt == 0 {
            if remove_named_worker {
                registry.remove_by_url(active.worker.url()).unwrap();
            }
            active
                .responses
                .send(StatusCode::SERVICE_UNAVAILABLE.into_response())
                .unwrap();
        }
    }
    if remove_named_worker {
        assert_eq!(fixture.worker.load(), 0);
        assert_eq!(
            slots
                .sample(&kv.target_for_worker(fixture.worker.as_ref()))
                .active_requests,
            0
        );
    } else {
        assert!(generations[1] > generations[0], "{generations:?}");
    }
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    for worker in std::iter::once(&fixture.worker).chain(fallback.iter().map(|f| &f.worker)) {
        assert_eq!(worker.load(), 0);
        assert_eq!(
            slots.sample(&kv.target_for_worker(worker.as_ref())),
            crate::policies::LoadSample::default()
        );
    }
    let snapshot = scheduler.diagnostics();
    assert_eq!(snapshot.retained_requests, 0);
    assert!(snapshot
        .ranks
        .iter()
        .all(|rank| rank.router_in_flight_requests == 0 && rank.programs.is_empty()));
}

#[tokio::test]
async fn completion_retry_reselects_another_worker_and_preserves_active_request() {
    assert_completion_retry_reuses_preparation(false).await;
}

#[tokio::test]
async fn completion_retry_refreshes_only_the_reregistered_worker() {
    assert_completion_retry_reuses_preparation(true).await;
}

async fn assert_completion_retry_reuses_preparation(reregister: bool) {
    let mut router = create_test_kv_router();
    router.completion_history = Some(HistoryPlugin);
    router.retry_config = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        jitter_factor: 0.0,
        ..Default::default()
    };
    let mut servers = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        router.worker_registry.register(worker.clone());
        let (captured, requests) = tokio::sync::mpsc::unbounded_channel();
        let preparations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let prepare = preparations.clone();
        let app = axum::Router::new()
            .route(
                "/v1/completions/render",
                axum::routing::post(move || {
                    prepare.fetch_add(1, Ordering::Relaxed);
                    async { Json(serde_json::json!([{"token_ids":[1,3,4],"features":null}])) }
                }),
            )
            .route(
                "/v1/completions",
                axum::routing::post(move |body: bytes::Bytes| {
                    let (reply, response) = tokio::sync::oneshot::channel::<Response>();
                    captured.send((body, reply)).unwrap();
                    async move { response.await.unwrap() }
                }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        servers.push((worker, requests, preparations, server));
    }
    let (first, mut first_requests, first_preparations, first_server) = servers.remove(0);
    let (second, mut second_requests, second_preparations, second_server) = servers.remove(0);
    second.set_healthy(false);
    let policy = router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let manager = kv.slot_manager().unwrap();
    let first_target = kv.target_for_worker(first.as_ref());
    let second_target = kv.target_for_worker(second.as_ref());
    for (worker, target) in [(&first, &first_target), (&second, &second_target)] {
        register_history_target(kv, worker, target.clone(), "qwen3", 2);
    }
    let router = Arc::new(router);
    let dispatch = |raw: bytes::Bytes| {
        let router = router.clone();
        tokio::spawn(async move {
            let request = Arc::new(serde_json::from_slice(&raw).unwrap());
            let response = router.route_completion_raw(None, request, raw, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
        })
    };
    // Keep a real request active on A throughout the foreground request's retry.
    let background = dispatch(bytes::Bytes::from_static(
        b"{\"model\":\"qwen3\",\"prompt\":[1,2]}",
    ));
    let (_, background_reply) = tokio::time::timeout(Duration::from_secs(5), first_requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.load(), 1);
    assert_eq!(
        manager.sample(&first_target),
        crate::policies::LoadSample {
            active_prefill_tokens: 2,
            active_requests: 1,
        }
    );
    manager.begin_prefill(&second_target, 64);
    second.increment_load();
    let second_background = RequestLoadGuard::new(
        Some(second.clone()),
        Some(KvRequestSlot::new(
            manager.clone(),
            second_target.clone(),
            64,
            None,
        )),
    );
    second.set_healthy(true);
    let raw = bytes::Bytes::from_static(b" { \"model\":\"qwen3\", \"prompt\":\"hello world\" }\n");
    let foreground = dispatch(raw.clone());
    let (body, reply) = tokio::time::timeout(Duration::from_secs(5), first_requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(body, raw);
    assert_eq!(first.load(), 2);
    assert_eq!(
        manager.sample(&first_target),
        crate::policies::LoadSample {
            active_prefill_tokens: 5,
            active_requests: 2,
        }
    );
    drop(second_background);
    first.set_healthy(false);
    if reregister {
        // The new registration uses the same origin. The retry can still reuse
        // the second worker's tokens while refreshing the replaced origin.
        router.worker_registry.register(Arc::new(BasicWorker::new(
            first.url().to_owned(),
            WorkerType::Regular,
        )));
    }
    reply
        .send(StatusCode::INTERNAL_SERVER_ERROR.into_response())
        .unwrap();
    let (body, reply) = tokio::time::timeout(Duration::from_secs(5), second_requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(body, raw);
    assert_eq!((first.load(), second.load()), (1, 1));
    assert_eq!(
        manager.sample(&first_target),
        crate::policies::LoadSample {
            active_prefill_tokens: 2,
            active_requests: 1,
        }
    );
    assert_eq!(
        manager.sample(&second_target),
        crate::policies::LoadSample {
            active_prefill_tokens: 3,
            active_requests: 1,
        }
    );
    reply
        .send(Json(serde_json::json!({"choices":[{"text":"ok"}]})).into_response())
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), foreground)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            first_preparations.load(Ordering::Relaxed),
            second_preparations.load(Ordering::Relaxed),
        ),
        (if reregister { 2 } else { 1 }, 1),
        "prepare each registration once across retries"
    );
    assert_eq!((first.load(), second.load()), (1, 0));
    // A returned 500 and the outstanding request has not seen headers.
    // Only the successful attempt on B learned a complete two-token block.
    assert_eq!(kv.observed_completion_prefix(first.as_ref(), &[1, 3, 4]), 0);
    assert_eq!(
        kv.observed_completion_prefix(second.as_ref(), &[1, 3, 4]),
        2
    );
    assert_eq!(
        manager.sample(&first_target),
        crate::policies::LoadSample {
            active_prefill_tokens: 2,
            active_requests: 1,
        }
    );
    assert_eq!(
        manager.sample(&second_target),
        crate::policies::LoadSample::default()
    );
    background_reply
        .send(Json(serde_json::json!({"choices":[]})).into_response())
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), background)
        .await
        .unwrap()
        .unwrap();
    assert_eq!((first.load(), second.load()), (0, 0));
    assert_eq!(
        manager.sample(&first_target),
        crate::policies::LoadSample::default()
    );
    assert_eq!(
        manager.sample(&second_target),
        crate::policies::LoadSample::default()
    );
    first_server.abort();
    second_server.abort();
}

#[tokio::test]
async fn load_only_worker_serves_alias_after_one_model_list_request() {
    use axum::routing::{get, post};
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    let publisher = NativePublisher::new();
    let sources = publisher.sources(0, "kv/load-only-alias");
    let model_requests = Arc::new(AtomicUsize::new(0));
    let requests = model_requests.clone();
    let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/get_server_info", get(|| async {
                Json(json!({"model_id": "mock-model", "kv_block_size": 16}))
            }))
            .route("/kv_event_sources", get(move || {
                let sources = sources.clone();
                async move { Json(sources) }
            }))
            .route("/metrics", get(|| async {
                "vllm:cache_config_info{engine=\"0\",prefix_caching_hash_algo=\"sha256\"} 1.0\n"
            }))
            .route("/v1/models", get(move || {
                requests.fetch_add(1, Ordering::Relaxed);
                async { Json(json!({"data":[{"id":"mock-model"},{"id":"mock-alias"},{"id":"adapter","parent":"mock-model"}]})) }
            }))
            .route("/v1/completions", post(|Json(body): Json<serde_json::Value>| async move {
                assert_eq!(body["model"], "mock-alias");
                Json(json!({"choices":[]}))
            }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let router = Router::new(vec![url.clone()], &ctx).await.unwrap();
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    assert!(supervisor.match_provider_for_worker(&url).is_none());
    let registered = ctx.worker_registry.get_by_url(&url).unwrap();
    let serves =
        |name| crate::kv_index::discovery::worker_serves_base_model(registered.as_ref(), name);
    assert!(serves("mock-alias"));
    assert!(!serves("adapter"));

    let raw =
        bytes::Bytes::from_static(br#"{"model":"mock-alias","prompt":[1,2,3],"max_tokens":1}"#);
    let request = Arc::new(serde_json::from_slice(&raw).unwrap());
    let response = router.route_completion_raw(None, request, raw, None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(model_requests.load(Ordering::Relaxed), 1);
    server.abort();
}

#[tokio::test]
async fn completion_registered_source_credits_prepared_alias_and_preserves_raw() {
    use crate::kv_index::source::test_support::{event_payload, full_store};
    use crate::kv_index::KVEvent;
    const SERVED_ALIAS: &str = "other-alias";
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        )
        .with_labels(HashMap::from([(
            "served_model_aliases".into(),
            SERVED_ALIAS.into(),
        )])),
    );
    let mut router = create_test_kv_router();
    router.worker_registry.register(worker.clone());
    let policy = router.policy_registry.get_default_policy();
    let kv = policy
        .as_any()
        .downcast_ref::<crate::policies::KvAwarePolicy>()
        .unwrap();
    let manager = kv.slot_manager().unwrap();
    let target = kv.target_for_worker(worker.as_ref());
    let publisher = NativePublisher::new();
    let topic = "kv/completion-alias";
    let sources = publisher.sources(0, topic);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let bodies = captured.clone();
    let (inflight_manager, inflight_target, inflight_worker) =
        (manager.clone(), target.clone(), worker.clone());
    let preparations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let prepare = preparations.clone();
    let source_url = worker.url().to_owned();
    let app = axum::Router::new()
            .route("/v1/completions/render", axum::routing::post(move || {
                prepare.fetch_add(1, Ordering::Relaxed);
                async move {
                    Json(serde_json::json!([{"token_ids":[1,3,4,3,4,3,4,3,4],"features":null}]))
                }
            }))
            .route("/get_server_info", axum::routing::get(move || {
                let source_url = source_url.clone();
                async move { Json(serde_json::json!({"model_id":"qwen3","instance_id":source_url,"kv_block_size":4})) }
            }))
            .route("/v1/models", axum::routing::get(|| async {
                Json(serde_json::json!({"data":[{"id":SERVED_ALIAS,"parent":null}]}))
            }))
            .route("/kv_event_sources", axum::routing::get(move || {
                let sources = sources.clone();
                async move { Json(sources) }
            }))
            .route("/kv_routing_capabilities", axum::routing::get(move || async move {
                Json(plain_native_layout("qwen3", 0, 4, topic))
            }))
            .route("/v1/completions", axum::routing::post(move |body: axum::body::Bytes| {
                let (bodies, manager, target, worker) = (bodies.clone(), inflight_manager.clone(), inflight_target.clone(), inflight_worker.clone());
                async move {
                    assert_eq!(manager.sample(&target), crate::policies::LoadSample {active_prefill_tokens:8,active_requests:2}, "prepared alias receives registered source credit");
                    assert_eq!(worker.load(), 2);
                    bodies.lock().push(body);
                    Json(serde_json::json!({"choices":[{"text":"ok","finish_reason":"stop"}]}))
                }
            }));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let labels = crate::kv_index::discovery::served_model_labels(
        &Client::new(),
        worker.url(),
        None,
        None,
        None,
    )
    .await;
    assert_eq!(
        labels.get("served_model_aliases"),
        worker.metadata().labels.get("served_model_aliases")
    );
    let (supervisor, _signals) =
        crate::kv_index::KvIndexSupervisor::new_http_full_attention(Client::new());
    let supervisor = Arc::new(supervisor);
    let info = supervisor.on_worker_added(worker.url()).await.unwrap();
    let provider = supervisor.match_provider_for_worker(worker.url()).unwrap();
    kv_aware_ops(policy.as_ref()).unwrap().register_worker(
        worker.as_ref(),
        Some(&info),
        Some(provider.clone()),
    );
    router.kv_index_supervisor = Some(supervisor.clone());
    publisher.bootstrap(topic).await;
    let tokens = [1, 3, 4, 3, 4, 3, 4, 3, 4];
    let event = KVEvent::BlockStored(full_store(&tokens[..8], 4, None));
    publisher.send(topic, 0, &event_payload(1.0, &[event], Some(0)));
    wait_for_kv(|| !provider.matches(&tokens, 4, None, 0).is_empty()).await;
    manager.begin_prefill(&target, 7);
    worker.increment_load();
    let raw = bytes::Bytes::from_static(
            b" { \"model\":\"other-alias\", \"prompt\":\"hello world hello world hello world hello world\", \"priority\":0 } ",
        );
    let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        router.route_completion_raw(None, Arc::new(request), raw.clone(), None),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(captured.lock().as_slice(), &[raw]);
    assert_eq!(worker.load(), 1);
    assert_eq!(
        manager.sample(&target),
        crate::policies::LoadSample {
            active_prefill_tokens: 7,
            active_requests: 1
        }
    );
    assert_eq!(
        preparations.load(Ordering::Relaxed),
        1,
        "the alias request is prepared once"
    );
    supervisor.shutdown();
    server.abort();
}
#[tokio::test]
async fn completion_non_kv_drops_unused_raw_before_backend_wait() {
    struct RawOwner {
        bytes: Vec<u8>,
        dropped: Arc<AtomicBool>,
    }
    impl AsRef<[u8]> for RawOwner {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for RawOwner {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    let mut fixture = completion_response_fixture().await;
    let router = Arc::get_mut(&mut fixture.router).unwrap();
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));
    let dropped = Arc::new(AtomicBool::new(false));
    let raw = bytes::Bytes::from_owner(RawOwner {
        bytes: serde_json::to_vec(
            &serde_json::json!({"prompt":"hello", "padding":"x".repeat(32768)}),
        )
        .unwrap(),
        dropped: dropped.clone(),
    });
    let request = Arc::new(serde_json::from_slice(&raw).unwrap());
    let router = fixture.router.clone();
    let task =
        tokio::spawn(async move { router.route_completion_raw(None, request, raw, None).await });
    let captured = tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&captured).unwrap()["prompt"],
        "hello"
    );
    let dropped_while_backend_waits = dropped.load(Ordering::SeqCst);
    fixture
        .responses
        .send(Json(serde_json::json!({"choices":[{"text":"ok"}]})).into_response())
        .unwrap();
    let response = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(
        dropped_while_backend_waits,
        "a typed backend must not retain the unused ingress buffer"
    );
}

#[tokio::test]
async fn completion_raw_forwarding_uses_effective_model_policy() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let bodies = captured.clone();
    let app = axum::Router::new().route(
        "/v1/completions",
        axum::routing::post(move |headers: HeaderMap, body: axum::body::Bytes| {
            let bodies = bodies.clone();
            async move {
                bodies.lock().push((headers, body));
                Json(serde_json::json!({"choices":[]}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        )
        .with_labels(HashMap::from([("model_id".into(), "qwen3".into())])),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let raw =
        bytes::Bytes::from_static(b" { \"model\":\"qwen3\", \"prompt\":[3], \"custom\":null } ");
    let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
    let mut headers = HeaderMap::new();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/problem+json; charset=utf-8"),
    );
    for model_kv in [false, true] {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry = Arc::new(PolicyRegistry::new(if model_kv {
            crate::config::PolicyConfig::RoundRobin
        } else {
            crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }
        }));
        router.policy_registry.on_worker_added(
            "qwen3",
            Some(if model_kv { "kv_aware" } else { "round_robin" }),
        );
        for model_id in [Some("qwen3"), None] {
            let response = router
                .route_completion_raw(
                    Some(&headers),
                    Arc::new(request.clone()),
                    raw.clone(),
                    model_id,
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let bodies = captured.lock();
            let (sent_headers, sent) = bodies.last().unwrap();
            let expected = if model_kv {
                raw.clone()
            } else {
                bytes::Bytes::from(serde_json::to_vec(&request).unwrap())
            };
            assert_eq!(
                sent, &expected,
                "model_kv={model_kv}, model_id={model_id:?}"
            );
            assert_eq!(
                sent_headers[CONTENT_TYPE],
                if model_kv {
                    "application/problem+json; charset=utf-8"
                } else {
                    "application/json"
                },
                "model_kv={model_kv}, model_id={model_id:?}",
            );
        }
    }
    server.abort();
}

#[tokio::test]
async fn test_transparent_response_preserves_encoding_and_filters_connection() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = axum::Router::new().fallback(|| async {
        Response::builder()
            .header("content-encoding", "gzip")
            .header("connection", "X-Internal")
            .header("x-internal", "private")
            .header("set-cookie", "a=1")
            .header("set-cookie", "b=2")
            .body(Body::from(vec![0x1f, 0x8b, 0x08, 0x00, 0xff]))
            .unwrap()
    });
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(Arc::new(BasicWorker::new(
        format!("http://{address}"),
        WorkerType::Regular,
    )));
    let response = router
        .route_transparent(None, "/custom", &Method::GET, serde_json::Value::Null)
        .await;
    assert_eq!(response.headers().get("content-encoding").unwrap(), "gzip");
    assert!(!response.headers().contains_key("connection"));
    assert!(!response.headers().contains_key("x-internal"));
    assert_eq!(response.headers().get_all("set-cookie").iter().count(), 2);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(bytes.as_ref(), &[0x1f, 0x8b, 0x08, 0x00, 0xff]);
    server.abort();
}

#[tokio::test]
async fn test_inference_and_get_paths_strip_connection_headers() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let worker_url = format!("http://{address}");
    let app = axum::Router::new().fallback(|headers: HeaderMap| async move {
        let echoed: HashMap<String, String> = headers
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_string()))
            .collect();
        Json(echoed)
    });
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(Arc::new(BasicWorker::new(
        worker_url.clone(),
        WorkerType::Regular,
    )));
    let mut headers = HeaderMap::new();
    headers.append("connection", "X-Internal, traceparent".parse().unwrap());
    headers.append("connection", " X-Second".parse().unwrap());
    headers.insert("host", "client-controlled.example".parse().unwrap());
    headers.insert("x-internal", "private".parse().unwrap());
    headers.insert("x-second", "private".parse().unwrap());
    headers.insert("trailer", "x-checksum".parse().unwrap());
    headers.insert(
        "traceparent",
        "00-11111111111111111111111111111111-2222222222222222-01"
            .parse()
            .unwrap(),
    );
    headers.insert("x-public", "keep".parse().unwrap());
    headers.insert("authorization", "Bearer token".parse().unwrap());
    let request = Request::builder().body(Body::empty()).unwrap();
    let (mut parts, body) = request.into_parts();
    parts.headers = headers.clone();
    let get_response = router
        .proxy_get_request(Request::from_parts(parts, body), "v1/models")
        .await;
    let post_response = router
        .send_typed_request(
            &serde_json::json!({"model": "test", "messages": []}),
            TypedDispatch {
                headers: Some(&headers),
                route: "/v1/chat/completions",
                worker_url: &worker_url,
                is_stream: false,
                worker_key_overrides_auth: false,
                completion: None,
                // No worker is tracked, so this dispatch does not count against
                // a worker's load — the same state the old `load_incremented:
                // false` expressed before the field became a guard.
                load: RequestLoadGuard::new(None, None),
                prepared: None,
                history: None,
                request_body: None,
                traffic: None,
                outcome: &mut None,
            },
            None,
        )
        .await;
    for response in [get_response, post_response] {
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let echoed: HashMap<String, String> = serde_json::from_slice(&bytes).unwrap();
        for name in [
            "connection",
            "x-internal",
            "x-second",
            "trailer",
            "traceparent",
        ] {
            assert!(
                !echoed.contains_key(name),
                "{name} leaked to the worker: {echoed:?}"
            );
        }
        assert_eq!(echoed["host"], address.to_string());
        assert_eq!(echoed["x-public"], "keep");
        assert_eq!(echoed["authorization"], "Bearer token");
    }
    server.abort();
}

async fn header_echo_router(
    router_key: Option<&str>,
    epd: bool,
    dp_rank: Option<usize>,
) -> (Router, tokio::task::JoinHandle<()>) {
    let (address, server) = spawn_header_echo_backend().await;
    let mut router = match dp_rank {
        Some(rank) => dp_router_pointing_at(address, rank),
        None => router_pointing_at(address),
    };
    router.api_key = router_key.map(str::to_string);
    if epd {
        router.epd = Some(super::super::epd::EncoderStage::new(
            crate::config::EpdConfig {
                encoder_urls: vec!["http://unused".into()],
                consumer_zmq_addrs: Default::default(),
            },
        ));
    }
    (router, server)
}

fn client_request_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("authorization", "Bearer client-key".parse().unwrap());
    headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
    headers.insert("x-custom-tenant", "tenant-a".parse().unwrap());
    headers.insert("x-data-parallel-rank", "0".parse().unwrap());
    headers.insert("host", "client.example".parse().unwrap());
    headers.insert("content-length", "999".parse().unwrap());
    headers.insert("content-type", "text/plain".parse().unwrap());
    headers.insert(
        "traceparent",
        "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
            .parse()
            .unwrap(),
    );
    headers
}

async fn transparent_echoed_headers(router: &Router, path: &str) -> HashMap<String, Vec<String>> {
    transparent_echoed_headers_for(router, path, &client_request_headers()).await
}

async fn transparent_echoed_headers_for(
    router: &Router,
    path: &str,
    headers: &HeaderMap,
) -> HashMap<String, Vec<String>> {
    transparent_echoed_headers_for_body(
        router,
        path,
        headers,
        serde_json::json!({"model": "m", "messages": [], "input": "hi"}),
    )
    .await
}

async fn transparent_echoed_headers_for_body(
    router: &Router,
    path: &str,
    headers: &HeaderMap,
    body: serde_json::Value,
) -> HashMap<String, Vec<String>> {
    let response = router
        .route_transparent(Some(headers), path, &Method::POST, body)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "{path}");
    let bytes = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn header_values<'a>(echoed: &'a HashMap<String, Vec<String>>, name: &str) -> Vec<&'a str> {
    echoed
        .get(name)
        .map(|values| values.iter().map(String::as_str).collect())
        .unwrap_or_default()
}

#[tokio::test]
async fn test_route_transparent_forwards_client_headers_in_all_modes() {
    let mut headers = client_request_headers();
    let digests = ["content-digest", "repr-digest", "digest", "content-md5"];
    for name in digests {
        headers.insert(name, HeaderValue::from_static("original-body-digest"));
    }
    headers.insert("content-encoding", HeaderValue::from_static("gzip"));
    headers.insert("want-content-digest", HeaderValue::from_static("sha-256=1"));
    for epd in [false, true] {
        let (router, server) = header_echo_router(None, epd, None).await;
        let paths: &[&str] = if epd {
            &["/v1/chat/completions"]
        } else {
            &["/v1/responses", "/v1/messages/count_tokens", "/custom"]
        };
        for path in paths {
            let echoed = transparent_echoed_headers_for(&router, path, &headers).await;
            let context = format!("epd={epd} {path}: {echoed:?}");
            for name in digests {
                assert!(!echoed.contains_key(name), "{name} forwarded; {context}");
            }
            assert!(
                !echoed.contains_key("content-encoding"),
                "stale content-encoding forwarded; {context}"
            );
            assert_eq!(
                header_values(&echoed, "want-content-digest"),
                ["sha-256=1"],
                "{context}"
            );
            assert_eq!(
                header_values(&echoed, "authorization"),
                ["Bearer client-key"],
                "{context}"
            );
            assert_eq!(
                header_values(&echoed, "anthropic-version"),
                ["2023-06-01"],
                "{context}"
            );
            assert_eq!(
                header_values(&echoed, "x-custom-tenant"),
                ["tenant-a"],
                "{context}"
            );
            assert_ne!(
                header_values(&echoed, "host"),
                ["client.example"],
                "{context}"
            );
            assert_eq!(
                header_values(&echoed, "content-type"),
                ["application/json"],
                "{context}"
            );
            assert_ne!(
                header_values(&echoed, "content-length"),
                ["999"],
                "{context}"
            );
            assert_eq!(header_values(&echoed, "traceparent").len(), 1, "{context}");
        }
        server.abort();
        let _ = server.await;
    }
}

#[tokio::test]
async fn test_route_transparent_router_api_key_overrides_client_authorization() {
    for epd in [false, true] {
        let (router, server) = header_echo_router(Some("router-key"), epd, None).await;
        let path = if epd {
            "/v1/chat/completions"
        } else {
            "/v1/responses"
        };
        let echoed = transparent_echoed_headers(&router, path).await;
        let context = format!("epd={epd} {path}: {echoed:?}");
        assert_eq!(
            header_values(&echoed, "authorization"),
            ["Bearer router-key"],
            "{context}"
        );
        assert_eq!(
            header_values(&echoed, "anthropic-version"),
            ["2023-06-01"],
            "{context}"
        );
        server.abort();
        let _ = server.await;
    }
}

#[tokio::test]
async fn test_route_transparent_drops_hop_by_hop_request_headers() {
    let mut headers = client_request_headers();
    headers.insert(
        "proxy-authorization",
        "Basic cHJveHk6c2VjcmV0".parse().unwrap(),
    );
    headers.insert("keep-alive", "timeout=5".parse().unwrap());
    headers.insert("te", "trailers".parse().unwrap());
    headers.insert("trailer", "x-checksum".parse().unwrap());
    headers.insert("upgrade", "h2c".parse().unwrap());
    headers.append("connection", "keep-alive, X-Private-Hop".parse().unwrap());
    headers.append("connection", " Upgrade ,x-other-hop".parse().unwrap());
    headers.insert("x-private-hop", "private".parse().unwrap());
    headers.insert("x-other-hop", "other".parse().unwrap());
    for router_configured in [false, true] {
        for epd in [false, true] {
            let (router, server) =
                header_echo_router(router_configured.then_some("router-key"), epd, None).await;
            let paths: &[&str] = if epd {
                &["/v1/chat/completions"]
            } else {
                &["/v1/messages/count_tokens", "/custom"]
            };
            for path in paths {
                let echoed = transparent_echoed_headers_for(&router, path, &headers).await;
                let context =
                    format!("router_configured={router_configured} epd={epd} {path}: {echoed:?}");
                for dropped in [
                    "proxy-authorization",
                    "connection",
                    "keep-alive",
                    "te",
                    "trailer",
                    "upgrade",
                    "x-private-hop",
                    "x-other-hop",
                ] {
                    assert!(
                        header_values(&echoed, dropped).is_empty(),
                        "{dropped} forwarded; {context}"
                    );
                }
                let expected_bearer = if router_configured {
                    "Bearer router-key"
                } else {
                    "Bearer client-key"
                };
                assert_eq!(
                    header_values(&echoed, "authorization"),
                    [expected_bearer],
                    "{context}"
                );
                assert_eq!(
                    header_values(&echoed, "anthropic-version"),
                    ["2023-06-01"],
                    "{context}"
                );
                assert_eq!(
                    header_values(&echoed, "x-custom-tenant"),
                    ["tenant-a"],
                    "{context}"
                );
            }
            server.abort();
            let _ = server.await;
        }
    }
}

#[tokio::test]
async fn test_route_transparent_router_dp_rank_overrides_client_dp_rank() {
    for epd in [false, true] {
        let (router, server) = header_echo_router(None, epd, Some(1)).await;
        let path = if epd {
            "/v1/chat/completions"
        } else {
            "/v1/responses"
        };
        let echoed = transparent_echoed_headers(&router, path).await;
        let context = format!("epd={epd} {path}: {echoed:?}");
        assert_eq!(
            header_values(&echoed, "x-data-parallel-rank"),
            ["1"],
            "{context}"
        );
        assert_eq!(
            header_values(&echoed, "authorization"),
            ["Bearer client-key"],
            "{context}"
        );
        server.abort();
        let _ = server.await;
    }
}

#[tokio::test]
async fn test_route_transparent_not_modified_keeps_worker_available() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let app = axum::Router::new().fallback(|headers: HeaderMap| async move {
        if headers.contains_key("if-none-match") {
            StatusCode::NOT_MODIFIED.into_response()
        } else {
            StatusCode::OK.into_response()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
    router.worker_registry.register(worker.clone());
    let mut headers = HeaderMap::new();
    headers.insert("if-none-match", "\"v1\"".parse().unwrap());
    for _ in 0..10 {
        let response = router
            .route_transparent(
                Some(&headers),
                "/static/app.js",
                &Method::GET,
                serde_json::Value::Null,
            )
            .await;
        assert_eq!(response.status(), StatusCode::NOT_MODIFIED);
    }
    assert!(worker.is_available());
    let exported = recorder.handle().render();
    assert!(exported.contains("vllm_router_requests_total{route=\"unmatched\"} 10"));
    assert!(!exported.contains("error_type=\"backend_error\""));
    assert!(!exported.contains("vllm_router_generate_duration_seconds_count"));
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn test_route_transparent_unfollowed_3xx_counts_as_worker_failure() {
    let app = axum::Router::new().fallback(|| async { StatusCode::MULTIPLE_CHOICES });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
    router.worker_registry.register(worker.clone());

    let mut saw_worker_response = false;
    for _ in 0..10 {
        let response = router
            .route_transparent(
                None,
                "/static/app.js",
                &Method::GET,
                serde_json::Value::Null,
            )
            .await;
        if response.status() == StatusCode::MULTIPLE_CHOICES {
            saw_worker_response = true;
        } else {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }
    assert!(saw_worker_response);
    assert!(!worker.is_available());
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn test_route_transparent_rejects_compressed_observed_response() {
    let received_encodings = Arc::new(Mutex::new(Vec::new()));
    let encodings = received_encodings.clone();
    let app = axum::Router::new().fallback(move |headers: HeaderMap| {
        let encodings = encodings.clone();
        async move {
            let received = headers
                .get_all(http::header::ACCEPT_ENCODING)
                .iter()
                .map(|value| value.to_str().unwrap())
                .collect::<Vec<_>>()
                .join(",");
            encodings.lock().push(received);
            Response::builder()
                .header(http::header::CONTENT_ENCODING, "gzip")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(vec![0x1f, 0x8b, 0x08, 0x00]))
                .unwrap()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    for stream in [false, true] {
        let mut router = router_pointing_at(address);
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        router.program_scheduler = Some(scheduler);
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::ACCEPT_ENCODING,
            HeaderValue::from_static("gzip, br"),
        );
        let body = serde_json::json!({
            "model": "m",
            "input": "hello",
            "stream": stream,
            "vllm_xargs": {
                "agentic_context": {"program_id": "p", "expected_resume": true}
            }
        });
        let response = router
            .route_transparent(Some(&headers), "/v1/responses", &Method::POST, body)
            .await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_GATEWAY,
            "stream={stream}"
        );
    }
    {
        let received = received_encodings.lock();
        assert_eq!(
            received.iter().map(String::as_str).collect::<Vec<_>>(),
            ["identity", "identity"]
        );
    }
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn test_route_transparent_drops_stale_body_headers_without_a_body() {
    let (router, server) = header_echo_router(None, false, None).await;
    let mut headers = client_request_headers();
    headers.insert("content-encoding", HeaderValue::from_static("gzip"));
    headers.insert("content-digest", HeaderValue::from_static("sha-256=stale"));
    headers.insert("content-md5", HeaderValue::from_static("stale-md5"));
    for body in [serde_json::Value::Null, serde_json::json!({})] {
        let echoed = transparent_echoed_headers_for_body(&router, "/custom", &headers, body).await;
        let context = format!("{echoed:?}");
        for dropped in ["content-encoding", "content-digest", "content-md5"] {
            assert!(
                !echoed.contains_key(dropped),
                "{dropped} forwarded; {context}"
            );
        }
        assert_eq!(
            header_values(&echoed, "authorization"),
            ["Bearer client-key"],
            "{context}"
        );
    }
    server.abort();
    let _ = server.await;
}

struct HttpKvFixture {
    router: Router,
    workers: Vec<Arc<dyn Worker>>,
    servers: Vec<tokio::task::JoinHandle<()>>,
    calls: Arc<Mutex<Vec<(usize, String, serde_json::Value)>>>,
    loads: Arc<Mutex<Vec<(usize, crate::policies::LoadSample)>>>,
    fail_first: Arc<AtomicBool>,
    hold_json_open: Arc<AtomicBool>,
}

impl Drop for HttpKvFixture {
    fn drop(&mut self) {
        for server in &self.servers {
            server.abort();
        }
    }
}

async fn http_kv_fixture(
    inputs: [Vec<Vec<u32>>; 2],
    warm: usize,
    render_available: bool,
) -> HttpKvFixture {
    http_kv_fixture_with_media(inputs, warm, render_available, false).await
}

async fn http_kv_fixture_with_media(
    inputs: [Vec<Vec<u32>>; 2],
    warm: usize,
    render_available: bool,
    with_image: bool,
) -> HttpKvFixture {
    http_kv_fixture_with_options(inputs, warm, render_available, with_image, false).await
}

async fn http_kv_fixture_with_options(
    inputs: [Vec<Vec<u32>>; 2],
    warm: usize,
    render_available: bool,
    with_image: bool,
    compress: bool,
) -> HttpKvFixture {
    use crate::kv_index::source::test_support::{warm_full, warm_test_image, TEST_IMAGE_HASH};
    use crate::kv_index::RoutableTarget;
    use axum::{extract::OriginalUri, routing::post};
    let block_size = if with_image { 64 } else { 2 };
    let router = create_test_kv_router();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let loads = Arc::new(Mutex::new(Vec::new()));
    let fail_first = Arc::new(AtomicBool::new(false));
    let hold_json_open = Arc::new(AtomicBool::new(false));
    let mut servers = Vec::new();
    let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
    for (worker_index, prompts) in inputs.iter().cloned().enumerate() {
        let captured = calls.clone();
        let dispatch_loads = loads.clone();
        let fail_first = fail_first.clone();
        let hold_json_open = hold_json_open.clone();
        let policy = router.policy_registry.get_default_policy();
        let app = axum::Router::new().fallback(post(move |OriginalUri(uri): OriginalUri, headers: HeaderMap, Json(body): Json<serde_json::Value>| {
            let prompts = prompts.clone(); let captured = captured.clone();
            let (dispatch_loads, policy) = (dispatch_loads.clone(), policy.clone());
            let fail_first = fail_first.clone();
            let hold_json_open = hold_json_open.clone();
            async move {
                let path = uri.path().to_string();
                let stream = body["stream"] == true;
                let kv_responses =
                    path == "/v1/responses" && body["model"] == "kv-observation-test";
                let usage_response = body["model"] == "kv-observation-test"
                    || hold_json_open.load(Ordering::SeqCst);
                captured.lock().push((worker_index, path.clone(), body));
                if path.ends_with("/render") {
                    if prompts.is_empty() {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        return StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    if !render_available { return StatusCode::NOT_FOUND.into_response(); }
                    let features = if with_image {
                        serde_json::json!({
                            "mm_hashes": {"image": [TEST_IMAGE_HASH]},
                            "mm_placeholders": {"image": [{"offset": 60, "length": 8}]},
                        })
                    } else {
                        serde_json::Value::Null
                    };
                    let values: Vec<_> = prompts.iter().map(|ids| serde_json::json!({"token_ids": ids, "features": features})).collect();
                    return Json(if path == "/v1/completions/render" { serde_json::json!(values) } else { values[0].clone() }).into_response();
                }
                if path == "/tokenize" { return Json(serde_json::json!({"tokens": prompts[0], "count": prompts[0].len()})).into_response(); }
                let kv = kv_aware_policy(policy.as_ref()).unwrap();
                dispatch_loads.lock().push((worker_index, kv.slot_manager().unwrap().sample(&RoutableTarget {
                    instance_id: Arc::from(format!("http://{}", headers[http::header::HOST].to_str().unwrap())), dp_rank: 0,
                })));
                if worker_index == 0 && fail_first.swap(false, Ordering::SeqCst) {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                if usage_response {
                    let response = if kv_responses {
                        serde_json::json!({
                            "worker": worker_index,
                            "object": "response",
                            "status": "completed",
                            "usage": {
                                "input_tokens": 6,
                                "input_tokens_details": {"cached_tokens": 4},
                                "output_tokens": 1
                            }
                        })
                    } else {
                        serde_json::json!({"worker": worker_index, "choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 4}}})
                    };
                    if stream {
                        let body = if kv_responses {
                            format!(
                                "event: response.completed\ndata: {}\n\n",
                                serde_json::json!({"type": "response.completed", "response": response})
                            )
                        } else {
                            format!("data: {response}\n\ndata: [DONE]\n\n")
                        };
                        return ([(CONTENT_TYPE, "text/event-stream")], body).into_response();
                    }
                    if hold_json_open.load(Ordering::SeqCst) {
                        let source = futures_util::stream::iter([Ok::<_, std::io::Error>(bytes::Bytes::from(serde_json::to_vec(&response).unwrap()))])
                            .chain(futures_util::stream::pending());
                        return ([(CONTENT_TYPE, "application/json")], Body::from_stream(source)).into_response();
                    }
                    return Json(response).into_response();
                }
                if stream {
                    let event = if path == "/v1/chat/completions" { serde_json::json!({"delta":{"content":"x"}}) } else { serde_json::json!({"text":"x"}) };
                    let frame = serde_json::json!({"choices":[event],"worker":worker_index});
                    return ([(CONTENT_TYPE, "text/event-stream")], format!("data: {frame}\n\ndata: [DONE]\n\n")).into_response();
                }
                let choice = if path == "/v1/chat/completions" {
                    serde_json::json!({"message":{"role":"assistant","content":"x"}})
                } else {
                    serde_json::json!({"text":"x"})
                };
                Json(serde_json::json!({"worker": worker_index, "choices": [choice]})).into_response()
            }
        }));
        let app = if compress {
            use tower_http::compression::{predicate::SizeAbove, CompressionLayer};
            app.layer(
                CompressionLayer::new()
                    .gzip(true)
                    .compress_when(SizeAbove::new(0)),
            )
        } else {
            app
        };
        let (url, server) = spawn_mock_http_worker(app).await;
        servers.push(server);
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        router.worker_registry.register(worker.clone());
        let policy = router.policy_registry.get_default_policy();
        let policy = policy.as_any().downcast_ref::<KvAwarePolicy>().unwrap();
        let target = RoutableTarget {
            instance_id: Arc::from(format!("worker-{worker_index}")),
            dp_rank: 0,
        };
        let index = register_history_target(policy, &worker, target, "model", block_size);
        if worker_index == warm {
            worker.increment_load();
            if with_image {
                warm_test_image(&index);
            } else {
                for (prompt_index, ids) in inputs[warm].iter().enumerate() {
                    warm_full(&index, prompt_index as u64, &ids[..4]);
                }
            }
        }
        workers.push(worker);
    }
    HttpKvFixture {
        router,
        workers,
        servers,
        calls,
        loads,
        fail_first,
        hold_json_open,
    }
}

async fn selected_http_worker(response: Response) -> usize {
    assert_eq!(response.status(), StatusCode::OK);
    let streaming = response.headers()[CONTENT_TYPE] == "text/event-stream";
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let payload = if streaming {
        let body = std::str::from_utf8(without_router_stages(&bytes)).unwrap();
        let frame = body
            .strip_prefix("data: ")
            .and_then(|frame| frame.strip_suffix("\n\ndata: [DONE]\n\n"))
            .expect("fixture SSE must contain a JSON data frame followed by [DONE]");
        serde_json::from_str::<serde_json::Value>(frame).unwrap()
    } else {
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
    };
    payload["worker"].as_u64().unwrap() as usize
}

fn register_history_target(
    kv: &KvAwarePolicy,
    worker: &Arc<dyn Worker>,
    target: crate::kv_index::RoutableTarget,
    model: &str,
    block_size: u32,
) -> Arc<crate::kv_index::SourceBinding> {
    use crate::kv_index::{source::test_support::full_binding, CacheKey};
    let binding = Arc::new(full_binding(target.clone(), block_size));
    binding.begin_empty(0);
    kv.register_history_worker(
        worker,
        Some(&crate::kv_index::WorkerKvInfo {
            instance_id: target.instance_id.to_string(),
            ranks: vec![0],
            cache_key: Some(CacheKey {
                model: Arc::from(model),
                block_size,
            }),
            ..Default::default()
        }),
        Some(binding.clone()),
        Some(crate::kv_index::source::test_support::current_registration()),
    );
    binding
}

fn assert_history_idle(kv: &KvAwarePolicy, workers: &[Arc<dyn Worker>]) {
    let slots = kv.slot_manager().unwrap();
    for worker in workers {
        assert_eq!(worker.load(), 0);
        assert_eq!(
            slots.sample(&kv.target_for_worker(worker.as_ref())),
            LoadSample::default()
        );
    }
}

/// `/v1/messages` prepares tokens through each worker's
/// `/v1/messages/render`, or `/tokenize` on the translated chat body when
/// render is not served. Repeated conversation prefixes then populate and
/// hit the cache aware tree instead of the least loaded fallback.
#[tokio::test]
async fn messages_cache_aware_routing_uses_prepared_prefixes() {
    for render_available in [true, false] {
        use axum::{extract::OriginalUri, routing::post};
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 20,
                balance_rel_threshold: 10.0,
                eviction_interval_secs: 0,
                max_tree_size: 1 << 20,
            },
        ));
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut servers = Vec::new();
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for worker_index in 0..2usize {
            let captured = calls.clone();
            let app = axum::Router::new().fallback(post(
                move |OriginalUri(uri): OriginalUri, Json(body): Json<serde_json::Value>| {
                    let captured = captured.clone();
                    async move {
                        let path = uri.path().to_string();
                        captured
                            .lock()
                            .push((worker_index, path.clone(), body.clone()));
                        if path == "/v1/messages/render" && !render_available {
                            return StatusCode::NOT_FOUND.into_response();
                        }
                        if path == "/tokenize" || path == "/v1/messages/render" {
                            // One token per byte of the conversation text.
                            let mut text = if path == "/tokenize" {
                                String::new()
                            } else {
                                body["system"].to_string()
                            };
                            for m in body["messages"].as_array().unwrap() {
                                text.push_str(&format!("{}:{}|", m["role"], m["content"]));
                            }
                            let tokens: Vec<u32> = text.bytes().map(u32::from).collect();
                            return Json(if path == "/tokenize" {
                                serde_json::json!({"tokens": tokens, "count": tokens.len()})
                            } else {
                                serde_json::json!({"token_ids": tokens, "features": null})
                            })
                            .into_response();
                        }
                        Json(serde_json::json!({"worker": worker_index, "content": []}))
                            .into_response()
                    }
                },
            ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            servers.push(tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap()
            }));
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
            router.worker_registry.register(worker.clone());
            workers.push(worker);
        }
        let policy = router.policy_registry.get_default_policy();
        policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
            .unwrap()
            .init_workers(&workers);
        let system = "you are a careful assistant; ".repeat(8);
        let first: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": 8, "system": system,
            "messages": [{"role": "user", "content": "first question"}],
        }))
        .unwrap();
        let warm = selected_http_worker(router.route_messages(None, &first, None).await).await;
        {
            let calls = calls.lock();
            let count = |path: &str| calls.iter().filter(|(_, p, _)| p == path).count();
            assert_eq!(
                count("/v1/messages/render"),
                2,
                "each worker renders its own prompt"
            );
            if render_available {
                assert_eq!(count("/tokenize"), 0);
            } else {
                let tokenize: Vec<_> = calls.iter().filter(|(_, p, _)| p == "/tokenize").collect();
                assert_eq!(tokenize.len(), 2);
                assert_eq!(
                    tokenize[0].2["messages"],
                    serde_json::json!([
                        {"role": "system", "content": system},
                        {"role": "user", "content": "first question"},
                    ])
                );
            }
        }
        // Least loaded would now pick the other worker; only a cache hit on
        // the shared prefix keeps the next turn on the warm worker.
        for _ in 0..3 {
            workers[warm].increment_load();
        }
        let second: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": 8, "system": system,
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {"role": "user", "content": "next"},
            ],
        }))
        .unwrap();
        assert_eq!(
            selected_http_worker(router.route_messages(None, &second, None).await).await,
            warm
        );
        // An unrelated conversation has no prefix credit and goes least loaded.
        let other: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": 8,
            "messages": [{"role": "user", "content": "a different conversation entirely"}],
        }))
        .unwrap();
        assert_eq!(
            selected_http_worker(router.route_messages(None, &other, None).await).await,
            1 - warm
        );
        // A text-only turn can still carry top-level tools. /tokenize cannot
        // render their schemas, so without render the fallback is declined
        // rather than giving different tool lists the same prepared prefix.
        let tokenize_calls = || {
            calls
                .lock()
                .iter()
                .filter(|(_, p, _)| p == "/tokenize")
                .count()
        };
        let before = tokenize_calls();
        let with_tools: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": 8, "system": system,
            "messages": [{"role": "user", "content": "first question"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        }))
        .unwrap();
        selected_http_worker(router.route_messages(None, &with_tools, None).await).await;
        assert_eq!(tokenize_calls(), before);
        for server in servers {
            server.abort();
        }
    }
}

#[tokio::test]
async fn http_chat_uses_rendered_image_for_prefix_placement() {
    let ids: Vec<u32> = (0..129).collect();
    let mut fixture =
        http_kv_fixture_with_media([vec![ids.clone()], vec![ids.clone()]], 0, true, true).await;
    fixture.router.completion_history = Some(HistoryPlugin);
    let body = serde_json::json!({"model": "model", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
    ]}]});
    let request = serde_json::from_value(body.clone()).unwrap();
    for transparent in [false, true] {
        let response = if transparent {
            fixture
                .router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, body.clone())
                .await
        } else {
            fixture.router.route_chat(None, &request, None).await
        };
        assert_eq!(selected_http_worker(response).await, 0);
    }
    assert_eq!(
        fixture.loads.lock().as_slice(),
        &[(
            0,
            crate::policies::LoadSample {
                active_prefill_tokens: 1,
                active_requests: 1
            }
        ); 2]
    );
    let policy = fixture.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    for worker in &fixture.workers {
        assert_eq!(kv.observed_completion_prefix(worker.as_ref(), &ids), 0);
    }
}

#[tokio::test]
async fn http_completion_ids_use_real_prefix_placement() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    for (prompt, expected) in [
        (serde_json::json!([1, 2, 3, 4, 5, 6]), 0),
        (serde_json::json!([11, 12, 13, 14, 15, 16]), 1),
        (serde_json::json!([1, 2, 3, 4, 99, 100]), 0),
        (
            serde_json::json!([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]]),
            0,
        ),
    ] {
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt":prompt})).unwrap();
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            )
            .await,
            expected
        );
    }
    assert!(fixture
        .calls
        .lock()
        .iter()
        .all(|(_, path, _)| !path.ends_with("/render") && path != "/tokenize"));
    assert_eq!(fixture.workers[0].load(), 1);
    assert_eq!(fixture.workers[1].load(), 0);
}

#[tokio::test]
async fn completion_history_http_tie_preserves_full_cost() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let count = |metric: &str| -> u64 {
        handle
            .render()
            .lines()
            .filter(|line| line.starts_with(metric))
            .map(|line| {
                line.split_whitespace()
                    .last()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
            })
            .sum()
    };
    let mut f = http_kv_fixture([vec![vec![1, 2, 3, 4]], vec![vec![5, 6, 7, 8]]], 0, true).await;
    f.workers[0].decrement_load();
    let policy = f.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    // Seed worker 1 via direct IDs. On the tie, echo may use the stored
    // prefix but cannot extend it or discount the extra block.
    for (enabled, echo, tokens, prefix) in [
        (false, false, 33, 0),
        (true, false, 33, 32),
        (true, true, 35, 32),
    ] {
        f.router.completion_history = enabled.then_some(HistoryPlugin);
        f.workers[0].set_healthy(echo);
        let ids = vec![42u32; tokens];
        let request = serde_json::from_value(serde_json::json!({
            "model": "model", "prompt": ids, "echo": echo
        }))
        .unwrap();
        let decisions = count("vllm_router_prefix_routing_decisions_total{");
        let reasons = count("vllm_router_history_decisions_total{");
        let response = f.router.route_completion(None, &request, None).await;
        assert_eq!(selected_http_worker(response).await, 1);
        assert_eq!(
            kv.observed_completion_prefix(f.workers[1].as_ref(), &ids),
            prefix
        );
        assert_eq!(
            count("vllm_router_prefix_routing_decisions_total{") - decisions,
            1
        );
        assert_eq!(
            count("vllm_router_history_decisions_total{") - reasons,
            u64::from(enabled)
        );
        assert_history_idle(kv, &f.workers);
    }
    assert_eq!(
        f.loads.lock().as_slice(),
        &[33, 33, 35].map(|tokens| (1, prefill_sample(tokens)))
    );
    let metrics = handle.render();
    assert!(!metrics.contains("stage=\"regular_history\""));
    assert!(metrics.lines().any(
        |line| line.starts_with("vllm_router_history_decisions_total{")
            && line.contains("phase=\"regular_history\"")
            && line.contains("reason=\"no_tie\"")
    ));
    assert!(f
        .calls
        .lock()
        .iter()
        .all(|(_, path, _)| path == "/v1/completions"));
}

#[tokio::test]
async fn regular_history_uses_effective_inputs_across_http_routes() {
    use serde_json::json;
    use tower::ServiceExt;
    const COMPLETION: &str = "/v1/completions";
    const CHAT: &str = "/v1/chat/completions";
    let chat = |field: &str, value| {
        let mut body = json!({
            "model":"model", "messages":[{"role":"user","content":"hello"}]
        });
        body[field] = value;
        body
    };
    let completion = |stream: bool| json!({"model":"model","stream":stream,"prompt":"hello"});
    // Both workers are eligible. Only the selected worker's rendered IDs may commit.
    let ids = [vec![8; 33], vec![7; 33]];
    let inputs = ids.clone().map(|tokens| vec![tokens]);
    let mut f = http_kv_fixture(inputs, usize::MAX, true).await;
    f.router.completion_history = Some(HistoryPlugin);
    let router = Arc::new(std::mem::replace(&mut f.router, create_test_kv_router()));
    let app = crate::server::build_app(
        Arc::new(crate::server::AppState {
            router: router.clone(),
            context: history_context(Default::default()),
            concurrency_queue_tx: None,
            router_manager: None,
        }),
        1024 * 1024,
        vec![],
        vec![],
        true,
    );
    let policy = router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    for (path, raw, prefix, charge) in [
        (COMPLETION, completion(false), 32, 33),
        (COMPLETION, completion(true), 32, 33),
        (CHAT, chat("stream", json!(false)), 32, 33),
        (CHAT, chat("stream", json!(true)), 32, 33),
        (CHAT, chat("prompt_adapter_request", json!({"id":7})), 0, 0),
        (CHAT, chat("lora_name", json!("adapter")), 0, 0),
        (CHAT, chat("cache_salt", json!("tenant")), 0, 33),
        (CHAT, chat("echo", json!(true)), 0, 33),
    ] {
        for w in &f.workers {
            register_history_target(kv, w, kv.target_for_worker(w.as_ref()), "model", 16);
        }
        let request = Request::post(path)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(raw.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let selected = selected_http_worker(response).await;
        let worker = f.workers[selected].as_ref();
        assert_eq!(
            kv.observed_completion_prefix(worker, &ids[selected]),
            prefix,
            "{raw}"
        );
        let other = 1 - selected;
        assert_eq!(kv.observed_completion_prefix(worker, &ids[other]), 0);
        assert_eq!(
            f.loads.lock().last().copied(),
            Some((selected, prefill_sample(charge))),
            "{raw}"
        );
        if prefix == 0 {
            // Typed forwarding retains the exact identity, including defaults.
            let typed: ChatCompletionRequest = serde_json::from_value(raw).unwrap();
            assert_eq!(
                f.calls.lock().last().unwrap().2,
                serde_json::to_value(typed).unwrap()
            );
        }
        assert_history_idle(kv, &f.workers);
    }
}

fn prefill_sample(active_prefill_tokens: u64) -> LoadSample {
    LoadSample {
        active_prefill_tokens,
        active_requests: 1,
    }
}

async fn completion_history_response_fixture() -> CompletionResponseFixture {
    let mut f = completion_response_fixture().await;
    Arc::get_mut(&mut f.router).unwrap().completion_history = Some(HistoryPlugin);
    let policy = f.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    register_history_target(
        kv,
        &f.worker,
        kv.target_for_worker(f.worker.as_ref()),
        "model",
        16,
    );
    f
}

async fn history_timeout<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), future)
        .await
        .expect("history fixture timed out")
}

impl CompletionResponseFixture {
    fn dispatch_history(
        &self,
        id: u32,
        stream: bool,
        echo: bool,
    ) -> tokio::task::JoinHandle<Response> {
        let router = self.router.clone();
        let request = serde_json::from_value(serde_json::json!({
            "model": "model", "prompt": vec![id; 16], "stream": stream, "echo": echo
        }))
        .unwrap();
        tokio::spawn(async move { router.route_completion(None, &request, None).await })
    }

    fn history_prefix(&self, id: u32) -> usize {
        let policy = self.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        kv.observed_completion_prefix(self.worker.as_ref(), &[id; 16])
    }

    fn assert_load(&self, expected: LoadSample) {
        let policy = self.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let target = kv.target_for_worker(self.worker.as_ref());
        assert_eq!(kv.slot_manager().unwrap().sample(&target), expected);
        assert_eq!(self.worker.load(), expected.active_requests);
    }

    // Leave the upstream open after the headers and keepalive, with no generated text.
    async fn open_history_stream(
        &mut self,
        id: u32,
    ) -> (
        tokio::sync::mpsc::UnboundedSender<Result<bytes::Bytes, std::io::Error>>,
        axum::body::BodyDataStream,
    ) {
        let dispatch = self.dispatch_history(id, true, false);
        history_timeout(self.requests.recv()).await.unwrap();
        assert_eq!(self.history_prefix(id), 0);
        let (send, chunks) = tokio::sync::mpsc::unbounded_channel();
        self.responses
            .send(Response::new(Body::from_stream(
                UnboundedReceiverStream::new(chunks),
            )))
            .unwrap();
        send.send(Ok(bytes::Bytes::from_static(HISTORY_TEST_KEEPALIVE)))
            .unwrap();
        let response = history_timeout(dispatch).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        let mut first = next_history_chunk(&mut body).await.unwrap();
        if first.starts_with(b": router-stages ") {
            first = next_history_chunk(&mut body).await.unwrap();
        }
        assert_eq!(first, HISTORY_TEST_KEEPALIVE);
        assert_eq!(self.history_prefix(id), 0, "headers and keepalive");
        (send, body)
    }
}

async fn next_history_chunk(
    body: &mut axum::body::BodyDataStream,
) -> Result<bytes::Bytes, axum::Error> {
    history_timeout(body.next()).await.unwrap()
}

const HISTORY_TEST_OUTPUT: &[u8] = b"data: {\"choices\":[{\"text\":\"generated\"}]}\n\n";
const HISTORY_TEST_KEEPALIVE: &[u8] = b": worker keepalive\n\n";

fn without_router_stages(body: &[u8]) -> &[u8] {
    if body.starts_with(b": router-stages ") {
        let end = body
            .windows(2)
            .position(|part| part == b"\n\n")
            .expect("router-stages comment must be a complete SSE frame");
        &body[end + 2..]
    } else {
        body
    }
}

#[tokio::test]
async fn completion_history_observes_first_generated_output_before_eof() {
    use bytes::Bytes;
    let mut f = completion_history_response_fixture().await;
    let (send, mut body) = f.open_history_stream(7).await;
    let (_pending, cancelled) = f.open_history_stream(9).await;
    f.assert_load(LoadSample {
        active_prefill_tokens: 32,
        active_requests: 2,
    });
    drop(cancelled);
    assert_eq!(f.history_prefix(9), 0);
    f.assert_load(prefill_sample(16));

    for (part, observed, prefill) in [
        (
            b"data: {\"error\":null,\"choices\":[{\"text\":\"gen".as_slice(),
            0,
            16,
        ),
        (b"erated\"}]}\n\n".as_slice(), 16, 16),
        (HISTORY_TEST_OUTPUT, 16, 0),
        (
            b"data: {\"choices\":[{\"text\":\"tail\",\"finish_reason\":\"abort\"}]}\n\n".as_slice(),
            16,
            0,
        ),
    ] {
        send.send(Ok(Bytes::from_static(part))).unwrap();
        let forwarded = next_history_chunk(&mut body).await.unwrap();
        assert_eq!(forwarded.as_ref(), part);
        // Neither forwarding nor history waits for EOF.
        assert_eq!(f.history_prefix(7), observed, "history after {part:?}");
        f.assert_load(prefill_sample(prefill));
    }
    send.send(Err(std::io::Error::other("truncated test response")))
        .unwrap();
    assert!(next_history_chunk(&mut body).await.is_err());
    drop(body);
    assert_eq!(f.history_prefix(7), 16);
    f.assert_load(LoadSample::default());

    // No next chunk: only a clean EOF rules out an over-limit final LF.
    let mut event = HISTORY_TEST_OUTPUT[..HISTORY_TEST_OUTPUT.len() - 2].to_vec();
    event.resize(1024 * 1024 - 2, b' ');
    event.extend_from_slice(b"\r\r");
    f.responses
        .send(Response::new(Body::from(event.clone())))
        .unwrap();
    let response = history_timeout(f.dispatch_history(11, true, false))
        .await
        .unwrap();
    let forwarded = to_bytes(response.into_body(), event.len() + 1024)
        .await
        .unwrap();
    assert!(without_router_stages(&forwarded) == event);
    assert_eq!(f.history_prefix(11), 16);
    f.assert_load(LoadSample::default());
}

#[tokio::test]
async fn completion_history_and_usage_observe_independent_milestones() {
    use crate::kv_index::observation::test_helpers::has_outcome;
    use bytes::Bytes;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let mut f = completion_history_response_fixture().await;
    let (send, mut body) = f.open_history_stream(7).await;
    send.send(Ok(Bytes::from_static(HISTORY_TEST_OUTPUT)))
        .unwrap();
    assert_eq!(
        next_history_chunk(&mut body).await.unwrap(),
        HISTORY_TEST_OUTPUT
    );
    assert_eq!(f.history_prefix(7), 16);
    assert!(!handle
        .render()
        .contains("vllm_router_kv_route_outcomes_total"));

    let tail = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\ndata: [DONE]\n\n";
    send.send(Ok(Bytes::from_static(tail))).unwrap();
    drop(send);
    let remaining = history_timeout(to_bytes(Body::from_stream(body), 4096))
        .await
        .unwrap();
    assert_eq!(remaining, tail.as_slice());
    let metrics = handle.render();
    assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
    assert!(
        metrics
            .lines()
            .any(|line| line == "vllm_router_kv_predicted_cached_tokens_sum 0"),
        "{metrics}"
    );
    assert!(
        metrics
            .lines()
            .any(|line| line == "vllm_router_kv_actual_cached_tokens_sum 4"),
        "{metrics}"
    );
    assert_eq!(f.worker.load(), 0);
}

#[tokio::test]
async fn completion_history_rejections_preserve_http_responses() {
    // gzip-compressed HISTORY_TEST_OUTPUT, with no filename or timestamp.
    const GZIP_OUTPUT: &[u8] =
        b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x4b\x49\x2c\x49\xb4\x52\xa8\x56\x4a\xce\
        \xc8\xcf\x4c\x4e\x2d\x56\xb2\x8a\xae\x56\x2a\x49\xad\x28\x51\xb2\x52\x4a\x4f\xcd\
        \x4b\x2d\x4a\x2c\x49\x4d\x51\xaa\x8d\xad\xe5\xe2\x02\x00\x2c\xe7\x28\xd1\x2a\x00\x00\x00";
    let mut f = completion_history_response_fixture().await;
    Arc::get_mut(&mut f.router).unwrap().client = reqwest::Client::builder()
        .no_proxy()
        .no_gzip()
        .build()
        .unwrap();
    let terminal = |event: &[u8]| [event, HISTORY_TEST_OUTPUT].concat();
    let done = concat!(
        ": keepalive\n\n",
        "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16}}\n\n",
        "data: [DONE]\n\n"
    );
    let abort = b"data: {\"choices\":[{\"text\":\"x\",\"finish_reason\":\"abort\"}]}\n\n";
    let error = b"data: {\"error\":{\"message\":\"failed\"}}\n\n";
    let generated = br#"{"choices":[{"text":"generated"}]}"#;
    let empty = br#"{"choices":[]}"#;
    let malformed = br#"{"choices":[{"text":"partial"}"#;
    let ok = StatusCode::OK;
    let bad = StatusCode::BAD_REQUEST;
    let gzip = Some("gzip");
    let text = HISTORY_TEST_OUTPUT;
    for (id, (case, status, stream, echo, encoding, data)) in [
        ("done", ok, true, false, None, terminal(done.as_bytes())),
        ("abort", ok, true, false, None, terminal(abort)),
        ("error", ok, true, false, None, terminal(error)),
        ("echo", ok, true, true, None, text.to_vec()),
        ("gzip", ok, true, false, gzip, GZIP_OUTPUT.to_vec()),
        ("declared gzip", ok, true, false, gzip, text.to_vec()),
        ("empty choices", ok, false, false, None, empty.to_vec()),
        ("malformed", ok, false, false, None, malformed.to_vec()),
        ("non-2xx", bad, false, false, None, generated.to_vec()),
    ]
    .into_iter()
    .enumerate()
    {
        let id = id as u32 + 1;
        let content_type = if stream {
            "text/event-stream"
        } else {
            "application/json"
        };
        let mut upstream = Response::builder()
            .status(status)
            .header(CONTENT_TYPE, content_type);
        if let Some(encoding) = encoding {
            upstream = upstream.header(http::header::CONTENT_ENCODING, encoding);
        }
        f.responses
            .send(upstream.body(Body::from(data.clone())).unwrap())
            .unwrap();
        let response = history_timeout(f.dispatch_history(id, stream, echo))
            .await
            .unwrap();
        assert_eq!(response.status(), status, "{case}");
        assert_eq!(response.headers()[CONTENT_TYPE], content_type, "{case}");
        assert_eq!(
            response
                .headers()
                .get(http::header::CONTENT_ENCODING)
                .map(|value| value.to_str().unwrap()),
            encoding,
            "{case}"
        );
        let forwarded = history_timeout(to_bytes(response.into_body(), 4096))
            .await
            .unwrap();
        assert_eq!(without_router_stages(&forwarded), data, "{case}");
        let sent: serde_json::Value =
            serde_json::from_slice(&f.requests.try_recv().unwrap()).unwrap();
        assert_eq!(sent["echo"], echo, "{case}");
        assert_eq!(f.history_prefix(id), 0, "{case}");
        f.assert_load(LoadSample::default());
    }
}

#[tokio::test]
async fn completion_history_rejects_nonstream_body_io_error() {
    use bytes::Bytes;
    let f = completion_history_response_fixture().await;
    let (started, body_started) = tokio::sync::oneshot::channel();
    let (close, closed) = tokio::sync::oneshot::channel();
    let body = futures_util::stream::iter([Ok(Bytes::from_static(
        br#"{"choices":[{"text":"generated"}]}"#,
    ))])
    .chain(futures_util::stream::once(async move {
        started.send(()).unwrap();
        closed.await.unwrap();
        Err(std::io::Error::other("truncated test response"))
    }));
    f.responses
        .send(Response::new(Body::from_stream(body)))
        .unwrap();
    let dispatch = f.dispatch_history(7, false, false);
    history_timeout(body_started).await.unwrap();
    assert_eq!(f.history_prefix(7), 0);
    assert!(!dispatch.is_finished(), "nonstream waits for the full body");
    close.send(()).unwrap();
    let response = history_timeout(dispatch).await.unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(to_bytes(response.into_body(), 4096)
        .await
        .unwrap()
        .starts_with(b"Failed to get response body:"));
    assert_eq!(f.history_prefix(7), 0);
    f.assert_load(LoadSample::default());
}

#[tokio::test]
async fn completion_history_checks_worker_again_at_output() {
    use bytes::Bytes;
    let mut f = completion_history_response_fixture().await;
    let (send, body) = f.open_history_stream(7).await;
    f.assert_load(prefill_sample(16));
    // Keep the old policy binding while the registry has the new worker.
    // A commit using a worker saved at headers could still train that old binding.
    let registry = &f.router.worker_registry;
    assert!(Arc::ptr_eq(
        &registry.remove_by_url(f.worker.url()).unwrap(),
        &f.worker
    ));
    let replacement: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        f.worker.url().to_string(),
        WorkerType::Regular,
    ));
    registry.register(replacement.clone());
    send.send(Ok(Bytes::from_static(HISTORY_TEST_OUTPUT)))
        .unwrap();
    drop(send);
    let forwarded = history_timeout(to_bytes(Body::from_stream(body), 4096))
        .await
        .unwrap();
    assert_eq!(forwarded, HISTORY_TEST_OUTPUT);
    assert_eq!(f.history_prefix(7), 0);
    let policy = f.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    assert_eq!(
        kv.observed_completion_prefix(replacement.as_ref(), &[7; 16]),
        0
    );
    f.assert_load(LoadSample::default());
    assert_eq!(replacement.load(), 0);
}

#[tokio::test]
async fn completion_worker_inputs_preserve_identity_and_binding_cost() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids.clone()]], 0, true).await;
    fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-session-id",
        HeaderValue::from_static("completion-session"),
    );
    let request: CompletionRequest =
        serde_json::from_value(serde_json::json!({"model":"local","prompt":[1]})).unwrap();
    let key = AffinityKey::from_identity(
        resolve_affinity_identity(Some(&headers), request.affinity_identity())
            .unwrap()
            .unwrap(),
        "local",
    );
    let policy = fixture.router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let receipt = kv
        .select_worker_with_receipt(&fixture.workers, Some(&ids), None, None, Some(&key), &[])
        .unwrap();
    assert_eq!(receipt.worker_index, 0);
    drop(RequestLoadGuard::from_selection(
        fixture.workers[0].clone(),
        Some((receipt, None)),
        true,
    ));
    assert!(kv_aware_ops(policy.as_ref()).unwrap().has_affinity(
        &fixture.workers,
        None,
        None,
        &key
    ));

    for (body, selected, rpc, prefill) in [
        (
            serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6]]}),
            0,
            false,
            2,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail"}),
            0,
            true,
            2,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"truncate_prompt_tokens":6}),
            0,
            true,
            2,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"private_adapter":"unknown"}),
            1,
            false,
            6,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail","truncate_prompt_tokens":6,"private_adapter":"unknown"}),
            1,
            true,
            6,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"cache_salt":"tenant"}),
            1,
            false,
            6,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"lora_path":"adapter"}),
            1,
            false,
            0,
        ),
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"features":{}}),
            1,
            false,
            0,
        ),
    ] {
        fixture.calls.lock().clear();
        fixture.loads.lock().clear();
        let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
        let response = fixture
            .router
            .route_completion_raw(
                None,
                Arc::new(serde_json::from_slice(&raw).unwrap()),
                raw,
                None,
            )
            .await;
        assert_eq!(selected_http_worker(response).await, selected);
        let calls = fixture.calls.lock();
        assert_eq!(calls.len(), if rpc { 3 } else { 1 });
        assert_eq!(
            calls.last().unwrap(),
            &(selected, "/v1/completions".into(), body)
        );
        assert_eq!(
            fixture.loads.lock().as_slice(),
            &[(
                selected,
                crate::policies::LoadSample {
                    active_prefill_tokens: prefill,
                    active_requests: 1,
                }
            )]
        );
    }
    for (body, prefill) in [
        (
            serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6]}),
            2,
        ),
        (
            serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6]]}),
            2,
        ),
        (
            serde_json::json!({"model":"local","prompt":[[1,2,3,4,5,6],[1,2,3,4,5,6]],"private_adapter":"unknown"}),
            12,
        ),
    ] {
        fixture.calls.lock().clear();
        fixture.loads.lock().clear();
        assert!(kv_aware_ops(policy.as_ref()).unwrap().has_affinity(
            &fixture.workers,
            None,
            None,
            &key
        ));
        let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
        let response = fixture
            .router
            .route_completion_raw(
                Some(&headers),
                Arc::new(serde_json::from_slice(&raw).unwrap()),
                raw,
                None,
            )
            .await;
        assert_eq!(
            selected_http_worker(response).await,
            0,
            "the valid session binding is retained"
        );
        assert_eq!(
            fixture.calls.lock().as_slice(),
            &[(0, "/v1/completions".into(), body)]
        );
        assert_eq!(
            fixture.loads.lock().as_slice(),
            &[(
                0,
                crate::policies::LoadSample {
                    active_prefill_tokens: prefill,
                    active_requests: 1,
                }
            )],
            "a binding skips RPC, not the known input cost"
        );
    }

    // A non-Direct bound plan must leave preparation available for retry.
    fixture.router.retry_config = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        jitter_factor: 0.0,
        ..Default::default()
    };
    fixture.fail_first.store(true, Ordering::SeqCst);
    fixture.calls.lock().clear();
    fixture.loads.lock().clear();
    let body = serde_json::json!({"model":"local","prompt":[1,2,3,4,5,6],"suffix":"tail"});
    let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
    let response = fixture
        .router
        .route_completion_raw(
            Some(&headers),
            Arc::new(serde_json::from_slice(&raw).unwrap()),
            raw,
            None,
        )
        .await;
    assert_eq!(selected_http_worker(response).await, 1);
    let calls = fixture.calls.lock();
    assert_eq!(calls.len(), 4);
    assert_eq!(
        calls.first().unwrap(),
        &(0, "/v1/completions".into(), body.clone())
    );
    assert_eq!(calls.last().unwrap(), &(1, "/v1/completions".into(), body));
    assert!(calls[1..3]
        .iter()
        .all(|(_, path, _)| path == "/v1/completions/render"));
    assert_eq!(
        fixture.loads.lock().as_slice(),
        &[
            (
                0,
                crate::policies::LoadSample {
                    active_prefill_tokens: 0,
                    active_requests: 1
                }
            ),
            (
                1,
                crate::policies::LoadSample {
                    active_prefill_tokens: 6,
                    active_requests: 1
                }
            ),
        ]
    );
    assert_eq!(
        (fixture.workers[0].load(), fixture.workers[1].load()),
        (1, 0)
    );
    for worker in &fixture.workers {
        assert_eq!(
            crate::policies::LoadProvider::sample(
                kv.slot_manager().unwrap().as_ref(),
                &kv.target_for_worker(worker.as_ref()),
            ),
            crate::policies::LoadSample::default(),
        );
    }
}

#[tokio::test]
async fn http_affinity_hits_skip_render_on_typed_and_transparent_paths() {
    for transparent in [false, true] {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
        let body = serde_json::json!({"messages":[{"role":"user","content":"hello"}], "session_params":{"session_id":"session"}});
        let request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        for turn in 0..2 {
            let response = if transparent {
                fixture
                    .router
                    .route_transparent(None, "/v1/chat/completions", &Method::POST, body.clone())
                    .await
            } else {
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/chat/completions", None)
                    .await
            };
            assert_eq!(selected_http_worker(response).await, 0);
            let calls = fixture.calls.lock();
            assert_eq!(
                calls
                    .iter()
                    .filter(|(_, path, _)| path.ends_with("/render"))
                    .count(),
                if turn == 0 { 2 } else { 0 }
            );
            drop(calls);
            fixture.calls.lock().clear();
            if turn == 0 {
                for _ in 0..8 {
                    fixture.workers[0].increment_load();
                }
            }
        }
        // An unavailable binding must return to preparation and fresh selection.
        fixture.workers[0].set_healthy(false);
        let response = fixture
            .router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(selected_http_worker(response).await, 1);
        assert_eq!(
            fixture
                .calls
                .lock()
                .iter()
                .filter(|(_, path, _)| path.ends_with("/render"))
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn http_chat_shapes_preserve_full_render_and_dispatch_payloads() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    let requests = [
        serde_json::json!({"messages":[{"role":"user","content":"hello"}]}),
        serde_json::json!({"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"stream":true}),
        serde_json::json!({"messages":[{"role":"user","content":"call f"},{"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call-1","content":"done"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto","chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"},"reasoning_effort":"low"}),
    ];
    for body in requests {
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let forwarded = serde_json::to_value(&request).unwrap();
        let response = fixture
            .router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        if request.stream {
            assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
        }
        assert_eq!(selected_http_worker(response).await, 0);
        let calls = fixture.calls.lock();
        for (_, _, payload) in calls.iter().rev().take(3) {
            assert_eq!(*payload, forwarded);
        }
    }
    assert_eq!(fixture.workers[0].load(), 1);
}

#[tokio::test]
async fn http_render_uses_each_workers_own_tokens_and_batch_prefixes() {
    let a = vec![1, 2, 3, 4, 5, 6];
    let b = vec![11, 12, 13, 14, 15, 16];
    let fixture = http_kv_fixture([vec![a.clone(), a], vec![b.clone(), b]], 1, true).await;
    let request: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt":["one","two"]})).unwrap();
    assert_eq!(
        selected_http_worker(
            fixture
                .router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        1
    );
    assert_eq!(fixture.workers[1].load(), 1);
}

#[tokio::test]
async fn multi_prompt_json_and_sse_do_not_report_prediction_error() {
    use crate::kv_index::observation::test_helpers::has_outcome;
    for transparent in [false, true] {
        for streaming in [false, true] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _recorder = metrics::set_default_local_recorder(&recorder);
            let ids = vec![1, 2, 3, 4, 5, 6];
            let fixture = http_kv_fixture(
                [vec![ids.clone(), ids.clone()], vec![ids.clone(), ids]],
                0,
                true,
            )
            .await;
            let value = serde_json::json!({
                "model": "kv-observation-test", "prompt": ["one", "two"], "stream": streaming
            });
            let response = if transparent {
                fixture
                    .router
                    .route_transparent(None, "/v1/completions", &Method::POST, value)
                    .await
            } else {
                let request: CompletionRequest = serde_json::from_value(value).unwrap();
                fixture
                    .router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
            };
            assert!(response.status().is_success());
            if streaming {
                assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
            }
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            if streaming {
                assert!(std::str::from_utf8(&body).unwrap().contains("data: [DONE]"));
            } else {
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&body).unwrap()["usage"]
                        ["prompt_tokens_details"]["cached_tokens"],
                    4
                );
            }
            let metrics = handle.render();
            assert!(
                has_outcome(&metrics, "unavailable", "multi_prompt_usage_not_aggregate"),
                "transparent={transparent}, streaming={streaming}: {metrics}"
            );
            assert!(!metrics.contains("vllm_router_kv_cached_token_absolute_error"));
        }
    }
}

#[tokio::test]
async fn transparent_kv_json_forwards_without_waiting_for_backend_eof() {
    use crate::kv_index::observation::test_helpers::has_outcome;
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids.clone()]], 0, true).await;
    fixture.hold_json_open.store(true, Ordering::SeqCst);
    let initial_load = fixture.workers[0].load();
    let response = tokio::time::timeout(
        Duration::from_secs(2),
        fixture.router.route_transparent(
            None,
            "/v1/completions",
            &Method::POST,
            serde_json::json!({"prompt": ids}),
        ),
    )
    .await
    .expect("response headers must not wait for the complete backend body");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(fixture.workers[0].load(), initial_load + 1);
    let mut body = response.into_body().into_data_stream();
    let bytes = tokio::time::timeout(Duration::from_secs(2), body.next())
        .await
        .expect("forward the first JSON chunk before backend EOF")
        .unwrap()
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["usage"]
            ["prompt_tokens_details"]["cached_tokens"],
        4
    );
    assert!(!handle
        .render()
        .contains("vllm_router_kv_actual_cached_tokens_count"));
    drop(body);
    assert_eq!(fixture.workers[0].load(), initial_load);
    let metrics = handle.render();
    assert!(
        has_outcome(&metrics, "unavailable", "attempt_cancelled"),
        "{metrics}"
    );
    assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
}

#[tokio::test]
async fn http_preparation_fallback_and_cache_salt_do_not_claim_hits() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, false).await;
    let request: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
    assert_eq!(
        selected_http_worker(
            fixture
                .router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        0
    );
    let request: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt":[1,2,3,4,5,6],"cache_salt":"private"}))
            .unwrap();
    assert_eq!(
        selected_http_worker(
            fixture
                .router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        1
    );
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto"})).unwrap();
    assert_eq!(
        selected_http_worker(
            fixture
                .router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await
        )
        .await,
        1
    );
}

#[tokio::test]
async fn failed_or_slow_render_keeps_other_workers_placement() {
    for slow in [false, true] {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let cold = if slow { vec![] } else { vec![ids.clone()] };
        let fixture = http_kv_fixture([vec![ids], cold], 0, true).await;
        if !slow {
            fixture.servers[1].abort();
        }
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            fixture
                .router
                .route_typed_request(None, &request, "/v1/completions", None),
        )
        .await
        .expect("optional rendering must not wait for the slow worker");
        assert_eq!(selected_http_worker(response).await, 0);
    }
}

fn test_cache_aware_registry() -> Arc<PolicyRegistry> {
    Arc::new(PolicyRegistry::new(
        crate::config::PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 20,
        },
    ))
}

#[tokio::test]
async fn tool_chat_fallback_only_learns_generation_on_confirmed_missing_render() {
    assert_tool_chat_retry_affinity(StatusCode::TOO_MANY_REQUESTS, &[true, false]).await;
}

#[tokio::test]
async fn tool_chat_fallback_learns_after_503_opens_the_breaker() {
    assert_tool_chat_retry_affinity(StatusCode::SERVICE_UNAVAILABLE, &[true]).await;
}

async fn assert_tool_chat_retry_affinity(retry_status: StatusCode, confirmed_cases: &[bool]) {
    use axum::routing::post;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    for &confirmed in confirmed_cases {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = test_cache_aware_registry();
        let mut workers = Vec::new();
        let mut servers = Vec::new();
        let reject = Arc::new(AtomicBool::new(false));
        let render_calls = Arc::new(AtomicUsize::new(0));
        for index in 0..2 {
            let reject = reject.clone();
            let render_calls = render_calls.clone();
            let app = axum::Router::new()
                .route(
                    "/v1/chat/completions/render",
                    post(move || {
                        let render_calls = render_calls.clone();
                        async move {
                            render_calls.fetch_add(1, Ordering::SeqCst);
                            if confirmed || index == 0 {
                                (StatusCode::NOT_FOUND, Json(json!({"detail":"Not Found"})))
                                    .into_response()
                            } else {
                                StatusCode::NOT_FOUND.into_response()
                            }
                        }
                    }),
                )
                .fallback(post(move || {
                    let reject = reject.clone();
                    async move {
                        if index == 1 && reject.swap(false, Ordering::SeqCst) {
                            return retry_status.into_response();
                        }
                        Json(json!({"worker":index, "choices":[]})).into_response()
                    }
                }));
            let (url, server) = spawn_mock_http_worker(app).await;
            servers.push(server);
            let worker = Arc::new(
                BasicWorker::new(url, WorkerType::Regular).with_circuit_breaker_config(
                    CircuitBreakerConfig {
                        failure_threshold: 1,
                        timeout_duration: Duration::from_secs(60),
                        ..Default::default()
                    },
                ),
            );
            router.worker_registry.register(worker.clone());
            workers.push(worker);
        }
        let mut body = json!({
            "messages": [{"role":"user","content":"review the router code. ".repeat(20)}],
            "tools": [{"type":"function","function":{"name":"read_file"}}]
        });
        // Tokenization on worker 0 must not pin the first generation to it.
        workers[1].increment_load();
        let response = router
            .route_transparent(None, "/tokenize", &Method::POST, body.clone())
            .await;
        assert_eq!(selected_http_worker(response).await, 0);
        workers[1].decrement_load();
        workers[0].increment_load();
        let route = async |request: ChatCompletionRequest| {
            selected_http_worker(
                router
                    .route_typed_request(None, &request, "/v1/chat/completions", None)
                    .await,
            )
            .await
        };
        assert_eq!(
            route(serde_json::from_value(body.clone()).unwrap()).await,
            1
        );

        workers[0].decrement_load();
        workers[1].increment_load();
        body["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","tool_calls":[{"type":"function","id":"c","function":{"name":"read_file","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"c","content":"file contents"}),
        ]);
        let followup: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        assert_eq!(route(followup.clone()).await, usize::from(confirmed));
        if confirmed {
            let mut retry_input = followup;
            let next_message = json!({
                "role": "user", "content": "Review the next file. ".repeat(8)
            });
            retry_input
                .messages
                .push(serde_json::from_value(next_message).unwrap());
            // The warm worker rejects a new turn, and the idle worker serves it.
            let probes_before_retry = render_calls.load(Ordering::SeqCst);
            let revision = router.worker_registry.revision();
            reject.store(true, Ordering::SeqCst);
            assert_eq!(route(retry_input.clone()).await, 0);
            assert!(!reject.load(Ordering::SeqCst));
            assert_eq!(render_calls.load(Ordering::SeqCst), probes_before_retry);
            let opened = retry_status == StatusCode::SERVICE_UNAVAILABLE;
            assert_eq!(workers[1].is_available(), !opened);
            assert_eq!(router.worker_registry.revision() != revision, opened);
            let key = retry_input.tool_chat_fallback_key().unwrap();
            let policy = router.policy_registry.get_default_policy();
            let cache = crate::policies::cache_aware_policy(policy.as_ref()).unwrap();
            assert_eq!(
                cache.tenant_prefix_credit(&key, workers[0].url()),
                key.chars().count()
            );
            assert!(cache.tenant_prefix_credit(&key, workers[1].url()) < key.chars().count());

            // The worker that served the retry should have the longer prefix,
            // even when the original worker is now the least loaded.
            workers[1].decrement_load();
            workers[0].increment_load();
            let final_message = json!({
                "role": "user", "content": "Check the tests too."
            });
            retry_input
                .messages
                .push(serde_json::from_value(final_message).unwrap());
            assert_eq!(route(retry_input).await, 0);
        }
        for server in servers {
            server.abort();
        }
    }
}

#[tokio::test]
async fn tool_chat_fallback_buffered_response_rejects_aborted_completion() {
    use axum::routing::post;
    use serde_json::json;

    for (finish_reason, learns) in [("abort", false), ("stop", true)] {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = test_cache_aware_registry();
        let body = json!({"choices":[{
            "message": {"role":"assistant","content":"answer"},
            "finish_reason": finish_reason
        }]})
        .to_string();
        let expected_body = body.clone();
        let app = axum::Router::new()
            .route(
                "/v1/chat/completions/render",
                post(|| async { (StatusCode::NOT_FOUND, Json(json!({"detail":"Not Found"}))) }),
            )
            .route(
                "/v1/chat/completions",
                post(move || async move { ([(CONTENT_TYPE, "application/json")], body) }),
            );
        let (url, server) = spawn_mock_http_worker(app).await;
        let worker = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        router.worker_registry.register(worker.clone());
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role":"user","content":"Review the code."}],
            "tools": [{"type":"function","function":{"name":"read_file"}}]
        }))
        .unwrap();

        let response = router.route_chat(None, &request, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(body.as_ref(), expected_body.as_bytes());
        server.abort();

        let policy = router.policy_registry.get_default_policy();
        let cache = crate::policies::cache_aware_policy(policy.as_ref()).unwrap();
        let key = request.tool_chat_fallback_key().unwrap();
        assert_eq!(
            cache.tenant_prefix_credit(&key, worker.url()),
            if learns { key.chars().count() } else { 0 },
            "{finish_reason}"
        );
    }
}

#[tokio::test]
async fn tool_chat_fallback_sse_requires_a_clean_done_event() {
    use axum::routing::post;
    use serde_json::json;

    let delta = "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\r\n\r\n";
    for (frames, learns) in [
        (vec![delta, "data: [DO", "NE]\r\n", "\r", "\n"], true),
        (vec![delta], false),
        (vec![delta, "data: [DONE]\n"], false),
        (
            vec![
                delta,
                "data: {\"error\":{\"message\":\"failed\"}}\n\ndata: [DONE]\n\n",
            ],
            false,
        ),
        (
            vec![delta, "event: error\ndata: {}\n\ndata: [DONE]\n\n"],
            false,
        ),
        (
            vec![
                delta,
                "data: {\"choices\":[{\"finish_reason\":\"error\"}]}\n\n",
                "data: [DONE]\n\n",
            ],
            false,
        ),
        (
            vec![delta, "data: [DONE]\n\nevent: error\ndata: {}\n\n"],
            false,
        ),
    ] {
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.policy_registry = test_cache_aware_registry();
        let expected_body = frames.concat();
        let app = axum::Router::new()
            .route(
                "/v1/chat/completions/render",
                post(|| async { (StatusCode::NOT_FOUND, Json(json!({"detail":"Not Found"}))) }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    let frames = frames.clone();
                    async move {
                        let chunks = futures_util::stream::iter(frames.into_iter().map(|frame| {
                            Ok::<_, std::convert::Infallible>(bytes::Bytes::from_static(
                                frame.as_bytes(),
                            ))
                        }));
                        (
                            [(CONTENT_TYPE, "text/event-stream")],
                            Body::from_stream(chunks),
                        )
                    }
                }),
            );
        let (url, server) = spawn_mock_http_worker(app).await;
        let worker = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        router.worker_registry.register(worker.clone());
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "stream": true,
            "messages": [{"role":"user","content":"Review the code."}],
            "tools": [{"type":"function","function":{"name":"read_file"}}]
        }))
        .unwrap();
        let response = router.route_chat(None, &request, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(without_router_stages(&body), expected_body.as_bytes());
        server.abort();
        let policy = router.policy_registry.get_default_policy();
        let cache = crate::policies::cache_aware_policy(policy.as_ref()).unwrap();
        let key = request.tool_chat_fallback_key().unwrap();
        assert_eq!(
            cache.tenant_prefix_credit(&key, worker.url()),
            if learns { key.chars().count() } else { 0 },
            "{expected_body:?}"
        );
    }
}

#[tokio::test]
async fn tool_chat_fallback_never_learns_stateful_or_multimodal_responses() {
    use serde_json::json;

    let image = json!({"input":[{"role":"user","content":[
        {"type":"input_image","image_url":"data:image/png;base64,abc"}
    ]}]});
    for (first, next) in [
        (image.clone(), image),
        (
            json!({"previous_response_id":"a","input":"continue"}),
            json!({"previous_response_id":"b","input":"continue"}),
        ),
    ] {
        let ids = vec![1; 128];
        let mut fixture =
            http_kv_fixture_with_media([vec![ids.clone()], vec![ids]], 0, true, true).await;
        fixture.router.policy_registry = test_cache_aware_registry();
        let route = |body| {
            fixture
                .router
                .route_transparent(None, "/v1/responses", &Method::POST, body)
        };
        assert_eq!(selected_http_worker(route(first).await).await, 1);
        fixture.workers[0].decrement_load();
        fixture.workers[1].increment_load();
        assert_eq!(selected_http_worker(route(next).await).await, 0);
    }
}

#[tokio::test]
async fn cache_aware_keeps_prefix_placement_when_a_slow_render_fits_the_budget() {
    use axum::{extract::OriginalUri, routing::post};
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.policy_registry = test_cache_aware_registry();
    // Worker 0 renders slowly, as a busy vLLM server does; worker 1 is fast.
    let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
    let mut servers = Vec::new();
    for (index, delay) in [(0usize, 300u64), (1, 0)] {
        let app =
            axum::Router::new().fallback(post(move |OriginalUri(uri): OriginalUri| async move {
                if uri.path().ends_with("/render") {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                    return Json(serde_json::json!([{"token_ids":[1,2,3,4,5,6]}])).into_response();
                }
                Json(serde_json::json!({"worker": index, "choices": []})).into_response()
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        servers.push(tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap()
        }));
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        router.worker_registry.register(worker.clone());
        workers.push(worker);
    }
    let request: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt":"hello"})).unwrap();
    // The first request has no history and load ties break at random, so
    // keep worker 1 busy to place the prompt on worker 0.
    workers[1].increment_load();
    assert_eq!(
        selected_http_worker(
            router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        0
    );
    workers[1].decrement_load();
    // Make worker 1 the least loaded worker for the repeated prompt.
    workers[0].increment_load();
    // With a budget shorter than the slow render, worker 0 has no tokens,
    // so its cached prefix cannot be compared and load decides.
    router.prefix_preparation_timeout = Duration::from_millis(100);
    assert_eq!(
        selected_http_worker(
            router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        1
    );
    // A budget that covers the slow render restores the prefix placement.
    router.prefix_preparation_timeout = Duration::from_secs(2);
    assert_eq!(
        selected_http_worker(
            router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        )
        .await,
        0
    );
    for server in servers {
        server.abort();
    }
}

#[tokio::test]
async fn http_preparation_only_contacts_the_selected_model_pool() {
    for transparent in [false, true] {
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
        fixture
            .router
            .worker_registry
            .remove_by_url(fixture.workers[1].url());
        fixture.router.worker_registry.register(Arc::new(
            BasicWorker::new(fixture.workers[1].url().into(), WorkerType::Regular)
                .with_labels(HashMap::from([("model_id".into(), "other-model".into())])),
        ));
        let response = if transparent {
            fixture
                .router
                .route_transparent(
                    None,
                    "/v1/responses",
                    &Method::POST,
                    serde_json::json!({"model":fixture.workers[0].model_id(),"input":"hello"}),
                )
                .await
        } else {
            let request: CompletionRequest = serde_json::from_value(
                serde_json::json!({"model":fixture.workers[0].model_id(), "prompt":"hello"}),
            )
            .unwrap();
            fixture
                .router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        };
        assert_eq!(selected_http_worker(response).await, 0);
        assert!(fixture
            .calls
            .lock()
            .iter()
            .all(|(worker, _, _)| *worker == 0));
    }
}

#[tokio::test]
async fn transparent_responses_and_native_tokens_use_prefix_placement() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    for (path, body, expected) in [
        (
            "/v1/responses",
            serde_json::json!({"model":"served-model","input":"hello"}),
            0,
        ),
        (
            "/inference/v1/generate",
            serde_json::json!({"token_ids":[1,2,3,4,5,6]}),
            0,
        ),
        (
            "/generate",
            serde_json::json!({"input_ids":[1,2,3,4,5,6]}),
            0,
        ),
        (
            "/v1/responses",
            serde_json::json!({"input":"hello","previous_response_id":"previous"}),
            1,
        ),
    ] {
        assert_eq!(
            selected_http_worker(
                fixture
                    .router
                    .route_transparent(None, path, &Method::POST, body)
                    .await
            )
            .await,
            expected
        );
    }
    assert_eq!(fixture.workers[0].load(), 1);
}

#[tokio::test]
async fn transparent_completion_uses_prefix_receipt_and_releases_load() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    assert_eq!(
        selected_http_worker(
            fixture
                .router
                .route_transparent(
                    None,
                    "/v1/completions",
                    &Method::POST,
                    serde_json::json!({"prompt":[1,2,3,4,5,6]})
                )
                .await
        )
        .await,
        0
    );
    assert_eq!(fixture.workers[0].load(), 1);
}

fn test_kv_policy_config() -> crate::config::PolicyConfig {
    crate::config::PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Default::default(),
    }
}

fn create_test_kv_router() -> Router {
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.policy_registry = Arc::new(PolicyRegistry::new(test_kv_policy_config()));
    router
}

#[tokio::test]
async fn stream_error_frame_settles_the_attempt_as_failed() {
    let (scheduler, dispatch) = settlement_scheduler(100).await;
    let completion = program_completion(&scheduler, dispatch);
    let observed = completion.clone();
    let chunks = vec![Ok::<_, axum::Error>(axum::body::Bytes::from(
        "data: {\"error\":\"gRPC stream closed before finish_info\"}\n\n",
    ))];
    let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
    let settled = settle_grpc_response(response, true, completion);
    let _ = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
    assert!(!observed.finished_success());
}

#[tokio::test]
async fn producer_error_outcome_settles_the_attempt_as_failed() {
    let (scheduler, dispatch) = settlement_scheduler(100).await;
    let completion = program_completion(&scheduler, dispatch);
    completion.engine_observer().record_error();
    let observed = completion.clone();
    let chunks = vec![Ok::<_, axum::Error>(axum::body::Bytes::from(
        "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
    ))];
    let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
    let settled = settle_grpc_response(response, true, completion);
    let _ = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
    assert!(!observed.finished_success());
}

async fn settlement_scheduler(
    estimated_tokens: usize,
) -> (Arc<ProgramScheduler>, crate::program_core::ProgramDispatch) {
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
    let target = crate::program_core::ProgramTarget {
        id: "rank-0".into(),
        base_url: "http://rank-0".into(),
        dp_rank: Some(0),
    };
    let identity = crate::program_core::ProgramIdentity::from_request(
        None,
        Some(&serde_json::json!({
            "vllm_xargs": {"agentic_context": {
                "program_id": "program-a",
                "expected_resume": true
            }}
        })),
        Some("model-a"),
    )
    .unwrap()
    .unwrap();
    let dispatch = scheduler
        .acquire(
            identity,
            crate::program_core::ContextTokens::estimated(estimated_tokens),
            std::slice::from_ref(&target),
            None,
        )
        .await
        .unwrap();
    (scheduler, dispatch)
}

fn program_completion(
    scheduler: &Arc<ProgramScheduler>,
    dispatch: crate::program_core::ProgramDispatch,
) -> ProgramCompletion {
    let estimator = Arc::new(crate::token_estimator::MomentumTokenEstimator::default());
    let (_, calibration) = estimator.estimate(
        crate::token_estimator::TokenEstimateScope::new("model-a", "/v1/chat/completions"),
        &"x".repeat(400),
    );
    ProgramCompletion::new(scheduler.clone(), dispatch, estimator, calibration)
}

#[tokio::test]
async fn streaming_program_attempt_settles_after_the_last_chunk() {
    let (scheduler, dispatch) = settlement_scheduler(100).await;
    let completion = program_completion(&scheduler, dispatch);
    let chunks = vec![
        Ok::<_, axum::Error>(axum::body::Bytes::from(
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        )),
        Ok(axum::body::Bytes::from(
            "data: {\"usage\":{\"prompt_tokens\":123,\"completion_tokens\":7}}\n\n",
        )),
        Ok(axum::body::Bytes::from("data: [DONE]\n\n")),
    ];
    let response = Response::new(Body::from_stream(futures_util::stream::iter(chunks)));
    let settled = settle_grpc_response(response, true, completion);
    let body = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
    assert!(body.ends_with(b"data: [DONE]\n\n"));
    // The Engine's own prompt count replaces the arrival estimate.
    let snapshot = scheduler.diagnostics();
    assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 123);
}

#[tokio::test]
async fn buffered_program_attempt_settles_at_header_time_with_producer_usage() {
    let (scheduler, dispatch) = settlement_scheduler(100).await;
    let completion = program_completion(&scheduler, dispatch);
    // The gRPC collect path recorded the Engine counts before returning.
    completion.engine_observer().record_usage(EngineUsage {
        prompt_tokens: Some(177),
        completion_tokens: 3,
    });
    let response = Response::new(Body::from(
        "{\"usage\":{\"prompt_tokens\":177,\"completion_tokens\":3}}",
    ));
    let settled = settle_grpc_response(response, false, completion);
    let body = to_bytes(settled.into_body(), 1_000_000).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("\"prompt_tokens\":177"));
    // Growth is applied immediately; a smaller estimated observation would
    // keep the two-observation shrink rule instead.
    let snapshot = scheduler.diagnostics();
    assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 177);
}

fn create_test_regular_router() -> Router {
    // Create registries
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::new(
        crate::config::types::PolicyConfig::RoundRobin,
    ));

    // Register test workers
    let worker1 = BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular);
    let worker2 = BasicWorker::new("http://worker2:8080".to_string(), WorkerType::Regular);
    worker_registry.register(Arc::new(worker1));
    worker_registry.register(Arc::new(worker2));

    let (_, rx) = tokio::sync::watch::channel(HashMap::new());
    Router {
        epd: None,
        worker_registry,
        policy_registry,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        intra_node_data_parallel_size: 1,
        api_key: None,
        client: Client::new(),
        sse_forward_stall_timeout: Duration::from_secs(
            crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
        ),
        retry_config: RetryConfig::default(),
        circuit_breaker_config: CircuitBreakerConfig::default(),
        health_config: HealthConfig::default(),
        frontend: crate::backend::EngineFrontend::new(),
        _worker_loads: Arc::new(rx),
        _load_monitor_handle: None,
        kv_index_supervisor: None,
        kv_reconcile_handle: None,
        kv_membership: Default::default(),
        kv_aware_session_affinity_ttl_secs: None,
        completion_history: None,
        prefix_preparation_timeout: Duration::from_secs(1),
        program_scheduler: None,
        _program_observation_handle: None,
        program_targets_cache: Mutex::new(HashMap::new()),
        program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
    }
}

fn create_test_grpc_router() -> Router {
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::new(
        crate::config::types::PolicyConfig::RoundRobin,
    ));

    let worker = BasicWorker::new("grpc://127.0.0.1:15002".to_string(), WorkerType::Regular);
    worker_registry.register(Arc::new(worker));

    let (_, rx) = tokio::sync::watch::channel(HashMap::new());
    Router {
        worker_registry,
        policy_registry,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        intra_node_data_parallel_size: 1,
        api_key: None,
        client: Client::new(),
        sse_forward_stall_timeout: Duration::from_secs(
            crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
        ),
        retry_config: RetryConfig::default(),
        circuit_breaker_config: CircuitBreakerConfig::default(),
        health_config: HealthConfig::default(),
        frontend: crate::backend::EngineFrontend::new(),
        epd: None,
        _worker_loads: Arc::new(rx),
        _load_monitor_handle: None,
        kv_index_supervisor: None,
        kv_reconcile_handle: None,
        kv_membership: Default::default(),
        kv_aware_session_affinity_ttl_secs: None,
        completion_history: None,
        prefix_preparation_timeout: Duration::from_secs(1),
        program_scheduler: None,
        _program_observation_handle: None,
        program_targets_cache: Mutex::new(HashMap::new()),
        program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
    }
}

#[tokio::test]
async fn discovered_served_names_keep_transparent_program_fallback() {
    use axum::{routing::get, Json};
    use std::sync::atomic::{AtomicBool, Ordering};

    let models_available = Arc::new(AtomicBool::new(true));
    let available = models_available.clone();
    let app = axum::Router::new()
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let available = available.clone();
                async move {
                    assert_eq!(headers["authorization"], "Bearer secret");
                    assert_eq!(headers["X-data-parallel-rank"], "1");
                    let status = if available.load(Ordering::Relaxed) {
                        StatusCode::OK
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE
                    };
                    (
                        status,
                        Json(serde_json::json!({"data": [
                            {"id": "adapter", "parent": "base-model"},
                            {"id": "base-model", "parent": null},
                            {"id": "served-alias"}
                        ]})),
                    )
                }
            }),
        )
        .route(
            "/get_server_info",
            get(|| async {
                Json(serde_json::json!({
                    "kv_block_size": 16, "served_model_aliases": ["metadata-alias,variant"]
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let labels = crate::kv_index::discovery::served_model_labels(
        &reqwest::Client::new(),
        &url,
        Some("secret"),
        Some(1),
        None,
    )
    .await;
    let worker = BasicWorker::new(url.clone(), WorkerType::Regular).with_labels(labels);
    assert_eq!(worker.model_id(), "unknown");
    assert!(crate::kv_index::discovery::worker_serves_base_model(
        &worker,
        "base-model"
    ));
    assert!(crate::kv_index::discovery::worker_serves_base_model(
        &worker,
        "served-alias"
    ));
    assert!(!crate::kv_index::discovery::worker_serves_base_model(
        &worker, "adapter"
    ));

    let router = create_test_regular_router();
    router.worker_registry.register(Arc::new(worker));
    for name in ["base-model", "served-alias", "adapter"] {
        let pool = router.resolved_program_model_pool(Some(name));
        assert_eq!(pool.scheduler_key, PROGRAM_MODEL_POOL_FALLBACK);
        assert_eq!(router.program_targets_for_model(&pool).len(), 3);
    }
    models_available.store(false, Ordering::Relaxed);
    let labels = crate::kv_index::discovery::served_model_labels(
        &reqwest::Client::new(),
        &url,
        Some("secret"),
        Some(1),
        None,
    )
    .await;
    let worker: Arc<dyn Worker> =
        Arc::new(BasicWorker::new(url, WorkerType::Regular).with_labels(labels));
    assert_eq!(
        inferred_lora_name(std::slice::from_ref(&worker), "adapter"),
        Some("adapter")
    );
    assert_eq!(
        worker.metadata().labels["served_model_aliases"],
        "metadata-alias,variant"
    );
    assert!(!crate::kv_index::discovery::worker_serves_base_model(
        worker.as_ref(),
        "adapter"
    ));
    server.abort();
}

#[tokio::test]
async fn served_model_alias_probe_queries_the_model_list_only_once() {
    use axum::{routing::get, Json};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let requests = Arc::new(AtomicUsize::new(0));
    let count = requests.clone();
    let app = axum::Router::new()
        .route(
            "/v1/models",
            get(move || async move {
                count.fetch_add(1, Ordering::Relaxed);
                Json(serde_json::json!({"data": [{"id": "model"}]}))
            }),
        )
        .route(
            "/metrics",
            get(|| async { "vllm:cache_config_info{block_size=\"16\",engine=\"0\"} 1.0\n" }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let labels =
        crate::kv_index::discovery::served_model_labels(&Client::new(), &url, None, None, None)
            .await;
    assert_eq!(labels["served_model_aliases"], "model");
    assert_eq!(requests.load(Ordering::Relaxed), 1);
    server.abort();
}

#[tokio::test]
async fn monitored_routes_reject_full_before_forwarding() {
    let mut fixture =
        http_kv_fixture([vec![vec![1, 2, 3, 4]], vec![vec![1, 2, 3, 4]]], 0, true).await;
    let (supervisor, _signals) =
        crate::kv_index::KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
    fixture.router.kv_index_supervisor = Some(Arc::new(supervisor));
    let chat = serde_json::json!({
        "model": "local", "messages": [],
        "vllm_xargs": {"kv_cache_report_mode": "full"}
    });
    let response = fixture
        .router
        .route_typed_request(
            None,
            &serde_json::from_value::<ChatCompletionRequest>(chat.clone()).unwrap(),
            "/v1/chat/completions",
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let completion = serde_json::json!({
        "model": "local", "prompt": [1, 2, 3, 4],
        "vllm_xargs": {"kv_cache_report_mode": "full"}
    });
    let raw = bytes::Bytes::from(serde_json::to_vec(&completion).unwrap());
    let response = fixture
        .router
        .route_completion_raw(
            None,
            Arc::new(serde_json::from_slice(&raw).unwrap()),
            raw,
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = fixture
        .router
        .route_transparent(None, "/custom", &Method::POST, chat.clone())
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(fixture.calls.lock().is_empty());

    fixture.router.kv_index_supervisor = None;
    let response = fixture
        .router
        .route_transparent(None, "/custom", &Method::POST, chat)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(!fixture.calls.lock().is_empty());
}

#[test]
fn program_targets_cache_tracks_worker_registry_revision() {
    let router = create_test_regular_router();
    let all_pool = router.resolved_program_model_pool(None);
    let first = router.program_targets_for_model(&all_pool);
    let second = router.program_targets_for_model(&all_pool);
    assert!(Arc::ptr_eq(&first, &second));

    let first_missing_pool = router.resolved_program_model_pool(Some("missing-a"));
    let second_missing_pool = router.resolved_program_model_pool(Some("missing-b"));
    assert_eq!(
        first_missing_pool.scheduler_key,
        PROGRAM_MODEL_POOL_FALLBACK
    );
    assert_eq!(first_missing_pool, second_missing_pool);
    let first_miss = router.program_targets_for_model(&first_missing_pool);
    let second_miss = router.program_targets_for_model(&second_missing_pool);
    assert!(Arc::ptr_eq(&first_miss, &second_miss));
    assert_eq!(first_miss.len(), 2);

    let literal_unknown = router.resolved_program_model_pool(Some("unknown"));
    assert_eq!(
        literal_unknown.scheduler_key,
        format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}unknown")
    );
    assert_ne!(
        literal_unknown.scheduler_key,
        first_missing_pool.scheduler_key
    );
    assert_eq!(router.program_targets_for_model(&literal_unknown).len(), 2);

    router.worker_registry.register(Arc::new(BasicWorker::new(
        "http://worker3:8080".to_string(),
        WorkerType::Regular,
    )));
    let third = router.program_targets_for_model(&all_pool);
    assert!(!Arc::ptr_eq(&first, &third));
    assert_eq!(third.len(), 3);
}

#[test]
fn observation_refreshes_tracked_pools_without_request_arrival() {
    let registry = WorkerRegistry::new();
    let mut labels = HashMap::new();
    labels.insert("model_id".to_string(), "model-a".to_string());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker-a:8080".to_string(), WorkerType::Regular)
            .with_labels(labels),
    );
    registry.register(worker.clone());

    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    let named_model_a = format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}model-a");
    scheduler.sync_targets(PROGRAM_MODEL_POOL_ALL, &[]);
    scheduler.sync_targets(&named_model_a, &[]);
    scheduler.sync_targets(PROGRAM_MODEL_POOL_FALLBACK, &[]);
    Router::sync_program_targets_from_registry(&scheduler, &registry);

    assert_eq!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).len(), 1);
    assert_eq!(scheduler.targets(&named_model_a).len(), 1);
    assert!(scheduler.targets(PROGRAM_MODEL_POOL_FALLBACK).is_empty());

    worker.set_healthy(false);
    registry.notify_worker_state_change();
    Router::sync_program_targets_from_registry(&scheduler, &registry);
    assert!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).is_empty());
    assert!(scheduler.targets(&named_model_a).is_empty());

    registry.remove_by_url("http://worker-a:8080");
    Router::sync_program_targets_from_registry(&scheduler, &registry);
    assert!(scheduler.all_targets().is_empty());
}

#[test]
fn observation_refresh_retries_registry_change_across_install_boundary() {
    let registry = WorkerRegistry::new();
    let worker_url = "http://worker-a:8080";
    registry.register(Arc::new(BasicWorker::new(
        worker_url.to_string(),
        WorkerType::Regular,
    )));

    let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
    scheduler.sync_targets(PROGRAM_MODEL_POOL_ALL, &[]);

    let mut removed = false;
    Router::sync_program_targets_from_registry_with_hook(&scheduler, &registry, || {
        if !removed {
            registry.remove_by_url(worker_url);
            removed = true;
        }
    });

    assert!(removed);
    assert!(scheduler.targets(PROGRAM_MODEL_POOL_ALL).is_empty());
    assert!(scheduler.all_targets().is_empty());
}

#[test]
fn test_router_get_worker_urls_regular() {
    let router = create_test_regular_router();
    let urls = router.get_worker_urls();

    assert_eq!(urls.len(), 2);
    assert!(urls.contains(&"http://worker1:8080".to_string()));
    assert!(urls.contains(&"http://worker2:8080".to_string()));
}

#[test]
fn test_select_first_worker_regular() {
    let router = create_test_regular_router();
    let result = router.select_first_worker();

    assert!(result.is_ok());
    let url = result.unwrap();
    // DashMap doesn't guarantee order, so just check we get one of the workers
    assert!(url == "http://worker1:8080" || url == "http://worker2:8080");
}

#[test]
fn test_select_first_worker_skips_unhealthy() {
    let router = create_test_regular_router();
    // Mark worker1 unhealthy; select_first_worker must not return it.
    for w in router.worker_registry.get_all() {
        if w.url() == "http://worker1:8080" {
            w.set_healthy(false);
        }
    }
    let result = router.select_first_worker();
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "http://worker2:8080");
}

#[test]
fn test_select_first_worker_skips_circuit_open() {
    let router = create_test_regular_router();
    // Worker1 stays healthy but its circuit is forced open.
    for w in router.worker_registry.get_all() {
        if w.url() == "http://worker1:8080" {
            for _ in 0..5 {
                w.record_outcome(false);
            }
            assert!(w.is_healthy()); // Still healthy
            assert!(!w.is_available()); // But circuit is open
        }
    }
    let result = router.select_first_worker();
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "http://worker2:8080");
}

#[test]
fn test_select_first_worker_all_unhealthy() {
    let router = create_test_regular_router();
    for w in router.worker_registry.get_all() {
        w.set_healthy(false);
    }
    let result = router.select_first_worker();
    assert!(result.is_err());
}

#[tokio::test]
async fn test_grpc_health_generate_is_explicitly_not_implemented() {
    let router = create_test_grpc_router();
    let response = router.health_generate(Request::new(Body::empty())).await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    assert!(body.contains("not implemented for gRPC workers"));
}

#[tokio::test]
async fn test_add_worker_rejects_mixed_scheme() {
    let mut router = create_test_regular_router();
    let err = router
        .add_worker("grpc://127.0.0.1:50051")
        .await
        .unwrap_err();
    assert!(err.contains("mixed"), "{err}");

    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        capacity_first_binding: true,
        binding_strategy: crate::program_scheduling::ProgramBindingStrategy::KvAware,
        ..Default::default()
    })));
    let err = router.add_worker("https://worker:8000").await.unwrap_err();
    assert!(err.contains("gRPC workers"), "{err}");
}

/// An axum backend that echoes the header names and values it received, so a
/// test can assert on what actually reached the worker.
async fn spawn_header_echo_backend() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    use axum::Json;
    let app = axum::Router::new().fallback(|headers: HeaderMap| async move {
        let mut echoed: HashMap<String, Vec<String>> = HashMap::new();
        for (name, value) in headers.iter() {
            if let Ok(value) = value.to_str() {
                echoed
                    .entry(name.to_string())
                    .or_default()
                    .push(value.to_string());
            }
        }
        Json(echoed)
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (address, server)
}

fn router_pointing_at(address: std::net::SocketAddr) -> Router {
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(Arc::new(BasicWorker::new(
        format!("http://{address}"),
        WorkerType::Regular,
    )));
    router
}

/// The transparent path with EPD enabled has to apply the same header policy
/// as every other forwarding path. Its own skip list only covered
/// host/content-length/content-type/connection/transfer-encoding, so
/// `keep-alive`, `te`, `upgrade`, `proxy-authorization` and whatever the
/// client's `Connection` named still went through to the worker.
#[tokio::test]
async fn transparent_epd_path_sanitizes_client_headers() {
    let (address, server) = spawn_header_echo_backend().await;
    let mut router = router_pointing_at(address);
    router.epd = Some(super::super::epd::EncoderStage::new(
        crate::config::EpdConfig {
            encoder_urls: vec!["http://unused".into()],
            consumer_zmq_addrs: Default::default(),
        },
    ));
    let mut headers = HeaderMap::new();
    headers.insert("keep-alive", "timeout=5".parse().unwrap());
    headers.insert("te", "trailers".parse().unwrap());
    headers.insert("upgrade", "websocket".parse().unwrap());
    headers.insert("proxy-authorization", "Basic c2VjcmV0".parse().unwrap());
    headers.insert("connection", "X-Internal".parse().unwrap());
    headers.insert("x-internal", "must-not-leak".parse().unwrap());
    headers.insert("x-session-id", "sticky-1".parse().unwrap());

    // /v1/responses is not handed to the encoder, so this exercises the
    // forwarding loop itself.
    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/responses",
            &Method::POST,
            serde_json::json!({"model": "m"}),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
    for name in [
        "keep-alive",
        "te",
        "upgrade",
        "proxy-authorization",
        "connection",
        "x-internal",
    ] {
        assert!(
            !echoed.contains_key(name),
            "{name} reached the worker: {echoed:?}"
        );
    }
    assert_eq!(echoed["x-session-id"], vec!["sticky-1"]);
    server.abort();
}

fn dp_router_pointing_at(address: std::net::SocketAddr, dp_rank: usize) -> Router {
    let mut router = create_test_regular_router();
    router.intra_node_data_parallel_size = 2;
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router
        .worker_registry
        .register(Arc::new(crate::core::DPAwareWorker::new(
            format!("http://{address}"),
            dp_rank,
            2,
            WorkerType::Regular,
        )));
    router
}

/// With DP size > 1 the router owns X-data-parallel-rank. reqwest appends
/// headers and vLLM reads the first value, so a client copy must not be
/// forwarded on the Messages typed-dispatch path.
#[tokio::test]
async fn messages_dp_rank_header_is_router_owned() {
    let (address, server) = spawn_header_echo_backend().await;
    let router = dp_router_pointing_at(address, 1);
    let mut headers = HeaderMap::new();
    headers.insert("x-data-parallel-rank", "7".parse().unwrap());
    headers.insert("x-session-id", "sticky-1".parse().unwrap());
    let body: MessagesRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();

    let response = router.route_messages(Some(&headers), &body, None).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(echoed["x-data-parallel-rank"], vec!["1"], "{echoed:?}");
    assert_eq!(echoed["x-session-id"], vec!["sticky-1"]);
    server.abort();
}

/// The transparent EPD path forwards client headers too, so it applies the
/// same rule for the worker's DP rank.
#[tokio::test]
async fn transparent_epd_dp_rank_header_is_router_owned() {
    let (address, server) = spawn_header_echo_backend().await;
    let mut router = dp_router_pointing_at(address, 1);
    router.epd = Some(super::super::epd::EncoderStage::new(
        crate::config::EpdConfig {
            encoder_urls: vec!["http://unused".into()],
            consumer_zmq_addrs: Default::default(),
        },
    ));
    let mut headers = HeaderMap::new();
    headers.insert("x-data-parallel-rank", "7".parse().unwrap());

    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/responses",
            &Method::POST,
            serde_json::json!({"model": "m"}),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(echoed["x-data-parallel-rank"], vec!["1"], "{echoed:?}");
    server.abort();
}

#[tokio::test]
async fn transparent_epd_records_request_metrics() {
    use axum::{routing::post, Json};
    use serde_json::{json, Value};

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            if body["fail"] == true {
                (StatusCode::BAD_REQUEST, "invalid request").into_response()
            } else if body["stream"] == true {
                ([("content-type", "text/event-stream")], "data: [DONE]\n\n").into_response()
            } else {
                Json(json!({"choices": []})).into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router
        .worker_registry
        .register(Arc::new(BasicWorker::new(url, WorkerType::Regular)));
    router.epd = Some(super::super::epd::EncoderStage::new(
        crate::config::EpdConfig {
            encoder_urls: vec!["http://unused".into()],
            consumer_zmq_addrs: Default::default(),
        },
    ));
    for (body, status) in [
        (json!({"messages": []}), StatusCode::OK),
        (json!({"messages": [], "stream": true}), StatusCode::OK),
        (
            json!({"messages": [], "fail": true}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({"messages": null}), StatusCode::BAD_REQUEST),
    ] {
        let response = router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, body)
            .await;
        assert_eq!(response.status(), status);
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
    }
    let exported = handle.render();
    assert!(exported.contains("vllm_router_requests_total{route=\"/v1/chat/completions\"} 2"));
    assert!(exported.contains("vllm_router_generate_duration_seconds_count 2"));
    for error in ["encoder_error", "backend_error"] {
        assert!(
            exported
                .lines()
                .any(|line| line.starts_with("vllm_router_request_errors_total{")
                    && line.contains(&format!("error_type=\"{error}\""))
                    && line.ends_with(" 1")),
            "{exported}"
        );
    }
    server.abort();
}

#[tokio::test]
async fn grpc_completion_transport_failure_releases_load() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("grpc://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    drop(listener);
    let mut router = create_test_kv_router();
    router.worker_registry.register(worker.clone());
    router.retry_config.max_retries = 0;
    router.pin_test_token_ids(vec![9]);
    let raw = bytes::Bytes::from_static(b"{\"model\":\"qwen3\",\"prompt\":[1,2,3]}");
    let request = serde_json::from_slice(&raw).unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        router.route_completion_raw(None, Arc::new(request), raw, None),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    drop(response);
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn unsupported_grpc_route_does_not_leak_tracked_load() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://127.0.0.1:1".into(),
        WorkerType::Regular,
    ));
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Default::default(),
    }));
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    for _ in 0..3 {
        let response = router
            .route_typed_request(None, &request, "/v1/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(worker.load(), 0);
    }
}

#[tokio::test]
async fn cancelled_transparent_backend_header_wait_releases_worker_load() {
    use axum::routing::post;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let request_started = Arc::new(tokio::sync::Notify::new());
    let handler_started = request_started.clone();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let request_started = handler_started.clone();
            async move {
                request_started.notify_one();
                std::future::pending::<Response>().await
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Default::default(),
    }));

    let request = serde_json::json!({"messages": []});
    let dispatch = tokio::spawn(async move {
        router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
            .await
    });
    request_started.notified().await;
    assert_eq!(
        worker.load(),
        1,
        "admitted request must count while awaiting headers"
    );

    dispatch.abort();
    assert!(dispatch.await.unwrap_err().is_cancelled());
    assert_eq!(
        worker.load(),
        0,
        "cancellation must release the admission load"
    );
    server.abort();
}

#[tokio::test]
async fn retry_discards_a_silent_untracked_stream_before_returning_the_replacement() {
    let mut fixture = completion_response_fixture().await;
    let router = Arc::get_mut(&mut fixture.router).unwrap();
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));
    router.retry_config = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        jitter_factor: 0.0,
        ..Default::default()
    };
    let (upstream, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
    let mut first = Response::new(Body::from_stream(UnboundedReceiverStream::new(rx)));
    *first.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
    fixture.responses.send(first).unwrap();
    fixture
        .responses
        .send(Response::new(Body::from("data: [DONE]\n\n")))
        .unwrap();
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "prompt": [1], "stream": true
    }))
    .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        fixture
            .router
            .route_typed_request(None, &request, "/v1/completions", None),
    )
    .await
    .expect("retry waited for the discarded stream");
    assert_eq!(response.status(), StatusCode::OK);
    tokio::time::timeout(Duration::from_secs(5), upstream.closed())
        .await
        .expect("retry left the first upstream response open");
    assert_eq!(
        to_bytes(response.into_body(), 1024).await.unwrap(),
        "data: [DONE]\n\n"
    );
    assert_eq!(fixture.worker.load(), 0);
}

#[tokio::test]
async fn untracked_stream_disconnect_cancels_a_silent_http_producer() {
    let mut fixture = completion_response_fixture().await;
    Arc::get_mut(&mut fixture.router).unwrap().policy_registry =
        Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));
    let (upstream, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
    fixture
        .responses
        .send(Response::new(Body::from_stream(
            UnboundedReceiverStream::new(rx),
        )))
        .unwrap();
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "prompt": [1], "stream": true
    }))
    .unwrap();
    let response = fixture
        .router
        .route_typed_request(None, &request, "/v1/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(fixture.worker.load(), 0);
    assert!(!upstream.is_closed());
    // No output frame or EOF is available to wake the detached reader.
    drop(response);
    tokio::time::timeout(Duration::from_secs(5), upstream.closed())
        .await
        .expect("downstream disconnect left upstream response open");
    assert_eq!(fixture.worker.load(), 0);
}

#[tokio::test]
async fn streaming_body_holds_load_until_consumed_or_dropped() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://worker:50051".to_string(),
        WorkerType::Regular,
    ));

    worker.increment_load();
    let response =
        hold_load_until_body_done(Response::new(Body::from("complete")), worker.clone(), None);
    assert_eq!(worker.load(), 1);
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(worker.load(), 0);

    worker.increment_load();
    let response =
        hold_load_until_body_done(Response::new(Body::from("cancelled")), worker.clone(), None);
    assert_eq!(worker.load(), 1);
    drop(response);
    assert_eq!(worker.load(), 0);
}

#[test]
fn first_tracked_request_survives_same_url_handoff() {
    use crate::config::WorkerMetricLabel;
    use crate::core::{BasicWorker, WorkerRegistry, WorkerType};

    let url = "http://same";
    for (mode, label) in [
        (WorkerMetricLabel::Slot, "0"),
        (WorkerMetricLabel::Url, url),
    ] {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::with_metric_label(mode);
        let worker = || Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
        let old = worker();
        registry.register(old.clone());
        // Replace between reservation and guard construction in from_selection.
        old.increment_load();
        registry.register(worker());
        let request = RequestLoadGuard::new(Some(old), None);
        let check = |n: usize| {
            let text = handle.render();
            for metric in ["worker_load", "running_requests"] {
                let sample = format!(r#"vllm_router_{metric}{{worker="{label}"}} {n}"#);
                assert!(text.lines().any(|line| line == sample), "{text}");
            }
        };
        check(1);
        drop(request);
        check(0);
    }
}

fn admitted_kv_load(
    worker: Arc<dyn Worker>,
    manager: Arc<crate::policies::InMemorySlotManager>,
    target: crate::kv_index::RoutableTarget,
) -> RequestLoadGuard {
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 64);
    worker.increment_load();
    RequestLoadGuard::new(
        Some(worker),
        Some(KvRequestSlot::new(manager, target, 64, None)),
    )
}

#[tokio::test]
async fn unsupported_completion_stream_keeps_raw_body_and_output_lifecycle() {
    let mut fixture = completion_response_fixture().await;
    let policy = fixture.router.policy_registry.get_default_policy();
    assert_eq!(policy.name(), "kv_aware");
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let manager = kv.slot_manager().unwrap();
    let target = kv.target_for_worker(fixture.worker.as_ref());
    for echo in [false, true] {
        let raw = bytes::Bytes::from(format!(
                " {{ \"model\": \"qwen3\", \"prompt\": \"hello world\", \"cache_salt\": \"tenant\", \"stream\": true, \"echo\": {echo} }}\n"
            ));
        let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
        let (tx, rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
        fixture
            .responses
            .send(Response::new(Body::from_stream(
                UnboundedReceiverStream::new(rx),
            )))
            .unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            fixture
                .router
                .route_completion_raw(None, Arc::new(request), raw.clone(), None),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
                .await
                .unwrap()
                .unwrap(),
            raw
        );
        let mut body = response.into_body().into_data_stream();
        for chunk in [
            b": comment containing data: [DONE]\n\n".as_slice(),
            b"data: {\"choices\":[{\"text\":\"output or echo\"}]}\n\n".as_slice(),
        ] {
            tx.send(Ok(bytes::Bytes::from_static(chunk))).unwrap();
            let received = tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(received.ends_with(chunk));
            assert_eq!(
                fixture.worker.load(),
                1,
                "fallback must retain Completion observation"
            );
            assert_eq!(
                manager.sample(&target),
                crate::policies::LoadSample {
                    active_prefill_tokens: 0,
                    active_requests: 1,
                },
                "Unsupported has no token credit, but its request remains active"
            );
        }
        drop(body);
        drop(tx);
        assert_eq!(fixture.worker.load(), 0);
        assert_eq!(
            manager.sample(&target),
            crate::policies::LoadSample::default()
        );
    }
}

#[tokio::test]
async fn http_completion_stream_requires_complete_model_output() {
    let fixture = completion_response_fixture().await;
    let worker = fixture.worker.clone();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
    fixture
        .responses
        .send(Response::new(Body::from_stream(
            UnboundedReceiverStream::new(rx),
        )))
        .unwrap();
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from(worker.url()),
        dp_rank: 0,
    };
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
    worker.increment_load();
    let unrelated = RequestLoadGuard::new(
        Some(worker.clone()),
        Some(KvRequestSlot::new(manager.clone(), target.clone(), 7, None)),
    );
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "prompt": [1], "stream": true, "echo": false,
    }))
    .unwrap();
    let completion = CompletionRoute {
        cache_read_fallback: None,
        raw_body: None,
        echo: request.echo,
    };
    let response = fixture
        .router
        .send_typed_request(
            &request,
            TypedDispatch {
                headers: None,
                route: "/v1/completions",
                worker_url: worker.url(),
                is_stream: true,
                worker_key_overrides_auth: false,
                completion: Some(&completion),
                load,
                prepared: None,
                history: None,
                request_body: None,
                traffic: None,
                outcome: &mut None,
            },
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    for chunk in [
        ": heartbeat\r\n\r\n",
        "\n\n",
        "data: {\"choices\":[{\"text\":\"\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"completion_tokens\":0}}\n\n",
        "data: {\"choices\":[{\"text\":\"generated",
    ] {
        tx.send(Ok(bytes::Bytes::from_static(chunk.as_bytes())))
            .unwrap();
        let bytes = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            bytes.ends_with(chunk.as_bytes()),
            "raw backend bytes must be forwarded"
        );
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 71,
                active_requests: 2
            },
            "non-output chunk must retain prefill: {chunk:?}",
        );
        assert_eq!(worker.load(), 2);
    }
    tx.send(Ok(bytes::Bytes::from_static(b"\"}]}\r\n\r\n")))
        .unwrap();
    body.next().await.unwrap().unwrap();
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 7,
            active_requests: 2
        },
    );
    for chunk in [
        "data: {\"choices\":[{\"text\":\"again\"}]}\n\n",
        ": keepalive containing data: [DONE]\n\n",
        "data: [DONE]\n\n",
    ] {
        tx.send(Ok(bytes::Bytes::from_static(chunk.as_bytes())))
            .unwrap();
        body.next().await.unwrap().unwrap();
        assert_eq!(worker.load(), 2, "only EOF/drop releases the request");
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 2
            },
        );
    }
    drop(tx);
    assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
        .await
        .unwrap()
        .is_none());
    assert_eq!(worker.load(), 1);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 7,
            active_requests: 1
        },
    );
    drop(unrelated);
    assert_eq!(worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
}

#[tokio::test]
async fn http_completion_output_frame_marker_prevents_first_byte_decode() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "http://completion-marker".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from(worker.url()),
        dp_rank: 0,
    };
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let (mut producer, consumer) = crate::backend::stream_output::output_frame_tracking();
    let (forward, body_stream) =
        sse_forward_channel(Duration::from_secs(5), worker.url(), "/v1/completions");
    assert_eq!(
        emit_http_first_sse(&forward, &serde_json::json!({}), Some(&mut producer)).await,
        HandOff::Sent
    );
    assert_eq!(
        forward
            .send_with_output(
                bytes::Bytes::from_static(b"data: {\"choices\":[{\"text\":\"output\"}]}\n\n"),
                Some(&mut producer),
                true
            )
            .await,
        HandOff::Sent
    );
    let response = hold_request_load_with_output_frame(
        Response::new(Body::from_stream(body_stream)),
        load,
        None,
        Some(consumer),
    );
    let mut body = response.into_body().into_data_stream();
    body.next().await.unwrap().unwrap();
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 64,
            active_requests: 1
        }
    );
    body.next().await.unwrap().unwrap();
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 0,
            active_requests: 1
        }
    );
    assert_eq!(worker.load(), 1);
    drop(body);
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn dropping_load_tracked_sse_response_records_client_gone_once() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let fixture = completion_response_fixture().await;
    let metric =
        "vllm_router_sse_forward_stops_total{route=\"/v1/completions\",reason=\"client_gone\"}";
    let disconnect_count = || {
        handle
            .render()
            .lines()
            .find_map(|line| {
                line.strip_prefix(metric)
                    .map(|value| value.trim().parse::<u64>().unwrap())
            })
            .unwrap_or_default()
    };

    for disconnect in [false, true] {
        let (tx, rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
        fixture
            .responses
            .send(Response::new(Body::from_stream(
                UnboundedReceiverStream::new(rx),
            )))
            .unwrap();
        let raw = bytes::Bytes::from_static(br#"{"model":"qwen3","prompt":"hello","stream":true}"#);
        let request = serde_json::from_slice(&raw).unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            fixture
                .router
                .route_completion_raw(None, Arc::new(request), raw, None),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        tx.send(Ok(bytes::Bytes::from_static(
            b"data: {\"choices\":[{\"text\":\"first frame\"}]}\n\n",
        )))
        .unwrap();
        tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        if disconnect {
            assert_eq!(fixture.worker.load(), 1);
            // Keep the upstream stream open. The producer is waiting for
            // input and cannot observe a failed send before it is aborted.
            drop(body);
            assert_eq!(fixture.worker.load(), 0);
            assert_eq!(disconnect_count(), 1);
            tokio::time::timeout(Duration::from_secs(5), tx.closed())
                .await
                .expect("dropping the response must cancel the upstream stream");
            assert_eq!(disconnect_count(), 1);
        } else {
            drop(tx);
            assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .is_none());
            drop(body);
            assert_eq!(disconnect_count(), 0);
        }
    }
}

#[tokio::test]
async fn http_completion_nonoutput_cancel_and_error_isolate_admitted_load() {
    let mut fixture = completion_response_fixture().await;
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from(fixture.worker.url()),
        dp_rank: 0,
    };
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
    fixture.worker.increment_load();
    let unrelated = RequestLoadGuard::new(
        Some(fixture.worker.clone()),
        Some(KvRequestSlot::new(manager.clone(), target.clone(), 7, None)),
    );
    for (case, echo, fail_body, status) in [
        ("cancel", false, false, StatusCode::OK),
        ("read_error", false, true, StatusCode::OK),
        ("echo", true, false, StatusCode::OK),
        ("http_error", false, false, StatusCode::BAD_REQUEST),
    ] {
        let (tx, rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
        let mut backend_response =
            Response::new(Body::from_stream(UnboundedReceiverStream::new(rx)));
        *backend_response.status_mut() = status;
        fixture.responses.send(backend_response).unwrap();
        let load = admitted_kv_load(fixture.worker.clone(), manager.clone(), target.clone());
        let request: CompletionRequest = serde_json::from_value(
            serde_json::json!({ "prompt": [1], "stream": true, "echo": echo }),
        )
        .unwrap();
        let completion = CompletionRoute {
            cache_read_fallback: None,
            raw_body: None,
            echo,
        };
        let response = fixture
            .router
            .send_typed_request(
                &request,
                TypedDispatch {
                    headers: None,
                    route: "/v1/completions",
                    worker_url: fixture.worker.url(),
                    is_stream: true,
                    worker_key_overrides_auth: false,
                    completion: Some(&completion),
                    load,
                    prepared: None,
                    history: None,
                    request_body: None,
                    traffic: None,
                    outcome: &mut None,
                },
                None,
            )
            .await;
        tokio::time::timeout(Duration::from_secs(5), fixture.requests.recv())
            .await
            .unwrap()
            .unwrap();
        let mut body = response.into_body().into_data_stream();
        let chunk = if echo || !status.is_success() {
            b"data: {\"choices\":[{\"text\":\"not proven generated output\"}]}\n\n".as_slice()
        } else {
            b": comment containing data: [DONE]\n\n".as_slice()
        };
        tx.send(Ok(bytes::Bytes::from_static(chunk))).unwrap();
        tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(fixture.worker.load(), 2, "{case}");
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 71,
                active_requests: 2
            },
            "{case}"
        );
        if fail_body {
            tx.send(Err(std::io::Error::other("broken backend body")))
                .unwrap();
            assert!(tokio::time::timeout(Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .unwrap()
                .is_err());
        }
        drop(body);
        drop(tx);
        assert_eq!(fixture.worker.load(), 1, "{case}");
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1
            },
            "{case}"
        );
    }
    drop(unrelated);
    assert_eq!(fixture.worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
}

async fn check_health_preserves_guarded_load(registry_checker: bool) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let checks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let checked = Arc::new(tokio::sync::Notify::new());
    let handler_checks = checks.clone();
    let handler_checked = checked.clone();
    let app = axum::Router::new().route(
        "/health",
        axum::routing::get(move || {
            let checks = handler_checks.clone();
            let checked = handler_checked.clone();
            async move {
                checks.fetch_add(1, Ordering::Release);
                checked.notify_one();
                StatusCode::OK
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from(worker.url()),
        dp_rank: 0,
    };
    let old_request = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let health_checker = if registry_checker {
        let registry = WorkerRegistry::new();
        registry.register(worker.clone());
        registry.start_health_checker(1)
    } else {
        crate::core::start_health_checker(Arc::new(std::sync::RwLock::new(vec![worker.clone()])), 1)
    };

    // The next completed health check is after the old tenth-cycle reset,
    // without invoking reset_load directly or relying on a guessed sleep.
    let completed = tokio::time::timeout(Duration::from_secs(14), async {
        while checks.load(Ordering::Acquire) < 11 {
            checked.notified().await;
        }
    })
    .await;
    let load_after_checks = worker.load();
    let new_request = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    drop(old_request);
    let load_after_old_release = worker.load();
    let remaining = crate::policies::LoadProvider::sample(manager.as_ref(), &target);
    drop(new_request);
    health_checker.shutdown().await;
    server.abort();

    completed.expect("health checker must execute more than ten cycles");
    assert_eq!(
        load_after_checks, 1,
        "health checks cannot erase active load"
    );
    assert_eq!(
        load_after_old_release, 1,
        "an older request cannot release a newer request's load"
    );
    assert_eq!(remaining.active_requests, 1);
    assert_eq!(remaining.active_prefill_tokens, 64);
    assert_eq!(worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target).active_requests,
        0
    );
}

#[tokio::test]
async fn registry_health_checker_preserves_guarded_load() {
    check_health_preserves_guarded_load(true).await;
}

#[tokio::test]
async fn collection_health_checker_preserves_guarded_load() {
    check_health_preserves_guarded_load(false).await;
}

#[tokio::test]
async fn cancelled_dispatch_releases_only_its_prefill_and_worker_load() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://cancel:50051".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("cancel"),
        dp_rank: 0,
    };
    // An unrelated in-flight request makes duplicate decrement visible.
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
    worker.increment_load();
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let dispatch = tokio::spawn(async move {
        let _load = load;
        started_tx.send(()).unwrap();
        std::future::pending::<Response>().await
    });
    started_rx.await.unwrap();
    assert_eq!(worker.load(), 2);
    dispatch.abort();
    assert!(dispatch.await.unwrap_err().is_cancelled());
    assert_eq!(worker.load(), 1);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 7,
            active_requests: 1,
        }
    );
}

#[tokio::test]
async fn cancelled_nonstream_body_read_releases_prefill_and_worker_load() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://body:50051".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("body"),
        dp_rank: 0,
    };
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let dispatch = tokio::spawn(async move {
        let _load = load;
        let body = Body::from_stream(futures_util::stream::once(async move {
            started_tx.send(()).unwrap();
            std::future::pending::<Result<bytes::Bytes, std::io::Error>>().await
        }));
        to_bytes(body, usize::MAX).await
    });
    started_rx.await.unwrap();
    dispatch.abort();
    assert!(dispatch.await.unwrap_err().is_cancelled());
    assert_eq!(worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
}

#[tokio::test]
async fn response_transfer_keeps_load_through_decode_and_releases_on_drop() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://transfer:50051".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("transfer"),
        dp_rank: 0,
    };
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let stream = futures_util::stream::once(async {
        Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"first token"))
    })
    .chain(futures_util::stream::pending());
    let response =
        hold_request_load_until_body_done(Response::new(Body::from_stream(stream)), load);
    assert_eq!(worker.load(), 1);
    let mut body = response.into_body().into_data_stream();
    body.next().await.unwrap().unwrap();
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 0,
            active_requests: 1,
        }
    );
    assert_eq!(worker.load(), 1);
    drop(body);
    assert_eq!(worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
}

#[tokio::test]
async fn grpc_prompt_info_chunk_keeps_kv_load_in_prefill_until_model_output() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://prompt-info:50051".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("prompt-info"),
        dp_rank: 0,
    };
    let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
    let (mut producer_output_frame, output_frame) =
        crate::backend::stream_output::output_frame_tracking();
    let (body_tx, body_rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<bytes::Bytes, std::io::Error>>();
    let (queued_tx, queued_rx) = tokio::sync::oneshot::channel();
    let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
    let producer = tokio::spawn(async move {
        assert!(producer_output_frame.send(
            &body_tx,
            bytes::Bytes::from_static(b"data: prompt_info_only\n\n"),
            false,
        ));
        // Model the gRPC producer getting ahead of the client: by the
        // time the first body frame is polled, it has already queued the
        // generated-output frame too.
        assert!(producer_output_frame.send(
            &body_tx,
            bytes::Bytes::from_static(b"data: generated_token\n\n"),
            true,
        ));
        queued_tx.send(()).unwrap();
        let _ = finish_rx.await;
    });
    queued_rx.await.unwrap();
    let mut response = Response::new(Body::from_stream(UnboundedReceiverStream::new(body_rx)));
    response
        .extensions_mut()
        .insert(crate::backend::grpc::GrpcStreamTask::with_output_frame(
            producer,
            output_frame,
        ));
    let response = hold_request_load_until_body_done(response, load);
    let mut body = response.into_body().into_data_stream();

    assert_eq!(
        body.next().await.unwrap().unwrap(),
        bytes::Bytes::from_static(b"data: prompt_info_only\n\n")
    );
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 64,
            active_requests: 1,
        }
    );

    assert_eq!(
        body.next().await.unwrap().unwrap(),
        bytes::Bytes::from_static(b"data: generated_token\n\n")
    );
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 0,
            active_requests: 1,
        }
    );

    finish_tx.send(()).unwrap();
    assert!(body.next().await.is_none());
    assert_eq!(worker.load(), 0);
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
}

#[tokio::test]
async fn producer_completion_and_body_drop_release_shared_load_once() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://producer:50051".into(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("producer"),
        dp_rank: 0,
    };
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 7);
    worker.increment_load();
    for cancel in [false, true] {
        let load = admitted_kv_load(worker.clone(), manager.clone(), target.clone());
        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
        let producer = tokio::spawn(async move {
            let _ = finish_rx.await;
        });
        let response = hold_request_load_with_output_frame(
            Response::new(Body::from("buffered")),
            load,
            Some(producer),
            None,
        );
        if cancel {
            drop(response);
            assert_eq!(worker.load(), 1, "body cancellation releases synchronously");
            drop(finish_tx);
        } else {
            finish_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(1), async {
                while worker.load() != 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            drop(response);
        }
        assert_eq!(worker.load(), 1);
        assert_eq!(
            crate::policies::LoadProvider::sample(manager.as_ref(), &target),
            crate::policies::LoadSample {
                active_prefill_tokens: 7,
                active_requests: 1,
            }
        );
    }
}

#[tokio::test]
async fn malformed_identity_is_not_forwarded_on_the_exact_text_path() {
    let mut router = create_test_regular_router();
    let config = ProgramSchedulerConfig {
        token_count_mode: crate::program_core::TokenCountMode::Shadow,
        exact_text_endpoints: vec!["/v1/chat/completions".to_string()],
        ..ProgramSchedulerConfig::default()
    };
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(config)));

    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "model-a",
        "messages": [{"role": "user", "content": "hello"}],
        "vllm_xargs": {
            "agentic_context": {
                "program_id": "p",
                "parent_program_id": "p"
            }
        }
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/chat/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8_lossy(&body);
    assert!(
        body.contains("parent_program_id must differ from program_id"),
        "unexpected body: {body}"
    );
}

#[tokio::test]
async fn typed_request_cancellation_before_headers_or_during_body_releases_load() {
    use axum::routing::post;
    for (headers_ready, streaming) in [(false, false), (false, true), (true, false)] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        ));
        let started = Arc::new(tokio::sync::Notify::new());
        let handler_started = started.clone();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let started = handler_started.clone();
                async move {
                    if headers_ready {
                        let stream = futures_util::stream::once(async move {
                            started.notify_one();
                            std::future::pending::<Result<bytes::Bytes, std::io::Error>>().await
                        });
                        Response::new(Body::from_stream(stream))
                    } else {
                        started.notify_one();
                        std::future::pending::<Response>().await
                    }
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            }));
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}], "stream": streaming,
        }))
        .unwrap();
        let mut future =
            Box::pin(router.route_typed_request(None, &request, "/v1/chat/completions", None));
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                _ = started.notified() => {},
                _ = &mut future => panic!("request completed before cancellation"),
            }
        })
        .await
        .unwrap();
        assert_eq!(worker.load(), 1);
        drop(future);
        assert_eq!(
            worker.load(),
            0,
            "headers_ready={headers_ready}, streaming={streaming}"
        );
        server.abort();
    }
}

#[tokio::test]
async fn typed_request_success_and_errors_release_only_the_current_attempt() {
    use axum::routing::post;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let mode = Arc::new(Mutex::new((StatusCode::OK, false)));
    let handler_mode = mode.clone();
    let fail_stream = Arc::new(tokio::sync::Notify::new());
    let handler_signal = fail_stream.clone();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let (status, fail_body) = *handler_mode.lock();
            let signal = handler_signal.clone();
            async move {
                let body = if fail_body {
                    Body::from_stream(futures_util::stream::once(async move {
                        signal.notified().await;
                        Err::<bytes::Bytes, _>(std::io::Error::other("broken backend body"))
                    }))
                } else {
                    Body::from("{}")
                };
                let mut response = Response::new(body);
                *response.status_mut() = status;
                response
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Default::default(),
    }));
    router.retry_config.max_retries = 0;
    worker.increment_load(); // An unrelated request must remain counted.
    for (status, fail_body) in [
        (StatusCode::OK, false),
        (StatusCode::BAD_REQUEST, false),
        (StatusCode::INTERNAL_SERVER_ERROR, false),
        (StatusCode::OK, true),
    ] {
        *mode.lock() = (status, fail_body);
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
            "stream": fail_body
        }))
        .unwrap();
        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), status);
        if fail_body {
            assert_eq!(worker.load(), 2);
            fail_stream.notify_one();
            assert!(to_bytes(response.into_body(), usize::MAX).await.is_err());
        } else {
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
        }
        assert_eq!(worker.load(), 1);
    }
    worker.decrement_load();
    server.abort();
}

#[tokio::test]
async fn truncated_nonstreaming_body_releases_the_selected_worker() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        assert!(socket.read(&mut buf).await.unwrap() > 0);
        // EOF after valid HTTP headers but before the advertised body length.
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{")
            .await
            .unwrap();
        socket.shutdown().await.unwrap();
        while socket.read(&mut buf).await.unwrap_or(0) != 0 {}
    });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.retry_config.max_retries = 0;
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/chat/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("Failed to get response body"));
    assert_eq!(worker.load(), 0);
    server.await.unwrap();
}

#[tokio::test]
async fn streaming_body_releases_kv_slot_lifecycle() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://worker:50051".to_string(),
        WorkerType::Regular,
    ));
    let manager = Arc::new(crate::policies::InMemorySlotManager::new());
    let target = crate::kv_index::RoutableTarget {
        instance_id: Arc::from("worker"),
        dp_rank: 0,
    };
    crate::policies::SlotManager::begin_prefill(manager.as_ref(), &target, 64);
    worker.increment_load();
    let response = hold_load_until_body_done(
        Response::new(Body::from("first token")),
        worker.clone(),
        Some(KvRequestSlot::new(
            manager.clone(),
            target.clone(),
            64,
            None,
        )),
    );
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample {
            active_prefill_tokens: 64,
            active_requests: 1,
        }
    );
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        crate::policies::LoadProvider::sample(manager.as_ref(), &target),
        crate::policies::LoadSample::default()
    );
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn grpc_stream_load_follows_producer_and_drop_cancels_it() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "grpc://worker:50051".to_string(),
        WorkerType::Regular,
    ));

    worker.increment_load();
    let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
    let producer = tokio::spawn(async move {
        let _ = finish_rx.await;
    });
    let mut response = Response::new(Body::from("buffered"));
    response
        .extensions_mut()
        .insert(crate::backend::grpc::GrpcStreamTask::new(producer));
    let response = hold_load_until_body_done(response, worker.clone(), None);
    finish_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while worker.load() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // The body is still buffered, but backend generation has finished.
    assert_eq!(worker.load(), 0);
    drop(response);

    worker.increment_load();
    let producer = tokio::spawn(std::future::pending::<()>());
    let mut response = Response::new(Body::from("buffered"));
    response
        .extensions_mut()
        .insert(crate::backend::grpc::GrpcStreamTask::new(producer));
    let response = hold_load_until_body_done(response, worker.clone(), None);
    drop(response);
    tokio::time::timeout(Duration::from_secs(1), async {
        while worker.load() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn test_wait_for_healthy_workers_empty_list() {
    // Empty list will return error immediately
    let result = Router::wait_for_healthy_workers(&[], 1, 1, None).await;
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("no workers provided"));
}

#[tokio::test]
async fn test_wait_for_healthy_workers_invalid_urls() {
    // This test will timeout quickly since the URLs are invalid
    let result =
        Router::wait_for_healthy_workers(&["http://nonexistent:8080".to_string()], 1, 1, None)
            .await;
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("Timeout"));
}

// =============================
// Tests for transparent proxy header/availability fixes
// =============================

/// Create a test router with ConsistentHash policy instead of RoundRobin
fn create_test_consistent_hash_router() -> Router {
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::new(
        crate::config::types::PolicyConfig::ConsistentHash { virtual_nodes: 100 },
    ));

    let worker1 = BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular);
    let worker2 = BasicWorker::new("http://worker2:8080".to_string(), WorkerType::Regular);
    let worker3 = BasicWorker::new("http://worker3:8080".to_string(), WorkerType::Regular);
    worker_registry.register(Arc::new(worker1));
    worker_registry.register(Arc::new(worker2));
    worker_registry.register(Arc::new(worker3));

    let (_, rx) = tokio::sync::watch::channel(HashMap::new());
    Router {
        worker_registry,
        policy_registry,
        epd: None,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        intra_node_data_parallel_size: 1,
        api_key: None,
        client: Client::new(),
        sse_forward_stall_timeout: Duration::from_secs(
            crate::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
        ),
        retry_config: RetryConfig::default(),
        circuit_breaker_config: CircuitBreakerConfig::default(),
        health_config: HealthConfig::default(),
        frontend: crate::backend::EngineFrontend::new(),
        _worker_loads: Arc::new(rx),
        _load_monitor_handle: None,
        kv_index_supervisor: None,
        kv_reconcile_handle: None,
        kv_membership: Default::default(),
        kv_aware_session_affinity_ttl_secs: None,
        completion_history: None,
        prefix_preparation_timeout: Duration::from_secs(1),
        program_scheduler: None,
        _program_observation_handle: None,
        program_targets_cache: Mutex::new(HashMap::new()),
        program_token_estimator: Arc::new(MomentumTokenEstimator::default()),
    }
}

#[test]
fn test_headers_to_request_headers_basic() {
    // Test that headers_to_request_headers correctly converts HeaderMap to HashMap
    let mut header_map = HeaderMap::new();
    header_map.insert("x-session-id", HeaderValue::from_static("session-123"));
    header_map.insert("content-type", HeaderValue::from_static("application/json"));
    header_map.insert("X-Custom-Header", HeaderValue::from_static("custom-value"));

    let result = Router::headers_to_request_headers(Some(&header_map));
    assert!(result.is_some());
    let headers = result.unwrap();

    // All keys should be lowercased
    assert_eq!(headers.get("x-session-id").unwrap(), "session-123");
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    assert_eq!(headers.get("x-custom-header").unwrap(), "custom-value");
}

#[test]
fn test_headers_to_request_headers_none() {
    // Test that None headers produce None output
    let result = Router::headers_to_request_headers(None);
    assert!(result.is_none());
}

#[tokio::test]
async fn program_target_unavailable_has_distinct_retryable_response() {
    let response = Router::program_target_unavailable_response("/v1/chat/completions");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(body, "Program-bound worker is unavailable");
}

#[test]
fn test_headers_to_request_headers_empty() {
    // Test that empty HeaderMap produces empty HashMap
    let header_map = HeaderMap::new();
    let result = Router::headers_to_request_headers(Some(&header_map));
    assert!(result.is_some());
    assert!(result.unwrap().is_empty());
}

fn select_for_test(
    router: &Router,
    headers: Option<&HeaderMap>,
    excluded: &[String],
) -> Option<SelectedWorker> {
    let policy = router.policy_for_model(None);
    router.place(
        RegularRequest {
            history: None,
            policy: policy.as_ref(),
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        },
        Destination::Native {
            workers: &router.available_workers(None),
            excluded,
            pin: router.session_pin(policy.as_ref()).as_deref(),
            session: None,
        },
        None,
        headers,
        None,
        |_| Some(Cow::Borrowed(r#"{"prompt": "test"}"#)),
    )
}

#[test]
fn program_rank_must_match_the_registered_model_and_role() {
    let router = create_test_regular_router();
    let url = "grpc://rank:50051";
    for role in [WorkerType::Regular, WorkerType::Decode] {
        let regular = role == WorkerType::Regular;
        router
            .worker_registry
            .register(Arc::new(BasicWorker::new(url.into(), role).with_labels(
                HashMap::from([
                    ("model_id".into(), "base".into()),
                    ("served_model_aliases".into(), "alias".into()),
                ]),
            )));
        let exact = format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}base");
        let alias = format!("{PROGRAM_MODEL_POOL_NAMED_PREFIX}alias");
        for kv_program in [false, true] {
            let workers =
                Router::workers_for_program_model_pool(&router.worker_registry, &exact, kv_program);
            assert_eq!(workers.len(), usize::from(regular || !kv_program));
            assert!(Router::workers_for_program_model_pool(
                &router.worker_registry,
                &alias,
                kv_program
            )
            .is_empty());
        }
        for model in ["base", "alias", "other"] {
            assert_eq!(
                router.program_worker(url, Some(model)).is_some(),
                regular && model == "base"
            );
        }
    }
}

#[test]
fn missing_or_unhealthy_program_worker_never_runs_native_selection() {
    let router = create_test_consistent_hash_router();
    let policy = router.policy_for_model(None);
    let select_bound = |target: &str| {
        router.place(
            RegularRequest {
                history: None,
                policy: policy.as_ref(),
                model_id: None,
                tokens: KvRequestTokens::Shared(None),
                lora_name: None,
                cache_salt: None,
                affinity_key: None,
                cache_read_fallback: None,
            },
            Destination::Program {
                target,
                expected_model: None,
            },
            None,
            None,
            None,
            |_| panic!("forced target must not consult native policy"),
        )
    };
    let target = router.available_workers(None).pop().unwrap();
    assert_eq!(
        select_bound(target.url()).unwrap().worker.url(),
        target.url()
    );
    target.set_healthy(false);
    assert!(!router.available_workers(None).is_empty());
    assert!(select_bound(target.url()).is_none());
    assert!(select_bound("http://missing:8080").is_none());
}

#[test]
fn test_native_placement_with_consistent_hash_uses_headers() {
    // Verify that native placement passes headers through to the policy,
    // producing consistent routing for the same session ID
    let router = create_test_consistent_hash_router();

    let mut header_map = HeaderMap::new();
    header_map.insert("x-session-id", HeaderValue::from_static("sticky-session-1"));

    // Make multiple selections with the same headers - should all pick the same worker
    let mut selected_urls: Vec<String> = Vec::new();
    for _ in 0..10 {
        let worker =
            select_for_test(&router, Some(&header_map), &[]).expect("Should select a worker");
        selected_urls.push(worker.worker.url().to_string());
    }

    // All selections should go to the same worker (sticky routing)
    let first = &selected_urls[0];
    for (i, url) in selected_urls.iter().enumerate() {
        assert_eq!(
            url, first,
            "Request {} routed to {}, expected {} (session stickiness broken)",
            i, url, first
        );
    }
}

#[test]
fn test_native_placement_filters_unavailable_workers() {
    // Verify that native placement skips unhealthy workers
    let router = create_test_consistent_hash_router();

    // Mark worker1 and worker2 as unhealthy, leaving only worker3
    let all_workers = router.worker_registry.get_all();
    for w in &all_workers {
        if w.url() == "http://worker1:8080" || w.url() == "http://worker2:8080" {
            w.set_healthy(false);
        }
    }

    let worker =
        select_for_test(&router, None, &[]).expect("Should select the remaining healthy worker");

    assert_eq!(
        worker.worker.url(),
        "http://worker3:8080",
        "Should only select the healthy worker"
    );
}

#[test]
fn test_native_placement_returns_none_when_all_unavailable() {
    // Verify that when all workers are unhealthy, None is returned
    let router = create_test_consistent_hash_router();

    // Mark all workers as unhealthy
    let all_workers = router.worker_registry.get_all();
    for w in &all_workers {
        w.set_healthy(false);
    }

    let result = select_for_test(&router, None, &[]);
    assert!(
        result.is_none(),
        "Should return None when all workers are unavailable"
    );
}

#[test]
fn test_retry_exclusion_does_not_change_other_policies() {
    let router = create_test_consistent_hash_router();
    let select = |excluded: &[String]| {
        select_for_test(&router, None, excluded)
            .expect("Should select a worker")
            .worker
            .url()
            .to_string()
    };
    let first = select(&[]);
    assert_eq!(select(std::slice::from_ref(&first)), first);
}

#[test]
fn test_consistent_hash_different_sessions_can_route_differently() {
    // Verify that different session IDs can route to different workers
    let router = create_test_consistent_hash_router();

    let mut worker_urls_seen = std::collections::HashSet::new();
    for i in 0..50 {
        let mut header_map = HeaderMap::new();
        let session_id = format!("session-{}", i);
        header_map.insert("x-session-id", HeaderValue::from_str(&session_id).unwrap());

        if let Some(worker) = select_for_test(&router, Some(&header_map), &[]) {
            worker_urls_seen.insert(worker.worker.url().to_string());
        }
    }

    // With 50 different sessions and 3 workers, we should see at least 2 workers used
    assert!(
        worker_urls_seen.len() >= 2,
        "Expected distribution across workers, only used: {:?}",
        worker_urls_seen
    );
}

#[test]
fn test_inline_header_conversion_matches_headers_to_request_headers() {
    // Verify that the inline header conversion pattern used in vllm_pd_router
    // produces the same result as Router::headers_to_request_headers.
    let mut header_map = HeaderMap::new();
    header_map.insert("X-Session-Id", HeaderValue::from_static("session-abc"));
    header_map.insert("Content-Type", HeaderValue::from_static("application/json"));
    header_map.insert("x-user-id", HeaderValue::from_static("user-42"));

    // Method 1: Router::headers_to_request_headers (used in router.rs)
    let method1 = Router::headers_to_request_headers(Some(&header_map)).unwrap();

    // Method 2: Inline conversion (used in vllm_pd_router.rs)
    let method2: HashMap<String, String> = header_map
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_lowercase(), v.to_string()))
        })
        .collect();

    assert_eq!(
        method1, method2,
        "Both header conversion methods should produce identical results"
    );
}

async fn spawn_chat_worker(
    status: StatusCode,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    tokio::task::JoinHandle<()>,
) {
    use axum::{routing::get, routing::post, Router as AxumRouter};
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;

    let hits = Arc::new(AtomicUsize::new(0));
    let counted = hits.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = AxumRouter::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(move || {
                let counted = counted.clone();
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    status.into_response()
                }
            }),
        );
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, hits, server)
}

fn hard_round_robin_config() -> crate::config::RouterConfig {
    use crate::config::{PolicyConfig, RetryConfig, RouterConfig, SessionAffinityMode};
    RouterConfig {
        policy: PolicyConfig::RoundRobin,
        session_affinity: SessionAffinityMode::Hard,
        disable_circuit_breaker: true,
        retry: RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 0,
            max_backoff_ms: 0,
            jitter_factor: 0.0,
            ..RetryConfig::default()
        },
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    }
}

fn pins_on(router: &Router, ctx: &crate::server::AppContext, url: &str) -> usize {
    let worker = router.worker_registry.get_by_url(url).unwrap();
    ctx.policy_registry
        .session_affinity()
        .active_sessions(worker.as_ref())
}

fn session_header(id: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", id.parse().unwrap());
    headers
}

fn chat_request() -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap()
}

#[test]
fn hard_affinity_follows_policy_and_mode() {
    use crate::config::{PolicyConfig, RouterConfig, RoutingMode, SessionAffinityMode};

    let regular = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        session_affinity: SessionAffinityMode::Hard,
        ..RouterConfig::default()
    };
    let ctx = crate::server::AppContext::new(regular, Client::new(), 10, None, vec![]).unwrap();
    assert!(ctx.policy_registry.session_affinity().is_enabled());

    let owned = RouterConfig {
        policy: PolicyConfig::StickyLeastLoaded,
        session_affinity: SessionAffinityMode::Hard,
        ..RouterConfig::default()
    };
    let ctx = crate::server::AppContext::new(owned, Client::new(), 10, None, vec![]).unwrap();
    assert!(ctx.policy_registry.session_affinity().is_enabled());
    assert!(!crate::session_affinity::SessionAffinity::applies(
        ctx.policy_registry.get_default_policy().name()
    ));

    let openai = RouterConfig {
        mode: RoutingMode::OpenAI {
            worker_urls: vec!["https://api.example.com".to_string()],
        },
        policy: PolicyConfig::RoundRobin,
        session_affinity: SessionAffinityMode::Hard,
        ..RouterConfig::default()
    };
    let ctx = crate::server::AppContext::new(openai, Client::new(), 10, None, vec![]).unwrap();
    assert!(!ctx.policy_registry.session_affinity().is_enabled());

    let pd = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        session_affinity: SessionAffinityMode::Hard,
        ..RouterConfig::default()
    };
    let ctx = crate::server::AppContext::new(pd, Client::new(), 10, None, vec![]).unwrap();
    assert!(!ctx.policy_registry.session_affinity().is_enabled());
}

#[tokio::test]
async fn typed_path_keeps_one_session_on_one_worker() {
    let (first_url, first_hits, first_server) = spawn_chat_worker(StatusCode::OK).await;
    let (second_url, second_hits, second_server) = spawn_chat_worker(StatusCode::OK).await;
    let (router, ctx) = start_router(
        hard_round_robin_config(),
        vec![first_url.clone(), second_url.clone()],
    )
    .await;
    let headers = session_header("s1");
    let request = chat_request();
    for _ in 0..2 {
        let response = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    let hits = [
        (first_url.as_str(), first_hits.load(Ordering::SeqCst)),
        (second_url.as_str(), second_hits.load(Ordering::SeqCst)),
    ];
    assert_eq!(hits.iter().map(|(_, hits)| *hits).sum::<usize>(), 2);
    let pinned = hits.iter().find(|(_, hits)| *hits == 2).unwrap().0;
    let other = hits.iter().find(|(_, hits)| *hits == 0).unwrap().0;
    assert_eq!(pins_on(&router, &ctx, pinned), 1);
    assert_eq!(pins_on(&router, &ctx, other), 0);
    ctx.policy_registry.finish_session("s1");
    assert_eq!(pins_on(&router, &ctx, pinned), 0);
    first_server.abort();
    second_server.abort();
}

#[tokio::test]
async fn a_stateless_model_is_pinned_under_an_owning_default_policy() {
    let (first_url, first_hits, first_server) = spawn_chat_worker(StatusCode::OK).await;
    let (second_url, second_hits, second_server) = spawn_chat_worker(StatusCode::OK).await;
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::StickyLeastLoaded,
        ..hard_round_robin_config()
    };
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let model_policy = ctx
        .policy_registry
        .on_worker_added(UNLABELED_WORKER_MODEL_ID, Some("round_robin"));
    assert_eq!(model_policy.name(), "round_robin");
    let router = Router::new(vec![first_url.clone(), second_url.clone()], &ctx)
        .await
        .unwrap();
    let headers = session_header("s1");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": UNLABELED_WORKER_MODEL_ID,
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    for _ in 0..4 {
        let response = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    let hits = [
        first_hits.load(Ordering::SeqCst),
        second_hits.load(Ordering::SeqCst),
    ];
    assert!(hits == [4, 0] || hits == [0, 4], "{hits:?}");
    assert_eq!(
        pins_on(&router, &ctx, &first_url) + pins_on(&router, &ctx, &second_url),
        1
    );
    first_server.abort();
    second_server.abort();
}

#[tokio::test]
async fn typed_retry_leaves_the_pin_and_uses_another_worker() {
    let (failed_url, failed_hits, failed_server) =
        spawn_chat_worker(StatusCode::SERVICE_UNAVAILABLE).await;
    let (router, ctx) = start_router(hard_round_robin_config(), vec![failed_url.clone()]).await;
    let headers = session_header("s1");
    let request = chat_request();
    let first = router
        .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
        .await;
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    // With no other worker, every attempt still reaches the pinned one.
    assert_eq!(failed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(pins_on(&router, &ctx, &failed_url), 1);

    let (healthy_url, healthy_hits, healthy_server) = spawn_chat_worker(StatusCode::OK).await;
    router.add_worker(&healthy_url).await.unwrap();
    let second = router
        .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
        .await;
    assert_eq!(second.status(), StatusCode::OK);
    assert_eq!(failed_hits.load(Ordering::SeqCst), 4);
    assert_eq!(healthy_hits.load(Ordering::SeqCst), 1);
    assert_eq!(pins_on(&router, &ctx, &failed_url), 1);
    assert_eq!(pins_on(&router, &ctx, &healthy_url), 0);
    failed_server.abort();
    healthy_server.abort();
}

#[tokio::test]
async fn typed_retry_refreshes_placement_when_replacement_changes_policy() {
    use crate::config::PolicyConfig;

    for (original, next) in [
        ("round_robin", "kv_aware"),
        ("cache_aware", "kv_aware"),
        ("kv_aware", "round_robin"),
    ] {
        let mut first = completion_response_fixture().await;
        let mut replacement = completion_response_fixture().await;
        let router = Arc::get_mut(&mut first.router).unwrap();
        let ttl = Duration::from_secs(60);
        router.kv_aware_session_affinity_ttl_secs = Some(ttl.as_secs());
        router.policy_registry = Arc::new(
            PolicyRegistry::new_with_affinity_ttl(PolicyConfig::RoundRobin, Some(ttl))
                .with_session_affinity(Arc::new(crate::session_affinity::SessionAffinity::hard(
                    ttl.as_secs(),
                ))),
        );
        router.retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 0,
            max_backoff_ms: 0,
            jitter_factor: 0.0,
            ..Default::default()
        };
        let model = first.worker.model_id();
        assert_eq!(replacement.worker.model_id(), model);
        assert_eq!(
            router
                .policy_registry
                .on_worker_added(model, Some(original))
                .name(),
            original
        );
        router.register_kv_target(&first.worker, None);
        let router = first.router.clone();

        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": model, "prompt": [1, 2, 3], "skip_reading_prefix_cache": true,
        }))
        .unwrap();
        let headers = session_header("rollout");
        let identity = resolve_affinity_identity(Some(&headers), request.affinity_identity())
            .unwrap()
            .unwrap();
        let key = AffinityKey::from_identity(identity, model);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let metrics = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);

        let (response, policy) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                router.route_typed_request(Some(&headers), &request, "/v1/completions", None),
                async {
                    first.requests.recv().await.unwrap();
                    // Hold the first response until the last registration and its policy
                    // have been replaced. This orders the change before the retry.
                    router.remove_registered_worker(first.worker.url()).unwrap();
                    router.worker_registry.register(replacement.worker.clone());
                    let policy = router.policy_registry.on_worker_added(model, Some(next));
                    assert_eq!(policy.name(), next);
                    router.register_kv_target(&replacement.worker, None);
                    first
                        .responses
                        .send(StatusCode::SERVICE_UNAVAILABLE.into_response())
                        .unwrap();
                    replacement.requests.recv().await.unwrap();
                    replacement
                        .responses
                        .send(Json(serde_json::json!({"choices": []})).into_response())
                        .unwrap();
                    policy
                }
            )
        })
        .await
        .expect("the retry must reach the replacement worker");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(first.worker.load(), 0);
        assert_eq!(replacement.worker.load(), 0);
        if let Some(kv) = kv_aware_ops(policy.as_ref()) {
            let bound =
                kv.has_affinity(std::slice::from_ref(&replacement.worker), None, None, &key);
            let scrape = metrics.render();
            let skip_cache = scrape.lines().any(|line| {
                line == r#"vllm_router_kv_placement_lookups_total{result="skip_prefix_cache"} 1"#
            });
            assert_eq!(
                (bound, skip_cache),
                (true, true),
                "retry must use the KV affinity key and honor the cache-read fallback: {scrape}"
            );
            if original == "cache_aware" {
                assert!(
                    scrape.lines().any(|line| {
                        line.starts_with("vllm_router_kv_routing_inputs_total{")
                            && line.contains(r#"result="token_ids""#)
                            && line.contains(r#"transport="http""#)
                            && line.ends_with("} 2")
                    }),
                    "KV-aware must prepare inputs for the replacement worker: {scrape}"
                );
            }
        } else {
            assert_eq!(
                router
                    .policy_registry
                    .session_affinity()
                    .active_sessions(replacement.worker.as_ref()),
                1,
                "retry must pin the session under the replacement policy",
            );
        }
    }
}

#[test]
fn a_pinned_cache_aware_turn_still_records_its_prompt() {
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::{CacheAwareConfig, CacheAwarePolicy};
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..CacheAwareConfig::default()
    });
    let workers: Vec<Arc<dyn Worker>> = (0..2)
        .map(|i| {
            Arc::new(BasicWorker::new(
                format!("http://w{i}:8000"),
                WorkerType::Regular,
            )) as Arc<dyn Worker>
        })
        .collect();
    let registry = crate::core::WorkerRegistry::new();
    for worker in &workers {
        registry.register(worker.clone());
    }
    let affinity = crate::session_affinity::SessionAffinity::hard(7200);
    let pick = |key: &str, ids: &[u32]| {
        RegularRequest {
            history: None,
            policy: &policy,
            model_id: Some("m"),
            tokens: KvRequestTokens::Shared(Some(ids)),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        }
        .select(&workers, None, &[], Some(&affinity), Some(key), |_| {
            panic!("cache-aware does not use legacy inputs")
        })
        .unwrap()
        .worker
        .url()
        .to_string()
    };
    let first: Vec<u32> = (1..=8).collect();
    let second: Vec<u32> = (1..=16).collect();
    let pinned = pick("a", &first);
    assert_eq!(pick("a", &second), pinned);
    let slot = registry.list_with_load_slots().1[&pinned];
    let scrape = handle.render();
    assert!(scrape.lines().any(
        |line| line == format!(r#"vllm_router_processed_requests_total{{worker="{slot}"}} 2"#)
    ));
    assert!(scrape.lines().any(|line| line
        == format!(
            r#"vllm_router_policy_decisions_total{{policy="cache_aware",worker="{slot}"}} 2"#
        )));
    assert!(scrape.lines().any(|line| {
        line == r#"vllm_router_prefix_routing_decisions_total{policy="cache_aware",stage="regular",outcome="sticky_hit"} 1"#
    }));
    assert!(!scrape.lines().any(|line| {
        line.starts_with("vllm_router_policy_decisions_total{")
            && line.contains(r#"worker="unregistered""#)
    }));
    // The other worker is idle: only the second turn's recorded prefix
    // sends a new session that shares it to the pinned worker.
    workers
        .iter()
        .find(|worker| worker.url() == pinned)
        .unwrap()
        .increment_load();
    let mut fresh = second.clone();
    fresh.extend([17, 18]);
    assert_eq!(pick("b", &fresh), pinned);
}

/// Helper: start a minimal mock server that responds 200 on /health.
async fn start_healthy_mock_server() -> (String, tokio::task::JoinHandle<()>) {
    use axum::{routing::get, Router as AxumRouter};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = AxumRouter::new().route("/health", get(|| async { "ok" }));
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    (format!("http://{}", addr), handle)
}

#[tokio::test]
async fn test_wait_for_healthy_workers_all_healthy() {
    let (url, _handle) = start_healthy_mock_server().await;
    let result = Router::wait_for_healthy_workers(&[url], 5, 1, None).await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn test_wait_for_healthy_workers_preserves_host_after_userinfo() {
    let (url, server) = start_healthy_mock_server().await;
    let url = url.replacen("http://", "http://@", 1);
    Router::wait_for_healthy_workers(&[url], 5, 1, None)
        .await
        .unwrap();
    server.abort();
}

#[tokio::test]
async fn test_wait_for_healthy_workers_partial_health() {
    // One healthy server + one unreachable URL.
    // The new behaviour succeeds when at least one host is healthy.
    let (healthy_url, _handle) = start_healthy_mock_server().await;
    let unreachable_url = "http://127.0.0.1:1".to_string(); // port 1 is unreachable

    let result =
        Router::wait_for_healthy_workers(&[healthy_url, unreachable_url], 5, 1, None).await;
    assert!(result.is_ok());
}

/// Helper: start a mock server that returns 503 on /health for a given
/// duration, then switches to 200. Simulates a worker with a slow startup.
async fn start_delayed_healthy_mock_server(
    delay: std::time::Duration,
) -> (String, tokio::task::JoinHandle<()>) {
    use axum::{extract::State, http::StatusCode, routing::get, Router as AxumRouter};
    use std::sync::Arc;
    use tokio::net::TcpListener;

    // Start the delay on the first health request, not when the task is
    // spawned. Under a loaded test runner, spawn-to-request scheduling can
    // otherwise exceed the delay and make the first assertion flaky.
    let first_request = Arc::new(std::sync::OnceLock::<std::time::Instant>::new());
    let ready_after = Arc::new(delay);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let app = AxumRouter::new()
        .route(
            "/health",
            get(
                move |State((first_request, ready_after)): State<(
                    Arc<std::sync::OnceLock<std::time::Instant>>,
                    Arc<std::time::Duration>,
                )>| async move {
                    let start = first_request.get_or_init(std::time::Instant::now);
                    if start.elapsed() >= *ready_after {
                        StatusCode::OK
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                },
            ),
        )
        .with_state((first_request, ready_after));

    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    (format!("http://{}", addr), handle)
}

#[tokio::test]
async fn test_wait_for_healthy_workers_dp_aware_dedup() {
    // DP-aware URLs like http://host:port@0, @1, @2 should be deduplicated
    // to a single /health check on http://host:port.
    let (base_url, _handle) = start_healthy_mock_server().await;
    let dp_urls: Vec<String> = (0..4)
        .map(|rank| format!("{}@{}", base_url, rank))
        .collect();

    let result = Router::wait_for_healthy_workers(&dp_urls, 5, 1, None).await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn test_delayed_worker_becomes_routable_via_health_checker() {
    use crate::core::{BasicWorker, HealthConfig, WorkerRegistry, WorkerType};
    use std::sync::Arc;

    // Two workers: one immediately healthy, one delayed (503 for 2s, then 200).
    let (healthy_url, _h1) = start_healthy_mock_server().await;
    let (delayed_url, _h2) =
        start_delayed_healthy_mock_server(std::time::Duration::from_secs(2)).await;

    // Verify the delayed worker is genuinely unhealthy right now.
    let client = reqwest::Client::new();
    let resp = client
        .get(format!("{}/health", delayed_url))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 503);

    // ── Step 1: wait_for_healthy_workers (mirrors PdRouterBase::new startup) ──
    // This succeeds because the healthy worker responds immediately,
    // even though the delayed worker is still returning 503.
    let result =
        Router::wait_for_healthy_workers(&[healthy_url.clone(), delayed_url.clone()], 10, 1, None)
            .await;
    assert!(
        result.is_ok(),
        "Startup should succeed with at least one healthy worker"
    );

    // ── Step 2: register workers in the registry (mirrors PdRouterBase::new) ──
    let registry = Arc::new(WorkerRegistry::new());

    let healthy_worker = Arc::new(
        BasicWorker::new(healthy_url, WorkerType::Decode).with_health_config(HealthConfig {
            timeout_secs: 2,
            check_interval_secs: 1,
            endpoint: "/health".to_string(),
            failure_threshold: 3,
            success_threshold: 1,
        }),
    );
    registry.register(healthy_worker);

    let delayed_worker = Arc::new(
        BasicWorker::new(delayed_url, WorkerType::Decode).with_health_config(HealthConfig {
            timeout_secs: 2,
            check_interval_secs: 1,
            endpoint: "/health".to_string(),
            failure_threshold: 3,
            success_threshold: 1,
        }),
    );
    delayed_worker.set_healthy(false); // starts unhealthy
    registry.register(delayed_worker.clone());

    // Only the immediately-healthy worker should be available for routing.
    let healthy = registry.get_workers_filtered(None, None, None, true);
    assert_eq!(
        healthy.len(),
        1,
        "Only 1 worker should be healthy initially, got {}",
        healthy.len()
    );

    // ── Step 3: start background health checker (mirrors PdRouterBase::new) ──
    let revision_before_recovery = registry.revision();
    let health_checker = registry.start_health_checker(1);

    // ── Step 4: wait for delayed worker to recover ──
    // The mock server switches to 200 at t≈2s. With a 1s check interval
    // and success_threshold=1, the worker should be healthy by t≈3-4s.
    tokio::time::sleep(std::time::Duration::from_secs(4)).await;

    // Both workers should now be available for routing.
    let healthy = registry.get_workers_filtered(None, None, None, true);
    assert_eq!(
        healthy.len(),
        2,
        "Both workers should be healthy after recovery, got {}",
        healthy.len()
    );
    assert!(
        delayed_worker.is_healthy(),
        "Delayed worker should have transitioned to healthy via health checker"
    );
    assert!(registry.revision() > revision_before_recovery);

    health_checker.shutdown().await;
}
#[tokio::test]
async fn streaming_response_pulls_from_the_worker_only_as_the_client_reads() {
    use axum::routing::post;
    use std::sync::atomic::AtomicUsize;

    const CHUNK_BYTES: usize = 8 * 1024;
    const CHUNKS: usize = 8192;

    let produced = Arc::new(AtomicUsize::new(0));
    let counter = produced.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let counter = counter.clone();
            async move {
                let stream = futures_util::stream::iter(0..CHUNKS).map(move |_| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, std::io::Error>(bytes::Bytes::from(vec![b'a'; CHUNK_BYTES]))
                });
                Response::new(Body::from_stream(stream))
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker);
    router.policy_registry = Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Default::default(),
    }));
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}], "stream": true,
    }))
    .unwrap();

    let response = router
        .route_typed_request(None, &request, "/v1/chat/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    // Hold the response without reading a single byte of the body.
    //
    // The bar is "production stopped", not an absolute byte count. Loopback
    // TCP buffers absorb whatever the host's sysctls allow (12-16 MiB per
    // direction on some machines, ~1 MiB on others) before the queue becomes
    // the only thing left, so an absolute threshold here would measure the
    // kernel configuration instead of this bound. Waiting for a plateau and
    // then requiring that the plateau is short of the whole response keeps the
    // check meaningful on both: an unbounded hand-off drains all of it.
    let mut last = produced.load(Ordering::Relaxed);
    let mut stable = 0;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while stable < 5 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let now = produced.load(Ordering::Relaxed);
        stable = if now == last { stable + 1 } else { 0 };
        last = now;
    }
    assert!(last > 0, "the response never started streaming");
    assert_eq!(
        stable, 5,
        "the router was still pulling from the worker while the client read nothing"
    );
    assert!(
        last < CHUNKS,
        "the router pulled all {} chunks of a {} byte response while the client read nothing",
        CHUNKS,
        CHUNKS * CHUNK_BYTES
    );

    // Reading the body still yields every byte the worker produced.
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(body.len(), CHUNKS * CHUNK_BYTES);
    assert!(body.iter().all(|byte| *byte == b'a'));
    server.abort();
}

/// A worker that hands over exactly one frame per queue slot and only then
/// fails its stream, so the forwarder reaches the error arm with every slot
/// occupied.
///
/// `reached` fires when the forwarder polls the failing chunk, which it can
/// only do after every data hand-off that does not need a reader has
/// completed. `release` keeps the failure back until the test asks for it,
/// so the error always lands on a full queue.
struct FailingStreamWorker {
    url: String,
    worker: Arc<dyn Worker>,
    reached: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    server: tokio::task::JoinHandle<()>,
}

/// One frame per queue slot. Frames are kept small on purpose: a large
/// frame can be split across reads and would fill the queue before the
/// error is reached, turning these tests into plain back-pressure checks.
const FAILING_STREAM_CHUNK_BYTES: usize = 64;

async fn spawn_worker_that_fails_on_a_full_queue() -> FailingStreamWorker {
    use axum::routing::post;

    const CHUNKS: usize = SSE_FORWARD_QUEUE_CHUNKS;

    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let (handler_reached, handler_release) = (reached.clone(), release.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular));
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let reached = handler_reached.clone();
            let release = handler_release.clone();
            async move {
                let body = futures_util::stream::iter(0..CHUNKS)
                    .map(|_| {
                        Ok::<_, std::io::Error>(bytes::Bytes::from(vec![
                            b'a';
                            FAILING_STREAM_CHUNK_BYTES
                        ]))
                    })
                    .chain(futures_util::stream::once(async move {
                        reached.notify_one();
                        release.notified().await;
                        Err(std::io::Error::other("backend died mid-stream"))
                    }));
                Response::new(Body::from_stream(body))
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    FailingStreamWorker {
        url,
        worker,
        reached,
        release,
        server,
    }
}

/// Dispatches one streaming request at `worker` and returns the response
/// with the body still unread.
async fn stalled_stream_response(worker: &FailingStreamWorker) -> Response {
    let router = create_test_regular_router();

    // Admission: the dispatch owns a guard on the worker, and this path
    // releases it when the forwarding task ends — not when the body is
    // dropped, so keep the body alive through the cleanup check.
    worker.worker.increment_load();
    let response = router
        .send_typed_request(
            &serde_json::json!({"model": "test", "messages": [], "stream": true}),
            TypedDispatch {
                headers: None,
                route: "/v1/chat/completions",
                worker_url: &worker.url,
                is_stream: true,
                worker_key_overrides_auth: false,
                completion: None,
                load: RequestLoadGuard::new(Some(worker.worker.clone()), None),
                prepared: None,
                history: None,
                request_body: None,
                traffic: None,
                outcome: &mut None,
            },
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        worker.worker.load(),
        1,
        "the request was never accounted for"
    );
    response
}

/// A worker that fails mid-stream must not keep the request accounted for
/// just because the client stopped reading.
#[tokio::test]
async fn worker_error_with_a_stalled_client_reaches_the_client() {
    let worker = spawn_worker_that_fails_on_a_full_queue().await;
    let response = stalled_stream_response(&worker).await;

    tokio::time::timeout(Duration::from_secs(10), worker.reached.notified())
        .await
        .expect("the forwarder never reached the failing chunk");
    // The client has read nothing and the queue is full. Release the failure
    // and wait for the forwarder to finish before touching the body: reading
    // first would free slots, and an implementation that drops the error on a
    // full queue would then deliver it through the freed slot and pass.
    assert_eq!(
        worker.worker.load(),
        1,
        "the live producer must hold worker load"
    );
    worker.release.notify_one();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while worker.worker.load() != 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        worker.worker.load(),
        0,
        "the forwarder never finished after the worker failed"
    );

    let mut frames = response.into_body().into_data_stream();
    let mut delivered = 0;
    let terminal = loop {
        match tokio::time::timeout(Duration::from_secs(5), frames.next()).await {
            Ok(Some(Ok(_))) => delivered += 1,
            Ok(Some(Err(error))) => break Some(error.to_string()),
            Ok(None) => break None,
            Err(_) => panic!("the body neither produced a frame nor ended"),
        }
    };

    assert_eq!(
        delivered, SSE_FORWARD_QUEUE_CHUNKS,
        "queued frames were lost"
    );
    let error = terminal.expect("the body ended cleanly after the worker failed mid-stream");
    // reqwest wraps the worker's own message ("error decoding response
    // body"), so what is asserted here is the forwarder's error, not the
    // text the mock backend returned.
    assert!(
        error.contains("Stream error"),
        "the body ended with something other than the forwarder's error: {error}"
    );

    worker.server.abort();
}

/// A full queue starts a timer for the pending hand-off. Expiry releases
/// worker load even though the forwarder cannot poll the upstream body.
#[tokio::test]
async fn stalled_client_is_cut_off_at_the_hand_off_timeout() {
    assert_stalled_client_is_cut_off(false).await;
}

#[tokio::test]
async fn transparent_stalled_client_releases_worker_at_the_hand_off_timeout() {
    assert_stalled_client_is_cut_off(true).await;
}

async fn assert_stalled_client_is_cut_off(transparent: bool) {
    use axum::routing::post;

    const CHUNKS: usize = SSE_FORWARD_QUEUE_CHUNKS * 2;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular));
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            // More frames than the queue holds, then a body that stays open
            // long past the deadline without producing anything.
            let body = futures_util::stream::iter(0..CHUNKS)
                .map(|_| {
                    Ok::<_, std::io::Error>(bytes::Bytes::from(vec![
                        b'a';
                        FAILING_STREAM_CHUNK_BYTES
                    ]))
                })
                .chain(futures_util::stream::once(async {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    Ok(bytes::Bytes::from_static(b"\n\n"))
                }));
            Response::new(Body::from_stream(body))
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut router = create_test_regular_router();
    router.client = Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    router.sse_forward_stall_timeout = Duration::from_secs(1);

    let response = if transparent {
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
            ProgramSchedulerConfig::default(),
        )));
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(worker.clone());
        router.policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            },
        ));
        router
                .route_transparent(
                    None,
                    "/v1/chat/completions",
                    &Method::POST,
                    serde_json::json!({"model": "test", "messages": [], "stream": true,
                        "vllm_xargs": {"agentic_context": {"program_id": "stalled", "expected_resume": true}}}),
                )
                .await
    } else {
        worker.increment_load();
        router
            .send_typed_request(
                &serde_json::json!({"model": "test", "messages": [], "stream": true}),
                TypedDispatch {
                    headers: None,
                    route: "/v1/chat/completions",
                    worker_url: &url,
                    is_stream: true,
                    worker_key_overrides_auth: false,
                    completion: None,
                    load: RequestLoadGuard::new(Some(worker.clone()), None),
                    prepared: None,
                    history: None,
                    request_body: None,
                    traffic: None,
                    outcome: &mut None,
                },
                None,
            )
            .await
    };
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(worker.load(), 1, "the request was never accounted for");

    // Keep the body unread while waiting for the producer to release load.
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.load() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the stalled producer did not release its load");
    assert_eq!(
        worker.load(),
        0,
        "a client that never reads kept the worker counted past the hand-off timeout"
    );

    // The body still reports the failure instead of ending cleanly.
    let mut frames = response.into_body().into_data_stream();
    let mut delivered = 0;
    let terminal = loop {
        match tokio::time::timeout(Duration::from_secs(5), frames.next()).await {
            Ok(Some(Ok(_))) => delivered += 1,
            Ok(Some(Err(error))) => break Some(error.to_string()),
            Ok(None) => break None,
            Err(_) => panic!("the body neither produced a frame nor ended"),
        }
    };
    assert_eq!(
        delivered, SSE_FORWARD_QUEUE_CHUNKS,
        "the frames the queue already held were lost"
    );
    let error = terminal.expect("the body ended cleanly after the hand-off timeout");
    assert!(
        error.contains("hand-off timeout"),
        "the body ended with something other than the hand-off timeout error: {error}"
    );

    server.abort();
}

#[tokio::test]
async fn missing_http_usage_stops_injection_and_optional_preparation() {
    check_missing_http_usage(true).await;
}

#[tokio::test]
async fn incomplete_http_sse_does_not_disable_usage_injection() {
    check_missing_http_usage(false).await;
}

#[tokio::test]
async fn incomplete_transparent_openai_sse_does_not_disable_verification() {
    let mut fixture = completion_response_fixture().await;
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
    Arc::get_mut(&mut fixture.router).unwrap().program_scheduler = Some(scheduler.clone());
    let request = serde_json::json!({
        "model": "m", "prompt": [1, 2, 3], "add_special_tokens": false,
        "stream": true, "stream_options": {"include_usage": true},
        "vllm_xargs": {"agentic_context": {"program_id": "p", "expected_resume": false}}
    });
    let delta = "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n";
    let completed = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3}}\n\ndata: [DONE]\n\n";
    for sse in [delta, delta, delta, completed] {
        fixture
            .responses
            .send(Response::new(Body::from(sse)))
            .unwrap();
        let response = fixture
            .router
            .route_transparent(None, "/v1/completions", &Method::POST, request.clone())
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let response_body = to_bytes(response.into_body(), 10_000).await.unwrap();
        assert_eq!(response_body.as_ref(), sse.as_bytes());
    }
    let diagnostic = scheduler.diagnostics();
    assert!(diagnostic.usage_unavailable_model_pools.is_empty());
    assert_eq!(diagnostic.verified_token_fingerprints, 1);
}

async fn check_missing_http_usage(complete: bool) {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let capture = captured.clone();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |Json(body): Json<serde_json::Value>| {
            capture.lock().push(body);
            async move {
                let delta = concat!(
                    "data: ",
                    r#"{"choices":[{"delta":{"content":"hello"}}]}"#,
                    "\n\n"
                );
                let body = if complete {
                    format!("{delta}data: [DONE]\n\n")
                } else {
                    delta.to_owned()
                };
                Response::new(Body::from(body))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = router_pointing_at(address);
    router.frontend.pin_test_token_ids(vec![1; 10]);
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        token_count_mode: crate::program_core::TokenCountMode::Exact,
        exact_text_endpoints: vec!["/v1/chat/completions".into()],
        ..Default::default()
    })));
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({"model":"m",
        "messages":[{"role":"user","content":"hello"}], "stream":true,
        "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
    }))
    .unwrap();
    for _ in 0..5 {
        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
        assert_eq!(bytes.ends_with(b"data: [DONE]\n\n"), complete);
    }
    let injected: Vec<_> = captured
        .lock()
        .iter()
        .map(|body| {
            body.pointer("/stream_options/include_usage")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        })
        .collect();
    assert_eq!(
        injected,
        if complete {
            [true, true, true, false, false]
        } else {
            [true; 5]
        }
    );
    let diagnostic = router.program_scheduler.as_ref().unwrap().diagnostics();
    assert_eq!(
        diagnostic.usage_unavailable_model_pools.len(),
        if complete { 1 } else { 0 }
    );
    assert_eq!(diagnostic.verified_token_fingerprints, 0);
    server.abort();
}

#[tokio::test]
async fn failed_http_token_preparation_does_not_inject_or_filter_usage() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let capture = captured.clone();
    let sse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10}}\n\ndata: [DONE]\n\n";
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |Json(body): Json<serde_json::Value>| {
            capture.lock().push(body);
            async move {
                Response::builder()
                    .header(CONTENT_LENGTH, sse.len())
                    .body(Body::from(sse))
                    .unwrap()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut router = router_pointing_at(address);
    router.frontend.pin_test_token_ids(vec![1; 10]);
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        exact_text_endpoints: vec!["/v1/chat/completions".into()],
        ..Default::default()
    })));
    // Count preparation rejects this truncation option; the HTTP proxy
    // still forwards it to the Engine without needing a tokenizer asset.
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"m", "messages":[{"role":"user","content":"hello"}],
        "stream":true, "truncate_prompt_tokens":-1,
        "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
    }))
    .unwrap();
    for _ in 0..4 {
        let response = router
            .route_typed_request(None, &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CONTENT_LENGTH], sse.len().to_string());
        let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
        assert_eq!(bytes.as_ref(), sse.as_bytes());
    }
    for body in captured.lock().iter() {
        assert!(body.pointer("/stream_options/include_usage").is_none());
        assert_eq!(body["truncate_prompt_tokens"], -1);
    }
    server.abort();
}

/// Helper: start a server that accepts connections and never answers.
/// Also returns the number of connections it has accepted.
async fn start_silent_mock_server() -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    tokio::task::JoinHandle<()>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let accepted = Arc::new(AtomicUsize::new(0));
    let counter = accepted.clone();
    let handle = tokio::spawn(async move {
        let mut connections = Vec::new();
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            counter.fetch_add(1, Ordering::SeqCst);
            connections.push(stream);
        }
    });
    (format!("http://{}", addr), accepted, handle)
}

/// Helper: build a regular router over `worker_urls`.
async fn start_router(
    config: crate::config::RouterConfig,
    worker_urls: Vec<String>,
) -> (Router, Arc<crate::server::AppContext>) {
    let ctx =
        Arc::new(crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap());
    let router = Router::new(worker_urls, &ctx).await.unwrap();
    (router, ctx)
}

/// Run the startup wait, add_worker, the periodic check and
/// send_health_check against workers that accept only `api_key`.
async fn assert_health_checks_pass(api_key: Option<&str>, dp_size: usize) {
    use crate::config::RouterConfig;

    let (startup_url, startup_server, _) = start_admin_auth_mock_server(api_key).await;
    let (added_url, added_server, _) = start_admin_auth_mock_server(api_key).await;
    let config = RouterConfig {
        api_key: api_key.map(str::to_owned),
        intra_node_data_parallel_size: dp_size,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let (router, ctx) = start_router(config, vec![startup_url.clone()]).await;
    router.add_worker(&added_url).await.unwrap();

    for base_url in [&startup_url, &added_url] {
        for rank in 0..dp_size {
            let url = if dp_size > 1 {
                format!("{base_url}@{rank}")
            } else {
                base_url.clone()
            };
            let worker = ctx
                .worker_registry
                .get_by_url(&url)
                .unwrap_or_else(|| panic!("{url} is not registered"));
            worker.check_health_async().await.unwrap();
            let response = router.send_health_check(worker.url()).await;
            assert_eq!(response.status(), StatusCode::OK);
        }
    }

    startup_server.abort();
    added_server.abort();
}

#[tokio::test]
async fn test_health_checks_send_api_key() {
    assert_health_checks_pass(Some("worker-key"), 1).await;
}

#[tokio::test]
async fn test_health_checks_send_no_authorization_without_api_key() {
    assert_health_checks_pass(None, 1).await;
}

#[tokio::test]
async fn test_health_checks_send_api_key_dp_aware() {
    assert_health_checks_pass(Some("worker-key"), 2).await;
}

#[tokio::test]
async fn test_wait_for_healthy_workers_reports_rejected_api_key() {
    use crate::config::RouterConfig;

    let (url, server, _) = start_admin_auth_mock_server(Some("worker-key")).await;

    let error =
        Router::wait_for_healthy_workers(std::slice::from_ref(&url), 5, 1, Some("other-key"))
            .await
            .unwrap_err();
    assert!(error.contains("401"), "{error}");

    // add_worker reports the rejected key the same way.
    let config = RouterConfig {
        api_key: Some("other-key".to_string()),
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let (router, _ctx) = start_router(config, vec![]).await;
    let error = router.add_worker(&url).await.unwrap_err();
    assert!(error.contains("401"), "{error}");

    // So does the periodic check.
    let worker = BasicWorker::new(url, WorkerType::Regular)
        .with_worker_api_key(Some(Arc::from("other-key")));
    let error = worker.check_health_async().await.unwrap_err().to_string();
    assert!(error.contains("401"), "{error}");

    server.abort();
}

async fn assert_admin_requests_use_api_key(api_key: Option<&str>, dp_size: usize) {
    use crate::config::RouterConfig;

    let (url, server, requests) = start_admin_auth_mock_server(api_key).await;
    let config = RouterConfig {
        api_key: api_key.map(str::to_owned),
        intra_node_data_parallel_size: dp_size,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let (router, _ctx) = start_router(config, vec![url.clone()]).await;

    let flush = router.flush_cache().await;
    assert_eq!(flush.status(), StatusCode::OK, "flush_cache");
    assert_eq!(
        requests
            .borrow()
            .iter()
            .filter(|(path, _)| path == "/flush_cache")
            .count(),
        1
    );

    let loads = router.get_worker_loads().await;
    assert_eq!(loads.status(), StatusCode::OK, "get_loads");
    let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let workers = payload["workers"].as_array().unwrap();
    assert_eq!(workers.len(), dp_size);
    assert!(
        workers.iter().all(|worker| worker["load"] == 7),
        "{payload}"
    );
    assert_eq!(
        Router::get_worker_load_static(&Client::new(), &url, api_key).await,
        Some(7)
    );

    server.abort();
}

#[tokio::test]
async fn test_flush_cache_and_get_load_send_api_key() {
    assert_admin_requests_use_api_key(Some("worker-key"), 2).await;
}

#[tokio::test]
async fn test_flush_cache_and_get_load_send_no_authorization_without_api_key() {
    assert_admin_requests_use_api_key(None, 1).await;
}

#[tokio::test]
async fn test_get_load_normalizes_trailing_slash() {
    use crate::config::RouterConfig;

    let (url, server, requests) = start_admin_auth_mock_server(Some("worker-key")).await;
    let config = RouterConfig {
        api_key: Some("worker-key".to_string()),
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let (router, ctx) = start_router(config, vec![]).await;
    ctx.worker_registry.register(Arc::new(
        BasicWorker::new(format!("{url}/"), WorkerType::Regular)
            .with_worker_api_key(Some(Arc::from("worker-key"))),
    ));
    let load_probes = || {
        requests
            .borrow()
            .iter()
            .filter(|(path, _)| path == "/load")
            .cloned()
            .collect::<Vec<_>>()
    };

    // The background monitor uses get_worker_load_static directly.
    let slash_url = format!("{url}/");
    assert_eq!(
        Router::get_worker_load_static(&Client::new(), &slash_url, Some("worker-key")).await,
        Some(7)
    );
    let loads = router.get_worker_loads().await;
    let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(payload["workers"][0]["load"], 7, "{payload}");
    assert_eq!(
        load_probes(),
        [
            ("/load".to_string(), StatusCode::OK),
            ("/load".to_string(), StatusCode::OK)
        ]
    );

    server.abort();
}

#[tokio::test]
async fn test_flush_cache_and_get_load_fail_without_matching_api_key() {
    use crate::config::RouterConfig;

    let (url, server, _) = start_admin_auth_mock_server(Some("worker-key")).await;
    let config = RouterConfig {
        api_key: Some("other-key".to_string()),
        worker_startup_timeout_secs: 1,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let (router, ctx) = start_router(config, vec![]).await;
    ctx.worker_registry.register(Arc::new(
        BasicWorker::new(url.clone(), WorkerType::Regular)
            .with_worker_api_key(Some(Arc::from("other-key"))),
    ));

    let flush = router.flush_cache().await;
    assert_eq!(flush.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let loads = router.get_worker_loads().await;
    let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(payload["workers"][0]["load"], -1, "{payload}");

    server.abort();
}

#[tokio::test]
async fn load_monitor_publishes_server_load_and_clears_it_when_probes_fail() {
    use crate::core::{BasicWorker, Worker, WorkerType};
    use crate::policies::PowerOfTwoPolicy;
    use axum::{extract::State, routing::get, Router as AxumRouter};
    use std::sync::RwLock;

    type Body = Arc<RwLock<Option<&'static str>>>;
    let body: Body = Arc::new(RwLock::new(Some(r#"{"server_load":7}"#)));
    let app = AxumRouter::new()
        .route(
            "/load",
            get(|State(body): State<Body>| async move {
                match *body.read().unwrap() {
                    Some(json) => (StatusCode::OK, json),
                    None => (StatusCode::NOT_FOUND, ""),
                }
            }),
        )
        .with_state(body.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let client = reqwest::Client::new();
    let ready = client.get(format!("{url}/load")).send().await.unwrap();
    assert!(ready.status().is_success());

    let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
    let monitor = tokio::spawn(Router::monitor_worker_loads(
        vec![url.clone()],
        tx,
        1,
        policy.clone(),
        client,
        None,
        Arc::new(crate::core::WorkerRegistry::new()),
    ));

    tokio::time::timeout(Duration::from_secs(5), rx.changed())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        rx.borrow_and_update().clone(),
        HashMap::from([(url.clone(), 7)])
    );
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular)),
        Arc::new(BasicWorker::new(
            "http://other:9".to_string(),
            WorkerType::Regular,
        )),
    ];
    // Cached 7 against a local 0. The other worker wins only if update_loads ran.
    assert_eq!(policy.select_worker(&workers, None), Some(1));

    *body.write().unwrap() = None;
    tokio::time::timeout(Duration::from_secs(5), rx.changed())
        .await
        .expect("an all-error poll still publishes")
        .unwrap();
    assert!(rx.borrow_and_update().is_empty());
    for _ in 0..3 {
        workers[1].increment_load();
    }
    // Stale cached 7 would outrank a local 3. The cleared cache does not.
    assert_eq!(policy.select_worker(&workers, None), Some(0));
    monitor.abort();
}

#[tokio::test]
async fn load_monitor_omits_a_negative_server_load_beside_a_positive_one() {
    use crate::core::{BasicWorker, Worker, WorkerType};
    use crate::policies::PowerOfTwoPolicy;
    use axum::{routing::get, Router as AxumRouter};

    async fn serve(json: &'static str) -> String {
        let app = AxumRouter::new().route("/load", get(move || async move { json }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    let negative = serve(r#"{"server_load":-3}"#).await;
    let positive = serve(r#"{"server_load":4}"#).await;
    let client = reqwest::Client::new();
    let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
    let monitor = tokio::spawn(Router::monitor_worker_loads(
        vec![negative.clone(), positive.clone()],
        tx,
        1,
        policy.clone(),
        client,
        None,
        Arc::new(crate::core::WorkerRegistry::new()),
    ));

    tokio::time::timeout(Duration::from_secs(5), rx.changed())
        .await
        .unwrap()
        .unwrap();
    let published = rx.borrow_and_update().clone();
    assert_eq!(published.get(&positive), Some(&4));
    assert!(!published.contains_key(&negative));
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(BasicWorker::new(negative, WorkerType::Regular)),
        Arc::new(BasicWorker::new(positive, WorkerType::Regular)),
    ];
    workers[1].increment_load();
    // Cached -3 would make the first worker look idle. Omitting it keeps
    // the local counter, so the loaded positive reporter loses.
    assert_eq!(policy.select_worker(&workers, None), Some(0));
    monitor.abort();
}

#[tokio::test]
async fn load_monitor_does_not_double_count_router_in_flight() {
    use crate::core::{BasicWorker, Worker, WorkerRegistry, WorkerType};
    use crate::policies::PowerOfTwoPolicy;
    use axum::{routing::get, Router as AxumRouter};

    async fn serve(json: &'static str) -> String {
        let app = AxumRouter::new().route("/load", get(move || async move { json }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    let a_url = serve(r#"{"server_load":10}"#).await;
    let b_url = serve(r#"{"server_load":0}"#).await;
    let a = Arc::new(BasicWorker::new(a_url.clone(), WorkerType::Regular));
    for _ in 0..10 {
        a.increment_load();
    }
    let b = Arc::new(BasicWorker::new(b_url.clone(), WorkerType::Regular));
    for _ in 0..12 {
        b.increment_load();
    }
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(a.clone());
    registry.register(b.clone());
    let workers: Vec<Arc<dyn Worker>> = vec![a, b];
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
    let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
    let monitor = tokio::spawn(Router::monitor_worker_loads(
        vec![a_url, b_url],
        tx,
        1,
        policy.clone(),
        reqwest::Client::new(),
        None,
        registry,
    ));

    tokio::time::timeout(Duration::from_secs(5), rx.changed())
        .await
        .unwrap()
        .unwrap();
    // A=10 already in server_load. Cached+local would score 20 vs 12 and pick B.
    for _ in 0..20 {
        assert_eq!(policy.select_worker(&workers, None), Some(0));
    }
    monitor.abort();
}

#[tokio::test]
async fn test_load_poll_clears_stale_samples_after_rejected_key() {
    let (expected_key, key) = tokio::sync::watch::channel("Bearer worker-key");
    let app = axum::Router::new().route(
        "/load",
        axum::routing::get(move |headers: HeaderMap| {
            let authorized =
                headers.get("authorization").and_then(|v| v.to_str().ok()) == Some(*key.borrow());
            async move {
                if authorized {
                    Ok(Json(serde_json::json!({"server_load": 4})))
                } else {
                    Err(StatusCode::UNAUTHORIZED)
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular)),
        Arc::new(BasicWorker::new("http://peer".into(), WorkerType::Regular)),
    ];
    // A positive report plus the local load favors the peer before the
    // failed poll. Local in-flight counts favor the first worker afterward.
    workers[0].increment_load();
    workers[1].increment_load();
    workers[1].increment_load();
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(crate::policies::PowerOfTwoPolicy::new());
    let (tx, mut monitored) = tokio::sync::watch::channel(HashMap::new());
    let monitor = tokio::spawn(Router::monitor_worker_loads(
        vec![url.clone()],
        tx,
        1,
        policy.clone(),
        Client::new(),
        Some("worker-key".into()),
        Arc::new(crate::core::WorkerRegistry::new()),
    ));

    tokio::time::timeout(Duration::from_secs(3), monitored.changed())
        .await
        .expect("successful poll must publish the worker's load")
        .unwrap();
    assert_eq!(*monitored.borrow(), HashMap::from([(url, 4)]));
    assert_eq!(policy.select_worker(&workers, None), Some(1));

    expected_key.send("Bearer rotated-key").unwrap();
    drop(
        tokio::time::timeout(
            Duration::from_secs(3),
            monitored.wait_for(HashMap::is_empty),
        )
        .await
        .expect("failed poll must publish an empty map")
        .unwrap(),
    );
    assert_eq!(policy.select_worker(&workers, None), Some(0));

    monitor.abort();
    server.abort();
}

#[tokio::test]
async fn usage_filter_preserves_stream_framing_across_token_modes() {
    use crate::program_core::TokenCountMode;
    for mode in [
        None,
        Some(TokenCountMode::Estimated),
        Some(TokenCountMode::Shadow),
        Some(TokenCountMode::Exact),
    ] {
        for (identified, client_usage) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let captured = Arc::new(Mutex::new(None::<serde_json::Value>));
            let capture = captured.clone();
            let app = axum::Router::new().route(
                    "/v1/chat/completions",
                    axum::routing::post(move |Json(body): Json<serde_json::Value>| {
                        let capture = capture.clone();
                        async move {
                            let include = body.pointer("/stream_options/include_usage")
                                .and_then(serde_json::Value::as_bool) == Some(true);
                            *capture.lock() = Some(body);
                            let mut sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n".to_string();
                            if include {
                                sse.push_str("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\n");
                            }
                            sse.push_str("data: [DONE]\n\n");
                            Response::builder()
                                .header(CONTENT_TYPE, "text/event-stream")
                                .header(CONTENT_LENGTH, sse.len())
                                .body(Body::from(sse)).unwrap()
                        }
                    }),
                );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut router = router_pointing_at(address);
            router.frontend.pin_test_token_ids(vec![1; 10]);
            router.program_scheduler = mode.map(|token_count_mode| {
                Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode,
                    token_count_verification_settlements: 0,
                    exact_text_endpoints: vec!["/v1/chat/completions".into()],
                    ..Default::default()
                }))
            });
            let mut body = serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}],"stream":true});
            if identified {
                body["vllm_xargs"] = serde_json::json!({"agentic_context":{"program_id":"p","expected_resume":false}});
            }
            if client_usage {
                body["stream_options"] = serde_json::json!({"include_usage":true});
            }
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let response = router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let declared = response
                .headers()
                .get(CONTENT_LENGTH)
                .map(|value| value.to_str().unwrap().parse::<usize>().unwrap());
            let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
            let inject =
                identified && !client_usage && mode.is_some_and(|mode| mode.uses_prepared_facts());
            assert_eq!(
                captured
                    .lock()
                    .as_ref()
                    .unwrap()
                    .pointer("/stream_options/include_usage")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true),
                client_usage || inject
            );
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains("hello"));
            assert!(text.ends_with("data: [DONE]\n\n"));
            assert_eq!(text.contains("\"usage\""), client_usage);
            // A changed body must not advertise the upstream byte count;
            // ordinary streams and explicitly requested usage stay intact.
            assert_eq!(
                declared,
                if inject { None } else { Some(bytes.len()) },
                "mode={mode:?}, identity={identified}, client_usage={client_usage}"
            );
            server.abort();
        }
    }
}

#[tokio::test]
async fn cold_program_admission_counts_http_token_ids_without_training_on_the_label() {
    use crate::program_core::{TokenFactFallback, TokenFactSource};

    let mut router = router_pointing_at("127.0.0.1:15002".parse().unwrap());
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        capacity_first_binding: true,
        token_count_verification_settlements: 1,
        ..Default::default()
    }));
    router.program_scheduler = Some(scheduler.clone());
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "prompt": vec![1; 48_640],
        "add_special_tokens": false,
        "truncate_prompt_tokens": 42_000,
        "vllm_xargs": {"agentic_context": {"program_id": "p", "expected_resume": false}}
    }))
    .unwrap();
    let endpoint = "/v1/completions";
    let pool = router.resolved_program_model_pool(None);
    let prepared = router.prepared_token_facts(
        request.exact_input_token_count(),
        None,
        None,
        &pool.scheduler_key,
        endpoint,
    );
    let arrival = ProgramArrival {
        model_pool: &pool,
        grpc_tokens: None,
        identity: ProgramIdentityLookup::ResolveOnAdmission,
        tokens: ProgramTokenEvidence {
            prepared,
            observable: true,
        },
    };
    let completion = router
        .acquire_program_completion(None, &request, None, endpoint, &arrival)
        .await
        .unwrap()
        .unwrap();
    let context = completion.dispatch().context_facts();
    assert_eq!(context.tokens(), 42_000);
    assert_eq!(context.source(), TokenFactSource::Estimated);
    assert_eq!(context.shadow_tokens(), Some(42_000));
    assert_eq!(
        context.fallback(),
        Some(TokenFactFallback::FingerprintUnverified)
    );
    assert_eq!(scheduler.diagnostics().verified_token_fingerprints, 0);
    completion.observe_json(br#"{"usage":{"prompt_tokens":42000,"completion_tokens":1}}"#);
    completion.finish(true);
    assert_eq!(scheduler.diagnostics().verified_token_fingerprints, 1);
    assert!(router.program_token_estimator.diagnostics().is_empty());
}

#[tokio::test]
async fn cold_program_admission_counts_grpc_token_ids_after_truncation() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut router = create_test_grpc_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(Arc::new(BasicWorker::new(
        format!("grpc://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    )));
    router.pin_test_token_ids(vec![9]);
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        capacity_first_binding: true,
        ..Default::default()
    }));
    router.program_scheduler = Some(scheduler.clone());
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3",
        "prompt": vec![1; 48_640],
        "truncate_prompt_tokens": 42_000,
        "vllm_xargs": {"agentic_context": {"program_id": "p", "expected_resume": false}}
    }))
    .unwrap();
    // Hold the Engine response so we inspect the first admission before usage.
    let dispatch = router.route_typed_request(None, &request, "/v1/completions", None);
    tokio::pin!(dispatch);
    let _connection = tokio::select! {
        result = listener.accept() => result.unwrap(),
        response = &mut dispatch => {
            panic!("unexpected response before dispatch: {:?}", response.status())
        }
        _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("dispatch timed out"),
    };
    let diagnostic = scheduler.diagnostics();
    assert_eq!(diagnostic.verified_token_fingerprints, 0);
    let program = &diagnostic.ranks[0].programs[0];
    assert_eq!(program.context_tokens, 42_000);
    assert_eq!(program.context_token_source, "estimated");
    assert_eq!(program.shadow_context_tokens, Some(42_000));
}

#[tokio::test]
async fn grpc_token_verification_uses_only_engine_prompt_info() {
    use crate::program_core::{
        ArrivalTokenFacts, TokenCountMode, TokenFacts, TokenizerFingerprint,
    };
    for prompt_info in [None, Some(10), Some(12)] {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            token_count_mode: TokenCountMode::Exact,
            ..Default::default()
        }));
        let fp = TokenizerFingerprint::from_parts(&["prompt-info"]);
        let arrival = ArrivalTokenFacts::new(100, Some(TokenFacts::prepared_token_ids(10, fp)));
        let context = scheduler.resolve_arrival_tokens("model-a", arrival);
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"p","expected_resume":true
            }}})),
            Some("model-a"),
        )
        .unwrap()
        .unwrap();
        let target = crate::program_core::ProgramTarget {
            id: "rank-0".into(),
            base_url: "grpc://worker".into(),
            dp_rank: None,
        };
        let dispatch = scheduler
            .acquire(identity, context, &[target], None)
            .await
            .unwrap();
        let completion = program_completion(&scheduler, dispatch);
        completion.engine_observer().record_usage(EngineUsage {
            prompt_tokens: prompt_info,
            completion_tokens: 1,
        });
        // The gRPC producer fills wire usage with prepared IDs when the
        // Engine omitted prompt_info. That fallback is client-visible but
        // must never become independent verification evidence.
        let wire = format!("data: {{\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":1}}}}\n\ndata: [DONE]\n\n",prompt_info.unwrap_or(10));
        let response = Response::new(Body::from(wire.clone()));
        let response = settle_grpc_response(response, true, completion);
        let bytes = to_bytes(response.into_body(), 10000).await.unwrap();
        assert_eq!(bytes.as_ref(), wire.as_bytes());
        let diagnostic = scheduler.diagnostics();
        assert_eq!(
            diagnostic.verified_token_fingerprints,
            usize::from(prompt_info == Some(10))
        );
        assert_eq!(
            diagnostic.revoked_token_fingerprints,
            usize::from(prompt_info == Some(12))
        );
        assert_eq!(
            scheduler
                .resolve_arrival_tokens("model-a", arrival)
                .source()
                .is_prepared(),
            prompt_info == Some(10)
        );
    }
}

#[tokio::test]
async fn exact_counts_leave_http_kv_inputs_on_engine_preparation() {
    use crate::program_core::TokenCountMode;
    for mode in [
        TokenCountMode::Estimated,
        TokenCountMode::Shadow,
        TokenCountMode::Exact,
    ] {
        for identified in [false, true] {
            let ids = vec![1, 2, 3, 4, 5, 6];
            let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
            fixture.router.frontend.pin_test_token_ids(vec![9; 100]);
            fixture.router.program_scheduler =
                Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode: mode,
                    token_count_verification_settlements: 0,
                    exact_text_endpoints: vec!["/v1/chat/completions".into()],
                    ..Default::default()
                })));
            let mut body =
                serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}]});
            if identified {
                body["vllm_xargs"] = serde_json::json!({"agentic_context":{"program_id":"p","expected_resume":false}});
            }
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let response = fixture
                .router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), 10000).await.unwrap();
            assert!(
                fixture
                    .calls
                    .lock()
                    .iter()
                    .any(|(_, path, _)| path.ends_with("/render")),
                "{mode:?}: skipped Engine input preparation"
            );
            let loads = fixture.loads.lock();
            assert_eq!(loads.len(), 1);
            assert!(
                loads[0].1.active_prefill_tokens <= 6,
                "{mode:?}: Router-only 100 IDs leaked into KV routing: {:?}",
                loads[0]
            );
        }
    }
}

#[tokio::test]
async fn exact_counting_preserves_dp_and_public_headers() {
    use crate::program_core::TokenCountMode;
    for mode in [
        None,
        Some(TokenCountMode::Estimated),
        Some(TokenCountMode::Shadow),
        Some(TokenCountMode::Exact),
    ] {
        let (address, server) = spawn_header_echo_backend().await;
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        router.worker_registry.register(Arc::new(BasicWorker::new(
            format!("http://{address}@1"),
            WorkerType::Regular,
        )));
        router.intra_node_data_parallel_size = 2;
        router.frontend.pin_test_token_ids(vec![1; 10]);
        router.program_scheduler = mode.map(|token_count_mode| {
            Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                token_count_mode,
                token_count_verification_settlements: 0,
                exact_text_endpoints: vec!["/v1/chat/completions".into()],
                ..Default::default()
            }))
        });
        let request:ChatCompletionRequest=serde_json::from_value(serde_json::json!({"model":"m","messages":[{"role":"user","content":"hello"}],"vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}})).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test-token".parse().unwrap());
        headers.insert("x-public", "keep".parse().unwrap());
        let response = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 10000).await.unwrap();
        let echoed: HashMap<String, Vec<String>> = serde_json::from_slice(&body).unwrap();
        assert_eq!(echoed["x-data-parallel-rank"], vec!["1"]);
        assert_eq!(echoed["authorization"], vec!["Bearer test-token"]);
        assert_eq!(echoed["x-public"], vec!["keep"]);
        server.abort();
    }
}
#[tokio::test]
async fn usage_injection_preserves_raw_completion_options() {
    for exact in [false, true] {
        let mut fixture = completion_response_fixture().await;
        if exact {
            Arc::get_mut(&mut fixture.router).unwrap().program_scheduler =
                Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode: crate::program_core::TokenCountMode::Exact,
                    ..Default::default()
                })));
        }
        let raw = bytes::Bytes::from_static(
            br#"{
                "model":"m", "prompt":[1,2,3], "add_special_tokens":false,
                "stream":true, "max_tokens":null,
                "stream_options":{"include_usage":false,"continuous_usage_stats":true},
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
            }"#,
        );
        let request: CompletionRequest = serde_json::from_slice(&raw).unwrap();
        fixture
            .responses
            .send(Response::new(Body::from("data: [DONE]\n\n")))
            .unwrap();
        let response = fixture
            .router
            .route_completion_raw(None, Arc::new(request), raw, None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), 10_000).await.unwrap();
        let received = fixture.requests.recv().await.unwrap();
        let wire: serde_json::Value = serde_json::from_slice(&received).unwrap();
        assert_eq!(
            wire.pointer("/stream_options/continuous_usage_stats"),
            Some(&serde_json::json!(!exact)),
            "exact={exact}: injected usage must disable continuous statistics: {wire}"
        );
        assert_eq!(
            wire.get("max_tokens"),
            Some(&serde_json::Value::Null),
            "exact={exact}: explicit null must survive forwarding"
        );
    }
}

#[tokio::test]
async fn injected_program_usage_is_observed_before_client_filtering() {
    use crate::kv_index::observation::test_helpers::has_outcome;
    use crate::kv_index::source::test_support::{full_binding, warm_full};
    use crate::kv_index::{CacheKey, RoutableTarget};
    use crate::program_core::TokenCountMode;

    for encoded in [false, true] {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let mut fixture = completion_response_fixture().await;
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            token_count_mode: TokenCountMode::Exact,
            token_count_verification_settlements: 1,
            enable_key: crate::program_core::ProgramSchedulingEnableKey::Auto,
            ..Default::default()
        }));
        Arc::get_mut(&mut fixture.router).unwrap().program_scheduler = Some(scheduler.clone());
        let policy = fixture.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let target = RoutableTarget {
            instance_id: Arc::from(fixture.worker.url()),
            dp_rank: 0,
        };
        let binding = Arc::new(full_binding(target.clone(), 1));
        binding.begin_empty(0);
        warm_full(&binding, 0, &[1, 2]);
        kv.register_target_with_cache_identity(
            fixture.worker.url(),
            target.clone(),
            CacheKey {
                model: Arc::from("m"),
                block_size: 1,
            },
            binding,
        );
        let raw = bytes::Bytes::from_static(
            br#"{"model":"m","prompt":[1,2,3],"add_special_tokens":false,"stream":true,
                    "stream_options":{"include_usage":false}}"#,
        );
        // Header identity preserves the qualified Completion cache contract.
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("p"));
        let request = Arc::new(serde_json::from_slice::<CompletionRequest>(&raw).unwrap());
        let mut upstream = Response::builder();
        if encoded {
            upstream = upstream.header(http::header::CONTENT_ENCODING, "gzip");
        }
        fixture
                .responses
                .send(upstream.body(Body::from(concat!(
                    "data: {\"choices\":[{\"text\":\"hello\",\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n",
                    "data: [DONE]\n\n"
                ))).unwrap())
                .unwrap();
        let response = fixture
            .router
            .route_completion_raw(Some(&headers), request, raw, None)
            .await;
        assert_eq!(
            response.status(),
            if encoded {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::OK
            }
        );
        let bytes = to_bytes(response.into_body(), 10_000).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        if !encoded {
            assert!(text.contains("hello"));
            assert!(text.ends_with("data: [DONE]\n\n"));
            assert!(!text.contains("\"usage\""));
        }
        let received = fixture.requests.recv().await.unwrap();
        let wire: serde_json::Value = serde_json::from_slice(&received).unwrap();
        assert_eq!(
            wire.pointer("/stream_options/include_usage"),
            Some(&serde_json::json!(true))
        );

        let metrics = handle.render();
        let diagnostics = scheduler.diagnostics();
        if encoded {
            assert!(
                has_outcome(&metrics, "unavailable", "response_error"),
                "{metrics}"
            );
            assert!(
                !metrics.contains("vllm_router_kv_predicted_cached_tokens_count"),
                "{metrics}"
            );
            assert!(
                !metrics.contains("vllm_router_kv_actual_cached_tokens_count"),
                "{metrics}"
            );
            assert_eq!(diagnostics.verified_token_fingerprints, 0);
            for program in diagnostics.ranks.iter().flat_map(|rank| &rank.programs) {
                assert_eq!(program.in_flight_requests, 0);
                assert_eq!(program.segment_served_rounds, 0);
            }
        } else {
            // Both observers consume the original usage before the client filter.
            assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
            for kind in ["predicted", "actual"] {
                let expected = format!("vllm_router_kv_{kind}_cached_tokens_sum 2");
                assert!(metrics.lines().any(|line| line == expected), "{metrics}");
            }
            assert_eq!(diagnostics.verified_token_fingerprints, 1);
            assert_eq!(diagnostics.revoked_token_fingerprints, 0);
            assert_eq!(diagnostics.ranks[0].programs[0].context_tokens, 3);
        }
        assert_eq!(fixture.worker.load(), 0);
        assert_eq!(
            kv.slot_manager().unwrap().sample(&target),
            crate::policies::LoadSample::default()
        );
    }
}

#[tokio::test]
async fn injected_usage_preserves_content_deltas_and_client_usage_opt_in() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let capture = captured.clone();
    let app = axum::Router::new().route("/v1/completions", axum::routing::post(
            move |Json(body): Json<serde_json::Value>| {
                let include = body.pointer("/stream_options/include_usage") == Some(&serde_json::json!(true));
                let continuous = body.pointer("/stream_options/continuous_usage_stats") == Some(&serde_json::json!(true));
                capture.lock().push(body);
                async move {
                    let usage = serde_json::json!({"prompt_tokens":3,"completion_tokens":1});
                    let mut delta = serde_json::json!({"choices":[{"index":0,"text":"hello","finish_reason":"stop"}]});
                    if include && continuous { delta["usage"] = usage.clone(); }
                    let mut sse = format!("data: {delta}\n\n");
                    if include { sse.push_str(&format!("data: {{\"choices\":[],\"usage\":{usage}}}\n\n")); }
                    sse.push_str("data: [DONE]\n\n");
                    Response::new(Body::from(sse))
                }
            }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    for exact in [false, true] {
        for client_usage in [false, true] {
            let mut router = router_pointing_at(address);
            // The KV-aware policy selects raw completion forwarding, the path
            // this test covers.
            router.policy_registry = create_test_kv_router().policy_registry.clone();
            if exact {
                router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
                    ProgramSchedulerConfig::default(),
                )));
            }
            let body = serde_json::json!({
                "model":"m", "prompt":[1,2,3], "add_special_tokens":false,
                "stream":true, "max_tokens":null,
                "stream_options":{"include_usage":client_usage,"continuous_usage_stats":true},
                "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
            });
            let raw = bytes::Bytes::from(serde_json::to_vec(&body).unwrap());
            let request = Arc::new(serde_json::from_value::<CompletionRequest>(body).unwrap());
            let response = router.route_completion_raw(None, request, raw, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 10_000).await.unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            let delta: serde_json::Value = serde_json::from_str(
                text.lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap(),
            )
            .unwrap();
            let mut expected =
                serde_json::json!({"choices":[{"index":0,"text":"hello","finish_reason":"stop"}]});
            if client_usage {
                expected["usage"] = serde_json::json!({"prompt_tokens":3,"completion_tokens":1});
            }
            assert_eq!(
                delta, expected,
                "exact={exact}, client_usage={client_usage}"
            );
            assert_eq!(text.contains("\"usage\""), client_usage);
            assert!(text.ends_with("data: [DONE]\n\n"));
            let wire = captured.lock().last().unwrap().clone();
            assert_eq!(
                wire.pointer("/stream_options/include_usage"),
                Some(&serde_json::json!(exact || client_usage))
            );
            assert_eq!(
                wire.pointer("/stream_options/continuous_usage_stats"),
                Some(&serde_json::json!(!exact || client_usage))
            );
            assert_eq!(wire["max_tokens"], serde_json::Value::Null);
        }
    }
    server.abort();
}

#[tokio::test]
async fn usage_filter_failure_releases_the_program_attempt() {
    for encoded in [false, true] {
        let mut fixture = completion_response_fixture().await;
        Arc::get_mut(&mut fixture.router).unwrap().program_scheduler =
            Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                token_count_mode: crate::program_core::TokenCountMode::Exact,
                ..Default::default()
            })));
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"m", "prompt":[1,2,3], "add_special_tokens":false, "stream":true,
            "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":true}}
        }))
        .unwrap();
        let mut upstream = Response::builder();
        if encoded {
            upstream = upstream.header(http::header::CONTENT_ENCODING, "gzip");
        }
        fixture
            .responses
            .send(
                upstream
                    .body(Body::from(vec![b'x'; MAX_SSE_LINE_BYTES + 1]))
                    .unwrap(),
            )
            .unwrap();
        let response = fixture.router.route_completion(None, &request, None).await;
        if encoded {
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        } else {
            assert_eq!(response.status(), StatusCode::OK);
            assert!(to_bytes(response.into_body(), 2 * MAX_SSE_LINE_BYTES)
                .await
                .is_err());
        }
        let snapshot = fixture
            .router
            .program_scheduler
            .as_ref()
            .unwrap()
            .diagnostics();
        let programs: Vec<_> = snapshot
            .ranks
            .iter()
            .flat_map(|rank| &rank.programs)
            .collect();
        assert!(!programs.is_empty());
        for program in programs {
            assert_eq!(program.in_flight_requests, 0);
            assert_eq!(program.segment_served_rounds, 0);
        }
    }
}
#[tokio::test]
async fn usage_filter_negotiates_identity_and_preserves_stream_progress() {
    const PREFIX: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x13\x4a\x49\x2c\x49\xb4\x52\xa8\x56\x4a\xce\xc8\xcf\x4c\x4e\x2d\x56\xb2\x8a\xae\x56\x4a\x49\xcd\x29\x49\x54\xb2\xaa\x56\x4a\xce\xcf\x2b\x49\xcd\x2b\x51\xb2\x52\xca\x48\xcd\xc9\xc9\x37\x50\xaa\xad\x8d\xad\xe5\xe2\x02\x00\x00\x00\xff\xff";
    const TAIL: &[u8] = b"\x4b\xc1\xd0\x13\xab\xa3\x54\x5a\x9c\x98\x9e\xaa\x64\x55\xad\x54\x50\x94\x9f\x5b\x50\x12\x5f\x92\x9f\x9d\x9a\x57\xac\x64\x65\x68\xa0\xa3\x94\x9c\x9f\x5b\x90\x93\x5a\x92\x99\x9f\x87\x10\xae\x85\x1b\x14\xed\xe2\xef\xe7\x1a\xcb\xc5\x05\x00\x3f\x1c\xa3\xe7\x8b\x00\x00\x00";
    for exact in [false, true] {
        let release = Arc::new(tokio::sync::Notify::new());
        let gate = release.clone();
        let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move |headers: HeaderMap| {
                let gate = gate.clone();
                async move {
                    let identity = headers.get(http::header::ACCEPT_ENCODING).is_some_and(|value| value == "identity");
                    let first = futures_util::stream::once(async move { Ok::<_, std::io::Error>(bytes::Bytes::from_static(if identity {
                        b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"
                    } else { PREFIX })) });
                    let rest = futures_util::stream::once(async move {
                        gate.notified().await;
                        Ok::<_, std::io::Error>(bytes::Bytes::from_static(if identity {
                            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n"
                        } else { TAIL }))
                    });
                    let mut response = Response::builder().header(CONTENT_TYPE, "text/event-stream");
                    if !identity { response = response.header(http::header::CONTENT_ENCODING, "gzip"); }
                    response.body(Body::from_stream(first.chain(rest))).unwrap()
                }
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = router_pointing_at(address);
        router.client = reqwest::Client::builder()
            .no_proxy()
            .no_gzip()
            .build()
            .unwrap();
        router.frontend.pin_test_token_ids(vec![1; 10]);
        if exact {
            router.program_scheduler =
                Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                    token_count_mode: crate::program_core::TokenCountMode::Exact,
                    exact_text_endpoints: vec!["/v1/chat/completions".into()],
                    ..Default::default()
                })));
        }
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"m", "messages":[{"role":"user","content":"hello"}], "stream":true,
            "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
        }))
        .unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::ACCEPT_ENCODING,
            HeaderValue::from_static("gzip"),
        );
        let response = router
            .route_typed_request(Some(&headers), &request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .contains_key(http::header::CONTENT_ENCODING),
            !exact
        );
        let mut body = response.into_body().into_data_stream();
        let first = tokio::time::timeout(Duration::from_millis(200), body.next()).await;
        let progressed = matches!(first, Ok(Some(Ok(_))));
        release.notify_one();
        while let Some(chunk) = body.next().await {
            chunk.unwrap();
        }
        server.abort();
        assert!(progressed, "exact={exact}: enabling exact counting buffered a complete gzip SSE event until the end of generation");
    }
}

#[tokio::test]
async fn test_route_transparent_observes_program_usage_with_gzip() {
    use tower_http::compression::{predicate::SizeAbove, CompressionLayer};
    let app = axum::Router::new()
        .fallback(
            |headers: HeaderMap, Json(body): Json<serde_json::Value>| async move {
                let response = serde_json::json!({
                    "object": "response",
                    "status": "completed",
                    "usage": {"input_tokens": 177, "output_tokens": 3}
                });
                let (kind, payload) = if body["stream"] == true {
                    (
                        "text/event-stream",
                        format!(
                            "event: response.completed\ndata: {}\n\n",
                            serde_json::json!({"type": "response.completed", "response": response})
                        ),
                    )
                } else {
                    ("application/json", response.to_string())
                };
                let encodings = headers
                    .get_all(http::header::ACCEPT_ENCODING)
                    .iter()
                    .map(|v| v.to_str().unwrap())
                    .collect::<Vec<_>>()
                    .join(",");
                (
                    [
                        (CONTENT_TYPE, kind),
                        (http::HeaderName::from_static("x-received"), &encodings),
                    ],
                    payload,
                )
                    .into_response()
            },
        )
        .layer(
            CompressionLayer::new()
                .gzip(true)
                .compress_when(SizeAbove::new(0)),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    for stream in [false, true] {
        for (scheduled, duplicate) in [(false, false), (true, false), (true, true)] {
            let mut router = router_pointing_at(address);
            let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
            router.program_scheduler = Some(scheduler.clone());
            let mut body = serde_json::json!({"model": "m", "input": "hello", "stream": stream});
            if scheduled {
                body["vllm_xargs"] = serde_json::json!({
                    "agentic_context": {"program_id": "p", "expected_resume": true}
                });
            }
            let mut headers = HeaderMap::new();
            headers.insert(
                http::header::ACCEPT_ENCODING,
                HeaderValue::from_static("gzip"),
            );
            if duplicate {
                headers.append(
                    http::header::ACCEPT_ENCODING,
                    HeaderValue::from_static("br"),
                );
            }
            let response = router
                .route_transparent(Some(&headers), "/v1/responses", &Method::POST, body)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let received = response.headers()["x-received"]
                .to_str()
                .unwrap()
                .to_owned();
            let gzip = response
                .headers()
                .contains_key(http::header::CONTENT_ENCODING);
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            assert_eq!(bytes.starts_with(&[0x1f, 0x8b]), gzip);
            let tokens = scheduler
                .diagnostics()
                .ranks
                .iter()
                .flat_map(|r| &r.programs)
                .map(|p| p.context_tokens)
                .next();
            if scheduled {
                assert_eq!(tokens, Some(177), "stream={stream}");
                assert_eq!(received, "identity");
                assert!(!gzip);
            } else {
                assert_eq!(received, "gzip");
                assert!(gzip);
                assert_eq!(tokens, None);
            }
        }
    }
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn test_route_transparent_observes_kv_usage_with_gzip() {
    use crate::kv_index::observation::test_helpers::has_outcome;

    for stream in [false, true] {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let ids = vec![1, 2, 3, 4, 5, 6];
        let fixture =
            http_kv_fixture_with_options([vec![ids.clone()], vec![ids]], 0, true, false, true)
                .await;
        assert!(fixture.router.program_scheduler.is_none());
        let baseline: Vec<_> = fixture.workers.iter().map(|worker| worker.load()).collect();
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::ACCEPT_ENCODING,
            HeaderValue::from_static("gzip"),
        );
        let mut input =
            serde_json::json!({"model": "kv-observation-test", "input": "hello", "stream": stream});
        if stream {
            input["stream_options"] = serde_json::json!({"include_usage": true});
        }

        let response = fixture
            .router
            .route_transparent(Some(&headers), "/v1/responses", &Method::POST, input)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!response
            .headers()
            .contains_key(http::header::CONTENT_ENCODING));
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        assert!(!body.starts_with(&[0x1f, 0x8b]));
        if stream {
            assert!(String::from_utf8_lossy(&body).contains("response.completed"));
        } else {
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap()["usage"]
                    ["input_tokens_details"]["cached_tokens"],
                4
            );
        }
        {
            let calls = fixture.calls.lock();
            assert_eq!(
                calls
                    .iter()
                    .filter(|(_, path, _)| path == "/v1/responses")
                    .count(),
                1
            );
        }
        assert_eq!(
            baseline,
            fixture
                .workers
                .iter()
                .map(|worker| worker.load())
                .collect::<Vec<_>>()
        );
        let metrics = handle.render();
        assert!(
            has_outcome(&metrics, "observed", "none"),
            "stream={stream}: {metrics}"
        );
        assert!(
            metrics.contains("vllm_router_kv_actual_cached_tokens_sum 4"),
            "stream={stream}: {metrics}"
        );
    }
}

#[tokio::test]
async fn test_add_worker_probes_at_health_check_timeout() {
    use crate::config::{HealthCheckConfig, RouterConfig};
    use std::sync::atomic::Ordering;

    let (startup_url, startup_server) = start_healthy_mock_server().await;
    let (silent_url, probes, silent_server) = start_silent_mock_server().await;
    let config = RouterConfig {
        worker_startup_timeout_secs: 30,
        worker_startup_check_interval_secs: 1,
        health_check: HealthCheckConfig {
            timeout_secs: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let (router, _ctx) = start_router(config, vec![startup_url]).await;

    // Wall-clock: the second probe starts about 2 s in. A probe that waited
    // for the startup timeout would still be the only one when add_worker returns.
    let second_probe = async {
        while probes.load(Ordering::SeqCst) < 2 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    };
    tokio::select! {
        _ = second_probe => {}
        result = router.add_worker(&silent_url) => {
            panic!("add_worker returned before a second probe: {result:?}")
        }
    }

    startup_server.abort();
    silent_server.abort();
}

#[tokio::test]
async fn test_health_waits_stop_at_startup_timeout() {
    use crate::config::{HealthCheckConfig, RouterConfig};

    let (silent_url, _probes, silent_server) = start_silent_mock_server().await;
    let limit = Duration::from_secs(10);

    // Startup wait: the check interval exceeds the startup timeout.
    tokio::time::timeout(
        limit,
        Router::wait_for_healthy_workers(std::slice::from_ref(&silent_url), 1, 30, None),
    )
    .await
    .expect("the startup wait outlived the startup timeout")
    .unwrap_err();

    // add_worker: the health check timeout and the check interval both exceed it.
    let config = RouterConfig {
        worker_startup_timeout_secs: 1,
        worker_startup_check_interval_secs: 30,
        health_check: HealthCheckConfig {
            timeout_secs: 30,
            ..Default::default()
        },
        ..Default::default()
    };
    let (router, _ctx) = start_router(config, vec![]).await;
    tokio::time::timeout(limit, router.add_worker(&silent_url))
        .await
        .expect("add_worker outlived the startup timeout")
        .unwrap_err();

    silent_server.abort();
}

/// A half-open worker gets one probe at a time through the dispatch path,
/// and a cancelled probe frees the slot so the breaker cannot stay stuck.
#[tokio::test]
async fn test_transparent_half_open_probe_is_single_and_freed_on_cancel() {
    use crate::core::CircuitState;
    use std::sync::atomic::AtomicUsize;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let app = {
        let calls = calls.clone();
        axum::Router::new().fallback(move || {
            let calls = calls.clone();
            let started_tx = started_tx.clone();
            async move {
                // The first probe hangs until its client gives up.
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    let _ = started_tx.send(());
                    std::future::pending::<()>().await;
                }
                (StatusCode::OK, "ok")
            }
        })
    };
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new(format!("http://{address}"), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());
    worker.circuit_breaker().force_half_open_for_test();
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
    let router = Arc::new(router);

    // The first request becomes the probe and hangs at the worker.
    let probe = {
        let router = router.clone();
        tokio::spawn(async move {
            router
                .route_transparent(None, "/custom", &Method::GET, serde_json::Value::Null)
                .await
        })
    };
    started_rx.recv().await.unwrap();
    assert!(!worker.circuit_breaker().can_admit());
    assert!(worker.is_available());

    // A second request while the probe is in flight is not sent.
    let rejected = router
        .route_transparent(None, "/custom", &Method::GET, serde_json::Value::Null)
        .await;
    assert_eq!(rejected.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(rejected.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        String::from_utf8_lossy(&body),
        "Worker circuit is half-open with a probe in flight"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Cancelling the probe frees the slot without recording an outcome.
    probe.abort();
    assert!(probe.await.unwrap_err().is_cancelled());
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
    assert!(worker.circuit_breaker().can_admit());

    // The next probe succeeds and closes the circuit.
    let ok = router
        .route_transparent(None, "/custom", &Method::GET, serde_json::Value::Null)
        .await;
    assert_eq!(ok.status(), StatusCode::OK);
    to_bytes(ok.into_body(), usize::MAX).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::Closed);
    server.abort();
}

/// A request that lost the race for a half-open worker's probe slot after
/// selection is refused with a retryable 503, and the load its selection
/// reserved is released. When the probe ends, the worker admits again.
#[test]
fn test_admit_dispatch_refusal_releases_load() {
    use crate::core::CircuitState;

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::ZERO,
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());
    worker.record_outcome(false);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);

    // Another request already holds the probe.
    let (probe, ()) = router
        .admit_dispatch(&worker, "/v1/chat/completions", ())
        .expect("first request becomes the probe");
    assert!(probe.is_probe());

    // This request was selected before the probe was taken; its selection
    // reserved worker load.
    let load = RequestLoadGuard::from_selection(worker.clone(), None, true);
    assert_eq!(worker.load(), 1);
    assert!(
        router
            .admit_dispatch(&worker, "/v1/chat/completions", load)
            .is_err(),
        "second request is refused while the probe is in flight"
    );
    assert_eq!(worker.load(), 0, "refusal must release the reserved load");

    // Ending the probe without an outcome (cancellation) frees the slot.
    assert!(worker.is_available(), "status is kept during the probe");
    drop(probe);
    assert!(worker.circuit_breaker().can_admit());
}

/// A request whose worker's circuit opens between selection and dispatch is
/// refused as unavailable. It is not counted as refused by a probe.
#[tokio::test]
async fn test_admit_dispatch_reports_an_open_circuit() {
    use crate::core::CircuitState;

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());

    // Selected while closed; another request's failure then opens the circuit.
    let load = RequestLoadGuard::from_selection(worker.clone(), None, true);
    worker.record_outcome(false);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::Open);

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let response = router
        .admit_dispatch(&worker, "/v1/chat/completions", load)
        .err()
        .expect("an open circuit admits nothing");

    assert_eq!(worker.load(), 0, "refusal must release the reserved load");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        String::from_utf8_lossy(&body),
        "Worker circuit opened before the request was sent"
    );
    let metrics = handle.render();
    assert!(metrics.contains("no_available_workers"), "{metrics}");
    assert!(!metrics.contains("circuit_probe_in_flight"), "{metrics}");
}

/// A refused request releases the KV request slot its selection reserved,
/// not only the worker load.
#[test]
fn test_admit_dispatch_refusal_releases_kv_slot() {
    use crate::core::CircuitState;
    use crate::policies::KvAwarePolicy;

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::ZERO,
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());
    let policy = KvAwarePolicy::default();
    let slots = policy.slot_manager().unwrap();
    let target = policy.target_for_worker(worker.as_ref());
    let receipt = policy
        .select_worker_with_receipt(std::slice::from_ref(&worker), None, None, None, None, &[])
        .expect("closed worker is selected");
    assert!(receipt.slot.is_some());
    assert_eq!(slots.sample(&target).active_requests, 1);

    worker.record_outcome(false);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
    let (_probe, ()) = router
        .admit_dispatch(&worker, "/v1/chat/completions", ())
        .expect("first request becomes the probe");
    let load = RequestLoadGuard::from_selection(worker.clone(), Some((receipt, None)), true);

    assert!(router
        .admit_dispatch(&worker, "/v1/chat/completions", load)
        .is_err());
    assert_eq!(worker.load(), 0, "refusal releases the reserved load");
    assert_eq!(
        slots.sample(&target).active_requests,
        0,
        "refusal releases the KV request slot"
    );
}

#[tokio::test]
async fn typed_retry_bypasses_a_probing_worker_and_keeps_the_binding() {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
    let body = serde_json::json!({"messages":[{"role":"user","content":"hello"}], "session_params":{"session_id":"session"}});
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    async fn route(fixture: &HttpKvFixture, request: &ChatCompletionRequest) -> Response {
        fixture
            .router
            .route_typed_request(None, request, "/v1/chat/completions", None)
            .await
    }
    assert_eq!(
        selected_http_worker(route(&fixture, &request).await).await,
        0
    );

    // The bound worker is half-open and another request holds its probe.
    let breaker = fixture.workers[0].circuit_breaker();
    breaker.force_half_open_for_test();
    let probe = breaker.try_admit().expect("probe");
    assert!(fixture.workers[0].is_available());

    // The bound request is refused there and retried on the other worker.
    fixture.calls.lock().clear();
    assert_eq!(
        selected_http_worker(route(&fixture, &request).await).await,
        1
    );
    assert!(
        fixture
            .calls
            .lock()
            .iter()
            .all(|(worker, path, _)| *worker == 1 || path.ends_with("/render")),
        "nothing is dispatched to the probing worker"
    );

    // Once the probe ends, the session is back on its worker.
    drop(probe);
    assert_eq!(
        selected_http_worker(route(&fixture, &request).await).await,
        0
    );
}

/// With the only worker half-open and its probe in flight, a new request
/// gets the probe-in-flight 503, not "no available workers".
#[tokio::test]
async fn sole_probing_worker_refusal_reports_probe_in_flight() {
    use crate::core::CircuitState;

    let mut router = create_test_regular_router();
    router.retry_config.max_retries = 1;
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::ZERO,
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());
    worker.record_outcome(false);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
    let _probe = worker.circuit_breaker().try_admit().unwrap();

    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "model-a",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let path = "/v1/chat/completions";
    let payload = serde_json::to_value(&request).unwrap();
    for transparent in [false, true] {
        let response = if transparent {
            router
                .route_transparent(None, path, &Method::POST, payload.clone())
                .await
        } else {
            router.route_typed_request(None, &request, path, None).await
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            String::from_utf8_lossy(&body),
            "Worker circuit is half-open with a probe in flight"
        );
        let metrics = handle.render();
        let refusals: u64 = metrics
            .lines()
            .filter(|line| line.contains("circuit_probe_in_flight"))
            .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
            .sum();
        assert_eq!(refusals, 1 + u64::from(transparent), "{metrics}");
        assert!(!metrics.contains("no_available_workers"), "{metrics}");
    }
    assert_eq!(worker.load(), 0);
}

/// A program-scheduled request pinned to a worker whose half-open probe is
/// in flight gets the retryable probe-in-flight 503 and reserves no load.
#[tokio::test]
async fn program_pinned_request_is_refused_while_its_worker_probes() {
    use crate::core::CircuitState;

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new("http://worker1:8080".to_string(), WorkerType::Regular)
            .with_circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::ZERO,
                window_duration: Duration::from_secs(60),
            }),
    );
    router.worker_registry.register(worker.clone());
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
        ProgramSchedulerConfig::default(),
    )));
    worker.record_outcome(false);
    assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
    let _probe = worker
        .circuit_breaker()
        .try_admit()
        .expect("another request holds the probe");

    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "model-a",
        "messages": [{"role": "user", "content": "hello"}],
        "vllm_xargs": {"agentic_context": {"program_id": "program-a"}}
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/chat/completions", None)
        .await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        String::from_utf8_lossy(&body),
        "Worker circuit is half-open with a probe in flight"
    );
    assert_eq!(worker.load(), 0);
}

/// A new KV-aware Program is bound to a worker that can take it. If every
/// worker is probing, it is refused unbound, so its next attempt can go to
/// whichever worker recovers first.
#[tokio::test]
async fn kv_program_binding_avoids_a_worker_that_is_probing() {
    let mut router = create_test_regular_router();
    router.retry_config.max_retries = 1;
    router.pin_test_token_ids(vec![9]);
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.policy_registry = Arc::new(PolicyRegistry::new(
        crate::config::types::PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
    ));
    router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        capacity_first_binding: true,
        binding_strategy: crate::program_scheduling::ProgramBindingStrategy::KvAware,
        ..Default::default()
    })));
    let urls = ["grpc://probing", "grpc://closed"];
    let workers = urls.map(|url| half_open_worker(url.to_string()));
    for worker in &workers {
        router.worker_registry.register(worker.clone());
    }
    workers[1].circuit_breaker().reset();
    // Without the probe check, the idle probing worker wins on load.
    workers[1].increment_load();
    let _probe = workers[0].circuit_breaker().try_admit().unwrap();

    let candidates = urls.map(|url| crate::program_scheduling::ProgramBindingCandidate {
        target_id: url.to_string(),
        accounted_programs: 0,
        accounted_tokens: 0.0,
        capacity_tokens: None,
        kv_pressure: 0.0,
        immediately_admissible: true,
    });
    let model_pool = ResolvedProgramModelPool {
        scheduler_key: PROGRAM_MODEL_POOL_FALLBACK.to_string(),
    };
    let placement = ProgramPlacement {
        router: &router,
        model_pool: &model_pool,
        lora_name: None,
        cache_salt: None,
        ids: &[1, 2, 3],
    };
    use crate::program_scheduling::SessionRankScorer;
    let chosen = placement.recommend(&candidates).await.unwrap().unwrap();
    assert_eq!(chosen.target, "grpc://closed");

    let only_probing = placement.recommend(&candidates[..1]).await;
    assert_eq!(only_probing.err(), Some(ScheduleError::NoTargets));

    // The same through admission: refused while both workers probe, then
    // bound to the one whose probe ends first.
    workers[1].circuit_breaker().force_half_open_for_test();
    let other_probe = workers[1].circuit_breaker().try_admit().unwrap();
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "prompt": [1, 2, 3],
        "vllm_xargs": {"agentic_context": {"program_id": "p"}}
    }))
    .unwrap();
    let endpoint = "/v1/completions";
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let refused = {
        let _metrics = metrics::set_default_local_recorder(&recorder);
        router
            .route_typed_request(None, &request, endpoint, None)
            .await
    };
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(refused.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        String::from_utf8_lossy(&body),
        "Worker circuit is half-open with a probe in flight"
    );
    assert!(handle.render().contains("circuit_probe_in_flight"));

    workers[1].record_admitted_outcome(other_probe, true);
    let pool = router.resolved_program_model_pool(Some("m"));
    let arrival = ProgramArrival {
        model_pool: &pool,
        grpc_tokens: Some(&[1, 2, 3]),
        identity: ProgramIdentityLookup::ResolveOnAdmission,
        tokens: ProgramTokenEvidence {
            prepared: None,
            observable: true,
        },
    };
    let bound = router
        .acquire_program_completion(None, &request, None, endpoint, &arrival)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(bound.dispatch().target_id, "grpc://closed");
}

/// How a streaming probe ends, with the breaker state it must leave behind.
const PROBE_STREAM_ENDS: [(&str, crate::core::CircuitState); 3] = [
    ("eof", crate::core::CircuitState::Closed),
    ("error", crate::core::CircuitState::Open),
    ("client_gone", crate::core::CircuitState::HalfOpen),
];

/// A half-open worker with success threshold 1 that stays open once reopened.
fn half_open_worker(url: String) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new(url, WorkerType::Regular).with_circuit_breaker_config(
            CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(3600),
                window_duration: Duration::from_secs(60),
            },
        ),
    );
    worker.circuit_breaker().force_half_open_for_test();
    worker
}

/// A 200 does not settle a streaming probe: the slot stays taken until the
/// stream ends, and the end decides the outcome, on the
/// typed and transparent paths and for a transparent Program request.
#[tokio::test]
async fn streaming_probe_is_judged_when_its_stream_ends() {
    use crate::core::CircuitState;
    type Upstream = tokio::sync::mpsc::UnboundedSender<Result<bytes::Bytes, std::io::Error>>;

    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}], "stream": true,
        "vllm_xargs": {"agentic_context": {"program_id": "program-a"}},
    });
    let typed: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
    for path_kind in ["typed", "transparent", "program"] {
        for (end, expected) in PROBE_STREAM_ENDS {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (streams_tx, mut streams) = tokio::sync::mpsc::unbounded_channel::<Upstream>();
            let app = axum::Router::new().fallback(move || {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                streams_tx.send(tx).unwrap();
                async move {
                    Body::from_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
                }
            });
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut router = create_test_regular_router();
            router.retry_config.max_retries = 1;
            router.worker_registry = Arc::new(WorkerRegistry::new());
            let worker = half_open_worker(format!("http://{address}"));
            router.worker_registry.register(worker.clone());
            if path_kind == "program" {
                router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
                    ProgramSchedulerConfig::default(),
                )));
            }
            let route = || async {
                let path = "/v1/chat/completions";
                if path_kind != "typed" {
                    router
                        .route_transparent(None, path, &Method::POST, body.clone())
                        .await
                } else {
                    router.route_typed_request(None, &typed, path, None).await
                }
            };
            let case = format!("{path_kind} end={end}");

            let response = route().await;
            assert_eq!(response.status(), StatusCode::OK, "{case}");
            let upstream = streams.recv().await.unwrap();
            upstream
                .send(Ok(bytes::Bytes::from_static(b"data: {}\n\n")))
                .unwrap();
            let mut stream = response.into_body().into_data_stream();
            assert!(stream.next().await.unwrap().is_ok(), "{case}");

            // The stream is still running, so the probe is still in flight.
            assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
            assert_eq!(
                route().await.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{case}"
            );
            assert!(streams.try_recv().is_err(), "{case}: nothing was sent");

            match end {
                "eof" => {
                    drop(upstream);
                    assert!(stream.next().await.is_none(), "{case}");
                }
                "error" => {
                    upstream
                        .send(Err(std::io::Error::other("worker died")))
                        .unwrap();
                    assert!(stream.next().await.unwrap().is_err(), "{case}");
                }
                _ => {
                    drop(stream);
                    tokio::time::timeout(Duration::from_secs(5), async {
                        while !worker.circuit_breaker().can_admit() {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("a disconnect frees the probe slot");
                }
            }
            assert_eq!(worker.circuit_breaker().state(), expected, "{case}");
            let stats = worker.circuit_breaker().stats();
            let recorded = stats.total_successes + stats.total_failures;
            assert_eq!(recorded, u64::from(end != "client_gone"), "{case}");
            server.abort();
        }
    }
}

fn body_error() -> reqwest::Error {
    reqwest::Client::new().get("http://").build().unwrap_err()
}

/// How long a streaming probe stays undecided. It passes on the first chunk
/// that arrives a full limit (one open period) after the start, and fails after
/// a full limit with no chunk, so an old chunk alone never passes it. The
/// client's stream continues either way. Covers the HTTP stream and the gRPC
/// wrapper.
#[tokio::test(start_paused = true)]
async fn streaming_probe_is_settled_when_it_outlives_the_limit() {
    use super::runtime::{settle_probe_at_grpc_stream_end, OutcomeStream};
    use crate::core::CircuitState::{Closed, HalfOpen, Open};
    type Chunk = reqwest::Result<bytes::Bytes>;

    // half_open_worker's open period; the clock is paused.
    const LIMIT: u64 = 3600;
    let router = create_test_regular_router();
    // (case, seconds at which chunks arrive, second of the decision, state)
    for (case, chunks, decided_at, expected) in [
        ("steady", vec![1000, 2000, 3000, 4000], 4000, Closed),
        (
            "a chunk exactly at the limit",
            vec![10, LIMIT],
            LIMIT,
            Closed,
        ),
        ("only an old chunk", vec![10], 10 + LIMIT, Open),
        (
            "a chunk just before the limit, then none",
            vec![LIMIT - 1],
            2 * LIMIT - 1,
            Open,
        ),
        (
            "slow but never silent for the limit",
            vec![LIMIT - 1, 2 * LIMIT - 2],
            2 * LIMIT - 2,
            Closed,
        ),
        ("silent from the start", vec![], LIMIT, Open),
        ("first chunk after the limit", vec![LIMIT + 10], LIMIT, Open),
    ] {
        for grpc in [false, true] {
            let case = format!("{case}, grpc={grpc}");
            let worker = half_open_worker("http://worker:8000".to_string());
            let admission = worker.circuit_breaker().try_admit().unwrap();
            let mut outcome = Some(router.worker_outcome(worker.clone(), admission));
            let (upstream, body) = tokio::sync::mpsc::unbounded_channel::<Chunk>();
            let body = tokio_stream::wrappers::UnboundedReceiverStream::new(body);
            let mut stream = if grpc {
                let mut response = Response::new(Body::from_stream(body));
                response
                    .extensions_mut()
                    .insert(crate::backend::grpc::GrpcStreamTask::new(tokio::spawn(
                        async {},
                    )));
                settle_probe_at_grpc_stream_end(response, &mut outcome).into_body()
            } else {
                Body::from_stream(OutcomeStream::new(body, outcome))
            }
            .into_data_stream();

            let start = tokio::time::Instant::now();
            let at = move |second: u64| start + Duration::from_secs(second);
            let reader = {
                let worker = worker.clone();
                tokio::spawn(async move {
                    let mut decided = None;
                    let mut received = 0;
                    while let Some(chunk) = stream.next().await {
                        received += u32::from(chunk.is_ok());
                        if worker.circuit_breaker().state() == Closed {
                            decided.get_or_insert(start.elapsed().as_secs());
                        }
                    }
                    (received, decided)
                })
            };
            let count = chunks.len() as u32;
            let chunks = chunks.clone();
            let sender = tokio::spawn(async move {
                for second in chunks {
                    tokio::time::sleep_until(at(second)).await;
                    upstream.send(Ok("data: {}\n\n".into())).unwrap();
                }
                tokio::time::sleep_until(at(3 * LIMIT)).await;
                // An error after the decision changes nothing.
                upstream.send(Err(body_error())).unwrap();
            });

            tokio::time::sleep_until(at(decided_at) - Duration::from_millis(5)).await;
            assert_eq!(worker.circuit_breaker().state(), HalfOpen, "{case}: early");
            assert!(
                !worker.circuit_breaker().can_admit(),
                "{case}: slot is held"
            );
            tokio::time::sleep_until(at(decided_at) + Duration::from_millis(5)).await;
            assert_eq!(worker.circuit_breaker().state(), expected, "{case}");

            sender.await.unwrap();
            let (received, passed_at) = reader.await.unwrap();
            assert_eq!(received, count, "{case}: the client gets every chunk");
            assert_eq!(passed_at, (expected == Closed).then_some(decided_at));
            assert_eq!(worker.circuit_breaker().state(), expected, "{case}");
            let stats = worker.circuit_breaker().stats();
            assert_eq!(stats.total_successes + stats.total_failures, 1, "{case}");
        }
    }
}

/// A client that leaves before the limit frees the probe slot with no outcome,
/// also later; one that leaves after the probe passed changes nothing.
#[tokio::test(start_paused = true)]
async fn client_leaving_a_streaming_probe_around_the_limit() {
    use super::runtime::OutcomeStream;
    use crate::core::CircuitState::{Closed, HalfOpen};
    use bytes::Bytes;

    let router = create_test_regular_router();
    for (gaps, expected, outcomes) in [(vec![3000], HalfOpen, 0), (vec![2000, 2000], Closed, 1)] {
        let worker = half_open_worker("http://worker:8000".to_string());
        let admission = worker.circuit_breaker().try_admit().unwrap();
        let outcome = Some(router.worker_outcome(worker.clone(), admission));
        let (upstream, chunks) = tokio::sync::mpsc::unbounded_channel::<reqwest::Result<Bytes>>();
        let chunks = tokio_stream::wrappers::UnboundedReceiverStream::new(chunks);
        let mut stream = OutcomeStream::new(chunks, outcome);
        upstream.send(Ok(Bytes::from_static(b"1"))).unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "1");
        for gap in gaps {
            let gap = Duration::from_secs(gap);
            assert!(tokio::time::timeout(gap, stream.next()).await.is_err());
            upstream.send(Ok(Bytes::from_static(b"2"))).unwrap();
            assert_eq!(stream.next().await.unwrap().unwrap(), "2");
        }

        drop(stream);
        tokio::time::sleep(Duration::from_secs(2 * 3600)).await;
        assert_eq!(worker.circuit_breaker().state(), expected);
        assert!(worker.circuit_breaker().can_admit(), "the slot is free");
        let stats = worker.circuit_breaker().stats();
        assert_eq!(stats.total_successes + stats.total_failures, outcomes);
    }
}

/// A client that stops reading says nothing about the worker. A chunk it reads
/// after a full limit may be old, so it frees the slot with no outcome; if it
/// never reads again, the next request can become the probe after two limits,
/// and the old stream's end is then ignored.
#[tokio::test(start_paused = true)]
async fn paused_client_neither_passes_nor_keeps_a_streaming_probe() {
    use super::runtime::OutcomeStream;
    use crate::core::CircuitState::{Closed, HalfOpen};
    use bytes::Bytes;

    let router = create_test_regular_router();
    for (resumes_at, sent_before_pause) in [(3700, true), (7300, true), (7300, false)] {
        let worker = half_open_worker("http://worker:8000".to_string());
        let breaker = worker.circuit_breaker();
        let admission = breaker.try_admit().unwrap();
        let outcome = Some(router.worker_outcome(worker.clone(), admission));
        let (upstream, chunks) = tokio::sync::mpsc::unbounded_channel::<reqwest::Result<Bytes>>();
        let chunks = tokio_stream::wrappers::UnboundedReceiverStream::new(chunks);
        let mut stream = OutcomeStream::new(chunks, outcome);
        upstream.send(Ok(Bytes::from_static(b"1"))).unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "1");
        // The worker sends at most one more chunk, then hangs.
        if sent_before_pause {
            upstream.send(Ok(Bytes::from_static(b"2"))).unwrap();
        }

        let start = tokio::time::Instant::now();
        tokio::time::sleep_until(start + Duration::from_secs(3700)).await;
        assert!(!breaker.can_admit(), "the slot is still held");
        if resumes_at == 3700 {
            assert_eq!(stream.next().await.unwrap().unwrap(), "2");
            assert_eq!(breaker.state(), HalfOpen, "an old chunk is no success");
            assert!(breaker.can_admit(), "and it frees the slot");
            assert_eq!(breaker.stats().total_successes, 0);
            continue;
        }
        tokio::time::sleep_until(start + Duration::from_secs(resumes_at)).await;
        assert!(breaker.can_admit(), "the slot is taken back");
        let next = breaker.try_admit().expect("the next probe");
        assert!(!breaker.can_admit(), "one probe at a time");
        drop(upstream);
        if sent_before_pause {
            assert_eq!(stream.next().await.unwrap().unwrap(), "2");
        }
        assert!(stream.next().await.is_none());
        assert_eq!(breaker.state(), HalfOpen, "the old stream is stale");
        assert!(!breaker.can_admit(), "and does not free the new slot");
        breaker.record_admitted_outcome(next, true);
        assert_eq!(breaker.state(), Closed);
    }
}

/// The frame that would pass a gRPC probe at the limit is a failure when it
/// reports one, and a client that paused past the limit does not hide it.
#[tokio::test(start_paused = true)]
async fn grpc_error_frame_at_the_limit_fails_the_probe() {
    use super::runtime::settle_probe_at_grpc_stream_end;
    use crate::core::CircuitState;

    let router = create_test_regular_router();
    for paused in [false, true] {
        let worker = half_open_worker("grpc://worker:50051".to_string());
        let admission = worker.circuit_breaker().try_admit().unwrap();
        let mut outcome = Some(router.worker_outcome(worker.clone(), admission));
        let (upstream, body) =
            tokio::sync::mpsc::unbounded_channel::<Result<&str, std::io::Error>>();
        let (failed_tx, failed_rx) = tokio::sync::watch::channel(false);
        let mut response = Response::new(Body::from_stream(
            tokio_stream::wrappers::UnboundedReceiverStream::new(body),
        ));
        response.extensions_mut().insert(
            crate::backend::grpc::GrpcStreamTask::new(tokio::spawn(async {}))
                .with_failure(failed_rx),
        );
        let mut stream = settle_probe_at_grpc_stream_end(response, &mut outcome)
            .into_body()
            .into_data_stream();
        upstream.send(Ok("data: {}\n\n")).unwrap();
        stream.next().await.unwrap().unwrap();
        if paused {
            tokio::time::sleep(Duration::from_secs(3700)).await;
        } else {
            assert!(
                tokio::time::timeout(Duration::from_secs(3000), stream.next())
                    .await
                    .is_err()
            );
            upstream.send(Ok("data: {}\n\n")).unwrap();
            stream.next().await.unwrap().unwrap();
            assert!(
                tokio::time::timeout(Duration::from_secs(700), stream.next())
                    .await
                    .is_err()
            );
            assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
        }
        failed_tx.send_replace(true);
        upstream.send(Ok("data: {\"error\":\"x\"}\n\n")).unwrap();
        stream.next().await.unwrap().unwrap();
        assert_eq!(worker.circuit_breaker().state(), CircuitState::Open);
    }
}

/// A gRPC stream that the router ended because the client stopped reading frees
/// the probe slot with no outcome, whichever side of the limit the reader is on.
#[tokio::test(start_paused = true)]
async fn grpc_client_stall_does_not_fail_the_probe() {
    use super::runtime::settle_probe_at_grpc_stream_end;
    use crate::backend::grpc::GrpcStreamTask;
    use crate::core::CircuitState;

    let router = create_test_regular_router();
    // A parsed chat stream reports the stall without a failure.
    for (paused, stalled, failed) in [
        (10, true, true),
        (3700, true, true),
        (10, true, false),
        (3700, true, false),
        (10, false, true),
        (3700, false, true),
    ] {
        let case = format!("paused={paused} stalled={stalled} failed={failed}");
        let worker = half_open_worker("grpc://worker:50051".to_string());
        let admission = worker.circuit_breaker().try_admit().unwrap();
        let mut outcome = Some(router.worker_outcome(worker.clone(), admission));
        let (upstream, body) =
            tokio::sync::mpsc::unbounded_channel::<Result<&str, std::io::Error>>();
        let (_failed, failed) = tokio::sync::watch::channel(failed);
        let mut response = Response::new(Body::from_stream(
            tokio_stream::wrappers::UnboundedReceiverStream::new(body),
        ));
        response.extensions_mut().insert(
            GrpcStreamTask::new(tokio::spawn(async {}))
                .with_failure(failed)
                .with_client_ended(Arc::new(stalled.into())),
        );
        let mut stream = settle_probe_at_grpc_stream_end(response, &mut outcome)
            .into_body()
            .into_data_stream();
        tokio::time::sleep(Duration::from_secs(paused)).await;
        upstream.send(Ok("data: {}\n\n")).unwrap();
        upstream.send(Ok("data: {\"error\":\"x\"}\n\n")).unwrap();
        drop(upstream);
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
        let breaker = worker.circuit_breaker();
        if stalled {
            assert_eq!(breaker.state(), CircuitState::HalfOpen, "{case}");
            assert!(breaker.can_admit(), "{case}: the slot is free");
            assert_eq!(breaker.stats().total_failures, 0, "{case}");
        } else {
            assert_eq!(breaker.state(), CircuitState::Open, "{case}");
        }
    }
}

/// Output that the client is not sent, such as reasoning it asked to leave out,
/// shows that the worker is generating. The limit still fails a worker whose
/// last output is a full limit old.
#[tokio::test(start_paused = true)]
async fn unsent_grpc_output_keeps_the_probe_alive() {
    use super::runtime::settle_probe_at_grpc_stream_end;
    use crate::backend::grpc::{GrpcStreamTask, LastOutput};
    use crate::core::CircuitState;

    // half_open_worker's limit is an hour; output comes every 1000 s.
    let router = create_test_regular_router();
    for (outputs, expected) in [
        (0, CircuitState::Open),
        (3, CircuitState::Open),
        (4, CircuitState::Closed),
    ] {
        let worker = half_open_worker("grpc://worker:50051".to_string());
        let admission = worker.circuit_breaker().try_admit().unwrap();
        let mut outcome = Some(router.worker_outcome(worker.clone(), admission));
        let last_output = LastOutput::default();
        let mut response = Response::new(Body::from_stream(futures_util::stream::pending::<
            Result<&str, std::io::Error>,
        >()));
        response.extensions_mut().insert(
            GrpcStreamTask::new(tokio::spawn(async {})).with_last_output(last_output.clone()),
        );
        let mut stream = settle_probe_at_grpc_stream_end(response, &mut outcome)
            .into_body()
            .into_data_stream();
        let worker_output = async {
            for _ in 0..outputs {
                tokio::time::sleep(Duration::from_secs(1000)).await;
                *last_output.lock() = Some(tokio::time::Instant::now());
            }
            std::future::pending::<()>().await
        };
        let read = tokio::time::timeout(Duration::from_secs(7100), stream.next());
        tokio::select! {
            read = read => assert!(read.is_err()),
            () = worker_output => {}
        }
        let state = worker.circuit_breaker().state();
        assert_eq!(state, expected, "{outputs} outputs");
    }
}

/// The limit through the real dispatch paths. A worker that sends no response
/// head, or stalls after its first chunk, fails after the limit, and one that
/// keeps streaming passes then. The waiting client gets the whole answer, which
/// changes nothing. A client that leaves first frees the slot.
#[tokio::test]
async fn dispatched_streaming_probe_is_settled_at_the_limit() {
    use crate::core::CircuitState::{Closed, HalfOpen, Open};

    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}], "stream": true,
    });
    let typed: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
    let run = async |transparent: bool, worker_does: &'static str, client_leaves: bool| {
        let case = format!("transparent={transparent} {worker_does} leaves={client_leaves}");
        let expected = if worker_does == "flows" { Closed } else { Open };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (release, released) = tokio::sync::watch::channel(false);
        let app = axum::Router::new().fallback(move || {
            let mut released = released.clone();
            async move {
                if worker_does == "sends no head" {
                    let _ = released.wait_for(|released| *released).await;
                }
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<&str, String>>();
                tokio::spawn(async move {
                    let _ = tx.send(Ok("data: 1\n\n"));
                    while !*released.borrow() {
                        tokio::select! {
                            _ = released.changed() => {}
                            _ = tokio::time::sleep(Duration::from_millis(50)),
                                if worker_does == "flows" =>
                            {
                                let _ = tx.send(Ok(": more\n\n"));
                            }
                        }
                    }
                    let _ = tx.send(Ok("data: [DONE]\n\n"));
                });
                Body::from_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
            }
        });
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut router = create_test_regular_router();
        router.worker_registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new(format!("http://{address}"), WorkerType::Regular)
                .with_circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(1),
                    window_duration: Duration::from_secs(60),
                }),
        );
        let breaker = worker.circuit_breaker();
        breaker.force_half_open_for_test();
        router.worker_registry.register(worker.clone());

        let mut request = {
            let (body, typed) = (body.clone(), typed.clone());
            tokio::spawn(async move {
                let path = "/v1/chat/completions";
                let response = if transparent {
                    router
                        .route_transparent(None, path, &Method::POST, body)
                        .await
                } else {
                    router.route_typed_request(None, &typed, path, None).await
                };
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), usize::MAX).await.unwrap()
            })
        };
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(breaker.state(), HalfOpen, "{case}");
        assert!(!breaker.can_admit(), "{case}");
        if client_leaves {
            request.abort();
            assert!((&mut request).await.unwrap_err().is_cancelled());
            tokio::time::timeout(Duration::from_secs(5), async {
                while !breaker.can_admit() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{case}: the slot was not freed"));
            let stats = breaker.stats();
            assert_eq!(stats.total_successes + stats.total_failures, 0, "{case}");
        } else {
            tokio::time::timeout(Duration::from_secs(5), async {
                while breaker.state() != expected {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{case}: not settled at the limit"));
            assert!(!request.is_finished(), "{case}: settled before the end");

            release.send_replace(true);
            let bytes = request.await.unwrap();
            assert!(bytes.starts_with(b"data: 1\n\n"), "{case}");
            assert!(bytes.ends_with(b"data: [DONE]\n\n"), "{case}");
            let stats = breaker.stats();
            assert_eq!(stats.total_successes + stats.total_failures, 1, "{case}");
        }
        server.abort();
    };
    for transparent in [false, true] {
        tokio::join!(
            run(transparent, "sends no head", false),
            run(transparent, "sends no head", true),
            run(transparent, "stalls", false),
            run(transparent, "stalls", true),
            run(transparent, "flows", false),
        );
    }
}

/// A gRPC producer reports its failure as an ordinary SSE frame before a clean
/// end of body; a probe must still count it as a failure.
#[tokio::test]
async fn grpc_streaming_probe_is_judged_when_its_stream_ends() {
    use super::runtime::settle_probe_at_grpc_stream_end;
    use crate::core::CircuitState;

    let router = create_test_regular_router();
    for (end, expected) in PROBE_STREAM_ENDS {
        let worker = half_open_worker("grpc://worker:50051".to_string());
        let admission = worker.circuit_breaker().try_admit().unwrap();
        let mut outcome = Some(router.worker_outcome(worker.clone(), admission));

        let (failed_tx, failed_rx) = tokio::sync::watch::channel(end == "error");
        let mut response = Response::new(Body::from("data: {}\n\n"));
        response.extensions_mut().insert(
            crate::backend::grpc::GrpcStreamTask::new(tokio::spawn(async {}))
                .with_failure(failed_rx),
        );
        let response = settle_probe_at_grpc_stream_end(response, &mut outcome);
        assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
        assert!(!worker.circuit_breaker().can_admit());

        if end == "client_gone" {
            drop(response);
            assert!(worker.circuit_breaker().can_admit());
        } else {
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
        }
        assert_eq!(worker.circuit_breaker().state(), expected, "{end}");
        drop(failed_tx);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BodyEnd {
    Complete,
    Broken,
    /// Stays open until the client leaves.
    Open,
}

/// Sends two requests to a worker whose 200 responses end as `end`, and returns
/// the worker with a breaker that opens after two failures in a row.
async fn breaker_after_two_bodies(
    end: BodyEnd,
    path: &'static str,
    stream: bool,
    transparent: bool,
) -> Arc<dyn Worker> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorker::new(
            format!("http://{}", listener.local_addr().unwrap()),
            WorkerType::Regular,
        )
        .with_circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        }),
    );
    let app = axum::Router::new().fallback(move || async move {
        let first = futures_util::stream::iter([Ok(bytes::Bytes::from_static(b"data: {}\n\n"))]);
        let last = futures_util::stream::once(async move {
            match end {
                BodyEnd::Complete => Ok(bytes::Bytes::from_static(b"data: [DONE]\n\n")),
                BodyEnd::Broken => {
                    // Let the first frame reach the router on its own.
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Err(std::io::Error::other("worker died"))
                }
                BodyEnd::Open => std::future::pending().await,
            }
        });
        Response::new(Body::from_stream(first.chain(last)))
    });
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut router = create_test_regular_router();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.retry_config.max_retries = 0;

    let payload = serde_json::json!({
        "model": "test", "stream": stream, "messages": [{"role": "user", "content": "hi"}],
    });
    for _ in 0..2 {
        let response = if transparent {
            router
                .route_transparent(None, path, &Method::POST, payload.clone())
                .await
        } else {
            let request: ChatCompletionRequest = serde_json::from_value(payload.clone()).unwrap();
            router.route_typed_request(None, &request, path, None).await
        };
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        if end == BodyEnd::Open {
            assert!(body.next().await.unwrap().is_ok());
        } else {
            while body.next().await.is_some() {}
        }
    }
    let breaker = worker.circuit_breaker();
    tokio::time::timeout(Duration::from_secs(5), async {
        while breaker.total_successes() + breaker.total_failures() < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("an outcome was never recorded");
    server.abort();
    worker
}

#[tokio::test]
async fn circuit_breaker_counts_a_2xx_when_its_body_ends() {
    for (path, stream, transparent) in [
        ("/v1/chat/completions", true, false),
        ("/v1/responses", true, true),
        ("/v1/responses", false, true),
    ] {
        for (end, successes, failures) in [
            (BodyEnd::Complete, 2, 0),
            (BodyEnd::Broken, 0, 2),
            // The client left first, which says nothing bad about the worker.
            (BodyEnd::Open, 2, 0),
        ] {
            let worker = breaker_after_two_bodies(end, path, stream, transparent).await;
            let breaker = worker.circuit_breaker();
            let case = format!("{path} stream={stream} transparent={transparent} {end:?}");
            assert_eq!(breaker.total_successes(), successes, "{case}");
            assert_eq!(breaker.total_failures(), failures, "{case}");
            assert_eq!(worker.is_available(), failures == 0, "{case}");
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RestOfBody {
    /// More data than the client will ever read.
    Flood,
    /// Small frames that end well within the request timeout.
    Steady,
    /// As `Steady`, but too much data for the socket buffers to hold.
    SteadyLarge,
    /// Nothing, and the body stays open.
    Silent,
}

/// Starts a worker that answers 200 with one chunk and then `rest`, and a router
/// that gives requests one second.
async fn router_with_body(rest: RestOfBody) -> (Router, Arc<dyn Worker>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        format!("http://{}", listener.local_addr().unwrap()),
        WorkerType::Regular,
    ));
    let app = axum::Router::new().fallback(move || async move {
        let frame = bytes::Bytes::from_static(b"data: {}\n\n");
        let first = futures_util::stream::iter([Ok::<_, std::io::Error>(frame.clone())]);
        Response::new(match rest {
            RestOfBody::Flood => {
                let chunk = bytes::Bytes::from(vec![b'x'; 64 * 1024]);
                Body::from_stream(
                    first.chain(futures_util::stream::repeat_with(move || Ok(chunk.clone()))),
                )
            }
            RestOfBody::Steady => Body::from_stream(first.chain(
                futures_util::stream::iter(0..12).then(move |_| {
                    let frame = frame.clone();
                    async move {
                        tokio::time::sleep(Duration::from_millis(70)).await;
                        Ok(frame)
                    }
                }),
            )),
            RestOfBody::SteadyLarge => {
                let chunk = bytes::Bytes::from(vec![b'x'; 1024 * 1024]);
                Body::from_stream(
                    first.chain(futures_util::stream::iter(0..40).then(move |_| {
                        let chunk = chunk.clone();
                        async move {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                            Ok(chunk)
                        }
                    })),
                )
            }
            RestOfBody::Silent => Body::from_stream(first.chain(futures_util::stream::pending())),
        })
    });
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut router = create_test_regular_router();
    router.client = Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
        .unwrap();
    router.worker_registry = Arc::new(WorkerRegistry::new());
    router.worker_registry.register(worker.clone());
    router.retry_config.max_retries = 0;
    (router, worker)
}

/// The request timeout keeps running while a slow client holds up the reads, so
/// it can expire on a healthy worker.
#[tokio::test]
async fn circuit_breaker_blames_a_body_timeout_on_whoever_was_slow() {
    for (transparent, probe) in [(false, false), (false, true), (true, false), (true, true)] {
        for (rest, client_pause_ms, worker_failed) in [
            (RestOfBody::Flood, 1500, false),
            // Most of the time went into waiting for frames, but the timeout
            // expired during the pause.
            (RestOfBody::Steady, 1100, false),
            (RestOfBody::Silent, 0, true),
            // The client paused for longer, but was back before the timeout.
            (RestOfBody::Silent, 600, true),
        ] {
            let case =
                format!("transparent={transparent} probe={probe} {rest:?} pause={client_pause_ms}");
            let (router, worker) = router_with_body(rest).await;
            if probe {
                worker.circuit_breaker().force_half_open_for_test();
            }
            let payload = serde_json::json!({
                "model": "test", "stream": true, "messages": [{"role": "user", "content": "hi"}],
            });
            let path = "/v1/chat/completions";
            let response = if transparent {
                router
                    .route_transparent(None, path, &Method::POST, payload)
                    .await
            } else {
                let request: ChatCompletionRequest = serde_json::from_value(payload).unwrap();
                router.route_typed_request(None, &request, path, None).await
            };
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.into_body().into_data_stream();
            assert!(body.next().await.unwrap().is_ok());
            tokio::time::sleep(Duration::from_millis(client_pause_ms)).await;
            // The timed-out body repeats its error, so stop at the first one.
            let ended = async { while body.next().await.is_some_and(|item| item.is_ok()) {} };
            tokio::time::timeout(Duration::from_secs(10), ended)
                .await
                .unwrap_or_else(|_| panic!("the request timeout never ended the body: {case}"));
            let breaker = worker.circuit_breaker();
            assert_eq!(
                (breaker.total_successes(), breaker.total_failures()),
                match (worker_failed, probe) {
                    (true, _) => (0, 1),
                    (false, false) => (1, 0),
                    // A slow client is no evidence that the worker recovered.
                    (false, true) => (0, 0),
                },
                "{case}"
            );
            assert!(worker_failed || breaker.can_admit(), "{case}: slot is held");
        }
    }
}

/// Here the server decides when to read the body. It must stop only after a
/// chunk it can't send, never while the worker is being waited for.
#[tokio::test]
async fn circuit_breaker_ignores_a_body_timeout_during_connection_backpressure() {
    for http2 in [false, true] {
        for (rest, client_pause_ms, worker_failed) in [
            (RestOfBody::SteadyLarge, 1500, false),
            (RestOfBody::Silent, 600, true),
        ] {
            let case = format!("http2={http2} {rest:?}");
            let (router, worker) = router_with_body(rest).await;
            let router = Arc::new(router);
            let app = axum::Router::new().fallback(move || {
                let router = router.clone();
                async move {
                    let payload =
                        serde_json::json!({"model": "test", "stream": true, "input": "hi"});
                    router
                        .route_transparent(None, "/v1/responses", &Method::POST, payload)
                        .await
                }
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            let client = Client::builder();
            let client = if http2 {
                client.http2_prior_knowledge()
            } else {
                client.http1_only()
            };
            let response = client.build().unwrap().post(url).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.bytes_stream();
            assert!(body.next().await.unwrap().is_ok());
            tokio::time::sleep(Duration::from_millis(client_pause_ms)).await;
            let cut_off = async {
                while let Some(item) = body.next().await {
                    if item.is_err() {
                        return true;
                    }
                }
                false
            };
            let cut_off = tokio::time::timeout(Duration::from_secs(10), cut_off).await;
            assert_eq!(
                cut_off,
                Ok(true),
                "the request timeout did not expire: {case}"
            );
            let breaker = worker.circuit_breaker();
            assert_eq!(
                (breaker.total_successes(), breaker.total_failures()),
                if worker_failed { (0, 1) } else { (1, 0) },
                "{case}"
            );
            server.abort();
        }
    }
}

/// Program scheduling reads a whole JSON body before answering. A client that
/// leaves during the read must not make the outcome disappear.
#[tokio::test]
async fn circuit_breaker_counts_a_cancelled_buffered_read() {
    for probe in [false, true] {
        let (mut router, worker) = router_with_body(RestOfBody::Silent).await;
        if probe {
            worker.circuit_breaker().force_half_open_for_test();
        }
        router.client = Client::new();
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(
            ProgramSchedulerConfig::default(),
        )));
        let payload = serde_json::json!({
            "model": "test", "messages": [{"role": "user", "content": "hi"}],
            "vllm_xargs": {"agentic_context": {"program_id": "p", "expected_resume": false}},
        });
        let request =
            router.route_transparent(None, "/v1/chat/completions", &Method::POST, payload);
        let cancelled = tokio::time::timeout(Duration::from_secs(1), request).await;
        assert!(cancelled.is_err(), "the body was not buffered");
        let breaker = worker.circuit_breaker();
        assert_eq!(
            (breaker.total_successes(), breaker.total_failures()),
            if probe { (0, 0) } else { (1, 0) }
        );
        assert!(breaker.can_admit(), "a probe frees its slot");
    }
}
