#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::config::{PolicyConfig, RouterConfig};
use crate::protocols::worker_spec::WorkerConfigRequest;
use crate::routers::router_manager::{RouterId, RouterManager};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

async fn replacement_router(policy: PolicyConfig, managed: bool) -> (Arc<Router>, RouterManager) {
    let ctx = history_context(RouterConfig {
        policy,
        enable_igw: managed,
        worker_startup_timeout_secs: 5,
        ..Default::default()
    });
    let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
    // Each test drives reconciliation explicitly, including expiry of the retry interval.
    router.kv_reconcile_handle.as_ref().unwrap().abort();
    let manager = RouterManager::new(
        ctx.router_config.clone(),
        ctx.client.clone(),
        ctx.worker_registry.clone(),
        ctx.policy_registry.clone(),
    );
    manager.register_router(RouterId::new("http-regular".into()), router.clone());
    (router, manager)
}

fn request(url: &str) -> WorkerConfigRequest {
    serde_json::from_value(json!({
        "url": url, "model_id": "model", "labels": {"served_model_aliases": "model"}
    }))
    .unwrap()
}

struct Probes {
    pause: Arc<Mutex<Option<&'static str>>>,
    gates: mpsc::UnboundedReceiver<oneshot::Sender<()>>,
    layout_status: Arc<Mutex<StatusCode>>,
    source_status: Arc<Mutex<StatusCode>>,
    server: tokio::task::JoinHandle<()>,
    _publisher: NativePublisher,
}

impl Probes {
    async fn start(tail_drop: bool) -> (String, Self) {
        let publisher = NativePublisher::new();
        let topic = "kv/replacement";
        let sources = publisher.sources(0, topic);
        let mut layout = plain_native_layout("model", 0, 8, topic);
        if tail_drop {
            layout["ranks"][0]["speculative_tokens"] = json!(1);
            layout["ranks"][0]["tail_drop_groups"] = json!([0]);
        }
        let (paused, gates) = mpsc::unbounded_channel();
        let pause = Arc::new(Mutex::new(None::<&'static str>));
        let source_status = Arc::new(Mutex::new(StatusCode::OK));
        let layout_status = Arc::new(Mutex::new(StatusCode::OK));
        let app = axum::Router::new().fallback({
            let pause = pause.clone();
            let layout_status = layout_status.clone();
            let source_status = source_status.clone();
            move |uri: axum::http::Uri| async move {
                let hold = pause.lock().take_if(|path| *path == uri.path()).is_some();
                if hold {
                    let (resume, wait) = oneshot::channel();
                    paused.send(resume).unwrap();
                    let _ = wait.await;
                }
                let status = *layout_status.lock();
                match uri.path() {
                    "/health" => StatusCode::OK.into_response(),
                    "/get_server_info" => Json(json!({
                        "model_id": "model", "instance_id": "same", "kv_block_size": 8
                    }))
                    .into_response(),
                    "/kv_event_sources" => (*source_status.lock(), Json(sources)).into_response(),
                    "/kv_routing_capabilities" if status.is_success() => {
                        Json(layout).into_response()
                    }
                    "/kv_routing_capabilities" => status.into_response(),
                    "/v1/models" => Json(json!({"data": [{"id": "model"}]})).into_response(),
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let (url, server) = spawn_mock_http_worker(app).await;
        let probes = Self {
            pause,
            gates,
            layout_status,
            source_status,
            server,
            _publisher: publisher,
        };
        (url, probes)
    }

    async fn hold(
        &mut self,
        path: &'static str,
        add: impl std::future::Future,
    ) -> oneshot::Sender<()> {
        *self.pause.lock() = Some(path);
        tokio::select! {
            _ = add => panic!("add completed before {path}"),
            gate = self.gates.recv() => gate.unwrap(),
            _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("waiting for {path}"),
        }
    }
}

#[tokio::test]
async fn cancelled_managed_probe_recovers_tail_drop_layout() {
    managed_recovery(true).await;
}

#[tokio::test]
async fn managed_plain_layout_recovers_after_503() {
    managed_recovery(false).await;
}

async fn managed_recovery(cancel: bool) {
    let (url, mut probes) = Probes::start(cancel).await;
    let (router, manager) = replacement_router(test_kv_policy_config(), true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    manager.add_worker(request(&url)).await.unwrap();
    let first = router.worker_registry.get_by_url(&url).unwrap();
    assert!(supervisor.match_provider_for_worker(&url).is_some());

    let replacement = manager.add_worker(request(&url));
    if cancel {
        // Passing the future by value drops it as soon as the server receives the probe.
        drop(probes.hold("/kv_event_sources", replacement).await);
    } else {
        *probes.layout_status.lock() = StatusCode::SERVICE_UNAVAILABLE;
        let mut replacement = std::pin::pin!(replacement);
        let resume = probes
            .hold("/kv_routing_capabilities", &mut replacement)
            .await;
        resume.send(()).unwrap();
        replacement.await.unwrap();
        *probes.layout_status.lock() = StatusCode::OK;
    }
    let current = router.worker_registry.get_by_url(&url).unwrap();
    assert!(!Arc::ptr_eq(&first, &current));
    supervisor.force_refresh_for_test(&url);
    supervisor.refresh_discovered_workers().await;
    assert!(supervisor.match_provider_for_worker(&url).is_some());
    assert!(supervisor.workers_have_cache_bindings([(url.as_str(), 0)].into_iter()));
    supervisor.shutdown();
    probes.server.abort();
}

#[tokio::test]
async fn managed_cancel_recovers_even_without_a_previous_descriptor() {
    let (url, mut probes) = Probes::start(false).await;
    let (router, manager) = replacement_router(test_kv_policy_config(), true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    for failed_first_add in [false, true] {
        if failed_first_add {
            *probes.source_status.lock() = StatusCode::SERVICE_UNAVAILABLE;
            manager.add_worker(request(&url)).await.unwrap();
            *probes.source_status.lock() = StatusCode::OK;
        }
        drop(
            probes
                .hold("/kv_event_sources", manager.add_worker(request(&url)))
                .await,
        );
        assert!(router.worker_registry.get_by_url(&url).is_some());
        assert!(supervisor.match_provider_for_worker(&url).is_none());
        supervisor.force_refresh_for_test(&url);
        supervisor.refresh_discovered_workers().await;
        assert!(supervisor.match_provider_for_worker(&url).is_some());
        manager.remove_worker_from_registry(&url).unwrap();
    }
    supervisor.shutdown();
    probes.server.abort();
}

#[tokio::test]
async fn cancelled_second_direct_add_does_not_supersede_the_first() {
    let (url, mut probes) = Probes::start(true).await;
    let (router, _) = replacement_router(test_kv_policy_config(), false).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let mut first = std::pin::pin!(router.add_worker(&url));
    let resume = probes.hold("/v1/models", &mut first).await;
    *probes.layout_status.lock() = StatusCode::NOT_FOUND;
    drop(probes.hold("/v1/models", router.add_worker(&url)).await);
    assert!(router.worker_registry.get_by_url(&url).is_none());

    *probes.layout_status.lock() = StatusCode::OK;
    resume.send(()).unwrap();
    first.await.unwrap();
    assert!(router.worker_registry.get_by_url(&url).is_some());
    assert!(supervisor.match_provider_for_worker(&url).is_some());
    router.remove_worker(&url);
    assert!(supervisor.match_provider_for_worker(&url).is_none());

    // With no surviving add, cancellation must not leave a subscription behind.
    drop(probes.hold("/v1/models", router.add_worker(&url)).await);
    supervisor.refresh_discovered_workers().await;
    assert!(router.worker_registry.get_by_url(&url).is_none());
    assert!(supervisor.match_provider_for_worker(&url).is_none());
    supervisor.shutdown();
    probes.server.abort();
}

#[tokio::test]
async fn managed_replacement_cannot_bypass_incompatible_hash_when_metrics_fail() {
    let publisher = NativePublisher::new();
    let topic = "kv/hash";
    let sources = publisher.sources(0, topic);
    let origin = Arc::new(Mutex::new(("initial", "sha256")));
    let app = axum::Router::new().fallback({
        let origin = origin.clone();
        let sources = sources.clone();
        move |uri: axum::http::Uri| async move {
            let (boot, hash) = *origin.lock();
            match uri.path() {
                "/health" => StatusCode::OK.into_response(),
                "/server_info" if boot == "unknown" => StatusCode::SERVICE_UNAVAILABLE.into_response(),
                "/server_info" => Json(json!({"vllm_config": {
                    "instance_id": boot,
                    "model_config": {"model": "model"},
                    "cache_config": {"block_size": 16, "prefix_caching_hash_algo": hash},
                    "parallel_config": {"data_parallel_size": 1}
                }}))
                .into_response(),
                "/metrics" if boot != "initial" => {
                    StatusCode::SERVICE_UNAVAILABLE.into_response()
                }
                "/metrics" => format!(
                    r#"vllm:cache_config_info{{engine="0",block_size="16",prefix_caching_hash_algo="{hash}"}} 1.0"#
                )
                .into_response(),
                "/kv_event_sources" => Json(sources).into_response(),
                "/v1/models" => Json(json!({"data": [{"id": "model"}]})).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let (url, server) = spawn_mock_http_worker(app).await;
    let mut policy = test_kv_policy_config();
    if let PolicyConfig::KvAware {
        static_kv_event_sources,
        ..
    } = &mut policy
    {
        **static_kv_event_sources = serde_json::from_value(json!({&url: {
            "endpoints": [sources["0"]["endpoint"]],
            "replay_endpoints": [sources["0"]["replay_endpoint"]],
            "block_size": 16, "model": "model", "hybrid": plain_native_layout("model", 0, 16, topic)
        }}))
        .unwrap();
    }
    let (router, manager) = replacement_router(policy, true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    for (boot, hash, expected) in [
        ("initial", "sha256", false),
        ("replacement", "sha256", false),
        ("replacement", "sha256_cbor", false),
        ("unknown", "sha256_cbor", false),
        ("compatible", "sha256_cbor", true),
    ] {
        *origin.lock() = (boot, hash);
        manager.add_worker(request(&url)).await.unwrap();
        assert!(router.worker_registry.get_by_url(&url).is_some());
        let bound = supervisor.workers_have_cache_bindings([(url.as_str(), 0)].into_iter());
        assert_eq!(bound, expected, "{boot}");
    }
    supervisor.shutdown();
    server.abort();
}
