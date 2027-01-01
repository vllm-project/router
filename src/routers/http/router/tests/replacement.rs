#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::config::{PolicyConfig, RouterConfig};
use crate::protocols::worker_spec::WorkerConfigRequest;
use crate::routers::router_manager::{RouterId, RouterManager};
use serde_json::json;
use std::sync::atomic::AtomicUsize;
use tokio::sync::{mpsc, oneshot};

async fn replacement_router(policy: PolicyConfig, managed: bool) -> (Arc<Router>, RouterManager) {
    let ctx = history_context(RouterConfig {
        policy,
        enable_igw: managed,
        kv_aware_session_affinity_ttl_secs: Some(300),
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

#[derive(Clone, Copy)]
enum SourceReply {
    Available,
    Empty,
    Unsupported,
    Failed,
}

struct Probes {
    pause: Arc<Mutex<Option<&'static str>>>,
    gates: mpsc::UnboundedReceiver<oneshot::Sender<()>>,
    layout_status: Arc<Mutex<StatusCode>>,
    source_reply: Arc<Mutex<SourceReply>>,
    source_calls: Arc<AtomicUsize>,
    server: tokio::task::JoinHandle<()>,
    publisher: NativePublisher,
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
        let source_reply = Arc::new(Mutex::new(SourceReply::Available));
        let source_calls = Arc::new(AtomicUsize::new(0));
        let layout_status = Arc::new(Mutex::new(StatusCode::OK));
        let app = axum::Router::new().fallback({
            let pause = pause.clone();
            let layout_status = layout_status.clone();
            let source_reply = source_reply.clone();
            let source_calls = source_calls.clone();
            move |uri: axum::http::Uri| async move {
                if uri.path() == "/kv_event_sources" {
                    source_calls.fetch_add(1, Ordering::Relaxed);
                }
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
                    "/kv_event_sources" => match *source_reply.lock() {
                        SourceReply::Available => Json(sources).into_response(),
                        SourceReply::Empty => Json(json!({})).into_response(),
                        SourceReply::Unsupported => StatusCode::NOT_FOUND.into_response(),
                        SourceReply::Failed => StatusCode::SERVICE_UNAVAILABLE.into_response(),
                    },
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
            source_reply,
            source_calls,
            server,
            publisher,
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
            *probes.source_reply.lock() = SourceReply::Failed;
            manager.add_worker(request(&url)).await.unwrap();
            *probes.source_reply.lock() = SourceReply::Available;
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
async fn failed_managed_probe_stops_retrying_after_empty_report() {
    check_empty_retry(false).await;
}

#[tokio::test]
async fn cancelled_managed_probe_stops_retrying_after_empty_report() {
    check_empty_retry(true).await;
}

async fn check_empty_retry(cancel: bool) {
    let (url, mut probes) = Probes::start(false).await;
    *probes.layout_status.lock() = StatusCode::NOT_FOUND;
    let (router, manager) = replacement_router(test_kv_policy_config(), true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let add = manager.add_worker(request(&url));
    if cancel {
        drop(probes.hold("/kv_event_sources", add).await);
    } else {
        *probes.source_reply.lock() = SourceReply::Failed;
        add.await.unwrap();
    }
    assert_eq!(probes.source_calls.load(Ordering::Relaxed), 1);
    *probes.source_reply.lock() = SourceReply::Empty;
    // The first refresh must retry. Expiring the interval again must do no I/O.
    for _ in 0..2 {
        supervisor.force_refresh_for_test(&url);
        assert!(supervisor.refresh_discovered_workers().await.is_empty());
        assert_eq!(probes.source_calls.load(Ordering::Relaxed), 2);
    }
    assert!(router.worker_registry.get_by_url(&url).is_some());
    assert!(supervisor.match_provider_for_worker(&url).is_none());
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
    let policy = static_policy(&url, &sources, 16, topic);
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

#[tokio::test]
async fn unsupported_source_preserves_managed_affinity() {
    check_load_only_affinity(SourceReply::Unsupported).await;
}

#[tokio::test]
async fn empty_source_list_preserves_managed_affinity() {
    check_load_only_affinity(SourceReply::Empty).await;
}

#[tokio::test]
async fn failed_probe_followed_by_no_source_preserves_managed_affinity() {
    check_load_only_affinity(SourceReply::Failed).await;
}

async fn check_load_only_affinity(reply: SourceReply) {
    let (url, probes) = Probes::start(false).await;
    *probes.source_reply.lock() = reply;
    *probes.layout_status.lock() = StatusCode::NOT_FOUND;
    let (router, manager) = replacement_router(test_kv_policy_config(), true).await;
    manager.add_worker(request(&url)).await.unwrap();
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let workers = [router.worker_registry.get_by_url(&url).unwrap()];
    let policy = router.policy_registry.get_default_policy();
    let kv = kv_aware_policy(policy.as_ref()).unwrap();
    let request: CompletionRequest = serde_json::from_value(json!({
        "model":"model", "prompt":[1], "session_id":"load-only"
    }))
    .unwrap();
    let key = AffinityKey::from_identity(
        resolve_affinity_identity(None, request.affinity_identity())
            .unwrap()
            .unwrap(),
        "model",
    );
    let receipt = kv
        .select_worker_with_receipt(&workers, Some(&[1]), None, None, Some(&key), &[])
        .unwrap();
    drop(RequestLoadGuard::from_selection(
        workers[0].clone(),
        Some((receipt, None)),
        true,
        None,
    ));
    let bound = || {
        kv_aware_ops(policy.as_ref())
            .unwrap()
            .has_affinity(&workers, None, None, &key)
    };
    assert!(bound(), "expected an initial binding");
    if matches!(reply, SourceReply::Failed) {
        // This time the retry really runs but has no provider to publish.
        *probes.source_reply.lock() = SourceReply::Unsupported;
    }
    supervisor.force_refresh_for_test(&url);
    let changed = supervisor.refresh_discovered_workers().await;
    Router::publish_kv_changes(
        supervisor,
        &router.worker_registry,
        &router.policy_registry,
        router.completion_history,
        |base| changed.contains_key(base),
    );
    assert!(bound(), "a no-op refresh invalidated an active session");
    assert!(changed.is_empty());
    supervisor.shutdown();
    probes.server.abort();
}

fn static_policy(
    url: &str,
    sources: &serde_json::Value,
    block_size: u32,
    topic: &str,
) -> PolicyConfig {
    let mut policy = test_kv_policy_config();
    if let PolicyConfig::KvAware {
        static_kv_event_sources,
        ..
    } = &mut policy
    {
        **static_kv_event_sources = serde_json::from_value(json!({(url): {
            "endpoints": [sources["0"]["endpoint"]],
            "replay_endpoints": [sources["0"]["replay_endpoint"]],
            "block_size": block_size, "model": "model", "hybrid": plain_native_layout("model", 0, block_size, topic)
        }}))
        .unwrap();
    }
    policy
}

#[tokio::test]
async fn managed_static_source_recovers_after_a_failed_verification() {
    let (url, probes) = Probes::start(false).await;
    let topic = "kv/replacement";
    let policy = static_policy(&url, &probes.publisher.sources(0, topic), 8, topic);
    let (router, manager) = replacement_router(policy, true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    let bound = || supervisor.match_provider_for_worker(&url).is_some();
    manager.add_worker(request(&url)).await.unwrap();
    assert!(bound());
    *probes.source_reply.lock() = SourceReply::Failed;
    manager.add_worker(request(&url)).await.unwrap();
    assert!(!bound(), "the replacement must not inherit old credit");
    *probes.source_reply.lock() = SourceReply::Available;
    supervisor.force_refresh_for_test(&url);
    supervisor.refresh_discovered_workers().await;
    assert!(
        bound(),
        "a transient verification failure must be recoverable"
    );
    supervisor.shutdown();
    probes.server.abort();
}

#[tokio::test]
async fn managed_replacement_preserves_a_retry_until_the_first_layout() {
    let (url, probes) = Probes::start(false).await;
    let (router, manager) = replacement_router(test_kv_policy_config(), true).await;
    let supervisor = router.kv_index_supervisor.as_ref().unwrap();
    *probes.source_reply.lock() = SourceReply::Failed;
    manager.add_worker(request(&url)).await.unwrap();
    *probes.source_reply.lock() = SourceReply::Available;
    *probes.layout_status.lock() = StatusCode::SERVICE_UNAVAILABLE;
    manager.add_worker(request(&url)).await.unwrap();
    assert!(supervisor.match_provider_for_worker(&url).is_none());
    *probes.layout_status.lock() = StatusCode::OK;
    supervisor.force_refresh_for_test(&url);
    supervisor.refresh_discovered_workers().await;
    assert!(supervisor.match_provider_for_worker(&url).is_some());
    supervisor.shutdown();
    probes.server.abort();
}
