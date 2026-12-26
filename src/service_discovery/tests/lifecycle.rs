use super::*;
use crate::core::WorkerType;
use crate::routers::http::vllm_pd_router::VllmPDRouter;

// Use independent labels so a Pod can match both selectors during a rollout.
fn pd_config(port: u16) -> ServiceDiscoveryConfig {
    ServiceDiscoveryConfig {
        port,
        decode_selector: HashMap::from([("decode".into(), "yes".into())]),
        ..create_pd_config()
    }
}

fn with_decode_label(mut pod: Pod) -> Pod {
    pod.metadata
        .labels
        .as_mut()
        .unwrap()
        .insert("decode".into(), "yes".into());
    pod
}

fn capture_warnings() -> (tempfile::NamedTempFile, tracing::subscriber::DefaultGuard) {
    let log = tempfile::NamedTempFile::new().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(log.reopen().unwrap())
        .finish();
    (log, tracing::subscriber::set_default(subscriber))
}

#[tokio::test]
async fn startup_warns_once_only_for_overlapping_pd_selectors() {
    let (_, router, _) = pd_pool().await;
    let mut broad = create_pd_config();
    broad.prefill_selector.remove("component");
    let mut single = create_pd_config();
    single.decode_selector.clear();

    for (config, expected) in [(broad, 1), (create_pd_config(), 0), (single, 0)] {
        let (log, _guard) = capture_warnings();
        // The warning precedes client setup. On hosts with a kubeconfig, stop
        // the watcher before yielding to it on this current-thread runtime.
        match start_service_discovery(config, router.clone()).await {
            Ok(watcher) => watcher.abort(),
            Err(kube::Error::Api(e)) => panic!("valid selectors rejected: {e:?}"),
            Err(_) => {} // No Kubernetes credentials required.
        }
        let output = std::fs::read_to_string(log.path()).unwrap();
        let messages: Vec<_> = output
            .lines()
            .filter(|line| line.contains("may overlap"))
            .collect();
        assert_eq!(messages.len(), expected, "{output}");
        assert!(
            messages.iter().all(|line| line.contains("WARN")),
            "{output}"
        );
    }
}

#[tokio::test]
async fn identical_selectors_fail_before_kubernetes_client_setup() {
    let mut config = create_pd_config();
    config.decode_selector.clone_from(&config.prefill_selector);
    let (_, router, _) = pd_pool().await;
    let error = start_service_discovery(config, router).await.unwrap_err();
    assert!(error.to_string().contains("identical selectors"), "{error}");
}

#[tokio::test]
async fn direct_watcher_rejects_invalid_modes_before_client_setup() {
    let regular = create_test_router().await;
    let (_, pd, pd_config) = pd_pool().await;
    let regular_config = ServiceDiscoveryConfig {
        enabled: true,
        selector: [("app".into(), "vllm".into())].into(),
        ..Default::default()
    };
    let empty = ServiceDiscoveryConfig {
        enabled: true,
        ..Default::default()
    };
    for (router, config, reason) in [
        (regular.clone(), empty, "non-empty selector"),
        (regular, pd_config, "pd_mode"),
        (pd, regular_config, "pd_mode"),
    ] {
        let error = start_service_discovery(config, router).await.unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[tokio::test]
async fn zmq_router_rejects_kubernetes_watcher_before_client_setup() {
    let router = Arc::new(
        VllmPDRouter::new(vec![], vec![], Some("127.0.0.1:0".into()), &test_context())
            .await
            .unwrap(),
    );
    // The caller can set the watcher's mode independently of the router.
    for pd_mode in [true, false] {
        let config = ServiceDiscoveryConfig {
            pd_mode,
            selector: [("app".into(), "vllm".into())].into(),
            ..create_pd_config()
        };
        let error = start_service_discovery(config, router.clone())
            .await
            .unwrap_err();
        let kube::Error::Api(response) = error else {
            panic!("expected a configuration error before client setup, got {error}");
        };
        assert_eq!(response.reason, "ConfigurationError");
        assert!(response.message.contains("ZMQ"), "{}", response.message);
    }
}

async fn start_dp_worker() -> u16 {
    start_worker_with_metrics(2, 2).await
}

// The first probe is for static registration. Subsequent probes are from discovery.
async fn start_worker_with_metrics(initial: usize, subsequent: usize) -> u16 {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let engines = Arc::new(AtomicUsize::new(initial));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let app = axum::Router::new()
            .route(
                "/metrics",
                axum::routing::get(move || {
                    let count = engines.swap(subsequent, Ordering::Relaxed);
                    async move {
                        if count == 0 {
                            return Err(axum::http::StatusCode::SERVICE_UNAVAILABLE);
                        }
                        Ok((0..count)
                            .map(|rank| format!("vllm:requests{{engine=\"{rank}\"}} 0\n"))
                            .collect::<String>())
                    }
                }),
            )
            .fallback(|| async { axum::Json(serde_json::json!({})) });
        axum::serve(listener, app).await.unwrap();
    });
    port
}

async fn pd_pool() -> (
    Arc<crate::server::AppContext>,
    Arc<dyn RouterTrait>,
    ServiceDiscoveryConfig,
) {
    let port = start_dp_worker().await;
    let ctx = test_context();
    let router: Arc<dyn RouterTrait> =
        Arc::new(VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap());
    (ctx, router, pd_config(port))
}

#[tokio::test]
async fn endpoint_conflict_names_the_registered_rank() {
    let port = start_worker_with_metrics(4, 2).await;
    let base = format!("http://127.0.0.1:{port}");
    let pin = format!("{base}@3");
    let ctx = test_context();
    let router = VllmPDRouter::new(vec![(pin.clone(), None)], vec![], None, &ctx)
        .await
        .unwrap();
    let original_counts = ctx.policy_registry.get_worker_counts();
    let error = router.add_prefill_server(base, None).await.unwrap_err();
    assert!(error.to_string().contains(&pin), "{error}");
    assert_eq!(ctx.policy_registry.get_worker_counts(), original_counts);
}

#[tokio::test]
async fn overlapping_pod_cannot_withdraw_static_prefill_ranks() {
    let port = start_dp_worker().await;
    let config = pd_config(port);
    let ctx = test_context();
    let url = format!("http://127.0.0.1:{port}");
    let router: Arc<dyn RouterTrait> = Arc::new(
        VllmPDRouter::new(vec![(url, None)], vec![], None, &ctx)
            .await
            .unwrap(),
    );
    let original = ctx.worker_registry.get_prefill_workers();
    assert_eq!(original.len(), 2);
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let pod = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", None);
    let mut unready = pod.clone();
    unready.status.as_mut().unwrap().conditions = None;

    // The Pod can claim this IP, but a duplicate add never grants ownership of the ranks.
    for (update, eligible) in [
        (pod.clone(), true),
        (with_decode_label(pod.clone()), false),
        (pod, true),
        (unready, false),
    ] {
        process_watch_event(Event::Apply(update), &mut state, &config, &tracked, &router).await;
        assert_eq!(state.claims.pods.contains_key("/worker"), eligible);
        assert!(tracked.lock().unwrap().is_empty());
        for worker in &original {
            let registered = ctx.worker_registry.get_by_url(worker.url()).unwrap();
            assert!(Arc::ptr_eq(worker, &registered));
        }
    }
}

#[tokio::test]
async fn discovery_cannot_claim_a_static_endpoint_across_roles_or_dp_sizes() {
    // A failed initial probe uses the default DP=1. The reverse direction also
    // matters when the only existing registration is a nonzero pinned rank.
    for (initial, subsequent, suffix) in [(0, 2, ""), (2, 1, ""), (4, 2, "@3")] {
        let port = start_worker_with_metrics(initial, subsequent).await;
        let config = pd_config(port);
        let ctx = test_context();
        let url = format!("http://127.0.0.1:{port}{suffix}");
        let router: Arc<dyn RouterTrait> = Arc::new(
            VllmPDRouter::new(vec![(url, None)], vec![], None, &ctx)
                .await
                .unwrap(),
        );
        let original = ctx.worker_registry.get_prefill_workers();
        let original_counts = ctx.policy_registry.get_worker_counts();
        assert_eq!(
            original.len(),
            if suffix.is_empty() { initial.max(1) } else { 1 }
        );
        let mut state = PodMembership::default();
        let tracked = PodTracker::default();
        let decode = with_decode_label(create_pd_k8s_pod("worker", "127.0.0.1", "decode", None));
        let mut unready = decode.clone();
        unready.status.as_mut().unwrap().conditions = None;
        for event in [
            Event::Init,
            Event::InitApply(decode.clone()),
            Event::InitDone,
            Event::Apply(unready),
            Event::Apply(decode.clone()),
            Event::Delete(decode),
        ] {
            process_watch_event(event, &mut state, &config, &tracked, &router).await;
            assert!(
                tracked.lock().unwrap().is_empty(),
                "initial engine metrics {initial}{suffix}, discovered DP {subsequent}"
            );
            assert!(ctx.worker_registry.get_decode_workers().is_empty());
            assert_eq!(ctx.policy_registry.get_worker_counts(), original_counts);
            for worker in &original {
                assert!(Arc::ptr_eq(
                    worker,
                    &ctx.worker_registry.get_by_url(worker.url()).unwrap()
                ));
            }
        }
    }
}

#[tokio::test]
async fn role_changes_and_ambiguity_reconcile_the_actual_pd_pools() {
    let (ctx, router, config) = pd_pool().await;
    let prefill = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", Some(9001));
    let both = with_decode_label(prefill.clone());
    let mut decode = both.clone();
    decode.metadata.labels.as_mut().unwrap().remove("component");
    let mut unready = decode.clone();
    unready.status.as_mut().unwrap().conditions = None;
    let p = Some(WorkerType::Prefill {
        bootstrap_port: Some(9001),
    });
    let d = Some(WorkerType::Decode);
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    for (event, expected) in [
        (Event::Apply(both.clone()), None),
        (Event::Apply(prefill.clone()), p.clone()),
        (Event::Apply(both.clone()), None),
        (Event::Apply(decode.clone()), d.clone()),
        (Event::Apply(unready), None),
        (Event::Apply(decode.clone()), d.clone()),
        (Event::Apply(prefill), p),
        (Event::Apply(decode), d.clone()),
        (Event::Init, d.clone()),
        (Event::InitApply(both), d),
        (Event::InitDone, None),
    ] {
        process_watch_event(event, &mut state, &config, &tracked, &router).await;
        let mut workers = ctx.worker_registry.get_prefill_workers();
        workers.extend(ctx.worker_registry.get_decode_workers());
        let counts = ctx.policy_registry.get_worker_counts();
        // One discovery registration owns both DP ranks.
        assert_eq!(
            tracked.lock().unwrap().len(),
            usize::from(expected.is_some())
        );
        if let Some(role) = expected {
            assert_eq!(workers.len(), 2);
            assert_eq!(counts.get(workers[0].model_id()), Some(&2));
            assert!(workers.iter().all(|worker| worker.worker_type() == role));
            let ranks: BTreeSet<_> = workers.iter().map(|worker| worker.dp_rank()).collect();
            assert_eq!(ranks, BTreeSet::from([Some(0), Some(1)]));
        } else {
            assert!(workers.is_empty());
            assert!(counts.is_empty());
        }
    }
}

#[tokio::test]
async fn same_name_ambiguous_replacement_follows_delete_or_completed_relist() {
    let (ctx, router, config) = pd_pool().await;
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let old = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", None);
    let mut new = old.clone();
    new.metadata.uid = Some("replacement".into());
    let both = with_decode_label(new.clone());
    let a = old.metadata.uid.as_deref();
    let b = new.metadata.uid.as_deref();

    for (event, expected_uid) in [
        // An ordered watch deletes the old incarnation before applying the new one.
        (Event::Apply(old.clone()), a),
        (Event::Delete(old.clone()), None),
        (Event::Apply(both.clone()), None),
        // If Delete was missed, a different UID alone cannot establish recency.
        (Event::Apply(old.clone()), a),
        (Event::Apply(both.clone()), a),
        (Event::Init, a),
        (Event::InitApply(both.clone()), a),
        (Event::Init, a), // interrupted list
        (Event::InitApply(both), a),
        (Event::InitDone, None),
        // Delayed old events cannot evict the replacement once it is eligible.
        (Event::Apply(new.clone()), b),
        (Event::Delete(old.clone()), b),
        (Event::Apply(with_decode_label(old.clone())), b),
    ] {
        process_watch_event(event, &mut state, &config, &tracked, &router).await;
        assert_eq!(
            tracked
                .lock()
                .unwrap()
                .get("/worker")
                .and_then(|p| p.uid.as_deref()),
            expected_uid
        );
        assert_eq!(
            ctx.worker_registry.get_prefill_workers().len(),
            if expected_uid.is_some() { 2 } else { 0 }
        );
        assert!(ctx.worker_registry.get_decode_workers().is_empty());
    }
}

#[tokio::test]
async fn unready_dual_match_warns_once_and_withdraws_all_ranks() {
    let (ctx, router, config) = pd_pool().await;
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let mut pod = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", None);
    pod.metadata.namespace = Some("inference".into());
    process_watch_event(
        Event::Apply(pod.clone()),
        &mut state,
        &config,
        &tracked,
        &router,
    )
    .await;
    assert_eq!(ctx.worker_registry.get_prefill_workers().len(), 2);

    pod.status.as_mut().unwrap().conditions = None;
    let (log, _guard) = capture_warnings();
    process_watch_event(
        Event::Apply(with_decode_label(pod)),
        &mut state,
        &config,
        &tracked,
        &router,
    )
    .await;
    assert!(tracked.lock().unwrap().is_empty());
    assert!(ctx.worker_registry.get_prefill_workers().is_empty());
    assert!(ctx.worker_registry.get_decode_workers().is_empty());
    let output = std::fs::read_to_string(log.path()).unwrap();
    let warnings: Vec<_> = output
        .lines()
        .filter(|line| line.contains("matches both"))
        .collect();
    assert_eq!(warnings.len(), 1, "{output}");
    assert!(warnings[0].contains("namespace=\"inference\""));
    assert!(warnings[0].contains("pod=\"worker\""));
    assert!(warnings[0].contains("Kubernetes discovery"));
}

#[tokio::test]
async fn disabled_discovery_leaves_static_and_manual_workers_available() {
    use crate::routers::http::router::Router;

    let mut urls = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        urls.push(format!("http://{}", listener.local_addr().unwrap()));
        tokio::spawn(async move {
            let app = axum::Router::new().fallback(|| async { axum::Json(serde_json::json!({})) });
            axum::serve(listener, app).await.unwrap();
        });
    }
    let router: Arc<dyn RouterTrait> = Arc::new(
        Router::new(vec![urls[0].clone()], &test_context())
            .await
            .unwrap(),
    );
    assert!(
        start_service_discovery(ServiceDiscoveryConfig::default(), router.clone())
            .await
            .is_err()
    );
    router.add_worker(&urls[1]).await.unwrap();
    let mut registered = router.get_worker_urls();
    registered.sort();
    urls.sort();
    assert_eq!(registered, urls);
}

// Check the actual HTTP destinations, including a role swap without an IP change.
#[tokio::test]
async fn completion_follows_the_new_roles_after_relabeling() {
    use axum::{http::StatusCode, routing::post, Json};
    use serde_json::{json, Value};

    let Some((port, listeners)) = watcher::bind_worker_listeners(
        "completion_follows_the_new_roles_after_relabeling",
        &["127.0.0.2"],
    )
    .await
    else {
        return;
    };
    let calls = Arc::new(Mutex::new(Vec::new()));
    for (name, listener) in ["a", "b"].into_iter().zip(listeners) {
        let seen = calls.clone();
        let app = axum::Router::new()
            .route(
                "/v1/completions",
                post(move |Json(body): Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        let params = &body["kv_transfer_params"];
                        let prefill = params["do_remote_decode"] == true;
                        let decode = params["do_remote_prefill"] == true;
                        seen.lock().unwrap().push((name, prefill, decode));
                        Json(json!({
                            "choices": [{"text":"ok","index":0,"finish_reason":"stop"}],
                            "kv_transfer_params": {"do_remote_prefill": true}
                        }))
                    }
                }),
            )
            .fallback(|| async { Json(json!({})) });
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }
    let ctx = test_context();
    let router: Arc<dyn RouterTrait> =
        Arc::new(VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap());
    let config = pd_config(port);
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let request =
        serde_json::from_value(json!({"model":"test","prompt":"hi","max_tokens":4})).unwrap();
    let mut apply = async |pod| {
        process_watch_event(Event::Apply(pod), &mut state, &config, &tracked, &router).await;
    };
    let a = ("a", "127.0.0.1");
    let b = ("b", "127.0.0.2");
    for ((p, p_ip), (d, d_ip)) in [(a, b), (b, a)] {
        let mut prefill = create_pd_k8s_pod(p, p_ip, "prefill", None);
        prefill.metadata.uid = Some(p.into());
        let mut decode = create_pd_k8s_pod(d, d_ip, "decode", None);
        decode.metadata.uid = Some(d.into());
        apply(prefill.clone()).await;
        apply(with_decode_label(decode)).await;

        // An annotation-only update must leave the NIXL worker in service.
        let before = ctx.worker_registry.get_prefill_workers();
        let mut annotated = create_pd_k8s_pod(p, p_ip, "prefill", Some(9002));
        annotated.metadata.uid.clone_from(&prefill.metadata.uid);
        apply(annotated).await;
        let after = ctx.worker_registry.get_prefill_workers();
        assert!(Arc::ptr_eq(&before[0], &after[0]));

        let response = router.route_completion(None, &request, None).await;
        assert!(response.status().is_success(), "{}", response.status());
        assert_eq!(
            calls.lock().unwrap().drain(..).collect::<Vec<_>>(),
            [(p, true, false), (d, false, true)]
        );

        // With no eligible prefill, even the remaining decode must see no traffic.
        let mut unready = prefill.clone();
        unready
            .status
            .as_mut()
            .unwrap()
            .conditions
            .as_mut()
            .unwrap()[0]
            .status = "False".into();
        for excluded in [with_decode_label(prefill.clone()), unready] {
            apply(excluded).await;
            let response = router.route_completion(None, &request, None).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(calls.lock().unwrap().is_empty());
            apply(prefill.clone()).await;
            assert_eq!(ctx.worker_registry.get_prefill_workers().len(), 1);
        }
    }
}
