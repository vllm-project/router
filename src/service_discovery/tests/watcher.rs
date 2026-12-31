use super::*;
use crate::routers::router_manager::RouterManager;
use http::{Request, Response, Uri};
use kube::client::Body;
use serde_json::{json, Value};
use std::{collections::BTreeSet, io::ErrorKind};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

type Reply = oneshot::Sender<Response<Body>>;

struct MockApi(mpsc::Receiver<(Uri, Reply)>);

impl MockApi {
    fn new() -> (Client, Self) {
        let (tx, rx) = mpsc::channel(1);
        let service = tower::service_fn(move |request: Request<Body>| {
            let tx = tx.clone();
            async move {
                assert_eq!(request.method(), "GET");
                let (reply, response) = oneshot::channel();
                tx.send((request.uri().clone(), reply)).await.unwrap();
                response.await
            }
        });
        (Client::new(service, "default"), Self(rx))
    }

    // A new HTTP request means kube-runtime has yielded all events from the
    // preceding response and the discovery loop has finished processing them.
    async fn next(&mut self, watch: bool, page: Option<&str>) -> Reply {
        let (uri, reply) = time::timeout(Duration::from_secs(20), self.0.recv())
            .await
            .expect("watcher did not request the next page or watch")
            .unwrap();
        assert_eq!(uri.path(), "/api/v1/pods");
        let query: HashMap<_, _> =
            url::form_urlencoded::parse(uri.query().unwrap_or("").as_bytes()).collect();
        assert_eq!(
            query.get("watch").map(|v| v.as_ref()),
            watch.then_some("true"),
            "{uri}"
        );
        assert_eq!(query.get("continue").map(|v| v.as_ref()), page, "{uri}");
        reply
    }
}

fn respond(reply: Reply, status: u16, value: Value) {
    // Newline termination mirrors the event framing of a Kubernetes watch.
    let body = Body::from(format!("{value}\n").into_bytes());
    reply
        .send(Response::builder().status(status).body(body).unwrap())
        .unwrap();
}

fn list(reply: Reply, version: &str, page: Option<&str>, pods: &[Pod]) {
    respond(
        reply,
        200,
        json!({"apiVersion":"v1", "kind":"PodList",
        "metadata":{"resourceVersion":version, "continue":page}, "items":pods}),
    );
}

fn status(code: u16, reason: &str) -> Value {
    json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"reason":reason,"message":reason})
}

fn gone(reply: Reply) {
    respond(
        reply,
        200,
        json!({"type":"ERROR","object":status(410, "Gone")}),
    );
}

fn pod(name: &str, ip: &str) -> Pod {
    let mut pod = create_pd_k8s_pod(name, ip, "worker", None);
    pod.metadata.uid = Some(format!("{name}-uid"));
    pod.metadata.resource_version = Some("1".into());
    pod
}

fn config(port: u16) -> ServiceDiscoveryConfig {
    ServiceDiscoveryConfig {
        enabled: true,
        port,
        check_interval: Duration::ZERO,
        selector: HashMap::from([("app".into(), "vllm".into())]),
        ..Default::default()
    }
}

// Discovery uses one configured port for every Pod, so different worker
// identities must use different IPs, not different ports on the same IP.
pub(super) async fn bind_worker_listeners(
    test: &str,
    extra_ips: &[&str],
) -> Option<(u16, Vec<TcpListener>)> {
    let first = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = first.local_addr().unwrap().port();
    let mut listeners = vec![first];
    for &ip in extra_ips {
        match TcpListener::bind((ip, port)).await {
            Ok(listener) => listeners.push(listener),
            Err(err) if err.kind() == ErrorKind::AddrNotAvailable => {
                eprintln!("Skipping {test}: loopback address {ip} is unavailable ({err})");
                return None;
            }
            Err(err) => panic!("failed to bind worker fixture at {ip}:{port}: {err}"),
        }
    }
    Some((port, listeners))
}

fn workers(
    port: u16,
    listeners: Vec<TcpListener>,
) -> (Arc<dyn RouterTrait>, ServiceDiscoveryConfig) {
    for listener in listeners {
        tokio::spawn(async move {
            let app = axum::Router::new()
                .fallback(|| async { axum::Json(json!({"data":[{"id":"mock-model"}]})) });
            axum::serve(listener, app).await.unwrap();
        });
    }
    let settings = crate::config::RouterConfig::default();
    let policies = crate::policies::PolicyRegistry::new(settings.policy.clone());
    let router = RouterManager::new(
        settings,
        reqwest::Client::builder().no_proxy().build().unwrap(),
        Arc::new(crate::core::WorkerRegistry::new()),
        Arc::new(policies),
    );
    (Arc::new(router), config(port))
}

fn assert_routes(router: &Arc<dyn RouterTrait>, port: u16, ips: &[&str]) {
    let expected = ips
        .iter()
        .map(|ip| format!("http://{ip}:{port}"))
        .collect::<BTreeSet<_>>();
    let urls = router.get_worker_urls();
    assert_eq!(urls.len(), expected.len(), "unexpected routes: {urls:?}");
    assert_eq!(urls.into_iter().collect::<BTreeSet<_>>(), expected);
}

#[tokio::test]
async fn watcher_commits_only_a_complete_pod_list() {
    let Some((port, listeners)) = bind_worker_listeners(
        "watcher_commits_only_a_complete_pod_list",
        &["127.0.0.2", "127.0.0.3"],
    )
    .await
    else {
        return;
    };
    let (router, config) = workers(port, listeners);
    let (client, mut api) = MockApi::new();
    let watcher = spawn_pod_watcher(client, config, router.clone());
    let (a, b, c) = (
        pod("a", "127.0.0.1"),
        pod("b", "127.0.0.2"),
        pod("c", "127.0.0.3"),
    );
    let both = ["127.0.0.1", "127.0.0.2"];

    list(
        api.next(false, None).await,
        "1",
        None,
        &[a.clone(), b.clone()],
    );
    let watch = api.next(true, None).await;
    assert_routes(&router, port, &both);
    gone(watch); // No DELETED event for b.
    let relist = api.next(false, None).await;
    assert_routes(&router, port, &both);
    list(relist, "2", None, std::slice::from_ref(&a));
    let watch = api.next(true, None).await;
    assert_routes(&router, port, &["127.0.0.1"]);

    // Restore b, then attempt a paginated relist while b is still routed.
    gone(watch);
    list(api.next(false, None).await, "3", None, &[a.clone(), b]);
    gone(api.next(true, None).await);
    list(api.next(false, None).await, "4", Some("page2"), &[c]);
    let second = api.next(false, Some("page2")).await;
    assert_routes(&router, port, &both);
    respond(second, 500, status(500, "InternalError"));
    let retry = api.next(false, None).await;
    assert_routes(&router, port, &both);
    respond(retry, 500, status(500, "InternalError"));
    let retry = api.next(false, None).await;
    assert_routes(&router, port, &both);
    list(retry, "5", None, &[a]);
    let _watch = api.next(true, None).await;
    assert_routes(&router, port, &["127.0.0.1"]); // c from the abandoned page is absent.
    watcher.abort();
    assert!(watcher.await.unwrap_err().is_cancelled());
}

#[tokio::test(start_paused = true)]
async fn watcher_backoff_resets_only_after_a_complete_list() {
    let (client, mut api) = MockApi::new();
    let interval = Duration::from_millis(200);
    let config = ServiceDiscoveryConfig {
        check_interval: interval,
        ..config(8000)
    };
    let watcher = spawn_pod_watcher(client, config, create_test_router().await);
    let first = api.next(false, None).await;
    let start = time::Instant::now();
    respond(first, 500, status(500, "InternalError"));
    let retry = api.next(false, None).await;
    assert_eq!(start.elapsed(), Duration::from_secs(1) + interval);

    list(retry, "1", Some("next"), &[]);
    let second = api.next(false, Some("next")).await;
    let start = time::Instant::now();
    respond(second, 500, status(500, "InternalError"));
    let retry = api.next(false, None).await;
    assert_eq!(start.elapsed(), Duration::from_secs(2) + interval);

    list(retry, "2", None, &[]);
    let watch = api.next(true, None).await;
    let start = time::Instant::now();
    gone(watch);
    let _retry = api.next(false, None).await;
    assert_eq!(start.elapsed(), Duration::from_secs(1) + interval);
    watcher.abort();
    assert!(watcher.await.unwrap_err().is_cancelled());
}

#[tokio::test]
async fn apply_and_relist_evictions_reach_the_registry() {
    let Some((port, listeners)) = bind_worker_listeners(
        "apply_and_relist_evictions_reach_the_registry",
        &["127.0.0.2"],
    )
    .await
    else {
        return;
    };
    let (router, config) = workers(port, listeners);
    let mut membership = PodMembership::default();
    let tracked = PodTracker::default();
    let a = pod("a", "127.0.0.1");
    let mut moved = a.clone();
    moved.status.as_mut().unwrap().pod_ip = Some("127.0.0.2".into());
    let mut unready = moved.clone();
    unready
        .status
        .as_mut()
        .unwrap()
        .conditions
        .as_mut()
        .unwrap()[0]
        .status = "False".into();
    let mut deselected = a.clone();
    deselected.metadata.labels = None;
    let mut terminating = moved.clone();
    terminating.metadata.deletion_timestamp = Some(Time(chrono::Utc::now()));
    let b = pod("b", "127.0.0.2");
    let mut terminating_b = b.clone();
    terminating_b.metadata.deletion_timestamp = terminating.metadata.deletion_timestamp.clone();
    let alias = pod("alias", "127.0.0.1");
    for (event, expected) in [
        (Event::Apply(a.clone()), vec!["127.0.0.1"]),
        (Event::Apply(moved.clone()), vec!["127.0.0.2"]),
        (Event::Apply(unready), vec![]),
        (Event::Apply(a.clone()), vec!["127.0.0.1"]),
        (Event::Apply(deselected.clone()), vec![]),
        (Event::Apply(moved), vec!["127.0.0.2"]),
        (Event::Apply(terminating), vec![]),
        (Event::Apply(a.clone()), vec!["127.0.0.1"]),
        (Event::Apply(b), vec!["127.0.0.1", "127.0.0.2"]),
        (Event::Init, vec!["127.0.0.1", "127.0.0.2"]),
        (
            Event::InitApply(terminating_b),
            vec!["127.0.0.1", "127.0.0.2"],
        ),
        (Event::InitApply(deselected), vec!["127.0.0.1", "127.0.0.2"]),
    ] {
        process_watch_event(event, &mut membership, &config, &tracked, &router).await;
        assert_routes(&router, config.port, &expected);
    }
    assert_eq!(
        membership.snapshot.exclusions.get("/a"),
        Some(&"ineligible")
    );
    assert_eq!(
        membership.snapshot.exclusions.get("/b"),
        Some(&"terminating")
    );

    for (event, expected) in [
        (Event::InitDone, vec![]),
        (Event::Apply(a.clone()), vec!["127.0.0.1"]),
        (Event::Apply(alias), vec!["127.0.0.1"]),
        (Event::Delete(a), vec!["127.0.0.1"]),
        (Event::Init, vec!["127.0.0.1"]),
        (Event::InitDone, vec![]),
    ] {
        process_watch_event(event, &mut membership, &config, &tracked, &router).await;
        assert_routes(&router, config.port, &expected);
    }
}

#[tokio::test]
async fn relist_keeps_the_incumbent_and_retries_failed_registration() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let healthy = Arc::new(AtomicBool::new(false));
    let available = healthy.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let config = config(listener.local_addr().unwrap().port());
    tokio::spawn(async move {
        let app = axum::Router::new().fallback(move || {
            let status = if available.load(Ordering::Relaxed) {
                http::StatusCode::OK
            } else {
                http::StatusCode::SERVICE_UNAVAILABLE
            };
            async move { status }
        });
        axum::serve(listener, app).await.unwrap();
    });
    let router = create_test_router().await;
    let tracked = PodTracker::default();
    let mut membership = PodMembership::default();
    let incumbent = pod("z", "127.0.0.1");
    let alias = pod("a", "127.0.0.1");
    process_watch_event(
        Event::Apply(incumbent.clone()),
        &mut membership,
        &config,
        &tracked,
        &router,
    )
    .await;
    assert_routes(&router, config.port, &[]);
    assert!(tracked.lock().unwrap().is_empty());

    healthy.store(true, Ordering::Relaxed);
    for event in [
        Event::Init,
        Event::InitApply(incumbent.clone()),
        Event::InitDone,
    ] {
        process_watch_event(event, &mut membership, &config, &tracked, &router).await;
    }
    assert_routes(&router, config.port, &["127.0.0.1"]);
    // The lexicographically earlier alias must not displace an installed owner.
    for event in [
        Event::Init,
        Event::InitApply(alias),
        Event::InitApply(incumbent),
        Event::InitDone,
    ] {
        process_watch_event(event, &mut membership, &config, &tracked, &router).await;
    }
    assert_routes(&router, config.port, &["127.0.0.1"]);
    assert_eq!(tracked.lock().unwrap()["/z"].uid.as_deref(), Some("z-uid"));
}

#[tokio::test]
async fn missing_ip_withdraws_only_the_matching_claim() {
    let first = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (router, config) = workers(first.local_addr().unwrap().port(), vec![first]);
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let owner = pod("owner", "127.0.0.1");
    let alias = pod("alias", "127.0.0.1");
    let mut missing = alias.clone();
    missing.metadata.labels = None;
    missing.status.as_mut().unwrap().pod_ip = None;
    for event in [
        Event::Apply(owner.clone()),
        Event::Apply(alias.clone()),
        Event::Apply(missing.clone()),
        Event::Delete(owner),
    ] {
        process_watch_event(event, &mut state, &config, &tracked, &router).await;
    }
    assert_routes(&router, config.port, &[]);
    let mut replacement = alias;
    replacement.metadata.uid = Some("current".into());
    for event in [Event::Apply(replacement.clone()), Event::Apply(missing)] {
        process_watch_event(event, &mut state, &config, &tracked, &router).await;
    }
    assert_eq!(state.claims.pods["/alias"].uid.as_deref(), Some("current"));
    assert_routes(&router, config.port, &["127.0.0.1"]);
    replacement.status.as_mut().unwrap().pod_ip = None;
    process_watch_event(
        Event::Apply(replacement),
        &mut state,
        &config,
        &tracked,
        &router,
    )
    .await;
    assert_routes(&router, config.port, &[]);
}

#[tokio::test]
async fn relist_retires_changed_registrations_before_any_health_check() {
    use crate::routers::http::vllm_pd_router::VllmPDRouter;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Semaphore;

    let pause = Arc::new(AtomicBool::new(false));
    let release = Arc::new(Semaphore::new(0));
    let (entered, mut requests) = mpsc::unbounded_channel();
    let Some((port, listeners)) = bind_worker_listeners(
        "relist_retires_changed_registrations_before_any_health_check",
        &["127.0.0.2"],
    )
    .await
    else {
        return;
    };
    for listener in listeners {
        let (pause, release, entered) = (pause.clone(), release.clone(), entered.clone());
        let app = axum::Router::new().fallback(move |uri: Uri| {
            let (pause, release, entered) = (pause.clone(), release.clone(), entered.clone());
            async move {
                if uri.path() == "/health" && pause.load(Ordering::Relaxed) {
                    entered.send(()).unwrap();
                    release.acquire().await.unwrap().forget();
                }
                axum::Json(json!({}))
            }
        });
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }
    let config = ServiceDiscoveryConfig {
        port,
        ..create_pd_config()
    };
    // Exercise UID-only and role-only replacements independently of iteration order.
    for role_change in [false, true] {
        let ctx = test_context();
        let router: Arc<dyn RouterTrait> =
            Arc::new(VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap());
        let mut membership = PodMembership::default();
        let tracked = PodTracker::default();
        let pods = [("a", "127.0.0.1"), ("b", "127.0.0.2")];
        for (name, ip) in pods {
            process_watch_event(
                Event::Apply(create_pd_k8s_pod(name, ip, "prefill", None)),
                &mut membership,
                &config,
                &tracked,
                &router,
            )
            .await;
        }
        assert_eq!(ctx.worker_registry.get_prefill_workers().len(), 2);
        process_watch_event(Event::Init, &mut membership, &config, &tracked, &router).await;
        for (name, ip) in pods {
            let role = if role_change { "decode" } else { "prefill" };
            let mut replacement = create_pd_k8s_pod(name, ip, role, None);
            if !role_change {
                replacement.metadata.uid = Some(format!("{name}-replacement"));
            }
            process_watch_event(
                Event::InitApply(replacement),
                &mut membership,
                &config,
                &tracked,
                &router,
            )
            .await;
        }
        pause.store(true, Ordering::Relaxed);
        let commit =
            process_watch_event(Event::InitDone, &mut membership, &config, &tracked, &router);
        tokio::pin!(commit);
        tokio::select! {
            () = &mut commit => panic!("expected replacement health check"),
            request = time::timeout(Duration::from_secs(4),requests.recv()) => request.unwrap().unwrap(),
        }
        assert!(router.get_worker_urls().is_empty());
        pause.store(false, Ordering::Relaxed);
        release.add_permits(1);
        commit.await;
        let installed = if role_change {
            ctx.worker_registry.get_decode_workers()
        } else {
            ctx.worker_registry.get_prefill_workers()
        };
        assert_eq!(installed.len(), 2);
    }
}
