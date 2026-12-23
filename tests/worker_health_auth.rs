#![cfg(all(feature = "cpu", feature = "ready"))]

use std::sync::{Arc, Mutex};

use axum::{
    http::{HeaderMap, StatusCode},
    routing::get,
};
use vllm_router_rs::{
    config::RouterConfig,
    core::{DPAwareWorker, HealthConfig, Worker, WorkerType},
    protocols::worker_spec::WorkerConfigRequest,
    routers::{http::pd_router::PdRouterBase, router_manager::RouterManager},
    server::AppContext,
};

struct HealthServer {
    url: String,
    requests: Arc<Mutex<Vec<Option<String>>>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for HealthServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl HealthServer {
    async fn new(key: Option<&str>, endpoint: &str) -> Self {
        Self::with_authorization(key.map(|key| format!("Bearer {key}")), endpoint).await
    }

    async fn with_authorization(expected: Option<String>, endpoint: &str) -> Self {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = requests.clone();
        let app = axum::Router::new().route(
            endpoint,
            get(move |headers: HeaderMap| {
                let captured = captured.clone();
                let expected = expected.clone();
                async move {
                    let actual = headers
                        .get("authorization")
                        .map(|v| v.to_str().unwrap().to_owned());
                    let matches = actual == expected;
                    captured.lock().unwrap().push(actual);
                    if matches {
                        StatusCode::OK
                    } else {
                        StatusCode::UNAUTHORIZED
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            url,
            requests,
            task,
        }
    }

    fn assert_requests(&self, key: Option<&str>) {
        let requests = self.requests.lock().unwrap();
        assert!(!requests.is_empty());
        let expected = key.map(|key| format!("Bearer {key}"));
        assert!(requests.iter().all(|actual| actual == &expected));
    }
}

fn context(key: Option<&str>, dp_size: usize, endpoint: &str) -> Arc<AppContext> {
    Arc::new(
        AppContext::new(
            RouterConfig {
                api_key: key.map(str::to_owned),
                intra_node_data_parallel_size: dp_size,
                worker_startup_timeout_secs: 1,
                worker_startup_check_interval_secs: 1,
                health_check: vllm_router_rs::config::HealthCheckConfig {
                    endpoint: endpoint.into(),
                    ..Default::default()
                },
                ..Default::default()
            },
            reqwest::Client::new(),
            10,
            None,
            vec![],
        )
        .unwrap(),
    )
}

async fn check_pd_health(key: Option<&str>, dp_size: usize, endpoint: &str) {
    let prefill = HealthServer::new(key, endpoint).await;
    let decode = HealthServer::new(key, endpoint).await;
    let added_prefill = HealthServer::new(key, endpoint).await;
    let added_decode = HealthServer::new(key, endpoint).await;
    let ctx = context(key, dp_size, endpoint);
    let router = PdRouterBase::new(
        vec![(prefill.url.clone(), None)],
        vec![decode.url.clone()],
        &ctx,
    )
    .await
    .unwrap();
    router
        .add_prefill_server(added_prefill.url.clone(), None)
        .await
        .unwrap();
    router
        .add_decode_server(added_decode.url.clone())
        .await
        .unwrap();
    let workers = ctx.worker_registry.get_all();
    assert!(!workers.is_empty());
    for worker in workers.iter() {
        worker.check_health_async().await.unwrap();
    }
    for server in [&prefill, &decode, &added_prefill, &added_decode] {
        server.assert_requests(key);
    }
}

#[tokio::test]
async fn pd_health_auth_sends_key_to_startup_runtime_and_dynamic_workers() {
    check_pd_health(Some("worker-key"), 1, "/health").await;
    check_pd_health(Some("worker-key"), 2, "/readyz").await;
}

#[tokio::test]
async fn pd_health_auth_without_key_sends_no_header() {
    check_pd_health(None, 1, "/health").await;
}

#[tokio::test]
async fn dp_worker_periodic_health_uses_prefixed_endpoint_with_userinfo() {
    // The URL's "probe" username produces Basic auth for "probe:".
    let server =
        HealthServer::with_authorization(Some("Basic cHJvYmU6".into()), "/prefix/readyz").await;
    let host = server.url.strip_prefix("http://").unwrap();
    let worker = DPAwareWorker::new(
        format!("http://probe@{host}/prefix/"),
        1,
        2,
        WorkerType::Regular,
    )
    .with_health_config(HealthConfig {
        endpoint: "/readyz".into(),
        ..Default::default()
    });

    worker.check_health_async().await.unwrap();
}

fn igw_context(key: Option<&str>, endpoint: &str) -> (Arc<AppContext>, RouterManager) {
    let ctx = context(key, 1, endpoint);
    let manager = RouterManager::new(
        ctx.router_config.clone(),
        ctx.client.clone(),
        ctx.worker_registry.clone(),
        ctx.policy_registry.clone(),
    );
    (ctx, manager)
}

fn igw_registration(url: &str, role: &str) -> WorkerConfigRequest {
    serde_json::from_value(serde_json::json!({
        "url": url,
        "model_id": "test-model",
        "worker_type": role
    }))
    .unwrap()
}

#[tokio::test]
async fn igw_periodic_health_failure_redacts_private_url_components() {
    // Close the connection before sending a response to trigger a transport error.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://probe-user:probe-pass@{addr}/prefix");
    let (ctx, manager) = igw_context(None, "/readyz?probe_token=private#details");
    manager
        .add_worker(igw_registration(&url, "regular"))
        .await
        .unwrap();
    let worker = ctx.worker_registry.get_by_url(&url).unwrap();
    tokio::spawn(async move {
        drop(listener.accept().await.unwrap());
    });
    let error = worker.check_health_async().await.unwrap_err().to_string();

    for private in [
        "probe_token",
        "private",
        "details",
        "probe-user",
        "probe-pass",
    ] {
        assert!(!error.contains(private), "{error}");
    }
    assert!(
        error.contains(&format!("http://{addr}/prefix/readyz")),
        "{error}"
    );
}

/// Dynamic IGW registration accepts arbitrary destinations, so it must not forward the shared router credential.
#[tokio::test]
async fn igw_registered_workers_do_not_forward_router_credentials() {
    let key = Some("worker-key");
    let (ctx, manager) = igw_context(key, "/health");
    for role in ["regular", "prefill", "decode"] {
        let server = HealthServer::new(key, "/health").await;
        manager
            .add_worker(igw_registration(&server.url, role))
            .await
            .unwrap();
        let worker = ctx.worker_registry.get_by_url(&server.url).unwrap();
        assert!(worker.check_health_async().await.is_err());
        server.assert_requests(None);
    }
}
