#![cfg(all(feature = "cpu", feature = "ready"))]

use std::{
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    extract::State,
    http::{header::LOCATION, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
};

struct RouterProcess(Child);

impl Drop for RouterProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

type ProbeCall = (Value, oneshot::Sender<Response>);

fn one_token() -> Response {
    Json(json!({
        "choices": [{"text":"x","finish_reason":"length"}],
        "usage": {"completion_tokens":1},
    }))
    .into_response()
}

fn sample(text: &str, key: &str) -> f64 {
    text.lines()
        .find_map(|line| {
            let (metric, value) = line.split_once(' ')?;
            (metric == key).then(|| value.parse().unwrap())
        })
        .unwrap_or_default()
}

#[tokio::test]
async fn worker_canary_cli_rejects_an_interval_outside_the_clock_range() {
    let mut router = tokio::process::Command::new(env!("CARGO_BIN_EXE_vllm-router"));
    router.kill_on_drop(true).args([
        "--worker-urls",
        "http://127.0.0.1:1",
        "--worker-canary-interval-secs",
        &u64::MAX.to_string(),
    ]);
    let output = tokio::time::timeout(Duration::from_secs(10), router.output())
        .await
        .expect("invalid configuration should fail before worker startup")
        .unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        error.contains("--worker-canary-interval-secs is too large"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn worker_canary_cli_controls_readiness_after_threshold_and_exports_results() {
    tokio::time::timeout(Duration::from_secs(30), async {
        let (calls, mut pending) = mpsc::channel(4);
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/completions",
                post(
                    |State(calls): State<mpsc::Sender<ProbeCall>>,
                     Json(body): Json<Value>| async move {
                        let (tx, rx) = oneshot::channel();
                        calls.send((body, tx)).await.unwrap();
                        rx.await
                            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                    },
                ),
            )
            .with_state(calls);
        let worker = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let worker_url = format!("http://{}", worker.local_addr().unwrap());
        let _worker = tokio::spawn(async move { axum::serve(worker, app).await.unwrap() });

        let redirected_calls = Arc::new(AtomicUsize::new(0));
        let target = Router::new()
            .route(
                "/v1/completions",
                post(
                    |State(redirected_calls): State<Arc<AtomicUsize>>| async move {
                        redirected_calls.fetch_add(1, Ordering::Relaxed);
                        one_token()
                    },
                ),
            )
            .with_state(redirected_calls.clone());
        let target_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let location = format!(
            "http://{}/v1/completions",
            target_listener.local_addr().unwrap()
        );
        let _target =
            tokio::spawn(async move { axum::serve(target_listener, target).await.unwrap() });
        let redirect = || {
            (
                StatusCode::TEMPORARY_REDIRECT,
                [(LOCATION, location.clone())],
            )
                .into_response()
        };

        let api_port = portpicker::pick_unused_port().unwrap();
        let metrics_port = loop {
            let port = portpicker::pick_unused_port().unwrap();
            if port != api_port {
                break port;
            }
        };
        let _router = RouterProcess(
            Command::new(env!("CARGO_BIN_EXE_vllm-router"))
                .args([
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &api_port.to_string(),
                    "--worker-urls",
                    &worker_url,
                    "--policy",
                    "round_robin",
                    "--prometheus-host",
                    "127.0.0.1",
                    "--prometheus-port",
                    &metrics_port.to_string(),
                    "--worker-canary-interval-secs",
                    "1",
                    "--health-check-interval-secs",
                    "1",
                    "--health-failure-threshold",
                    "2",
                    "--health-success-threshold",
                    "2",
                    "--worker-startup-check-interval",
                    "1",
                ])
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let client = reqwest::Client::new();
        let metrics_url = format!("http://127.0.0.1:{metrics_port}/metrics");
        let readiness_url = format!("http://127.0.0.1:{api_port}/readiness");
        for (response, expected_ok, expected_failed, healthy) in [
            (one_token(), 1., 0., true),
            (redirect(), 1., 1., true),
            (redirect(), 1., 2., false),
            (one_token(), 2., 2., false),
            (one_token(), 3., 2., true),
        ] {
            let (mut body, reply) = pending.recv().await.unwrap();
            // A generic Completions backend may reject unknown fields. Apart
            // from the optional model, the entire request uses this shape.
            body.as_object_mut().unwrap().remove("model");
            assert_eq!(
                body,
                json!({"prompt":"hi","max_tokens":1,"temperature":0,"stream":false})
            );
            reply.send(response).unwrap();
            loop {
                let scrape = client
                    .get(&metrics_url)
                    .send()
                    .await
                    .unwrap()
                    .text()
                    .await
                    .unwrap();
                let ok = sample(&scrape, "vllm_router_worker_canary_total{result=\"ok\"}");
                let failed = sample(
                    &scrape,
                    "vllm_router_worker_canary_total{result=\"failed\"}",
                );
                if ok + failed >= expected_ok + expected_failed {
                    assert_eq!(redirected_calls.load(Ordering::Relaxed), 0);
                    assert_eq!((ok, failed), (expected_ok, expected_failed));
                    assert!(sample(&scrape, "vllm_router_worker_idle_seconds") >= 1.);
                    assert!(!scrape.lines().any(|line| line
                        .starts_with("vllm_router_requests_total{route=\"/v1/completions\"")));
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let response = client.get(&readiness_url).send().await.unwrap();
            assert_eq!(response.status().is_success(), healthy);
            assert!(client
                .get(format!("{worker_url}/health"))
                .send()
                .await
                .unwrap()
                .status()
                .is_success());
        }
    })
    .await
    .unwrap();
}
