#![cfg(all(feature = "cpu", feature = "ready"))]

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use axum::{http::StatusCode, routing::get, Router};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use vllm_router_rs::config::WorkerMetricLabel;
use vllm_router_rs::core::{
    BasicWorker, DPAwareWorker, HealthConfig, Worker, WorkerRegistry, WorkerType,
};

fn assert_health_metric(handle: &PrometheusHandle, slot: usize, expected: u8) {
    let metrics = handle.render();
    let expected = format!("vllm_router_worker_health{{worker=\"{slot}\"}} {expected}");
    assert!(
        metrics.lines().any(|line| line == expected),
        "Missing metric: {expected}\n{metrics}"
    );
}

#[test]
fn registration_exports_current_health() {
    let healthy = Arc::new(BasicWorker::new(
        "http://healthy:8000".to_string(),
        WorkerType::Regular,
    ));
    let unhealthy = Arc::new(BasicWorker::new(
        "http://unhealthy:8000".to_string(),
        WorkerType::Regular,
    ));
    unhealthy.set_healthy(false);

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        registry.register(healthy.clone());
        registry.register(unhealthy.clone());

        let (_, slots) = registry.list_with_load_slots();
        assert_health_metric(&handle, slots[healthy.url()], 1);
        assert_health_metric(&handle, slots[unhealthy.url()], 0);
        assert!(healthy.is_healthy());
        assert!(!unhealthy.is_healthy());
    });
}

// Both registries keep an independent load of one until the first worker is removed.
fn shared_recorder_after_removal(label: WorkerMetricLabel) -> String {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let first = WorkerRegistry::with_metric_label(label);
    let second = WorkerRegistry::with_metric_label(label);
    let (a, b) = ("http://a:8000", "http://b:8000");

    for (registry, url) in [(&first, a), (&second, b)] {
        let worker = Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
        registry.register(worker.clone());
        worker.increment_load();
        worker.record_processed_policy_decision("round_robin");
    }
    first.remove_by_url(a).unwrap();

    assert_eq!(second.get_by_url(b).unwrap().load(), 1);
    handle.render()
}

#[test]
fn slots_collide_across_registries_sharing_a_recorder() {
    let metrics = shared_recorder_after_removal(WorkerMetricLabel::Slot);
    // Both first workers occupy slot 0. Removing one resets the shared gauge.
    for sample in [
        r#"vllm_router_worker_load{worker="0"} 0"#,
        r#"vllm_router_processed_requests_total{worker="0"} 2"#,
    ] {
        assert!(metrics.lines().any(|line| line == sample), "{metrics}");
    }
}

#[test]
fn url_labels_separate_registries_sharing_a_recorder() {
    let metrics = shared_recorder_after_removal(WorkerMetricLabel::Url);
    for (url, load) in [("http://a:8000", 0), ("http://b:8000", 1)] {
        for (name, value) in [("worker_load", load), ("processed_requests_total", 1)] {
            let sample = format!("vllm_router_{name}{{worker=\"{url}\"}} {value}");
            assert!(metrics.lines().any(|line| line == sample), "{metrics}");
        }
    }
}

#[test]
fn registration_exports_each_dp_rank() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        for rank in 0..2 {
            registry.register(Arc::new(DPAwareWorker::new(
                "http://worker:8000".to_string(),
                rank,
                2,
                WorkerType::Regular,
            )));
        }

        assert_health_metric(&handle, 0, 1);
        assert_health_metric(&handle, 1, 1);
    });
}

#[tokio::test(flavor = "current_thread")]
async fn health_probes_preserve_thresholds_and_metrics() {
    for rank in [None, Some(3)] {
        check_health_thresholds(rank).await;
    }
}

async fn check_health_thresholds(rank: Option<usize>) {
    let healthy = Arc::new(AtomicBool::new(true));
    let response_health = healthy.clone();
    let app = Router::new().route(
        "/health",
        get(move |headers: axum::http::HeaderMap| {
            let healthy = response_health.clone();
            async move {
                assert_eq!(
                    headers.get("x-data-parallel-rank").map(|h| h
                        .to_str()
                        .unwrap()
                        .parse::<usize>()
                        .unwrap()),
                    rank
                );
                assert_eq!(headers["authorization"], "Bearer test-key");
                if healthy.load(Ordering::Relaxed) {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let config = HealthConfig {
        failure_threshold: 3,
        success_threshold: 2,
        ..HealthConfig::default()
    };
    let key = Some(Arc::from("test-key"));
    let worker: Arc<dyn Worker> = match rank {
        Some(rank) => Arc::new(
            DPAwareWorker::new(url, rank, 4, WorkerType::Regular)
                .with_worker_api_key(key)
                .with_health_config(config),
        ),
        None => Arc::new(
            BasicWorker::new(url, WorkerType::Regular)
                .with_worker_api_key(key)
                .with_health_config(config),
        ),
    };
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    // Keep the recorder on the same thread as the health probes.
    let _guard = metrics::set_default_local_recorder(&recorder);
    let registry = WorkerRegistry::new();
    registry.register(worker.clone());

    for _ in 0..3 {
        worker.check_health_async().await.unwrap();
        assert_health_metric(&handle, 0, 1);
    }

    healthy.store(false, Ordering::Relaxed);
    for _ in 0..2 {
        assert!(worker.check_health_async().await.is_err());
        assert!(worker.is_healthy());
        assert_health_metric(&handle, 0, 1);
    }
    assert!(worker.check_health_async().await.is_err());
    assert!(!worker.is_healthy());
    assert_health_metric(&handle, 0, 0);

    healthy.store(true, Ordering::Relaxed);
    worker.check_health_async().await.unwrap();
    assert!(!worker.is_healthy());
    assert_health_metric(&handle, 0, 0);
    worker.check_health_async().await.unwrap();
    assert!(worker.is_healthy());
    assert_health_metric(&handle, 0, 1);

    server.abort();
}

#[tokio::test]
async fn inference_probe_cli_rejects_invalid_timing_before_startup() {
    for (flag, value, message) in [
        ("--inference-probe-interval-secs", u64::MAX, "is too large"),
        (
            "--inference-probe-timeout-secs",
            0,
            "must be greater than 0",
        ),
    ] {
        let mut router = tokio::process::Command::new(env!("CARGO_BIN_EXE_vllm-router"));
        router.kill_on_drop(true).args([
            "--worker-urls",
            "http://127.0.0.1:1",
            "--inference-probe",
            flag,
            &value.to_string(),
        ]);
        let output = tokio::time::timeout(std::time::Duration::from_secs(10), router.output())
            .await
            .expect("invalid configuration should fail before worker startup")
            .unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(error.contains(&format!("{flag} {message}")), "{error}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn periodic_inference_probe_limits_concurrency_and_preserves_health() {
    use axum::{http::HeaderMap, routing::post, Json};
    use serde_json::Value;
    use std::time::Duration;
    use tokio::{
        sync::{mpsc, oneshot},
        time::timeout,
    };

    // One reply per DP rank, followed by an unranked worker.
    // An immediate end-of-sequence token can produce empty text.
    const REPLIES: [(&str, &str); 8] = [
        (
            r#"{"choices":[{"text":"","finish_reason":"length"}],"usage":{"completion_tokens":1}}"#,
            "ok",
        ),
        (
            r#"{"choices":[{"text":".","finish_reason":"error"}],"usage":{"completion_tokens":1}}"#,
            "abnormal_finish",
        ),
        (
            r#"{"choices":[{"text":".","finish_reason":null}],"usage":{"completion_tokens":1}}"#,
            "abnormal_finish",
        ),
        (
            r#"{"object":"error","choices":[{"text":".","finish_reason":"stop"}],"usage":{"completion_tokens":1}}"#,
            "abnormal_finish",
        ),
        (
            r#"{"choices":[{"text":".","finish_reason":"length"}],"usage":{"completion_tokens":0}}"#,
            "zero_tokens",
        ),
        (r#"{"choices":[]}"#, "no_choice"),
        ("", "http_error"),
        (
            r#"{"choices":[{"text":".","finish_reason":"stop"}],"usage":{"completion_tokens":1}}"#,
            "ok",
        ),
    ];
    const RANKS: usize = REPLIES.len() - 1;
    let (sent, mut requests) = mpsc::unbounded_channel();
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/v1/completions",
            post(
                move |headers: HeaderMap, Json(body): Json<Value>| async move {
                    assert_eq!(body["max_tokens"], 1);
                    assert!(body["prompt"].is_string());
                    assert!(body.get("kv_transfer_params").is_none());
                    let slot = if let Some(rank) = headers.get("x-data-parallel-rank") {
                        assert_eq!(headers["authorization"], "Bearer test-key");
                        assert_eq!(body["model"], "mock");
                        rank.to_str().unwrap().parse::<usize>().unwrap()
                    } else {
                        assert!(!headers.contains_key("authorization"));
                        RANKS
                    };
                    let (release, pending) = oneshot::channel::<()>();
                    sent.send(release).unwrap();
                    let _ = pending.await;
                    let (body, result) = REPLIES[slot];
                    if result == "http_error" {
                        (StatusCode::SERVICE_UNAVAILABLE, body)
                    } else {
                        (StatusCode::OK, body)
                    }
                },
            ),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let recorder = PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let registry = Arc::new(WorkerRegistry::new());
    for (slot, (_, result)) in REPLIES.iter().enumerate() {
        let worker: Arc<dyn Worker> = if slot == RANKS {
            Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular))
        } else {
            let kind = WorkerType::Prefill {
                bootstrap_port: Some(9000),
            };
            Arc::new(
                DPAwareWorker::new(url.clone(), slot, RANKS, kind)
                    .with_labels([("model_id".into(), "mock".into())].into())
                    .with_worker_api_key(Some(Arc::from("test-key"))),
            )
        };
        worker.check_health_async().await.unwrap();
        // Start opposite the expected outcome to expose either direction of a health change.
        worker.set_healthy(*result != "ok");
        registry.register(worker);
    }
    registry.register(Arc::new(BasicWorker::new(
        "grpc://127.0.0.1:50051".into(),
        WorkerType::Regular,
    )));

    let probe = registry.start_inference_probe(1, 5, 2).unwrap();
    let _next_sweep = timeout(Duration::from_secs(10), async {
        for _ in 0..REPLIES.len() / 2 {
            // Two requests must overlap, and a third must wait for a free slot.
            let first = requests.recv().await.unwrap();
            let second = requests.recv().await.unwrap();
            assert!(registry.get_all().iter().all(|worker| worker.load() == 0));
            assert!(timeout(Duration::from_millis(100), requests.recv())
                .await
                .is_err());
            first.send(()).unwrap();
            second.send(()).unwrap();
        }
        // The next sweep starts only after the first sweep has published all results.
        requests.recv().await.unwrap()
    })
    .await
    .expect("the periodic sweep should cover every rank");
    probe.abort();

    let scrape = metrics.render();
    let (_, slots) = registry.list_with_load_slots();
    for worker in registry.get_all() {
        let slot = slots[worker.url()];
        let gauge = format!(r#"vllm_router_worker_inference_ok{{worker="{slot}"}}"#);
        if slot == REPLIES.len() {
            assert!(!scrape.contains(&gauge), "gRPC worker was probed");
            continue;
        }
        let (_, result) = REPLIES[slot];
        let ok = result == "ok";
        assert!(
            scrape.contains(&format!("{gauge} {}", u8::from(ok))),
            "{scrape}"
        );
        assert!(
            scrape.lines().any(|line| line
                .starts_with("vllm_router_worker_inference_probe_total{")
                && line.contains(&format!(r#"worker="{slot}""#))
                && line.contains(&format!(r#"result="{result}""#))),
            "{scrape}"
        );
        assert_health_metric(&metrics, slot, u8::from(!ok));
        assert_eq!(worker.is_healthy(), !ok);
        assert_eq!(worker.load(), 0);
    }
    server.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn inference_probe_closes_idle_connections_between_sweeps() {
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        time::{timeout, Duration},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let recorder = PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::new(BasicWorker::new(url, WorkerType::Regular)));
    let probe = registry.start_inference_probe(1, 5, 1).unwrap();
    let body =
        r#"{"choices":[{"text":".","finish_reason":"stop"}],"usage":{"completion_tokens":1}}"#;
    let reply = format!(
        "HTTP/1.1 200 OK\r\nConnection: keep-alive\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );

    timeout(Duration::from_secs(10), async {
        for _ in 0..2 {
            let (socket, _) = listener.accept().await.unwrap();
            let mut stream = BufReader::new(socket);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert_ne!(stream.read_line(&mut headers).await.unwrap(), 0);
            }
            let len = headers
                .to_ascii_lowercase()
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .unwrap()
                .trim()
                .parse::<usize>()
                .unwrap();
            stream.read_exact(&mut vec![0; len]).await.unwrap();
            stream.get_mut().write_all(reply.as_bytes()).await.unwrap();

            // The worker's idle timeout is shorter than the one-second probe interval.
            let read = timeout(Duration::from_millis(500), stream.read(&mut [0]))
                .await
                .expect("probe left its connection open until the worker's idle timeout")
                .unwrap();
            assert_eq!(read, 0, "probe reused the idle connection");
        }
        while !metrics.render().lines().any(|line| {
            line.starts_with("vllm_router_worker_inference_probe_total{")
                && line.contains(r#"result="ok""#)
                && line.ends_with(" 2")
        }) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("both sweeps should complete successfully on fresh connections");
    probe.abort();
}
