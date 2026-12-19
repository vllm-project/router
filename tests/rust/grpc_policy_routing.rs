#![cfg(all(feature = "cpu", feature = "ready"))]

//! gRPC counterparts of the policy cases in
//! `tests/python/integration/test_pd_disagg_routing.py` and
//! `tests/python/integration/test_pd_merge_routing.py`.
//!
//! The PD-disaggregation file runs policies across separate prefill and decode
//! pools over HTTP. The PD-merge file runs them on a regular pool where each
//! worker does both prefill and decode. These cases use the regular pool of
//! in-process `grpc://` Inference workers, which is the PD-merge deployment.
//!
//!   cargo test --features cpu,ready --test grpc_policy_routing

mod common;
#[path = "common/grpc_frontend_fixture.rs"]
mod grpc_frontend_fixture;

use std::sync::Arc;
use std::time::Duration;

use axum::http::{HeaderMap, HeaderValue};
use common::create_test_context;
use common::mock_vllm_rs::{HoldGate, MockVllmRs, MockVllmRsServer};
use serde_json::{json, Value};
use vllm_router_rs::config::{PolicyConfig, RouterConfig, RoutingMode};
use vllm_router_rs::protocols::spec::CompletionRequest;
use vllm_router_rs::routers::http::router::Router;
use vllm_router_rs::routers::RouterTrait;

fn config(urls: Vec<String>, policy: PolicyConfig) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::Regular { worker_urls: urls },
        policy,
        connection_mode: vllm_router_rs::config::ConnectionMode::Grpc,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 30,
        request_timeout_secs: 30,
        disable_retries: true,
        disable_circuit_breaker: true,
        ..RouterConfig::default()
    }
}

fn cache_aware() -> PolicyConfig {
    PolicyConfig::CacheAware {
        cache_threshold: 0.3,
        balance_abs_threshold: 64,
        balance_rel_threshold: 1.5,
        eviction_interval_secs: 60,
        max_tree_size: 1 << 24,
    }
}

fn kv_aware() -> PolicyConfig {
    PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.3,
        static_kv_event_sources: Box::default(),
    }
}

async fn workers(n: usize, delay: Duration) -> Vec<MockVllmRsServer> {
    let mut servers = Vec::with_capacity(n);
    for _ in 0..n {
        servers.push(
            MockVllmRsServer::spawn_with_state(MockVllmRs {
                reply_delay: delay,
                ..MockVllmRs::default()
            })
            .await,
        );
    }
    servers
}

async fn start_router(servers: &[MockVllmRsServer], policy: PolicyConfig) -> Router {
    let urls: Vec<String> = servers
        .iter()
        .map(|server| server.grpc_url.clone())
        .collect();
    let cfg = config(urls.clone(), policy);
    let router = Router::new(urls, &create_test_context(cfg))
        .await
        .expect("grpc workers should pass grpc.health.v1");
    // Completions already carry token ids. Pinning skips the Hugging Face
    // tokenizer lookup that `prepare_completions` still performs for sampling defaults.
    router.pin_test_token_ids(vec![1]);
    router
}

fn hits(servers: &[MockVllmRsServer]) -> Vec<usize> {
    servers
        .iter()
        .map(|server| server.captured().len())
        .collect()
}

fn grew(before: &[usize], after: &[usize]) -> usize {
    let grown: Vec<usize> = after
        .iter()
        .zip(before)
        .enumerate()
        .filter(|(_, (now, was))| *now > *was)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(grown.len(), 1, "before={before:?} after={after:?}");
    grown[0]
}

async fn complete(router: &Router, servers: &[MockVllmRsServer], body: Value) -> usize {
    complete_with_headers(router, servers, None, body).await
}

async fn complete_with_headers(
    router: &Router,
    servers: &[MockVllmRsServer],
    headers: Option<&HeaderMap>,
    body: Value,
) -> usize {
    let before = hits(servers);
    let request: CompletionRequest = serde_json::from_value(body).expect("completion request");
    let response = router.route_completion(headers, &request, None).await;
    let status = response.status();
    let payload = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    assert!(
        status.is_success(),
        "status={status} body={}",
        String::from_utf8_lossy(&payload)
    );
    grew(&before, &hits(servers))
}

fn prompt(ids: &[i32], extra: Value) -> Value {
    let mut body = json!({
        "model": "test-model",
        "prompt": ids,
        "max_tokens": 1,
        "stream": false,
    });
    if let (Some(dest), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            dest.insert(key.clone(), value.clone());
        }
    }
    body
}

async fn wait_for_hit(servers: &[MockVllmRsServer], before: &[usize]) {
    let start = std::time::Instant::now();
    loop {
        if hits(servers).iter().zip(before).any(|(now, was)| now > was) {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "in-flight gRPC request was not recorded"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn round_robin_cycles_grpc_workers() {
    // The regular pool is iterated from a DashMap, so its order is not the
    // spawn order. The cursor still starts at the first listed worker and
    // repeats that list.
    let servers = workers(3, Duration::ZERO).await;
    let router = start_router(&servers, PolicyConfig::RoundRobin).await;
    let mut seen = Vec::new();
    for i in 0..servers.len() * 10 {
        seen.push(complete(&router, &servers, prompt(&[i as i32], json!({}))).await);
    }
    let cycle = &seen[..servers.len()];
    assert_eq!(
        cycle.iter().collect::<std::collections::HashSet<_>>().len(),
        servers.len(),
        "one cycle should visit every worker once: {cycle:?}"
    );
    let mut expected = Vec::new();
    for _ in 0..10 {
        expected.extend_from_slice(cycle);
    }
    assert_eq!(seen, expected, "hits={:?}", hits(&servers));
}

#[tokio::test]
async fn random_spreads_across_grpc_workers() {
    let servers = workers(4, Duration::ZERO).await;
    let router = start_router(&servers, PolicyConfig::Random).await;
    let total = 200usize;
    for i in 0..total {
        complete(&router, &servers, prompt(&[i as i32], json!({}))).await;
    }
    let mean = total as f64 / servers.len() as f64;
    for count in hits(&servers) {
        assert!(
            (0.5 * mean) <= count as f64 && count as f64 <= (1.5 * mean),
            "hits={:?} mean={mean}",
            hits(&servers)
        );
    }
}

#[tokio::test]
async fn consistent_hash_sticks_to_session() {
    let servers = workers(3, Duration::ZERO).await;
    let router = start_router(
        &servers,
        PolicyConfig::ConsistentHash { virtual_nodes: 160 },
    )
    .await;

    // The ring depends on worker URLs, so probe distinct session ids until
    // every worker is chosen. A later turn with a different prompt must stay.
    let mut placed = std::collections::HashMap::new();
    for session in 0..64 {
        let index = complete(
            &router,
            &servers,
            prompt(
                &[session],
                json!({"session_params": {"session_id": format!("session-{session}")}}),
            ),
        )
        .await;
        placed.insert(session, index);
        if placed
            .values()
            .collect::<std::collections::HashSet<_>>()
            .len()
            == servers.len()
        {
            break;
        }
    }
    let covered: std::collections::HashSet<_> = placed.values().copied().collect();
    assert_eq!(
        covered.len(),
        servers.len(),
        "distinct sessions did not cover every worker: {placed:?}"
    );

    let mut representative = std::collections::HashMap::new();
    for (session, index) in &placed {
        representative.entry(*index).or_insert(*session);
    }
    for (index, session) in representative {
        let again = complete(
            &router,
            &servers,
            prompt(
                &[99],
                json!({"session_params": {"session_id": format!("session-{session}")}}),
            ),
        )
        .await;
        assert_eq!(again, index, "session-{session} left its worker");
    }
}

fn session_header(session_id: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-session-id",
        HeaderValue::from_str(session_id).expect("session id is a valid header value"),
    );
    headers
}

#[tokio::test]
async fn consistent_hash_header_sticks_to_session() {
    // The session travels in X-Session-ID, the documented primary key. Every
    // turn sends a different prompt, so a prompt-text hash would move it.
    let servers = workers(3, Duration::ZERO).await;
    let router = start_router(
        &servers,
        PolicyConfig::ConsistentHash { virtual_nodes: 160 },
    )
    .await;

    let mut placed = std::collections::HashMap::new();
    for session in 0..64 {
        let headers = session_header(&format!("session-{session}"));
        let index = complete_with_headers(
            &router,
            &servers,
            Some(&headers),
            prompt(&[session], json!({})),
        )
        .await;
        placed.insert(session, index);
        if placed
            .values()
            .collect::<std::collections::HashSet<_>>()
            .len()
            == servers.len()
        {
            break;
        }
    }
    let covered: std::collections::HashSet<_> = placed.values().copied().collect();
    assert_eq!(
        covered.len(),
        servers.len(),
        "distinct sessions did not cover every worker: {placed:?}"
    );

    let mut representative = std::collections::HashMap::new();
    for (session, index) in &placed {
        representative.entry(*index).or_insert(*session);
    }
    for (index, session) in representative {
        let headers = session_header(&format!("session-{session}"));
        let again =
            complete_with_headers(&router, &servers, Some(&headers), prompt(&[99], json!({})))
                .await;
        assert_eq!(again, index, "session-{session} left its worker");
    }
}

#[tokio::test]
async fn cache_aware_prefix_overrides_load() {
    use common::mock_vllm_rs::HoldGate;

    // The first request on each worker returns. Later requests stay in flight
    // until release, so replay is admitted while the cached worker is still busy.
    // A least-loaded policy would send that replay to the idle worker.
    let mut gates = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..2 {
        let gate = HoldGate::new(1);
        servers.push(
            MockVllmRsServer::spawn_with_state(MockVllmRs {
                hold: Some(gate.clone()),
                ..MockVllmRs::default()
            })
            .await,
        );
        gates.push(gate);
    }
    let router = Arc::new(start_router(&servers, cache_aware()).await);
    let cached_prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let cached = complete(&router, &servers, prompt(&cached_prompt, json!({}))).await;

    let before = hits(&servers);
    let holder = {
        let router = Arc::clone(&router);
        // Sharing the cached prefix pins the holder to the cached worker.
        // An unrelated prompt would tie on load and could land on either one.
        let mut holder_prompt = cached_prompt.clone();
        holder_prompt.extend(100..110);
        let body = prompt(&holder_prompt, json!({}));
        tokio::spawn(async move {
            let request: CompletionRequest = serde_json::from_value(body).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        })
    };
    wait_for_hit(&servers, &before).await;
    let busy = grew(&before, &hits(&servers));

    let diverted = complete(
        &router,
        &servers,
        prompt(
            &[200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
            json!({}),
        ),
    )
    .await;

    let before_replay = hits(&servers);
    let replay = {
        let router = Arc::clone(&router);
        let body = prompt(&cached_prompt, json!({}));
        tokio::spawn(async move {
            let request: CompletionRequest = serde_json::from_value(body).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        })
    };
    let admitted = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if hits(&servers)[cached] > before_replay[cached] {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    for gate in &gates {
        gate.release();
    }
    holder.await.unwrap();
    replay.await.unwrap();

    assert_eq!(busy, cached, "holder should occupy the cached worker");
    assert_ne!(
        diverted, cached,
        "unrelated prompt should avoid the busy worker"
    );
    admitted.expect("cached prefix was not admitted while its worker stayed busy");
    assert_eq!(
        grew(&before_replay, &hits(&servers)),
        cached,
        "cached prefix should stay despite the load"
    );
}

#[tokio::test]
async fn kv_aware_prefers_the_less_loaded_worker() {
    // Equal-cost cold requests are no longer pinned to one worker, so a run
    // of them may use either worker.
    let servers = workers(2, Duration::ZERO).await;
    let router = start_router(&servers, kv_aware()).await;
    let mut seen = std::collections::HashSet::new();
    for i in 0..32 {
        seen.insert(complete(&router, &servers, prompt(&[i], json!({}))).await);
    }
    assert_eq!(
        seen.len(),
        2,
        "cold equal-cost requests should reach both workers"
    );

    // A worker that is still serving a request must not receive the next cold request.
    let delayed = workers(2, Duration::from_millis(800)).await;
    let router = Arc::new(start_router(&delayed, kv_aware()).await);
    let before = hits(&delayed);
    let holder = {
        let router = Arc::clone(&router);
        tokio::spawn(async move {
            let request: CompletionRequest =
                serde_json::from_value(prompt(&[9, 9, 9], json!({}))).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        })
    };
    wait_for_hit(&delayed, &before).await;
    let busy = grew(&before, &hits(&delayed));
    let diverted = complete(&router, &delayed, prompt(&[4, 5, 6], json!({}))).await;
    holder.await.unwrap();
    assert_ne!(diverted, busy, "cold request should avoid the busy worker");
}

#[tokio::test]
async fn kv_aware_affinity_sticks_to_session() {
    let servers = workers(2, Duration::from_millis(800)).await;
    let urls: Vec<String> = servers
        .iter()
        .map(|server| server.grpc_url.clone())
        .collect();
    let mut cfg = config(urls.clone(), kv_aware());
    cfg.kv_aware_session_affinity_ttl_secs = Some(60);
    let router = Router::new(urls, &create_test_context(cfg)).await.unwrap();
    router.pin_test_token_ids(vec![1]);
    let router = Arc::new(router);

    let session =
        |id: &str, turn: i32| prompt(&[turn], json!({"session_params": {"session_id": id}}));
    let alpha = complete(&router, &servers, session("alpha", 1)).await;
    let before = hits(&servers);
    let holder = {
        let router = Arc::clone(&router);
        tokio::spawn(async move {
            // Stay on alpha's worker so beta has a busy worker to avoid.
            let request: CompletionRequest = serde_json::from_value(prompt(
                &[7, 7, 7],
                json!({"session_params": {"session_id": "alpha"}}),
            ))
            .unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        })
    };
    wait_for_hit(&servers, &before).await;
    let beta = complete(&router, &servers, session("beta", 1)).await;
    let alpha_again = complete(&router, &servers, session("alpha", 2)).await;
    let beta_again = complete(&router, &servers, session("beta", 2)).await;
    holder.await.unwrap();

    assert_ne!(
        beta, alpha,
        "a busy session binding should leave the other worker"
    );
    assert_eq!(alpha_again, alpha);
    assert_eq!(beta_again, beta);
}

#[tokio::test]
async fn kv_aware_spreads_concurrent_load() {
    // Without KV cache data every worker costs the same, so kv_aware picks the
    // least-loaded worker and breaks ties by position. Sequential requests
    // always see zero in flight, so the requests have to overlap to spread.
    let servers = workers(3, Duration::from_millis(300)).await;
    let router = Arc::new(start_router(&servers, kv_aware()).await);
    let permits = Arc::new(tokio::sync::Semaphore::new(3));

    let mut tasks = Vec::new();
    for i in 0..30 {
        let router = Arc::clone(&router);
        let permits = Arc::clone(&permits);
        tasks.push(tokio::spawn(async move {
            let _permit = permits.acquire().await.unwrap();
            let request: CompletionRequest =
                serde_json::from_value(prompt(&[i], json!({}))).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }

    let counts = hits(&servers);
    assert_eq!(counts.iter().sum::<usize>(), 30, "hits={counts:?}");
    for count in &counts {
        assert!((6..=14).contains(count), "hits={counts:?}");
    }
}

#[tokio::test]
async fn program_scheduling_sticks_to_program() {
    // Three workers so bare round robin cannot keep four turns of one program
    // on a single worker. program_round_robin then puts the two programs apart.
    let servers = workers(3, Duration::ZERO).await;
    let urls: Vec<String> = servers
        .iter()
        .map(|server| server.grpc_url.clone())
        .collect();
    let mut cfg = config(urls.clone(), PolicyConfig::RoundRobin);
    cfg.program_scheduling = Some(
        serde_json::from_value(json!({
            "binding_only": true,
            "binding_strategy": "program_round_robin",
            "queue_timeout_seconds": 2,
            "metrics_interval_seconds": 0.05
        }))
        .unwrap(),
    );
    let router = Router::new(urls, &create_test_context(cfg)).await.unwrap();
    router.pin_test_token_ids(vec![1]);
    let program = |id: &str| {
        prompt(
            &[1, 2, 3, 4],
            json!({"max_tokens": 8, "vllm_xargs": {"agentic_context": {
                "program_id": id,
                "expected_resume": true
            }}}),
        )
    };
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    for _ in 0..4 {
        alpha.push(complete(&router, &servers, program("program-alpha")).await);
        beta.push(complete(&router, &servers, program("program-beta")).await);
    }
    assert_eq!(
        alpha.iter().collect::<std::collections::HashSet<_>>().len(),
        1,
        "{alpha:?}"
    );
    assert_eq!(
        beta.iter().collect::<std::collections::HashSet<_>>().len(),
        1,
        "{beta:?}"
    );
    assert_ne!(alpha[0], beta[0], "alpha={alpha:?} beta={beta:?}");
}

#[tokio::test]
async fn power_of_two_spreads_across_idle_grpc_workers() {
    let servers = workers(3, Duration::ZERO).await;
    let router = start_router(
        &servers,
        PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 30,
        },
    )
    .await;
    let mut seen = std::collections::HashSet::new();
    for i in 0..30 {
        seen.insert(complete(&router, &servers, prompt(&[i], json!({}))).await);
    }
    assert!(
        seen.len() >= 2,
        "idle power-of-two should use more than one worker: {seen:?}"
    );
}

#[tokio::test]
async fn power_of_two_routes_grpc_requests_using_scraped_worker_load() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let model = grpc_frontend_fixture::model_fixture();
        let model_name = model.path().to_str().unwrap();
        let hold = HoldGate::hold_all();
        let mut servers = Vec::new();
        for gate in [Some(hold.clone()), None] {
            servers.push(
                MockVllmRsServer::spawn_with_state(MockVllmRs {
                    served_model_name: model_name.into(),
                    hold: gate,
                    ..Default::default()
                })
                .await,
            );
        }
        let localhost_worker = servers[1].grpc_url.replace("127.0.0.1", "localhost");

        // The configured metrics port is shared, but the monitor uses each worker's host.
        let metrics = axum::Router::new().route(
            "/metrics",
            axum::routing::get(|headers: HeaderMap| async move {
                if headers["host"].as_bytes().starts_with(b"localhost:") {
                    "vllm:num_requests_running 8\nvllm:num_requests_waiting 0\n"
                } else {
                    "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let metrics_port = listener.local_addr().unwrap().port().to_string();
        let metrics_server =
            tokio::spawn(async move { axum::serve(listener, metrics).await.unwrap() });
        let port = portpicker::pick_unused_port().unwrap().to_string();
        let prometheus_port = loop {
            let candidate = portpicker::pick_unused_port().unwrap().to_string();
            if candidate != port {
                break candidate;
            }
        };
        let mut router = tokio::process::Command::new(env!("CARGO_BIN_EXE_vllm-router"))
            .kill_on_drop(true)
            .args([
                "--port",
                &port,
                "--prometheus-port",
                &prometheus_port,
                "--worker-urls",
                &servers[0].grpc_url,
                &localhost_worker,
                "--policy",
                "power_of_two",
                "--grpc-worker-metrics-port",
                &metrics_port,
                "--worker-startup-check-interval",
                "1",
            ])
            .spawn()
            .unwrap();

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let readiness = format!("http://127.0.0.1:{port}/readiness");
        while !client
            .get(&readiness)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            assert!(
                router.try_wait().unwrap().is_none(),
                "router exited before becoming ready"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let endpoint = format!("http://127.0.0.1:{port}/v1/completions");
        let body = json!({"model": model_name, "prompt": [1, 2], "max_tokens": 1});
        let send = || {
            let request = client.post(&endpoint).json(&body);
            tokio::spawn(async move {
                let response = request.send().await.unwrap();
                let status = response.status();
                let payload = response.text().await.unwrap();
                assert!(status.is_success(), "status={status} body={payload}");
            })
        };

        let send_until_held = || async {
            loop {
                let before = hits(&servers);
                let response = send();
                wait_for_hit(&servers, &before).await;
                if grew(&before, &hits(&servers)) == 0 {
                    break response;
                }
                response.await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let first = send_until_held().await;
        // Keep worker 0 locally busier while waiting for the router to use the reports.
        // Local-only routing would send every attempt to worker 1.
        let second = send_until_held().await;

        hold.release();
        first.await.unwrap();
        second.await.unwrap();
        router.kill().await.unwrap();
        metrics_server.abort();
    })
    .await
    .expect("timed out exercising metrics-enabled gRPC routing");
}

#[tokio::test]
async fn power_of_two_prefers_the_less_loaded_worker() {
    let slow = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_delay: Duration::from_secs(3),
        ..MockVllmRs::default()
    })
    .await;
    let fast = MockVllmRsServer::spawn_with_state(MockVllmRs::default()).await;
    let servers = vec![slow, fast];
    let router = Arc::new(
        start_router(
            &servers,
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 30,
            },
        )
        .await,
    );

    // Leave one request in flight on the slow worker. A fast hit is drained.
    let holder = loop {
        let before = hits(&servers);
        let router_for_task = Arc::clone(&router);
        let task = tokio::spawn(async move {
            let request: CompletionRequest =
                serde_json::from_value(prompt(&[1, 2, 3], json!({}))).unwrap();
            let response = router_for_task.route_completion(None, &request, None).await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        });
        wait_for_hit(&servers, &before).await;
        if grew(&before, &hits(&servers)) == 0 {
            break task;
        }
        task.await.unwrap();
    };
    let mut avoided = 0usize;
    for i in 0..12 {
        if complete(&router, &servers, prompt(&[20 + i], json!({}))).await != 0 {
            avoided += 1;
        }
    }
    holder.await.unwrap();
    assert_eq!(
        avoided, 12,
        "power-of-two should avoid the in-flight worker"
    );
}
