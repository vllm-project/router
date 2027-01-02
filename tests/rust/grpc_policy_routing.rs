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
use common::mock_vllm_rs::{AuthorizationCheck, HoldGate, MockVllmRs, MockVllmRsServer};
use futures_util::StreamExt;
use serde_json::{json, Value};
use vllm_router_rs::config::{PolicyConfig, RouterConfig, RoutingMode};
use vllm_router_rs::policies::{KvAwarePolicy, LoadSample};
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

fn chat(stream: bool) -> vllm_router_rs::protocols::spec::ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
    }))
    .unwrap()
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
async fn kv_aware_progress_updates_live_streams_and_collected_requests() {
    let gate = HoldGate::hold_all();
    let a = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress: vec![50, 1500],
        progress_gate: Some(gate.clone()),
        ..Default::default()
    })
    .await;
    let b = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress_gate: Some(HoldGate::hold_all()),
        ..Default::default()
    })
    .await;
    let urls = vec![a.grpc_url.clone(), b.grpc_url.clone()];
    let ctx = create_test_context(config(urls.clone(), kv_aware()));
    let router = Router::new(urls, &ctx).await.unwrap();
    router.pin_test_token_ids(vec![1]);
    let policy = ctx.policy_registry.get_default_policy();
    let kv = policy.as_any().downcast_ref::<KvAwarePolicy>().unwrap();
    let slots = kv.slot_manager().unwrap();
    let worker_a = ctx.worker_registry.get_by_url(&a.grpc_url).unwrap();
    let worker_b = ctx.worker_registry.get_by_url(&b.grpc_url).unwrap();
    let target = kv.target_for_worker(worker_a.as_ref());
    let sample = || slots.sample(&target);
    let reported = || async {
        tokio::time::timeout(Duration::from_secs(5), async {
            while sample().active_prefill_tokens != 1500 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the report replaces the admission estimate");
    };
    let request = |tokens, stream| {
        serde_json::from_value(prompt(&vec![1; tokens], json!({"stream": stream}))).unwrap()
    };

    // Start B without progress, then A. Their estimates alone would prefer A.
    worker_a.set_healthy(false);
    let held_b = router
        .route_completion(None, &request(1000, true), None)
        .await;
    worker_a.set_healthy(true);
    assert!(held_b.status().is_success());
    assert_eq!(worker_b.load(), 1);
    assert_eq!(
        slots
            .sample(&kv.target_for_worker(worker_b.as_ref()))
            .active_prefill_tokens,
        1000
    );
    let held_a = router.route_chat(None, &chat(true), None).await;
    assert!(held_a.status().is_success());
    let mut held_a = held_a.into_body().into_data_stream();
    reported().await;
    // The ledger has seen both reports. Prompt info and the role chunk are still gated.
    assert!(futures_util::poll!(held_a.next()).is_pending());
    assert_eq!(worker_a.load(), 1);
    let probe = router.route_completion(None, &request(1, true), None).await;
    assert!(probe.status().is_success());
    assert_eq!(b.captured().len(), 2, "1500 > 1000, so the probe goes to B");
    drop((probe, held_a, held_b));
    assert_eq!(sample(), LoadSample::default());
    assert_eq!(worker_a.load(), 0);

    worker_b.set_healthy(false);
    let collected = request(100, false);
    let (response, ()) = tokio::join!(router.route_completion(None, &collected, None), async {
        reported().await;
        gate.release();
    });
    assert!(response.status().is_success());
    assert_eq!(sample(), LoadSample::default());
}

#[tokio::test]
async fn progress_without_a_slot_keeps_chat_and_completion_output() {
    use vllm_router_rs::backend::pb::{self, GenerateResponse};

    let worker = MockVllmRsServer::spawn().await;
    let router = start_router(std::slice::from_ref(&worker), PolicyConfig::RoundRobin).await;
    let progress = GenerateResponse {
        prefill_progress: Some(pb::PrefillProgress {
            remaining_prefill_tokens: 3,
        }),
        ..Default::default()
    };
    let mixed = GenerateResponse {
        outputs: Some(pb::SequenceOutput {
            text: "answer".into(),
            num_tokens: 1,
            finish_info: Some(pb::FinishInfo {
                finish_reason: pb::finish_info::FinishReason::Stop as i32,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..progress.clone()
    };
    for stream in [true, false] {
        for is_chat in [true, false] {
            *worker.state.next_generate.lock().unwrap() =
                Some(Ok(vec![Ok(progress.clone()), Ok(mixed.clone())]));
            let response = if is_chat {
                router.route_chat(None, &chat(stream), None).await
            } else {
                let request =
                    serde_json::from_value(prompt(&[1], json!({"stream": stream}))).unwrap();
                router.route_completion(None, &request, None).await
            };
            assert!(response.status().is_success());
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body = std::str::from_utf8(&bytes).unwrap();
            let data = if stream {
                assert!(body.contains("data: [DONE]"));
                body.lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap()
            } else {
                body
            };
            let value: Value = serde_json::from_str(data).unwrap();
            let choice = &value["choices"][0];
            assert_eq!(choice["finish_reason"], "stop");
            if is_chat {
                let message = &choice[if stream { "delta" } else { "message" }];
                assert_eq!(message["role"], "assistant");
                assert_eq!(message["content"], "answer");
            } else {
                assert_eq!(choice["text"], "answer");
            }
        }
    }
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
async fn capacity_first_program_waits_unbound_and_reuses_the_freed_rank() {
    let servers = workers(2, Duration::ZERO).await;
    let urls: Vec<_> = servers
        .iter()
        .map(|server| server.grpc_url.clone())
        .collect();
    let metrics = axum::Router::new().route(
        "/metrics",
        axum::routing::get(|| async {
            "vllm:kv_cache_usage_perc 0\nvllm:num_requests_waiting 0\nvllm:num_requests_running 0\n"
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_url = format!("http://{}", listener.local_addr().unwrap());
    let _metrics = tokio::spawn(async move { axum::serve(listener, metrics).await.unwrap() });

    let mut cfg = config(urls.clone(), kv_aware());
    cfg.program_scheduling = Some(
        serde_json::from_value(json!({
            "capacity_first_binding": true,
            "binding_strategy": "kv_aware",
            "token_capacity_per_dp_rank": 4096,
            "enable_batch_gain_admission": false,
            "max_active_programs_per_target": 1,
            "metrics_interval_seconds": 0.05,
            "force_resume_timeout_seconds": 15,
            "queue_timeout_seconds": 15,
            "metrics_base_urls": {(&urls[0]): &metrics_url, (&urls[1]): &metrics_url},
        }))
        .unwrap(),
    );
    cfg.validate().unwrap();
    let router = Arc::new(Router::new(urls, &create_test_context(cfg)).await.unwrap());
    router.pin_test_token_ids(vec![1]);
    let turn = |name: &str, ids: &[i32], expected_resume: bool| {
        prompt(
            ids,
            json!({"vllm_xargs": {"agentic_context": {
                "program_id": name,
                "session_id": name,
                "expected_resume": expected_resume,
                "kv_retention_ttl_seconds": 60
            }}}),
        )
    };

    let a = complete(&router, &servers, turn("A", &[11, 12], true)).await;
    let b = complete(&router, &servers, turn("B", &[21, 22], true)).await;
    assert_ne!(a, b);
    let pending = tokio::spawn({
        let router = Arc::clone(&router);
        let request = serde_json::from_value(turn("C", &[31, 32], true)).unwrap();
        async move { router.route_completion(None, &request, None).await }
    });

    let assert_unbound = |snapshot: &Value| {
        assert_eq!(snapshot["retained_requests"], 1, "{snapshot}");
        let ranks = snapshot["ranks"].as_array().unwrap();
        assert_eq!(ranks.len(), 2);
        let mut sessions = Vec::new();
        for rank in ranks {
            assert_eq!(rank["router_active_acting_programs"], 1, "{rank}");
            assert_eq!(rank["router_in_flight_requests"], 0, "{rank}");
            let programs = rank["programs"].as_array().unwrap();
            assert_eq!(programs.len(), 1, "{rank}");
            sessions.push(programs[0]["session_id"].as_str().unwrap());
        }
        sessions.sort_unstable();
        assert_eq!(sessions, ["A", "B"]);
    };
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let snapshot = router.scheduling_diagnostics().unwrap();
            if snapshot["retained_requests"] == 1 {
                assert_unbound(&snapshot);
                break;
            }
            assert!(
                !pending.is_finished(),
                "C returned while both ranks were occupied"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("C should enter the Router queue");
    assert_eq!(hits(&servers), [1, 1]);

    let native = complete(&router, &servers, prompt(&[41, 42], json!({}))).await;
    assert_unbound(&router.scheduling_diagnostics().unwrap());
    assert!(!pending.is_finished());

    // B's terminal turn and C's queued turn can dispatch before either
    // client observes completion. Match the worker trace by prompt IDs.
    let request = serde_json::from_value(turn("B", &[21, 22, 23], false)).unwrap();
    let response = router.route_completion(None, &request, None).await;
    assert_eq!(response.status(), 200);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let response = tokio::time::timeout(Duration::from_secs(3), pending)
        .await
        .expect("C should wake when B releases its seat")
        .unwrap();
    assert_eq!(response.status(), 200);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let requests = servers[b].captured();
    assert_eq!(requests[requests.len() - 2].token_ids, [21, 22, 23]);
    assert_eq!(requests[requests.len() - 1].token_ids, [31, 32]);

    assert_eq!(
        complete(&router, &servers, turn("A", &[11, 12, 13], false)).await,
        a
    );
    assert_eq!(
        complete(&router, &servers, turn("C", &[31, 32, 33], false)).await,
        b
    );
    let snapshot = router.scheduling_diagnostics().unwrap();
    assert_eq!(snapshot["retained_requests"], 0);
    for rank in snapshot["ranks"].as_array().unwrap() {
        assert_eq!(rank["programs"], json!([]));
        assert_eq!(rank["router_in_flight_requests"], 0);
    }
    let mut expected = vec![0, 0];
    expected[a] = 2;
    expected[b] = 4;
    expected[native] += 1;
    assert_eq!(hits(&servers), expected);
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

        // Keep the first request held on worker 0. Local-only routing would send
        // every subsequent attempt to the idle worker 1.
        let mut held = Vec::with_capacity(2);
        while held.len() < 2 {
            let before = hits(&servers);
            let response = send();
            wait_for_hit(&servers, &before).await;
            if grew(&before, &hits(&servers)) == 0 {
                held.push(response);
            } else {
                response.await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        hold.release();
        for response in held {
            response.await.unwrap();
        }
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

async fn assert_control_requests(router: &Router, server: &MockVllmRsServer) {
    // KV discovery tolerates failed RPCs, so check what the worker saw at startup.
    server.assert_control_authorization(&["GetModelInfo", "GetServerInfo", "GetKvEventSources"]);
    let get = || axum::http::Request::new(axum::body::Body::empty());
    for (path, response) in [
        ("/get_model_info", router.get_model_info(get()).await),
        ("/get_server_info", router.get_server_info(get()).await),
        ("/v1/models", router.get_models(get()).await),
    ] {
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
    }
}

#[tokio::test]
async fn public_worker_api_key_keeps_grpc_health_anonymous() {
    use vllm_router_rs::core::{BasicWorker, DPAwareWorker, Worker, WorkerType};

    let server = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Absent,
        ..Default::default()
    })
    .await;
    let key: Arc<str> = Arc::from("worker-secret");
    let basic = BasicWorker::new(server.grpc_url.clone(), WorkerType::Regular)
        .with_worker_api_key(Some(key.clone()));
    let rank = DPAwareWorker::new(server.grpc_url.clone(), 1, 2, WorkerType::Regular)
        .with_worker_api_key(Some(key));

    let basic_health = basic.check_health_async().await;
    let rank_health = rank.check_health_async().await;
    assert!(
        basic_health.is_ok() && rank_health.is_ok(),
        "BasicWorker {basic_health:?}, DPAwareWorker {rank_health:?}"
    );
}

#[tokio::test]
async fn api_key_reaches_grpc_health_control_and_generate() {
    let server = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".to_string()),
        ..MockVllmRs::default()
    })
    .await;
    let urls = vec![server.grpc_url.clone()];
    let mut cfg = config(urls.clone(), kv_aware());
    cfg.api_key = Some("worker-secret".to_string());
    cfg.allow_plaintext_grpc_worker_auth = true;
    let router = Router::new(urls, &create_test_context(cfg))
        .await
        .expect("the startup grpc health check must pass with the api key");
    assert_control_requests(&router, &server).await;
    router.pin_test_token_ids(vec![1]);

    let response = router.send_health_check(&server.grpc_url).await;
    assert!(
        response.status().is_success(),
        "the manual health probe must carry the api key too"
    );

    complete(
        &router,
        std::slice::from_ref(&server),
        prompt(&[1], json!({})),
    )
    .await;
    let captured = server.captured();
    assert_eq!(captured.len(), 1);
    assert_eq!(
        captured[0].authorization.as_deref(),
        Some("Bearer worker-secret"),
        "generate must send the api key as authorization metadata"
    );

    router.remove_worker(&server.grpc_url);
    router
        .add_worker(&server.grpc_url)
        .await
        .expect("re-registering a configured worker must authenticate its startup probe");
}

#[tokio::test]
async fn regular_grpc_registration_omits_shared_api_key_for_unconfigured_worker() {
    let servers = [
        MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization: AuthorizationCheck::Bearer("worker-secret".to_string()),
            ..MockVllmRs::default()
        })
        .await,
        MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization: AuthorizationCheck::Absent,
            ..MockVllmRs::default()
        })
        .await,
    ];
    let urls = vec![servers[0].grpc_url.clone()];
    let mut cfg = config(urls.clone(), PolicyConfig::RoundRobin);
    cfg.api_key = Some("worker-secret".to_string());
    cfg.allow_plaintext_grpc_worker_auth = true;
    let ctx = create_test_context(cfg);
    let router = Router::new(urls, &ctx).await.unwrap();
    router.pin_test_token_ids(vec![1]);

    router
        .add_worker(&servers[1].grpc_url)
        .await
        .expect("an unconfigured worker must pass its startup probe without the shared key");

    for server in &servers {
        let worker = ctx.worker_registry.get_by_url(&server.grpc_url).unwrap();
        worker.check_health_async().await.unwrap();
    }

    // One round-robin cycle exercises both transports while both are registered.
    for _ in &servers {
        complete(&router, &servers, prompt(&[1], json!({}))).await;
    }
    let configured = servers[0].captured();
    assert_eq!(configured.len(), 1);
    assert_eq!(
        configured[0].authorization.as_deref(),
        Some("Bearer worker-secret")
    );
    let unconfigured = servers[1].captured();
    assert_eq!(unconfigured.len(), 1);
    assert_eq!(unconfigured[0].authorization, None);
}

/// Configuring an API key alone must not enable plaintext gRPC credentials.
#[tokio::test]
async fn grpc_workers_receive_no_authorization_without_opt_in() {
    for api_key in [None, Some("worker-secret".to_string())] {
        let server = MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization: AuthorizationCheck::Absent,
            ..MockVllmRs::default()
        })
        .await;
        let urls = vec![server.grpc_url.clone()];
        let mut cfg = config(urls.clone(), kv_aware());
        cfg.api_key = api_key;
        let ctx = create_test_context(cfg);
        let router = Router::new(urls, &ctx)
            .await
            .expect("startup gRPC health must omit credentials without opt-in");
        assert_control_requests(&router, &server).await;
        router.pin_test_token_ids(vec![1]);

        let worker = ctx.worker_registry.get_by_url(&server.grpc_url).unwrap();
        worker
            .check_health_async()
            .await
            .expect("periodic health must omit credentials");
        assert!(router
            .send_health_check(&server.grpc_url)
            .await
            .status()
            .is_success());

        complete(
            &router,
            std::slice::from_ref(&server),
            prompt(&[1], json!({})),
        )
        .await;
        let captured = server.captured();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].authorization.is_none());
    }
}

#[tokio::test]
async fn igw_registration_discovery_and_inference_omit_the_shared_api_key() {
    use vllm_router_rs::routers::{
        http::vllm_pd_router::VllmPDRouter,
        router_manager::{RouterId, RouterManager},
    };

    let server = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Absent,
        ..MockVllmRs::default()
    })
    .await;
    let mut cfg = config(vec![], kv_aware());
    cfg.enable_igw = true;
    cfg.api_key = Some("worker-secret".into());
    cfg.allow_plaintext_grpc_worker_auth = true;
    let ctx = create_test_context(cfg);
    let manager = RouterManager::new(
        ctx.router_config.clone(),
        ctx.client.clone(),
        ctx.worker_registry.clone(),
        ctx.policy_registry.clone(),
    );
    let regular = Router::new(vec![], &ctx).await.unwrap();
    regular.pin_test_token_ids(vec![1]);
    manager.register_router(RouterId::new("http-regular".into()), Arc::new(regular));
    let registration =
        serde_json::from_value(json!({"url": server.grpc_url, "worker_type": "prefill"})).unwrap();
    let worker = manager
        .add_worker(registration)
        .await
        .unwrap()
        .worker
        .unwrap();
    assert_eq!(worker.model_id, "mock-model");

    // P/D refresh reads the same registry as IGW registration.
    let _router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
    server.assert_control_authorization(&["GetModelInfo", "GetServerInfo", "GetKvEventSources"]);

    manager
        .remove_worker_from_registry(&server.grpc_url)
        .unwrap();
    let registration =
        serde_json::from_value(json!({"url": server.grpc_url, "model_id": "mock-model"})).unwrap();
    server.state.control_calls.lock().unwrap().clear();
    manager.add_worker(registration).await.unwrap();
    server.assert_control_authorization(&["GetModelInfo", "GetServerInfo", "GetKvEventSources"]);
    let request = serde_json::from_value(prompt(&[1], json!({"model": "mock-model"}))).unwrap();
    let response = manager.route_completion(None, &request, None).await;
    assert!(response.status().is_success(), "{}", response.status());
    assert!(server.captured().last().unwrap().authorization.is_none());
}

/// A wrong key surfaces as a failed startup wait, as on the HTTP path.
#[tokio::test]
async fn wrong_api_key_fails_the_grpc_startup_health_check() {
    let server = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".to_string()),
        ..MockVllmRs::default()
    })
    .await;
    let urls = vec![server.grpc_url.clone()];
    let mut cfg = config(urls.clone(), PolicyConfig::RoundRobin);
    cfg.api_key = Some("other-key".to_string());
    cfg.allow_plaintext_grpc_worker_auth = true;
    let error = Router::new(urls, &create_test_context(cfg))
        .await
        .expect_err("a wrong key must fail the startup wait");
    assert!(
        error
            .to_ascii_lowercase()
            .contains("authentication credentials"),
        "the rejection should surface in the startup error: {error}"
    );
}
