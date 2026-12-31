#![cfg(all(feature = "cpu", feature = "ready"))]

//! P/D disaggregation over `grpc://` prefill and decode pools.
//!
//! Two in-process `Inference` mocks stand in for vLLM Rust workers. The
//! router must send P a one-token `GenerateStream` with the connector's
//! `kv_transfer_params`, then send D a `GenerateStream` that carries P's
//! `FinishInfo.kv_transfer_params`. No GPU or KV connector is involved.
//!
//!   cargo test --features cpu,ready --test grpc_pd_routing

mod common;
#[path = "common/grpc_frontend_fixture.rs"]
mod fixture;
#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::Ordering;
use std::sync::OnceLock;
use std::time::Duration;

use common::create_test_context;
use common::mock_vllm_rs::{AuthorizationCheck, HoldGate, MockVllmRs, MockVllmRsServer};
use kv_fixture::KvPublisher;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use serde_json::{json, Value};
use tokio::time::timeout;
use vllm_router_rs::backend::EngineFrontend;
use vllm_router_rs::config::{
    KvConnector, PdKvEventSources, PolicyConfig, RouterConfig, RoutingMode,
};
use vllm_router_rs::policies::PolicyFactory;
use vllm_router_rs::protocols::spec::{ChatCompletionRequest, CompletionRequest};
use vllm_router_rs::routers::http::vllm_pd_router::VllmPDRouter;
use vllm_router_rs::routers::RouterTrait;

fn prefill_kv() -> Value {
    json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_engine_id": "P",
        "remote_block_ids": [[7, 8]],
        "remote_host": "prefill",
        "remote_port": 5600,
        "tp_size": 1,
    })
}

/// Process-wide recorder; series are labelled by each test's own mock URL.
fn metrics() -> &'static PrometheusHandle {
    static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
    HANDLE.get_or_init(|| PrometheusBuilder::new().install_recorder().unwrap())
}

fn worker_counter(name: &str, worker: &str) -> f64 {
    let prefix = format!("{name}{{worker=\"{worker}\"}} ");
    metrics()
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(&prefix).and_then(|n| n.parse().ok()))
        .unwrap_or(0.0)
}

fn placement_hits() -> f64 {
    let prefix = "vllm_router_kv_placement_lookups_total{result=\"hit\"} ";
    metrics()
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(prefix).and_then(|n| n.parse().ok()))
        .unwrap_or(0.0)
}

async fn pd_router(prefill: &MockVllmRsServer, decode: &MockVllmRsServer) -> VllmPDRouter {
    pd_router_with_dp(prefill, decode, 1).await
}

async fn pd_router_with_dp(
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
    dp_size: usize,
) -> VllmPDRouter {
    let router = pd_router_with_pools(&[prefill], decode, dp_size, PolicyConfig::RoundRobin).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    router
}

async fn pd_router_with_pools(
    prefills: &[&MockVllmRsServer],
    decode: &MockVllmRsServer,
    dp_size: usize,
    prefill_policy: PolicyConfig,
) -> VllmPDRouter {
    pd_router_with_kv_sources(
        prefills,
        decode,
        dp_size,
        prefill_policy,
        HashMap::new(),
        RouterConfig::default(),
        None,
    )
    .await
}

async fn pd_router_with_kv_sources(
    prefills: &[&MockVllmRsServer],
    decode: &MockVllmRsServer,
    dp_size: usize,
    prefill_policy: PolicyConfig,
    pd_kv_event_sources: HashMap<String, PdKvEventSources>,
    config: RouterConfig,
    bootstrap: Option<u16>,
) -> VllmPDRouter {
    metrics();
    let prefill_urls: Vec<(String, Option<u16>)> = prefills
        .iter()
        .map(|prefill| (prefill.grpc_url.clone(), bootstrap))
        .collect();
    let config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: vec![decode.grpc_url.clone()],
            prefill_policy: Some(prefill_policy.clone()),
            decode_policy: None,
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        pd_kv_event_sources,
        pd_worker_pairs: Default::default(),
        worker_startup_timeout_secs: 5,
        intra_node_data_parallel_size: dp_size,
        ..config
    };
    vllm_router_rs::config::ConfigValidator::validate(&config).unwrap();
    let ctx = create_test_context(config);
    // Separate P and D policy instances, as `RouterFactory` installs them.
    let policies = &ctx.policy_registry;
    let affinity = policies.kv_affinity_table();
    policies.set_prefill_policy(PolicyFactory::create_from_config(
        &prefill_policy,
        Some(&affinity),
    ));
    policies.set_decode_policy(PolicyFactory::create_from_config(
        &PolicyConfig::RoundRobin,
        Some(&affinity),
    ));
    let router = VllmPDRouter::new(prefill_urls, vec![decode.grpc_url.clone()], None, &ctx)
        .await
        .expect("grpc P/D workers should pass grpc.health.v1");
    router
}

fn chat(stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": stream,
    }))
    .unwrap()
}

fn completion(prompt: Value, stream: bool) -> CompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "prompt": prompt,
        "max_tokens": 8,
        "stream": stream,
    }))
    .unwrap()
}

async fn program_metrics() -> (String, tokio::task::JoinHandle<()>) {
    program_metrics_with_load((0, 0)).await
}

async fn program_metrics_with_load(
    (running, waiting): (usize, usize),
) -> (String, tokio::task::JoinHandle<()>) {
    let app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(move || async move {
            format!("vllm:kv_cache_usage_perc 0.0\nvllm:num_requests_waiting {waiting}\nvllm:num_requests_running {running}\n")
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (metrics_url, server)
}

async fn program_prefill(hold: Option<HoldGate>) -> MockVllmRsServer {
    MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold,
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await
}

async fn wait_for_prefill(server: &MockVllmRsServer) {
    timeout(Duration::from_secs(2), async {
        while server.captured().is_empty() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("Prefill was not dispatched");
}

async fn expect_held_prefill(
    server: &MockVllmRsServer,
    request: impl std::future::Future<Output = axum::response::Response>,
) {
    tokio::select! {
        response = request => panic!("Prefill should still be held, got {}", response.status()),
        () = wait_for_prefill(server) => {}
    }
}

async fn program_router(config: RouterConfig) -> VllmPDRouter {
    metrics();
    config.validate().unwrap();
    let ctx = create_test_context(config);
    let RoutingMode::VllmPrefillDecode {
        prefill_urls,
        decode_urls,
        ..
    } = &ctx.router_config.mode
    else {
        unreachable!()
    };
    let policies = &ctx.policy_registry;
    let affinity = policies.kv_affinity_table();
    let kv = || PolicyFactory::create_from_config(&ctx.router_config.policy, Some(&affinity));
    policies.set_prefill_policy(kv());
    policies.set_decode_policy(kv());
    VllmPDRouter::new(prefill_urls.clone(), decode_urls.clone(), None, &ctx)
        .await
        .unwrap()
}

async fn drain_success(response: axum::response::Response) {
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(
        status.is_success(),
        "{status}: {}",
        String::from_utf8_lossy(&body)
    );
}

#[tokio::test]
async fn grpc_program_reuses_prepared_ids_and_settles_two_turns_on_the_bound_decode() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        served_model_name: "primary".into(),
        served_model_aliases: vec!["another-alias".into(), "test-model".into()],
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        served_model_name: "primary".into(),
        served_model_aliases: vec!["test-model".into()],
        ..Default::default()
    })
    .await;
    let (metrics_url, metrics) = program_metrics().await;

    let mut config = program_pool(&[&prefill], &[&decode], 4, &metrics_url);
    let program = config.program_scheduling.as_mut().unwrap();
    program.decode_buffer_tokens = 8;
    program.pd.explicit_ttl = true;
    program.pd.progress_ttl = true;
    program.pd.max_decode_requests_per_target = 1;
    let router = program_router(config).await;
    router.pin_test_token_ids(vec![1, 2, 3]);

    for (ids, stream) in [(vec![3, 4, 5], false), (vec![3, 4, 5, 6], true)] {
        let mut request = completion(json!(ids), stream);
        request.other.insert(
            "vllm_xargs".into(),
            json!({
                "agentic_context": {
                    "program_id": "agent-task", "expected_resume": true,
                    "kv_retention_ttl_seconds": 2.0,
                }
            }),
        );
        let result = router.route_completion(None, &request, None).await;
        drain_success(result).await;
    }
    let p = prefill.captured();
    let d = decode.captured();
    assert_eq!((p.len(), d.len()), (2, 2));
    for ((p, d), expected) in p.iter().zip(&d).zip([vec![3, 4, 5], vec![3, 4, 5, 6]]) {
        assert_eq!(p.token_ids, expected);
        assert_eq!(d.token_ids, expected);
        assert_eq!(p.request_id, d.request_id);
    }
    assert_ne!(p[0].request_id, p[1].request_id);

    // An ordinary request on the same pool still uses native eligibility.
    let native = completion(json!([3, 4, 5]), false);
    drain_success(router.route_completion(None, &native, None).await).await;
    assert_eq!(prefill.captured()[2].token_ids, [3, 4, 5]);
    assert_eq!(decode.captured()[2].token_ids, [3, 4, 5]);
    metrics.abort();
}

#[tokio::test]
async fn grpc_program_reprices_prefill_after_waiting_for_decode() {
    let gate = HoldGate::new(1);
    let prefill = program_prefill(Some(gate.clone())).await;
    let decode = MockVllmRsServer::spawn().await;
    let (metrics_url, metrics) = program_metrics().await;
    let mut config = program_pool(&[&prefill], &[&decode], 2, &metrics_url);
    let program = config.program_scheduling.as_mut().unwrap();
    program.pd.max_decode_requests_per_target = 1;
    let publisher = KvPublisher::bind();
    config.pd_kv_event_sources.insert(
        prefill.grpc_url.clone(),
        prefill_source(&publisher, "mock-model"),
    );
    let router = program_router(config).await;
    let prompt: Vec<u32> = (0..33).collect();
    router.pin_test_token_ids(prompt.clone());
    let active = worker_change_turn("active-body", &prompt, true);
    let held = router.route_completion(None, &active, None).await;
    assert!(held.status().is_success());
    let waiting = worker_change_turn("waiting-for-decode", &prompt, true);
    let mut next = Box::pin(router.route_completion(None, &waiting, None));
    // Observe this turn's P selection before publishing the newly cached blocks.
    {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let handle = recorder.handle();
        while !handle.render().lines().any(|line| {
            line.starts_with("vllm_router_prefix_routing_decisions_total{")
                && line.contains(r#"stage="prefill""#)
        }) {
            tokio::select! {
                _ = &mut next => panic!("first response still holds D"),
                _ = tokio::task::yield_now() => {}
            }
        }
    }
    publisher.restore(&prompt[..32], 16).await;
    assert_eq!(prefill.captured().len(), 1);
    drop(held);
    tokio::select! {
        _ = &mut next => panic!("second Prefill should be blocked"),
        _ = wait_gauge(&prefill, 1.0) => {}
    }
    gate.release();
    drain_success(next.await).await;
    assert_eq!(prefill.captured()[1].token_ids, prompt);
    wait_gauge(&prefill, 0.0).await;
    metrics.abort();
}

fn program_pool(
    prefills: &[&MockVllmRsServer],
    decodes: &[&MockVllmRsServer],
    max_active: usize,
    metrics_url: &str,
) -> RouterConfig {
    let metrics_urls = prefills
        .iter()
        .chain(decodes)
        .map(|worker| (&worker.grpc_url, metrics_url))
        .collect::<HashMap<_, _>>();
    RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefills
                .iter()
                .map(|p| (p.grpc_url.clone(), None))
                .collect(),
            decode_urls: decodes.iter().map(|d| d.grpc_url.clone()).collect(),
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        policy: serde_json::from_value(json!({"type":"kv_aware"})).unwrap(),
        kv_connector: KvConnector::Nixl,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 5,
        program_scheduling: Some(
            serde_json::from_value(json!({
                "capacity_first_binding": true,
                "binding_strategy": "kv_aware",
                "token_capacity_per_dp_rank": 1024,
                "enable_batch_gain_admission": false,
                "max_active_programs_per_target": max_active,
                "metrics_interval_seconds": 0.02,
                "queue_timeout_seconds": 4,
                "force_resume_timeout_seconds": 4,
                "metrics_base_urls": metrics_urls,
                "pd": {"reserve_prefill_work": true, "max_prefill_requests_per_target": 1}
            }))
            .unwrap(),
        ),
        ..RouterConfig::default()
    }
}

async fn worker_change_router(
    prefills: &[&MockVllmRsServer],
    decode: &MockVllmRsServer,
    max_active: usize,
    metrics_url: &str,
) -> VllmPDRouter {
    let config = program_pool(prefills, &[decode], max_active, metrics_url);
    let router = program_router(config).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    router
}

fn worker_change_turn(name: &str, ids: &[u32], stream: bool) -> CompletionRequest {
    let mut request = completion(json!(ids), stream);
    request.model = Some("mock-model".into());
    request.other.insert(
        "vllm_xargs".into(),
        json!({
            "agentic_context":{"program_id":name, "expected_resume":false}
        }),
    );
    request
}

#[tokio::test]
async fn grpc_program_checks_implicit_and_pinned_ranks_before_registration() {
    async fn worker(size: u32) -> MockVllmRsServer {
        let mut state = MockVllmRs::default();
        state
            .server_info
            .parallelism
            .get_or_insert_default()
            .data_parallel_size = size;
        MockVllmRsServer::spawn_with_state(state).await
    }
    let decode = worker(2).await;
    for (p_size, size, suffix, expected) in [
        (None, 1, "@0", Ok(1)),
        (None, 2, "", Ok(2)),
        (None, 1, "", Err("unpinned")),
        (Some(1), 2, "", Err("outside DP size")),
    ] {
        let prefill = if let Some(size) = p_size {
            worker(size).await
        } else {
            MockVllmRsServer::spawn().await
        };
        let mut config = program_pool(&[&prefill], &[&decode], 1, "http://metrics");
        config.intra_node_data_parallel_size = size;
        let ctx = create_test_context(config);
        let result = VllmPDRouter::new(
            vec![(prefill.grpc_url.clone(), None)],
            vec![format!("{}{suffix}", decode.grpc_url)],
            None,
            &ctx,
        )
        .await;
        if let Err(reason) = expected {
            assert!(result.err().is_some_and(|e| e.to_string().contains(reason)));
            assert!(ctx.worker_registry.get_all().is_empty());
        } else {
            let router = result.unwrap();
            let workers = router.worker_registry().get_decode_workers();
            assert_eq!(Ok(workers.len()), expected);
            assert!(workers.iter().all(|w| w.dp_rank().is_some()));
        }
    }
}

#[tokio::test]
async fn grpc_program_validates_workers_and_labels_every_rank_on_add() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        served_model_name: "primary".into(),
        served_model_aliases: vec!["alias".into()],
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let (metrics_url, metrics) = program_metrics().await;
    let mut config = program_pool(&[&prefill], &[&decode], 2, &metrics_url);
    config.intra_node_data_parallel_size = 2;
    let router = program_router(config).await;
    let registry = router.worker_registry();
    let check_labels = || {
        assert_eq!(registry.get_all().len(), 4);
        for rank in 0..2 {
            let p = registry
                .get_by_url(&format!("{}@{rank}", prefill.grpc_url))
                .unwrap();
            let d = registry
                .get_by_url(&format!("{}@{rank}", decode.grpc_url))
                .unwrap();
            assert_eq!(p.model_id(), "unknown");
            assert_eq!(p.metadata().labels["pd_program_model_id"], "primary");
            assert_eq!(p.metadata().labels["served_model_aliases"], "alias");
            assert_eq!(d.model_id(), "unknown");
            assert_eq!(d.metadata().labels["pd_program_model_id"], "mock-model");
        }
    };
    check_labels();
    router
        .remove_prefill_server(&prefill.grpc_url)
        .await
        .unwrap();
    let incompatible = MockVllmRsServer::spawn_with_state(MockVllmRs {
        supports_token_ids_input: false,
        ..Default::default()
    })
    .await;
    let error = router
        .add_prefill_server(incompatible.grpc_url.clone(), None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("does not support token IDs"));
    assert!(registry.get_prefill_workers().is_empty());
    for (version, alias, reason) in [
        ("0.29.0", None, "requires vLLM 0.30.0"),
        ("unknown", None, "requires vLLM 0.30.0"),
        ("0.30.0", Some("alias,variant"), "comma in a model alias"),
        ("0.30.0", None, "metrics_base_urls"),
    ] {
        let mut state = MockVllmRs::default();
        state.server_info.engine_version = version.into();
        state.served_model_aliases = alias.into_iter().map(str::to_owned).collect();
        let worker = MockVllmRsServer::spawn_with_state(state).await;
        let error = router
            .add_decode_server(worker.grpc_url.clone())
            .await
            .unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(registry.get_decode_workers().len(), 2);
    }
    router
        .add_prefill_server(prefill.grpc_url.clone(), None)
        .await
        .unwrap();
    check_labels();
    metrics.abort();
}

#[tokio::test]
async fn grpc_program_holds_decode_permit_until_abort_finishes() {
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let prefill = program_prefill(None).await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        abort_gate: Some(gate.clone()),
        ..slow_decode()
    })
    .await;
    let (url, metrics) = program_metrics().await;
    let mut config = program_pool(&[&prefill], &[&decode], 2, &url);
    config
        .program_scheduling
        .as_mut()
        .unwrap()
        .pd
        .max_decode_requests_per_target = 1;
    let router = program_router(config).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    let d = router
        .worker_registry()
        .get_by_url(&decode.grpc_url)
        .unwrap();
    let first = worker_change_turn("first", &[1, 2, 3], true);
    let response = router.route_completion(None, &first, None).await;
    assert!(response.status().is_success());
    // An embedding caller may drop the body outside the routing runtime.
    std::thread::spawn(move || drop(response)).join().unwrap();
    wait_for_abort(&decode, &decode.captured()[0].request_id).await;
    assert_eq!(d.load(), 1);
    let next = worker_change_turn("next", &[4, 5, 6], true);
    let mut waiting = Box::pin(router.route_completion(None, &next, None));
    assert!(timeout(Duration::from_millis(80), &mut waiting)
        .await
        .is_err());
    assert_eq!(prefill.captured().len(), 1);
    gate.add_permits(2);
    let response = timeout(Duration::from_secs(2), waiting).await.unwrap();
    assert!(response.status().is_success());
    assert_eq!(decode.captured().len(), 2);
    drop(response);
    wait_for_idle(d.as_ref()).await;
    metrics.abort();
}

#[tokio::test]
async fn grpc_program_prefill_abort_holds_only_p_until_retries_finish() {
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let hold = HoldGate::hold_all();
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(hold.clone()),
        abort_gate: Some(gate.clone()),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let spare = program_prefill(None).await;
    let decode = MockVllmRsServer::spawn().await;
    let (metrics_url, metrics) = program_metrics().await;
    let prefills = [&prefill, &spare];
    let mut config = program_pool(&prefills, &[&decode], 2, &metrics_url);
    let program = config.program_scheduling.as_mut().unwrap();
    program.pd.max_decode_requests_per_target = 1;
    let router = program_router(config).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    let registry = router.worker_registry();
    let p = registry.get_by_url(&prefill.grpc_url).unwrap();
    let other = registry.get_by_url(&spare.grpc_url).unwrap();
    let d = registry.get_by_url(&decode.grpc_url).unwrap();
    other.set_healthy(false);

    let first = worker_change_turn("cancel", &[1, 2, 3], false);
    let mut started = Box::pin(router.route_completion(None, &first, None));
    expect_held_prefill(&prefill, &mut started).await;
    assert_eq!(d.load(), 1);
    drop(started);
    wait_for_abort(&prefill, &prefill.captured()[0].request_id).await;
    assert_eq!((p.load(), d.load()), (1, 0));
    assert!(decode.captured().is_empty());

    // While the cancelled Prefill waits for Abort, another Prefill must be
    // able to use the same Decode rank's only execution permit.
    p.set_healthy(false);
    other.set_healthy(true);
    let next = worker_change_turn("next", &[4, 5, 6], false);
    let response = timeout(
        Duration::from_secs(2),
        router.route_completion(None, &next, None),
    )
    .await
    .expect("the unused Decode permit was retained by Prefill cleanup");
    drain_success(response).await;
    assert_eq!(decode.captured()[0].token_ids, vec![4, 5, 6]);
    // Return to the original P. Its permit stays busy across both Abort calls.
    other.set_healthy(false);
    p.set_healthy(true);
    let retry = worker_change_turn("retry", &[7, 8, 9], false);
    let mut waiting = Box::pin(router.route_completion(None, &retry, None));
    let id = prefill.captured()[0].request_id.clone();
    for count in 1..=2 {
        wait_for_aborts(&prefill, &id, count).await;
        assert_eq!(p.load(), 1);
        assert!(timeout(Duration::from_millis(80), &mut waiting)
            .await
            .is_err());
        assert_eq!(prefill.captured().len(), 1);
        gate.add_permits(1);
    }
    hold.release();
    drain_success(timeout(Duration::from_secs(2), waiting).await.unwrap()).await;
    assert_eq!(prefill.captured()[1].token_ids, vec![7, 8, 9]);
    wait_for_idle(p.as_ref()).await;
    metrics.abort();
}

async fn replace_grpc_prefill(router: &VllmPDRouter, prefill: &MockVllmRsServer) {
    router
        .remove_prefill_server(&prefill.grpc_url)
        .await
        .unwrap();
    router
        .add_prefill_server(prefill.grpc_url.clone(), None)
        .await
        .unwrap();
}

#[tokio::test]
async fn sequential_grpc_program_does_not_send_decode_to_a_drained_registration() {
    for replace_prefill in [false, true] {
        let gate = HoldGate::hold_all();
        let prefill = program_prefill(Some(gate.clone())).await;
        let decode = MockVllmRsServer::spawn().await;
        let (metrics_url, metrics) = program_metrics().await;
        let router = worker_change_router(&[&prefill], &decode, 1, &metrics_url).await;
        let request = worker_change_turn("draining", &[1, 2, 3], false);
        let turn = router.route_completion(None, &request, None);
        let drain = async {
            wait_for_prefill(&prefill).await;
            if replace_prefill {
                replace_grpc_prefill(&router, &prefill).await;
            } else {
                router.remove_decode_server(&decode.grpc_url).await.unwrap();
            }
            gate.release();
        };
        let (response, ()) = tokio::join!(turn, drain);
        assert_eq!(
            response.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert!(decode.captured().is_empty());
        metrics.abort();
    }
}

#[tokio::test]
async fn grpc_program_does_not_dispatch_decode_on_a_push_handoff() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let (url, metrics) = program_metrics().await;
    let router = worker_change_router(&[&prefill], &decode, 1, &url).await;
    let request = worker_change_turn("push", &[1, 2, 3], false);
    let response = router.route_completion(None, &request, None).await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
    assert!(decode.captured().is_empty());
    metrics.abort();
}

#[tokio::test]
async fn grpc_program_replans_prefill_after_worker_loss_while_waiting() {
    // Exercise the wait at both the scheduler's D capacity and the P execution gate.
    for max_active in [1, 2] {
        let unused_prefill = program_prefill(None).await;
        let hold = HoldGate::hold_all();
        let old_prefill = program_prefill((max_active == 2).then(|| hold.clone())).await;
        let decode = MockVllmRsServer::spawn().await;
        let (metrics_url, metrics) = program_metrics().await;
        let router = worker_change_router(
            &[&old_prefill, &unused_prefill],
            &decode,
            max_active,
            &metrics_url,
        )
        .await;
        let registry = router.worker_registry();
        let old = registry.get_by_url(&old_prefill.grpc_url).unwrap();
        let replacement = registry.get_by_url(&unused_prefill.grpc_url).unwrap();
        replacement.set_healthy(false);

        let first = worker_change_turn("first", &[1, 2, 3], true);
        let second = worker_change_turn("second", &[4, 5, 6], false);
        let mut in_flight = Box::pin(router.route_completion(None, &first, None));
        let mut waiting = Box::pin(router.route_completion(None, &second, None));
        let held = if max_active == 1 {
            let response = timeout(Duration::from_secs(2), &mut in_flight)
                .await
                .unwrap();
            assert!(response.status().is_success());
            Some(response)
        } else {
            expect_held_prefill(&old_prefill, &mut in_flight).await;
            None
        };
        assert!(timeout(Duration::from_millis(80), &mut waiting)
            .await
            .is_err());
        assert_eq!(old_prefill.captured().len(), 1);
        replacement.set_healthy(true);
        old.set_healthy(false);
        drop(held);

        let next = timeout(Duration::from_secs(2), &mut waiting);
        let response = if max_active == 1 {
            next.await.unwrap()
        } else {
            tokio::select! {
                _ = &mut in_flight => panic!("old P must still hold its execution permit"),
                result = next => result.unwrap(),
            }
        };
        drain_success(response).await;
        assert_eq!(old_prefill.captured().len(), 1);
        assert_eq!(unused_prefill.captured()[0].token_ids, vec![4, 5, 6]);
        assert_eq!(decode.captured().last().unwrap().token_ids, vec![4, 5, 6]);
        drop(in_flight);
        hold.release();
        metrics.abort();
    }
}

struct PairedProgramWorkers {
    router: VllmPDRouter,
    prefill: MockVllmRsServer,
    paired_decode: MockVllmRsServer,
    unpaired_decode: MockVllmRsServer,
    _other_model_prefill: MockVllmRsServer,
    metrics: tokio::task::JoinHandle<()>,
}

impl PairedProgramWorkers {
    async fn spawn(hold: Option<HoldGate>) -> Self {
        let prefill = program_prefill(hold).await;
        let other_model_prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
            served_model_name: "other-model".into(),
            ..Default::default()
        })
        .await;
        let paired_decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            served_model_name: "decode-primary".into(),
            served_model_aliases: vec!["mock-model".into()],
            ..Default::default()
        })
        .await;
        let unpaired_decode = MockVllmRsServer::spawn().await;
        let (metrics_url, metrics) = program_metrics().await;
        let mut config = program_pool(
            &[&prefill, &other_model_prefill],
            &[&paired_decode, &unpaired_decode],
            1,
            &metrics_url,
        );
        config.pd_worker_pairs = HashMap::from([
            (
                prefill.grpc_url.clone(),
                vec![paired_decode.grpc_url.clone()],
            ),
            (
                other_model_prefill.grpc_url.clone(),
                vec![unpaired_decode.grpc_url.clone()],
            ),
        ]);
        let router = program_router(config).await;
        router.pin_test_token_ids(vec![1, 2, 3]);
        Self {
            router,
            prefill,
            paired_decode,
            unpaired_decode,
            _other_model_prefill: other_model_prefill,
            metrics,
        }
    }
}

impl Drop for PairedProgramWorkers {
    fn drop(&mut self) {
        self.metrics.abort();
    }
}

#[tokio::test]
async fn grpc_program_pair_eligibility_survives_observer_refresh() {
    let fixture = PairedProgramWorkers::spawn(None).await;
    let initial = worker_change_turn("hold-paired-decode", &[1, 2, 3], true);
    let held = fixture.router.route_completion(None, &initial, None).await;
    assert!(held.status().is_success());
    let mut next = worker_change_turn("wait-for-paired-decode", &[4, 5, 6], false);
    // Even without an explicit model, the free Decode cannot consume a
    // different model's Prefill. The matching pair must still work later.
    next.model = None;
    let mut waiting = Box::pin(fixture.router.route_completion(None, &next, None));
    // The observer refreshes every 20 ms. The idle Decode paired only
    // with a different model's Prefill must never win this turn.
    if let Ok(response) = timeout(Duration::from_millis(150), &mut waiting).await {
        panic!(
            "a Program must wait for an eligible Decode rank, returned {}",
            response.status()
        );
    }
    assert_eq!(fixture.prefill.captured().len(), 1);
    drop(held);

    let response = timeout(Duration::from_secs(2), waiting).await.unwrap();
    drain_success(response).await;
    assert_eq!(fixture.paired_decode.captured().len(), 2);
    assert!(fixture.unpaired_decode.captured().is_empty());
}

#[tokio::test]
async fn grpc_program_pair_rejection_preserves_live_decode_dispatch() {
    let hold = HoldGate::hold_all();
    let fixture = PairedProgramWorkers::spawn(Some(hold.clone())).await;
    let initial = worker_change_turn("live-paired-decode", &[1, 2, 3], false);
    let mut live = Box::pin(fixture.router.route_completion(None, &initial, None));
    expect_held_prefill(&fixture.prefill, &mut live).await;
    let worker = fixture
        .router
        .worker_registry()
        .get_by_url(&fixture.prefill.grpc_url)
        .unwrap();
    worker.set_healthy(false);
    let rejected = worker_change_turn("no-compatible-prefill", &[4, 5, 6], false);
    let response = fixture.router.route_completion(None, &rejected, None).await;
    assert_eq!(
        response.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    worker.set_healthy(true);
    hold.release();

    let response = timeout(Duration::from_secs(2), live).await.unwrap();
    drain_success(response).await;
    assert_eq!(fixture.paired_decode.captured().len(), 1);
    assert!(fixture.unpaired_decode.captured().is_empty());
}

/// Replay harnesses send token ids, so the router must accept them without a
/// tokenizer round trip on either leg and answer in the completion shape.
#[tokio::test]
async fn grpc_pd_completion_passes_client_token_ids_to_both_legs() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    // No second pin: `pd_router` already pins ids the client does not send, which is
    // what makes the captured client ids meaningful.

    let response = router
        .route_completion(None, &completion(json!([11, 12, 13, 14]), false), None)
        .await;
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["object"], "text_completion", "{json}");
    assert!(json["choices"][0].get("message").is_none(), "{json}");
    assert!(
        json["id"].as_str().unwrap_or_default().starts_with("cmpl-"),
        "{json}"
    );

    assert_eq!(prefill.captured()[0].token_ids, vec![11, 12, 13, 14]);
    assert_eq!(decode.captured()[0].token_ids, vec![11, 12, 13, 14]);
}

/// The same path must serve a streaming completion: completion-shaped chunks carrying
/// `choices[].text` (never chat deltas) and a terminal `[DONE]`.
#[tokio::test]
async fn grpc_pd_completion_streams_text_completion_events() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;

    let response = router
        .route_completion(None, &completion(json!([11, 12, 13]), true), None)
        .await;
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains("data: [DONE]"),
        "stream must terminate: {text}"
    );

    let chunks: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| serde_json::from_str(payload).ok())
        .collect();
    assert!(!chunks.is_empty(), "{text}");

    let mut streamed = String::new();
    for chunk in &chunks {
        assert_eq!(chunk["object"], "text_completion", "{chunk}");
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        assert!(
            choice.get("delta").is_none(),
            "completion chunks must not use chat deltas: {chunk}"
        );
        if let Some(piece) = choice["text"].as_str() {
            streamed.push_str(piece);
        }
    }
    assert!(!streamed.is_empty(), "no text streamed: {text}");
}

#[tokio::test]
async fn grpc_pd_does_not_record_http_cancellation() {
    use axum::{body::Body, http::Request};
    use std::sync::Arc;
    use tower::ServiceExt;
    use vllm_router_rs::server::{build_app, AppState};

    let hold = HoldGate::hold_all();
    let p = program_prefill(Some(hold.clone())).await;
    let d = MockVllmRsServer::spawn().await;
    let context = create_test_context(RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(p.grpc_url.clone(), None)],
            decode_urls: vec![d.grpc_url.clone()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        worker_startup_timeout_secs: 5,
        ..Default::default()
    });
    let router = VllmPDRouter::new(
        vec![(p.grpc_url.clone(), None)],
        vec![d.grpc_url.clone()],
        None,
        &context,
    )
    .await
    .unwrap();
    router.pin_test_token_ids(vec![11, 12, 13]);
    // Another model in the shared registry is served over HTTP.
    context
        .worker_registry
        .register(Arc::new(vllm_router_rs::core::BasicWorker::new(
            "http://other:8000".into(),
            vllm_router_rs::core::WorkerType::Regular,
        )));
    let app = build_app(
        Arc::new(AppState {
            router: Arc::new(router),
            context,
            concurrency_queue_tx: None,
            router_manager: None,
        }),
        1024,
        vec![],
        vec![],
        false,
    );
    let recorder = PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let request = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model":"test-model","prompt":[11,12,13],"max_tokens":5}"#,
        ))
        .unwrap();
    let mut run = Box::pin(app.oneshot(request));
    tokio::select! {
        result = &mut run => panic!("request completed before prefill: {result:?}"),
        _ = wait_for_prefill(&p) => {}
    }
    drop(run);
    hold.release();
    let scrape = recorder.handle().render();
    assert!(
        !scrape.contains("vllm_router_requests_cancelled_total{"),
        "{scrape}"
    );
}

/// A prompt the gRPC wire cannot carry is rejected before any worker is used.
#[tokio::test]
async fn grpc_pd_completion_rejects_text_prompts() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;

    let response = router
        .route_completion(None, &completion(json!("hello"), false), None)
        .await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
    assert!(prefill.captured().is_empty());
    assert!(decode.captured().is_empty());
}

#[tokio::test]
async fn grpc_pd_unavailable_pool_rejects_before_request_preparation() {
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn().await;
    // Leave the tokenizer unpinned so preparing either request would try to
    // resolve a model before reaching the availability guard.
    let router = pd_router_with_pools(&[&prefill], &decode, 1, PolicyConfig::RoundRobin).await;
    router.worker_registry().get_prefill_workers()[0].set_healthy(false);

    let chat_response = router.route_chat(None, &chat(false), None).await;
    let completion_response = router
        .route_completion(None, &completion(json!([11, 12, 13]), false), None)
        .await;
    for response in [chat_response, completion_response] {
        assert_eq!(
            response.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"No available workers: 0 prefill, 1 decode");
    }
    assert!(prefill.captured().is_empty());
    assert!(decode.captured().is_empty());
}

async fn mooncake_router(
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
) -> (VllmPDRouter, std::net::SocketAddr) {
    mooncake_router_with_config(prefill, decode, RouterConfig::default()).await
}

async fn mooncake_router_with_config(
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
    config: RouterConfig,
) -> (VllmPDRouter, std::net::SocketAddr) {
    let (router, addr) = mooncake_native(prefill, decode, config).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    (router, addr)
}

async fn mooncake_native(
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
    config: RouterConfig,
) -> (VllmPDRouter, std::net::SocketAddr) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().route(
        "/query",
        axum::routing::get(|| async { axum::Json(json!({"0": {"engine_id": "P"}})) }),
    );
    let bootstrap = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let router = pd_router_with_kv_sources(
        &[prefill],
        decode,
        1,
        PolicyConfig::RoundRobin,
        HashMap::new(),
        RouterConfig {
            kv_connector: KvConnector::Mooncake,
            ..config
        },
        Some(addr.port()),
    )
    .await;
    bootstrap.abort();
    (router, addr)
}

#[tokio::test]
async fn parsed_decode_failure_cancels_prefill_behind_a_full_sse_queue() {
    use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer};
    let model = fixture::named_model("Qwen3-");
    let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
    let piece = |i: usize| format!("hello {i} ");
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model":model.path().to_str().unwrap(),"messages":[{"role":"user","content":"Call weather"}],
        "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
        "tool_choice":"auto","stream":true,"max_tokens":8192
    })).unwrap();
    enum Client {
        Drain,
        Stall,
        Disconnect,
    }
    for (count, fail_decode, hold_prefill, client) in [
        (64, true, true, Client::Drain),
        (64, false, false, Client::Drain),
        (1800, false, true, Client::Drain),
        (1800, false, false, Client::Stall),
        (1800, false, false, Client::Disconnect),
    ] {
        let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
            reply_delay: if hold_prefill {
                std::time::Duration::from_secs(30)
            } else {
                std::time::Duration::from_millis(250)
            },
            ..Default::default()
        })
        .await;
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            frames: Some(
                (0..count)
                    .map(|i| {
                        let text = piece(i);
                        let ids = tokenizer.encode(&text, false).unwrap();
                        (text, ids)
                    })
                    .collect(),
            ),
            aborted_finishes_remaining: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(
                usize::from(fail_decode),
            )),
            ..Default::default()
        })
        .await;
        let (router, _) = mooncake_native(
            &prefill,
            &decode,
            RouterConfig {
                sse_forward_stall_timeout_secs: 1,
                ..Default::default()
            },
        )
        .await;
        // Nobody reads the body before route_chat returns. A failed D must
        // cancel P even when the parser has filled its ordinary forwarding queue.
        let mut response = tokio::time::timeout(
            std::time::Duration::from_secs(8),
            router.route_chat(None, &request, None),
        )
        .await
        .expect("Decode failure hidden behind SSE backpressure");
        let status = response.status();
        let id = decode.captured()[0].request_id.clone();
        if hold_prefill {
            wait_for_abort(&prefill, &id).await;
            wait_for_abort(&decode, &id).await;
        }
        if !matches!(client, Client::Drain) {
            use http_body_util::BodyExt;
            assert_eq!(status, 200);
            // Staging can fill both the prefix and live queue. Neither internal
            // reads nor holding the response count as polling the client body.
            tokio::time::sleep(Duration::from_millis(1500)).await;
            assert!(decode.aborts().is_empty());
            let frame = response.body_mut().frame().await.unwrap().unwrap();
            assert!(frame.data_ref().unwrap().starts_with(b"data: "));
            if matches!(client, Client::Disconnect) {
                drop(response);
                wait_for_abort(&decode, &id).await;
            } else {
                // The client stops at a replayed frame without polling live data.
                wait_for_abort(&decode, &id).await;
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let tail = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(tail.matches("data: ").count() > 8);
                assert!(tail.trim_end().lines().last().unwrap().contains("stalled"));
                assert!(!tail.contains("[DONE]"));
            }
            // Wait past the 500 ms retry for an unanswered RPC. This one answered.
            tokio::time::sleep(Duration::from_millis(600)).await;
            assert!(prefill.aborts().is_empty());
            assert_eq!(decode.aborts(), vec![id]);
            continue;
        }
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        if fail_decode {
            assert_eq!(status, 200);
            assert!(body.matches("data: ").count() > 17);
            assert!(body.contains("abort") && !body.contains("[DONE]"));
        } else if hold_prefill {
            assert_eq!(status, 504);
            assert!(body.contains("stalled waiting for Prefill"));
        } else {
            assert_eq!(status, 200);
            let content: String = body
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter_map(|chunk| {
                    chunk["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(str::to_owned)
                })
                .collect();
            assert_eq!(content, (0..count).map(piece).collect::<String>());
            assert_eq!(body.matches("[DONE]").count(), 1);
            assert!(prefill.aborts().is_empty() && decode.aborts().is_empty());
        }
    }
}

#[tokio::test]
async fn grpc_pd_mooncake_prefill_timeout_keeps_load_until_abort() {
    check_mooncake_timeout(true).await;
}

#[tokio::test]
async fn grpc_pd_mooncake_decode_timeout_before_headers_keeps_load_until_abort() {
    check_mooncake_timeout(false).await;
}

#[tokio::test]
async fn grpc_pd_mooncake_decode_deadline_after_headers() {
    for stream in [false, true] {
        let prefill = MockVllmRsServer::spawn().await;
        let decode = MockVllmRsServer::spawn().await;
        *decode.state.next_generate.lock().unwrap() = Some(Ok(vec![
            Ok(vllm_router_rs::backend::pb::GenerateResponse {
                prompt_info: Some(Default::default()),
                ..Default::default()
            }),
            Err(tonic::Status::deadline_exceeded("worker deadline")),
        ]));
        let (router, _) = mooncake_router(&prefill, &decode).await;
        let response = router.route_chat(None, &chat(stream), None).await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        if stream {
            assert_eq!(status, 200);
            assert!(
                text.contains(r#""error":"gRPC stream exceeded request timeout""#),
                "{text}"
            );
            assert!(!text.contains("[DONE]"));
        } else {
            assert_eq!(status, 504, "{text}");
            assert_eq!(text, "gRPC stream exceeded request timeout");
        }
        wait_for_abort(&decode, &decode.captured()[0].request_id).await;
    }
}

async fn check_mooncake_timeout(timeout_prefill: bool) {
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let stalled = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(common::mock_vllm_rs::HoldGate::hold_all()),
        abort_gate: Some(gate.clone()),
        ..Default::default()
    })
    .await;
    let peer = MockVllmRsServer::spawn().await;
    let config = RouterConfig {
        request_timeout_secs: 2,
        ..Default::default()
    };
    let (router, _) = if timeout_prefill {
        mooncake_router_with_config(&stalled, &peer, config).await
    } else {
        mooncake_router_with_config(&peer, &stalled, config).await
    };
    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(response.status(), axum::http::StatusCode::GATEWAY_TIMEOUT);
    let id = stalled.captured()[0].request_id.clone();
    wait_for_abort(&stalled, &id).await;
    let registry = router.worker_registry();
    let worker = registry.get_by_url(&stalled.grpc_url).unwrap();
    assert_eq!(worker.load(), 1);
    assert_eq!(registry.get_by_url(&peer.grpc_url).unwrap().load(), 0);
    gate.add_permits(1);
    wait_for_aborts(&stalled, &id, 2).await;
    assert_eq!(worker.load(), 1);
    gate.add_permits(1);
    wait_for_idle(worker.as_ref()).await;
}

async fn wait_for_idle(worker: &dyn vllm_router_rs::core::Worker) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while worker.load() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn grpc_pd_mooncake_decode_rejection_counts_both_workers_in_either_order() {
    for prefill_first in [false, true] {
        let delayed = || MockVllmRs {
            reply_delay: PREFILL_DELAY,
            ..Default::default()
        };
        let prefill = MockVllmRsServer::spawn_with_state(if prefill_first {
            MockVllmRs::default()
        } else {
            delayed()
        })
        .await;
        let decode = MockVllmRsServer::spawn_with_state(delayed()).await;
        if prefill_first {
            decode
                .state
                .stream_failures_remaining
                .store(1, Ordering::Relaxed);
        } else {
            decode.state.failures_remaining.store(1, Ordering::Relaxed);
        }
        let (router, _) = mooncake_router(&prefill, &decode).await;
        let response = router.route_chat(None, &chat(false), None).await;
        assert!(!response.status().is_success());
        assert_eq!(
            worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
            1.0
        );
        assert_eq!(
            worker_counter("vllm_router_pd_prefill_requests_total", &prefill.grpc_url),
            1.0
        );
        assert_eq!(
            worker_counter("vllm_router_pd_decode_requests_total", &decode.grpc_url),
            1.0
        );
    }
}

#[tokio::test]
async fn grpc_pd_mooncake_failure_keeps_each_leg_charged_until_abort_finishes() {
    for fail_prefill in [true, false] {
        let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
        let failed_gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
        let failing = MockVllmRsServer::spawn_with_state(MockVllmRs {
            reply_delay: PREFILL_DELAY,
            abort_gate: Some(failed_gate.clone()),
            ..Default::default()
        })
        .await;
        failing
            .state
            .stream_failures_remaining
            .store(1, Ordering::Relaxed);
        let peer = MockVllmRsServer::spawn_with_state(MockVllmRs {
            reply_delay: std::time::Duration::from_secs(30),
            abort_gate: Some(gate.clone()),
            ..Default::default()
        })
        .await;
        let (router, _) = if fail_prefill {
            mooncake_router(&failing, &peer).await
        } else {
            mooncake_router(&peer, &failing).await
        };
        let worker = router.worker_registry().get_by_url(&peer.grpc_url).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let response = router.route_chat(None, &chat(true), None).await;
            if fail_prefill {
                assert!(!response.status().is_success());
            } else {
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                assert!(String::from_utf8_lossy(&body).contains("decode failed"));
            }
            let id = peer.captured()[0].request_id.clone();
            wait_for_abort(&peer, &id).await;
            assert_eq!(worker.load(), 1);
            if !fail_prefill {
                wait_for_abort(&failing, &id).await;
                let failed = router
                    .worker_registry()
                    .get_by_url(&failing.grpc_url)
                    .unwrap();
                assert_eq!(failed.load(), 1);
                failed_gate.add_permits(2);
                while failed.load() != 0 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(worker.load(), 1);
            }
            gate.add_permits(2);
            while worker.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("failure should return before the peer acknowledges cancellation");
    }
}

#[tokio::test]
async fn grpc_pd_mooncake_v1_dispatches_with_bootstrap_and_cancels_both_legs() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        reply_delay: PREFILL_DELAY,
        abort_gate: Some(std::sync::Arc::new(tokio::sync::Semaphore::new(0))),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        reply_delay: PREFILL_DELAY,
        abort_gate: Some(std::sync::Arc::new(tokio::sync::Semaphore::new(0))),
        ..Default::default()
    })
    .await;
    let config = RouterConfig {
        api_key: Some("worker-secret".into()),
        allow_plaintext_grpc_worker_auth: true,
        ..Default::default()
    };
    let (router, addr) = mooncake_router_with_config(&prefill, &decode, config).await;
    disconnect_with_both_legs_active(&router, &prefill, &decode).await;
    let (p, d) = (prefill.captured(), decode.captured());
    assert_eq!((p.len(), d.len()), (1, 1));
    let pkv = p[0].kv_transfer_params.as_ref().unwrap();
    let dkv = d[0].kv_transfer_params.as_ref().unwrap();
    assert!(pkv["transfer_id"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(pkv["transfer_id"], dkv["transfer_id"]);
    assert_eq!(dkv["remote_engine_id"], "P");
    assert_eq!(dkv["remote_bootstrap_addr"], format!("http://{addr}"));
    send_chat_ok(&router).await;
}

#[tokio::test]
async fn grpc_pd_mooncake_v2_rejects_missing_handoff_before_decode() {
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router_with_kv_sources(
        &[&prefill],
        &decode,
        1,
        PolicyConfig::RoundRobin,
        HashMap::new(),
        RouterConfig {
            kv_connector: KvConnector::MooncakeV2,
            ..Default::default()
        },
        None,
    )
    .await;
    router.pin_test_token_ids(vec![1, 2, 3]);

    let response = router
        .route_completion(None, &completion(json!([11, 12, 13]), false), None)
        .await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
    assert_eq!(prefill.captured().len(), 1);
    assert!(decode.captured().is_empty());
    assert_eq!(router.worker_registry().get_decode_workers()[0].load(), 0);
}

#[tokio::test]
async fn grpc_pd_hands_prefill_kv_params_to_decode() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;

    for stream in [false, true] {
        let response = router.route_chat(None, &chat(stream), None).await;
        assert!(response.status().is_success(), "stream={stream}");
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("hello from worker"),
            "stream={stream}: {body}"
        );
    }

    let p = prefill.captured();
    let d = decode.captured();
    assert_eq!((p.len(), d.len()), (2, 2));
    for (p, d) in p.iter().zip(&d) {
        assert!(!p.unary, "prefill streams so it can report progress");
        assert_eq!((p.max_new_tokens, p.min_new_tokens), (1, 1));
        let sent = p.kv_transfer_params.as_ref().expect("prefill kv params");
        assert_eq!(sent["do_remote_decode"], true);
        assert_eq!(sent["do_remote_prefill"], false);

        assert!(!d.unary, "decode must stream");
        assert_eq!(d.max_new_tokens, 8);
        assert_eq!(d.kv_transfer_params.as_ref(), Some(&prefill_kv()));
        assert_eq!(d.token_ids, p.token_ids);
        assert_eq!(d.request_id, p.request_id);
        assert!(!d.had_text_prompt && !p.had_text_prompt);
    }
    assert!(prefill.aborts().is_empty() && decode.aborts().is_empty());
}

#[tokio::test]
async fn grpc_pd_selects_decode_after_prefill_finishes() {
    check_grpc_deferred_decode(false, false).await;
}

#[tokio::test]
async fn grpc_pd_cache_selection_refreshes_after_prefill() {
    check_grpc_deferred_decode(true, false).await;
}

#[tokio::test]
async fn grpc_pd_cache_selection_includes_new_decode_worker() {
    check_grpc_deferred_decode(true, true).await;
}

fn kv_decode_policy() -> PolicyConfig {
    PolicyConfig::KvAware {
        router_temperature: 0.0,
        kv_penalty_host: 0.8,
        kv_penalty_external: 0.6,
        kv_penalty_disk: 0.4,
        static_kv_event_sources: Default::default(),
    }
}

async fn nixl_router(
    p_urls: Vec<(String, Option<u16>)>,
    d_urls: Vec<String>,
    decode_policy: PolicyConfig,
) -> VllmPDRouter {
    let config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: p_urls.clone(),
            decode_urls: d_urls.clone(),
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: Some(decode_policy.clone()),
            discovery_address: None,
        },
        kv_connector: KvConnector::Nixl,
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let ctx = create_test_context(config);
    ctx.policy_registry
        .set_prefill_policy(PolicyFactory::create_from_config(
            &PolicyConfig::RoundRobin,
            None,
        ));
    ctx.policy_registry
        .set_decode_policy(PolicyFactory::create_from_config(&decode_policy, None));
    VllmPDRouter::new(p_urls, d_urls, None, &ctx).await.unwrap()
}

async fn check_grpc_deferred_decode(cache_aware: bool, new_worker: bool) {
    use std::sync::Arc;
    use std::time::Duration;

    let p_gate = HoldGate::hold_all();
    let d_gate = HoldGate::hold_all();
    let p0 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(p_gate.clone()),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let p1 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let d0 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: (!new_worker).then(|| d_gate.clone()),
        ..Default::default()
    })
    .await;
    let d1 = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: new_worker.then(|| d_gate.clone()),
        ..Default::default()
    })
    .await;
    let p_urls = vec![(p0.grpc_url.clone(), None), (p1.grpc_url.clone(), None)];
    let d_urls = if new_worker {
        vec![d0.grpc_url.clone()]
    } else {
        vec![d0.grpc_url.clone(), d1.grpc_url.clone()]
    };
    let decode_policy = if cache_aware {
        PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 3600,
            max_tree_size: 100_000,
        }
    } else {
        kv_decode_policy()
    };
    let router = Arc::new(nixl_router(p_urls, d_urls, decode_policy).await);
    router.pin_test_token_ids(vec![1, 2, 3]);
    let first = {
        let router = router.clone();
        tokio::spawn(async move { router.route_chat(None, &chat(false), None).await })
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        while p0.captured().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let removed = if new_worker {
        let registry = router.worker_registry();
        let old = registry.remove_by_url(&d0.grpc_url).unwrap();
        registry.register(Arc::new(vllm_router_rs::core::BasicWorker::new(
            d1.grpc_url.clone(),
            vllm_router_rs::core::WorkerType::Decode,
        )));
        Some(old)
    } else {
        None
    };
    let second = {
        let router = router.clone();
        tokio::spawn(async move { router.route_chat(None, &chat(false), None).await })
    };
    // With two decode workers, cache-aware breaks the cold load tie at random,
    // so record which worker the second request warmed.
    let warmed = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if !new_worker && !d0.captured().is_empty() {
                return &d0;
            }
            if (new_worker || cache_aware) && !d1.captured().is_empty() {
                return &d1;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    if let Some(old) = removed {
        router.worker_registry().register(old);
    }
    p_gate.release();
    tokio::time::timeout(Duration::from_secs(5), async {
        while d0.captured().len() + d1.captured().len() < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    if new_worker {
        assert_eq!(
            d1.captured().len(),
            2,
            "new worker's warmed prefix must be scored at commit"
        );
    } else if cache_aware {
        assert_eq!(
            warmed.captured().len(),
            2,
            "the first request must see the prefix warmed while prefill waited"
        );
    } else {
        assert_eq!(
            d1.captured().len(),
            1,
            "the first request must see D0's new load"
        );
    }
    d_gate.release();
    assert!(tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
        .status()
        .is_success());
    assert!(tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap()
        .status()
        .is_success());
}

#[tokio::test]
async fn grpc_pd_messages_rejected_before_pair_admission() {
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    let body = serde_json::from_value(json!({
        "model": "test-model", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let workers = router.worker_registry().get_all();
    for available in [true, false] {
        for worker in &workers {
            worker.set_healthy(available);
        }
        let response = router.route_messages(None, &body, None).await;
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(prefill.captured().is_empty() && decode.captured().is_empty());
        assert!(workers.iter().all(|worker| worker.load() == 0));
    }
}

#[tokio::test]
async fn grpc_pd_aborted_prefill_skips_decode() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    prefill
        .state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
    assert!(decode.captured().is_empty());
    assert_eq!(
        worker_counter("vllm_router_pd_prefill_errors_total", &prefill.grpc_url),
        1.0
    );
}

#[tokio::test]
async fn grpc_pd_prefill_that_only_reports_progress_fails_the_request() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress: vec![64, 32],
        frames: Some(vec![]),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;

    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
    assert!(decode.captured().is_empty());
    wait_for_abort(&prefill, &prefill.captured()[0].request_id).await;
    assert_eq!(
        worker_counter("vllm_router_pd_prefill_errors_total", &prefill.grpc_url),
        1.0
    );
}

#[tokio::test]
async fn grpc_pd_non_streaming_decode_releases_load_before_body_is_read() {
    let (_prefill, decode, router) = push_pair().await;
    let d = router
        .worker_registry()
        .get_by_url(&decode.grpc_url)
        .unwrap();

    // Sequential first, then concurrent once P's push identity is cached.
    for _ in 0..2 {
        let response = router.route_chat(None, &chat(false), None).await;
        assert!(response.status().is_success());
        assert_eq!(d.load(), 0, "a collected reply holds no decode load");
        drop(response);
    }
    assert_eq!(decode.captured().len(), 2);
}

#[tokio::test]
async fn grpc_pd_prefill_failure_skips_decode() {
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    prefill.state.failures_remaining.store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(
        response.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(prefill.captured().len(), 1);
    assert!(decode.captured().is_empty());
    let errors = "vllm_router_pd_prefill_errors_total";
    assert_eq!(worker_counter(errors, &prefill.grpc_url), 1.0);
}

#[tokio::test]
async fn grpc_pd_decode_failure_after_prefill_records_decode_error() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    decode.state.failures_remaining.store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(
        response.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    let (p, d) = (prefill.captured(), decode.captured());
    assert_eq!((p.len(), d.len()), (1, 1));
    assert_eq!(d[0].kv_transfer_params.as_ref(), Some(&prefill_kv()));
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        1.0
    );
    assert_eq!(
        worker_counter("vllm_router_pd_prefill_errors_total", &prefill.grpc_url),
        0.0
    );
}

#[tokio::test]
async fn grpc_pd_sends_each_leg_its_dp_rank() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router_with_dp(&prefill, &decode, 2).await;

    for _ in 0..4 {
        let response = router.route_chat(None, &chat(false), None).await;
        assert!(response.status().is_success());
    }

    let ranks = |captured: &[common::mock_vllm_rs::CapturedGrpcGenerate]| {
        captured
            .iter()
            .map(|c| c.dp_rank.clone().expect("x-data-parallel-rank"))
            .collect::<BTreeSet<_>>()
    };
    let (p, d) = (prefill.captured(), decode.captured());
    assert_eq!(p.len(), 4);
    assert_eq!(d.len(), 4);
    let expected = BTreeSet::from(["0".to_string(), "1".to_string()]);
    assert_eq!(ranks(&p), expected, "prefill ranks");
    assert_eq!(ranks(&d), expected, "decode ranks");
    for (p, d) in p.iter().zip(&d) {
        assert_eq!(p.request_id, d.request_id);
        assert_eq!(d.kv_transfer_params.as_ref(), Some(&prefill_kv()));
    }
}

/// P's `FinishInfo` under `NixlPushConnector`: its push identity.
fn push_kv() -> Value {
    json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_engine_id": "P",
        "remote_block_ids": [[7, 8]],
        "remote_host": "prefill",
        "remote_port": 5600,
        "tp_size": 1,
        "transfer_mode": "push",
    })
}

fn push_decode_kv(request_id: &str, transfer_id: &str) -> Value {
    json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_engine_id": "P",
        "remote_host": "prefill",
        "remote_port": 5600,
        "tp_size": 1,
        "remote_request_id": request_id,
        "transfer_id": transfer_id,
    })
}

const PREFILL_DELAY: std::time::Duration = std::time::Duration::from_millis(300);

async fn push_pair() -> (MockVllmRsServer, MockVllmRsServer, VllmPDRouter) {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        reply_delay: PREFILL_DELAY,
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    (prefill, decode, router)
}

#[tokio::test]
async fn grpc_pd_power_of_two_uses_local_prefill_load() {
    let gate = HoldGate::hold_all();
    let busy = program_prefill(Some(gate.clone())).await;
    let idle = program_prefill(None).await;
    let decode = MockVllmRsServer::spawn().await;
    let policy = PolicyConfig::PowerOfTwo {
        load_check_interval_secs: 1,
    };
    let router = pd_router_with_pools(&[&busy, &idle], &decode, 1, policy).await;
    router.pin_test_token_ids(vec![1, 2, 3]);

    // Force only the first choice. A slow response alone doesn't tell us
    // which prefill received the request, or whether it arrived at all.
    let registry = router.worker_registry();
    let busy_worker = registry.get_by_url(&busy.grpc_url).unwrap();
    let idle_worker = registry.get_by_url(&idle.grpc_url).unwrap();
    idle_worker.set_healthy(false);
    let request = chat(false);
    let mut held = Box::pin(router.route_chat(None, &request, None));
    expect_held_prefill(&busy, &mut held).await;
    idle_worker.set_healthy(true);
    assert!(busy_worker.is_available() && idle_worker.is_available());
    assert_eq!((busy_worker.load(), idle_worker.load()), (1, 0));
    assert_eq!(busy.captured().len(), 1);
    assert!(idle.captured().is_empty());

    timeout(Duration::from_secs(5), async {
        for _ in 0..8 {
            let response = router.route_chat(None, &chat(false), None).await;
            assert!(response.status().is_success());
        }
    })
    .await
    .expect("requests should finish while the busy prefill is held");
    assert_eq!(busy.captured().len(), 1, "the busy prefill was picked");
    assert_eq!(idle.captured().len(), 8);

    gate.release();
    let response = timeout(Duration::from_secs(2), held)
        .await
        .expect("held request should finish after releasing the prefill");
    assert!(response.status().is_success());
    assert_eq!(busy_worker.load(), 0);
}

fn prefill_source(publisher: &KvPublisher, model: &str) -> PdKvEventSources {
    PdKvEventSources {
        endpoints: vec![publisher.endpoint.clone()],
        replay_endpoints: Some(vec![publisher.replay_endpoint.clone()]),
        block_size: 16,
        model: Some(model.into()),
        hybrid: Some(publisher.layout(model, 16)),
    }
}

/// kv_aware on `grpc://` prefills scores the router's own token ids against
/// each prefill's KV events, and sends a request to the prefill that already
/// holds its prefix. The sources use the full-attention SHA256/CBOR contract.
#[tokio::test]
async fn grpc_pd_kv_aware_prefers_the_prefill_holding_the_prefix() {
    // Run with each prefill warm so a cold tie-break cannot pass the test.
    for (warm_index, local_size) in [(0, 1), (1, 2)] {
        let gate = HoldGate::hold_all();
        let frontend = || {
            let mut state = MockVllmRs {
                hold: Some(gate.clone()),
                finish_kv_transfer_params: Some(prefill_kv()),
                ..Default::default()
            };
            state.server_info.max_running_requests = 1;
            let dp = state.server_info.parallelism.get_or_insert_default();
            dp.data_parallel_size = 2;
            dp.data_parallel_size_local = local_size;
            MockVllmRsServer::spawn_with_state(state)
        };
        let prefills = [frontend().await, frontend().await];
        let publishers = [KvPublisher::bind(), KvPublisher::bind()];
        let decode = MockVllmRsServer::spawn().await;
        let sources = prefills
            .iter()
            .zip(&publishers)
            .map(|(prefill, publisher)| {
                (
                    prefill.grpc_url.clone(),
                    prefill_source(publisher, "mock-model"),
                )
            })
            .collect();
        let policy = PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.4,
            static_kv_event_sources: Default::default(),
        };
        let router = pd_router_with_kv_sources(
            &[&prefills[0], &prefills[1]],
            &decode,
            1,
            policy,
            sources,
            RouterConfig::default(),
            None,
        )
        .await;
        let prompt: Vec<u32> = (0..33).collect();
        router.pin_test_token_ids(prompt.clone());

        publishers[warm_index].restore(&prompt[..32], 16).await;
        publishers[1 - warm_index].restore(&[], 16).await;
        let warm = &prefills[warm_index];
        let cold = &prefills[1 - warm_index];

        // With one unsuffixed worker per URL, only a single local engine
        // makes the reported width usable for diverting a second prefix hit.
        let mut request = chat(false);
        request.model = Some("mock-model".into());
        let mut first = Box::pin(router.route_chat(None, &request, None));
        expect_held_prefill(warm, &mut first).await;
        warm.state.captured.lock().unwrap().clear();
        let mut second = Box::pin(router.route_chat(None, &request, None));
        let expected = if local_size == 1 { cold } else { warm };
        expect_held_prefill(expected, &mut second).await;
        gate.release();
        drain_success(first.await).await;
        drain_success(second.await).await;

        let (warm_before, cold_before) = (warm.captured().len(), cold.captured().len());
        for _ in 0..8 {
            let hits_before = placement_hits();
            send_chat_ok(&router).await;
            assert!(
                placement_hits() > hits_before,
                "placement lookup did not hit"
            );
        }
        assert_eq!(
            warm.captured().len(),
            warm_before + 8,
            "warm_index={warm_index}"
        );
        assert_eq!(cold.captured().len(), cold_before);
        assert!(warm
            .captured()
            .iter()
            .all(|request| request.token_ids == prompt));
    }
}

fn bypass_config(p: &str, d: &str) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(p.into(), None)],
            decode_urls: vec![d.into()],
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: Some(serde_json::from_value(json!({"type": "kv_aware"})).unwrap()),
            discovery_address: None,
        },
        worker_startup_timeout_secs: 5,
        ..Default::default()
    }
}

#[test]
fn bypass_validates_thresholds_before_startup() {
    use vllm_router_rs::server::{PdPrefillBypassConfig, PdPrefillBypassPolicy::*};
    let router = bypass_config("grpc://p", "grpc://d");
    let mut config = PdPrefillBypassConfig::default();
    assert!(config.prepare(&router).unwrap().is_none());
    for policy in [BusyPrefill, ShortSuffixOrBusyPrefill] {
        config.policy = Some(policy);
        assert!(config.prepare(&router).is_err());
    }
    config.p_busy_token_ratio = Some(0.8);
    assert!(config.prepare(&router).unwrap().is_some());
    config.max_tokens = 1;
    assert!(config.prepare(&router).is_err());
    config.max_tokens = 2;
    config.max_ratio = 0.0;
    assert!(config.prepare(&router).is_err());
}

#[tokio::test]
async fn grpc_pd_busy_prefill_bypass_precedes_hot_prefix_diversion() {
    use vllm_router_rs::{routers::RouterFactory, server as pd};

    metrics();
    let gate = HoldGate::hold_all();
    let prefill = |hold| {
        let mut state = MockVllmRs {
            served_model_name: "test-model".into(),
            finish_kv_transfer_params: Some(prefill_kv()),
            hold,
            ..Default::default()
        };
        state.server_info.max_running_requests = 1;
        state.server_info.max_batched_tokens = 32;
        state
            .server_info
            .parallelism
            .get_or_insert_default()
            .data_parallel_size = 1;
        MockVllmRsServer::spawn_with_state(state)
    };
    let warm = prefill(Some(gate.clone())).await;
    let peer = prefill(None).await;
    let (decode, d_events) = guarded_decode("test-model", 1, false).await;
    let p_events = [KvPublisher::bind(), KvPublisher::bind()];
    let mut config = bypass_config(&warm.grpc_url, &decode.grpc_url);
    let RoutingMode::VllmPrefillDecode {
        prefill_urls,
        prefill_policy,
        decode_policy,
        ..
    } = &mut config.mode
    else {
        unreachable!()
    };
    prefill_urls.push((peer.grpc_url.clone(), None));
    *prefill_policy = decode_policy.clone();
    for (p, events) in [&warm, &peer].into_iter().zip(&p_events) {
        config
            .pd_kv_event_sources
            .insert(p.grpc_url.clone(), prefill_source(events, "test-model"));
    }
    let feature = pd::PdPrefillBypassConfig {
        policy: Some(pd::PdPrefillBypassPolicy::BusyPrefill),
        p_busy_token_ratio: Some(0.5),
        max_tokens: 18,
        ..Default::default()
    }
    .prepare(&config)
    .unwrap()
    .unwrap();
    let router = RouterFactory::create_router(&create_test_context(config))
        .await
        .unwrap();
    feature.install(router.as_ref()).unwrap();
    let router = router.as_any().downcast_ref::<VllmPDRouter>().unwrap();
    let prompt: Vec<u32> = (0..50).collect();
    tokio::join!(
        p_events[0].restore(&prompt[..32], 16),
        p_events[1].restore(&[], 16),
        d_events[0].restore(&prompt[..32], 16)
    );
    // Hold 17 of 32 batch tokens on the prefix winner. D is idle.
    router.pin_test_token_ids(prompt[..49].to_vec());
    let request = completion(json!(&prompt[..49]), false);
    let mut held = Box::pin(router.route_completion(None, &request, None));
    expect_held_prefill(&warm, &mut held).await;

    // A bypass miss must still dispatch the diverted peer (18 is exclusive).
    router.pin_test_token_ids(prompt.clone());
    let miss = completion(json!(prompt), false);
    let response = timeout(
        Duration::from_secs(3),
        router.route_completion(None, &miss, None),
    )
    .await
    .expect("bypass miss should use the peer");
    drain_success(response).await;
    assert_eq!(peer.captured().len(), 1);
    // The 17-token suffix qualifies based on the original P's load.
    router.pin_test_token_ids(prompt[..49].to_vec());
    let response = timeout(
        Duration::from_secs(3),
        router.route_completion(None, &request, None),
    )
    .await
    .expect("bypass should use idle Decode");
    drain_success(response).await;
    assert_eq!((warm.captured().len(), peer.captured().len()), (1, 1));
    assert!(decode.captured()[1].kv_transfer_params.is_none());
    gate.release();
    drain_success(held.await).await;
}

#[tokio::test]
async fn grpc_pd_bypass_capacity_probe_respects_plaintext_auth_opt_in() {
    use vllm_router_rs::{routers::RouterFactory, server as pd};

    for allow_plaintext_grpc_worker_auth in [false, true] {
        let authorization = if allow_plaintext_grpc_worker_auth {
            AuthorizationCheck::Bearer("worker-secret".into())
        } else {
            AuthorizationCheck::Absent
        };
        let mut prefill_state = MockVllmRs {
            authorization: authorization.clone(),
            ..Default::default()
        };
        prefill_state.server_info.max_batched_tokens = 32;
        let prefill = MockVllmRsServer::spawn_with_state(prefill_state).await;
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization,
            ..Default::default()
        })
        .await;
        let config = RouterConfig {
            api_key: Some("worker-secret".into()),
            allow_plaintext_grpc_worker_auth,
            ..bypass_config(&prefill.grpc_url, &decode.grpc_url)
        };
        let bypass = pd::PdPrefillBypassConfig {
            policy: Some(pd::PdPrefillBypassPolicy::BusyPrefill),
            p_busy_token_ratio: Some(0.8),
            ..Default::default()
        };
        let feature = bypass.prepare(&config).unwrap().unwrap();
        let router = RouterFactory::create_router(&create_test_context(config))
            .await
            .unwrap();
        prefill.state.control_calls.lock().unwrap().clear();
        feature.install(router.as_ref()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if prefill
                    .state
                    .control_calls
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(method, _)| *method == "GetServerInfo")
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("Prefill bypass did not query capacity");
        prefill.assert_control_authorization(&["GetServerInfo"]);
    }
}

async fn bypass_router(
    model: &str,
    prefill: &MockVllmRsServer,
    publisher: &KvPublisher,
) -> (Box<dyn RouterTrait>, MockVllmRsServer) {
    use vllm_router_rs::backend::{control::KvEventSourcesResponse, pb};
    use vllm_router_rs::{routers::RouterFactory, server as pd};

    let sources = KvEventSourcesResponse {
        sources: vec![pb::KvEventSource {
            transport: "zmq".into(),
            endpoint: publisher.endpoint.clone(),
            replay_endpoint: publisher.replay_endpoint.clone(),
            topic: kv_fixture::TOPIC.into(),
            data_parallel_rank: Some(0),
            ..Default::default()
        }],
        kv_routing_capabilities: None,
    };
    let mut decode_state = MockVllmRs {
        served_model_name: model.into(),
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        ..Default::default()
    };
    decode_state.server_info.kv_block_size = 16;
    let decode = MockVllmRsServer::spawn_with_control(decode_state, Some(sources)).await;
    let config = RouterConfig {
        api_key: Some("worker-secret".into()),
        allow_plaintext_grpc_worker_auth: true,
        ..bypass_config(&prefill.grpc_url, &decode.grpc_url)
    };
    let bypass = pd::PdPrefillBypassConfig {
        policy: Some(pd::PdPrefillBypassPolicy::ShortSuffix),
        ..Default::default()
    };
    let feature = bypass.prepare(&config).unwrap().unwrap();
    let router = RouterFactory::create_router(&create_test_context(config))
        .await
        .unwrap();
    feature.install(router.as_ref()).unwrap();
    (router, decode)
}

#[tokio::test]
async fn grpc_pd_bypass_sends_ordinary_decode_requests_without_retrying_errors() {
    use vllm_router_rs::backend::pb;

    metrics();
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let publisher = KvPublisher::bind_with_seed("vllm-none-hash");
    let (router, decode) = bypass_router("test-model", &prefill, &publisher).await;
    assert!(metrics()
        .render()
        .contains(r#"vllm_router_pd_prefill_bypass_total{result="accepted"} "#));
    let router = router.as_any().downcast_ref::<VllmPDRouter>().unwrap();
    let prompt: Vec<u32> = (0..33).collect();
    publisher.restore(&prompt[..32], 16).await;
    router.pin_test_token_ids(prompt.clone());

    let response = router
        .route_completion(None, &completion(json!(prompt), false), None)
        .await;
    assert!(response.status().is_success());
    assert!(prefill.captured().is_empty());
    let calls = decode.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].token_ids, prompt);
    assert_eq!(calls[0].max_new_tokens, 8);
    assert!(calls[0].kv_transfer_params.is_none());

    let error = tonic::Status::failed_precondition("worker error");
    let prompt_info = pb::GenerateResponse {
        prompt_info: Some(Default::default()),
        ..Default::default()
    };
    let first_frame = Ok(vec![Err(error.clone())]);
    let after_prompt = Ok(vec![Ok(prompt_info), Err(error.clone())]);
    let worker = &router.worker_registry().get_decode_workers()[0];
    for (stream, reply, status) in [
        (true, None, 200),
        (false, Some(Err(error.clone())), 400),
        (true, Some(Err(error)), 400),
        (false, Some(first_frame.clone()), 502),
        (false, Some(after_prompt), 502),
        (true, Some(first_frame), 200),
    ] {
        let d = decode.captured().len();
        let errors = worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url);
        let stream_failure = stream && status == 200 && reply.is_some();
        *decode.state.next_generate.lock().unwrap() = reply;
        let response = router.route_chat(None, &chat(stream), None).await;
        assert_eq!(response.status(), status);
        assert_eq!(worker.load(), usize::from(stream && status == 200));
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(worker.load(), 0);
        let calls = decode.captured();
        assert!(prefill.captured().is_empty());
        assert_eq!(calls.len(), d + 1);
        assert!(calls[d].kv_transfer_params.is_none());
        if stream_failure {
            assert!(String::from_utf8_lossy(&body).contains("worker error"));
            wait_for_decode_errors(&decode, errors + 1.).await;
        }
    }
    assert!(metrics()
        .render()
        .contains(r#"vllm_router_pd_prefill_bypass_total{result="stream_failed"} 1"#));
}

#[tokio::test]
async fn parsed_tool_bypass_sends_direct_decode_without_retrying_errors() {
    use vllm_router_rs::backend::pb;

    metrics();
    let model = fixture::named_model("Qwen3-");
    let name = model.path().to_str().unwrap();
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": name, "messages": [{"role":"user","content":"Call weather"}],
        "tools": [{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
        "tool_choice": "auto", "response_format": {"type": "json_object"}
    }))
    .unwrap();
    let prepared = EngineFrontend::new()
        .prepare(request.clone())
        .await
        .unwrap();
    let ids = &prepared.tokenized.token_ids;
    let publisher = KvPublisher::bind_with_seed("vllm-none-hash");
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let (router, decode) = bypass_router(name, &prefill, &publisher).await;
    // Only count calls made by the constrained request, after startup probes.
    prefill.state.control_calls.lock().unwrap().clear();
    decode.state.control_calls.lock().unwrap().clear();
    publisher
        .restore(&ids[..(ids.len() - 1) / 16 * 16], 16)
        .await;

    let refusal = local_refusal();
    for after_prompt in [false, true] {
        let (p, d) = (prefill.captured().len(), decode.captured().len());
        let mut frames = Vec::new();
        if after_prompt {
            frames.push(Ok(pb::GenerateResponse {
                prompt_info: Some(Default::default()),
                ..Default::default()
            }));
        }
        frames.push(Err(refusal.clone()));
        *decode.state.next_generate.lock().unwrap() = Some(Ok(frames));
        let response = router.route_chat(None, &request, None).await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let calls = decode.captured();
        assert_eq!(calls[d].token_ids.as_slice(), ids.as_ref());
        assert!(calls[d].request.engine_reasoning_gate.is_some());
        assert!(calls[d].kv_transfer_params.is_none());
        assert!(!status.is_success());
        assert!(String::from_utf8_lossy(&body).contains(refusal.message()));
        assert_eq!((prefill.captured().len(), calls.len()), (p, d + 1));
    }
    // Only Decode is used on the direct path. The grammar starts at token
    // zero, so it needs a schema check but no reasoning parser check.
    assert!(prefill.captured().is_empty());
    assert!(prefill.state.control_calls.lock().unwrap().is_empty());
    decode.assert_control_authorization(&["GetServerInfo"]);
    assert_eq!(decode.control_count("GetModelInfo"), 0);
}

#[tokio::test]
async fn grpc_program_guarded_prefill_requires_an_unambiguous_rank() {
    for pinned in [false, true] {
        let fixture = guarded_prefill(2, pinned, false, (0, 0)).await;
        drain_success(fixture.turn("rank").await).await;
        let calls = fixture.decode.captured();
        assert_eq!(fixture.prefill.captured().len(), usize::from(!pinned));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].dp_rank.as_deref(), pinned.then_some("0"));
        assert_eq!(
            calls[0].kv_transfer_params.as_ref().unwrap()["do_remote_prefill"],
            !pinned
        );
    }
}

struct GuardedPrefill {
    ctx: std::sync::Arc<vllm_router_rs::server::AppContext>,
    router: Box<dyn RouterTrait>,
    prefill: MockVllmRsServer,
    decode: MockVllmRsServer,
    prompt: Vec<u32>,
    _publishers: Vec<KvPublisher>,
    metrics: tokio::task::JoinHandle<()>,
}

impl Drop for GuardedPrefill {
    fn drop(&mut self) {
        self.metrics.abort();
    }
}

impl GuardedPrefill {
    async fn turn(&self, id: &str) -> axum::response::Response {
        guarded_turn(self.router.as_ref(), id, &self.prompt).await
    }
}

async fn guarded_turn(
    router: &dyn RouterTrait,
    id: &str,
    prompt: &[u32],
) -> axum::response::Response {
    let mut req = completion(json!(prompt), true);
    req.other.insert(
        "vllm_xargs".into(),
        json!({"agentic_context": {"program_id": id, "expected_resume": true}}),
    );
    router.route_completion(None, &req, None).await
}

async fn guarded_decode(
    model: &str,
    ranks: usize,
    replay: bool,
) -> (MockVllmRsServer, Vec<KvPublisher>) {
    use vllm_router_rs::backend::{control::KvEventSourcesResponse, pb};
    let publishers: Vec<_> = (0..ranks).map(|_| KvPublisher::bind()).collect();
    let mut layout = publishers[0].layout(model, 16);
    if ranks > 1 {
        let mut extra = layout.ranks[0].clone();
        extra.rank = 1;
        layout.ranks.push(extra);
    }
    let mut layout = serde_json::to_value(layout).unwrap();
    if replay {
        let rank = &mut layout["ranks"][0];
        rank["declared_groups"] = json!(2);
        rank["groups"].as_array_mut().unwrap().push(json!({
            "group_idx": 1, "kind": "sliding_window", "spec_type": "SlidingWindowSpec",
            "block_size": 16, "sliding_window": 16, "prefix_cacheable": false,
            "prefix_replay_tokens": 16
        }));
    }
    layout["nixl_pull_local_prefill"] = json!(true);
    let sources = KvEventSourcesResponse {
        sources: publishers
            .iter()
            .enumerate()
            .map(|(rank, publisher)| pb::KvEventSource {
                transport: "zmq".into(),
                endpoint: publisher.endpoint.clone(),
                replay_endpoint: publisher.replay_endpoint.clone(),
                topic: kv_fixture::TOPIC.into(),
                data_parallel_rank: Some(rank as _),
                ..Default::default()
            })
            .collect(),
        kv_routing_capabilities: Some(serde_json::to_vec(&layout).unwrap()),
    };
    let decode = MockVllmRsServer::spawn_with_kv_event_sources(16, model, sources).await;
    (decode, publishers)
}

async fn guarded_router_with_limit(
    mut config: RouterConfig,
    max_tokens: usize,
) -> (
    std::sync::Arc<vllm_router_rs::server::AppContext>,
    Box<dyn RouterTrait>,
) {
    use vllm_router_rs::{routers::RouterFactory, server as pd};
    metrics();
    let pd = &mut config.program_scheduling.as_mut().unwrap().pd;
    pd.guarded_local_prefill = true;
    pd.max_decode_requests_per_target = 1;
    vllm_router_rs::config::ConfigValidator::validate(&config).unwrap();
    let feature = pd::PdPrefillBypassConfig {
        policy: Some(pd::PdPrefillBypassPolicy::ShortSuffix),
        max_tokens,
        max_ratio: 0.25,
        ..Default::default()
    }
    .prepare(&config)
    .unwrap()
    .unwrap();
    let ctx = create_test_context(config);
    let router = RouterFactory::create_router(&ctx).await.unwrap();
    feature.install(router.as_ref()).unwrap();
    (ctx, router)
}

async fn guarded_router(
    config: RouterConfig,
    prompt: &[u32],
) -> (
    std::sync::Arc<vllm_router_rs::server::AppContext>,
    Box<dyn RouterTrait>,
) {
    let (ctx, router) = guarded_router_with_limit(config, 8).await;
    router
        .as_any()
        .downcast_ref::<VllmPDRouter>()
        .unwrap()
        .pin_test_token_ids(prompt.to_vec());
    (ctx, router)
}

async fn guarded_prefill(
    ranks: usize,
    pinned: bool,
    replay: bool,
    reported_load: (usize, usize),
) -> GuardedPrefill {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        served_model_name: "test-model".into(),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let (decode, publishers) = guarded_decode("test-model", ranks, replay).await;
    let (metrics_url, metrics) = program_metrics_with_load(reported_load).await;
    let mut config = program_pool(&[&prefill], &[&decode], 4, &metrics_url);
    if pinned {
        let RoutingMode::VllmPrefillDecode { decode_urls, .. } = &mut config.mode else {
            unreachable!()
        };
        decode_urls[0].push_str("@0");
    }
    if replay {
        config
            .pd_worker_pairs
            .insert(prefill.grpc_url.clone(), vec![decode.grpc_url.clone()]);
    }
    let prompt: Vec<u32> = (0..33).collect();
    let (ctx, router) = guarded_router(config, &prompt).await;
    publishers[0].restore(&prompt[..32], 16).await;
    GuardedPrefill {
        ctx,
        router,
        prefill,
        decode,
        prompt,
        _publishers: publishers,
        metrics,
    }
}

#[tokio::test]
async fn grpc_program_guarded_prefill_charges_local_replay_like_native() {
    use vllm_router_rs::policies::{kv_aware_ops, PromptHashes};

    let fixture = guarded_prefill(1, false, true, (0, 0)).await;
    let policy = fixture.ctx.policy_registry.get_decode_policy();
    let kv = kv_aware_ops(policy.as_ref()).unwrap();
    let worker = &fixture.ctx.worker_registry.get_decode_workers()[0];
    let inputs = [(worker.as_ref(), std::slice::from_ref(&fixture.prompt), true)];
    let local = kv.estimate_decode_work(&inputs, &mut PromptHashes::new());
    let remote = kv.estimate_decode_work_with_transfer(&inputs, &mut PromptHashes::new(), true);
    assert_eq!(local[0].additional_tokens, Some(17));
    assert_eq!(remote[0].additional_tokens, Some(1));

    // Only the transfer fits under the seven-token local budget.
    let native = completion(json!(fixture.prompt), true);
    drain_success(fixture.router.route_completion(None, &native, None).await).await;
    drain_success(fixture.turn("replay").await).await;
    assert_eq!(fixture.prefill.captured().len(), 2);
    let calls = fixture.decode.captured();
    assert_eq!(calls.len(), 2);
    for call in calls {
        assert_eq!(call.kv_transfer_params.unwrap()["do_remote_prefill"], true);
    }
}

#[tokio::test]
async fn grpc_program_guarded_prefill_uses_ledger_despite_lagging_worker_load() {
    let fixture = guarded_prefill(1, false, false, (1, 1)).await;
    drain_success(fixture.turn("idle").await).await;
    assert!(fixture.prefill.captured().is_empty());
    let calls = fixture.decode.captured();
    assert_eq!(calls.len(), 1);
    let local = calls[0].kv_transfer_params.as_ref().unwrap();
    assert_eq!(local["do_remote_prefill"], false);
    assert_eq!(local["max_local_prefill_tokens"], 7);
}

#[tokio::test]
async fn grpc_program_uses_remote_prefill_for_tool_history() {
    let fixture = guarded_prefill(1, false, false, (0, 0)).await;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [
            {"role":"user","content":"weather?"},
            {"role":"assistant","content":null,"tool_calls":[{
                "id":"call-1","type":"function","function":{"name":"weather","arguments":"{}"}
            }]},
            {"role":"tool","tool_call_id":"call-1","content":"sunny"}
        ],
        "max_tokens":8, "stream":true,
        "vllm_xargs":{"agentic_context":{"program_id":"weather"}}
    }))
    .unwrap();
    drain_success(fixture.router.route_chat(None, &request, None).await).await;
    assert_eq!(fixture.prefill.captured().len(), 1);
    let calls = fixture.decode.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].kv_transfer_params.as_ref().unwrap()["do_remote_prefill"],
        true
    );
}

#[tokio::test]
async fn grpc_program_guarded_prefill_rejects_busy_ledger_until_body_drains() {
    let fixture = guarded_prefill(1, false, false, (0, 0)).await;
    // A native stream occupies D without taking a Program permit.
    let cold = completion(json!([99]), true);
    let held = fixture.router.route_completion(None, &cold, None).await;
    assert!(held.status().is_success());
    drain_success(fixture.turn("busy").await).await;
    drain_success(held).await;
    drain_success(fixture.turn("released").await).await;
    assert_eq!(fixture.prefill.captured().len(), 2);
    let calls = fixture.decode.captured();
    assert_eq!(calls.len(), 3);
    for (call, remote) in calls.iter().zip([true, true, false]) {
        assert_eq!(
            call.kv_transfer_params.as_ref().unwrap()["do_remote_prefill"],
            remote
        );
    }
}

fn local_refusal() -> tonic::Status {
    let mut refusal = tonic::Status::failed_precondition("local prefill budget exceeded");
    refusal.metadata_mut().insert(
        "x-vllm-error-code",
        "local_prefill_limit_exceeded".parse().unwrap(),
    );
    refusal
}

async fn parsed_program(
    model: &tempfile::TempDir,
    queue_timeout_seconds: f64,
) -> (GuardedPrefill, ChatCompletionRequest) {
    let name = model.path().to_str().unwrap();
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": name,
        "messages": [{"role":"user", "content":"Return an empty JSON object."}],
        "reasoning_effort": "high", "response_format": {"type":"json_object"},
        "max_tokens": 32,
        "vllm_xargs": {"agentic_context": {"program_id":"parsed", "expected_resume":true}}
    }))
    .unwrap();
    let prepared = EngineFrontend::new()
        .prepare(request.clone())
        .await
        .unwrap();
    let ids = &prepared.tokenized.token_ids;
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        served_model_name: name.into(),
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let (decode, publishers) = guarded_decode(name, 1, false).await;
    let (url, metrics) = program_metrics().await;
    let mut config = program_pool(&[&prefill], &[&decode], 1, &url);
    let program = config.program_scheduling.as_mut().unwrap();
    program.queue_timeout_seconds = queue_timeout_seconds;
    program.force_resume_timeout_seconds = queue_timeout_seconds;
    // Cache complete blocks and allow up to one block of local prefill.
    let (ctx, router) = guarded_router_with_limit(config, 17).await;
    publishers[0]
        .restore(&ids[..(ids.len() - 1) / 16 * 16], 16)
        .await;
    let fixture = GuardedPrefill {
        ctx,
        router,
        prefill,
        decode,
        prompt: ids.to_vec(),
        _publishers: publishers,
        metrics,
    };
    (fixture, request)
}

#[tokio::test]
async fn parsed_program_guarded_decode_probe_respects_queue_deadline() {
    let model = fixture::named_model("Qwen3-");
    let (fixture, request) = parsed_program(&model, 1.0).await;
    let (p, d) = (&fixture.prefill, &fixture.decode);
    for worker in [p, d] {
        worker.state.control_calls.lock().unwrap().clear();
    }
    let gate = d.state.model_info_gate.get_or_init(HoldGate::hold_all);
    let response = timeout(
        Duration::from_secs(3),
        fixture.router.route_chat(None, &request, None),
    )
    .await;
    gate.release();
    let response = response.expect("Decode capability probe outlived the Program queue deadline");
    assert_eq!(response.status(), 429);
    assert_eq!(d.control_count("GetModelInfo"), 1);
    assert_eq!(p.control_count("GetServerInfo"), 0);
    assert!(p.captured().is_empty() && d.captured().is_empty());
}

#[tokio::test]
async fn parsed_program_preserves_guarded_opening_and_retries_only_before_progress() {
    use vllm_router_rs::backend::pb;
    use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer};

    let model = fixture::named_model("Qwen3-");
    let (fixture, mut request) = parsed_program(&model, 4.0).await;
    let (prefill, decode, router) = (&fixture.prefill, &fixture.decode, &fixture.router);

    // The frame consumed by the refusal check can itself finish generation.
    let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
    let token_ids = tokenizer.encode("<think>kept</think>{}", false).unwrap();
    let first = pb::GenerateResponse {
        outputs: Some(pb::SequenceOutput {
            num_tokens: token_ids.len() as u32,
            token_ids,
            finish_info: Some(pb::FinishInfo {
                finish_reason: pb::finish_info::FinishReason::Stop as i32,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    *decode.state.next_generate.lock().unwrap() = Some(Ok(vec![Ok(first)]));
    let response = router.route_chat(None, &request, None).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    assert_eq!(status, 200, "{body:?}");
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["choices"][0]["message"]["reasoning"], "kept");
    assert_eq!(body["choices"][0]["message"]["content"], "{}");
    assert!(prefill.captured().is_empty());

    request.stream = true;
    for after_progress in [false, true] {
        let mut frames = Vec::new();
        if after_progress {
            frames.push(Ok(pb::GenerateResponse {
                prefill_progress: Some(pb::PrefillProgress {
                    remaining_prefill_tokens: 1,
                }),
                ..Default::default()
            }));
        }
        frames.push(Err(local_refusal()));
        *decode.state.next_generate.lock().unwrap() = Some(Ok(frames));
        let response = router.route_chat(None, &request, None).await;
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert_eq!(status, 200, "{body}");
        assert_eq!(body.contains("[DONE]"), !after_progress, "{body}");
        assert_eq!(
            body.contains(local_refusal().message()),
            after_progress,
            "{body}"
        );
    }
    let (p, d) = (prefill.captured(), decode.captured());
    assert_eq!((p.len(), d.len()), (1, 4));
    for call in [&d[0], &d[1], &d[3]] {
        assert!(call.kv_transfer_params.as_ref().unwrap()["max_local_prefill_tokens"].is_number());
        assert!(call.request.engine_reasoning_gate.is_some());
    }
    assert_ne!(d[1].request_id, d[2].request_id);
    assert_eq!(p[0].request_id, d[2].request_id);
    assert_eq!(
        d[2].kv_transfer_params.as_ref().unwrap()["do_remote_prefill"],
        true
    );
}

#[tokio::test]
async fn grpc_program_2p2d_reprices_each_turn_and_keeps_decode_through_local_retry() {
    let gate = HoldGate::new(1);
    let prefill = |progress_gate| {
        MockVllmRsServer::spawn_with_state(MockVllmRs {
            served_model_name: "test-model".into(),
            finish_kv_transfer_params: Some(prefill_kv()),
            progress: vec![24],
            progress_gate,
            ..Default::default()
        })
    };
    let p0 = prefill(Some(gate.clone())).await;
    let p1 = prefill(None).await;
    let (d0, warm) = guarded_decode("test-model", 1, false).await;
    let (d1, alternate_cache) = guarded_decode("test-model", 1, false).await;
    let (metrics_url, metrics) = program_metrics().await;
    let mut config = program_pool(&[&p0, &p1], &[&d0, &d1], 1, &metrics_url);
    config
        .program_scheduling
        .as_mut()
        .unwrap()
        .pd
        .max_prefill_requests_per_target = 2;
    let publishers = [KvPublisher::bind(), KvPublisher::bind()];
    for (p, events) in [&p0, &p1].into_iter().zip(&publishers) {
        config
            .pd_kv_event_sources
            .insert(p.grpc_url.clone(), prefill_source(events, "test-model"));
        config.pd_worker_pairs.insert(
            p.grpc_url.clone(),
            vec![d0.grpc_url.clone(), d1.grpc_url.clone()],
        );
    }
    let prompt: Vec<_> = (0..41).collect();
    // Share the first block with the original prompt, then use a different suffix.
    let alternate: Vec<_> = (0..16).chain(100..125).collect();
    let (_ctx, router) = guarded_router(config, &prompt).await;
    tokio::join!(
        publishers[0].restore(&prompt[..32], 16),
        publishers[1].restore(&prompt[..16], 16),
        warm[0].restore(&prompt[..32], 16),
        alternate_cache[0].restore(&alternate[..32], 16)
    );
    let turn = |name, len| guarded_turn(router.as_ref(), name, &prompt[..len]);
    // The first stream owns D0. A competing Program must use D1.
    let first = turn("session", 41).await;
    assert_eq!(d0.captured().len(), 1);
    assert_eq!(p0.captured().len(), 1);
    let mut peer = Box::pin(turn("peer", 41));
    tokio::select! {
        _ = &mut peer => panic!("peer should be waiting for P0"),
        _ = wait_gauge(&p0, 24.0) => {}
    }
    drain_success(first).await;
    // Before progress P0 would win (9 + 9 < 25). Its report reverses the choice.
    drain_success(turn("session", 41).await).await;
    assert_eq!(p1.captured().len(), 1);
    gate.release();
    drain_success(peer.await).await;
    drain_success(turn("session", 41).await).await;
    drain_success(turn("session", 33).await).await;
    *d0.state.next_generate.lock().unwrap() = Some(Err(local_refusal()));
    drain_success(turn("session", 33).await).await;

    let (p0, p1, d0_calls, d1_calls) = (p0.captured(), p1.captured(), d0.captured(), d1.captured());
    assert_eq!(
        (p0.len(), p1.len(), d0_calls.len(), d1_calls.len()),
        (4, 1, 6, 1)
    );
    assert_eq!(p0[1].request_id, d1_calls[0].request_id);
    for (p, d) in [(&p0[0], 0), (&p1[0], 1), (&p0[2], 2), (&p0[3], 5)] {
        assert_eq!(p.request_id, d0_calls[d].request_id);
    }
    for (call, remote) in d0_calls.iter().zip([true, true, true, false, false, true]) {
        assert_eq!(
            call.kv_transfer_params.as_ref().unwrap()["do_remote_prefill"],
            remote
        );
    }
    assert_ne!(d0_calls[4].request_id, d0_calls[5].request_id);

    // D1 can reuse 32 tokens for this prompt compared with 16 on D0.
    // The bound Program stays on D0. A new Program with the same prompt takes D1.
    drain_success(guarded_turn(router.as_ref(), "session", &alternate).await).await;
    let d0_calls = d0.captured();
    assert_eq!(d0_calls.len(), 7);
    assert_eq!(d0_calls[6].token_ids, alternate);
    assert_eq!(d1.captured().len(), 1);
    drain_success(guarded_turn(router.as_ref(), "fresh", &alternate).await).await;
    assert_eq!(d0.captured().len(), 7);
    let d1_calls = d1.captured();
    assert_eq!(d1_calls.len(), 2);
    assert_eq!(d1_calls[1].token_ids, alternate);
    metrics.abort();
}

#[tokio::test]
async fn grpc_program_guarded_prefill_retries_only_a_marked_opening_refusal() {
    use vllm_router_rs::backend::pb;

    let fixture = guarded_prefill(1, false, false, (0, 0)).await;
    let (prefill, decode) = (&fixture.prefill, &fixture.decode);

    let refusal = local_refusal();
    let late_refusal = Ok(vec![
        Ok(pb::GenerateResponse {
            prompt_info: Some(Default::default()),
            ..Default::default()
        }),
        Err(refusal.clone()),
    ]);
    let cases = [
        (Some(Err(refusal.clone())), 502, 1),
        (Some(Ok(vec![Err(refusal)])), 200, 1),
        (
            Some(Err(tonic::Status::failed_precondition("other condition"))),
            400,
            0,
        ),
        (Some(late_refusal), 200, 0),
    ];
    for (case, (reply, status, retries)) in cases.into_iter().enumerate() {
        let p = prefill.captured().len();
        let d = decode.captured().len();
        *decode.state.next_generate.lock().unwrap() = reply;
        if status == 502 {
            *prefill.state.next_generate.lock().unwrap() =
                Some(Ok(vec![Ok(pb::GenerateResponse {
                    outputs: Some(pb::SequenceOutput {
                        finish_info: Some(pb::FinishInfo {
                            finish_reason: pb::finish_info::FinishReason::Stop as i32,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                })]));
        }
        let response = fixture.turn(&format!("guard-{case}")).await;
        let actual = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        assert_eq!(actual, status, "{}", String::from_utf8_lossy(&bytes));
        let pcalls = prefill.captured();
        let dcalls = decode.captured();
        assert_eq!(pcalls.len(), p + retries, "case {case}");
        if status == 502 {
            assert_eq!(dcalls.len(), d + 1);
            continue;
        }
        assert_eq!(dcalls.len(), d + 1 + retries, "case {case}");
        let handoff = dcalls[d].kv_transfer_params.as_ref().unwrap();
        assert_eq!(handoff["do_remote_prefill"], false);
        assert_eq!(handoff["max_local_prefill_tokens"], 7);
        if retries == 1 {
            assert_eq!(pcalls[p].request_id, dcalls[d + 1].request_id);
            assert_ne!(dcalls[d].request_id, dcalls[d + 1].request_id);
        }
    }
}

/// Names the model the mocks report from `Control.GetModelInfo`.
async fn send_chat_ok(router: &VllmPDRouter) {
    let mut request = chat(false);
    request.model = Some("mock-model".into());
    let response = router.route_chat(None, &request, None).await;
    assert!(response.status().is_success(), "{}", response.status());
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
}

#[tokio::test]
async fn grpc_pd_nixl_push_dispatches_both_legs_once_identity_is_cached() {
    let (prefill, decode, router) = push_pair().await;

    for stream in [false, false, true] {
        let response = router.route_chat(None, &chat(stream), None).await;
        assert!(response.status().is_success(), "stream={stream}");
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("hello from worker"));
    }

    let (p, d) = (prefill.captured(), decode.captured());
    assert_eq!((p.len(), d.len()), (3, 3));
    for (i, (p, d)) in p.iter().zip(&d).enumerate() {
        assert!(!p.unary);
        assert_eq!(p.request_id, d.request_id);
        let transfer_id = p.kv_transfer_params.as_ref().expect("prefill kv params")["transfer_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .expect("prefill transfer_id");
        assert_eq!(
            d.kv_transfer_params.as_ref(),
            Some(&push_decode_kv(&d.request_id, transfer_id))
        );
        let gap = d.received_at.unwrap() - p.received_at.unwrap();
        if i == 0 {
            assert!(gap >= PREFILL_DELAY, "first request learns the identity");
        } else {
            assert!(gap < PREFILL_DELAY / 2, "request {i}: D waited {gap:?}");
        }
    }
}

#[tokio::test]
async fn grpc_pd_nixl_push_prefill_failure_fails_the_request() {
    let (prefill, decode, router) = push_pair().await;
    let warmup = router.route_chat(None, &chat(false), None).await;
    assert!(warmup.status().is_success());
    prefill.state.failures_remaining.store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(true), None).await;
    assert_eq!(
        response.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(decode.captured().len(), 2, "D was sent alongside P");
    assert_eq!(
        worker_counter("vllm_router_pd_prefill_errors_total", &prefill.grpc_url),
        1.0
    );
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        0.0
    );
}

#[tokio::test]
async fn grpc_pd_nixl_push_decode_stream_failure_cancels_prefill() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        reply_delay: std::time::Duration::from_secs(1),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    let warmup = router.route_chat(None, &chat(false), None).await;
    assert!(warmup.status().is_success());
    axum::body::to_bytes(warmup.into_body(), usize::MAX)
        .await
        .unwrap();
    decode
        .state
        .stream_failures_remaining
        .store(1, Ordering::Relaxed);

    // D opens its stream, so the response is a 200 whose body carries the error.
    let response = router.route_chat(None, &chat(true), None).await;
    assert!(response.status().is_success());
    wait_for_cancel(&prefill, 0).await;
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("decode failed"));
    for worker in [&prefill, &decode] {
        let worker = router
            .worker_registry()
            .get_by_url(&worker.grpc_url)
            .unwrap();
        assert_eq!(worker.load(), 0, "{}", worker.url());
    }
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        1.0
    );
}

#[tokio::test]
async fn grpc_pd_nixl_push_aborted_decode_cancels_prefill() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        reply_delay: std::time::Duration::from_secs(1),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    let warmup = router.route_chat(None, &chat(false), None).await;
    assert!(warmup.status().is_success());
    decode
        .state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(true), None).await;
    assert!(response.status().is_success());
    wait_for_cancel(&prefill, 0).await;
    let request_id = prefill.captured()[1].request_id.clone();
    wait_for_abort(&prefill, &request_id).await;
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("\"finish_reason\":\"abort\""));
    let p = router
        .worker_registry()
        .get_by_url(&prefill.grpc_url)
        .unwrap();
    assert_eq!(p.load(), 0);
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        1.0
    );
}

#[tokio::test]
async fn grpc_pd_nixl_push_aborted_non_streaming_decode_cancels_prefill() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        reply_delay: std::time::Duration::from_secs(1),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    let warmup = router.route_chat(None, &chat(false), None).await;
    assert!(warmup.status().is_success());
    decode
        .state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);

    let started = std::time::Instant::now();
    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
    assert!(
        started.elapsed() < std::time::Duration::from_millis(500),
        "the router waited for P"
    );
    wait_for_cancel(&prefill, 0).await;
    let request_id = prefill.captured()[1].request_id.clone();
    wait_for_abort(&prefill, &request_id).await;
    for worker in [&prefill, &decode] {
        let worker = router
            .worker_registry()
            .get_by_url(&worker.grpc_url)
            .unwrap();
        assert_eq!(worker.load(), 0, "{}", worker.url());
    }
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        1.0
    );
}

/// Drops a streaming response before D's first output, as a disconnecting
/// client does, and expects D's RPC to be cancelled and its load released.
async fn disconnect_before_first_token(
    router: &VllmPDRouter,
    decode: &MockVllmRsServer,
    cancelled_before: usize,
) {
    let response = router.route_chat(None, &chat(true), None).await;
    assert!(response.status().is_success());
    let d = router
        .worker_registry()
        .get_by_url(&decode.grpc_url)
        .unwrap();
    assert_eq!(d.load(), 1, "D stays loaded while its stream is open");

    drop(response);
    wait_for_cancel(decode, cancelled_before).await;
    assert_eq!(d.load(), 0);
    let request_id = decode.captured().last().unwrap().request_id.clone();
    wait_for_abort(decode, &request_id).await;
}

/// `Control.Abort` is sent from a spawned task after the leg is dropped.
async fn wait_for_abort(server: &MockVllmRsServer, request_id: &str) {
    wait_for_aborts(server, request_id, 1).await;
}

/// A leg dropped before its RPC was answered gets a second, delayed Abort.
async fn wait_for_aborts(server: &MockVllmRsServer, request_id: &str, count: usize) {
    let sent = || {
        server
            .aborts()
            .iter()
            .filter(|id| *id == request_id)
            .count()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while sent() < count && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        sent() >= count,
        "{} got aborts {:?}, expected {request_id} {count} time(s)",
        server.grpc_url,
        server.aborts()
    );
}

/// The decode error for a stream that fails after its 200 is recorded once
/// the producer stops.
async fn wait_for_decode_errors(decode: &MockVllmRsServer, count: f64) {
    let errors = || worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while errors() < count && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(errors(), count);
}

async fn wait_for_cancel(server: &MockVllmRsServer, cancelled_before: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while server.state.cancelled.load(Ordering::Relaxed) == cancelled_before
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        server.state.cancelled.load(Ordering::Relaxed),
        cancelled_before + 1,
        "the RPC must be cancelled, not left waiting for its next output"
    );
}

async fn disconnect_with_both_legs_active(
    router: &VllmPDRouter,
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
) {
    let request = chat(true);
    let mut pending = Box::pin(router.route_chat(None, &request, None));
    let both_started = async {
        while prefill.captured().is_empty() || decode.captured().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = &mut pending => panic!("request finished before both RPCs were active"),
        result = tokio::time::timeout(PREFILL_DELAY, both_started) => result.unwrap(),
    }
    drop(pending);
    // Both RPCs reached the workers. Either set of headers may still be in flight.
    let load = |server: &MockVllmRsServer| {
        router
            .worker_registry()
            .get_by_url(&server.grpc_url)
            .unwrap()
            .load()
    };
    for server in [prefill, decode] {
        wait_for_cancel(server, 0).await;
        wait_for_abort(server, &server.captured()[0].request_id).await;
        assert_eq!(load(server), 1);
    }
    for server in [decode, prefill] {
        assert_eq!(load(server), 1);
        server.state.abort_gate.as_ref().unwrap().add_permits(2);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while load(server) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
}

/// Drops the request while P is still prefilling, as a disconnecting client
/// does, and expects P's RPC to be cancelled and its load released.
async fn disconnect_during_prefill(
    router: &VllmPDRouter,
    prefill: &MockVllmRsServer,
    parallel_decode: Option<&MockVllmRsServer>,
) {
    let p = router
        .worker_registry()
        .get_by_url(&prefill.grpc_url)
        .unwrap();
    let cancelled_before = prefill.state.cancelled.load(Ordering::Relaxed);
    // NIXL push has already sent a warmup to both workers. Wait for the
    // new RPCs before disconnecting so a warmup cannot satisfy this check.
    let prefill_before = prefill.captured().len();
    let decode_before = parallel_decode.map(|d| (d, d.captured().len()));
    let request = chat(true);
    let mut pending = Box::pin(router.route_chat(None, &request, None));
    let dispatched = async {
        while prefill.captured().len() == prefill_before
            || decode_before.is_some_and(|(d, count)| d.captured().len() == count)
        {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    };
    tokio::select! {
        _ = &mut pending => panic!("request finished before prefill did"),
        result = timeout(Duration::from_secs(2), dispatched) => {
            result.expect("request was not dispatched before disconnect");
        }
    }
    assert_eq!(p.load(), 1, "P stays loaded while prefilling");

    drop(pending);
    wait_for_cancel(prefill, cancelled_before).await;
    assert_eq!(p.load(), 0);
    let request_id = prefill.captured().last().unwrap().request_id.clone();
    wait_for_abort(prefill, &request_id).await;
}

fn slow_decode() -> MockVllmRs {
    MockVllmRs {
        reply_delay: std::time::Duration::from_secs(5),
        ..Default::default()
    }
}

#[tokio::test]
async fn grpc_pd_client_disconnect_cancels_decode_stream() {
    for allow_plaintext in [false, true] {
        let authorization = if allow_plaintext {
            AuthorizationCheck::Bearer("worker-secret".into())
        } else {
            AuthorizationCheck::Absent
        };
        let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
            finish_kv_transfer_params: Some(prefill_kv()),
            authorization: authorization.clone(),
            ..Default::default()
        })
        .await;
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization,
            ..slow_decode()
        })
        .await;
        let router =
            pd_router_with_api_key(&prefill, &decode, "worker-secret", allow_plaintext).await;

        for url in [&prefill.grpc_url, &decode.grpc_url] {
            let worker = router.worker_registry().get_by_url(url).unwrap();
            worker.check_health_async().await.unwrap();
        }
        disconnect_before_first_token(&router, &decode, 0).await;
        let p = router
            .worker_registry()
            .get_by_url(&prefill.grpc_url)
            .unwrap();
        assert_eq!(p.load(), 0);
        // D answered before the drop, so vLLM had registered it: one Abort.
        tokio::time::sleep(std::time::Duration::from_millis(800)).await;
        assert_eq!(decode.aborts().len(), 1, "{:?}", decode.aborts());
        assert_eq!(
            worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
            0.0,
            "a client disconnect is not a decode error"
        );
    }
}

#[tokio::test]
async fn grpc_pd_aborted_decode_stream_records_decode_error() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;
    decode
        .state
        .aborted_finishes_remaining
        .store(1, Ordering::Relaxed);

    let response = router.route_chat(None, &chat(true), None).await;
    assert!(response.status().is_success());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("\"finish_reason\":\"abort\""));
    wait_for_decode_errors(&decode, 1.0).await;

    let response = router.route_chat(None, &chat(true), None).await;
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(
        worker_counter("vllm_router_pd_decode_errors_total", &decode.grpc_url),
        1.0,
        "a clean stream records no decode error"
    );
}

#[tokio::test]
async fn grpc_pd_info_endpoints_use_grpc_control() {
    let worker = || MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        ..MockVllmRs::default()
    };
    let prefill = MockVllmRsServer::spawn_with_state(worker()).await;
    let decode = MockVllmRsServer::spawn_with_state(worker()).await;
    let router = pd_router_with_kv_sources(
        &[&prefill],
        &decode,
        1,
        serde_json::from_value(json!({"type": "kv_aware"})).unwrap(),
        HashMap::new(),
        RouterConfig {
            api_key: Some("worker-secret".into()),
            allow_plaintext_grpc_worker_auth: true,
            ..RouterConfig::default()
        },
        None,
    )
    .await;
    prefill.assert_control_authorization(&["GetModelInfo", "GetServerInfo", "GetKvEventSources"]);
    // The decode worker only receives the startup engine-version probe.
    decode.assert_control_authorization(&["GetServerInfo"]);
    let get = |uri: &str| {
        axum::http::Request::builder()
            .uri(uri)
            .body(axum::body::Body::empty())
            .unwrap()
    };
    let json_body = |response: axum::response::Response| async move {
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };

    let models = json_body(router.get_models(get("/v1/models")).await).await;
    assert_eq!(models["data"][0]["id"], "mock-model");
    let model_info = json_body(router.get_model_info(get("/get_model_info")).await).await;
    assert_eq!(model_info["model_id"], "mock-model");
    let server_info = json_body(router.get_server_info(get("/get_server_info")).await).await;
    assert_eq!(server_info["engine_version"], "0.30.0");

    let health_generate = router.health_generate(get("/health_generate")).await;
    assert_eq!(
        health_generate.status(),
        axum::http::StatusCode::NOT_IMPLEMENTED
    );
    assert_eq!(
        router.flush_cache().await.status(),
        axum::http::StatusCode::NOT_IMPLEMENTED
    );
    assert!(prefill.captured().is_empty() && decode.captured().is_empty());
}

#[tokio::test]
async fn grpc_pd_nixl_push_client_disconnect_cancels_decode_stream() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(push_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(slow_decode()).await;
    let router = pd_router(&prefill, &decode).await;

    // The first request runs sequentially and caches P's push identity;
    // the second takes the concurrent path.
    disconnect_before_first_token(&router, &decode, 0).await;
    disconnect_before_first_token(&router, &decode, 1).await;
    assert_eq!(decode.captured().len(), 2);
    let p = router
        .worker_registry()
        .get_by_url(&prefill.grpc_url)
        .unwrap();
    assert_eq!(p.load(), 0);
}

#[tokio::test]
async fn grpc_pd_client_disconnect_during_prefill_cancels_prefill() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        reply_delay: PREFILL_DELAY,
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router_with_api_key(&prefill, &decode, "worker-secret", true).await;

    disconnect_during_prefill(&router, &prefill, None).await;
    assert!(decode.captured().is_empty(), "D is never reached");
}

#[tokio::test]
async fn grpc_pd_nixl_push_client_disconnect_during_prefill_releases_both_legs() {
    let (prefill, decode, router) = push_pair().await;
    let warmup = router.route_chat(None, &chat(false), None).await;
    assert!(warmup.status().is_success());
    axum::body::to_bytes(warmup.into_body(), usize::MAX)
        .await
        .unwrap();

    disconnect_during_prefill(&router, &prefill, Some(&decode)).await;
    assert_eq!(decode.captured().len(), 2, "D was sent alongside P");
    let d = router
        .worker_registry()
        .get_by_url(&decode.grpc_url)
        .unwrap();
    assert_eq!(d.load(), 0);
}

/// A route this path still does not serve is refused before either stage is used.
/// Completions used to be that route; it is served now, so the guard is checked with one
/// that remains unsupported instead of testing an internal entry point.
#[tokio::test]
async fn grpc_pd_rejects_unsupported_routes_before_dispatch() {
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router(&prefill, &decode).await;

    let response = router
        .route_transparent(
            None,
            "/v1/embeddings",
            &axum::http::Method::POST,
            json!({"model": "test-model", "input": "hi"}),
        )
        .await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("/v1/chat/completions"));
    assert!(prefill.captured().is_empty() && decode.captured().is_empty());
}

/// Turns `VLLM_ROUTER_L0_CACHE` and `VLLM_ROUTER_L1_CACHE` on for one test
/// and puts the process environment back on drop, including after a panic.
struct EncodingCacheEnv(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl EncodingCacheEnv {
    fn enable() -> Self {
        let keys = [
            "VLLM_ROUTER_L0_CACHE",
            "VLLM_ROUTER_L1_CACHE",
            "VLLM_ROUTER_MODEL",
            "VLLM_ROUTER_TOKENIZER",
        ];
        let saved = keys
            .into_iter()
            .map(|key| (key, std::env::var_os(key)))
            .collect();
        std::env::set_var("VLLM_ROUTER_L0_CACHE", "1");
        std::env::set_var("VLLM_ROUTER_L1_CACHE", "1");
        // The request model is the fixture directory. A shell override would
        // send the tokenizer at a different checkpoint.
        std::env::remove_var("VLLM_ROUTER_MODEL");
        std::env::remove_var("VLLM_ROUTER_TOKENIZER");
        Self(saved)
    }
}

impl Drop for EncodingCacheEnv {
    fn drop(&mut self) {
        for (key, value) in &self.0 {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn cache_chat(model: &std::path::Path, messages: Value) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model.to_str().unwrap(),
        "messages": messages,
        "max_tokens": 8,
        "stream": false,
    }))
    .unwrap()
}

#[tokio::test]
async fn constrained_chat_authenticates_both_probes_on_each_leg_only_when_enabled() {
    let model = fixture::named_model("Qwen3-");
    let request = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "messages": [{"role":"user","content":"Answer in JSON"}],
        "reasoning_effort":"high", "response_format":{"type":"json_object"}
    }))
    .unwrap();
    for allow_plaintext_grpc_worker_auth in [false, true] {
        let authorization = if allow_plaintext_grpc_worker_auth {
            AuthorizationCheck::Bearer("worker-secret".into())
        } else {
            AuthorizationCheck::Absent
        };
        let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization: authorization.clone(),
            finish_kv_transfer_params: Some(prefill_kv()),
            ..Default::default()
        })
        .await;
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            authorization,
            ..Default::default()
        })
        .await;
        let router = pd_router_with_kv_sources(
            &[&prefill],
            &decode,
            1,
            PolicyConfig::RoundRobin,
            HashMap::new(),
            RouterConfig {
                api_key: Some("worker-secret".into()),
                allow_plaintext_grpc_worker_auth,
                ..Default::default()
            },
            None,
        )
        .await;
        for worker in [&prefill, &decode] {
            worker.state.control_calls.lock().unwrap().clear();
        }
        let response = router.route_chat(None, &request, None).await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(status, 200, "{body:?}");
        for worker in [&prefill, &decode] {
            worker.assert_control_authorization(&["GetServerInfo", "GetModelInfo"]);
            assert_eq!(worker.captured().len(), 1);
        }
    }
}

#[tokio::test]
async fn constrained_static_pair_rejects_old_decode_before_prefill() {
    check_old_decode(PolicyConfig::RoundRobin).await;
}

#[tokio::test]
async fn constrained_kv_aware_rejects_old_decode_before_prefill() {
    check_old_decode(kv_decode_policy()).await;
}

async fn check_old_decode(decode_policy: PolicyConfig) {
    let model = fixture::named_model("Qwen3-");
    let prefill = MockVllmRsServer::spawn().await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs::with_proto_version("")).await;
    let router = nixl_router(
        vec![(prefill.grpc_url.clone(), None)],
        vec![decode.grpc_url.clone()],
        decode_policy,
    )
    .await;
    let req = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "messages": [{"role":"user","content":"Answer in JSON"}],
        "reasoning_effort":"high", "response_format":{"type":"json_object"}
    }))
    .unwrap();
    let response = router.route_chat(None, &req, None).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    assert_eq!(status, 502, "{body:?}");
    assert!(
        String::from_utf8_lossy(&body).contains("worker schema"),
        "{body:?}"
    );
    assert!(prefill.captured().is_empty());
    assert!(decode.captured().is_empty());
}

/// L0 and L1 on, with a real tokenizer. A repeated chat hits L0. A longer
/// chat that shares the prefix hits L1. Both legs still receive the same
/// token ids as an uncached frontend, plus the usual KV hand-off.
/// The other tests in this file pin token ids and leave both caches off.
#[tokio::test]
async fn grpc_pd_encoding_caches_keep_token_ids_on_both_legs() {
    let _env = EncodingCacheEnv::enable();
    let model = fixture::qwen_model_fixture();
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let router = pd_router_with_pools(&[&prefill], &decode, 1, PolicyConfig::RoundRobin).await;
    let (l0, l1) = router.test_encoding_cache_stats();
    assert!(l0.is_some() && l1.is_some());

    let off = EngineFrontend::new();
    let short_messages = json!([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question 0"},
    ]);
    let short = cache_chat(model.path(), short_messages.clone());
    let expected_short = off
        .prepare(short.clone())
        .await
        .unwrap()
        .tokenized
        .token_ids
        .to_vec();

    let (p_ids, d_ids) = send_chat(&router, &prefill, &decode, &short).await;
    assert_eq!(p_ids, expected_short);
    assert_eq!(d_ids, expected_short);
    let (l0, l1) = router.test_encoding_cache_stats();
    let l0 = l0.unwrap();
    let l1 = l1.unwrap();
    assert!(l0.misses >= 1, "first prompt must miss L0");
    assert_eq!(l0.hits, 0);
    assert!(l1.lookups >= 1, "first prompt must enter L1");
    let l1_lookups = l1.lookups;
    let l1_hits = l1.hits;

    let (p_ids, d_ids) = send_chat(&router, &prefill, &decode, &short).await;
    assert_eq!(p_ids, expected_short);
    assert_eq!(d_ids, expected_short);
    let (l0, l1) = router.test_encoding_cache_stats();
    let l0 = l0.unwrap();
    let l1 = l1.unwrap();
    assert!(l0.hits >= 1, "repeat must hit L0");
    assert_eq!(l1.lookups, l1_lookups, "an L0 hit does not consult L1");

    let grown = cache_chat(
        model.path(),
        json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question 0"},
            {"role": "assistant", "content": "answer 0"},
            {"role": "user", "content": "question 1"},
        ]),
    );
    let expected_grown = off
        .prepare(grown.clone())
        .await
        .unwrap()
        .tokenized
        .token_ids
        .to_vec();
    assert_ne!(expected_grown, expected_short);
    let (p_ids, d_ids) = send_chat(&router, &prefill, &decode, &grown).await;
    assert_eq!(p_ids, expected_grown);
    assert_eq!(d_ids, expected_grown);
    let (_, l1) = router.test_encoding_cache_stats();
    let l1 = l1.unwrap();
    assert!(l1.hits > l1_hits, "the shared prefix must hit L1");
    assert!(l1.cached_tokens > 0);

    let p = prefill.captured();
    let d = decode.captured();
    assert_eq!((p.len(), d.len()), (3, 3));
    for (p, d) in p.iter().zip(&d) {
        assert!(!p.unary);
        assert_eq!((p.max_new_tokens, p.min_new_tokens), (1, 1));
        assert_eq!(
            p.kv_transfer_params.as_ref().unwrap()["do_remote_decode"],
            true
        );
        assert!(!d.unary);
        assert_eq!(d.kv_transfer_params.as_ref(), Some(&prefill_kv()));
        assert_eq!(d.token_ids, p.token_ids);
        assert_eq!(d.request_id, p.request_id);
        assert!(!d.had_text_prompt && !p.had_text_prompt);
    }
    assert!(prefill.aborts().is_empty() && decode.aborts().is_empty());
}

async fn send_chat(
    router: &VllmPDRouter,
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
    request: &ChatCompletionRequest,
) -> (Vec<u32>, Vec<u32>) {
    let before = prefill.captured().len();
    let response = router.route_chat(None, request, None).await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(
        status.is_success(),
        "{status}: {}",
        String::from_utf8_lossy(&bytes)
    );
    let p = prefill.captured();
    let d = decode.captured();
    assert_eq!(p.len(), before + 1);
    assert_eq!(d.len(), before + 1);
    (
        p.last().unwrap().token_ids.clone(),
        d.last().unwrap().token_ids.clone(),
    )
}

async fn pd_router_with_api_key(
    prefill: &MockVllmRsServer,
    decode: &MockVllmRsServer,
    api_key: &str,
    allow_plaintext_grpc_worker_auth: bool,
) -> VllmPDRouter {
    let router = pd_router_with_kv_sources(
        &[prefill],
        decode,
        1,
        PolicyConfig::RoundRobin,
        HashMap::new(),
        RouterConfig {
            api_key: Some(api_key.to_string()),
            allow_plaintext_grpc_worker_auth,
            ..RouterConfig::default()
        },
        None,
    )
    .await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    router
}

#[tokio::test]
async fn grpc_pd_sends_the_api_key_on_both_legs() {
    let check = AuthorizationCheck::Bearer("worker-secret".to_string());
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(prefill_kv()),
        authorization: check.clone(),
        ..MockVllmRs::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: check,
        ..MockVllmRs::default()
    })
    .await;
    let router = pd_router_with_api_key(&prefill, &decode, "worker-secret", true).await;

    let response = router.route_chat(None, &chat(false), None).await;
    assert!(response.status().is_success());

    for (leg, captured) in [
        ("prefill", prefill.captured()),
        ("decode", decode.captured()),
    ] {
        assert_eq!(captured.len(), 1, "{leg} leg");
        assert_eq!(
            captured[0].authorization.as_deref(),
            Some("Bearer worker-secret"),
            "{leg} leg must send the api key as authorization metadata"
        );
    }

    router
        .remove_prefill_server(&prefill.grpc_url)
        .await
        .unwrap();
    let rank_url = format!("{}@0", prefill.grpc_url);
    router
        .add_prefill_server(rank_url.clone(), None)
        .await
        .unwrap();

    let discovered = MockVllmRsServer::spawn_with_state(MockVllmRs {
        authorization: AuthorizationCheck::Absent,
        ..slow_decode()
    })
    .await;
    router
        .add_decode_server(discovered.grpc_url.clone())
        .await
        .unwrap();

    // Exercise the same probe the periodic health checker calls on each worker.
    for url in [&decode.grpc_url, &rank_url, &discovered.grpc_url] {
        let worker = router.worker_registry().get_by_url(url).unwrap();
        worker.check_health_async().await.unwrap();
    }

    router.remove_decode_server(&decode.grpc_url).await.unwrap();
    disconnect_before_first_token(&router, &discovered, 0).await;
    let captured = discovered.captured();
    assert_eq!(captured.len(), 1);
    assert!(captured[0].authorization.is_none());
}

async fn wait_gauge(prefill: &MockVllmRsServer, want: f64) {
    // Match the port because the worker label can use the HTTP base URL.
    let port = prefill.grpc_url.rsplit(':').next().unwrap();
    let worker = format!(":{port}\"");
    for _ in 0..300 {
        let value = metrics()
            .render()
            .lines()
            .find(|line| {
                line.starts_with("vllm_router_pd_active_prefill_tokens{") && line.contains(&worker)
            })
            .and_then(|line| line.rsplit(' ').next()?.parse::<f64>().ok());
        if value == Some(want) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("prefill charge for {port} never reached {want}");
}

#[tokio::test]
async fn grpc_pd_kv_aware_routes_by_the_latest_prefill_report() {
    let gate = HoldGate::hold_all();
    let a = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress: vec![1, 6],
        progress_gate: Some(gate.clone()),
        ..Default::default()
    })
    .await;
    let b = MockVllmRsServer::spawn_with_state(MockVllmRs {
        hold: Some(gate.clone()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let policy = serde_json::from_value(json!({"type": "kv_aware"})).unwrap();
    let router = pd_router_with_pools(&[&a, &b], &decode, 1, policy).await;
    router.pin_test_token_ids(vec![1, 2, 3]);
    let worker_b = router.worker_registry().get_by_url(&b.grpc_url).unwrap();
    worker_b.set_healthy(false);
    let first = completion(json!([1, 2]), false);
    let second = completion(json!([3, 4, 5, 6]), false);
    let held = async {
        tokio::join!(router.route_completion(None, &first, None), async {
            wait_gauge(&a, 6.0).await;
            worker_b.set_healthy(true);
            router.route_completion(None, &second, None).await
        })
    };
    tokio::pin!(held);
    tokio::select! {
        _ = &mut held => panic!("prefills should still be in flight"),
        _ = wait_gauge(&b, 4.0) => {}
    }

    // Keep both requests unpolled during selection. B's estimate (4) beats
    // A's latest report (6), but would lose to its original estimate (2).
    gate.release();
    let probe = router.route_completion(None, &first, None).await;
    assert!(probe.status().is_success());
    let (r1, r2) = held.await;
    assert!(r1.status().is_success() && r2.status().is_success());
    assert_eq!(b.captured().len(), 2);
    wait_gauge(&a, 0.0).await;
    wait_gauge(&b, 0.0).await;
}

#[tokio::test]
async fn grpc_pd_rejected_prefill_does_not_send_abort() {
    let prefill = MockVllmRsServer::spawn().await;
    *prefill.state.next_generate.lock().unwrap() =
        Some(Err(tonic::Status::invalid_argument("bad prompt")));
    let decode = MockVllmRsServer::spawn().await;
    let (router, _) = mooncake_router(&prefill, &decode).await;
    let response = router.route_chat(None, &chat(false), None).await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
    // Mooncake holds the worker until any pending Abort has finished.
    wait_for_idle(router.worker_registry().get_prefill_workers()[0].as_ref()).await;
    assert!(prefill.aborts().is_empty());
}

#[tokio::test]
async fn grpc_pd_releases_prefill_charge_when_the_stream_is_cancelled() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        progress: vec![2],
        progress_gate: Some(HoldGate::hold_all()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn().await;
    let (router, _) = mooncake_router(&prefill, &decode).await;

    let body = completion(json!([1, 2, 3]), false);
    let mut request = Box::pin(router.route_completion(None, &body, None));
    tokio::select! {
        _ = &mut request => panic!("the request should still be in flight"),
        _ = wait_gauge(&prefill, 2.0) => {}
    }

    drop(request);
    // Mooncake keeps the charge until all aborts complete. Progress proves
    // the worker answered, so there must be no registration-race retry.
    wait_gauge(&prefill, 0.0).await;
    assert_eq!(prefill.aborts(), [prefill.captured()[0].request_id.clone()]);
}
