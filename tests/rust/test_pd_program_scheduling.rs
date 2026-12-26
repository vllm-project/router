//! End-to-end HTTP PD tests: two turns, actual rank headers, opt-out and body drop.
#![cfg(all(feature = "cpu", feature = "ready"))]
use axum::{
    extract::{Json, State},
    http::HeaderMap,
    routing::{get, post},
    Router,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use vllm_router_rs::{
    config::{ConfigValidator, PolicyConfig, ProgramSchedulingConfig, RouterConfig, RoutingMode},
    program_scheduling::ProgramBindingStrategy,
    routers::{http::vllm_pd_router::VllmPDRouter, RouterTrait},
    server::AppContext,
};

#[derive(Clone)]
struct MockState {
    prefill: bool,
    calls: Arc<Mutex<Vec<(String, Value)>>>,
    next_error: Arc<Mutex<Option<axum::http::StatusCode>>>,
    next_profile: Arc<Mutex<Option<Arc<MockGate>>>>,
    release_failure: Arc<tokio::sync::Notify>,
    body_gate: Option<Arc<tokio::sync::Semaphore>>,
    push: bool,
}
struct MockGate {
    entered: tokio::sync::Barrier,
    release: tokio::sync::Notify,
}
struct Mock {
    url: String,
    model_errors: Arc<Mutex<Vec<(axum::http::StatusCode, Value)>>>,
    calls: Arc<Mutex<Vec<(String, Value)>>>,
    next_error: Arc<Mutex<Option<axum::http::StatusCode>>>,
    next_profile: Arc<Mutex<Option<Arc<MockGate>>>>,
    metrics_gate: Arc<Mutex<Option<Arc<MockGate>>>>,
    release_failure: Arc<tokio::sync::Notify>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Mock {
    fn drop(&mut self) {
        self.task.abort();
    }
}
async fn mock(prefill: bool) -> Mock {
    controlled_mock(prefill, None).await
}
async fn controlled_mock(prefill: bool, body_gate: Option<Arc<tokio::sync::Semaphore>>) -> Mock {
    mock_with_options(prefill, body_gate, false, Some("test")).await
}
async fn mock_with_options(
    prefill: bool,
    body_gate: Option<Arc<tokio::sync::Semaphore>>,
    push: bool,
    model: Option<&'static str>,
) -> Mock {
    let dp_size = if body_gate.is_some() { 1 } else { 2 };
    let calls = Arc::new(Mutex::new(Vec::new()));
    let next_error = Arc::default();
    let next_profile = Arc::default();
    let release_failure = Arc::new(tokio::sync::Notify::new());
    let state = MockState {
        next_error: Arc::clone(&next_error),
        next_profile: Arc::clone(&next_profile),
        release_failure: release_failure.clone(),
        prefill,
        calls: calls.clone(),
        body_gate,
        push,
    };
    let model_errors = Arc::new(Mutex::new(Vec::new()));
    let errors = model_errors.clone();
    let metrics_gate: Arc<Mutex<Option<Arc<MockGate>>>> = Arc::default();
    let metrics = metrics_gate.clone();
    let app = Router::new().route("/health", get(|| async { "ok" }))
        .route("/get_server_info", get(move || async move { Json(json!({"model_id":model,"data_parallel_size":dp_size})) }))
        .route("/v1/models", get(move || async move {
            if let Some((status, body)) = errors.lock().unwrap().pop() {
                return Err((status, Json(body)));
            }
            let name = model.ok_or((axum::http::StatusCode::NOT_FOUND, Json(Value::Null)))?;
            Ok(Json(json!({"data":[{"id":name},{"id":format!("{name}-alias")}]})))
        }))
        .route("/metrics", get(move || {
            let gate = metrics.lock().unwrap().take();
            async move {
                if let Some(gate) = gate {
                    gate.entered.wait().await;
                    gate.release.notified().await;
                }
                (0..dp_size).map(|rank| format!("vllm:kv_cache_usage_perc{{engine=\"{rank}\"}} 0\nvllm:num_requests_running{{engine=\"{rank}\"}} 0\nvllm:num_requests_waiting{{engine=\"{rank}\"}} 0\n")).collect::<String>()
            }
        }))
        .route("/v1/completions", post(generate))
        .route("/v1/completions/render", post(|State(state): State<MockState>, Json(body): Json<Value>| async move {
            state.calls.lock().unwrap().push(("render".into(), body));
            Json(json!({"token_ids":[1,2,3]}))
        }))
        .route("/start_profile", post(start_profile))
        .route("/stop_profile", post(|| async { "ok" }))
        .route("/v1/chat/completions", post(generate)).with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    Mock {
        url,
        model_errors,
        metrics_gate,
        calls,
        task,
        next_error,
        next_profile,
        release_failure,
    }
}
async fn start_profile(State(state): State<MockState>) -> axum::http::StatusCode {
    let gate = state.next_profile.lock().unwrap().take();
    let Some(gate) = gate else {
        return axum::http::StatusCode::NOT_FOUND;
    };
    gate.entered.wait().await;
    gate.release.notified().await;
    axum::http::StatusCode::OK
}
async fn generate(
    State(state): State<MockState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let rank = headers
        .get("x-data-parallel-rank")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("none")
        .to_string();
    let failed_phase = request.get("mock_error_phase").and_then(Value::as_str);
    let fail = failed_phase == Some(if state.prefill { "prefill" } else { "decode" });
    state.calls.lock().unwrap().push((rank, request));
    if fail {
        if state.prefill && state.push {
            state.release_failure.notified().await;
        }
        let status = if state.prefill {
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        } else {
            axum::http::StatusCode::TOO_MANY_REQUESTS
        };
        return (status, [("retry-after", "7")], "private worker diagnostic").into_response();
    }
    let mut value = if state.prefill {
        json!({"kv_transfer_params":{"do_remote_prefill":true,"do_remote_decode":false,
            "remote_engine_id":"registered-prefill","remote_block_ids":[1]},
            "choices":[],"usage":{"prompt_tokens":24,"completion_tokens":1}})
    } else {
        json!({"id":"mock","choices":[{"text":"done"}],
            "usage":{"prompt_tokens":24,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":24}}})
    };
    if state.prefill && state.push {
        let params = &mut value["kv_transfer_params"];
        params["transfer_mode"] = json!("push");
        params["remote_host"] = json!("127.0.0.1");
        params["remote_port"] = json!(49999);
    }
    let failure = state.next_error.lock().unwrap().take();
    if let Some(status) = failure {
        if let Some(gate) = state.body_gate {
            gate.acquire().await.unwrap().forget();
            if state.prefill {
                // Let the test release the failure headers and error body separately.
                let stream = futures_util::stream::once(async move {
                    gate.acquire().await.unwrap().forget();
                    Ok::<_, std::convert::Infallible>(r#"{"error":{"message":"stage failed"}}"#)
                });
                return axum::http::Response::builder()
                    .status(status)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from_stream(stream))
                    .unwrap();
            }
        }
        return (status, "stage failed").into_response();
    }
    if let Some(gate) = state.body_gate {
        // P sends headers immediately, then stalls its body. D stalls before headers.
        if state.prefill {
            let stream = futures_util::stream::once(async move {
                gate.acquire().await.unwrap().forget();
                Ok::<_, std::convert::Infallible>(serde_json::to_vec(&value).unwrap())
            });
            return axum::http::Response::builder()
                .header("content-type", "application/json")
                .body(axum::body::Body::from_stream(stream))
                .unwrap();
        }
        gate.acquire().await.unwrap().forget();
    }
    Json(value).into_response()
}

async fn wait_calls(mock: &Mock, count: usize) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while mock.calls.lock().unwrap().len() < count {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn prefill_slot_covers_full_p_body_but_not_decode_wait() {
    check_prefill_slot(false).await;
}
#[tokio::test]
async fn concurrent_push_releases_p_slot_before_decode_headers() {
    check_prefill_slot(true).await;
}

async fn prime_prefill_ranks(router: &VllmPDRouter, p: &Mock) {
    // Push identities are cached per rank. Warm both before the tested turn.
    for _ in 0..2 {
        let response = router
            .route_completion(None, &request(true), Some("test"))
            .await;
        assert!(response.status().is_success());
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
    }
    let mut ranks: Vec<_> = p
        .calls
        .lock()
        .unwrap()
        .iter()
        .map(|(rank, _)| rank.clone())
        .collect();
    ranks.sort();
    assert_eq!(ranks, ["0", "1"]);
}

#[tokio::test]
async fn program_failures_preserve_phase_and_status_and_allow_readmission() {
    for push in [false, true] {
        for phase in ["prefill", "decode"] {
            let p = mock_with_options(true, None, push, Some("test")).await;
            let d = mock(false).await;
            let router = router(&p, &d, true).await;
            if push {
                prime_prefill_ranks(&router, &p).await;
            }
            let mut value = serde_json::to_value(request(true)).unwrap();
            value["mock_error_phase"] = json!(phase);
            let failed = serde_json::from_value(value).unwrap();
            let turn = router.route_completion(None, &failed, Some("test"));
            let response = if push && phase == "prefill" {
                let release = async {
                    wait_calls(&p, 3).await;
                    wait_calls(&d, 3).await;
                    p.release_failure.notify_one();
                };
                tokio::join!(turn, release).0
            } else {
                turn.await
            };
            assert_eq!(
                response.status().as_u16(),
                if phase == "prefill" { 503 } else { 429 }
            );
            assert_eq!(response.headers()["retry-after"], "7");
            assert_eq!(response.headers()["content-type"], "application/json");
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let error: Value = serde_json::from_slice(&bytes).unwrap();
            assert!(error["error"]["message"].as_str().unwrap().contains(phase));
            assert!(!String::from_utf8_lossy(&bytes).contains("private worker diagnostic"));
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                router.route_completion(None, &request(true), Some("test")),
            )
            .await
            .expect("failed Program turns must release admission state");
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
        }
    }
}

async fn check_prefill_slot(push: bool) {
    let p_gate = Arc::new(tokio::sync::Semaphore::new(0));
    let d_gate = Arc::new(tokio::sync::Semaphore::new(0));
    let p = mock_with_options(true, Some(p_gate.clone()), push, Some("test")).await;
    let d = controlled_mock(false, Some(d_gate.clone())).await;
    let router = Arc::new(router_with_dp(&p, &d, true, 1).await);
    let first_router = router.clone();
    let first = tokio::spawn(async move {
        first_router
            .route_completion(None, &request(true), Some("test"))
            .await
    });
    wait_calls(&p, 1).await;
    let second_router = router.clone();
    let second = tokio::spawn(async move {
        let mut value = serde_json::to_value(request(true)).unwrap();
        value["vllm_xargs"] = json!({"agentic_context":{"program_id":"other-task"}});
        let req = serde_json::from_value(value).unwrap();
        second_router
            .route_completion(None, &req, Some("test"))
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert_eq!(
        p.calls.lock().unwrap().len(),
        1,
        "P headers cannot release the slot"
    );
    p_gate.add_permits(1);
    wait_calls(&d, 1).await;
    wait_calls(&p, 2).await;
    assert!(
        !first.is_finished(),
        "D is still waiting for response headers"
    );
    p_gate.add_permits(1);
    wait_calls(&d, 2).await;
    // The second turn can now use concurrent push; its P body must release the
    // slot while join is still waiting for D headers.
    let third_router = router.clone();
    let third = tokio::spawn(async move {
        let mut value = serde_json::to_value(request(true)).unwrap();
        value["vllm_xargs"] = json!({"agentic_context":{"program_id":"third-task"}});
        let req = serde_json::from_value(value).unwrap();
        third_router
            .route_completion(None, &req, Some("test"))
            .await
    });
    wait_calls(&p, 3).await;
    assert!(!second.is_finished(), "D headers cannot hold the P slot");
    p_gate.add_permits(1);
    wait_calls(&d, 3).await;
    d_gate.add_permits(3);
    for task in [first, second, third] {
        let response = tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        assert!(response.status().is_success());
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
    }
}
async fn router(p: &Mock, d: &Mock, enabled: bool) -> VllmPDRouter {
    router_with_dp(p, d, enabled, 2).await
}
async fn router_with_dp(p: &Mock, d: &Mock, enabled: bool, dp_size: usize) -> VllmPDRouter {
    router_with_capacity(p, d, enabled, dp_size, 100000).await
}
async fn router_with_capacity(
    p: &Mock,
    d: &Mock,
    enabled: bool,
    dp_size: usize,
    capacity: usize,
) -> VllmPDRouter {
    router_from_config(p, d, router_config(p, d, enabled, dp_size, capacity)).await
}

fn router_config(
    p: &Mock,
    d: &Mock,
    enabled: bool,
    dp_size: usize,
    capacity: usize,
) -> RouterConfig {
    let mut config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![(p.url.clone(), None)],
            decode_urls: vec![d.url.clone()],
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        },
        intra_node_data_parallel_size: dp_size,
        worker_startup_timeout_secs: 2,
        disable_circuit_breaker: true,
        ..RouterConfig::default()
    };
    if enabled {
        config.program_scheduling = Some(
            serde_json::from_value(json!({
                "token_capacity_per_dp_rank":capacity,"enable_batch_gain_admission":false,
                "decode_buffer_tokens":8,
                "metrics_interval_seconds":0.02,"queue_timeout_seconds":2,"force_resume_timeout_seconds":1,
                "pd":{"explicit_ttl":true}
            }))
            .unwrap(),
        );
    }
    config
}

async fn router_from_config(p: &Mock, d: &Mock, config: RouterConfig) -> VllmPDRouter {
    ConfigValidator::validate(&config).unwrap();
    let prefill_policy = config.mode.get_prefill_policy(&config.policy).clone();
    let decode_policy = config.mode.get_decode_policy(&config.policy).clone();
    let ctx = Arc::new(AppContext::new(config, reqwest::Client::new(), 64, None, vec![]).unwrap());
    let kv_affinity_table = ctx.policy_registry.kv_affinity_table();
    ctx.policy_registry.set_prefill_policy(
        vllm_router_rs::policies::PolicyFactory::create_from_config(
            &prefill_policy,
            Some(&kv_affinity_table),
        ),
    );
    ctx.policy_registry.set_decode_policy(
        vllm_router_rs::policies::PolicyFactory::create_from_config(
            &decode_policy,
            Some(&kv_affinity_table),
        ),
    );
    VllmPDRouter::new(vec![(p.url.clone(), None)], vec![d.url.clone()], None, &ctx)
        .await
        .unwrap()
}
fn request(program: bool) -> vllm_router_rs::protocols::spec::CompletionRequest {
    let mut request = json!({"model":"test","prompt":"hello","max_tokens":8});
    if program {
        request["vllm_xargs"] = json!({"agentic_context":{"program_id":"agent-task",
        "expected_resume":true,"kv_retention_ttl_seconds":1.0}});
    }
    serde_json::from_value(request).unwrap()
}

#[tokio::test]
async fn token_id_input_fits_capacity_without_reserving_metadata_bytes() {
    // A legacy pool with no /v1/models endpoint still accepts direct tokens.
    let p = mock_with_options(true, None, false, None).await;
    let d = mock_with_options(false, None, false, None).await;
    let router = router_with_capacity(&p, &d, true, 2, 64).await;
    let mut value = serde_json::to_value(request(true)).unwrap();
    value["prompt"] = json!([100000, 100001, 100002, 100003, 100004, 100005, 100006, 100007]);
    let request = serde_json::from_value(value).unwrap();
    let response = router.route_completion(None, &request, Some("test")).await;
    assert!(
        response.status().is_success(),
        "already-tokenized input must fit its actual token budget"
    );
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(p.calls.lock().unwrap().len(), 1);
    assert_eq!(d.calls.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn token_id_batch_uses_token_count_and_reserves_each_completion() {
    let p = mock(true).await;
    let d = mock(false).await;
    let router = router_with_capacity(&p, &d, true, 2, 64).await;
    let mut value = serde_json::to_value(request(true)).unwrap();
    value["prompt"] = json!([[100000, 100001], [100002, 100003]]);
    let request = serde_json::from_value(value.clone()).unwrap();
    let response = router.route_completion(None, &request, Some("test")).await;
    assert!(
        response.status().is_success(),
        "token IDs should count as four input tokens"
    );
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();

    value["vllm_xargs"]["agentic_context"]["program_id"] = json!("another-batch");
    value["max_tokens"] = json!(40);
    let request = serde_json::from_value(value).unwrap();
    let response = router.route_completion(None, &request, Some("test")).await;
    assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(p.calls.lock().unwrap().len(), 1);
    assert_eq!(d.calls.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn multiple_generated_choices_must_fit_rank_capacity() {
    let p = mock(true).await;
    let d = mock(false).await;
    let router = router_with_capacity(&p, &d, true, 2, 512).await;
    let mut value = serde_json::to_value(request(true)).unwrap();
    value["max_tokens"] = json!(256);
    value["n"] = json!(4);
    let request: vllm_router_rs::protocols::spec::CompletionRequest =
        serde_json::from_value(value).unwrap();
    let response = router.route_completion(None, &request, Some("test")).await;
    assert_eq!(
        response.status(),
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        "n=4 with max_tokens=256 must reserve four output budgets"
    );
    assert!(p.calls.lock().unwrap().is_empty());
    assert!(d.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn program_keeps_actual_decode_rank_and_selects_prefill_each_turn() {
    let p = mock(true).await;
    let d = mock(false).await;
    let router = router(&p, &d, true).await;
    for _ in 0..2 {
        let response = router
            .route_completion(None, &request(true), Some("test"))
            .await;
        assert!(response.status().is_success());
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["choices"][0]["text"], "done");
    }
    let pc = p.calls.lock().unwrap();
    let dc = d.calls.lock().unwrap();
    assert_eq!(pc.len(), 2);
    assert_eq!(dc.len(), 2);
    assert_ne!(pc[0].0, pc[1].0, "P policy runs per turn");
    assert_eq!(dc[0].0, dc[1].0, "D rank is bound across turns");
    assert_ne!(dc[0].0, "none");
    assert_eq!(pc[0].1["max_tokens"], 1);
    assert_eq!(dc[0].1["max_tokens"], 8);
    assert_eq!(
        dc[1].1["kv_transfer_params"]["remote_engine_id"],
        "registered-prefill"
    );
}

#[tokio::test]
async fn no_identity_and_disabled_feature_keep_native_round_robin() {
    for (enabled, program) in [(true, false), (false, true)] {
        let p = mock(true).await;
        let d = mock(false).await;
        let router = router(&p, &d, enabled).await;
        for _ in 0..2 {
            let response = router
                .route_completion(None, &request(program), Some("test"))
                .await;
            assert!(response.status().is_success());
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        }
        let dc = d.calls.lock().unwrap();
        assert_eq!(dc.len(), 2);
        assert_ne!(dc[0].0, dc[1].0, "native D policy still runs per request");
    }
}

#[test]
fn pd_requires_explicit_capacity_and_rejects_unverified_modes() {
    let valid: ProgramSchedulingConfig = serde_json::from_value(json!({"pd":{}})).unwrap();
    let mut config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://p:8000".into(), None)],
            decode_urls: vec!["http://d:8000".into()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        program_scheduling: Some(valid),
        ..RouterConfig::default()
    };
    assert!(ConfigValidator::validate(&config).is_err());
    let program = config.program_scheduling.as_mut().unwrap();
    program.token_capacity_per_dp_rank = Some(100000);
    program.enable_batch_gain_admission = false;
    assert!(ConfigValidator::validate(&config).is_ok());
    for mutation in 0..4 {
        let mut bad = config.clone();
        let program = bad.program_scheduling.as_mut().unwrap();
        match mutation {
            0 => program.binding_only = true,
            1 => program.enable_batch_gain_admission = true,
            2 => program.pd.max_prefill_requests_per_target = 0,
            _ => program.pd.kv_hash_mode = "unknown".into(),
        }
        assert!(ConfigValidator::validate(&bad).is_err());
    }
    assert!(serde_json::from_value::<ProgramSchedulingConfig>(
        json!({"pd":{"bidirectional_multiturn":true}})
    )
    .is_err());
}

async fn drain_success(response: axum::response::Response) {
    assert!(response.status().is_success(), "{}", response.status());
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
}

fn single_turn(id: &str, prompt: Value) -> vllm_router_rs::protocols::spec::CompletionRequest {
    serde_json::from_value(json!({
        "model":"test","prompt":prompt,"max_tokens":8,
        "vllm_xargs":{"agentic_context":{"program_id":id,"expected_resume":false}}
    }))
    .unwrap()
}

#[tokio::test]
async fn http_program_recovers_from_a_transient_model_probe_failure() {
    use axum::http::StatusCode;
    let p = mock(true).await;
    let d = mock(false).await;
    p.model_errors
        .lock()
        .unwrap()
        .push((StatusCode::SERVICE_UNAVAILABLE, Value::Null));
    let router = router(&p, &d, true).await;
    drain_success(router.route_completion(None, &request(true), None).await).await;
    let extra = mock(true).await;
    for failures in [
        vec![(StatusCode::SERVICE_UNAVAILABLE, Value::Null); 2],
        vec![(StatusCode::FORBIDDEN, Value::Null)],
        vec![(StatusCode::OK, json!({"error":"warming up"})); 2],
        vec![(StatusCode::OK, json!({"data":[]})); 2],
    ] {
        *extra.model_errors.lock().unwrap() = failures;
        assert!(router
            .add_prefill_server(extra.url.clone(), None)
            .await
            .is_err());
        assert!(extra.model_errors.lock().unwrap().is_empty());
    }
    // A comma-delimited label cannot represent this response. Retry the
    // unusable snapshot before publishing the static worker.
    extra
        .model_errors
        .lock()
        .unwrap()
        .push((StatusCode::OK, json!({"data":[{"id":"m,1"}]})));
    router
        .add_prefill_server(extra.url.clone(), None)
        .await
        .unwrap();
}

#[tokio::test]
async fn http_program_rejects_overlapping_decode_registrations() {
    let p = mock(true).await;
    let d = controlled_mock(false, Some(Arc::new(tokio::sync::Semaphore::new(0)))).await;
    let pinned = format!("{}@0", d.url);
    let router = router_with_dp(&p, &d, true, 1).await;
    assert!(router.add_decode_server(pinned.clone()).await.is_err());
    router.remove_decode_server(&d.url).await.unwrap();
    router.add_decode_server(pinned.clone()).await.unwrap();
    assert!(router.add_decode_server(d.url.clone()).await.is_err());
    let config = router_config(&p, &d, true, 1, 4096);
    let ctx = Arc::new(AppContext::new(config, reqwest::Client::new(), 64, None, vec![]).unwrap());
    assert!(VllmPDRouter::new(
        vec![(p.url.clone(), None)],
        vec![d.url.clone(), pinned],
        None,
        &ctx
    )
    .await
    .is_err());
    assert!(ctx.worker_registry.get_all().is_empty());
}

#[tokio::test]
async fn http_program_rechecks_unlabeled_workers_after_decode_wait() {
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let p = mock_with_options(true, None, false, None).await;
    let d = mock_with_options(false, Some(gate.clone()), false, None).await;
    let named = mock(true).await;
    let mut config = router_config(&p, &d, true, 1, 4096);
    let program = config.program_scheduling.as_mut().unwrap();
    program.max_active_programs_per_target = 2;
    program.pd.max_decode_requests_per_target = 1;
    let router = router_from_config(&p, &d, config).await;
    let first = single_turn("holder", json!([1]));
    let active = router.route_completion(None, &first, None);
    tokio::pin!(active);
    tokio::select! {
        _ = wait_calls(&d, 1) => {},
        _ = &mut active => panic!("Decode was not held"),
    }
    let second = single_turn("waiter", json!([2]));
    let queued = router.route_completion(None, &second, None);
    tokio::pin!(queued);
    assert!(futures::poll!(&mut queued).is_pending());
    router
        .add_prefill_server(named.url.clone(), None)
        .await
        .unwrap();
    gate.add_permits(3);
    drain_success(active.await).await;
    assert_eq!(
        queued.await.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(p.calls.lock().unwrap().len(), 1);
    assert_eq!(d.calls.lock().unwrap().len(), 1);
    router.remove_prefill_server(&named.url).await.unwrap();
    drain_success(router.route_completion(None, &second, None).await).await;
}

#[tokio::test]
async fn http_program_never_renders_or_dispatches_to_another_models_prefill() {
    check_prefill_model_filter(true, 1).await;
    check_prefill_model_filter(false, 1).await;
    check_prefill_model_filter(false, 8).await;
}

async fn check_prefill_model_filter(reserve: bool, weight: u32) {
    let p = mock(true).await;
    let other = mock_with_options(true, None, false, Some("other")).await;
    let unknown = mock_with_options(true, None, false, None).await;
    let d = mock(false).await;
    let mut config = router_config(&p, &d, true, 2, 1024);
    if let RoutingMode::VllmPrefillDecode { prefill_policy, .. } = &mut config.mode {
        *prefill_policy = Some(serde_json::from_value(json!({"type":"kv_aware"})).unwrap());
    }
    let pd = &mut config.program_scheduling.as_mut().unwrap().pd;
    pd.reserve_prefill_work = reserve;
    pd.prefill_recompute_weight = weight;
    let router = router_from_config(&p, &d, config).await;
    for worker in [&other, &unknown] {
        router
            .add_prefill_server(worker.url.clone(), None)
            .await
            .unwrap();
    }
    let model = if reserve { "test" } else { "test-alias" };
    let mut turn = request(true);
    turn.model = Some(model.into());
    let response = router.route_completion(None, &turn, Some(model)).await;
    drain_success(response).await;
    let calls = p.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "render");
    assert!(other.calls.lock().unwrap().is_empty());
    assert!(unknown.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn http_program_waits_for_compatible_decode_capacity() {
    for model in [Some("test"), None] {
        check_compatible_decode(ProgramBindingStrategy::KvAware, model).await;
        check_compatible_decode(ProgramBindingStrategy::ProgramRoundRobin, model).await;
    }
}

async fn check_compatible_decode(strategy: ProgramBindingStrategy, model: Option<&str>) {
    let p = mock(true).await;
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let d = controlled_mock(false, Some(gate.clone())).await;
    let other = mock_with_options(false, None, false, Some("other")).await;
    let mut config = router_config(&p, &d, true, 1, 1024);
    let program = config.program_scheduling.as_mut().unwrap();
    program.capacity_first_binding = true;
    program.binding_strategy = strategy;
    program.max_active_programs_per_target = 1;
    if let (ProgramBindingStrategy::KvAware, RoutingMode::VllmPrefillDecode { decode_policy, .. }) =
        (strategy, &mut config.mode)
    {
        *decode_policy = Some(serde_json::from_value(json!({"type":"kv_aware"})).unwrap());
    }
    let router = router_from_config(&p, &d, config).await;
    router.add_decode_server(other.url.clone()).await.unwrap();
    assert_eq!(router.worker_registry().get_decode_workers().len(), 3);
    let first_request = single_turn("first", json!("hello"));
    let first = router.route_completion(None, &first_request, Some("test"));
    tokio::pin!(first);
    tokio::select! {
        response = &mut first => panic!("first turn failed before Decode: {}", response.status()),
        _ = wait_calls(&d, 1) => {},
    }
    let mut queued = single_turn("queued", json!("hello"));
    queued.model = model.map(str::to_owned);
    let pending = router.route_completion(None, &queued, model);
    tokio::pin!(pending);
    if let Ok(response) =
        tokio::time::timeout(std::time::Duration::from_millis(50), &mut pending).await
    {
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        panic!("expected to wait for compatible Decode, got {status}: {body:?}");
    }
    assert_eq!(p.calls.lock().unwrap().len(), 1);
    assert!(other.calls.lock().unwrap().is_empty());
    gate.add_permits(2);
    drain_success(first.await).await;
    let second = tokio::time::timeout(std::time::Duration::from_secs(2), pending)
        .await
        .unwrap();
    drain_success(second).await;
    assert_eq!(d.calls.lock().unwrap().len(), 2);
    assert!(other.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dropping_decode_body_unblocks_only_the_waiting_turn() {
    let p = mock(true).await;
    let d = mock(false).await;
    let router = Arc::new(router(&p, &d, true).await);
    let first = router
        .route_completion(None, &request(true), Some("test"))
        .await;
    assert!(first.status().is_success());
    let second_router = router.clone();
    let mut second = tokio::spawn(async move {
        second_router
            .route_completion(None, &request(true), Some("test"))
            .await
    });
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(20), &mut second)
            .await
            .is_err()
    );
    assert_eq!(p.calls.lock().unwrap().len(), 1);
    drop(first);
    let second = tokio::time::timeout(std::time::Duration::from_secs(2), second)
        .await
        .unwrap()
        .unwrap();
    assert!(second.status().is_success());
    axum::body::to_bytes(second.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(p.calls.lock().unwrap().len(), 2);
    let diagnostic = router.get_worker_loads().await;
    let bytes = axum::body::to_bytes(diagnostic.into_body(), usize::MAX)
        .await
        .unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["program_scheduling"]["warm_enabled"], false);
    let programs = value["program_scheduling"]["scheduler"]["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r["programs"].as_array().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(programs.len(), 1);
    assert_eq!(programs[0]["in_flight_requests"], 0);
    assert_eq!(programs[0]["waiting_requests"], 0);
}

#[tokio::test]
async fn chat_program_turns_use_the_same_decode_rank() {
    let p = mock(true).await;
    let d = mock(false).await;
    let router = router(&p, &d, true).await;
    let request = serde_json::from_value(
        json!({"model":"test","messages":[{"role":"user","content":"hello"}],
        "max_tokens":8,"vllm_xargs":{"agentic_context":{"program_id":"chat-agent",
        "expected_resume":true,"kv_retention_ttl_seconds":1.0}}}),
    )
    .unwrap();
    for _ in 0..2 {
        let response = router.route_chat(None, &request, Some("test")).await;
        assert!(response.status().is_success());
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
    }
    let calls = d.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, calls[1].0);
}

#[tokio::test]
async fn same_url_decode_requires_a_sample_collected_after_replacement() {
    use std::time::Duration;
    use tokio::time::timeout;

    let p = mock(true).await;
    let d = mock(false).await;
    let mut config = router_config(&p, &d, true, 2, 4096);
    config
        .program_scheduling
        .as_mut()
        .unwrap()
        .metrics_interval_seconds = 0.15;
    let router = router_from_config(&p, &d, config).await;
    let first = single_turn("old", json!([1]));
    drain_success(router.route_completion(None, &first, None).await).await;

    // Freeze a scrape of the old registration across removal and replacement.
    let gate = Arc::new(MockGate {
        entered: tokio::sync::Barrier::new(2),
        release: tokio::sync::Notify::new(),
    });
    *d.metrics_gate.lock().unwrap() = Some(gate.clone());
    timeout(Duration::from_secs(2), gate.entered.wait())
        .await
        .unwrap();
    router.remove_decode_server(&d.url).await.unwrap();
    // Registration has its own /metrics call for DP size discovery.
    timeout(
        Duration::from_secs(2),
        router.add_decode_server(d.url.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    let second = single_turn("new", json!([2]));
    let mut pending = Box::pin(router.route_completion(None, &second, None));

    // Neither the cached sample nor the late response may authorize a dispatch.
    for cached in [true, false] {
        if !cached {
            *d.metrics_gate.lock().unwrap() = Some(gate.clone());
            gate.release.notify_one();
            tokio::select! {
                _ = gate.entered.wait() => {}
                _ = &mut pending => panic!("accepted a stale metrics response"),
            }
        }
        assert!(timeout(Duration::from_millis(40), &mut pending)
            .await
            .is_err());
        assert_eq!(p.calls.lock().unwrap().len(), 1);
    }
    gate.release.notify_one();
    drain_success(pending.await).await;
    assert_eq!(d.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn http_program_rejects_decode_replaced_during_prefill() {
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let p = controlled_mock(true, Some(gate.clone())).await;
    let d = mock(false).await;
    let router = router_with_capacity(&p, &d, true, 2, 4096).await;
    let turn = single_turn("in-flight", json!([1]));
    let response = router.route_completion(None, &turn, None);
    tokio::pin!(response);
    tokio::select! {
        _ = wait_calls(&p, 1) => {},
        _ = &mut response => panic!("Prefill should be blocked"),
    }
    router.remove_decode_server(&d.url).await.unwrap();
    router.add_decode_server(d.url.clone()).await.unwrap();
    gate.add_permits(2);
    assert_eq!(
        response.await.status(),
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(d.calls.lock().unwrap().is_empty());
    drain_success(router.route_completion(None, &turn, None).await).await;
}

#[tokio::test]
async fn cold_program_rechecks_deadline_and_registration_after_profiling() {
    use axum::http::StatusCode;
    use std::time::Duration;

    for (push, replace) in [(false, false), (true, false), (false, true), (true, true)] {
        let p = mock_with_options(true, None, push, Some("test")).await;
        let d = mock(false).await;
        let mut config = router_config(&p, &d, true, 2, 100_000);
        config.enable_profiling = true;
        let program = config.program_scheduling.as_mut().unwrap();
        program.queue_timeout_seconds = 0.6;
        program.force_resume_timeout_seconds = 0.35;
        program.pd.max_prefill_requests_per_target = 1;
        let router = router_from_config(&p, &d, config).await;

        prime_prefill_ranks(&router, &p).await;

        let blocked = Arc::new(MockGate {
            entered: tokio::sync::Barrier::new(2),
            release: tokio::sync::Notify::new(),
        });
        // Only concurrent dispatch starts D profiling before sending P.
        let stalled = if push { &d } else { &p };
        *stalled.next_profile.lock().unwrap() = Some(blocked.clone());
        let next_request = request(true);
        let mut next = Box::pin(router.route_completion(None, &next_request, Some("test")));
        // Start the assertion clock before dispatch so this deadline also
        // precedes the profiler's independent one-second transport timeout.
        let mut response_deadline = Box::pin(tokio::time::sleep(Duration::from_millis(900)));
        tokio::select! {
            biased;
            () = &mut response_deadline => panic!("the successor did not reach profiling in time, push={push}"),
            _ = &mut next => panic!("the successor must reach profiling after taking P capacity"),
            _ = blocked.entered.wait() => {}
        }
        assert_eq!(
            p.calls.lock().unwrap().len(),
            2,
            "P sent before profiling finished, push={push}"
        );
        if replace {
            router.remove_decode_server(&d.url).await.unwrap();
            router.add_decode_server(d.url.clone()).await.unwrap();
            blocked.release.notify_one();
        }
        let rejected = tokio::select! {
            biased;
            () = &mut response_deadline => panic!("queue expiry must return while profiling is blocked, push={push}"),
            response = &mut next => response,
        };
        assert_eq!(
            rejected.status(),
            if replace {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::TOO_MANY_REQUESTS
            },
            "push={push} replace={replace}"
        );
        blocked.release.notify_one();
        assert_eq!(p.calls.lock().unwrap().len(), 2);
        assert_eq!(d.calls.lock().unwrap().len(), 2);
        assert!(router
            .worker_registry()
            .get_all()
            .iter()
            .all(|worker| worker.load() == 0));
        let following = router
            .route_completion(None, &request(true), Some("test"))
            .await;
        assert_eq!(
            following.status(),
            StatusCode::OK,
            "the successor can take P capacity and the Program slot while the error body is untouched"
        );
        drop(rejected);
    }
}

#[tokio::test]
async fn serial_program_holds_permit_until_prefill_error_body_ends() {
    check_program_prefill_error(false, false).await;
}

#[tokio::test]
async fn push_program_records_failure_before_body_and_releases_on_cancellation() {
    check_program_prefill_error(true, true).await;
}

async fn check_program_prefill_error(push: bool, cancel: bool) {
    use axum::http::StatusCode;
    use std::time::Duration;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let gate = Arc::new(tokio::sync::Semaphore::new(1));
    let p = mock_with_options(true, Some(gate.clone()), push, Some("test")).await;
    let d = controlled_mock(false, Some(Arc::new(tokio::sync::Semaphore::new(3)))).await;
    let mut config = router_config(&p, &d, true, 1, 100_000);
    config
        .program_scheduling
        .as_mut()
        .unwrap()
        .pd
        .max_prefill_requests_per_target = 1;
    let router = router_from_config(&p, &d, config).await;
    let req = request(true);
    let first = router.route_completion(None, &req, Some("test")).await;
    assert_eq!(first.status(), StatusCode::OK);
    axum::body::to_bytes(first.into_body(), usize::MAX)
        .await
        .unwrap();
    *p.next_error.lock().unwrap() = Some(StatusCode::UNPROCESSABLE_ENTITY);
    let mut failing = Box::pin(router.route_completion(None, &req, Some("test")));
    let decode = &router.worker_registry().get_decode_workers()[0];
    let wait_headers = async {
        wait_calls(&p, 2).await;
        if push {
            wait_calls(&d, 2).await;
        }
        gate.add_permits(1);
        while decode.load() != 0 {
            tokio::task::yield_now().await;
        }
    };
    tokio::select! {
        _ = &mut failing => panic!("the error body is still blocked"),
        result = tokio::time::timeout(Duration::from_secs(2), wait_headers) => result.unwrap(),
    }
    let check_metrics = || {
        let rendered = handle.render();
        for expected in [
            format!(
                "vllm_router_pd_prefill_errors_total{{worker=\"{}\"}} 1",
                p.url
            ),
            "vllm_router_pd_requests_total{route=\"/v1/completions\"} 2".to_owned(),
            "vllm_router_pd_request_duration_seconds_count{route=\"/v1/completions\"} 2".to_owned(),
        ] {
            assert!(
                rendered.lines().any(|line| line == expected),
                "missing {expected}"
            );
        }
    };
    check_metrics();
    assert_eq!(router.worker_registry().get_prefill_workers()[0].load(), 1);

    // A distinct Program can be admitted to D but must wait for the single P slot.
    let mut other = serde_json::to_value(&req).unwrap();
    other["vllm_xargs"]["agentic_context"]["program_id"] = json!("other-task");
    let other = serde_json::from_value(other).unwrap();
    let mut waiting = Box::pin(router.route_completion(None, &other, Some("test")));
    tokio::select! {
        _ = &mut waiting => panic!("the next Prefill must wait"),
        _ = wait_calls(&p, 3) => panic!("Prefill permit released at error headers"),
        _ = tokio::time::sleep(Duration::from_millis(75)) => {}
    }
    if cancel {
        drop(failing);
    } else {
        gate.add_permits(1);
        let response = failing.await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("stage failed"));
    }
    check_metrics();
    gate.add_permits(2);
    let response = tokio::time::timeout(Duration::from_secs(1), waiting)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(p.calls.lock().unwrap().len(), 3);
    assert!(router
        .worker_registry()
        .get_all()
        .iter()
        .all(|w| w.load() == 0));
}

#[tokio::test]
async fn http_program_keeps_prefill_fifo_and_prioritizes_decode_without_work_reservations() {
    use std::time::Duration;

    for (block_prefill, token_ids) in [(true, true), (false, true), (true, false), (false, false)] {
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        let p = controlled_mock(true, block_prefill.then(|| gate.clone())).await;
        let d = controlled_mock(false, (!block_prefill).then(|| gate.clone())).await;
        let mut config = router_config(&p, &d, true, 1, 1024);
        let program = config.program_scheduling.as_mut().unwrap();
        program.max_active_programs_per_target = 3;
        program.pd.reserve_prefill_work = false;
        program.pd.max_prefill_requests_per_target = 1;
        // Keep Decode priority enabled in both cases. Give it enough
        // permits in the Prefill case to observe the Prefill queue alone.
        program.pd.max_decode_requests_per_target = if block_prefill { 3 } else { 1 };
        program.pd.decode_priority_max_wait_seconds = 1;
        let router = Arc::new(router_from_config(&p, &d, config).await);
        let start = |name: &'static str, tokens: usize| {
            let router = router.clone();
            tokio::spawn(async move {
                let prompt = if token_ids {
                    json!(vec![42; tokens])
                } else {
                    json!("word ".repeat(tokens))
                };
                let req = single_turn(name, prompt);
                let response = router.route_completion(None, &req, Some("test")).await;
                let status = response.status();
                let body = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                assert!(
                    status.is_success(),
                    "{status}: {}",
                    String::from_utf8_lossy(&body)
                );
            })
        };
        let blocked_worker = if block_prefill { &p } else { &d };
        let first = start("holder", 8);
        wait_calls(blocked_worker, 1).await;
        let mut turns = vec![first];
        for (name, tokens) in [("long", 96), ("short", 12)] {
            let mut queued = start(name, tokens);
            assert!(tokio::time::timeout(Duration::from_millis(50), &mut queued)
                .await
                .is_err());
            turns.push(queued);
        }
        assert_eq!(blocked_worker.calls.lock().unwrap().len(), 1);
        gate.add_permits(3);
        for turn in turns {
            tokio::time::timeout(Duration::from_secs(2), turn)
                .await
                .unwrap()
                .unwrap();
        }
        let calls = blocked_worker.calls.lock().unwrap();
        let lengths = calls
            .iter()
            .map(|(_, req)| match &req["prompt"] {
                Value::Array(ids) => ids.len(),
                Value::String(text) => text.split_whitespace().count(),
                other => panic!("unexpected prompt: {other}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            lengths,
            if block_prefill {
                [8, 96, 12]
            } else {
                [8, 12, 96]
            },
            "block_prefill={block_prefill}, token_ids={token_ids}"
        );
    }
}

#[tokio::test]
async fn program_push_prefill_gates_decode_errors_and_cancels_decode_on_failure() {
    use axum::http::StatusCode;
    use std::time::Duration;
    for (fail_p, fail_d) in [(true, false), (false, true), (true, true)] {
        let p_gate = Arc::new(tokio::sync::Semaphore::new(1));
        let d_gate = Arc::new(tokio::sync::Semaphore::new(1));
        let p = mock_with_options(true, Some(p_gate.clone()), true, Some("test")).await;
        let d = controlled_mock(false, Some(d_gate.clone())).await;
        let router = Arc::new(router_with_dp(&p, &d, true, 1).await);
        let start = || {
            let router = router.clone();
            tokio::spawn(async move {
                let response = router
                    .route_completion(None, &request(true), Some("test"))
                    .await;
                let status = response.status();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                (status, body)
            })
        };
        // Prime push mode using the identity supplied by the first P.
        assert_eq!(start().await.unwrap().0, StatusCode::OK);
        let status = if fail_p {
            *p.next_error.lock().unwrap() = Some(StatusCode::UNPROCESSABLE_ENTITY);
            StatusCode::UNPROCESSABLE_ENTITY
        } else {
            StatusCode::BAD_GATEWAY
        };
        if fail_d {
            *d.next_error.lock().unwrap() = Some(StatusCode::BAD_GATEWAY);
        }
        let mut failing = start();
        wait_calls(&p, 2).await;
        wait_calls(&d, 2).await;
        let decode = &router.worker_registry().get_decode_workers()[0];
        assert_eq!(decode.load(), 1);
        if fail_d {
            d_gate.add_permits(1);
            assert!(
                tokio::time::timeout(Duration::from_millis(50), &mut failing)
                    .await
                    .is_err(),
                "Decode error must wait for Prefill's outcome"
            );
        }
        p_gate.add_permits(1);
        if fail_p {
            tokio::time::timeout(Duration::from_secs(2), async {
                while decode.load() != 0 {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("Prefill failure headers must cancel Decode before the error body arrives");
            assert!(!failing.is_finished(), "the error body is still pending");
            assert_eq!(router.worker_registry().get_prefill_workers()[0].load(), 1);
            p_gate.add_permits(1);
        }
        let (result, body) = tokio::time::timeout(Duration::from_secs(1), failing)
            .await
            .expect("the request must finish after Prefill resolves")
            .unwrap();
        assert_eq!(result, status);
        let error: Value = serde_json::from_slice(&body).unwrap();
        let phase = if fail_p { "prefill" } else { "decode" };
        assert!(error["error"]["message"].as_str().unwrap().contains(phase));
        assert_eq!(error["error"]["code"], status.as_u16().to_string());
        assert_eq!(
            String::from_utf8_lossy(&body).contains("stage failed"),
            fail_p
        );
        // The same Program can dispatch again using the only P slot.
        p_gate.add_permits(2);
        d_gate.add_permits(2);
        let next = tokio::time::timeout(Duration::from_secs(1), start())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(next.0, StatusCode::OK);
        assert_eq!(p.calls.lock().unwrap().len(), 3);
        assert_eq!(d.calls.lock().unwrap().len(), 3);
    }
}
