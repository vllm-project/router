#![cfg(all(feature = "cpu", feature = "ready"))]
//! HTTP handoff and cleanup with identity-checked Decode capacity.
use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::{stream, StreamExt};
use metrics_exporter_prometheus::PrometheusHandle;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use vllm_router_rs::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    routers::{RouterFactory, RouterTrait},
    server::AppContext,
};

#[derive(Default)]
struct Seen {
    dispatched: Mutex<HashMap<String, (String, Option<String>)>>,
    fail_stage: AtomicUsize,
    sequence: AtomicUsize,
    decode_running: AtomicUsize,
}
#[derive(Clone)]
struct Engine {
    name: String,
    url: String,
    seen: Arc<Seen>,
}

async fn capacity(State(engine): State<Engine>) -> Response {
    let stage = if engine.name.starts_with('p') {
        "prefill"
    } else {
        "decode"
    };
    let usage = if engine.name.ends_with('0') {
        "0.90"
    } else {
        "0.60"
    };
    let epoch = "boot-1";
    let name = &engine.name;
    let labels = format!(r#"engine="{name}",model_name="pressure-model""#);
    let running = if engine.name.starts_with('d') {
        engine.seen.decode_running.load(Ordering::SeqCst)
    } else {
        0
    };
    let queue = format!(
        "vllm:num_requests_running{{{labels}}} {running}\nvllm:num_requests_waiting{{{labels}}} 0\nvllm:num_requests_waiting_by_reason{{{labels},reason=\"capacity\"}} 0\n"
    );
    format!(
        "vllm:kv_cache_usage_perc{{engine=\"{name}\",model_name=\"pressure-model\"}} {usage}\n\
         router_kv_identity{{stage=\"{stage}\",endpoint=\"{url}\",dp_rank=\"aggregate\",engine_id=\"{name}\",instance_epoch=\"{epoch}\",layout_fingerprint=\"layout-1\",engine=\"{name}\",model_name=\"pressure-model\"}} 1\n{queue}",
        name=engine.name, url=engine.url,
    ).into_response()
}

async fn tokenize(Json(body): Json<Value>) -> Json<Value> {
    assert_eq!(body["model"], "pressure-model");
    Json(json!({"tokens": [1,2,3,4,5,6,7,8], "count":8, "max_model_len":4096}))
}

async fn generate(
    State(engine): State<Engine>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let id = headers["x-request-id"].to_str().unwrap().to_owned();
    let fail = engine.seen.fail_stage.load(Ordering::SeqCst);
    if engine.name.starts_with('p') {
        assert_eq!(body["stream"], false);
        assert!(engine
            .seen
            .dispatched
            .lock()
            .unwrap()
            .insert(id.clone(), (engine.name.clone(), None))
            .is_none());
        if fail == 1 {
            return StatusCode::BAD_GATEWAY.into_response();
        }
        return Json(json!({
            "id":id, "model":"pressure-model",
            "choices":[{"index":0,"text":"","finish_reason":"length"}],
            "kv_transfer_params":{"remote_engine_id":engine.name,"remote_block_ids":[[7]],
                "remote_host":"127.0.0.1","remote_port":5600,"tp_size":1,
                "do_remote_prefill":true,"do_remote_decode":false}
        }))
        .into_response();
    }
    {
        let mut records = engine.seen.dispatched.lock().unwrap();
        let (prefill, decode) = records.get_mut(&id).expect("D follows exactly one P");
        assert!(decode.replace(engine.name.clone()).is_none());
        assert_eq!(body["kv_transfer_params"]["remote_engine_id"], *prefill);
        assert_eq!(body["kv_transfer_params"]["remote_block_ids"], json!([[7]]));
    }
    if fail == 2 {
        return StatusCode::BAD_GATEWAY.into_response();
    }
    if body["stream"].as_bool() == Some(true) {
        let text = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({
                "id":id,"object":"text_completion","model":"pressure-model",
                "choices":[{"index":0,"text":"ok","finish_reason":"stop"}],
            })
        );
        (
            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
            Body::from(text),
        )
            .into_response()
    } else {
        Json(json!({"id":id,"model":"pressure-model",
            "choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}))
        .into_response()
    }
}

struct Fixture {
    router: Box<dyn RouterTrait>,
    seen: Arc<Seen>,
    context: Arc<AppContext>,
    server: tokio::task::JoinHandle<()>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}
impl Fixture {
    async fn new(p_mode: &str, d_mode: &str) -> Self {
        Self::with_decode_fit(p_mode, d_mode, None).await
    }

    async fn with_decode_fit(p_mode: &str, d_mode: &str, usable_blocks: Option<usize>) -> Self {
        let seen = Arc::new(Seen::default());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut app = Router::new();
        let mappings = |prefix: char| -> Vec<Value> {
            (0..2)
                .map(|index| {
                    let name = format!("{prefix}{index}");
                    json!({
                        "inference_endpoint":format!("{base}/{name}"),"dp_rank":null,
                        "metrics_url":format!("{base}/{name}/pressure-metrics"),
                        "usage":{"name":"vllm:kv_cache_usage_perc",
                            "labels":{"engine":name,"model_name":"pressure-model"}},
                        "identity":{"name":"router_kv_identity","labels":{"engine":name}},
                        "expected_engine_id":name,"expected_instance_epoch":"boot-1",
                        "expected_layout_fingerprint":"layout-1"
                    })
                })
                .collect()
        };
        let pressure = serde_json::from_value(json!({
            "prefill":{"mode":p_mode,"poll_interval_ms":10,"timeout_ms":300,
                "max_age_ms":2000,"max_skew_ms":2000,"mappings":mappings('p')},
            "decode":{"mode":d_mode,"poll_interval_ms":10,"timeout_ms":300,
                "queue_routing":usable_blocks.is_some(),
                "decode_fit":usable_blocks.map(|n| json!({"block_size":16,"usable_blocks":n,"max_sequences":32})),
                "max_age_ms":2000,"max_skew_ms":2000,"mappings":mappings('d')},
        }))
        .unwrap();
        for name in ["p0", "p1", "d0", "d1"] {
            let engine = Engine {
                name: name.to_owned(),
                url: format!("{base}/{name}"),
                seen: seen.clone(),
            };
            let backend = Router::new()
                .route("/health",get(||async{"ok"}))
                .route("/v1/models",get(||async{Json(json!({"data":[{"id":"pressure-model","parent":null}]}))}))
                .route("/get_server_info",get(move||async move{Json(json!({
                    "model_id":"pressure-model","instance_id":name,"block_size":16,
                    "vllm_config":{"model_config":{"model":"pressure-model","max_model_len":4096},
                        "cache_config":{"block_size":16},
                        "parallel_config":{"tensor_parallel_size":1,"data_parallel_size":1}}
                }))}))
                .route("/get_model_info",get(||async{Json(json!({"model_path":"pressure-model","is_generation":true}))}))
                .route("/kv_event_sources",get(||async{Json(json!({}))}))
                .route("/v1/completions/render",post(||async{StatusCode::NOT_FOUND}))
                .route("/tokenize",post(tokenize))
                // Legacy DP startup probing also reads /metrics. Count only
                // the explicitly mapped pressure source, including startup.
                .route("/metrics",get(||async{""}))
                .route("/pressure-metrics",get(capacity))
                .route("/v1/completions",post(generate))
                .with_state(engine);
            app = app.nest(&format!("/{name}"), backend);
        }
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        // All measured calls retain the warm baseline worker. A low-pressure
        // alternative can only be a proposal and must never receive dispatch.
        let policy = PolicyConfig::CacheAware {
            cache_threshold: 0.3,
            balance_abs_threshold: 100_000,
            balance_rel_threshold: 100.0,
            eviction_interval_secs: 3600,
            max_tree_size: 1 << 22,
        };
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(format!("{base}/p0"), None), (format!("{base}/p1"), None)],
                decode_urls: vec![format!("{base}/d0"), format!("{base}/d1")],
                prefill_policy: Some(policy.clone()),
                decode_policy: Some(policy.clone()),
                discovery_address: None,
            },
            policy,
            pd_pressure: Some(pressure),
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let context = Arc::new(AppContext::new(config, client, 64, None, vec![]).unwrap());
        let router = RouterFactory::create_router(&context).await.unwrap();
        // Establish the hot-prefix baseline explicitly. Current upstream chooses
        // random cold ties, so registration order cannot define the hot worker.
        for (stage, suffix, policy) in [
            (
                "prefill",
                "/p0",
                context.policy_registry.get_prefill_policy(),
            ),
            ("decode", "/d0", context.policy_registry.get_decode_policy()),
        ] {
            let worker = context
                .worker_registry
                .get_all()
                .into_iter()
                .find(|worker| worker.url().ends_with(suffix))
                .unwrap();
            let cache = policy
                .as_any()
                .downcast_ref::<vllm_router_rs::policies::CacheAwarePolicy>()
                .unwrap();
            assert_eq!(
                cache.select_worker_with_inputs(
                    &[worker],
                    vllm_router_rs::policies::KvRequestTokens::Shared(Some(&[
                        1, 2, 3, 4, 5, 6, 7, 8
                    ])),
                    Some("pressure-model"),
                    None,
                    None,
                    stage,
                ),
                Some(0)
            );
        }
        Self {
            router,
            seen,
            context,
            server,
        }
    }

    async fn request(&self, streaming: bool, expected: StatusCode) {
        let sequence = self.seen.sequence.fetch_add(1, Ordering::SeqCst);
        self.request_json(
            json!({"model":"pressure-model","prompt":"shared pressure prefix",
                "user":format!("request-{sequence}"),"stream":streaming,"max_tokens":8}),
            expected,
        )
        .await;
    }

    async fn request_json(&self, body: Value, expected: StatusCode) {
        let streaming = body["stream"].as_bool() == Some(true);
        let response = self
            .router
            .route_transparent(None, "/v1/completions", &Method::POST, body)
            .await;
        assert_eq!(response.status(), expected);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        if expected.is_success() {
            let text = std::str::from_utf8(&bytes).unwrap();
            assert!(text.contains("ok"), "{text}");
            if streaming {
                assert!(text.contains("[DONE]"));
            }
        }
    }
}

fn counter(handle: &PrometheusHandle, stage: &str, reason: Option<&str>) -> f64 {
    handle
        .render()
        .lines()
        .filter(|line| {
            line.starts_with("vllm_router_pd_pressure_decisions_total{")
                && line.contains(&format!("stage=\"{stage}\""))
                && reason.is_none_or(|r| line.contains(&format!("reason=\"{r}\"")))
        })
        .map(|line| {
            line.split_whitespace()
                .last()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        })
        .sum()
}

fn assert_no_pd_occupancy(handle: &PrometheusHandle) {
    let rendered = handle.render();
    for name in [
        "vllm_router_pd_prefill_occupancy",
        "vllm_router_pd_pending_decode_requests",
        "vllm_router_pd_active_decode_requests",
    ] {
        let values: Vec<f64> = rendered
            .lines()
            .filter(|line| line.starts_with(&format!("{name}{{")))
            .map(|line| line.split_whitespace().last().unwrap().parse().unwrap())
            .collect();
        assert!(!values.is_empty(), "missing {name}");
        assert!(
            values.iter().all(|value| *value == 0.0),
            "{name}: {values:?}"
        );
    }
}

#[tokio::test]
async fn http_pd_request_sized_decode_fit_preserves_or_changes_actual_dispatch() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    // The two engines expose the same request counts. Nine tokens require one
    // 16-token block. At 90% usage the original has zero or two free blocks.
    for (blocks, mode, reason, expected_d) in [
        (4, "shadow", "would_override", "d0"),
        (4, "on", "override", "d1"),
        (20, "on", "original_fits", "d0"),
    ] {
        let fixture = Fixture::with_decode_fit("off", mode, Some(blocks)).await;
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                fixture.seen.dispatched.lock().unwrap().clear();
                let before = counter(&handle, "decode", Some(reason));
                fixture.request(false, StatusCode::OK).await;
                if counter(&handle, "decode", Some(reason)) > before {
                    let dispatched = fixture.seen.dispatched.lock().unwrap();
                    assert_eq!(dispatched.len(), 1);
                    let (p, d) = dispatched.values().next().unwrap();
                    assert_eq!(p, "p0");
                    assert_eq!(d.as_deref(), Some(expected_d));
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("timed out waiting for an identity-checked decode fit decision");
        assert_no_pd_occupancy(&handle);
    }
}

#[tokio::test]
async fn http_pd_decode_fit_falls_back_for_multiple_sequences_with_one_slot_left() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    let fixture = Fixture::with_decode_fit("off", "on", Some(4)).await;
    fixture.seen.decode_running.store(31, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            fixture.seen.dispatched.lock().unwrap().clear();
            let before = counter(&handle, "decode", Some("unsupported_sequence_count"));
            fixture
                .request_json(
                    json!({
                        "model":"pressure-model",
                        "prompt":"shared pressure prefix",
                        "n":2,
                        "stream":false,
                        "max_tokens":8
                    }),
                    StatusCode::OK,
                )
                .await;
            if counter(&handle, "decode", Some("unsupported_sequence_count")) > before {
                let dispatched = fixture.seen.dispatched.lock().unwrap();
                let (prefill, decode) = dispatched.values().next().unwrap();
                assert_eq!(prefill, "p0");
                assert_eq!(decode.as_deref(), Some("d0"));
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("timed out waiting for the conservative multi-sequence fallback");
    assert_no_pd_occupancy(&handle);
}

#[tokio::test]
async fn http_pd_on_dispatches_actual_pair_and_cleans_up_failures() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    for (p, d) in [("on", "off"), ("off", "on"), ("on", "on")] {
        let fixture = Fixture::new(p, d).await;
        let expected_p = if p == "on" { "p1" } else { "p0" };
        let expected_d = if d == "on" { "d1" } else { "d0" };
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                fixture.seen.dispatched.lock().unwrap().clear();
                fixture.request(false, StatusCode::OK).await;
                if fixture
                    .seen
                    .dispatched
                    .lock()
                    .unwrap()
                    .values()
                    .all(|(p, d)| p == expected_p && d.as_deref() == Some(expected_d))
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("on never dispatched to the valid low-pressure worker");
        fixture.seen.dispatched.lock().unwrap().clear();
        stream::iter(0..4)
            .map(|i| fixture.request(i % 2 == 0, StatusCode::OK))
            .buffer_unordered(2)
            .collect::<Vec<_>>()
            .await;
        {
            let records = fixture.seen.dispatched.lock().unwrap();
            assert_eq!(records.len(), 4);
            assert!(records
                .values()
                .all(|(p, d)| p == expected_p && d.as_deref() == Some(expected_d)));
        }
        for (stage, mode) in [("prefill", p), ("decode", d)] {
            if mode == "on" {
                assert!(counter(&handle, stage, Some("override")) > 0.0);
            }
        }
        assert_no_pd_occupancy(&handle);
        for failure in [1, 2] {
            fixture.seen.fail_stage.store(failure, Ordering::SeqCst);
            fixture
                .request(
                    false,
                    if failure == 1 {
                        StatusCode::INTERNAL_SERVER_ERROR
                    } else {
                        StatusCode::BAD_GATEWAY
                    },
                )
                .await;
            assert!(fixture
                .context
                .worker_registry
                .get_all()
                .iter()
                .all(|w| w.load() == 0));
            assert_no_pd_occupancy(&handle);
            fixture.seen.fail_stage.store(0, Ordering::SeqCst);
        }
        // Drop a successful streaming body before consuming it: the actual
        // selected pair, including D's pending/active state, must be released.
        let response = fixture.router.route_transparent(None, "/v1/completions", &Method::POST,
            json!({"model":"pressure-model","prompt":"shared pressure prefix","stream":true,"max_tokens":8})).await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);
        assert_no_pd_occupancy(&handle);
    }
}
