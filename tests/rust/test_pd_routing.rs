#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;
#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod test_pd_routing {
    use axum::http::{Method, StatusCode};
    use metrics_exporter_prometheus::PrometheusBuilder;
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use vllm_router_rs::config::{
        CircuitBreakerConfig, ConnectionMode, PolicyConfig, RetryConfig, RouterConfig, RoutingMode,
    };
    use vllm_router_rs::routers::http::vllm_pd_router::PdPrefillBypassPolicy;
    use vllm_router_rs::routers::{RouterFactory, RouterTrait};

    async fn mock_pd_router(
        decode: axum::routing::MethodRouter,
    ) -> (
        Box<dyn vllm_router_rs::routers::RouterTrait>,
        tokio::task::JoinHandle<()>,
    ) {
        mock_pd_router_with_mode(decode, false).await
    }

    async fn mock_pd_router_with_mode(
        decode: axum::routing::MethodRouter,
        push: bool,
    ) -> (
        Box<dyn vllm_router_rs::routers::RouterTrait>,
        tokio::task::JoinHandle<()>,
    ) {
        use axum::{extract::State, http::Uri, routing::get, routing::post, Json, Router};
        use serde_json::json;
        use std::sync::Arc;

        async fn prefill(State(push): State<bool>, uri: Uri) -> Json<serde_json::Value> {
            let usage = if uri.path().ends_with("/responses") {
                json!({"input_tokens": 70, "output_tokens": 1, "total_tokens": 71, "input_tokens_details": {"cached_tokens": 4}})
            } else {
                json!({"prompt_tokens": 70, "completion_tokens": 1, "total_tokens": 71, "prompt_tokens_details": {"cached_tokens": 4}})
            };
            let mut response = json!({
                "kv_transfer_params": {
                    "remote_engine_id": "P",
                    "do_remote_prefill": true,
                },
                "usage": usage,
            });
            if push {
                response["kv_transfer_params"]["remote_host"] = json!("127.0.0.1");
                response["kv_transfer_params"]["remote_port"] = json!(9100);
                response["kv_transfer_params"]["transfer_mode"] = json!("push");
            }
            Json(response)
        }
        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill))
            .route("/p/v1/completions", post(prefill))
            .route("/p/v1/responses", post(prefill))
            .with_state(push)
            .route("/d/v1/chat/completions", decode.clone())
            .route("/d/v1/responses", decode.clone())
            .route("/d/v1/completions", decode);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(format!("{base}/p"), None)],
                decode_urls: vec![format!("{base}/d")],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::Random,
            kv_connector: vllm_router_rs::config::KvConnector::Nixl,
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        let context = Arc::new(
            vllm_router_rs::server::AppContext::new(config, client, 64, None, vec![]).unwrap(),
        );
        let router = RouterFactory::create_router(&context).await.unwrap();
        (router, server)
    }

    #[derive(PartialEq, Eq)]
    enum Pool {
        Static,
        Discovery,
        Affinity,
        BusyPrefill { chunked: bool },
        Startup,
        NoCapability,
        StaticLayout,
    }

    #[derive(Default)]
    struct BypassWorkers {
        calls: Mutex<Vec<&'static str>>,
        request_id: Mutex<String>,
        layout: Mutex<Value>,
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
        limit: usize,
    }

    fn direct_body() -> Value {
        json!({
            "choices": [{"text": "answer"}],
            "usage": {"prompt_tokens": 33, "prompt_tokens_details": {"cached_tokens": 32}},
        })
    }

    async fn mock_completion(
        axum::extract::State(workers): axum::extract::State<Arc<BypassWorkers>>,
        axum::extract::Path(worker): axum::extract::Path<String>,
        headers: axum::http::HeaderMap,
        axum::Json(body): axum::Json<Value>,
    ) -> axum::response::Response {
        use axum::{body::Body, response::IntoResponse, Json};

        let record = |call| workers.calls.lock().unwrap().push(call);
        let user = body["user"].as_str().unwrap_or_default();
        let mut handoff = json!({"do_remote_prefill": true, "remote_engine_id": "P"});
        if worker == "p" {
            record("P");
            if user == "probe" {
                *workers.request_id.lock().unwrap() =
                    headers["x-request-id"].to_str().unwrap().into();
            }
            if user == "hold" {
                workers.entered.notify_one();
                workers.release.notified().await;
            }
            if user == "push" {
                handoff["transfer_mode"] = json!("push");
                handoff["remote_host"] = json!("127.0.0.1");
                handoff["remote_port"] = json!(9100);
            }
            return Json(json!({"kv_transfer_params": handoff})).into_response();
        }
        if body["kv_transfer_params"]["remote_request_id"].is_string() {
            record("push");
            return Json(direct_body()).into_response();
        }
        if body["kv_transfer_params"] == handoff {
            record(if worker == "bound" { "bound" } else { "D" });
            return Json(direct_body()).into_response();
        }
        assert_eq!(worker, "d");
        assert_eq!(
            body["kv_transfer_params"],
            json!({
                "do_remote_prefill": false, "do_remote_decode": false,
                "max_local_prefill_tokens": workers.limit,
            })
        );
        record("local");
        match user {
            "tagged" => (
                StatusCode::UNPROCESSABLE_ENTITY,
                [("x-vllm-error-code", "local_prefill_limit_exceeded")],
            )
                .into_response(),
            "untagged" => StatusCode::UNPROCESSABLE_ENTITY.into_response(),
            "timeout" => std::future::pending().await,
            "live" if body["stream"] == true => {
                ([("content-type", "text/event-stream")], "data: [DONE]\n\n").into_response()
            }
            "live" => axum::response::Response::builder()
                .header("content-length", 65 * 1024 * 1024)
                .body(Body::from_stream(futures_util::stream::pending::<
                    std::io::Result<axum::body::Bytes>,
                >()))
                .unwrap(),
            _ => Json(direct_body()).into_response(),
        }
    }

    struct HttpBypassFixture {
        router: Arc<dyn RouterTrait>,
        context: Arc<vllm_router_rs::server::AppContext>,
        workers: Arc<BypassWorkers>,
        server: tokio::task::JoinHandle<()>,
        _publisher: crate::kv_fixture::KvPublisher,
        registration: Option<(zmq::Socket, String)>,
    }

    impl Drop for HttpBypassFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    impl HttpBypassFixture {
        fn take_calls(&self) -> Vec<&'static str> {
            std::mem::take(&mut *self.workers.calls.lock().unwrap())
        }

        async fn route(&self, request: Value) -> axum::response::Response {
            let path = if request.get("messages").is_some() {
                "/v1/chat/completions"
            } else {
                "/v1/completions"
            };
            let response = self
                .router
                .route_transparent(None, path, &Method::POST, request)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            response
        }

        // Both capacity probes and discovery registrations arrive asynchronously.
        async fn wait_for_warm_route(&self, expected: &[&str]) {
            loop {
                self.route(completion("warm")).await;
                let calls = self.take_calls();
                if calls == expected {
                    return;
                }
                assert!(
                    matches!(calls.as_slice(), ["P", "D"] | ["local"]),
                    "{calls:?}"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        // A forced split exposes the registered ZMQ addresses in P's request ID.
        async fn wait_for_registration(&self, endpoint: &str) {
            loop {
                let mut probe = completion("probe");
                probe["n"] = json!(2);
                self.route(probe).await;
                assert_eq!(self.take_calls(), ["P", "D"]);
                if self.workers.request_id.lock().unwrap().contains(endpoint) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }

    fn completion(user: &str) -> Value {
        json!({"model":"mock-model", "prompt": (0..33).collect::<Vec<_>>(), "user": user, "max_tokens":8})
    }

    fn warm_chat() -> Value {
        json!({"model":"mock-model", "messages":[{"role":"user","content":"warm"}]})
    }

    fn register(dealer: &zmq::Socket, role: &str, address: &str, endpoint: &str) {
        let address = address.trim_start_matches("http://");
        let registration = json!({"type":role, "http_address":address, "zmq_address":endpoint});
        dealer
            .send(rmp_serde::to_vec_named(&registration).unwrap(), 0)
            .unwrap();
    }

    async fn mock_http_bypass(pool: Pool) -> HttpBypassFixture {
        use crate::kv_fixture::{KvPublisher, TOPIC};
        use axum::{
            extract::State,
            routing::{get, post},
            Json, Router,
        };
        use vllm_router_rs::routers::http::vllm_pd_router::{PdPrefillBypassConfig, VllmPDRouter};
        use vllm_router_rs::server::AppContext;

        let busy = matches!(pool, Pool::BusyPrefill { .. });
        let chunked = matches!(pool, Pool::BusyPrefill { chunked: true });
        let startup = pool == Pool::Startup;
        let affinity = pool == Pool::Affinity;
        let publisher = KvPublisher::bind();
        let mut layout = json!(publisher.layout("mock-model", 16));
        if pool != Pool::NoCapability {
            layout["nixl_pull_local_prefill"] = json!(true);
        }
        let manual = (pool == Pool::StaticLayout).then(|| layout.clone());
        let workers = Arc::new(BypassWorkers {
            limit: match pool {
                Pool::BusyPrefill { .. } => 32,
                Pool::Startup => 50,
                _ => 23,
            },
            layout: Mutex::new(layout),
            ..Default::default()
        });
        let sources = json!({"0": {
            "publisher": "zmq", "endpoint": publisher.endpoint, "replay_endpoint": publisher.replay_endpoint,
            "topic": TOPIC, "enable_kv_cache_events": true,
        }});
        let app = Router::new()
            .route("/{worker}/health", get(|| async { "ok" }))
            .route(
                "/p/get_server_info",
                get(move || async move {
                    // A valid but oversized budget would prevent the 33-token load from bypassing.
                    let mut body = br#"{"max_batched_tokens":4096}"#.to_vec();
                    body.resize(1024 * 1024 + 1, b' ');
                    if chunked {
                        let chunk = Ok::<_, std::io::Error>(body);
                        axum::body::Body::from_stream(futures_util::stream::iter([chunk]))
                    } else {
                        axum::body::Body::from(body)
                    }
                }),
            )
            .route(
                "/{worker}/server_info",
                get(|| async {
                    Json(json!({"vllm_config": {
                        "model_config": {"model": "mock-model"},
                        "cache_config": {"block_size": 16},
                        "scheduler_config": {"max_num_batched_tokens": 32},
                    }}))
                }),
            )
            .route("/{worker}/v1/completions", post(mock_completion))
            .route("/{worker}/v1/chat/completions", post(mock_completion))
            .route(
                "/d/start_profile",
                post(|State(w): State<Arc<BypassWorkers>>| async move {
                    w.calls.lock().unwrap().push("start");
                }),
            )
            .route(
                "/d/stop_profile",
                post(|State(w): State<Arc<BypassWorkers>>| async move {
                    w.calls.lock().unwrap().push("stop");
                }),
            )
            .route(
                "/d/v1/chat/completions/render",
                post(|State(workers): State<Arc<BypassWorkers>>| async move {
                    workers.calls.lock().unwrap().push("render");
                    Json(json!({"token_ids": (0..33).collect::<Vec<_>>()}))
                }),
            )
            .route(
                "/d/v1/completions/render",
                post(|| async { Json(json!([{"token_ids": (0..33).collect::<Vec<_>>()}])) }),
            )
            .route(
                "/d/kv_event_sources",
                get(move || async move { Json(sources) }),
            )
            .route(
                "/d/kv_routing_capabilities",
                get(|State(workers): State<Arc<BypassWorkers>>| async move {
                    Json(workers.layout.lock().unwrap().clone())
                }),
            )
            .route(
                "/d/v1/models",
                get(|| async { Json(json!({"data": [{"id": "mock-model"}]})) }),
            )
            .with_state(workers.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let discovery_address = (pool == Pool::Discovery)
            .then(|| format!("127.0.0.1:{}", portpicker::pick_unused_port().unwrap()));
        let prefill = format!("{base}/p");
        let decode = format!("{base}/d");
        let (prefill_urls, mut decode_urls) = if discovery_address.is_some() {
            (vec![], vec![])
        } else {
            (vec![(prefill.clone(), None)], vec![decode.clone()])
        };
        if affinity {
            decode_urls.push(format!("{base}/bound"));
        }
        let mut config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(serde_json::from_value(json!({"type": "kv_aware"})).unwrap()),
                discovery_address: discovery_address.clone(),
            },
            kv_aware_session_affinity_ttl_secs: affinity.then_some(60),
            enable_profiling: startup,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        if let Some(layout) = manual {
            config.pd_kv_event_sources.insert(
                decode.clone(),
                serde_json::from_value(json!({"endpoints": [], "hybrid": layout})).unwrap(),
            );
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(if busy { 10 } else { 2 }))
            .build()
            .unwrap();
        let context = Arc::new(AppContext::new(config, client, 1, None, vec![]).unwrap());
        let router = RouterFactory::create_router(&context).await.unwrap();
        let policy = if busy {
            PdPrefillBypassPolicy::BusyPrefill
        } else {
            PdPrefillBypassPolicy::ShortSuffix
        };
        let pd = router.as_any().downcast_ref::<VllmPDRouter>().unwrap();
        let bypass = PdPrefillBypassConfig {
            policy: (!startup).then_some(policy),
            p_busy_token_ratio: busy.then_some(0.8),
            ..Default::default()
        };
        let configure = || pd.configure_prefill_bypass(&context.router_config, bypass);
        if busy {
            let result = std::thread::scope(|s| s.spawn(configure).join().unwrap());
            assert!(result.unwrap_err().contains("Tokio runtime"));
        }
        configure().unwrap();
        if !startup {
            assert!(configure().is_err());
        }
        let registration = discovery_address.map(|address| {
            let dealer = zmq::Context::new().socket(zmq::DEALER).unwrap();
            dealer.set_linger(0).unwrap();
            dealer.connect(&format!("tcp://{address}")).unwrap();
            register(&dealer, "P", &prefill, "tcp://P:1");
            register(&dealer, "D", &decode, "tcp://D:1");
            (dealer, decode)
        });
        let cached = if startup { 2960 } else { 32 };
        publisher
            .restore(&(0..cached).collect::<Vec<_>>(), 16)
            .await;
        HttpBypassFixture {
            router: Arc::from(router),
            context,
            workers,
            server,
            _publisher: publisher,
            registration,
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_validates_before_install_and_profiles_decode() {
        use vllm_router_rs::config::{EpdConfig, KvConnector};
        use vllm_router_rs::routers::http::vllm_pd_router::{PdPrefillBypassConfig, VllmPDRouter};
        use PdPrefillBypassPolicy::*;

        let f = mock_http_bypass(Pool::Startup).await;
        let pd = f.router.as_any().downcast_ref::<VllmPDRouter>().unwrap();
        let router = &f.context.router_config;
        let valid = PdPrefillBypassConfig {
            policy: Some(ShortSuffix),
            max_ratio: 0.017,
            ..Default::default()
        };
        let rejects = |change: fn(&mut RouterConfig)| {
            let mut invalid = router.clone();
            change(&mut invalid);
            assert!(pd.configure_prefill_bypass(&invalid, valid).is_err());
        };
        rejects(|r| r.enable_igw = true);
        rejects(|r| {
            r.mode = RoutingMode::Regular {
                worker_urls: vec![],
            }
        });
        rejects(|r| r.kv_connector = KvConnector::Mooncake);
        rejects(|r| {
            r.epd = Some(EpdConfig {
                encoder_urls: vec![],
                consumer_zmq_addrs: Default::default(),
            })
        });
        rejects(|r| {
            if let RoutingMode::VllmPrefillDecode { decode_policy, .. } = &mut r.mode {
                *decode_policy = Some(PolicyConfig::RoundRobin);
            }
        });
        for (policy, max_tokens, max_ratio, p_busy_token_ratio) in [
            (ShortSuffix, 1, 0.7, None),
            (ShortSuffix, 2, 0.0, None),
            (ShortSuffixOrBusyPrefill, 2, 0.7, None),
            (BusyPrefill, 2, 0.7, None),
            (BusyPrefill, 2, 0.7, Some(-0.1)),
            (BusyPrefill, 2, 0.7, Some(f64::INFINITY)),
        ] {
            let invalid = PdPrefillBypassConfig {
                policy: Some(policy),
                max_tokens,
                max_ratio,
                p_busy_token_ratio,
            };
            assert!(pd.configure_prefill_bypass(router, invalid).is_err());
        }
        pd.configure_prefill_bypass(router, valid).unwrap();
        // 0.017 * 3000 rounds above 51. D has 2960 warm tokens and must receive a limit of 50.
        f.route(json!({"model":"mock-model", "prompt":(0..3000).collect::<Vec<_>>()}))
            .await;
        assert_eq!(f.take_calls(), ["start", "local", "stop"]);
    }

    #[tokio::test]
    async fn http_pd_bypass_skips_unsupported_options() {
        let f = mock_http_bypass(Pool::Static).await;
        let mut chat = warm_chat();
        chat["messages"][0]["content"] = json!([]);
        f.route(chat).await;
        assert_eq!(f.take_calls(), ["P", "D"]);
        for (field, value) in [
            ("n", json!(2)),
            ("extra_body", json!({"sampling_params":{"n":2}})),
            ("logprobs", json!(0)),
            ("echo", json!(true)),
            ("suffix", json!("tail")),
            ("truncate_prompt_tokens", json!(1)),
        ] {
            let mut request = completion("warm");
            request[field] = value;
            f.route(request).await;
            assert_eq!(f.take_calls(), ["P", "D"], "{field}");
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_requires_worker_capability() {
        for pool in [Pool::NoCapability, Pool::StaticLayout] {
            let f = mock_http_bypass(pool).await;
            let recorder = PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            f.route(completion("warm")).await;
            assert_eq!(f.take_calls(), ["P", "D"]);
            assert!(recorder.handle().render().contains(
                r#"vllm_router_pd_prefill_bypass_skipped_total{reason="unverified_kv"} 1"#
            ));
        }

        let f = mock_http_bypass(Pool::Static).await;
        f.route(completion("warm")).await;
        assert_eq!(f.take_calls(), ["local"]);
        for (enabled, expected) in [(false, &["P", "D"][..]), (true, &["local"][..])] {
            f.workers.layout.lock().unwrap()["nixl_pull_local_prefill"] = json!(enabled);
            tokio::time::timeout(Duration::from_secs(4), f.wait_for_warm_route(expected))
                .await
                .expect("a capability change should preserve the warm KV subscription");
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_preserves_another_decode_binding() {
        let f = mock_http_bypass(Pool::Affinity).await;
        let warm = &f.context.worker_registry.get_decode_workers()[0];
        // Bind A on /bound. Once /d returns, only a new session may bypass there.
        for (available, session) in [(false, "A"), (true, "A"), (true, "B")] {
            warm.set_healthy(available);
            f.route(json!({"model":"mock-model", "prompt":"warm text", "session_id":session}))
                .await;
        }
        assert_eq!(f.take_calls(), ["P", "bound", "P", "bound", "local"]);
    }

    #[tokio::test]
    async fn http_pd_bypass_uses_reported_capacity_with_non_kv_prefill() {
        for chunked in [false, true] {
            let f = mock_http_bypass(Pool::BusyPrefill { chunked }).await;
            let recorder = PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            // The held Prefill charges 33 tokens against the P worker's 32-token budget.
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(f.route(completion("hold")), async {
                    f.workers.entered.notified().await;
                    assert_eq!(f.take_calls(), ["P"]);
                    f.wait_for_warm_route(&["local"]).await;
                    // A same-address replacement must not inherit the previous P's capacity.
                    let registry = &f.context.worker_registry;
                    let p = &registry.get_prefill_workers()[0];
                    registry.register(Arc::new(vllm_router_rs::core::BasicWorker::new(
                        p.url().to_owned(),
                        p.worker_type(),
                    )));
                    f.route(completion("warm")).await;
                    assert_eq!(f.take_calls(), ["P", "D"]);
                    f.workers.release.notify_one();
                });
            })
            .await
            .unwrap();
            assert_eq!(f.take_calls(), ["D"]);
            let metrics = recorder.handle().render();
            assert!(
                metrics.lines().any(|line| line
                    .strip_prefix(
                        r#"vllm_router_pd_prefill_capacity_checks_total{available="true"} "#
                    )
                    .is_some_and(|v| v.parse::<u64>().unwrap() > 0)),
                "{metrics}"
            );
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_routes_chat_and_retries_refusals_through_discovery() {
        let f = mock_http_bypass(Pool::Discovery).await;
        let (dealer, address) = f.registration.as_ref().unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            f.wait_for_warm_route(&["local"]).await;
            // P's new endpoint marks when the preceding D heartbeat has been processed.
            register(dealer, "D", address, "tcp://D:1");
            register(dealer, "P", &address.replace("/d", "/p"), "tcp://P:2");
            f.wait_for_registration("tcp://P:2").await;
        })
        .await
        .unwrap();
        f.route(warm_chat()).await;
        assert_eq!(f.take_calls(), ["render", "local"]);
        f.route(completion("tagged")).await;
        assert_eq!(f.take_calls(), ["local", "P", "D"]);

        // Same HTTP address, new ZMQ endpoint. The replacement has not replayed any KV.
        register(dealer, "D", address, "tcp://D:2");
        tokio::time::timeout(Duration::from_secs(2), f.wait_for_registration("tcp://D:2"))
            .await
            .unwrap();
        f.route(completion("warm")).await;
        assert_eq!(
            f.take_calls(),
            ["P", "D"],
            "replacement inherited the previous Decode's KV"
        );
    }

    #[tokio::test]
    async fn http_pd_bypass_only_redispatches_after_tagged_refusal() {
        use crate::common::{http::post, test_app::create_test_app_with_context};
        use tower::ServiceExt;

        let f = mock_http_bypass(Pool::Static).await;
        let decode = &f.context.worker_registry.get_decode_workers()[0];
        // The API has a single ingress slot. A retry must stay in that request.
        let app = create_test_app_with_context(
            f.router.clone(),
            f.context.clone(),
            &f.context.router_config,
        );
        for (user, status, outcome, attempts) in [
            ("tagged", StatusCode::OK, "refused", 2),
            ("untagged", StatusCode::UNPROCESSABLE_ENTITY, "failed", 1),
            ("timeout", StatusCode::GATEWAY_TIMEOUT, "failed", 0),
            ("warm", StatusCode::OK, "accepted", 1),
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let request = post("/v1/completions", completion(user).to_string());
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), status);
            if user == "tagged" {
                assert_eq!(f.take_calls(), ["local", "P", "D"]);
            } else {
                assert_eq!(f.take_calls(), ["local"]);
                assert_eq!(decode.load(), 0, "release Decode before the client reads");
            }
            let metrics = recorder.handle().render();
            if attempts != 0 {
                assert!(
                    metrics.contains(&format!(
                        r#"vllm_router_pd_decode_requests_total{{worker="{}"}} {attempts}"#,
                        decode.base_url()
                    )),
                    "{metrics}"
                );
            }
            assert!(
                metrics.contains(&format!(
                    r#"vllm_router_pd_prefill_bypass_total{{result="{outcome}"}} 1"#
                )),
                "{metrics}"
            );
            assert!(
                metrics.contains(r#"vllm_router_pd_requests_total{route="/v1/completions"} 1"#),
                "{metrics}"
            );
            if user == "warm" {
                let body = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                assert_eq!(
                    serde_json::from_slice::<Value>(&body).unwrap(),
                    direct_body()
                );
            }
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_stays_split_until_decode_body_ends() {
        let f = mock_http_bypass(Pool::Static).await;
        let decode = &f.context.worker_registry.get_decode_workers()[0];
        for streaming in [true, false] {
            let mut request = completion("live");
            request["stream"] = json!(streaming);
            let live = f.route(request).await;
            assert!(!live.headers().contains_key("content-length"));
            assert_eq!(decode.load(), 1, "the live body still holds Decode");
            f.route(warm_chat()).await;
            assert_eq!(f.take_calls(), ["local", "P", "D"]);
            assert_eq!(decode.load(), 1);
            if streaming {
                assert_eq!(
                    axum::body::to_bytes(live.into_body(), 4096).await.unwrap(),
                    b"data: [DONE]\n\n".as_slice()
                );
            } else {
                drop(live);
            }
            assert_eq!(decode.load(), 0, "ending the body releases Decode");
            f.route(warm_chat()).await;
            assert_eq!(f.take_calls(), ["render", "local"]);
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_skips_render_after_learning_nixl_push() {
        let f = mock_http_bypass(Pool::Static).await;
        f.route(json!({"model":"mock-model", "prompt":[1], "user":"push"}))
            .await;
        assert_eq!(f.take_calls(), ["P", "push"]);
        f.route(warm_chat()).await;
        let mut calls = f.take_calls();
        calls.sort_unstable(); // P and D run concurrently once the identity is known.
        assert_eq!(calls, ["P", "push"]);
    }

    #[tokio::test]
    async fn test_pd_usage_through_sequential_and_nixl_push_router() {
        use axum::{
            http::{Method, StatusCode, Uri},
            response::IntoResponse,
            routing::post,
            Json,
        };
        use serde_json::{json, Value};

        async fn decode(uri: Uri, Json(body): Json<Value>) -> axum::response::Response {
            let responses = uri.path().ends_with("/responses");
            let usage = if responses {
                json!({"input_tokens": 999, "output_tokens": 8, "total_tokens": 1007,
                       "output_tokens_details": {"reasoning_tokens": 2}})
            } else {
                json!({"prompt_tokens": 999, "completion_tokens": 8, "total_tokens": 1007,
                       "prompt_tokens_details": {"cached_tokens": 99, "audio_tokens": 2}})
            };
            if body["stream"] == true {
                let delta = if responses {
                    json!({"type": "response.output_text.delta", "delta": "answer"})
                } else {
                    json!({"choices": [{"index": 0, "text": "answer"}], "usage": null})
                };
                let final_usage = if responses {
                    json!({"type": "response.completed", "response": {"usage": usage}})
                } else {
                    json!({"choices": [], "usage": usage})
                };
                return (
                    [("content-type", "text/event-stream")],
                    format!("data: {delta}\n\ndata: {final_usage}\n\ndata: [DONE]\n\n"),
                )
                    .into_response();
            }
            Json(json!({"choices": [{"text": "answer"}], "usage": usage})).into_response()
        }

        for push in [false, true] {
            let (router, server) = mock_pd_router_with_mode(post(decode), push).await;
            // The first NIXL push request learns the identity. The second and
            // all subsequent requests exercise concurrent P/D dispatch.
            for _ in 0..2 {
                for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
                    for streaming in [false, true] {
                        let mut request =
                            json!({"model": "test", "stream": streaming, "max_tokens": 8});
                        match path {
                            "/v1/chat/completions" => {
                                request["messages"] = json!([{"role": "user", "content": "hello"}])
                            }
                            "/v1/responses" => {
                                request["input"] = json!("hello");
                                request["max_output_tokens"] = json!(8);
                            }
                            _ => request["prompt"] = json!("hello"),
                        }
                        if streaming && path != "/v1/responses" {
                            request["stream_options"] = json!({"include_usage": true});
                        }
                        let response = router
                            .route_transparent(None, path, &Method::POST, request)
                            .await;
                        assert_eq!(response.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(response.into_body(), 4096)
                            .await
                            .unwrap();
                        let result: Value = if streaming {
                            let text = std::str::from_utf8(&bytes).unwrap();
                            assert!(text.ends_with("data: [DONE]\n\n"));
                            let frames: Vec<Value> = text
                                .split("\n\n")
                                .filter_map(|frame| frame.strip_prefix("data: "))
                                .filter(|data| *data != "[DONE]")
                                .map(|data| serde_json::from_str(data).unwrap())
                                .collect();
                            assert_eq!(frames.len(), 2);
                            assert!(frames[0].get("usage").is_none_or(Value::is_null));
                            frames.into_iter().last().unwrap()
                        } else {
                            serde_json::from_slice(&bytes).unwrap()
                        };
                        let usage = if streaming && path == "/v1/responses" {
                            assert!(result.get("usage").is_none());
                            &result["response"]["usage"]
                        } else {
                            &result["usage"]
                        };
                        let expected = if path == "/v1/responses" {
                            json!({"input_tokens": 70, "output_tokens": 8, "total_tokens": 78,
                                   "output_tokens_details": {"reasoning_tokens": 2},
                                   "input_tokens_details": {"cached_tokens": 4}})
                        } else {
                            json!({"prompt_tokens": 70, "completion_tokens": 8, "total_tokens": 78,
                                   "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 2}})
                        };
                        assert_eq!(
                            usage, &expected,
                            "path={path}, streaming={streaming}, push={push}"
                        );
                    }
                }
            }
            server.abort();
        }
    }

    #[tokio::test]
    async fn test_pd_decode_429_passthrough_through_router() {
        use axum::{http::Method, http::StatusCode, routing::post};
        use serde_json::json;

        let (router, server) = mock_pd_router(post(|| async {
            (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "7"), ("content-type", "text/plain")],
                "decode is overloaded\n",
            )
        }))
        .await;
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            for streaming in [false, true] {
                // A text error must bypass successful-response JSON/logprobs handling.
                let mut request = json!({
                    "model": "test",
                    "stream": streaming,
                    "max_tokens": 1,
                    "logprobs": if path == "/v1/chat/completions" { json!(true) } else { json!(1) },
                });
                if path == "/v1/chat/completions" {
                    request["messages"] = json!([{"role": "user", "content": "hello"}]);
                } else if path == "/v1/responses" {
                    request["input"] = json!("hello");
                } else {
                    request["prompt"] = json!("hello");
                }
                let response = router
                    .route_transparent(None, path, &Method::POST, request)
                    .await;
                assert_eq!(
                    response.status(),
                    StatusCode::TOO_MANY_REQUESTS,
                    "path={path}, streaming={streaming}",
                );
                assert_eq!(response.headers()["retry-after"], "7");
                assert_eq!(response.headers()["content-type"], "text/plain");
                let bytes = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                assert_eq!(bytes.as_ref(), b"decode is overloaded\n");
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn test_epd_handoff_preserves_metadata_and_isolates_ec_handles() {
        use axum::{
            extract::State,
            http::StatusCode,
            response::IntoResponse,
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::{Arc, Mutex};
        use vllm_router_rs::config::{ConfigValidator, EpdConfig};

        type Seen = Arc<Mutex<Vec<(String, Value)>>>;
        async fn encode(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("E".into(), body.clone()));
            if body["model"] == "encoder-fail" {
                return (StatusCode::SERVICE_UNAVAILABLE, "injected encoder error").into_response();
            }
            let hash = body["messages"][0]["content"][0]["uuid"].as_str().unwrap();
            Json(json!({
                "ec_transfer_params": {
                    (format!("engine-{hash}")): {
                        "metadata": {"image_grid_thw": [[1, 2, 3]]},
                        "peer_host": "encoder",
                        "peer_port": 4321,
                        "size_bytes": 128,
                    },
                },
            }))
            .into_response()
        }
        async fn prefill(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("P".into(), body.clone()));
            if matches!(body["model"].as_str(), Some("prefill-400" | "prefill-422")) {
                let status = if body["model"] == "prefill-400" {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::UNPROCESSABLE_ENTITY
                };
                return (
                    status,
                    Json(json!({"error": "invalid sampling parameters"})),
                )
                    .into_response();
            }
            if body["model"] == "fail" {
                return (StatusCode::INTERNAL_SERVER_ERROR, "injected prefill error")
                    .into_response();
            }
            if body["model"] == "missing-kv" {
                return Json(json!({"choices":[]})).into_response();
            }
            Json(json!({
                "kv_transfer_params": {
                    "remote_engine_id": "P",
                    "do_remote_prefill": true,
                },
            }))
            .into_response()
        }
        async fn decode(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("D".into(), body.clone()));
            if body["stream"] == true {
                return ([("content-type", "text/event-stream")], "data: [DONE]\n\n")
                    .into_response();
            }
            Json(json!({"choices":[{"message":{"content":"A"}}]})).into_response()
        }
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/e/health", get(|| async { "ok" }))
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/e/v1/chat/completions", post(encode))
            .route("/p/v1/chat/completions", post(prefill))
            .route("/d/v1/chat/completions", post(decode))
            .with_state(seen.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(format!("{base}/p"), None)],
                decode_urls: vec![format!("{base}/d")],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::Random,
            epd: Some(EpdConfig {
                encoder_urls: vec![format!("{base}/e")],
                consumer_zmq_addrs: Default::default(),
            }),
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        // Mooncake EC reservations belong to P, not D.
        config
            .epd
            .as_mut()
            .unwrap()
            .consumer_zmq_addrs
            .insert(format!("{base}/d"), "tcp://localhost:1234".into());
        ConfigValidator::validate(&config).unwrap();
        let invalid_context = Arc::new(
            vllm_router_rs::server::AppContext::new(
                config.clone(),
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        let error = RouterFactory::create_router(&invalid_context)
            .await
            .err()
            .unwrap();
        assert!(error.contains("consumer_zmq_addrs"), "{error}");
        config.epd.as_mut().unwrap().consumer_zmq_addrs.clear();
        ConfigValidator::validate(&config).unwrap();
        let context = Arc::new(
            vllm_router_rs::server::AppContext::new(
                config,
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        let router = RouterFactory::create_router(&context).await.unwrap();
        for (model, stream, status) in [
            ("test", false, StatusCode::OK),
            ("test", true, StatusCode::OK),
            ("fail", false, StatusCode::INTERNAL_SERVER_ERROR),
            ("prefill-400", false, StatusCode::BAD_REQUEST),
            ("prefill-422", false, StatusCode::UNPROCESSABLE_ENTITY),
            ("missing-kv", false, StatusCode::INTERNAL_SERVER_ERROR),
            ("encoder-fail", false, StatusCode::SERVICE_UNAVAILABLE),
            ("bad-input", false, StatusCode::BAD_REQUEST),
        ] {
            seen.lock().unwrap().clear();
            let mut body = json!({
                "model": model,
                "stream": stream,
                "max_tokens": 16,
                "structured_outputs": {"choice": ["A", "B"]},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                        {"type": "text", "text": "choose"},
                    ],
                }],
            });
            if model == "bad-input" {
                body["messages"] = Value::Null;
            }
            let response = router
                .route_transparent(
                    None,
                    "/v1/chat/completions",
                    &axum::http::Method::POST,
                    body,
                )
                .await;
            assert_eq!(response.status(), status, "model={model}, stream={stream}");
            if model.starts_with("prefill-") {
                assert_eq!(response.headers()["content-type"], "application/json");
            }
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            if stream {
                assert!(String::from_utf8_lossy(&bytes).contains("[DONE]"));
            }
            if model.starts_with("prefill-") {
                assert_eq!(
                    serde_json::from_slice::<Value>(&bytes).unwrap(),
                    json!({"error": "invalid sampling parameters"})
                );
            }
            let seen = seen.lock().unwrap();
            let phases: Vec<_> = seen.iter().map(|(phase, _)| phase.as_str()).collect();
            assert_eq!(
                phases,
                match model {
                    "bad-input" => vec![],
                    "encoder-fail" => vec!["E"],
                    "test" => vec!["E", "P", "D"],
                    _ => vec!["E", "P"],
                }
            );
            if seen.len() < 2 {
                continue;
            }
            let p = &seen[1].1;
            assert_eq!(p["max_tokens"], 1);
            assert_eq!(p["stream"], false);
            assert!(p["ec_transfer_params"]["ec_items"].is_array());
            let uuid = p["messages"][0]["content"][0]["uuid"].as_str().unwrap();
            let hash = format!("engine-{uuid}");
            assert_eq!(p["ec_transfer_params"]["ec_items"][0]["mm_hash"], hash);
            assert_eq!(p["ec_transfer_params"][&hash]["peer_port"], 4321);
            assert!(p["ec_transfer_params"].get(uuid).is_none());
            assert_eq!(
                p["messages"][0]["content"][0]["image_embeds"]["image_grid_thw"],
                json!([1, 2, 3])
            );
            if status.is_success() {
                let d = &seen[2].1;
                assert_eq!(d["max_tokens"], 16);
                assert_eq!(d["messages"], p["messages"]);
                assert_eq!(d["structured_outputs"], p["structured_outputs"]);
                assert!(d.get("ec_transfer_params").is_none());
                assert_eq!(d["kv_transfer_params"]["remote_engine_id"], "P");
            }
        }
        server.abort();
    }

    /// With the NIXL connector, the first request caches the prefill push
    /// identity and subsequent requests take the concurrent fast path. The
    /// encoder stage must still run for those requests; otherwise raw media
    /// reaches P/D without a published embedding.
    #[tokio::test]
    async fn test_epd_nixl_push_still_encodes_after_identity_cached() {
        use axum::{
            extract::State,
            response::IntoResponse,
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::{Arc, Mutex};
        use vllm_router_rs::config::{EpdConfig, KvConnector};

        type Seen = Arc<Mutex<Vec<(String, Value)>>>;
        async fn encode(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("E".into(), body.clone()));
            let uuid = body["messages"][0]["content"][0]["uuid"].as_str().unwrap();
            Json(json!({
                "ec_transfer_params": {
                    (format!("engine-{uuid}")): {
                        "metadata": {"image_grid_thw": [[1, 2, 3]]},
                        "peer_host": "encoder",
                        "peer_port": 4321,
                        "size_bytes": 128,
                    },
                },
            }))
            .into_response()
        }
        async fn prefill(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("P".into(), body.clone()));
            if body["model"] == "prefill-422" {
                return (
                    axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error": "invalid sampling parameters"})),
                )
                    .into_response();
            }
            Json(json!({
                "kv_transfer_params": {
                    "remote_engine_id": "P",
                    "remote_host": "127.0.0.1",
                    "remote_port": 9100,
                    "transfer_mode": "push",
                },
            }))
            .into_response()
        }
        async fn decode(
            State(seen): State<Seen>,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            seen.lock().unwrap().push(("D".into(), body.clone()));
            Json(json!({"choices":[{"message":{"content":"A"}}]})).into_response()
        }
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/e/health", get(|| async { "ok" }))
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/e/v1/chat/completions", post(encode))
            .route("/p/v1/chat/completions", post(prefill))
            .route("/d/v1/chat/completions", post(decode))
            .route("/p/generate", post(prefill))
            .route("/d/generate", post(decode))
            .with_state(seen.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(format!("{base}/p"), None)],
                decode_urls: vec![format!("{base}/d")],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::Random,
            epd: Some(EpdConfig {
                encoder_urls: vec![format!("{base}/e")],
                consumer_zmq_addrs: Default::default(),
            }),
            kv_connector: KvConnector::Nixl,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let context = Arc::new(
            vllm_router_rs::server::AppContext::new(
                config,
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        let router = RouterFactory::create_router(&context).await.unwrap();

        let chat_body = || {
            json!({
                "model": "test",
                "max_tokens": 16,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                        {"type": "text", "text": "choose"},
                    ],
                }],
            })
        };

        // Invalid transparent bodies must be rejected before either PD path mutates them.
        for body in [Value::Null, json!([]), json!("text"), json!(7)] {
            let response = router
                .route_transparent(None, "/generate", &axum::http::Method::POST, body)
                .await;
            assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        }
        assert!(seen.lock().unwrap().is_empty());

        // First request: no cached push identity, sequential path.
        let response = router
            .route_transparent(
                None,
                "/v1/chat/completions",
                &axum::http::Method::POST,
                chat_body(),
            )
            .await;
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(response.into_body(), 4096).await;
        let phases: Vec<_> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|(phase, _)| phase.clone())
            .collect();
        assert_eq!(phases, ["E", "P", "D"]);

        // Second request: the push identity is now cached, so the concurrent
        // fast path runs. The encoder must still be called and P/D must
        // receive the rewritten embeds metadata, not raw media.
        seen.lock().unwrap().clear();
        let response = router
            .route_transparent(
                None,
                "/v1/chat/completions",
                &axum::http::Method::POST,
                chat_body(),
            )
            .await;
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(response.into_body(), 4096).await;
        let seen_requests = seen.lock().unwrap().clone();
        let phases: Vec<_> = seen_requests
            .iter()
            .map(|(phase, _)| phase.as_str())
            .collect();
        // P and D are dispatched concurrently, so only their set is stable.
        assert_eq!(phases[0], "E");
        let mut pd: Vec<_> = phases[1..].to_vec();
        pd.sort_unstable();
        assert_eq!(pd, ["D", "P"]);

        let p = &seen_requests[1..]
            .iter()
            .find(|(phase, _)| phase == "P")
            .expect("prefill request")
            .1;
        let d = &seen_requests[1..]
            .iter()
            .find(|(phase, _)| phase == "D")
            .expect("decode request")
            .1;
        assert_eq!(
            p["messages"][0]["content"][0]["image_embeds"]["image_grid_thw"],
            json!([1, 2, 3])
        );
        assert!(d.get("ec_transfer_params").is_none());
        assert_eq!(d["kv_transfer_params"]["do_remote_prefill"], true);
        assert_eq!(d["kv_transfer_params"]["remote_engine_id"], "P");

        seen.lock().unwrap().clear();
        for body in [Value::Null, json!([]), json!("text"), json!(7)] {
            let response = router
                .route_transparent(None, "/generate", &axum::http::Method::POST, body)
                .await;
            assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        }
        assert!(seen.lock().unwrap().is_empty());
        let mut invalid = chat_body();
        invalid["model"] = json!("prefill-422");
        let response = router
            .route_transparent(
                None,
                "/v1/chat/completions",
                &axum::http::Method::POST,
                invalid,
            )
            .await;
        assert_eq!(
            response.status(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(response.headers()["content-type"], "application/json");
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            json!({"error": "invalid sampling parameters"})
        );
        server.abort();
    }

    #[test]
    fn test_worker_types() {
        use vllm_router_rs::core::{WorkerFactory, WorkerType};

        // Test worker creation for prefill servers
        let prefill_worker =
            WorkerFactory::create_prefill("http://prefill:8080".to_string(), Some(9000));
        assert_eq!(prefill_worker.url(), "http://prefill:8080");
        match prefill_worker.worker_type() {
            WorkerType::Prefill { bootstrap_port } => {
                assert_eq!(bootstrap_port, Some(9000));
            }
            _ => panic!("Expected Prefill worker type"),
        }

        // Test worker creation for decode servers
        let decode_worker = WorkerFactory::create_decode("http://decode:8080".to_string());
        assert_eq!(decode_worker.url(), "http://decode:8080");
        match decode_worker.worker_type() {
            WorkerType::Decode => (),
            _ => panic!("Expected Decode worker type"),
        }

        // Test regular worker creation
        let regular_worker = WorkerFactory::create_regular("http://regular:8080".to_string());
        assert_eq!(regular_worker.url(), "http://regular:8080");
        match regular_worker.worker_type() {
            WorkerType::Regular => (),
            _ => panic!("Expected Regular worker type"),
        }
    }

    #[tokio::test]
    async fn test_pd_router_configuration() {
        // Test PD router configuration with various policies
        // In the new structure, RoutingMode and PolicyConfig are separate
        let test_cases = vec![
            (
                RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![
                        ("http://prefill1:8080".to_string(), Some(9000)),
                        ("http://prefill2:8080".to_string(), None),
                    ],
                    decode_urls: vec![
                        "http://decode1:8080".to_string(),
                        "http://decode2:8080".to_string(),
                    ],
                    prefill_policy: None,
                    decode_policy: None,
                    discovery_address: None,
                },
                PolicyConfig::Random,
            ),
            (
                RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![("http://prefill:8080".to_string(), Some(9000))],
                    decode_urls: vec!["http://decode:8080".to_string()],
                    prefill_policy: None,
                    decode_policy: None,
                    discovery_address: None,
                },
                PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 5,
                },
            ),
            (
                RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![
                        ("http://p1:8080".to_string(), Some(9000)),
                        ("http://p2:8080".to_string(), Some(9001)),
                        ("http://p3:8080".to_string(), Some(9002)),
                    ],
                    decode_urls: vec!["http://d1:8080".to_string(), "http://d2:8080".to_string()],
                    prefill_policy: None,
                    decode_policy: None,
                    discovery_address: None,
                },
                PolicyConfig::CacheAware {
                    cache_threshold: 0.7,
                    balance_abs_threshold: 20,
                    balance_rel_threshold: 1.2,
                    eviction_interval_secs: 60,
                    max_tree_size: 1000000,
                },
            ),
        ];

        for (mode, policy) in test_cases {
            let config = RouterConfig {
                mode,
                pd_kv_event_sources: Default::default(),
                pd_worker_pairs: Default::default(),
                kv_event_strict_recovery: false,
                mooncake_store_events: None,
                policy,
                host: "127.0.0.1".to_string(),
                port: 3001,
                max_payload_size: 1024 * 1024,
                request_timeout_secs: 60,
                sse_forward_stall_timeout_secs:
                    vllm_router_rs::config::DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS,
                worker_startup_timeout_secs: 10,
                worker_startup_check_interval_secs: 1,
                intra_node_data_parallel_size: 1,
                api_key: None,
                api_key_validation_urls: vec![],
                discovery: None,
                metrics: None,
                log_dir: None,
                log_level: None,
                request_id_headers: None,
                max_concurrent_requests: 64,
                queue_size: 0,
                queue_timeout_secs: 60,
                cors_allowed_origins: vec![],
                retry: RetryConfig::default(),
                circuit_breaker: CircuitBreakerConfig::default(),
                disable_retries: false,
                disable_circuit_breaker: false,
                kv_aware_session_affinity_ttl_secs: None,
                session_affinity: vllm_router_rs::config::SessionAffinityMode::Off,
                session_affinity_ttl_secs: 7200,
                prefix_preparation_timeout_ms: 1000,
                health_check: vllm_router_rs::config::HealthCheckConfig::default(),
                program_scheduling: None,
                enable_igw: false,
                rate_limit_tokens_per_second: None,
                connection_mode: ConnectionMode::Http,
                history_backend: vllm_router_rs::config::HistoryBackend::Memory,
                enable_profiling: false,
                profile_timeout_secs: 30,
                epd: None,
                kv_connector: vllm_router_rs::config::KvConnector::Nixl,
            };

            // Router creation will fail due to health checks, but config should be valid
            let app_context = vllm_router_rs::server::AppContext::new(
                config.clone(),
                reqwest::Client::new(),
                64,
                None,
                config.api_key_validation_urls.clone(),
            )
            .expect("Failed to create AppContext");
            let app_context = std::sync::Arc::new(app_context);
            let result = RouterFactory::create_router(&app_context).await;
            assert!(result.is_err());
            let error_msg = result.unwrap_err();
            // Error should be about health/timeout, not configuration
            assert!(
                error_msg.contains("healthy") || error_msg.contains("timeout"),
                "Unexpected error: {}",
                error_msg
            );
        }
    }

    #[tokio::test]
    async fn cli_installs_documented_prefill_bypass_policy() {
        use clap::ValueEnum;

        let names = PdPrefillBypassPolicy::value_variants()
            .iter()
            .map(|p| p.to_possible_value().unwrap().get_name().to_owned())
            .collect::<Vec<_>>()
            .join(", ");
        let row = include_str!("../../docs/cli_reference.md")
            .lines()
            .find(|line| line.starts_with("| `--pd-bypass-policy`"))
            .unwrap();
        assert!(row.contains(&format!("`{names}`")), "{row}");

        // Reserve the port so the server exits immediately after policy installation.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_vllm-router"));
        cmd.kill_on_drop(true)
            .env("RUST_LOG", "info")
            .arg(format!("--port={}", listener.local_addr().unwrap().port()))
            .arg(format!(
                "--prometheus-port={}",
                portpicker::pick_unused_port().unwrap()
            ))
            .args([
                "--host=127.0.0.1",
                "--vllm-pd-disaggregation",
                "--vllm-discovery-address=127.0.0.1:*",
                "--decode-policy=kv_aware",
                "--pd-bypass-policy=short_suffix_or_busy_prefill",
                "--pd-bypass-d-max-tokens=512",
                "--pd-bypass-d-max-ratio=0.25",
                "--pd-bypass-p-busy-ratio=0.8",
            ]);
        let output = tokio::time::timeout(Duration::from_secs(10), cmd.output())
            .await
            .unwrap()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(err.contains("AddrInUse"), "{err}");
        let log = String::from_utf8_lossy(&output.stdout);
        for field in [
            "max_tokens=512",
            "max_ratio=0.25",
            "Some(ShortSuffixOrBusyPrefill)",
            "Some(0.8)",
        ] {
            assert!(log.contains(field), "{log}");
        }
    }
}
