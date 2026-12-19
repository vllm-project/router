#![cfg(all(feature = "cpu", feature = "ready"))]

#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod test_pd_routing {
    use axum::{
        body::Body,
        extract::State,
        http::{HeaderMap, Method, StatusCode, Uri},
        response::{IntoResponse, Response},
        routing::{get, post, MethodRouter},
        Extension, Json, Router,
    };
    use metrics_exporter_prometheus::PrometheusBuilder;
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use vllm_router_rs::config::{
        CircuitBreakerConfig, ConnectionMode, PolicyConfig, RetryConfig, RouterConfig, RoutingMode,
    };
    use vllm_router_rs::routers::http::vllm_pd_router::{
        PdPrefillBypassConfig, PdPrefillBypassPolicy,
    };
    use vllm_router_rs::routers::{RouterFactory, RouterTrait};
    use vllm_router_rs::server::AppContext;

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
        let (router, _, server, _) = start_pd(pd_app(decode, push), Pool::Plain).await;
        (router, server)
    }

    fn pd_app(decode: MethodRouter, push: bool) -> Router {
        async fn prefill(
            State(push): State<bool>,
            uri: Uri,
            headers: HeaderMap,
            calls: Option<Extension<Arc<MockCalls>>>,
            Json(request): Json<Value>,
        ) -> Json<Value> {
            if let Some(Extension(calls)) = calls {
                calls.record("P");
                *calls.id.lock().unwrap() = headers["x-request-id"].to_str().unwrap().into();
                if request["user"] == "hold" {
                    calls.entered.notify_one();
                    calls.release.notified().await;
                }
            }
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
        Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill))
            .route("/p/v1/completions", post(prefill))
            .route("/p/v1/responses", post(prefill))
            .with_state(push)
            .route("/d/v1/chat/completions", decode.clone())
            .route("/d/v1/responses", decode.clone())
            .route("/d/v1/completions", decode)
    }

    async fn start_pd(
        app: Router,
        pool: Pool,
    ) -> (
        Box<dyn RouterTrait>,
        Arc<AppContext>,
        tokio::task::JoinHandle<()>,
        String,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let (prefill_urls, mut decode_urls, discovery_address) = match pool {
            Pool::Discovery(port) => (vec![], vec![], Some(format!("127.0.0.1:{port}"))),
            _ => (
                vec![(format!("{base}/p"), None)],
                vec![format!("{base}/d")],
                None,
            ),
        };
        if pool == Pool::Affinity {
            decode_urls.push(format!("{base}/bound"));
        }
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: None,
                decode_policy: (pool != Pool::Plain)
                    .then(|| serde_json::from_value(json!({"type":"kv_aware"})).unwrap()),
                discovery_address,
            },
            kv_aware_session_affinity_ttl_secs: (pool == Pool::Affinity).then_some(60),
            policy: PolicyConfig::Random,
            kv_connector: vllm_router_rs::config::KvConnector::Nixl,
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
        (router, context, server, base)
    }

    #[derive(Default)]
    struct MockCalls {
        stages: Mutex<Vec<&'static str>>,
        id: Mutex<String>,
        disabled: AtomicBool,
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    impl MockCalls {
        fn record(&self, stage: &'static str) {
            self.stages.lock().unwrap().push(stage);
        }

        fn take(&self) -> Vec<&'static str> {
            std::mem::take(&mut *self.stages.lock().unwrap())
        }
    }

    async fn bypass_decode(
        Extension(calls): Extension<Arc<MockCalls>>,
        uri: Uri,
        Json(body): Json<Value>,
    ) -> Response {
        let params = &body["kv_transfer_params"];
        if params["remote_engine_id"] == "P" {
            let bound = uri.path().starts_with("/bound/");
            calls.record(if bound { "bound" } else { "D" });
            return Json(json!({"choices": []})).into_response();
        }
        assert_eq!(uri.path(), "/d/v1/completions");
        let user = body["user"].as_str().unwrap();
        // 0.56 * 50 rounds above 28. Strictly less than 56% means at most 27.
        let limit = if user == "busy" { 49 } else { 27 };
        assert_eq!(
            params,
            &json!({"do_remote_prefill":false, "do_remote_decode":false, "max_local_prefill_tokens":limit})
        );
        calls.record("local");
        match user {
            "tagged" => (
                StatusCode::UNPROCESSABLE_ENTITY,
                [("x-vllm-error-code", "local_prefill_limit_exceeded")],
            )
                .into_response(),
            "untagged" => StatusCode::UNPROCESSABLE_ENTITY.into_response(),
            "timeout" => std::future::pending().await,
            "live" | "broken" => {
                // Deliver headers first, then finish or abort the upstream body.
                let broken = user == "broken";
                let stream = futures_util::stream::once(async move {
                    calls.release.notified().await;
                    if broken {
                        return Err(std::io::Error::other("truncated response"));
                    }
                    Ok("data: [DONE]\n\n")
                });
                let mut response = Response::builder();
                if body["stream"] != true {
                    response = response.header("content-length", 65 * 1024 * 1024);
                }
                response.body(Body::from_stream(stream)).unwrap()
            }
            _ => Json(json!({"choices": []})).into_response(),
        }
    }

    struct Bypass {
        router: Box<dyn RouterTrait>,
        context: Arc<AppContext>,
        calls: Arc<MockCalls>,
        server: tokio::task::JoinHandle<()>,
        _publisher: crate::kv_fixture::KvPublisher,
        dealer: Option<(zmq::Socket, String)>,
    }

    impl Drop for Bypass {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    impl Bypass {
        async fn send(&self, body: Value) -> Response {
            self.router
                .route_transparent(None, "/v1/completions", &Method::POST, body)
                .await
        }

        async fn wait_for(&self, body: Value, ready: impl Fn(&[&str]) -> bool) {
            tokio::time::timeout(Duration::from_secs(4), async {
                loop {
                    assert_eq!(self.send(body.clone()).await.status(), StatusCode::OK);
                    if ready(&self.calls.take()) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
        }
    }

    fn completion(user: &str) -> Value {
        json!({"model":"mock-model", "prompt": (0..50).collect::<Vec<_>>(), "user":user, "max_tokens":8})
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Pool {
        Plain,
        Static,
        Affinity,
        Busy,
        Discovery(u16),
    }

    async fn bypass(pool: Pool) -> Bypass {
        use crate::kv_fixture::{KvPublisher, TOPIC};
        use PdPrefillBypassPolicy::*;

        let publisher = KvPublisher::bind();
        let sources = json!({"0": {
            "publisher":"zmq", "endpoint":publisher.endpoint, "replay_endpoint":publisher.replay_endpoint,
            "topic":TOPIC, "enable_kv_cache_events":true,
        }});
        let calls = Arc::new(MockCalls::default());
        let layout = json!(publisher.layout("mock-model", 16));
        let app = pd_app(post(bypass_decode), false)
            .route("/bound/v1/completions", post(bypass_decode))
            .fallback(
                move |uri: Uri, Extension(calls): Extension<Arc<MockCalls>>| async move {
                    let info = match uri.path() {
                        "/bound/health" => return "ok".into_response(),
                        "/d/kv_event_sources" => sources,
                        "/d/v1/models" => json!({"data":[{"id":"mock-model"}]}),
                        "/d/kv_routing_capabilities" => {
                            let mut layout = layout;
                            layout["nixl_pull_local_prefill"] =
                                json!(!calls.disabled.load(Ordering::Relaxed));
                            layout
                        }
                        "/p/get_server_info" => {
                            // An oversized response must fall back to the 32-token native budget.
                            let mut data = br#"{"max_batched_tokens":4096}"#.to_vec();
                            data.resize(1024 * 1024 + 1, b' ');
                            let stream =
                                futures_util::stream::iter([Ok::<_, std::io::Error>(data)]);
                            return Body::from_stream(stream).into_response();
                        }
                        "/p/server_info" | "/d/server_info" => json!({"vllm_config":{
                            "model_config":{"model":"mock-model"}, "cache_config":{"block_size":16},
                            "scheduler_config":{"max_num_batched_tokens":32}
                        }}),
                        _ => return StatusCode::NOT_FOUND.into_response(),
                    };
                    Json(info).into_response()
                },
            )
            .layer(Extension(calls.clone()));
        let (router, context, server, base) = start_pd(app, pool).await;
        let busy = pool == Pool::Busy;
        let config = PdPrefillBypassConfig {
            policy: Some(if busy { BusyPrefill } else { ShortSuffix }),
            p_busy_token_ratio: busy.then_some(0.8),
            max_ratio: 0.56,
            ..Default::default()
        };
        let feature = config.prepare(&context.router_config).unwrap().unwrap();
        feature.install(router.as_ref()).unwrap();
        let dealer = if let Pool::Discovery(port) = pool {
            let socket = zmq::Context::new().socket(zmq::DEALER).unwrap();
            socket.set_linger(0).unwrap();
            socket.connect(&format!("tcp://127.0.0.1:{port}")).unwrap();
            let addr = base.trim_start_matches("http://");
            register(&socket, &format!("{addr}/p"), "P", "tcp://P:1");
            let decode = format!("{addr}/d");
            register(&socket, &decode, "D", "tcp://D:1");
            Some((socket, decode))
        } else {
            None
        };
        publisher.restore(&(0..32).collect::<Vec<_>>(), 16).await;
        Bypass {
            router,
            context,
            calls,
            server,
            _publisher: publisher,
            dealer,
        }
    }

    fn register(socket: &zmq::Socket, address: &str, role: &str, endpoint: &str) {
        let data = json!({"type":role,"http_address":address,"zmq_address":endpoint});
        let registration = rmp_serde::to_vec_named(&data).unwrap();
        socket.send(registration, 0).unwrap();
    }

    #[tokio::test]
    async fn http_pd_bypass_requires_worker_capability() {
        let f = bypass(Pool::Static).await;
        let mut multi = completion("warm");
        multi["extra_body"] = json!({"sampling_params":{"n":2}});
        assert_eq!(f.send(multi).await.status(), StatusCode::OK);
        assert_eq!(f.calls.take(), ["P", "D"]);
        for (disabled, expected) in [
            (false, &["local"][..]),
            (true, &["P", "D"][..]),
            (false, &["local"][..]),
        ] {
            f.calls.disabled.store(disabled, Ordering::Relaxed);
            f.wait_for(completion("warm"), |calls| calls == expected)
                .await;
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_preserves_another_decode_binding() {
        let f = bypass(Pool::Affinity).await;
        let warm = &f.context.worker_registry.get_decode_workers()[0];
        // Only the new session may bypass on the newly available warm D.
        for (available, session) in [(false, "A"), (true, "A"), (true, "B")] {
            warm.set_healthy(available);
            let mut request = completion("warm");
            request["session_id"] = json!(session);
            assert_eq!(f.send(request).await.status(), StatusCode::OK);
        }
        assert_eq!(f.calls.take(), ["P", "bound", "P", "bound", "local"]);
    }

    #[tokio::test]
    async fn http_pd_bypass_invalidates_replaced_decode() {
        let f = bypass(Pool::Discovery(portpicker::pick_unused_port().unwrap())).await;
        f.wait_for(completion("warm"), |calls| calls == ["local"])
            .await;
        let (socket, decode) = f.dealer.as_ref().unwrap();
        register(socket, decode, "D", "tcp://D:2");
        let mut probe = completion("probe");
        probe["n"] = json!(2);
        f.wait_for(probe, |_| f.calls.id.lock().unwrap().contains("tcp://D:2"))
            .await;
        assert_eq!(f.send(completion("warm")).await.status(), StatusCode::OK);
        assert_eq!(f.calls.take(), ["P", "D"], "new D inherited old KV");
    }

    #[tokio::test]
    async fn http_pd_bypass_uses_reported_capacity_with_non_kv_prefill() {
        let f = bypass(Pool::Busy).await;
        // The 50-token request exceeds the 32-token fallback budget.
        let held = f.send(completion("hold"));
        tokio::pin!(held);
        tokio::select! {
            _ = &mut held => panic!("P did not hold the request"),
            _ = f.calls.entered.notified() => {}
        }
        assert_eq!(f.calls.take(), ["P"]);
        f.wait_for(completion("busy"), |calls| calls == ["local"])
            .await;
        let registry = &f.context.worker_registry;
        let p = &registry.get_prefill_workers()[0];
        registry.register(Arc::new(vllm_router_rs::core::BasicWorker::new(
            p.url().to_owned(),
            p.worker_type(),
        )));
        assert_eq!(f.send(completion("warm")).await.status(), StatusCode::OK);
        assert_eq!(f.calls.take(), ["P", "D"], "new P inherited old capacity");
        f.calls.release.notify_one();
        assert_eq!(held.await.status(), StatusCode::OK);
    }

    fn outcome(result: &str) -> String {
        format!(r#"vllm_router_pd_prefill_bypass_total{{result="{result}"}} 1"#)
    }

    #[tokio::test]
    async fn http_pd_bypass_only_redispatches_after_tagged_refusal() {
        let f = bypass(Pool::Static).await;
        let decode = &f.context.worker_registry.get_decode_workers()[0];
        for (user, status, calls) in [
            ("tagged", StatusCode::OK, &["local", "P", "D"][..]),
            ("untagged", StatusCode::UNPROCESSABLE_ENTITY, &["local"]),
            ("timeout", StatusCode::GATEWAY_TIMEOUT, &["local"]),
            ("warm", StatusCode::OK, &["local"]),
        ] {
            let response = f.send(completion(user)).await;
            assert_eq!(response.status(), status);
            assert_eq!(f.calls.take(), calls);
            if user != "tagged" {
                assert_eq!(decode.load(), 0, "release Decode before the client reads");
            }
        }
    }

    #[tokio::test]
    async fn http_pd_bypass_counts_live_bodies_on_completion() {
        let f = bypass(Pool::Static).await;
        let decode = &f.context.worker_registry.get_decode_workers()[0];
        for (stream, user) in [(true, "live"), (true, "broken"), (false, "broken")] {
            let recorder = PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let mut request = completion(user);
            request["stream"] = json!(stream);
            let response = f.send(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert!(!response.headers().contains_key("content-length"));
            assert_eq!(decode.load(), 1);
            assert!(!recorder.handle().render().contains(&outcome("accepted")));
            assert_eq!(f.calls.take(), ["local"]);
            f.calls.release.notify_one();
            let body = axum::body::to_bytes(response.into_body(), 4096).await;
            assert_eq!(body.is_err(), user == "broken");
            let metrics = recorder.handle().render();
            assert_eq!(
                metrics.contains(&outcome("stream_failed")),
                user == "broken"
            );
            assert_eq!(metrics.contains(&outcome("accepted")), user == "live");
            assert!(f.calls.take().is_empty(), "no retry after headers");
            assert_eq!(decode.load(), 0);
        }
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

    #[test]
    fn cli_documents_prefill_bypass_policies() {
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
    }
}
