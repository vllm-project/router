#![cfg(all(feature = "cpu", feature = "ready"))]

#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod test_pd_routing {
    use crate::kv_fixture::{KvPublisher, TOPIC};
    use axum::{
        body::Body,
        extract::State,
        http::{HeaderMap, Method, StatusCode, Uri},
        response::{IntoResponse, Response},
        routing::{get, post, MethodRouter},
        Extension, Json, Router,
    };
    use parking_lot::Mutex;
    use serde_json::{json, Value};
    use std::{sync::Arc, time::Duration};
    use tokio::{task::JoinHandle, time::Instant};
    use vllm_router_rs::config::{
        CircuitBreakerConfig, ConnectionMode, PolicyConfig, RetryConfig, RouterConfig, RoutingMode,
    };
    use vllm_router_rs::core::BasicWorker;
    use vllm_router_rs::routers::{RouterFactory, RouterTrait};
    use vllm_router_rs::server::{
        AppContext, PdPrefillBypassConfig, PdPrefillBypassPolicy as Policy,
    };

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
        let (router, (_, server, _)) = start_pd(pd_app(decode, push), None).await;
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
                let id = headers["x-request-id"].to_str().unwrap();
                let new_d = id.contains("tcp://D:2");
                let stage = if new_d { "P(new)" } else { "P" };
                calls.stages.lock().push(stage);
                if request["user"] == "hold" {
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
            .route(
                "/d/v1/kv_transfer/reject",
                post(|| async { axum::http::StatusCode::ACCEPTED }),
            )
            .route(
                "/d/kv_transfer/reject",
                post(|| async { axum::http::StatusCode::ACCEPTED }),
            )
    }

    type PdFixture = (Arc<AppContext>, JoinHandle<()>, String);

    async fn start_pd(
        app: Router,
        bypass: Option<(&Case, &KvPublisher)>,
    ) -> (Box<dyn RouterTrait>, PdFixture) {
        let case = bypass.map(|(case, _)| case);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let p = (format!("{base}/p"), None);
        let d = format!("{base}/d");
        let (prefill_urls, decode_urls, discovery_address) = match case {
            Some(Case::Replacement(port)) => (vec![], vec![], Some(format!("127.0.0.1:{port}"))),
            Some(Case::Affinity) => (vec![p], vec![d, format!("{base}/bound")], None),
            _ => (vec![p], vec![d], None),
        };
        let mut config = RouterConfig {
            api_key: case.map(|_| "probe-key".into()),
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: None,
                decode_policy: case
                    .map(|_| serde_json::from_value(json!({"type":"kv_aware"})).unwrap()),
                discovery_address,
            },
            kv_aware_session_affinity_ttl_secs: matches!(case, Some(Case::Affinity)).then_some(60),
            policy: PolicyConfig::Random,
            kv_connector: vllm_router_rs::config::KvConnector::Nixl,
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        if let Some((Case::Static, publisher)) = bypass {
            let d = format!("{base}/d");
            config.pd_kv_event_sources = vllm_router_rs::config::KvSourceOptions {
                layout: None,
                publishers: &[],
                pd_publishers: &[format!("{d}={}", publisher.endpoint)],
                replay: &[format!("{d}={}", publisher.replay_endpoint)],
                topics: &[format!("{d}={TOPIC}")],
                model: Some("mock-model"),
                block_size: 16,
            }
            .load(&config.mode)
            .unwrap()
            .pd;
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        let context = Arc::new(AppContext::new(config, client, 64, None, vec![]).unwrap());
        let router = RouterFactory::create_router(&context).await.unwrap();
        (router, (context, server, base))
    }

    #[derive(Default)]
    struct MockCalls {
        stages: Mutex<Vec<&'static str>>,
        release: tokio::sync::Notify,
    }

    async fn bypass_decode(
        Extension(calls): Extension<Arc<MockCalls>>,
        uri: Uri,
        Json(body): Json<Value>,
    ) -> Response {
        if body["kv_transfer_params"]["remote_engine_id"] == "P" {
            let bound = uri.path().starts_with("/bound/");
            calls.stages.lock().push(if bound { "bound" } else { "D" });
            return Json(json!({"choices": []})).into_response();
        }
        assert_eq!(uri.path(), "/d/v1/completions");
        let user = body["user"].as_str().unwrap();
        assert!(body.get("kv_transfer_params").is_none());
        assert_eq!(body["prompt"], completion(user)["prompt"]);
        assert_eq!(body["max_tokens"], 8);
        calls.stages.lock().push("local");
        match user {
            "limited" => Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header("retry-after", "7")
                .header("retry-after-ms", "2200")
                .header("content-type", "text/plain")
                .body(Body::from_stream(futures_util::stream::pending::<
                    Result<bytes::Bytes, std::io::Error>,
                >()))
                .unwrap(),
            "invalid" => StatusCode::UNPROCESSABLE_ENTITY.into_response(),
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

    fn completion(user: &str) -> Value {
        let len = if user == "long" { 100 } else { 50 };
        json!({"model":"mock-model", "prompt": (0..len).collect::<Vec<_>>(), "user": user,
              "max_tokens":8, "n": if matches!(user, "probe" | "hold") { 2 } else { 1 }})
    }

    enum Case {
        Stock,
        Static,
        Affinity,
        Errors,
        LiveBody,
        Replacement(u16),
        Load(&'static [&'static str]),
    }

    async fn check_bypass(policy: Policy, case: Case) {
        let stock = matches!(case, Case::Stock | Case::Static);
        let publisher = if stock {
            KvPublisher::bind_with_seed("vllm-none-hash")
        } else {
            KvPublisher::bind()
        };
        let sources = json!({"0": {
            "publisher":"zmq", "endpoint":publisher.endpoint, "replay_endpoint":publisher.replay_endpoint,
            "topic":TOPIC, "enable_kv_cache_events":true,
        }});
        let calls = Arc::new(MockCalls::default());
        let expected = (!matches!(case, Case::Replacement(_))).then_some("Bearer probe-key");
        let check_auth = move |headers: &HeaderMap| {
            let auth = headers.get("authorization").map(|v| v.to_str().unwrap());
            assert_eq!(auth, expected);
        };
        let describe = move |headers: HeaderMap| {
            let sources = sources.clone();
            async move {
                check_auth(&headers);
                Json(sources)
            }
        };
        let info = move |headers: HeaderMap| async move {
            check_auth(&headers);
            Json(json!({"vllm_config":{
                "model_config":{"model":"mock-model"}, "cache_config":{"block_size":16},
                "scheduler_config":{"max_num_batched_tokens":32}
            }}))
        };
        let models = Json(json!({"data":[{"id":"mock-model"}]}));
        let app = pd_app(post(bypass_decode), false)
            .route("/bound/v1/completions", post(bypass_decode))
            .route("/bound/health", get("ok"))
            .route("/d/v1/models", get(models));
        // vLLM 0.30 has no HTTP event discovery endpoint.
        let app = if matches!(case, Case::Static) {
            app
        } else {
            app.route("/d/kv_event_sources", get(describe))
        };
        let app = if stock {
            // A stock worker exposes cache geometry through metrics, without dev endpoints.
            let metrics = r#"vllm:cache_config_info{block_size="16",prefix_caching_hash_algo="sha256_cbor",engine="0"} 1"#;
            app.route("/d/metrics", get(metrics))
        } else {
            let layout = Json(publisher.layout("mock-model", 16));
            app.route("/d/kv_routing_capabilities", get(layout))
                .route("/p/server_info", get(info))
                .route("/d/server_info", get(info))
        }
        .layer(Extension(calls.clone()));
        let (router, (context, server, base)) = start_pd(app, Some((&case, &publisher))).await;
        let config = PdPrefillBypassConfig {
            policy: Some(policy),
            p_busy_token_ratio: Some(0.8),
            max_tokens: if stock { 19 } else { 2048 },
            max_ratio: 0.56,
        };
        let feature = config.prepare(&context.router_config).unwrap().unwrap();
        feature.install(router.as_ref()).unwrap();
        let registry = &context.worker_registry;
        let send = |body| router.route_transparent(None, "/v1/completions", &Method::POST, body);
        let take = || std::mem::take(&mut *calls.stages.lock());
        let wait_for = async |user: &str, expected: &[&str]| {
            let deadline = Instant::now() + Duration::from_secs(4);
            loop {
                assert_eq!(send(completion(user)).await.status(), StatusCode::OK);
                let stages = take();
                if stages == expected {
                    break;
                }
                assert!(Instant::now() < deadline, "{stages:?} != {expected:?}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let warm = async || publisher.restore(&(0..32).collect::<Vec<_>>(), 16).await;
        if let Case::Replacement(port) = case {
            let socket = zmq::Context::new().socket(zmq::DEALER).unwrap();
            socket.set_linger(0).unwrap();
            socket.connect(&format!("tcp://127.0.0.1:{port}")).unwrap();
            let register = |role: &str, path: &str, endpoint: &str| {
                let address = format!("{}/{}", base.trim_start_matches("http://"), path);
                let data = json!({"type":role,"http_address":address,"zmq_address":endpoint});
                let msg = rmp_serde::to_vec_named(&data).unwrap();
                socket.send(msg, 0).unwrap();
            };
            register("P", "p", "tcp://P:1");
            register("D", "d", "tcp://D:1");
            warm().await;
            wait_for("warm", &["local"]).await;
            register("D", "d", "tcp://D:2");
            wait_for("probe", &["P(new)", "D"]).await;
            assert_eq!(send(completion("warm")).await.status(), StatusCode::OK);
            assert_eq!(take(), ["P(new)", "D"], "new D inherited old KV");
        } else if stock {
            // Without a verified root, even an eligible short prompt must go through P.
            assert_eq!(send(completion("warm")).await.status(), StatusCode::OK);
            assert_eq!(take(), ["P", "D"]);
            warm().await;
            wait_for("warm", &["local"]).await;
            // 32 cached tokens leave exactly the exclusive limit of 19.
            let mut at_limit = completion("warm");
            at_limit["prompt"].as_array_mut().unwrap().push(json!(50));
            assert_eq!(send(at_limit).await.status(), StatusCode::OK);
            assert_eq!(take(), ["P", "D"]);
            let mut cold = completion("warm");
            cold["prompt"][0] = json!(1234);
            assert_eq!(send(cold).await.status(), StatusCode::OK);
            assert_eq!(take(), ["P", "D"]);
        } else if let Case::Load(after) = case {
            warm().await;
            // With 68 of 100 tokens uncached, only a busy P can trigger bypass.
            assert_eq!(send(completion("long")).await.status(), StatusCode::OK);
            assert_eq!(take(), ["P", "D"]);
            // Hold a 50-token request on P against its 32-token budget.
            let (held, ()) = tokio::join!(send(completion("hold")), async {
                wait_for("long", &["local"]).await;
                let p = &registry.get_prefill_workers()[0];
                let new_p = BasicWorker::new(p.url().to_owned(), p.worker_type());
                registry.register(Arc::new(new_p));
                assert_eq!(send(completion("warm")).await.status(), StatusCode::OK);
                assert_eq!(take(), after, "new P inherited old capacity");
                calls.release.notify_one();
            });
            assert_eq!(held.status(), StatusCode::OK);
        } else {
            warm().await;
            let decode = &registry.get_decode_workers()[0];
            if matches!(case, Case::Affinity) {
                // Only the new session may bypass on the newly available warm D.
                for (available, session) in [(false, "A"), (true, "A"), (true, "B")] {
                    decode.set_healthy(available);
                    let mut request = completion("warm");
                    request["session_id"] = json!(session);
                    assert_eq!(send(request).await.status(), StatusCode::OK);
                }
                assert_eq!(take(), ["P", "bound", "P", "bound", "local"]);
            } else if matches!(case, Case::Errors) {
                let mut multi = completion("warm");
                multi["extra_body"] = json!({"n": 2});
                assert_eq!(send(multi).await.status(), StatusCode::OK);
                assert_eq!(take(), ["P", "D"]);
                for stream in [false, true] {
                    let mut request = completion("limited");
                    request["stream"] = json!(stream);
                    tokio::time::timeout(Duration::from_secs(2), async {
                        let response = send(request).await;
                        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
                        assert_eq!(response.headers()["retry-after"], "7");
                        assert_eq!(response.headers()["retry-after-ms"], "2200");
                        let bytes = axum::body::to_bytes(response.into_body(), 4096)
                            .await
                            .unwrap();
                        let body: Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(body["error"]["type"], "rate_limit_error");
                        assert_eq!(take(), ["local"]);
                        assert_eq!(decode.load(), 0);
                    })
                    .await
                    .expect("bypass must not wait for a stalled text error");
                }
                let invalid = send(completion("invalid")).await;
                assert_eq!(invalid.status(), StatusCode::UNPROCESSABLE_ENTITY);
                assert_eq!(take(), ["local"]);
                assert_eq!(decode.load(), 0);
            } else {
                let metric = "vllm_router_pd_prefill_bypass_total";
                let outcome = |result: &str| format!(r#"{metric}{{result="{result}"}} 1"#);
                for (stream, user) in [(true, "live"), (true, "broken"), (false, "broken")] {
                    let recorder =
                        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                    let _guard = metrics::set_default_local_recorder(&recorder);
                    let mut request = completion(user);
                    request["stream"] = json!(stream);
                    let response = send(request).await;
                    assert_eq!(response.status(), StatusCode::OK);
                    assert!(!response.headers().contains_key("content-length"));
                    assert_eq!(decode.load(), 1);
                    assert!(!recorder.handle().render().contains(&outcome("accepted")));
                    calls.release.notify_one();
                    let body = axum::body::to_bytes(response.into_body(), 4096).await;
                    assert_eq!(body.is_err(), user == "broken");
                    let metrics = recorder.handle().render();
                    assert_eq!(metrics.contains(&outcome("stream_failed")), body.is_err());
                    assert_eq!(metrics.contains(&outcome("accepted")), user == "live");
                    assert_eq!(take(), ["local"], "no retry after headers");
                    assert_eq!(decode.load(), 0);
                }
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn http_pd_bypass_uses_verified_stock_decode_without_transfer_params() {
        check_bypass(Policy::ShortSuffix, Case::Stock).await;
    }

    #[tokio::test]
    async fn http_pd_bypass_uses_declared_events_without_worker_discovery() {
        check_bypass(Policy::ShortSuffix, Case::Static).await;
    }

    #[tokio::test]
    async fn http_pd_bypass_handles_worker_replacement_and_load() {
        let port = portpicker::pick_unused_port().unwrap();
        check_bypass(Policy::ShortSuffix, Case::Replacement(port)).await;
        check_bypass(Policy::BusyPrefill, Case::Load(&["P", "D"])).await;
        check_bypass(Policy::ShortSuffixOrBusyPrefill, Case::Load(&["local"])).await;
    }

    #[tokio::test]
    async fn http_pd_bypass_checks_short_suffix() {
        for case in [Case::Affinity, Case::Errors, Case::LiveBody] {
            check_bypass(Policy::ShortSuffix, case).await;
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
                assert_eq!(response.headers()["content-type"], "application/json");
                let bytes = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(error["error"]["type"], "rate_limit_error");
                assert_eq!(error["error"]["code"], "429");
                assert!(error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("decode"));
                assert!(!std::str::from_utf8(&bytes).unwrap().contains("overloaded"));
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
                    json!({"error": {"message": format!("Upstream prefill request failed (HTTP {}).", status.as_u16()), "type": if status.as_u16() == 429 { "rate_limit_error" } else if status.is_client_error() { "invalid_request_error" } else { "server_error" }, "code": status.as_u16().to_string()}})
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
            json!({"error": {"message": "Upstream prefill request failed (HTTP 422).", "type": "invalid_request_error", "code": "422"}})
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
                prefill_policy: None,
                decode_policy: None,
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
                allow_plaintext_grpc_worker_auth: false,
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

    async fn run_delayed_prefill_cancellation(
        kv_connector: vllm_router_rs::config::KvConnector,
        prefill_kv_params: serde_json::Value,
        expect_rejection: bool,
    ) -> Vec<serde_json::Value> {
        use axum::{
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let rejections = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let prefill_entered = Arc::new(tokio::sync::Notify::new());
        let prefill_release = Arc::new(tokio::sync::Notify::new());
        let reject_received = Arc::new(tokio::sync::Notify::new());

        type PrefillState = (Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>, Value);

        async fn delayed_prefill(
            State((entered, release, kv_params)): State<PrefillState>,
        ) -> Json<Value> {
            entered.notify_one();
            release.notified().await;
            json!({
                "kv_transfer_params": kv_params,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11
                }
            })
            .into()
        }

        async fn decode_gen(
            State(calls): State<Arc<AtomicUsize>>,
            Json(_body): Json<Value>,
        ) -> Json<Value> {
            calls.fetch_add(1, Ordering::SeqCst);
            json!({"choices": [{"text": "answer"}]}).into()
        }

        type RejectionState = (
            Arc<tokio::sync::Mutex<Vec<Value>>>,
            Arc<tokio::sync::Notify>,
        );

        async fn reject_handler(
            State((rejections, notified)): State<RejectionState>,
            Json(body): Json<Value>,
        ) -> StatusCode {
            rejections.lock().await.push(body);
            notified.notify_one();
            StatusCode::ACCEPTED
        }

        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route(
                "/p/v1/chat/completions",
                post(delayed_prefill).with_state((
                    prefill_entered.clone(),
                    prefill_release.clone(),
                    prefill_kv_params,
                )),
            )
            .route(
                "/d/v1/chat/completions",
                post(decode_gen).with_state(decode_calls.clone()),
            )
            .route(
                "/d/v1/kv_transfer/reject",
                post(reject_handler).with_state((rejections.clone(), reject_received.clone())),
            );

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
            kv_connector,
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };

        let app_context = vllm_router_rs::server::AppContext::new(
            config.clone(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap();
        let router = Arc::new(
            RouterFactory::create_router(&std::sync::Arc::new(app_context))
                .await
                .unwrap(),
        );

        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": false
        });

        let req_router = router.clone();
        let req_handle = tokio::spawn(async move {
            req_router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
                .await
        });

        tokio::time::timeout(Duration::from_secs(5), prefill_entered.notified())
            .await
            .expect("Prefill handler did not start in time");

        req_handle.abort();
        let _ = req_handle.await;

        prefill_release.notify_one();

        if expect_rejection {
            tokio::time::timeout(Duration::from_secs(5), reject_received.notified())
                .await
                .expect("Rejection notification was not received in time");
        } else {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);
        let recorded = rejections.lock().await.clone();
        server.abort();
        recorded
    }

    #[tokio::test]
    async fn test_cancellation_during_prefill_sends_rejection() {
        let recorded = run_delayed_prefill_cancellation(
            vllm_router_rs::config::KvConnector::Nixl,
            serde_json::json!({
                "remote_engine_id": "P-engine",
                "do_remote_prefill": true,
                "remote_block_ids": [10, 20, 30]
            }),
            true,
        )
        .await;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0]["kv_transfer_params"]["do_remote_prefill"], true);
        assert_eq!(
            recorded[0]["kv_transfer_params"]["remote_engine_id"],
            "P-engine"
        );
    }

    #[tokio::test]
    async fn test_cancellation_during_prefill_explicit_false_skips_rejection() {
        let recorded = run_delayed_prefill_cancellation(
            vllm_router_rs::config::KvConnector::Nixl,
            serde_json::json!({
                "remote_engine_id": "P-engine",
                "do_remote_prefill": false
            }),
            false,
        )
        .await;
        assert_eq!(
            recorded.len(),
            0,
            "Rejection should not be sent when do_remote_prefill is false"
        );
    }

    #[tokio::test]
    async fn test_cancellation_during_prefill_null_kv_params_sends_rejection() {
        let recorded = run_delayed_prefill_cancellation(
            vllm_router_rs::config::KvConnector::Mooncake,
            serde_json::Value::Null,
            true,
        )
        .await;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0]["kv_transfer_params"]["do_remote_prefill"], true);
        assert!(recorded[0]["kv_transfer_params"]["transfer_id"].is_string());
    }

    #[tokio::test]
    async fn test_prefill_invalid_json_with_transfer_id_fires_rejection() {
        use axum::{
            body::Body,
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let rejections = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let rejections_clone = rejections.clone();
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let decode_calls_clone = decode_calls.clone();

        async fn prefill_invalid_json() -> (StatusCode, axum::response::Response) {
            (
                StatusCode::OK,
                axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(Body::from("not-valid-json-response"))
                    .unwrap(),
            )
        }

        async fn decode_gen(
            State(calls): State<Arc<AtomicUsize>>,
            Json(_body): Json<Value>,
        ) -> Json<Value> {
            calls.fetch_add(1, Ordering::SeqCst);
            json!({"choices": [{"text": "answer"}]}).into()
        }

        async fn reject_handler(
            State(rejections): State<Arc<tokio::sync::Mutex<Vec<Value>>>>,
            Json(body): Json<Value>,
        ) -> StatusCode {
            rejections.lock().await.push(body);
            StatusCode::ACCEPTED
        }

        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill_invalid_json))
            .route(
                "/d/v1/chat/completions",
                post(decode_gen).with_state(decode_calls_clone),
            )
            .route(
                "/d/v1/kv_transfer/reject",
                post(reject_handler).with_state(rejections_clone),
            );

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
            kv_connector: vllm_router_rs::config::KvConnector::Mooncake,
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };

        let app_context = vllm_router_rs::server::AppContext::new(
            config.clone(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap();
        let router = RouterFactory::create_router(&std::sync::Arc::new(app_context))
            .await
            .unwrap();

        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": false
        });

        // Request fails during prefill JSON parsing
        let response = router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
            .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);

        // Verify Decode never received generation POST
        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);

        // Verify rejection was sent using the known Mooncake transfer_id despite invalid JSON
        let recorded = rejections.lock().await;
        assert_eq!(
            recorded.len(),
            1,
            "Rejection must be sent for Mooncake transfer_id on invalid JSON prefill response"
        );
        assert_eq!(recorded[0]["kv_transfer_params"]["do_remote_prefill"], true);
        assert!(recorded[0]["kv_transfer_params"]["transfer_id"].is_string());

        server.abort();
    }

    #[tokio::test]
    async fn test_prefill_2xx_body_read_failure_with_transfer_id_fires_rejection() {
        use axum::{
            body::Body,
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let rejections = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let rejections_clone = rejections.clone();
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let decode_calls_clone = decode_calls.clone();

        // Prefill server responds with HTTP 200 headers,
        // but stream aborts with error so read_prefill_body fails.
        async fn prefill_truncated_body() -> axum::response::Response {
            let chunks: Vec<std::io::Result<bytes::Bytes>> = vec![
                Ok(bytes::Bytes::from("start")),
                Err(std::io::Error::new(
                    std::io::ErrorKind::ConnectionReset,
                    "premature stream EOF",
                )),
            ];
            axum::response::Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(Body::from_stream(futures_util::stream::iter(chunks)))
                .unwrap()
        }

        async fn decode_gen(
            State(calls): State<Arc<AtomicUsize>>,
            Json(_body): Json<Value>,
        ) -> Json<Value> {
            calls.fetch_add(1, Ordering::SeqCst);
            json!({"choices": [{"text": "answer"}]}).into()
        }

        async fn reject_handler(
            State(rejections): State<Arc<tokio::sync::Mutex<Vec<Value>>>>,
            Json(body): Json<Value>,
        ) -> StatusCode {
            rejections.lock().await.push(body);
            StatusCode::ACCEPTED
        }

        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill_truncated_body))
            .route(
                "/d/v1/chat/completions",
                post(decode_gen).with_state(decode_calls_clone),
            )
            .route(
                "/d/v1/kv_transfer/reject",
                post(reject_handler).with_state(rejections_clone),
            );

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
            kv_connector: vllm_router_rs::config::KvConnector::Mooncake,
            disable_retries: true,
            disable_circuit_breaker: true,
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };

        let app_context = vllm_router_rs::server::AppContext::new(
            config.clone(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap();
        let router = RouterFactory::create_router(&std::sync::Arc::new(app_context))
            .await
            .unwrap();

        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": false
        });

        // Request fails during prefill body read
        let response = router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);

        // Verify Decode never received generation POST
        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);

        // Guard dropped on prefill body error must fire rejection to companion decode endpoint
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        let recorded = rejections.lock().await;
        assert_eq!(
            recorded.len(),
            1,
            "Rejection must be fired when prefill 2xx body read fails"
        );
        assert_eq!(recorded[0]["kv_transfer_params"]["do_remote_prefill"], true);
        assert!(recorded[0]["kv_transfer_params"]["transfer_id"].is_string());

        server.abort();
    }

    #[tokio::test]
    async fn test_explicit_false_followed_by_decode_non_2xx_skips_rejection() {
        use axum::{
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let rejections = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let rejections_clone = rejections.clone();
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let decode_calls_clone = decode_calls.clone();

        async fn prefill_explicit_false() -> Json<Value> {
            json!({
                "kv_transfer_params": {
                    "remote_engine_id": "P-engine",
                    "do_remote_prefill": false
                },
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11
                }
            })
            .into()
        }

        async fn decode_rejects_503(
            State(calls): State<Arc<AtomicUsize>>,
            Json(_body): Json<Value>,
        ) -> (StatusCode, Json<Value>) {
            calls.fetch_add(1, Ordering::SeqCst);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "decode overloaded"})),
            )
        }

        async fn reject_handler(
            State(rejections): State<Arc<tokio::sync::Mutex<Vec<Value>>>>,
            Json(body): Json<Value>,
        ) -> StatusCode {
            rejections.lock().await.push(body);
            StatusCode::ACCEPTED
        }

        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill_explicit_false))
            .route(
                "/d/v1/chat/completions",
                post(decode_rejects_503).with_state(decode_calls_clone),
            )
            .route(
                "/d/v1/kv_transfer/reject",
                post(reject_handler).with_state(rejections_clone),
            );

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

        let app_context = vllm_router_rs::server::AppContext::new(
            config.clone(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap();
        let router = RouterFactory::create_router(&std::sync::Arc::new(app_context))
            .await
            .unwrap();

        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": false
        });

        let response = router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(decode_calls.load(Ordering::SeqCst), 1);

        // Allow any background drop task to run if one were mistakenly spawned
        tokio::time::sleep(Duration::from_millis(100)).await;

        let recorded = rejections.lock().await;
        assert_eq!(
            recorded.len(),
            0,
            "Rejection must NOT be sent when prefill explicitly returned do_remote_prefill: false"
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_decode_non_2xx_headers_stalled_body_fires_rejection_immediately() {
        use axum::{
            body::Body,
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use bytes::Bytes;
        use serde_json::{json, Value};
        use std::{convert::Infallible, sync::Arc, task::Poll, time::Duration};

        let rejections = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let rejections_clone = rejections.clone();
        let reject_received = Arc::new(tokio::sync::Notify::new());
        let reject_received_clone = reject_received.clone();

        async fn prefill_remote_true() -> Json<Value> {
            json!({
                "kv_transfer_params": {
                    "remote_engine_id": "P-engine",
                    "do_remote_prefill": true,
                    "remote_block_ids": [1, 2, 3]
                },
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11
                }
            })
            .into()
        }

        async fn decode_503_stalled_body() -> axum::response::Response {
            // Send 503 headers immediately, then stall the error body stream forever
            let stream =
                futures_util::stream::poll_fn(
                    |_| Poll::Pending::<Option<Result<Bytes, Infallible>>>,
                );
            axum::response::Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .header("content-type", "application/json")
                .body(Body::from_stream(stream))
                .unwrap()
        }

        type RejectionState = (
            Arc<tokio::sync::Mutex<Vec<Value>>>,
            Arc<tokio::sync::Notify>,
        );

        async fn reject_handler(
            State((rejections, notified)): State<RejectionState>,
            Json(body): Json<Value>,
        ) -> StatusCode {
            rejections.lock().await.push(body);
            notified.notify_one();
            StatusCode::ACCEPTED
        }

        let app = Router::new()
            .route("/p/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/p/v1/chat/completions", post(prefill_remote_true))
            .route("/d/v1/chat/completions", post(decode_503_stalled_body))
            .route(
                "/d/v1/kv_transfer/reject",
                post(reject_handler).with_state((rejections_clone, reject_received_clone)),
            );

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

        let app_context = vllm_router_rs::server::AppContext::new(
            config.clone(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap();
        let router = Arc::new(
            RouterFactory::create_router(&std::sync::Arc::new(app_context))
                .await
                .unwrap(),
        );

        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": false
        });

        let req_router = router.clone();
        let req_handle = tokio::spawn(async move {
            req_router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
                .await
        });

        // Rejection must fire immediately upon receiving 503 headers, while error body is still stalled
        tokio::time::timeout(Duration::from_secs(2), reject_received.notified())
            .await
            .expect("Rejection was not fired immediately on non-2xx headers");

        let recorded = rejections.lock().await;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0]["kv_transfer_params"]["do_remote_prefill"], true);

        req_handle.abort();
        server.abort();
    }

    #[test]
    fn cli_documents_prefill_bypass_policies() {
        use clap::ValueEnum;
        let row = include_str!("../../docs/cli_reference.md")
            .lines()
            .find(|line| line.starts_with("| `--pd-bypass-policy`"))
            .unwrap();
        let names: Vec<_> = row.split(['`', ',', ' ']).collect();
        for policy in Policy::value_variants() {
            assert!(names.contains(&policy.to_possible_value().unwrap().get_name()));
        }
    }
}
