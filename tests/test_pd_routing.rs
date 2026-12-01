#[cfg(test)]
mod test_pd_routing {
    use vllm_router_rs::config::{
        CircuitBreakerConfig, ConnectionMode, PolicyConfig, RetryConfig, RouterConfig, RoutingMode,
    };
    use vllm_router_rs::routers::RouterFactory;

    // ========================================================================
    // Phase 1: Basic PD Components and Router Creation
    // ========================================================================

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
                policy,
                host: "127.0.0.1".to_string(),
                port: 3001,
                max_payload_size: 1024 * 1024,
                request_timeout_secs: 60,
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
                health_check: vllm_router_rs::config::HealthCheckConfig::default(),
                program_scheduling: None,
                enable_igw: false,
                rate_limit_tokens_per_second: None,
                connection_mode: ConnectionMode::Http,
                history_backend: vllm_router_rs::config::HistoryBackend::Memory,
                enable_profiling: false,
                profile_timeout_secs: 30,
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

    /// `power_of_two` over HTTP prefills that do not answer `/get_load` (stock
    /// vLLM serves `/load` with `server_load`, not `/get_load` with `load`):
    /// the poll must leave no sample, so selection runs on the router's own
    /// in-flight counter. One prefill holds its request while the next poll
    /// runs; the eight requests after that must all go to the idle one.
    #[tokio::test]
    async fn pd_power_of_two_uses_local_prefill_load_when_the_load_poll_fails() {
        use axum::{
            extract::State,
            http::{Method, StatusCode},
            routing::get,
            routing::post,
            Json, Router,
        };
        use serde_json::{json, Value};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        #[derive(Default)]
        struct Counts {
            held: AtomicUsize,
            idle: AtomicUsize,
        }

        async fn prefill_idle(State(counts): State<Arc<Counts>>) -> Json<Value> {
            counts.idle.fetch_add(1, Ordering::SeqCst);
            Json(json!({
                "kv_transfer_params": {"remote_engine_id": "P", "do_remote_prefill": true},
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }))
        }

        async fn prefill_held(State(counts): State<Arc<Counts>>) {
            counts.held.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<()>().await
        }

        async fn decode() -> Json<Value> {
            Json(json!({
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }))
        }

        let counts = Arc::new(Counts::default());
        let app = Router::new()
            .route("/held/health", get(|| async { "ok" }))
            .route("/idle/health", get(|| async { "ok" }))
            .route("/d/health", get(|| async { "ok" }))
            .route("/held/v1/chat/completions", post(prefill_held))
            .route("/idle/v1/chat/completions", post(prefill_idle))
            .route("/d/v1/chat/completions", post(decode))
            .with_state(counts.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![
                    (format!("{base}/held"), None),
                    (format!("{base}/idle"), None),
                ],
                decode_urls: vec![format!("{base}/d")],
                prefill_policy: Some(PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 5,
                }),
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::Random,
            host: "127.0.0.1".to_string(),
            port: 3001,
            max_payload_size: 1024 * 1024,
            request_timeout_secs: 60,
            worker_startup_timeout_secs: 5,
            // Poll interval of the P/D load monitor.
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
            disable_retries: true,
            disable_circuit_breaker: true,
            health_check: vllm_router_rs::config::HealthCheckConfig::default(),
            program_scheduling: None,
            enable_igw: false,
            rate_limit_tokens_per_second: None,
            connection_mode: ConnectionMode::Http,
            history_backend: vllm_router_rs::config::HistoryBackend::Memory,
            enable_profiling: false,
            profile_timeout_secs: 30,
            kv_connector: vllm_router_rs::config::KvConnector::Nixl,
        };
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let context = Arc::new(
            vllm_router_rs::server::AppContext::new(config, client, 64, None, vec![]).unwrap(),
        );
        let router: Arc<dyn vllm_router_rs::routers::RouterTrait> =
            Arc::from(RouterFactory::create_router(&context).await.unwrap());
        // Let the load monitor run its first pass (no `/get_load` here).
        tokio::time::sleep(Duration::from_millis(300)).await;

        let request = json!({"model": "test", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4});
        let mut held = None;
        for _ in 0..32 {
            let mut pending = Box::pin(router.route_transparent(
                None,
                "/v1/chat/completions",
                &Method::POST,
                request.clone(),
            ));
            tokio::select! {
                response = &mut pending => assert_eq!(response.status(), StatusCode::OK),
                _ = tokio::time::sleep(Duration::from_millis(100)) => {
                    held = Some(pending);
                    break;
                }
            }
        }
        assert!(held.is_some(), "no request reached the held prefill");
        assert_eq!(counts.held.load(Ordering::SeqCst), 1);
        let idle_before = counts.idle.load(Ordering::SeqCst);

        // One request sits on the held prefill while the monitor polls again.
        // A poll that records "0" for a worker that did not answer would hide
        // that request from the next decisions.
        tokio::time::sleep(Duration::from_millis(1300)).await;

        // One at a time, as in the gRPC twin: every request that lands on the
        // idle prefill finishes before the next decision, so the held prefill
        // (one request in flight) must never be the lighter one.
        for _ in 0..8 {
            let response = router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, request.clone())
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(
            counts.held.load(Ordering::SeqCst),
            1,
            "the held prefill was picked again although it already serves a request"
        );
        assert_eq!(counts.idle.load(Ordering::SeqCst), idle_before + 8);
        drop(held);
        server.abort();
    }
}
