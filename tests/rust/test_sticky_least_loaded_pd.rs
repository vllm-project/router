#![cfg(all(feature = "cpu", feature = "ready"))]

//! End-to-end tests for the `sticky_least_loaded` policy in vLLM P/D
//! disaggregation mode.
//!
//! A real `VllmPrefillDecode` router fronts two prefill and two decode mock
//! workers, with `sticky_least_loaded` as both the prefill and the decode
//! policy. The tests check that the `X-Session-ID` header reaches both
//! policies on the request path: every turn of a session goes to the same
//! prefill and decode worker, new sessions are balanced across workers, and
//! `/finish_session` releases the session on both roles.

mod common;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod sticky_least_loaded_pd_tests {
    use super::common;
    use axum::body::Body;
    use axum::extract::Request;
    use axum::Router;
    use common::mock_worker::{
        clear_captured_requests, get_captured_requests, HealthStatus, MockWorker, MockWorkerConfig,
        WorkerType,
    };
    use serde_json::json;
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;
    use tower::ServiceExt;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig, RoutingMode};
    use vllm_router_rs::policies::{LoadBalancingPolicy, PrefillLoad, StickyLeastLoadedPolicy};
    use vllm_router_rs::routers::RouterFactory;
    use vllm_router_rs::server::AppContext;

    fn make_sticky_pd_config(
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
    ) -> RouterConfig {
        RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: Some(PolicyConfig::StickyLeastLoaded),
                decode_policy: Some(PolicyConfig::StickyLeastLoaded),
                discovery_address: None,
            },
            policy: PolicyConfig::StickyLeastLoaded,
            port: 0,
            request_timeout_secs: 10,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            max_concurrent_requests: 64,
            queue_size: 0,
            profile_timeout_secs: 30,
            ..RouterConfig::default()
        }
    }

    /// Router over 2 prefill + 2 decode mock workers.
    struct PdFixture {
        app: Router,
        context: Arc<AppContext>,
        prefill_ports: Vec<u16>,
        decode_ports: Vec<u16>,
        workers: Vec<MockWorker>,
    }

    impl PdFixture {
        async fn start() -> Self {
            Self::start_with_prefill_delay(0).await
        }

        /// Each prefill worker holds every request for `prefill_delay_ms`.
        async fn start_with_prefill_delay(prefill_delay_ms: u64) -> Self {
            let mut workers = Vec::new();
            let mut prefill_urls = Vec::new();
            let mut decode_urls = Vec::new();
            for worker_type in [
                WorkerType::Prefill,
                WorkerType::Prefill,
                WorkerType::Decode,
                WorkerType::Decode,
            ] {
                let is_prefill = matches!(worker_type, WorkerType::Prefill);
                let mut worker = MockWorker::new(MockWorkerConfig {
                    port: 0,
                    worker_type,
                    health_status: HealthStatus::Healthy,
                    response_delay_ms: if is_prefill { prefill_delay_ms } else { 0 },
                    fail_rate: 0.0,
                });
                let url = worker.start().await.unwrap();
                clear_captured_requests(port_of(&url));
                if is_prefill {
                    prefill_urls.push(url);
                } else {
                    decode_urls.push(url);
                }
                workers.push(worker);
            }

            let config = make_sticky_pd_config(
                prefill_urls.iter().map(|u| (u.clone(), None)).collect(),
                decode_urls.clone(),
            );
            let context = common::create_test_context(config.clone());
            let router = RouterFactory::create_router(&context).await.unwrap();
            // Share the router's context so /finish_session reaches its PolicyRegistry.
            let app = common::test_app::create_test_app_with_context(
                Arc::from(router),
                Arc::clone(&context),
                &config,
            );

            Self {
                app,
                context,
                prefill_ports: prefill_urls.iter().map(|u| port_of(u)).collect(),
                decode_ports: decode_urls.iter().map(|u| port_of(u)).collect(),
                workers,
            }
        }

        fn policy(&self, prefill: bool) -> Arc<dyn LoadBalancingPolicy> {
            if prefill {
                self.context.policy_registry.get_prefill_policy()
            } else {
                self.context.policy_registry.get_decode_policy()
            }
        }

        fn active_sessions(&self, prefill: bool) -> usize {
            let policy = self.policy(prefill);
            assert_eq!(policy.name(), "sticky_least_loaded");
            policy
                .as_any()
                .downcast_ref::<StickyLeastLoadedPolicy>()
                .expect("sticky_least_loaded policy")
                .active_session_count()
        }

        async fn send(&self, request: Request<Body>) -> u16 {
            self.app
                .clone()
                .oneshot(request)
                .await
                .unwrap()
                .status()
                .as_u16()
        }

        /// Send one /v1/completions turn and return the (prefill, decode)
        /// worker ports that served it.
        async fn completion(&self, session_id: Option<&str>, prompt: &str) -> (u16, u16) {
            let before = self.served_counts();
            let mut request = Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json");
            if let Some(session_id) = session_id {
                request = request.header("x-session-id", session_id);
            }
            let body = json!({"model": "mock-model", "prompt": prompt, "max_tokens": 4});
            let request = request
                .body(Body::from(serde_json::to_string(&body).unwrap()))
                .unwrap();
            assert_eq!(self.send(request).await, 200);

            let after = self.served_counts();
            let served = |ports: &[u16]| -> u16 {
                let hit: Vec<u16> = ports
                    .iter()
                    .copied()
                    .filter(|p| after[p] > before[p])
                    .collect();
                assert_eq!(hit.len(), 1, "expected exactly one worker, got {:?}", hit);
                hit[0]
            };
            (served(&self.prefill_ports), served(&self.decode_ports))
        }

        /// A /v1/completions request of one session, sent without waiting
        /// for its answer.
        fn spawn_completion(
            &self,
            session_id: &str,
            prompt: String,
        ) -> tokio::task::JoinHandle<u16> {
            let body = json!({"model": "mock-model", "prompt": prompt, "max_tokens": 4});
            self.spawn_request(session_id, body)
        }

        /// A /v1/completions request of one session with this body, sent
        /// without waiting for its answer.
        fn spawn_request(
            &self,
            session_id: &str,
            body: serde_json::Value,
        ) -> tokio::task::JoinHandle<u16> {
            let app = self.app.clone();
            let request = Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .header("x-session-id", session_id)
                .body(Body::from(serde_json::to_string(&body).unwrap()))
                .unwrap();
            tokio::spawn(async move { app.oneshot(request).await.unwrap().status().as_u16() })
        }

        async fn finish_session(&self, session_id: &str) {
            let request = Request::builder()
                .method("POST")
                .uri(format!("/finish_session?session_id={}", session_id))
                .body(Body::empty())
                .unwrap();
            assert_eq!(self.send(request).await, 200);
        }

        fn served_counts(&self) -> HashMap<u16, usize> {
            self.prefill_ports
                .iter()
                .chain(&self.decode_ports)
                .map(|&port| {
                    let n = get_captured_requests(port)
                        .iter()
                        .filter(|r| r.path == "/v1/completions")
                        .count();
                    (port, n)
                })
                .collect()
        }

        async fn stop(mut self) {
            for worker in &mut self.workers {
                worker.stop().await;
            }
        }
    }

    /// Wait until the policy holds `sessions` sessions: each request is
    /// placed at admission, long before its prefill answers.
    async fn wait_for_sessions(policy: &StickyLeastLoadedPolicy, sessions: usize) {
        for _ in 0..500 {
            if policy.active_session_count() == sessions {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("{sessions} sessions were not placed within 5 s");
    }

    /// Wait until the worker on `port` has received `requests` completions.
    /// A worker records each request when it arrives, and the router sends a
    /// prefill only once it has admitted and charged it.
    async fn wait_for_requests(fx: &PdFixture, port: u16, requests: usize) {
        for _ in 0..500 {
            if fx.served_counts()[&port] == requests {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("port {port} did not receive {requests} requests within 5 s");
    }

    fn port_of(url: &str) -> u16 {
        url.rsplit(':').next().unwrap().parse().unwrap()
    }

    #[tokio::test]
    async fn test_pd_sessions_stick_and_balance_on_both_roles() {
        let fx = PdFixture::start().await;
        let sessions = ["session-a", "session-b", "session-c", "session-d"];

        let mut assigned: HashMap<&str, (u16, u16)> = HashMap::new();
        for turn in 0..3 {
            for session in sessions {
                // The prompt changes every turn: only the header identifies the session.
                let pair = fx
                    .completion(Some(session), &format!("{} turn {}", session, turn))
                    .await;
                let first = *assigned.entry(session).or_insert(pair);
                assert_eq!(pair, first, "{} moved on turn {}", session, turn);
            }
        }

        // New sessions go to the least-loaded worker, so 4 sessions split 2/2
        // across the two prefill workers and across the two decode workers.
        for (prefill, ports) in [(true, &fx.prefill_ports), (false, &fx.decode_ports)] {
            for port in ports {
                let n = assigned
                    .values()
                    .filter(|(p, d)| if prefill { p == port } else { d == port })
                    .count();
                assert_eq!(n, 2, "worker port {} has {} sessions", port, n);
            }
            assert_eq!(fx.active_sessions(prefill), sessions.len());
        }

        // /finish_session releases the session on both the prefill and decode policy.
        for session in sessions {
            fx.finish_session(session).await;
        }
        assert_eq!(fx.active_sessions(true), 0);
        assert_eq!(fx.active_sessions(false), 0);

        fx.stop().await;
    }

    /// Token mode on the request path: the router sizes each prefill from
    /// its body and charges it until the prefill answers, so new sessions
    /// avoid the worker that is busy with a large prompt.
    #[tokio::test]
    async fn test_pd_token_mode_places_new_sessions_by_inflight_prompt_tokens() {
        let fx = PdFixture::start_with_prefill_delay(3000).await;
        let policy = Arc::new(
            StickyLeastLoadedPolicy::with_expiration_secs(7200)
                .with_prefill_load(PrefillLoad::Tokens),
        );
        fx.context
            .policy_registry
            .set_prefill_policy(Arc::clone(&policy) as Arc<dyn LoadBalancingPolicy>);
        let prefill_urls: Vec<String> = fx
            .prefill_ports
            .iter()
            .map(|port| format!("http://127.0.0.1:{port}"))
            .collect();
        let sessions_on = |url: &str| policy.active_count_for(url);

        // A large first turn holds one prefill worker.
        let big = fx.spawn_completion("big", "x".repeat(40_000));
        wait_for_sessions(&policy, 1).await;
        let busy = prefill_urls
            .iter()
            .position(|url| sessions_on(url) == 1)
            .expect("the big session is placed");

        // Three small sessions arrive while it runs. All of them go to the
        // other worker. Session counts would put one of the last two on the
        // busy worker: the counts tie at 1 against 1 after the first.
        let mut handles = vec![big];
        for (placed, session) in [(2, "small-1"), (3, "small-2"), (4, "small-3")] {
            handles.push(fx.spawn_completion(session, "hi".to_string()));
            wait_for_sessions(&policy, placed).await;
        }
        for handle in handles {
            assert_eq!(handle.await.unwrap(), 200);
        }
        assert_eq!(sessions_on(&prefill_urls[busy]), 1);
        assert_eq!(sessions_on(&prefill_urls[1 - busy]), 3);

        fx.stop().await;
    }

    /// A sticky session that repeats its request with
    /// `skip_reading_prefix_cache: true` has its worker compute the whole
    /// prompt again. Token mode charges the repeat all of it, so a new session
    /// avoids that worker. Credited by the body it shares with the session's
    /// previous request, the repeat would add almost nothing, and the new
    /// session would go to that worker.
    #[tokio::test]
    async fn test_pd_token_mode_charges_a_repeat_that_skips_the_prefix_cache() {
        let fx = PdFixture::start_with_prefill_delay(5000).await;
        let policy = Arc::new(
            StickyLeastLoadedPolicy::with_expiration_secs(7200)
                .with_prefill_load(PrefillLoad::Tokens),
        );
        fx.context
            .policy_registry
            .set_prefill_policy(Arc::clone(&policy) as Arc<dyn LoadBalancingPolicy>);
        let prefill_urls: Vec<String> = fx
            .prefill_ports
            .iter()
            .map(|port| format!("http://127.0.0.1:{port}"))
            .collect();
        let sessions_on = |url: &str| policy.active_count_for(url);

        // About 10K prompt tokens hold one prefill worker, 15K the other.
        let prompt = "x".repeat(40_000);
        let mut handles = vec![fx.spawn_completion("big", prompt.clone())];
        wait_for_sessions(&policy, 1).await;
        let busy = prefill_urls
            .iter()
            .position(|url| sessions_on(url) == 1)
            .expect("the big session is placed");
        handles.push(fx.spawn_completion("medium", "x".repeat(60_000)));
        wait_for_sessions(&policy, 2).await;
        assert_eq!(sessions_on(&prefill_urls[1 - busy]), 1);

        // The big session sends its request again, skipping the prefix
        // cache. It stays on its worker, which now has 20K tokens to compute.
        let repeat = json!({
            "model": "mock-model",
            "prompt": prompt,
            "max_tokens": 4,
            "skip_reading_prefix_cache": true
        });
        handles.push(fx.spawn_request("big", repeat));
        wait_for_requests(&fx, fx.prefill_ports[busy], 2).await;

        // A new session goes to the worker with 15K.
        handles.push(fx.spawn_completion("new", "hi".to_string()));
        wait_for_sessions(&policy, 3).await;
        for handle in handles {
            assert_eq!(handle.await.unwrap(), 200);
        }
        assert_eq!(sessions_on(&prefill_urls[busy]), 1);
        assert_eq!(sessions_on(&prefill_urls[1 - busy]), 2);

        fx.stop().await;
    }

    #[tokio::test]
    async fn test_pd_requests_without_session_header_are_not_tracked() {
        let fx = PdFixture::start().await;

        let mut prefill_ports = HashSet::new();
        for i in 0..4 {
            let (prefill, _) = fx.completion(None, &format!("stateless {}", i)).await;
            prefill_ports.insert(prefill);
        }

        // Requests are still served, but no session state is recorded.
        assert!(!prefill_ports.is_empty());
        assert_eq!(fx.active_sessions(true), 0);
        assert_eq!(fx.active_sessions(false), 0);

        fx.stop().await;
    }
}
