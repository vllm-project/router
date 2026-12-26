use super::*;
use crate::program_scheduling::ProgramBindingStrategy;
use serde_json::json;

async fn program_fixture() -> HttpKvFixture {
    let ids = vec![1, 2, 3, 4, 5, 6];
    let mut fixture = http_kv_fixture([vec![ids.clone()], vec![ids]], 0, true).await;
    fixture.router.program_scheduler =
        Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            max_active_programs_per_target: 1,
            capacity_first_binding: true,
            binding_strategy: ProgramBindingStrategy::KvAware,
            ..Default::default()
        })));
    fixture
}

#[tokio::test]
async fn stale_candidate_reused_by_another_model_never_receives_a_render() {
    let fixture = program_fixture().await;
    let router = &fixture.router;
    let scheduler = router.program_scheduler.as_ref().unwrap();
    let pool = router.resolved_program_model_pool(Some("alias"));
    let key = &pool.scheduler_key;
    scheduler.sync_target_snapshot(key, router.program_targets_for_model(&pool));
    let identity = ProgramIdentity::from_request(None, Some(&program_chat("alias")), Some(key))
        .unwrap()
        .unwrap();
    let eligibility = placement::RegularEligibility {
        registry: router.worker_registry.clone(),
        model: pool.registry_model().map(str::to_owned),
    };
    let turn = scheduler
        .register(identity, 6.into(), None, Some(Arc::new(eligibility)))
        .unwrap();
    let task = turn.binding_task().unwrap().unwrap();
    assert_eq!(task.candidates().len(), 2);
    let replaced = fixture.workers[1].url();
    router.worker_registry.register(Arc::new(
        BasicWorker::new(replaced.into(), WorkerType::Regular)
            .with_labels(HashMap::from([("model_id".into(), "other".into())])),
    ));
    let body = json!({"model":"alias","input":"private prompt"});
    let placement = TransparentInputs {
        router,
        headers: None,
        body: &body,
        path: "/v1/responses",
        cache: Default::default(),
    };
    let scorer = ProgramPlacement {
        router,
        model_pool: &pool,
        model: Some("alias"),
        lora_name: None,
        cache_salt: None,
        skip_read: false,
        inputs: Inputs::Http(&placement),
    };
    let score = || scheduler.recommend(&task, None, Some(&scorer));
    let proposal = score().await.unwrap().unwrap();
    let winner = fixture.workers[0].url();
    assert_eq!(proposal.target, winner);
    assert!(router
        .program_worker(replaced, pool.registry_model())
        .is_none());
    {
        let calls = fixture.calls.lock();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1, "/v1/responses/render");
    }
    // Same URL and model, different cache. Only a fresh comparison can commit.
    router.worker_registry.register(Arc::new(BasicWorker::new(
        winner.into(),
        WorkerType::Regular,
    )));
    assert!(!scheduler.commit_binding(&task, proposal));
    assert!(scheduler.commit_binding(&task, score().await.unwrap().unwrap()));
    assert_eq!(fixture.calls.lock().len(), 2);
}

#[tokio::test]
async fn replacement_during_render_retries_once_without_waiting_for_metrics() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Render<'a> {
        router: &'a Router,
        calls: AtomicUsize,
        swaps: usize,
    }
    #[async_trait::async_trait]
    impl HttpPlacementInputs for Render<'_> {
        async fn for_workers(
            &self,
            workers: &[Arc<dyn Worker>],
        ) -> Option<Arc<crate::policies::WorkerTokenInputs>> {
            if self.calls.fetch_add(1, Ordering::Relaxed) < self.swaps {
                self.router
                    .worker_registry
                    .register(Arc::new(BasicWorker::new(
                        workers[0].url().into(),
                        WorkerType::Regular,
                    )));
            }
            None
        }
    }

    for swaps in 0..=2 {
        let fixture = program_fixture().await;
        let router = &fixture.router;
        let scheduler = router.program_scheduler.as_ref().unwrap();
        let pool = router.resolved_program_model_pool(Some("alias"));
        let key = &pool.scheduler_key;
        scheduler.sync_target_snapshot(key, router.program_targets_for_model(&pool));
        let identity = ProgramIdentity::from_request(None, Some(&program_chat("alias")), Some(key))
            .unwrap()
            .unwrap();
        let eligibility = placement::RegularEligibility {
            registry: router.worker_registry.clone(),
            model: pool.registry_model().map(str::to_owned),
        };
        let render = Render {
            router,
            calls: AtomicUsize::new(0),
            swaps,
        };
        let scorer = ProgramPlacement {
            router,
            model_pool: &pool,
            model: Some("alias"),
            lora_name: None,
            cache_salt: None,
            skip_read: false,
            inputs: Inputs::Http(&render),
        };
        let turn = scheduler
            .register(identity, 6.into(), None, Some(Arc::new(eligibility)))
            .unwrap();
        let mut pending = Box::pin(scheduler.wait_dispatch(turn, Some(&scorer)));
        // A second invalidation in the same wakeup must yield instead of spinning.
        let result = futures::poll!(&mut pending);
        assert_eq!(render.calls.load(Ordering::Relaxed), (1 + swaps).min(2));
        if swaps == 2 {
            assert!(result.is_pending());
        } else {
            assert!(
                matches!(result, std::task::Poll::Ready(Ok(_))),
                "{result:?}"
            );
        }
    }
}

#[tokio::test]
async fn replacement_stops_queued_renders_and_tokenize_fallback() {
    let router = create_test_kv_router();
    let registry = router.worker_registry.clone();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = calls.clone();
    let app = axum::Router::new().fallback(move |uri: axum::http::Uri| {
        let mut seen = seen.lock();
        if seen.is_empty() {
            // Replace the pool before any /render responds. Eight probes can
            // already be running, but neither the ninth nor /tokenize may start.
            for old in registry.get_all() {
                registry.register(Arc::new(
                    BasicWorker::new(old.url().into(), WorkerType::Regular)
                        .with_labels(HashMap::from([("model_id".into(), "other".into())])),
                ));
            }
        }
        seen.push(uri.path().to_owned());
        async { StatusCode::NOT_FOUND }
    });
    let (base, server) = spawn_mock_http_worker(app).await;
    for rank in 0..9 {
        router.worker_registry.register(Arc::new(BasicWorker::new(
            format!("{base}/{rank}"),
            WorkerType::Regular,
        )));
    }
    let workers = router.worker_registry.get_all();
    prepare_http_kv_inputs(
        &router.client,
        &router.worker_registry,
        &workers,
        None,
        &program_chat("alias"),
        "/v1/chat/completions",
        None,
        Duration::from_secs(5),
        false,
    )
    .await;
    server.abort();
    let calls = calls.lock();
    assert_eq!(calls.len(), 8, "{calls:?}");
    assert!(calls
        .iter()
        .all(|p| p.ends_with("/render") && !p.starts_with("/8/")));
}

fn program_chat(model: &str) -> serde_json::Value {
    json!({
        "model":model, "messages":[{"role":"user","content":"hello"}],
        "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
    })
}

async fn route_fixture_chat(
    router: &Router,
    body: serde_json::Value,
    transparent: bool,
) -> Response {
    if transparent {
        router
            .route_transparent(None, "/v1/chat/completions", &Method::POST, body)
            .await
    } else {
        router
            .route_chat(None, &serde_json::from_value(body).unwrap(), None)
            .await
    }
}

#[tokio::test]
async fn queued_round_robin_skips_removed_worker_before_topology_refresh() {
    let mut fixture = program_fixture().await;
    let router = &mut fixture.router;
    let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
        max_active_programs_per_target: 1,
        capacity_first_binding: true,
        binding_strategy: ProgramBindingStrategy::ProgramRoundRobin,
        ..Default::default()
    }));
    router.program_scheduler = Some(scheduler.clone());
    let pool = router.resolved_program_model_pool(Some("alias"));
    let targets = router.program_targets_for_model(&pool);
    let mut holders = Vec::new();
    for id in ["a", "b"] {
        let mut body = program_chat("alias");
        body["vllm_xargs"]["agentic_context"]["program_id"] = json!(id);
        let identity = ProgramIdentity::from_request(None, Some(&body), Some(&pool.scheduler_key))
            .unwrap()
            .unwrap();
        holders.push(
            scheduler
                .acquire(identity, 16, &targets, None)
                .await
                .unwrap(),
        );
    }
    let mut pending = Box::pin(route_fixture_chat(router, program_chat("alias"), true));
    assert!(futures::poll!(&mut pending).is_pending());
    // The cursor wraps to the first holder before the next registry sync.
    router
        .worker_registry
        .remove_by_url(&holders[0].target_id)
        .unwrap();
    for dispatch in &holders {
        scheduler.complete(dispatch, true, true, None, None);
    }
    let worker = selected_http_worker(pending.await).await;
    assert_eq!(fixture.workers[worker].url(), holders[1].target_id);
}

#[tokio::test]
async fn regular_program_never_renders_or_dispatches_to_pd_workers() {
    let fixture = program_fixture().await;
    let router = &fixture.router;
    let decode = fixture.workers[0].url();
    let prefill = fixture.workers[1].url();
    router.worker_registry.register(Arc::new(
        BasicWorker::new(decode.into(), WorkerType::Decode).with_labels(HashMap::from([
            ("model_id".into(), "base".into()),
            ("served_model_aliases".into(), "alias".into()),
        ])),
    ));
    router.worker_registry.register(Arc::new(BasicWorker::new(
        prefill.into(),
        WorkerType::Prefill {
            bootstrap_port: None,
        },
    )));
    let response = route_fixture_chat(router, program_chat("alias"), true).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(fixture.calls.lock().is_empty());
    for model in [Some("base"), Some("missing"), None] {
        let pool = router.resolved_program_model_pool(model);
        assert!(router.program_targets_for_model(&pool).is_empty());
    }
    assert!(router.program_worker(decode, Some("base")).is_none());
    assert!(router.program_worker(prefill, None).is_none());
}

#[tokio::test]
async fn program_alias_limits_render_and_dispatch_to_declared_or_fallback_workers() {
    for (transparent, declared) in [(false, false), (true, false), (false, true), (true, true)] {
        let fixture = program_fixture().await;
        let router = &fixture.router;
        for (index, worker) in fixture.workers.iter().enumerate() {
            if index == 0 && !declared {
                continue;
            }
            let mut labels = HashMap::from([("model_id".into(), "base".into())]);
            if index == 0 {
                labels.insert("served_model_aliases".into(), "alias".into());
            }
            router.worker_registry.register(Arc::new(
                BasicWorker::new(worker.url().into(), WorkerType::Regular).with_labels(labels),
            ));
        }
        let response = route_fixture_chat(router, program_chat("alias"), transparent).await;
        assert_eq!(selected_http_worker(response).await, 0);
        assert!(fixture
            .calls
            .lock()
            .iter()
            .all(|(worker, _, _)| *worker == 0));
    }
}

#[tokio::test]
async fn canonical_completion_keeps_prefix_credit_for_binding_and_dispatch() {
    for raw in [false, true] {
        let fixture = program_fixture().await;
        let body = json!({
            "model":"model", "prompt":[1,2,3,4,5,6], "add_special_tokens":false,
            "vllm_xargs":{"agentic_context":{"program_id":"p","expected_resume":false}}
        });
        let request: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let response = if raw {
            fixture
                .router
                .route_completion_raw(
                    None,
                    Arc::new(request),
                    serde_json::to_vec(&body).unwrap().into(),
                    None,
                )
                .await
        } else {
            fixture.router.route_completion(None, &request, None).await
        };
        // Worker 0 carries extra load. Its four resident tokens must win
        // both the comparison and the prefill accounting on the bound rank.
        assert_eq!(selected_http_worker(response).await, 0);
        assert_eq!(fixture.loads.lock()[0].1.active_prefill_tokens, 2);
    }
}

#[tokio::test]
async fn native_model_override_leaves_kv_program_binding_and_accounting_available() {
    for transparent in [false, true] {
        let fixture = program_fixture().await;
        let router = &fixture.router;
        let model = fixture.workers[0].model_id();
        router
            .policy_registry
            .on_worker_added(model, Some("round_robin"));
        for identified in [false, true] {
            let mut body = program_chat(model);
            if !identified {
                body.as_object_mut().unwrap().remove("vllm_xargs");
            }
            let response = route_fixture_chat(router, body, transparent).await;
            let worker = selected_http_worker(response).await;
            let load = fixture.loads.lock().pop().unwrap().1;
            if identified {
                assert_eq!(worker, 0);
                assert_eq!(load.active_prefill_tokens, 2);
            } else {
                assert_eq!(load, LoadSample::default());
                assert_eq!(
                    fixture.calls.lock().len(),
                    1,
                    "native round robin skips rendering"
                );
            }
        }
    }
}

#[tokio::test]
async fn program_scores_rendered_inputs_despite_a_native_affinity_hit() {
    for transparent in [true, false] {
        let mut fixture = program_fixture().await;
        fixture.router.kv_aware_session_affinity_ttl_secs = Some(1800);
        let mut body = program_chat("model");
        if transparent {
            body.as_object_mut().unwrap().remove("messages");
            body["input"] = json!("hello");
        }
        let key = AffinityKey::from_identity(
            resolve_affinity_identity(None, IdentityFields::from_body(&body))
                .unwrap()
                .unwrap(),
            "model",
        );
        let policy = fixture.router.policy_registry.get_default_policy();
        let kv = kv_aware_ops(policy.as_ref()).unwrap();
        let receipt = kv
            .select_worker_with_receipt(&fixture.workers[1..], None, None, None, Some(&key), &[])
            .unwrap();
        drop(RequestLoadGuard::from_selection(
            fixture.workers[1].clone(),
            Some((receipt, None)),
            true,
        ));
        assert!(kv.has_affinity(&fixture.workers, None, None, &key));
        let router = &fixture.router;
        let response = if transparent {
            router
                .route_transparent(None, "/v1/responses", &Method::POST, body)
                .await
        } else {
            // The affinity target is healthy but full. Scoring only renders the other rank.
            let scheduler = router.program_scheduler.as_ref().unwrap();
            let pool = router.resolved_program_model_pool(Some("model"));
            let id = ProgramIdentity::from_request(
                None,
                Some(&json!({
                    "vllm_xargs":{"agentic_context":{"program_id":"holder"}}
                })),
                Some(&pool.scheduler_key),
            )
            .unwrap()
            .unwrap();
            let holder = scheduler
                .acquire(id, 1, &Router::program_targets(&fixture.workers[1..]), None)
                .await
                .unwrap();
            let response = router
                .route_chat(None, &serde_json::from_value(body).unwrap(), None)
                .await;
            scheduler.complete(&holder, true, true, None, None);
            response
        };
        assert_eq!(selected_http_worker(response).await, 0);
        assert_eq!(fixture.loads.lock()[0].1.active_prefill_tokens, 2);
        assert_eq!(
            fixture
                .calls
                .lock()
                .iter()
                .filter(|(_, path, _)| path.ends_with("/render"))
                .count(),
            if transparent { 2 } else { 1 },
        );
    }
}

#[tokio::test]
async fn program_slow_render_obeys_admission_deadline_and_preserves_load_estimate() {
    for admission_expires_first in [true, false] {
        let mut fixture = http_kv_fixture([vec![vec![1; 16]], vec![]], 0, true).await;
        let router = &mut fixture.router;
        let short = Duration::from_millis(250);
        let long = Duration::from_secs(2);
        router.prefix_preparation_timeout = if admission_expires_first { long } else { short };
        router.retry_config.max_retries = 2;
        router.program_scheduler = Some(Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
            capacity_first_binding: true,
            binding_strategy: ProgramBindingStrategy::KvAware,
            queue_timeout: if admission_expires_first { short } else { long },
            ..Default::default()
        })));
        let response = route_fixture_chat(router, program_chat("model"), false).await;
        if admission_expires_first {
            assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                fixture.calls.lock().len(),
                2,
                "one render per worker, no retry"
            );
        } else {
            // The idle worker wins at 16 tokens vs (16 - 4) * 2 on the busy one.
            assert_eq!(selected_http_worker(response).await, 1);
            assert_eq!(fixture.loads.lock()[0].1.active_prefill_tokens, 16);
        }
    }
}
