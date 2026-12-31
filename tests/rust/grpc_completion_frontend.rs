#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;
#[path = "common/grpc_frontend_fixture.rs"]
mod fixture;
#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

use serde_json::json;
use vllm_router_rs::backend::EngineFrontend;
use vllm_router_rs::protocols::spec::CompletionRequest;

#[tokio::test]
async fn grpc_prefix_selection_uses_the_ids_actually_dispatched() {
    use axum::body::to_bytes;
    use kv_fixture::{KvPublisher, TOPIC};
    use std::collections::HashMap;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig, StaticKvEventSources};
    use vllm_router_rs::protocols::spec::ChatCompletionRequest;
    use vllm_router_rs::routers::http::router::Router;
    use vllm_router_rs::routers::RouterTrait;
    let model = fixture::model_fixture();
    let warm = common::mock_vllm_rs::MockVllmRsServer::spawn().await;
    let cold = common::mock_vllm_rs::MockVllmRsServer::spawn().await;
    let frontend = EngineFrontend::new();
    let bodies = [
        json!({"messages":[{"role":"user","content":"hello prefix"}]}),
        json!({"messages":[{"role":"user","content":[{"type":"text","text":"hello prefix"}]}]}),
        json!({"messages":[{"role":"user","content":"call f"},{"role":"assistant","content":"calling","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"done"}]}),
        json!({"messages":[{"role":"user","content":"a longer chat to truncate"}],"truncate_prompt_tokens":6}),
    ];
    for mut body in bodies.into_iter().chain(
        [
            json!({"prompt":[1,2,3,4,5,6,7,8],"truncate_prompt_tokens":6}),
            json!({"prompt":[1,2,3,4,5,6,7,8],"truncate_prompt_tokens":6,
                "vllm_xargs":{"agentic_context":{"program_id":"prefix","expected_resume":true}}}),
            json!({"prompt": "hello prefix"}),
            json!({"prompt": "a longer text to truncate", "truncate_prompt_tokens": 6}),
        ]
        .into_iter(),
    ) {
        body["model"] = json!(model.path().to_str().unwrap());
        let completion = body.get("prompt").is_some();
        let expected = if completion {
            let request: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
            let mut prepared = frontend.prepare_completions(&request).await.unwrap();
            assert_eq!(prepared.len(), 1);
            prepared.pop().unwrap().tokenized.token_ids
        } else {
            frontend
                .prepare(serde_json::from_value(body.clone()).unwrap())
                .await
                .unwrap()
                .tokenized
                .token_ids
        };
        if body.get("truncate_prompt_tokens").is_some() {
            assert_eq!(expected.len(), 6);
        }
        let publisher = KvPublisher::bind();
        let program = body.get("vllm_xargs").is_some();
        let config = RouterConfig {
            program_scheduling: program.then(|| {
                serde_json::from_value(json!({
                    "capacity_first_binding":true, "binding_strategy":"kv_aware"
                }))
                .unwrap()
            }),
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: HashMap::from([(
                    warm.grpc_url.clone(),
                    StaticKvEventSources {
                        endpoints: vec![publisher.endpoint.clone()],
                        replay_endpoints: Some(vec![publisher.replay_endpoint.clone()]),
                        topic: TOPIC.into(),
                        block_size: 2,
                        model: "mock-model".into(),
                        hybrid: Some(publisher.layout("mock-model", 2)),
                    },
                )])
                .into(),
            },
            disable_circuit_breaker: true,
            ..Default::default()
        };
        let context = common::create_test_context(config);
        let router = Router::new(vec![warm.grpc_url.clone(), cold.grpc_url.clone()], &context)
            .await
            .unwrap();
        let warm_worker = context.worker_registry.get_by_url(&warm.grpc_url).unwrap();
        warm_worker.increment_load();
        publisher
            .restore(&expected[..(expected.len() - 1) / 2 * 2], 2)
            .await;
        let before = warm.captured().len();
        let response = if completion {
            let request: CompletionRequest = serde_json::from_value(body).unwrap();
            router
                .route_typed_request(None, &request, "/v1/completions", None)
                .await
        } else {
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            router
                .route_typed_request(None, &request, "/v1/chat/completions", None)
                .await
        };
        assert!(response.status().is_success());
        to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        assert_eq!(warm.captured().len(), before + 1);
        assert!(cold.captured().is_empty());
        assert_eq!(warm.captured().last().unwrap().token_ids, expected.as_ref());
        assert_eq!(warm_worker.load(), 1);
        if program {
            assert_eq!(expected.as_ref(), &[3, 4, 5, 6, 7, 8]);
            let snapshot = router.scheduling_diagnostics().unwrap();
            assert!(snapshot["ranks"].as_array().unwrap().iter().any(|rank| {
                rank["target_id"] == warm.grpc_url
                    && rank["programs"][0]["segment_served_rounds"] == 1
            }));
        }
    }
}

#[tokio::test]
async fn grpc_completion_text_prompt_is_encoded_with_special_tokens_by_default() {
    let model = fixture::model_fixture();
    let frontend = EngineFrontend::new();
    let mut request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": "hello prefix",
    }))
    .unwrap();
    let prepared = frontend.prepare_completions(&request).await.unwrap();
    assert_eq!(prepared.len(), 1);
    let ids = &prepared[0].tokenized.token_ids;
    assert!(!ids.is_empty());
    // The fixture adds a BOS post-processor, so the default encode starts
    // with <s> (290).
    assert_eq!(ids[0], 290);

    request
        .other
        .insert("add_special_tokens".to_string(), json!(false));
    let prepared = frontend.prepare_completions(&request).await.unwrap();
    let ids = &prepared[0].tokenized.token_ids;
    assert!(!ids.is_empty());
    assert_ne!(ids[0], 290);
}

#[tokio::test]
async fn grpc_completion_batch_prepare_returns_one_request_per_prompt() {
    // Lowering is the fan-out unit Stage 3 will dispatch: a 2-prompt batch
    // prepares to 2 requests, in client order, each encoded separately.
    let model = fixture::model_fixture();
    let frontend = EngineFrontend::new();
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": ["first", "second"],
    }))
    .unwrap();
    let prepared = frontend.prepare_completions(&request).await.unwrap();
    assert_eq!(prepared.len(), 2);
    assert!(!prepared[0].tokenized.token_ids.is_empty());
    assert!(!prepared[1].tokenized.token_ids.is_empty());
    assert_ne!(
        prepared[0].tokenized.token_ids,
        prepared[1].tokenized.token_ids
    );

    let request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": [[1], [2, 3]],
    }))
    .unwrap();
    let prepared = frontend.prepare_completions(&request).await.unwrap();
    assert_eq!(prepared.len(), 2);
    assert_eq!(prepared[0].tokenized.token_ids.as_ref(), &[1]);
    assert_eq!(prepared[1].tokenized.token_ids.as_ref(), &[2, 3]);
}

#[tokio::test]
async fn grpc_completion_batched_prompts_are_rejected_before_tokenize() {
    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig};
    use vllm_router_rs::routers::http::router::Router;

    let model = fixture::model_fixture();
    let worker = common::mock_vllm_rs::MockVllmRsServer::spawn().await;
    let config = RouterConfig {
        policy: PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        disable_circuit_breaker: true,
        ..Default::default()
    };
    let context = common::create_test_context(config);
    let router = Router::new(vec![worker.grpc_url.clone()], &context)
        .await
        .unwrap();

    // Batched with a model: 400, and nothing is dispatched.
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": ["first", "second"],
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(
        String::from_utf8_lossy(&body).contains("batched prompts"),
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert!(worker.captured().is_empty());

    // Batched without a model: still 400, not 503. The batch check runs
    // before tokenizer resolution, so a batch is never tokenized first —
    // the old order reached resolution here and answered 503.
    let request: CompletionRequest =
        serde_json::from_value(json!({"prompt": ["first", "second"]})).unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/completions", None)
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(
        String::from_utf8_lossy(&body).contains("batched prompts"),
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert!(worker.captured().is_empty());
}

#[tokio::test]
async fn grpc_completion_text_prompt_bos_default_end_to_end() {
    use axum::body::to_bytes;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig};
    use vllm_router_rs::routers::http::router::Router;

    let model = fixture::model_fixture();
    let worker = common::mock_vllm_rs::MockVllmRsServer::spawn().await;
    let config = RouterConfig {
        policy: PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        disable_circuit_breaker: true,
        ..Default::default()
    };
    let context = common::create_test_context(config);
    let router = Router::new(vec![worker.grpc_url.clone()], &context)
        .await
        .unwrap();

    // Default (add_special_tokens omitted → true): the ids the worker
    // receives start with the fixture BOS token (290).
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": "hello prefix",
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/completions", None)
        .await;
    assert!(response.status().is_success());
    to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert_eq!(worker.captured().last().unwrap().token_ids[0], 290);

    // Explicit false: no BOS on the dispatched ids.
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "prompt": "hello prefix",
        "add_special_tokens": false,
    }))
    .unwrap();
    let response = router
        .route_typed_request(None, &request, "/v1/completions", None)
        .await;
    assert!(response.status().is_success());
    to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert_ne!(worker.captured().last().unwrap().token_ids[0], 290);
}

#[tokio::test]
async fn grpc_discovers_native_full_attention_without_layout_json() {
    assert_native_discovery(false).await;
}

#[tokio::test]
async fn grpc_discovers_dflash_without_requiring_earlier_draft_pages() {
    assert_native_discovery(true).await;
}

async fn assert_native_discovery(dflash: bool) {
    use axum::body::to_bytes;
    use common::mock_vllm_rs::MockVllmRsServer;
    use kv_fixture::KvPublisher;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig};
    use vllm_router_rs::routers::http::router::Router;

    let publisher = KvPublisher::bind_with_seed(42);
    let legacy_publisher = KvPublisher::bind();
    let warm = MockVllmRsServer::spawn_with_kv_event_sources(
        2,
        "served-alias",
        mock_kv_event_sources(&publisher, 2, Some(("served-alias", "sha256_cbor", dflash))),
    )
    .await;
    let cold = MockVllmRsServer::spawn_with_kv_event_sources(
        2,
        "",
        mock_kv_event_sources(&legacy_publisher, 2, None),
    )
    .await;
    let context = common::create_test_context(RouterConfig {
        policy: PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        disable_circuit_breaker: true,
        ..Default::default()
    });
    let router = Router::new(vec![warm.grpc_url.clone(), cold.grpc_url.clone()], &context)
        .await
        .unwrap();
    let warm_worker = context.worker_registry.get_by_url(&warm.grpc_url).unwrap();
    warm_worker.increment_load();
    let model = fixture::model_fixture();
    let cached = [1, 2, 3, 4, 5, 6, 7];
    let uncached = [11, 12, 13, 14, 15, 16, 17];
    publisher.restore(&cached[..6], 2).await;
    for ids in [cached, uncached] {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": model.path().to_str().unwrap(),
            "prompt": ids,
            "max_tokens": 1,
        }))
        .unwrap();
        let response = router
            .route_typed_request(None, &request, "/v1/completions", None)
            .await;
        assert!(response.status().is_success());
        to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    }
    // Only a verified native cache hit can outweigh the warm worker's load.
    assert_eq!(warm.captured().len(), 1);
    assert_eq!(warm.captured()[0].token_ids, cached);
    assert_eq!(cold.captured().len(), 1);
    assert_eq!(cold.captured()[0].token_ids, uncached);
}

fn mock_kv_event_sources(
    publisher: &kv_fixture::KvPublisher,
    block_size: u32,
    layout: Option<(&str, &str, bool)>,
) -> vllm_router_rs::backend::control::KvEventSourcesResponse {
    use vllm_router_rs::backend::{control::KvEventSourcesResponse, pb::KvEventSource};

    let kv_routing_capabilities = layout.map(|(model, hash, dflash)| {
        let mut capability = serde_json::to_value(publisher.layout(model, block_size)).unwrap();
        capability["adapters"] = json!([]);
        let rank = &mut capability["ranks"][0];
        rank["transfer"] = serde_json::Value::Null;
        rank["hash_algorithm"] = json!(hash);
        if dflash {
            // The final window starts at token 6. Only target pages are
            // needed for a six-token hit on this seven-token request.
            rank["declared_groups"] = json!(2);
            rank["speculative_tokens"] = json!(2);
            rank["tail_drop_groups"] = json!([]);
            rank["groups"].as_array_mut().unwrap().push(json!({
                "group_idx": 1, "kind": "sliding_window", "spec_type": "DFlashSlidingWindowSpec",
                "block_size": block_size, "sliding_window": 2, "prefix_cacheable": true,
                "prefix_replay_tokens": 0, "cache_role": "dflash"
            }));
        }
        serde_json::to_vec(&capability).unwrap()
    });
    KvEventSourcesResponse {
        sources: vec![KvEventSource {
            transport: "zmq".into(),
            endpoint: publisher.endpoint.clone(),
            replay_endpoint: publisher.replay_endpoint.clone(),
            topic: kv_fixture::TOPIC.into(),
            data_parallel_rank: Some(0),
            encoding: "msgpack".into(),
            schema_version: 1,
            ..Default::default()
        }],
        kv_routing_capabilities,
    }
}

#[tokio::test]
async fn grpc_hash_confirmation_uses_configured_api_key() {
    use common::mock_vllm_rs::{AuthorizationCheck, MockVllmRs, MockVllmRsServer};
    use vllm_router_rs::backend::pb::ParallelismInfo;
    use vllm_router_rs::config::{PolicyConfig, RouterConfig};
    use vllm_router_rs::routers::http::router::Router;

    let publisher = kv_fixture::KvPublisher::bind();
    let mut state = MockVllmRs {
        authorization: AuthorizationCheck::Bearer("worker-secret".into()),
        ..Default::default()
    };
    state.server_info.instance_id = "mock-boot".into();
    state.server_info.kv_block_size = 2;
    state.server_info.parallelism = Some(ParallelismInfo {
        data_parallel_size: 1,
        ..Default::default()
    });
    let worker = MockVllmRsServer::spawn_with_control(
        state,
        Some(mock_kv_event_sources(
            &publisher,
            2,
            Some(("mock-model", "sha256", false)),
        )),
    )
    .await;
    let context = common::create_test_context(RouterConfig {
        api_key: Some("worker-secret".into()),
        allow_plaintext_grpc_worker_auth: true,
        policy: PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        },
        ..Default::default()
    });
    let _router = Router::new(vec![worker.grpc_url.clone()], &context)
        .await
        .unwrap();

    // A conflicting native hash triggers a second layout and instance read.
    worker.assert_control_authorization(&["GetModelInfo", "GetServerInfo", "GetKvEventSources"]);
    let calls = worker.state.control_calls.lock().unwrap();
    for method in ["GetServerInfo", "GetKvEventSources"] {
        assert_eq!(calls.iter().filter(|(name, _)| *name == method).count(), 2);
    }
}
