#![cfg(all(feature = "cpu", feature = "ready"))]

//! Comprehensive integration tests for OpenAI backend functionality

use axum::{
    body::Body,
    extract::Request,
    http::{Method, StatusCode},
    routing::post,
    Router,
};
use serde_json::json;
use std::sync::Arc;
use tower::ServiceExt;
use vllm_router_rs::{
    config::{RouterConfig, RoutingMode},
    protocols::spec::{
        ChatCompletionRequest, ChatMessage, CompletionRequest, GenerateRequest, PromptInput,
        UserMessageContent,
    },
    routers::{openai_router::OpenAIRouter, RouterTrait},
};

mod common;
use common::mock_openai_server::MockOpenAIServer;

/// Helper function to create a minimal chat completion request for testing
fn create_minimal_chat_request() -> ChatCompletionRequest {
    let val = json!({
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 100
    });
    serde_json::from_value(val).unwrap()
}

/// Helper function to create a minimal completion request for testing
fn create_minimal_completion_request() -> CompletionRequest {
    CompletionRequest {
        model: Some("gpt-3.5-turbo".to_string()),
        prompt: PromptInput::String("Hello".to_string()),
        suffix: None,
        max_tokens: Some(100),
        temperature: None,
        top_p: None,
        n: None,
        stream: false,
        stream_options: None,
        logprobs: None,
        echo: false,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        best_of: None,
        logit_bias: None,
        user: None,
        seed: None,
        top_k: None,
        min_p: None,
        min_tokens: None,
        repetition_penalty: None,
        regex: None,
        ebnf: None,
        json_schema: None,
        stop_token_ids: None,
        no_stop_trim: false,
        ignore_eos: false,
        skip_special_tokens: true,
        lora_path: None,
        session_params: None,
        return_hidden_states: false,
        other: serde_json::Map::new(),
    }
}

// ============= Basic Unit Tests =============

/// Test basic OpenAI router creation and configuration
#[tokio::test]
async fn test_openai_router_creation() {
    let router = OpenAIRouter::new("https://api.openai.com".to_string(), None).await;

    assert!(router.is_ok(), "Router creation should succeed");

    let router = router.unwrap();
    assert_eq!(router.router_type(), "openai");
    assert!(!router.is_pd_mode());
}

/// Test health endpoints
#[tokio::test]
async fn test_openai_router_health() {
    // Health probes intentionally omit auth. An auth-required upstream should
    // return 401, which still proves the endpoint is reachable and healthy.
    let mock_server =
        MockOpenAIServer::new_with_auth(Some("Bearer health-test-token".to_string())).await;
    let router = OpenAIRouter::new(mock_server.base_url(), None)
        .await
        .unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .body(Body::empty())
        .unwrap();

    let response = router.health(req).await;
    assert_eq!(response.status(), StatusCode::OK);
}

/// Test server info endpoint
#[tokio::test]
async fn test_openai_router_server_info() {
    let router = OpenAIRouter::new("https://api.openai.com".to_string(), None)
        .await
        .unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/info")
        .body(Body::empty())
        .unwrap();

    let response = router.get_server_info(req).await;
    assert_eq!(response.status(), StatusCode::OK);

    let (_, body) = response.into_parts();
    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();

    assert!(body_str.contains("openai"));
}

/// Test models endpoint
#[tokio::test]
async fn test_openai_router_models() {
    // Use mock server for deterministic models response
    let mock_server = MockOpenAIServer::new().await;
    let router = OpenAIRouter::new(mock_server.base_url(), None)
        .await
        .unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/models")
        .body(Body::empty())
        .unwrap();

    let response = router.get_models(req).await;
    assert_eq!(response.status(), StatusCode::OK);

    let (_, body) = response.into_parts();
    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();
    let models: serde_json::Value = serde_json::from_str(&body_str).unwrap();

    assert_eq!(models["object"], "list");
    assert!(models["data"].is_array());
}

/// Test router factory with OpenAI routing mode
#[tokio::test]
async fn test_router_factory_openai_mode() {
    let routing_mode = RoutingMode::OpenAI {
        worker_urls: vec!["https://api.openai.com".to_string()],
    };

    let router_config =
        RouterConfig::new(routing_mode, vllm_router_rs::config::PolicyConfig::Random);

    let app_context = common::create_test_context(router_config);

    let router = vllm_router_rs::routers::RouterFactory::create_router(&app_context).await;
    assert!(
        router.is_ok(),
        "Router factory should create OpenAI router successfully"
    );

    let router = router.unwrap();
    assert_eq!(router.router_type(), "openai");
}

/// Test that unsupported endpoints return proper error codes
#[tokio::test]
async fn test_unsupported_endpoints() {
    let router = OpenAIRouter::new("https://api.openai.com".to_string(), None)
        .await
        .unwrap();

    // Test generate endpoint (VLLM-specific, should not be supported)
    let generate_request = GenerateRequest {
        prompt: None,
        text: Some("Hello world".to_string()),
        input_ids: None,
        parameters: None,
        sampling_params: None,
        stream: false,
        return_logprob: false,
        lora_path: None,
        session_params: None,
        return_hidden_states: false,
        rid: None,
    };

    let response = router.route_generate(None, &generate_request, None).await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);

    // Test completion endpoint (should also not be supported)
    let completion_request = create_minimal_completion_request();
    let response = router
        .route_completion(None, &completion_request, None)
        .await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
}

// ============= Mock Server E2E Tests =============

/// Test chat completion with mock OpenAI server
#[tokio::test]
async fn test_openai_router_chat_completion_with_mock() {
    // Start a mock OpenAI server
    let mock_server = MockOpenAIServer::new().await;
    let base_url = mock_server.base_url();

    // Create router pointing to mock server
    let router = OpenAIRouter::new(base_url, None).await.unwrap();

    // Create a minimal chat completion request
    let mut chat_request = create_minimal_chat_request();
    chat_request.messages = vec![ChatMessage::User {
        role: "user".to_string(),
        content: UserMessageContent::Text("Hello, how are you?".to_string()),
        name: None,
    }];
    chat_request.temperature = Some(0.7);

    // Route the request
    let response = router.route_chat(None, &chat_request, None).await;

    // Should get a successful response from mock server
    assert_eq!(response.status(), StatusCode::OK);

    let (_, body) = response.into_parts();
    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();
    let chat_response: serde_json::Value = serde_json::from_str(&body_str).unwrap();

    // Verify it's a valid chat completion response
    assert_eq!(chat_response["object"], "chat.completion");
    assert_eq!(chat_response["model"], "gpt-3.5-turbo");
    assert!(!chat_response["choices"].as_array().unwrap().is_empty());
}

/// Test full E2E flow with Axum server
#[tokio::test]
async fn test_openai_e2e_with_server() {
    // Start mock OpenAI server
    let mock_server = MockOpenAIServer::new().await;
    let base_url = mock_server.base_url();

    // Create router
    let router = OpenAIRouter::new(base_url, None).await.unwrap();

    // Create Axum app with chat completions endpoint
    let app = Router::new().route(
        "/v1/chat/completions",
        post({
            let router = Arc::new(router);
            move |req: Request<Body>| {
                let router = router.clone();
                async move {
                    let (parts, body) = req.into_parts();
                    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
                    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();

                    let chat_request: ChatCompletionRequest =
                        serde_json::from_str(&body_str).unwrap();

                    router
                        .route_chat(Some(&parts.headers), &chat_request, None)
                        .await
                }
            }
        }),
    );

    // Make a request to the server
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "gpt-3.5-turbo",
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello, world!"
                    }
                ],
                "max_tokens": 100
            })
            .to_string(),
        ))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let response_json: serde_json::Value = serde_json::from_slice(&body).unwrap();

    // Verify the response structure
    assert_eq!(response_json["object"], "chat.completion");
    assert_eq!(response_json["model"], "gpt-3.5-turbo");
    assert!(!response_json["choices"].as_array().unwrap().is_empty());
}

/// Test streaming chat completions pass-through with mock server
#[tokio::test]
async fn test_openai_router_chat_streaming_with_mock() {
    let mock_server = MockOpenAIServer::new().await;
    let base_url = mock_server.base_url();
    let router = OpenAIRouter::new(base_url, None).await.unwrap();

    // Build a streaming chat request
    let val = json!({
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 10,
        "stream": true
    });
    let chat_request: ChatCompletionRequest = serde_json::from_value(val).unwrap();

    let response = router.route_chat(None, &chat_request, None).await;
    assert_eq!(response.status(), StatusCode::OK);

    // Should be SSE
    let headers = response.headers();
    let ct = headers
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_ascii_lowercase();
    assert!(ct.contains("text/event-stream"));

    // Read entire stream body and assert chunks + DONE
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("chat.completion.chunk"));
    assert!(text.contains("[DONE]"));
}

/// Test circuit breaker functionality
#[tokio::test]
async fn test_openai_router_circuit_breaker() {
    // Create router with circuit breaker config
    let cb_config = vllm_router_rs::config::CircuitBreakerConfig {
        failure_threshold: 2,
        success_threshold: 1,
        timeout_duration_secs: 1,
        window_duration_secs: 10,
    };

    let router = OpenAIRouter::new(
        "http://invalid-url-that-will-fail".to_string(),
        Some(cb_config),
    )
    .await
    .unwrap();

    let chat_request = create_minimal_chat_request();

    // First few requests should fail and record failures
    for _ in 0..3 {
        let response = router.route_chat(None, &chat_request, None).await;
        // Should get either an error or circuit breaker response
        assert!(
            response.status() == StatusCode::INTERNAL_SERVER_ERROR
                || response.status() == StatusCode::SERVICE_UNAVAILABLE
        );
    }
}

/// Test that Authorization header is forwarded in /v1/models
#[tokio::test]
async fn test_openai_router_models_auth_forwarding() {
    // Start a mock server that requires Authorization
    let expected_auth = "Bearer test-token".to_string();
    let mock_server = MockOpenAIServer::new_with_auth(Some(expected_auth.clone())).await;
    let router = OpenAIRouter::new(mock_server.base_url(), None)
        .await
        .unwrap();

    // 1) Without auth header -> expect 401
    let req = Request::builder()
        .method(Method::GET)
        .uri("/models")
        .body(Body::empty())
        .unwrap();

    let response = router.get_models(req).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    // 2) With auth header -> expect 200
    let req = Request::builder()
        .method(Method::GET)
        .uri("/models")
        .header("Authorization", expected_auth)
        .body(Body::empty())
        .unwrap();

    let response = router.get_models(req).await;
    assert_eq!(response.status(), StatusCode::OK);

    let (_, body) = response.into_parts();
    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();
    let models: serde_json::Value = serde_json::from_str(&body_str).unwrap();
    assert_eq!(models["object"], "list");
}

// ============= Reasoning Effort Integration Tests =============

/// Test chat completion with the new reasoning fields (echo, reasoning_effort, include_reasoning)
#[tokio::test]
async fn test_openai_router_chat_with_reasoning_fields() {
    let mock_server = MockOpenAIServer::new().await;
    let base_url = mock_server.base_url();
    let router = OpenAIRouter::new(base_url, None).await.unwrap();

    // Create a chat request with all three new reasoning fields
    let val = json!({
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "user", "content": "What is 2+2?"}
        ],
        "max_tokens": 100,
        "echo": true,
        "reasoning_effort": "low",
        "include_reasoning": false
    });
    let chat_request: ChatCompletionRequest = serde_json::from_value(val).unwrap();

    // Verify the fields are correctly deserialized
    assert_eq!(chat_request.echo, Some(true));
    assert!(!chat_request.include_reasoning);
    assert!(matches!(
        chat_request.reasoning_effort,
        Some(vllm_router_rs::protocols::spec::ReasoningEffort::Low)
    ));

    // Route the request to mock server
    let response = router.route_chat(None, &chat_request, None).await;

    // Should get a successful response
    assert_eq!(response.status(), StatusCode::OK);

    let (_, body) = response.into_parts();
    let body_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();
    let chat_response: serde_json::Value = serde_json::from_str(&body_str).unwrap();

    // Verify it's a valid chat completion response
    assert_eq!(chat_response["object"], "chat.completion");
}

/// How a scripted upstream ends a streaming body.
const STREAM_COMPLETES: u8 = 0;
/// Headers arrive, then the first body frame never does.
const STREAM_STALLS: u8 = 1;
/// Headers and one frame arrive, then the body read fails.
const STREAM_ERRORS: u8 = 2;
/// One frame every 100 ms, without end.
const STREAM_DRIPS: u8 = 3;

/// Upstream whose status, response delay and stream ending tests change at
/// run time.
struct ScriptedUpstream {
    status: Arc<std::sync::atomic::AtomicU16>,
    delay_ms: Arc<std::sync::atomic::AtomicU64>,
    stream_mode: Arc<std::sync::atomic::AtomicU8>,
    base_url: String,
}

async fn scripted_upstream() -> ScriptedUpstream {
    use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering};
    let status = Arc::new(AtomicU16::new(200));
    let delay_ms = Arc::new(AtomicU64::new(0));
    let stream_mode = Arc::new(AtomicU8::new(STREAM_COMPLETES));
    let (s, d, m) = (status.clone(), delay_ms.clone(), stream_mode.clone());
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |body: axum::body::Bytes| {
            let (s, d, m) = (s.clone(), d.clone(), m.clone());
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(d.load(Ordering::SeqCst)))
                    .await;
                let code = StatusCode::from_u16(s.load(Ordering::SeqCst)).unwrap();
                let stream = serde_json::from_slice::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v["stream"].as_bool())
                    .unwrap_or(false);
                let mut response = if stream {
                    let body = match m.load(Ordering::SeqCst) {
                        STREAM_STALLS => Body::from_stream(futures::stream::pending::<
                            Result<axum::body::Bytes, std::io::Error>,
                        >()),
                        STREAM_DRIPS => {
                            Body::from_stream(futures::stream::unfold((), |()| async {
                                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                                let frame = axum::body::Bytes::from_static(b"data: {}\n\n");
                                Some((Ok::<_, std::io::Error>(frame), ()))
                            }))
                        }
                        // An error as the very first frame aborts the
                        // connection before the headers; send one frame first.
                        STREAM_ERRORS => {
                            use futures::StreamExt;
                            let first = futures::stream::once(async {
                                Ok(axum::body::Bytes::from_static(b"data: {}\n\n"))
                            });
                            let broken = futures::stream::once(async {
                                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                                Err(std::io::Error::other("upstream broke mid-stream"))
                            });
                            Body::from_stream(first.chain(broken))
                        }
                        _ => Body::from("data: [DONE]\n\n"),
                    };
                    axum::response::Response::new(body)
                } else {
                    axum::response::Response::new(Body::from(
                        json!({"object": "chat.completion", "choices": []}).to_string(),
                    ))
                };
                *response.status_mut() = code;
                response
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    ScriptedUpstream {
        status,
        delay_ms,
        stream_mode,
        base_url: format!("http://{}", addr),
    }
}

fn breaker_config(failure_threshold: u32) -> vllm_router_rs::config::CircuitBreakerConfig {
    vllm_router_rs::config::CircuitBreakerConfig {
        failure_threshold,
        success_threshold: 1,
        timeout_duration_secs: 1,
        window_duration_secs: 10,
    }
}

async fn body_text(response: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// A non-streaming 5xx from upstream counts as a failure and opens the circuit.
#[tokio::test]
async fn test_openai_router_upstream_5xx_opens_circuit() {
    let upstream = scripted_upstream().await;
    upstream
        .status
        .store(500, std::sync::atomic::Ordering::SeqCst);
    let router = OpenAIRouter::new(upstream.base_url.clone(), Some(breaker_config(2)))
        .await
        .unwrap();
    let request = create_minimal_chat_request();

    for _ in 0..2 {
        let response = router.route_chat(None, &request, None).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }
    let response = router.route_chat(None, &request, None).await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body_text(response).await, "Circuit breaker open");
}

/// While the half-open probe is in flight, a second request is refused; once
/// the probe succeeds the circuit closes.
#[tokio::test]
async fn test_openai_router_half_open_admits_one_probe() {
    use std::sync::atomic::Ordering;
    let upstream = scripted_upstream().await;
    let router = Arc::new(
        OpenAIRouter::new(upstream.base_url.clone(), Some(breaker_config(1)))
            .await
            .unwrap(),
    );
    let request = create_minimal_chat_request();
    upstream.status.store(500, Ordering::SeqCst);
    let _ = router.route_chat(None, &request, None).await;
    upstream.status.store(200, Ordering::SeqCst);
    upstream.delay_ms.store(500, Ordering::SeqCst);
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;

    let probe = {
        let (router, request) = (router.clone(), request.clone());
        tokio::spawn(async move { router.route_chat(None, &request, None).await.status() })
    };
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let refused = router.route_chat(None, &request, None).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body_text(refused).await,
        "Circuit breaker half-open with a probe in flight"
    );
    assert_eq!(probe.await.unwrap(), StatusCode::OK);
    upstream.delay_ms.store(0, Ordering::SeqCst);
    let after = router.route_chat(None, &request, None).await;
    assert_eq!(after.status(), StatusCode::OK);
}

/// Open the router's circuit with one 5xx, then wait for it to go half-open.
async fn half_open_router(upstream: &ScriptedUpstream) -> OpenAIRouter {
    use std::sync::atomic::Ordering;
    let router = OpenAIRouter::new(upstream.base_url.clone(), Some(breaker_config(1)))
        .await
        .unwrap();
    upstream.status.store(500, Ordering::SeqCst);
    let _ = router
        .route_chat(None, &create_minimal_chat_request(), None)
        .await;
    upstream.status.store(200, Ordering::SeqCst);
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
    router
}

fn streaming_chat_request() -> ChatCompletionRequest {
    let mut request = create_minimal_chat_request();
    request.stream = true;
    request
}

const PROBE_IN_FLIGHT: &str = "Circuit breaker half-open with a probe in flight";

/// A streaming probe holds the probe slot until its body ends; the circuit
/// closes only once the stream finished cleanly.
#[tokio::test]
async fn test_openai_router_streaming_probe_closes_circuit_at_stream_end() {
    let upstream = scripted_upstream().await;
    let router = half_open_router(&upstream).await;
    let streaming = streaming_chat_request();

    let probe = router.route_chat(None, &streaming, None).await;
    assert_eq!(probe.status(), StatusCode::OK);
    // The 200 status alone does not close the circuit.
    let refused = router.route_chat(None, &streaming, None).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body_text(refused).await, PROBE_IN_FLIGHT);

    assert_eq!(body_text(probe).await, "data: [DONE]\n\n");
    let (first, second) = tokio::join!(
        router.route_chat(None, &streaming, None),
        router.route_chat(None, &streaming, None)
    );
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(second.status(), StatusCode::OK);
}

/// A 200 whose first body frame never arrives keeps the circuit half-open and
/// other requests refused. Dropping the response frees the probe slot without
/// an outcome.
#[tokio::test]
async fn test_openai_router_stalled_streaming_probe_keeps_half_open() {
    use std::sync::atomic::Ordering;
    let upstream = scripted_upstream().await;
    let router = half_open_router(&upstream).await;
    let streaming = streaming_chat_request();
    upstream.stream_mode.store(STREAM_STALLS, Ordering::SeqCst);

    let probe = router.route_chat(None, &streaming, None).await;
    assert_eq!(probe.status(), StatusCode::OK);
    for _ in 0..3 {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let refused = router
            .route_chat(None, &create_minimal_chat_request(), None)
            .await;
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body_text(refused).await, PROBE_IN_FLIGHT);
    }

    // The client goes away: the slot is freed, and the circuit is still
    // half-open, so the next request is the new probe and closes it.
    drop(probe);
    upstream
        .stream_mode
        .store(STREAM_COMPLETES, Ordering::SeqCst);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let next = router
        .route_chat(None, &create_minimal_chat_request(), None)
        .await;
    assert_eq!(next.status(), StatusCode::OK);
    let request = create_minimal_chat_request();
    let (first, second) = tokio::join!(
        router.route_chat(None, &request, None),
        router.route_chat(None, &request, None)
    );
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(second.status(), StatusCode::OK);
}

/// A stalled probe does not hold the slot until the request times out: after
/// one open period with no output, or with no response head at all, it fails
/// and the circuit reopens.
#[tokio::test]
async fn test_openai_router_silent_streaming_probe_reopens_circuit() {
    use std::sync::atomic::Ordering;
    for no_head in [false, true] {
        let upstream = scripted_upstream().await;
        let router = Arc::new(half_open_router(&upstream).await);
        upstream.stream_mode.store(STREAM_STALLS, Ordering::SeqCst);
        if no_head {
            upstream.delay_ms.store(60_000, Ordering::SeqCst);
        }

        let probe = {
            let router = router.clone();
            tokio::spawn(async move {
                let response = router
                    .route_chat(None, &streaming_chat_request(), None)
                    .await;
                body_text(response).await
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        let refused = router
            .route_chat(None, &create_minimal_chat_request(), None)
            .await;
        assert_eq!(body_text(refused).await, PROBE_IN_FLIGHT);
        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
        let refused = router
            .route_chat(None, &create_minimal_chat_request(), None)
            .await;
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body_text(refused).await, "Circuit breaker open");
        assert!(!probe.is_finished(), "the client is still waiting");
        probe.abort();
    }
}

/// A probe whose stream still flows after one open period closes the circuit
/// without ending.
#[tokio::test]
async fn test_openai_router_long_streaming_probe_closes_circuit_at_the_limit() {
    use futures::StreamExt;
    use std::sync::atomic::Ordering;
    let upstream = scripted_upstream().await;
    let router = half_open_router(&upstream).await;
    upstream.stream_mode.store(STREAM_DRIPS, Ordering::SeqCst);

    let probe = router
        .route_chat(None, &streaming_chat_request(), None)
        .await;
    let mut probe = probe.into_body().into_data_stream();
    let request = create_minimal_chat_request();
    assert!(probe.next().await.unwrap().is_ok());
    let refused = router.route_chat(None, &request, None).await;
    assert_eq!(body_text(refused).await, PROBE_IN_FLIGHT);

    let end = tokio::time::Instant::now() + std::time::Duration::from_millis(1300);
    while tokio::time::Instant::now() < end {
        assert!(probe.next().await.unwrap().is_ok());
    }
    let (first, second) = tokio::join!(
        router.route_chat(None, &request, None),
        router.route_chat(None, &request, None)
    );
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(second.status(), StatusCode::OK);
    assert!(probe.next().await.unwrap().is_ok(), "the stream goes on");
}

/// A 200 whose stream fails mid-body is a failed probe: the circuit reopens.
#[tokio::test]
async fn test_openai_router_streaming_probe_error_reopens_circuit() {
    use std::sync::atomic::Ordering;
    let upstream = scripted_upstream().await;
    let router = half_open_router(&upstream).await;
    upstream.stream_mode.store(STREAM_ERRORS, Ordering::SeqCst);

    let probe = router
        .route_chat(None, &streaming_chat_request(), None)
        .await;
    assert_eq!(probe.status(), StatusCode::OK);
    let read = axum::body::to_bytes(probe.into_body(), usize::MAX).await;
    assert!(read.is_err(), "the client sees the stream error");

    let after = router
        .route_chat(None, &create_minimal_chat_request(), None)
        .await;
    assert_eq!(after.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body_text(after).await, "Circuit breaker open");
}
