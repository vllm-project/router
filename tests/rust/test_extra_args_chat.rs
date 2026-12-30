#![cfg(all(feature = "cpu", feature = "ready"))]

//! Tests that unknown/extra request fields are preserved through serde roundtrip and forwarding.

mod common;

use axum::{extract::State, http::StatusCode, routing::get, Json};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use vllm_router_rs::{
    config::{RouterConfig, RoutingMode},
    protocols::spec::{ChatCompletionRequest, CompletionRequest},
    routers::{http::router::Router, openai_router::OpenAIRouter, RouterTrait},
};

/// A stream with `continuous_usage_stats`: every content chunk has a usage.
const USAGE_STREAM: &str = concat!(
    r#"data: {"choices":[{"index":0,"delta":{"content":"a"}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}"#,
    "\n\n",
    r#"data: {"choices":[{"index":0,"delta":{"content":"b"}}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#,
    "\n\n",
    "data: [DONE]\n\n",
);

/// Starts an HTTP upstream that records every request body it receives and
/// answers with `USAGE_STREAM`.
async fn spawn_recording_upstream() -> (String, mpsc::UnboundedReceiver<Value>) {
    async fn record(
        State(bodies): State<mpsc::UnboundedSender<Value>>,
        Json(body): Json<Value>,
    ) -> ([(&'static str, &'static str); 1], &'static str) {
        bodies.send(body).unwrap();
        ([("content-type", "text/event-stream")], USAGE_STREAM)
    }

    let (bodies, received) = mpsc::unbounded_channel();
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .fallback(record)
        .with_state(bodies);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, received)
}

fn chat_request_with_continuous_usage() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "stream_options": {"include_usage": true, "continuous_usage_stats": true}
    }))
    .unwrap()
}

#[test]
fn test_extra_fields_preserved_on_deserialize() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "return_token_ids": true,
        "some_custom_param": "value"
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();

    assert!(
        req.other.contains_key("return_token_ids"),
        "return_token_ids should be captured in other"
    );
    assert!(
        req.other.contains_key("some_custom_param"),
        "some_custom_param should be captured in other"
    );
    assert_eq!(
        req.other["some_custom_param"],
        serde_json::Value::String("value".to_string())
    );
}

#[test]
fn test_extra_fields_survive_roundtrip() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "return_token_ids": true
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    let serialized = serde_json::to_string(&req).unwrap();
    let roundtrip: ChatCompletionRequest = serde_json::from_str(&serialized).unwrap();

    assert_eq!(roundtrip.other["return_token_ids"], serde_json::json!(true));
}

#[test]
fn test_extra_fields_appear_at_top_level_in_serialized_json() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "return_token_ids": true
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    let value: serde_json::Value = serde_json::to_value(&req).unwrap();

    assert!(
        value.get("return_token_ids").is_some(),
        "return_token_ids should be at the top level of the serialized JSON"
    );
    assert_eq!(value["return_token_ids"], serde_json::json!(true));
}

#[test]
fn test_no_other_fields_gives_empty_map() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}]
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    assert!(req.other.is_empty());
}

#[test]
fn test_continuous_usage_stats_survives_roundtrip() {
    for enabled in [true, false] {
        let options = json!({"include_usage": true, "continuous_usage_stats": enabled});
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "stream_options": options
        }))
        .unwrap();
        let completion: CompletionRequest = serde_json::from_value(json!({
            "prompt": "Hello",
            "stream": true,
            "stream_options": options
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_value(&chat).unwrap()["stream_options"],
            options
        );
        assert_eq!(
            serde_json::to_value(&completion).unwrap()["stream_options"],
            options
        );
    }
}

#[test]
fn test_continuous_usage_stats_must_be_a_boolean() {
    let request = json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "stream_options": {"continuous_usage_stats": "yes"}
    });
    assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
}

#[test]
fn test_stream_options_does_not_gain_fields() {
    for options in [json!({}), json!({"include_usage": false})] {
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "stream_options": options
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_value(&chat).unwrap()["stream_options"],
            options
        );
    }
}

#[tokio::test]
async fn test_http_worker_streams_continuous_usage_stats() {
    for data_parallel_size in [1, 2] {
        let (url, mut received) = spawn_recording_upstream().await;
        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec![url.clone()],
            },
            intra_node_data_parallel_size: data_parallel_size,
            ..Default::default()
        };
        let router = Router::new(vec![url], &common::create_test_context(config))
            .await
            .unwrap();

        let response = router
            .route_chat(None, &chat_request_with_continuous_usage(), None)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            received.recv().await.unwrap()["stream_options"],
            json!({"include_usage": true, "continuous_usage_stats": true}),
            "data_parallel_size={data_parallel_size}"
        );
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(
            body, USAGE_STREAM,
            "data_parallel_size={data_parallel_size}"
        );
    }
}

#[tokio::test]
async fn test_openai_upstream_does_not_receive_vllm_stream_options() {
    let (url, mut received) = spawn_recording_upstream().await;
    let router = OpenAIRouter::new(url, None).await.unwrap();

    let response = router
        .route_chat(None, &chat_request_with_continuous_usage(), None)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        received.recv().await.unwrap()["stream_options"],
        json!({"include_usage": true})
    );
}
