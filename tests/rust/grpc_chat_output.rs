#![cfg(all(feature = "cpu", feature = "ready"))]

//! Real upstream parsers and tokenizers against the existing mock gRPC worker.
mod common;
#[path = "common/grpc_frontend_fixture.rs"]
mod fixture;

use std::sync::{atomic::AtomicUsize, Arc};
use std::time::Duration;

use axum::body::to_bytes;
use common::mock_vllm_rs::{MockVllmRs, MockVllmRsServer};
use fixture::named_model;
use serde_json::{json, Value};
use tempfile::TempDir;
use vllm_router_rs::backend::EngineFrontend;
use vllm_router_rs::protocols::spec::ChatCompletionRequest;
use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer};

fn model() -> TempDir {
    named_model("Qwen3-")
}

fn request(model: &TempDir, stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model.path().to_str().unwrap(),
        "messages": [{"role":"user", "content":"Weather in 北京 and Paris?"}],
        "tools": [{"type":"function", "function": {
            "name":"weather", "parameters": {"type":"object", "properties": {
                "city":{"type":"string"}}, "required":["city"], "additionalProperties":false}
        }}],
        "tool_choice":"auto", "stream":stream, "stream_options":{"include_usage":true},
        "max_tokens":256
    }))
    .unwrap()
}

fn frames(model: &TempDir, text: &str) -> Vec<(String, Vec<u32>)> {
    let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
    // Single tokens split XML/JSON markers and multibyte characters. Worker text
    // is deliberately wrong: output must come from the local incremental decoder.
    tokenizer
        .encode(text, false)
        .unwrap()
        .into_iter()
        .map(|id| ("wrong worker text".into(), vec![id]))
        .collect()
}

const OUTPUT: &str = "<think>Check weather.</think><tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"北京\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>";

#[tokio::test]
async fn plain_tokenizer_keeps_its_public_contract() {
    use vllm_router_rs::backend::preprocess::{tokenize_chat_request_timed, TokenizeOut};

    let model = model();
    let plain = fixture::chat_request(&model, "Hello", false);
    let prepared = EngineFrontend::new().prepare(plain.clone()).await.unwrap();
    // Destructure without `..` to guard the public struct layout for Rust callers.
    let TokenizeOut {
        token_ids,
        adapt_ms: _,
        template_ms: _,
        encode_ms: _,
        encode_backend: _,
        cached_tokens: _,
    } = tokenize_chat_request_timed(&plain, &prepared.handle).unwrap();
    assert_eq!(token_ids, prepared.tokenized.token_ids);
    assert!(tokenize_chat_request_timed(&request(&model, false), &prepared.handle).is_err());
}

#[tokio::test]
async fn epd_text_chat_keeps_the_gate_and_parser_local_to_the_request() {
    use vllm_router_rs::backend::frontend::GrpcMedia;

    let model = model();
    let frontend = EngineFrontend::new();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let mut req = request(&model, false);
    req.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let mut prepared = frontend.prepare_with_media(req).await.unwrap();
    // An EPD pool runs the encoder stage even for text-only chat.
    prepared.set_media(GrpcMedia::default());
    let response = frontend
        .dispatch(&worker.grpc_url, prepared.for_decode())
        .await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning"], "Check weather.");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "weather");

    // Reusing the same cached model must not activate parsing on plain chat.
    let plain = frontend
        .prepare(fixture::chat_request(&model, "Hello", false))
        .await
        .unwrap();
    assert!(plain.media().is_none());
    let response = frontend.dispatch(&worker.grpc_url, plain).await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let message = &body["choices"][0]["message"];
    assert!(message["reasoning"].is_null());
    assert!(message["tool_calls"].is_null());
    let calls = worker.captured();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].request.engine_reasoning_gate.is_some());
    assert!(calls[1].request.engine_reasoning_gate.is_none());
}

#[tokio::test]
async fn collected_tools_reasoning_reuse_cache_and_fresh_attempt_state() {
    let model = model();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let frontend =
        EngineFrontend::with_tokenizer_cache(Duration::from_secs(30), Default::default()).unwrap();
    let prepared = frontend.prepare(request(&model, false)).await.unwrap();
    let cached = frontend.prepare(request(&model, false)).await.unwrap();
    assert!(Arc::ptr_eq(
        &prepared.tokenized.token_ids,
        &cached.tokenized.token_ids
    ));
    worker
        .state
        .stream_failures_remaining
        .store(1, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        frontend
            .dispatch(&worker.grpc_url, prepared.clone())
            .await
            .status(),
        502
    );
    for attempt in [prepared.clone(), prepared, cached] {
        let response = frontend.dispatch(&worker.grpc_url, attempt).await;
        assert_eq!(response.status(), 200);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["choices"][0]["finish_reason"], "tool_calls",
            "{value}"
        );
        let msg = &value["choices"][0]["message"];
        assert_eq!(msg["reasoning"], "Check weather.");
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        for (call, city) in calls.iter().zip(["北京", "Paris"]) {
            assert_eq!(call["function"]["name"], "weather");
            let args: Value =
                serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args["city"], city);
            assert!(!call["id"].as_str().unwrap().is_empty());
        }
        assert!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert!(value["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        let mut next: Value = serde_json::to_value(request(&model, false)).unwrap();
        next["messages"].as_array_mut().unwrap().push(msg.clone());
        for call in calls {
            next["messages"].as_array_mut().unwrap().push(json!({
                "role":"tool", "tool_call_id":call["id"], "content":"sunny"
            }));
        }
        // Returned calls must also round-trip as the next Agent turn's history.
        frontend
            .prepare(serde_json::from_value(next).unwrap())
            .await
            .unwrap();
    }
    assert!(worker.captured().iter().all(|r| r
        .request
        .response
        .as_ref()
        .unwrap()
        .skip_special_tokens
        == Some(true)));
}

#[tokio::test]
async fn reasoning_visibility_preserves_tool_calls_and_usage() {
    let model = model();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::new();
    for (stream, include_reasoning, stream_reasoning, expected) in [
        (false, false, true, None),
        (false, true, false, Some("Check weather.")),
        (true, false, true, None),
        (true, true, false, None),
    ] {
        let mut req = request(&model, stream);
        req.include_reasoning = include_reasoning;
        req.stream_reasoning = stream_reasoning;
        let prepared = frontend.prepare(req).await.unwrap();
        let response = frontend.dispatch(&worker.grpc_url, prepared).await;
        assert_eq!(response.status(), 200);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        let mut calls = 0;
        let mut reasoning_tokens = None;
        for line in body
            .lines()
            .filter(|s| !s.is_empty() && *s != "data: [DONE]")
        {
            let event: Value =
                serde_json::from_str(line.strip_prefix("data: ").unwrap_or(line)).unwrap();
            let msg = &event["choices"][0][if stream { "delta" } else { "message" }];
            assert_eq!(msg["reasoning"], json!(expected), "{msg}");
            if let Some(tools) = msg["tool_calls"].as_array() {
                calls += tools
                    .iter()
                    .filter(|call| call["function"]["name"].is_string())
                    .count();
            }
            if event["usage"].is_object() {
                reasoning_tokens =
                    event["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64();
            }
        }
        assert_eq!(calls, 2);
        assert!(reasoning_tokens.unwrap() > 0);
    }
}

#[tokio::test]
async fn streamed_tools_have_contiguous_indices_usage_and_no_raw_markers() {
    let model = model();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::new();
    let prepared = frontend.prepare(request(&model, true)).await.unwrap();
    let response = frontend.dispatch(&worker.grpc_url, prepared).await;
    assert_eq!(response.status(), 200);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    assert!(!body.contains("<tool_call>") && !body.contains("wrong worker text"));
    let mut reasoning = String::new();
    let mut args = [String::new(), String::new()];
    let mut starts = Vec::new();
    let mut finish = None;
    let mut usage = None;
    for line in body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
    {
        let event: Value = serde_json::from_str(line).unwrap();
        assert!(event.get("error").is_none(), "{event}");
        let choice = &event["choices"][0];
        if let Some(text) = choice["delta"]["reasoning"].as_str() {
            reasoning.push_str(text);
        }
        if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
            for call in calls {
                let index = call["index"].as_u64().unwrap() as usize;
                assert!(index < 2);
                if call["id"].is_string() {
                    starts.push(index);
                }
                if let Some(text) = call["function"]["arguments"].as_str() {
                    args[index].push_str(text);
                }
            }
        }
        if choice["finish_reason"].is_string() {
            finish = Some(choice["finish_reason"].clone());
        }
        if event["usage"].is_object() {
            usage = Some(event["usage"].clone());
        }
    }
    assert_eq!(reasoning, "Check weather.");
    assert_eq!(starts, vec![0, 1]);
    assert_eq!(finish, Some(json!("tool_calls")));
    for (args, city) in args.iter().zip(["北京", "Paris"]) {
        assert_eq!(serde_json::from_str::<Value>(args).unwrap()["city"], city);
    }
    let usage = usage.unwrap();
    assert!(
        usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn parser_constraints_are_sent_and_client_constraints_not_overwritten() {
    let model = model();
    let frontend = EngineFrontend::new();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    for (choice, expected_finish) in [
        (json!("required"), "tool_calls"),
        (
            json!({"type":"function","function":{"name":"weather"}}),
            "stop",
        ),
    ] {
        let mut req = request(&model, false);
        req.tool_choice = Some(serde_json::from_value(choice).unwrap());
        for stream in [false, true] {
            req.stream = stream;
            let prepared = frontend.prepare(req.clone()).await.unwrap();
            let response = frontend.dispatch(&worker.grpc_url, prepared).await;
            assert_eq!(response.status(), 200);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = std::str::from_utf8(&bytes).unwrap();
            assert!(body.contains(r#""name":"weather""#), "{body}");
            assert!(
                body.contains(&format!(r#""finish_reason":"{expected_finish}""#)),
                "{body}"
            );
        }
        let captured = worker.captured();
        assert!(captured
            .last()
            .unwrap()
            .request
            .decoding
            .as_ref()
            .unwrap()
            .legacy_structured_output
            .is_some());
        assert_eq!(
            captured
                .last()
                .unwrap()
                .request
                .engine_reasoning_gate
                .as_ref()
                .and_then(|gate| gate.reasoning_ended),
            Some(true)
        );
        req.structured_outputs = Some(serde_json::from_value(json!({"regex":".*"})).unwrap());
        assert!(frontend.prepare(req).await.is_err());
    }
    let unknown = fixture::model_fixture();
    let mut req = request(&model, false);
    req.model = Some(unknown.path().to_str().unwrap().into());
    assert!(frontend.prepare(req).await.is_err());
    let mut req = request(&model, false);
    req.tools = None;
    req.tool_choice = None;
    req.model = Some(unknown.path().to_str().unwrap().into());
    req.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    assert!(frontend.prepare(req).await.is_err());

    let mut strict = serde_json::to_value(request(&model, false)).unwrap();
    strict["tools"][0]["function"]["strict"] = json!(true);
    let req = serde_json::from_value(strict).unwrap();
    let prepared = frontend.prepare(req).await.unwrap();
    assert!(prepared
        .request
        .structured_outputs
        .as_ref()
        .unwrap()
        .structural_tag
        .is_some());
}

#[tokio::test]
async fn failed_or_truncated_engine_stream_is_not_success() {
    let model = model();
    let frontend = EngineFrontend::new();
    for state in [
        MockVllmRs {
            frames: Some(vec![]),
            ..Default::default()
        },
        MockVllmRs {
            stream_failures_remaining: Arc::new(AtomicUsize::new(2)),
            ..Default::default()
        },
        MockVllmRs {
            frames: Some(frames(&model, OUTPUT)),
            aborted_finishes_remaining: Arc::new(AtomicUsize::new(2)),
            ..Default::default()
        },
    ] {
        let worker = MockVllmRsServer::spawn_with_state(state).await;
        for stream in [false, true] {
            let prepared = frontend.prepare(request(&model, stream)).await.unwrap();
            let response = frontend.dispatch(&worker.grpc_url, prepared).await;
            assert_eq!(response.status().as_u16(), if stream { 200 } else { 502 });
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = std::str::from_utf8(&bytes).unwrap();
            assert!(!body.contains("[DONE]"));
            if stream {
                assert!(body.contains("error"), "{body}");
            }
        }
    }
    let delayed = MockVllmRsServer::spawn_with_state(MockVllmRs {
        reply_delay: Duration::from_secs(30),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::with_request_timeout(Duration::from_millis(100));
    let prepared = frontend.prepare(request(&model, false)).await.unwrap();
    assert_eq!(
        frontend
            .dispatch(&delayed.grpc_url, prepared)
            .await
            .status(),
        504
    );
}

#[tokio::test]
async fn pd_parses_only_decode_and_cancellation_aborts_that_attempt() {
    let model = model();
    let frontend = EngineFrontend::new();
    let kv = json!({"remote_engine_id":"P", "remote_block_ids":[[1,2]]});
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(kv.clone()),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let mut required = request(&model, false);
    required.tool_choice = Some(serde_json::from_value(json!("required")).unwrap());
    let prepared = frontend.prepare(required).await.unwrap();
    let handoff = frontend
        .prefill(&prefill.grpc_url, &prepared, "pd-tools".into(), &json!({}))
        .await
        .unwrap()
        .kv_transfer_params;
    assert_eq!(handoff, Some(kv.clone()));
    let response = frontend
        .dispatch_decode(&decode.grpc_url, prepared, "pd-tools".into(), handoff)
        .await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(prefill.captured()[0].unary);
    assert_eq!(prefill.captured()[0].max_new_tokens, 1);
    assert_eq!(decode.captured()[0].kv_transfer_params, Some(kv));
    for captured in [prefill.captured(), decode.captured()] {
        assert_eq!(
            captured[0]
                .request
                .engine_reasoning_gate
                .as_ref()
                .and_then(|gate| gate.reasoning_ended),
            Some(true)
        );
    }

    let delayed = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        reply_delay: Duration::from_secs(30),
        ..Default::default()
    })
    .await;
    let prepared = frontend.prepare(request(&model, true)).await.unwrap();
    let response = frontend
        .dispatch_decode(&delayed.grpc_url, prepared, "pd-cancel".into(), None)
        .await;
    let task = response
        .extensions()
        .get::<vllm_router_rs::backend::grpc::GrpcStreamTask>()
        .unwrap()
        .take()
        .unwrap();
    drop(response);
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !delayed.aborts().iter().any(|id| id == "pd-cancel") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(decode.aborts().is_empty());
}

#[tokio::test]
async fn reasoning_only_and_disabled_tool_parsing() {
    let model = model();
    let frontend = EngineFrontend::new();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, "<think>Think.</think>Answer.")),
        ..Default::default()
    })
    .await;
    let mut req = request(&model, false);
    req.tools = None;
    req.tool_choice = None;
    req.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    let prepared = frontend.prepare(req).await.unwrap();
    let response = frontend.dispatch(&worker.grpc_url, prepared).await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["choices"][0]["message"]["reasoning"], "Think.");
    assert_eq!(body["choices"][0]["message"]["content"], "Answer.");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    let mut req = request(&model, false);
    req.tool_choice = Some(serde_json::from_value(json!("none")).unwrap());
    let prepared = frontend.prepare(req).await.unwrap();
    let response = frontend.dispatch(&worker.grpc_url, prepared).await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
    assert!(body["choices"][0]["message"]["reasoning"].is_null());
}

#[tokio::test]
async fn parsed_chat_trims_only_marked_stop_tokens_and_keeps_usage() {
    use vllm_router_rs::backend::pb::{
        self,
        finish_info::{FinishReason, StopReason},
    };

    let model = model();
    let frontend = EngineFrontend::new();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs::default()).await;
    let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
    let ids = tokenizer
        .encode("<think>done</think>{}<|im_end|>", false)
        .unwrap();
    let eos = *ids.last().unwrap();
    for stream in [false, true] {
        for (reason, stop, keep, expected) in [
            (
                FinishReason::Stop,
                Some(StopReason::EosTokenId(eos)),
                false,
                "{}",
            ),
            (
                FinishReason::Stop,
                Some(StopReason::StopTokenId(eos)),
                false,
                "{}",
            ),
            (
                FinishReason::Stop,
                Some(StopReason::EosTokenId(eos)),
                true,
                "{}<|im_end|>",
            ),
            (FinishReason::Length, None, false, "{}<|im_end|>"),
        ] {
            let mut req = request(&model, stream);
            req.skip_special_tokens = false;
            req.no_stop_trim = keep;
            let prepared = frontend.prepare(req).await.unwrap();
            let frame = pb::GenerateResponse {
                outputs: Some(pb::SequenceOutput {
                    num_tokens: ids.len() as u32,
                    token_ids: ids.clone(),
                    finish_info: Some(pb::FinishInfo {
                        finish_reason: reason as i32,
                        stop_reason: stop,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            *worker.state.next_generate.lock().unwrap() = Some(Ok(vec![Ok(frame)]));
            let response = frontend.dispatch(&worker.grpc_url, prepared).await;
            assert_eq!(response.status(), 200);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let mut content = String::new();
            let mut usage = None;
            for line in std::str::from_utf8(&bytes)
                .unwrap()
                .lines()
                .filter(|s| !s.is_empty() && *s != "data: [DONE]")
            {
                let event: Value =
                    serde_json::from_str(line.strip_prefix("data: ").unwrap_or(line)).unwrap();
                let message = &event["choices"][0][if stream { "delta" } else { "message" }];
                content.push_str(message["content"].as_str().unwrap_or_default());
                if event["usage"].is_object() {
                    usage = event["usage"]["completion_tokens"].as_u64();
                }
            }
            assert_eq!(
                content, expected,
                "stream={stream} keep={keep} reason={reason:?}"
            );
            assert_eq!(usage, Some(ids.len() as u64));
        }
    }
}

#[tokio::test]
async fn hidden_stops_keep_worker_text_trim_boundary() {
    let model = model();
    let frontend = EngineFrontend::new();
    let text = "<think>Think.</think>北京 Answer.";
    let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
    for (chunks, valid) in [
        (vec![(text.to_owned(), format!("{text}HIDDEN"))], true),
        (
            vec![
                (text.to_owned(), format!("{text}HID")),
                (String::new(), "DEN".into()),
            ],
            true,
        ),
        (
            vec![("different worker text".into(), format!("{text}HIDDEN"))],
            false,
        ),
    ] {
        let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
            frames: Some(
                chunks
                    .into_iter()
                    .map(|(visible, raw)| (visible, tokenizer.encode(&raw, false).unwrap()))
                    .collect(),
            ),
            ..Default::default()
        })
        .await;
        let mut req = request(&model, false);
        req.stop = Some(serde_json::from_value(json!("HIDDEN")).unwrap());
        let prepared = frontend.prepare(req).await.unwrap();
        let response = frontend.dispatch(&worker.grpc_url, prepared).await;
        assert_eq!(response.status().as_u16(), if valid { 200 } else { 502 });
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        if valid {
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["choices"][0]["message"]["content"], "北京 Answer.");
            assert_eq!(body["choices"][0]["message"]["reasoning"], "Think.");
            assert!(!body.to_string().contains("HIDDEN"));
        } else {
            assert!(std::str::from_utf8(&bytes)
                .unwrap()
                .contains("does not match local token decoding"));
        }
        assert_eq!(
            worker.captured()[0]
                .request
                .response
                .as_ref()
                .unwrap()
                .output_text,
            Some(true)
        );
    }
}

#[tokio::test]
async fn kimi_k3_initial_channel_and_tool_argument_attribution() {
    let model = named_model("Kimi-K3-");
    let tokenizer_path = model.path().join("tokenizer.json");
    let mut tokenizer: Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    for (i, token) in ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"]
        .iter()
        .enumerate()
    {
        tokenizer["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id":300+i, "content":token, "single_word":false, "lstrip":false,
                "rstrip":false, "normalized":false, "special":true
            }));
    }
    std::fs::write(tokenizer_path, tokenizer.to_string()).unwrap();
    // As in K3 serving, generation starts inside a channel opened by the prompt.
    std::fs::write(model.path().join("tokenizer_config.json"), json!({
        "eos_token":"<|end_of_msg|>",
        "chat_template":"{% for message in messages %}{{ message['content'] }}{% endfor %}<|open|>think<|sep|>"
    }).to_string()).unwrap();
    let text = concat!(
        "Check weather.<|close|>think<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"weather\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"city\" type=\"string\"<|sep|>北京<|close|>argument<|sep|>",
        "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"
    );
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, text)),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::new();
    let prepared = frontend.prepare(request(&model, false)).await.unwrap();
    let response = frontend.dispatch(&worker.grpc_url, prepared).await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning"], "Check weather.");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "weather");
    let args: Value = serde_json::from_str(
        message["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "北京");
    assert_eq!(
        worker.captured()[0]
            .request
            .response
            .as_ref()
            .unwrap()
            .skip_special_tokens,
        Some(false)
    );

    // The shared output processor suppresses disabled calls in both response
    // modes, including their control markers; reasoning remains available.
    for stream in [false, true] {
        for remove_tools in [false, true] {
            let mut disabled = serde_json::to_value(request(&model, stream)).unwrap();
            disabled["reasoning_effort"] = json!("high");
            if remove_tools {
                disabled.as_object_mut().unwrap().remove("tools");
                disabled.as_object_mut().unwrap().remove("tool_choice");
            } else {
                disabled["tool_choice"] = json!("none");
            }
            let prepared = frontend
                .prepare(serde_json::from_value(disabled).unwrap())
                .await
                .unwrap();
            let response = frontend.dispatch(&worker.grpc_url, prepared).await;
            let status = response.status();
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            assert_eq!(status, 200, "{body}");
            assert!(
                !body.contains("<|open|>") && !body.contains("<|close|>"),
                "{body}"
            );
            let events: Vec<Value> = if stream {
                assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
                body.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect()
            } else {
                vec![serde_json::from_str(&body).unwrap()]
            };
            let mut reasoning = String::new();
            let mut finish = None;
            for event in events {
                assert!(event.get("error").is_none(), "{event}");
                for choice in event["choices"].as_array().into_iter().flatten() {
                    let message = &choice[if stream { "delta" } else { "message" }];
                    assert!(message["tool_calls"].is_null(), "{choice}");
                    reasoning.push_str(message["reasoning"].as_str().unwrap_or_default());
                    if let Some(reason) = choice["finish_reason"].as_str() {
                        finish = Some(reason.to_owned());
                    }
                }
            }
            assert_eq!(reasoning, "Check weather.");
            assert_eq!(finish.as_deref(), Some("stop"));
        }
    }
}

#[tokio::test]
async fn harmony_tools_are_rejected_by_model_type_not_path_name() {
    let model = model();
    let path = model.path().join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["model_type"] = json!("gpt_oss");
    std::fs::write(path, config.to_string()).unwrap();
    let frontend = EngineFrontend::new();
    // The Qwen-looking directory must not override the actual native parser.
    let error = frontend
        .prepare(request(&model, false))
        .await
        .err()
        .unwrap();
    assert!(format!("{error:?}").contains("Harmony"));
}

#[tokio::test]
async fn deepseek_v41_streams_arguments_and_preserves_collected_output() {
    let model = named_model("DeepSeek-V4.1-Flash-");
    let path = model.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for token in tokenizer["added_tokens"].as_array_mut().unwrap() {
        if ["<think>", "</think>"].contains(&token["content"].as_str().unwrap()) {
            token["special"] = json!(true);
        }
    }
    for (index, token) in [
        "｜DSML｜",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<｜deepseek_image｜>",
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    ]
    .iter()
    .enumerate()
    {
        tokenizer["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id":300+index, "content":token, "single_word":false, "lstrip":false,
                "rstrip":false, "normalized":false, "special":true
            }));
    }
    std::fs::write(path, tokenizer.to_string()).unwrap();
    std::fs::write(
        model.path().join("config.json"),
        json!({
            "model_type":"deepseek_v41", "vocab_size":315
        })
        .to_string(),
    )
    .unwrap();
    let wire = concat!(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n",
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris\n北京 END_VALUE</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, wire)),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::new();
    for stream in [false, true] {
        let mut req = request(&model, stream);
        req.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::None);
        let prepared = frontend.prepare(req).await.unwrap();
        let response = frontend.dispatch(&worker.grpc_url, prepared).await;
        assert_eq!(response.status(), 200);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let (name, arguments) = if stream {
            let body = std::str::from_utf8(&bytes).unwrap();
            assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
            let mut name = String::new();
            let mut fragments = Vec::new();
            let mut finish = None;
            for line in body.lines().filter_map(|line| line.strip_prefix("data: ")) {
                if line == "[DONE]" {
                    continue;
                }
                let event: Value = serde_json::from_str(line).unwrap();
                assert!(event.get("error").is_none(), "{event}");
                for choice in event["choices"].as_array().into_iter().flatten() {
                    if let Some(reason) = choice["finish_reason"].as_str() {
                        finish = Some(reason.to_owned());
                    }
                    for call in choice["delta"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                    {
                        assert_eq!(call["index"], 0);
                        name.push_str(call["function"]["name"].as_str().unwrap_or_default());
                        if let Some(fragment) = call["function"]["arguments"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                        {
                            fragments.push(fragment.to_owned());
                        }
                    }
                }
            }
            assert_eq!(finish.as_deref(), Some("tool_calls"));
            // A whole-invoke parser returns one argument delta here. This pins
            // incremental delivery through Router without a timing assertion.
            assert!(fragments.len() > 1, "{fragments:?}");
            assert!(!fragments[0].contains("END_VALUE"));
            (name, fragments.concat())
        } else {
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
            let call = &body["choices"][0]["message"]["tool_calls"][0];
            (
                call["function"]["name"].as_str().unwrap().to_owned(),
                call["function"]["arguments"].as_str().unwrap().to_owned(),
            )
        };
        assert_eq!(name, "weather");
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"city":"Paris\n北京 END_VALUE"})
        );
    }
}

#[tokio::test]
async fn capability_mismatch_does_not_trip_the_worker_circuit_breaker() {
    use vllm_router_rs::config::{ConnectionMode, RouterConfig, RoutingMode};
    use vllm_router_rs::routers::{http::router::Router, RouterTrait};

    let model = model();
    let mut gated = request(&model, false);
    gated.tools = None;
    gated.tool_choice = None;
    gated.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    gated.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let plain = fixture::chat_request(&model, "Hello", false);
    for (version, reason) in [("", "worker schema"), ("0.6.0", "reasoning parser")] {
        let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
            reasoning_parser: String::new(),
            ..MockVllmRs::with_proto_version(version)
        })
        .await;
        let urls = vec![worker.grpc_url.clone()];
        let mut config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: urls.clone(),
            },
            connection_mode: ConnectionMode::Grpc,
            disable_retries: true,
            ..Default::default()
        };
        config.circuit_breaker.failure_threshold = 1;
        let router = Router::new(urls, &common::create_test_context(config))
            .await
            .unwrap();
        let response = router.route_chat(None, &gated, None).await;
        assert_eq!(response.status(), 502);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains(reason), "{body:?}");
        assert!(worker.captured().is_empty());
        assert_eq!(router.route_chat(None, &plain, None).await.status(), 200);

        // A real generation failure must still open the circuit.
        *worker.state.next_generate.lock().unwrap() = Some(Err(tonic::Status::internal("failed")));
        assert_eq!(router.route_chat(None, &plain, None).await.status(), 502);
        assert_eq!(router.route_chat(None, &plain, None).await.status(), 503);
        assert_eq!(worker.captured().len(), 2);
    }
}

/// A request that never reaches the worker frees the half-open probe slot and
/// leaves the circuit half-open, whether the worker lacks a capability or the
/// router refuses the request itself.
#[tokio::test]
async fn uncalled_half_open_worker_keeps_its_circuit_state() {
    use vllm_router_rs::config::{ConnectionMode, RouterConfig, RoutingMode};
    use vllm_router_rs::core::CircuitState;
    use vllm_router_rs::routers::{http::router::Router, RouterTrait};

    let model = model();
    let mut gated = request(&model, false);
    gated.tools = None;
    gated.tool_choice = None;
    gated.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    gated.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let plain = fixture::chat_request(&model, "Hello", false);
    let mut refused = plain.clone();
    refused.n = Some(2);

    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs::with_proto_version("")).await;
    let urls = vec![worker.grpc_url.clone()];
    let mut config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: urls.clone(),
        },
        connection_mode: ConnectionMode::Grpc,
        disable_retries: true,
        ..Default::default()
    };
    config.circuit_breaker.failure_threshold = 1;
    config.circuit_breaker.success_threshold = 1;
    config.circuit_breaker.timeout_duration_secs = 1;
    let context = common::create_test_context(config);
    let router = Router::new(urls, &context).await.unwrap();
    let registered = context.worker_registry.get_all();
    let circuit = || registered[0].circuit_breaker().state();

    *worker.state.next_generate.lock().unwrap() = Some(Err(tonic::Status::internal("failed")));
    assert_eq!(router.route_chat(None, &plain, None).await.status(), 502);
    assert_eq!(circuit(), CircuitState::Open);
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;

    for (request, status) in [(&gated, 502), (&refused, 400)] {
        assert_eq!(
            router.route_chat(None, request, None).await.status(),
            status
        );
        assert_eq!(circuit(), CircuitState::HalfOpen, "{status}");
        assert_eq!(worker.captured().len(), 1, "{status}: not called");
    }
    assert_eq!(router.route_chat(None, &plain, None).await.status(), 200);
    assert_eq!(circuit(), CircuitState::Closed);
}

#[tokio::test]
async fn constrained_chat_rejects_unversioned_worker_before_generation() {
    let model = model();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..MockVllmRs::with_proto_version("")
    })
    .await;
    let frontend = EngineFrontend::new();
    let mut required = request(&model, false);
    required.tool_choice = Some(serde_json::from_value(json!("required")).unwrap());
    let mut explicit = request(&model, false);
    explicit.tools = None;
    explicit.tool_choice = None;
    explicit.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    explicit.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    for req in [required, explicit] {
        let prepared = frontend.prepare(req).await.unwrap();
        let prefill_error = frontend
            .prefill(&worker.grpc_url, &prepared, "old-p".into(), &json!({}))
            .await
            .unwrap_err();
        assert_eq!(prefill_error.status(), 502);
        let response = frontend.dispatch(&worker.grpc_url, prepared).await;
        assert_eq!(response.status(), 502);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(std::str::from_utf8(&bytes)
            .unwrap()
            .contains("worker schema >=0.6.0"));
        assert!(worker.captured().is_empty());
    }
    assert_eq!(worker.control_count("GetServerInfo"), 1);
    // Auto tools without a grammar still work with the old wire contract.
    let prepared = frontend.prepare(request(&model, false)).await.unwrap();
    let response = frontend.dispatch(&worker.grpc_url, prepared).await;
    assert_eq!(response.status(), 200);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(worker.captured().len(), 1);
}

#[tokio::test]
async fn auto_tools_compose_the_answer_in_one_wire_constraint() {
    // Tool parameters have their own JSON schema. Look for the answer
    // constraint itself, independent of the parser's surrounding wrappers.
    fn contains_constraint(node: &Value, key: &str, expected: &Value) -> bool {
        match node {
            Value::Object(map) => {
                map.get(key) == Some(expected)
                    || map.values().any(|v| contains_constraint(v, key, expected))
            }
            Value::Array(items) => items.iter().any(|v| contains_constraint(v, key, expected)),
            _ => false,
        }
    }

    let model = model();
    let frontend = EngineFrontend::new();
    use vllm_router_rs::backend::pb::decoding_parameters::LegacyStructuredOutput as StructuredOutput;
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let schema = json!({"type":"object","properties":{"city_name":{"type":"string"}}});
    for (field, answer, key, expected) in [
        (
            "response_format",
            json!({"type":"json_object"}),
            "json_schema",
            json!({"type":"object"}),
        ),
        (
            "response_format",
            json!({"type":"json_schema","json_schema":{"name":"answer","schema":schema}}),
            "json_schema",
            schema,
        ),
        (
            "structured_outputs",
            json!({"regex":"answer[0-9]+"}),
            "pattern",
            json!("answer[0-9]+"),
        ),
    ] {
        let mut value = serde_json::to_value(request(&model, false)).unwrap();
        value[field] = answer;
        if field == "structured_outputs" {
            value["response_format"] = json!({"type":"text"});
        }
        for strict in [false, true] {
            value["tools"][0]["function"]["strict"] = json!(strict);
            let prepared = frontend
                .prepare(serde_json::from_value(value.clone()).unwrap())
                .await
                .unwrap();
            let response = frontend.dispatch(&worker.grpc_url, prepared).await;
            assert_eq!(response.status(), 200);
            let captured = worker.captured();
            let Some(StructuredOutput::StructuralTag(tag)) = captured
                .last()
                .unwrap()
                .request
                .decoding
                .as_ref()
                .unwrap()
                .legacy_structured_output
                .as_ref()
            else {
                panic!("expected one composed structural tag on the worker request");
            };
            let grammar: Value = serde_json::from_str(tag).unwrap();
            assert!(contains_constraint(&grammar, key, &expected), "{tag}");
            assert!(tag.contains("tool_call"), "{tag}");
        }
    }
    let mut conflict = request(&model, false);
    conflict.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    conflict.structured_outputs = Some(serde_json::from_value(json!({"regex":".*"})).unwrap());
    assert!(frontend.prepare(conflict).await.is_err());
    for invalid in [json!({"grammar":""}), json!({"structural_tag":"{}"})] {
        let mut req = request(&model, false);
        req.structured_outputs = Some(serde_json::from_value(invalid).unwrap());
        assert!(frontend.prepare(req).await.is_err());
    }
}

#[tokio::test]
async fn gated_requests_share_connection_probes_and_recheck_after_eviction() {
    let model = model();
    let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, "<think>ok</think>{}")),
        ..Default::default()
    })
    .await;
    let frontend = EngineFrontend::new();
    let mut req = request(&model, false);
    req.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let from_start = frontend.prepare(req.clone()).await.unwrap();
    let send = |prepared| frontend.dispatch(&worker.grpc_url, prepared);
    let counts = || {
        (
            worker.control_count("GetServerInfo"),
            worker.control_count("GetModelInfo"),
        )
    };
    assert_eq!(send(from_start).await.status(), 200);
    assert_eq!(counts(), (1, 0));
    req.tools = None;
    req.tool_choice = None;
    req.reasoning_effort = Some(vllm_router_rs::protocols::spec::ReasoningEffort::High);
    let gated = frontend.prepare(req).await.unwrap();
    let (a, b) = tokio::join!(send(gated.clone()), send(gated.clone()));
    assert_eq!((a.status().as_u16(), b.status().as_u16()), (200, 200));
    assert_eq!(counts(), (1, 1));
    frontend.remove_worker(&worker.grpc_url);
    assert_eq!(send(gated).await.status(), 200);
    assert_eq!(counts(), (2, 2));
}

#[tokio::test]
async fn gated_chat_retries_transient_probes_but_remembers_incompatible_schema() {
    use std::sync::atomic::Ordering::Relaxed;
    let model = model();
    let frontend = EngineFrontend::new();
    let mut req = request(&model, false);
    req.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let prepared = frontend.prepare(req).await.unwrap();
    for (version, status) in [("0.6.0", 200u16), ("0.5.9", 502), ("malformed", 502)] {
        let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
            frames: Some(frames(&model, OUTPUT)),
            ..MockVllmRs::with_proto_version(version)
        })
        .await;
        worker
            .state
            .server_info_failures_remaining
            .store(1, Relaxed);
        let send = || frontend.dispatch(&worker.grpc_url, prepared.clone());
        assert_eq!(send().await.status(), 503);
        assert!(worker.captured().is_empty());
        let (first, second) = tokio::join!(send(), send());
        assert_eq!(first.status(), status);
        assert_eq!(second.status(), status);
        assert_eq!(worker.control_count("GetServerInfo"), 2, "{version}");
        frontend.remove_worker(&worker.grpc_url);
        assert_eq!(send().await.status(), status);
        assert_eq!(worker.control_count("GetServerInfo"), 3);
        assert_eq!(worker.captured().len(), if status == 200 { 3 } else { 0 });
    }
}

#[tokio::test]
async fn constrained_chat_does_not_trust_a_replacement_on_the_same_address() {
    use tokio::net::{TcpListener, TcpStream};

    let model = model();
    let frontend = EngineFrontend::new();
    let mut req = request(&model, false);
    req.response_format = Some(serde_json::from_value(json!({"type":"json_object"})).unwrap());
    let prepared = frontend.prepare(req).await.unwrap();
    let first = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(frames(&model, OUTPUT)),
        ..Default::default()
    })
    .await;
    let legacy = MockVllmRsServer::spawn_with_state(MockVllmRs::with_proto_version("")).await;
    // Close the actual transport and change the upstream without evicting
    // the URI. A reconnecting channel must never reuse the earlier approval.
    let listener = Arc::new(TcpListener::bind("127.0.0.1:0").await.unwrap());
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let forward = |address: String| {
        let listener = listener.clone();
        tokio::spawn(async move {
            let (mut client, _) = listener.accept().await.unwrap();
            let mut worker = TcpStream::connect(address).await.unwrap();
            let _ = tokio::io::copy_bidirectional(&mut client, &mut worker).await;
        })
    };
    let connection = forward(first.addr.clone());
    assert_eq!(
        frontend.dispatch(&url, prepared.clone()).await.status(),
        200
    );
    connection.abort();
    let _ = connection.await;
    let replacement = forward(legacy.addr.clone());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let response = frontend.dispatch(&url, prepared.clone()).await;
            assert!(!response.status().is_success());
            assert!(legacy.captured().is_empty());
            if legacy.control_count("GetServerInfo") > 0 {
                let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
                assert!(String::from_utf8_lossy(&bytes).contains("worker schema"));
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("failed to recheck replacement");
    replacement.abort();
}

#[tokio::test]
async fn after_reasoning_constraints_require_a_matching_worker_parser() {
    let model = model();
    let frontend = EngineFrontend::new();
    let mut auto = serde_json::to_value(request(&model, false)).unwrap();
    auto["response_format"] = json!({"type":"json_object"});
    let mut explicit = auto.clone();
    explicit["tools"] = Value::Null;
    explicit["tool_choice"] = Value::Null;
    explicit["reasoning_effort"] = json!("high");
    // The composed tool grammar covers token zero. Only a standalone
    // answer constraint depends on the worker finding the reasoning boundary.
    for (value, from_start) in [(auto, true), (explicit, false)] {
        let prepared = frontend
            .prepare(serde_json::from_value(value).unwrap())
            .await
            .unwrap();
        for parser in ["", "deepseek_r1"] {
            let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
                reasoning_parser: parser.into(),
                ..Default::default()
            })
            .await;
            let response = frontend.dispatch(&worker.grpc_url, prepared.clone()).await;
            if from_start {
                assert_eq!(response.status(), 200);
                let captured = worker.captured();
                assert_eq!(
                    captured[0]
                        .request
                        .engine_reasoning_gate
                        .as_ref()
                        .unwrap()
                        .reasoning_ended,
                    Some(true)
                );
            } else {
                assert_eq!(response.status(), 502);
                assert!(worker.captured().is_empty());
            }
        }
    }
}

#[tokio::test]
async fn explicit_answer_constraints_use_rendered_reasoning_kwargs_on_both_pd_legs() {
    let model = model();
    let frontend = EngineFrontend::new();
    for (field, constraint, thinking) in [
        ("response_format", json!({"type":"json_object"}), true),
        ("structured_outputs", json!({"regex":".*"}), false),
    ] {
        let mut value = serde_json::to_value(request(&model, false)).unwrap();
        value["tools"] = Value::Null;
        value["tool_choice"] = Value::Null;
        value["reasoning_effort"] = json!("high");
        value[field] = constraint;
        // No raw kwargs in the first case: enable_thinking must come from
        // rendering typed reasoning_effort. Explicit overrides still win.
        if !thinking {
            value["chat_template_kwargs"] = json!({"enable_thinking":false});
        }
        let output = if thinking {
            "<think>Think.</think>{\"ok\":true}"
        } else {
            "{\"ok\":true}"
        };
        let prefill = MockVllmRsServer::spawn().await;
        let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
            frames: Some(frames(&model, output)),
            ..Default::default()
        })
        .await;
        let prepared = frontend
            .prepare(serde_json::from_value(value).unwrap())
            .await
            .unwrap();
        let handoff = frontend
            .prefill(
                &prefill.grpc_url,
                &prepared,
                "reasoning-json".into(),
                &json!({}),
            )
            .await
            .unwrap()
            .kv_transfer_params;
        let response = frontend
            .dispatch_decode(&decode.grpc_url, prepared, "reasoning-json".into(), handoff)
            .await;
        assert_eq!(response.status(), 200);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "{\"ok\":true}");
        for captured in [prefill.captured(), decode.captured()] {
            let gate = captured[0]
                .request
                .engine_reasoning_gate
                .as_ref()
                .expect("explicit answer constraints need the rendered thinking mode");
            assert_eq!(
                gate.reasoning_ended, None,
                "the engine must infer the prompt's reasoning boundary"
            );
            use vllm_router_rs::backend::pb::engine_reasoning_gate::ChatTemplateKwargsEncoding;
            let Some(ChatTemplateKwargsEncoding::ChatTemplateKwargs(fields)) =
                gate.chat_template_kwargs_encoding.as_ref()
            else {
                panic!("expected backward-compatible template kwargs");
            };
            let kwargs = vllm_router_rs::backend::convert::proto_struct_to_json(fields);
            assert_eq!(kwargs["reasoning_effort"], "high");
            assert_eq!(kwargs["enable_thinking"], thinking);
            use vllm_router_rs::backend::pb::decoding_parameters::LegacyStructuredOutput as StructuredOutput;
            let expected = if field == "response_format" {
                StructuredOutput::JsonObject(true)
            } else {
                StructuredOutput::Regex(".*".into())
            };
            assert_eq!(
                captured[0]
                    .request
                    .decoding
                    .as_ref()
                    .unwrap()
                    .legacy_structured_output,
                Some(expected)
            );
        }
    }
}
