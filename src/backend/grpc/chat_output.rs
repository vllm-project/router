//! Adapt the existing token stream through vLLM's request-local chat processor.
//! Transport, P/D handoff and cancellation remain owned by the gRPC backend.

use super::*;
use futures_util::stream::BoxStream;
use std::sync::atomic::{AtomicU16, Ordering};
use vllm_chat::{AssistantBlockKind, AssistantMessageExt, ChatEvent, DynChatOutputProcessor};
use vllm_text::output::{DecodedText, DecodedTextEvent, Finished, SampledDelta};

use crate::protocols::spec::{FunctionCallDelta, FunctionCallResponse, ToolCall, ToolCallDelta};

fn parser_error(message: impl ToString) -> vllm_chat::Error {
    vllm_chat::Error::ChatTemplate(message.to_string())
}

fn decoded_events(
    mut stream: tonic::Streaming<super::super::pb::GenerateResponse>,
    reply: &ChatReply,
    error_status: Arc<AtomicU16>,
) -> BoxStream<'static, vllm_chat::Result<DecodedTextEvent>> {
    let tok = reply.tok.clone();
    let prompt_ids = reply.prompt_ids.clone();
    let skip_special = reply.skip_special;
    let prefer_worker_text = reply.prefer_worker_text;
    let timeout = reply.request_timeout;
    let on_first_output = reply.on_first_output.clone();
    let observer = reply.observer.clone();
    async_stream::try_stream! {
        let mut detok = tok.as_ref().map(|t| decode_stream(&**t, &prompt_ids, skip_special));
        let mut prompt_tokens = prompt_ids.len();
        let mut engine_prompt_tokens = None;
        let mut output_tokens = 0;
        let mut first = false;
        yield DecodedTextEvent::Start { prompt_token_ids: prompt_ids.clone(), prompt_logprobs: None };
        loop {
            let msg = tokio::time::timeout(timeout, stream.next()).await
                .map_err(|_| {
                    error_status.store(StatusCode::GATEWAY_TIMEOUT.as_u16(), Ordering::Relaxed);
                    parser_error("gRPC stream exceeded request timeout")
                })?
                .ok_or_else(|| parser_error("gRPC stream closed before finish_info"))?
                .map_err(|e| {
                    error_status.store(grpc_status_code(&e).as_u16(), Ordering::Relaxed);
                    parser_error(format!("gRPC stream: {}", e.message()))
                })?;
            if let Some(info) = &msg.prompt_info {
                prompt_tokens = info.num_prompt_tokens as usize;
                engine_prompt_tokens = Some(prompt_tokens);
            }
            let Some(output) = &msg.outputs else { continue };
            output_tokens += output.num_tokens as usize;
            let terminal = output.finish_info.as_ref();
            let mut decoded = DecodedText::default();
            if prefer_worker_text || detok.is_none() || output.token_ids.is_empty() {
                decoded.text = output.text.clone();
            } else if let Some(decoder) = detok.as_mut() {
                for id in &output.token_ids {
                    decoder.push_token(*id).map_err(parser_error)?;
                    if let Some(chunk) = decoder.next_chunk() { decoded.append(chunk); }
                }
            }
            if !prefer_worker_text && terminal.is_some() {
                if let Some(decoder) = detok.as_mut() {
                    let (tail, _) = decoder.flush(None).map_err(parser_error)?;
                    if let Some(tail) = tail { decoded.append(tail); }
                }
            }
            notify_first_output(&msg, &decoded.text, &mut first, on_first_output.as_ref());
            let finished = if let Some(info) = terminal {
                let finish_reason = match FinishReason::try_from(info.finish_reason) {
                    Ok(FinishReason::Stop) => vllm_chat::FinishReason::stop_eos(),
                    Ok(FinishReason::Length) => vllm_chat::FinishReason::Length,
                    Ok(FinishReason::Aborted) => Err(parser_error("gRPC generation aborted"))?,
                    _ => Err(parser_error("gRPC generation returned an unknown finish reason"))?,
                };
                if let Some(observer) = &observer {
                    observer.record_usage(EngineUsage { prompt_tokens: engine_prompt_tokens, completion_tokens: output_tokens });
                }
                let mut finished = Finished { usage: Default::default(), finish_reason, kv_transfer_params: None, ec_transfer_params: None };
                finished.usage.prompt_token_count = prompt_tokens;
                finished.usage.output_token_count = output_tokens;
                Some(Box::new(finished))
            } else { None };
            yield DecodedTextEvent::TextDelta {
                decoded,
                sampled: SampledDelta { token_ids: output.token_ids.clone(), logprobs: None },
                finished,
            };
            if terminal.is_some() { break; }
        }
    }.boxed()
}

fn finish_name(reason: &vllm_chat::FinishReason, has_tools: bool) -> String {
    match reason {
        vllm_chat::FinishReason::Stop(_) if has_tools => "tool_calls",
        vllm_chat::FinishReason::Stop(_) => "stop",
        vllm_chat::FinishReason::Length => "length",
        _ => "abort",
    }
    .into()
}

fn usage(value: &vllm_chat::ChatTokenUsage) -> Usage {
    Usage {
        prompt_tokens: value.prompt_token_count as u32,
        completion_tokens: value.output_token_count as u32,
        total_tokens: (value.prompt_token_count + value.output_token_count) as u32,
        completion_tokens_details: None,
    }
}

pub(super) async fn respond(
    stream: tonic::Streaming<super::super::pb::GenerateResponse>,
    mut reply: ChatReply,
    processor: DynChatOutputProcessor,
    streaming: bool,
    allow_tools: bool,
) -> Response {
    // Streaming P/D commitment is recorded when the response frame is consumed,
    // through GrpcStreamTask; the raw engine callback is for collected replies.
    if streaming {
        reply.on_first_output = None;
    }
    let error_status = Arc::new(AtomicU16::new(StatusCode::BAD_GATEWAY.as_u16()));
    let events = match processor.process(decoded_events(stream, &reply, error_status.clone())) {
        Ok(events) => events,
        Err(error) => {
            if let Some(observer) = &reply.observer {
                observer.record_error();
            }
            return (
                StatusCode::BAD_GATEWAY,
                format!("chat output parser: {error}"),
            )
                .into_response();
        }
    };
    // Unified parsers may recognize tool syntax even when the request disables
    // tools. Fail the response instead of exposing an unrequested call.
    let events = events
        .map(move |event| {
            let has_tools = match &event {
                Ok(ChatEvent::ToolCallStart { .. } | ChatEvent::ToolCallArgumentsDelta { .. }) => {
                    true
                }
                Ok(ChatEvent::Done { message, .. }) => message.has_tool_calls(),
                _ => false,
            };
            if has_tools && !allow_tools {
                Err(parser_error(
                    "model returned a tool call when tool calling is disabled",
                ))
            } else {
                event
            }
        })
        .boxed();
    if streaming {
        stream_events(events, reply).await
    } else {
        collect_events(events, reply, error_status).await
    }
}

async fn collect_events(
    mut events: BoxStream<'static, vllm_chat::Result<ChatEvent>>,
    reply: ChatReply,
    error_status: Arc<AtomicU16>,
) -> Response {
    while let Some(event) = events.next().await {
        match event {
            Ok(ChatEvent::Done {
                message,
                usage: tokens,
                finish_reason,
                ..
            }) => {
                let finish = finish_name(&finish_reason, message.has_tool_calls());
                let mut response = final_response(
                    &reply.request_id,
                    &reply.model,
                    reply.created,
                    message.text(),
                    Some(finish),
                    tokens.prompt_token_count as u32,
                    tokens.output_token_count as u32,
                );
                if let crate::protocols::spec::ChatMessage::Assistant {
                    content,
                    reasoning,
                    tool_calls,
                    ..
                } = &mut response.choices[0].message
                {
                    if message.text().is_empty() {
                        *content = None;
                    }
                    *reasoning = message.reasoning();
                    let calls: Vec<_> = message
                        .tool_calls()
                        .map(|call| ToolCall {
                            id: call.id.clone(),
                            tool_type: "function".into(),
                            function: FunctionCallResponse {
                                name: call.name.clone(),
                                arguments: Some(call.arguments.clone()),
                            },
                        })
                        .collect();
                    *tool_calls = (!calls.is_empty()).then_some(calls);
                }
                reply.abort.disarm();
                let mut response = axum::Json(response).into_response();
                if crate::backend::stages_enabled() {
                    response
                        .headers_mut()
                        .insert("x-router-stages", stages_header(&reply.stages));
                }
                return response;
            }
            Err(error) => {
                if let Some(observer) = &reply.observer {
                    observer.record_error();
                }
                let status = StatusCode::from_u16(error_status.load(Ordering::Relaxed))
                    .unwrap_or(StatusCode::BAD_GATEWAY);
                return (status, format!("chat output stream: {error}")).into_response();
            }
            _ => {}
        }
    }
    if let Some(observer) = &reply.observer {
        observer.record_error();
    }
    (
        StatusCode::BAD_GATEWAY,
        "chat output stream closed before Done",
    )
        .into_response()
}

async fn stream_events(
    mut events: BoxStream<'static, vllm_chat::Result<ChatEvent>>,
    reply: ChatReply,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let (mut producer_output_frame, output_frame) = output_frame_tracking();
    let (failed_tx, failed_rx) = watch::channel(false);
    let stages = reply.stages.clone();
    let producer = tokio::spawn(async move {
        let mut tool_indices = std::collections::HashMap::new();
        let mut failure = "chat output stream closed before Done".to_string();
        while let Some(event) = events.next().await {
            let mut chunk = super::super::openai::stream_chunk(
                &reply.request_id,
                &reply.model,
                reply.created,
                "",
                false,
                None,
                None,
            );
            let delta = &mut chunk.choices[0].delta;
            let mut generated = false;
            let mut done = false;
            match event {
                Ok(ChatEvent::Start { .. }) => delta.role = Some("assistant".into()),
                Ok(ChatEvent::BlockDelta {
                    kind, delta: text, ..
                }) => {
                    if text.is_empty() {
                        continue;
                    }
                    generated = true;
                    match kind {
                        AssistantBlockKind::Text => delta.content = Some(text),
                        AssistantBlockKind::Reasoning => delta.reasoning = Some(text),
                        AssistantBlockKind::ToolCall => continue,
                    }
                }
                Ok(ChatEvent::ToolCallStart { index, id, name }) => {
                    let tool_index = tool_indices.len() as u32;
                    tool_indices.insert(index, tool_index);
                    delta.tool_calls = Some(vec![ToolCallDelta {
                        index: tool_index,
                        id: Some(id),
                        tool_type: Some("function".into()),
                        function: Some(FunctionCallDelta {
                            name: Some(name),
                            arguments: Some(String::new()),
                        }),
                    }]);
                    generated = true;
                }
                Ok(ChatEvent::ToolCallArgumentsDelta {
                    index,
                    delta: arguments,
                }) => {
                    let Some(index) = tool_indices.get(&index).copied() else {
                        failure = "chat output parser returned arguments before a tool call".into();
                        break;
                    };
                    delta.tool_calls = Some(vec![ToolCallDelta {
                        index,
                        id: None,
                        tool_type: None,
                        function: Some(FunctionCallDelta {
                            name: None,
                            arguments: Some(arguments),
                        }),
                    }]);
                    generated = true;
                }
                Ok(ChatEvent::Done {
                    message,
                    usage: tokens,
                    finish_reason,
                    ..
                }) => {
                    chunk.choices[0].finish_reason =
                        Some(finish_name(&finish_reason, message.has_tool_calls()));
                    if !send_stream_chunk(
                        &tx,
                        &mut producer_output_frame,
                        super::super::openai::format_sse(&chunk),
                        false,
                    ) {
                        break;
                    }
                    if reply.include_usage {
                        let line = sse_usage_chunk(
                            ResponseShape::Chat,
                            &reply.request_id,
                            &reply.model,
                            reply.created,
                            usage(&tokens),
                        );
                        if !send_stream_chunk(&tx, &mut producer_output_frame, line, false) {
                            break;
                        }
                    }
                    done = true;
                }
                Err(error) => {
                    failure = format!("chat output stream: {error}");
                    break;
                }
                _ => continue,
            }
            if done {
                let _ = send_stream_chunk(&tx, &mut producer_output_frame, SSE_DONE.into(), false);
                reply.abort.disarm();
                return;
            }
            if !send_stream_chunk(
                &tx,
                &mut producer_output_frame,
                super::super::openai::format_sse(&chunk),
                generated,
            ) {
                break;
            }
        }
        let line = format!("data: {}\n\n", serde_json::json!({"error": failure}));
        let _ = send_stream_chunk(&tx, &mut producer_output_frame, line, false);
        if let Some(observer) = &reply.observer {
            observer.record_error();
        }
        failed_tx.send_replace(true);
    });
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    if crate::backend::stages_enabled() {
        response
            .headers_mut()
            .insert("x-router-stages", stages_header(&stages));
    }
    response
        .extensions_mut()
        .insert(GrpcStreamTask::with_output_frame(producer, output_frame).with_failure(failed_rx));
    response
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[path = "../../../tests/rust/common/grpc_frontend_fixture.rs"]
mod fixture;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[path = "../../../tests/rust/common/mock_vllm_rs.rs"]
mod mock_worker;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::{
        fixture,
        mock_worker::{MockVllmRs, MockVllmRsServer},
    };
    use crate::backend::{EngineFrontend, EngineOutcomeObserver};
    use axum::body::to_bytes;
    use serde_json::{json, Value};
    use std::sync::Arc;
    use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer};

    #[tokio::test]
    async fn observed_prompt_usage_requires_engine_evidence() {
        let source = fixture::qwen_model_fixture();
        let model = tempfile::Builder::new().prefix("Qwen3-").tempdir().unwrap();
        for file in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
            std::fs::copy(source.path().join(file), model.path().join(file)).unwrap();
        }
        let tokenizer = HuggingFaceTokenizer::new(&model.path().join("tokenizer.json")).unwrap();
        let ids = tokenizer.encode("plain answer", false).unwrap();
        let frontend = EngineFrontend::new();
        for omit_prompt_info in [false, true] {
            let worker = MockVllmRsServer::spawn_with_state(MockVllmRs {
                frames: Some(vec![("plain answer".into(), ids.clone())]),
                omit_prompt_info,
                ..Default::default()
            })
            .await;
            for stream in [false, true] {
                let request = serde_json::from_value(json!({
                    "model":model.path().to_str().unwrap(),
                    "messages":[{"role":"user","content":"hello"}],
                    "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
                    "tool_choice":"auto", "stream":stream, "stream_options":{"include_usage":true}
                })).unwrap();
                let prepared = frontend.prepare(request).await.unwrap();
                let prompt_tokens = prepared.tokenized.token_ids.len();
                let observer = Arc::new(EngineOutcomeObserver::default());
                let response = frontend
                    .dispatch_with_first_output(
                        &worker.grpc_url,
                        prepared,
                        None,
                        Some(observer.clone()),
                    )
                    .await;
                assert_eq!(response.status(), 200);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let body = String::from_utf8(bytes.to_vec()).unwrap();
                let client_usage: Value = if stream {
                    assert!(body.contains("[DONE]"));
                    body.lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                        .find_map(|value| value.get("usage").filter(|u| !u.is_null()).cloned())
                        .unwrap()
                } else {
                    serde_json::from_str::<Value>(&body).unwrap()["usage"].clone()
                };
                assert_eq!(client_usage["prompt_tokens"], prompt_tokens);
                let observed = observer.usage().unwrap();
                assert_eq!(
                    observed.prompt_tokens,
                    (!omit_prompt_info).then_some(prompt_tokens)
                );
                assert_eq!(observed.completion_tokens, ids.len());
                assert!(!observer.failed());
            }
        }
    }
}
