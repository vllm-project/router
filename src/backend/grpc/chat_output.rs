//! Adapt the existing token stream through vLLM's request-local chat processor.
//! Transport, P/D handoff and cancellation remain owned by the gRPC backend.

use super::{
    decode_stream, final_response, grpc_sse_channel, grpc_status_code, has_generated_output,
    notify_first_output, progress_only, publish_terminal, read_generation, sse_usage_chunk,
    stages_header, ChatReply, EngineUsage, Enqueue, FinishReason, GrpcStreamTask, ResponseShape,
    Usage, SSE_DONE,
};
use axum::{
    body::Body,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use futures_util::{stream::BoxStream, StreamExt};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::sync::watch;
use vllm_chat::{AssistantBlockKind, AssistantMessageExt, ChatEvent, DynChatOutputProcessor};
use vllm_text::output::{DecodedText, DecodedTextEvent, Finished, SampledDelta};

use crate::protocols::spec::{FunctionCallDelta, FunctionCallResponse, ToolCall, ToolCallDelta};

fn parser_error(message: impl ToString) -> vllm_chat::Error {
    vllm_chat::Error::ChatTemplate(message.to_string())
}

// Worker stop-string buffering can lag local decoding. Keep its visible
// boundary while retaining the token anchors required by upstream parsers.
fn worker_visible_prefix(
    decoded: &mut DecodedText,
    visible: &mut String,
    terminal: bool,
) -> vllm_chat::Result<DecodedText> {
    if decoded.text.starts_with(visible.as_str()) {
        let prefix = decoded.drain_prefix(visible.len());
        visible.clear();
        Ok(prefix)
    } else if !terminal && visible.starts_with(decoded.text.as_str()) {
        // The local decoder may need a later token to complete a character.
        Ok(DecodedText::default())
    } else {
        Err(parser_error(
            "gRPC worker text does not match local token decoding",
        ))
    }
}

// The gRPC worker keeps the terminal ID in sampled tokens. Hide only a
// matching, explicitly marked stop from text, even when the tool parser
// needs other special tokens to remain visible.
fn decodable_ids(output: &super::super::pb::SequenceOutput, no_stop_trim: bool) -> &[u32] {
    use super::super::pb::finish_info::StopReason;
    let ids = &output.token_ids;
    let Some(finish) = output
        .finish_info
        .as_ref()
        .filter(|finish| !no_stop_trim && finish.finish_reason == FinishReason::Stop as i32)
    else {
        return ids;
    };
    match finish.stop_reason {
        Some(StopReason::EosTokenId(id) | StopReason::StopTokenId(id))
            if ids.last() == Some(&id) =>
        {
            &ids[..ids.len() - 1]
        }
        _ => ids,
    }
}

// Carry the transport status through the chat parser.
type ReadFailure = Arc<OnceLock<StatusCode>>;

fn decoded_events(
    mut stream: impl futures_util::Stream<Item = Result<super::super::pb::GenerateResponse, tonic::Status>>
        + Send
        + Unpin
        + 'static,
    reply: &mut ChatReply,
    error_status: ReadFailure,
) -> BoxStream<'static, vllm_chat::Result<DecodedTextEvent>> {
    let tok = reply.tok.clone();
    let prompt_ids = reply.prompt_ids.clone();
    let skip_special = reply.skip_special;
    let prefer_worker_text = reply.prefer_worker_text;
    let no_stop_trim = reply.no_stop_trim;
    let timeout = reply.request_timeout;
    let deadline = reply.deadline;
    // Output-frame tracking drives streaming load accounting. This separate
    // callback commits routing history and releases EPD transfers on generation.
    let mut on_first_output = reply.on_first_output.take();
    let on_progress = reply.on_progress.take();
    let observer = reply.observer.clone();
    let last_output = reply.last_output.clone();
    async_stream::try_stream! {
        let mut detok = tok.as_ref().map(|t| decode_stream(&**t, &prompt_ids, skip_special));
        let mut prompt_tokens = prompt_ids.len();
        let mut engine_prompt_tokens = None;
        let mut output_tokens = 0;
        let mut pending_decoded = DecodedText::default();
        let mut pending_visible = String::new();
        yield DecodedTextEvent::Start { prompt_token_ids: prompt_ids.clone(), prompt_logprobs: None, prompt_token_id_logprobs: None, prompt_cache_usage: Default::default() };
        loop {
            let msg = read_generation(&mut stream, timeout, deadline).await
                .map_err(|e| {
                    let error = parser_error(format!("gRPC stream: {}", e.message()));
                    let _ = error_status.set(grpc_status_code(&e));
                    error
                })?
                .ok_or_else(|| parser_error("gRPC stream closed before finish_info"))?;
            if progress_only(&msg, on_progress.as_ref()) { continue; }
            if let Some(info) = &msg.prompt_info {
                prompt_tokens = info.num_prompt_tokens as usize;
                engine_prompt_tokens = Some(prompt_tokens);
            }
            let Some(output) = &msg.outputs else { continue };
            if output.num_tokens > 0 && output.token_ids.is_empty() {
                Err::<(), _>(parser_error("gRPC worker omitted requested output token IDs for generated tokens"))?;
            }
            if has_generated_output(&msg, "") {
                *last_output.lock() = Some(tokio::time::Instant::now());
            }
            output_tokens += output.num_tokens as usize;
            let terminal = output.finish_info.as_ref();
            let mut decoded = DecodedText::default();
            if let Some(decoder) = detok.as_mut() {
                for id in decodable_ids(output, no_stop_trim) {
                    decoder.push_token(*id).map_err(parser_error)?;
                    if let Some(chunk) = decoder.next_chunk() { decoded.append(chunk); }
                }
                if terminal.is_some() {
                    let (tail, _) = decoder.flush(None).map_err(parser_error)?;
                    if let Some(tail) = tail { decoded.append(tail); }
                }
                if prefer_worker_text {
                    pending_decoded.append(decoded);
                    pending_visible.push_str(&output.text);
                    decoded = worker_visible_prefix(&mut pending_decoded, &mut pending_visible, terminal.is_some())?;
                }
            } else {
                decoded.text = output.text.clone();
            }
            if on_first_output.is_some() {
                notify_first_output(&msg, has_generated_output(&msg, &decoded.text), &mut on_first_output);
            }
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
                let mut finished = Finished { usage: Default::default(), finish_reason, kv_transfer_params: None, ec_transfer_params: None, aux_objects: None, spec_decode_metrics: None, weight_versions: None, routed_experts: None, timestamps: Default::default() };
                finished.usage.prompt_token_count = prompt_tokens;
                finished.usage.output_token_count = output_tokens;
                Some(Box::new(finished))
            } else { None };
            yield DecodedTextEvent::TextDelta {
                decoded,
                sampled: SampledDelta { token_ids: output.token_ids.clone(), ..Default::default() },
                finished,
            };
            if terminal.is_some() { break; }
        }
    }.boxed()
}

fn finish_name(reason: &vllm_chat::FinishReason, has_tools: bool, named: bool) -> String {
    match reason {
        // vLLM keeps the call payload but reports a normal stop for a named tool.
        vllm_chat::FinishReason::Stop(_) if has_tools && !named => "tool_calls",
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
        completion_tokens_details: Some(crate::protocols::spec::CompletionTokensDetails {
            reasoning_tokens: Some(value.reasoning_tokens as u32),
        }),
    }
}

pub(super) async fn respond(
    stream: tonic::Streaming<super::super::pb::GenerateResponse>,
    opening: Option<super::super::pb::GenerateResponse>,
    mut reply: ChatReply,
    processor: DynChatOutputProcessor,
    stall_timeout: Option<Duration>,
) -> Response {
    // A guarded Decode has already read one frame to detect a refusal.
    // It may contain actual output, including the only finish frame.
    let stream = futures_util::stream::iter(opening.map(Ok)).chain(stream);
    let error_status = ReadFailure::default();
    let events = match processor.process(decoded_events(stream, &mut reply, error_status.clone())) {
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
    if let Some(timeout) = stall_timeout {
        stream_events(events, reply, timeout).await
    } else {
        collect_events(events, reply, error_status).await
    }
}

async fn collect_events(
    mut events: BoxStream<'static, vllm_chat::Result<ChatEvent>>,
    reply: ChatReply,
    error_status: ReadFailure,
) -> Response {
    while let Some(event) = events.next().await {
        match event {
            Ok(ChatEvent::Done {
                message,
                usage: tokens,
                finish_reason,
                ..
            }) => {
                let finish = finish_name(
                    &finish_reason,
                    message.has_tool_calls(),
                    reply.is_named_tool_choice,
                );
                let mut response = final_response(
                    &reply.request_id,
                    &reply.model,
                    reply.created,
                    message.text(),
                    Some(finish),
                    tokens.prompt_token_count as u32,
                    tokens.output_token_count as u32,
                );
                response.usage = Some(usage(&tokens));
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
                    if reply.include_reasoning {
                        *reasoning = message.reasoning();
                    }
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
                return (
                    error_status
                        .get()
                        .copied()
                        .unwrap_or(StatusCode::BAD_GATEWAY),
                    format!("chat output stream: {error}"),
                )
                    .into_response();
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
    timeout: Duration,
) -> Response {
    let (mut sender, body, output_frame) = grpc_sse_channel(timeout);
    let handoff = body.stall_arm.clone();
    let (failed_tx, failed_rx) = watch::channel(false);
    let client_ended = Arc::new(AtomicBool::new(false));
    let producer_client_ended = client_ended.clone();
    let last_output = reply.last_output.clone();
    let stages = reply.stages.clone();
    let producer = tokio::spawn(async move {
        let mut failure = "chat output stream closed before Done".to_string();
        loop {
            let event = tokio::select! {
                biased;
                _ = sender.tx.closed() => return,
                event = events.next() => match event {
                    Some(event) => event,
                    None => break,
                },
            };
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
                        AssistantBlockKind::Reasoning if reply.include_reasoning => {
                            delta.reasoning = Some(text)
                        }
                        AssistantBlockKind::Reasoning => continue,
                        AssistantBlockKind::ToolCall => continue,
                    }
                }
                Ok(ChatEvent::ToolCallStart { index, id, name }) => {
                    // vllm-chat numbers tool calls independently of text blocks.
                    delta.tool_calls = Some(vec![ToolCallDelta {
                        index: index as u32,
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
                    delta.tool_calls = Some(vec![ToolCallDelta {
                        index: index as u32,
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
                    // Done confirms engine completion. The client can still
                    // disconnect while any of the final frames awaits capacity.
                    reply.abort.disarm();
                    chunk.choices[0].finish_reason = Some(finish_name(
                        &finish_reason,
                        message.has_tool_calls(),
                        reply.is_named_tool_choice,
                    ));
                    if !matches!(
                        sender
                            .enqueue(super::super::openai::format_sse(&chunk), false)
                            .await,
                        Enqueue::Queued
                    ) {
                        return;
                    }
                    if reply.include_usage {
                        let line = sse_usage_chunk(
                            ResponseShape::Chat,
                            &reply.request_id,
                            &reply.model,
                            reply.created,
                            usage(&tokens),
                        );
                        if !matches!(sender.enqueue(line, false).await, Enqueue::Queued) {
                            return;
                        }
                    }
                    let _ = sender.enqueue(SSE_DONE.into(), false).await;
                    return;
                }
                Err(error) => {
                    failure = format!("chat output stream: {error}");
                    break;
                }
                _ => continue,
            }
            let frame = super::super::openai::format_sse(&chunk);
            if !matches!(sender.enqueue(frame, generated).await, Enqueue::Queued) {
                // Disconnect and stall both drop the unfinished RPC. A slow
                // client is not an engine error and must not trip its circuit.
                producer_client_ended.store(true, Ordering::Release);
                return;
            }
        }
        if let Some(observer) = &reply.observer {
            observer.record_error();
        }
        // A full client queue must not hold the failed RPC or delay Decode Abort.
        drop(events);
        drop(reply.abort);
        failed_tx.send_replace(true);
        publish_terminal(
            &sender.terminal,
            format!("data: {}\n\n", serde_json::json!({"error":failure})),
        );
    });
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    if let Some(arm) = handoff {
        response.extensions_mut().insert(arm);
    }
    if crate::backend::stages_enabled() {
        response
            .headers_mut()
            .insert("x-router-stages", stages_header(&stages));
    }
    response.extensions_mut().insert(
        GrpcStreamTask::with_output_frame(producer, output_frame)
            .with_failure(failed_rx)
            .with_client_ended(client_ended)
            .with_last_output(last_output),
    );
    response
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::super::{Channel, EngineAbortGuard, EngineOutcomeObserver};
    use super::*;
    use crate::backend::pb::{FinishInfo, GenerateResponse, PromptInfo, SequenceOutput};
    use std::time::{Duration, Instant};
    use tokio::sync::mpsc;

    use super::super::GRPC_SSE_QUEUE_CHUNKS as FRAME_CAPACITY;
    const STALL_TIMEOUT: Duration = Duration::from_secs(3);

    fn test_reply(observer: Option<Arc<EngineOutcomeObserver>>) -> ChatReply {
        ChatReply {
            request_id: "usage-test".into(),
            model: "test".into(),
            created: 0,
            tok: None,
            prompt_ids: vec![1, 2, 3].into(),
            skip_special: true,
            prefer_worker_text: true,
            no_stop_trim: false,
            is_named_tool_choice: false,
            include_reasoning: true,
            include_usage: true,
            shape: ResponseShape::Chat,
            emit_token_ids: false,
            request_timeout: Duration::from_secs(1),
            deadline: tokio::time::Instant::now() + Duration::from_secs(1),
            stages: serde_json::json!({}),
            t_req: Instant::now(),
            on_first_output: None,
            on_progress: None,
            fail_on_abort: false,
            abort: EngineAbortGuard::default(),
            observer,
            last_output: Default::default(),
        }
    }

    fn arm_abort(reply: &mut ChatReply) -> tokio::sync::oneshot::Receiver<()> {
        let (probe, rx) = tokio::sync::oneshot::channel();
        let channel = Channel::from_static("http://localhost").connect_lazy();
        reply.abort = EngineAbortGuard::new(
            &channel,
            Some(&reply.request_id),
            reply.request_timeout,
            None,
        );
        reply.abort.answered();
        reply.abort.abort_probe = Some(probe);
        rx
    }

    #[tokio::test(start_paused = true)]
    async fn parsed_cancellation_uses_the_rpc_deadline_even_after_prompt_info() {
        for (late, expected) in [
            (false, StatusCode::BAD_GATEWAY),
            (true, StatusCode::GATEWAY_TIMEOUT),
        ] {
            let mut reply = test_reply(None);
            let deadline = reply.deadline;
            let stream = async_stream::stream! {
                tokio::time::sleep_until(deadline - Duration::from_millis(500)).await;
                yield Ok(GenerateResponse {
                    prompt_info: Some(PromptInfo::default()),
                    ..Default::default()
                });
                if late {
                    tokio::time::sleep_until(deadline).await;
                }
                yield Err(tonic::Status::cancelled("stream reset"));
            };
            let failure = ReadFailure::default();
            let mut events = decoded_events(stream.boxed(), &mut reply, failure.clone());
            while let Some(Ok(_)) = events.next().await {}
            assert_eq!(failure.get(), Some(&expected));
        }
    }

    #[tokio::test]
    async fn decode_failure_is_signalled_as_soon_as_backpressure_allows_reading_it() {
        for extra in [0, 4] {
            let (tx, mut rx) = mpsc::channel(1);
            let events = futures_util::stream::iter((0..FRAME_CAPACITY + extra).map(move |i| {
                if i == FRAME_CAPACITY {
                    tx.try_send(()).unwrap();
                }
                Ok(ChatEvent::BlockDelta {
                    index: 0,
                    kind: AssistantBlockKind::Text,
                    delta: "x".into(),
                    token_count: Some(1),
                })
            }));
            let events = events.chain(futures_util::stream::once(async {
                Err(parser_error("injected failure"))
            }));
            let mut reply = test_reply(None);
            let mut abort = arm_abort(&mut reply);
            let mut response = stream_events(events.boxed(), reply, STALL_TIMEOUT).await;
            let failure = response
                .extensions()
                .get::<GrpcStreamTask>()
                .unwrap()
                .failure();
            tokio::pin!(failure);
            if extra > 0 {
                // Without a reader the parser error is behind a blocked data send.
                tokio::time::timeout(Duration::from_secs(2), rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(futures_util::poll!(&mut failure).is_pending());
                use http_body_util::BodyExt;
                for _ in 0..extra {
                    response.body_mut().frame().await.unwrap().unwrap();
                }
            }
            // The queue is full again. Signalling must precede sending the error frame.
            tokio::time::timeout(Duration::from_secs(2), failure)
                .await
                .unwrap();
            // The body is still full, but engine cleanup must already have started.
            assert_eq!(abort.try_recv(), Ok(()));
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert!(String::from_utf8_lossy(&body).contains("injected failure"));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn disconnect_or_stall_while_delivering_done_does_not_fail_the_engine() {
        // Fill the queue before the finish, usage or [DONE] frame.
        for (count, stall) in [
            (FRAME_CAPACITY, false),
            (FRAME_CAPACITY, true),
            (FRAME_CAPACITY - 1, true),
        ] {
            let observer = Arc::new(EngineOutcomeObserver::default());
            let (tx, rx) = tokio::sync::oneshot::channel();
            let events = futures_util::stream::iter((0..count).map(|_| {
                Ok(ChatEvent::BlockDelta {
                    index: 0,
                    kind: AssistantBlockKind::Text,
                    delta: "x".into(),
                    token_count: Some(1),
                })
            }))
            .chain(futures_util::stream::once(async move {
                tx.send(()).unwrap();
                Ok(ChatEvent::Done {
                    message: Default::default(),
                    usage: Default::default(),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: vllm_chat::FinishReason::stop_eos(),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                })
            }));
            let mut reply = test_reply(Some(observer.clone()));
            let abort = arm_abort(&mut reply);
            let mut response = stream_events(events.boxed(), reply, STALL_TIMEOUT).await;
            let stream_task = response.extensions().get::<GrpcStreamTask>();
            let stream_task = stream_task.unwrap().clone();
            let task = stream_task.take().unwrap();
            rx.await.unwrap();
            if stall {
                use http_body_util::BodyExt;
                response.body_mut().frame().await.unwrap().unwrap();
                tokio::time::timeout(Duration::from_secs(4), task)
                    .await
                    .unwrap()
                    .unwrap();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let text = String::from_utf8(body.to_vec()).unwrap();
                assert!(text.contains("stalled") && !text.contains("[DONE]"));
            } else {
                drop(response);
                tokio::time::timeout(Duration::from_secs(2), task)
                    .await
                    .unwrap()
                    .unwrap();
            }
            assert!(!observer.failed());
            assert!(!stream_task.client_ended(), "the worker had finished");
            assert!(abort.await.is_err(), "Done must disarm the engine abort");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn parsed_stall_starts_at_client_handoff_and_preserves_buffered_frames() {
        use http_body_util::BodyExt;
        for staged in [false, true] {
            let events = futures_util::stream::repeat_with(|| {
                Ok(ChatEvent::BlockDelta {
                    index: 0,
                    kind: AssistantBlockKind::Text,
                    delta: "x".into(),
                    token_count: Some(1),
                })
            });
            let observer = Arc::new(EngineOutcomeObserver::default());
            let mut reply = test_reply(Some(observer.clone()));
            let mut abort = arm_abort(&mut reply);
            let last_output = Some(tokio::time::Instant::now());
            *reply.last_output.lock() = last_output;
            let mut response = stream_events(events.boxed(), reply, STALL_TIMEOUT).await;
            let stream_task = response.extensions().get::<GrpcStreamTask>();
            let stream_task = stream_task.unwrap().clone();
            let task = stream_task.take().unwrap();
            let handoff = if staged {
                let arm = super::super::GrpcSseHandoff::defer(&mut response).unwrap();
                response.body_mut().frame().await.unwrap().unwrap();
                Some(arm)
            } else {
                None
            };
            tokio::task::yield_now().await;
            tokio::time::advance(STALL_TIMEOUT * 2).await;
            tokio::task::yield_now().await;
            assert!(!task.is_finished());
            assert_eq!(
                abort.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            );
            if let Some(arm) = handoff {
                // The client reads only the first replayed frame, not the live stream.
                arm.arm();
            } else {
                response.body_mut().frame().await.unwrap().unwrap();
            }
            tokio::time::timeout(Duration::from_secs(4), task)
                .await
                .expect("producer stalled while the unread body stayed open")
                .unwrap();
            abort.await.expect("unfinished engine must abort");
            assert!(!observer.failed());
            assert!(!stream_task.has_failed() && stream_task.client_ended());
            assert_eq!(stream_task.last_output(), last_output);
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let text = String::from_utf8(body.to_vec()).unwrap();
            assert_eq!(text.matches("data: ").count(), FRAME_CAPACITY + 1);
            assert!(text.trim_end().lines().last().unwrap().contains("stalled"));
            assert!(!text.contains("[DONE]"));
        }
    }

    #[tokio::test]
    async fn stalled_body_bounds_parser_reads_and_drop_unblocks_sender() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let events = futures_util::stream::repeat_with(move || {
            tx.send(()).unwrap();
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Text,
                delta: "x".into(),
                token_count: Some(1),
            })
        });
        let mut reply = test_reply(None);
        let abort = arm_abort(&mut reply);
        let response = stream_events(events.boxed(), reply, STALL_TIMEOUT).await;
        let task = response
            .extensions()
            .get::<GrpcStreamTask>()
            .unwrap()
            .take()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            for _ in 0..=FRAME_CAPACITY {
                rx.recv().await.unwrap();
            }
            tokio::task::yield_now().await;
            assert!(rx.is_empty());
            drop(response);
            task.await.unwrap();
            abort.await.expect("disconnect before Done must abort");
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn parsed_progress_reaches_the_stage_without_creating_an_output_event() {
        let mut reply = test_reply(None);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let stream = futures_util::stream::iter([
            Ok(GenerateResponse {
                prefill_progress: Some(crate::backend::pb::PrefillProgress {
                    remaining_prefill_tokens: 7,
                }),
                ..Default::default()
            }),
            Err(tonic::Status::unavailable("disconnected")),
        ]);
        reply.on_progress = Some(Box::new(move |remaining| {
            tx.send(remaining).unwrap();
        }));
        let mut events = decoded_events(stream, &mut reply, ReadFailure::default());
        assert!(matches!(
            events.next().await,
            Some(Ok(DecodedTextEvent::Start { .. }))
        ));
        assert!(matches!(events.next().await, Some(Err(_))));
        assert_eq!(rx.try_recv().unwrap(), 7);
        drop(events);
        assert!(reply.last_output.lock().is_none());
    }

    #[tokio::test]
    async fn parsed_first_output_commits_only_on_non_aborted_generation() {
        for reason in [FinishReason::Stop, FinishReason::Aborted] {
            let mut reply = test_reply(None);
            let (tx, mut rx) = tokio::sync::oneshot::channel();
            reply.on_first_output = Some(Box::new(move || tx.send(()).unwrap()));
            let (input, stream) = mpsc::unbounded_channel();
            let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(stream);
            let mut events = decoded_events(stream, &mut reply, ReadFailure::default());
            assert!(matches!(
                events.next().await,
                Some(Ok(DecodedTextEvent::Start { .. }))
            ));
            input
                .send(Ok(GenerateResponse {
                    prompt_info: Some(PromptInfo::default()),
                    ..Default::default()
                }))
                .unwrap();
            assert!(futures_util::poll!(events.next()).is_pending());
            assert_eq!(
                rx.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            );
            input
                .send(Ok(GenerateResponse {
                    outputs: Some(SequenceOutput {
                        token_ids: vec![42],
                        num_tokens: 1,
                        finish_info: Some(FinishInfo {
                            finish_reason: reason as i32,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                }))
                .unwrap();
            let finished = reason == FinishReason::Stop;
            assert_eq!(events.next().await.unwrap().is_ok(), finished);
            assert_eq!(rx.try_recv().is_ok(), finished);
            drop(events);
            assert!(reply.last_output.lock().is_some());
        }
    }

    #[tokio::test]
    async fn generated_tokens_require_ids_but_empty_finish_is_valid() {
        for num_tokens in [0, 1] {
            let mut reply = test_reply(None);
            let response = GenerateResponse {
                prefill_progress: None,
                prompt_info: None,
                outputs: Some(SequenceOutput {
                    text: if num_tokens > 0 {
                        "answer".into()
                    } else {
                        String::new()
                    },
                    token_ids: vec![],
                    num_tokens,
                    finish_info: Some(FinishInfo {
                        finish_reason: FinishReason::Stop as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            };
            let mut events = decoded_events(
                futures_util::stream::iter([Ok(response)]),
                &mut reply,
                ReadFailure::default(),
            );
            assert!(matches!(
                events.next().await.unwrap().unwrap(),
                DecodedTextEvent::Start { .. }
            ));
            let event = events.next().await.unwrap();
            if num_tokens > 0 {
                let error = event.expect_err(
                    "missing requested token IDs must not become a successful empty reply",
                );
                assert!(error
                    .to_string()
                    .contains("omitted requested output token IDs"));
            } else {
                match event.unwrap() {
                    DecodedTextEvent::TextDelta {
                        finished: Some(finished),
                        ..
                    } => {
                        assert_eq!(finished.usage.output_token_count, 0);
                    }
                    _ => panic!("expected a valid empty finish"),
                }
            }
            assert!(events.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn observed_prompt_usage_requires_engine_evidence() {
        for reported in [Some(7), None] {
            let observer = Arc::new(EngineOutcomeObserver::default());
            let mut reply = test_reply(Some(observer.clone()));
            let response = GenerateResponse {
                prefill_progress: None,
                prompt_info: reported.map(|count| PromptInfo {
                    num_prompt_tokens: count,
                    ..Default::default()
                }),
                outputs: Some(SequenceOutput {
                    text: "answer".into(),
                    token_ids: vec![4, 5],
                    num_tokens: 2,
                    finish_info: Some(FinishInfo {
                        finish_reason: FinishReason::Stop as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            };
            let mut events = decoded_events(
                futures_util::stream::iter([Ok(response)]),
                &mut reply,
                ReadFailure::default(),
            );
            let mut client_usage = None;
            while let Some(event) = events.next().await {
                if let DecodedTextEvent::TextDelta {
                    finished: Some(finished),
                    ..
                } = event.unwrap()
                {
                    client_usage = Some(finished.usage);
                }
            }
            let client_usage = client_usage.unwrap();
            assert_eq!(
                client_usage.prompt_token_count,
                reported.unwrap_or(3) as usize
            );
            assert_eq!(client_usage.output_token_count, 2);
            let usage = observer.usage().unwrap();
            assert_eq!(usage.prompt_tokens, reported.map(|count| count as usize));
            assert_eq!(usage.completion_tokens, 2);
            assert!(!observer.failed());
        }
    }
}
