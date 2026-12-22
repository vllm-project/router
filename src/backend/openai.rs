//! Proto `GenerateResponse` chunks → OpenAI JSON / SSE for the **client**.
//!
//! Not a southbound hop. The worker already spoke gRPC; this only
//! reshapes `finish_reason`, usage, and `data: [DONE]`.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use super::frontend::ResponseShape;
use crate::backend::pb;
use crate::protocols::spec::{
    ChatChoice, ChatCompletionResponse, ChatCompletionStreamResponse, ChatMessage,
    ChatMessageDelta, ChatStreamChoice, CompletionChoice, CompletionResponse,
    CompletionStreamChoice, CompletionStreamResponse, LogProbs, Usage, UserMessageContent,
};

pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn finish_reason_name(reason: i32) -> Option<String> {
    match pb::finish_info::FinishReason::try_from(reason) {
        Ok(pb::finish_info::FinishReason::Length) => Some("length".to_string()),
        Ok(pb::finish_info::FinishReason::Stop) => Some("stop".to_string()),
        Ok(pb::finish_info::FinishReason::Aborted) => Some("abort".to_string()),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn stream_chunk(
    id: &str,
    model: &str,
    created: u64,
    text: &str,
    include_role: bool,
    finish_reason: Option<String>,
    usage: Option<Usage>,
) -> ChatCompletionStreamResponse {
    ChatCompletionStreamResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        system_fingerprint: None,
        choices: vec![ChatStreamChoice {
            index: 0,
            delta: ChatMessageDelta {
                role: include_role.then(|| "assistant".to_string()),
                content: (!text.is_empty()).then(|| text.to_string()),
                tool_calls: None,
                function_call: None,
                reasoning: None,
            },
            logprobs: None,
            finish_reason,
        }],
        usage,
    }
}

pub fn stream_usage_chunk(
    id: &str,
    model: &str,
    created: u64,
    usage: Usage,
) -> ChatCompletionStreamResponse {
    ChatCompletionStreamResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        system_fingerprint: None,
        choices: Vec::new(),
        usage: Some(usage),
    }
}

pub fn format_sse<T: serde::Serialize>(chunk: &T) -> String {
    const PREFIX: &[u8] = b"data: ";
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(PREFIX);
    if serde_json::to_writer(&mut buf, chunk).is_err() {
        buf.truncate(PREFIX.len());
    }
    buf.extend_from_slice(b"\n\n");
    String::from_utf8(buf).unwrap_or_default()
}

/// One SSE generation frame in the shape the client asked for.
#[allow(clippy::too_many_arguments)]
pub fn sse_chunk(
    shape: ResponseShape,
    id: &str,
    model: &str,
    created: u64,
    text: &str,
    include_role: bool,
    finish_reason: Option<String>,
    token_ids: Option<Vec<u32>>,
) -> String {
    sse_chunk_with_options(
        shape,
        0,
        id,
        model,
        created,
        text,
        include_role,
        finish_reason,
        None,
        token_ids,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sse_chunk_with_options(
    shape: ResponseShape,
    index: u32,
    id: &str,
    model: &str,
    created: u64,
    text: &str,
    include_role: bool,
    finish_reason: Option<String>,
    logprobs: Option<LogProbs>,
    token_ids: Option<Vec<u32>>,
    prompt_token_ids: Option<Vec<u32>>,
) -> String {
    match shape {
        ResponseShape::Chat => format_sse(&stream_chunk(
            id,
            model,
            created,
            text,
            include_role,
            finish_reason,
            None,
        )),
        ResponseShape::Completion => format_sse(&completion_stream_chunk_with_options(
            index,
            id,
            model,
            created,
            text,
            finish_reason,
            logprobs,
            token_ids,
            prompt_token_ids,
        )),
    }
}

/// Final usage frame (`stream_options.include_usage`), shape-matched.
pub fn sse_usage_chunk(
    shape: ResponseShape,
    id: &str,
    model: &str,
    created: u64,
    usage: Usage,
) -> String {
    match shape {
        ResponseShape::Chat => format_sse(&stream_usage_chunk(id, model, created, usage)),
        ResponseShape::Completion => {
            format_sse(&completion_stream_usage_chunk(id, model, created, usage))
        }
    }
}

pub fn completion_stream_chunk(
    id: &str,
    model: &str,
    created: u64,
    text: &str,
    finish_reason: Option<String>,
    token_ids: Option<Vec<u32>>,
) -> CompletionStreamResponse {
    let chunk = completion_stream_chunk_with_options(
        0,
        id,
        model,
        created,
        text,
        finish_reason,
        None,
        token_ids,
        None,
    );
    let [choice] = chunk.choices;
    CompletionStreamResponse {
        id: chunk.id,
        object: chunk.object,
        created: chunk.created,
        choices: vec![choice.choice],
        model: chunk.model,
        usage: None,
        system_fingerprint: None,
    }
}

// Generation frames omit usage and system_fingerprint. Keep choices before model.
#[derive(Serialize)]
pub(crate) struct GrpcCompletionChunk {
    id: String,
    object: String,
    created: u64,
    choices: [GrpcStreamChoice; 1],
    model: String,
}

#[derive(Serialize)]
struct GrpcStreamChoice {
    #[serde(flatten)]
    choice: CompletionStreamChoice,
    // Only the first emitted frame carries prompt ids.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_token_ids: Option<Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_stream_chunk_with_options(
    index: u32,
    id: &str,
    model: &str,
    created: u64,
    text: &str,
    finish_reason: Option<String>,
    logprobs: Option<LogProbs>,
    token_ids: Option<Vec<u32>>,
    prompt_token_ids: Option<Vec<u32>>,
) -> GrpcCompletionChunk {
    GrpcCompletionChunk {
        id: id.to_string(),
        object: "text_completion".to_string(),
        created,
        model: model.to_string(),
        choices: [GrpcStreamChoice {
            choice: CompletionStreamChoice {
                text: text.to_string(),
                index,
                logprobs,
                finish_reason,
                token_ids,
            },
            prompt_token_ids,
        }],
    }
}

pub fn completion_stream_usage_chunk(
    id: &str,
    model: &str,
    created: u64,
    usage: Usage,
) -> CompletionStreamResponse {
    CompletionStreamResponse {
        id: id.to_string(),
        object: "text_completion".to_string(),
        created,
        model: model.to_string(),
        choices: Vec::new(),
        usage: Some(usage),
        system_fingerprint: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn completion_final_response(
    id: &str,
    model: &str,
    created: u64,
    text: String,
    finish_reason: Option<String>,
    prompt_tokens: u32,
    completion_tokens: u32,
    token_ids: Option<Vec<u32>>,
    prompt_token_ids: Option<Vec<u32>>,
) -> CompletionResponse {
    CompletionResponse {
        id: id.to_string(),
        object: "text_completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![CompletionChoice {
            text,
            index: 0,
            logprobs: None,
            finish_reason,
            matched_stop: None,
            hidden_states: None,
            prompt_token_ids,
            token_ids,
        }],
        usage: Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            completion_tokens_details: None,
        }),
        system_fingerprint: None,
    }
}

pub const SSE_DONE: &str = "data: [DONE]\n\n";

/// Final `/v1/completions` body: one choice per generated sequence, in index
/// order, with the caller's usage totals.
pub fn completion_response(
    id: &str,
    model: &str,
    created: u64,
    choices: Vec<CompletionChoice>,
    usage: Usage,
) -> CompletionResponse {
    CompletionResponse {
        id: id.to_string(),
        object: "text_completion".to_string(),
        created,
        model: model.to_string(),
        choices,
        usage: Some(usage),
        system_fingerprint: None,
    }
}

pub fn final_response(
    id: &str,
    model: &str,
    created: u64,
    text: String,
    finish_reason: Option<String>,
    prompt_tokens: u32,
    completion_tokens: u32,
) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: id.to_string(),
        object: "chat.completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage::Assistant {
                role: "assistant".to_string(),
                content: Some(UserMessageContent::Text(text)),
                name: None,
                tool_calls: None,
                function_call: None,
                reasoning: None,
            },
            logprobs: None,
            finish_reason,
            matched_stop: None,
            hidden_states: None,
        }],
        usage: Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            completion_tokens_details: None,
        }),
        system_fingerprint: None,
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn sse_chunk_is_openai_shaped() {
        let chunk = stream_chunk("chatcmpl-1", "m", 1, "hi", true, None, None);
        let line = format_sse(&chunk);
        assert!(line.starts_with("data: {"));
        assert!(line.contains("chat.completion.chunk"));
        assert!(line.contains("assistant"));
        assert!(line.contains("hi"));
        assert!(!line.contains("token_ids"));
    }

    #[test]
    fn completion_sse_chunk_carries_text_not_delta() {
        let line = sse_chunk_with_options(
            ResponseShape::Completion,
            0,
            "cmpl-1",
            "m",
            1,
            "hi",
            true,
            None,
            None,
            Some(vec![7]),
            Some(vec![1, 2]),
        );
        assert_eq!(
            line,
            concat!(
                r#"data: {"id":"cmpl-1","object":"text_completion","created":1,"choices":[{"text":"hi","index":0,"finish_reason":null,"token_ids":[7],"prompt_token_ids":[1,2]}],"model":"m"}"#,
                "\n\n"
            )
        );
    }

    #[test]
    fn legacy_completion_chunks_keep_token_ids_and_omit_prompt_ids() {
        let chunk = completion_stream_chunk("cmpl-1", "m", 1, "hi", None, Some(vec![7]));
        let line = sse_chunk(
            ResponseShape::Completion,
            "cmpl-1",
            "m",
            1,
            "hi",
            true,
            None,
            Some(vec![7]),
        );
        assert_eq!(line, format_sse(&chunk));
        assert_eq!(
            line,
            concat!(
                r#"data: {"id":"cmpl-1","object":"text_completion","created":1,"choices":[{"text":"hi","index":0,"finish_reason":null,"token_ids":[7]}],"model":"m"}"#,
                "\n\n"
            )
        );
    }

    #[test]
    fn completion_sse_chunk_carries_logprobs_and_index() {
        use crate::protocols::spec::LogProbs;
        use std::collections::HashMap;
        let logprobs = LogProbs {
            tokens: vec!["hi".to_string()],
            token_logprobs: vec![Some(-0.5)],
            top_logprobs: vec![Some(HashMap::from([("hi".to_string(), -0.5)]))],
            text_offset: vec![0],
        };
        let line = sse_chunk_with_options(
            ResponseShape::Completion,
            0,
            "cmpl-1",
            "m",
            1,
            "hi",
            true,
            None,
            Some(logprobs),
            None,
            None,
        );
        assert!(line.contains("\"logprobs\":{\"tokens\":[\"hi\"]"));
        assert!(line.contains("\"token_logprobs\":[-0.5]"));
        assert!(line.contains("\"text_offset\":[0]"));
    }

    #[test]
    fn completion_usage_frame_is_shape_matched() {
        let line = sse_usage_chunk(
            ResponseShape::Completion,
            "cmpl-1",
            "m",
            1,
            Usage {
                prompt_tokens: 3,
                completion_tokens: 2,
                total_tokens: 5,
                completion_tokens_details: None,
            },
        );
        assert!(line.contains("\"object\":\"text_completion\""));
        assert!(line.contains("\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2"));
    }

    #[test]
    fn completion_final_response_carries_text_not_message() {
        let body = completion_final_response(
            "cmpl-1",
            "m",
            1,
            "hi".to_string(),
            Some("stop".to_string()),
            3,
            2,
            None,
            None,
        );
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"object\":\"text_completion\""));
        assert!(json.contains("\"choices\":[{\"text\":\"hi\""));
        assert!(!json.contains("\"message\""));
        // `return_token_ids` was not requested: the extension must stay absent.
        assert!(!json.contains("token_ids"));
    }

    #[test]
    fn completion_final_response_carries_token_ids_when_requested() {
        let body = completion_final_response(
            "cmpl-1",
            "m",
            1,
            "hi".to_string(),
            Some("stop".to_string()),
            3,
            2,
            Some(vec![7, 8]),
            Some(vec![1, 2]),
        );
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"token_ids\":[7,8]"));
        assert!(json.contains("\"prompt_token_ids\":[1,2]"));

        // Requested but no output frames: the key still appears, empty.
        let empty = completion_final_response(
            "cmpl-1",
            "m",
            1,
            "hi".to_string(),
            Some("stop".to_string()),
            3,
            0,
            Some(Vec::new()),
            Some(vec![1, 2]),
        );
        let json = serde_json::to_string(&empty).unwrap();
        assert!(json.contains("\"token_ids\":[]"));
    }

    #[test]
    fn sse_frame_is_data_prefixed_json() {
        let chunk = stream_chunk(
            "chatcmpl-1",
            "m",
            1,
            "a\"b\n",
            false,
            Some("stop".into()),
            None,
        );
        assert_eq!(
            format_sse(&chunk),
            format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap())
        );
    }
}
