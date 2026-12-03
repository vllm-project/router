//! Anthropic Messages API (`POST /v1/messages`) request types.
//!
//! The router only types the fields it reads for routing (`model`, `stream`,
//! `system`, `messages`, `max_tokens`, `tools`, `metadata`). Every other field
//! is kept in a flattened map, and optional typed fields keep an explicit
//! `null`, so the body forwarded to the worker carries the same json as the
//! client sent. `model`, `max_tokens` and `messages` are required. The router
//! never translates this request to chat completions; engines that speak
//! `/v1/messages` natively get it as is.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::spec::GenerationRequest;

/// Optional typed field with three states: absent (`None`), sent as `null`
/// (`Some(None)`) or sent with a value, so the forwarded body round trips
/// exactly.
pub type TriState<T> = Option<Option<T>>;

fn tri_state<'de, D, T>(deserializer: D) -> Result<TriState<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// The value of a field that was sent and is not `null`.
fn value<T>(field: &TriState<T>) -> Option<&T> {
    field.as_ref().and_then(Option::as_ref)
}

/// `POST /v1/messages` request body.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MessagesRequest {
    /// Required and nonempty; invalid bodies are rejected before routing.
    #[serde(deserialize_with = "nonempty_model")]
    pub model: String,

    /// Required and nonempty; invalid bodies are rejected before routing.
    #[serde(deserialize_with = "nonempty_messages")]
    pub messages: Vec<AnthropicMessage>,

    /// Required and positive; invalid bodies are rejected before routing.
    #[serde(deserialize_with = "positive_max_tokens")]
    pub max_tokens: u64,

    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub stream: TriState<bool>,

    /// Top level system prompt, a string or a list of text blocks.
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub system: TriState<MessageContent>,

    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub tools: TriState<Vec<AnthropicTool>>,

    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub metadata: TriState<MessagesMetadata>,

    /// Fields the router does not read, forwarded unchanged.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

fn nonempty_model<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let model = String::deserialize(deserializer)?;
    if model.is_empty() {
        return Err(serde::de::Error::custom("model must not be empty"));
    }
    Ok(model)
}

fn nonempty_messages<'de, D>(deserializer: D) -> Result<Vec<AnthropicMessage>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let messages = Vec::<AnthropicMessage>::deserialize(deserializer)?;
    if messages.is_empty() {
        return Err(serde::de::Error::custom("messages must not be empty"));
    }
    Ok(messages)
}

fn positive_max_tokens<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let max_tokens = u64::deserialize(deserializer)?;
    if max_tokens == 0 {
        return Err(serde::de::Error::custom(
            "max_tokens must be greater than 0",
        ));
    }
    Ok(max_tokens)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: MessageContent,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Message or system content: a plain string or a list of content blocks.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// A content block. Only `type`, `text` and `name` are read; the rest
/// (image sources, tool inputs, tool results, cache control) is forwarded as is.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub text: TriState<String>,
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub name: TriState<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AnthropicTool {
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub name: TriState<String>,
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub description: TriState<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MessagesMetadata {
    #[serde(
        default,
        deserialize_with = "tri_state",
        skip_serializing_if = "Option::is_none"
    )]
    /// Kept as json: the engine accepts any value, so a non string `user_id`
    /// is forwarded as sent and only a string is used as a routing key.
    pub user_id: TriState<Value>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl MessageContent {
    fn push_routing_text(&self, out: &mut Vec<String>) {
        match self {
            MessageContent::Text(text) => out.push(text.clone()),
            MessageContent::Blocks(blocks) => {
                for block in blocks {
                    block.push_routing_text(out);
                }
            }
        }
    }
}

impl ContentBlock {
    /// Text blocks contribute their text. Other blocks contribute a short
    /// stable marker so large payloads (images, documents, tool results)
    /// never enter the routing text.
    fn push_routing_text(&self, out: &mut Vec<String>) {
        match self.block_type.as_str() {
            "text" => {
                if let Some(text) = value(&self.text) {
                    out.push(text.clone());
                }
            }
            "tool_use" => out.push(format!(
                "[tool_use:{}]",
                value(&self.name).map(String::as_str).unwrap_or_default()
            )),
            other => out.push(format!("[{other}]")),
        }
    }
}

impl ContentBlock {
    /// Text the Program scheduler sizes the prompt from. Unlike the routing
    /// text it carries what the engine renders for tools: tool inputs, tool
    /// results and thinking. Images and documents stay markers, as in chat.
    fn push_program_text(&self, out: &mut Vec<String>) {
        let field = |name: &str| self.other.get(name).filter(|value| !value.is_null());
        match self.block_type.as_str() {
            "text" => self.push_routing_text(out),
            "tool_use" => {
                if let Some(input) = field("input") {
                    out.push(input.to_string());
                }
            }
            "thinking" | "redacted_thinking" => {
                if let Some(thinking) = field("thinking") {
                    out.push(thinking.to_string());
                }
            }
            "tool_result" => match field("content") {
                Some(Value::String(text)) => out.push(text.clone()),
                // Nested blocks follow the top-level rules: text counts as
                // text and media becomes the same small marker, so image or
                // document data inside a tool result is not sized as prompt.
                Some(Value::Array(blocks)) => {
                    for block in blocks {
                        match ContentBlock::deserialize(block) {
                            Ok(block) => block.push_program_text(out),
                            Err(_) => out.push(block.to_string()),
                        }
                    }
                }
                _ => {}
            },
            _ => self.push_routing_text(out),
        }
    }
}

impl MessageContent {
    fn push_program_text(&self, out: &mut Vec<String>) {
        match self {
            MessageContent::Text(text) => out.push(text.clone()),
            MessageContent::Blocks(blocks) => {
                for block in blocks {
                    block.push_program_text(out);
                }
            }
        }
    }
}

impl MessagesRequest {
    /// `metadata.user_id`, read from the nested field only.
    pub fn metadata_user_id(&self) -> Option<&str> {
        value(&self.metadata)
            .and_then(|m| value(&m.user_id))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
    }
}

impl GenerationRequest for MessagesRequest {
    fn is_stream(&self) -> bool {
        value(&self.stream).copied().unwrap_or(false)
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    /// System prompt first, then tool names and descriptions, then message
    /// text in order. The stable parts lead, so turns of one conversation
    /// share a prefix for text keyed policies. Cache aware and kv aware
    /// routing use worker tokens from `/v1/messages/render` (or `/tokenize`)
    /// instead; see `backend::preprocess::http_kv_input`.
    fn extract_text_for_routing(&self) -> String {
        let mut parts = Vec::new();
        if let Some(system) = value(&self.system) {
            system.push_routing_text(&mut parts);
        }
        for tool in value(&self.tools).into_iter().flatten() {
            if let Some(name) = value(&tool.name) {
                parts.push(name.clone());
            }
            if let Some(description) = value(&tool.description) {
                parts.push(description.clone());
            }
        }
        for message in &self.messages {
            message.content.push_routing_text(&mut parts);
        }
        parts.join("\n")
    }

    /// Text the Program scheduler sizes the prompt from. Unlike the routing
    /// text it carries what the engine renders for tools (schemas, tool
    /// inputs, tool results, thinking), the way chat's program text does.
    fn extract_text_for_program_scheduling(&self) -> String {
        let mut parts = Vec::new();
        if let Some(system) = value(&self.system) {
            system.push_program_text(&mut parts);
        }
        for tool in value(&self.tools).into_iter().flatten() {
            parts.push(format!(
                "tool:{}:{}:{}",
                value(&tool.name).map(String::as_str).unwrap_or_default(),
                value(&tool.description)
                    .map(String::as_str)
                    .unwrap_or_default(),
                tool.other
                    .get("input_schema")
                    .map(Value::to_string)
                    .unwrap_or_default()
            ));
        }
        for message in &self.messages {
            message.content.push_program_text(&mut parts);
        }
        parts.join("\n")
    }

    fn session_affinity_key(&self) -> Option<&str> {
        self.metadata_user_id()
    }

    // vLLM reports prompt usage on /v1/messages, so the router never injects
    // stream_options.
    fn settlement_reports_usage(&self) -> bool {
        true
    }

    /// Program identity fields (`vllm_xargs`, `agent_hint`, `session_params`,
    /// `session_id`, `user_id`) live in the forwarded `other` fields, so a
    /// body level Program opt-in keeps working on the typed route.
    fn affinity_identity(&self) -> crate::request_identity::IdentityFields<'_> {
        crate::request_identity::IdentityFields {
            other: Some(&self.other),
            session_params: None,
        }
    }

    /// Program identity payload for scheduling: the `other` fields, with
    /// `metadata.user_id` passed as the user, the way chat passes `user`.
    fn extract_program_identity_payload(&self) -> Option<Value> {
        crate::protocols::spec::program_identity_payload(Some(&self.other), self.metadata_user_id())
    }

    /// `lora_name` and `cache_salt` ride in the forwarded `other` fields and
    /// reach the engine, so cache aware and kv aware routing must key on them
    /// the same way the other typed requests do.
    fn cache_identity(&self) -> (Option<&str>, Option<&str>) {
        (
            crate::protocols::spec::passthrough_string(&self.other, "lora_name"),
            crate::protocols::spec::passthrough_string(&self.other, "cache_salt"),
        )
    }
}

/// Anthropic error `type` for a router generated status code.
pub fn anthropic_error_type(status: u16) -> &'static str {
    match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        408 | 504 => "timeout_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        status if status >= 500 => "api_error",
        _ => "invalid_request_error",
    }
}

/// Anthropic error body: `{"type":"error","error":{"type":...,"message":...}}`.
pub fn anthropic_error_body(status: u16, message: &str) -> Value {
    serde_json::json!({
        "type": "error",
        "error": {
            "type": anthropic_error_type(status),
            "message": message,
        }
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(v: &Value) -> MessagesRequest {
        serde_json::from_value(v.clone()).unwrap()
    }

    /// Parse with the required fields filled in, for tests about other fields.
    fn parse_with_required(v: &Value) -> MessagesRequest {
        let mut v = v.clone();
        let obj = v.as_object_mut().unwrap();
        obj.entry("model").or_insert(json!("m"));
        obj.entry("max_tokens").or_insert(json!(16));
        parse(&v)
    }

    #[test]
    fn round_trip_keeps_unknown_fields() {
        let body = json!({
            "model": "m",
            "max_tokens": 64,
            "temperature": 0.5,
            "top_k": 4,
            "stop_sequences": ["x"],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {"user_id": {"type": "string"}}}}],
            "tool_choice": {"type": "auto"},
            "metadata": {"user_id": "u1", "extra": 1},
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "ok"},
                    {"type": "tool_use", "id": "a", "name": "t", "input": {"q": 1}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "r"}]},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                ]}
            ]
        });
        let req = parse(&body);
        assert_eq!(serde_json::to_value(&req).unwrap(), body);
    }

    #[test]
    fn round_trip_minimal_adds_nothing() {
        let body =
            json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(serde_json::to_value(parse(&body)).unwrap(), body);
    }

    #[test]
    fn stream_and_model() {
        let req = parse_with_required(
            &json!({"stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert!(req.is_stream());
        assert_eq!(req.get_model(), Some("m"));
        let req = parse_with_required(&json!({"messages": [{"role": "user", "content": "hi"}]}));
        assert!(!req.is_stream());
        let req = parse_with_required(
            &json!({"stream": null, "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert!(!req.is_stream());
    }

    #[test]
    fn routing_text_order_and_markers() {
        let req = parse_with_required(&json!({
            "system": "sys prompt",
            "tools": [{"name": "search", "description": "web search", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                    {"type": "document", "source": {"type": "text", "data": "long"}}
                ]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "search", "input": {"q": "x"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "secret payload"}]}
            ]
        }));
        assert_eq!(
            req.extract_text_for_routing(),
            "sys prompt\nsearch\nweb search\nhello\n[image]\n[document]\n[tool_use:search]\n[tool_result]"
        );
    }

    #[test]
    fn routing_text_system_blocks() {
        let req = parse_with_required(&json!({
            "system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            "messages": [{"role": "user", "content": "c"}]
        }));
        assert_eq!(req.extract_text_for_routing(), "a\nb\nc");
    }

    #[test]
    fn routing_prefix_stable_across_turns() {
        let turn1 = parse_with_required(
            &json!({"system": "s", "messages": [{"role": "user", "content": "q1"}]}),
        );
        let turn2 = parse_with_required(&json!({"system": "s", "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}
        ]}));
        assert!(turn2
            .extract_text_for_routing()
            .starts_with(&turn1.extract_text_for_routing()));
    }

    #[test]
    fn metadata_user_id_is_nested_only() {
        let req = parse_with_required(&json!({
            "tools": [{"name": "t", "input_schema": {"properties": {"user_id": "schema"}}}],
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert_eq!(req.session_affinity_key(), None);
        let req = parse_with_required(
            &json!({"metadata": {"user_id": " u1 "}, "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert_eq!(req.session_affinity_key(), Some("u1"));
        let req = parse_with_required(
            &json!({"metadata": {"user_id": ""}, "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert_eq!(req.session_affinity_key(), None);
    }

    #[test]
    fn non_string_metadata_user_id_is_forwarded_and_not_a_routing_key() {
        let body = json!({"model": "m", "max_tokens": 1, "metadata": {"user_id": 7},
            "messages": [{"role": "user", "content": "hi"}]});
        let req = serde_json::from_value::<MessagesRequest>(body.clone()).unwrap();
        assert_eq!(req.session_affinity_key(), None);
        assert_eq!(serde_json::to_value(&req).unwrap(), body);
    }

    #[test]
    fn program_text_carries_tool_payloads_the_routing_text_leaves_out() {
        let req = parse_with_required(&json!({
            "system": "sys",
            "tools": [{"name": "search", "description": "web", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "pondering", "signature": "s"},
                    {"type": "tool_use", "id": "1", "name": "search", "input": {"q": "needle"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "1", "content": "secret payload"},
                    {"type": "tool_result", "tool_use_id": "1", "content": [
                        {"type": "text", "text": "nested payload"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BBBBNESTED"}}
                    ]}
                ]}
            ]
        }));
        let routing = req.extract_text_for_routing();
        let program = req.extract_text_for_program_scheduling();
        assert!(!program.contains("BBBBNESTED") && !program.contains("image/png"));
        assert!(!routing.contains("secret payload") && !routing.contains("needle"));
        for needle in [
            "sys",
            "hello",
            "[image]",
            "pondering",
            "needle",
            "secret payload",
            "nested payload",
            "input_schema",
        ] {
            // input_schema itself is a key of the tool, its content is serialized
            let expected = if needle == "input_schema" {
                "\"properties\""
            } else {
                needle
            };
            assert!(
                program.contains(expected),
                "{expected} missing from {program}"
            );
        }
        assert!(!program.contains("AAAA"));
        assert!(program.len() > routing.len());
    }

    #[test]
    fn required_fields_are_enforced() {
        let ok =
            json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]});
        assert!(serde_json::from_value::<MessagesRequest>(ok.clone()).is_ok());
        for field in ["model", "max_tokens", "messages"] {
            let mut body = ok.clone();
            body.as_object_mut().unwrap().remove(field);
            let err = serde_json::from_value::<MessagesRequest>(body).unwrap_err();
            assert!(err.to_string().contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn empty_model_empty_messages_and_zero_max_tokens_are_rejected() {
        let valid = json!({"model": "m", "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]});
        for (field, invalid) in [
            ("model", json!("")),
            ("messages", json!([])),
            ("max_tokens", json!(0)),
        ] {
            let mut body = valid.clone();
            body[field] = invalid;
            let err = serde_json::from_value::<MessagesRequest>(body).unwrap_err();
            assert!(err.to_string().contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn round_trip_keeps_explicit_nulls() {
        let body = json!({
            "model": "m",
            "max_tokens": 8,
            "stream": null,
            "system": null,
            "tools": [{"name": "t", "description": null, "input_schema": {"type": "object"}}],
            "metadata": {"user_id": null},
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "name": null}]}]
        });
        let req = parse(&body);
        assert!(!req.is_stream());
        assert_eq!(req.session_affinity_key(), None);
        assert_eq!(serde_json::to_value(&req).unwrap(), body);
        let body = json!({"model": "m", "max_tokens": 8, "metadata": null, "tools": null, "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(serde_json::to_value(parse(&body)).unwrap(), body);
    }

    #[test]
    fn error_shape() {
        assert_eq!(
            anthropic_error_body(503, "no workers"),
            json!({"type": "error", "error": {"type": "overloaded_error", "message": "no workers"}})
        );
        assert_eq!(anthropic_error_type(400), "invalid_request_error");
        assert_eq!(anthropic_error_type(401), "authentication_error");
        assert_eq!(anthropic_error_type(404), "not_found_error");
        assert_eq!(anthropic_error_type(500), "api_error");
        assert_eq!(anthropic_error_type(408), "timeout_error");
        assert_eq!(anthropic_error_type(504), "timeout_error");
        assert_eq!(anthropic_error_type(422), "invalid_request_error");
    }

    #[test]
    fn program_identity_payload_keeps_body_level_opt_in() {
        let req = parse_with_required(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "vllm_xargs": {"agentic_context": {"program_id": "program-a"}},
            "agent_hint": {"session_id": "session-a"},
            "metadata": {"user_id": "u-1"}
        }));
        let payload = req.extract_program_identity_payload().unwrap();
        assert_eq!(
            payload["vllm_xargs"]["agentic_context"]["program_id"],
            "program-a"
        );
        assert_eq!(payload["agent_hint"]["session_id"], "session-a");
        // `metadata.user_id` is the user key, as `user` is for chat.
        assert_eq!(payload["user"], "u-1");
        // Generation content never enters the identity payload.
        assert!(payload.get("messages").is_none());
        assert!(payload.get("metadata").is_none());

        let plain = parse_with_required(&json!({
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(plain.extract_program_identity_payload().is_none());
    }

    #[test]
    fn cache_identity_keeps_salt_for_identical_prompts() {
        let body = |salt: &str| {
            json!({
                "system": "sys",
                "messages": [{"role": "user", "content": "same prompt"}],
                "lora_name": "adapter",
                "cache_salt": salt
            })
        };
        let a = parse_with_required(&body("tenant-a"));
        let b = parse_with_required(&body("tenant-b"));

        // Same prompt, so the routing text matches; only the salt differs.
        assert_eq!(a.extract_text_for_routing(), b.extract_text_for_routing());
        assert_eq!(a.cache_identity(), (Some("adapter"), Some("tenant-a")));
        assert_eq!(b.cache_identity(), (Some("adapter"), Some("tenant-b")));
        assert_ne!(a.cache_identity(), b.cache_identity());

        // The salt is still forwarded to the engine.
        let out = serde_json::to_value(&a).unwrap();
        assert_eq!(out["cache_salt"], "tenant-a");

        // Missing or empty fields give no identity, as on the other routes.
        let plain = parse_with_required(&json!({
            "messages": [{"role": "user", "content": "same prompt"}],
            "lora_name": "",
            "cache_salt": ""
        }));
        assert_eq!(plain.cache_identity(), (None, None));
    }
}
