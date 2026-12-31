use crate::request_identity::IdentityFields;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

// # Protocol Specifications
//
// This module contains all protocol definitions for OpenAI and VLLM APIs.
//
// ## Table of Contents
//
// 1. **OPENAI SPEC - Chat Completions API**
//    - Message Types
//    - Response Format Types
//    - Tool/Function Types
//    - Streaming Delta Types
//    - Request/Response structures
//
// 2. **OPENAI SPEC - Completions API**
//    - Request/Response structures
//    - Streaming support
//
// 3. **OPENAI SPEC - Responses API**
//    - Tool Definitions
//    - Reasoning Configuration
//    - Input/Output Items
//    - Service Tier & Tool Choice
//    - Request/Response structures
//
// 4. **OPENAI SPEC - Common**
//    - Shared Request Components
//    - Tool Choice Types
//    - Usage Tracking
//    - Logprobs Types
//    - Error Response Types
//
// 5. **VLLM SPEC - GENERATE API**
//    - Generate Parameters
//    - Sampling Parameters
//    - Request/Response structures
//
// 6. **VLLM SPEC - RERANK API**
//    - Request/Response structures
//
// 7. **OPENAI SPEC - Embeddings API**
//    - Request structures
//
// 8. **COMMON**
//    - GenerationRequest trait
//    - StringOrArray & LoRAPath types
//    - Helper functions

// ==================================================================
// =            OPENAI SPEC - Chat Completions API                  =
// ==================================================================

// ============= Message Types =============

// Note: We implement Deserialize manually below to dispatch based on the "role" field.
// This fixes a bug where serde's untagged enum matching would incorrectly match Assistant
// messages as System messages (because System only requires role + content, serde tries
// it first and silently ignores reasoning and other Assistant-specific fields).
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatMessage {
    System {
        role: String,
        content: UserMessageContent,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    User {
        role: String, // "user"
        content: UserMessageContent,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    Assistant {
        role: String, // "assistant"
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<UserMessageContent>,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCall>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        function_call: Option<FunctionCallResponse>,
        /// Reasoning content for reasoning models. The custom Deserialize impl
        /// below also accepts the deprecated `reasoning_content` alias.
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
    },
    Tool {
        role: String, // "tool"
        content: Value,
        tool_call_id: String,
    },
    Function {
        role: String, // "function"
        content: String,
        name: String,
    },
    /// Unknown or model-specific message roles are preserved verbatim so the
    /// downstream inference backend can validate and interpret them.
    Other(Value),
}

impl<'de> Deserialize<'de> for ChatMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error;

        let mut value = Value::deserialize(deserializer)?;
        let role = value
            .get("role")
            .ok_or_else(|| D::Error::custom("missing role field"))?
            .as_str()
            .ok_or_else(|| D::Error::custom("role field must be a string"))?
            .to_string();
        // `Other` must keep `value` intact, so only the known-role arms take fields.
        fn take(value: &mut Value, key: &str) -> Option<Value> {
            value.get_mut(key).map(Value::take)
        }

        match role.as_str() {
            "assistant" => Ok(ChatMessage::Assistant {
                content: take(&mut value, "content")
                    .filter(|content| !content.is_null())
                    .and_then(|content| serde_json::from_value(content).ok()),
                name: value.get("name").and_then(|n| {
                    if n.is_null() {
                        None
                    } else {
                        n.as_str().map(String::from)
                    }
                }),
                tool_calls: take(&mut value, "tool_calls")
                    .filter(|tc| !tc.is_null())
                    .and_then(|tc| serde_json::from_value(tc).ok()),
                function_call: take(&mut value, "function_call")
                    .filter(|fc| !fc.is_null())
                    .and_then(|fc| serde_json::from_value(fc).ok()),
                // `reasoning` is vLLM's canonical field. Prefer a usable canonical
                // string when both keys are present; otherwise fall back to the
                // deprecated `reasoning_content` alias, including when `reasoning`
                // is null or not a string. Serialization remains canonical.
                reasoning: value
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .or_else(|| value.get("reasoning_content").and_then(Value::as_str))
                    .map(String::from),
                role,
            }),
            "system" => Ok(ChatMessage::System {
                content: take(&mut value, "content")
                    .and_then(|content| serde_json::from_value(content).ok())
                    .unwrap_or(UserMessageContent::Text(String::new())),
                name: value.get("name").and_then(|n| {
                    if n.is_null() {
                        None
                    } else {
                        n.as_str().map(String::from)
                    }
                }),
                role,
            }),
            "user" => {
                let content = take(&mut value, "content")
                    .map(|c| {
                        serde_json::from_value(c).unwrap_or(UserMessageContent::Text(String::new()))
                    })
                    .unwrap_or(UserMessageContent::Text(String::new()));
                Ok(ChatMessage::User {
                    role,
                    content,
                    name: value.get("name").and_then(|n| {
                        if n.is_null() {
                            None
                        } else {
                            n.as_str().map(String::from)
                        }
                    }),
                })
            }
            "tool" => Ok(ChatMessage::Tool {
                content: take(&mut value, "content")
                    .unwrap_or_else(|| Value::String(String::new())),
                tool_call_id: value
                    .get("tool_call_id")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string(),
                role,
            }),
            "function" => Ok(ChatMessage::Function {
                content: value
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string(),
                name: value
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string(),
                role,
            }),
            _ => Ok(ChatMessage::Other(value)),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct StructuredOutputsParams {
    /// JSON schema for structured output (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json: Option<serde_json::Value>,

    /// Regex pattern for structured output (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,

    /// List of choices for structured output (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<Vec<String>>,

    /// Grammar for structured output (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,

    /// JSON object mode (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_object: Option<bool>,

    /// Structural tag (mutually exclusive with other constraints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structural_tag: Option<String>,

    /// Disable fallback to non-structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_fallback: Option<bool>,

    /// Disable any whitespace in structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_any_whitespace: Option<bool>,

    /// Disable additional properties in JSON schema
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_additional_properties: Option<bool>,

    /// Whitespace pattern for structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub whitespace_pattern: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum UserMessageContent {
    Text(String),
    /// Content parts are kept as raw JSON so that every part type vLLM
    /// understands (`text`, `image_url`, `audio_url`, `input_audio`,
    /// `video_url`, ...) is forwarded verbatim. Typing only a subset made an
    /// unknown part type fail the whole `Parts` deserialization, which the
    /// `ChatMessage` deserializer then turned into empty text (see #322).
    Parts(Vec<Value>),
}

impl UserMessageContent {
    fn is_text_only(&self) -> bool {
        match self {
            Self::Text(_) => true,
            Self::Parts(parts) => text_only_parts(parts),
        }
    }

    /// Return non-empty textual parts in wire order for prefix-aware routing.
    fn routing_texts(&self) -> Vec<&str> {
        match self {
            Self::Text(text) if !text.trim().is_empty() => vec![text.as_str()],
            Self::Text(_) => Vec::new(),
            Self::Parts(parts) => parts
                .iter()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .filter(|text| !text.trim().is_empty())
                .collect(),
        }
    }
}

fn text_only_parts(parts: &[Value]) -> bool {
    parts.iter().all(|part| {
        part.get("type").and_then(Value::as_str) == Some("text")
            && part.get("text").is_some_and(Value::is_string)
    })
}

// ============= Response Format Types =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "json_object")]
    JsonObject,
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: JsonSchemaFormat },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonSchemaFormat {
    pub name: String,
    pub schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

// ============= Streaming Delta Types =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessageDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCallDelta>,
    /// Reasoning content delta for reasoning models
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "type")]
    pub tool_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// ============= Request =============

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ChatCompletionRequest {
    /// ID of the model to use (optional, vLLM supports requests without model)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// A list of messages comprising the conversation so far
    pub messages: Vec<ChatMessage>,

    /// What sampling temperature to use, between 0 and 2
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// An alternative to sampling with temperature
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// How many chat completion choices to generate for each input message
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,

    /// If set, partial message deltas will be sent
    #[serde(default)]
    pub stream: bool,

    /// Options for streaming response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Up to 4 sequences where the API will stop generating further tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StringOrArray>,

    /// The maximum number of tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    /// An upper bound for the number of tokens that can be generated for a completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Modify the likelihood of specified tokens appearing in the completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, f32>>,

    /// A unique identifier representing your end-user
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// If specified, our system will make a best effort to sample deterministically
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    /// Whether to return log probabilities of the output tokens
    #[serde(default)]
    pub logprobs: bool,

    /// An integer between 0 and 20 specifying the number of most likely tokens to return
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,

    /// An object specifying the format that the model must output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    /// A list of tools the model may call
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,

    /// Controls which (if any) tool is called by the model
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Whether to enable parallel function calling during tool use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// Deprecated: use tools instead
    #[serde(skip_serializing_if = "Option::is_none")]
    pub functions: Option<Vec<Function>>,

    /// Deprecated: use tool_choice instead
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,

    // ============= VLLM Extensions =============
    /// Top-k sampling parameter (-1 to disable)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,

    /// Min-p nucleus sampling parameter
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// Minimum number of tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_tokens: Option<u32>,

    /// Repetition penalty for reducing repetitive text
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,

    /// Regex constraint for output generation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,

    /// EBNF grammar constraint for structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ebnf: Option<String>,

    /// Specific token IDs to use as stop conditions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_token_ids: Option<Vec<i32>>,

    /// Skip trimming stop tokens from output
    #[serde(default)]
    pub no_stop_trim: bool,

    /// Ignore end-of-sequence tokens during generation
    #[serde(default)]
    pub ignore_eos: bool,

    /// Add generation prompt to the chat template
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub add_generation_prompt: Option<bool>,

    /// Continue generating from final assistant message
    #[serde(default)]
    pub continue_final_message: bool,

    /// Skip special tokens during detokenization
    #[serde(default = "default_true")]
    pub skip_special_tokens: bool,

    // ============= VLLM Extensions =============
    /// Path to LoRA adapter(s) for model customization
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<LoRAPath>,

    /// Session parameters for continual prompting
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_params: Option<HashMap<String, serde_json::Value>>,

    /// Separate reasoning content from final answer (O1-style models)
    #[serde(default = "default_true")]
    pub separate_reasoning: bool,

    /// Stream reasoning tokens during generation
    #[serde(default = "default_true")]
    pub stream_reasoning: bool,

    /// Chat template kwargs
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,

    /// Return model hidden states
    #[serde(default)]
    pub return_hidden_states: bool,

    /// Echo back the prompt in addition to the completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub echo: Option<bool>,

    /// Reasoning effort level for reasoning models
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// Whether to include reasoning in the response
    #[serde(default = "default_true")]
    pub include_reasoning: bool,
    /// Structured outputs parameters
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_outputs: Option<StructuredOutputsParams>,

    /// Additional fields passed through transparently to the backend
    #[serde(flatten)]
    pub other: serde_json::Map<String, serde_json::Value>,
}

impl ChatCompletionRequest {
    /// A text prefix hint for ordinary tool chat on workers without chat render.
    /// Only model inputs covered by the key are allowed to seed text history.
    pub(crate) fn tool_chat_fallback_key(&self) -> Option<String> {
        let tools = self.tools.as_ref().filter(|tools| !tools.is_empty())?;
        let first = self.messages.first()?;
        if !tools.iter().all(|tool| tool.tool_type == "function")
            || self.functions.is_some()
            || self.function_call.is_some()
            || self.lora_path.is_some()
            || self.session_params.is_some()
            || self.chat_template_kwargs.is_some()
            || self.continue_final_message
            || self.reasoning_effort.is_some()
            || self.response_format.is_some()
            || self.structured_outputs.is_some()
            || self.other.iter().any(|(name, value)| {
                !value.is_null()
                    && !match name.as_str() {
                        "cache_salt" => value.is_string(),
                        "vllm_xargs" => value
                            .as_object()
                            .is_some_and(|args| args.keys().all(|key| key == "agentic_context")),
                        _ => false,
                    }
            })
            || !self.messages.iter().all(|message| match message {
                ChatMessage::System { content, .. } | ChatMessage::User { content, .. } => {
                    content.is_text_only()
                }
                ChatMessage::Assistant {
                    content,
                    tool_calls,
                    function_call,
                    ..
                } => {
                    content
                        .as_ref()
                        .is_none_or(UserMessageContent::is_text_only)
                        && function_call.is_none()
                        && tool_calls.as_ref().is_none_or(|calls| {
                            calls.iter().all(|call| call.tool_type == "function")
                        })
                }
                ChatMessage::Tool { content, .. } => {
                    content.is_string()
                        || content
                            .as_array()
                            .is_some_and(|parts| text_only_parts(parts))
                }
                _ => false,
            })
        {
            return None;
        }
        // Require a complete first message so JSON field names alone cannot
        // make two unrelated short prompts look like a prefix hit.
        let scope = (
            &self.model,
            &self.user,
            self.other.get("cache_salt").and_then(Value::as_str),
            tools,
            &self.tool_choice,
            self.parallel_tool_calls,
            self.add_generation_prompt,
            first,
        );
        let tool_chars = serde_json::to_string(tools).ok()?.chars().count();
        cache_routing::tool_chat_fallback(&scope, tool_chars, &self.messages)
    }

    /// Cache keys lead with the stable schema preamble: appending a turn only
    /// extends the message history, so the shared prefix survives even when
    /// the messages are short and the tool schemas are large.
    fn cache_routing_text(&self) -> String {
        let mut parts = self.schema_routing_parts();
        parts.extend(self.message_routing_parts(true));
        if parts.is_empty() {
            return self.extract_text_for_routing();
        }
        parts.join("\n")
    }

    fn message_routing_parts(&self, include_other: bool) -> Vec<String> {
        let mut parts = Vec::new();
        for message in &self.messages {
            match message {
                ChatMessage::System { content, .. } => {
                    for text in content.routing_texts() {
                        parts.push(format!("system:{}", text.trim()));
                    }
                }
                ChatMessage::User { content, .. } => {
                    for text in content.routing_texts() {
                        parts.push(format!("user:{}", text.trim()));
                    }
                }
                ChatMessage::Assistant {
                    content,
                    tool_calls,
                    function_call,
                    ..
                } => {
                    if let Some(content) = content {
                        for text in content.routing_texts() {
                            parts.push(format!("assistant:{}", text.trim()));
                        }
                    }
                    if let Some(calls) = tool_calls {
                        for call in calls {
                            if let Some(arguments) = &call.function.arguments {
                                if !arguments.trim().is_empty() {
                                    parts.push(format!(
                                        "assistant_tool_call:{}:{}",
                                        call.function.name.trim(),
                                        arguments.trim()
                                    ));
                                }
                            }
                        }
                    }
                    if let Some(call) = function_call {
                        if let Some(arguments) = &call.arguments {
                            if !arguments.trim().is_empty() {
                                parts.push(format!(
                                    "assistant_function_call:{}:{}",
                                    call.name.trim(),
                                    arguments.trim()
                                ));
                            }
                        }
                    }
                }
                ChatMessage::Tool { content, .. } => {
                    if let Some(text) = content.as_str() {
                        if !text.trim().is_empty() {
                            parts.push(format!("tool:{}", text.trim()));
                        }
                    } else if let Some(items) = content.as_array() {
                        for item in items {
                            if let Some(text) = item.get("text").and_then(Value::as_str) {
                                if !text.trim().is_empty() {
                                    parts.push(format!("tool:{}", text.trim()));
                                }
                            }
                        }
                    }
                }
                ChatMessage::Function { content, name, .. } if !content.trim().is_empty() => {
                    parts.push(format!("function:{}:{}", name.trim(), content.trim()));
                }
                ChatMessage::Other(value) if include_other => {
                    parts.push(format!("other:{value}"));
                }
                _ => {}
            }
        }
        parts
    }

    fn schema_routing_parts(&self) -> Vec<String> {
        let mut parts = Vec::new();
        if let Some(tools) = &self.tools {
            let mut tools = tools.iter().collect::<Vec<_>>();
            tools.sort_by(|left, right| left.function.name.cmp(&right.function.name));
            for tool in tools {
                let parameters = serde_json::to_string(&tool.function.parameters)
                    .unwrap_or_else(|_| "{}".to_string());
                parts.push(format!(
                    "tool_schema:{}:{}:{}",
                    tool.function.name.trim(),
                    tool.function.description.as_deref().unwrap_or("").trim(),
                    parameters
                ));
            }
        }
        if let Some(functions) = &self.functions {
            let mut functions = functions.iter().collect::<Vec<_>>();
            functions.sort_by(|left, right| left.name.cmp(&right.name));
            for function in functions {
                let parameters = serde_json::to_string(&function.parameters)
                    .unwrap_or_else(|_| "{}".to_string());
                parts.push(format!(
                    "function_schema:{}:{}:{}",
                    function.name.trim(),
                    function.description.as_deref().unwrap_or("").trim(),
                    parameters
                ));
            }
        }
        parts
    }
}

impl GenerationRequest for ChatCompletionRequest {
    fn extract_cache_routing_key(&self) -> String {
        cache_routing::session(
            self.session_params
                .as_ref()
                .and_then(|p| p.get("session_id"))
                .and_then(Value::as_str),
        )
        .unwrap_or_else(|| cache_routing::text(&self.cache_routing_text()))
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        self.session_params
            .as_ref()
            .and_then(|params| params.get("session_id"))
            .and_then(Value::as_str)
            .filter(|session_id| !session_id.trim().is_empty())
            .unwrap_or_default()
            .to_string()
    }

    fn grpc_request(&self) -> Option<GrpcRequestRef<'_>> {
        Some(GrpcRequestRef::Chat(self))
    }

    fn extract_text_for_program_scheduling(&self) -> String {
        // Keep the existing Program scheduling representation independent of cache hints.
        let mut parts = self.message_routing_parts(false);
        parts.extend(self.schema_routing_parts());
        if !parts.is_empty() {
            return parts.join("\n");
        }
        self.extract_text_for_routing()
    }

    fn extract_program_identity_payload(&self) -> Option<serde_json::Value> {
        program_identity_payload(Some(&self.other), self.user.as_deref())
    }

    fn settlement_reports_usage(&self) -> bool {
        !self.stream
            || self
                .stream_options
                .as_ref()
                .and_then(|options| options.include_usage)
                == Some(true)
    }

    fn affinity_identity(&self) -> IdentityFields<'_> {
        IdentityFields {
            other: Some(&self.other),
            session_params: self.session_params.as_ref(),
        }
    }

    fn cache_identity(&self) -> (Option<&str>, Option<&str>) {
        (
            passthrough_string(&self.other, "lora_name"),
            passthrough_string(&self.other, "cache_salt"),
        )
    }
}

// ============= Regular Response =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String, // "chat.completion"
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogProbs>,
    pub finish_reason: Option<String>, // "stop", "length", "tool_calls", "content_filter", "function_call"
    /// Information about which stop condition was matched
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<serde_json::Value>, // Can be string or integer
    /// Hidden states from the model (VLLM extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_states: Option<Vec<f32>>,
}

// ============= Streaming Response =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionStreamResponse {
    pub id: String,
    pub object: String, // "chat.completion.chunk"
    pub created: u64,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    pub choices: Vec<ChatStreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatStreamChoice {
    pub index: u32,
    pub delta: ChatMessageDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogProbs>,
    pub finish_reason: Option<String>,
}

// ==================================================================
// =            OPENAI SPEC - Completions API                       =
// ==================================================================
// Completions API request types (v1/completions) - DEPRECATED but still supported

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionRequest {
    /// ID of the model to use (optional, vLLM supports requests without model)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// The prompt(s) to generate completions for
    /// Supports: str, list[str], list[int], list[list[int]]
    pub prompt: PromptInput,

    /// The suffix that comes after a completion of inserted text
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,

    /// The maximum number of tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    /// What sampling temperature to use, between 0 and 2
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// An alternative to sampling with temperature (nucleus sampling)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// How many completions to generate for each prompt
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,

    /// Whether to stream back partial progress
    #[serde(default)]
    pub stream: bool,

    /// Options for streaming response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Include the log probabilities on the logprobs most likely tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<u32>,

    /// Echo back the prompt in addition to the completion
    #[serde(default)]
    pub echo: bool,

    /// Up to 4 sequences where the API will stop generating further tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StringOrArray>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Generates best_of completions server-side and returns the "best"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_of: Option<u32>,

    /// Modify the likelihood of specified tokens appearing in the completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, f32>>,

    /// A unique identifier representing your end-user
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// If specified, our system will make a best effort to sample deterministically
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    // ============= VLLM Extensions =============
    /// Top-k sampling parameter (-1 to disable)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,

    /// Min-p nucleus sampling parameter
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// Minimum number of tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_tokens: Option<u32>,

    /// Repetition penalty for reducing repetitive text
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,

    /// Regex constraint for output generation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,

    /// EBNF grammar constraint for structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ebnf: Option<String>,

    /// JSON schema constraint for structured output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<String>,

    /// Specific token IDs to use as stop conditions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_token_ids: Option<Vec<i32>>,

    /// Skip trimming stop tokens from output
    #[serde(default)]
    pub no_stop_trim: bool,

    /// Ignore end-of-sequence tokens during generation
    #[serde(default)]
    pub ignore_eos: bool,

    /// Skip special tokens during detokenization
    #[serde(default = "default_true")]
    pub skip_special_tokens: bool,

    // ============= VLLM Extensions =============
    /// Path to LoRA adapter(s) for model customization
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<LoRAPath>,

    /// Session parameters for continual prompting
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_params: Option<HashMap<String, serde_json::Value>>,

    /// Return model hidden states
    #[serde(default)]
    pub return_hidden_states: bool,

    /// Additional fields including bootstrap info for PD routing
    #[serde(flatten)]
    pub other: serde_json::Map<String, serde_json::Value>,
}

impl GenerationRequest for CompletionRequest {
    fn extract_cache_routing_key(&self) -> String {
        cache_routing::session(
            self.session_params
                .as_ref()
                .and_then(|p| p.get("session_id"))
                .and_then(Value::as_str),
        )
        .unwrap_or_else(|| cache_routing::prompt(&self.prompt))
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        // Keep generic completion routing prompt-based: this also feeds HTTP
        // affinity and Program token estimation. gRPC completions apply
        // session affinity at the typed routing boundary below.
        self.prompt.extract_text_for_routing()
    }

    fn grpc_request(&self) -> Option<GrpcRequestRef<'_>> {
        Some(GrpcRequestRef::Completion(self))
    }

    fn exact_input_token_count(&self) -> Option<usize> {
        // A batch has no single Program context length.
        match &self.prompt {
            PromptInput::IntArray(ids) if !ids.is_empty() => {
                exact_token_count(ids.len(), &self.other)
            }
            _ => None,
        }
    }

    fn extract_program_identity_payload(&self) -> Option<serde_json::Value> {
        program_identity_payload(Some(&self.other), self.user.as_deref())
    }

    fn settlement_reports_usage(&self) -> bool {
        !self.stream
            || self
                .stream_options
                .as_ref()
                .and_then(|options| options.include_usage)
                == Some(true)
    }

    fn affinity_identity(&self) -> IdentityFields<'_> {
        IdentityFields {
            other: Some(&self.other),
            session_params: self.session_params.as_ref(),
        }
    }

    fn cache_identity(&self) -> (Option<&str>, Option<&str>) {
        (
            passthrough_string(&self.other, "lora_name"),
            passthrough_string(&self.other, "cache_salt"),
        )
    }
}

impl CompletionRequest {
    /// Legacy routing text for non-cache-aware typed gRPC policies.
    /// Cache-aware placement uses `extract_cache_routing_key` on both transports.
    pub fn extract_text_for_grpc_routing(&self) -> String {
        if let Some(session_id) = self
            .session_params
            .as_ref()
            .and_then(|params| params.get("session_id"))
            .and_then(Value::as_str)
            .filter(|session_id| !session_id.trim().is_empty())
        {
            return session_id.to_string();
        }

        match &self.prompt {
            PromptInput::IntArray(_) => String::new(),
            // A singleton batch is the same single sequence as the flat
            // form; keep its (empty) routing text identical.
            PromptInput::IntBatch(batch) if batch.len() == 1 => String::new(),
            prompt => prompt.extract_text_for_routing(),
        }
    }
}

// ============= Regular Response =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String, // "text_completion"
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogProbs>,
    pub finish_reason: Option<String>, // "stop", "length", "content_filter", etc.
    /// Information about which stop condition was matched
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<serde_json::Value>, // Can be string or integer
    /// Hidden states from the model (VLLM extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_states: Option<Vec<f32>>,
    /// vLLM extension: the client's prompt ids, for `return_token_ids` requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<u32>>,
    /// vLLM extension: emitted for `return_token_ids` requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
}

// ============= Streaming Response =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionStreamResponse {
    pub id: String,
    pub object: String, // "text_completion"
    pub created: u64,
    pub choices: Vec<CompletionStreamChoice>,
    pub model: String,
    /// Final usage chunk (`stream_options.include_usage`), vLLM-compatible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionStreamChoice {
    pub text: String,
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogProbs>,
    pub finish_reason: Option<String>,
    /// vLLM extension: emitted for `return_token_ids` requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
}

// ==================================================================
// =            OPENAI SPEC - Responses API                         =
// ==================================================================

// ============= Tool Definitions =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponseTool {
    #[serde(rename = "type")]
    pub r#type: ResponseToolType,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseToolType {
    WebSearchPreview,
    CodeInterpreter,
}

// ============= Reasoning Configuration =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponseReasoningParam {
    #[serde(default = "default_reasoning_effort")]
    pub effort: Option<ReasoningEffort>,
}

fn default_reasoning_effort() -> Option<ReasoningEffort> {
    Some(ReasoningEffort::Medium)
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

// ============= Input/Output Items =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseInputOutputItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        content: Vec<ResponseContentPart>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        summary: Vec<String>,
        content: Vec<ResponseReasoningContent>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "function_tool_call")]
    FunctionToolCall {
        id: String,
        name: String,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseContentPart {
    #[serde(rename = "output_text")]
    OutputText {
        text: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        annotations: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        logprobs: Option<ChatLogProbs>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseReasoningContent {
    #[serde(rename = "reasoning_text")]
    ReasoningText { text: String },
}

// ============= Output Items for Response =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseOutputItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        content: Vec<ResponseContentPart>,
        status: String,
    },
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        summary: Vec<String>,
        content: Vec<ResponseReasoningContent>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "function_tool_call")]
    FunctionToolCall {
        id: String,
        name: String,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        status: String,
    },
}

// ============= Service Tier =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum ServiceTier {
    #[default]
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

// ============= Truncation =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum Truncation {
    Auto,
    #[default]
    Disabled,
}

// ============= Response Status =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
}

// ============= Include Fields =============

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IncludeField {
    #[serde(rename = "code_interpreter_call.outputs")]
    CodeInterpreterCallOutputs,
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerCallOutputImageUrl,
    #[serde(rename = "file_search_call.results")]
    FileSearchCallResults,
    #[serde(rename = "message.input_image.image_url")]
    MessageInputImageUrl,
    #[serde(rename = "message.output_text.logprobs")]
    MessageOutputTextLogprobs,
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
}

// ============= Usage Info =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokenUsageInfo>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PromptTokenUsageInfo {
    pub cached_tokens: u32,
}

// ============= Response Usage Format =============

/// OpenAI Responses API usage format (different from standard UsageInfo)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponseUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<InputTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<OutputTokensDetails>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InputTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: u32,
}

impl UsageInfo {
    /// Convert to OpenAI Responses API format
    pub fn to_response_usage(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.prompt_tokens,
            output_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
            input_tokens_details: self.prompt_tokens_details.as_ref().map(|details| {
                InputTokensDetails {
                    cached_tokens: details.cached_tokens,
                }
            }),
            output_tokens_details: self.reasoning_tokens.map(|tokens| OutputTokensDetails {
                reasoning_tokens: tokens,
            }),
        }
    }
}

impl From<UsageInfo> for ResponseUsage {
    fn from(usage: UsageInfo) -> Self {
        usage.to_response_usage()
    }
}

impl ResponseUsage {
    /// Convert back to standard UsageInfo format
    pub fn to_usage_info(&self) -> UsageInfo {
        UsageInfo {
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            total_tokens: self.total_tokens,
            reasoning_tokens: self
                .output_tokens_details
                .as_ref()
                .map(|details| details.reasoning_tokens),
            prompt_tokens_details: self.input_tokens_details.as_ref().map(|details| {
                PromptTokenUsageInfo {
                    cached_tokens: details.cached_tokens,
                }
            }),
        }
    }
}

fn generate_request_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4().simple())
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesRequest {
    // ============= Core OpenAI API fields =============
    /// Run the request in the background
    #[serde(default)]
    pub background: bool,

    /// Fields to include in the response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<IncludeField>>,

    /// Input content - can be string or structured items
    pub input: ResponseInput,

    /// System instructions for the model
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,

    /// Maximum number of output tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,

    /// Maximum number of tool calls
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<u32>,

    /// Additional metadata
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, serde_json::Value>>,

    /// Model to use (optional to match vLLM)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// Whether to enable parallel tool calls
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,

    /// ID of previous response to continue from
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,

    /// Reasoning configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponseReasoningParam>,

    /// Service tier
    #[serde(default)]
    pub service_tier: ServiceTier,

    /// Whether to store the response
    #[serde(default = "default_true")]
    pub store: bool,

    /// Whether to stream the response
    #[serde(default)]
    pub stream: bool,

    /// Temperature for sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Tool choice behavior
    #[serde(default)]
    pub tool_choice: ToolChoice,

    /// Available tools
    #[serde(default)]
    pub tools: Vec<ResponseTool>,

    /// Number of top logprobs to return
    #[serde(default)]
    pub top_logprobs: u32,

    /// Top-p sampling parameter
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Truncation behavior
    #[serde(default)]
    pub truncation: Truncation,

    /// User identifier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    // ============= VLLM Extensions =============
    /// Request ID
    #[serde(default = "generate_request_id")]
    pub request_id: String,

    /// Request priority
    #[serde(default)]
    pub priority: i32,

    /// Frequency penalty
    #[serde(default)]
    pub frequency_penalty: f32,

    /// Presence penalty
    #[serde(default)]
    pub presence_penalty: f32,

    /// Stop sequences
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StringOrArray>,

    /// Top-k sampling parameter
    #[serde(default = "default_top_k")]
    pub top_k: i32,

    /// Min-p sampling parameter
    #[serde(default)]
    pub min_p: f32,

    /// Repetition penalty
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputOutputItem>),
}

fn default_top_k() -> i32 {
    -1
}

fn default_repetition_penalty() -> f32 {
    1.0
}

impl ResponsesRequest {
    /// Default sampling parameters
    const DEFAULT_TEMPERATURE: f32 = 0.7;
    const DEFAULT_TOP_P: f32 = 1.0;

    /// Convert to sampling parameters for generation
    pub fn to_sampling_params(
        &self,
        default_max_tokens: u32,
        default_params: Option<HashMap<String, serde_json::Value>>,
    ) -> HashMap<String, serde_json::Value> {
        let mut params = HashMap::new();

        // Use max_output_tokens if available
        let max_tokens = if let Some(max_output) = self.max_output_tokens {
            std::cmp::min(max_output, default_max_tokens)
        } else {
            default_max_tokens
        };

        // Avoid exceeding context length by minus 1 token
        let max_tokens = max_tokens.saturating_sub(1);

        // Temperature
        let temperature = self.temperature.unwrap_or_else(|| {
            default_params
                .as_ref()
                .and_then(|p| p.get("temperature"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(Self::DEFAULT_TEMPERATURE)
        });

        // Top-p
        let top_p = self.top_p.unwrap_or_else(|| {
            default_params
                .as_ref()
                .and_then(|p| p.get("top_p"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(Self::DEFAULT_TOP_P)
        });

        params.insert(
            "max_new_tokens".to_string(),
            serde_json::Value::Number(serde_json::Number::from(max_tokens)),
        );
        params.insert(
            "temperature".to_string(),
            serde_json::Value::Number(serde_json::Number::from_f64(temperature as f64).unwrap()),
        );
        params.insert(
            "top_p".to_string(),
            serde_json::Value::Number(serde_json::Number::from_f64(top_p as f64).unwrap()),
        );
        params.insert(
            "frequency_penalty".to_string(),
            serde_json::Value::Number(
                serde_json::Number::from_f64(self.frequency_penalty as f64).unwrap(),
            ),
        );
        params.insert(
            "presence_penalty".to_string(),
            serde_json::Value::Number(
                serde_json::Number::from_f64(self.presence_penalty as f64).unwrap(),
            ),
        );
        params.insert(
            "top_k".to_string(),
            serde_json::Value::Number(serde_json::Number::from(self.top_k)),
        );
        params.insert(
            "min_p".to_string(),
            serde_json::Value::Number(serde_json::Number::from_f64(self.min_p as f64).unwrap()),
        );
        params.insert(
            "repetition_penalty".to_string(),
            serde_json::Value::Number(
                serde_json::Number::from_f64(self.repetition_penalty as f64).unwrap(),
            ),
        );

        if let Some(ref stop) = self.stop {
            match serde_json::to_value(stop) {
                Ok(value) => params.insert("stop".to_string(), value),
                Err(_) => params.insert("stop".to_string(), serde_json::Value::Null),
            };
        }

        // Apply any additional default parameters
        if let Some(default_params) = default_params {
            for (key, value) in default_params {
                params.entry(key).or_insert(value);
            }
        }

        params
    }
}

impl GenerationRequest for ResponsesRequest {
    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        match &self.input {
            ResponseInput::Text(text) => text.clone(),
            ResponseInput::Items(items) => items
                .iter()
                .filter_map(|item| match item {
                    ResponseInputOutputItem::Message { content, .. } => {
                        let texts: Vec<String> = content
                            .iter()
                            .map(|part| match part {
                                ResponseContentPart::OutputText { text, .. } => text.clone(),
                            })
                            .collect();
                        if texts.is_empty() {
                            None
                        } else {
                            Some(texts.join(" "))
                        }
                    }
                    ResponseInputOutputItem::Reasoning { content, .. } => {
                        let texts: Vec<String> = content
                            .iter()
                            .map(|part| match part {
                                ResponseReasoningContent::ReasoningText { text } => text.clone(),
                            })
                            .collect();
                        if texts.is_empty() {
                            None
                        } else {
                            Some(texts.join(" "))
                        }
                    }
                    ResponseInputOutputItem::FunctionToolCall { arguments, .. } => {
                        Some(arguments.clone())
                    }
                })
                .collect::<Vec<String>>()
                .join(" "),
        }
    }
}

fn generate_response_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4().simple())
}

fn current_timestamp() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_else(|_| std::time::Duration::from_secs(0))
        .as_secs() as i64
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesResponse {
    /// Response ID
    #[serde(default = "generate_response_id")]
    pub id: String,

    /// Object type
    #[serde(default = "default_object_type")]
    pub object: String,

    /// Creation timestamp
    #[serde(default = "current_timestamp")]
    pub created_at: i64,

    /// Model name
    pub model: String,

    /// Output items
    #[serde(default)]
    pub output: Vec<ResponseOutputItem>,

    /// Response status
    pub status: ResponseStatus,

    /// Usage information
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,

    /// Whether parallel tool calls are enabled
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,

    /// Tool choice setting
    #[serde(default = "default_tool_choice")]
    pub tool_choice: String,

    /// Available tools
    #[serde(default)]
    pub tools: Vec<ResponseTool>,
}

fn default_object_type() -> String {
    "response".to_string()
}

fn default_tool_choice() -> String {
    "auto".to_string()
}

impl ResponsesResponse {
    /// Create a response from a request
    #[allow(clippy::too_many_arguments)]
    pub fn from_request(
        request: &ResponsesRequest,
        _sampling_params: &HashMap<String, serde_json::Value>,
        model_name: String,
        created_time: i64,
        output: Vec<ResponseOutputItem>,
        status: ResponseStatus,
        usage: Option<UsageInfo>,
    ) -> Self {
        Self {
            id: request.request_id.clone(),
            object: "response".to_string(),
            created_at: created_time,
            model: model_name,
            output,
            status,
            usage,
            parallel_tool_calls: request.parallel_tool_calls,
            tool_choice: match &request.tool_choice {
                ToolChoice::Value(ToolChoiceValue::Auto) => "auto".to_string(),
                ToolChoice::Value(ToolChoiceValue::Required) => "required".to_string(),
                ToolChoice::Value(ToolChoiceValue::None) => "none".to_string(),
                ToolChoice::Function { .. } => "function".to_string(),
            },
            tools: request.tools.clone(),
        }
    }

    /// Create a new response with default values
    pub fn new(request_id: String, model: String, status: ResponseStatus) -> Self {
        Self {
            id: request_id,
            object: "response".to_string(),
            created_at: current_timestamp(),
            model,
            output: Vec::new(),
            status,
            usage: None,
            parallel_tool_calls: true,
            tool_choice: "auto".to_string(),
            tools: Vec::new(),
        }
    }

    /// Add an output item to the response
    pub fn add_output(&mut self, item: ResponseOutputItem) {
        self.output.push(item);
    }

    /// Set the usage information
    pub fn set_usage(&mut self, usage: UsageInfo) {
        self.usage = Some(usage);
    }

    /// Update the status
    pub fn set_status(&mut self, status: ResponseStatus) {
        self.status = status;
    }

    /// Check if the response is complete
    pub fn is_complete(&self) -> bool {
        matches!(self.status, ResponseStatus::Completed)
    }

    /// Check if the response is in progress
    pub fn is_in_progress(&self) -> bool {
        matches!(self.status, ResponseStatus::InProgress)
    }

    /// Check if the response failed
    pub fn is_failed(&self) -> bool {
        matches!(self.status, ResponseStatus::Failed)
    }

    /// Check if the response was cancelled
    pub fn is_cancelled(&self) -> bool {
        matches!(self.status, ResponseStatus::Cancelled)
    }

    /// Check if the response is queued
    pub fn is_queued(&self) -> bool {
        matches!(self.status, ResponseStatus::Queued)
    }

    /// Convert usage to OpenAI Responses API format
    pub fn usage_in_response_format(&self) -> Option<ResponseUsage> {
        self.usage.as_ref().map(|usage| usage.to_response_usage())
    }

    /// Get the response as a JSON value with usage in response format
    pub fn to_response_format(&self) -> serde_json::Value {
        let mut response = serde_json::to_value(self).unwrap_or(serde_json::Value::Null);

        // Convert usage to response format if present
        if let Some(usage) = &self.usage {
            if let Ok(usage_value) = serde_json::to_value(usage.to_response_usage()) {
                response["usage"] = usage_value;
            }
        }

        response
    }
}

// ============= Helper Functions =============

impl ResponseOutputItem {
    /// Create a new message output item
    pub fn new_message(
        id: String,
        role: String,
        content: Vec<ResponseContentPart>,
        status: String,
    ) -> Self {
        Self::Message {
            id,
            role,
            content,
            status,
        }
    }

    /// Create a new reasoning output item
    pub fn new_reasoning(
        id: String,
        summary: Vec<String>,
        content: Vec<ResponseReasoningContent>,
        status: Option<String>,
    ) -> Self {
        Self::Reasoning {
            id,
            summary,
            content,
            status,
        }
    }

    /// Create a new function tool call output item
    pub fn new_function_tool_call(
        id: String,
        name: String,
        arguments: String,
        output: Option<String>,
        status: String,
    ) -> Self {
        Self::FunctionToolCall {
            id,
            name,
            arguments,
            output,
            status,
        }
    }
}

impl ResponseContentPart {
    /// Create a new text content part
    pub fn new_text(
        text: String,
        annotations: Vec<String>,
        logprobs: Option<ChatLogProbs>,
    ) -> Self {
        Self::OutputText {
            text,
            annotations,
            logprobs,
        }
    }
}

impl ResponseReasoningContent {
    /// Create a new reasoning text content
    pub fn new_reasoning_text(text: String) -> Self {
        Self::ReasoningText { text }
    }
}

impl UsageInfo {
    /// Create a new usage info with token counts
    pub fn new(prompt_tokens: u32, completion_tokens: u32, reasoning_tokens: Option<u32>) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            reasoning_tokens,
            prompt_tokens_details: None,
        }
    }

    /// Create usage info with cached token details
    pub fn new_with_cached(
        prompt_tokens: u32,
        completion_tokens: u32,
        reasoning_tokens: Option<u32>,
        cached_tokens: u32,
    ) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            reasoning_tokens,
            prompt_tokens_details: Some(PromptTokenUsageInfo { cached_tokens }),
        }
    }
}

// ==================================================================
// =            OPENAI SPEC - Common                                =
// ==================================================================

// ============= Shared Request Components =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StreamOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,

    /// vLLM extension: report usage on every chunk, not only the last one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuous_usage_stats: Option<bool>,
}

// ============= Tool Choice Types =============

/// Tool choice value for simple string options
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceValue {
    Auto,
    Required,
    None,
}

/// Tool choice for both Chat Completion and Responses APIs
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Value(ToolChoiceValue),
    Function {
        #[serde(rename = "type")]
        tool_type: String, // "function"
        function: FunctionChoice,
    },
}

impl Default for ToolChoice {
    fn default() -> Self {
        Self::Value(ToolChoiceValue::Auto)
    }
}

/// Function choice specification for ToolChoice::Function
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionChoice {
    pub name: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String, // "function"
    pub function: Function,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Function {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema. Optional per the OpenAI API: a function that takes no
    /// arguments may omit it entirely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String, // "function"
    pub function: FunctionCallResponse,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum FunctionCall {
    None,
    Auto,
    Function { name: String },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCallResponse {
    pub name: String,
    #[serde(default)]
    pub arguments: Option<String>, // JSON string
}

// ============= Usage Tracking =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: Option<u32>,
}

// ============= Logprobs Types =============

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LogProbs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<Option<f32>>,
    pub top_logprobs: Vec<Option<HashMap<String, f32>>>,
    pub text_offset: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatLogProbs {
    pub content: Option<Vec<ChatLogProbsContent>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatLogProbsContent {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogProb>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TopLogProb {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

// ==================================================================
// =            VLLM SPEC - GENERATE API                          =
// ==================================================================

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum InputIds {
    Single(Vec<i32>),
    Batch(Vec<Vec<i32>>),
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct GenerateParameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_of: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoder_input_details: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_full_text: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watermark: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct SamplingParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StringOrArray>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore_eos: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skip_special_tokens: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ebnf: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_token_ids: Option<Vec<i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_stop_trim: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerateRequest {
    /// The prompt to generate from (OpenAI style)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<StringOrArray>,

    /// Text input - VLLM native format
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,

    /// Input IDs for tokenized input
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_ids: Option<InputIds>,

    /// Generation parameters
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<GenerateParameters>,

    /// Sampling parameters (vllm style)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_params: Option<SamplingParams>,

    /// Whether to stream the response
    #[serde(default)]
    pub stream: bool,

    /// Whether to return logprobs
    #[serde(default)]
    pub return_logprob: bool,

    // ============= VLLM Extensions =============
    /// Path to LoRA adapter(s) for model customization
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<LoRAPath>,

    /// Session parameters for continual prompting
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_params: Option<HashMap<String, serde_json::Value>>,

    /// Return model hidden states
    #[serde(default)]
    pub return_hidden_states: bool,

    /// Request ID for tracking
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,
}

impl GenerationRequest for GenerateRequest {
    fn extract_cache_routing_key(&self) -> String {
        if let Some(key) = cache_routing::session(
            self.session_params
                .as_ref()
                .and_then(|p| p.get("session_id"))
                .and_then(Value::as_str),
        ) {
            return key;
        }
        if let Some(text) = &self.text {
            return cache_routing::text(text);
        }
        if let Some(prompt) = &self.prompt {
            return match prompt {
                StringOrArray::String(text) => cache_routing::text(text),
                StringOrArray::Array(values) => values
                    .first()
                    .map_or_else(String::new, |v| cache_routing::text(v)),
            };
        }
        match &self.input_ids {
            Some(InputIds::Single(ids)) => cache_routing::tokens(ids),
            Some(InputIds::Batch(batch)) => batch
                .first()
                .map_or_else(String::new, |ids| cache_routing::tokens(ids)),
            None => String::new(),
        }
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        // Generate requests typically don't have a model field
        None
    }

    fn extract_text_for_routing(&self) -> String {
        // Check fields in priority order: text, prompt, inputs
        if let Some(ref text) = self.text {
            return text.clone();
        }

        if let Some(ref prompt) = self.prompt {
            return match prompt {
                StringOrArray::String(s) => s.clone(),
                StringOrArray::Array(v) => v.join(" "),
            };
        }

        if let Some(ref input_ids) = self.input_ids {
            return match input_ids {
                InputIds::Single(ids) => ids
                    .iter()
                    .map(|&id| id.to_string())
                    .collect::<Vec<String>>()
                    .join(" "),
                InputIds::Batch(batches) => batches
                    .iter()
                    .flat_map(|batch| batch.iter().map(|&id| id.to_string()))
                    .collect::<Vec<String>>()
                    .join(" "),
            };
        }

        // No text input found
        String::new()
    }

    fn affinity_identity(&self) -> IdentityFields<'_> {
        IdentityFields {
            other: None,
            session_params: self.session_params.as_ref(),
        }
    }
}

// ==================================================================
// =   VLLM SPEC - DISAGG /inference/v1/generate API              =
// ==================================================================

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InferenceGenerateRequest {
    pub token_ids: Vec<i32>,

    #[serde(default)]
    pub stream: bool,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    #[serde(flatten)]
    pub other: serde_json::Map<String, serde_json::Value>,
}

impl GenerationRequest for InferenceGenerateRequest {
    fn extract_cache_routing_key(&self) -> String {
        cache_routing::tokens(&self.token_ids)
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        self.token_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<String>>()
            .join(" ")
    }

    fn extract_program_identity_payload(&self) -> Option<serde_json::Value> {
        program_identity_payload(Some(&self.other), None)
    }

    fn affinity_identity(&self) -> IdentityFields<'_> {
        IdentityFields {
            other: Some(&self.other),
            session_params: None,
        }
    }

    fn cache_identity(&self) -> (Option<&str>, Option<&str>) {
        (
            passthrough_string(&self.other, "lora_name"),
            passthrough_string(&self.other, "cache_salt"),
        )
    }
}

// ==================================================================
// =            VLLM SPEC - RERANK API                            =
// ==================================================================

// Constants for rerank API
pub const DEFAULT_MODEL_NAME: &str = "default";

/// Rerank request for scoring documents against a query
/// Used for RAG systems and document relevance scoring
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankRequest {
    /// The query text to rank documents against
    pub query: String,

    /// List of documents to be ranked
    pub documents: Vec<String>,

    /// Model to use for reranking
    #[serde(default = "default_model_name")]
    pub model: String,

    /// Maximum number of documents to return (optional)
    pub top_k: Option<usize>,

    /// Whether to return documents in addition to scores
    #[serde(default = "default_return_documents")]
    pub return_documents: bool,

    // VLLM specific extensions
    /// Request ID for tracking
    pub rid: Option<StringOrArray>,

    /// User identifier
    pub user: Option<String>,
}

fn default_model_name() -> String {
    DEFAULT_MODEL_NAME.to_string()
}

fn default_return_documents() -> bool {
    true
}

/// Individual rerank result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    /// Relevance score for the document
    pub score: f32,

    /// The document text (if return_documents was true)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,

    /// Original index of the document in the request
    pub index: usize,

    /// Additional metadata about the ranking
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta_info: Option<HashMap<String, Value>>,
}

/// Rerank response containing sorted results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResponse {
    /// Ranked results sorted by score (highest first)
    pub results: Vec<RerankResult>,

    /// Model used for reranking
    pub model: String,

    /// Usage information
    pub usage: Option<UsageInfo>,

    /// Response object type
    #[serde(default = "default_rerank_object")]
    pub object: String,

    /// Response ID
    pub id: Option<StringOrArray>,

    /// Creation timestamp
    pub created: i64,
}

fn default_rerank_object() -> String {
    "rerank".to_string()
}

/// V1 API compatibility format for rerank requests
/// Matches Python's V1RerankReqInput
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V1RerankReqInput {
    pub query: String,
    pub documents: Vec<String>,
}

/// Convert V1RerankReqInput to RerankRequest
impl From<V1RerankReqInput> for RerankRequest {
    fn from(v1: V1RerankReqInput) -> Self {
        RerankRequest {
            query: v1.query,
            documents: v1.documents,
            model: default_model_name(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        }
    }
}

/// Implementation of GenerationRequest trait for RerankRequest
impl GenerationRequest for RerankRequest {
    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn is_stream(&self) -> bool {
        false // Reranking doesn't support streaming
    }

    fn extract_text_for_routing(&self) -> String {
        self.query.clone()
    }
}

impl RerankRequest {
    pub fn validate(&self) -> Result<(), String> {
        // Validate query is not empty
        if self.query.trim().is_empty() {
            return Err("Query cannot be empty".to_string());
        }

        // Validate documents list
        if self.documents.is_empty() {
            return Err("Documents list cannot be empty".to_string());
        }

        // Validate top_k if specified
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err("top_k must be greater than 0".to_string());
            }
            if k > self.documents.len() {
                // This is allowed but we log a warning
                tracing::warn!(
                    "top_k ({}) is greater than number of documents ({})",
                    k,
                    self.documents.len()
                );
            }
        }

        Ok(())
    }

    /// Get the effective top_k value
    pub fn effective_top_k(&self) -> usize {
        self.top_k.unwrap_or(self.documents.len())
    }
}

impl RerankResponse {
    pub fn new(
        results: Vec<RerankResult>,
        model: String,
        request_id: Option<StringOrArray>,
    ) -> Self {
        RerankResponse {
            results,
            model,
            usage: None,
            object: default_rerank_object(),
            id: request_id,
            created: current_timestamp(),
        }
    }

    /// Sort results by score in descending order
    pub fn sort_by_score(&mut self) {
        self.results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Apply top_k limit to results
    pub fn apply_top_k(&mut self, k: usize) {
        self.results.truncate(k);
    }

    /// Drop documents from results
    pub fn drop_documents(&mut self) {
        self.results.iter_mut().for_each(|result| {
            result.document = None;
        });
    }
}

// ==================================================================
// =            OPENAI SPEC - Embeddings API                        =
// ==================================================================

/// Embeddings request compatible with OpenAI API
/// We intentionally keep fields flexible to pass through to workers.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EmbeddingRequest {
    /// ID of the model to use (optional, vLLM supports requests without model)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// Input can be a string, array of strings, tokens, or batch inputs
    pub input: serde_json::Value,

    /// Optional encoding format (e.g., "float", "base64")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,

    /// Optional user identifier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// Optional number of dimensions for the embedding
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,

    /// VLLM extension: request id for tracking
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,
}

impl GenerationRequest for EmbeddingRequest {
    fn is_stream(&self) -> bool {
        // Embeddings are non-streaming
        false
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        // Best effort: extract text content for routing decisions
        match &self.input {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        }
    }
}

// ==================================================================
// =            COMMON                                              =
// ==================================================================

/// Helper function for serde default value
pub fn default_true() -> bool {
    true
}

/// Concretely-typed request behind a [`GenerationRequest`] value.
///
/// A gRPC pool only serves `/v1/chat/completions` and `/v1/completions`, so the
/// prepare path can use the concrete request instead of roundtripping it
/// through `serde_json::Value`.
pub enum GrpcRequestRef<'a> {
    Chat(&'a ChatCompletionRequest),
    Completion(&'a CompletionRequest),
}

/// Common trait for all generation requests across different APIs
pub trait GenerationRequest: Send + Sync {
    /// Prefix/session hint for cache-aware placement. Separate from
    /// legacy routing text and Program token estimation.
    fn extract_cache_routing_key(&self) -> String {
        cache_routing::text(&self.extract_text_for_routing())
    }

    /// Check if the request is for streaming
    fn is_stream(&self) -> bool;

    /// Get the model name if specified
    fn get_model(&self) -> Option<&str>;

    /// Extract text content for routing decisions
    fn extract_text_for_routing(&self) -> String;

    /// Extract prompt content used only by opted-in Program scheduling.
    fn extract_text_for_program_scheduling(&self) -> String {
        self.extract_text_for_routing()
    }

    /// Exact input-token count when the request itself carries the token IDs
    /// that will be forwarded to the Engine.
    ///
    /// Only request shapes whose prompt *is* the token ID array qualify: the
    /// count then needs no tokenizer and no estimator, and the Engine observes
    /// exactly those IDs (plus any explicitly configured special tokens).
    fn exact_input_token_count(&self) -> Option<usize> {
        None
    }

    /// Whether a non-gRPC settlement can observe the Engine's own prompt
    /// usage. gRPC paths record producer usage independently of the wire, but a
    /// streaming HTTP client that does not request
    /// `stream_options.include_usage` never sees a usage count.
    fn settlement_reports_usage(&self) -> bool {
        true
    }

    /// Extract only the small body subset used for Program identity parsing.
    fn extract_program_identity_payload(&self) -> Option<serde_json::Value> {
        None
    }

    /// Concretely-typed view of this request for the gRPC prepare path.
    ///
    /// The gRPC pool serves only `/v1/chat/completions` and `/v1/completions`;
    /// the generic path uses this to reach the concrete type instead of a
    /// `serde_json::Value` roundtrip. Types the pool never serves keep `None`.
    fn grpc_request(&self) -> Option<GrpcRequestRef<'_>> {
        None
    }
    /// Borrow identity fields without serializing a separate payload.
    fn affinity_identity(&self) -> IdentityFields<'_> {
        IdentityFields::default()
    }

    /// LoRA adapter name and cache salt carried as passthrough body fields,
    /// scoping KV-aware routing. Defaults to none.
    fn cache_identity(&self) -> (Option<&str>, Option<&str>) {
        (None, None)
    }

    /// Body level key for header keyed session affinity policies, used only
    /// when no session header is present (for example Anthropic
    /// `metadata.user_id`). KV-aware and Program identity use
    /// [`Self::affinity_identity`] instead.
    fn session_affinity_key(&self) -> Option<&str> {
        None
    }
}

pub(crate) fn passthrough_string<'a>(
    other: &'a serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Option<&'a str> {
    other
        .get(name)
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
}

pub(crate) fn program_identity_payload(
    other: Option<&serde_json::Map<String, serde_json::Value>>,
    user: Option<&str>,
) -> Option<serde_json::Value> {
    let mut payload = serde_json::Map::new();
    if let Some(other) = other {
        for field in [
            "vllm_xargs",
            "agent_hint",
            "session_params",
            "session_id",
            "user_id",
        ] {
            if let Some(value) = other.get(field) {
                payload.insert(field.to_string(), value.clone());
            }
        }
    }
    if let Some(user) = user {
        payload.insert(
            "user".to_string(),
            serde_json::Value::String(user.to_string()),
        );
    }
    (!payload.is_empty()).then_some(serde_json::Value::Object(payload))
}

/// Helper type for string or array of strings
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum StringOrArray {
    String(String),
    Array(Vec<String>),
}
impl StringOrArray {
    /// Get the number of items in the StringOrArray
    pub fn len(&self) -> usize {
        match self {
            StringOrArray::String(_) => 1,
            StringOrArray::Array(arr) => arr.len(),
        }
    }

    /// Check if the StringOrArray is empty
    pub fn is_empty(&self) -> bool {
        match self {
            StringOrArray::String(s) => s.is_empty(),
            StringOrArray::Array(arr) => arr.is_empty(),
        }
    }

    /// Convert to a vector of strings
    pub fn to_vec(&self) -> Vec<String> {
        match self {
            StringOrArray::String(s) => vec![s.clone()],
            StringOrArray::Array(arr) => arr.clone(),
        }
    }
}

/// Prompt input type supporting both text and token IDs
/// Compatible with vLLM's prompt field format
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum PromptInput {
    /// Single string: str
    String(String),
    /// Batch of token ID sequences: list[list[int]]
    IntBatch(Vec<Vec<i32>>),
    /// Array of strings: list[str]
    StringArray(Vec<String>),
    /// Single token ID sequence: list[int]
    IntArray(Vec<i32>),
}

// `PromptInput` is deserialized by hand rather than via `#[serde(untagged)]`.
// Untagged deserialization buffers the whole input into `serde::__private::de::Content`
// before trying each variant, which roughly doubles the cost of large array prompts
// (`list[int]` / `list[str]` / `list[list[int]]`). Dispatching on the first element
// instead parses the array once, in place. Serialization keeps the derived untagged
// form, so the wire format is unchanged.
impl<'de> Deserialize<'de> for PromptInput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(PromptInputVisitor)
    }
}

struct PromptInputVisitor;

impl<'de> serde::de::Visitor<'de> for PromptInputVisitor {
    type Value = PromptInput;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str(
            "a string, a list of strings, a list of token ids, or a batch of token-id lists",
        )
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(PromptInput::String(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(PromptInput::String(value))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        // Deserialize only the first element to pick the variant, then stream the
        // remaining elements directly as that element type.
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum FirstElement {
            Int(i32),
            Str(String),
            Seq(Vec<i32>),
        }

        match seq.next_element::<FirstElement>()? {
            // An empty array keeps matching `IntBatch`, as it did before.
            None => Ok(PromptInput::IntBatch(Vec::new())),
            Some(FirstElement::Int(first)) => {
                let mut ids = Vec::with_capacity(seq.size_hint().unwrap_or(0) + 1);
                ids.push(first);
                while let Some(id) = seq.next_element::<i32>()? {
                    ids.push(id);
                }
                Ok(PromptInput::IntArray(ids))
            }
            Some(FirstElement::Str(first)) => {
                let mut strings = Vec::with_capacity(seq.size_hint().unwrap_or(0) + 1);
                strings.push(first);
                while let Some(value) = seq.next_element::<String>()? {
                    strings.push(value);
                }
                Ok(PromptInput::StringArray(strings))
            }
            Some(FirstElement::Seq(first)) => {
                let mut batch = Vec::with_capacity(seq.size_hint().unwrap_or(0) + 1);
                batch.push(first);
                while let Some(ids) = seq.next_element::<Vec<i32>>()? {
                    batch.push(ids);
                }
                Ok(PromptInput::IntBatch(batch))
            }
        }
    }
}

impl PromptInput {
    /// Get the number of items in the PromptInput
    pub fn len(&self) -> usize {
        match self {
            PromptInput::String(_) => 1,
            PromptInput::StringArray(arr) => arr.len(),
            PromptInput::IntArray(_) => 1,
            PromptInput::IntBatch(batch) => batch.len(),
        }
    }

    /// Check if the PromptInput is empty
    pub fn is_empty(&self) -> bool {
        match self {
            PromptInput::String(s) => s.is_empty(),
            PromptInput::StringArray(arr) => arr.is_empty(),
            PromptInput::IntArray(arr) => arr.is_empty(),
            PromptInput::IntBatch(batch) => batch.is_empty(),
        }
    }

    /// Legacy text representation for routing and Program estimation.
    /// Cache-aware placement uses content keys through `extract_cache_routing_key`.
    pub fn extract_text_for_routing(&self) -> String {
        match self {
            PromptInput::String(s) => s.clone(),
            PromptInput::StringArray(arr) => arr.join(" "),
            PromptInput::IntArray(ids) => {
                // Convert token IDs to string representation for routing
                // Format: "token_ids:<count>" to indicate this is a token-based prompt
                format!("token_ids:{}", ids.len())
            }
            PromptInput::IntBatch(batches) => {
                // A singleton batch dispatches the same IDs as the flat form
                // ([1,2] vs [[1,2]]), so it must route identically.
                if let [single] = batches.as_slice() {
                    format!("token_ids:{}", single.len())
                } else {
                    // For batches, use total token count
                    let total_tokens: usize = batches.iter().map(|b| b.len()).sum();
                    format!("token_ids_batch:{}:{}", batches.len(), total_tokens)
                }
            }
        }
    }

    /// Check if this prompt is token-based (not text)
    pub fn is_token_based(&self) -> bool {
        matches!(self, PromptInput::IntArray(_) | PromptInput::IntBatch(_))
    }

    /// Get the total token count if token-based, otherwise estimate from text
    pub fn estimated_token_count(&self) -> usize {
        match self {
            PromptInput::String(s) => {
                // Rough estimate: ~4 chars per token on average
                s.len() / 4
            }
            PromptInput::StringArray(arr) => {
                // Sum estimated tokens for all strings
                arr.iter().map(|s| s.len() / 4).sum()
            }
            PromptInput::IntArray(ids) => ids.len(),
            PromptInput::IntBatch(batches) => batches.iter().map(|b| b.len()).sum(),
        }
    }
}

/// Shared typed/transparent token-ID counting contract. Special-token
/// rewriting must be disabled; positive truncation keeps the last N tokens.
/// Invalid limits fall back rather than guessing the Engine's behavior.
pub(crate) fn exact_token_count(
    tokens: usize,
    options: &serde_json::Map<String, Value>,
) -> Option<usize> {
    if options.get("add_special_tokens").and_then(Value::as_bool) != Some(false) {
        return None;
    }
    let limit = match options.get("truncate_prompt_tokens") {
        None | Some(Value::Null) => 0,
        Some(value) => usize::try_from(value.as_u64()?).ok()?,
    };
    Some(if limit == 0 {
        tokens
    } else {
        tokens.min(limit)
    })
}

/// LoRA adapter path - can be single path or batch of paths (VLLM extension)
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum LoRAPath {
    Single(Option<String>),
    Batch(Vec<Option<String>>),
}

pub(crate) mod cache_routing {
    //! Transport-independent keys used only by the cache-aware policy.
    //!
    //! Namespace bytes never count as cached content. Token matches count complete
    //! fixed-width IDs; session affinity requires equality, not a shared prefix.

    use super::{
        ChatCompletionRequest, ChatMessage, CompletionRequest, GenerateRequest, GenerationRequest,
        InferenceGenerateRequest, PromptInput, ResponsesRequest, ToolCall, UserMessageContent,
    };
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    const TEXT: &str = "\0ca:t:";
    const TOKENS: &str = "\0ca:i:";
    const SESSION: &str = "\0ca:s:";
    const TOOL_CHAT_FALLBACK: &str = "\0ca:h:";
    // Scope digest, tool-schema character weight, and their separators.
    const TOOL_CHAT_SCOPE_LEN: usize = TOOL_CHAT_FALLBACK.len() + 64 + 1 + 16 + 1;
    const TOKEN_WIDTH: usize = 8;

    fn push_json<T: serde::Serialize + ?Sized>(key: &mut Vec<u8>, value: &T) -> Option<()> {
        serde_json::to_writer(&mut *key, value).ok()
    }

    fn push_option<T: ?Sized>(
        key: &mut Vec<u8>,
        value: Option<&T>,
        encode: impl FnOnce(&mut Vec<u8>, &T) -> Option<()>,
    ) -> Option<()> {
        match value {
            Some(value) => {
                key.push(1);
                encode(key, value)
            }
            None => {
                key.push(0);
                Some(())
            }
        }
    }

    fn encode_text_parts(key: &mut Vec<u8>, parts: &[Value]) -> Option<()> {
        for part in parts {
            let fields = part.as_object()?;
            if fields.get("type").and_then(Value::as_str) != Some("text") {
                return None;
            }
            let text = fields.get("text")?.as_str()?;
            key.push(1);
            let mut extras = fields
                .iter()
                .filter(|(name, _)| !matches!(name.as_str(), "type" | "text"))
                .collect::<Vec<_>>();
            extras.sort_by(|left, right| left.0.cmp(right.0));
            for (name, value) in extras {
                key.push(1);
                push_json(key, name)?;
                push_json(key, value)?;
            }
            key.push(0);
            push_json(key, text)?;
        }
        key.push(0);
        Some(())
    }

    fn encode_message_content(key: &mut Vec<u8>, content: &UserMessageContent) -> Option<()> {
        match content {
            UserMessageContent::Text(text) => {
                key.push(0);
                push_json(key, text)
            }
            UserMessageContent::Parts(parts) => {
                key.push(1);
                encode_text_parts(key, parts)
            }
        }
    }

    fn encode_tool_content(key: &mut Vec<u8>, content: &Value) -> Option<()> {
        if let Some(text) = content.as_str() {
            key.push(0);
            push_json(key, text)
        } else if let Some(parts) = content.as_array() {
            key.push(1);
            encode_text_parts(key, parts)
        } else {
            None
        }
    }

    fn encode_tool_calls(key: &mut Vec<u8>, calls: &[ToolCall]) -> Option<()> {
        for call in calls {
            key.push(1);
            push_json(key, &call.id)?;
            push_json(key, &call.tool_type)?;
            push_json(key, &call.function.name)?;
            push_option(key, call.function.arguments.as_ref(), |key, value| {
                push_json(key, value)
            })?;
        }
        key.push(0);
        Some(())
    }

    /// Encode message content and metadata without JSON field names. A
    /// length-free JSON string for each text keeps a shared text prefix, while
    /// the small markers make every component unambiguous.
    fn encode_tool_chat_message(key: &mut Vec<u8>, message: &ChatMessage) -> Option<()> {
        match message {
            ChatMessage::System { content, name, .. } => {
                key.push(0);
                push_option(key, name.as_ref(), push_json)?;
                encode_message_content(key, content)
            }
            ChatMessage::User { content, name, .. } => {
                key.push(1);
                push_option(key, name.as_ref(), push_json)?;
                encode_message_content(key, content)
            }
            ChatMessage::Assistant {
                content,
                name,
                tool_calls,
                function_call,
                reasoning,
                ..
            } => {
                if function_call.is_some() {
                    return None;
                }
                key.push(2);
                push_option(key, name.as_ref(), push_json)?;
                push_option(key, tool_calls.as_ref(), |key, value| {
                    encode_tool_calls(key, value)
                })?;
                push_option(key, reasoning.as_ref(), push_json)?;
                push_option(key, content.as_ref(), encode_message_content)
            }
            ChatMessage::Tool {
                content,
                tool_call_id,
                ..
            } => {
                key.push(3);
                push_json(key, tool_call_id)?;
                encode_tool_content(key, content)
            }
            _ => None,
        }
    }

    pub(super) fn tool_chat_fallback(
        scope: &impl serde::Serialize,
        tool_chars: usize,
        messages: &[super::ChatMessage],
    ) -> Option<String> {
        let mut digest = Sha256::new();
        serde_json::to_writer(&mut digest, scope).ok()?;
        let tool_chars = u64::try_from(tool_chars).ok()?;
        let mut key = format!(
            "{TOOL_CHAT_FALLBACK}{:x}:{tool_chars:016x}:",
            digest.finalize()
        )
        .into_bytes();
        for message in messages {
            encode_tool_chat_message(&mut key, message)?;
        }
        String::from_utf8(key).ok()
    }

    pub fn text(value: &str) -> String {
        if value.is_empty() {
            return String::new();
        }
        let mut key = String::with_capacity(TEXT.len() + value.len());
        key.push_str(TEXT);
        key.push_str(value);
        key
    }

    pub fn session(id: Option<&str>) -> Option<String> {
        let id = id.filter(|id| !id.trim().is_empty())?;
        // Bound arbitrary client IDs and keep them out of the content namespace.
        Some(format!("{SESSION}{:x}", Sha256::digest(id.as_bytes())))
    }

    pub fn prompt(prompt: &PromptInput) -> String {
        match prompt {
            PromptInput::String(value) => text(value),
            PromptInput::StringArray(values) => {
                values.first().map_or_else(String::new, |v| text(v))
            }
            PromptInput::IntArray(ids) => tokens(ids),
            // A batch has one placement; use its first prompt as the affinity hint.
            PromptInput::IntBatch(batch) => {
                batch.first().map_or_else(String::new, |ids| tokens(ids))
            }
        }
    }

    pub fn tokens(ids: &[i32]) -> String {
        token_ids(&ids.iter().map(|id| *id as u32).collect::<Vec<_>>())
    }

    pub fn token_ids(ids: &[u32]) -> String {
        token_ids_with_prefix(ids, "")
    }

    pub fn token_ids_with_prefix(ids: &[u32], prefix: &str) -> String {
        if ids.is_empty() {
            return String::new();
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut key = Vec::with_capacity(prefix.len() + TOKENS.len() + ids.len() * TOKEN_WIDTH);
        key.extend_from_slice(prefix.as_bytes());
        key.extend_from_slice(TOKENS.as_bytes());
        for id in ids {
            // Preserve all 32 bits, including signed IDs accepted by PromptInput.
            let mut encoded = [0; TOKEN_WIDTH];
            for (offset, byte) in id.to_be_bytes().into_iter().enumerate() {
                encoded[2 * offset] = HEX[(byte >> 4) as usize];
                encoded[2 * offset + 1] = HEX[(byte & 0xf) as usize];
            }
            key.extend_from_slice(&encoded);
        }
        String::from_utf8(key).expect("hex keys are ASCII")
    }

    /// Use the route's protocol semantics even when extra fields resemble
    /// another API (for example a chat request with a `prompt` extension).
    pub fn for_route(body: &Value, route: &str) -> String {
        match route {
            "/v1/chat/completions" => serde_json::from_value::<ChatCompletionRequest>(body.clone())
                .map(|request| request.extract_cache_routing_key())
                .unwrap_or_default(),
            "/v1/completions" => serde_json::from_value::<CompletionRequest>(body.clone())
                .map(|request| request.extract_cache_routing_key())
                .unwrap_or_default(),
            "/generate" => serde_json::from_value::<GenerateRequest>(body.clone())
                .map(|request| request.extract_cache_routing_key())
                .unwrap_or_default(),
            "/inference/v1/generate" => {
                serde_json::from_value::<InferenceGenerateRequest>(body.clone())
                    .map(|request| request.extract_cache_routing_key())
                    .unwrap_or_default()
            }
            "/v1/responses" => responses(body),
            _ => from_value(body),
        }
    }

    /// Extract content from an untyped HTTP/PD body, ignoring generation settings
    /// and JSON field order. Unsupported shapes deliberately have no prefix hint.
    pub fn from_value(body: &Value) -> String {
        if let Some(key) = session(
            body.get("session_params")
                .and_then(|p| p.get("session_id"))
                .and_then(Value::as_str),
        ) {
            return key;
        }
        if let Some(value) = body.get("text").and_then(Value::as_str) {
            return text(value);
        }
        if let Some(value) = body.get("prompt") {
            return serde_json::from_value::<PromptInput>(value.clone())
                .map(|value| prompt(&value))
                .unwrap_or_default();
        }
        if body.get("messages").is_some() {
            return serde_json::from_value::<ChatCompletionRequest>(body.clone())
                .map(|request| request.extract_cache_routing_key())
                .unwrap_or_default();
        }
        if let Some(value) = body.get("input_ids").or_else(|| body.get("token_ids")) {
            return serde_json::from_value::<PromptInput>(value.clone())
                .map(|value| prompt(&value))
                .unwrap_or_default();
        }
        if body.get("input").is_some() {
            return responses(body);
        }
        String::new()
    }

    fn responses(body: &Value) -> String {
        serde_json::from_value::<ResponsesRequest>(body.clone())
            .map(|request| request.extract_cache_routing_key())
            .unwrap_or_else(|_| {
                // Client input items support more shapes than the response-item
                // enum. Preserve their content without adding generation options.
                body.get("input")
                    .map_or_else(String::new, |input| text(&input.to_string()))
            })
    }

    pub fn kind(key: &str) -> &'static str {
        if key.is_empty() {
            "none"
        } else if key.starts_with(SESSION) {
            "session"
        } else if key.starts_with(TOKENS) {
            "tokens"
        } else if key.starts_with(TEXT) {
            "text"
        } else if key.starts_with(TOOL_CHAT_FALLBACK) {
            "tool_chat"
        } else {
            "legacy_text"
        }
    }

    pub fn token_prefix_counts(key: &str, matched: usize) -> (usize, usize) {
        (
            matched.saturating_sub(TOKENS.len()) / TOKEN_WIDTH,
            key.len().saturating_sub(TOKENS.len()) / TOKEN_WIDTH,
        )
    }

    fn tool_chat_scope_weight(key: &str) -> Option<usize> {
        let (digest, rest) = key.strip_prefix(TOOL_CHAT_FALLBACK)?.split_once(':')?;
        let (weight, _) = rest.split_once(':')?;
        if digest.len() != 64 || weight.len() != 16 {
            return None;
        }
        usize::try_from(u64::from_str_radix(weight, 16).ok()?).ok()
    }

    /// Fraction of the full input prefix: complete tokens or Unicode characters.
    /// Text is a routing heuristic, not the engine's tokenized KV hit rate.
    pub fn match_rate(key: &str, matched: usize, input: usize) -> f32 {
        let (matched, input) = match kind(key) {
            "session" => {
                return if matched == input && input > SESSION.len() {
                    1.0
                } else {
                    0.0
                }
            }
            "tokens" => (
                matched.saturating_sub(TOKENS.len()) / TOKEN_WIDTH,
                input.saturating_sub(TOKENS.len()) / TOKEN_WIDTH,
            ),
            "text" => (
                matched.saturating_sub(TEXT.len()),
                input.saturating_sub(TEXT.len()),
            ),
            "tool_chat" => {
                let Some(tool_chars) = tool_chat_scope_weight(key) else {
                    return 0.0;
                };
                if matched < TOOL_CHAT_SCOPE_LEN || input < TOOL_CHAT_SCOPE_LEN {
                    return 0.0;
                }
                (
                    matched
                        .saturating_sub(TOOL_CHAT_SCOPE_LEN)
                        .saturating_add(tool_chars),
                    input
                        .saturating_sub(TOOL_CHAT_SCOPE_LEN)
                        .saturating_add(tool_chars),
                )
            }
            _ => (matched, input),
        };
        if input == 0 {
            0.0
        } else {
            matched as f32 / input as f32
        }
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    mod tests {
        use super::*;
        use serde_json::json;

        fn affinity(left: &str, right: &str) -> f32 {
            let matched = left
                .chars()
                .zip(right.chars())
                .take_while(|(a, b)| a == b)
                .count();
            match_rate(right, matched, right.chars().count())
        }

        #[test]
        fn tool_chat_fallback_matches_appended_turns_within_the_same_scope() {
            let mut body = json!({
                "model": "model-a",
                "cache_salt": "tenant-a",
                "messages": [{"role":"user", "content": "review the router code. ".repeat(40)}],
                "tools": [{"type":"function", "function":{"name":"read_file"}}]
            });
            let key = |body: &Value| {
                serde_json::from_value::<ChatCompletionRequest>(body.clone())
                    .unwrap()
                    .tool_chat_fallback_key()
                    .unwrap()
            };
            let first = key(&body);
            // Shared JSON field names alone must not earn prefix credit.
            let mut other = body.clone();
            other["messages"][0]["content"] = json!("hello");
            let short = key(&other);
            other["messages"][0]["content"] = json!("world");
            assert_eq!(affinity(&short, &key(&other)), 0.0);

            body["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant", "tool_calls":[{
                    "id":"call_1", "type":"function",
                    "function":{"name":"read_file", "arguments":"{}"}
                }]}),
                json!({"role":"tool", "tool_call_id":"call_1", "content":"file contents"}),
            ]);
            let followup = key(&body);
            assert!(affinity(&first, &followup) > 0.5);
            assert_eq!(affinity(&tokens(&[1, 2]), &followup), 0.0);

            for (field, value) in [
                ("cache_salt", json!("tenant-b")),
                ("model", json!("model-b")),
                (
                    "tools",
                    json!([{"type":"function", "function":{"name":"write_file"}}]),
                ),
            ] {
                let mut changed = body.clone();
                changed[field] = value;
                assert_eq!(affinity(&first, &key(&changed)), 0.0, "{field}");
            }
        }

        #[test]
        fn tool_chat_fallback_counts_tool_schema_in_the_prefix_ratio() {
            let mut body = json!({
                "messages": [{"role":"user", "content":"hi"}],
                "tools": [{"type":"function", "function":{
                    "name":"read_file",
                    "description":"schema ".repeat(2_000)
                }}]
            });
            let key = |body: &Value| {
                serde_json::from_value::<ChatCompletionRequest>(body.clone())
                    .unwrap()
                    .tool_chat_fallback_key()
                    .unwrap()
            };
            let first = key(&body);
            body["messages"]
                .as_array_mut()
                .unwrap()
                .push(json!({"role":"assistant", "content":"x".repeat(500)}));
            let followup = key(&body);
            // The tool schema dominates the reusable prompt even though the
            // appended assistant message is much longer than the first turn.
            assert!(affinity(&first, &followup) > 0.9);
        }

        #[test]
        fn tool_chat_fallback_does_not_credit_json_field_names() {
            let mut first = json!({
                "messages": [
                    {"role":"user", "content":"hi"},
                    {"role":"assistant", "content":"A".repeat(59)}
                ],
                "tools": [{"type":"function", "function":{"name":"f"}}]
            });
            let mut second = first.clone();
            second["messages"][1]["content"] = json!("B".repeat(59));
            let key = |body: &Value| {
                serde_json::from_value::<ChatCompletionRequest>(body.clone())
                    .unwrap()
                    .tool_chat_fallback_key()
                    .unwrap()
            };
            // The shared text is only "hi" and the identical tool schema. The
            // assistant serialization shares no prefix beyond its opening
            // string, so JSON field names must not push this over the default
            // 0.5 cache threshold.
            assert!(affinity(&key(&first), &key(&second)) < 0.5);

            first["messages"][1]["content"] = json!("A".repeat(59));
            second["messages"][1]["content"] = json!("A".repeat(59));
            assert_eq!(affinity(&key(&first), &key(&second)), 1.0);
        }

        #[test]
        fn tool_chat_fallback_rejects_nontext_or_unmodeled_inputs() {
            let eligible = json!({
                "messages": [{"role":"user", "content":[{"type":"text", "text":"hello"}]}],
                "tools": [{"type":"function", "function":{"name":"read_file"}}],
                "vllm_xargs": {"agentic_context":"{}"}
            });
            let key = |body| {
                serde_json::from_value::<ChatCompletionRequest>(body)
                    .unwrap()
                    .tool_chat_fallback_key()
            };
            assert!(key(eligible.clone()).is_some());
            for (field, value) in [
                ("tools", json!([])),
                ("lora_name", json!("adapter")),
                ("lora_path", json!("/adapter")),
                ("suffix", json!("extra")),
                ("chat_template_kwargs", json!({"enable_thinking":true})),
                ("truncate_prompt_tokens", json!(128)),
                ("vllm_xargs", json!({"custom_input":"value"})),
                (
                    "messages",
                    json!([{"role":"user", "content":[{
                        "type":"image_url", "image_url":{"url":"https://example.com/image"}
                    }]}]),
                ),
                (
                    "messages",
                    json!([{"role":"tool", "tool_call_id":"call_1", "content":[{
                        "type":"input_audio", "input_audio":{"data":"abc", "format":"wav"}
                    }]}]),
                ),
            ] {
                let mut unsupported = eligible.clone();
                unsupported[field] = value;
                assert!(key(unsupported).is_none(), "{field}");
            }
        }

        #[test]
        fn token_keys_preserve_complete_token_prefixes() {
            let key = prompt(&PromptInput::IntArray(vec![1, 2, 3, 4]));
            assert_eq!(
                affinity(&key, &prompt(&PromptInput::IntArray(vec![1, 2, 9, 8]))),
                0.5
            );
            assert_eq!(
                affinity(&key, &prompt(&PromptInput::IntArray(vec![2, 3, 4, 5]))),
                0.0
            );
            assert_eq!(affinity(&key, &text(&key)), 0.0);
            assert_eq!(prompt(&PromptInput::IntArray(vec![])), "");
            assert_eq!(tokens(&vec![1; 131_072]).len(), TOKENS.len() + 8 * 131_072);
        }

        #[test]
        fn fixed_hex_is_byte_identical_to_formatted_token_keys() {
            use std::fmt::Write;

            let mut ids = vec![0, -1, i32::MIN, i32::MAX];
            for byte in 0..=255_u32 {
                for shift in [0, 8, 16, 24] {
                    ids.push((byte << shift) as i32);
                }
            }
            let mut expected = String::from(TOKENS);
            for id in &ids {
                write!(expected, "{:08x}", *id as u32).unwrap();
            }
            assert_eq!(tokens(&ids).as_bytes(), expected.as_bytes());
        }

        #[test]
        fn long_token_matches_use_the_full_prompt_and_preserve_later_turns() {
            let mut left = vec![42; 52_000];
            let mut right = left.clone();
            left[4096..].fill(100);
            right[4096..].fill(200);
            let left_key = tokens(&left);
            let right_key = tokens(&right);
            assert_ne!(left_key, right_key);
            assert_eq!(affinity(&left_key, &right_key), 4096.0 / 52_000.0);

            let mut next_turn = left;
            next_turn.extend([300; 1024]);
            assert_eq!(
                affinity(&left_key, &tokens(&next_turn)),
                52_000.0 / 53_024.0
            );
            assert_eq!(affinity(&left_key, &left_key), 1.0);
        }

        #[test]
        fn sessions_require_equality_and_have_bounded_keys() {
            let a = session(Some("sess-0001")).unwrap();
            let b = session(Some("sess-0002")).unwrap();
            assert_eq!(affinity(&a, &b), 0.0);
            assert_eq!(affinity(&a, &a), 1.0);
            assert_eq!(affinity(&a, &text(&a)), 0.0);
            assert!(session(Some("  ")).is_none());
            assert_eq!(session(Some(&"x".repeat(100_000))).unwrap().len(), a.len());
        }

        #[test]
        fn tool_heavy_chat_continuations_keep_the_schema_preamble_prefix() {
            let tools = json!([{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "x".repeat(2_000),
                    "parameters": {"type": "object"}
                }
            }]);
            let first: ChatCompletionRequest = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools
            }))
            .unwrap();
            let next: ChatCompletionRequest = serde_json::from_value(json!({
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "more"}
                ],
                "tools": tools
            }))
            .unwrap();
            let first_key = first.extract_cache_routing_key();
            let next_key = next.extract_cache_routing_key();
            assert!(next_key.starts_with(&first_key));
            assert!(affinity(&first_key, &next_key) > 0.9);
        }

        #[test]
        fn typed_and_untyped_keys_ignore_transport_and_generation_fields() {
            let a: super::super::CompletionRequest =
                serde_json::from_value(json!({"prompt": [1,2,3]})).unwrap();
            assert_eq!(
                a.extract_cache_routing_key(),
                from_value(&json!({"seed": 999, "max_tokens": 20, "prompt": [1,2,3]}))
            );
            let chat =
                json!({"messages": [{"role": "user", "content": "hello"}], "temperature": 0.7});
            let request: ChatCompletionRequest = serde_json::from_value(chat.clone()).unwrap();
            assert_eq!(request.extract_cache_routing_key(), from_value(&chat));
            assert!(!from_value(&chat).is_empty());
            assert_eq!(from_value(&json!({"messages": []})), "");
            assert_eq!(from_value(&json!({"unsupported": "shape"})), "");
            let reordered: Value =
                serde_json::from_str(r#"{"prompt":[1,2,3],"max_tokens":1,"seed":2}"#).unwrap();
            assert_eq!(a.extract_cache_routing_key(), from_value(&reordered));
        }

        #[test]
        fn custom_chat_roles_preserve_content_and_continuation_prefixes() {
            for include_known_role in [false, true] {
                let mut messages = Vec::new();
                if include_known_role {
                    messages.push(json!({"role":"user", "content":"hello"}));
                }
                messages.push(
                    json!({"role":"custom_role", "content":"custom context", "engine_extra":7}),
                );
                let body = json!({"messages":messages});
                let first = for_route(&body, "/v1/chat/completions");
                assert_eq!(kind(&first), "text");
                assert!(first.contains("custom context"));
                assert!(first.contains("engine_extra"));
                assert_eq!(from_value(&body), first);

                let typed: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
                assert_eq!(
                    typed.extract_text_for_program_scheduling(),
                    if include_known_role { "user:hello" } else { "" }
                );
                let mut changed = body.clone();
                changed["messages"]
                    .as_array_mut()
                    .unwrap()
                    .last_mut()
                    .unwrap()["content"] = json!("different context");
                assert_ne!(first, for_route(&changed, "/v1/chat/completions"));
                let mut continued = body;
                continued["messages"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"role":"custom_role", "content":"next turn"}));
                assert!(for_route(&continued, "/v1/chat/completions").starts_with(&first));
            }
        }

        #[test]
        fn structured_responses_inputs_keep_content_affinity() {
            let content = "reusable context ".repeat(64);
            for input in [
                json!({"type":"message", "role":"user", "content":[{"type":"input_text", "text":content}]}),
                json!({"role":"user", "content":[{"type":"input_text", "text":content}]}),
                json!({"type":"message", "id":"msg-1", "role":"user", "content":[{"type":"input_text", "text":content}]}),
                json!({"type":"function_call_output", "call_id":"call-1", "output":content}),
            ] {
                let body = json!({"input":[input], "temperature":0.1});
                let first = for_route(&body, "/v1/responses");
                assert_eq!(kind(&first), "text");
                assert!(first.contains(&content));
                assert_eq!(from_value(&body), first);

                let mut changed_options = body.clone();
                changed_options["temperature"] = json!(0.9);
                changed_options["max_output_tokens"] = json!(7);
                assert_eq!(for_route(&changed_options, "/v1/responses"), first);
                let mut continued = body;
                continued["input"].as_array_mut().unwrap().push(json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"ok"}]}));
                let next = for_route(&continued, "/v1/responses");
                assert!(affinity(&first, &next) > 0.8);
                assert_ne!(
                    first,
                    for_route(
                        &json!({"input":[{"role":"user", "content":"unrelated"}]}),
                        "/v1/responses"
                    )
                );
            }
        }

        #[test]
        fn session_has_priority_for_chat_and_completions() {
            let session_chat = json!({"messages": [{"role": "user", "content": "hello"}], "session_params": {"session_id": "sess-1"}});
            let session_completion =
                json!({"prompt": [42], "session_params": {"session_id": "sess-1"}});
            let chat: ChatCompletionRequest = serde_json::from_value(session_chat.clone()).unwrap();
            let completion: super::super::CompletionRequest =
                serde_json::from_value(session_completion.clone()).unwrap();
            assert_eq!(
                chat.extract_cache_routing_key(),
                completion.extract_cache_routing_key()
            );
            assert_eq!(from_value(&session_chat), from_value(&session_completion));
            assert_eq!(chat.extract_cache_routing_key(), from_value(&session_chat));
        }

        #[test]
        fn route_preserves_typed_field_precedence() {
            let generate = json!({"text": "native text", "prompt": "other prompt"});
            let typed: GenerateRequest = serde_json::from_value(generate.clone()).unwrap();
            assert_eq!(from_value(&generate), typed.extract_cache_routing_key());
            assert_eq!(
                typed.extract_cache_routing_key(),
                for_route(&generate, "/generate")
            );
            let completion = json!({"prompt": [1,2,3], "text": "extension"});
            let typed: CompletionRequest = serde_json::from_value(completion.clone()).unwrap();
            assert_eq!(
                typed.extract_cache_routing_key(),
                for_route(&completion, "/v1/completions")
            );
            let chat =
                json!({"messages": [{"role": "user", "content": "hello"}], "prompt": "extension"});
            let typed: ChatCompletionRequest = serde_json::from_value(chat.clone()).unwrap();
            assert_eq!(
                typed.extract_cache_routing_key(),
                for_route(&chat, "/v1/chat/completions")
            );
        }

        #[test]
        fn batches_use_first_prompt_and_unicode_counts_characters() {
            assert_eq!(
                prompt(&PromptInput::IntBatch(vec![vec![1, 2], vec![3]])),
                tokens(&[1, 2])
            );
            assert_eq!(
                prompt(&PromptInput::StringArray(vec![
                    "hello".into(),
                    "world".into()
                ])),
                text("hello")
            );
            let key = text("界甲");
            assert_eq!(key.chars().count(), TEXT.len() + 2);
            assert_eq!(key.len(), TEXT.len() + 6);
            let other = text("界乙");
            assert_ne!(key, other);
            assert_eq!(affinity(&key, &other), 0.5);
            assert_eq!(affinity(&text("hello"), &text("world")), 0.0);
            assert_ne!(tokens(&[-1]), tokens(&[i32::MAX]));
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn responses_sampling_reserves_one_token_after_applying_both_limits() {
        let mut request: ResponsesRequest =
            serde_json::from_value(serde_json::json!({"input": "hello"})).unwrap();
        for (requested, available, expected) in [
            (None, 32, 31),
            (Some(8), 32, 7),
            (Some(64), 32, 31),
            (Some(1), 32, 0),
            (None, 0, 0),
        ] {
            request.max_output_tokens = requested;
            let params = request.to_sampling_params(available, None);
            assert_eq!(
                params["max_new_tokens"], expected,
                "{requested:?}, {available}"
            );
        }
    }

    #[test]
    fn responses_sampling_fills_unset_options_without_overriding_the_request() {
        use serde_json::json;

        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "hello", "temperature": 0.0, "top_k": 4,
            "stop": ["END", "STOP"], "max_output_tokens": 16
        }))
        .unwrap();
        let defaults = serde_json::from_value(json!({
            "temperature": 0.5, "top_p": 0.75, "top_k": 12,
            "stop": "default", "max_new_tokens": 400, "seed": 42
        }))
        .unwrap();
        let params = request.to_sampling_params(32, Some(defaults));
        assert_eq!(params["temperature"], 0.0);
        assert_eq!(params["top_p"], 0.75);
        assert_eq!(params["top_k"], 4);
        assert_eq!(params["stop"], json!(["END", "STOP"]));
        assert_eq!(params["max_new_tokens"], 15);
        assert_eq!(params["seed"], 42);
    }

    #[test]
    fn responses_routing_skips_empty_items_and_preserves_content_order() {
        let request: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "input": [
                {"type":"message", "id":"m1", "role":"user", "content":[
                    {"type":"output_text", "text":"find", "annotations":[]},
                    {"type":"output_text", "text":"北京", "annotations":[]}
                ]},
                {"type":"reasoning", "id":"r1", "summary":[], "content":[]},
                {"type":"message", "id":"m2", "role":"assistant", "content":[]},
                {"type":"reasoning", "id":"r2", "summary":["ignore"], "content":[
                    {"type":"reasoning_text", "text":"lookup"},
                    {"type":"reasoning_text", "text":"weather"}
                ]},
                {"type":"function_tool_call", "id":"c1", "name":"weather",
                 "arguments":r#"{"city":"北京"}"#, "output":"sunny"}
            ]
        }))
        .unwrap();
        assert_eq!(
            request.extract_text_for_routing(),
            r#"find 北京 lookup weather {"city":"北京"}"#
        );
    }

    #[test]
    fn responses_output_keeps_request_identity_and_tool_policy() {
        use serde_json::json;

        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "run", "request_id": "resp_42", "parallel_tool_calls": false,
            "tool_choice": "required", "tools": [{"type": "code_interpreter"}]
        }))
        .unwrap();
        let mut response = ResponsesResponse::from_request(
            &request,
            &HashMap::new(),
            "model-a".into(),
            123,
            vec![],
            ResponseStatus::Queued,
            None,
        );
        assert!(response.is_queued());
        assert!(!response
            .to_response_format()
            .as_object()
            .unwrap()
            .contains_key("usage"));

        response.add_output(ResponseOutputItem::new_function_tool_call(
            "call_1".into(),
            "run".into(),
            "{}".into(),
            None,
            "completed".into(),
        ));
        response.set_status(ResponseStatus::Completed);
        response.set_usage(UsageInfo::new_with_cached(12, 5, Some(2), 8));
        assert_eq!(
            response.to_response_format(),
            json!({
                "id": "resp_42", "object": "response", "created_at": 123,
                "model": "model-a", "parallel_tool_calls": false, "tool_choice": "required",
                "tools": [{"type": "code_interpreter"}], "status": "completed",
                "output": [{"type":"function_tool_call", "id":"call_1", "name":"run",
                            "arguments":"{}", "status":"completed"}],
                "usage": {
                    "input_tokens":12, "output_tokens":5, "total_tokens":17,
                    "input_tokens_details":{"cached_tokens":8},
                    "output_tokens_details":{"reasoning_tokens":2}
                }
            })
        );
    }

    #[test]
    fn responses_serialize_reasoning_before_text_and_omit_unknown_usage_details() {
        use serde_json::json;

        let mut response = ResponsesResponse::new(
            "resp_1".into(),
            "model-a".into(),
            ResponseStatus::InProgress,
        );
        response.add_output(ResponseOutputItem::new_reasoning(
            "r1".into(),
            vec![],
            vec![ResponseReasoningContent::new_reasoning_text("plan".into())],
            None,
        ));
        response.add_output(ResponseOutputItem::new_message(
            "m1".into(),
            "assistant".into(),
            vec![ResponseContentPart::new_text("done".into(), vec![], None)],
            "completed".into(),
        ));
        response.set_usage(UsageInfo::new(8, 4, None));
        response.set_status(ResponseStatus::Completed);
        let body = response.to_response_format();
        assert_eq!(
            body["output"],
            json!([
                {"type":"reasoning", "id":"r1", "content":[{"type":"reasoning_text", "text":"plan"}]},
                {"type":"message", "id":"m1", "role":"assistant", "status":"completed",
                 "content":[{"type":"output_text", "text":"done"}]}
            ])
        );
        assert_eq!(
            body["usage"],
            json!({"input_tokens":8, "output_tokens":4, "total_tokens":12})
        );
    }

    #[test]
    fn settlement_observes_usage_only_when_the_wire_reports_it() {
        for (stream, include_usage, expected) in [
            (false, None, true),
            (true, None, false),
            (true, Some(false), false),
            (true, Some(true), true),
        ] {
            let mut body = serde_json::json!({
                "model": "model-a", "prompt": [1, 2],
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream
            });
            if let Some(include_usage) = include_usage {
                body["stream_options"] = serde_json::json!({"include_usage": include_usage});
            }
            let chat: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
            let completion: CompletionRequest = serde_json::from_value(body).unwrap();
            assert_eq!(chat.settlement_reports_usage(), expected);
            assert_eq!(completion.settlement_reports_usage(), expected);
        }
    }

    /// Both request representations must implement the same Engine contract.
    fn assert_exact_count(body: serde_json::Value, expected: Option<usize>) {
        let typed: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(typed.exact_input_token_count(), expected, "typed: {body}");
        assert_eq!(
            crate::backend::token_count::exact_prompt_tokens_from_json(Some(&body)),
            expected,
            "transparent: {body}"
        );
    }

    #[test]
    fn token_id_prompt_count_applies_engine_truncation() {
        for (limit, expected) in [
            (serde_json::json!(2), Some(2)),
            (serde_json::json!(8), Some(4)),
            (serde_json::json!(0), Some(4)),
            (serde_json::json!(null), Some(4)),
            (serde_json::json!("2"), None),
            (serde_json::json!(-1), None),
        ] {
            assert_exact_count(
                serde_json::json!({
                    "prompt": [1, 2, 3, 4], "add_special_tokens": false,
                    "truncate_prompt_tokens": limit
                }),
                expected,
            );
        }
    }

    #[test]
    fn token_id_prompt_is_exact_only_when_special_tokens_are_disabled() {
        let base = serde_json::json!({"model": "model-a", "prompt": [11, 12, 13, 14]});
        assert_exact_count(base.clone(), None);
        for (prompt, expected) in [
            (serde_json::json!([11, 12, 13, 14]), Some(4)),
            (serde_json::json!("hello"), None),
            (serde_json::json!([[1, 2], [3, 4, 5]]), None),
            (serde_json::json!([]), None),
        ] {
            let mut body = base.clone();
            body["prompt"] = prompt;
            body["add_special_tokens"] = serde_json::json!(true);
            assert_exact_count(body.clone(), None);
            body["add_special_tokens"] = serde_json::json!(false);
            assert_exact_count(body, expected);
        }
    }

    #[test]
    fn program_identity_payload_excludes_generation_content() {
        let other = serde_json::from_value::<serde_json::Map<String, Value>>(serde_json::json!({
            "vllm_xargs": {"agentic_context": {"program_id": "program-a"}},
            "agent_hint": {"session_id": "session-a"},
            "prompt": "must-not-be-copied",
            "messages": ["must-not-be-copied"]
        }))
        .unwrap();
        let payload = program_identity_payload(Some(&other), Some("user-a")).unwrap();
        assert_eq!(payload.as_object().unwrap().len(), 3);
        assert!(payload.get("vllm_xargs").is_some());
        assert!(payload.get("agent_hint").is_some());
        assert_eq!(payload.get("user").unwrap(), "user-a");
        assert!(payload.get("prompt").is_none());
        assert!(payload.get("messages").is_none());
    }

    #[test]
    fn affinity_identity_borrows_typed_session_params() {
        // session_params never reaches the passthrough map; only the
        // borrowed affinity fields carry it.
        let mut chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "session_params": {"session_id": "typed-session"}
        }))
        .unwrap();
        assert!(chat.extract_program_identity_payload().is_none());
        chat.other.insert(
            "session_params".into(),
            serde_json::json!({"session_id":"shadow"}),
        );
        let fields = chat.affinity_identity();
        assert!(std::ptr::eq(
            fields.session_params.unwrap(),
            chat.session_params.as_ref().unwrap()
        ));
        let identity = crate::request_identity::resolve_affinity_identity(None, fields)
            .unwrap()
            .unwrap();
        assert_eq!(identity.program_id, "typed-session");

        let completion: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": "hi",
            "session_params": {"session_id": "typed-session"}
        }))
        .unwrap();
        assert!(completion.extract_program_identity_payload().is_none());
        let fields = completion.affinity_identity();
        assert!(std::ptr::eq(
            fields.session_params.unwrap(),
            completion.session_params.as_ref().unwrap()
        ));
        let identity = crate::request_identity::resolve_affinity_identity(None, fields)
            .unwrap()
            .unwrap();
        assert_eq!(identity.program_id, "typed-session");

        let generate: GenerateRequest = serde_json::from_value(serde_json::json!({
            "text": "hi",
            "session_params": {"session_id": "typed-session"}
        }))
        .unwrap();
        let fields = generate.affinity_identity();
        assert!(std::ptr::eq(
            fields.session_params.unwrap(),
            generate.session_params.as_ref().unwrap()
        ));
        let identity = crate::request_identity::resolve_affinity_identity(None, fields)
            .unwrap()
            .unwrap();
        assert_eq!(identity.program_id, "typed-session");
    }

    #[test]
    fn cache_identity_reads_passthrough_fields() {
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "lora_name": "adapter",
            "cache_salt": "tenant"
        }))
        .unwrap();
        assert_eq!(chat.cache_identity(), (Some("adapter"), Some("tenant")));

        // Empty strings are ignored, matching the prepared-path behavior.
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "lora_name": "",
            "cache_salt": ""
        }))
        .unwrap();
        assert_eq!(chat.cache_identity(), (None, None));

        let generate: GenerateRequest =
            serde_json::from_value(serde_json::json!({"text": "hi"})).unwrap();
        assert_eq!(generate.cache_identity(), (None, None));
    }
    use serde_json;

    // ==================================================================
    // =  InferenceGenerateRequest (/inference/v1/generate) TESTS       =
    // ==================================================================

    #[test]
    fn test_inference_generate_routing_key_from_token_ids() {
        let body = serde_json::json!({
            "token_ids": [151644, 8948, 198, 2610],
            "sampling_params": {"max_tokens": 4096, "seed": 42, "logprobs": 1}
        });
        let req: InferenceGenerateRequest = serde_json::from_value(body).unwrap();
        assert_eq!(req.extract_text_for_routing(), "151644 8948 198 2610");
    }

    #[test]
    fn test_inference_generate_lossless_passthrough() {
        let body = serde_json::json!({
            "token_ids": [1, 2, 3],
            "model": "qwen3-30b",
            "sampling_params": {
                "max_tokens": 4096,
                "seed": 42,
                "logprobs": 1,
                "temperature": 1.0
            }
        });
        let req: InferenceGenerateRequest = serde_json::from_value(body).unwrap();
        let forwarded: serde_json::Value = serde_json::to_value(&req).unwrap();

        assert_eq!(forwarded["token_ids"], serde_json::json!([1, 2, 3]));
        assert_eq!(forwarded["sampling_params"]["max_tokens"], 4096);
        assert_eq!(forwarded["sampling_params"]["seed"], 42);
        assert_eq!(forwarded["sampling_params"]["logprobs"], 1);
        assert_eq!(forwarded["sampling_params"]["temperature"], 1.0);
        assert_eq!(forwarded["model"], "qwen3-30b");
    }

    #[test]
    fn test_inference_generate_same_tokens_same_key_regardless_of_sampling() {
        let make = |seed: i64| -> InferenceGenerateRequest {
            serde_json::from_value(serde_json::json!({
                "token_ids": [151644, 8948, 198],
                "sampling_params": {"seed": seed}
            }))
            .unwrap()
        };
        assert_eq!(
            make(1).extract_text_for_routing(),
            make(2).extract_text_for_routing()
        );
    }

    #[test]
    fn test_inference_generate_is_stream() {
        let non_stream: InferenceGenerateRequest =
            serde_json::from_value(serde_json::json!({"token_ids": [1]})).unwrap();
        assert!(!non_stream.is_stream());

        let stream: InferenceGenerateRequest =
            serde_json::from_value(serde_json::json!({"token_ids": [1], "stream": true})).unwrap();
        assert!(stream.is_stream());
    }

    #[test]
    fn test_inference_generate_get_model() {
        let with_model: InferenceGenerateRequest =
            serde_json::from_value(serde_json::json!({"token_ids": [1], "model": "m"})).unwrap();
        assert_eq!(with_model.get_model(), Some("m"));

        let without: InferenceGenerateRequest =
            serde_json::from_value(serde_json::json!({"token_ids": [1]})).unwrap();
        assert_eq!(without.get_model(), None);
    }

    // ==================================================================
    // =            RERANK REQUEST TESTS                                =
    // ==================================================================

    #[test]
    fn test_rerank_request_serialization() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
            model: "test-model".to_string(),
            top_k: Some(5),
            return_documents: true,
            rid: Some(StringOrArray::String("req-123".to_string())),
            user: Some("user-456".to_string()),
        };

        let serialized = serde_json::to_string(&request).unwrap();
        let deserialized: RerankRequest = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.query, request.query);
        assert_eq!(deserialized.documents, request.documents);
        assert_eq!(deserialized.model, request.model);
        assert_eq!(deserialized.top_k, request.top_k);
        assert_eq!(deserialized.return_documents, request.return_documents);
        assert_eq!(deserialized.rid, request.rid);
        assert_eq!(deserialized.user, request.user);
    }

    #[test]
    fn test_rerank_request_deserialization_with_defaults() {
        let json = r#"{
            "query": "test query",
            "documents": ["doc1", "doc2"]
        }"#;

        let request: RerankRequest = serde_json::from_str(json).unwrap();

        assert_eq!(request.query, "test query");
        assert_eq!(request.documents, vec!["doc1", "doc2"]);
        assert_eq!(request.model, default_model_name());
        assert_eq!(request.top_k, None);
        assert!(request.return_documents);
        assert_eq!(request.rid, None);
        assert_eq!(request.user, None);
    }

    #[test]
    fn test_rerank_request_validation_success() {
        let request = RerankRequest {
            query: "valid query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
            model: "test-model".to_string(),
            top_k: Some(2),
            return_documents: true,
            rid: None,
            user: None,
        };

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_rerank_request_validation_empty_query() {
        let request = RerankRequest {
            query: "".to_string(),
            documents: vec!["doc1".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        let result = request.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Query cannot be empty");
    }

    #[test]
    fn test_rerank_request_validation_whitespace_query() {
        let request = RerankRequest {
            query: "   ".to_string(),
            documents: vec!["doc1".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        let result = request.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Query cannot be empty");
    }

    #[test]
    fn test_rerank_request_validation_empty_documents() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec![],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        let result = request.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Documents list cannot be empty");
    }

    #[test]
    fn test_rerank_request_validation_top_k_zero() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
            model: "test-model".to_string(),
            top_k: Some(0),
            return_documents: true,
            rid: None,
            user: None,
        };

        let result = request.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "top_k must be greater than 0");
    }

    #[test]
    fn test_rerank_request_validation_top_k_greater_than_docs() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
            model: "test-model".to_string(),
            top_k: Some(5),
            return_documents: true,
            rid: None,
            user: None,
        };

        // This should pass but log a warning
        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_rerank_request_effective_top_k() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string(), "doc3".to_string()],
            model: "test-model".to_string(),
            top_k: Some(2),
            return_documents: true,
            rid: None,
            user: None,
        };

        assert_eq!(request.effective_top_k(), 2);
    }

    #[test]
    fn test_rerank_request_effective_top_k_none() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string(), "doc3".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        assert_eq!(request.effective_top_k(), 3);
    }

    // ==================================================================
    // =            RERANK RESPONSE TESTS                               =
    // ==================================================================

    #[test]
    fn test_rerank_response_creation() {
        let results = vec![
            RerankResult {
                score: 0.8,
                document: Some("doc1".to_string()),
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.6,
                document: Some("doc2".to_string()),
                index: 1,
                meta_info: None,
            },
        ];

        let response = RerankResponse::new(
            results.clone(),
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        assert_eq!(response.results.len(), 2);
        assert_eq!(response.model, "test-model");
        assert_eq!(
            response.id,
            Some(StringOrArray::String("req-123".to_string()))
        );
        assert_eq!(response.object, "rerank");
        assert!(response.created > 0);
    }

    #[test]
    fn test_rerank_response_serialization() {
        let results = vec![RerankResult {
            score: 0.8,
            document: Some("doc1".to_string()),
            index: 0,
            meta_info: None,
        }];

        let response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        let serialized = serde_json::to_string(&response).unwrap();
        let deserialized: RerankResponse = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.results.len(), response.results.len());
        assert_eq!(deserialized.model, response.model);
        assert_eq!(deserialized.id, response.id);
        assert_eq!(deserialized.object, response.object);
    }

    #[test]
    fn test_rerank_response_sort_by_score() {
        let results = vec![
            RerankResult {
                score: 0.6,
                document: Some("doc2".to_string()),
                index: 1,
                meta_info: None,
            },
            RerankResult {
                score: 0.8,
                document: Some("doc1".to_string()),
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.4,
                document: Some("doc3".to_string()),
                index: 2,
                meta_info: None,
            },
        ];

        let mut response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        response.sort_by_score();

        assert_eq!(response.results[0].score, 0.8);
        assert_eq!(response.results[0].index, 0);
        assert_eq!(response.results[1].score, 0.6);
        assert_eq!(response.results[1].index, 1);
        assert_eq!(response.results[2].score, 0.4);
        assert_eq!(response.results[2].index, 2);
    }

    #[test]
    fn test_rerank_response_apply_top_k() {
        let results = vec![
            RerankResult {
                score: 0.8,
                document: Some("doc1".to_string()),
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.6,
                document: Some("doc2".to_string()),
                index: 1,
                meta_info: None,
            },
            RerankResult {
                score: 0.4,
                document: Some("doc3".to_string()),
                index: 2,
                meta_info: None,
            },
        ];

        let mut response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        response.apply_top_k(2);

        assert_eq!(response.results.len(), 2);
        assert_eq!(response.results[0].score, 0.8);
        assert_eq!(response.results[1].score, 0.6);
    }

    #[test]
    fn test_rerank_response_apply_top_k_larger_than_results() {
        let results = vec![RerankResult {
            score: 0.8,
            document: Some("doc1".to_string()),
            index: 0,
            meta_info: None,
        }];

        let mut response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        response.apply_top_k(5);

        assert_eq!(response.results.len(), 1);
    }

    #[test]
    fn test_rerank_response_drop_documents() {
        let results = vec![RerankResult {
            score: 0.8,
            document: Some("doc1".to_string()),
            index: 0,
            meta_info: None,
        }];
        let mut response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        response.drop_documents();

        assert_eq!(response.results[0].document, None);
    }

    // ==================================================================
    // =            RERANK RESULT TESTS                                 =
    // ==================================================================

    #[test]
    fn test_rerank_result_serialization() {
        let result = RerankResult {
            score: 0.85,
            document: Some("test document".to_string()),
            index: 42,
            meta_info: Some(HashMap::from([
                ("confidence".to_string(), Value::String("high".to_string())),
                (
                    "processing_time".to_string(),
                    Value::Number(serde_json::Number::from(150)),
                ),
            ])),
        };

        let serialized = serde_json::to_string(&result).unwrap();
        let deserialized: RerankResult = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.score, result.score);
        assert_eq!(deserialized.document, result.document);
        assert_eq!(deserialized.index, result.index);
        assert_eq!(deserialized.meta_info, result.meta_info);
    }

    #[test]
    fn test_rerank_result_serialization_without_document() {
        let result = RerankResult {
            score: 0.85,
            document: None,
            index: 42,
            meta_info: None,
        };

        let serialized = serde_json::to_string(&result).unwrap();
        let deserialized: RerankResult = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.score, result.score);
        assert_eq!(deserialized.document, result.document);
        assert_eq!(deserialized.index, result.index);
        assert_eq!(deserialized.meta_info, result.meta_info);
    }

    // ==================================================================
    // =            V1 COMPATIBILITY TESTS                              =
    // ==================================================================

    #[test]
    fn test_v1_rerank_req_input_serialization() {
        let v1_input = V1RerankReqInput {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
        };

        let serialized = serde_json::to_string(&v1_input).unwrap();
        let deserialized: V1RerankReqInput = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.query, v1_input.query);
        assert_eq!(deserialized.documents, v1_input.documents);
    }

    #[test]
    fn test_v1_to_rerank_request_conversion() {
        let v1_input = V1RerankReqInput {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
        };

        let request: RerankRequest = v1_input.into();

        assert_eq!(request.query, "test query");
        assert_eq!(request.documents, vec!["doc1", "doc2"]);
        assert_eq!(request.model, default_model_name());
        assert_eq!(request.top_k, None);
        assert!(request.return_documents);
        assert_eq!(request.rid, None);
        assert_eq!(request.user, None);
    }

    // ==================================================================
    // =            GENERATION REQUEST TRAIT TESTS                      =
    // ==================================================================

    #[test]
    fn test_rerank_request_generation_request_trait() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        assert_eq!(request.get_model(), Some("test-model"));
        assert!(!request.is_stream());
        assert_eq!(request.extract_text_for_routing(), "test query");
    }

    // ==================================================================
    // =            EDGE CASES AND STRESS TESTS                         =
    // ==================================================================

    #[test]
    fn test_rerank_request_very_long_query() {
        let long_query = "a".repeat(100000);
        let request = RerankRequest {
            query: long_query,
            documents: vec!["doc1".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: None,
            user: None,
        };

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_rerank_request_many_documents() {
        let documents: Vec<String> = (0..1000).map(|i| format!("doc{}", i)).collect();
        let request = RerankRequest {
            query: "test query".to_string(),
            documents,
            model: "test-model".to_string(),
            top_k: Some(100),
            return_documents: true,
            rid: None,
            user: None,
        };

        assert!(request.validate().is_ok());
        assert_eq!(request.effective_top_k(), 100);
    }

    #[test]
    fn test_rerank_request_special_characters() {
        let request = RerankRequest {
            query: "query with émojis 🚀 and unicode: 测试".to_string(),
            documents: vec![
                "doc with émojis 🎉".to_string(),
                "doc with unicode: 测试".to_string(),
            ],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: Some(StringOrArray::String("req-🚀-123".to_string())),
            user: Some("user-🎉-456".to_string()),
        };

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_rerank_request_rid_array() {
        let request = RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string()],
            model: "test-model".to_string(),
            top_k: None,
            return_documents: true,
            rid: Some(StringOrArray::Array(vec![
                "req1".to_string(),
                "req2".to_string(),
            ])),
            user: None,
        };

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_rerank_response_with_usage_info() {
        let results = vec![RerankResult {
            score: 0.8,
            document: Some("doc1".to_string()),
            index: 0,
            meta_info: None,
        }];

        let mut response = RerankResponse::new(
            results,
            "test-model".to_string(),
            Some(StringOrArray::String("req-123".to_string())),
        );

        response.usage = Some(UsageInfo {
            prompt_tokens: 100,
            completion_tokens: 50,
            total_tokens: 150,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        });

        let serialized = serde_json::to_string(&response).unwrap();
        let deserialized: RerankResponse = serde_json::from_str(&serialized).unwrap();

        assert!(deserialized.usage.is_some());
        let usage = deserialized.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
    }

    // ==================================================================
    // =            INTEGRATION TESTS                                   =
    // ==================================================================

    #[test]
    fn test_full_rerank_workflow() {
        // Create request
        let request = RerankRequest {
            query: "machine learning".to_string(),
            documents: vec![
                "Introduction to machine learning algorithms".to_string(),
                "Deep learning for computer vision".to_string(),
                "Natural language processing basics".to_string(),
                "Statistics and probability theory".to_string(),
            ],
            model: "rerank-model".to_string(),
            top_k: Some(2),
            return_documents: true,
            rid: Some(StringOrArray::String("req-123".to_string())),
            user: Some("user-456".to_string()),
        };

        // Validate request
        assert!(request.validate().is_ok());

        // Simulate reranking results (in real scenario, this would come from the model)
        let results = vec![
            RerankResult {
                score: 0.95,
                document: Some("Introduction to machine learning algorithms".to_string()),
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.87,
                document: Some("Deep learning for computer vision".to_string()),
                index: 1,
                meta_info: None,
            },
            RerankResult {
                score: 0.72,
                document: Some("Natural language processing basics".to_string()),
                index: 2,
                meta_info: None,
            },
            RerankResult {
                score: 0.45,
                document: Some("Statistics and probability theory".to_string()),
                index: 3,
                meta_info: None,
            },
        ];

        // Create response
        let mut response = RerankResponse::new(results, request.model.clone(), request.rid.clone());

        // Sort by score
        response.sort_by_score();

        // Apply top_k
        response.apply_top_k(request.effective_top_k());

        // Verify results
        assert_eq!(response.results.len(), 2);
        assert_eq!(response.results[0].score, 0.95);
        assert_eq!(response.results[0].index, 0);
        assert_eq!(response.results[1].score, 0.87);
        assert_eq!(response.results[1].index, 1);
        assert_eq!(response.model, "rerank-model");

        // Serialize and deserialize
        let serialized = serde_json::to_string(&response).unwrap();
        let deserialized: RerankResponse = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.results.len(), 2);
        assert_eq!(deserialized.model, response.model);
    }

    // ==================================================================
    // =            EMBEDDINGS REQUEST TESTS                             =
    // ==================================================================

    #[test]
    fn test_embedding_request_serialization_string_input() {
        let req = EmbeddingRequest {
            model: Some("test-emb".to_string()),
            input: serde_json::Value::String("hello".to_string()),
            encoding_format: Some("float".to_string()),
            user: Some("user-1".to_string()),
            dimensions: Some(128),
            rid: Some("rid-123".to_string()),
        };

        let serialized = serde_json::to_string(&req).unwrap();
        let deserialized: EmbeddingRequest = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.model, req.model);
        assert_eq!(deserialized.input, req.input);
        assert_eq!(deserialized.encoding_format, req.encoding_format);
        assert_eq!(deserialized.user, req.user);
        assert_eq!(deserialized.dimensions, req.dimensions);
        assert_eq!(deserialized.rid, req.rid);
    }

    #[test]
    fn test_embedding_request_serialization_array_input() {
        let req = EmbeddingRequest {
            model: Some("test-emb".to_string()),
            input: serde_json::json!(["a", "b", "c"]),
            encoding_format: None,
            user: None,
            dimensions: None,
            rid: None,
        };

        let serialized = serde_json::to_string(&req).unwrap();
        let de: EmbeddingRequest = serde_json::from_str(&serialized).unwrap();
        assert_eq!(de.model, req.model);
        assert_eq!(de.input, req.input);
    }

    #[test]
    fn test_embedding_generation_request_trait_string() {
        let req = EmbeddingRequest {
            model: Some("emb-model".to_string()),
            input: serde_json::Value::String("hello".to_string()),
            encoding_format: None,
            user: None,
            dimensions: None,
            rid: None,
        };
        assert!(!req.is_stream());
        assert_eq!(req.get_model(), Some("emb-model"));
        assert_eq!(req.extract_text_for_routing(), "hello");
    }

    #[test]
    fn test_embedding_generation_request_trait_array() {
        let req = EmbeddingRequest {
            model: Some("emb-model".to_string()),
            input: serde_json::json!(["hello", "world"]),
            encoding_format: None,
            user: None,
            dimensions: None,
            rid: None,
        };
        assert_eq!(req.extract_text_for_routing(), "hello world");
    }

    #[test]
    fn test_embedding_generation_request_trait_non_text() {
        let req = EmbeddingRequest {
            model: Some("emb-model".to_string()),
            input: serde_json::json!({"tokens": [1, 2, 3]}),
            encoding_format: None,
            user: None,
            dimensions: None,
            rid: None,
        };
        assert_eq!(req.extract_text_for_routing(), "");
    }

    #[test]
    fn test_embedding_generation_request_trait_mixed_array_ignores_nested() {
        let req = EmbeddingRequest {
            model: Some("emb-model".to_string()),
            input: serde_json::json!(["a", ["b", "c"], 123, {"k": "v"}]),
            encoding_format: None,
            user: None,
            dimensions: None,
            rid: None,
        };
        // Only top-level string elements are extracted
        assert_eq!(req.extract_text_for_routing(), "a");
    }

    // ==================================================================
    // =            OPTIONAL MODEL FIELD TESTS                           =
    // ==================================================================

    #[test]
    fn test_chat_completion_request_without_model() {
        let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(request.model.is_none());
        assert_eq!(request.get_model(), None);
    }

    #[test]
    fn test_chat_completion_request_with_model() {
        let json = r#"{
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.model.as_deref(), Some("gpt-4"));
        assert_eq!(request.get_model(), Some("gpt-4"));
    }

    #[test]
    fn test_chat_completion_request_with_null_model() {
        let json = r#"{
            "model": null,
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(request.model.is_none());
        assert_eq!(request.get_model(), None);
    }

    #[test]
    fn test_chat_completion_request_without_model_roundtrip() {
        let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&request).unwrap();
        // model should not appear in serialized output when None
        assert!(!serialized.contains("\"model\""));

        let roundtrip: ChatCompletionRequest = serde_json::from_str(&serialized).unwrap();
        assert!(roundtrip.model.is_none());
    }

    #[test]
    fn test_chat_completion_request_without_model_validates() {
        use crate::protocols::validation::ValidatableRequest;

        let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(request.model.is_none());
        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_completion_request_without_model() {
        let json = r#"{
            "prompt": "Hello, world!"
        }"#;

        let request: CompletionRequest = serde_json::from_str(json).unwrap();
        assert!(request.model.is_none());
        assert_eq!(request.get_model(), None);
    }

    #[test]
    fn test_completion_request_with_model() {
        let json = r#"{
            "model": "text-davinci-003",
            "prompt": "Hello, world!"
        }"#;

        let request: CompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.model.as_deref(), Some("text-davinci-003"));
        assert_eq!(request.get_model(), Some("text-davinci-003"));
    }

    #[test]
    fn test_completion_request_without_model_roundtrip() {
        let json = r#"{
            "prompt": "Hello, world!"
        }"#;

        let request: CompletionRequest = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&request).unwrap();
        assert!(!serialized.contains("\"model\""));

        let roundtrip: CompletionRequest = serde_json::from_str(&serialized).unwrap();
        assert!(roundtrip.model.is_none());
    }

    #[test]
    fn test_embedding_request_without_model() {
        let json = r#"{
            "input": "Hello, world!"
        }"#;

        let request: EmbeddingRequest = serde_json::from_str(json).unwrap();
        assert!(request.model.is_none());
        assert_eq!(request.get_model(), None);
    }

    #[test]
    fn test_embedding_request_with_model() {
        let json = r#"{
            "model": "text-embedding-ada-002",
            "input": "Hello, world!"
        }"#;

        let request: EmbeddingRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.model.as_deref(), Some("text-embedding-ada-002"));
        assert_eq!(request.get_model(), Some("text-embedding-ada-002"));
    }

    #[test]
    fn test_embedding_request_without_model_roundtrip() {
        let json = r#"{
            "input": "Hello, world!"
        }"#;

        let request: EmbeddingRequest = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&request).unwrap();
        assert!(!serialized.contains("\"model\""));

        let roundtrip: EmbeddingRequest = serde_json::from_str(&serialized).unwrap();
        assert!(roundtrip.model.is_none());
    }

    // ==================================================================
    // =            STRUCTURED OUTPUTS PARAMS TESTS                      =
    // ==================================================================

    #[test]
    fn test_structured_outputs_params_default() {
        let params = StructuredOutputsParams::default();

        assert!(params.json.is_none());
        assert!(params.regex.is_none());
        assert!(params.choice.is_none());
        assert!(params.grammar.is_none());
        assert!(params.json_object.is_none());
        assert!(params.structural_tag.is_none());
        assert!(params.disable_fallback.is_none());
        assert!(params.disable_any_whitespace.is_none());
        assert!(params.disable_additional_properties.is_none());
        assert!(params.whitespace_pattern.is_none());
    }

    /// Regression test for #186: `response_format.json_schema.schema` must be forwarded to
    /// the worker with its properties in the same order the client sent them.
    ///
    /// `schema` is a `serde_json::Value`, whose `Object` variant sorts keys alphabetically
    /// unless the `preserve_order` crate feature is enabled (Cargo.toml). Some backends use the
    /// property order in the schema to decide the generation order for structured output, so
    /// reordering it here silently changes what the model is asked to produce.
    #[test]
    fn test_response_format_json_schema_preserves_property_order() {
        let input = r#"{"type":"json_schema","json_schema":{"name":"x","schema":{"zebra":1,"apple":2,"mango":3}}}"#;

        let rf: ResponseFormat = serde_json::from_str(input).unwrap();
        let ResponseFormat::JsonSchema { json_schema } = &rf else {
            panic!("expected JsonSchema variant");
        };
        let schema_keys: Vec<&String> = json_schema.schema.as_object().unwrap().keys().collect();
        assert_eq!(schema_keys, vec!["zebra", "apple", "mango"]);

        // The round-tripped JSON sent to the worker must preserve the same order.
        assert_eq!(serde_json::to_string(&rf).unwrap(), input);
    }

    /// Regression test for #186: a tool's `function.parameters` JSON Schema must also keep the
    /// client's property order when forwarded to the worker (same root cause as the
    /// `response_format.json_schema` case above).
    #[test]
    fn test_tool_function_parameters_preserves_property_order() {
        let input = r#"{"type":"function","function":{"name":"f","parameters":{"zebra":1,"apple":2,"mango":3}}}"#;

        let tool: Tool = serde_json::from_str(input).unwrap();
        let param_keys: Vec<&String> = tool
            .function
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.as_object())
            .unwrap()
            .keys()
            .collect();
        assert_eq!(param_keys, vec!["zebra", "apple", "mango"]);

        assert_eq!(serde_json::to_string(&tool).unwrap(), input);
    }

    #[test]
    fn test_structured_outputs_params_with_json_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            },
            "required": ["name", "age"]
        });

        let params = StructuredOutputsParams {
            json: Some(schema.clone()),
            ..Default::default()
        };

        assert_eq!(params.json, Some(schema));
        assert!(params.regex.is_none());
    }

    #[test]
    fn test_structured_outputs_params_with_regex() {
        let params = StructuredOutputsParams {
            regex: Some(r"^\d{3}-\d{2}-\d{4}$".to_string()),
            ..Default::default()
        };

        assert!(params.json.is_none());
        assert_eq!(params.regex, Some(r"^\d{3}-\d{2}-\d{4}$".to_string()));
    }

    #[test]
    fn test_structured_outputs_params_with_choice() {
        let choices = vec!["yes".to_string(), "no".to_string(), "maybe".to_string()];

        let params = StructuredOutputsParams {
            choice: Some(choices.clone()),
            ..Default::default()
        };

        assert_eq!(params.choice, Some(choices));
    }

    #[test]
    fn test_structured_outputs_params_with_grammar() {
        let grammar = r#"
            root ::= sentence
            sentence ::= subject " " verb " " object
            subject ::= "I" | "You" | "They"
            verb ::= "eat" | "drink" | "see"
            object ::= "apple" | "water" | "sky"
        "#
        .to_string();

        let params = StructuredOutputsParams {
            grammar: Some(grammar.clone()),
            ..Default::default()
        };

        assert_eq!(params.grammar, Some(grammar));
    }

    #[test]
    fn test_structured_outputs_params_with_json_object_mode() {
        let params = StructuredOutputsParams {
            json_object: Some(true),
            ..Default::default()
        };

        assert_eq!(params.json_object, Some(true));
    }

    #[test]
    fn test_structured_outputs_params_with_structural_tag() {
        let params = StructuredOutputsParams {
            structural_tag: Some("<output>".to_string()),
            ..Default::default()
        };

        assert_eq!(params.structural_tag, Some("<output>".to_string()));
    }

    #[test]
    fn test_structured_outputs_params_with_all_flags() {
        let params = StructuredOutputsParams {
            disable_fallback: Some(true),
            disable_any_whitespace: Some(true),
            disable_additional_properties: Some(false),
            whitespace_pattern: Some(r"\s*".to_string()),
            ..Default::default()
        };

        assert_eq!(params.disable_fallback, Some(true));
        assert_eq!(params.disable_any_whitespace, Some(true));
        assert_eq!(params.disable_additional_properties, Some(false));
        assert_eq!(params.whitespace_pattern, Some(r"\s*".to_string()));
    }

    #[test]
    fn test_structured_outputs_params_serialization_empty() {
        let params = StructuredOutputsParams::default();

        let serialized = serde_json::to_string(&params).unwrap();
        // All fields should be skipped when None
        assert_eq!(serialized, "{}");
    }

    #[test]
    fn test_structured_outputs_params_deserialization_partial() {
        let json = r#"{
            "regex": "^[a-z]+$",
            "disable_fallback": true
        }"#;

        let params: StructuredOutputsParams = serde_json::from_str(json).unwrap();

        assert!(params.json.is_none());
        assert_eq!(params.regex, Some("^[a-z]+$".to_string()));
        assert!(params.choice.is_none());
        assert!(params.grammar.is_none());
        assert!(params.json_object.is_none());
        assert!(params.structural_tag.is_none());
        assert_eq!(params.disable_fallback, Some(true));
        assert!(params.disable_any_whitespace.is_none());
        assert!(params.disable_additional_properties.is_none());
        assert!(params.whitespace_pattern.is_none());
    }

    #[test]
    fn test_structured_outputs_params_complex_json_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "email": {"type": "string", "format": "email"},
                        "age": {"type": "integer", "minimum": 0, "maximum": 150}
                    },
                    "required": ["name", "email"]
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "value": {"type": "number"}
                        }
                    }
                }
            },
            "required": ["user"]
        });

        let params = StructuredOutputsParams {
            json: Some(schema.clone()),
            disable_additional_properties: Some(true),
            ..Default::default()
        };

        let serialized = serde_json::to_string(&params).unwrap();
        let deserialized: StructuredOutputsParams = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.json, Some(schema));
        assert_eq!(deserialized.disable_additional_properties, Some(true));
    }

    #[test]
    fn test_structured_outputs_params_empty_choice_array() {
        let params = StructuredOutputsParams {
            choice: Some(vec![]),
            ..Default::default()
        };

        let serialized = serde_json::to_string(&params).unwrap();
        let deserialized: StructuredOutputsParams = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.choice, Some(vec![]));
    }

    #[test]
    fn test_structured_outputs_params_in_chat_completion_request() {
        let json = r#"{
            "model": "test-model",
            "messages": [{"role": "user", "content": "Generate JSON"}],
            "structured_outputs": {
                "json": {"type": "object"},
                "disable_fallback": true
            }
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();

        assert!(request.structured_outputs.is_some());
        let structured_outputs = request.structured_outputs.unwrap();
        assert!(structured_outputs.json.is_some());
        assert_eq!(structured_outputs.disable_fallback, Some(true));
    }

    #[test]
    fn test_structured_outputs_params_in_chat_completion_request_none() {
        let json = r#"{
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();

        assert!(request.structured_outputs.is_none());
    }

    // ==================================================================
    // =            CHAT MESSAGE DESERIALIZATION TESTS                   =
    // ==================================================================

    #[test]
    fn test_chat_message_assistant_with_reasoning() {
        let json = r#"{
            "role": "assistant",
            "content": "Hello there!",
            "reasoning": "Let me think about how to greet the user..."
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Assistant {
                content, reasoning, ..
            } => {
                assert!(matches!(
                    content.as_ref(),
                    Some(UserMessageContent::Text(text)) if text == "Hello there!"
                ));
                assert_eq!(
                    reasoning.as_ref().unwrap(),
                    "Let me think about how to greet the user..."
                );
            }
            other => panic!(
                "Expected Assistant message but got {:?}",
                std::mem::discriminant(&other)
            ),
        }
    }

    #[test]
    fn test_chat_message_assistant_with_null_content_and_reasoning() {
        let json = r#"{
            "role": "assistant",
            "content": null,
            "reasoning": "Deep thinking in progress..."
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Assistant {
                content, reasoning, ..
            } => {
                assert!(content.is_none());
                assert_eq!(reasoning.as_ref().unwrap(), "Deep thinking in progress...");
            }
            _ => panic!("Expected Assistant message"),
        }
    }

    #[test]
    fn test_chat_message_assistant_with_tool_calls() {
        let json = r#"{
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"location\": \"Boston\"}"
                }
            }]
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Assistant { tool_calls, .. } => {
                let calls = tool_calls.unwrap();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "call_abc123");
                assert_eq!(calls[0].function.name, "get_weather");
            }
            _ => panic!("Expected Assistant message"),
        }
    }

    #[test]
    fn test_chat_message_system() {
        let json = r#"{
            "role": "system",
            "content": "You are a helpful assistant."
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::System {
                content: UserMessageContent::Text(content),
                ..
            } => assert_eq!(content, "You are a helpful assistant."),
            _ => panic!("Expected System message"),
        }
    }

    #[test]
    fn test_chat_message_system_content_blocks_round_trip() {
        let json = serde_json::json!({
            "role": "system",
            "content": [
                {"type": "text", "text": "shared prefix"},
                {"type": "text", "text": "session prefix"}
            ]
        });

        let message: ChatMessage = serde_json::from_value(json.clone()).unwrap();

        assert_eq!(serde_json::to_value(message).unwrap(), json);
    }

    #[test]
    fn test_chat_message_user_multimodal_parts_are_preserved() {
        let json = serde_json::json!({
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AAAA"}},
                {"type": "text", "text": "Return W0_TANGERINE_4931"}
            ]
        });

        let message: ChatMessage = serde_json::from_value(json.clone()).unwrap();

        // Parts pass through verbatim instead of collapsing to empty text (#322).
        assert_eq!(serde_json::to_value(&message).unwrap(), json);

        // Only the text part contributes to prefix-aware routing.
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [json]
        }))
        .unwrap();
        assert_eq!(
            request.extract_text_for_program_scheduling(),
            "user:Return W0_TANGERINE_4931"
        );
    }

    #[test]
    fn test_user_part_routing_ignores_non_text_parts() {
        // A non-text part that happens to carry a top-level `text` field must not
        // influence prefix-aware routing.
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/v.mp4"},
                            "text": "should-be-ignored"
                        },
                        {"type": "text", "text": "real prompt"}
                    ]
                }
            ]
        }))
        .unwrap();

        assert_eq!(
            request.extract_text_for_program_scheduling(),
            "user:real prompt"
        );
    }

    #[test]
    fn test_chat_request_program_text_includes_system_content_blocks() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "shared prefix"},
                        {"type": "text", "text": "session prefix"}
                    ]
                },
                {"role": "user", "content": "next turn"}
            ]
        }))
        .unwrap();

        assert_eq!(
            request.extract_text_for_program_scheduling(),
            "system:shared prefix\nsystem:session prefix\nuser:next turn"
        );
    }

    #[test]
    fn test_chat_request_keeps_session_id_for_native_routing() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "first turn"},
                {"role": "assistant", "content": "previous completion"},
                {"role": "user", "content": "next turn"}
            ],
            "session_params": {"session_id": "stable-session"}
        }))
        .unwrap();

        assert_eq!(request.extract_text_for_routing(), "stable-session");
        assert_eq!(
            request.extract_text_for_program_scheduling(),
            "user:first turn\nassistant:previous completion\nuser:next turn"
        );
    }

    #[test]
    fn test_completion_request_routing_stays_prompt_based_with_session_id() {
        let session: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "prompt": "completion prompt",
            "session_params": {"session_id": "stable-session"}
        }))
        .unwrap();
        assert_eq!(session.extract_text_for_routing(), "completion prompt");
        assert_eq!(
            session.extract_text_for_program_scheduling(),
            "completion prompt"
        );

        let grpc_session: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "prompt": [1, 2, 3],
            "session_params": {"session_id": "stable-session"}
        }))
        .unwrap();
        assert_eq!(grpc_session.extract_text_for_routing(), "token_ids:3");
        assert_eq!(
            grpc_session.extract_text_for_grpc_routing(),
            "stable-session"
        );

        let no_session: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "prompt": [1, 2, 3]
        }))
        .unwrap();
        assert_eq!(no_session.extract_text_for_routing(), "token_ids:3");
        assert_eq!(no_session.extract_text_for_grpc_routing(), "");
    }

    #[test]
    fn test_completion_grpc_routing_preserves_literal_prompt_and_ignores_blank_session() {
        let literal: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "prompt": "token_ids: explain this field",
            "session_params": {"session_id": "  "}
        }))
        .unwrap();

        assert_eq!(
            literal.extract_text_for_routing(),
            "token_ids: explain this field"
        );
        assert_eq!(
            literal.extract_text_for_grpc_routing(),
            "token_ids: explain this field"
        );

        let literal_session: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "prompt": [1, 2, 3],
            "session_params": {"session_id": "token_ids:customer-42"}
        }))
        .unwrap();
        assert_eq!(
            literal_session.extract_text_for_grpc_routing(),
            "token_ids:customer-42"
        );
    }

    #[test]
    fn test_chat_message_assistant_content_blocks_round_trip() {
        let json = serde_json::json!({
            "role": "assistant",
            "content": [
                {"type": "text", "text": "previous completion"}
            ]
        });

        let message: ChatMessage = serde_json::from_value(json.clone()).unwrap();

        assert_eq!(serde_json::to_value(message).unwrap(), json);
    }

    #[test]
    fn test_chat_request_program_text_includes_assistant_content_blocks() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "first turn"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "previous completion"}]
                },
                {"role": "user", "content": "next turn"}
            ]
        }))
        .unwrap();

        assert_eq!(
            request.extract_text_for_program_scheduling(),
            "user:first turn\nassistant:previous completion\nuser:next turn"
        );
    }

    #[test]
    fn test_chat_message_user_text() {
        let json = r#"{
            "role": "user",
            "content": "Hello!"
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::User { content, .. } => match content {
                UserMessageContent::Text(text) => assert_eq!(text, "Hello!"),
                _ => panic!("Expected Text content"),
            },
            _ => panic!("Expected User message"),
        }
    }

    #[test]
    fn test_chat_message_tool() {
        let json = r#"{
            "role": "tool",
            "content": "Tool result here",
            "tool_call_id": "call_123"
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Tool {
                content,
                tool_call_id,
                ..
            } => {
                assert_eq!(content, Value::String("Tool result here".to_string()));
                assert_eq!(tool_call_id, "call_123");
            }
            _ => panic!("Expected Tool message"),
        }
    }

    #[test]
    fn test_chat_message_tool_preserves_array_content() {
        let json = r#"{
            "role": "tool",
            "content": [{"type": "text", "text": "1 files found: ['wi_example.docx']"}],
            "tool_call_id": "call_456"
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Tool {
                content,
                tool_call_id,
                ..
            } => {
                let expected = serde_json::json!([
                    {"type": "text", "text": "1 files found: ['wi_example.docx']"}
                ]);
                assert_eq!(content, expected);
                assert_eq!(tool_call_id, "call_456");
            }
            _ => panic!("Expected Tool message"),
        }
    }

    #[test]
    fn test_chat_message_function() {
        let json = r#"{
            "role": "function",
            "content": "Function result",
            "name": "my_function"
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();

        match message {
            ChatMessage::Function { content, name, .. } => {
                assert_eq!(content, "Function result");
                assert_eq!(name, "my_function");
            }
            _ => panic!("Expected Function message"),
        }
    }

    #[test]
    fn test_chat_message_latest_reminder_roundtrip() {
        let original = serde_json::json!({
            "role": "latest_reminder",
            "content": "Follow the latest instructions.",
            "model_specific_field": {
                "priority": 1,
                "enabled": true
            }
        });

        let message: ChatMessage = serde_json::from_value(original.clone()).unwrap();
        match &message {
            ChatMessage::Other(value) => assert_eq!(value, &original),
            _ => panic!("Expected unknown role to use the Other variant"),
        }

        assert_eq!(serde_json::to_value(message).unwrap(), original);
    }

    #[test]
    fn test_chat_message_arbitrary_role_roundtrip() {
        let original = serde_json::json!({
            "role": "developer",
            "content": [
                {"type": "text", "text": "Model-specific instructions"}
            ],
            "future_field": [1, 2, 3]
        });

        let message: ChatMessage = serde_json::from_value(original.clone()).unwrap();
        assert!(matches!(message, ChatMessage::Other(_)));
        assert_eq!(serde_json::to_value(message).unwrap(), original);
    }

    #[test]
    fn test_chat_completion_request_preserves_unknown_role_message() {
        let original = serde_json::json!({
            "model": "deepseek-model",
            "messages": [{
                "role": "latest_reminder",
                "content": "Remember the latest user request.",
                "metadata": {"source": "deepseek"}
            }],
            "temperature": 0.25,
            "max_tokens": 128,
            "stream": true,
            "model_specific_request_field": {
                "priority": 1,
                "enabled": true
            }
        });

        let request: ChatCompletionRequest = serde_json::from_value(original.clone()).unwrap();
        assert!(matches!(&request.messages[0], ChatMessage::Other(_)));

        let serialized = serde_json::to_value(request).unwrap();
        for (key, expected) in original.as_object().unwrap() {
            assert_eq!(
                &serialized[key], expected,
                "request field `{key}` must survive the round trip"
            );
        }
    }

    #[test]
    fn test_chat_message_rejects_missing_or_non_string_role() {
        let missing_role = serde_json::json!({"content": "missing role"});
        let error = serde_json::from_value::<ChatMessage>(missing_role).unwrap_err();
        assert!(error.to_string().contains("missing role field"));

        let non_string_role = serde_json::json!({"role": 42, "content": "invalid role"});
        let error = serde_json::from_value::<ChatMessage>(non_string_role).unwrap_err();
        assert!(error.to_string().contains("role field must be a string"));
    }

    #[test]
    fn test_chat_message_roundtrip_serialization() {
        let original = ChatMessage::Assistant {
            role: "assistant".to_string(),
            content: Some(UserMessageContent::Text("Hello!".to_string())),
            name: None,
            tool_calls: None,
            function_call: None,
            reasoning: Some("Thinking...".to_string()),
        };

        let serialized = serde_json::to_string(&original).unwrap();
        let deserialized: ChatMessage = serde_json::from_str(&serialized).unwrap();

        match deserialized {
            ChatMessage::Assistant {
                content, reasoning, ..
            } => {
                assert!(matches!(
                    content.as_ref(),
                    Some(UserMessageContent::Text(text)) if text == "Hello!"
                ));
                assert_eq!(reasoning.as_ref().unwrap(), "Thinking...");
            }
            _ => panic!("Expected Assistant message"),
        }
    }

    #[test]
    fn test_chat_message_assistant_reasoning_content_alias_roundtrip() {
        // Regression: assistant turns using the deprecated `reasoning_content`
        // alias must survive forwarding and normalize to canonical `reasoning`.
        let json = r#"{
            "role": "assistant",
            "content": "The answer is 42.",
            "reasoning_content": "First I considered X, then Y..."
        }"#;

        let message: ChatMessage = serde_json::from_str(json).unwrap();
        match &message {
            ChatMessage::Assistant { reasoning, .. } => {
                assert_eq!(
                    reasoning.as_deref(),
                    Some("First I considered X, then Y...")
                );
            }
            _ => panic!("Expected Assistant message"),
        }

        // Re-serialization emits only vLLM's canonical field.
        let serialized = serde_json::to_value(&message).unwrap();
        assert_eq!(
            serialized.get("reasoning").and_then(|v| v.as_str()),
            Some("First I considered X, then Y..."),
        );
        assert!(serialized.get("reasoning_content").is_none());

        let reparsed: ChatMessage = serde_json::from_value(serialized).unwrap();
        match reparsed {
            ChatMessage::Assistant { reasoning, .. } => {
                assert_eq!(
                    reasoning.as_deref(),
                    Some("First I considered X, then Y...")
                );
            }
            _ => panic!("Expected Assistant message"),
        }
    }

    #[test]
    fn test_chat_request_reparse_is_identity() {
        // The gRPC chat path clones the parsed request instead of re-parsing a
        // serialized copy; that is only equivalent while this holds.
        let json = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief", "name": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": null, "reasoning_content": "think",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "content": {"ok": true}, "tool_call_id": "c1"},
                {"role": "function", "content": "done", "name": "f"},
                {"role": "developer", "content": "keep me", "extra": [1, 2]}
            ],
            "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["END", "STOP"],
            "logit_bias": {"42": -10.0, "7": 1.5},
            "temperature": 0.3,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "a", "schema": {"type": "object"}}},
            "session_params": {"session_id": "s1"},
            "chat_template_kwargs": {"enable_thinking": false},
            "cache_salt": "salt",
            "priority": 3,
            "documents": [{"title": "d", "text": "t"}]
        });
        let parsed: ChatCompletionRequest = serde_json::from_value(json).unwrap();
        let reparsed: ChatCompletionRequest =
            serde_json::from_value(serde_json::to_value(&parsed).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(parsed.clone()).unwrap(),
            serde_json::to_value(&reparsed).unwrap()
        );
        assert!(matches!(
            &parsed.messages[3],
            ChatMessage::Tool { content, .. } if content == &serde_json::json!({"ok": true})
        ));
        assert!(matches!(
            &parsed.messages[5],
            ChatMessage::Other(value)
                if value == &serde_json::json!({"role": "developer", "content": "keep me", "extra": [1, 2]})
        ));
    }

    #[test]
    fn test_chat_message_assistant_reasoning_alias_precedence() {
        let cases = [
            (
                r#"{
                    "role": "assistant",
                    "reasoning": "canonical",
                    "reasoning_content": "deprecated alias"
                }"#,
                "canonical",
            ),
            (
                r#"{
                    "role": "assistant",
                    "reasoning": null,
                    "reasoning_content": "deprecated alias"
                }"#,
                "deprecated alias",
            ),
            (
                r#"{
                    "role": "assistant",
                    "reasoning": 42,
                    "reasoning_content": "deprecated alias"
                }"#,
                "deprecated alias",
            ),
        ];

        for (json, expected) in cases {
            let message: ChatMessage = serde_json::from_str(json).unwrap();
            match message {
                ChatMessage::Assistant { reasoning, .. } => {
                    assert_eq!(reasoning.as_deref(), Some(expected));
                }
                _ => panic!("Expected Assistant message"),
            }
        }
    }

    #[test]
    fn test_tool_function_without_parameters() {
        let json = r#"{
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Returns the current time"
            }
        }"#;

        let tool: Tool = serde_json::from_str(json).unwrap();

        assert_eq!(tool.function.name, "get_current_time");
        assert!(tool.function.parameters.is_none());
    }

    #[test]
    fn test_tool_function_with_parameters() {
        let json = r#"{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                }
            }
        }"#;

        let tool: Tool = serde_json::from_str(json).unwrap();

        let expected = serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}}
        });
        assert_eq!(tool.function.parameters, Some(expected));
    }

    #[test]
    fn test_tool_function_absent_parameters_not_reserialized() {
        let json = r#"{
            "type": "function",
            "function": {"name": "ping"}
        }"#;

        let tool: Tool = serde_json::from_str(json).unwrap();

        assert_eq!(
            serde_json::to_value(&tool).unwrap(),
            serde_json::json!({"type": "function", "function": {"name": "ping"}})
        );
    }

    #[test]
    fn test_chat_completion_request_with_zero_arg_tool() {
        let json = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "no_args"}}
            ]
        }"#;

        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();

        let tools = request.tools.expect("tools should deserialize");
        assert_eq!(tools.len(), 1);
        assert!(tools[0].function.parameters.is_none());
    }
}
