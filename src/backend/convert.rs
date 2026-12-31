//! OpenAI chat fields → `vllm-proto` `GenerateRequest`.
//!
//! This version always sets `prompt = TokenIds`. Proto also has text and
//! `media` fields; they are unused here. KV-transfer fields are set only by
//! the P/D router. Sampling-default merge still lives in worker `vllm-text`;
//! this only fills proto.

use crate::backend::pb;
use crate::backend::pb::decoding_parameters::LegacyStructuredOutput as StructuredOutput;
use crate::backend::pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParams;
use crate::protocols::spec::{
    ChatCompletionRequest, CompletionRequest, GenerationRequest, PromptInput, StringOrArray,
};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;

/// Passthrough keys the gRPC pipeline forwards to the worker. Anything else is
/// rejected: a field the adapter cannot express must not be dropped silently.
const SUPPORTED_OTHER: [&str; 8] = [
    "add_special_tokens",
    "cache_salt",
    "documents",
    "lora_name",
    "media_io_kwargs",
    "priority",
    "truncate_prompt_tokens",
    "watermarking",
];

/// Completions-only response option; never part of the chat shape.
const RETURN_TOKEN_IDS: &str = "return_token_ids";

// Consumed by routing, never sent as generation options.
const ROUTING_ONLY: [&str; 4] = ["vllm_xargs", "agent_hint", "session_id", "user_id"];

fn ensure_supported_other<'a>(
    keys: impl Iterator<Item = &'a str>,
    endpoint: &str,
) -> Result<(), String> {
    let unsupported: Vec<&str> = keys
        .filter(|key| !SUPPORTED_OTHER.contains(key) && !ROUTING_ONLY.contains(key))
        .collect();
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "unsupported gRPC {endpoint} fields: {}",
            unsupported.join(", ")
        ))
    }
}

pub fn requires_worker_output_text(request: &ChatCompletionRequest) -> bool {
    !request.no_stop_trim
        && (request.stop.as_ref().is_some_and(|stop| match stop {
            StringOrArray::String(value) => !value.is_empty(),
            StringOrArray::Array(values) => !values.is_empty(),
        }) || request
            .stop_token_ids
            .as_ref()
            .is_some_and(|ids| !ids.is_empty()))
}

/// Wire adapter: OpenAI chat fields → `vllm-proto` GenerateRequest.
pub fn chat_to_generate_request(
    request: &ChatCompletionRequest,
    token_ids: Vec<u32>,
    request_id: String,
) -> Result<pb::GenerateRequest, String> {
    if request.n.unwrap_or(1) > 1 {
        return Err("n > 1 is not supported by vLLM 0.29 GenerateStream; use n=1".to_string());
    }
    if request.logprobs || request.top_logprobs.is_some() {
        return Err(
            "chat logprobs are not yet supported by the router gRPC response adapter".to_string(),
        );
    }
    if request.functions.is_some() || request.function_call.is_some() {
        return Err(
            "deprecated functions/function_call are not supported on gRPC; use tools/tool_choice"
                .to_string(),
        );
    }
    if request.lora_path.is_some() {
        return Err(
            "lora_path cannot be mapped to the gRPC loaded LoRA name; use lora_name".to_string(),
        );
    }
    if request.return_hidden_states || request.echo == Some(true) {
        return Err(
            "return_hidden_states and echo are not supported by the gRPC response adapter"
                .to_string(),
        );
    }
    if request.stream_options.as_ref().is_some_and(|options| {
        // vLLM ignores continuous_usage_stats unless include_usage is on.
        options.include_usage == Some(true) && options.continuous_usage_stats == Some(true)
    }) {
        return Err(
            "stream_options.continuous_usage_stats is not supported by the gRPC response adapter"
                .to_string(),
        );
    }
    ensure_supported_other(request.other.keys().map(String::as_str), "chat")?;
    other_bool(request, "add_special_tokens")?;
    // Validate types before using the same scope as routing.
    other_string(request, "lora_name")?;
    other_string(request, "cache_salt")?;
    let (lora_name, cache_salt) = request.cache_identity();
    let max_new_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(0);

    let (stop_strings, stop_token_ids) = split_stops(request)?;
    let logit_bias = request
        .logit_bias
        .as_ref()
        .map(|bias| {
            bias.iter()
                .map(|(token, value)| {
                    token
                        .parse::<u32>()
                        .map(|id| (id, *value))
                        .map_err(|_| format!("logit_bias key is not a token id: {token}"))
                })
                .collect::<Result<_, _>>()
        })
        .transpose()?
        .unwrap_or_default();

    let decoding = pb::DecodingParameters {
        // Omitted keeps the model default. Zero is an explicit "no penalty".
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        repetition_penalty: request.repetition_penalty,
        logit_bias,
        // Keep the original field numbers for workers predating the nested message.
        legacy_structured_output: structured_output(request)?.map(wire_constraint),
        ..Default::default()
    };

    if let Some(top_k) = request.top_k {
        if top_k == -1 {
            return Err(
                "top_k=-1 is not supported by the vLLM gRPC protocol; omit top_k or use a positive value"
                    .to_string(),
            );
        }
        if top_k < 0 {
            return Err("top_k must be positive for the vLLM gRPC protocol".to_string());
        }
    }

    Ok(pb::GenerateRequest {
        request_id,
        model: request.model.clone().unwrap_or_default(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: token_ids,
        })),
        // EngineFrontend resolves model generation-config inheritance before
        // this adapter. The 1.0 fallback covers direct/test callers and matches
        // OpenAI when the model has no configured default; protobuf omission
        // cannot be used because vLLM gRPC rewrites it to greedy 0.0.
        temperature: Some(request.temperature.unwrap_or(1.0)),
        sampling: Some(pb::RandomSampling {
            num_sequences: request.n.unwrap_or(0),
            top_k: request.top_k.map(|k| k as u32),
            top_p: request.top_p,
            min_p: request.min_p,
            seed: request.seed,
        }),
        decoding: Some(decoding),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens,
            min_new_tokens: request.min_tokens.unwrap_or(0),
            stop_token_ids,
            stop_strings,
            include_stop_strings: request.no_stop_trim,
            ignore_eos: request.ignore_eos,
            thinking_token_budget: None,
        }),
        response: Some(pb::ResponseOptions {
            // Worker text carries the exact character-level trim boundary for
            // hidden stop strings/tokens; token IDs alone cannot represent it.
            output_text: Some(requires_worker_output_text(request)),
            output_token_ids: true,
            skip_special_tokens: Some(request.skip_special_tokens),
            ..Default::default()
        }),
        kv: Some(pb::KvCacheParameters {
            cache_salt: cache_salt.unwrap_or_default().to_string(),
            ..Default::default()
        }),
        truncate_prompt_tokens: other_u32(request, "truncate_prompt_tokens")?.unwrap_or(0),
        priority: other_i32(request, "priority")?.unwrap_or(0),
        session_id: request
            .session_params
            .as_ref()
            .and_then(|params| params.get("session_id"))
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string),
        lora_name: lora_name.unwrap_or_default().to_string(),
        watermarking: other_bool(request, "watermarking")?,
        media_io_kwargs: other_struct(request, "media_io_kwargs")?,
        ..Default::default()
    })
}

/// A JSON-object field carried as a protobuf `Struct`.
pub(super) fn other_struct(
    request: &ChatCompletionRequest,
    key: &str,
) -> Result<Option<prost_types::Struct>, String> {
    match request.other.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value @ serde_json::Value::Object(_)) => json_to_proto_struct(value).map(Some),
        Some(_) => Err(format!("{key} must be an object")),
    }
}

fn wire_constraint(params: StructuredOutputsParams) -> StructuredOutput {
    use pb::structured_output::StringChoices;
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputConstraint::*;
    match params.constraint {
        Json(schema) => StructuredOutput::Json(schema.to_string()),
        JsonObject => StructuredOutput::JsonObject(true),
        Regex(regex) => StructuredOutput::Regex(regex),
        Grammar(grammar) => StructuredOutput::Grammar(grammar),
        Choice(choices) => StructuredOutput::Choice(StringChoices { choices }),
        StructuralTag(tag) => StructuredOutput::StructuralTag(tag),
    }
}

/// Select one answer constraint for both vllm-chat and the gRPC wire.
pub(crate) fn structured_output(
    request: &ChatCompletionRequest,
) -> Result<Option<StructuredOutputsParams>, String> {
    let mut selected = Vec::new();
    if let Some(regex) = &request.regex {
        selected.push(StructuredOutputsParams::regex(regex.clone()));
    }
    if let Some(ebnf) = &request.ebnf {
        selected.push(StructuredOutputsParams::grammar(ebnf.clone()));
    }
    if let Some(format) = &request.response_format {
        match format {
            crate::protocols::spec::ResponseFormat::Text => {}
            crate::protocols::spec::ResponseFormat::JsonObject => {
                selected.push(StructuredOutputsParams::json_object());
            }
            crate::protocols::spec::ResponseFormat::JsonSchema { json_schema } => {
                selected.push(StructuredOutputsParams::json(json_schema.schema.clone()));
            }
        }
    }
    if let Some(params) = &request.structured_outputs {
        if let Some(json) = &params.json {
            selected.push(StructuredOutputsParams::json(json.clone()));
        }
        if let Some(regex) = &params.regex {
            selected.push(StructuredOutputsParams::regex(regex.clone()));
        }
        if let Some(choices) = &params.choice {
            selected.push(StructuredOutputsParams::choice(choices.clone()));
        }
        if let Some(grammar) = &params.grammar {
            selected.push(StructuredOutputsParams::grammar(grammar.clone()));
        }
        if params.json_object == Some(true) {
            selected.push(StructuredOutputsParams::json_object());
        }
        if let Some(tag) = &params.structural_tag {
            selected.push(StructuredOutputsParams::structural_tag(tag.clone()));
        }
    }
    match selected.len() {
        0 => Ok(None),
        1 => Ok(selected.pop()),
        _ => Err("only one structured output constraint may be specified".to_string()),
    }
}

fn split_stops(request: &ChatCompletionRequest) -> Result<(Vec<String>, Vec<u32>), String> {
    let stop_strings = match &request.stop {
        Some(StringOrArray::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(StringOrArray::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    let stop_token_ids = request
        .stop_token_ids
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|id| u32::try_from(*id).map_err(|_| format!("stop_token_ids cannot contain {id}")))
        .collect::<Result<_, _>>()?;
    Ok((stop_strings, stop_token_ids))
}

fn other_string<'a>(
    request: &'a ChatCompletionRequest,
    key: &str,
) -> Result<Option<&'a str>, String> {
    request
        .other
        .get(key)
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| format!("{key} must be a string"))
        })
        .transpose()
}

fn other_bool(request: &ChatCompletionRequest, key: &str) -> Result<Option<bool>, String> {
    request
        .other
        .get(key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| format!("{key} must be a boolean"))
        })
        .transpose()
}

fn other_u32(request: &ChatCompletionRequest, key: &str) -> Result<Option<u32>, String> {
    request
        .other
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| format!("{key} must be a non-negative 32-bit integer"))
        })
        .transpose()
}

fn other_i32(request: &ChatCompletionRequest, key: &str) -> Result<Option<i32>, String> {
    request
        .other
        .get(key)
        .map(|value| {
            value
                .as_i64()
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| format!("{key} must be a 32-bit integer"))
        })
        .transpose()
}

/// Turn a chat request into the prefill leg of a P/D pair: one sampled token,
/// with the connector's `kv_transfer_params`.
pub fn limit_to_prefill(proto: &mut pb::GenerateRequest) {
    let stopping = proto.stopping.get_or_insert_with(Default::default);
    stopping.max_new_tokens = 1;
    stopping.min_new_tokens = 1;
}

pub fn set_kv_transfer_params(
    proto: &mut pb::GenerateRequest,
    params: &serde_json::Value,
) -> Result<(), String> {
    // Send KV params as a protobuf Struct, the form vLLM 0.30 P/D reads.
    // v0.36 accepts that Struct as well. EC params stay JSON because Rust
    // gRPC EPD already requires 0.36.
    let kv = proto.kv.get_or_insert_with(Default::default);
    kv.kv_transfer_params_encoding = Some(KvTransferParams(json_to_proto_struct(params)?));
    Ok(())
}

pub fn set_ec_transfer_params(
    proto: &mut pb::GenerateRequest,
    params: &serde_json::Value,
) -> Result<(), String> {
    let object = params
        .as_object()
        .ok_or("ec_transfer_params must be a JSON object")?;
    proto
        .kv
        .get_or_insert_with(Default::default)
        .ec_transfer_params_encoding = Some(
        pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(
            serde_json::Value::Object(object.clone()).to_string(),
        ),
    );
    Ok(())
}

/// Transfer params from a finish message. The JSON form wins when both are
/// set, because the `Struct` form cannot carry integers past 2^53.
pub(super) fn finish_transfer_object(
    json: Option<&str>,
    strukt: Option<&prost_types::Struct>,
) -> serde_json::Map<String, serde_json::Value> {
    if let Some(text) = json.filter(|text| !text.is_empty()) {
        if let Ok(serde_json::Value::Object(object)) = serde_json::from_str(text) {
            return object;
        }
    }
    match strukt.map(proto_struct_to_json) {
        Some(serde_json::Value::Object(object)) => object,
        _ => serde_json::Map::new(),
    }
}

/// protobuf `Struct` numbers are `f64`; integers above 2^53 lose precision.
pub fn json_to_proto_struct(value: &serde_json::Value) -> Result<prost_types::Struct, String> {
    match json_to_proto_value(value).kind {
        Some(prost_types::value::Kind::StructValue(fields)) => Ok(fields),
        _ => Err("kv_transfer_params must be a JSON object".to_string()),
    }
}

fn json_to_proto_value(value: &serde_json::Value) -> prost_types::Value {
    use prost_types::value::Kind;
    use serde_json::Value;

    let kind = match value {
        Value::Null => Kind::NullValue(prost_types::NullValue::NullValue as i32),
        Value::Bool(value) => Kind::BoolValue(*value),
        Value::Number(value) => Kind::NumberValue(value.as_f64().unwrap_or_default()),
        Value::String(value) => Kind::StringValue(value.clone()),
        Value::Array(items) => Kind::ListValue(prost_types::ListValue {
            values: items.iter().map(json_to_proto_value).collect(),
        }),
        Value::Object(map) => Kind::StructValue(prost_types::Struct {
            fields: map
                .iter()
                .map(|(key, value)| (key.clone(), json_to_proto_value(value)))
                .collect(),
        }),
    };
    prost_types::Value { kind: Some(kind) }
}

/// Whole numbers come back as JSON integers, so block ids and ports keep the
/// shape the HTTP connector JSON uses.
pub fn proto_struct_to_json(value: &prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(
        value
            .fields
            .iter()
            .map(|(key, value)| (key.clone(), proto_value_to_json(value)))
            .collect(),
    )
}

fn proto_value_to_json(value: &prost_types::Value) -> serde_json::Value {
    use prost_types::value::Kind;
    use serde_json::Value;

    const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;
    match &value.kind {
        None | Some(Kind::NullValue(_)) => Value::Null,
        Some(Kind::BoolValue(value)) => Value::Bool(*value),
        Some(Kind::NumberValue(value)) => {
            if value.fract() == 0.0 && value.abs() <= MAX_EXACT_INTEGER {
                Value::from(*value as i64)
            } else {
                serde_json::Number::from_f64(*value).map_or(Value::Null, Value::Number)
            }
        }
        Some(Kind::StringValue(value)) => Value::String(value.clone()),
        Some(Kind::ListValue(list)) => {
            Value::Array(list.values.iter().map(proto_value_to_json).collect())
        }
        Some(Kind::StructValue(fields)) => proto_struct_to_json(fields),
    }
}

/// One prompt sequence after lowering, before any router-side tokenize.
///
/// Text prompts are encoded by the frontend (once, outside policy and
/// retry); client ids pass through untouched. A batched request lowers to
/// one entry per prompt, in client order; dispatching more than one is
/// Stage 3's fan-out, not this lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionPrompt {
    Ids(Vec<u32>),
    Text(String),
}

/// A `/v1/completions` request lowered onto the gRPC pipeline: token ids only.
///
/// This is the lower the gRPC P/D completions path shares (`#563`): it reads
/// `token_ids` straight off the result, so this struct keeps that field and
/// this function keeps rejecting anything but a single `list[int]`.
#[derive(Debug)]
pub struct PreparedCompletion {
    pub chat: ChatCompletionRequest,
    pub token_ids: Vec<u32>,
    pub emit_token_ids: bool,
}

/// A `/v1/completions` request lowered for the regular-pool path: one entry
/// per prompt sequence, text included.
///
/// Only `EngineFrontend::prepare_completions` calls this lower; the gRPC P/D
/// route never does, so a `Text` entry can never reach it.
#[derive(Debug)]
pub struct PreparedCompletionPrompts {
    pub chat: ChatCompletionRequest,
    pub prompts: Vec<CompletionPrompt>,
    pub emit_token_ids: bool,
}

fn completion_ids(ids: &[i32]) -> Result<Vec<u32>, String> {
    ids.iter()
        .map(|id| {
            u32::try_from(*id)
                .map_err(|_| format!("prompt token ids must be non-negative 32-bit integers: {id}"))
        })
        .collect()
}

/// Completions → chat shape, prompt ids, and response options for a gRPC pool.
///
/// The gRPC wire protocol is token_ids-only. Token-id prompts go straight
/// through; text prompts are lowered to `CompletionPrompt::Text` for the
/// frontend to encode once with the model tokenizer — no chat template is
/// applied. Fields without a chat-shape equivalent are rejected — dropping
/// them would answer a different request than the client sent.
///
/// Regular-pool path only: the gRPC P/D completions path (`#563`) calls the
/// token-id-only `prepare_grpc_completion` instead, so text never flows
/// through a function that path reads.
pub fn prepare_grpc_completion_prompts(
    request: &CompletionRequest,
) -> Result<PreparedCompletionPrompts, String> {
    let prompts = match &request.prompt {
        PromptInput::String(text) => vec![CompletionPrompt::Text(text.clone())],
        PromptInput::StringArray(texts) => {
            if texts.is_empty() {
                return Err("completion prompt must not be empty".to_string());
            }
            texts.iter().cloned().map(CompletionPrompt::Text).collect()
        }
        PromptInput::IntArray(ids) => {
            if ids.is_empty() {
                return Err("completion prompt token_ids must not be empty".to_string());
            }
            vec![CompletionPrompt::Ids(completion_ids(ids)?)]
        }
        PromptInput::IntBatch(batch) => {
            if batch.is_empty() {
                return Err("completion prompt must not be empty".to_string());
            }
            batch
                .iter()
                .map(|ids| {
                    if ids.is_empty() {
                        return Err("completion prompt token_ids must not be empty".to_string());
                    }
                    completion_ids(ids).map(CompletionPrompt::Ids)
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let rejected: [(&str, bool, Option<&str>); 7] = [
        ("suffix", request.suffix.is_some(), None),
        ("best_of", request.best_of.is_some(), None),
        (
            "json_schema",
            request.json_schema.is_some(),
            Some("use regex or ebnf"),
        ),
        ("logprobs", request.logprobs.is_some(), None),
        ("echo", request.echo, None),
        ("return_hidden_states", request.return_hidden_states, None),
        ("n > 1", request.n.unwrap_or(1) > 1, Some("use n=1")),
    ];
    if let Some((field, _, hint)) = rejected.iter().find(|(_, present, _)| *present) {
        let hint = hint.map(|hint| format!("; {hint}")).unwrap_or_default();
        return Err(format!(
            "{field} is not supported by the gRPC /v1/completions path{hint}"
        ));
    }
    if request.other.contains_key("documents") {
        return Err("documents is not supported by the gRPC /v1/completions path".to_string());
    }
    // Router-side only: the adapter asks the worker for ids unconditionally, so
    // this gates what the reply writes back rather than the wire request.
    let emit_token_ids = match request.other.get(RETURN_TOKEN_IDS) {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "return_token_ids must be a boolean".to_string())?,
    };
    ensure_supported_other(
        request
            .other
            .keys()
            .map(String::as_str)
            .filter(|key| *key != RETURN_TOKEN_IDS),
        "/v1/completions",
    )?;
    let other = request
        .other
        .iter()
        .filter(|(key, _)| {
            key.as_str() != RETURN_TOKEN_IDS && !ROUTING_ONLY.contains(&key.as_str())
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let chat = ChatCompletionRequest {
        model: request.model.clone(),
        messages: Vec::new(),
        temperature: request.temperature,
        top_p: request.top_p,
        n: request.n,
        stream: request.stream,
        stream_options: request.stream_options.clone(),
        stop: request.stop.clone(),
        max_tokens: request.max_tokens,
        max_completion_tokens: None,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        logit_bias: request.logit_bias.clone(),
        user: request.user.clone(),
        seed: request.seed,
        logprobs: false,
        top_logprobs: None,
        response_format: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        functions: None,
        function_call: None,
        top_k: request.top_k,
        min_p: request.min_p,
        min_tokens: request.min_tokens,
        repetition_penalty: request.repetition_penalty,
        regex: request.regex.clone(),
        ebnf: request.ebnf.clone(),
        stop_token_ids: request.stop_token_ids.clone(),
        no_stop_trim: request.no_stop_trim,
        ignore_eos: request.ignore_eos,
        add_generation_prompt: None,
        continue_final_message: false,
        skip_special_tokens: request.skip_special_tokens,
        lora_path: request.lora_path.clone(),
        session_params: request.session_params.clone(),
        chat_template_kwargs: None,
        return_hidden_states: false,
        echo: None,
        reasoning_effort: None,
        structured_outputs: None,
        other,
        ..Default::default()
    };
    Ok(PreparedCompletionPrompts {
        chat,
        prompts,
        emit_token_ids,
    })
}

/// Completions → chat shape, prompt ids, and response options for a gRPC pool.
///
/// Token ids only: this is the lower the gRPC P/D completions path (`#563`)
/// shares — it reads `lowered.token_ids` straight off the result. Text and
/// batched prompts are rejected here; text goes through
/// `prepare_grpc_completion_prompts` on the regular-pool path, which the P/D
/// route never calls.
pub fn prepare_grpc_completion(request: &CompletionRequest) -> Result<PreparedCompletion, String> {
    let PromptInput::IntArray(ids) = &request.prompt else {
        return Err(
            "gRPC /v1/completions requires a single token-id prompt (list[int])".to_string(),
        );
    };
    if ids.is_empty() {
        return Err("completion prompt token_ids must not be empty".to_string());
    }
    let lowered = prepare_grpc_completion_prompts(request)?;
    let PreparedCompletionPrompts {
        chat,
        mut prompts,
        emit_token_ids,
    } = lowered;
    let token_ids = match prompts.pop() {
        Some(CompletionPrompt::Ids(ids)) if prompts.is_empty() => ids,
        // An `IntArray` lowers to exactly one `Ids` entry.
        _ => unreachable!("IntArray lowers to exactly one Ids prompt"),
    };
    Ok(PreparedCompletion {
        chat,
        token_ids,
        emit_token_ids,
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn chat(json: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(json).unwrap()
    }

    fn completion_request(prompt: serde_json::Value) -> CompletionRequest {
        serde_json::from_value(serde_json::json!({"prompt": prompt})).unwrap()
    }

    #[test]
    fn completion_prompts_lowering_accepts_all_four_prompt_forms() {
        let request = completion_request(serde_json::json!("hello"));
        let lowered = prepare_grpc_completion_prompts(&request).unwrap();
        assert_eq!(
            lowered.prompts,
            vec![CompletionPrompt::Text("hello".to_string())]
        );

        let request = completion_request(serde_json::json!(["first", "second"]));
        let lowered = prepare_grpc_completion_prompts(&request).unwrap();
        assert_eq!(
            lowered.prompts,
            vec![
                CompletionPrompt::Text("first".to_string()),
                CompletionPrompt::Text("second".to_string()),
            ]
        );

        let request = completion_request(serde_json::json!([1, 2]));
        let lowered = prepare_grpc_completion_prompts(&request).unwrap();
        assert_eq!(lowered.prompts, vec![CompletionPrompt::Ids(vec![1, 2])]);

        let request = completion_request(serde_json::json!([[1], [2, 3]]));
        let lowered = prepare_grpc_completion_prompts(&request).unwrap();
        assert_eq!(
            lowered.prompts,
            vec![
                CompletionPrompt::Ids(vec![1]),
                CompletionPrompt::Ids(vec![2, 3]),
            ]
        );
    }

    #[test]
    fn completion_prompts_lowering_rejects_empty_and_negative_prompts() {
        for prompt in [
            serde_json::json!([]),
            serde_json::json!([[]]),
            serde_json::json!([[1], []]),
        ] {
            let request = completion_request(prompt);
            let error = prepare_grpc_completion_prompts(&request).unwrap_err();
            assert!(error.contains("must not be empty"), "{error}");
        }
        for prompt in [serde_json::json!([1, -2]), serde_json::json!([[1], [-1]])] {
            let request = completion_request(prompt);
            let error = prepare_grpc_completion_prompts(&request).unwrap_err();
            assert!(error.contains("non-negative 32-bit integers"), "{error}");
        }
    }

    #[test]
    fn completion_routing_metadata_preserves_worker_cache_scope() {
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "prompt": [1, 2], "lora_name": "adapter", "cache_salt": "tenant",
            "session_id": "s", "user_id": "u", "agent_hint": {"agent_id": "a"},
            "vllm_xargs": {"agentic_context": {"session_id": "s"}},
            "session_params": {"session_id": "typed-session"}, "return_token_ids": true
        }))
        .unwrap();
        let prepared = prepare_grpc_completion(&request).unwrap();
        assert_eq!(prepared.token_ids, vec![1, 2]);
        assert!(prepared.emit_token_ids);
        assert_eq!(prepared.chat.cache_identity(), request.cache_identity());
        assert_eq!(prepared.chat.session_params, request.session_params);
        for key in ROUTING_ONLY {
            assert!(!prepared.chat.other.contains_key(key));
        }
        let proto =
            chat_to_generate_request(&prepared.chat, prepared.token_ids, "r".into()).unwrap();
        assert_eq!(proto.lora_name, "adapter");
        assert_eq!(proto.kv.unwrap().cache_salt, "tenant");
    }

    #[test]
    fn sampling_preserves_omission_and_explicit_zero() {
        let mut request = chat(serde_json::json!({"messages": []}));
        let defaults = chat_to_generate_request(&request, vec![1], "r".into())
            .unwrap()
            .sampling
            .unwrap();
        assert_eq!(
            (defaults.top_k, defaults.top_p, defaults.min_p),
            (None, None, None)
        );
        request.top_k = Some(0);
        request.top_p = Some(1.0);
        request.min_p = Some(0.0);
        let explicit = chat_to_generate_request(&request, vec![1], "r".into())
            .unwrap()
            .sampling
            .unwrap();
        assert_eq!(
            (explicit.top_k, explicit.top_p, explicit.min_p),
            (Some(0), Some(1.0), Some(0.0))
        );
    }

    #[test]
    fn token_ids_only_no_text_prompt() {
        // This-version default: convert always emits TokenIds. Not a forever
        // ban on a text prompt field if that is added later.
        let req = chat(serde_json::json!({
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "top_k": 0,
            "temperature": 0.2
        }));
        let proto = chat_to_generate_request(&req, vec![11, 22, 33], "req-1".into()).unwrap();
        match proto.prompt.unwrap() {
            pb::generate_request::Prompt::TokenIds(ids) => {
                assert_eq!(ids.ids, vec![11, 22, 33]);
            }
            other => panic!("expected token_ids, got {other:?}"),
        }
        assert_eq!(proto.stopping.unwrap().max_new_tokens, 32);
        assert_eq!(proto.temperature, Some(0.2));
        let sampling = proto.sampling.unwrap();
        assert_eq!(sampling.top_k, Some(0));
        assert_eq!(sampling.top_p, None);
        assert_eq!(proto.decoding.unwrap().repetition_penalty, None);
        assert_eq!(proto.model, "qwen");
        assert_eq!(proto.response.unwrap().output_text, Some(false));
    }

    #[test]
    fn vllm_xargs_is_accepted_as_router_plane_identity_and_dropped() {
        // The canonical Program identity travels in `vllm_xargs`; the gRPC
        // adapter must accept it for the HTTP layer to read, and must not
        // forward it as an Engine field.
        let req = chat(serde_json::json!({
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "vllm_xargs": {"agentic_context": {
                "program_id": "program-a",
                "expected_resume": true
            }}
        }));
        let proto = chat_to_generate_request(&req, vec![5, 6], "req-2".into()).unwrap();
        match proto.prompt.unwrap() {
            pb::generate_request::Prompt::TokenIds(ids) => assert_eq!(ids.ids, vec![5, 6]),
            other => panic!("expected token_ids, got {other:?}"),
        }
        // The typed request still exposes the identity to the scheduler.
        let payload =
            crate::protocols::spec::GenerationRequest::extract_program_identity_payload(&req)
                .unwrap();
        assert_eq!(
            payload["vllm_xargs"]["agentic_context"]["program_id"],
            "program-a"
        );
    }

    #[test]
    fn prefers_max_completion_tokens() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "max_completion_tokens": 64
        }));
        let proto = chat_to_generate_request(&req, vec![1], "r".into()).unwrap();
        assert_eq!(proto.stopping.unwrap().max_new_tokens, 64);
    }

    #[test]
    fn preserves_openai_defaults_when_omitted() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let proto = chat_to_generate_request(&req, vec![1], "r".into()).unwrap();
        assert_eq!(proto.temperature, Some(1.0));
        assert_eq!(proto.stopping.unwrap().max_new_tokens, 0);
    }

    #[test]
    fn missing_model_stays_empty_on_grpc_wire() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let proto = chat_to_generate_request(&req, vec![1], "r".into()).unwrap();
        assert_eq!(proto.model, "");
    }

    #[test]
    fn rejects_top_k_minus_one_for_grpc() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let sampling = chat_to_generate_request(&req, vec![1], "r".into())
            .unwrap()
            .sampling
            .unwrap();
        assert_eq!(
            (sampling.top_k, sampling.top_p, sampling.min_p),
            (None, None, None)
        );

        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": -1
        }));
        let err = chat_to_generate_request(&req, vec![1], "r".into()).unwrap_err();
        assert!(err.contains("top_k=-1"));

        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": -2
        }));
        let err = chat_to_generate_request(&req, vec![1], "r".into()).unwrap_err();
        assert!(err.contains("top_k must be positive"));
    }

    #[test]
    fn rejects_unadapted_multi_choice_and_logprobs() {
        let n = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2
        }));
        assert!(chat_to_generate_request(&n, vec![1], "r".into())
            .unwrap_err()
            .contains("n > 1"));

        let logprobs = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true
        }));
        assert!(chat_to_generate_request(&logprobs, vec![1], "r".into())
            .unwrap_err()
            .contains("logprobs"));
    }

    #[test]
    fn lowers_json_schema_and_logit_bias() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "logit_bias": {"42": -10.0},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"}
                }
            }
        }));
        let proto = chat_to_generate_request(&req, vec![1], "r".into()).unwrap();
        let decoding = proto.decoding.unwrap();
        assert_eq!(decoding.logit_bias.get(&42), Some(&-10.0));
        assert!(matches!(
            decoding.legacy_structured_output,
            Some(StructuredOutput::Json(_))
        ));
    }

    #[test]
    fn requests_worker_text_for_hidden_stop_boundary() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"]
        }));
        let proto = chat_to_generate_request(&req, vec![1], "r".into()).unwrap();
        assert_eq!(proto.response.unwrap().output_text, Some(true));

        let visible = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"],
            "no_stop_trim": true
        }));
        let proto = chat_to_generate_request(&visible, vec![1], "r".into()).unwrap();
        assert_eq!(proto.response.unwrap().output_text, Some(false));
    }

    #[test]
    fn kv_transfer_params_round_trip_through_proto_struct() {
        let params = serde_json::json!({
            "do_remote_prefill": true,
            "do_remote_decode": false,
            "remote_block_ids": [[7, 8], [9]],
            "remote_engine_id": "P",
            "remote_port": 5600,
            "remote_host": null,
            "ratio": 0.5,
        });
        let proto = json_to_proto_struct(&params).unwrap();
        assert_eq!(proto_struct_to_json(&proto), params);
        assert!(json_to_proto_struct(&serde_json::json!([1])).is_err());
    }

    #[test]
    fn prefill_leg_samples_one_token_and_carries_kv_params() {
        let req = chat(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "cache_salt": "salt"
        }));
        let mut proto = chat_to_generate_request(&req, vec![1, 2], "r".into()).unwrap();
        limit_to_prefill(&mut proto);
        let params = serde_json::json!({"do_remote_decode": true});
        set_kv_transfer_params(&mut proto, &params).unwrap();
        let stopping = proto.stopping.unwrap();
        assert_eq!((stopping.max_new_tokens, stopping.min_new_tokens), (1, 1));
        let kv = proto.kv.unwrap();
        assert_eq!(kv.cache_salt, "salt");
        assert_eq!(
            kv.kv_transfer_params_encoding,
            Some(KvTransferParams(json_to_proto_struct(&params).unwrap()))
        );
    }

    fn completion(json: serde_json::Value) -> CompletionRequest {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn lowers_completion_onto_chat_shape() {
        let req = completion(serde_json::json!({
            "model": "qwen",
            "prompt": [1, 2, 3],
            "max_tokens": 16,
            "temperature": 0.3,
            "top_k": 10,
            "stop": ["END"],
            "return_token_ids": true
        }));
        let prepared = prepare_grpc_completion(&req).unwrap();
        assert_eq!(prepared.token_ids, vec![1, 2, 3]);
        assert!(prepared.emit_token_ids);
        assert_eq!(prepared.chat.max_tokens, Some(16));
        assert_eq!(prepared.chat.top_k, Some(10));
        assert!(prepared.chat.messages.is_empty());
        assert!(prepared.chat.stop.is_some());
    }

    #[test]
    fn token_ids_are_withheld_unless_requested() {
        let default =
            prepare_grpc_completion(&completion(serde_json::json!({"prompt": [1]}))).unwrap();
        assert!(!default.emit_token_ids);

        let explicit_false = prepare_grpc_completion(&completion(serde_json::json!({
            "prompt": [1],
            "return_token_ids": false
        })))
        .unwrap();
        assert!(!explicit_false.emit_token_ids);

        let wrong_type = prepare_grpc_completion(&completion(serde_json::json!({
            "prompt": [1],
            "return_token_ids": "yes"
        })))
        .unwrap_err();
        assert!(wrong_type.contains("boolean"), "{wrong_type}");
    }

    #[test]
    fn rejects_fields_the_grpc_adapter_cannot_express() {
        for (body, field) in [
            (
                serde_json::json!({"prompt": [1], "suffix": "tail"}),
                "suffix",
            ),
            (serde_json::json!({"prompt": [1], "best_of": 3}), "best_of"),
            (serde_json::json!({"prompt": [1], "n": 2}), "n > 1"),
            (
                serde_json::json!({"prompt": [1], "json_schema": "{\"type\":\"object\"}"}),
                "json_schema",
            ),
            (
                serde_json::json!({"prompt": [1], "logprobs": 3}),
                "logprobs",
            ),
            (serde_json::json!({"prompt": [1], "echo": true}), "echo"),
            (
                serde_json::json!({"prompt": [1], "return_hidden_states": true}),
                "return_hidden_states",
            ),
            (
                serde_json::json!({"prompt": [1], "documents": [{"content": "x"}]}),
                "documents",
            ),
        ] {
            let err = prepare_grpc_completion(&completion(body)).unwrap_err();
            assert!(err.contains(field), "{err}");
        }

        let off = completion(serde_json::json!({"prompt": [1], "echo": false}));
        assert!(!prepare_grpc_completion(&off)
            .unwrap()
            .chat
            .echo
            .unwrap_or(false));
    }

    #[test]
    fn rejects_only_enabled_continuous_usage_stats() {
        for (value, accepted) in [
            (
                r#""include_usage": true, "continuous_usage_stats": true"#,
                false,
            ),
            (
                r#""include_usage": true, "continuous_usage_stats": false"#,
                true,
            ),
            (
                r#""include_usage": true, "continuous_usage_stats": null"#,
                true,
            ),
            (
                r#""include_usage": false, "continuous_usage_stats": true"#,
                true,
            ),
            (r#""continuous_usage_stats": true"#, true),
        ] {
            let options = format!(r#""stream": true, "stream_options": {{{value}}}"#);
            let chat: ChatCompletionRequest = serde_json::from_str(&format!(
                r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}], {options}}}"#
            ))
            .unwrap();
            let completion: CompletionRequest =
                serde_json::from_str(&format!(r#"{{"model": "m", "prompt": [1], {options}}}"#))
                    .unwrap();
            let prepared = prepare_grpc_completion(&completion).unwrap();
            for request in [&chat, &prepared.chat] {
                let result = chat_to_generate_request(request, vec![1], "r".into());
                assert_eq!(result.is_ok(), accepted, "{value}");
                if let Err(error) = result {
                    assert!(error.contains("continuous_usage_stats"), "{error}");
                }
            }
        }
    }

    #[test]
    fn rejects_unknown_passthrough_fields_instead_of_dropping_them() {
        let err = prepare_grpc_completion(&completion(serde_json::json!({
            "prompt": [1],
            "guided_decoding_backend": "xgrammar"
        })))
        .unwrap_err();
        assert!(err.contains("guided_decoding_backend"), "{err}");

        let chat_err = chat_to_generate_request(
            &chat(serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "guided_decoding_backend": "xgrammar"
            })),
            vec![1],
            "r".into(),
        )
        .unwrap_err();
        assert!(chat_err.contains("guided_decoding_backend"), "{chat_err}");
    }

    #[test]
    fn accepts_text_prompts_but_rejects_negative_ids() {
        // Stage 1: a text prompt lowers to `Text` for the frontend to encode,
        // on the regular-pool path only; the shared token-id lower still
        // rejects it for not being `list[int]`.
        let request = completion(serde_json::json!({"prompt": "hello"}));
        let lowered = prepare_grpc_completion_prompts(&request).unwrap();
        assert_eq!(
            lowered.prompts,
            vec![CompletionPrompt::Text("hello".to_string())]
        );
        let text = prepare_grpc_completion(&request).unwrap_err();
        assert!(text.contains("list[int]"), "{text}");

        let negative = prepare_grpc_completion(&completion(serde_json::json!({"prompt": [1, -2]})))
            .unwrap_err();
        assert!(negative.contains("non-negative"), "{negative}");
    }
}
