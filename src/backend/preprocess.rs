//! HTTP input preparation and gRPC chat rendering/tokenization.
//! Loaded models share optional L0 (exact) and L1 (prefix) encoding caches.

use crate::core::{Worker, WorkerRegistry};
use crate::kv_index::request_hash::ImagePrefix;
use crate::metrics::RouterMetrics;
use crate::policies::WorkerTokenInputs;
use http::HeaderMap;
use reqwest::Client;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::debug;

use anyhow::{anyhow, Result};
use dashmap::DashMap;
use parking_lot::RwLock;

use super::encode_cache::FrontendCache;
use super::l1_encode_cache::{L1Cache, L1CacheConfig, L1CacheStats};
use crate::tokenizer::{TokenizerCacheConfig, TokenizerCacheStats};

use super::vllm_frontend::{
    chat_request_from_openai, system_text, tool_text, user_parts, user_text, MediaPartSource,
    OpenAiChatRequest, UpstreamContentPart, VllmFrontend,
};
use crate::protocols::media::{media_part_kind, MediaModality, MediaPartKind};
use crate::protocols::spec::{
    ChatCompletionRequest, ChatMessage as SpecChatMessage, CompletionRequest, LoRAPath,
    PromptInput, ToolChoice as SpecToolChoice, ToolChoiceValue, UserMessageContent,
};
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatTool, ChatToolChoice,
    EffortValue as VllmReasoningEffort,
};

/// HTTP routing uses the worker's own render contract, not the gRPC model
/// frontend: HTTP workers can have different templates and tokenizer settings.
enum HttpKvInput {
    Direct(Arc<[Vec<u32>]>),
    Render { path: &'static str, image: bool },
}

fn dense_token_ids(value: &serde_json::Value) -> Result<Vec<u32>, &'static str> {
    let ids = value.as_array().ok_or("invalid_token_ids")?;
    if ids.is_empty() {
        return Err("empty_input");
    }
    ids.iter()
        .map(|id| {
            id.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or("invalid_token_ids")
        })
        .collect()
}

fn token_prompts(value: &serde_json::Value) -> Result<Arc<[Vec<u32>]>, &'static str> {
    let items = value.as_array().ok_or("invalid_token_ids")?;
    let prompts = if items.first().is_some_and(serde_json::Value::is_array) {
        items
            .iter()
            .map(dense_token_ids)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![dense_token_ids(value)?]
    };
    Ok(Arc::from(prompts))
}

pub(crate) const NAMED_LORA_FIELD: &str = "lora_name";
const CHAT_RENDER_PATH: &str = "/v1/chat/completions/render";

/// Explicit adapters shared by input-credit and session-binding admission.
/// Each caller decides which identities its own contract can model.
pub(crate) const ADAPTER_FIELDS: [&str; 3] =
    [NAMED_LORA_FIELD, "lora_path", "prompt_adapter_request"];

/// Whether this route's cache index can model the part's tokens. Text always
/// can; on `/v1/messages` tool, thinking and tool_result blocks render to
/// text too, unless a tool_result nests an image or document.
fn cache_indexable_part(part: &serde_json::Value, route: &str) -> bool {
    match part.get("type").and_then(serde_json::Value::as_str) {
        Some("text") => true,
        Some("tool_use" | "thinking" | "redacted_thinking") => route == "/v1/messages",
        Some("tool_result") => {
            route == "/v1/messages"
                && part
                    .get("content")
                    .and_then(serde_json::Value::as_array)
                    .is_none_or(|nested| nested.iter().all(|p| cache_indexable_part(p, route)))
        }
        _ => false,
    }
}

fn http_cache_identity(
    fields: &serde_json::Map<String, serde_json::Value>,
    route: &str,
) -> Result<(), &'static str> {
    http_cache_identity_for_render(fields, route, false).map(|_| ())
}

fn http_cache_identity_for_render(
    fields: &serde_json::Map<String, serde_json::Value>,
    route: &str,
    allow_image: bool,
) -> Result<bool, &'static str> {
    // The event index cannot identify multimodal/embedding or prompt-adapter
    // cache keys from token IDs alone. HTTP adapter names also need an explicit
    // mapping to the names carried by KV events before they can earn credit.
    for field in [
        "features",
        "prompt_embeds",
        "input_embeds",
        "input_embeddings",
        "multi_modal_data",
    ]
    .into_iter()
    .chain(ADAPTER_FIELDS)
    {
        if fields.get(field).is_some_and(|value| !value.is_null()) {
            return Err("unsupported_cache_identity");
        }
    }
    let mut image = false;
    if let Some(messages) = fields.get("messages").and_then(serde_json::Value::as_array) {
        for message in messages {
            if let Some(parts) = message.get("content").and_then(serde_json::Value::as_array) {
                for part in parts {
                    if allow_image
                        && !image
                        && part.get("type").and_then(serde_json::Value::as_str) == Some("image_url")
                    {
                        image = true;
                    } else if !cache_indexable_part(part, route) {
                        return Err("multimodal_input");
                    }
                }
            }
        }
    }
    Ok(image)
}

/// Requests whose cache-read semantics have not been verified must not earn
/// placement credit. Keep their token ids for load accounting and affinity.
pub(crate) fn http_cache_read_fallback(body: &serde_json::Value) -> Option<&'static str> {
    let Some(fields) = body.as_object() else {
        return Some("unsupported_cache_read");
    };
    cache_read_fallback(fields, false, false)
}

fn completion_lora_is_null(request: &CompletionRequest) -> bool {
    // Flattened fields serialize last, including duplicates in borrowed API requests.
    request.other.get("lora_path").map_or_else(
        || matches!(request.lora_path, None | Some(LoRAPath::Single(None))),
        serde_json::Value::is_null,
    )
}

/// Completion's worker-render contract admits only modeled extension fields.
pub(crate) fn completion_cache_read_fallback(request: &CompletionRequest) -> Option<&'static str> {
    if let Some(reason) =
        cache_read_fallback(&request.other, request.echo, request.logprobs.is_some())
    {
        return Some(reason);
    }
    if !completion_lora_is_null(request)
        || request
            .other
            .iter()
            .any(|(field, value)| !match field.as_str() {
                "add_special_tokens" => value.is_boolean(),
                "priority" => value.is_i64() || value.is_u64(),
                "truncate_prompt_tokens" => true,
                // vLLM uses this flag for response IDs and echo detokenization.
                // Its cache-read gate depends on prompt logprobs and explicit skips.
                "return_token_ids" => value.is_boolean() || value.is_null(),
                "session_id" => value.is_string() || value.is_null(),
                "lora_path" => value.is_null(),
                "extra_body" | "sampling_params" | "sampling_parameters" => {
                    value.is_null()
                        || value.as_object().is_some_and(|fields| {
                            fields.iter().all(|(field, _)| {
                                matches!(
                                    field.as_str(),
                                    "prompt_logprobs"
                                        | "skip_reading_prefix_cache"
                                        | "skip_reading_external_kv"
                                )
                            })
                        })
                }
                "vllm_xargs" => {
                    value.is_null()
                        || value.as_object().is_some_and(|args| {
                            args.iter().all(|(key, value)| {
                                key == "kv_cache_report_mode"
                                    && value.as_str() == Some("incremental")
                            })
                        })
                }
                _ => false,
            })
    {
        return Some("unsupported_cache_identity");
    }
    None
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn completion_credit_accepts_null_lora_path() {
    let mut request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "model",
        "prompt": [1, 2],
        "lora_path": null
    }))
    .unwrap();
    request.lora_path = Some(LoRAPath::Single(None));
    assert_eq!(completion_cache_read_fallback(&request), None);
    request
        .other
        .insert("lora_path".into(), serde_json::Value::Null);
    assert_eq!(completion_cache_read_fallback(&request), None);
    request.other.remove("lora_path");
    request.other.insert(
        "extra_body".into(),
        serde_json::json!({"skip_reading_prefix_cache": false}),
    );
    assert_eq!(completion_cache_read_fallback(&request), None);
    request.other.insert(
        "extra_body".into(),
        serde_json::json!({"truncate_prompt_tokens": 1}),
    );
    assert_eq!(
        completion_cache_read_fallback(&request),
        Some("unsupported_cache_identity")
    );
    request.other.remove("extra_body");
    request.lora_path = Some(LoRAPath::Single(Some("adapter".into())));
    assert_eq!(
        completion_cache_read_fallback(&request),
        Some("unsupported_cache_identity")
    );
}

fn cache_read_fallback(
    fields: &serde_json::Map<String, serde_json::Value>,
    mut echo: bool,
    mut logprobs: bool,
) -> Option<&'static str> {
    fn inspect(
        fields: &serde_json::Map<String, serde_json::Value>,
        echo: &mut bool,
        logprobs: &mut bool,
    ) -> Option<&'static str> {
        match fields.get("skip_reading_prefix_cache") {
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => {}
            Some(serde_json::Value::Bool(true)) => return Some("skip_prefix_cache"),
            Some(_) => return Some("unsupported_cache_read"),
        }
        match fields.get("skip_reading_external_kv") {
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => {}
            Some(serde_json::Value::Bool(true)) => return Some("skip_external_kv"),
            Some(_) => return Some("unsupported_cache_read"),
        }
        if fields.get("prompt_logprobs").is_some_and(|value| {
            !matches!(
                value,
                serde_json::Value::Null | serde_json::Value::Bool(false)
            )
        }) || ["prompt_logprob_token_ids", "prompt_logprob_start"]
            .iter()
            .any(|name| fields.get(*name).is_some_and(|value| !value.is_null()))
        {
            return Some("unsupported_prompt_scoring");
        }
        match fields.get("echo") {
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => {}
            Some(serde_json::Value::Bool(true)) => *echo = true,
            Some(_) => return Some("unsupported_cache_read"),
        }
        *logprobs |= ["logprobs", "top_logprobs"].iter().any(|name| {
            fields.get(*name).is_some_and(|value| {
                !matches!(
                    value,
                    serde_json::Value::Null | serde_json::Value::Bool(false)
                )
            })
        });
        match fields.get("cache_salt") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::String(salt)) if salt.is_empty() => {}
            Some(serde_json::Value::String(_)) => return Some("cache_salt"),
            Some(_) => return Some("unsupported_cache_identity"),
        }
        for name in ["extra_body", "sampling_params", "sampling_parameters"] {
            if let Some(value) = fields.get(name).filter(|value| !value.is_null()) {
                let Some(fields) = value.as_object() else {
                    return Some("unsupported_cache_read");
                };
                if let Some(reason) = inspect(fields, echo, logprobs) {
                    return Some(reason);
                }
            }
        }
        None
    }
    inspect(fields, &mut echo, &mut logprobs)
        .or_else(|| (echo && logprobs).then_some("unsupported_prompt_scoring"))
}

fn http_kv_input(
    body: &serde_json::Value,
    route: &str,
    allow_image: bool,
) -> Result<HttpKvInput, &'static str> {
    let image = match body.as_object() {
        Some(fields) => http_cache_identity_for_render(
            fields,
            route,
            allow_image && route == "/v1/chat/completions",
        )?,
        None => false,
    };
    let path = match route {
        "/v1/completions" => {
            if body
                .get("truncate_prompt_tokens")
                .is_none_or(serde_json::Value::is_null)
                && body.get("suffix").is_none_or(serde_json::Value::is_null)
            {
                if let Some(items) = body.get("prompt").and_then(serde_json::Value::as_array) {
                    if items.is_empty() {
                        return Err("empty_input");
                    }
                    if items[0].is_number() || items[0].is_array() {
                        return Ok(HttpKvInput::Direct(token_prompts(&body["prompt"])?));
                    }
                }
            }
            "/v1/completions/render"
        }
        "/v1/chat/completions" => CHAT_RENDER_PATH,
        "/v1/responses" => {
            if body
                .get("previous_response_id")
                .is_some_and(|value| !value.is_null())
            {
                return Err("stateful_input");
            }
            "/v1/responses/render"
        }
        "/generate" => {
            // Text/prompt take precedence over input_ids on the native route.
            if ["text", "prompt"]
                .iter()
                .any(|field| body.get(field).is_some_and(|value| !value.is_null()))
            {
                return Err("unsupported_input");
            }
            return Ok(HttpKvInput::Direct(token_prompts(&body["input_ids"])?));
        }
        "/inference/v1/generate" => {
            return Ok(HttpKvInput::Direct(Arc::from(vec![dense_token_ids(
                &body["token_ids"],
            )?])))
        }
        // Same render contract as chat; without it, /tokenize takes the chat
        // form vLLM itself converts text only Messages bodies into.
        "/v1/messages" => "/v1/messages/render",
        _ => return Err("unsupported_route"),
    };
    Ok(HttpKvInput::Render { path, image })
}

/// Whether pricing needs a backend `/render`: a string/chat body does, a
/// direct token-id input does not.
pub(crate) fn http_input_requires_render(body: &serde_json::Value, route: &str) -> bool {
    matches!(
        http_kv_input(body, route, true),
        Ok(HttpKvInput::Render { .. })
    )
}

/// Backend-effective prompts, shared by colocated and PD routing policies.
#[derive(Clone)]
pub(crate) struct HttpTokenInput {
    pub prompts: Arc<[Vec<u32>]>,
    pub image: Option<ImagePrefix>,
    pub source: &'static str,
}

/// Adapter and embedding fields still have no cache identity. Multimodal
/// parts are already in the supplied token ids, so they stay scoreable.
pub(crate) fn router_cache_identity(body: &serde_json::Value) -> Result<(), &'static str> {
    let Some(fields) = body.as_object() else {
        return Ok(());
    };
    for field in [
        "features",
        "prompt_embeds",
        "input_embeds",
        "input_embeddings",
        "multi_modal_data",
    ]
    .into_iter()
    .chain(ADAPTER_FIELDS)
    {
        if fields.get(field).is_some_and(|value| !value.is_null()) {
            return Err("unsupported_cache_identity");
        }
    }
    Ok(())
}

/// The router's own token ids for `grpc://` pools, which take token ids and
/// serve no `/tokenize`. Every backend gets the same ids it will be sent.
pub(crate) fn router_token_inputs(
    urls: impl IntoIterator<Item = String>,
    body: &serde_json::Value,
    prompts: &Arc<[Vec<u32>]>,
) -> std::collections::HashMap<String, Result<HttpTokenInput, &'static str>> {
    let input = router_cache_identity(body).map(|()| HttpTokenInput {
        prompts: prompts.clone(),
        image: None,
        source: "prepared",
    });
    urls.into_iter().map(|url| (url, input.clone())).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_http_token_inputs(
    client: &Client,
    registry: Option<&WorkerRegistry>,
    mut urls: Vec<String>,
    body: &serde_json::Value,
    route: &str,
    headers: Option<&HeaderMap>,
    api_key: Option<&str>,
    budget: Duration,
    render_images: bool,
) -> std::collections::HashMap<String, Result<HttpTokenInput, &'static str>> {
    use futures_util::{stream, StreamExt};
    urls.sort();
    urls.dedup();
    let input = match http_kv_input(body, route, render_images) {
        Ok(input) => input,
        Err(reason) => return urls.into_iter().map(|url| (url, Err(reason))).collect(),
    };
    if let HttpKvInput::Direct(prompts) = input {
        return urls
            .into_iter()
            .map(|url| {
                (
                    url,
                    Ok(HttpTokenInput {
                        prompts: prompts.clone(),
                        image: None,
                        source: "token_ids",
                    }),
                )
            })
            .collect();
    }
    let HttpKvInput::Render { path, image } = input else {
        unreachable!()
    };
    let image_body = image.then(|| {
        let mut payload = body.clone();
        payload["mm_payload"] = "none".into();
        payload
    });
    let render_body = image_body.as_ref().unwrap_or(body);
    let expected_prompts = if route == "/v1/completions" {
        body.get("prompt")
            .and_then(serde_json::Value::as_array)
            .filter(|items| {
                items
                    .first()
                    .is_some_and(|item| item.is_string() || item.is_array())
            })
            .map_or(1, Vec::len)
    } else {
        1
    };
    let tokenize_fallback = std::sync::OnceLock::new();
    let cache_scope = preparation_cache_scope(registry, headers, api_key);
    // Probes run at most eight at a time under one shared deadline; a worker
    // whose probe starts after it, or never starts, is reported as a timeout.
    let mut inputs: std::collections::HashMap<_, _> = urls
        .iter()
        .map(|url| (url.clone(), Err("preparation_timeout")))
        .collect();
    let deadline = tokio::time::Instant::now() + budget;
    let results = stream::iter(urls)
        .map(|url| {
            let tokenize_fallback = &tokenize_fallback;
            async move {
                // `buffer_unordered` builds queued futures before polling them,
                // so check the deadline when the probe actually starts.
                if tokio::time::Instant::now() >= deadline {
                    return (url, Err("preparation_timeout"));
                }
                let result = async {
                    let (prompts, source, image) = match http_input_json(
                        client,
                        cache_scope,
                        &url,
                        path,
                        render_body,
                        (headers, api_key),
                        deadline,
                    )
                    .await
                    {
                        Ok(rendered) if image => {
                            let (tokens, image) = http_rendered_image(&rendered)?;
                            (Arc::from(vec![tokens]), "render", Some(image))
                        }
                        Ok(rendered) => (http_rendered_tokens(&rendered)?, "render", None),
                        Err("render_unavailable") if !image => {
                            let requests = tokenize_fallback
                                .get_or_init(|| http_tokenize_fallback(body, route))
                                .as_ref()
                                .ok_or("render_unavailable")?;
                            let prompts = http_tokenize_prompts(
                                client,
                                cache_scope,
                                &url,
                                requests,
                                headers,
                                api_key,
                                deadline,
                            )
                            .await?;
                            (Arc::from(prompts), "tokenize", None)
                        }
                        Err(reason) => return Err(reason),
                    };
                    if prompts.len() != expected_prompts {
                        return Err("invalid_preparation_response");
                    }
                    Ok(HttpTokenInput {
                        prompts,
                        source,
                        image,
                    })
                }
                .await;
                (url, settle_at_deadline(result, deadline))
            }
        })
        .buffer_unordered(8);
    futures_util::pin_mut!(results);
    while let Ok(Some((url, result))) = tokio::time::timeout_at(deadline, results.next()).await {
        inputs.insert(url, result);
    }
    inputs
}

fn preparation_cache_scope<'a>(
    registry: Option<&'a WorkerRegistry>,
    headers: Option<&HeaderMap>,
    api_key: Option<&str>,
) -> Option<(&'a WorkerRegistry, u64)> {
    // A forwarded credential can change the response at the same URL.
    registry
        .filter(|_| api_key.is_some() || !headers.is_some_and(|h| h.contains_key("authorization")))
        .map(|registry| (registry, registry.revision()))
}

/// All candidates must have a recorded missing chat render route in the
/// current worker registry revision, including workers that may become healthy.
pub(crate) fn chat_render_endpoints_missing(
    registry: &WorkerRegistry,
    workers: &[Arc<dyn Worker>],
    headers: Option<&HeaderMap>,
    api_key: Option<&str>,
) -> bool {
    // Typed chat forwards the caller's Authorization and never installs the
    // configured worker key on the inference request. A probe made with that
    // key therefore cannot establish that the real request sees the same 404.
    if api_key.is_some() {
        return false;
    }
    preparation_cache_scope(Some(registry), headers, api_key).is_some_and(|(registry, revision)| {
        !workers.is_empty()
            && workers.iter().all(|worker| {
                let endpoint = format!(
                    "{}{CHAT_RENDER_PATH}",
                    worker.base_url().trim_end_matches('/')
                );
                registry.preparation_endpoint_missing(&endpoint, revision)
            })
            && registry.revision() == revision
    })
}

/// Reports a probe that finishes at or after the shared deadline as a timeout.
/// A body can arrive just before expiry and JSON decoding and normalization can
/// then run past it in the same poll; `timeout_at` accepts a ready result, so
/// without this check a late probe could still earn cache credit.
fn settle_at_deadline<T>(
    result: Result<T, &'static str>,
    deadline: tokio::time::Instant,
) -> Result<T, &'static str> {
    match result {
        Ok(_) if tokio::time::Instant::now() >= deadline => Err("preparation_timeout"),
        other => other,
    }
}

/// Runs the `/tokenize` fallback for one worker under the shared preparation
/// deadline.
async fn http_tokenize_prompts(
    client: &reqwest::Client,
    cache_scope: Option<(&WorkerRegistry, u64)>,
    url: &str,
    requests: &[serde_json::Value],
    headers: Option<&http::HeaderMap>,
    api_key: Option<&str>,
    deadline: tokio::time::Instant,
) -> Result<Vec<Vec<u32>>, &'static str> {
    let mut prompts = Vec::with_capacity(requests.len());
    for request in requests {
        let tokenized = http_input_json(
            client,
            cache_scope,
            url,
            "/tokenize",
            request,
            (headers, api_key),
            deadline,
        )
        .await?;
        let ids = dense_token_ids(&tokenized["tokens"])?;
        if tokenized["count"].as_u64() != Some(ids.len() as u64)
            || tokenized["max_model_len"]
                .as_u64()
                .is_some_and(|limit| ids.len() as u64 > limit)
        {
            return Err("invalid_preparation_response");
        }
        prompts.push(ids);
    }
    Ok(prompts)
}

async fn http_input_json(
    client: &reqwest::Client,
    cache_scope: Option<(&WorkerRegistry, u64)>,
    base: &str,
    path: &str,
    body: &(impl serde::Serialize + ?Sized),
    (headers, api_key): (Option<&http::HeaderMap>, Option<&str>),
    deadline: tokio::time::Instant,
) -> Result<serde_json::Value, &'static str> {
    let endpoint = format!("{}{path}", base.trim_end_matches('/'));
    if cache_scope.is_some_and(|(registry, revision)| {
        registry.preparation_endpoint_missing(&endpoint, revision)
    }) {
        return Err("render_unavailable");
    }
    let mut request = client.post(endpoint.as_str()).json(body);
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    } else if let Some(value) = headers.and_then(|headers| headers.get("authorization")) {
        request = request.header("authorization", value);
    }
    // `.json(body)` serializes synchronously, so read the clock only after the
    // request is built; a large body must not start a probe past the deadline.
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err("preparation_timeout");
    }
    let request = request.timeout(remaining);
    let response = crate::otel_http::send_request(request)
        .await
        .map_err(|error| {
            if error.is_timeout() {
                "preparation_timeout"
            } else {
                "preparation_unavailable"
            }
        })?;
    match response.status() {
        reqwest::StatusCode::NOT_FOUND => {
            if let Some((registry, revision)) = cache_scope {
                let original_url = reqwest::Url::parse(&endpoint);
                if original_url.is_ok_and(|url| response.url() == &url)
                    && is_missing_fastapi_route(response).await
                {
                    registry.remember_missing_preparation_endpoint(endpoint, revision);
                }
            }
            return Err("render_unavailable");
        }
        reqwest::StatusCode::FORBIDDEN => {
            let original_url = reqwest::Url::parse(&endpoint);
            let same_url = original_url.is_ok_and(|url| response.url() == &url);
            if !is_disabled_scale_out(response).await {
                return Err("preparation_rejected");
            }
            if let Some((registry, revision)) = cache_scope.filter(|_| same_url) {
                registry.remember_missing_preparation_endpoint(endpoint, revision);
            }
            return Err("render_unavailable");
        }
        reqwest::StatusCode::METHOD_NOT_ALLOWED | reqwest::StatusCode::NOT_IMPLEMENTED => {
            return Err("render_unavailable")
        }
        status if !status.is_success() => return Err("preparation_rejected"),
        _ => {}
    }
    response.json().await.map_err(|error| {
        if error.is_timeout() {
            "preparation_timeout"
        } else {
            "invalid_preparation_response"
        }
    })
}

/// FastAPI returns a small `detail` object for an unregistered route. vLLM
/// reports an unknown model in an `error` object. An ambiguous 404 still
/// allows fallback for this request but cannot disable later probes.
async fn is_missing_fastapi_route(response: reqwest::Response) -> bool {
    small_error_body(response)
        .await
        .is_some_and(|body| body == serde_json::json!({"detail": "Not Found"}))
}

/// vLLM 0.32+ registers the render routes but refuses them with this error
/// unless it runs with `--enable-scale-out`. Any other 403 is a real refusal.
async fn is_disabled_scale_out(response: reqwest::Response) -> bool {
    small_error_body(response).await.is_some_and(|body| {
        body["error"]["type"] == "PermissionDeniedError"
            && body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.starts_with("Scale-out endpoints are disabled"))
    })
}

async fn small_error_body(response: reqwest::Response) -> Option<serde_json::Value> {
    const MAX_ROUTE_ERROR_BYTES: u64 = 256;
    if response.content_length()? > MAX_ROUTE_ERROR_BYTES {
        return None;
    }
    serde_json::from_slice(&response.bytes().await.ok()?).ok()
}

/// The body of vLLM 0.32+ for a render route without `--enable-scale-out`.
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) fn disabled_scale_out_response() -> axum::response::Response {
    use axum::response::IntoResponse;
    let error = serde_json::json!({"error": {
        "message": "Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out to enable them.",
        "type": "PermissionDeniedError", "param": null, "code": 403,
    }});
    (axum::http::StatusCode::FORBIDDEN, axum::Json(error)).into_response()
}

/// Text of a Messages content value, mirroring vLLM's Anthropic conversion:
/// a string stays as is, text blocks become chat text parts. Any other block
/// (image, tool_use, tool_result, thinking) has no exact chat form here.
fn messages_text_parts(content: &serde_json::Value) -> Option<Vec<String>> {
    match content {
        serde_json::Value::String(text) => Some(vec![text.clone()]),
        serde_json::Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| {
                if block.get("type").and_then(serde_json::Value::as_str) != Some("text") {
                    return Some(None);
                }
                match block.get("text").and_then(serde_json::Value::as_str) {
                    Some("") | None => None,
                    Some(text) => Some(Some(text.to_owned())),
                }
            })
            .collect(),
        _ => None,
    }
}

/// Text only Messages body as the chat messages vLLM renders for it.
/// Inline system turns are declined: vLLM may merge them into the leading
/// system prompt depending on the chat template.
fn messages_as_chat(body: &serde_json::Value) -> Option<Vec<serde_json::Value>> {
    const BILLING: &str = "x-anthropic-billing-header";
    let mut out = Vec::new();
    if let Some(system) = body.get("system").filter(|value| !value.is_null()) {
        // vLLM preserves a string system verbatim; billing metadata is only
        // removed when converting a list of system text blocks.
        let text: String = match system {
            serde_json::Value::String(text) => text.clone(),
            _ => messages_text_parts(system)?
                .into_iter()
                .filter(|text| !text.starts_with(BILLING))
                .collect(),
        };
        if !text.is_empty() {
            out.push(serde_json::json!({"role": "system", "content": text}));
        }
    }
    for message in body.get("messages")?.as_array()? {
        let role = message.get("role")?.as_str()?;
        if !matches!(role, "user" | "assistant") {
            return None;
        }
        let content = message.get("content")?;
        let parts = messages_text_parts(content)?;
        let content = match (content, parts.as_slice()) {
            (serde_json::Value::String(text), _) => serde_json::Value::from(text.as_str()),
            (_, []) => {
                if role == "user" {
                    continue;
                }
                out.push(serde_json::json!({"role": role}));
                continue;
            }
            (_, [text]) => serde_json::Value::from(text.as_str()),
            (_, parts) => parts
                .iter()
                .map(|text| serde_json::json!({"type": "text", "text": text}))
                .collect(),
        };
        out.push(serde_json::json!({"role": role, "content": content}));
    }
    (!out.is_empty()).then_some(out)
}

pub(crate) fn http_tokenize_fallback(
    body: &serde_json::Value,
    route: &str,
) -> Option<Vec<serde_json::Value>> {
    // /tokenize has fewer fields than generation in vLLM 0.30. Complex chat
    // must use /render; silently dropping tool/template options is not exact.
    for field in [
        "truncate_prompt_tokens",
        "suffix",
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "response_format",
        "reasoning_effort",
        "documents",
    ] {
        if body.get(field).is_some_and(|value| !value.is_null()) {
            return None;
        }
    }
    let mut payload = serde_json::Map::new();
    for field in [
        "model",
        "add_special_tokens",
        "chat_template",
        "chat_template_kwargs",
        "add_generation_prompt",
        "continue_final_message",
    ] {
        if let Some(value) = body.get(field).filter(|value| !value.is_null()) {
            payload.insert(field.into(), value.clone());
        }
    }
    match route {
        "/v1/completions" => {
            let prompts = match body.get("prompt")? {
                serde_json::Value::String(text) => vec![text.as_str()],
                serde_json::Value::Array(items) => items
                    .iter()
                    .map(serde_json::Value::as_str)
                    .collect::<Option<Vec<_>>>()?,
                _ => return None,
            };
            Some(
                prompts
                    .into_iter()
                    .map(|prompt| {
                        let mut payload = payload.clone();
                        payload.insert("prompt".into(), prompt.into());
                        serde_json::Value::Object(payload)
                    })
                    .collect(),
            )
        }
        "/v1/chat/completions" => {
            let messages = body.get("messages")?.as_array()?;
            if messages.iter().any(|message| {
                ["tool_calls", "function_call"]
                    .iter()
                    .any(|field| message.get(field).is_some_and(|value| !value.is_null()))
            }) {
                return None;
            }
            payload.insert("messages".into(), body["messages"].clone());
            Some(vec![serde_json::Value::Object(payload)])
        }
        "/v1/messages" => {
            // Top-level tools (and tool_choice) were declined above: a text-only turn
            // can carry them, and /tokenize cannot render their converted schemas.
            // thinking and output_config change the chat template (reasoning_effort /
            // enable_thinking on the worker). /tokenize cannot reproduce that, so decline
            // and wait for /v1/messages/render instead of hashing the wrong prefix.
            if ["thinking", "output_config"]
                .iter()
                .any(|field| body.get(field).is_some_and(|value| !value.is_null()))
            {
                return None;
            }
            // Native Messages honors only `model` and `chat_template_kwargs` from the
            // generic /tokenize fields; chat-only controls such as add_generation_prompt,
            // chat_template and continue_final_message are ignored there, so forwarding
            // them would hash a different rendered prompt than the real request.
            payload.retain(|field, _| matches!(field.as_str(), "model" | "chat_template_kwargs"));
            payload.insert("messages".into(), messages_as_chat(body)?.into());
            Some(vec![serde_json::Value::Object(payload)])
        }
        _ => None,
    }
}

fn http_rendered_tokens(body: &serde_json::Value) -> Result<Arc<[Vec<u32>]>, &'static str> {
    let items = match body {
        serde_json::Value::Array(items) => items.iter().collect::<Vec<_>>(),
        item => vec![item],
    };
    if items.is_empty() {
        return Err("empty_input");
    }
    let prompts = items
        .into_iter()
        .map(|item| {
            if item.get("features").is_some_and(|value| !value.is_null()) {
                return Err("multimodal_input");
            }
            dense_token_ids(&item["token_ids"])
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::from(prompts))
}

fn http_rendered_image(body: &serde_json::Value) -> Result<(Vec<u32>, ImagePrefix), &'static str> {
    let tokens = dense_token_ids(&body["token_ids"])?;
    let features = &body["features"];
    let image = (|| {
        let hashes = features["mm_hashes"].as_object()?;
        let placeholders = features["mm_placeholders"].as_object()?;
        if hashes.len() != 1 || placeholders.len() != 1 {
            return None;
        }
        let [hash] = hashes.get("image")?.as_array()?.as_slice() else {
            return None;
        };
        let [placement] = placeholders.get("image")?.as_array()?.as_slice() else {
            return None;
        };
        ImagePrefix::new(
            hash.as_str()?,
            placement["offset"].as_u64()?.try_into().ok()?,
            placement["length"].as_u64()?.try_into().ok()?,
            tokens.len(),
        )
    })()
    .ok_or("invalid_image_cache_identity")?;
    Ok((tokens, image))
}

/// Even explicit IDs need the Worker's render when it applies a suffix or truncation.
pub(crate) fn completion_ids_need_render(request: &CompletionRequest) -> bool {
    let suffix_is_null = request
        .other
        .get("suffix")
        .map_or(request.suffix.is_none(), serde_json::Value::is_null);
    !suffix_is_null
        || request
            .other
            .get("truncate_prompt_tokens")
            .is_some_and(|value| !value.is_null())
}

/// Prepare request-local token evidence without serializing the completion.
/// A non-Direct plan returns no evidence and must not complete a preparation
/// OnceCell: a later retry may need the ordinary Worker preparation path.
pub(crate) fn prepare_completion_direct_inputs(
    request: &CompletionRequest,
    workers: &[Arc<dyn Worker>],
) -> Option<WorkerTokenInputs> {
    http_cache_identity(&request.other, "/v1/completions").ok()?;
    if !completion_lora_is_null(request) || completion_ids_need_render(request) {
        return None;
    }
    let prompts = if let Some(prompt) = request.other.get("prompt") {
        token_prompts(prompt).ok()?
    } else {
        let prompts = match &request.prompt {
            PromptInput::IntArray(ids) => std::slice::from_ref(ids),
            PromptInput::IntBatch(prompts) => prompts.as_slice(),
            _ => return None,
        };
        if prompts.is_empty() || prompts.iter().any(Vec::is_empty) {
            return None;
        }
        Arc::from(
            prompts
                .iter()
                .map(|ids| ids.iter().map(|&id| u32::try_from(id).ok()).collect())
                .collect::<Option<Vec<Vec<u32>>>>()?,
        )
    };
    Some(
        workers
            .iter()
            .map(|worker| (worker.base_url().to_owned(), prompts.clone()))
            .collect(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_http_kv_inputs(
    client: &Client,
    registry: &WorkerRegistry,
    workers: &[Arc<dyn Worker>],
    headers: Option<&HeaderMap>,
    body: &serde_json::Value,
    route: &str,
    api_key: Option<&str>,
    budget: Duration,
    render_images: bool,
) -> WorkerTokenInputs {
    let urls = workers
        .iter()
        .map(|worker| worker.base_url().to_owned())
        .collect();
    let results = prepare_http_token_inputs(
        client,
        Some(registry),
        urls,
        body,
        route,
        headers,
        api_key,
        budget,
        render_images,
    )
    .await;
    let mut inputs = WorkerTokenInputs::new();
    for (url, result) in results {
        match result {
            Ok(input) => {
                RouterMetrics::record_kv_routing_input("http", input.source);
                if let Some(image) = input.image {
                    inputs.insert_image(url, input.prompts, image);
                } else {
                    inputs.insert(url, input.prompts);
                }
            }
            Err(reason) => {
                RouterMetrics::record_kv_routing_input("http", reason);
                debug!(worker = %url, reason, "Prefix input preparation failed");
            }
        }
    }
    inputs
}

#[derive(Clone)]
enum Frontend {
    Vllm(Arc<VllmFrontend>),
    /// Integration-test pin: fake ids, still not this repo’s tokenizer.
    TestIds(Vec<u32>),
}

/// Loads each model once and optionally shares an L0 budget across models.
#[derive(Clone)]
pub struct TokenizerCache {
    pinned: Arc<RwLock<Option<Frontend>>>,
    by_model: Arc<DashMap<String, Arc<VllmFrontend>>>,
    load_lock: Arc<tokio::sync::Mutex<()>>,
    encoding_cache: Option<Arc<FrontendCache>>,
    l1_cache: Option<Arc<L1Cache>>,
}

impl std::fmt::Debug for TokenizerCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerCache").finish()
    }
}

impl Default for TokenizerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenizerCache {
    pub fn new() -> Self {
        Self {
            pinned: Arc::new(RwLock::new(None)),
            by_model: Arc::new(DashMap::new()),
            load_lock: Arc::new(tokio::sync::Mutex::new(())),
            encoding_cache: None,
            l1_cache: None,
        }
    }

    /// Enable L0 with a shared budget across models.
    pub fn with_encoding_cache(config: TokenizerCacheConfig) -> Result<Self> {
        Self::with_caches(Some(config), None)
    }

    /// Enable L0 and/or L1, each with one budget shared across models.
    pub fn with_caches(
        l0: Option<TokenizerCacheConfig>,
        l1: Option<L1CacheConfig>,
    ) -> Result<Self> {
        Ok(Self {
            encoding_cache: l0.map(FrontendCache::new).transpose()?.map(Arc::new),
            l1_cache: l1.map(L1Cache::new).transpose()?.map(Arc::new),
            ..Self::new()
        })
    }

    /// L0 stats across models, or None when disabled.
    pub fn encoding_cache_stats(&self) -> Option<TokenizerCacheStats> {
        self.encoding_cache.as_ref().map(|cache| cache.stats())
    }

    /// L1 stats across models, or None when disabled.
    pub fn l1_cache_stats(&self) -> Option<L1CacheStats> {
        self.l1_cache.as_ref().map(|cache| cache.stats())
    }

    /// Tests only: bypass model loading by returning these fake prompt ids.
    pub fn pin_test_token_ids(&self, token_ids: Vec<u32>) {
        *self.pinned.write() = Some(Frontend::TestIds(token_ids));
    }

    pub async fn resolve(&self, model: Option<&str>) -> Result<FrontendHandle> {
        if let Some(pinned) = self.pinned.read().clone() {
            return Ok(FrontendHandle::new(pinned));
        }
        let (key, source) = model_resolution(model)?;
        if let Some(hit) = self.by_model.get(&key) {
            return Ok(FrontendHandle::new(Frontend::Vllm(hit.clone())));
        }
        // Loading a tokenizer is expensive. Re-check under a single-flight
        // lock so a cold burst does not load the same model N times.
        let _load_guard = self.load_lock.lock().await;
        if let Some(hit) = self.by_model.get(&key) {
            return Ok(FrontendHandle::new(Frontend::Vllm(hit.clone())));
        }
        let frontend = Arc::new(
            VllmFrontend::load(
                &source,
                Default::default(),
                self.encoding_cache.clone(),
                self.l1_cache.clone(),
            )
            .await
            .map_err(|e| anyhow!("vllm-chat load {source} for key {key}: {e}"))?,
        );
        self.by_model.insert(key, frontend.clone());
        Ok(FrontendHandle::new(Frontend::Vllm(frontend)))
    }
}

fn model_resolution(request_model: Option<&str>) -> Result<(String, String)> {
    let request_model = request_model
        .map(str::trim)
        .filter(|model| !model.is_empty());
    let tokenizer_override = std::env::var("VLLM_ROUTER_TOKENIZER")
        .ok()
        .filter(|value| !value.is_empty())
        .map(|tok| {
            let path = Path::new(&tok);
            if path.is_dir() {
                return Ok(tok);
            }
            if path.is_file() {
                return path
                    .parent()
                    .filter(|parent| parent.is_dir())
                    .map(|parent| parent.to_string_lossy().into_owned())
                    .ok_or_else(|| anyhow!("VLLM_ROUTER_TOKENIZER has no model directory: {tok}"));
            }
            Err(anyhow!(
                "VLLM_ROUTER_TOKENIZER is not a local model directory or tokenizer file: {tok}"
            ))
        })
        .transpose()?;
    let model_override = std::env::var("VLLM_ROUTER_MODEL")
        .ok()
        .filter(|value| !value.is_empty());
    let source = tokenizer_override
        .or(model_override)
        .or_else(|| request_model.map(str::to_string))
        .ok_or_else(|| anyhow!("grpc worker requires request.model or VLLM_ROUTER_MODEL"))?;
    // Environment variables select where to load frontend assets from; the
    // request model remains the cache identity so aliases do not collapse into
    // one global key in multi-model routing.
    let key = request_model
        .map(str::to_string)
        .unwrap_or_else(|| source.clone());
    Ok((key, source))
}

#[derive(Clone)]
pub struct FrontendHandle {
    frontend: Frontend,
    // Only `frontend` is cached. Each resolve creates a fresh handle for
    // request-local state, preserving the public PreparedRequest fields.
    pub(crate) media: Option<super::frontend::MediaState>,
    pub(crate) output_chat: Option<Arc<vllm_chat::ChatRequest>>,
    pub(crate) engine_reasoning_gate: Option<Arc<super::pb::EngineReasoningGate>>,
    // Pin the checked connection(s) only on this attempt's copy.
    pub(crate) checked_channels: Option<Arc<[(String, tonic::transport::Channel)]>>,
}

impl FrontendHandle {
    fn new(frontend: Frontend) -> Self {
        Self {
            frontend,
            media: None,
            output_chat: None,
            engine_reasoning_gate: None,
            checked_channels: None,
        }
    }

    pub fn tokenizer(&self) -> Option<super::vllm_frontend::DynTokenizer> {
        match &self.frontend {
            Frontend::Vllm(frontend) => Some(frontend.tokenizer()),
            Frontend::TestIds(_) => None,
        }
    }

    pub(crate) fn reasoning_parser_name(&self) -> Option<&str> {
        match &self.frontend {
            Frontend::Vllm(frontend) => frontend.reasoning_parser_name(),
            Frontend::TestIds(_) => None,
        }
    }

    pub(crate) fn chat_output_processor(
        &self,
        mut request: vllm_chat::ChatRequest,
        prompt_token_ids: &[u32],
    ) -> Result<vllm_chat::DynChatOutputProcessor> {
        match &self.frontend {
            Frontend::Vllm(frontend) => {
                let mut processor = frontend.chat_output_processor(&mut request)?;
                processor.initialize(prompt_token_ids)?;
                Ok(processor)
            }
            Frontend::TestIds(_) => Err(anyhow!(
                "structured gRPC chat requires model frontend assets"
            )),
        }
    }

    /// Build constraints from the final prompt, after any truncation.
    pub(crate) fn apply_chat_output_grammar(
        &self,
        request: &mut ChatCompletionRequest,
        chat: &vllm_chat::ChatRequest,
        prompt_token_ids: &[u32],
    ) -> Result<Option<bool>> {
        use vllm_engine_core_client::protocol::structured_outputs::{
            StructuredOutputBackend, StructuredOutputConstraint,
        };

        let answer = chat.sampling_params.structured_outputs.as_ref();
        if let Some(answer) = answer {
            // Without active tools the worker applies the original constraint
            // after reasoning. Only auto tools need a composed grammar.
            if !chat.tool_context.parsing_enabled() {
                return Ok(None);
            }
            if !matches!(chat.tool_choice(), ChatToolChoice::Auto) {
                return Err(anyhow!("an answer constraint requires auto tool choice"));
            }
            if matches!(
                answer.constraint,
                StructuredOutputConstraint::StructuralTag(_)
            ) {
                return Err(anyhow!("cannot combine a custom structural tag with tools"));
            }
            answer.validate()?;
            StructuredOutputBackend::Xgrammar.check_supported(&answer.constraint)?;
        }
        let grammar = self
            .chat_output_processor(chat.clone(), prompt_token_ids)?
            .build_output_grammar()?;
        let Some(grammar) = grammar else {
            if answer.is_some() {
                return Err(anyhow!(
                    "this parser cannot combine tools and an answer constraint"
                ));
            }
            let required = chat.tool_context.parsing_enabled()
                && (matches!(
                    chat.tool_choice(),
                    ChatToolChoice::Required | ChatToolChoice::Function { .. }
                ) || chat
                    .callable_tools()
                    .iter()
                    .any(|tool| tool.strict == Some(true)));
            if required {
                return Err(anyhow!(
                    "this model's gRPC parser cannot enforce required, named or strict tool calls"
                ));
            }
            return Ok(None);
        };
        // Send only the composed structural tag on the wire.
        request.response_format = None;
        request.regex = None;
        request.ebnf = None;
        let reasoning_ended = matches!(
            grammar.coverage,
            vllm_parser::output_grammar::GrammarCoverage::FromTokenZero
        )
        .then_some(true);
        let tag =
            xgrammar_structural_tag::format::StructuralTag::new(grammar.format).to_json_string()?;
        request.structured_outputs = Some(crate::protocols::spec::StructuredOutputsParams {
            structural_tag: Some(tag),
            ..Default::default()
        });
        Ok(reasoning_ended)
    }

    pub fn default_temperature(&self) -> Result<Option<f32>> {
        match &self.frontend {
            Frontend::Vllm(frontend) => frontend.default_temperature(),
            Frontend::TestIds(_) => Ok(None),
        }
    }

    /// See [`VllmFrontend::media_marker`].
    pub fn media_marker(&self, modality: MediaModality) -> Option<Vec<u32>> {
        match &self.frontend {
            Frontend::Vllm(frontend) => frontend.media_marker(modality),
            // Synthetic marker IDs for pinned integration-test prompts.
            Frontend::TestIds(_) => match modality {
                MediaModality::Image => Some(vec![1]),
                MediaModality::Video => Some(vec![2]),
                MediaModality::Audio => Some(vec![3]),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct TokenizeOut {
    pub token_ids: Arc<[u32]>,
    pub adapt_ms: f64,
    pub template_ms: f64,
    pub encode_ms: f64,
    pub encode_backend: &'static str,
    /// Prompt tokens served by L0 or L1 instead of the tokenizer.
    pub cached_tokens: usize,
}

impl TokenizeOut {
    pub fn frontend_ms(&self) -> f64 {
        self.adapt_ms + self.template_ms + self.encode_ms
    }
}

/// Whether this chat needs structured output rather than the legacy text adapter.
pub(crate) fn needs_chat_output(request: &ChatCompletionRequest) -> bool {
    (request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        && !matches!(
            request.tool_choice,
            Some(SpecToolChoice::Value(ToolChoiceValue::None))
        ))
        || request.reasoning_effort.is_some()
}

fn pinned_test_tokenize(frontend: &FrontendHandle) -> Option<Result<TokenizeOut>> {
    match &frontend.frontend {
        Frontend::TestIds(ids) => Some(if ids.is_empty() {
            Err(anyhow!("pinned test token_ids are empty"))
        } else {
            Ok(TokenizeOut {
                token_ids: Arc::from(ids.clone()),
                adapt_ms: 0.0,
                template_ms: 0.0,
                encode_ms: 0.0,
                encode_backend: "test-pin",
                cached_tokens: 0,
            })
        }),
        Frontend::Vllm(_) => None,
    }
}

/// Tokenize for the plain gRPC adapter. Parsed chat also needs request-local
/// processor state, so use `EngineFrontend::prepare` for tools and reasoning.
pub fn tokenize_chat_request_timed(
    request: &ChatCompletionRequest,
    frontend: &FrontendHandle,
) -> Result<TokenizeOut> {
    if needs_chat_output(request) && !matches!(frontend.frontend, Frontend::TestIds(_)) {
        return Err(anyhow!(
            "active tools or reasoning_effort require EngineFrontend::prepare"
        ));
    }
    tokenize_chat_request_for_count_timed(request, frontend)
}

/// gRPC EPD only: user media parts render as template markers. Also returns
/// the renderer's media order (`None` = request order).
pub fn tokenize_chat_request_with_media(
    request: &ChatCompletionRequest,
    frontend: &FrontendHandle,
) -> Result<(TokenizeOut, Option<Vec<MediaPartSource>>)> {
    if let Some(pinned) = pinned_test_tokenize(frontend) {
        return pinned.map(|out| (out, None));
    }
    if needs_chat_output(request) {
        return Err(anyhow!(
            "active tools or reasoning_effort require EngineFrontend::prepare_with_media"
        ));
    }
    match &frontend.frontend {
        Frontend::TestIds(_) => unreachable!("pinned frontend handled above"),
        Frontend::Vllm(vllm) => tokenize_vllm(request, vllm, true),
    }
}

type TemplateKwargs = std::collections::HashMap<String, serde_json::Value>;

/// Keep rendering parameters only until the engine gate is built.
pub(crate) struct ChatPreparation {
    pub tokenized: TokenizeOut,
    pub output_chat: Option<Arc<vllm_chat::ChatRequest>>,
    pub template_kwargs: TemplateKwargs,
    pub media_order: Option<Vec<MediaPartSource>>,
}

/// Prepare structured parsing before rendering, retaining the existing encoder caches.
pub(crate) fn prepare_chat_request_timed(
    request: &mut ChatCompletionRequest,
    frontend: &FrontendHandle,
    allow_media: bool,
) -> Result<ChatPreparation> {
    if !needs_chat_output(request) {
        let (tokenized, media_order) = if allow_media {
            tokenize_chat_request_with_media(request, frontend)?
        } else {
            (
                tokenize_chat_request_for_count_timed(request, frontend)?,
                None,
            )
        };
        return Ok(ChatPreparation {
            tokenized,
            output_chat: None,
            template_kwargs: TemplateKwargs::default(),
            media_order,
        });
    }
    let Frontend::Vllm(vllm) = &frontend.frontend else {
        return Err(anyhow!(
            "structured gRPC chat requires model frontend assets"
        ));
    };
    let started = Instant::now();
    let answer = super::convert::structured_output(request).map_err(|e| anyhow!(e))?;
    let mut upstream = upstream_chat_request(request, allow_media, answer)?;
    upstream.decode_options.skip_special_tokens = Some(request.skip_special_tokens);
    // Validate before dispatch; recreate state per generation attempt (including retries).
    let original = Arc::new(upstream.clone());
    let _processor = vllm.chat_output_processor(&mut upstream)?;
    request.skip_special_tokens = upstream
        .decode_options
        .skip_special_tokens
        .unwrap_or(request.skip_special_tokens);
    tokenize_upstream(
        &upstream,
        vllm,
        started.elapsed().as_secs_f64() * 1000.0,
        Some(original),
    )
}

/// Tokenize only, for an exact input-token count.
///
/// The HTTP passthrough path never parses the Engine output in the Router, so a
/// request with active tool calling (or `reasoning_effort`) can still be counted
/// exactly; only the rendered prompt matters here. Dispatch paths that do parse
/// the output must use `EngineFrontend::prepare`.
pub fn tokenize_chat_request_for_count_timed(
    request: &ChatCompletionRequest,
    frontend: &FrontendHandle,
) -> Result<TokenizeOut> {
    if let Some(pinned) = pinned_test_tokenize(frontend) {
        return pinned;
    }
    match &frontend.frontend {
        Frontend::TestIds(_) => unreachable!("pinned frontend handled above"),
        Frontend::Vllm(vllm) => tokenize_vllm(request, vllm, false).map(|(out, _)| out),
    }
}

/// Tokenize one `/v1/completions` text prompt through the same `PromptEncoder`
/// chat uses. L0 always applies and `cached_tokens` is populated instead of
/// staying 0; L1 prefix reuse applies only when `add_special_tokens` is false.
/// No chat template is applied.
///
/// Test pins return their ids unchanged, exactly like chat prompts do, so the
/// completion tests do not need model assets.
pub fn tokenize_completion_text(
    frontend: &FrontendHandle,
    text: &str,
    add_special_tokens: bool,
    cache_salt: Option<&str>,
) -> anyhow::Result<TokenizeOut> {
    match &frontend.frontend {
        Frontend::TestIds(ids) => {
            if ids.is_empty() {
                return Err(anyhow!("pinned test token_ids are empty"));
            }
            Ok(TokenizeOut {
                token_ids: Arc::from(ids.clone()),
                adapt_ms: 0.0,
                template_ms: 0.0,
                encode_ms: 0.0,
                encode_backend: "test-pin",
                cached_tokens: 0,
            })
        }
        Frontend::Vllm(vllm) => {
            let (token_ids, cached_tokens, encode_ms) = vllm
                .text_tokenize_timed(text, add_special_tokens, cache_salt)
                .map_err(|error| anyhow!("completion tokenization failed: {error}"))?;
            Ok(TokenizeOut {
                token_ids,
                adapt_ms: 0.0,
                template_ms: 0.0,
                encode_ms,
                encode_backend: "vllm-tokenizer",
                cached_tokens,
            })
        }
    }
}

fn upstream_chat_request(
    request: &ChatCompletionRequest,
    allow_media: bool,
    structured_outputs: Option<
        vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams,
    >,
) -> Result<vllm_chat::ChatRequest> {
    let kwargs = request.chat_template_kwargs.clone().unwrap_or_default();
    if request.other.contains_key("chat_template") {
        return Err(anyhow!(
            "per-request chat_template is not supported by the router gRPC frontend"
        ));
    }
    let documents = request
        .other
        .get("documents")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| anyhow!("invalid documents: {error}"))?;
    let priority = request
        .other
        .get("priority")
        .and_then(serde_json::Value::as_i64)
        .map(i32::try_from)
        .transpose()
        .map_err(|_| anyhow!("priority is outside the i32 range"))?
        .unwrap_or(0);
    let data_parallel_rank = request
        .other
        .get("data_parallel_rank")
        .and_then(serde_json::Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .map_err(|_| anyhow!("data_parallel_rank is outside the u32 range"))?;
    let session_id = request
        .session_params
        .as_ref()
        .and_then(|params| params.get("session_id"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let upstream = chat_request_from_openai(OpenAiChatRequest {
        request_id: format!("router-{}", request.model.as_deref().unwrap_or("model")),
        messages: spec_messages_to_upstream(&request.messages, allow_media)?,
        add_generation_prompt: request.add_generation_prompt,
        continue_final_message: request.continue_final_message,
        template_kwargs: kwargs,
        tools: spec_tools_to_upstream(request)?,
        tool_choice: spec_tool_choice_to_upstream(request.tool_choice.as_ref())?,
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
        reasoning_effort: spec_reasoning_effort(request)?,
        structured_outputs,
        response_format: request
            .response_format
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?,
        add_special_tokens: request
            .other
            .get("add_special_tokens")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        documents,
        priority,
        cache_salt: request
            .other
            .get("cache_salt")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string),
        data_parallel_rank,
        session_id,
    })?;
    Ok(upstream)
}

fn tokenize_vllm(
    request: &ChatCompletionRequest,
    frontend: &VllmFrontend,
    allow_media: bool,
) -> Result<(TokenizeOut, Option<Vec<MediaPartSource>>)> {
    let started = Instant::now();
    // Prompt-only rendering also serves HTTP token counts. It must not
    // validate or compose the worker's output constraints.
    let upstream = upstream_chat_request(request, allow_media, None)?;
    tokenize_upstream(
        &upstream,
        frontend,
        started.elapsed().as_secs_f64() * 1000.0,
        None,
    )
    .map(|chat| (chat.tokenized, chat.media_order))
}

fn tokenize_upstream(
    upstream: &vllm_chat::ChatRequest,
    frontend: &VllmFrontend,
    adapt_ms: f64,
    output_chat: Option<Arc<vllm_chat::ChatRequest>>,
) -> Result<ChatPreparation> {
    let encoded = frontend
        .chat_tokenize_timed(upstream)
        .map_err(|e| anyhow!("vllm-chat tokenize: {e}"))?;
    if encoded.token_ids.is_empty() {
        return Err(anyhow!("vllm-chat produced empty token_ids"));
    }
    Ok(ChatPreparation {
        tokenized: TokenizeOut {
            token_ids: encoded.token_ids,
            adapt_ms,
            template_ms: encoded.template_ms,
            encode_ms: encoded.encode_ms,
            encode_backend: "vllm-tokenizer",
            cached_tokens: encoded.cached_tokens,
        },
        template_kwargs: encoded.effective_template_kwargs,
        media_order: encoded.media_order,
        output_chat,
    })
}

fn spec_messages_to_upstream(
    messages: &[SpecChatMessage],
    allow_media: bool,
) -> Result<Vec<super::vllm_frontend::UpstreamChatMessage>> {
    messages
        .iter()
        .map(|message| {
            Ok(match message {
                SpecChatMessage::System { content, .. } => system_text(user_content_text(content)?),
                SpecChatMessage::User {
                    content: UserMessageContent::Parts(parts),
                    ..
                } if allow_media => user_parts(user_content_parts(parts)?),
                SpecChatMessage::User { content, .. } => user_text(user_content_text(content)?),
                SpecChatMessage::Assistant {
                    content,
                    tool_calls,
                    reasoning,
                    ..
                } => {
                    let mut blocks = Vec::new();
                    if let Some(reasoning) = reasoning.as_ref().filter(|text| !text.is_empty()) {
                        blocks.push(AssistantContentBlock::Reasoning {
                            text: reasoning.clone(),
                        });
                    }
                    if let Some(content) = content {
                        blocks.push(AssistantContentBlock::Text {
                            text: user_content_text(content)?,
                        });
                    }
                    if let Some(tool_calls) = tool_calls {
                        for call in tool_calls {
                            if call.tool_type != "function" {
                                return Err(anyhow!(
                                    "only function assistant tool calls are supported"
                                ));
                            }
                            blocks.push(AssistantContentBlock::ToolCall(AssistantToolCall {
                                id: call.id.clone(),
                                name: call.function.name.clone(),
                                arguments: call
                                    .function
                                    .arguments
                                    .clone()
                                    .unwrap_or_else(|| "{}".to_string()),
                            }));
                        }
                    }
                    if blocks.is_empty() {
                        return Err(anyhow!(
                            "assistant message must contain content, reasoning, or tool_calls"
                        ));
                    }
                    super::vllm_frontend::UpstreamChatMessage::assistant_blocks(blocks)
                }
                SpecChatMessage::Tool {
                    content,
                    tool_call_id,
                    ..
                } => {
                    let text = content.as_str().ok_or_else(|| {
                        anyhow!("tool message content must be a string on the gRPC path")
                    })?;
                    tool_text(text, tool_call_id)
                }
                SpecChatMessage::Function { .. } => {
                    return Err(anyhow!(
                        "legacy function messages are not supported by vllm-chat"
                    ));
                }
                SpecChatMessage::Other(value) => {
                    // HTTP backends can forward unknown roles verbatim, but vllm-chat
                    // cannot represent them, so the gRPC frontend rejects them.
                    let role = value
                        .get("role")
                        .and_then(serde_json::Value::as_str)
                        .expect("ChatMessage::Other must contain a string `role`");
                    return Err(anyhow!(
                        "chat message role `{role}` is not supported by the router gRPC frontend"
                    ));
                }
            })
        })
        .collect()
}

fn spec_tools_to_upstream(request: &ChatCompletionRequest) -> Result<Vec<ChatTool>> {
    request
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|tool| {
            if tool.tool_type != "function" {
                return Err(anyhow!("only function tools are supported"));
            }
            Ok(ChatTool {
                name: tool.function.name.clone(),
                description: tool.function.description.clone(),
                // The upstream parser wants a schema object. An omitted
                // OpenAI `parameters` is a zero-argument function.
                parameters: tool
                    .function
                    .parameters
                    .clone()
                    .unwrap_or_else(|| serde_json::json!({})),
                strict: tool.function.strict,
                defer_loading: None,
            })
        })
        .collect()
}

fn spec_tool_choice_to_upstream(choice: Option<&SpecToolChoice>) -> Result<Option<ChatToolChoice>> {
    choice
        .map(|choice| {
            Ok(match choice {
                SpecToolChoice::Value(ToolChoiceValue::Auto) => ChatToolChoice::Auto,
                SpecToolChoice::Value(ToolChoiceValue::Required) => ChatToolChoice::Required,
                SpecToolChoice::Value(ToolChoiceValue::None) => ChatToolChoice::None,
                SpecToolChoice::Function {
                    tool_type,
                    function,
                } => {
                    if tool_type != "function" {
                        return Err(anyhow!("only function tool_choice is supported"));
                    }
                    ChatToolChoice::Function {
                        name: function.name.clone(),
                    }
                }
            })
        })
        .transpose()
}

fn spec_reasoning_effort(request: &ChatCompletionRequest) -> Result<Option<VllmReasoningEffort>> {
    request
        .reasoning_effort
        .as_ref()
        .map(|effort| {
            let value = serde_json::to_value(effort)?;
            serde_json::from_value(value).map_err(Into::into)
        })
        .transpose()
}

/// Template view of user media for gRPC EPD; the payload itself travels as
/// `MediaItem`s (see `backend::encoder`).
fn user_content_parts(parts: &[serde_json::Value]) -> Result<Vec<UpstreamContentPart>> {
    let url = |part: &serde_json::Value, kind: &str| -> Result<String> {
        part.get(kind)
            .and_then(|value| value.get("url"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| anyhow!("{kind} content part is missing `{kind}.url`"))
    };
    parts
        .iter()
        .map(|part| {
            if let Some(kind) = media_part_kind(part) {
                let name = kind.type_name();
                return Ok(match kind {
                    MediaPartKind::ImageUrl => UpstreamContentPart::image_url(url(part, name)?),
                    MediaPartKind::VideoUrl => UpstreamContentPart::video_url(url(part, name)?),
                    MediaPartKind::AudioUrl => UpstreamContentPart::audio_url(url(part, name)?),
                    MediaPartKind::InputAudio => UpstreamContentPart::input_audio(
                        part.pointer("/input_audio/data")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| anyhow!("input_audio content part is missing data"))?,
                        None,
                    ),
                    MediaPartKind::ImageEmbeds
                    | MediaPartKind::VideoEmbeds
                    | MediaPartKind::AudioEmbeds => {
                        return Err(anyhow!(
                            "content part `{name}` is not supported by experimental gRPC EPD"
                        ))
                    }
                });
            }
            Ok(match part.get("type").and_then(serde_json::Value::as_str) {
                Some("text") => UpstreamContentPart::text(
                    part.get("text")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            anyhow!("text content part is missing a string `text` field")
                        })?,
                ),
                Some(other) => {
                    return Err(anyhow!(
                        "content part `{other}` is not supported by experimental gRPC EPD"
                    ))
                }
                None => return Err(anyhow!("content part is missing type")),
            })
        })
        .collect()
}

fn user_content_text(content: &UserMessageContent) -> Result<String> {
    match content {
        UserMessageContent::Text(text) => Ok(text.clone()),
        UserMessageContent::Parts(parts) => {
            let mut text = String::new();
            for part in parts {
                match part.get("type").and_then(serde_json::Value::as_str) {
                    Some("text") => {
                        let part_text = part
                            .get("text")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| {
                                anyhow!("text content part is missing a string `text` field")
                            })?;
                        text.push_str(part_text);
                    }
                    // The token_ids-only gRPC path cannot carry non-text parts.
                    _ => {
                        return Err(anyhow!(
                            "multimodal chat is not supported by the token_ids-only gRPC path"
                        ));
                    }
                }
            }
            Ok(text)
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[test]
    fn router_tokens_refuse_adapter_cache_identities() {
        use super::router_token_inputs;
        use serde_json::json;
        let prompts: std::sync::Arc<[Vec<u32>]> = std::sync::Arc::from([vec![1, 2, 3]]);
        let urls = || ["grpc://p0:50051".to_string(), "grpc://p1:50051".to_string()];
        let base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let inputs = router_token_inputs(urls(), &base, &prompts);
        assert_eq!(inputs.len(), 2);
        for input in inputs.values() {
            let input = input.as_ref().unwrap();
            assert_eq!((&*input.prompts, input.source), (&*prompts, "prepared"));
        }
        let mut lora = base.clone();
        lora["lora_name"] = json!("adapter");
        for input in router_token_inputs(urls(), &lora, &prompts).values() {
            assert_eq!(input.as_ref().err(), Some(&"unsupported_cache_identity"));
        }
        let mut image = base;
        image["messages"][0]["content"] = json!([{"type": "image_url"}]);
        for input in router_token_inputs(urls(), &image, &prompts).values() {
            let input = input.as_ref().unwrap();
            assert_eq!((&*input.prompts, input.source), (&*prompts, "prepared"));
        }
    }

    #[test]
    fn messages_tokenize_body_mirrors_vllm_chat_conversion() {
        use serde_json::json;
        let body = json!({"model": "m", "max_tokens": 4,
            "system": [{"type": "text", "text": "x-anthropic-billing-header: a"},
                       {"type": "text", "text": "be "}, {"type": "text", "text": "brief"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {"role": "user", "content": "c"}]});
        assert!(matches!(
            super::http_kv_input(&body, "/v1/messages", false),
            Ok(super::HttpKvInput::Render {
                path: "/v1/messages/render",
                image: false
            })
        ));
        // Chat-only /tokenize controls are not honored by native Messages, so they
        // must not reach the fallback payload; chat_template_kwargs is honored.
        let mut controls = body.clone();
        controls["add_generation_prompt"] = json!(false);
        controls["continue_final_message"] = json!(true);
        controls["chat_template"] = json!("t");
        controls["add_special_tokens"] = json!(false);
        controls["chat_template_kwargs"] = json!({"k": 1});
        let with_controls = super::http_tokenize_fallback(&controls, "/v1/messages").unwrap();
        let payload = with_controls[0].as_object().unwrap();
        let mut keys: Vec<_> = payload.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["chat_template_kwargs", "messages", "model"]);
        let requests = super::http_tokenize_fallback(&body, "/v1/messages").unwrap();
        assert_eq!(
            requests,
            vec![json!({"model": "m", "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "c"}]})]
        );
        // Tool and thinking blocks render on the worker; images and documents,
        // including images nested in a tool_result, have no token cache identity.
        let tool_turn = json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "t"},
            {"type": "tool_use", "id": "t", "name": "f", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                "content": [{"type": "text", "text": "done"}]}]}]});
        assert!(super::http_kv_input(&tool_turn, "/v1/messages", false).is_ok());
        assert_eq!(
            super::http_kv_input(&tool_turn, "/v1/chat/completions", false).err(),
            Some("multimodal_input")
        );
        for block in [
            json!({"type": "image", "source": {"type": "url", "url": "u"}}),
            json!({"type": "document", "source": {"type": "text", "data": "d"}}),
            json!({"type": "tool_result", "tool_use_id": "t",
                "content": [{"type": "image", "source": {"type": "url", "url": "u"}}]}),
        ] {
            let body = json!({"messages": [{"role": "user", "content": [block]}]});
            assert_eq!(
                super::http_kv_input(&body, "/v1/messages", false).err(),
                Some("multimodal_input")
            );
        }
        // No exact chat form: tools, thinking, output_config effort, inline system
        // and non-text blocks. output_config maps to reasoning_effort on the worker.
        for body in [
            json!({"messages": [{"role": "user", "content": "a"}], "tools": [{"name": "f"}]}),
            json!({"messages": [{"role": "user", "content": "a"}], "thinking": {"type": "enabled"}}),
            json!({"messages": [{"role": "user", "content": "a"}], "output_config": {"effort": "high"}}),
            json!({"messages": [{"role": "user", "content": "a"}], "output_config": {"effort": "low"}}),
            json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]}]}),
        ] {
            assert!(super::http_tokenize_fallback(&body, "/v1/messages").is_none());
        }
    }

    #[test]
    fn messages_tokenize_preserves_billing_header_in_string_system() {
        use serde_json::json;
        let system = "x-anthropic-billing-header: a\nkeep these instructions";
        let body = json!({"model": "m", "max_tokens": 4,
            "system": system,
            "messages": [{"role": "user", "content": "hi"}]});
        let requests = super::http_tokenize_fallback(&body, "/v1/messages").unwrap();
        assert_eq!(
            requests,
            vec![json!({"model": "m", "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"}]})]
        );
    }

    #[tokio::test]
    async fn shared_http_preparation_retains_good_workers_and_exact_tool_payloads() {
        use super::prepare_http_token_inputs;
        use axum::{routing::post, Json, Router};
        use serde_json::json;
        let app = Router::new()
            .route(
                "/good/v1/chat/completions/render",
                post(|Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(body["tools"], json!([]));
                    assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call-1");
                    assert_eq!(body["truncate_prompt_tokens"], 3);
                    Json(json!({"token_ids":[7,8,9]}))
                }),
            )
            .route(
                "/bad/v1/chat/completions/render",
                post(|| async { axum::http::StatusCode::INTERNAL_SERVER_ERROR }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let good = format!("{base}/good");
        let bad = format!("{base}/bad");
        let body = json!({"messages":[{"role":"assistant","tool_calls":[{"id":"call-1"}]}],
            "tools":[],"truncate_prompt_tokens":3});
        let results = prepare_http_token_inputs(
            &reqwest::Client::new(),
            None,
            vec![good.clone(), bad.clone()],
            &body,
            "/v1/chat/completions",
            None,
            None,
            Duration::from_secs(1),
            false,
        )
        .await;
        assert_eq!(
            results[&good].as_ref().ok().unwrap().prompts.as_ref(),
            &[vec![7, 8, 9]]
        );
        assert!(results[&bad].is_err());
        server.abort();
    }

    #[tokio::test]
    async fn missing_preparation_routes_are_cached_by_path_until_expiry_or_replacement() {
        use super::prepare_http_token_inputs;
        use crate::core::{BasicWorker, WorkerRegistry, WorkerType};
        use axum::{extract::OriginalUri, http::StatusCode, response::IntoResponse, Json, Router};
        use reqwest::Client;
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use std::sync::Arc;
        use std::time::Duration;

        let hits = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let counts = hits.clone();
        let app = Router::new().fallback(move |OriginalUri(uri): OriginalUri| {
            let counts = counts.clone();
            async move {
                match uri.path() {
                    "/v1/completions/render" => counts[0].fetch_add(1, Relaxed),
                    "/tokenize" => counts[1].fetch_add(1, Relaxed),
                    "/v1/chat/completions/render" => {
                        counts[2].fetch_add(1, Relaxed);
                        return Json(json!({"token_ids": [1, 2, 3]})).into_response();
                    }
                    path => panic!("unexpected probe: {path}"),
                };
                (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))).into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        // URL parsing removes the leading zero. The same endpoint still caches.
        let base = format!(
            "http://127.0.0.1:{:06}",
            listener.local_addr().unwrap().port()
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = Client::builder().no_proxy().build().unwrap();
        let registry = WorkerRegistry::new();
        let worker = || Arc::new(BasicWorker::new(base.clone(), WorkerType::Regular));
        registry.register(worker());

        let complete = json!({"model": "m", "prompt": "hello"});
        let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}]});
        let probe = |body, route| {
            prepare_http_token_inputs(
                &client,
                Some(&registry),
                vec![base.clone()],
                body,
                route,
                None,
                None,
                Duration::from_secs(1),
                false,
            )
        };
        let counters = || {
            [
                hits[0].load(Relaxed),
                hits[1].load(Relaxed),
                hits[2].load(Relaxed),
            ]
        };

        for _ in 0..2 {
            let result = probe(&complete, "/v1/completions").await;
            assert_eq!(result[&base].as_ref().err(), Some(&"render_unavailable"));
        }
        assert_eq!(counters(), [1, 1, 0]);
        let result = probe(&chat, "/v1/chat/completions").await;
        assert_eq!(result[&base].as_ref().unwrap().source, "render");
        assert_eq!(counters(), [1, 1, 1]);

        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(60)).await;
        tokio::time::resume();
        probe(&complete, "/v1/completions").await;
        assert_eq!(counters(), [2, 2, 1]);

        registry.remove_by_url(&base).unwrap();
        registry.register(worker());
        probe(&complete, "/v1/completions").await;
        assert_eq!(counters(), [3, 3, 1]);
        server.abort();
    }

    #[tokio::test]
    async fn disabled_scale_out_falls_back_and_is_cached_unlike_other_403s() {
        use super::{disabled_scale_out_response, prepare_http_token_inputs};
        use crate::core::WorkerRegistry;
        use axum::{
            extract::OriginalUri,
            http::{HeaderMap, StatusCode},
            response::IntoResponse,
            Json, Router,
        };
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use std::sync::Arc;

        // `/vllm` is a default vLLM 0.32+, `/acl` a proxy that refuses render,
        // and `/closed` a worker that refuses tokenize too.
        let renders = Arc::new(AtomicUsize::new(0));
        let count = renders.clone();
        let app = Router::new().fallback(move |OriginalUri(uri): OriginalUri| {
            let count = count.clone();
            async move {
                let path = uri.path();
                if path.ends_with("/render") {
                    count.fetch_add(1, Relaxed);
                }
                match path {
                    "/vllm/v1/completions/render" | "/closed/v1/completions/render" => {
                        disabled_scale_out_response()
                    }
                    "/acl/v1/completions/render" | "/closed/tokenize" => {
                        (StatusCode::FORBIDDEN, Json(json!({"detail": "Forbidden"})))
                            .into_response()
                    }
                    "/vllm/tokenize" | "/acl/tokenize" => {
                        Json(json!({"tokens": [1, 2, 3], "count": 3})).into_response()
                    }
                    path => panic!("unexpected probe: {path}"),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let registry = WorkerRegistry::new();
        let mut forwarded = HeaderMap::new();
        forwarded.insert("authorization", "Bearer caller".parse().unwrap());
        let body = json!({"model": "m", "prompt": "hello"});

        // The source or error, and how many render probes two requests make.
        for (worker, headers, expected, probes) in [
            ("vllm", Some(&forwarded), Ok("tokenize"), 2),
            ("vllm", None, Ok("tokenize"), 1),
            ("vllm", Some(&forwarded), Ok("tokenize"), 2),
            ("acl", None, Err("preparation_rejected"), 2),
            ("closed", None, Err("preparation_rejected"), 1),
        ] {
            let url = format!("{base}/{worker}");
            renders.store(0, Relaxed);
            for _ in 0..2 {
                let inputs = prepare_http_token_inputs(
                    &client,
                    Some(&registry),
                    vec![url.clone()],
                    &body,
                    "/v1/completions",
                    headers,
                    None,
                    Duration::from_secs(1),
                    false,
                )
                .await;
                let result = inputs[&url].as_ref().map(|input| input.source);
                assert_eq!(result.map_err(|reason| *reason), expected, "{worker}");
            }
            assert_eq!(renders.load(Relaxed), probes, "{worker}, {headers:?}");
        }
        server.abort();
    }

    #[test]
    fn tool_chat_fallback_requires_every_origin_in_the_current_cache_scope() {
        use super::{chat_render_endpoints_missing, CHAT_RENDER_PATH};
        use crate::core::{BasicWorker, Worker, WorkerRegistry, WorkerType};
        use axum::http::HeaderMap;
        use std::sync::Arc;

        let registry = WorkerRegistry::new();
        let workers: Vec<Arc<dyn Worker>> = ["http://worker-a", "http://worker-b"]
            .into_iter()
            .map(|url| Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular)) as _)
            .collect();
        for worker in &workers {
            registry.register(worker.clone());
        }
        let revision = registry.revision();
        let record_missing = |worker: &dyn Worker| {
            registry.remember_missing_preparation_endpoint(
                format!("{}{CHAT_RENDER_PATH}", worker.base_url()),
                revision,
            );
        };
        record_missing(workers[0].as_ref());
        assert!(!chat_render_endpoints_missing(
            &registry, &workers, None, None
        ));
        record_missing(workers[1].as_ref());
        assert!(chat_render_endpoints_missing(
            &registry, &workers, None, None
        ));

        // Typed chat does not install the configured worker key on the
        // inference request, so a probe made with it proves nothing.
        assert!(!chat_render_endpoints_missing(
            &registry,
            &workers,
            None,
            Some("router-key")
        ));

        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer caller".parse().unwrap());
        assert!(!chat_render_endpoints_missing(
            &registry,
            &workers,
            Some(&headers),
            None
        ));
        registry.notify_worker_state_change();
        assert!(!chat_render_endpoints_missing(
            &registry, &workers, None, None
        ));
    }

    #[tokio::test]
    async fn model_not_found_and_ambiguous_404s_do_not_disable_preparation() {
        use super::prepare_http_token_inputs;
        use crate::core::WorkerRegistry;
        use axum::{
            http::{HeaderMap, StatusCode},
            response::IntoResponse,
            routing::post,
            Json, Router,
        };
        use reqwest::Client;
        use serde_json::{json, Value};
        use std::time::Duration;

        let app = Router::new().route(
            "/v1/chat/completions/render",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                match body["model"].as_str().unwrap() {
                    "missing" => (StatusCode::NOT_FOUND, Json(json!({"error": {
                        "message": "The model `missing` does not exist.", "type": "NotFoundError", "code": 404,
                    }}))).into_response(),
                    "ambiguous" => StatusCode::NOT_FOUND.into_response(),
                    "m" if headers.contains_key("authorization") => {
                        (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))).into_response()
                    }
                    "m" => Json(json!({"token_ids": [1, 2, 3]})).into_response(),
                    model => panic!("unexpected model: {model}"),
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = Client::builder().no_proxy().build().unwrap();
        let registry = WorkerRegistry::new();
        let mut forwarded_auth = HeaderMap::new();
        forwarded_auth.insert("authorization", "Bearer caller-token".parse().unwrap());

        for (model, headers) in [
            ("missing", None),
            ("ambiguous", None),
            ("m", Some(&forwarded_auth)),
            ("m", None),
        ] {
            let body = json!({"model": model, "messages": [{"role": "user", "content": "hello"}], "tools": []});
            let inputs = prepare_http_token_inputs(
                &client,
                Some(&registry),
                vec![base.clone()],
                &body,
                "/v1/chat/completions",
                headers,
                None,
                Duration::from_secs(1),
                false,
            )
            .await;
            if model == "m" && headers.is_none() {
                assert_eq!(inputs[&base].as_ref().unwrap().source, "render");
            } else {
                assert_eq!(inputs[&base].as_ref().err(), Some(&"render_unavailable"));
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn http_preparation_reports_slow_workers_and_honors_the_budget() {
        use super::prepare_http_token_inputs;
        use axum::{routing::post, Json, Router};
        use serde_json::json;
        let app = Router::new()
            .route(
                "/fast/v1/completions/render",
                post(|| async { Json(json!([{"token_ids":[1,2,3]}])) }),
            )
            .route(
                "/slow/v1/completions/render",
                post(std::future::pending::<axum::http::StatusCode>),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        // A bound, non-listening socket may silently drop SYNs on macOS.
        // Accept and immediately close instead, so this worker always fails
        // at transport level independently of the deliberately slow worker.
        let unavailable = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed = format!("http://{}", unavailable.local_addr().unwrap());
        let disconnect = tokio::spawn(async move {
            let (stream, _) = unavailable.accept().await.unwrap();
            drop(stream);
        });
        let (fast, slow) = (format!("{base}/fast"), format!("{base}/slow"));
        let body = json!({"model":"m","prompt":"hello"});
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let results = prepare_http_token_inputs(
            &client,
            None,
            vec![fast.clone(), slow.clone(), closed.clone()],
            &body,
            "/v1/completions",
            None,
            None,
            Duration::from_secs(1),
            false,
        )
        .await;
        assert_eq!(
            results[&fast]
                .as_ref()
                .expect("fast worker should prepare tokens within the shared budget")
                .prompts
                .as_ref(),
            &[vec![1, 2, 3]]
        );
        assert_eq!(results[&slow].as_ref().err(), Some(&"preparation_timeout"));
        assert_eq!(
            results[&closed].as_ref().err(),
            Some(&"preparation_unavailable")
        );
        disconnect.await.unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn http_preparation_times_out_queued_probes_without_contacting_them() {
        use super::prepare_http_token_inputs;
        use axum::{http::StatusCode, routing::post, Router};
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::sync::Notify;

        let hits = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(Notify::new());
        let counter = hits.clone();
        let started = in_flight.clone();
        let app = Router::new().route(
            "/{worker}/v1/completions/render",
            post(move || {
                let counter = counter.clone();
                let started = started.clone();
                async move {
                    if counter.fetch_add(1, Ordering::SeqCst) == 7 {
                        started.notify_one();
                    }
                    std::future::pending::<StatusCode>().await
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let urls: Vec<String> = (0..9).map(|i| format!("{base}/w{i}")).collect();
        let body = json!({"model":"m","prompt":"hello"});
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let budget = Duration::from_secs(10);

        let preparation = prepare_http_token_inputs(
            &client,
            None,
            urls.clone(),
            &body,
            "/v1/completions",
            None,
            None,
            budget,
            false,
        );
        tokio::pin!(preparation);
        tokio::select! {
            () = in_flight.notified() => {},
            _ = &mut preparation => panic!("shared deadline expired before eight probes arrived"),
        }
        // Expire the shared deadline once all eight slots are occupied.
        tokio::time::pause();
        tokio::time::advance(budget).await;
        let results = preparation.await;
        for url in &urls {
            assert_eq!(results[url].as_ref().err(), Some(&"preparation_timeout"));
        }
        assert_eq!(hits.load(Ordering::SeqCst), 8);
        server.abort();
    }

    #[tokio::test]
    async fn tokenize_fallback_gives_later_prompts_only_the_remaining_budget() {
        use super::http_tokenize_prompts;
        use axum::{routing::post, Json, Router};
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::sync::Notify;

        let hits = Arc::new(AtomicUsize::new(0));
        let second_prompt = Arc::new(Notify::new());
        let counter = hits.clone();
        let started = second_prompt.clone();
        let app = Router::new().route(
            "/w/tokenize",
            post(move |Json(request): Json<serde_json::Value>| {
                let counter = counter.clone();
                let started = started.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    if request["prompt"] == "a" {
                        // Spend part of the budget before returning the first answer.
                        tokio::time::pause();
                        tokio::time::advance(Duration::from_secs(5)).await;
                        tokio::time::resume();
                        Json(json!({"tokens":[1],"count":1}))
                    } else {
                        started.notify_one();
                        std::future::pending().await
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/w", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let requests = [json!({"prompt":"a"}), json!({"prompt":"b"})];

        // No time left: the fallback reports a timeout without contacting the worker.
        let spent = tokio::time::Instant::now();
        let result = http_tokenize_prompts(&client, None, &url, &requests, None, None, spent).await;
        assert_eq!(result.err(), Some("preparation_timeout"));
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        let preparation =
            http_tokenize_prompts(&client, None, &url, &requests, None, None, deadline);
        tokio::pin!(preparation);
        tokio::select! {
            () = second_prompt.notified() => {},
            _ = &mut preparation => panic!("shared deadline expired before the second prompt arrived"),
        }
        tokio::time::pause();
        tokio::time::advance(deadline.saturating_duration_since(tokio::time::Instant::now())).await;
        let result = tokio::time::timeout(Duration::from_secs(1), preparation)
            .await
            .expect("second prompt should use the original deadline");
        assert_eq!(result.err(), Some("preparation_timeout"));
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        server.abort();
    }

    #[tokio::test]
    async fn probe_finished_after_the_deadline_is_a_timeout() {
        use super::settle_at_deadline;
        use std::time::Duration;
        let now = tokio::time::Instant::now();
        let later = now + Duration::from_secs(60);
        // Prepared before the cutoff: kept as is, errors included.
        assert_eq!(settle_at_deadline(Ok::<u32, _>(7), later), Ok(7));
        assert_eq!(
            settle_at_deadline(Err::<u32, _>("preparation_rejected"), later),
            Err("preparation_rejected")
        );
        // Decoding or normalization ran past the cutoff: the ready tokens are
        // dropped instead of earning cache credit; other errors keep their reason.
        assert_eq!(
            settle_at_deadline(Ok::<u32, _>(7), now),
            Err("preparation_timeout")
        );
        assert_eq!(
            settle_at_deadline(Err::<u32, _>("invalid_preparation_response"), now),
            Err("invalid_preparation_response")
        );
    }

    #[tokio::test]
    async fn render_probe_checks_the_deadline_after_building_the_request() {
        use super::http_input_json;
        use axum::{routing::post, Json, Router};
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        /// A body whose serialization outlasts the budget.
        struct SlowBody;
        impl serde::Serialize for SlowBody {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                std::thread::sleep(Duration::from_millis(300));
                serializer.serialize_str("x")
            }
        }
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        let app = Router::new().route(
            "/w/v1/completions/render",
            post(move || {
                let counter = counter.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Json(json!([{"token_ids":[1]}]))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/w", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        // Time is left when the probe starts and runs out while the body is
        // serialized, so only the check after building the request stops it.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
        let result = http_input_json(
            &client,
            None,
            &url,
            "/v1/completions/render",
            &SlowBody,
            (None, None),
            deadline,
        )
        .await;
        assert_eq!(result.err(), Some("preparation_timeout"));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        server.abort();
    }

    #[test]
    fn http_cache_read_qualification_is_conservative_across_protocol_versions() {
        use super::http_cache_read_fallback;
        use serde_json::json;

        for (body, expected) in [
            (json!({"prompt":[1,2]}), None),
            (json!({"lora_name":"adapter"}), None),
            (json!({"skip_reading_prefix_cache":false}), None),
            (
                json!({"skip_reading_prefix_cache":true}),
                Some("skip_prefix_cache"),
            ),
            (
                json!({"skip_reading_prefix_cache":"false"}),
                Some("unsupported_cache_read"),
            ),
            (
                json!({"skip_reading_external_kv":true}),
                Some("skip_external_kv"),
            ),
            (
                json!({"prompt_logprobs":0}),
                Some("unsupported_prompt_scoring"),
            ),
            (
                json!({"prompt_logprob_token_ids":[[1]]}),
                Some("unsupported_prompt_scoring"),
            ),
            (
                json!({"prompt_logprob_start":32,"skip_reading_prefix_cache":false}),
                Some("unsupported_prompt_scoring"),
            ),
            (
                json!({"extra_body":{"skip_reading_prefix_cache":true}}),
                Some("skip_prefix_cache"),
            ),
            (
                json!({"skip_reading_prefix_cache":false,"extra_body":{"skip_reading_prefix_cache":true}}),
                Some("skip_prefix_cache"),
            ),
            (
                json!({"sampling_params":{"prompt_logprobs":0}}),
                Some("unsupported_prompt_scoring"),
            ),
            (
                json!({"echo":true,"extra_body":{"logprobs":0}}),
                Some("unsupported_prompt_scoring"),
            ),
            (json!({"echo":false,"logprobs":0}), None),
            (
                json!({"echo":true,"logprobs":false,"prompt_logprobs":false}),
                None,
            ),
            (
                json!({"echo":1,"logprobs":0}),
                Some("unsupported_cache_read"),
            ),
            (json!({"cache_salt":12}), Some("unsupported_cache_identity")),
            (
                json!({"extra_body":{"cache_salt":"tenant"}}),
                Some("cache_salt"),
            ),
        ] {
            assert_eq!(http_cache_read_fallback(&body), expected, "{body}");
        }
    }

    #[test]
    fn http_cache_identity_checks_extensions_and_message_parts() {
        use serde_json::json;
        for field in [
            "features",
            "prompt_embeds",
            "input_embeds",
            "input_embeddings",
            "multi_modal_data",
            "lora_path",
            "lora_name",
            "prompt_adapter_request",
        ] {
            for (state, value, expected) in [
                ("missing", None, Ok(())),
                ("null", Some(json!(null)), Ok(())),
                (
                    "nonnull",
                    Some(json!("adapter")),
                    Err("unsupported_cache_identity"),
                ),
            ] {
                let mut fields = serde_json::Map::new();
                if let Some(value) = value {
                    fields.insert(field.into(), value);
                }
                assert_eq!(
                    super::http_cache_identity(&fields, "/v1/chat/completions"),
                    expected,
                    "{field}: {state}"
                );
            }
        }
        for (name, fields, expected) in [
            ("missing messages", json!({}), Ok(())),
            ("null messages", json!({"messages":null}), Ok(())),
            ("nonarray messages", json!({"messages":{}}), Ok(())),
            (
                "text parts",
                json!({"messages":[{"content":[{"type":"text","text":"hi"}]}]}),
                Ok(()),
            ),
            (
                "nonarray content",
                json!({"messages":[{"content":"hi"}]}),
                Ok(()),
            ),
            (
                "multimodal parts",
                json!({"messages":[{"content":[{"type":"image_url"}]}]}),
                Err("multimodal_input"),
            ),
            (
                "untyped parts",
                json!({"messages":[{"content":[{}]}]}),
                Err("multimodal_input"),
            ),
            (
                "unknown extension",
                json!({"private_adapter":"unknown"}),
                Ok(()),
            ),
            ("salt", json!({"cache_salt":"tenant"}), Ok(())),
        ] {
            assert_eq!(
                super::http_cache_identity(fields.as_object().unwrap(), "/v1/chat/completions"),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn http_inputs_keep_prompt_boundaries_and_require_exact_render_for_options() {
        use super::{
            http_kv_input, http_rendered_tokens, prepare_completion_direct_inputs, HttpKvInput,
        };
        use crate::core::{BasicWorker, WorkerType};
        use serde_json::json;
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://worker-a".into(),
            WorkerType::Regular,
        ))];
        let mut cases: Vec<_> = [
            (
                "single order and i32 max",
                json!({"prompt":[3,1,3,i32::MAX,0]}),
                Ok(Some(vec![vec![3, 1, 3, 2_147_483_647u32, 0]])),
            ),
            (
                "batch boundaries",
                json!({"prompt":[[1,2],[3,4]]}),
                Ok(Some(vec![vec![1, 2], vec![3, 4]])),
            ),
            ("empty prompt", json!({"prompt":[]}), Err("empty_input")),
            (
                "empty first batch",
                json!({"prompt":[[],[1]]}),
                Err("empty_input"),
            ),
            (
                "empty later batch",
                json!({"prompt":[[1],[]]}),
                Err("empty_input"),
            ),
            (
                "negative single",
                json!({"prompt":[-1,2]}),
                Err("invalid_token_ids"),
            ),
            (
                "negative batch",
                json!({"prompt":[[1],[-1]]}),
                Err("invalid_token_ids"),
            ),
            ("text", json!({"prompt":"hello"}), Ok(None)),
            ("text batch", json!({"prompt":["hello"]}), Ok(None)),
            (
                "empty suffix",
                json!({"prompt":[1,2],"suffix":""}),
                Ok(None),
            ),
            (
                "null suffix",
                json!({"prompt":[1,2],"suffix":null}),
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "null truncate",
                json!({"prompt":[1,2],"truncate_prompt_tokens":null}),
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "zero truncate",
                json!({"prompt":[1,2],"truncate_prompt_tokens":0}),
                Ok(None),
            ),
            (
                "lora null batch",
                json!({"prompt":[1,2],"lora_path":[null]}),
                Err("unsupported_cache_identity"),
            ),
            (
                "lora empty batch",
                json!({"prompt":[1,2],"lora_path":[]}),
                Err("unsupported_cache_identity"),
            ),
            (
                "text parts",
                json!({"prompt":[1,2],"messages":[{"content":[{"type":"text","text":"hi"}]}]}),
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "multimodal parts",
                json!({"prompt":[1,2],"messages":[{"content":[{"type":"image_url"}]}]}),
                Err("multimodal_input"),
            ),
            (
                "salt",
                json!({"prompt":[1,2],"cache_salt":"tenant"}),
                Ok(Some(vec![vec![1, 2]])),
            ),
        ]
        .into_iter()
        .map(|(name, body, expected)| {
            (
                name.to_owned(),
                serde_json::from_value::<CompletionRequest>(body).unwrap(),
                expected,
            )
        })
        .collect();
        let request: CompletionRequest = serde_json::from_value(json!({"prompt":[1,2]})).unwrap();
        cases.extend([
            (
                "manual empty IntArray".into(),
                CompletionRequest {
                    prompt: PromptInput::IntArray(vec![]),
                    ..request.clone()
                },
                Err("empty_input"),
            ),
            (
                "manual empty IntBatch".into(),
                CompletionRequest {
                    prompt: PromptInput::IntBatch(vec![]),
                    ..request.clone()
                },
                Err("empty_input"),
            ),
            (
                "single null lora".into(),
                CompletionRequest {
                    lora_path: Some(LoRAPath::Single(None)),
                    ..request.clone()
                },
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "flatten null overrides lora batch".into(),
                CompletionRequest {
                    lora_path: Some(LoRAPath::Batch(vec![None])),
                    other: json!({"lora_path":null}).as_object().unwrap().clone(),
                    ..request.clone()
                },
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "flatten null overrides suffix".into(),
                CompletionRequest {
                    suffix: Some("tail".into()),
                    other: json!({"suffix":null}).as_object().unwrap().clone(),
                    ..request.clone()
                },
                Ok(Some(vec![vec![1, 2]])),
            ),
            (
                "flatten prompt overrides negative".into(),
                CompletionRequest {
                    prompt: PromptInput::IntArray(vec![-1]),
                    other: json!({"prompt":[[7,8],[9]]}).as_object().unwrap().clone(),
                    ..request.clone()
                },
                Ok(Some(vec![vec![7, 8], vec![9]])),
            ),
            (
                "flatten prompt overrides empty".into(),
                CompletionRequest {
                    prompt: PromptInput::IntBatch(vec![]),
                    other: json!({"prompt":[7,8]}).as_object().unwrap().clone(),
                    ..request.clone()
                },
                Ok(Some(vec![vec![7, 8]])),
            ),
        ]);
        for (name, request, expected) in cases {
            let body = serde_json::to_value(&request).unwrap();
            let planned = http_kv_input(&body, "/v1/completions", false).map(|input| match input {
                HttpKvInput::Direct(prompts) => Some(prompts),
                HttpKvInput::Render { .. } => None,
            });
            assert_eq!(
                planned.as_ref().map(|prompts| prompts.as_deref()),
                expected.as_ref().map(|prompts| prompts.as_deref()),
                "JSON planner: {name}"
            );
            let prepared = prepare_completion_direct_inputs(&request, &workers);
            assert_eq!(
                prepared.is_some(),
                matches!(planned, Ok(Some(_))),
                "typed planner: {name}"
            );
            if let Some(inputs) = prepared {
                assert_eq!(inputs.len(), 1, "{name}");
                assert_eq!(
                    inputs[workers[0].base_url()].as_ref(),
                    expected.unwrap().as_deref().unwrap(),
                    "{name}"
                );
            }
        }
        let mut batch_workers = workers;
        batch_workers.push(Arc::new(BasicWorker::new(
            "http://worker-b".into(),
            WorkerType::Regular,
        )));
        let batch = CompletionRequest {
            prompt: PromptInput::IntBatch(vec![vec![1, 2], vec![3, 4]]),
            ..request
        };
        let inputs = prepare_completion_direct_inputs(&batch, &batch_workers).unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!(
            inputs[batch_workers[0].base_url()].as_ref(),
            &[vec![1, 2], vec![3, 4]]
        );
        assert!(Arc::ptr_eq(
            &inputs[batch_workers[0].base_url()],
            &inputs[batch_workers[1].base_url()]
        ));
        for ids in [json!([1, 2]), json!([[1, 2], [3, 4]])] {
            let HttpKvInput::Direct(prompts) =
                http_kv_input(&json!({"input_ids":ids}), "/generate", false).unwrap()
            else {
                panic!("native token ids")
            };
            assert_eq!(prompts[0], vec![1, 2]);
        }
        for body in [
            json!({"input_ids":[]}),
            json!({"input_ids":[-1]}),
            json!({"input_ids":[1], "text":"preferred"}),
            json!({"input_ids":[1], "prompt":"preferred"}),
        ] {
            assert!(http_kv_input(&body, "/generate", false).is_err());
        }

        for body in [
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto"}),
            json!({"messages":[{"role":"assistant","tool_calls":[]}],"response_format":{"type":"json_object"}}),
            json!({"prompt":[1,2,3],"truncate_prompt_tokens":2}),
        ] {
            let route = if body.get("prompt").is_some() {
                "/v1/completions"
            } else {
                "/v1/chat/completions"
            };
            let HttpKvInput::Render { .. } = http_kv_input(&body, route, false).unwrap() else {
                panic!("render options")
            };
            assert!(super::http_tokenize_fallback(&body, route).is_none());
        }
        assert!(http_rendered_tokens(
            &json!({"token_ids":[1,2],"features":{"mm_hashes":{"image":["x"]}}})
        )
        .is_err());
    }

    #[test]
    fn image_inputs_require_one_worker_identified_image() {
        use serde_json::json;

        let rendered = |hashes, placements| {
            json!({
                "token_ids":[1,2,3],
                "features":{
                    "mm_hashes":{"image":hashes},
                    "mm_placeholders":{"image":placements}
                }
            })
        };
        let hash = "a".repeat(64);
        let placement = json!({"offset":1,"length":1});
        for (hashes, placements) in [
            (json!([format!("uuid:{hash}")]), json!([placement])),
            (json!([hash, hash]), json!([placement, placement])),
            (json!([hash]), json!([{"offset": 2, "length": 2}])),
        ] {
            assert!(super::http_rendered_image(&rendered(hashes, placements)).is_err());
        }

        let image = json!({"type":"image_url","image_url":{"url":"image"}});
        let body = json!({"messages":[{"role":"user","content":[image, image]}]});
        assert!(matches!(
            http_kv_input(&body, "/v1/chat/completions", true),
            Err("multimodal_input")
        ));
    }
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn model_dir() -> Option<String> {
        let dir = std::env::var("VLLM_ROUTER_MODEL")
            .ok()
            .filter(|s| !s.is_empty())?;
        Path::new(&dir)
            .join("tokenizer.json")
            .is_file()
            .then_some(dir)
    }

    fn python_bin() -> PathBuf {
        if let Ok(py) = std::env::var("PYTHON") {
            if !py.is_empty() {
                return PathBuf::from(py);
            }
        }
        if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
            let cand = PathBuf::from(venv).join("bin/python");
            if cand.is_file() {
                return cand;
            }
        }
        PathBuf::from("python3")
    }

    fn python_vllm_chat_ids(
        model: &str,
        messages: &serde_json::Value,
    ) -> Result<Option<Vec<u32>>, String> {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/python_vllm_chat_ids.py");
        let out = Command::new(python_bin())
            .arg(&script)
            .arg(model)
            .arg(messages.to_string())
            .output()
            .map_err(|e| format!("spawn python: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            if err.contains("ModuleNotFoundError") || err.contains("No module named") {
                return Ok(None);
            }
            return Err(format!(
                "python vllm tokenize failed ({:?}): {err}",
                out.status
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let ids = serde_json::from_slice(&out.stdout).or_else(|first_error| {
            stdout
                .lines()
                .rev()
                .map(str::trim)
                .find(|line| line.starts_with('['))
                .ok_or(first_error)
                .and_then(serde_json::from_str)
        });
        ids.map(Some)
            .map_err(|e| format!("python stdout not a json id list: {e}; stdout={}", stdout))
    }

    async fn rust_vllm_chat_ids(model: &str, messages: serde_json::Value) -> Vec<u32> {
        let frontend = VllmFrontend::load(model, Default::default(), None, None)
            .await
            .expect("vllm-chat load_model_backends");
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": model,
            "messages": messages,
            "max_tokens": 8,
            "add_generation_prompt": true
        }))
        .unwrap();
        tokenize_vllm(&req, &frontend, false)
            .expect("vllm-chat tokenize")
            .0
            .token_ids
            .to_vec()
    }

    #[test]
    fn preserves_reasoning_and_assistant_tool_history() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{
                "role": "assistant",
                "reasoning": "check the weather",
                "content": "calling tool",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": "{\"city\":\"Paris\"}"
                    }
                }]
            }]
        }))
        .unwrap();

        let messages = spec_messages_to_upstream(&request.messages, false).unwrap();
        let vllm_chat::ChatMessage::Assistant { content } = &messages[0] else {
            panic!("expected assistant message");
        };
        assert!(matches!(
            &content[0],
            AssistantContentBlock::Reasoning { text } if text == "check the weather"
        ));
        assert!(matches!(
            &content[1],
            AssistantContentBlock::Text { text } if text == "calling tool"
        ));
        assert!(matches!(
            &content[2],
            AssistantContentBlock::ToolCall(call)
                if call.id == "call-1"
                    && call.name == "weather"
                    && call.arguments == "{\"city\":\"Paris\"}"
        ));
    }

    #[test]
    fn rejects_unknown_roles_on_grpc_path() {
        for role in ["latest_reminder", "developer"] {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "messages": [{
                    "role": role,
                    "content": "Model-specific instructions."
                }]
            }))
            .unwrap();

            let error = spec_messages_to_upstream(&request.messages, false).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("chat message role `{role}` is not supported by the router gRPC frontend")
            );
        }
    }

    #[test]
    fn preserves_request_tools_and_named_choice() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "lookup weather",
                    "parameters": {"type": "object"}
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": {"name": "weather"}
            }
        }))
        .unwrap();

        let messages = spec_messages_to_upstream(&request.messages, false).unwrap();
        let tools = spec_tools_to_upstream(&request).unwrap();
        let choice = spec_tool_choice_to_upstream(request.tool_choice.as_ref()).unwrap();
        let chat = chat_request_from_openai(OpenAiChatRequest {
            request_id: "request-1".into(),
            messages,
            add_generation_prompt: request.add_generation_prompt,
            continue_final_message: request.continue_final_message,
            template_kwargs: Default::default(),
            tools,
            tool_choice: choice,
            parallel_tool_calls: true,
            reasoning_effort: None,
            response_format: None,
            structured_outputs: None,
            add_special_tokens: false,
            documents: None,
            priority: 0,
            cache_salt: None,
            data_parallel_rank: None,
            session_id: None,
        })
        .unwrap();
        assert_eq!(chat.initial_tools().len(), 1);
        assert_eq!(chat.initial_tools()[0].name, "weather");
        assert!(matches!(
            chat.tool_choice(),
            ChatToolChoice::Function { name } if name == "weather"
        ));
    }

    #[test]
    fn zero_argument_tool_gets_an_empty_schema_on_the_grpc_adapter() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "time?"}],
            "tools": [{
                "type": "function",
                "function": {"name": "get_current_time", "strict": true}
            }]
        }))
        .unwrap();

        assert!(request.tools.as_ref().unwrap()[0]
            .function
            .parameters
            .is_none());
        let tools = spec_tools_to_upstream(&request).unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_current_time");
        assert_eq!(tools[0].parameters, serde_json::json!({}));
        assert_eq!(tools[0].strict, Some(true));
    }

    #[tokio::test]
    async fn vllm_chat_tokenize_matches_python_vllm_user() {
        let Some(model) = model_dir() else {
            eprintln!("skip: set VLLM_ROUTER_MODEL to a model dir with tokenizer.json");
            return;
        };
        let messages = serde_json::json!([{"role": "user", "content": "hello"}]);
        let Some(py_ids) = python_vllm_chat_ids(&model, &messages).expect("python vllm") else {
            eprintln!("skip: python cannot import vllm (set PYTHON or VIRTUAL_ENV)");
            return;
        };
        let rust_ids = rust_vllm_chat_ids(&model, messages).await;
        assert_eq!(
            rust_ids, py_ids,
            "vllm-chat+vllm-tokenizer must match Python vllm.tokenizers.get_tokenizer"
        );
    }

    #[tokio::test]
    async fn vllm_chat_tokenize_matches_python_vllm_system_user() {
        let Some(model) = model_dir() else {
            eprintln!("skip: set VLLM_ROUTER_MODEL to a model dir with tokenizer.json");
            return;
        };
        let messages = serde_json::json!([
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "ping"}
        ]);
        let Some(py_ids) = python_vllm_chat_ids(&model, &messages).expect("python vllm") else {
            eprintln!("skip: python cannot import vllm (set PYTHON or VIRTUAL_ENV)");
            return;
        };
        let rust_ids = rust_vllm_chat_ids(&model, messages).await;
        assert_eq!(
            rust_ids, py_ids,
            "vllm-chat+vllm-tokenizer must match Python vllm on system+user"
        );
    }

    #[test]
    fn test_user_content_text_rejects_non_text_parts() {
        let parts = UserMessageContent::Parts(vec![
            serde_json::json!({
                "type": "audio_url",
                "audio_url": {"url": "data:audio/wav;base64,AAAA"}
            }),
            serde_json::json!({"type": "text", "text": "hello"}),
        ]);
        let err = user_content_text(&parts).unwrap_err();
        assert!(
            err.to_string().contains("multimodal chat is not supported"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_user_content_text_concatenates_text_parts() {
        let plain = UserMessageContent::Text("plain".to_string());
        assert_eq!(user_content_text(&plain).unwrap(), "plain");

        let parts = UserMessageContent::Parts(vec![
            serde_json::json!({"type": "text", "text": "foo"}),
            serde_json::json!({"type": "text", "text": "bar"}),
        ]);
        assert_eq!(user_content_text(&parts).unwrap(), "foobar");
    }

    #[test]
    fn test_user_content_text_rejects_malformed_text_part() {
        // `type == "text"` but no string `text` field.
        let parts = UserMessageContent::Parts(vec![serde_json::json!({"type": "text"})]);
        let err = user_content_text(&parts).unwrap_err();
        assert!(
            err.to_string().contains("missing a string `text` field"),
            "unexpected error: {err}"
        );
    }
    #[test]
    fn documents_preserve_strings_and_reject_non_string_values() {
        let mut request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role":"user", "content":"Question"}],
            "documents": [{"title":"Fact", "text":"北京"}]
        }))
        .unwrap();
        let documents = upstream_chat_request(&request, false, None)
            .unwrap()
            .documents
            .unwrap();
        assert_eq!(documents[0]["title"], "Fact");
        assert_eq!(documents[0]["text"], "北京");
        request
            .other
            .insert("documents".into(), serde_json::json!([{"text": 4}]));
        let error = upstream_chat_request(&request, false, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid documents"), "{error}");
        assert!(error.contains("expected a string"), "{error}");
    }
}
