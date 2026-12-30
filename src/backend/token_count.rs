//! Tokenizer/prompt-preparation equivalence fingerprints.
//!
//! These helpers live beside `EngineFrontend` preparation: they describe the
//! inputs that can change the rendered token IDs, so a prepared count and the
//! Engine's own count are only comparable when they match.

use crate::program_core::TokenizerFingerprint;
use crate::protocols::spec::ChatCompletionRequest;

/// Canonical JSON for a fingerprint: object keys sorted at every level.
///
/// `chat_template_kwargs` is a `HashMap`, so plain serialization would make the
/// fingerprint depend on iteration order and silently split one equivalence
/// class into many.
pub(crate) fn canonical_json(value: &serde_json::Value) -> String {
    fn write(value: &serde_json::Value, out: &mut String) {
        match value {
            serde_json::Value::Object(map) => {
                let mut keys = map.keys().collect::<Vec<_>>();
                keys.sort();
                out.push('{');
                for (index, key) in keys.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).unwrap_or_default());
                    out.push(':');
                    write(&map[key], out);
                }
                out.push('}');
            }
            serde_json::Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

/// Router-side token-equivalence class, shared across Engine targets.
///
/// Engine version/target identity is not available before admission and is not
/// included. A model pool must use equivalent tokenizer assets and templates
/// on every target. One mismatching target revokes this class pool-wide until
/// restart; probation on one target does not verify a heterogeneous fleet.
pub(crate) fn prepared_chat_fingerprint(prepared: &super::PreparedRequest) -> TokenizerFingerprint {
    // Composing a tool grammar replaces the wire constraint after rendering.
    // The verification class still depends on the format the template saw.
    let rendered_format = prepared
        .handle
        .output_chat
        .as_ref()
        .and_then(|chat| chat.chat_options.response_format.as_ref());
    chat_fingerprint(
        &prepared.request,
        prepared.tokenized.encode_backend,
        rendered_format,
    )
}

fn chat_fingerprint(
    request: &ChatCompletionRequest,
    encode_backend: &str,
    rendered_format: Option<&serde_json::Value>,
) -> TokenizerFingerprint {
    let env_model = std::env::var("VLLM_ROUTER_MODEL").unwrap_or_default();
    let env_tokenizer = std::env::var("VLLM_ROUTER_TOKENIZER").unwrap_or_default();
    // Only inputs that change the rendered token IDs belong in the fingerprint.
    // Per-request identity (`vllm_xargs`, `agent_hint`, session params),
    // sampling knobs and credentials must not split one equivalence class into
    // thousands of fingerprints.
    let options = canonical_json(&serde_json::json!({
        "chat_template_kwargs": request.chat_template_kwargs,
        "add_generation_prompt": request.add_generation_prompt,
        "continue_final_message": request.continue_final_message,
        "reasoning_effort": request.reasoning_effort,
        "response_format": rendered_format.cloned().unwrap_or_else(|| serde_json::json!(request.response_format)),
        "add_special_tokens": request.other.get("add_special_tokens"),
        "chat_template": request.other.get("chat_template"),
        "tools": request.tools,
        "functions": request.functions,
        "tool_choice": request.tool_choice,
        "parallel_tool_calls": request.parallel_tool_calls,
    }));
    TokenizerFingerprint::from_parts(&[
        "prepared_token_ids",
        request.model.as_deref().unwrap_or_default(),
        &env_model,
        &env_tokenizer,
        &options,
        encode_backend,
    ])
}

/// Fingerprint for a client-supplied token-ID prompt.
///
/// Those IDs are forwarded verbatim, so the only way the Engine count can differ
/// is per-request options (for example an implicit special token) or a model
/// mix-up; both are covered here.
pub(crate) fn client_token_ids_fingerprint(
    model_id: Option<&str>,
    model_pool: &str,
    endpoint: &str,
) -> TokenizerFingerprint {
    TokenizerFingerprint::from_parts(&[
        "client_token_ids",
        model_pool,
        endpoint,
        model_id.unwrap_or_default(),
    ])
}

/// Exact input-token count of a transparent JSON body, when its prompt is one
/// token-ID array.
pub(crate) fn exact_prompt_tokens_from_json(request: Option<&serde_json::Value>) -> Option<usize> {
    let request = request?;
    let array = request.get("prompt")?.as_array()?;
    if array.is_empty() {
        return None;
    }
    if !array.iter().all(|value| value.as_u64().is_some()) {
        return None;
    }
    crate::protocols::spec::exact_token_count(array.len(), request.as_object()?)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn fingerprint(overrides: Value) -> TokenizerFingerprint {
        let mut body = json!({
            "model": "model", "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "vllm_xargs": {"agentic_context": "{\"program_id\":\"p1\"}"},
            "metadata": {"trace": "abc"}
        });
        body.as_object_mut()
            .unwrap()
            .extend(overrides.as_object().unwrap().clone());
        chat_fingerprint(
            &serde_json::from_value(body).unwrap(),
            "vllm-tokenizer",
            None,
        )
    }

    #[test]
    fn prepared_fingerprint_ignores_per_request_identity() {
        assert_eq!(
            fingerprint(json!({})),
            fingerprint(json!({
                "vllm_xargs": {"agentic_context": "{\"program_id\":\"p2\"}"}
            })),
            "identity fields must not split the class"
        );
    }

    #[test]
    fn prepared_fingerprint_tracks_template_and_tool_options() {
        let base = fingerprint(json!({}));
        for change in [
            json!({"chat_template_kwargs": {"enable_thinking": true}}),
            json!({"tools": [{"type": "function", "function": {
                "name": "shell", "parameters": {"type": "object"}
            }}]}),
            json!({"add_special_tokens": true}),
        ] {
            assert_ne!(base, fingerprint(change.clone()), "{change}");
        }
    }

    #[test]
    fn response_format_must_have_its_own_verification_class() {
        assert_ne!(
            fingerprint(json!({"response_format": null})),
            fingerprint(json!({"response_format": {"type": "json_object"}}))
        );
    }

    #[test]
    fn composed_grammar_keeps_the_rendered_format_class() {
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [], "response_format": {"type":"json_object"}
        }))
        .unwrap();
        let original = chat_fingerprint(&request, "vllm-tokenizer", None);
        let format = json!(request.response_format.take());
        assert_eq!(
            original,
            chat_fingerprint(&request, "vllm-tokenizer", Some(&format))
        );
        assert_ne!(original, chat_fingerprint(&request, "vllm-tokenizer", None));
    }

    #[test]
    fn reasoning_effort_must_have_its_own_verification_class() {
        assert_ne!(
            fingerprint(json!({"reasoning_effort": "none"})),
            fingerprint(json!({"reasoning_effort": "high"}))
        );
    }

    #[test]
    fn client_token_ids_fingerprint_changes_with_pool_and_model() {
        let base = client_token_ids_fingerprint(Some("model-a"), "model-a", "/v1/completions");
        assert_eq!(
            base,
            client_token_ids_fingerprint(Some("model-a"), "model-a", "/v1/completions")
        );
        for (model, pool, endpoint) in [
            ("model-b", "model-a", "/v1/completions"),
            ("model-a", "other-pool", "/v1/completions"),
            ("model-a", "model-a", "/v1/chat/completions"),
        ] {
            assert_ne!(
                base,
                client_token_ids_fingerprint(Some(model), pool, endpoint)
            );
        }
    }
}
