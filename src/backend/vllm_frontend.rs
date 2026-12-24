//! Adapter for `vllm-chat`, `vllm-tokenizer`, and `vllm-text`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use serde_json::Value;
use vllm_chat::{
    load_model_backends, register_builtin_models, ChatContent, ChatMessage, ChatOptions,
    ChatRequest, ChatRole, ChatTool, ChatToolChoice, EffortValue, GenerationPromptMode,
    LoadModelBackendsOptions, LoadedModelBackends, ModelRegistry, ResolvedToolContext,
    SamplingParams,
};
use vllm_text::{Prompt, TextDecodeOptions};

use super::encode_cache::{FrontendCache, PromptEncoder};
use super::l1_encode_cache::{load_boundary_matcher, L1Cache, L1Encoder};
use super::tokenizer_determinism::deterministic_model;
use vllm_tokenizer::{IncrementalDecoder, Tokenizer};

pub use vllm_chat::ChatContentPart as UpstreamContentPart;
pub use vllm_chat::ChatMessage as UpstreamChatMessage;
pub use vllm_chat::MediaPartSource;
pub use vllm_tokenizer::DynTokenizer;
pub use vllm_tokenizer::IncrementalDecoder as IncrementalDecoderTrait;

/// Media the router can ask the chat template to mark. The smg `Modality`
/// stays inside this adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaModality {
    Image,
    Audio,
    Video,
}

impl MediaModality {
    fn upstream(self) -> llm_multimodal::Modality {
        match self {
            Self::Image => llm_multimodal::Modality::Image,
            Self::Audio => llm_multimodal::Modality::Audio,
            Self::Video => llm_multimodal::Modality::Video,
        }
    }
}

#[derive(Clone)]
pub struct VllmFrontend {
    backends: Arc<LoadedModelBackends>,
    encoder: PromptEncoder,
}

impl VllmFrontend {
    pub(crate) async fn load(
        model_id: &str,
        default_chat_template_kwargs: HashMap<String, Value>,
        cache: Option<Arc<FrontendCache>>,
        l1_cache: Option<Arc<L1Cache>>,
    ) -> vllm_chat::Result<Self> {
        // Media parts render through the template only when the model's
        // multimodal config loads; otherwise keep the text-only backend.
        let mut registry = ModelRegistry::new();
        registry.register(register_builtin_models);
        let backends = match load_model_backends(
            model_id,
            LoadModelBackendsOptions {
                language_model_only: false,
                default_chat_template_kwargs: default_chat_template_kwargs.clone(),
                ..Default::default()
            },
            &registry,
        )
        .await
        {
            Ok(backends) => backends,
            Err(error) => {
                tracing::info!(model_id, %error, "multimodal chat unavailable; loading text-only");
                load_model_backends(
                    model_id,
                    LoadModelBackendsOptions {
                        language_model_only: true,
                        default_chat_template_kwargs,
                        ..Default::default()
                    },
                    &registry,
                )
                .await?
            }
        };
        let cache = if cache.is_some() {
            match deterministic_model(model_id).await {
                Ok(true) => cache,
                result => {
                    tracing::warn!(
                        model_id,
                        ?result,
                        "L0 disabled: tokenizer determinism is not established"
                    );
                    None
                }
            }
        } else {
            None
        };
        let tokenizer = backends.text_backend.tokenizer();
        let l1 = match l1_cache {
            Some(l1_cache) => {
                let matcher = load_boundary_matcher(model_id)
                    .await
                    .and_then(|matcher| matcher.probed(tokenizer.as_ref()));
                match matcher {
                    Ok(matcher) => {
                        tracing::info!(model_id, boundaries = ?matcher.tokens(), "L1 enabled");
                        Some(L1Encoder::new(model_id, l1_cache, matcher))
                    }
                    Err(error) => {
                        tracing::warn!(model_id, %error, "L1 disabled for this model");
                        None
                    }
                }
            }
            None => None,
        };
        let encoder = PromptEncoder::new(model_id, tokenizer, cache).with_l1_cache(l1);
        Ok(Self {
            backends: Arc::new(backends),
            encoder,
        })
    }

    pub fn tokenizer(&self) -> DynTokenizer {
        self.backends.text_backend.tokenizer()
    }

    /// The token ids the chat template renders for one `modality` item, which
    /// the worker expands in place; `None` when the model has no such input.
    pub fn media_marker(&self, modality: MediaModality) -> Option<Vec<u32>> {
        let token = self
            .backends
            .chat_backend
            .multimodal_model_info()?
            .placeholder_token(modality.upstream())?;
        let tokenizer = self.tokenizer();
        match tokenizer.token_to_id(token) {
            Some(id) => Some(vec![id]),
            None => tokenizer
                .encode(token, false)
                .ok()
                .filter(|ids| !ids.is_empty()),
        }
    }

    pub fn default_temperature(&self) -> Result<Option<f32>> {
        Ok(self
            .backends
            .text_backend
            .sampling_hints()?
            .default_temperature)
    }

    /// Returns IDs, cached token count, template ms, encode ms and the
    /// renderer's media order (`None` means request order).
    #[allow(clippy::type_complexity)]
    pub fn chat_tokenize_with_media_order(
        &self,
        request: &ChatRequest,
    ) -> vllm_chat::Result<(Arc<[u32]>, usize, f64, f64, Option<Vec<MediaPartSource>>)> {
        let t0 = Instant::now();
        let rendered = self.backends.chat_backend.chat_renderer().render(request)?;
        let template_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let encoded = self
            .encoder
            .encode_detailed(
                rendered.prompt,
                request.add_special_tokens,
                request.cache_salt.as_deref(),
            )
            .map_err(|error| vllm_chat::Error::ChatTemplate(error.to_string()))?;
        let encode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        Ok((
            encoded.ids,
            encoded.cached_tokens,
            template_ms,
            encode_ms,
            rendered.media_order,
        ))
    }

    /// Encode one plain-text `/v1/completions` prompt through the same
    /// `PromptEncoder` chat uses. L0 always applies; L1 prefix reuse is
    /// skipped when `add_special_tokens` is true, so with the completion
    /// default only L0 applies. No chat template is applied.
    /// Returns IDs, cached token count, and encode ms.
    pub fn text_tokenize_timed(
        &self,
        text: &str,
        add_special_tokens: bool,
        cache_salt: Option<&str>,
    ) -> vllm_tokenizer::Result<(Arc<[u32]>, usize, f64)> {
        let t0 = Instant::now();
        let encoded = self.encoder.encode_detailed(
            Prompt::Text(text.to_string()),
            add_special_tokens,
            cache_salt,
        )?;
        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((encoded.ids, encoded.cached_tokens, encode_ms))
    }
}

pub struct OpenAiChatRequest {
    pub request_id: String,
    pub messages: Vec<ChatMessage>,
    pub add_generation_prompt: Option<bool>,
    pub continue_final_message: bool,
    pub template_kwargs: HashMap<String, Value>,
    pub tools: Vec<ChatTool>,
    pub tool_choice: Option<ChatToolChoice>,
    pub parallel_tool_calls: bool,
    pub reasoning_effort: Option<EffortValue>,
    pub response_format: Option<Value>,
    pub add_special_tokens: bool,
    pub documents: Option<Vec<Value>>,
    pub priority: i32,
    pub cache_salt: Option<String>,
    pub data_parallel_rank: Option<u32>,
    pub session_id: Option<String>,
}

pub fn chat_request_from_openai(input: OpenAiChatRequest) -> Result<ChatRequest> {
    // Keep this lowering aligned with vLLM main
    // server/routes/openai/chat_completions/convert.rs::prepare_chat_request.
    // That function is pub(super) and route-owned, so importing it would
    // require vllm-server. Replace this adapter if upstream exposes a public,
    // frontend-only OpenAI -> ChatRequest lowering API.
    let generation_prompt_mode = match (
        input.add_generation_prompt,
        input.continue_final_message,
        input.messages.last().map(ChatMessage::role),
    ) {
        (Some(true), true, _) => {
            bail!("cannot set both continue_final_message and add_generation_prompt")
        }
        (_, true, Some(ChatRole::Assistant)) => GenerationPromptMode::ContinueFinalAssistant,
        (_, true, _) => bail!("continue_final_message requires a final assistant message"),
        (Some(false), false, _) => GenerationPromptMode::NoGenerationPrompt,
        (None | Some(true), false, _) => GenerationPromptMode::StartNewAssistant,
    };
    let tool_context = ResolvedToolContext::new(
        &input.messages,
        input.tools,
        input.tool_choice,
        input.parallel_tool_calls,
    )?;

    let request = ChatRequest {
        request_id: input.request_id,
        messages: input.messages,
        sampling_params: SamplingParams::default(),
        chat_options: ChatOptions {
            generation_prompt_mode,
            reasoning_effort: input.reasoning_effort,
            response_format: input.response_format,
            template_kwargs: input.template_kwargs,
            ..ChatOptions::default()
        },
        tool_context,
        decode_options: TextDecodeOptions::default(),
        intermediate: true,
        prompt_truncation: None,
        priority: input.priority,
        documents: input
            .documents
            .map(|documents| {
                documents
                    .into_iter()
                    .map(serde_json::from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()
            .map_err(|error| anyhow::anyhow!("invalid documents: {error}"))?,
        cache_salt: input.cache_salt,
        add_special_tokens: input.add_special_tokens,
        data_parallel_rank: input.data_parallel_rank,
        session_id: input.session_id,
        lora_request: None,
        return_prompt_text: false,
    };
    request.validate()?;
    Ok(request)
}

pub fn user_text(text: impl Into<String>) -> ChatMessage {
    ChatMessage::user(ChatContent::Text(text.into()))
}

pub fn user_parts(parts: Vec<UpstreamContentPart>) -> ChatMessage {
    ChatMessage::user(ChatContent::Parts(parts))
}

pub fn system_text(text: impl Into<String>) -> ChatMessage {
    ChatMessage::system(ChatContent::Text(text.into()))
}

pub fn tool_text(content: impl Into<String>, tool_call_id: impl Into<String>) -> ChatMessage {
    ChatMessage::tool_response(ChatContent::Text(content.into()), tool_call_id)
}

pub fn decode_stream<'a>(
    tokenizer: &'a dyn Tokenizer,
    prompt_token_ids: &[u32],
    skip_special_tokens: bool,
) -> Box<dyn IncrementalDecoder + 'a> {
    tokenizer.create_decode_stream(prompt_token_ids, skip_special_tokens, 0)
}

pub fn emit_detok(
    decoder: &mut dyn IncrementalDecoder,
    token_ids: &[u32],
) -> vllm_tokenizer::Result<String> {
    let mut out = String::new();
    for &id in token_ids {
        decoder.push_token(id)?;
        if let Some(chunk) = decoder.next_chunk() {
            out.push_str(&chunk.text);
        }
    }
    Ok(out)
}
