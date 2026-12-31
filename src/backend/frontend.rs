//! Chat frontend for an all-`grpc://` worker pool.
//!
//! `prepare` tokenizes once (outside policy / retry). `dispatch` sends
//! the prepared `token_ids` to a chosen worker (`convert` + GenerateStream
//! + detok). Policy stays outside this type.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::Response;

use super::convert::{prepare_grpc_completion_prompts, CompletionPrompt};
use super::encoder::{EncoderCall, EncoderError, EncoderOptions, EncoderReply};
use super::grpc::{
    FirstOutputCallback, GrpcEngineBackend, KvHandoff, PrefillProgressCallback, PrefillReply,
};
use super::l1_encode_cache::{L1CacheConfig, L1CacheStats};
use super::pb;
use super::preprocess::{
    prepare_chat_request_timed, tokenize_completion_text, ChatPreparation, FrontendHandle,
    TokenizeOut, TokenizerCache,
};
pub use super::vllm_frontend::MediaPartSource;
use crate::protocols::media::media_part_kind;
use crate::protocols::spec::{
    ChatCompletionRequest, ChatMessage, CompletionRequest, UserMessageContent,
};
use crate::tokenizer::{TokenizerCacheConfig, TokenizerCacheStats};

/// Client-facing response shape. The internal pipeline is always chat-shaped;
/// `/v1/completions` needs the legacy `text_completion` payload instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseShape {
    Chat,
    Completion,
}

/// Failure from the gRPC prepare stage, split by who must act on it.
#[derive(Debug, Clone)]
pub enum PrepareError {
    /// Tokenizer / sampling-default failures: model assets are not ready yet.
    Unavailable(String),
    /// The request itself cannot be prepared; the client must change it.
    Invalid(String),
}

impl std::fmt::Display for PrepareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(message) | Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PrepareError {}

/// Tokenized request ready for policy + `dispatch`. Both client routes land
/// here; `shape` records which one, and completions reuses the chat shape.
#[derive(Clone)]
pub struct PreparedRequest {
    pub request: Arc<ChatCompletionRequest>,
    pub tokenized: TokenizeOut,
    pub handle: FrontendHandle,
    pub resolve_ms: f64,
    pub t_req: Instant,
    pub shape: ResponseShape,
    /// Client opted in with `return_token_ids`; ids are withheld otherwise.
    pub emit_token_ids: bool,
}

impl PreparedRequest {
    fn new(
        request: Arc<ChatCompletionRequest>,
        tokenized: TokenizeOut,
        (handle, t_req, resolve_ms): (FrontendHandle, Instant, f64),
        shape: ResponseShape,
    ) -> Self {
        Self {
            request,
            tokenized,
            handle,
            resolve_ms,
            t_req,
            shape,
            emit_token_ids: false,
        }
    }

    pub(crate) fn requires_chat_preflight(&self) -> bool {
        self.handle.engine_reasoning_gate.is_some()
    }

    pub(crate) fn parsed_sse(&self) -> bool {
        self.handle.output_chat.is_some() && self.request.stream
    }

    /// The prompt as the worker will see it, for routing and admission: the
    /// EPD-expanded prompt when known, else the tokenized prompt.
    pub fn routing_token_ids(&self) -> &[u32] {
        self.shared_prompt_ids()
    }

    /// Keep the decoder and chat processor on the same expanded EPD prompt.
    pub(super) fn shared_prompt_ids(&self) -> &Arc<[u32]> {
        self.encoded_media()
            .and_then(|media| media.routing_token_ids.as_ref())
            .unwrap_or(&self.tokenized.token_ids)
    }

    /// Token ids for `cache_aware` prefix matching. Admission still uses
    /// [`Self::routing_token_ids`]: the expanded length is unchanged. Media
    /// spans are tagged with their identity so two items that expand to the
    /// same pads do not share prefix credit after the first media item. A
    /// missing hash credits only the text before that item.
    pub fn cache_routing_token_ids(&self) -> Vec<u32> {
        let ids = self.routing_token_ids();
        let Some(media) = self.encoded_media() else {
            return ids.to_vec();
        };
        let mut tagged = ids.to_vec();
        let mut first_media = None;
        for item in &media.items {
            let Some(pb::media_item::Source::Features(feature)) = &item.source else {
                continue;
            };
            let start = feature.offset as usize;
            let len = feature.length as usize;
            first_media = Some(first_media.unwrap_or(start));
            let identity = feature
                .mm_hash
                .as_deref()
                .filter(|hash| !hash.is_empty())
                .or(Some(feature.identifier.as_str()).filter(|id| !id.is_empty()));
            let Some(identity) = identity else {
                return ids[..first_media.unwrap_or(0).min(ids.len())].to_vec();
            };
            if start.saturating_add(len) > tagged.len() {
                continue;
            }
            let tag = media_identity_tokens(identity, len);
            tagged[start..start + len].copy_from_slice(&tag);
        }
        tagged
    }

    pub fn media(&self) -> Option<&MediaState> {
        self.handle.media.as_ref()
    }

    /// Mark this prepared request as waiting for the encoder stage.
    pub(crate) fn set_pending_media(&mut self, order: Option<Vec<MediaPartSource>>) {
        self.handle.media = Some(MediaState::Pending { order });
    }

    /// Replace the EPD media: the encoder stage's result, or what P
    /// returned for D after preprocessing raw media itself.
    pub fn set_media(&mut self, media: GrpcMedia) {
        self.handle.media = Some(MediaState::Encoded(Box::new(media)));
    }

    fn encoded_media(&self) -> Option<&GrpcMedia> {
        match &self.handle.media {
            Some(MediaState::Encoded(media)) => Some(media),
            _ => None,
        }
    }

    /// The request as an E→P→D decode worker gets it: the prompt layout and
    /// KV, not P's encoder-cache reservations.
    pub fn for_decode(mut self) -> Self {
        if let Some(MediaState::Encoded(media)) = self.handle.media.as_mut() {
            media.ec_transfer_params = None;
        }
        self
    }

    /// Whether P has to preprocess the media itself, so D's features and
    /// expanded prompt exist only once P has answered.
    pub fn needs_prefill_media(&self) -> bool {
        self.encoded_media().is_some_and(GrpcMedia::has_raw_items)
    }

    /// Featured embeddings with no raw media: Decode needs a KV handoff to
    /// obtain them. Text-only and raw-fallback-before-P are false.
    pub fn metadata_only_media(&self) -> bool {
        self.encoded_media().is_some_and(GrpcMedia::metadata_only)
    }

    /// Exact prompt length the worker receives. `None` while EPD media still
    /// sit at unexpanded markers: the marker prompt is shorter than the
    /// worker's, so it must not be reported as exact.
    pub fn exact_prompt_tokens(&self) -> Option<usize> {
        let markers_remain = match &self.handle.media {
            None => false,
            Some(MediaState::Pending { order }) => {
                media_markers_present(&self.request, order.as_deref())
            }
            Some(MediaState::Encoded(media)) => match &media.routing_token_ids {
                Some(ids) => return Some(ids.len()),
                None => !media.items.is_empty(),
            },
        };
        (!markers_remain).then(|| self.tokenized.token_ids.len())
    }
}

/// Where a gRPC EPD request's media stand. The encoder stage
/// (`routers::http::epd::grpc`) moves `Pending` to `Encoded`, before
/// selection unless Mooncake needs the consumer first.
#[derive(Clone, Debug)]
pub enum MediaState {
    /// `token_ids` hold one unexpanded template marker per media part, in
    /// the renderer's order; `None` is request order.
    Pending {
        order: Option<Vec<MediaPartSource>>,
    },
    Encoded(Box<GrpcMedia>),
}

fn media_identity_tokens(identity: &str, len: usize) -> Vec<u32> {
    let bytes = identity.as_bytes();
    (0..len)
        .map(|i| {
            let mut n = 0x9e37_79b9u32.wrapping_mul((i as u32).wrapping_add(1));
            for &byte in bytes {
                n = n.rotate_left(5) ^ u32::from(byte);
            }
            n
        })
        .collect()
}

impl MediaState {
    pub(crate) fn apply(&self, proto: &mut pb::GenerateRequest) -> Result<(), String> {
        match self {
            Self::Pending { .. } => Err("gRPC EPD media was not encoded before dispatch".into()),
            Self::Encoded(media) => media.apply(proto),
        }
    }
}

/// Media a gRPC EPD request owes the worker.
#[derive(Clone, Debug, Default)]
pub struct GrpcMedia {
    /// Placeholder order: metadata-only features at their expanded range, and
    /// raw media the worker still preprocesses at its marker.
    pub(super) items: Vec<pb::MediaItem>,
    pub(super) ec_transfer_params: Option<serde_json::Value>,
    /// The worker's expanded prompt, spliced from the encoders' placeholder
    /// ranges; `None` when an item's expansion is unknown.
    pub(super) routing_token_ids: Option<Arc<[u32]>>,
    /// The prompt sent to the worker when it differs from the tokenized one:
    /// feature ranges spliced in, raw items still at their marker.
    pub(super) prompt_token_ids: Option<Arc<[u32]>>,
}

impl GrpcMedia {
    /// The consumer loads these items from the EC connector.
    pub fn with_ec_transfer_params(mut self, params: serde_json::Value) -> Self {
        self.ec_transfer_params = Some(params);
        self
    }

    pub fn items(&self) -> &[pb::MediaItem] {
        &self.items
    }

    pub fn ec_transfer_params(&self) -> Option<&serde_json::Value> {
        self.ec_transfer_params.as_ref()
    }

    pub fn routing_token_ids(&self) -> Option<&[u32]> {
        self.routing_token_ids.as_deref()
    }

    pub fn prompt_token_ids(&self) -> Option<&[u32]> {
        self.prompt_token_ids.as_deref()
    }

    fn has_raw_items(&self) -> bool {
        self.items
            .iter()
            .any(|item| !matches!(item.source, Some(pb::media_item::Source::Features(_))))
    }

    fn metadata_only(&self) -> bool {
        !self.items.is_empty() && !self.has_raw_items()
    }

    /// What D gets after P preprocessed raw media: P's expanded prompt and
    /// metadata-only features. A language-model-only D cannot take raw media.
    pub(crate) fn from_prefill(prompt: pb::PromptInfo, items: usize) -> Result<Self, String> {
        let usable = prompt.media.iter().all(|item| {
            matches!(&item.source, Some(pb::media_item::Source::Features(feature))
                if feature.kwargs.is_some())
        });
        if prompt.media.len() != items || !usable || prompt.token_ids.is_empty() {
            return Err(format!(
                "prefill returned {} media features and {} prompt tokens for {items} raw items",
                prompt.media.len(),
                prompt.token_ids.len()
            ));
        }
        let ids: Arc<[u32]> = prompt.token_ids.into();
        Ok(Self {
            items: prompt.media,
            routing_token_ids: Some(ids.clone()),
            prompt_token_ids: Some(ids),
            ..Default::default()
        })
    }

    fn apply(&self, proto: &mut pb::GenerateRequest) -> Result<(), String> {
        if let Some(ids) = &self.prompt_token_ids {
            proto.prompt = Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: ids.to_vec(),
            }));
        }
        proto.media = self.items.clone();
        // The encoder already applied these options, and vLLM rejects them
        // next to features. Raw media still needs them.
        if !self.items.is_empty() && !self.has_raw_items() {
            proto.media_io_kwargs = None;
        }
        if let Some(params) = &self.ec_transfer_params {
            super::convert::set_ec_transfer_params(proto, params)?;
        }
        Ok(())
    }
}

/// Load-once tokenizer + tonic client. One replica per router process.
#[derive(Clone, Debug)]
pub struct EngineFrontend {
    tokenizer: Arc<TokenizerCache>,
    grpc: GrpcEngineBackend,
}

impl Default for EngineFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineFrontend {
    pub fn new() -> Self {
        Self {
            tokenizer: Arc::new(TokenizerCache::new()),
            grpc: GrpcEngineBackend::new(),
        }
    }

    pub fn with_request_timeout(request_timeout: Duration) -> Self {
        Self {
            tokenizer: Arc::new(TokenizerCache::new()),
            grpc: GrpcEngineBackend::with_timeouts(Duration::from_secs(10), request_timeout),
        }
    }

    pub(crate) fn with_worker_auth(mut self, auth: super::WorkerAuth) -> Self {
        self.grpc.auth = auth;
        self
    }

    pub(crate) fn worker_key(&self, url: &str) -> Option<Arc<str>> {
        self.grpc.auth.key_for(url)
    }

    pub(crate) fn with_sse_stall_timeout(mut self, timeout: Duration) -> Self {
        self.grpc.sse_stall_timeout = timeout;
        self
    }

    pub(crate) fn worker_auth(&self) -> &super::WorkerAuth {
        &self.grpc.auth
    }

    /// Enable L0 with a shared budget across models.
    pub fn with_tokenizer_cache(
        request_timeout: Duration,
        config: TokenizerCacheConfig,
    ) -> anyhow::Result<Self> {
        Self::with_encoding_caches(request_timeout, Some(config), None)
    }

    /// Enable L0 (exact) and/or L1 (prefix) encoding caches.
    pub fn with_encoding_caches(
        request_timeout: Duration,
        l0: Option<TokenizerCacheConfig>,
        l1: Option<L1CacheConfig>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            tokenizer: Arc::new(TokenizerCache::with_caches(l0, l1)?),
            ..Self::with_request_timeout(request_timeout)
        })
    }

    pub(crate) fn from_env(request_timeout: Duration) -> anyhow::Result<Self> {
        Self::with_encoding_caches(
            request_timeout,
            super::encode_cache::config_from_env()?,
            super::l1_encode_cache::config_from_env()?,
        )
    }

    /// L0 stats across models, or None when disabled.
    pub fn tokenizer_cache_stats(&self) -> Option<TokenizerCacheStats> {
        self.tokenizer.encoding_cache_stats()
    }

    /// L1 stats across models, or None when disabled.
    pub fn l1_cache_stats(&self) -> Option<L1CacheStats> {
        self.tokenizer.l1_cache_stats()
    }

    /// Tests only: bypass model loading by returning these fake prompt ids.
    pub fn pin_test_token_ids(&self, token_ids: Vec<u32>) {
        self.tokenizer.pin_test_token_ids(token_ids);
    }

    /// Tokenizer handle + sampling defaults shared by both prepare paths;
    /// returns the request start instant and the resolve-stage milliseconds.
    async fn resolve_with_defaults(
        &self,
        request: &mut ChatCompletionRequest,
    ) -> Result<(FrontendHandle, Instant, f64), PrepareError> {
        let t_req = Instant::now();
        let handle = self
            .tokenizer
            .resolve(request.model.as_deref())
            .await
            .map_err(|e| PrepareError::Unavailable(format!("tokenizer: {e}")))?;
        if request.temperature.is_none() {
            request.temperature = Some(
                handle
                    .default_temperature()
                    .map_err(|e| PrepareError::Unavailable(format!("sampling defaults: {e}")))?
                    .unwrap_or(1.0),
            );
        }
        let resolve_ms = t_req.elapsed().as_secs_f64() * 1000.0;
        Ok((handle, t_req, resolve_ms))
    }

    /// Chat template + encode. Call once, before `policy.select`.
    pub async fn prepare(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<PreparedRequest, PrepareError> {
        self.prepare_chat(request, false).await
    }

    /// On gRPC EPD, render media markers in template order. The encoder
    /// stage fills the media before dispatch.
    pub async fn prepare_with_media(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<PreparedRequest, PrepareError> {
        self.prepare_chat(request, true).await
    }

    async fn prepare_chat(
        &self,
        mut request: ChatCompletionRequest,
        allow_media: bool,
    ) -> Result<PreparedRequest, PrepareError> {
        let (mut handle, t_req, resolve_ms) = self.resolve_with_defaults(&mut request).await?;
        let ChatPreparation {
            mut tokenized,
            output_chat,
            template_kwargs,
            media_order,
        } = prepare_chat_request_timed(&mut request, &handle, allow_media)
            .map_err(|e| PrepareError::Invalid(format!("preprocess: {e}")))?;
        // Text-only chat on an EPD pool still truncates. A positive limit can
        // cut a marker away from its media item, so only that case is rejected.
        if allow_media && media_markers_present(&request, media_order.as_deref()) {
            reject_positive_media_truncation(&request)?;
        } else {
            truncate_grpc_prompt(&request, &mut tokenized)?;
        }
        let started = Instant::now();
        let reasoning_ended = match output_chat.as_ref() {
            Some(chat) => handle
                .apply_chat_output_grammar(&mut request, chat, &tokenized.token_ids)
                .map_err(|e| PrepareError::Invalid(format!("preprocess: {e}")))?,
            None => None,
        };
        // Explicit answer constraints need the same thinking mode as rendering,
        // even when the output parser did not construct a tool grammar. Keep
        // the initial state unset unless the grammar covers token zero.
        let constrained = output_chat.as_ref().is_some_and(|chat| {
            chat.sampling_params.structured_outputs.is_some()
                || request
                    .structured_outputs
                    .as_ref()
                    .is_some_and(|p| p.structural_tag.is_some())
        });
        let engine_reasoning_gate = if constrained
            && (reasoning_ended.is_some() || handle.reasoning_parser_name().is_some())
        {
            Some(super::pb::EngineReasoningGate {
                reasoning_ended,
                // Keep field 2 for workers that predate the JSON encoding.
                chat_template_kwargs_encoding: Some(super::pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargs(
                    super::convert::json_to_proto_struct(&serde_json::json!(template_kwargs))
                        .map_err(PrepareError::Invalid)?,
                )),
            })
        } else {
            None
        };
        tokenized.adapt_ms += started.elapsed().as_secs_f64() * 1000.0;
        handle.output_chat = output_chat;
        handle.engine_reasoning_gate = engine_reasoning_gate.map(Arc::new);
        let mut prepared = PreparedRequest::new(
            Arc::new(request),
            tokenized,
            (handle, t_req, resolve_ms),
            ResponseShape::Chat,
        );
        if allow_media {
            prepared.set_pending_media(media_order);
        }
        Ok(prepared)
    }

    pub async fn prepare_for_token_count(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<PreparedRequest, PrepareError> {
        let (handle, t_req, resolve_ms) = self.resolve_with_defaults(&mut request).await?;
        let mut tokenized =
            crate::backend::preprocess::tokenize_chat_request_for_count_timed(&request, &handle)
                .map_err(|e| PrepareError::Invalid(format!("preprocess: {e}")))?;
        // The Engine applies the same left truncation, so counting the
        // untruncated rendering would overstate the Engine input.
        truncate_grpc_prompt(&request, &mut tokenized)?;
        Ok(PreparedRequest::new(
            Arc::new(request),
            tokenized,
            (handle, t_req, resolve_ms),
            ResponseShape::Chat,
        ))
    }

    /// Wire adapter path for `/v1/completions` on the regular gRPC pool.
    ///
    /// Accepts every prompt form. Text is tokenized once here (outside policy
    /// and retry) through the same `PromptEncoder` chat uses, so L0 applies
    /// (L1 prefix reuse only when `add_special_tokens` is false); client ids
    /// pass through untouched. One `PreparedRequest` comes back per prompt sequence, in client order —
    /// that is the fan-out unit Stage 3 will dispatch. The HTTP route serves
    /// exactly one sequence and rejects a batch with 400 before any
    /// tokenization happens; fanning out batched prompts is Stage 3.
    /// The gRPC P/D route never calls this: it lowers through the
    /// token-id-only `prepare_grpc_completion` and `prepare_token_ids`.
    pub async fn prepare_completions(
        &self,
        request: &CompletionRequest,
    ) -> Result<Vec<PreparedRequest>, PrepareError> {
        let lowered = prepare_grpc_completion_prompts(request).map_err(PrepareError::Invalid)?;
        let crate::backend::convert::PreparedCompletionPrompts {
            mut chat,
            prompts,
            emit_token_ids,
        } = lowered;
        let add_special_tokens = match request.other.get("add_special_tokens") {
            None => true,
            Some(value) => value.as_bool().ok_or_else(|| {
                PrepareError::Invalid("add_special_tokens must be a boolean".to_string())
            })?,
        };
        let (handle, t_req, resolve_ms) = self.resolve_with_defaults(&mut chat).await?;
        // Same cache salt chat uses, so L0 entries are salted identically.
        let cache_salt = chat
            .other
            .get("cache_salt")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let chat = Arc::new(chat);
        let mut prepared = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let mut tokenized = match prompt {
                CompletionPrompt::Ids(ids) => TokenizeOut {
                    token_ids: Arc::from(ids),
                    adapt_ms: 0.0,
                    template_ms: 0.0,
                    encode_ms: 0.0,
                    encode_backend: "completions-token-ids",
                    cached_tokens: 0,
                },
                CompletionPrompt::Text(text) => tokenize_completion_text(
                    &handle,
                    &text,
                    add_special_tokens,
                    cache_salt.as_deref(),
                )
                // The tokenizer is already resolved at this point, so an
                // encode failure is the client's input, not an outage: 400.
                .map_err(|error| PrepareError::Invalid(error.to_string()))?,
            };
            if tokenized.token_ids.is_empty() {
                return Err(PrepareError::Invalid(
                    "completion prompt produced no token ids".to_string(),
                ));
            }
            truncate_grpc_prompt(chat.as_ref(), &mut tokenized)?;
            prepared.push(PreparedRequest {
                emit_token_ids,
                ..PreparedRequest::new(
                    chat.clone(),
                    tokenized,
                    (handle.clone(), t_req, resolve_ms),
                    ResponseShape::Completion,
                )
            });
        }
        Ok(prepared)
    }

    /// One gRPC EPD encoder call on `encoder_url`.
    pub(crate) async fn encode_media(
        &self,
        encoder_url: &str,
        options: &EncoderOptions,
        call: EncoderCall<'_>,
    ) -> Result<EncoderReply, EncoderError> {
        super::encoder::encode(&self.grpc, encoder_url, options, call).await
    }

    /// Wire adapter path for `/v1/completions` on the gRPC pool: the client
    /// already sent token ids, so there is no chat template / router tokenize.
    /// Sampling defaults are resolved like `prepare`; encode fields report 0.
    pub async fn prepare_token_ids(
        &self,
        mut request: ChatCompletionRequest,
        token_ids: Vec<u32>,
        emit_token_ids: bool,
    ) -> Result<PreparedRequest, PrepareError> {
        let (handle, t_req, resolve_ms) = self.resolve_with_defaults(&mut request).await?;
        let mut tokenized = TokenizeOut {
            token_ids: Arc::from(token_ids),
            adapt_ms: 0.0,
            template_ms: 0.0,
            encode_ms: 0.0,
            encode_backend: "completions-token-ids",
            cached_tokens: 0,
        };
        truncate_grpc_prompt(&request, &mut tokenized)?;
        Ok(PreparedRequest {
            emit_token_ids,
            ..PreparedRequest::new(
                Arc::new(request),
                tokenized,
                (handle, t_req, resolve_ms),
                ResponseShape::Completion,
            )
        })
    }

    /// Convert + GenerateStream + detok on the selected worker URL.
    pub async fn dispatch(&self, worker_url: &str, prepared: PreparedRequest) -> Response {
        self.dispatch_with_callbacks(worker_url, prepared, None, None, None)
            .await
    }

    pub(crate) async fn dispatch_with_callbacks(
        &self,
        worker_url: &str,
        prepared: PreparedRequest,
        on_first_output: Option<FirstOutputCallback>,
        on_progress: Option<PrefillProgressCallback>,
        observer: Option<std::sync::Arc<super::outcome::EngineOutcomeObserver>>,
    ) -> Response {
        self.grpc
            .dispatch_prepared(
                worker_url,
                prepared,
                on_first_output,
                on_progress,
                KvHandoff::default(),
                observer,
            )
            .await
    }

    pub(crate) async fn preflight_chat(
        &self,
        prepared: &mut PreparedRequest,
        prefill: Option<&str>,
        decode: &str,
    ) -> Result<(), Response> {
        if !prepared.requires_chat_preflight() {
            return Ok(());
        }
        let check_decode = self.grpc.checked_channel(decode, prepared);
        prepared.handle.checked_channels = Some(if let Some(prefill) = prefill {
            let (p, d) =
                tokio::try_join!(self.grpc.checked_channel(prefill, prepared), check_decode)?;
            Arc::from([(prefill.to_owned(), p), (decode.to_owned(), d)])
        } else {
            Arc::from([(decode.to_owned(), check_decode.await?)])
        });
        Ok(())
    }

    pub fn remove_worker(&self, worker_url: &str) {
        self.grpc.remove_client(worker_url);
    }

    /// P/D prefill leg: one sampled token on `worker_url`. Returns the
    /// engine's `kv_transfer_params` for the decode leg, if it sent any, and
    /// the media D needs when P preprocessed it.
    /// Kept for callers of the unary API. The router uses [`Self::prefill_streaming`].
    #[allow(clippy::result_large_err)]
    pub async fn prefill(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
    ) -> Result<PrefillReply, Response> {
        self.grpc
            .prefill_prepared(
                worker_url,
                prepared,
                engine_request_id,
                kv_transfer_params,
                None::<fn(u64)>,
            )
            .await
    }

    /// P/D prefill leg as a stream, reporting each prefill progress update.
    #[allow(clippy::result_large_err)]
    pub async fn prefill_streaming(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
        on_progress: impl FnMut(u64),
    ) -> Result<PrefillReply, Response> {
        self.grpc
            .prefill_prepared(
                worker_url,
                prepared,
                engine_request_id,
                kv_transfer_params,
                Some(on_progress),
            )
            .await
    }

    /// P/D decode leg: the client's chat on `worker_url`, reading prompt KV
    /// through `kv_transfer_params`.
    pub async fn dispatch_decode(
        &self,
        worker_url: &str,
        prepared: PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: Option<serde_json::Value>,
    ) -> Response {
        self.dispatch_decode_observed(
            worker_url,
            prepared,
            engine_request_id,
            kv_transfer_params,
            None,
        )
        .await
    }

    pub(crate) async fn dispatch_decode_observed(
        &self,
        worker_url: &str,
        prepared: PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: Option<serde_json::Value>,
        observer: Option<Arc<super::EngineOutcomeObserver>>,
    ) -> Response {
        let handoff = KvHandoff {
            engine_request_id: Some(engine_request_id),
            kv_transfer_params,
        };
        self.grpc
            .dispatch_prepared(worker_url, prepared, None, None, handoff, observer)
            .await
    }
}

fn truncate_grpc_prompt(
    request: &ChatCompletionRequest,
    tokenized: &mut TokenizeOut,
) -> Result<(), PrepareError> {
    if let Some(value) = request
        .other
        .get("truncate_prompt_tokens")
        .filter(|value| !value.is_null())
    {
        let limit = value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                PrepareError::Invalid(
                    "truncate_prompt_tokens must be a non-negative 32-bit integer on gRPC".into(),
                )
            })? as usize;
        // The gRPC protocol's zero means no truncation; positive limits keep
        // the suffix. Sending the already-truncated IDs makes placement and
        // dispatch agree, even when the worker applies the same limit again.
        if limit > 0 && tokenized.token_ids.len() > limit {
            let removed = tokenized.token_ids.len() - limit;
            tokenized.token_ids = Arc::from(&tokenized.token_ids[removed..]);
            // L1 reuses a prefix; truncation keeps the suffix.
            tokenized.cached_tokens = tokenized.cached_tokens.saturating_sub(removed);
        }
    }
    Ok(())
}

/// `Some` is the renderer's placeholder list (`Some([])` dropped every item).
/// `None` means request order, so the request itself says whether markers exist.
fn media_markers_present(
    request: &ChatCompletionRequest,
    order: Option<&[MediaPartSource]>,
) -> bool {
    match order {
        Some(order) => !order.is_empty(),
        None => request_has_media_part(request),
    }
}

fn request_has_media_part(request: &ChatCompletionRequest) -> bool {
    request.messages.iter().any(|message| match message {
        ChatMessage::System { content, .. } | ChatMessage::User { content, .. } => {
            content_has_media(content)
        }
        ChatMessage::Assistant { content, .. } => content.as_ref().is_some_and(content_has_media),
        ChatMessage::Tool { content, .. } => value_has_media(content),
        ChatMessage::Function { .. } => false,
        ChatMessage::Other(value) => value_has_media(value),
    })
}

fn content_has_media(content: &UserMessageContent) -> bool {
    match content {
        UserMessageContent::Text(_) => false,
        UserMessageContent::Parts(parts) => parts.iter().any(part_is_media),
    }
}

fn part_is_media(part: &serde_json::Value) -> bool {
    media_part_kind(part).is_some_and(|kind| !kind.is_embeds())
}

fn value_has_media(value: &serde_json::Value) -> bool {
    if part_is_media(value) {
        return true;
    }
    match value {
        serde_json::Value::Array(items) => items.iter().any(value_has_media),
        serde_json::Value::Object(object) => object.get("content").is_some_and(value_has_media),
        _ => false,
    }
}

/// Zero is the gRPC no-op. A positive limit is rejected once markers exist.
fn reject_positive_media_truncation(request: &ChatCompletionRequest) -> Result<(), PrepareError> {
    let Some(value) = request
        .other
        .get("truncate_prompt_tokens")
        .filter(|value| !value.is_null())
    else {
        return Ok(());
    };
    let limit = value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| {
            PrepareError::Invalid(
                "truncate_prompt_tokens must be a non-negative 32-bit integer on gRPC".into(),
            )
        })?;
    if limit > 0 {
        return Err(PrepareError::Invalid(
            "truncate_prompt_tokens is not supported with gRPC EPD media".into(),
        ));
    }
    Ok(())
}

/// HTTP pools proxy the request body, so the router never tokenizes and the
/// L0/L1 switches have no effect. Say so instead of ignoring them silently.
pub(crate) fn warn_ignored_encoding_caches() {
    for name in ignored_cache_switches(|name| std::env::var(name).ok()) {
        tracing::warn!("{name} is ignored: HTTP worker pools do not tokenize in the router");
    }
}

fn ignored_cache_switches(read: impl Fn(&str) -> Option<String>) -> Vec<&'static str> {
    ["VLLM_ROUTER_L0_CACHE", "VLLM_ROUTER_L1_CACHE"]
        .into_iter()
        .filter(|name| !matches!(read(name).as_deref(), None | Some("" | "0" | "false")))
        .collect()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn truncation_counts_only_cached_tokens_in_retained_suffix() {
        let request = serde_json::from_value(serde_json::json!({
            "messages": [], "truncate_prompt_tokens": 3
        }))
        .unwrap();
        for (cached_tokens, expected) in [(0, 0), (2, 0), (4, 1), (6, 3)] {
            let mut tokenized = TokenizeOut {
                token_ids: Arc::from([1, 2, 3, 4, 5, 6]),
                adapt_ms: 0.0,
                template_ms: 0.0,
                encode_ms: 0.0,
                encode_backend: "test",
                cached_tokens,
            };
            truncate_grpc_prompt(&request, &mut tokenized).unwrap();
            assert_eq!(tokenized.token_ids.as_ref(), &[4, 5, 6]);
            assert_eq!(tokenized.cached_tokens, expected);
        }
    }

    #[tokio::test]
    async fn epd_text_only_truncation_still_applies() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2, 3, 4, 5, 6]);
        let text: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
            "truncate_prompt_tokens": 3
        }))
        .unwrap();
        let prepared = frontend.prepare_with_media(text).await.unwrap();
        assert_eq!(prepared.tokenized.token_ids.as_ref(), &[4, 5, 6]);

        let zero: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}],
            "truncate_prompt_tokens": 0
        }))
        .unwrap();
        let prepared = frontend.prepare_with_media(zero).await.unwrap();
        assert_eq!(prepared.tokenized.token_ids.as_ref(), &[1, 2, 3, 4, 5, 6]);

        let media: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}],
            "truncate_prompt_tokens": 2
        }))
        .unwrap();
        match frontend.prepare_with_media(media).await {
            Err(err) => {
                assert!(err
                    .to_string()
                    .contains("not supported with gRPC EPD media"))
            }
            Ok(_) => panic!("media truncation was accepted"),
        }
    }

    #[tokio::test]
    async fn exact_prompt_tokens_withholds_only_unexpanded_epd_media() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2, 3, 4, 5, 6, 7]);
        let plain: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let prepared = frontend.prepare(plain).await.unwrap();
        assert_eq!(prepared.exact_prompt_tokens(), Some(7));

        // Text-only chat on an EPD pool: the truncated prompt is what PD gets,
        // whether or not the encoder stage has run yet.
        let text: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
            "truncate_prompt_tokens": 4
        }))
        .unwrap();
        let mut prepared = frontend.prepare_with_media(text).await.unwrap();
        assert_eq!(prepared.exact_prompt_tokens(), Some(4));
        prepared.set_media(GrpcMedia::default());
        assert_eq!(prepared.exact_prompt_tokens(), Some(4));

        // Markers are shorter than PD's prompt until the encoder expands them,
        // and stay so when an encoder call failed and PD expands the item.
        let image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}]
        }))
        .unwrap();
        let mut prepared = frontend.prepare_with_media(image).await.unwrap();
        assert_eq!(prepared.exact_prompt_tokens(), None);
        let raw = GrpcMedia {
            items: vec![pb::MediaItem::default()],
            ..Default::default()
        };
        prepared.set_media(raw.clone());
        assert_eq!(prepared.exact_prompt_tokens(), None);
        prepared.set_media(GrpcMedia {
            routing_token_ids: Some(Arc::from([9; 11])),
            ..raw
        });
        assert_eq!(prepared.exact_prompt_tokens(), Some(11));
    }

    #[tokio::test]
    async fn prepared_request_keeps_the_public_struct_literal() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2, 3]);
        let text: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let prepared = frontend.prepare(text).await.unwrap();
        // Downstream crates still build this with the seven public fields.
        let rebuilt = PreparedRequest {
            request: prepared.request.clone(),
            tokenized: prepared.tokenized.clone(),
            handle: prepared.handle.clone(),
            resolve_ms: prepared.resolve_ms,
            t_req: prepared.t_req,
            shape: prepared.shape,
            emit_token_ids: prepared.emit_token_ids,
        };
        assert_eq!(rebuilt.tokenized.token_ids, prepared.tokenized.token_ids);
        assert!(rebuilt.media().is_none());
    }

    #[tokio::test]
    async fn pending_media_cannot_be_dispatched() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2, 3]);
        let image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}]
        }))
        .unwrap();
        let prepared = frontend.prepare_with_media(image).await.unwrap();
        let mut proto = pb::GenerateRequest::default();
        let error = prepared.media().unwrap().apply(&mut proto).unwrap_err();
        assert!(error.contains("not encoded"), "{error}");
    }

    #[tokio::test]
    async fn decode_keeps_epd_media_but_not_ec_params() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2, 3]);
        let image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}]
        }))
        .unwrap();
        let mut prepared = frontend.prepare_with_media(image).await.unwrap();
        prepared.set_media(
            GrpcMedia {
                items: vec![pb::MediaItem::default()],
                ..Default::default()
            }
            .with_ec_transfer_params(serde_json::json!({"ec_items": []})),
        );

        let Some(MediaState::Encoded(media)) = prepared.for_decode().media().cloned() else {
            panic!("decode keeps the encoded media");
        };
        assert_eq!(media.items.len(), 1);
        assert!(media.ec_transfer_params.is_none());
    }

    #[tokio::test]
    async fn cache_routing_tokens_tag_media_identity_and_keep_length() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![50, 2, 2, 2, 51]);
        let video: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "http://x/a.mp4"}}
            ]}]
        }))
        .unwrap();
        let mut prepared = frontend.prepare_with_media(video).await.unwrap();
        let feature = |hash: &str| pb::MediaItem {
            source: Some(pb::media_item::Source::Features(
                pb::PreprocessedMediaFeatures {
                    identifier: hash.into(),
                    mm_hash: Some(hash.into()),
                    offset: 1,
                    length: 3,
                    ..Default::default()
                },
            )),
            ..Default::default()
        };
        let pads: Arc<[u32]> = Arc::from([50, 2, 2, 2, 51]);
        prepared.set_media(GrpcMedia {
            items: vec![feature("vid-a")],
            routing_token_ids: Some(pads.clone()),
            ..Default::default()
        });
        let a = prepared.cache_routing_token_ids();
        assert_eq!(a.len(), 5);
        assert_eq!(a[0], 50);
        assert_ne!(&a[1..4], &[2, 2, 2]);
        prepared.set_media(GrpcMedia {
            items: vec![feature("vid-b")],
            routing_token_ids: Some(pads.clone()),
            ..Default::default()
        });
        let b = prepared.cache_routing_token_ids();
        assert_eq!(b.len(), prepared.routing_token_ids().len());
        assert_ne!(a, b);
        prepared.set_media(GrpcMedia {
            items: vec![pb::MediaItem {
                source: Some(pb::media_item::Source::Features(
                    pb::PreprocessedMediaFeatures {
                        offset: 1,
                        length: 3,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            }],
            routing_token_ids: Some(pads),
            ..Default::default()
        });
        assert_eq!(prepared.cache_routing_token_ids(), vec![50]);
    }

    #[test]
    fn reported_media_order_decides_truncation() {
        let text: ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({"messages": []})).unwrap();
        assert!(!media_markers_present(&text, Some(&[])));
        assert!(media_markers_present(
            &text,
            Some(&[MediaPartSource {
                message_index: 0,
                content_part_index: 1,
            }])
        ));
        let image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
            ]}]
        }))
        .unwrap();
        assert!(media_markers_present(&image, None));
        assert!(!media_markers_present(&image, Some(&[])));
    }

    #[test]
    fn http_pools_report_requested_cache_switches() {
        let read = |values: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                values
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.to_string())
            }
        };
        assert!(ignored_cache_switches(read(&[])).is_empty());
        assert!(ignored_cache_switches(read(&[("VLLM_ROUTER_L1_CACHE", "0")])).is_empty());
        assert_eq!(
            ignored_cache_switches(read(&[
                ("VLLM_ROUTER_L0_CACHE", "1"),
                ("VLLM_ROUTER_L1_CACHE", "true"),
            ])),
            ["VLLM_ROUTER_L0_CACHE", "VLLM_ROUTER_L1_CACHE"]
        );
    }

    #[tokio::test]
    async fn completion_tokenize_failure_is_a_client_error() {
        // The tokenizer is already resolved by the time text is encoded, so
        // an encode failure is the client's input, not an outage: 400,
        // like chat's tokenize failures — not 503.
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(Vec::new());
        let request: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt": "hello"})).unwrap();
        match frontend.prepare_completions(&request).await {
            Ok(_) => panic!("empty test pin must fail text encode"),
            Err(error) => assert!(matches!(error, PrepareError::Invalid(_)), "{error}"),
        }
    }
}
