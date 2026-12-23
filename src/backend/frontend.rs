//! Chat frontend for an all-`grpc://` worker pool.
//!
//! `prepare` tokenizes once (outside policy / retry). `dispatch` sends
//! the prepared `token_ids` to a chosen worker (`convert` + GenerateStream
//! + detok). Policy stays outside this type.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::Response;

use super::convert::{
    completion_prompt_logprobs, lower_completion_prompts, CompletionOptions, CompletionPrompt,
    CompletionPromptsWithOptions, PreparedCompletionPrompts,
};
use super::grpc::{FirstOutputCallback, GrpcEngineBackend, KvHandoff, PrefillProgressCallback};
use super::l1_encode_cache::{L1CacheConfig, L1CacheStats};
use super::preprocess::{
    decode_completion_text, tokenize_chat_request_timed, tokenize_completion_text, FrontendHandle,
    TokenizeOut, TokenizerCache,
};
use crate::protocols::spec::{ChatCompletionRequest, CompletionRequest};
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

#[derive(Clone)]
pub(crate) struct DispatchRequest {
    pub prepared: PreparedRequest,
    pub completion: Option<CompletionOptions>,
}

impl From<PreparedRequest> for DispatchRequest {
    fn from(prepared: PreparedRequest) -> Self {
        Self {
            prepared,
            completion: None,
        }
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
        mut request: ChatCompletionRequest,
    ) -> Result<PreparedRequest, PrepareError> {
        let (handle, t_req, resolve_ms) = self.resolve_with_defaults(&mut request).await?;
        let mut tokenized = tokenize_chat_request_timed(&request, &handle)
            .map_err(|e| PrepareError::Invalid(format!("preprocess: {e}")))?;
        truncate_grpc_prompt(&request, &mut tokenized)?;
        Ok(PreparedRequest {
            request: Arc::new(request),
            tokenized,
            handle,
            resolve_ms,
            t_req,
            shape: ResponseShape::Chat,
            emit_token_ids: false,
        })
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
        Ok(PreparedRequest {
            request: Arc::new(request),
            tokenized,
            handle,
            resolve_ms,
            t_req,
            shape: ResponseShape::Chat,
            emit_token_ids: false,
        })
    }

    /// Public preparation for `/v1/completions` rejects Stage 2 response options
    /// (`logprobs`, `echo`, `prompt_logprobs`, `logprob_token_ids`, and
    /// `return_tokens_as_token_ids`). The regular router uses
    /// `prepare_completions_for_dispatch` to carry those options.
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
        let lowered = lower_completion_prompts(request).map_err(PrepareError::Invalid)?;
        lowered
            .ensure_legacy_compatible()
            .map_err(PrepareError::Invalid)?;
        Ok(self
            .tokenize_completions(request, lowered)
            .await?
            .into_iter()
            .map(|item| item.prepared)
            .collect())
    }

    pub(crate) async fn prepare_completions_for_dispatch(
        &self,
        request: &CompletionRequest,
    ) -> Result<Vec<DispatchRequest>, PrepareError> {
        let lowered = lower_completion_prompts(request).map_err(PrepareError::Invalid)?;
        self.tokenize_completions(request, lowered).await
    }

    async fn tokenize_completions(
        &self,
        request: &CompletionRequest,
        lowered: CompletionPromptsWithOptions,
    ) -> Result<Vec<DispatchRequest>, PrepareError> {
        let CompletionPromptsWithOptions {
            prepared:
                PreparedCompletionPrompts {
                    mut chat,
                    prompts,
                    emit_token_ids,
                },
            echo_texts,
            options,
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
        for (prompt, echo_text) in prompts.into_iter().zip(echo_texts) {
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
            let pre_truncate_len = tokenized.token_ids.len();
            truncate_grpc_prompt(chat.as_ref(), &mut tokenized)?;
            // Text prompts already carry the client string, which is exact
            // — unless truncation cut dispatched ids. Truncation keeps the
            // suffix, so a pre-truncation string would echo tokens that were
            // never dispatched, and echo text, text_offset and prompt
            // logprobs would disagree. Decode from the truncated ids then,
            // like id prompts do; fall back to the client string when there
            // is no tokenizer to decode with. Decode whenever the prompt
            // text is needed downstream: for `echo`, and for the merged
            // prompt-logprob offsets, which continue from the prompt
            // length even without `echo`.
            let echo_text = if options.echo || completion_prompt_logprobs(&options).is_some() {
                match echo_text {
                    Some(text) if tokenized.token_ids.len() == pre_truncate_len => Some(text),
                    other => decode_completion_text(
                        &handle,
                        &tokenized.token_ids,
                        chat.skip_special_tokens,
                    )
                    .map_err(|error| PrepareError::Unavailable(error.to_string()))?
                    .or(other),
                }
            } else {
                None
            };
            prepared.push(DispatchRequest {
                prepared: PreparedRequest {
                    request: chat.clone(),
                    tokenized,
                    handle: handle.clone(),
                    resolve_ms,
                    t_req,
                    shape: ResponseShape::Completion,
                    emit_token_ids,
                },
                completion: Some(CompletionOptions {
                    echo_text,
                    ..options.clone()
                }),
            });
        }
        Ok(prepared)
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
            request: Arc::new(request),
            tokenized,
            handle,
            resolve_ms,
            t_req,
            shape: ResponseShape::Completion,
            emit_token_ids,
        })
    }

    /// Convert + GenerateStream + detok on the selected worker URL.
    pub async fn dispatch(&self, worker_url: &str, prepared: PreparedRequest) -> Response {
        self.dispatch_with_callbacks(worker_url, prepared.into(), None, None, None)
            .await
    }

    pub(crate) async fn dispatch_with_callbacks(
        &self,
        worker_url: &str,
        prepared: DispatchRequest,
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

    pub fn remove_worker(&self, worker_url: &str) {
        self.grpc.remove_client(worker_url);
    }

    /// P/D prefill leg: one sampled token on `worker_url`. Returns the
    /// engine's `kv_transfer_params` for the decode leg, if it sent any.
    /// Kept for callers of the unary API. The router uses [`Self::prefill_streaming`].
    pub async fn prefill(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
    ) -> Result<Option<serde_json::Value>, Response> {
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
    pub async fn prefill_streaming(
        &self,
        worker_url: &str,
        prepared: &PreparedRequest,
        engine_request_id: String,
        kv_transfer_params: &serde_json::Value,
        on_progress: impl FnMut(u64),
    ) -> Result<Option<serde_json::Value>, Response> {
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
        let handoff = KvHandoff {
            engine_request_id: Some(engine_request_id),
            kv_transfer_params,
        };
        self.grpc
            .dispatch_prepared(worker_url, prepared.into(), None, None, handoff, None)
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
    async fn prompt_logprobs_keep_per_prompt_text_without_echo() {
        let frontend = EngineFrontend::new();
        frontend.pin_test_token_ids(vec![1, 2]);
        let request = serde_json::from_value(serde_json::json!({
            "prompt": ["first", "second"], "prompt_logprobs": 1
        }))
        .unwrap();
        let prepared = frontend
            .prepare_completions_for_dispatch(&request)
            .await
            .unwrap();
        assert_eq!(prepared.len(), 2);
        for (item, expected) in prepared.iter().zip(["first", "second"]) {
            let options = item.completion.as_ref().unwrap();
            assert!(!options.echo);
            assert_eq!(options.prompt_logprobs, Some(1));
            assert_eq!(options.echo_text.as_deref(), Some(expected));
        }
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
