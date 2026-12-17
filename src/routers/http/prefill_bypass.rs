//! Prefill bypass policy and dispatch for native vLLM P/D.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use axum::{
    body::Body,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
};
use futures_util::{stream, FutureExt, StreamExt};
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::Value;
use uuid::Uuid;

use super::super::{
    dp_utils,
    pd_kv_state::PdKvState,
    pd_router::select_decode_stage,
    pd_types::{error_chain, Loads, PdAttempt, PdEndpoint, PdLoadSample, Stage},
    vllm_service_discovery::ServiceRegistry,
};
use super::{
    grpc_decode_outcome, own_grpc_decode, read_response_body, record_grpc_decode_stream_failure,
    response_with_body, DecodeCommitInput, DecodePoolSource, PDRouterError, ResponseBody,
    ServiceType, VllmPDRouter, PD_BUFFERED_BODY_LIMIT_BYTES,
};
use crate::backend::{
    control::get_grpc_server_info, is_grpc_url, preprocess::http_cache_read_fallback,
    PreparedRequest,
};
use crate::config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode};
use crate::core::{Worker, WorkerRegistry};
use crate::kv_index::discovery::split_worker_rank;
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::{kv_aware_ops, KvAwarePolicy, LoadBalancingPolicy, PromptHashes};
use crate::routers::{header_utils, RouterTrait};

const PREFILL_CAPACITY_REFRESH: Duration = Duration::from_secs(5);
const PREFILL_CAPACITY_TIMEOUT: Duration = Duration::from_secs(3);
const PREFILL_CAPACITY_MAX_AGE: Duration = PREFILL_CAPACITY_REFRESH.saturating_mul(2);
const PREFILL_CAPACITY_BODY_LIMIT_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PdPrefillBypassPolicy {
    #[value(name = "short_suffix")]
    ShortSuffix,
    #[value(name = "busy_prefill")]
    BusyPrefill,
    #[value(name = "short_suffix_or_busy_prefill")]
    ShortSuffixOrBusyPrefill,
}

impl PdPrefillBypassPolicy {
    fn uses_prefill_load(self) -> bool {
        self != Self::ShortSuffix
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdPrefillBypassConfig {
    /// Exclusive upper limit on Decode-local prefill tokens. Defaults to 2048.
    pub max_tokens: usize,
    /// Maximum fraction of the input left to prefill in the suffix check.
    pub max_ratio: f64,
    /// Enable bypass with this policy. Unset keeps bypass off.
    pub policy: Option<PdPrefillBypassPolicy>,
    /// Prefill is busy when active tokens exceed this fraction of its batch budget.
    pub p_busy_token_ratio: Option<f64>,
}

impl Default for PdPrefillBypassConfig {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            max_ratio: 0.7,
            policy: None,
            p_busy_token_ratio: None,
        }
    }
}

/// Estimated prompt and remaining work, based on verified Decode-local KV.
#[derive(Clone, Copy)]
struct PrefillEstimate {
    prompt_tokens: usize,
    remaining_tokens: usize,
}

#[derive(Debug)]
enum PrefillRegistration {
    Worker(Weak<dyn Worker>),
    Discovered(Weak<[u8]>),
}

fn capacity_targets(
    registry: &WorkerRegistry,
    discovery: Option<&ServiceRegistry>,
) -> HashMap<String, Vec<PrefillRegistration>> {
    let mut bases = HashMap::<_, Vec<_>>::new();
    if let Some(discovery) = discovery {
        for (address, registration, _) in discovery.registrations(ServiceType::Prefill) {
            bases
                .entry(VllmPDRouter::discovered_base_url(&address))
                .or_default()
                .push(PrefillRegistration::Discovered(registration));
        }
    } else {
        for worker in registry.get_prefill_workers() {
            bases
                .entry(worker.base_url().to_owned())
                .or_default()
                .push(PrefillRegistration::Worker(Arc::downgrade(&worker)));
        }
    }
    bases
}

#[derive(Debug)]
struct PrefillCapacitySample {
    capacity: Option<(u64, Instant)>,
    registrations: Vec<PrefillRegistration>,
}

impl PrefillCapacitySample {
    fn is_current(&self, worker: &dyn Worker, registry: &WorkerRegistry) -> bool {
        let mut selected = false;
        let current = self
            .registrations
            .iter()
            .all(|registration| match registration {
                PrefillRegistration::Discovered(entry) => {
                    // The discovery registry is the sole owner of this handle.
                    selected = true;
                    entry.strong_count() > 0
                }
                PrefillRegistration::Worker(old) => old.upgrade().is_some_and(|old| {
                    selected |= std::ptr::addr_eq(old.as_ref(), worker);
                    registry
                        .get_by_url(old.url())
                        .is_some_and(|current| Arc::ptr_eq(&old, &current))
                }),
            });
        current && selected
    }
}

/// Validated, enabled Prefill bypass policy.
#[derive(Debug)]
pub(crate) struct PrefillBypass {
    config: PdPrefillBypassConfig,
    prefill_capacities: Arc<RwLock<HashMap<String, PrefillCapacitySample>>>,
    capacity_refresh: OnceLock<tokio::task::AbortHandle>,
}

impl Drop for PrefillBypass {
    fn drop(&mut self) {
        if let Some(task) = self.capacity_refresh.get() {
            task.abort();
        }
    }
}

impl PrefillBypass {
    fn from_config(config: PdPrefillBypassConfig) -> Result<Option<Self>, String> {
        let Some(policy) = config.policy else {
            return Ok(None);
        };
        if config.max_tokens < 2 {
            return Err(
                "--pd-bypass-d-max-tokens must be at least 2 when bypass is enabled".into(),
            );
        }
        if !(0.0 < config.max_ratio && config.max_ratio <= 1.0) {
            return Err("--pd-bypass-d-max-ratio must be in (0, 1]".into());
        }
        if config
            .p_busy_token_ratio
            .is_some_and(|ratio| !ratio.is_finite() || ratio < 0.0)
        {
            return Err("--pd-bypass-p-busy-ratio must be finite and non-negative".into());
        }
        if policy.uses_prefill_load() && config.p_busy_token_ratio.is_none() {
            return Err(
                "busy_prefill and short_suffix_or_busy_prefill require --pd-bypass-p-busy-ratio"
                    .into(),
            );
        }
        Ok(Some(Self {
            config,
            prefill_capacities: Arc::default(),
            capacity_refresh: OnceLock::new(),
        }))
    }

    fn needs_prefill_load(&self) -> bool {
        self.config
            .policy
            .is_some_and(PdPrefillBypassPolicy::uses_prefill_load)
    }

    fn prefill_capacity(&self, worker: &dyn Worker, registry: &WorkerRegistry) -> Option<u64> {
        if !self.needs_prefill_load() {
            return None;
        }
        let capacities = self.prefill_capacities.read();
        let sample = capacities.get(worker.base_url())?;
        let (capacity, observed_at) = sample.capacity?;
        (observed_at.elapsed() <= PREFILL_CAPACITY_MAX_AGE && sample.is_current(worker, registry))
            .then_some(capacity)
    }

    fn token_ceiling(&self, prompt_tokens: usize) -> usize {
        self.config.max_tokens.min(prompt_tokens)
    }

    /// Return the inclusive token limit for the worker using the dispatch-time load.
    fn dispatch_limit(
        &self,
        estimate: PrefillEstimate,
        prefill_token_ratio: Option<f64>,
    ) -> Option<usize> {
        use PdPrefillBypassPolicy::{BusyPrefill, ShortSuffix, ShortSuffixOrBusyPrefill};

        let busy = self
            .config
            .p_busy_token_ratio
            .zip(prefill_token_ratio)
            .is_some_and(|(threshold, ratio)| ratio > threshold);
        let ceiling = self.token_ceiling(estimate.prompt_tokens);
        let limit = match self.config.policy {
            Some(BusyPrefill | ShortSuffixOrBusyPrefill) if busy => ceiling,
            Some(ShortSuffix | ShortSuffixOrBusyPrefill) => {
                // Compare the fraction itself at the boundary: 0.017 * 3000 rounds above 51.
                let prompt = estimate.prompt_tokens as f64;
                let whole = (self.config.max_ratio * prompt).floor();
                ceiling.min(whole as usize + usize::from(whole / prompt < self.config.max_ratio))
            }
            _ => return None,
        };
        let limit = limit.checked_sub(1)?;
        (estimate.remaining_tokens <= limit).then_some(limit)
    }
}

fn unsupported_options(request: &Value) -> bool {
    let option = |key: &str| request.get(key).filter(|value| !value.is_null());
    [
        "kv_transfer_params",
        "ec_transfer_params",
        "prompt_embeds",
        "truncate_prompt_tokens",
        "suffix",
    ]
    .into_iter()
    .any(|key| option(key).is_some())
        || ["n", "best_of"]
            .into_iter()
            .filter_map(option)
            .any(|v| v.as_u64() != Some(1))
        || ["use_beam_search", "echo", "logprobs", "top_logprobs"]
            .into_iter()
            .filter_map(option)
            .any(|v| v.as_bool() != Some(false))
        || ["extra_body", "sampling_params", "sampling_parameters"]
            .into_iter()
            .filter_map(option)
            .any(unsupported_options)
}

fn eligible_request(path: &str, request: &Value) -> bool {
    if http_cache_read_fallback(request).is_some() || unsupported_options(request) {
        return false;
    }
    match path {
        "/v1/chat/completions" => request
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                !messages.is_empty()
                    && messages.iter().all(|message| {
                        ["tool_calls", "function_call"]
                            .iter()
                            .all(|key| message.get(key).is_none_or(Value::is_null))
                            && message.get("content").is_some_and(|content| {
                                content.is_string()
                                    || content.as_array().is_some_and(|parts| {
                                        !parts.is_empty()
                                            && parts.iter().all(|part| {
                                                part.get("type").and_then(Value::as_str)
                                                    == Some("text")
                                            })
                                    })
                            })
                    })
            }),
        "/v1/completions" => request.get("prompt").is_some_and(|prompt| {
            prompt.is_string()
                || prompt.as_array().is_some_and(|tokens| {
                    !tokens.is_empty() && tokens.iter().all(|token| token.as_u64().is_some())
                })
        }),
        _ => false,
    }
}

const LIMIT_FIELD: &str = "max_local_prefill_tokens";
const ERROR_CODE: &str = "local_prefill_limit_exceeded";
const ERROR_HEADER: &str = "x-vllm-error-code";

fn http_rejected(status: http::StatusCode, headers: &http::HeaderMap) -> bool {
    status == http::StatusCode::UNPROCESSABLE_ENTITY
        && headers
            .get(ERROR_HEADER)
            .and_then(|value| value.to_str().ok())
            == Some(ERROR_CODE)
}

fn local_params(limit: usize) -> Value {
    serde_json::json!({
        "do_remote_prefill": false,
        "do_remote_decode": false,
        (LIMIT_FIELD): limit,
    })
}

fn grpc_rejected(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::FailedPrecondition
        && status
            .metadata()
            .get(ERROR_HEADER)
            .and_then(|value| value.to_str().ok())
            == Some(ERROR_CODE)
}

pub(crate) fn prepare_prefill_bypass(
    config: PdPrefillBypassConfig,
    router: &RouterConfig,
) -> Result<Option<PrefillBypass>, String> {
    let Some(feature) = PrefillBypass::from_config(config)? else {
        return Ok(None);
    };
    if router.enable_igw {
        return Err("prefill bypass is incompatible with IGW (--enable-igw)".into());
    }
    let RoutingMode::VllmPrefillDecode { decode_urls, .. } = &router.mode else {
        return Err("prefill bypass requires vLLM P/D".into());
    };
    if router.epd.is_some()
        || router.kv_connector != KvConnector::Nixl
        || !matches!(
            router.mode.get_decode_policy(&router.policy),
            PolicyConfig::KvAware { .. }
        )
    {
        return Err(
            "prefill bypass requires single-router NIXL P/D with kv_aware Decode and no EPD".into(),
        );
    }
    for url in decode_urls {
        if router
            .pd_kv_event_sources
            .contains_key(split_worker_rank(url).0)
        {
            tracing::warn!(worker = %url, "Decode with --pd-kv-events or --kv-hybrid-layout stays on P/D. Bypass requires worker-reported KV sources and capabilities.");
        }
    }
    Ok(Some(feature))
}

pub(crate) fn install_prefill_bypass(
    router: &dyn RouterTrait,
    feature: Option<PrefillBypass>,
) -> Result<(), String> {
    let Some(feature) = feature else {
        return Ok(());
    };
    router
        .as_any()
        .downcast_ref::<VllmPDRouter>()
        .ok_or_else(|| "prefill bypass requires a vLLM P/D router".to_string())?
        .set_prefill_bypass(feature)
}

#[derive(Clone, Copy)]
enum Transport<'a> {
    Http,
    Grpc {
        prepared: &'a PreparedRequest,
        prompts: &'a Arc<[Vec<u32>]>,
    },
}

#[derive(Clone, Copy)]
struct BeforePrefill<'a> {
    request: &'a Value,
    path: &'a str,
    headers: Option<&'a HeaderMap>,
    transport: Transport<'a>,
    prefill: &'a dyn Worker,
    decode: &'a Arc<dyn Worker>,
    attempt: &'a PdAttempt,
    commit: Option<&'a DecodeCommitInput>,
}

tokio::task_local! {
    // The split retry reuses native admission with bypass disabled only for that future.
    static SPLIT_RETRY: ();
}

impl VllmPDRouter {
    /// Install the optional policy before the router serves requests.
    /// Load-based policies need a Tokio runtime for capacity probes.
    pub fn configure_prefill_bypass(
        &self,
        router: &RouterConfig,
        config: PdPrefillBypassConfig,
    ) -> Result<(), String> {
        install_prefill_bypass(self, prepare_prefill_bypass(config, router)?)
    }

    fn set_prefill_bypass(&self, feature: PrefillBypass) -> Result<(), String> {
        if feature.needs_prefill_load() && tokio::runtime::Handle::try_current().is_err() {
            return Err("Prefill capacity probing requires a Tokio runtime".into());
        }
        let config = feature.config;
        self.prefill_bypass
            .set(feature)
            .map_err(|_| "prefill bypass is already configured".to_string())?;
        RouterMetrics::init_prefill_bypass();
        tracing::info!(
            policy = ?config.policy,
            p_busy_ratio = ?config.p_busy_token_ratio,
            "Prefill bypass enabled max_tokens={} max_ratio={}",
            config.max_tokens, config.max_ratio
        );
        let Some(state) = &self.pd_router.kv_state else {
            return Ok(());
        };
        if self.use_discovery {
            let registry = self.service_registry.clone();
            let connector = self.kv_connector;
            let dp_size = self.intra_node_data_parallel_size;
            state.track_discovered_decodes(move || {
                let mut decodes = Vec::new();
                for (address, registration, size) in registry.registrations(ServiceType::Decode) {
                    let workers = Self::expand_discovery_candidates(
                        vec![(address, String::new(), size)],
                        ServiceType::Decode,
                        connector,
                        dp_size,
                    )
                    .unwrap_or_default();
                    decodes.extend(
                        workers
                            .into_iter()
                            .map(|worker| (worker, registration.clone())),
                    );
                }
                decodes
            });
        }
        if let Some(feature) = self
            .prefill_bypass
            .get()
            .filter(|feature| feature.needs_prefill_load())
        {
            let capacities = feature.prefill_capacities.clone();
            let state = state.clone();
            let registry = self.pd_router.worker_registry.clone();
            let services = self.use_discovery.then(|| self.service_registry.clone());
            let refresh = async move {
                let mut interval = tokio::time::interval(PREFILL_CAPACITY_REFRESH);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    interval.tick().await;
                    // Each worker reports the batch budget for its ranks. Capacity
                    // discovery is independent of P's routing policy and KV events.
                    let targets = capacity_targets(&registry, services.as_deref());
                    capacities
                        .write()
                        .retain(|base, _| targets.contains_key(base));
                    let state = state.as_ref();
                    let mut probes = stream::iter(targets)
                        .map(|(base, registrations)| async move {
                            let capacity =
                                query_prefill_capacity(&base, |url| state.worker_probe(url)).await;
                            (base, registrations, capacity)
                        })
                        .buffer_unordered(8);
                    while let Some((base, registrations, capacity)) = probes.next().await {
                        let observed = PrefillCapacitySample {
                            capacity: capacity.map(|capacity| (capacity, Instant::now())),
                            registrations,
                        };
                        let previous = capacities.write().insert(base.clone(), observed);
                        if previous.is_none_or(|previous| {
                            previous.capacity.is_some() != capacity.is_some()
                        }) {
                            match capacity {
                                Some(capacity) => tracing::debug!(
                                    worker = %base,
                                    capacity,
                                    "Prefill bypass batch token capacity available"
                                ),
                                None => tracing::warn!(
                                    worker = %base,
                                    "Prefill bypass batch token capacity unavailable"
                                ),
                            }
                        }
                    }
                }
            };
            feature
                .capacity_refresh
                .get_or_init(|| tokio::spawn(refresh).abort_handle());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn process_native_http_pair(
        &self,
        request: Value,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        commit: Option<&DecodeCommitInput>,
    ) -> Result<Response, PDRouterError> {
        let input = BeforePrefill {
            request: &request,
            path,
            headers,
            transport: Transport::Http,
            prefill: prefill.as_ref(),
            decode: &decode,
            attempt: &attempt,
            commit,
        };
        if let Some(response) = self.try_prefill_bypass(input).await {
            return Ok(response);
        }
        self.process_vllm_two_stage_request(
            request, prefill, decode, path, headers, attempt, None, commit,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn process_native_grpc_pair(
        &self,
        prepared: PreparedRequest,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        path: &str,
        attempt: &PdAttempt,
        commit: Option<&DecodeCommitInput>,
        request: &Value,
        headers: Option<&HeaderMap>,
        prompts: &Arc<[Vec<u32>]>,
    ) -> Response {
        let input = BeforePrefill {
            request,
            path,
            headers,
            transport: Transport::Grpc {
                prepared: &prepared,
                prompts,
            },
            prefill: prefill.as_ref(),
            decode: &decode,
            attempt,
            commit,
        };
        if let Some(response) = self.try_prefill_bypass(input).await {
            return response;
        }
        self.process_grpc_two_stage(
            prepared, prefill, decode, path, attempt, commit, request, headers,
        )
        .await
    }

    /// Use the same HTTP Decode request setup for bypass and split dispatch.
    pub(super) async fn send_http_decode(
        &self,
        url: &str,
        rank: Option<usize>,
        request_id: &str,
        path: &str,
        headers: Option<&HeaderMap>,
        request: &Value,
    ) -> reqwest::Result<reqwest::Response> {
        let builder = self
            .pd_router
            .client
            .post(url)
            .bearer_auth(std::env::var("OPENAI_API_KEY").unwrap_or_default())
            .header("X-Request-Id", request_id)
            .json(request);
        otel_http::send_client_request(
            dp_utils::add_dp_rank_header(builder, rank),
            headers,
            ClientRequestOptions {
                method: "POST",
                url,
                route: Some(path),
                request_phase: Some("decode"),
            },
        )
        .await
    }

    async fn try_prefill_bypass(&self, input: BeforePrefill<'_>) -> Option<Response> {
        let feature = self.prefill_bypass.get()?;
        let state = self.pd_router.kv_state.as_deref()?;
        let BeforePrefill {
            request,
            path,
            headers,
            transport,
            prefill,
            decode,
            attempt,
            commit,
        } = input;
        if SPLIT_RETRY.try_with(|_| ()).is_ok() {
            return None;
        }
        if self.kv_connector != KvConnector::Nixl
            || self.epd.is_some()
            || !eligible_request(path, request)
            || self
                .get_nixl_push_identity(prefill.base_url(), prefill.dp_rank())
                .is_some()
        {
            return skip_bypass("ineligible");
        }

        let prefill_capacity =
            || feature.prefill_capacity(prefill, &self.pd_router.worker_registry);
        if feature.needs_prefill_load() {
            let available = prefill_capacity().is_some();
            RouterMetrics::pd_prefill_capacity(available).increment(1);
            if !available && feature.config.policy == Some(PdPrefillBypassPolicy::BusyPrefill) {
                return skip_bypass("capacity_unavailable");
            }
        }
        let endpoint = PdEndpoint::for_worker(decode.as_ref());
        let reservation = if commit.is_some() {
            DecodeReservation::Deferred
        } else {
            DecodeReservation::Held
        };
        let reserved = reservation.endpoint(&endpoint);
        // Skip worker preparation when Decode is busy. The commit rechecks under the load lock.
        if !attempt
            .check_decode_reservation(reserved, |loads| reservation.is_idle(loads, &endpoint))
        {
            return skip_bypass("decode_busy");
        }

        let policy = self.policy_registry.get_decode_policy();
        let Some((estimate, revision)) = prepare_estimate(state, policy.as_ref(), input).await
        else {
            return skip_bypass("unverified_kv");
        };
        if estimate.remaining_tokens >= feature.token_ceiling(estimate.prompt_tokens) {
            return skip_bypass("token_limit");
        }

        let pool = if self.use_discovery {
            DecodePoolSource::Discovery
        } else {
            DecodePoolSource::Registry
        };
        let model = request.get("model").and_then(Value::as_str);
        let mut candidates = self.live_decode_candidates(pool);
        Self::retain_commit_candidates(&mut candidates, model, Some(&endpoint));
        let Some(worker) = candidates
            .into_iter()
            .find(|worker| self.use_discovery || Arc::ptr_eq(worker, decode))
        else {
            return skip_bypass("worker_changed");
        };
        let prefill_key = (Stage::Prefill, PdEndpoint::for_worker(prefill));
        let mut dispatch_limit = None;
        let mut allows = |loads: &Loads| {
            if !reservation.is_idle(loads, &endpoint)
                || state.local_prefill_revision(worker.as_ref()) != Some(revision)
            {
                return false;
            }
            let ratio = prefill_capacity().and_then(|capacity| {
                let load = loads.get(&prefill_key)?;
                prefill_load_ratio(load, attempt.prefill_token_charge(), capacity)
            });
            dispatch_limit = feature.dispatch_limit(estimate, ratio);
            dispatch_limit.is_some()
        };
        if let Some(commit) = commit {
            // Only the rank whose local KV was checked can take this commitment.
            let candidates = std::slice::from_ref(&worker);
            let context = commit.policy_context(request);
            let Some(decision) = self.pd_router.pd_load.commit_decode(attempt, |loads| {
                if !allows(loads) {
                    return None;
                }
                if let Some(key) = &context.affinity_key {
                    let digest = key.staged_digest("decode", context.lora_name, context.cache_salt);
                    if !KvAwarePolicy::allows_decode_pin(policy.as_ref(), candidates, &digest) {
                        return None;
                    }
                }
                select_decode_stage(loads, candidates, policy.as_ref(), &context)
            }) else {
                return skip_bypass("admission");
            };
            Self::attach_committed_worker(commit, attempt, &decision, &worker);
        } else if !attempt.check_decode_reservation(reserved, allows) {
            return skip_bypass("admission");
        }

        let start = Instant::now();
        let params = local_params(dispatch_limit?);
        if let Some(observation) = attempt.kv_observation() {
            observation.record_once(Err(super::UnavailableReason::PdUsageNotComparable));
        }
        attempt.finish_prefill();
        attempt.begin_decode();
        let worker_url = worker.base_url();
        let dispatch_duration;
        let mut grpc_outcome = None;
        let response = match transport {
            Transport::Http => {
                let url = worker.endpoint_url(path);
                let mut body = request.clone();
                body["kv_transfer_params"] = params;
                self.start_profiling(worker_url).await;
                let response = self
                    .send_http_decode(
                        &url,
                        worker.dp_rank(),
                        &Uuid::new_v4().to_string(),
                        path,
                        headers,
                        &body,
                    )
                    .await;
                self.stop_profiling(worker_url).await;
                if response.is_ok() {
                    RouterMetrics::record_pd_decode_request(worker_url);
                }
                dispatch_duration = start.elapsed();
                let streaming = request
                    .get("stream")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                local_http_response(response, &url, streaming, attempt).await
            }
            Transport::Grpc { prepared, .. } => {
                let response = self
                    .grpc_frontend
                    .dispatch_decode(
                        worker.url(),
                        prepared.clone(),
                        Uuid::new_v4().to_string(),
                        Some(params),
                    )
                    .await;
                RouterMetrics::record_pd_decode_request(worker_url);
                dispatch_duration = start.elapsed();
                if response
                    .extensions()
                    .get::<tonic::Status>()
                    .is_some_and(grpc_rejected)
                {
                    None
                } else {
                    grpc_outcome = grpc_decode_outcome(&response);
                    Some(own_grpc_decode(response, attempt))
                }
            }
        };
        let response = if let Some(response) = response {
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, dispatch_duration);
            if !response.status().is_success() {
                RouterMetrics::record_pd_decode_error(worker_url);
                RouterMetrics::pd_bypass("failed").increment(1);
            } else if let Some(outcome) = grpc_outcome {
                // A gRPC stream opens with HTTP 200 even when its first frame is an error.
                let outcome = outcome.inspect(|failed| {
                    RouterMetrics::pd_bypass(if *failed { "stream_failed" } else { "accepted" })
                        .increment(1);
                });
                record_grpc_decode_stream_failure(Some(outcome), worker_url);
            } else {
                RouterMetrics::pd_bypass("accepted").increment(1);
            }
            response
        } else {
            attempt.release();
            RouterMetrics::pd_bypass("refused").increment(1);
            match transport {
                Transport::Http => {
                    SPLIT_RETRY
                        .scope(
                            (),
                            self.route_transparent(headers, path, &Method::POST, request.clone()),
                        )
                        .await
                }
                Transport::Grpc { prepared, .. } => {
                    let workers = match self.available_grpc_workers() {
                        Ok(workers) => workers,
                        Err(response) => return Some(*response),
                    };
                    let retry = Box::pin(self.route_grpc_prepared(
                        headers,
                        request.clone(),
                        path,
                        prepared.clone(),
                        workers,
                    ));
                    SPLIT_RETRY.scope((), retry).await
                }
            }
        };
        Some(response)
    }
}

async fn query_prefill_capacity(
    base: &str,
    get: impl Fn(&str) -> reqwest::RequestBuilder,
) -> Option<u64> {
    #[derive(Deserialize)]
    struct PrefillCapacity {
        #[serde(alias = "max_batched_tokens")]
        max_num_batched_tokens: Option<u64>,
    }

    if is_grpc_url(base) {
        let info = get_grpc_server_info(base, PREFILL_CAPACITY_TIMEOUT)
            .await
            .ok()?;
        return (info.max_batched_tokens > 0).then_some(info.max_batched_tokens);
    }

    let base = base.trim_end_matches('/');
    let probe = |path| {
        let request = get(&format!("{base}/{path}"));
        async move {
            let response = request.send().await.ok()?;
            let response = response.status().is_success().then_some(response)?;
            match read_response_body(response, PREFILL_CAPACITY_BODY_LIMIT_BYTES)
                .await
                .ok()?
            {
                ResponseBody::Buffered(body) => Some(body),
                ResponseBody::Passthrough(_) => None,
            }
        }
    };
    tokio::time::timeout(PREFILL_CAPACITY_TIMEOUT, async {
        if let Some(capacity) = probe("get_server_info")
            .await
            .and_then(|body| serde_json::from_slice::<PrefillCapacity>(&body).ok())
            .and_then(|info| info.max_num_batched_tokens)
            .filter(|&tokens| tokens > 0)
        {
            return Some(capacity);
        }
        let body = probe("server_info?config_format=json").await?;
        serde_json::from_slice::<Value>(&body)
            .ok()?
            .pointer("/vllm_config/scheduler_config/max_num_batched_tokens")
            .and_then(Value::as_u64)
            .filter(|&tokens| tokens > 0)
    })
    .await
    .ok()?
}

impl RouterMetrics {
    fn pd_bypass(result: &'static str) -> metrics::Counter {
        metrics::counter!("vllm_router_pd_prefill_bypass_total", "result" => result)
    }

    fn pd_bypass_skipped(reason: &'static str) -> metrics::Counter {
        metrics::counter!("vllm_router_pd_prefill_bypass_skipped_total", "reason" => reason)
    }

    fn pd_prefill_capacity(available: bool) -> metrics::Counter {
        metrics::counter!("vllm_router_pd_prefill_capacity_checks_total",
            "available" => if available { "true" } else { "false" })
    }

    // Publish zeroes only for routers with bypass enabled.
    fn init_prefill_bypass() {
        metrics::describe_counter!(
            "vllm_router_pd_prefill_bypass_total",
            "Direct Decode dispatches by result"
        );
        metrics::describe_counter!(
            "vllm_router_pd_prefill_bypass_skipped_total",
            "Prefill bypass skips by reason"
        );
        metrics::describe_counter!(
            "vllm_router_pd_prefill_capacity_checks_total",
            "Prefill capacity checks by budget availability"
        );
        for result in ["accepted", "refused", "failed", "stream_failed"] {
            Self::pd_bypass(result).increment(0);
        }
        for reason in [
            "ineligible",
            "capacity_unavailable",
            "decode_busy",
            "unverified_kv",
            "token_limit",
            "worker_changed",
            "admission",
        ] {
            Self::pd_bypass_skipped(reason).increment(0);
        }
        for available in [false, true] {
            Self::pd_prefill_capacity(available).increment(0);
        }
    }
}

fn skip_bypass(reason: &'static str) -> Option<Response> {
    RouterMetrics::pd_bypass_skipped(reason).increment(1);
    None
}

#[derive(Clone, Copy)]
enum DecodeReservation {
    Deferred,
    Held,
}

impl DecodeReservation {
    fn endpoint(self, endpoint: &PdEndpoint) -> Option<&PdEndpoint> {
        matches!(self, Self::Held).then_some(endpoint)
    }

    fn is_idle(self, loads: &Loads, endpoint: &PdEndpoint) -> bool {
        let load = loads
            .get(&(Stage::Decode, endpoint.clone()))
            .copied()
            .unwrap_or_default();
        // A held reservation is this request's own pending slot.
        let own_pending = usize::from(matches!(self, Self::Held));
        load.active_decode_requests == 0 && load.pending_decode_requests == own_pending
    }
}

fn prefill_load_ratio(load: &PdLoadSample, own_tokens: Option<u64>, capacity: u64) -> Option<f64> {
    // Only unknown work from other requests makes the load estimate unusable.
    if load.unknown_prefill_requests != usize::from(own_tokens.is_none()) {
        return None;
    }
    let tokens = load
        .active_prefill_tokens
        .checked_sub(own_tokens.unwrap_or(0))?;
    Some(tokens as f64 / capacity as f64)
}

async fn prepare_estimate(
    state: &PdKvState,
    policy: &dyn LoadBalancingPolicy,
    input: BeforePrefill<'_>,
) -> Option<(PrefillEstimate, u64)> {
    let BeforePrefill {
        request,
        path,
        headers,
        transport,
        decode,
        ..
    } = input;
    let worker = decode.as_ref();
    let prompts = match transport {
        Transport::Http => None,
        Transport::Grpc { prompts, .. } => Some(prompts),
    };
    let worker_revision = state.local_prefill_revision(worker)?;
    let policy = kv_aware_ops(policy)?;
    let bases = vec![worker.base_url().to_owned()];
    let verified = state.credit_by_base(&bases, request).await;
    if verified.get(worker.base_url()) != Some(&true) {
        return None;
    }
    let inputs = state.tokenize(bases, request, path, headers, prompts).await;
    let prompts = &inputs.get(worker.base_url())?.as_ref().ok()?.prompts;
    let [prompt] = prompts.as_ref() else {
        return None;
    };
    let estimates =
        policy.estimate_decode_work(&[(worker, prompts, true)], &mut PromptHashes::new());
    let remaining_tokens = usize::try_from(estimates.first()?.additional_tokens?).ok()?;
    Some((
        PrefillEstimate {
            prompt_tokens: prompt.len(),
            remaining_tokens,
        },
        worker_revision,
    ))
}

/// None is reserved for a typed refusal before generation.
async fn local_http_response(
    result: reqwest::Result<reqwest::Response>,
    url: &str,
    streaming: bool,
    attempt: &PdAttempt,
) -> Option<Response> {
    let result = async {
        let response = result?;
        let status = response.status();
        if http_rejected(status, response.headers()) {
            return Ok(None);
        }
        let mut headers = header_utils::preserve_response_headers(response.headers());
        headers.remove(ERROR_HEADER);
        headers.remove(http::header::CONTENT_LENGTH);
        let body = if streaming {
            Body::from_stream(response.bytes_stream())
        } else {
            match read_response_body(response, PD_BUFFERED_BODY_LIMIT_BYTES).await? {
                ResponseBody::Buffered(bytes) => {
                    attempt.finish_decode();
                    Body::from(bytes)
                }
                ResponseBody::Passthrough(body) => body,
            }
        };
        Ok::<_, reqwest::Error>(Some(
            response_with_body(status, &headers, body)
                .unwrap_or_else(|error| (StatusCode::BAD_GATEWAY, error).into_response()),
        ))
    }
    .await;
    match result {
        Ok(response) => response,
        Err(error) => {
            attempt.finish_decode();
            let status = if error.is_timeout() {
                StatusCode::GATEWAY_TIMEOUT
            } else {
                StatusCode::BAD_GATEWAY
            };
            Some(
                (
                    status,
                    format!("Decode request failed to {url}: {}", error_chain(&error)),
                )
                    .into_response(),
            )
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use PdPrefillBypassPolicy::{BusyPrefill, ShortSuffix, ShortSuffixOrBusyPrefill};

    #[test]
    fn capacity_sample_cannot_follow_a_replacement_at_the_same_address() {
        let feature = PrefillBypass::from_config(PdPrefillBypassConfig {
            policy: Some(PdPrefillBypassPolicy::BusyPrefill),
            p_busy_token_ratio: Some(0.8),
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        let registry = WorkerRegistry::new();
        let services = ServiceRegistry::new();
        let base = "http://prefill:8000";
        let new_worker = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                base.to_owned(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let store = |registrations, tokens| {
            feature.prefill_capacities.write().insert(
                base.to_owned(),
                PrefillCapacitySample {
                    capacity: Some((tokens, Instant::now())),
                    registrations,
                },
            );
        };
        for discovery in [None, Some(&services)] {
            let register = |worker: &Arc<dyn Worker>| {
                if let Some(discovery) = discovery {
                    discovery.register_service(
                        "prefill:8000".into(),
                        "tcp://prefill:9000".into(),
                        ServiceType::Prefill,
                    );
                } else {
                    registry.register(worker.clone());
                }
                capacity_targets(&registry, discovery).remove(base).unwrap()
            };
            let first = new_worker();
            let replacement = new_worker();
            let capacity =
                |worker: &Arc<dyn Worker>| feature.prefill_capacity(worker.as_ref(), &registry);
            store(register(&first), 32);
            assert_eq!(capacity(&first), Some(32));
            if let Some(discovery) = discovery {
                discovery.register_service(
                    "other:8000".into(),
                    String::new(),
                    ServiceType::Prefill,
                );
                assert_eq!(capacity(&first), Some(32));
            }
            let fresh = register(&replacement);
            assert_eq!(capacity(&first), None);
            assert_eq!(capacity(&replacement), None);
            store(fresh, 128);
            assert_eq!(capacity(&replacement), Some(128));
        }
    }

    #[tokio::test]
    async fn server_info_reads_prefill_batch_budget() {
        use axum::{body::Bytes, routing::get, Json, Router};
        use std::convert::Infallible;

        const NATIVE_INFO: &[u8] =
            br#"{"vllm_config":{"scheduler_config":{"max_num_batched_tokens":8192}}}"#;
        let app = Router::new()
            .route(
                "/primary/get_server_info",
                get(|| async { Json(serde_json::json!({ "max_batched_tokens": 4096 })) }),
            )
            .route(
                "/fallback/server_info",
                get(|| async { Bytes::from_static(NATIVE_INFO) }),
            )
            .route(
                "/oversized/get_server_info",
                get(|| async {
                    let mut body = br#"{"max_batched_tokens":4096}"#.to_vec();
                    body.resize(PREFILL_CAPACITY_BODY_LIMIT_BYTES + 1, b' ');
                    body
                }),
            )
            .route(
                "/chunked/server_info",
                get(|| async {
                    Body::from_stream(stream::iter([
                        Ok::<_, Infallible>(Bytes::from_static(NATIVE_INFO)),
                        Ok(Bytes::from(vec![b' '; PREFILL_CAPACITY_BODY_LIMIT_BYTES])),
                    ]))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        for (worker, budget) in [
            ("primary", Some(4096)),
            ("fallback", Some(8192)),
            ("oversized", None),
            ("chunked", None),
        ] {
            let capacity =
                query_prefill_capacity(&format!("{base}/{worker}"), |url| client.get(url)).await;
            assert_eq!(capacity, budget, "{worker}");
        }
        server.abort();
    }

    #[test]
    fn bypass_requires_opt_in_and_valid_thresholds() {
        let mut config = PdPrefillBypassConfig {
            max_tokens: 512,
            ..Default::default()
        };
        assert!(PrefillBypass::from_config(config).unwrap().is_none());
        for policy in [BusyPrefill, ShortSuffixOrBusyPrefill] {
            config.policy = Some(policy);
            assert!(PrefillBypass::from_config(config)
                .unwrap_err()
                .contains("--pd-bypass-p-busy-ratio"));
        }
        for (tokens, ratio, busy, valid) in [
            (2, 0.7, 0.8, true),
            (1, 0.7, 0.8, false),
            (2, 0.0, 0.8, false),
            (2, 0.7, -0.1, false),
            (2, 0.7, f64::INFINITY, false),
        ] {
            config.max_tokens = tokens;
            config.max_ratio = ratio;
            config.p_busy_token_ratio = Some(busy);
            assert_eq!(PrefillBypass::from_config(config).is_ok(), valid);
        }
    }

    #[test]
    fn bypass_requires_native_nixl_pd_and_kv_aware_decode() {
        let config = PdPrefillBypassConfig {
            policy: Some(ShortSuffix),
            ..Default::default()
        };
        let check = |router: &RouterConfig| prepare_prefill_bypass(config, router);
        assert!(check(&RouterConfig::default()).is_err());
        let router = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: Some("127.0.0.1:*".into()),
            },
            policy: serde_json::from_value(serde_json::json!({"type":"kv_aware"})).unwrap(),
            ..Default::default()
        };
        assert!(check(&router).unwrap().is_some());
        let unsupported: [fn(&mut RouterConfig); 4] = [
            |r| r.enable_igw = true,
            |r| r.kv_connector = KvConnector::Mooncake,
            |r| r.policy = PolicyConfig::RoundRobin,
            |r| {
                r.epd = Some(crate::config::EpdConfig {
                    encoder_urls: vec!["http://encoder".into()],
                    consumer_zmq_addrs: HashMap::new(),
                })
            },
        ];
        for change in unsupported {
            let mut invalid = router.clone();
            change(&mut invalid);
            assert!(check(&invalid).is_err());
        }
    }

    #[test]
    fn policy_respects_ratio_load_and_hard_limit() {
        for (policy, prompt_tokens, remaining_tokens, load, limit) in [
            (ShortSuffix, 400, 99, None, Some(99)),
            (ShortSuffix, 400, 100, Some(0.9), None),
            (BusyPrefill, 33, 32, None, None),
            (BusyPrefill, 33, 32, Some(0.8), None),
            (BusyPrefill, 33, 32, Some(0.9), Some(32)),
            (BusyPrefill, 33, 33, Some(0.9), None),
            (ShortSuffixOrBusyPrefill, 400, 99, None, Some(99)),
            (ShortSuffixOrBusyPrefill, 400, 255, Some(0.9), Some(255)),
            (ShortSuffixOrBusyPrefill, 400, 256, Some(0.9), None),
        ] {
            let bypass = PrefillBypass::from_config(PdPrefillBypassConfig {
                policy: Some(policy),
                max_tokens: 256,
                max_ratio: 0.25,
                p_busy_token_ratio: Some(0.8),
            })
            .unwrap()
            .unwrap();
            let estimate = PrefillEstimate {
                prompt_tokens,
                remaining_tokens,
            };
            assert_eq!(
                bypass.dispatch_limit(estimate, load),
                limit,
                "{policy:?} {remaining_tokens}/{prompt_tokens} {load:?}"
            );
        }
    }

    #[test]
    fn strict_ratio_handles_rounded_products() {
        let bypass = PrefillBypass::from_config(PdPrefillBypassConfig {
            policy: Some(PdPrefillBypassPolicy::ShortSuffix),
            max_ratio: 0.017,
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        let mut estimate = PrefillEstimate {
            prompt_tokens: 3000,
            remaining_tokens: 50,
        };
        assert_eq!(bypass.dispatch_limit(estimate, None), Some(50));
        estimate.remaining_tokens = 51;
        assert_eq!(bypass.dispatch_limit(estimate, None), None);
    }

    #[test]
    fn bypass_only_accepts_single_text_requests_without_handoff() {
        let request = serde_json::json!({"prompt":[1,2,3]});
        assert!(eligible_request("/v1/completions", &request));
        for request in [
            serde_json::json!({"prompt":"text","n":2}),
            serde_json::json!({"prompt":"text","n":1.0}),
            serde_json::json!({"prompt":"text","best_of":0}),
            serde_json::json!({"prompt":"text","use_beam_search":1}),
            serde_json::json!({"prompt":"text","extra_body":{"sampling_params":{"n":2}}}),
            serde_json::json!({"prompt":"text","suffix":"tail"}),
            serde_json::json!({"prompt":"text","truncate_prompt_tokens":1}),
            serde_json::json!({"prompt":"text","echo":true}),
            serde_json::json!({"prompt":"text","logprobs":0}),
            serde_json::json!({"prompt":["a","b"]}),
            serde_json::json!({"prompt":"text","kv_transfer_params":{}}),
            serde_json::json!({"prompt":"text","prompt_embeds":[]}),
        ] {
            assert!(!eligible_request("/v1/completions", &request));
        }
        assert!(eligible_request(
            "/v1/completions",
            &serde_json::json!({"prompt":"text","echo":false,"logprobs":null})
        ));
        for request in [
            serde_json::json!({"messages":[{"content":"text"}],"logprobs":true}),
            serde_json::json!({"messages":[{"content":"text"}],"top_logprobs":1}),
            serde_json::json!({"messages":[{"role":"assistant","content":"text","tool_calls":[{"id":"call"}]}]}),
        ] {
            assert!(!eligible_request("/v1/chat/completions", &request));
        }
        for content in [
            serde_json::json!([]),
            serde_json::json!([{"type": "image_url"}]),
        ] {
            assert!(!eligible_request(
                "/v1/chat/completions",
                &serde_json::json!({"messages": [{"content": content}]})
            ));
        }
    }

    #[test]
    fn only_our_own_decode_reservation_is_idle() {
        let endpoint = PdEndpoint {
            http_url: "D".into(),
            dp_rank: None,
        };
        for (pending, active, deferred, held) in [
            (0, 0, true, false),
            (1, 0, false, true),
            (2, 0, false, false),
            (0, 1, false, false),
            (1, 1, false, false),
        ] {
            let sample = PdLoadSample {
                pending_decode_requests: pending,
                active_decode_requests: active,
                ..Default::default()
            };
            let loads = Loads::from([((Stage::Decode, endpoint.clone()), sample)]);
            assert_eq!(
                DecodeReservation::Deferred.is_idle(&loads, &endpoint),
                deferred
            );
            assert_eq!(DecodeReservation::Held.is_idle(&loads, &endpoint), held);
        }
    }

    #[test]
    fn token_ratio_uses_only_known_work_from_other_prefills() {
        for (charged, unknown, own, ratio) in [
            (11, 0, Some(9), Some(0.2)),
            (18, 0, Some(9), Some(0.9)),
            (18, 1, Some(9), None),
            (9, 1, None, Some(0.9)),
        ] {
            let sample = PdLoadSample {
                active_prefill_tokens: charged,
                unknown_prefill_requests: unknown,
                ..Default::default()
            };
            assert_eq!(prefill_load_ratio(&sample, own, 10), ratio);
        }
    }
}
