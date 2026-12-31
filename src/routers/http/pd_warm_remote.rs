//! Explicitly gated, exact-token NIXL multi-turn orchestration.
//! Metadata is engine-owned and single-use. Neither leases nor cost estimates grant capacity.
use super::{
    pd_program_adapter::{check_queue_deadline, PdObservations, PdProgramExecution},
    pd_types::PendingPrefill,
    program_adapter::ProgramCompletion,
};
use crate::config::types::PdProgramSchedulingConfig;
use crate::core::Worker;
use crate::kv_decision::KvDecisionTrace;
use crate::metrics::RouterMetrics;
use crate::program_core::pd_cost::{bounded_pd_duration, solve_pd_ttl, PdPath};
use crate::program_core::{ProgramDispatch, ProgramRef, ProgramTarget, ScheduleError};
use crate::routers::header_utils;
use axum::{
    body::Body,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::Instrument;

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub(super) struct EngineIdentity {
    protocol_revision: String,
    instance_epoch: String,
    profile: String,
    dp_rank: usize,
    bidirectional: bool,
    fail_on_load_error: bool,
    read_margin_millis: u64,
    local_miss_guard: bool,
    local_prefix_probe: bool,
    store: bool,
}
#[derive(Debug)]
struct Candidate {
    topology_revision: u64,
    produced_attempt: u64,
    produced_placement: u64,
    source: ProgramTarget,
    engine: EngineIdentity,
    params: Value,
    prefix: Vec<u32>,
    identity: [u8; 32],
    expires: Instant,
}
#[derive(Debug, Default, Serialize)]
struct Feedback {
    samples: usize,
    errors: usize,
    mean_residual: f64,
    max_absolute_error: f64,
    external_cached_tokens: u64,
    local_cached_tokens: u64,
    computed_tokens: u64,
}
#[derive(Debug, Default)]
struct WarmRemoteState {
    candidates: HashMap<ProgramRef, Candidate>,
    /// (base_url, dp_rank) -> (capabilities, fetched_at, topology_revision).
    identities: HashMap<(String, Option<usize>), (EngineIdentity, Instant, u64)>,
    invalidation_revision: u64,
    source_revisions: HashMap<(String, Option<usize>), u64>,
    read_outcomes: VecDeque<bool>,
    residuals: HashMap<String, VecDeque<f64>>,
    feedback: HashMap<String, Feedback>,
    counters: HashMap<&'static str, u64>,
    local_gates: HashMap<String, Arc<Semaphore>>,
}
#[derive(Debug)]
pub(super) struct PdWarmRemoteRuntime {
    pub config: PdProgramSchedulingConfig,
    worker_api_key: Option<String>,
    state: Mutex<WarmRemoteState>,
    loss_epoch: std::sync::atomic::AtomicU64,
    event_tracking: std::sync::atomic::AtomicBool,
}

impl PdWarmRemoteRuntime {
    pub fn new(config: PdProgramSchedulingConfig) -> Self {
        Self {
            config,
            worker_api_key: None,
            state: Mutex::new(WarmRemoteState::default()),
            loss_epoch: std::sync::atomic::AtomicU64::new(crate::kv_index::signal_loss_epoch()),
            event_tracking: std::sync::atomic::AtomicBool::new(false),
        }
    }
    pub fn with_worker_api_key(mut self, worker_api_key: Option<String>) -> Self {
        self.worker_api_key = worker_api_key;
        self
    }
    fn engine_api_key(&self) -> Option<String> {
        self.worker_api_key.clone().or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .filter(|key| !key.is_empty())
        })
    }
    pub fn set_event_tracking(&self, enabled: bool) {
        self.event_tracking
            .store(enabled, std::sync::atomic::Ordering::Release);
    }
    fn refresh_loss(&self) {
        use std::sync::atomic::Ordering;
        if !self.event_tracking.load(Ordering::Acquire) {
            return;
        }
        let current = crate::kv_index::signal_loss_epoch();
        if self.loss_epoch.swap(current, Ordering::AcqRel) != current {
            self.invalidate_all();
        }
    }

    fn record_counter(&self, state: &mut WarmRemoteState, key: &'static str) {
        *state.counters.entry(key).or_default() += 1;
        if !self.config.warm_remote {
            return;
        }
        // A rejection has both a reason and an aggregate diagnostic. Count only the aggregate.
        let result = match key {
            "warm_external_read" => "hit",
            "candidate_miss"
            | "candidate_rejected"
            | "source_epoch_rejected"
            | "expired_before_read"
            | "warm_skipped_local"
            | "warm_skipped_pressure"
            | "warm_skipped_capability"
            | "calibrated_cold_preferred"
            | "warm_local_cache_hit"
            | "warm_read_cold_retry" => "miss",
            "candidate_invalidated" => "invalidated",
            _ => return,
        };
        metrics::counter!("vllm_router_warm_remote_total", "result" => result).increment(1);
    }

    fn count(&self, key: &'static str) {
        self.record_counter(&mut self.state.lock(), key);
    }

    fn record_warm_feedback(&self, feedback: Option<&Value>, profile: &str) {
        let Some(f) = feedback else {
            return;
        };
        // Keep the existing diagnostic semantics. Missing feedback is unobserved,
        // while present feedback without a positive token count is a miss.
        let external = f
            .get("external_cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.count(if external > 0 {
            "warm_external_read"
        } else {
            "warm_local_cache_hit"
        });
        if external > 0 {
            self.read_outcome_in_profile(true, profile);
        }
    }

    pub fn diagnostics(&self) -> Value {
        let s = self.state.lock();
        json!({"protocol_revision":self.config.protocol_revision,"warm_enabled":self.config.warm_remote,"local_enabled":self.config.local_append,"automatic_ttl":self.config.automatic_ttl,"candidate_count":s.candidates.len(),"counters":s.counters,"feedback":s.feedback,"calibration_revision":self.config.calibration.as_ref().map(|c|&c.revision)})
    }
    /// Bounded router-side capability cache.
    ///
    /// The engine-side `/pd_capabilities` route may need an EngineCore utility
    /// round-trip; calling it twice per request stalls under load. Cache by
    /// (base_url, dp_rank) for `capability_cache_seconds`, fenced by the worker
    /// registry revision so a restart or topology change re-probes.
    async fn identify(
        &self,
        client: &reqwest::Client,
        target: &ProgramTarget,
        headers: Option<&HeaderMap>,
        topology_revision: u64,
    ) -> Result<EngineIdentity, String> {
        let key = (target.base_url.clone(), target.dp_rank);
        let cached = {
            let state = self.state.lock();
            state.identities.get(&key).cloned()
        };
        if let Some((identity, fetched_at, revision)) = cached {
            if revision == topology_revision
                && self.config.capability_cache_seconds > 0.0
                && fetched_at.elapsed()
                    < Duration::from_secs_f64(self.config.capability_cache_seconds)
            {
                self.count("capability_cache_hit");
                return Ok(identity);
            }
        }
        let worker_api_key = self.engine_api_key();
        let identity = identify_uncached(
            client,
            target,
            headers,
            worker_api_key.as_deref(),
            &self.config,
        )
        .await?;
        {
            let mut state = self.state.lock();
            state
                .identities
                .insert(key, (identity.clone(), Instant::now(), topology_revision));
        }
        Ok(identity)
    }
    pub fn invalidate_target(&self, base: &str, rank: Option<usize>) {
        let mut s = self.state.lock();
        s.identities.retain(|(cached_base, cached_rank), _| {
            cached_base != base || rank.is_some_and(|r| *cached_rank != Some(r))
        });
        let revision = s
            .source_revisions
            .entry((base.to_string(), rank))
            .or_default();
        *revision = revision.wrapping_add(1);
        let now = Instant::now();
        let mut removed_live_source = false;
        s.candidates.retain(|_, c| {
            let matches = c.source.base_url == base
                && rank.is_none_or(|r| c.source.dp_rank.unwrap_or(0) == r);
            removed_live_source |= matches && c.expires > now;
            !matches
        });
        if removed_live_source {
            self.record_counter(&mut s, "candidate_invalidated");
        }
        self.record_counter(&mut s, "source_invalidated");
    }
    pub fn invalidate_all(&self) {
        let mut s = self.state.lock();
        s.invalidation_revision = s.invalidation_revision.wrapping_add(1);
        let now = Instant::now();
        if s.candidates.values().any(|c| c.expires > now) {
            self.record_counter(&mut s, "candidate_invalidated");
        }
        s.candidates.clear();
        s.identities.clear();
        self.record_counter(&mut s, "event_loss");
    }
    fn revision_for(&self, target: &ProgramTarget) -> (u64, u64, u64) {
        let state = self.state.lock();
        (
            state.invalidation_revision,
            *state
                .source_revisions
                .get(&(target.base_url.clone(), None))
                .unwrap_or(&0),
            *state
                .source_revisions
                .get(&(target.base_url.clone(), Some(target.dp_rank.unwrap_or(0))))
                .unwrap_or(&0),
        )
    }
    pub fn retain_sources(&self, targets: &[ProgramTarget]) {
        let mut s = self.state.lock();
        let now = Instant::now();
        let mut removed_live_source = false;
        s.candidates.retain(|_, c| {
            if c.expires <= now {
                return false;
            }
            let retain = targets.contains(&c.source);
            removed_live_source |= !retain;
            retain
        });
        // Both the sweep and KV events remove candidates under this lock.
        // Only the path that actually removes candidate state records it.
        if removed_live_source {
            self.record_counter(&mut s, "candidate_invalidated");
        }
        s.source_revisions.retain(|(base, rank), _| {
            targets
                .iter()
                .any(|t| &t.base_url == base && rank.is_none_or(|r| t.dp_rank.unwrap_or(0) == r))
        });
        s.local_gates
            .retain(|id, gate| targets.iter().any(|t| &t.id == id) || Arc::strong_count(gate) > 1);
        s.residuals
            .retain(|key, _| targets.iter().any(|t| key.ends_with(&format!(":{}", t.id))));
        s.feedback
            .retain(|key, _| targets.iter().any(|t| key.ends_with(&format!(":{}", t.id))));
    }
    fn claim(
        &self,
        dispatch: &ProgramDispatch,
        prompt: &[u32],
        identity: [u8; 32],
    ) -> Option<Candidate> {
        self.refresh_loss();
        let mut s = self.state.lock();
        let Some(c) = s.candidates.remove(dispatch.program()) else {
            self.record_counter(&mut s, "candidate_miss");
            return None;
        };
        let expiry_ok = c.expires
            > Instant::now()
                + Duration::from_secs_f64(
                    self.config
                        .lease_margin_seconds
                        .max(c.engine.read_margin_millis as f64 / 1000.0),
                );
        let identity_ok = c.identity == identity;
        let prefix_ok = prompt.starts_with(&c.prefix);
        let attempt_ok = c.produced_attempt < dispatch.attempt_id();
        let placement_ok = c.produced_placement <= dispatch.placement_epoch();
        if !(expiry_ok && identity_ok && prefix_ok && attempt_ok && placement_ok) {
            let reason = if !expiry_ok {
                "candidate_rejected_expiry"
            } else if !identity_ok {
                "candidate_rejected_identity"
            } else if !prefix_ok {
                "candidate_rejected_prefix"
            } else if !attempt_ok {
                "candidate_rejected_attempt"
            } else {
                "candidate_rejected_placement"
            };
            self.record_counter(&mut s, reason);
            self.record_counter(&mut s, "candidate_rejected");
            return None;
        }
        self.record_counter(&mut s, "candidate_claimed");
        Some(c)
    }
    fn read_outcome(&self, success: bool) {
        let mut s = self.state.lock();
        if s.read_outcomes.len() == 128 {
            s.read_outcomes.pop_front();
        }
        s.read_outcomes.push_back(success);
    }
    fn read_outcome_in_profile(&self, success: bool, profile: &str) {
        if self
            .config
            .calibration
            .as_ref()
            .is_none_or(|c| c.profile == profile)
        {
            self.read_outcome(success);
        }
    }
    fn residency_probability(&self) -> f64 {
        let s = self.state.lock();
        if s.read_outcomes.len() < self.config.ttl_min_samples {
            return 0.0;
        }
        // Conservative Wilson lower confidence bound, with failures counted once.
        let n = s.read_outcomes.len() as f64;
        let p = s.read_outcomes.iter().filter(|v| **v).count() as f64 / n;
        let z = 1.96_f64;
        ((p + z * z / (2.0 * n) - z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt())
            / (1.0 + z * z / n))
            .max(0.0)
    }
    fn correction(&self, path: PdPath, target: &str) -> f64 {
        let s = self.state.lock();
        s.residuals
            .get(&format!("{path:?}:{target}"))
            .map_or(0.0, |v| {
                if self
                    .config
                    .calibration
                    .as_ref()
                    .is_some_and(|c| v.iter().any(|v| v.abs() > c.max_prediction_error_seconds))
                {
                    f64::NAN
                } else {
                    v.iter().sum::<f64>() / v.len().max(1) as f64
                }
            })
    }
    fn local_permit(&self, id: &str) -> Option<OwnedSemaphorePermit> {
        self.state
            .lock()
            .local_gates
            .entry(id.into())
            .or_insert_with(|| Arc::new(Semaphore::new(self.config.max_local_requests_per_target)))
            .clone()
            .try_acquire_owned()
            .ok()
    }
}

fn tokens(value: &Value) -> Option<Vec<u32>> {
    let v = value.as_array()?;
    v.iter()
        .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
        .collect()
}
pub(super) fn exact_request(request: &Value, path: &str, max: usize) -> Option<Vec<u32>> {
    if path != "/v1/completions"
        || request.get("return_token_ids") != Some(&Value::Bool(true))
        || request.get("n").and_then(Value::as_u64).unwrap_or(1) != 1
        || request.get("best_of").and_then(Value::as_u64).unwrap_or(1) != 1
        || request
            .get("echo")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || request.get("prompt_embeds").is_some()
        || request.get("multi_modal_data").is_some()
    {
        return None;
    }
    if [
        "lora_path",
        "lora_name",
        "lora_request",
        "prompt_adapter",
        "multi_modal_uuids",
        "mm_processor_kwargs",
    ]
    .iter()
    .any(|k| request.get(*k).is_some_and(|v| !v.is_null()))
    {
        return None;
    }
    if request.get("stream") == Some(&Value::Bool(true))
        && request.pointer("/stream_options/include_usage") != Some(&Value::Bool(true))
    {
        return None;
    }
    let p = tokens(request.get("prompt")?)?;
    (!p.is_empty() && p.len() <= max).then_some(p)
}
fn request_identity(request: &Value) -> [u8; 32] {
    let mut v = request.clone();
    let o = v.as_object_mut().unwrap();
    for k in [
        "prompt",
        "max_tokens",
        "max_completion_tokens",
        "min_tokens",
        "stream",
        "stream_options",
        "return_token_ids",
        "vllm_xargs",
        "kv_transfer_params",
        "seed",
        "temperature",
        "top_p",
        "top_k",
        "request_id",
    ] {
        o.remove(k);
    }
    Sha256::digest(serde_json::to_vec(&v).unwrap_or_default()).into()
}
fn bounded_metadata(params: &Value, max: usize) -> bool {
    params.is_object()
        && serde_json::to_vec(params).is_ok_and(|v| v.len() <= max)
        && params
            .get("remote_engine_id")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty() && s.len() <= 256)
        && params
            .get("remote_request_id")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty() && s.len() <= 512)
        && params
            .get("remote_host")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty() && s.len() <= 256)
        && params
            .get("remote_port")
            .and_then(Value::as_u64)
            .is_some_and(|p| p > 0 && p <= 65535)
        && params
            .get("remote_block_ids")
            .and_then(Value::as_array)
            .is_some_and(|groups| {
                !groups.is_empty()
                    && groups.len() <= 128
                    && groups.iter().all(|g| {
                        g.as_array()
                            .is_some_and(|ids| ids.iter().all(|id| id.as_u64().is_some()))
                    })
            })
        && params.get("transfer_mode").and_then(Value::as_str) == Some("pull")
}
/// Capability probes sit on the turn's hot path; a failed probe safely falls
/// back to the cold path, so do not stall a turn for the engine-core queue.
const CAPABILITY_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

fn builder(
    client: &reqwest::Client,
    target: &ProgramTarget,
    path: &str,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    let b = client
        .post(format!("{}{path}", target.base_url))
        .header("X-Request-Id", uuid::Uuid::new_v4().to_string());
    let b = header_utils::apply_forwarded_request_headers(
        b,
        headers,
        header_utils::ForwardedRequestHeaders {
            api_key: worker_api_key,
            dp_rank: target.dp_rank,
            identity_encoding: true,
            body_reencoded: true,
            router_owned: &["x-request-id"],
        },
    );
    header_utils::propagate_trace_headers(b, headers)
}
async fn identify_uncached(
    client: &reqwest::Client,
    target: &ProgramTarget,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&str>,
    config: &PdProgramSchedulingConfig,
) -> Result<EngineIdentity, String> {
    let b = client
        .get(format!("{}/pd_capabilities", target.base_url))
        .timeout(CAPABILITY_PROBE_TIMEOUT);
    let b = header_utils::apply_forwarded_request_headers(
        b,
        headers,
        header_utils::ForwardedRequestHeaders {
            api_key: worker_api_key,
            dp_rank: target.dp_rank,
            identity_encoding: true,
            body_reencoded: true,
            router_owned: &["x-request-id"],
        },
    );
    let response = crate::otel_http::send_request(b)
        .await
        .map_err(|_| "PD capability endpoint unavailable")?;
    if !response.status().is_success() {
        return Err("PD capability endpoint unsupported".into());
    }
    let bytes = read_bounded(response, 65536, None).await?;
    let e: EngineIdentity =
        serde_json::from_slice(&bytes).map_err(|_| "Invalid PD capability manifest")?;
    if e.protocol_revision != config.protocol_revision
        || e.instance_epoch.is_empty()
        || e.instance_epoch.len() > 128
        || e.profile.is_empty()
        || e.profile.len() > 128
        || e.dp_rank != target.dp_rank.unwrap_or(0)
        || e.read_margin_millis > 86400000
    {
        return Err("PD capability identity/rank mismatch".into());
    }
    Ok(e)
}
/// Why an internal prefill call failed.
enum PrefillError {
    /// The attempt did not start before the Program's queue deadline.
    QueueTimeout,
    /// The prefill target rejected the request; forward this response intact.
    Upstream(reqwest::Response),
    /// Transport or protocol failure detected before any output.
    Failed(String),
}

/// Outcome of the pre-output gate on the decode response.
enum GateOutcome {
    /// Output was produced; track the response as a Program turn.
    Ready(Response),
    /// The decode target rejected the request; forward it untouched.
    Forward(Response),
}

/// How one Program turn ended before response tracking.
enum TurnResult {
    /// A decode response that should be tracked as this Program's turn.
    Dispatch(Response, Instant),
    /// An upstream error response that must be forwarded unchanged.
    Forward(Response),
}

/// Rebuild a forwarded backend response with its original status and headers.
fn forward_backend_response(
    response: reqwest::Response,
    mut prefill: Option<PendingPrefill>,
) -> Response {
    let status = response.status();
    let headers = header_utils::preserve_response_headers(response.headers());
    // A forwarded error is streamed intact. Its P slot follows the upstream
    // body through EOF or failure, including a client drop before the first poll.
    let mut stream = response.bytes_stream();
    let body = Body::from_stream(futures_util::stream::poll_fn(move |cx| {
        let item = stream.poll_next_unpin(cx);
        if matches!(item, std::task::Poll::Ready(None | Some(Err(_)))) {
            prefill.take();
        }
        item
    }));
    let mut result = Response::new(body);
    *result.status_mut() = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    *result.headers_mut() = headers;
    result
}

async fn read_bounded(
    response: reqwest::Response,
    max: usize,
    stage: Option<&'static str>,
) -> Result<Vec<u8>, String> {
    let mut body = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|_| "PD body transport failure")?;
        if bytes.len().saturating_add(chunk.len()) > max {
            if let Some(stage) = stage {
                RouterMetrics::record_pd_body_over_limit(stage);
            }
            return Err("PD response exceeded bounded metadata envelope".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}
#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
async fn prefill(
    client: &reqwest::Client,
    p: &ProgramTarget,
    request: &Value,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&str>,
    params: Option<&Value>,
    config: &PdProgramSchedulingConfig,
    deadline: tokio::time::Instant,
) -> Result<Value, PrefillError> {
    let mut r = request.clone();
    r["max_tokens"] = json!(1);
    r["stream"] = json!(false);
    let o = r
        .as_object_mut()
        .ok_or_else(|| PrefillError::Failed("Invalid PD request".into()))?;
    o.remove("stream_options");
    o.remove("max_completion_tokens");
    // Prevent EOS/stop sampling on the only prefill output token; an
    // immediate stop would produce no KV handoff metadata.
    r["min_tokens"] = json!(1);
    r["kv_transfer_params"] = params
        .cloned()
        .unwrap_or_else(|| json!({"do_remote_prefill":false,"do_remote_decode":true}));
    let request = builder(client, p, "/v1/completions", headers, worker_api_key).json(&r);
    // Retry admission and request preparation can consume the remaining budget.
    check_queue_deadline(deadline).map_err(|_| PrefillError::QueueTimeout)?;
    let response = crate::otel_http::send_request(request)
        .await
        .map_err(|_| PrefillError::Failed("PD prefill transport failure".into()))?;
    if !response.status().is_success() {
        return Err(PrefillError::Upstream(response));
    }
    let bytes = read_bounded(response, config.max_response_bytes, Some("prefill"))
        .await
        .map_err(PrefillError::Failed)?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|_| PrefillError::Failed("Invalid PD prefill JSON".into()))?;
    if value.get("error").is_some()
        || !value
            .get("kv_transfer_params")
            .is_some_and(|p| bounded_metadata(p, config.max_metadata_bytes))
    {
        return Err(PrefillError::Failed(
            "Missing verified P transfer metadata".into(),
        ));
    }
    Ok(value)
}

async fn local_prefix(
    client: &reqwest::Client,
    d: &ProgramTarget,
    request: &Value,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&str>,
    engine: &EngineIdentity,
    max: usize,
) -> Option<usize> {
    let mut r = request.clone();
    r["max_tokens"] = json!(1);
    r["stream"] = json!(false);
    r.as_object_mut()?.remove("stream_options");
    r.as_object_mut()?.remove("max_completion_tokens");
    // Prevent EOS/stop sampling on the only prefill output token; an
    // immediate stop would produce no KV handoff metadata.
    r["min_tokens"] = json!(1);
    r["kv_transfer_params"] =
        json!({"pd_probe_only":true,"do_remote_decode":false,"do_remote_prefill":false});
    let response = crate::otel_http::send_request(
        builder(client, d, "/v1/completions", headers, worker_api_key)
            .timeout(Duration::from_secs(2))
            .json(&r),
    )
    .await
    .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let bytes = read_bounded(response, max, None).await.ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let params = value.get("kv_transfer_params")?;
    if params.get("pd_probe") != Some(&Value::Bool(true))
        || params.get("pd_instance_epoch").and_then(Value::as_str)
            != Some(engine.instance_epoch.as_str())
    {
        return None;
    }
    params
        .pointer("/pd_feedback/local_cached_tokens")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
}

/// Declined leaves the original selection and reservation untouched.
/// A local queue rejection releases the turn before returning an error body.
pub(super) enum WarmOutcome {
    Declined,
    Rejected(ScheduleError),
    Handled(Result<(Response, Option<Box<PdResponseContext>>), String>),
}

/// A warm transport can request a restart but cannot finish a Program,
/// clone its completion, or change the active dispatch directly.
pub(super) struct RunningTurn<'a>(pub(super) &'a mut ProgramCompletion);

impl RunningTurn<'_> {
    fn dispatch(&self) -> &ProgramDispatch {
        self.0.dispatch()
    }
    fn restart(&mut self) -> Option<ProgramDispatch> {
        self.0.restart_pd_attempt()
    }
}

fn current_warm_worker(registry: &crate::core::WorkerRegistry, worker: &Arc<dyn Worker>) -> bool {
    registry.is_current(worker) && worker.is_available()
}

// Planning needs the selected registrations and a live D. LocalAppend
// can still run if P's breaker opened after selection.
fn can_plan_warm_turn(
    registry: &crate::core::WorkerRegistry,
    p: &Arc<dyn Worker>,
    d: &Arc<dyn Worker>,
) -> bool {
    registry.is_current(p) && current_warm_worker(registry, d)
}

mod turn;
pub(super) use turn::WarmRequest;

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;
/// Buffer only until a first output or a terminal pre-output error. Never splice
/// a second generation after exposing output. Original bytes remain unchanged.
async fn gate_response(
    response: reqwest::Response,
    streaming: bool,
    max_metadata: usize,
    max_response: usize,
) -> Result<GateOutcome, String> {
    let status = response.status();
    if !status.is_success() {
        // Keep the upstream status, body and headers (validation errors,
        // overload with Retry-After) instead of collapsing them into a 503.
        return Ok(GateOutcome::Forward(forward_backend_response(
            response, None,
        )));
    }
    let headers = header_utils::preserve_response_headers(response.headers());
    let mut stream: ByteStream = Box::pin(response.bytes_stream());
    let mut prefix = Vec::new();
    let mut offset = 0;
    if streaming {
        let mut saw_output = false;
        'read: while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| "Pre-output D stream failed")?;
            if prefix.len().saturating_add(chunk.len()) > max_metadata {
                RouterMetrics::record_pd_body_over_limit("decode");
                return Err("PD pre-output envelope too large".into());
            }
            prefix.extend_from_slice(&chunk);
            while let Some(n) = prefix[offset..].iter().position(|b| *b == b'\n') {
                let line = &prefix[offset..offset + n];
                offset += n + 1;
                if let Ok(line) = std::str::from_utf8(line) {
                    if let Some(data) = line.trim().strip_prefix("data:") {
                        if data.trim() == "[DONE]" {
                            break 'read;
                        }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if v.get("error").is_some() {
                                return Err("PD initial stream error".into());
                            }
                            if v.get("choices").and_then(Value::as_array).is_some_and(|c| {
                                c.iter().any(|c| {
                                    c.get("text")
                                        .and_then(Value::as_str)
                                        .is_some_and(|s| !s.is_empty())
                                        || c.get("token_ids")
                                            .and_then(Value::as_array)
                                            .is_some_and(|t| !t.is_empty())
                                })
                            }) {
                                saw_output = true;
                                break 'read;
                            }
                        }
                    }
                }
            }
        }
        if !saw_output {
            return Err("PD stream ended before generated output".into());
        }
    } else {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| "Pre-output D response failed")?;
            if prefix.len().saturating_add(chunk.len()) > max_response {
                RouterMetrics::record_pd_body_over_limit("decode");
                return Err("PD response envelope too large".into());
            }
            prefix.extend_from_slice(&chunk);
        }
        let value: Value =
            serde_json::from_slice(&prefix).map_err(|_| "Invalid D response JSON")?;
        let output = value
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(|choices| {
                choices.iter().any(|c| {
                    c.get("token_ids")
                        .and_then(Value::as_array)
                        .is_some_and(|t| !t.is_empty())
                        || c.get("text")
                            .and_then(Value::as_str)
                            .is_some_and(|t| !t.is_empty())
                })
            });
        if value.get("error").is_some() || !output {
            return Err("PD response completed before generated output".into());
        }
    }
    let body = Body::from_stream(
        futures_util::stream::once(async move { Ok::<_, reqwest::Error>(Bytes::from(prefix)) })
            .chain(stream),
    );
    let mut result = Response::new(body);
    *result.status_mut() =
        StatusCode::from_u16(status.as_u16()).map_err(|_| "Invalid backend status")?;
    *result.headers_mut() = headers;
    Ok(GateOutcome::Ready(result))
}

pub(super) struct PdResponseContext {
    runtime: Arc<PdWarmRemoteRuntime>,
    observations: PdObservations,
    worker_registry: Arc<crate::core::WorkerRegistry>,
    topology_revision: u64,
    dispatch: ProgramDispatch,
    source: ProgramTarget,
    engine: EngineIdentity,
    prompt: Vec<u32>,
    identity: [u8; 32],
    path: PdPath,
    predicted: Option<f64>,
    started: Instant,
    d_started: Instant,
    output: Vec<u32>,
    observed_prompt: Option<Vec<u32>>,
    observed_output_count: Option<usize>,
    params: Option<Value>,
    invalid: bool,
    event_revision: (u64, u64, u64),
    first_output: Option<Instant>,
}
impl PdResponseContext {
    /// Body-buffer bound for the response tracker. It must match the
    /// pre-output gate so a forwarded completion is still inspected and can
    /// publish a candidate.
    pub(super) fn response_buffer_limit(&self) -> usize {
        self.runtime.config.max_response_bytes
    }

    pub fn observe(&mut self, value: &Value) {
        if value.get("error").is_some() {
            self.invalid = true;
        }
        if let Some(usage) = value.get("usage").filter(|v| !v.is_null()) {
            if usage.get("prompt_tokens").and_then(Value::as_u64) != Some(self.prompt.len() as u64)
            {
                self.invalid = true;
            }
            self.observed_output_count = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok());
        }
        if let Some(p) = value.get("kv_transfer_params").filter(|v| !v.is_null()) {
            if bounded_metadata(p, self.runtime.config.max_metadata_bytes) {
                self.params = Some(p.clone());
            } else {
                self.invalid = true;
            }
        }
        if let Some(choices) = value.get("choices").and_then(Value::as_array) {
            if choices.len() > 1 {
                self.invalid = true;
            }
            for c in choices {
                if c.get("index").and_then(Value::as_u64).unwrap_or(0) != 0 {
                    self.invalid = true;
                }
                if let Some(p) = c.get("prompt_token_ids").filter(|v| !v.is_null()) {
                    match tokens(p) {
                        Some(t) if t == self.prompt => self.observed_prompt = Some(t),
                        _ => self.invalid = true,
                    }
                }
                if let Some(t) = c.get("token_ids").filter(|v| !v.is_null()) {
                    match tokens(t) {
                        Some(t)
                            if self.output.len() + t.len() + self.prompt.len()
                                <= self.runtime.config.max_prefix_tokens =>
                        {
                            if !t.is_empty() && self.first_output.is_none() {
                                self.first_output = Some(Instant::now());
                            }
                            self.output.extend(t);
                        }
                        _ => self.invalid = true,
                    }
                }
            }
        }
    }
    pub fn finish(&mut self, success: bool, completion: &ProgramCompletion) {
        self.runtime.refresh_loss();
        if !success
            || self.invalid
            || self.worker_registry.revision() != self.topology_revision
            || self.runtime.revision_for(&self.source) != self.event_revision
            || !self.observations.dispatch_is_current(&self.dispatch)
        {
            self.runtime.count("incomplete_candidate_discarded");
            return;
        }
        let key = format!("{:?}:{}", self.path, self.source.id);
        let actual = self
            .first_output
            .map(|t| t.saturating_duration_since(self.started).as_secs_f64());
        if self.runtime.config.feedback {
            if let (Some(predicted), Some(actual)) = (self.predicted, actual) {
                let residual = actual - predicted;
                let mut s = self.runtime.state.lock();
                let window = s.residuals.entry(key.clone()).or_default();
                if window.len() == 64 {
                    window.pop_front();
                }
                window.push_back(residual);
                let avg = window.iter().sum::<f64>() / window.len() as f64;
                let f = s.feedback.entry(key.clone()).or_default();
                f.samples += 1;
                f.mean_residual = avg;
                f.max_absolute_error = f.max_absolute_error.max(residual.abs());
                if self
                    .runtime
                    .config
                    .calibration
                    .as_ref()
                    .is_some_and(|c| residual.abs() > c.max_prediction_error_seconds)
                {
                    f.errors += 1;
                }
            }
        }
        let Some(params) = self.params.as_ref() else {
            self.runtime.count("missing_candidate_metadata");
            return;
        };
        if let Some(f) = params.get("pd_feedback") {
            let mut s = self.runtime.state.lock();
            let entry = s.feedback.entry(key).or_default();
            entry.computed_tokens += f
                .get("computed_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            entry.local_cached_tokens += f
                .get("local_cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            entry.external_cached_tokens += f
                .get("external_cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
        let remaining = params
            .get("remote_blocks_ttl_remaining_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let coverage = params
            .get("remote_num_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        if self.observed_output_count.is_none() {
            // Streaming clients must request the final usage chunk
            // (stream_options.include_usage); without it the completed turn
            // cannot be fenced against its generated output count.
            self.runtime.count("missing_usage");
            return;
        }
        if self.observed_prompt.as_ref() != Some(&self.prompt)
            || self.observed_output_count != Some(self.output.len())
            || params.get("pd_protocol_revision").and_then(Value::as_str)
                != Some(self.engine.protocol_revision.as_str())
            || params.get("pd_instance_epoch").and_then(Value::as_str)
                != Some(self.engine.instance_epoch.as_str())
            || params.get("do_remote_decode") != Some(&Value::Bool(true))
            || !remaining.is_finite()
            || remaining <= 0.0
            || remaining > 86400.0
            || coverage == 0
            || coverage > self.prompt.len() + self.output.len()
        {
            self.runtime.count("invalid_prefix_or_expiry");
            return;
        }
        let expires = self.d_started + Duration::from_secs_f64(remaining);
        let budget = expires
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            - self
                .runtime
                .config
                .lease_margin_seconds
                .max(self.engine.read_margin_millis as f64 / 1000.0);
        if budget <= 0.0 {
            self.runtime.count("expired_candidate");
            return;
        }
        // Reuse only the exact conversation prefix. A successor prompt is not
        // guaranteed to contain this turn's generated tokens (trace replay
        // replays historical assistant turns), but it always starts with this
        // turn's prompt tokens, whose KV the D source still holds.
        let coverage = coverage.min(self.prompt.len());
        let prefix = self.prompt[..coverage].to_vec();
        let mut params = params.clone();
        params["remote_num_tokens"] = json!(coverage as u64);
        // Same future input and same rank snapshot for keep/drop. Independent P
        // cache is never assumed absent unless the calibration profile states it.
        if self.runtime.config.automatic_ttl {
            let mut chosen = 0.0_f64;
            if let (Some(table), Some(running)) = (
                &self.runtime.config.calibration,
                self.observations.pd_rank_load(&self.source.id),
            ) {
                if table.profile == self.engine.profile {
                    let (intervals, growth, max) =
                        self.observations.pd_ttl_factors(&self.source.id);
                    let context = prefix.len().saturating_add(growth);
                    let keep = table.estimate(
                        PdPath::WarmRemote,
                        context,
                        growth,
                        running,
                        self.runtime.correction(PdPath::WarmRemote, &self.source.id),
                    );
                    let cold = table.estimate(
                        PdPath::ColdRemote,
                        context,
                        context,
                        running,
                        self.runtime.correction(PdPath::ColdRemote, &self.source.id),
                    );
                    // NIXL's physical source lease is independent of logical seating.
                    // Dropping cannot be priced as destroying this verified source.
                    let drop = match (keep, cold) {
                        (Some(warm), Some(cold)) => {
                            Some(warm.min(cold) + table.drop_re_admission_seconds)
                        }
                        _ => None,
                    };
                    if let (Some(keep), Some(drop)) = (keep, drop) {
                        let expected_drop = if self.runtime.config.feedback {
                            keep + (drop - keep) * self.runtime.residency_probability()
                        } else {
                            drop
                        };
                        chosen = solve_pd_ttl(
                            &intervals,
                            keep,
                            expected_drop,
                            self.runtime.config.ttl_gamma,
                            max,
                            budget,
                            self.runtime.config.ttl_min_samples,
                            self.runtime.config.ttl_min_gain_seconds,
                        )
                        .seconds;
                    }
                }
            }
            if chosen <= 0.0 && self.runtime.config.ttl_online {
                // Calibration-free fallback: fit the seat window from this rank's
                // observed inter-turn intervals and the estimated cost of
                // recomputing the served prefix. The verified source lease still
                // bounds the result.
                if let Some(online) = self
                    .observations
                    .pd_fitted_ttl(&self.source.id, prefix.len())
                {
                    chosen = online.as_secs_f64();
                    self.runtime.count("automatic_ttl_online");
                }
            }
            let usable = chosen.min(budget.max(0.0));
            if usable > 0.0 {
                completion.set_pd_ttl(bounded_pd_duration(usable));
            }
            self.runtime.count(if usable > 0.0 {
                "automatic_ttl_positive"
            } else {
                "automatic_ttl_zero"
            });
        }
        // Explicit TTL is still bounded by source availability when it relies on it.
        if self.observations.pd_explicit_ttl_enabled() {
            if let Some(hint) = self.dispatch.request_hints().kv_retention_ttl {
                completion.set_pd_ttl(hint.min(bounded_pd_duration(budget)));
            }
        }
        if !(self.runtime.config.warm_remote || self.runtime.config.local_append) {
            // The turn still settled its TTL above, but no consumer can reuse
            // this prefix, so do not retain candidate state.
            return;
        }
        if prefix.len() > self.runtime.config.max_candidate_tokens {
            // A single candidate larger than the whole retention budget can never fit.
            self.runtime.count("candidate_over_budget");
            return;
        }
        let mut s = self.runtime.state.lock();
        s.candidates.retain(|_, c| c.expires > Instant::now());
        // Bound retained prompt-prefix memory, not only the candidate count.
        let token_budget = self.runtime.config.max_candidate_tokens;
        let mut retained: usize = s.candidates.values().map(|c| c.prefix.len()).sum();
        while s.candidates.len() >= self.runtime.config.max_candidates
            || retained.saturating_add(prefix.len()) > token_budget
        {
            let Some(key) = s
                .candidates
                .iter()
                .min_by_key(|(_, c)| c.expires)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = s.candidates.remove(&key) {
                retained = retained.saturating_sub(removed.prefix.len());
            }
        }
        s.candidates.insert(
            self.dispatch.program().clone(),
            Candidate {
                topology_revision: self.topology_revision,
                produced_attempt: self.dispatch.attempt_id(),
                produced_placement: self.dispatch.placement_epoch(),
                source: self.source.clone(),
                engine: self.engine.clone(),
                params: params.clone(),
                prefix,
                identity: self.identity,
                expires,
            },
        );
        *s.counters.entry("candidate_published").or_default() += 1;
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerRegistry, WorkerType};
    use crate::program_core::ProgramRequestHints;

    fn prefill_worker() -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            "http://p".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))
    }

    fn decode_worker() -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode))
    }

    #[test]
    fn warm_entry_allows_prefill_breaker_to_open_after_selection() {
        let registry = WorkerRegistry::new();
        let (p, d) = (prefill_worker(), decode_worker());
        registry.register(p.clone());
        registry.register(d.clone());
        let revision = registry.revision();
        p.circuit_breaker().force_open();
        assert!(!p.is_available());
        assert_eq!(registry.revision(), revision);
        assert!(can_plan_warm_turn(&registry, &p, &d));
        d.circuit_breaker().force_open();
        assert!(!can_plan_warm_turn(&registry, &p, &d));
    }

    #[test]
    fn warm_queue_rejects_same_address_replacements() {
        let registry = WorkerRegistry::new();
        let (p, d) = (prefill_worker(), decode_worker());
        registry.register(p.clone());
        registry.register(d.clone());
        assert!(can_plan_warm_turn(&registry, &p, &d));
        registry.remove_by_url(d.url()).unwrap();
        let next_d = decode_worker();
        registry.register(next_d.clone());
        assert!(!can_plan_warm_turn(&registry, &p, &d));
        assert!(can_plan_warm_turn(&registry, &p, &next_d));
        registry.remove_by_url(p.url()).unwrap();
        registry.register(prefill_worker());
        assert!(!can_plan_warm_turn(&registry, &p, &next_d));
    }

    fn dispatch(attempt: u64, epoch: u64, generation: u64) -> ProgramDispatch {
        ProgramDispatch::new(
            attempt,
            ProgramRef::new("tenant/model".into(), "task".into(), generation),
            "d".into(),
            epoch,
            Instant::now(),
            Instant::now(),
            crate::program_core::ContextTokens::estimated(3),
            false,
            None,
            ProgramRequestHints::default(),
        )
    }
    fn identity(instance_epoch: &str) -> EngineIdentity {
        EngineIdentity {
            protocol_revision: "vllm-0.28.0-pd-feedback-v1".into(),
            instance_epoch: instance_epoch.into(),
            profile: "profile".into(),
            dp_rank: 0,
            bidirectional: true,
            fail_on_load_error: true,
            read_margin_millis: 5000,
            local_miss_guard: true,
            local_prefix_probe: true,
            store: false,
        }
    }
    #[test]
    fn builder_forwards_client_headers_with_router_key_precedence() {
        use axum::http::HeaderValue;
        let target = ProgramTarget {
            id: "d@1".into(),
            base_url: "https://decode.invalid".into(),
            dp_rank: Some(1),
        };
        let client = reqwest::Client::new();
        let mut headers = HeaderMap::new();
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer client-key"),
        );
        headers.insert("x-data-parallel-rank", HeaderValue::from_static("0"));
        headers.insert("x-request-id", HeaderValue::from_static("client-id"));
        headers.insert("x-tenant", HeaderValue::from_static("acme"));
        headers.insert("content-encoding", HeaderValue::from_static("gzip"));
        headers.insert("content-digest", HeaderValue::from_static("sha-256=stale"));

        let request = builder(
            &client,
            &target,
            "/v1/completions",
            Some(&headers),
            Some("router-key"),
        )
        .build()
        .unwrap();
        let sent = request.headers();
        assert_eq!(sent["authorization"], "Bearer router-key");
        assert_eq!(sent["x-data-parallel-rank"], "1");
        assert_eq!(sent["accept-encoding"], "identity");
        assert_eq!(sent["x-tenant"], "acme");
        assert_eq!(sent.get_all("x-request-id").iter().count(), 1);
        assert_ne!(sent["x-request-id"], "client-id");
        for dropped in ["content-encoding", "content-digest", "host"] {
            assert!(
                !sent.contains_key(dropped),
                "{dropped} must not be forwarded"
            );
        }

        let fallback = builder(&client, &target, "/v1/completions", Some(&headers), None)
            .build()
            .unwrap();
        assert_eq!(fallback.headers()["authorization"], "Bearer client-key");
    }
    #[test]
    fn invalidate_target_without_rank_clears_all_cached_identities_for_base() {
        let runtime = PdWarmRemoteRuntime::new(PdProgramSchedulingConfig::default());
        {
            let mut state = runtime.state.lock();
            for rank in [Some(0), Some(1)] {
                state.identities.insert(
                    ("http://d".to_string(), rank),
                    (identity("instance"), Instant::now(), 1),
                );
            }
            state.identities.insert(
                ("http://other".to_string(), Some(0)),
                (identity("instance"), Instant::now(), 1),
            );
        }
        runtime.invalidate_target("http://d", None);
        let state = runtime.state.lock();
        assert!(
            !state.identities.keys().any(|(base, _)| base == "http://d"),
            "rank-less invalidation kept stale identities for the base"
        );
        assert!(state
            .identities
            .keys()
            .any(|(base, _)| base == "http://other"));
    }
    fn runtime_with_candidate() -> (PdWarmRemoteRuntime, ProgramDispatch) {
        let runtime = PdWarmRemoteRuntime::new(PdProgramSchedulingConfig::default());
        let next = dispatch(2, 1, 0);
        runtime.state.lock().candidates.insert(
            next.program().clone(),
            Candidate {
                topology_revision: 0,
                produced_attempt: 1,
                produced_placement: 1,
                source: ProgramTarget {
                    id: "d".into(),
                    base_url: "http://d".into(),
                    dp_rank: Some(0),
                },
                engine: EngineIdentity {
                    protocol_revision: "vllm-0.28.0-pd-feedback-v1".into(),
                    instance_epoch: "instance".into(),
                    profile: "profile".into(),
                    dp_rank: 0,
                    bidirectional: true,
                    fail_on_load_error: true,
                    read_margin_millis: 5000,
                    local_miss_guard: true,
                    local_prefix_probe: true,
                    store: false,
                },
                params: json!({}),
                prefix: vec![1, 2, 3],
                identity: [7; 32],
                expires: Instant::now() + Duration::from_secs(30),
            },
        );
        (runtime, next)
    }

    #[test]
    fn source_sweep_and_kv_event_count_the_same_removal_once() {
        for event_first in [true, false] {
            let (mut runtime, _) = runtime_with_candidate();
            runtime.config.warm_remote = true;
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            if event_first {
                runtime.invalidate_target("http://d", Some(0));
            }
            runtime.retain_sources(&[]);
            runtime.invalidate_target("http://d", Some(0));
            runtime.invalidate_all();
            assert!(runtime.state.lock().candidates.is_empty());
            let scrape = recorder.handle().render();
            assert!(
                scrape
                    .lines()
                    .any(|line| line == r#"vllm_router_warm_remote_total{result="invalidated"} 1"#),
                "{scrape}"
            );
        }
    }

    #[test]
    fn expired_candidates_never_count_as_invalidations() {
        for event_first in [true, false] {
            for all in [true, false] {
                let (mut runtime, dispatch) = runtime_with_candidate();
                runtime.config.warm_remote = true;
                runtime
                    .state
                    .lock()
                    .candidates
                    .get_mut(dispatch.program())
                    .unwrap()
                    .expires = Instant::now();
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let _guard = metrics::set_default_local_recorder(&recorder);
                if !event_first {
                    runtime.retain_sources(&[]);
                }
                if all {
                    runtime.invalidate_all();
                } else {
                    runtime.invalidate_target("http://d", Some(0));
                }
                assert!(runtime.state.lock().candidates.is_empty());
                runtime.retain_sources(&[]);
                assert!(
                    !recorder
                        .handle()
                        .render()
                        .contains("vllm_router_warm_remote_total"),
                    "all={all}, event_first={event_first}"
                );
            }
        }
    }

    #[test]
    fn local_only_claims_do_not_emit_remote_metrics() {
        let (mut runtime, dispatch) = runtime_with_candidate();
        runtime.config.warm_remote = false;
        runtime.config.local_append = true;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            assert!(runtime.claim(&dispatch, &[9], [7; 32]).is_none());
            assert!(runtime.claim(&dispatch, &[9], [7; 32]).is_none());
        });
        assert_eq!(runtime.state.lock().counters["candidate_rejected"], 1);
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_warm_remote_total"));
    }

    #[test]
    fn absent_feedback_is_unobserved_and_only_positive_external_tokens_hit() {
        let (mut runtime, _) = runtime_with_candidate();
        runtime.config.warm_remote = true;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        runtime.record_warm_feedback(None, "p");
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_warm_remote_total"));
        for feedback in [
            Value::Null,
            json!({"external_cached_tokens": "3"}),
            json!({"local_cached_tokens": 4}),
            json!({"external_cached_tokens": 0}),
            json!({"external_cached_tokens": 3}),
        ] {
            runtime.record_warm_feedback(Some(&feedback), "p");
        }
        let scrape = recorder.handle().render();
        for expected in [
            r#"vllm_router_warm_remote_total{result="miss"} 4"#,
            r#"vllm_router_warm_remote_total{result="hit"} 1"#,
        ] {
            assert!(scrape.lines().any(|line| line == expected), "{scrape}");
        }
    }

    #[test]
    fn lease_is_single_use_and_prefix_must_be_exact() {
        let (r, d) = runtime_with_candidate();
        assert!(r.claim(&d, &[1, 2, 3, 4], [7; 32]).is_some());
        assert!(r.claim(&d, &[1, 2, 3, 4], [7; 32]).is_none());
        let (r, d) = runtime_with_candidate();
        assert!(r.claim(&d, &[1, 2, 8], [7; 32]).is_none());
        assert!(r.state.lock().candidates.is_empty());
    }
    #[test]
    fn generation_template_and_old_attempt_rejected() {
        let (r, _) = runtime_with_candidate();
        assert!(r.claim(&dispatch(2, 1, 1), &[1, 2, 3], [7; 32]).is_none());
        let (r, d) = runtime_with_candidate();
        assert!(r.claim(&d, &[1, 2, 3], [8; 32]).is_none());
        let (r, _) = runtime_with_candidate();
        assert!(r.claim(&dispatch(1, 1, 0), &[1, 2, 3], [7; 32]).is_none());
    }
    #[test]
    fn expiry_and_rank_invalidation_fail_closed() {
        let (r, d) = runtime_with_candidate();
        r.state
            .lock()
            .candidates
            .get_mut(d.program())
            .unwrap()
            .expires = Instant::now();
        assert!(r.claim(&d, &[1, 2, 3], [7; 32]).is_none());
        let (r, d) = runtime_with_candidate();
        r.invalidate_target("http://d", Some(1));
        assert!(r.claim(&d, &[1, 2, 3], [7; 32]).is_some());
        let (r, d) = runtime_with_candidate();
        r.invalidate_target("http://d", Some(0));
        assert!(r.claim(&d, &[1, 2, 3], [7; 32]).is_none());
        let (r, d) = runtime_with_candidate();
        r.invalidate_all();
        assert!(r.claim(&d, &[1, 2, 3], [7; 32]).is_none());
    }
    #[test]
    fn event_fences_scope_to_source_and_rank_until_global_loss() {
        let (r, d) = runtime_with_candidate();
        let target = r
            .state
            .lock()
            .candidates
            .get(d.program())
            .unwrap()
            .source
            .clone();
        let before = r.revision_for(&target);
        r.invalidate_target("http://other-d", None);
        r.invalidate_target(&target.base_url, Some(1));
        assert_eq!(r.revision_for(&target), before);
        r.invalidate_target(&target.base_url, Some(0));
        assert_ne!(r.revision_for(&target), before);
        let before = r.revision_for(&target);
        r.invalidate_all();
        assert_ne!(r.revision_for(&target), before);
    }
    #[test]
    fn no_hot_route_from_text_or_client_metadata() {
        assert!(exact_request(
            &json!({"prompt":"text","return_token_ids":true}),
            "/v1/completions",
            100
        )
        .is_none());
        assert!(exact_request(
            &json!({"prompt":[1,2],"return_token_ids":true,"n":2}),
            "/v1/completions",
            100
        )
        .is_none());
        assert!(exact_request(
            &json!({"prompt":[1,2],"return_token_ids":true,"stream":true}),
            "/v1/completions",
            100
        )
        .is_none());
        assert_eq!(
            exact_request(
                &json!({"prompt":[1,2],"return_token_ids":true}),
                "/v1/completions",
                100
            ),
            Some(vec![1, 2])
        );
    }
    #[test]
    fn residency_requires_observations_and_includes_failures() {
        let r = PdWarmRemoteRuntime::new(PdProgramSchedulingConfig::default());
        assert_eq!(r.residency_probability(), 0.0);
        for _ in 0..32 {
            r.read_outcome(true);
        }
        let good = r.residency_probability();
        assert!(good > 0.8 && good < 1.0);
        for _ in 0..32 {
            r.read_outcome(false);
        }
        assert!(r.residency_probability() < good);
    }
}
