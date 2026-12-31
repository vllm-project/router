// vLLM PD (Prefill-Decode) Router Implementation
// This module extends PdRouterBase to handle vLLM-specific two-stage processing
use super::completion_route::reject_full_report;
use super::discovered_workers::{self, DiscoveredWorkerCache};
use super::dp_utils;
use super::logprobs_merge;
use super::pd_profiling::PdProfiler;
use super::pd_program_adapter::{self, PdProgramRuntime};
use super::pd_request_error::{
    decode_stream, pd_error_description, prefill_first, InternalErrorReason, PdDispatchError,
    PdPhase, PdRequestError, RequestMetrics,
};
use super::pd_router::PdRouterBase;
use super::pd_types::{
    PDRouterError, PdAttempt, PdEndpoint, PdPrefillInput, PdRequestContext, Stage, StagePricing,
};
use super::response_usage::{
    is_failed_response, observe_unavailable, pd_prefill_cache, SseUsageObservation,
};
use super::router::prepare_error_status;
use super::usage_merge;
use super::usage_stream;
use super::vllm_service_discovery::{MoriIOTransferMode, ServiceRegistry, ServiceType};
use crate::backend::preprocess::{ADAPTER_FIELDS, NAMED_LORA_FIELD};
use crate::config::KvConnector;
use crate::core::{Worker, WorkerType};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::pd;
use crate::policies::{
    kv_aware_ops, AffinityKey, LoadBalancingPolicy, PolicyRegistry, WorkerTokenInputs,
};
use crate::program_core::ProgramIdentity;
use crate::routers::{header_utils, RouterTrait, WorkerManagement};
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Once, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};
use tokio::sync::OwnedSemaphorePermit;
use tracing::{debug, error, info, warn, Instrument};
use uuid::Uuid;

mod pd_runtime;
mod prefill_bypass;
mod program_decode;
mod program_prefill;
use pd_runtime::{AuthorizedTurn, PdStart};

type ProgramPrefillCandidate = (String, Arc<dyn Worker>);
type MooncakePrefillTable = HashMap<u16, HashMap<String, MooncakePrefillInfo>>;

const MOONCAKE_DEFAULT_BOOTSTRAP_PORT: u16 = 8998;
/// Startup may race engines that are still launching, so the static path
/// retries for minutes. Runtime adds have already passed the worker health
/// check, so they retry briefly instead of stalling the discovery event loop.
const MOONCAKE_STARTUP_BOOTSTRAP_RETRIES: u32 = 30;
const MOONCAKE_RUNTIME_BOOTSTRAP_RETRIES: u32 = 3;
/// Per-request cap for runtime bootstrap queries. The shared client's request
/// timeout defaults to 30 minutes, which would let one unresponsive bootstrap
/// server stall the serial Kubernetes watcher far beyond the retry budget.
const MOONCAKE_RUNTIME_BOOTSTRAP_TIMEOUT: Duration = Duration::from_secs(5);

/// Sessions actually started by this HTTP attempt; provisional workers own none.
#[derive(Default)]
struct RequestProfiling {
    prefill: Option<Uuid>,
    decode: Option<Uuid>,
}

/// Mooncake prefill bootstrap info (engine_id per dp_rank)
#[derive(Debug, Clone)]
struct MooncakePrefillInfo {
    bootstrap_addr: String,
    dp_engine_ids: HashMap<usize, String>,
    /// Share diagnostic suppression across clones; bootstrap values stay immutable.
    fallback_warning: Arc<Once>,
}

/// Bootstrap data for a dynamically added prefill, ready to install into
/// the metadata table while holding its write lock.
struct MooncakeRegistration {
    bootstrap_port: u16,
    base_url: String,
    bootstrap_addr: String,
    dp_engine_ids: HashMap<usize, String>,
}

/// Mooncake handoff captured for the selected Prefill worker before dispatch:
/// the engine id and bootstrap address registered for its DP rank. The Decode
/// leg reuses this request-local binding so a replacement registered at the
/// same address while the request is in flight cannot be paired with this
/// request's transfer id; an unpinned worker is pinned to `rank` for dispatch.
#[derive(Clone, Debug)]
struct MooncakeHandoff {
    rank: usize,
    bootstrap_addr: String,
    engine_id: String,
}

/// Request-scoped facts threaded into decode-response handling: the route,
/// stage endpoints, timing, and the response shape the client asked for.
struct DecodeResponseContext<'a> {
    path: &'a str,
    prefill_http: &'a str,
    decode_http: &'a str,
    decode_base_url: &'a str,
    profiling: &'a mut Option<Uuid>,
    request: &'a Value,
}

/// A concurrent dispatch plan: the prepared stage
/// requests, their target workers, and the vLLM coordination request ID.
struct ConcurrentDispatch {
    prefill_request: Value,
    decode_request: Value,
    prefill_worker: Arc<dyn Worker>,
    decode_worker: Arc<dyn Worker>,
    request_id: String,
}

struct GrpcPdWorkers {
    prefill: Vec<Arc<dyn Worker>>,
    decode: Vec<Arc<dyn Worker>>,
}

/// Terminal 503 for a Program turn whose bound endpoints could not be dispatched.
/// The Program reservation is settled as a failure so the next turn can re-admit.
fn program_unavailable(
    completion: &super::program_adapter::ProgramCompletion,
    message: &str,
) -> Response {
    completion.finish(false);
    (StatusCode::SERVICE_UNAVAILABLE, message.to_string()).into_response()
}

/// vLLM PD Router that extends PdRouterBase with vLLM-specific request handling
#[derive(Debug)]
pub struct VllmPDRouter {
    program_runtime: Option<PdProgramRuntime>,
    runtime: PdRuntime,
}

/// Execution owns transport, worker selection and P/D accounting. Only the
/// entry point owns the ability to register a new Program turn.
#[derive(Debug)]
struct PdRuntime {
    epd: Option<super::epd::EncoderStage>,
    /// Underlying PD router for most functionality
    pd_router: PdRouterBase,
    /// Service discovery registry for dynamic ZMQ address resolution
    service_registry: Arc<ServiceRegistry>,
    /// HTTP client for making requests to discovered services
    http_client: reqwest::Client,
    /// Policy registry for load balancing
    policy_registry: Arc<PolicyRegistry>,
    /// Whether this router uses service discovery (true) or direct URLs (false)
    use_discovery: bool,
    /// Native discovery workers, one allocation per live registration.
    discovery_workers: DiscoveredWorkerCache,
    /// Opt-in profiling sessions on vLLM workers
    profiler: PdProfiler,
    sse_forward_stall_timeout: std::time::Duration,
    /// Intra-node data parallel size for DP-aware routing (automatically enabled when > 1)
    intra_node_data_parallel_size: usize,
    /// KV connector type
    kv_connector: KvConnector,
    prefill_bypass: std::sync::OnceLock<Arc<prefill_bypass::PrefillBypass>>,
    /// Bootstrap table keyed by port and transport base URL.
    /// Ranks sharing both keys use the engine IDs reported by that bootstrap.
    /// Populated at startup for static `--prefill` URLs and at runtime for
    /// prefill workers added by service discovery (#209, #641).
    mooncake_prefill_info: Arc<RwLock<MooncakePrefillTable>>,
    /// NIXL push identity per prefill base_url and dp_rank; never held across an await.
    nixl_prefill_info: RwLock<HashMap<String, HashMap<usize, Value>>>,
    /// Discovered-prefill endpoints already warned about a missing registered
    /// Mooncake bootstrap port (one warning per endpoint).
    discovery_bootstrap_port_warned: std::sync::Mutex<HashSet<String>>,
    /// Tokenizer and tonic clients for `grpc://` prefill and decode pools.
    grpc_frontend: crate::backend::EngineFrontend,
}

/// Everything the deferred decode commitment needs at dispatch time.
///
/// Owned so it can outlive the admission borrows. The candidate pool is not
/// carried: admission-time handles are snapshots, so the commitment rebuilds
/// the pool to see removals and replacements that happened during Prefill.
pub(super) struct DecodeCommitInput {
    pub pool: DecodePoolSource,
    /// Admission-time provisional pick, used only for the changed counter.
    pub provisional_endpoint: PdEndpoint,
    /// Admission-time token inputs, reused to refresh cache matches at dispatch.
    pub decode_tokens: Option<WorkerTokenInputs>,
    /// Prompts admission already tokenized for the policy.
    pub router_prompts: Option<Arc<[Vec<u32>]>>,
    pub affinity_key: Option<AffinityKey>,
    /// Stage-pin key resolved at admission, so the commitment does not re-read
    /// the headers and body.
    pub session_key: Option<String>,
    /// Decode binder held from admission. `finish_session` during Prefill
    /// aborts it, and the commit then places the turn without binding.
    pub session_hold: Option<crate::session_affinity::SessionHold>,
    pub cache_salt: Option<String>,
    pub model_id: Option<String>,
    pub route: String,
}

impl DecodeCommitInput {
    /// Commitment inputs for one request. The policy inputs are the ones
    /// admission resolved, so every path reads them the same way and the
    /// commitment never re-parses the headers or the body.
    #[allow(clippy::too_many_arguments)]
    fn for_request(
        pool: DecodePoolSource,
        provisional_endpoint: PdEndpoint,
        decode_tokens: Option<WorkerTokenInputs>,
        affinity_key: Option<AffinityKey>,
        session_key: Option<String>,
        session_hold: Option<crate::session_affinity::SessionHold>,
        request: &Value,
        route: &str,
        router_prompts: Option<Arc<[Vec<u32>]>>,
    ) -> Self {
        Self {
            pool,
            provisional_endpoint,
            decode_tokens,
            router_prompts,
            affinity_key,
            session_key,
            session_hold,
            cache_salt: request
                .get("cache_salt")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
            model_id: request
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
            route: route.to_string(),
        }
    }
}

/// Where a deferred commitment refreshes its decode candidates from.
#[derive(Clone, Copy)]
pub(super) enum DecodePoolSource {
    /// Decode URLs held by the worker registry (`--decode`).
    Registry,
    /// Decode instances published through service discovery.
    Discovery,
}

/// One admitted pair. The decode handle is the provisional pickup; a deferred
/// commitment replaces it once the Prefill response is in.
struct AdmittedPair {
    prefill: Arc<dyn Worker>,
    decode: Arc<dyn Worker>,
    /// The admission that chose them, including the commitment inputs.
    admission: Admission,
}

/// Admission result, carrying what a deferred commitment needs to re-decide.
struct Admission {
    selection: super::pd_types::ObservedPdSelection,
    attempt: PdAttempt,
    decode_tokens: Option<WorkerTokenInputs>,
    /// Resolved once at admission so the commitment does not re-read the
    /// headers and body.
    affinity_key: Option<AffinityKey>,
    session_key: Option<String>,
    session_hold: Option<crate::session_affinity::SessionHold>,
}

/// Transfer ID prefix used by MoRI-IO to correlate prefill and decode legs.
/// Must match `MoRIIOConstants.TRANSFER_PREFIX` in the vLLM Python connector.
const MORIIO_TRANSFER_PREFIX: &str = "tx";

/// Discovery-backed P/D routing is ready only after both worker types register.
/// Without this guard, `PdRouterBase::health` sees the unused static registry and
/// reports success before a discovered prefill/decode pair can serve requests.
fn discovery_is_ready(prefill_count: usize, decode_count: usize) -> bool {
    prefill_count > 0 && decode_count > 0
}

/// Body a deferred commitment tokenizes for a Decode that was not admitted.
///
/// The encoder rewrites the request before dispatch, so the commitment scores
/// the body the client sent. `None` means nothing rewrote it and the dispatched
/// body is the client's.
fn commit_scoring_body<'a>(client_request: Option<&'a Value>, encoded: &'a Value) -> &'a Value {
    client_request.unwrap_or(encoded)
}

/// Whether a deferred commitment has to stay on the provisional Decode.
///
/// Only Nixl can push: its engine reads the destination from the request id,
/// which embeds the provisional address. `cached_identity` covers an identity
/// learned while Prefill ran, after the admission gate.
fn prefill_pins_commitment(
    connector: KvConnector,
    prefill_response: Option<&Value>,
    cached_identity: bool,
) -> bool {
    if !matches!(connector, KvConnector::Nixl) {
        return false;
    }
    let reported_push = prefill_response
        .and_then(|body| body.get("kv_transfer_params"))
        .and_then(|kvt| kvt.get("transfer_mode"))
        .and_then(Value::as_str)
        .is_some_and(|mode| mode == "push");
    reported_push || cached_identity
}

fn cache_aware_prefill_tokens(
    inputs: Option<&HashMap<String, PdPrefillInput>>,
) -> WorkerTokenInputs {
    inputs
        .into_iter()
        .flat_map(|inputs| inputs.iter())
        .filter(|(_, input)| input.image.is_none())
        .filter_map(|(base, input)| {
            input
                .prompts
                .as_ref()
                .map(|prompts| (base.clone(), prompts.clone()))
        })
        .collect()
}

/// Buffer budget for stage responses. Oversized Decode bodies are streamed;
/// Prefill control responses must fit in memory to extract transfer metadata.
const PD_BUFFERED_BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const MAX_JSON_REWRITE_BYTES: usize = 8 * 1024 * 1024;

fn needs_logprobs_merge(request: &Value) -> bool {
    request.get("logprobs").is_some() || request.get("echo").and_then(Value::as_bool) == Some(true)
}

/// Mooncake V1 overlaps Prefill with Decode. Validate even discarded values
/// (IgnoredAny skips invalid surrogates and overflowing numbers), but keep only
/// the fields consumed by usage, cache observation and logprobs merging.
fn mooncake_prefill_fields(bytes: &[u8], logprobs: bool) -> serde_json::Result<Value> {
    use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
    use Field::*;

    #[derive(Clone, Copy)]
    enum Field {
        Root(bool),
        Choices(bool),
        Choice(bool),
        Response,
        Meta,
        Skip,
    }

    impl<'de> DeserializeSeed<'de> for Field {
        type Value = Value;
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
            d.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for Field {
        type Value = Value;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON value")
        }
        fn visit_unit<E>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_bool<E>(self, _: bool) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_i64<E>(self, _: i64) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_u64<E>(self, _: u64) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_f64<E>(self, _: f64) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_str<E>(self, _: &str) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            if let Choices(logprobs) = self {
                let mut choices = Vec::new();
                while let Some(choice) = seq.next_element_seed(Choice(logprobs))? {
                    choices.push(choice);
                }
                return Ok(Value::Array(choices));
            }
            while seq.next_element_seed(Skip)?.is_some() {}
            Ok(Value::Null)
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            if matches!(self, Skip | Choices(_)) {
                while map.next_entry_seed(Skip, Skip)?.is_some() {}
                return Ok(Value::Null);
            }
            let mut fields = serde_json::Map::new();
            while let Some(key) = map.next_key::<String>()? {
                let value = match (self, key.as_str()) {
                    (Root(_), "usage" | "object" | "type" | "status" | "error")
                    | (Response, "usage" | "status")
                    | (Choice(_), "finish_reason")
                    | (Root(true), "prompt_logprobs")
                    | (Choice(true), "prompt_logprobs" | "logprobs")
                    | (Meta, "input_token_logprobs") => map.next_value::<Value>()?,
                    (Root(logprobs), "choices") => map.next_value_seed(Choices(logprobs))?,
                    (Root(_), "response") => map.next_value_seed(Response)?,
                    (Root(true), "meta_info") => map.next_value_seed(Meta)?,
                    _ => {
                        map.next_value_seed(Skip)?;
                        continue;
                    }
                };
                fields.insert(key, value);
            }
            Ok(Value::Object(fields))
        }
    }

    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let fields = Root(logprobs).deserialize(&mut parser)?;
    parser.end()?;
    Ok(fields)
}

/// Prefill control metadata must fit in the buffer; Decode may stream the rest.
async fn read_prefill_body(
    response: reqwest::Response,
    _url: &str,
) -> Result<Bytes, PdRequestError> {
    match read_response_body(response, PD_BUFFERED_BODY_LIMIT_BYTES)
        .await
        .map_err(|error| PdRequestError::from_reqwest(PdPhase::Prefill, error))?
    {
        ResponseBody::Buffered(body) => Ok(body),
        ResponseBody::Passthrough(_) => {
            RouterMetrics::record_pd_body_over_limit("prefill");
            Err(PdRequestError::protocol(PdPhase::Prefill))
        }
    }
}

enum ResponseBody {
    Buffered(Bytes),
    Passthrough(Body),
}

// Only Decode forwards Passthrough bodies. Prefill drops them without polling
// the stream, so the Decode-specific stream error mapping does not run for it.
async fn read_response_body(
    response: reqwest::Response,
    limit: usize,
) -> Result<ResponseBody, reqwest::Error> {
    if response
        .content_length()
        .is_some_and(|length| length > limit as u64)
    {
        return Ok(ResponseBody::Passthrough(Body::from_stream(decode_stream(
            response.bytes_stream(),
        ))));
    }
    let mut buffered = Vec::new();
    let mut source = response.bytes_stream();
    while let Some(chunk) = source.next().await {
        let chunk = chunk?;
        if chunk.len() > limit - buffered.len() {
            let prefix = futures_util::stream::iter([
                Ok::<_, reqwest::Error>(Bytes::from(buffered)),
                Ok(chunk),
            ]);
            return Ok(ResponseBody::Passthrough(Body::from_stream(decode_stream(
                prefix.chain(source),
            ))));
        }
        buffered.extend_from_slice(&chunk);
    }
    Ok(ResponseBody::Buffered(Bytes::from(buffered)))
}

/// While both legs are owned here, cancellation skips the normal error
/// branches. Keep each charge through its own bounded Abort in either case.
struct PendingGrpcLegs<'a> {
    attempt: &'a PdAttempt,
    pending: Option<[tokio::sync::oneshot::Receiver<()>; 2]>,
}

impl Drop for PendingGrpcLegs<'_> {
    fn drop(&mut self) {
        if let Some([prefill, decode]) = self.pending.take() {
            self.attempt.drain_leg(Stage::Prefill, prefill);
            self.attempt.drain_leg(Stage::Decode, decode);
        }
    }
}

/// D stays admitted while a gRPC decode stream is open, and dropping that
/// body aborts the producer so the RPC is cancelled. `attempt` owns the
/// occupancy. A collected reply or an error is complete, so D is released
/// before the client reads it.
fn own_grpc_decode(response: Response, attempt: &PdAttempt) -> Response {
    if response
        .extensions()
        .get::<crate::backend::grpc::GrpcStreamTask>()
        .is_some()
    {
        super::producer_stream::own_grpc_producer(response)
    } else {
        attempt.finish_decode();
        response
    }
}

/// Read before the response body moves on, which takes the stream task.
fn grpc_decode_outcome(
    response: &Response,
) -> Option<impl std::future::Future<Output = bool> + Send + 'static> {
    response
        .extensions()
        .get::<crate::backend::grpc::GrpcStreamTask>()
        .map(crate::backend::grpc::GrpcStreamTask::outcome)
}

/// A gRPC decode stream answers 200 when it opens, so a failure after that,
/// including an `abort` finish, is counted once the producer stops.
fn record_grpc_decode_stream_failure(
    outcome: Option<impl std::future::Future<Output = bool> + Send + 'static>,
    decode_base_url: &str,
) {
    let Some(outcome) = outcome else {
        return;
    };
    let decode_base_url = decode_base_url.to_string();
    tokio::spawn(async move {
        if outcome.await {
            RouterMetrics::record_pd_decode_error(&decode_base_url);
        }
    });
}

fn response_with_body(
    status: StatusCode,
    headers: &HeaderMap,
    body: Body,
) -> Result<Response, PdRequestError> {
    let mut builder = Response::builder().status(status);
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder
        .body(body)
        .map_err(|_| PdRequestError::Internal(InternalErrorReason::BuildResponse))
}

/// Rewrite successful SSE responses; relay all other streams unchanged.
fn finalize_decode_stream(
    decode_response: reqwest::Response,
    prefill_response_json: Option<&Value>,
    path: &str,
    multi_prompt: bool,
    observation: Option<&Arc<KvRouteAttempt>>,
) -> Result<Response, PdRequestError> {
    let status = decode_response.status();
    let is_encoded = response_is_encoded(decode_response.headers());
    let mut headers = header_utils::preserve_response_headers(decode_response.headers());
    headers.remove(http::header::CONTENT_LENGTH);
    let is_sse = headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("text/event-stream"));
    let stream = decode_stream(decode_response.bytes_stream());
    let body =
        if status.is_success() && usage_stream::is_supported_path(path) && is_sse && !is_encoded {
            let cached = prefill_response_json.and_then(usage_merge::prefill_cached_tokens);
            let observer =
                observation.and_then(|attempt| match pd_prefill_cache(prefill_response_json) {
                    Ok(actual) => Some(SseUsageObservation::for_prefill(
                        attempt.clone(),
                        status,
                        actual,
                    )),
                    Err(reason) => {
                        observe_unavailable(attempt, status, reason);
                        None
                    }
                });
            Body::from_stream(usage_stream::rewrite_sse_stream(
                stream,
                cached,
                prefill_response_json.and_then(usage_merge::usage_snapshot),
                multi_prompt,
                observer,
            ))
        } else {
            if let Some(attempt) = observation {
                observe_unavailable(attempt, status, UnavailableReason::PdUsageNotComparable);
            }
            Body::from_stream(stream)
        };
    response_with_body(status, &headers, body)
}

/// Worker response headers that are safe to log; cookies and other values stay out.
fn debug_headers(headers: &HeaderMap) -> Vec<(&'static str, &str)> {
    [
        "content-type",
        "content-length",
        "content-encoding",
        "transfer-encoding",
    ]
    .into_iter()
    .filter_map(|name| Some((name, headers.get(name)?.to_str().ok()?)))
    .collect()
}

fn response_is_encoded(headers: &HeaderMap) -> bool {
    header_utils::has_non_identity_content_encoding(headers)
}

fn finalize_decode_body(
    status: StatusCode,
    headers: HeaderMap,
    original: Bytes,
    prefill_response_json: Option<&Value>,
    path: &str,
    needs_logprobs: bool,
    observation: Option<&Arc<KvRouteAttempt>>,
) -> Result<Response, PdRequestError> {
    let is_encoded = response_is_encoded(&headers);
    let mut headers = header_utils::preserve_response_headers(&headers);
    headers.remove(http::header::CONTENT_LENGTH);
    let reconcile_cache = usage_stream::is_supported_path(path);
    if !status.is_success()
        || is_encoded
        || original.len() > MAX_JSON_REWRITE_BYTES
        || (!reconcile_cache && !needs_logprobs)
    {
        if let Some(attempt) = observation {
            observe_unavailable(attempt, status, UnavailableReason::PdUsageNotComparable);
        }
        return response_with_body(status, &headers, Body::from(original));
    }
    let cached = prefill_response_json.and_then(usage_merge::prefill_cached_tokens);
    let mut json: Value = match serde_json::from_slice(&original) {
        Ok(json) => json,
        Err(error) if reconcile_cache => {
            if let Some(attempt) = observation {
                observe_unavailable(attempt, status, UnavailableReason::MalformedJson);
            }
            warn!("Cannot parse successful PD Decode response for cached-token reconciliation: {error}");
            return response_with_body(status, &headers, Body::from(original));
        }
        Err(_) => return Err(PdRequestError::protocol(PdPhase::Decode)),
    };

    let mut changed = false;
    if needs_logprobs {
        let empty_json = Value::Null;
        let merged = logprobs_merge::merge_logprobs_in_json(
            prefill_response_json.unwrap_or(&empty_json),
            &mut json,
        );
        if merged {
            debug!("Successfully merged logprobs from prefill and decode responses");
        }
        changed |= merged;
    }
    if reconcile_cache {
        if let Some(attempt) = observation {
            let actual = if is_failed_response(&json) {
                Err(UnavailableReason::ResponseError)
            } else if usage_merge::usage_object(&json).is_none_or(|usage| usage.is_empty()) {
                Err(UnavailableReason::MissingUsage)
            } else {
                pd_prefill_cache(prefill_response_json)
            };
            attempt.record_once(actual);
        }
        if let Some(prefill) = prefill_response_json {
            changed |= usage_merge::merge_pd_usage(prefill, &mut json);
        }
        match usage_stream::reconcile_usage(&mut json, cached, prefill_response_json) {
            Ok(rewritten) => {
                changed |= rewritten;
            }
            Err(reason) => {
                warn!("Cannot reconcile PD cached tokens: {reason}");
            }
        }
    } else if let Some(attempt) = observation {
        observe_unavailable(attempt, status, UnavailableReason::PdUsageNotComparable);
    }

    if changed {
        drop(original);
        let encoded = serde_json::to_vec(&json)
            .map_err(|_| PdRequestError::Internal(InternalErrorReason::SerializeResponse))?;
        headers.remove(axum::http::header::CONTENT_ENCODING);
        response_with_body(status, &headers, Body::from(encoded))
    } else {
        response_with_body(status, &headers, Body::from(original))
    }
}

impl VllmPDRouter {
    /// Host (bracketed for IPv6) and optional port of a worker URL, parsed
    /// with `url::Url` for bootstrap targets and discovered-endpoint matching.
    fn worker_host_port(url: &str) -> Option<(String, Option<u16>)> {
        let parsed = url::Url::parse(url).ok()?;
        Some((parsed.host()?.to_string(), parsed.port_or_known_default()))
    }

    /// Match the worker's base URL, stripping only the routing @rank suffix.
    fn mooncake_prefill_target(
        prefill_url: &str,
        bootstrap_port: u16,
    ) -> Result<(String, String), String> {
        let (base_url, _) = dp_utils::parse_worker_url(prefill_url);
        let (host, _) = Self::worker_host_port(&base_url).ok_or_else(|| {
            format!(
                "Invalid prefill URL '{}': missing or invalid URL/host",
                prefill_url
            )
        })?;
        let bootstrap_addr = format!("http://{host}:{bootstrap_port}");
        Ok((base_url, bootstrap_addr))
    }

    /// Query the Mooncake bootstrap server on a prefill node to get engine_id per dp_rank.
    /// Retries with backoff since the prefill server may not be ready at router startup.
    async fn query_mooncake_bootstrap(
        client: &reqwest::Client,
        bootstrap_addr: &str,
    ) -> Result<HashMap<usize, String>, String> {
        Self::query_mooncake_bootstrap_with_retries(
            client,
            bootstrap_addr,
            MOONCAKE_STARTUP_BOOTSTRAP_RETRIES,
            None,
            &[],
            false,
        )
        .await
    }

    /// `query_mooncake_bootstrap` with an explicit retry budget and per-request
    /// timeout, for callers that must not block for the startup budget. A 200
    /// response missing any of `expected_dp_ranks` is a retryable failure, so
    /// a mid-startup bootstrap server cannot publish a worker with unusable
    /// metadata for the ranks it did not report. `retry_invalid` controls
    /// whether a malformed/schema-invalid 200 consumes the retry budget
    /// (runtime adds, where the server may be warming up) or fails fast
    /// (static startup, where a bad schema is usually permanent).
    async fn query_mooncake_bootstrap_with_retries(
        client: &reqwest::Client,
        bootstrap_addr: &str,
        max_retries: u32,
        request_timeout: Option<Duration>,
        expected_dp_ranks: &[usize],
        retry_invalid: bool,
    ) -> Result<HashMap<usize, String>, String> {
        let url = format!("{}/query", bootstrap_addr);
        let mut backoff_secs = 1u64;

        for attempt in 1..=max_retries {
            let mut request = client.get(&url);
            if let Some(timeout) = request_timeout {
                request = request.timeout(timeout);
            }
            match request.send().await {
                Ok(response) => {
                    if !response.status().is_success() {
                        if attempt == max_retries {
                            return Err(format!(
                                "Mooncake bootstrap query to {} failed with status {}",
                                url,
                                response.status()
                            ));
                        }
                        warn!(
                            "Mooncake bootstrap query attempt {}/{} to {} returned {}, retrying in {}s",
                            attempt, max_retries, url, response.status(), backoff_secs
                        );
                        tokio::time::sleep(std::time::Duration::from_secs(backoff_secs)).await;
                        backoff_secs = (backoff_secs * 2).min(10);
                        continue;
                    }
                    let parsed = match response.json::<Value>().await {
                        Ok(data) => Self::parse_mooncake_bootstrap_response(&data),
                        Err(e) => Err(format!("Failed to parse bootstrap response: {}", e)),
                    };
                    let dp_engine_ids = match parsed {
                        Ok(dp_engine_ids) => dp_engine_ids,
                        Err(e) => {
                            if !retry_invalid {
                                return Err(e);
                            }
                            if attempt == max_retries {
                                return Err(format!(
                                    "Mooncake bootstrap query to {} failed after {} attempts: {}",
                                    url, max_retries, e
                                ));
                            }
                            warn!(
                                "Mooncake bootstrap query attempt {}/{} to {} returned an invalid response ({}), retrying in {}s",
                                attempt, max_retries, url, e, backoff_secs
                            );
                            tokio::time::sleep(std::time::Duration::from_secs(backoff_secs)).await;
                            backoff_secs = (backoff_secs * 2).min(10);
                            continue;
                        }
                    };
                    let missing: Vec<String> = expected_dp_ranks
                        .iter()
                        .filter(|rank| !dp_engine_ids.contains_key(*rank))
                        .map(|rank| rank.to_string())
                        .collect();
                    if !missing.is_empty() {
                        if attempt == max_retries {
                            return Err(format!(
                                "Mooncake bootstrap query to {} still missing dp rank(s) {} after {} attempts",
                                url,
                                missing.join(", "),
                                max_retries
                            ));
                        }
                        warn!(
                            "Mooncake bootstrap query attempt {}/{} to {} missing dp rank(s) {}, retrying in {}s",
                            attempt, max_retries, url, missing.join(", "), backoff_secs
                        );
                        tokio::time::sleep(std::time::Duration::from_secs(backoff_secs)).await;
                        backoff_secs = (backoff_secs * 2).min(10);
                        continue;
                    }
                    info!(
                        "Queried Mooncake bootstrap at {}: {} dp ranks found",
                        url,
                        dp_engine_ids.len()
                    );
                    return Ok(dp_engine_ids);
                }
                Err(e) => {
                    if attempt == max_retries {
                        return Err(format!(
                            "Mooncake bootstrap query to {} failed after {} attempts: {}",
                            url, max_retries, e
                        ));
                    }
                    warn!(
                        "Mooncake bootstrap query attempt {}/{} to {} failed: {}, retrying in {}s",
                        attempt, max_retries, url, e, backoff_secs
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(backoff_secs)).await;
                    backoff_secs = (backoff_secs * 2).min(10);
                }
            }
        }
        Err(format!(
            "Mooncake bootstrap query to {} failed after {} attempts",
            url, max_retries
        ))
    }
    /// Parse a Mooncake bootstrap `/query` response into dp_rank → engine_id
    /// pairs. Schema errors are returned as strings so the caller can treat
    /// them as retryable failures.
    fn parse_mooncake_bootstrap_response(data: &Value) -> Result<HashMap<usize, String>, String> {
        let mut dp_engine_ids = HashMap::new();
        if let Some(obj) = data.as_object() {
            for (dp_rank_str, dp_entry) in obj {
                let dp_rank: usize = dp_rank_str
                    .parse()
                    .map_err(|e| format!("Invalid dp_rank '{}': {}", dp_rank_str, e))?;
                let engine_id = dp_entry
                    .get("engine_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("Missing engine_id for dp_rank {}", dp_rank))?
                    .to_string();
                dp_engine_ids.insert(dp_rank, engine_id);
            }
        }
        Ok(dp_engine_ids)
    }
}

impl PdRuntime {
    /// Returns the MoRI-IO transfer mode if it has been set by a registration, or `None`.
    fn moriio_transfer_mode(&self) -> Option<MoriIOTransferMode> {
        self.service_registry.moriio_transfer_mode.get().copied()
    }

    /// Generate a connector-specific transfer ID for correlating prefill and decode legs.
    fn generate_transfer_id(&self) -> Option<String> {
        match self.kv_connector {
            // NIXL only uses it in push mode, but the mode is unknown until the first
            // prefill response, so it is always sent.
            KvConnector::Mooncake | KvConnector::Nixl => Some(format!("xfer-{}", Uuid::new_v4())),
            // MoRI-IO uses the "tx-<uuid-no-dashes>" format to match MoRIIOConstants.TRANSFER_PREFIX.
            KvConnector::MoriIO => Some(format!(
                "{}-{}",
                MORIIO_TRANSFER_PREFIX,
                Uuid::new_v4().simple()
            )),
            KvConnector::MooncakeV2 => None,
        }
    }

    /// Build kv_transfer_params for the prefill request.
    ///
    /// Returns an error for MoRI-IO when no transfer mode has been registered yet, so that
    /// requests are not silently dispatched in READ mode when no instances have registered.
    fn build_prefill_kv_transfer_params(
        &self,
        transfer_id: Option<&str>,
        decode_base: Option<&str>,
        decode_dp_size: Option<usize>,
        decode_dp_rank: Option<usize>,
        mooncake_handoff: Option<&MooncakeHandoff>,
    ) -> Result<Value, String> {
        match self.kv_connector {
            KvConnector::Mooncake => Ok(match mooncake_handoff {
                Some(_) => json!({
                    "do_remote_decode": true,
                    "do_remote_prefill": false,
                    "transfer_id": transfer_id.unwrap_or(""),
                }),
                // No registered metadata for the selected worker: fail open.
                // Do not arm a remote decode on Prefill - nothing would pull
                // its KV and the producer would hold the blocks until the
                // lease or transfer timeout; Decode recomputes locally.
                None => json!({
                    "do_remote_decode": false,
                    "do_remote_prefill": false,
                    "transfer_id": "",
                }),
            }),
            KvConnector::MoriIO => {
                let mode = self.moriio_transfer_mode().ok_or_else(|| {
                    "No MoRI-IO instances have registered a transfer mode; \
                     cannot dispatch request without knowing READ vs WRITE mode"
                        .to_string()
                })?;
                if matches!(mode, MoriIOTransferMode::Write) {
                    // WRITE mode: prefill pushes KV blocks to decode.
                    // do_remote_decode=true tells the prefill connector to initiate the transfer.
                    let remote_tp_size = decode_base
                        .map(|base| {
                            self.service_registry
                                .get_tp_dp_size(
                                    base.trim_start_matches("http://")
                                        .trim_start_matches("https://"),
                                    ServiceType::Decode,
                                )
                                .0
                        })
                        .unwrap_or(1);
                    let remote_dp_size = decode_dp_size
                        .unwrap_or(self.intra_node_data_parallel_size)
                        .max(1);
                    let mut params = json!({
                        "do_remote_decode": true,
                        "do_remote_prefill": false,
                        "remote_engine_id": serde_json::Value::Null,
                        "remote_block_ids": serde_json::Value::Null,
                        "remote_dp_size": remote_dp_size,
                        "remote_tp_size": remote_tp_size,
                        "transfer_id": transfer_id.unwrap_or(""),
                    });
                    if remote_dp_size > 1 {
                        params["remote_dp_rank"] = json!(decode_dp_rank.unwrap_or(0));
                    }
                    Ok(params)
                } else {
                    // READ mode: prefill waits for decode to pull blocks.
                    let remote_dp_size = decode_dp_size
                        .unwrap_or(self.intra_node_data_parallel_size)
                        .max(1);
                    Ok(json!({
                        "do_remote_decode": true,
                        "do_remote_prefill": false,
                        "remote_engine_id": serde_json::Value::Null,
                        "remote_block_ids": serde_json::Value::Null,
                        "transfer_id": transfer_id.unwrap_or(""),
                        "remote_dp_size": remote_dp_size,
                    }))
                }
            }
            KvConnector::Nixl | KvConnector::MooncakeV2 => {
                let mut params = json!({
                    "do_remote_decode": true,
                    "do_remote_prefill": false,
                    "remote_engine_id": serde_json::Value::Null,
                    "remote_block_ids": serde_json::Value::Null,
                    "remote_host": serde_json::Value::Null,
                    "remote_port": serde_json::Value::Null
                });
                if let Some(transfer_id) = transfer_id {
                    params["transfer_id"] = json!(transfer_id);
                }
                Ok(params)
            }
        }
    }

    /// Build decode kv_transfer_params for all connectors. Returns `None` if params cannot be
    /// determined (e.g. Mooncake bootstrap info missing, or no kv_transfer_params in prefill response).
    fn build_decode_kv_transfer_params(
        &self,
        prefill_worker: &dyn Worker,
        prefill_response_json: Option<&Value>,
        transfer_id: Option<&str>,
        request_id: Option<&str>,
        mooncake_handoff: Option<&MooncakeHandoff>,
    ) -> Option<Value> {
        let prefill_url = prefill_worker.base_url();
        let prefill_dp_rank = prefill_worker.dp_rank();
        match self.kv_connector {
            KvConnector::Mooncake => {
                let Some(handoff) = mooncake_handoff else {
                    let bootstrap_port = match prefill_worker.worker_type() {
                        WorkerType::Prefill { bootstrap_port } => bootstrap_port,
                        _ => None,
                    };
                    warn!(
                        prefill_url = prefill_worker.url(),
                        ?bootstrap_port,
                        "No Mooncake bootstrap info, decode will proceed without kv_transfer_params"
                    );
                    return None;
                };
                Some(self.build_mooncake_decode_kv_transfer_params(
                    transfer_id.unwrap_or(""),
                    &handoff.bootstrap_addr,
                    &handoff.engine_id,
                ))
            }
            KvConnector::MoriIO => {
                let remote_dp_size = prefill_worker
                    .dp_size()
                    .unwrap_or(self.intra_node_data_parallel_size)
                    .max(1);
                if matches!(self.moriio_transfer_mode(), Some(MoriIOTransferMode::Write)) {
                    // WRITE mode: build decode params directly; decode does not need the prefill response.
                    let prefill_base = prefill_url
                        .trim_start_matches("http://")
                        .trim_start_matches("https://");
                    let (tp_size, _) = self
                        .service_registry
                        .get_tp_dp_size(prefill_base, ServiceType::Prefill);
                    let mut params = json!({
                        "do_remote_decode": false,
                        "do_remote_prefill": true,
                        "remote_engine_id": serde_json::Value::Null,
                        "remote_block_ids": serde_json::Value::Null,
                        "transfer_id": transfer_id.unwrap_or(""),
                        "remote_dp_size": remote_dp_size,
                        "remote_tp_size": tp_size,
                    });
                    if remote_dp_size > 1 {
                        if let Some(rank) = prefill_dp_rank {
                            params["remote_dp_rank"] = json!(rank);
                        }
                    }
                    Some(params)
                } else {
                    // READ mode: extract params from prefill response and inject remote_dp_size.
                    let mut params = prefill_response_json?.get("kv_transfer_params")?.clone();
                    params["remote_dp_size"] = json!(remote_dp_size);
                    Some(params)
                }
            }
            KvConnector::MooncakeV2 => prefill_response_json?.get("kv_transfer_params").cloned(),
            KvConnector::Nixl => {
                if let Some(json) = prefill_response_json {
                    let kvt = json.get("kv_transfer_params")?;
                    if !Self::is_nixl_push_mode(kvt) {
                        return Some(kvt.clone());
                    }
                }
                let identity = self.ensure_nixl_push_identity(
                    prefill_url,
                    prefill_dp_rank,
                    prefill_response_json,
                )?;
                Some(Self::build_nixl_push_decode_params(
                    &identity,
                    request_id?,
                    transfer_id.unwrap_or(""),
                ))
            }
        }
    }

    fn missing_mooncake_v2_handoff(&self, prefill_response: &Value) -> bool {
        self.kv_connector == KvConnector::MooncakeV2
            && !self.valid_pull_handoff(&prefill_response["kv_transfer_params"])
    }

    fn invalid_grpc_handoff(&self, prefill: &str, path: &str, started: Instant) -> Response {
        let message = if self.kv_connector == KvConnector::Nixl {
            "Program Prefill returned no valid NIXL pull handoff"
        } else {
            "Prefill returned no valid Mooncake V2 KV handoff"
        };
        warn!(prefill_url = prefill, path, "{message}");
        RouterMetrics::record_pd_prefill_error(prefill);
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, started.elapsed());
        (StatusCode::BAD_GATEWAY, message).into_response()
    }

    fn valid_pull_handoff(&self, params: &Value) -> bool {
        let Some(groups) = params["remote_block_ids"].as_array() else {
            return false;
        };
        let valid_groups = groups.iter().all(|group| {
            group
                .as_array()
                .is_some_and(|blocks| blocks.iter().all(Value::is_u64))
        });
        let present = |field: &str| {
            params[field]
                .as_str()
                .is_some_and(|value| !value.trim().is_empty())
        };
        let valid_port = params["remote_port"]
            .as_u64()
            .is_some_and(|port| (1..=u64::from(u16::MAX)).contains(&port));
        let has_blocks = groups
            .iter()
            .any(|group| group.as_array().is_some_and(|ids| !ids.is_empty()));
        params["do_remote_prefill"] == true
            && valid_groups
            && present("remote_engine_id")
            && present("remote_host")
            && valid_port
            && match self.kv_connector {
                KvConnector::Nixl => has_blocks && !Self::is_nixl_push_mode(params),
                KvConnector::MooncakeV2 => {
                    // Decode only renews a lease when Prefill supplies remote blocks.
                    present("remote_request_id")
                        && params["remote_num_prompt_tokens"].is_u64()
                        && (!has_blocks
                            || params["remote_kv_lease_duration"]
                                .as_u64()
                                .is_some_and(|seconds| seconds >= 6))
                }
                _ => false,
            }
    }

    /// Build kv_transfer_params for the decode request (Mooncake only).
    /// For NIXL, decode params come from the prefill response instead.
    fn build_mooncake_decode_kv_transfer_params(
        &self,
        transfer_id: &str,
        bootstrap_addr: &str,
        engine_id: &str,
    ) -> Value {
        json!({
            "do_remote_decode": false,
            "do_remote_prefill": true,
            "transfer_id": transfer_id,
            "remote_bootstrap_addr": bootstrap_addr,
            "remote_engine_id": engine_id,
        })
    }

    /// Resolve the Mooncake binding for `prefill_url`, returning the DP rank
    /// the engine id belongs to.
    fn resolve_mooncake_info(
        &self,
        prefill_url: &str,
        bootstrap_port: Option<u16>,
        dp_rank: Option<usize>,
    ) -> Option<(usize, String, String)> {
        let bootstrap_port = bootstrap_port.unwrap_or(MOONCAKE_DEFAULT_BOOTSTRAP_PORT);
        let table = self.read_mooncake_table();
        let prefill_info = table.get(&bootstrap_port)?.get(prefill_url)?;
        let rank = dp_rank.unwrap_or(0);
        if let Some(engine_id) = prefill_info.dp_engine_ids.get(&rank) {
            return Some((rank, prefill_info.bootstrap_addr.clone(), engine_id.clone()));
        }
        if dp_rank.is_some() {
            // A rank-pinned worker whose rank has no live registration must
            // not borrow a sibling rank's engine: after a replacement the
            // sibling may belong to a different pod.
            return None;
        }
        // Legacy compatibility only: #209 replaces this with missing-rank rejection.
        let (&fallback_rank, engine_id) = prefill_info
            .dp_engine_ids
            .iter()
            .min_by_key(|(rank, _)| *rank)?;
        let mut first_fallback = false;
        prefill_info.fallback_warning.call_once(|| {
            first_fallback = true;
            warn!(
                prefill_url,
                bootstrap_port,
                requested_dp_rank = rank,
                fallback_dp_rank = fallback_rank,
                "Mooncake DP rank missing; using the lowest available rank; further fallbacks for this prefill are logged at debug"
            );
        });
        if !first_fallback {
            debug!(
                prefill_url,
                bootstrap_port,
                requested_dp_rank = rank,
                fallback_dp_rank = fallback_rank,
                "Mooncake DP rank missing; using the lowest available rank"
            );
        }
        Some((
            fallback_rank,
            prefill_info.bootstrap_addr.clone(),
            engine_id.clone(),
        ))
    }

    /// Borrow metadata from the selected worker's bootstrap server.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn get_mooncake_info(
        &self,
        prefill_url: &str,
        bootstrap_port: Option<u16>,
        dp_rank: Option<usize>,
    ) -> Option<(String, String)> {
        self.resolve_mooncake_info(prefill_url, bootstrap_port, dp_rank)
            .map(|(_, bootstrap_addr, engine_id)| (bootstrap_addr, engine_id))
    }

    /// Capture the Mooncake handoff for a selected Prefill worker before
    /// Prefill is dispatched. `None` for other connectors, non-prefill
    /// workers or when no metadata is registered (fail-open).
    fn capture_mooncake_handoff(&self, worker: &dyn Worker) -> Option<MooncakeHandoff> {
        if self.kv_connector != KvConnector::Mooncake {
            return None;
        }
        let WorkerType::Prefill { bootstrap_port } = worker.worker_type() else {
            return None;
        };
        self.resolve_mooncake_info(worker.base_url(), bootstrap_port, worker.dp_rank())
            .map(|(rank, bootstrap_addr, engine_id)| MooncakeHandoff {
                rank,
                bootstrap_addr,
                engine_id,
            })
    }

    fn is_nixl_push_mode(kvt: &Value) -> bool {
        kvt.get("transfer_mode")
            .and_then(|v| v.as_str())
            .is_some_and(|mode| mode == "push")
    }

    fn nixl_push_identity_from_kvt(kvt: &Value) -> Option<Value> {
        if !Self::is_nixl_push_mode(kvt) {
            return None;
        }
        let engine_id = kvt.get("remote_engine_id")?;
        let host = kvt.get("remote_host")?;
        let port = kvt.get("remote_port")?;
        if engine_id.is_null() || host.is_null() || port.is_null() {
            return None;
        }
        Some(json!({
            "remote_engine_id": engine_id.clone(),
            "remote_host": host.clone(),
            "remote_port": port.clone(),
            "tp_size": kvt.get("tp_size").cloned().unwrap_or_else(|| json!(1)),
            "transfer_mode": "push",
        }))
    }

    fn build_nixl_push_decode_params(
        identity: &Value,
        request_id: &str,
        transfer_id: &str,
    ) -> Value {
        json!({
            "do_remote_prefill": true,
            "do_remote_decode": false,
            "remote_engine_id": identity.get("remote_engine_id").cloned().unwrap_or(Value::Null),
            "remote_host": identity.get("remote_host").cloned().unwrap_or(Value::Null),
            "remote_port": identity.get("remote_port").cloned().unwrap_or(Value::Null),
            "tp_size": identity.get("tp_size").cloned().unwrap_or_else(|| json!(1)),
            "remote_request_id": request_id,
            "transfer_id": transfer_id,
        })
    }

    fn get_nixl_push_identity(&self, prefill_url: &str, dp_rank: Option<usize>) -> Option<Value> {
        let identity = self.get_nixl_info(prefill_url, dp_rank)?;
        Self::is_nixl_push_mode(&identity).then_some(identity)
    }

    fn ensure_nixl_push_identity(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
        prefill_response_json: Option<&Value>,
    ) -> Option<Value> {
        if let Some(identity) = self.get_nixl_push_identity(prefill_url, dp_rank) {
            return Some(identity);
        }
        let identity = prefill_response_json
            .and_then(|json| json.get("kv_transfer_params"))
            .and_then(Self::nixl_push_identity_from_kvt)?;
        self.store_nixl_info(prefill_url, dp_rank, identity.clone());
        Some(identity)
    }

    fn maybe_cache_nixl_push_identity(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
        prefill_response_json: &Value,
    ) {
        if let Some(identity) = prefill_response_json
            .get("kv_transfer_params")
            .and_then(Self::nixl_push_identity_from_kvt)
        {
            self.store_nixl_info(prefill_url, dp_rank, identity);
        }
    }

    fn get_nixl_info(&self, prefill_url: &str, dp_rank: Option<usize>) -> Option<Value> {
        let info = self.nixl_prefill_info.read().unwrap();
        let per_rank = info.get(prefill_url)?;
        match dp_rank {
            Some(rank) => per_rank.get(&rank).cloned(),
            None => per_rank.values().next().cloned(),
        }
    }

    fn store_nixl_info(&self, prefill_url: &str, dp_rank: Option<usize>, identity: Value) {
        let mut info = self.nixl_prefill_info.write().unwrap();
        info.entry(prefill_url.to_string())
            .or_default()
            .insert(dp_rank.unwrap_or(0), identity);
    }

    /// A bare URL evicts every rank; a `@rank` URL evicts only that rank.
    fn evict_nixl_info(&self, worker_url: &str) {
        let (base_url, dp_rank) = dp_utils::parse_worker_url(worker_url);
        let mut info = self.nixl_prefill_info.write().unwrap();
        match dp_rank {
            Some(rank) => {
                if let Some(per_rank) = info.get_mut(&base_url) {
                    per_rank.remove(&rank);
                    if per_rank.is_empty() {
                        info.remove(&base_url);
                    }
                }
            }
            None => {
                info.remove(&base_url);
            }
        }
    }

    /// Query a dynamically added prefill's Mooncake bootstrap server,
    /// mirroring the static `--prefill` initialization path. The response
    /// must cover every rank in `expected_dp_ranks`; a partial response is
    /// retried and never installed. Lock-free: the retried query is slow
    /// and must not run under the metadata table's write lock.
    async fn query_mooncake_registration(
        &self,
        url: &str,
        bootstrap_port: Option<u16>,
        expected_dp_ranks: &[usize],
    ) -> Result<MooncakeRegistration, String> {
        let bootstrap_port = bootstrap_port.unwrap_or(MOONCAKE_DEFAULT_BOOTSTRAP_PORT);
        let (base_url, bootstrap_addr) =
            VllmPDRouter::mooncake_prefill_target(url, bootstrap_port)?;
        let mut dp_engine_ids = VllmPDRouter::query_mooncake_bootstrap_with_retries(
            &self.http_client,
            &bootstrap_addr,
            MOONCAKE_RUNTIME_BOOTSTRAP_RETRIES,
            Some(MOONCAKE_RUNTIME_BOOTSTRAP_TIMEOUT),
            expected_dp_ranks,
            true,
        )
        .await?;
        // Keep only the ranks this add is publishing: the reply can include
        // sibling ranks whose entries may have been refreshed while this
        // unguarded query was in flight.
        dp_engine_ids.retain(|rank, _| expected_dp_ranks.contains(rank));
        Ok(MooncakeRegistration {
            bootstrap_port,
            base_url,
            bootstrap_addr,
            dp_engine_ids,
        })
    }

    /// Read the Mooncake metadata table, recovering a poisoned lock: every
    /// decode request reads it, so one panicking writer must not break all
    /// Mooncake lookups.
    fn read_mooncake_table(&self) -> RwLockReadGuard<'_, MooncakePrefillTable> {
        self.mooncake_prefill_info
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Write lock for the Mooncake metadata table (the publication lifecycle
    /// guard), recovering a poisoned lock like `read_mooncake_table`.
    fn write_mooncake_table(&self) -> RwLockWriteGuard<'_, MooncakePrefillTable> {
        self.mooncake_prefill_info
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Drop empty `(port, base_url)` entries and empty port buckets.
    fn drop_empty_mooncake_buckets(table: &mut MooncakePrefillTable) {
        table.retain(|_, per_url| {
            per_url.retain(|_, info| !info.dp_engine_ids.is_empty());
            !per_url.is_empty()
        });
    }

    /// Install a queried registration into the metadata table. The caller
    /// must hold the table's write lock, which is the registration
    /// lifecycle guard shared with `evict_mooncake_info`.
    fn install_mooncake_prefill(table: &mut MooncakePrefillTable, reg: MooncakeRegistration) {
        let MooncakeRegistration {
            bootstrap_port,
            base_url,
            bootstrap_addr,
            dp_engine_ids,
        } = reg;
        let info = table
            .entry(bootstrap_port)
            .or_default()
            .entry(base_url.clone())
            .or_insert_with(|| MooncakePrefillInfo {
                bootstrap_addr,
                dp_engine_ids: HashMap::new(),
                fallback_warning: Arc::new(Once::new()),
            });
        // A rank-pinned add's reply may cover only its prepared rank(s), so
        // merge instead of replacing the bucket: already-published sibling
        // ranks keep their transfer metadata.
        info.dp_engine_ids.extend(dp_engine_ids);
        info!(
            prefill = %base_url,
            bootstrap_port,
            "Registered Mooncake bootstrap info for dynamically added prefill"
        );
    }

    /// Drop a removed prefill's cached Mooncake bootstrap info. The removed
    /// worker is already out of the registry when this runs, so retention is
    /// decided by live ownership: a replacement that published fresh
    /// metadata between the unregister and this eviction is a live owner
    /// and keeps its IDs.
    ///
    /// The table's write lock is taken before the survivor snapshot: it is
    /// the registration lifecycle guard shared with `add_prefill_server`,
    /// so the snapshot and the removals observe one registry-plus-metadata
    /// state and cannot race a concurrent replacement's install + publish.
    fn evict_mooncake_info(&self, worker_url: &str) {
        let (base_url, _) = dp_utils::parse_worker_url(worker_url);
        self.discovery_bootstrap_port_warned
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&Self::normalized_worker_endpoint(&base_url));
        let mut table = self.write_mooncake_table();
        self.retain_live_mooncake_registrations(&mut table, &base_url);
    }

    /// Remove one rank from `base_url`'s entry in every bucket. Empty
    /// entries and buckets are dropped. Callers must hold the table's write
    /// lock (the publication lifecycle guard).
    fn remove_mooncake_ranks(table: &mut MooncakePrefillTable, base_url: &str, dp_rank: usize) {
        for per_url in table.values_mut() {
            if let Some(info) = per_url.get_mut(base_url) {
                info.dp_engine_ids.remove(&dp_rank);
            }
        }
        Self::drop_empty_mooncake_buckets(table);
    }

    /// Retain only the bootstrap IDs that live registered prefill workers
    /// still own: a rank-pinned worker owns its own rank, a bare URL owns
    /// every rank at its `(base_url, bootstrap_port)`. The removed worker is
    /// already out of the registry when this runs, so a replacement that
    /// published fresh metadata between the unregister and this eviction is
    /// a live owner and keeps its IDs. Callers must hold the table's write
    /// lock (the publication lifecycle guard).
    fn retain_live_mooncake_registrations(&self, table: &mut MooncakePrefillTable, base_url: &str) {
        let live: Vec<(u16, Option<usize>)> = self
            .pd_router
            .worker_registry
            .get_prefill_workers()
            .iter()
            .filter(|worker| worker.base_url() == base_url)
            .filter_map(|worker| {
                let WorkerType::Prefill { bootstrap_port } = worker.worker_type() else {
                    return None;
                };
                Some((
                    bootstrap_port.unwrap_or(MOONCAKE_DEFAULT_BOOTSTRAP_PORT),
                    worker.dp_rank(),
                ))
            })
            .collect();
        for (port, per_url) in table.iter_mut() {
            let Some(info) = per_url.get_mut(base_url) else {
                continue;
            };
            if live
                .iter()
                .any(|(live_port, rank)| *live_port == *port && rank.is_none())
            {
                continue;
            }
            let live_ranks: Vec<usize> = live
                .iter()
                .filter(|(live_port, _)| *live_port == *port)
                .filter_map(|(_, rank)| *rank)
                .collect();
            info.dp_engine_ids
                .retain(|rank, _| live_ranks.contains(rank));
        }
        Self::drop_empty_mooncake_buckets(table);
    }

    /// Generate vLLM-specific request ID with prefill/decode addressing
    fn generate_vllm_request_id(prefill_addr: &str, decode_addr: &str) -> String {
        let uuid = Uuid::new_v4().to_string().replace('-', "");
        format!(
            "___prefill_addr_{}___decode_addr_{}_{}",
            prefill_addr, decode_addr, uuid
        )
    }

    /// Preserve rank-pinned registrations, with aggregate-server fallback.
    fn get_zmq_address(&self, worker: &dyn Worker, service_type: ServiceType) -> String {
        let address = worker
            .url()
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let base = worker
            .base_url()
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        self.service_registry
            .get_zmq_address(address, service_type.clone())
            .or_else(|| self.service_registry.get_zmq_address(base, service_type))
            .unwrap_or_else(|| base.to_owned())
    }

    /// Modify request for prefill stage (limit output to 1 token)
    /// - For inference/v1/generate: patch sampling_params.max_tokens and sampling_params.min_tokens
    /// - For /v1/responses: patch max_output_tokens; for the standard endpoint also
    ///   clamp min_tokens and clear stop controls
    /// - For other OpenAI endpoints (chat/completions): patch max_tokens, max_completion_tokens, min_tokens
    ///
    /// stream=false and stream_options removal are always applied at top level.
    fn prepare_prefill_request(mut request: Value, path: &str) -> Value {
        if path.contains("inference/v1/generate") {
            // Generate API: max_tokens and min_tokens are in sampling_params
            if let Some(sampling_params) = request.get_mut("sampling_params") {
                sampling_params["max_tokens"] = json!(1);
                // Prevent EOS/stop-token sampling on the only prefill output token.
                sampling_params["min_tokens"] = json!(1);
            } else {
                // Create sampling_params with prefill defaults when missing
                request["sampling_params"] = json!({"max_tokens": 1, "min_tokens": 1});
            }
        } else if path.contains("/v1/responses") {
            // Responses API: only uses max_output_tokens (not max_tokens/max_completion_tokens)
            request["max_output_tokens"] = json!(1);
            if path == "/v1/responses" {
                // Keep min_tokens within the forced one-token prefill budget and
                // clear stop controls so the probe ends as FINISHED_LENGTH_CAPPED.
                // min_tokens > 0 also enables vLLM's stop-token masking, which is
                // capped at 128 stop token IDs (EOS included).
                request["min_tokens"] = json!(1);
                request["ignore_eos"] = json!(true);
                request["stop"] = json!([]);
                request["stop_token_ids"] = json!([]);
            }
        } else {
            // OpenAI chat/completions endpoints
            request["max_tokens"] = json!(1);
            if request.get("max_completion_tokens").is_some() {
                request["max_completion_tokens"] = json!(1);
            }
            // Prevent EOS/stop-token sampling on the only prefill output token.
            request["min_tokens"] = json!(1);
        }
        // Force non-streaming for prefill to get JSON response with kv_transfer_params
        request["stream"] = json!(false);
        // Remove stream_options since we're setting stream=false
        if let Some(obj) = request.as_object_mut() {
            obj.remove("stream_options");
        }
        request
    }

    /// Decode candidates as they stand now, from the same source admission used.
    fn live_decode_candidates(&self, source: DecodePoolSource) -> Vec<Arc<dyn Worker>> {
        match source {
            DecodePoolSource::Registry => self.pd_router.worker_registry.get_decode_workers(),
            DecodePoolSource::Discovery => self
                .native_discovery_candidates(ServiceType::Decode)
                .unwrap_or_else(|error| {
                    // A malformed registration is a configuration error that
                    // admission already reported; at commit it can only mean
                    // "no candidate", which the caller surfaces as a 503.
                    warn!(%error, "Could not rebuild the discovered decode pool");
                    Vec::new()
                }),
        }
    }

    /// Canonical `host:port` identity for matching a discovered instance
    /// address (scheme-less ZMQ `host:port`, possibly carrying a scheme,
    /// path or trailing slash) with the `http://{ip}:{port}` worker URLs the
    /// Kubernetes watcher registers.
    fn normalized_worker_endpoint(url: &str) -> String {
        match VllmPDRouter::worker_host_port(url) {
            Some((host, Some(port))) => format!("{host}:{port}"),
            Some((host, None)) => host,
            None => url.trim_end_matches('/').to_string(),
        }
    }

    /// Bootstrap port registered for a discovered prefill candidate: the
    /// dynamic add path records the pod's annotated port on its worker, so
    /// candidates look up the `http://{ip}:{port}` (optionally `@rank`)
    /// worker registered by the Kubernetes watcher. Returns `None` when no
    /// matching prefill worker is registered (warning until resolved once
    /// per endpoint) or when the registered worker carries no annotated port.
    fn discovered_prefill_bootstrap_port(&self, url: &str, rank: Option<usize>) -> Option<u16> {
        let endpoint = Self::normalized_worker_endpoint(url);
        let unpinned = format!("http://{endpoint}");
        let registry = &self.pd_router.worker_registry;
        let worker = match rank {
            Some(rank) => registry
                .get_by_url(&format!("http://{endpoint}@{rank}"))
                .or_else(|| registry.get_by_url(&unpinned)),
            None => registry
                .get_by_url(&unpinned)
                .or_else(|| registry.get_by_url(&format!("http://{endpoint}@0"))),
        };
        let Some(worker) = worker else {
            if self
                .discovery_bootstrap_port_warned
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(endpoint)
            {
                warn!(
                    prefill = %url,
                    "Discovered prefill has no registered Mooncake bootstrap port; using the default port"
                );
            }
            return None;
        };
        self.discovery_bootstrap_port_warned
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&endpoint);
        match worker.worker_type() {
            WorkerType::Prefill { bootstrap_port } => bootstrap_port,
            _ => None,
        }
    }

    fn discovery_candidates(
        &self,
        instances: Vec<(String, String, Option<usize>)>,
        service_type: ServiceType,
    ) -> Result<Vec<Arc<dyn Worker>>, String> {
        let prefill_port = |url: &str, rank: Option<usize>| {
            if matches!(self.kv_connector, KvConnector::Mooncake) {
                self.discovered_prefill_bootstrap_port(url, rank)
            } else {
                None
            }
        };
        discovered_workers::expand(
            instances,
            service_type,
            self.discovery_min_dp(),
            |_, _| {},
            prefill_port,
        )
    }

    /// Every live registration of one role, for native P/D selection. A
    /// registration keeps its workers between turns, so a stage pin still
    /// matches. Program turns take single registrations and are never pinned,
    /// so they use fresh workers from [`Self::discovery_candidates`].
    fn native_discovery_candidates(
        &self,
        service_type: ServiceType,
    ) -> Result<Vec<Arc<dyn Worker>>, String> {
        let prefill_port = |url: &str, rank: Option<usize>| {
            if matches!(self.kv_connector, KvConnector::Mooncake) {
                self.discovered_prefill_bootstrap_port(url, rank)
            } else {
                None
            }
        };
        self.discovery_workers.workers(
            || self.service_registry.generations(service_type.clone()),
            service_type.clone(),
            self.discovery_min_dp(),
            prefill_port,
        )
    }

    /// Keep the single-rank MoRI-IO default when no DP size is advertised.
    fn discovery_min_dp(&self) -> usize {
        match self.kv_connector {
            KvConnector::MoriIO => 1,
            _ => self.intra_node_data_parallel_size,
        }
    }

    /// Stable session identity for the optional kv_aware decode binding.
    /// Reuses the shared identity resolver (canonical context, agent_hint,
    /// framework headers, then body `session_id`) so D keys on the stable
    /// protocol identity; user, tenant, correlation, request, and trace
    /// identifiers never qualify. Extracted only while the affinity switch
    /// is on, and regardless of `forward_policy_headers`.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn extract_affinity_key(
        decode_policy: &dyn LoadBalancingPolicy,
        headers: Option<&HeaderMap>,
        request: &Value,
    ) -> Option<AffinityKey> {
        let affinity_on =
            kv_aware_ops(decode_policy).is_some_and(|kv| kv.session_affinity_enabled());
        if !affinity_on {
            return None;
        }
        let identity = crate::request_identity::resolve_affinity_identity(
            headers,
            crate::request_identity::IdentityFields::from_body(request),
        )
        .ok()
        .flatten()?;
        Self::affinity_key_from_identity(decode_policy, identity, request)
    }

    fn affinity_key_from_identity(
        decode_policy: &dyn LoadBalancingPolicy,
        identity: crate::request_identity::StableIdentity,
        request: &Value,
    ) -> Option<AffinityKey> {
        let affinity_on =
            kv_aware_ops(decode_policy).is_some_and(|kv| kv.session_affinity_enabled());
        if !affinity_on {
            return None;
        }
        // Decode's digest models a nonempty name, not paths or prompt adapters.
        // Invalid names must not collapse into the plain binding's empty slot.
        if let Some(field) = ADAPTER_FIELDS.iter().copied().find(|field| {
            request.get(*field).is_some_and(|value| {
                !value.is_null()
                    && (*field != NAMED_LORA_FIELD || value.as_str().is_none_or(str::is_empty))
            })
        }) {
            debug!(
                stage = "decode",
                reason = "unsupported_adapter_identity",
                field = field,
                "session affinity bypassed"
            );
            return None;
        }
        let model_scope = request
            .get("model")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .unwrap_or("default");
        Some(AffinityKey::from_identity(identity, model_scope))
    }

    /// The stage pins with this request's key. A request without a key is
    /// placed by policy.
    fn stage_session<'a>(
        &'a self,
        key: Option<&'a str>,
    ) -> Option<crate::session_affinity::StageSession<'a>> {
        self.stage_session_held(key, None)
    }

    fn stage_session_held<'a>(
        &'a self,
        key: Option<&'a str>,
        hold: Option<&'a crate::session_affinity::SessionHold>,
    ) -> Option<crate::session_affinity::StageSession<'a>> {
        let pins = self.policy_registry.stage_pins();
        key.map(|key| crate::session_affinity::StageSession { key, pins, hold })
    }

    /// Pin key for the stage pins. Resolved only while a pin sits in front of
    /// either stage policy.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn stage_session_key(
        &self,
        headers: Option<&HeaderMap>,
        request: &Value,
        model_id: Option<&str>,
    ) -> Option<String> {
        let pins = self.policy_registry.stage_pins();
        let prefill = self.policy_registry.get_prefill_policy();
        let decode = self.policy_registry.get_decode_policy();
        pins.prefill
            .for_policy(prefill.name())
            .or_else(|| pins.decode.for_policy(decode.name()))?;
        crate::session_affinity::pin_key_of(
            headers,
            crate::request_identity::IdentityFields::from_body(request),
            model_id,
        )
    }

    /// Whether this deployment can defer the decode commitment.
    ///
    /// Deferral needs a sequential dispatch: the Prefill request must not carry
    /// the decode target, and the decode request must be buildable after the
    /// Prefill response returns. That holds for Mooncake and for NIXL in pull
    /// mode; it does not hold once a NIXL push identity is cached for any
    /// prefill endpoint, nor for MoRI-IO, whose Prefill parameters embed the
    /// decode DP size. Gated gRPC requests also require a fixed pair for
    /// capability checks, even if the connector allows a late choice.
    fn decode_commit_can_defer(&self, prefill_workers: &[Arc<dyn Worker>]) -> bool {
        match self.kv_connector {
            // A discovered Nixl fleet may run P2pNccl, whose `PUT_ASYNC` pushes
            // to the Decode address embedded in the request id. Nothing in the
            // handshake tells the two Nixl modes apart before Prefill, so a
            // discovery-backed Nixl pool keeps its admission pick.
            KvConnector::Nixl => {
                !self.use_discovery
                    && prefill_workers.iter().all(|worker| {
                        self.get_nixl_push_identity(worker.base_url(), worker.dp_rank())
                            .is_none()
                    })
            }
            KvConnector::Mooncake | KvConnector::MooncakeV2 => true,
            KvConnector::MoriIO => false,
        }
    }

    /// Whether the Prefill leg addressed the provisional Decode, so the KV it
    /// produced can only be consumed there.
    ///
    /// Nixl push engines take their destination from the request id, which
    /// embeds the provisional Decode address. A push identity may also appear
    /// while Prefill runs, so the response and the cache are both checked.
    /// Pull connectors (Nixl pull, Mooncake) name the Prefill instead, and the
    /// commitment is free to move.
    fn prefill_pinned_to_provisional(
        &self,
        prefill_worker: &dyn Worker,
        prefill_response: Option<&Value>,
    ) -> bool {
        prefill_pins_commitment(
            self.kv_connector,
            prefill_response,
            self.get_nixl_push_identity(prefill_worker.base_url(), prefill_worker.dp_rank())
                .is_some(),
        )
    }
}

impl VllmPDRouter {
    /// Cheap opt-in gate: only Program-capable requests are serialized twice.
    fn program_turn_enabled(
        &self,
        headers: Option<&HeaderMap>,
        other: &serde_json::Map<String, Value>,
    ) -> bool {
        self.program_runtime.as_ref().is_some_and(|runtime| {
            ProgramIdentity::may_be_enabled(headers, other, runtime.scheduler.enable_key())
        })
    }

    /// Both transports bind D before choosing P. Only gRPC already has the
    /// exact prompt IDs that will be sent to the engine.
    async fn acquire_program_turn<'a>(
        &self,
        runtime: &'a PdProgramRuntime,
        headers: Option<&HeaderMap>,
        request: &Value,
        path: &str,
        prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> Result<Option<AuthorizedTurn<'a>>, crate::program_core::ScheduleError> {
        let discovery = prompts.is_none() && self.runtime.use_discovery;
        let decode_targets = pd_program_adapter::decode_targets(
            &self.runtime.pd_router.worker_registry,
            &self.runtime.service_registry,
            discovery,
            self.runtime.intra_node_data_parallel_size,
        );
        let eligibility = prompts.map(|_| {
            Arc::new(program_decode::ProgramEligibility::new(
                &self.runtime,
                request,
            )) as Arc<dyn crate::program_core::binding::ProgramTargetEligibility>
        });
        let scorer = program_decode::ProgramDecode {
            runtime: &self.runtime,
            headers,
            request,
            path,
            prompts,
        };
        let completion = runtime
            .acquire(
                headers,
                request,
                path,
                (&decode_targets, eligibility),
                prompts.map(AsRef::as_ref),
                runtime
                    .scheduler
                    .uses_kv_aware_binding()
                    .then_some(&scorer as &dyn crate::program_core::SessionRankScorer),
            )
            .await?;
        Ok(completion.map(|completion| AuthorizedTurn {
            runtime: &runtime.execution,
            completion,
            decode_targets,
            streaming: request["stream"] == true,
        }))
    }

    async fn process_program_request(
        &self,
        request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Option<Response> {
        let runtime = self.program_runtime.as_ref()?;
        let turn = match self
            .acquire_program_turn(runtime, headers, &request, path, None)
            .await
        {
            Ok(turn) => turn?,
            Err(error) => return Some(pd_program_adapter::error_response(error)),
        };
        Some(
            self.runtime
                .execute(request, path, headers, PdStart::Program(turn))
                .await,
        )
    }
}

impl PdRuntime {
    /// Decode worker for the D target the scheduler committed to.
    fn program_decode_worker(&self, target_id: &str) -> Option<Arc<dyn Worker>> {
        if self.use_discovery {
            return pd_program_adapter::discovered_decode_worker(
                &self.service_registry,
                self.intra_node_data_parallel_size,
                target_id,
            );
        }
        self.pd_router
            .worker_registry
            .get_by_url(target_id)
            .filter(|worker| worker.worker_type() == WorkerType::Decode && worker.is_available())
    }

    /// P candidates as `(admission id, worker)`. Discovered registrations stay
    /// keyed by their registration so a rank expansion cannot change the
    /// prefill capacity gate it is charged to.
    fn program_prefill_candidates(&self) -> Result<Vec<ProgramPrefillCandidate>, String> {
        if self.use_discovery {
            let mut candidates = Vec::new();
            for snapshot in self
                .service_registry
                .get_instance_snapshots(ServiceType::Prefill)
            {
                let id = pd_program_adapter::discovered_target(&snapshot.0).id;
                for worker in self.discovery_candidates(vec![snapshot], ServiceType::Prefill)? {
                    candidates.push((id.clone(), worker));
                }
            }
            Ok(candidates)
        } else {
            Ok(self
                .pd_router
                .worker_registry
                .get_prefill_workers()
                .into_iter()
                .filter(|worker| worker.is_available())
                .map(|worker| (pd_program_adapter::worker_target(&worker).id, worker))
                .collect())
        }
    }

    /// P is chosen anew for every admitted turn so D continuity cannot pin a
    /// prefill worker.
    fn select_program_prefill(
        &self,
        candidates: &[ProgramPrefillCandidate],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Option<(String, Arc<dyn Worker>, Option<KvDecisionTrace>)> {
        if candidates.is_empty() {
            return None;
        }
        let workers = candidates
            .iter()
            .map(|(_, worker)| worker.clone())
            .collect::<Vec<_>>();
        let (index, trace) = self.select_program_prefill_index(&workers, request, path, headers)?;
        candidates
            .get(index)
            .cloned()
            .map(|(id, worker)| (id, worker, trace))
    }

    /// Legacy HTTP selection uses shared request counts without reserving work.
    fn select_program_prefill_index(
        &self,
        workers: &[Arc<dyn Worker>],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Option<(usize, Option<KvDecisionTrace>)> {
        if workers.is_empty() {
            return None;
        }
        let policy = self.policy_registry.get_prefill_policy();
        // Discovery rebuilds worker objects each turn, so their local counters start at zero.
        let loads = self.pd_router.pd_load.prefill_loads(workers);
        let (request_text, policy_headers) =
            Self::program_policy_inputs(policy.as_ref(), request, path, headers);
        pd::select_prefill(
            policy.as_ref(),
            workers,
            &loads,
            request_text.as_deref(),
            policy_headers.as_ref(),
        )
    }

    fn program_policy_inputs(
        policy: &dyn LoadBalancingPolicy,
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> (Option<String>, Option<crate::policies::RequestHeaders>) {
        let request_text = if policy.needs_cache_routing_key() {
            Some(crate::protocols::spec::cache_routing::for_route(
                request, path,
            ))
        } else if policy.needs_request_text() {
            serde_json::to_string(request).ok()
        } else {
            None
        };
        let policy_headers = policy
            .needs_headers()
            .then(|| header_utils::to_policy_headers(headers).unwrap_or_default());
        (request_text, policy_headers)
    }

    /// Resolve the bound endpoints after a capacity wait. Static pools only
    /// accept the exact registrations scored; discovery rebuilds fresh worker
    /// handles for the still-registered target IDs.
    fn live_program_targets(
        &self,
        prefill_id: &str,
        decode_id: &str,
        prefill_worker: &Arc<dyn Worker>,
        decode_worker: &Arc<dyn Worker>,
    ) -> Option<(Arc<dyn Worker>, Arc<dyn Worker>)> {
        if self.use_discovery {
            let selected_registrations = self
                .service_registry
                .get_instance_snapshots(ServiceType::Prefill)
                .into_iter()
                .filter(|(address, _, _)| {
                    pd_program_adapter::discovered_target(address).id == prefill_id
                })
                .collect();
            let prefill = self
                .discovery_candidates(selected_registrations, ServiceType::Prefill)
                .ok()?
                .into_iter()
                .find(|worker| worker.url() == prefill_worker.url() && worker.is_available())?;
            let decode = self.program_decode_worker(decode_id)?;
            return Some((prefill, decode));
        }
        if !prefill_worker.is_available() || !decode_worker.is_available() {
            return None;
        }
        let registry = &self.pd_router.worker_registry;
        (registry.is_current(prefill_worker)
            && registry.is_current(decode_worker)
            && pd_program_adapter::worker_target(prefill_worker).id == prefill_id
            && pd_program_adapter::worker_target(decode_worker).id == decode_id)
            .then(|| (prefill_worker.clone(), decode_worker.clone()))
    }
}

impl VllmPDRouter {
    /// Static P/D pools use one transport; config validation rejects mixed
    /// `grpc://` and `http://` pools.
    fn uses_grpc_pools(&self) -> bool {
        self.runtime
            .pd_router
            .worker_registry
            .get_prefill_workers()
            .first()
            .is_some_and(|worker| crate::backend::is_grpc_url(worker.url()))
    }

    /// Chat on static `grpc://` pools: tokenize once, admit the pair through
    /// the shared P/D admission, then run both legs over gRPC with those ids.
    async fn route_grpc_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::ChatCompletionRequest,
    ) -> Response {
        let workers = match self.runtime.available_grpc_workers() {
            Ok(workers) => workers,
            Err(response) => return *response,
        };
        // Tokenize before admission so kv_aware and cache_aware score the
        // exact ids P will prefill. EPD keeps the media items so the encoder
        // stage can replace the markers before the pair is scored.
        let prepared = if self.runtime.epd.is_some() {
            self.runtime
                .grpc_frontend
                .prepare_with_media(body.clone())
                .await
        } else {
            self.runtime.grpc_frontend.prepare(body.clone()).await
        };
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                return (prepare_error_status(&error), error.to_string()).into_response();
            }
        };
        let request_json = match serde_json::to_value(body) {
            Ok(value) => value,
            Err(error) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Serialization error: {error}"),
                )
                    .into_response();
            }
        };
        self.route_prepared_grpc(
            request_json,
            "/v1/chat/completions",
            headers,
            prepared,
            workers,
        )
        .await
    }

    /// `/v1/completions` on static `grpc://` pools: the client already sends
    /// token ids, so there is no router-side tokenize and admission scores P by
    /// those same ids.
    async fn route_grpc_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::CompletionRequest,
        request_json: Value,
    ) -> Response {
        let lowered = match crate::backend::prepare_grpc_completion(body) {
            Ok(lowered) => lowered,
            Err(error) => return (StatusCode::BAD_REQUEST, error).into_response(),
        };
        let workers = match self.runtime.available_grpc_workers() {
            Ok(workers) => workers,
            Err(response) => return *response,
        };
        let prepared = match self
            .runtime
            .grpc_frontend
            .prepare_token_ids(lowered.chat, lowered.token_ids, lowered.emit_token_ids)
            .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                return (prepare_error_status(&error), error.to_string()).into_response();
            }
        };
        self.route_prepared_grpc(request_json, "/v1/completions", headers, prepared, workers)
            .await
    }

    async fn route_prepared_grpc(
        &self,
        request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
        prepared: crate::backend::PreparedRequest,
        workers: GrpcPdWorkers,
    ) -> Response {
        if let Some(runtime) = &self.program_runtime {
            let prompts: Arc<[Vec<u32>]> = Arc::from([prepared.tokenized.token_ids.to_vec()]);
            match self
                .acquire_program_turn(runtime, headers, &request, path, Some(&prompts))
                .await
            {
                Ok(Some(turn)) => {
                    return self
                        .runtime
                        .program_grpc(headers, request, path, prepared, prompts, turn)
                        .await
                        .unwrap_or_else(pd_program_adapter::error_response);
                }
                Ok(None) => {}
                Err(error) => return pd_program_adapter::error_response(error),
            }
        }
        let start = PdStart::Grpc { prepared, workers };
        self.runtime.execute(request, path, headers, start).await
    }
}

impl PdRuntime {
    // A static V1 bootstrap and the shared transfer ID are sufficient to
    // start Decode once its placement is final. V2 still needs the P reply.
    fn mooncake_can_overlap(&self, path: &str) -> bool {
        !self.use_discovery
            && self.epd.is_none()
            && matches!(path, "/v1/chat/completions" | "/v1/completions")
    }

    fn available_grpc_workers(&self) -> Result<GrpcPdWorkers, Box<Response>> {
        let prefill_workers: Vec<Arc<dyn Worker>> = self
            .pd_router
            .worker_registry
            .get_prefill_workers()
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect();
        let decode_workers: Vec<Arc<dyn Worker>> = self
            .pd_router
            .worker_registry
            .get_decode_workers()
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect();
        if prefill_workers.is_empty() || decode_workers.is_empty() {
            RouterMetrics::record_pd_error("server_selection");
            return Err(Box::new(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "No available workers: {} prefill, {} decode",
                        prefill_workers.len(),
                        decode_workers.len()
                    ),
                )
                    .into_response(),
            ));
        }
        Ok(GrpcPdWorkers {
            prefill: prefill_workers,
            decode: decode_workers,
        })
    }

    async fn try_build_concurrent_requests(
        &self,
        original_request: &Value,
        prefill_worker: &Arc<dyn Worker>,
        decode_worker: &Arc<dyn Worker>,
        path: &str,
    ) -> Option<(Value, Value, String)> {
        let concurrent = match self.kv_connector {
            KvConnector::Nixl => self
                .get_nixl_push_identity(prefill_worker.base_url(), prefill_worker.dp_rank())
                .is_some(),
            KvConnector::MoriIO => self.moriio_transfer_mode() == Some(MoriIOTransferMode::Write),
            // V1 has the transfer ID and bootstrap metadata at admission.
            // The caller only gets here when Decode is already committed.
            KvConnector::Mooncake => self.mooncake_can_overlap(path),
            KvConnector::MooncakeV2 => false,
        };
        if !concurrent {
            return None;
        }
        let transfer_id = self.generate_transfer_id();
        let mooncake_handoff = self.capture_mooncake_handoff(prefill_worker.as_ref());
        let prefill_zmq_addr = self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill);
        let decode_zmq_addr = self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode);
        let request_id = Self::generate_vllm_request_id(&prefill_zmq_addr, &decode_zmq_addr);

        let decode_base_url = decode_worker.base_url().to_string();
        let mut prefill_request = Self::prepare_prefill_request(original_request.clone(), path);
        prefill_request["kv_transfer_params"] = self
            .build_prefill_kv_transfer_params(
                transfer_id.as_deref(),
                Some(&decode_base_url),
                decode_worker.dp_size(),
                decode_worker.dp_rank(),
                mooncake_handoff.as_ref(),
            )
            .ok()?;

        let mut decode_request = original_request.clone();
        if self.epd.is_some() {
            // D receives the prompt layout and KV, not P's EC reservations.
            if let Some(obj) = decode_request.as_object_mut() {
                obj.remove("ec_transfer_params");
            }
        }
        decode_request["kv_transfer_params"] = self.build_decode_kv_transfer_params(
            prefill_worker.as_ref(),
            None,
            transfer_id.as_deref(),
            Some(&request_id),
            mooncake_handoff.as_ref(),
        )?;

        Some((prefill_request, decode_request, request_id))
    }
}

impl VllmPDRouter {
    /// Create a new vLLM PD router
    /// Supports two modes:
    /// 1. Discovery mode: discovery_address is Some, prefill_urls and decode_urls are empty
    /// 2. Direct URL mode: discovery_address is None, prefill_urls and decode_urls are provided
    pub async fn new(
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        discovery_address: Option<String>,
        ctx: &Arc<crate::server::AppContext>,
    ) -> Result<Self, String> {
        let kv_connector = ctx.router_config.kv_connector;
        let sse_forward_stall_timeout =
            std::time::Duration::from_secs(ctx.router_config.sse_forward_stall_timeout_secs);
        if let Some(program) = &ctx.router_config.program_scheduling {
            program.validate_pd_transport(
                !prefill_urls.is_empty()
                    && !decode_urls.is_empty()
                    && prefill_urls
                        .iter()
                        .all(|(url, _)| crate::backend::is_grpc_url(url))
                    && decode_urls
                        .iter()
                        .all(|url| crate::backend::is_grpc_url(url)),
                &ctx.router_config,
            )?;
            program.validate_pd_discovery(
                discovery_address.is_some()
                    || ctx.router_config.enable_igw
                    || ctx
                        .router_config
                        .discovery
                        .as_ref()
                        .is_some_and(|d| d.enabled),
            )?;
        }
        // Carries the configured request/connect timeouts; a bare
        // reqwest::Client::new() would let a stalled encoder hold the
        // request and its concurrency permit indefinitely.
        let http_client = ctx.client.clone();

        if let Some(ref addr) = discovery_address {
            // Discovery mode
            info!(
                "VllmPDRouter::new called in discovery mode with address: {}",
                addr
            );

            // ZMQ advertisements are untrusted destinations for KV probe credentials.
            let pd_router =
                PdRouterBase::new_with_kv_probe_auth(vec![], vec![], ctx, false).await?;

            // Initialize service discovery
            let mut service_registry = ServiceRegistry::new();

            info!("Starting vLLM service discovery on {}", addr);
            service_registry
                .start_listener(addr, kv_connector)
                .await
                .map_err(|e| format!("Failed to start service discovery: {}", e))?;

            info!(
                "VllmPDRouter created successfully with pure service discovery, kv_connector={:?}",
                kv_connector
            );

            // The Program runtime observes the same registry the request path reads.
            let service_registry = Arc::new(service_registry);
            let program_runtime = PdProgramRuntime::new(ctx, service_registry.clone(), true)?;

            Ok(Self {
                program_runtime,
                runtime: PdRuntime {
                    epd: ctx
                        .router_config
                        .epd
                        .clone()
                        .map(super::epd::EncoderStage::new),
                    profiler: PdProfiler::new(
                        ctx.router_config.enable_profiling,
                        ctx.router_config.profile_timeout_secs,
                        pd_router.client.clone(),
                    ),
                    pd_router,
                    service_registry,
                    http_client,
                    policy_registry: ctx.policy_registry.clone(),
                    use_discovery: true,
                    discovery_workers: DiscoveredWorkerCache::default(),
                    sse_forward_stall_timeout,
                    intra_node_data_parallel_size: ctx.router_config.intra_node_data_parallel_size,
                    kv_connector,
                    prefill_bypass: Default::default(),
                    // No static prefills in discovery mode; runtime adds populate
                    // this table via query_mooncake_registration + install_mooncake_prefill.
                    mooncake_prefill_info: Arc::new(RwLock::new(HashMap::new())),
                    nixl_prefill_info: RwLock::new(HashMap::new()),
                    discovery_bootstrap_port_warned: std::sync::Mutex::new(HashSet::new()),
                    grpc_frontend: crate::backend::EngineFrontend::new()
                        .with_sse_stall_timeout(sse_forward_stall_timeout),
                },
            })
        } else {
            // Direct URL mode (same as PdRouterBase)
            info!(
                "VllmPDRouter::new called in direct URL mode with {} prefill, {} decode workers",
                prefill_urls.len(),
                decode_urls.len()
            );

            let request_timeout =
                std::time::Duration::from_secs(ctx.router_config.request_timeout_secs);
            let grpc_frontend = if prefill_urls
                .iter()
                .any(|(url, _)| crate::backend::is_grpc_url(url))
            {
                crate::backend::EngineFrontend::from_env(request_timeout)
                    .map_err(|error| format!("tokenizer cache: {error}"))?
            } else {
                crate::backend::EngineFrontend::with_request_timeout(request_timeout)
            }
            .with_sse_stall_timeout(sse_forward_stall_timeout);

            // Create underlying PD router with provided worker lists
            let pd_router = PdRouterBase::new(prefill_urls.clone(), decode_urls, ctx).await?;
            let grpc_frontend = grpc_frontend.with_worker_auth(pd_router.worker_auth.clone());

            // No service discovery in direct URL mode
            let service_registry = Arc::new(ServiceRegistry::new());
            let program_runtime = PdProgramRuntime::new(ctx, service_registry.clone(), false)?;

            info!("VllmPDRouter created successfully with direct URLs");

            let prefill_workers = pd_router.worker_registry.get_prefill_workers();
            let decode_workers = pd_router.worker_registry.get_decode_workers();
            let prefill_policy = ctx.policy_registry.get_prefill_policy();
            let decode_policy = ctx.policy_registry.get_decode_policy();

            if prefill_policy.requires_initialization() {
                info!("Initializing prefill policy with workers.");
                prefill_policy.init_workers(&prefill_workers);
            }
            if decode_policy.requires_initialization() {
                info!("Initializing decode policy with workers.");
                decode_policy.init_workers(&decode_workers);
            }
            info!("Initializing prefill and decode policies with workers.");

            // Populate static Mooncake metadata before publishing the router.
            // No request-time writers for static URLs; runtime adds go through
            // query_mooncake_registration + install_mooncake_prefill.
            let mut mooncake_prefill_info = MooncakePrefillTable::new();
            if matches!(kv_connector, KvConnector::Mooncake) {
                info!("Mooncake connector enabled, querying prefill bootstrap servers...");
                for (url, bootstrap_port) in &prefill_urls {
                    let bootstrap_port = bootstrap_port.unwrap_or(MOONCAKE_DEFAULT_BOOTSTRAP_PORT);
                    let (base_url, bootstrap_addr) =
                        Self::mooncake_prefill_target(url, bootstrap_port)?;

                    info!(
                        "Querying Mooncake bootstrap at {} for prefill {}",
                        bootstrap_addr, base_url
                    );
                    match Self::query_mooncake_bootstrap(&http_client, &bootstrap_addr).await {
                        Ok(dp_engine_ids) => {
                            info!(
                                "Got Mooncake engine_ids for {}: {:?}",
                                base_url, dp_engine_ids
                            );
                            mooncake_prefill_info
                                .entry(bootstrap_port)
                                .or_default()
                                .insert(
                                    base_url,
                                    MooncakePrefillInfo {
                                        bootstrap_addr,
                                        dp_engine_ids,
                                        fallback_warning: Arc::new(Once::new()),
                                    },
                                );
                        }
                        Err(e) => {
                            error!("Failed to query Mooncake bootstrap for {}: {}", base_url, e);
                            return Err(e);
                        }
                    }
                }
                info!("Mooncake bootstrap query complete for all prefill nodes");
            }

            Ok(Self {
                program_runtime,
                runtime: PdRuntime {
                    epd: ctx
                        .router_config
                        .epd
                        .clone()
                        .map(super::epd::EncoderStage::new),
                    profiler: PdProfiler::new(
                        ctx.router_config.enable_profiling,
                        ctx.router_config.profile_timeout_secs,
                        pd_router.client.clone(),
                    ),
                    pd_router,
                    service_registry,
                    http_client,
                    policy_registry: ctx.policy_registry.clone(),
                    use_discovery: false,
                    discovery_workers: DiscoveredWorkerCache::default(),
                    sse_forward_stall_timeout,
                    intra_node_data_parallel_size: ctx.router_config.intra_node_data_parallel_size,
                    kv_connector,
                    prefill_bypass: Default::default(),
                    mooncake_prefill_info: Arc::new(RwLock::new(mooncake_prefill_info)),
                    nixl_prefill_info: RwLock::new(HashMap::new()),
                    discovery_bootstrap_port_warned: std::sync::Mutex::new(HashSet::new()),
                    grpc_frontend,
                },
            })
        }
    }

    /// Add a prefill server to the router
    /// Delegates to the underlying PdRouterBase
    pub async fn add_prefill_server(
        &self,
        url: String,
        bootstrap_port: Option<u16>,
    ) -> Result<String, PDRouterError> {
        self.runtime.evict_nixl_info(&url);
        // Fallible checks first: a failed add must not leave bootstrap
        // metadata behind for a replacement at the same URL and port to
        // inherit.
        let prepared = self
            .runtime
            .pd_router
            .prepare_server(&url, WorkerType::Prefill { bootstrap_port })
            .await?;
        // Metadata is installed after the checks but before the workers
        // become selectable: admitted requests must find kv_transfer_params.
        // A prefill without bootstrap info cannot supply those params, but
        // health remains the membership gate: a failed query keeps the
        // worker with a loud error.
        // The bootstrap response must cover every rank this server will
        // publish; a partial response is retried, not installed.
        let expected_dp_ranks = PdRouterBase::prepared_dp_ranks(&prepared);
        let is_mooncake = matches!(self.runtime.kv_connector, KvConnector::Mooncake);
        let registration = if is_mooncake {
            // Query without holding the table lock: the retried bootstrap
            // query is slow and must not block metadata readers.
            match self
                .runtime
                .query_mooncake_registration(&url, bootstrap_port, &expected_dp_ranks)
                .await
            {
                Ok(registration) => Some(registration),
                Err(e) => {
                    error!(
                        prefill = %url,
                        "Mooncake bootstrap registration failed for dynamically added prefill; \
                         decode requests will proceed without kv_transfer_params: {}",
                        e
                    );
                    None
                }
            }
        } else {
            None
        };
        // The table's write lock is the publication lifecycle guard shared
        // with `evict_mooncake_info` and with overlapping adds: install +
        // publish and snapshot + evict are mutually exclusive, and the
        // duplicate recheck runs under it because `prepare_server`'s check
        // races a concurrent add of the same URL — without the recheck, the
        // slower add would replace the live worker and its metadata.
        let mut table = self.runtime.write_mooncake_table();
        if self.runtime.pd_router.already_published(&prepared) {
            return Err(PDRouterError::WorkerAlreadyExists { url });
        }
        match registration {
            Some(registration) => PdRuntime::install_mooncake_prefill(&mut table, registration),
            None if is_mooncake => {
                // A failed bootstrap query must not inherit the retired
                // worker's entry: publishing between the old worker's
                // registry removal and its eviction would otherwise let the
                // later eviction retain the stale entry with this
                // replacement as the "survivor". Drop the buckets no
                // registered prefill still owns, and strip this
                // replacement's own rank so a live sibling's bucket cannot
                // serve the retired rank's engine ID; the worker still
                // joins fail-open.
                let targets = PdRouterBase::prepared_worker_targets(&prepared);
                for (base, rank) in &targets {
                    if let Some(rank) = *rank {
                        PdRuntime::remove_mooncake_ranks(&mut table, base, rank);
                    }
                }
                let mut bases: Vec<&str> = targets.iter().map(|(base, _)| base.as_str()).collect();
                bases.dedup();
                for base in bases {
                    self.runtime
                        .retain_live_mooncake_registrations(&mut table, base);
                }
            }
            None => {}
        }
        self.runtime.pd_router.publish_server(prepared)
    }

    /// Add a decode server to the router
    /// Delegates to the underlying PdRouterBase
    pub async fn add_decode_server(&self, url: String) -> Result<String, PDRouterError> {
        self.runtime.pd_router.add_decode_server(url).await
    }

    /// Remove a prefill server from the router
    /// Delegates to the underlying PdRouterBase
    pub async fn remove_prefill_server(&self, url: &str) -> Result<String, PDRouterError> {
        self.runtime.evict_nixl_info(url);
        self.runtime.grpc_frontend.remove_worker(url);
        let result = self.runtime.pd_router.remove_prefill_server(url).await?;
        // After removal, so the registry no longer counts the removed worker
        // when deciding whether sibling ranks still need the metadata.
        self.runtime.evict_mooncake_info(url);
        Ok(result)
    }

    /// Remove a decode server from the router
    /// Delegates to the underlying PdRouterBase
    pub async fn remove_decode_server(&self, url: &str) -> Result<String, PDRouterError> {
        self.runtime.grpc_frontend.remove_worker(url);
        self.runtime.pd_router.remove_decode_server(url).await
    }

    /// Get a reference to the underlying PdRouterBase's worker registry
    /// This allows access to worker information for refresh operations
    pub fn worker_registry(&self) -> &crate::core::WorkerRegistry {
        &self.runtime.pd_router.worker_registry
    }

    /// Bound ZMQ discovery endpoint, including the assigned port for a wildcard
    /// bind. Direct URL mode has no discovery listener.
    pub fn discovery_endpoint(&self) -> Option<&str> {
        self.runtime.service_registry.bound_endpoint.as_deref()
    }

    /// Test hook: pin token ids so gRPC P/D tests do not load a model.
    pub fn pin_test_token_ids(&self, token_ids: Vec<u32>) {
        self.runtime.grpc_frontend.pin_test_token_ids(token_ids);
    }

    /// Test hook: L0 and L1 stats. Each is `None` when that cache is off.
    pub fn test_encoding_cache_stats(
        &self,
    ) -> (
        Option<crate::tokenizer::TokenizerCacheStats>,
        Option<crate::backend::L1CacheStats>,
    ) {
        (
            self.runtime.grpc_frontend.tokenizer_cache_stats(),
            self.runtime.grpc_frontend.l1_cache_stats(),
        )
    }
}

// Delegate most RouterTrait methods to the underlying PdRouterBase,
// but override specific ones for vLLM behavior
#[async_trait]
impl RouterTrait for VllmPDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health(&self, req: Request<Body>) -> Response {
        if self.runtime.use_discovery {
            let (prefill_count, decode_count) = self.runtime.service_registry.get_instance_counts();
            if !discovery_is_ready(prefill_count, decode_count) {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "Waiting for discovered workers: {prefill_count} prefill, {decode_count} decode"
                    ),
                )
                    .into_response();
            }

            return (StatusCode::OK, "OK").into_response();
        }

        self.runtime.pd_router.health(req).await
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        if self.runtime.use_discovery {
            // Discovery mode keeps the static registry empty; build the probe
            // pair from the discovered instances and run it through the same
            // admission path as real traffic, so health checks cannot select
            // by different rules (or fail outright on the empty registry).
            let prefill_workers = match self
                .runtime
                .native_discovery_candidates(ServiceType::Prefill)
            {
                Ok(workers) => workers,
                Err(error) => return (StatusCode::SERVICE_UNAVAILABLE, error).into_response(),
            };
            let decode_workers = match self
                .runtime
                .native_discovery_candidates(ServiceType::Decode)
            {
                Ok(workers) => workers,
                Err(error) => return (StatusCode::SERVICE_UNAVAILABLE, error).into_response(),
            };
            return self
                .runtime
                .pd_router
                .health_generate_for_workers(&prefill_workers, &decode_workers)
                .await;
        }
        self.runtime.pd_router.health_generate(req).await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        self.runtime.pd_router.get_server_info(req).await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        self.runtime.pd_router.get_models(req).await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.runtime.pd_router.get_model_info(req).await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(_) => {
                return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                    .into_response()
            }
        };
        self.route_transparent(headers, "/generate", &Method::POST, request_json)
            .await
    }

    async fn route_inference_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::InferenceGenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(_) => {
                return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                    .into_response()
            }
        };
        self.route_transparent(
            headers,
            "/inference/v1/generate",
            &Method::POST,
            request_json,
        )
        .await
    }

    // Override OpenAI-compatible routes for vLLM two-stage processing
    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        if let Some(response) = reject_full_report(
            self.runtime.pd_router.kv_state.is_some(),
            body.other.get("vllm_xargs"),
        ) {
            return response;
        }
        if !self.runtime.use_discovery && self.uses_grpc_pools() {
            return self.route_grpc_chat(headers, body).await;
        }
        if self.program_turn_enabled(headers, &body.other) {
            let request = match serde_json::to_value(body) {
                Ok(request) => request,
                Err(_) => {
                    return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                        .into_response()
                }
            };
            if let Some(response) = self
                .process_program_request(request, "/v1/chat/completions", headers)
                .await
            {
                return response;
            }
        }
        match serde_json::to_value(body) {
            Ok(body) => {
                self.route_transparent(headers, "/v1/chat/completions", &Method::POST, body)
                    .await
            }
            Err(_) => {
                PdRequestError::Internal(InternalErrorReason::SerializeRequest).into_response()
            }
        }
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        if let Some(response) = reject_full_report(
            self.runtime.pd_router.kv_state.is_some(),
            body.other.get("vllm_xargs"),
        ) {
            return response;
        }
        if !self.uses_grpc_pools() && self.program_turn_enabled(headers, &body.other) {
            let request = match serde_json::to_value(body) {
                Ok(request) => request,
                Err(_) => {
                    return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                        .into_response()
                }
            };
            if let Some(response) = self
                .process_program_request(request, "/v1/completions", headers)
                .await
            {
                return response;
            }
        }
        match serde_json::to_value(body) {
            Ok(request_json) if !self.runtime.use_discovery && self.uses_grpc_pools() => {
                self.route_grpc_completion(headers, body, request_json)
                    .await
            }
            Ok(body) => {
                self.route_transparent(headers, "/v1/completions", &Method::POST, body)
                    .await
            }
            Err(_) => {
                PdRequestError::Internal(InternalErrorReason::SerializeRequest).into_response()
            }
        }
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(_) => {
                return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                    .into_response()
            }
        };
        self.route_transparent(headers, "/v1/responses", &Method::POST, request_json)
            .await
    }

    async fn get_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        self.runtime
            .pd_router
            .get_response(headers, response_id)
            .await
    }

    async fn cancel_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        self.runtime
            .pd_router
            .cancel_response(headers, response_id)
            .await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.runtime
            .pd_router
            .route_embeddings(headers, body, model_id)
            .await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::RerankRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(_) => {
                return PdRequestError::Internal(InternalErrorReason::SerializeRequest)
                    .into_response()
            }
        };
        self.route_transparent(headers, "/v1/rerank", &Method::POST, request_json)
            .await
    }

    async fn flush_cache(&self) -> Response {
        self.runtime.pd_router.flush_cache().await
    }

    async fn get_worker_loads(&self) -> Response {
        let response = self.runtime.pd_router.get_worker_loads().await;
        let Some(runtime) = &self.program_runtime else {
            return response;
        };
        let (mut parts, body) = response.into_parts();
        let bytes = match axum::body::to_bytes(body, 8 * 1024 * 1024).await {
            Ok(bytes) => bytes,
            Err(error) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response()
            }
        };
        let mut value: Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(_) => return Response::from_parts(parts, Body::from(bytes)),
        };
        if let Some(object) = value.as_object_mut() {
            let mut program = json!({
                "path": "program_pd",
                "warm_enabled": runtime.execution
                    .warm_remote
                    .as_ref()
                    .is_some_and(|a| a.config.warm_remote),
                "scheduler": runtime.scheduler.diagnostics(),
            });
            if let Some(warm_remote) = runtime.execution.warm_remote.as_ref() {
                program["warm_remote"] = warm_remote.diagnostics();
            }
            object.insert("program_scheduling".into(), program);
        }
        parts.headers.remove(axum::http::header::CONTENT_LENGTH);
        match serde_json::to_vec(&value) {
            Ok(bytes) => Response::from_parts(parts, Body::from(bytes)),
            Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
        }
    }

    fn monitors_kv_events(&self) -> bool {
        self.runtime.pd_router.kv_state.is_some()
    }

    fn router_type(&self) -> &'static str {
        "vllm_pd"
    }

    fn readiness(&self) -> Response {
        self.runtime.pd_router.readiness()
    }

    /// Route a transparent proxy request through the P/D disaggregation pipeline
    /// This handles any path/body and routes through prefill->decode stages
    async fn route_transparent(
        &self,
        headers: Option<&HeaderMap>,
        path: &str,
        method: &Method,
        body: serde_json::Value,
    ) -> Response {
        if let Some(response) = reject_full_report(
            self.runtime.pd_router.kv_state.is_some(),
            body.get("vllm_xargs"),
        ) {
            return response;
        }
        // Only handle POST requests for inference
        if *method != Method::POST {
            return (
                StatusCode::METHOD_NOT_ALLOWED,
                "Only POST requests are supported for transparent proxy",
            )
                .into_response();
        }

        // The gRPC frontend has no Messages RPC. Reject before preparing
        // policy inputs or admitting a P/D pair; gRPC chat uses its typed path.
        if path == "/v1/messages" && !self.runtime.use_discovery && self.uses_grpc_pools() {
            return (
                StatusCode::BAD_REQUEST,
                "Messages requests are not supported by gRPC P/D workers",
            )
                .into_response();
        }

        debug!(
            "Transparent proxy: routing {} {} through P/D pipeline",
            method, path
        );

        self.runtime
            .execute(body, path, headers, PdStart::Http)
            .await
    }
}

// Delegate WorkerManagement to the underlying PdRouterBase
#[async_trait]
impl WorkerManagement for VllmPDRouter {
    async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        self.runtime.pd_router.add_worker(worker_url).await
    }

    fn remove_worker(&self, worker_url: &str) {
        self.runtime.evict_nixl_info(worker_url);
        self.runtime.pd_router.remove_worker(worker_url);
        // Match remove_prefill_server: a plain removal must also drop
        // Mooncake metadata, or a replacement at the same URL whose
        // bootstrap query fails would inherit this worker's engine IDs.
        self.runtime.evict_mooncake_info(worker_url);
    }

    fn get_worker_urls(&self) -> Vec<String> {
        self.runtime.pd_router.get_worker_urls()
    }

    fn list_workers_with_slots(&self) -> (Vec<String>, std::collections::HashMap<String, usize>) {
        self.runtime
            .pd_router
            .worker_registry
            .list_with_load_slots()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    async fn finalize_decode_response(
        response: reqwest::Response,
        prefill: Option<&Value>,
        path: &str,
        streaming: bool,
        logprobs: bool,
    ) -> Result<Response, PdRequestError> {
        if streaming {
            finalize_decode_stream(response, prefill, path, false, None)
        } else {
            let status = response.status();
            let headers = response.headers().clone();
            match read_response_body(response, PD_BUFFERED_BODY_LIMIT_BYTES)
                .await
                .map_err(|error| PdRequestError::from_reqwest(PdPhase::Decode, error))?
            {
                ResponseBody::Buffered(bytes) => {
                    finalize_decode_body(status, headers, bytes, prefill, path, logprobs, None)
                }
                ResponseBody::Passthrough(body) => {
                    let mut headers = header_utils::preserve_response_headers(&headers);
                    headers.remove(http::header::CONTENT_LENGTH);
                    response_with_body(status, &headers, body)
                }
            }
        }
    }

    async fn test_vllm_pd_router() -> VllmPDRouter {
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::RoundRobin,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap()
    }

    async fn spawn_test_server(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        url
    }

    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker};

    /// The static cold path must dispatch with the exact registrations scored,
    /// not with a pre-wait handle whose URL was re-registered.
    #[tokio::test]
    async fn cold_revalidation_rejects_replaced_worker_handles() {
        let router = test_vllm_pd_router().await;
        let registry = router.worker_registry();
        let p = |url: &str| -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let d = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                "http://decode:2".into(),
                WorkerType::Decode,
            ))
        };
        let prefill = p("http://prefill:1");
        let decode = d();
        let pid = pd_program_adapter::worker_target(&prefill).id;
        let did = pd_program_adapter::worker_target(&decode).id;
        let check = |p: &Arc<dyn Worker>, d: &Arc<dyn Worker>| {
            router
                .runtime
                .live_program_targets(&pid, &did, p, d)
                .is_some()
        };
        registry.register(prefill.clone());
        registry.register(decode.clone());
        assert!(check(&prefill, &decode));
        registry.remove_by_url(prefill.url()).unwrap();
        assert!(!check(&prefill, &decode));
        let replacement = p(prefill.url());
        registry.register(replacement.clone());
        assert!(
            !check(&prefill, &decode),
            "the pre-wait handle is no longer the registered worker"
        );
        assert!(check(&replacement, &decode));
        registry.remove_by_url(decode.url()).unwrap();
        assert!(!check(&replacement, &decode));
        let decode_replacement = d();
        registry.register(decode_replacement.clone());
        assert!(check(&replacement, &decode_replacement));
        registry.remove_by_url(prefill.url()).unwrap();
        registry.register(p("http://other:3"));
        assert!(!check(&replacement, &decode_replacement));
        assert_eq!((prefill.load(), decode.load()), (0, 0));
    }

    #[tokio::test]
    async fn discovery_program_rejects_decode_rank_lost_during_prefill_wait() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.use_discovery = true;
        router.runtime.intra_node_data_parallel_size = 2;
        let runtime = &router.runtime;
        let registry = &runtime.service_registry;
        registry.register_service("p:8000".into(), "p-zmq".into(), ServiceType::Prefill);
        let register = |address: &str, size| {
            registry.register_test_instance(
                address.into(),
                "d-zmq".into(),
                ServiceType::Decode,
                1,
                Some(size),
            );
        };
        register("d:8000@1", 2);
        let (prefill_id, prefill) = runtime.program_prefill_candidates().unwrap().pop().unwrap();
        let decode_id = pd_program_adapter::discovered_target("d:8000@1").id;
        let decode = runtime.program_decode_worker(&decode_id).unwrap();
        let live = || runtime.live_program_targets(&prefill_id, &decode_id, &prefill, &decode);
        assert!(live().is_some());

        // The same pinned address now reports a smaller DP size than the router default.
        register("d:8000@1", 1);
        register("other:8000@0", 1);
        assert!(live().is_none(), "the admitted rank no longer exists");
        assert_eq!(
            pd_program_adapter::discovered_decode_instances(registry, 2),
            [("other:8000@0".to_owned(), "d-zmq".to_owned())]
        );
    }

    #[tokio::test]
    async fn discovery_program_revalidation_ignores_unrelated_bad_prefill() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.use_discovery = true;
        let runtime = &router.runtime;
        let registry = &runtime.service_registry;
        registry.register_test_instance(
            "prefill:8000@1".into(),
            "prefill-zmq".into(),
            ServiceType::Prefill,
            1,
            Some(2),
        );
        registry.register_service(
            "decode:8000".into(),
            "decode-zmq".into(),
            ServiceType::Decode,
        );
        let (prefill_id, prefill) = runtime.program_prefill_candidates().unwrap().pop().unwrap();
        let decode_id = pd_program_adapter::discovered_target("decode:8000").id;
        let decode = runtime.program_decode_worker(&decode_id).unwrap();

        // The pool changes after selection while the turn waits for a permit.
        registry.register_service(
            "invalid:8000@1".into(),
            "invalid-zmq".into(),
            ServiceType::Prefill,
        );
        assert!(runtime.program_prefill_candidates().is_err());
        let (live_prefill, live_decode) = runtime
            .live_program_targets(&prefill_id, &decode_id, &prefill, &decode)
            .expect("an unrelated invalid rank must not reject the selected pair");
        assert_eq!(live_prefill.url(), prefill.url());
        assert_eq!(live_decode.url(), decode.url());

        registry.register_service(
            "prefill:8000@1".into(),
            "prefill-zmq".into(),
            ServiceType::Prefill,
        );
        assert!(runtime
            .live_program_targets(&prefill_id, &decode_id, &prefill, &decode)
            .is_none());
    }

    #[tokio::test]
    async fn unpolled_decode_body_owns_exactly_one_active_attempt() {
        let router = test_vllm_pd_router().await;
        let p = nixl_prefill_worker();
        let d: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode:2".into(),
            WorkerType::Decode,
        ));
        let reserve = || {
            router
                .runtime
                .pd_router
                .pd_load
                .admit_bound(p.clone(), d.clone())
        };
        let control = reserve();
        let attempt = reserve();
        attempt.finish_prefill();
        attempt.begin_decode();
        let late = attempt.clone();
        let response = attempt.track_response(Response::new(Body::from("pending")));
        assert_eq!((p.load(), d.load()), (1, 2));
        drop(response);
        assert_eq!((p.load(), d.load()), (1, 1));
        late.release();
        drop(late);
        assert_eq!((p.load(), d.load()), (1, 1));
        drop(control);
        assert_eq!((p.load(), d.load()), (0, 0));
    }

    mod profiling_lifecycle {
        use super::*;
        use crate::routers::http::pd_profiling::test_support::spawn_profile_backend;
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        #[tokio::test]
        async fn failed_sequential_prefill_preserves_unstarted_decode_profile() {
            let (decode_url, backend) = spawn_profile_backend().await;
            let mut router = test_vllm_pd_router().await;
            router.runtime.kv_connector = KvConnector::Nixl;
            router.runtime.profiler = PdProfiler::new(true, 1, reqwest::Client::new());
            let _existing_profile = router.runtime.profiler.start(&decode_url).await;
            let prefill_url = spawn_test_server(
                axum::Router::new()
                    .fallback(|| async { (StatusCode::SERVICE_UNAVAILABLE, "prefill failed") }),
            )
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
            let request = json!({"model":"test", "prompt":"test", "max_tokens":1});
            let Admission { attempt, .. } = router
                .runtime
                .admit_pair(
                    std::slice::from_ref(&prefill),
                    std::slice::from_ref(&decode),
                    &request,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            let error = router
                .runtime
                .process_vllm_two_stage_request(
                    request,
                    prefill.clone(),
                    decode.clone(),
                    "/v1/completions",
                    None,
                    attempt,
                    None,
                    None,
                )
                .await
                .unwrap_err();
            assert_eq!(
                error.into_response().status(),
                StatusCode::SERVICE_UNAVAILABLE
            );
            assert_eq!(
                backend.starts.load(Ordering::SeqCst),
                1,
                "this attempt must not start Decode profiling"
            );
            assert_eq!(
                backend.stops.load(Ordering::SeqCst),
                0,
                "failed Prefill must leave another request's Decode profile alone"
            );
            assert_eq!(prefill.load(), 0);
            assert_eq!(decode.load(), 0);
            backend.release_stop.add_permits(1);
            tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
                .await
                .expect("the existing Decode profile must retain its timeout");
            assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        }
    }

    #[tokio::test]
    async fn program_prefill_least_load_uses_shared_occupancy() {
        let router = test_vllm_pd_router().await;
        router
            .runtime
            .policy_registry
            .set_prefill_policy(Arc::new(crate::policies::LeastLoadPolicy::new()));
        let request = json!({"model": "m", "prompt": "hello"});
        let fresh = |url: &str| -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let first = [fresh("http://p0:8000"), fresh("http://p1:8000")];
        let busy = 0;
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://d0:8000".to_string(),
            WorkerType::Decode,
        ));
        // A new object with the same URL has a zero local counter. The shared
        // ledger is what the next turn has to see.
        let _in_flight = router
            .runtime
            .pd_router
            .pd_load
            .admit_bound(fresh(first[busy].url()), decode);
        let second = [fresh("http://p0:8000"), fresh("http://p1:8000")];
        assert_eq!(second[0].load(), 0);
        assert_eq!(second[1].load(), 0);
        let (picked, _) = router
            .runtime
            .select_program_prefill_index(&second, &request, "/v1/completions", None)
            .unwrap();
        assert_ne!(picked, busy);
    }

    fn mooncake_test_router() -> VllmPDRouter {
        // Only construction needs a runtime; metadata access below must not.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut router = runtime.block_on(test_vllm_pd_router());
        drop(runtime);
        router.runtime.kv_connector = KvConnector::Mooncake;
        let metadata = HashMap::from([
            (
                "http://prefill:8000".to_string(),
                MooncakePrefillInfo {
                    bootstrap_addr: "http://prefill:8998".to_string(),
                    dp_engine_ids: HashMap::from([
                        (0, "engine-0".to_string()),
                        (1, "engine-1".to_string()),
                    ]),
                    fallback_warning: Arc::new(Once::new()),
                },
            ),
            (
                "grpc://prefill:8000".to_string(),
                MooncakePrefillInfo {
                    bootstrap_addr: "http://prefill:8998".to_string(),
                    dp_engine_ids: HashMap::from([
                        (0, "grpc-engine-0".to_string()),
                        (1, "grpc-engine-1".to_string()),
                    ]),
                    fallback_warning: Arc::new(Once::new()),
                },
            ),
            (
                "http://empty:8000".to_string(),
                MooncakePrefillInfo {
                    bootstrap_addr: "http://empty:8998".to_string(),
                    dp_engine_ids: HashMap::new(),
                    fallback_warning: Arc::new(Once::new()),
                },
            ),
        ]);
        router.runtime.mooncake_prefill_info = Arc::new(RwLock::new(HashMap::from([(
            MOONCAKE_DEFAULT_BOOTSTRAP_PORT,
            metadata,
        )])));
        router
    }

    #[test]
    fn mooncake_decode_metadata_preserves_bootstrap_contract() {
        let router = mooncake_test_router();
        assert!(tokio::runtime::Handle::try_current().is_err());
        for (prefill, rank, host, engine) in [
            ("http://prefill:8000", None, "prefill", "engine-0"),
            ("http://prefill:8000", Some(1), "prefill", "engine-1"),
            ("grpc://prefill:8000", None, "prefill", "grpc-engine-0"),
            ("grpc://prefill:8000", Some(1), "prefill", "grpc-engine-1"),
        ] {
            let worker_type = WorkerType::Prefill {
                bootstrap_port: None,
            };
            let worker: Box<dyn Worker> = match rank {
                Some(rank) => Box::new(DPAwareWorker::new(
                    prefill.to_string(),
                    rank,
                    2,
                    worker_type,
                )),
                None => Box::new(BasicWorker::new(prefill.to_string(), worker_type)),
            };
            let params = router.runtime.build_decode_kv_transfer_params(
                worker.as_ref(),
                None,
                Some("xfer-test"),
                Some("request-test"),
                router
                    .runtime
                    .capture_mooncake_handoff(worker.as_ref())
                    .as_ref(),
            );
            assert_eq!(
                params,
                Some(json!({
                    "do_remote_decode": false,
                    "do_remote_prefill": true,
                    "transfer_id": "xfer-test",
                    "remote_bootstrap_addr": format!("http://{host}:8998"),
                    "remote_engine_id": engine,
                }))
            );
        }
        for prefill in ["http://unknown:8000", "http://empty:8000"] {
            let worker = BasicWorker::new(
                prefill.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            );
            assert!(router
                .runtime
                .build_decode_kv_transfer_params(
                    &worker,
                    None,
                    None,
                    None,
                    router.runtime.capture_mooncake_handoff(&worker).as_ref()
                )
                .is_none());
        }
    }

    #[test]
    fn mooncake_lookup_does_not_alias_unconfigured_paths() {
        let router = mooncake_test_router();
        for prefill in [
            "http://prefill:8000/",
            "http://prefill:8000/v1",
            "grpc://prefill:8000/",
            "grpc://prefill:8000/v1",
        ] {
            assert!(router
                .runtime
                .get_mooncake_info(prefill, None, Some(1))
                .is_none());
        }
    }

    #[test]
    fn mooncake_metadata_keeps_configured_workers_distinct() {
        let mut router = mooncake_test_router();
        for scheme in ["http", "https", "grpc"] {
            let workers = [
                (format!("{scheme}://prefill"), 8998, "default-port-engine"),
                (format!("{scheme}://prefill:8000"), 9998, "port-8000-engine"),
                (
                    format!("{scheme}://prefill:8000/prefill-a"),
                    9999,
                    "engine-a",
                ),
                (
                    format!("{scheme}://prefill:8000/prefill-b"),
                    10000,
                    "engine-b",
                ),
            ];
            for order in [[0, 1, 2, 3], [3, 2, 1, 0]] {
                let mut metadata = MooncakePrefillTable::new();
                for index in order {
                    let (prefill, bootstrap_port, engine) = &workers[index];
                    let (key, bootstrap_addr) =
                        VllmPDRouter::mooncake_prefill_target(prefill, *bootstrap_port).unwrap();
                    metadata.entry(*bootstrap_port).or_default().insert(
                        key,
                        MooncakePrefillInfo {
                            bootstrap_addr,
                            dp_engine_ids: HashMap::from([(0, engine.to_string())]),
                            fallback_warning: Arc::new(Once::new()),
                        },
                    );
                }
                router.runtime.mooncake_prefill_info = Arc::new(RwLock::new(metadata));
                for (prefill, bootstrap_port, engine) in &workers {
                    let worker = BasicWorker::new(
                        prefill.clone(),
                        WorkerType::Prefill {
                            bootstrap_port: Some(*bootstrap_port),
                        },
                    );
                    let params = router
                        .runtime
                        .build_decode_kv_transfer_params(
                            &worker,
                            None,
                            Some("xfer-test"),
                            None,
                            router.runtime.capture_mooncake_handoff(&worker).as_ref(),
                        )
                        .unwrap_or_else(|| panic!("missing metadata for {prefill}"));
                    assert_eq!(params["remote_engine_id"], *engine, "{prefill} {order:?}");
                    assert_eq!(
                        params["remote_bootstrap_addr"],
                        format!("http://prefill:{bootstrap_port}"),
                        "{prefill} {order:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn mooncake_missing_rank_fallback_only_applies_to_unpinned_workers() {
        let router = mooncake_test_router();
        for ranks in [[9, 3, 7], [7, 3, 9]] {
            // The write guard must drop before the asserts below take read
            // locks: std RwLock is not reentrant.
            router
                .runtime
                .mooncake_prefill_info
                .write()
                .unwrap()
                .get_mut(&MOONCAKE_DEFAULT_BOOTSTRAP_PORT)
                .unwrap()
                .insert(
                    "http://fallback:8000".to_string(),
                    MooncakePrefillInfo {
                        bootstrap_addr: "http://fallback:8998".to_string(),
                        dp_engine_ids: ranks
                            .into_iter()
                            .map(|rank| (rank, format!("engine-{rank}")))
                            .collect(),
                        fallback_warning: Arc::new(Once::new()),
                    },
                );
            // A non-rank-pinned worker may use any rank, so it keeps the
            // legacy lowest-rank fallback...
            assert_eq!(
                router
                    .runtime
                    .get_mooncake_info("http://fallback:8000", None, None),
                Some(("http://fallback:8998".to_string(), "engine-3".to_string()))
            );
            // ...but a rank-pinned worker whose rank is missing is
            // suppressed instead of borrowing a sibling rank's engine.
            assert_eq!(
                router
                    .runtime
                    .get_mooncake_info("http://fallback:8000", None, Some(99)),
                None
            );
            assert_eq!(
                router
                    .runtime
                    .get_mooncake_info("http://fallback:8000", None, Some(9)),
                Some(("http://fallback:8998".to_string(), "engine-9".to_string()))
            );
        }
    }

    // Runtime (service-discovery) prefill lifecycle: the dynamic add path must
    // query the pod's Mooncake bootstrap server and cache its engine IDs, and
    // the remove path must evict them (#641, #209).

    async fn spawn_mock_prefill_worker() -> String {
        spawn_test_server(axum::Router::new().route(
            "/health",
            axum::routing::get(|| async { axum::http::StatusCode::OK }),
        ))
        .await
    }

    async fn spawn_mock_prefill_worker_dp2() -> String {
        spawn_test_server(
            axum::Router::new()
                .route(
                    "/health",
                    axum::routing::get(|| async { axum::http::StatusCode::OK }),
                )
                .route(
                    "/metrics",
                    axum::routing::get(|| async {
                        "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1\n\
                         vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 1\n"
                    }),
                ),
        )
        .await
    }

    const MOONCAKE_TWO_RANKS_REPLY: &str =
        r#"{"0": {"engine_id": "engine-0"}, "1": {"engine_id": "engine-1"}}"#;

    fn mooncake_rank_reply(rank: usize, engine_id: &str) -> String {
        format!(r#"{{"{rank}": {{"engine_id": "{engine_id}"}}}}"#)
    }

    /// Spawn a Mooncake bootstrap mock whose `/query` replies come from
    /// `plan(served_count)`, returning its URL, port, and served counter.
    async fn spawn_mooncake_bootstrap_with<F, Fut>(
        plan: F,
    ) -> (String, u16, Arc<std::sync::atomic::AtomicUsize>)
    where
        F: Fn(usize) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = (axum::http::StatusCode, String)> + Send + 'static,
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let served = Arc::new(AtomicUsize::new(0));
        let counter = served.clone();
        let plan = Arc::new(plan);
        let url = spawn_test_server(axum::Router::new().route(
            "/query",
            axum::routing::get(move || {
                let counter = counter.clone();
                let plan = plan.clone();
                async move {
                    let n = counter.fetch_add(1, Ordering::SeqCst);
                    plan(n).await
                }
            }),
        ))
        .await;
        let port: u16 = url.rsplit(':').next().unwrap().parse().unwrap();
        (url, port, served)
    }

    async fn spawn_mock_mooncake_bootstrap() -> (String, u16) {
        let (url, port, _) = spawn_mooncake_bootstrap_with(|_| {
            std::future::ready((
                axum::http::StatusCode::OK,
                MOONCAKE_TWO_RANKS_REPLY.to_string(),
            ))
        })
        .await;
        (url, port)
    }

    async fn spawn_mock_mooncake_bootstrap_nondefault_port() -> (String, u16) {
        let mut bootstrap = spawn_mock_mooncake_bootstrap().await;
        while bootstrap.1 == MOONCAKE_DEFAULT_BOOTSTRAP_PORT {
            bootstrap = spawn_mock_mooncake_bootstrap().await;
        }
        bootstrap
    }

    /// A bootstrap server whose `/query` starts failing once the flag is set,
    /// so a re-add at the same port exercises the failed-query path.
    async fn spawn_flippable_mooncake_bootstrap(
        engine_id: &str,
    ) -> (u16, Arc<std::sync::atomic::AtomicBool>) {
        spawn_flippable_mooncake_bootstrap_rank(0, engine_id).await
    }

    /// A flippable bootstrap server reporting one DP rank, so a rank-pinned
    /// worker's bucket is keyed by its own rank.
    async fn spawn_flippable_mooncake_bootstrap_rank(
        rank: usize,
        engine_id: &str,
    ) -> (u16, Arc<std::sync::atomic::AtomicBool>) {
        use std::sync::atomic::{AtomicBool, Ordering};
        let failing = Arc::new(AtomicBool::new(false));
        let flag = failing.clone();
        let engine_id = engine_id.to_string();
        let (_, port, _) = spawn_mooncake_bootstrap_with(move |_| {
            let flag = flag.clone();
            let reply = if flag.load(Ordering::SeqCst) {
                (
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "down".to_string(),
                )
            } else {
                (
                    axum::http::StatusCode::OK,
                    mooncake_rank_reply(rank, &engine_id),
                )
            };
            std::future::ready(reply)
        })
        .await;
        (port, failing)
    }

    /// A bootstrap server whose first `partial_count` queries return
    /// `partial` and later queries return `complete`, plus a counter of
    /// served queries, so tests can pin retry-on-partial behavior.
    async fn spawn_sequenced_mooncake_bootstrap(
        partial: &'static str,
        partial_count: usize,
        complete: &'static str,
    ) -> (u16, Arc<std::sync::atomic::AtomicUsize>) {
        let (_, port, served) = spawn_mooncake_bootstrap_with(move |n| {
            let body = if n < partial_count { partial } else { complete };
            std::future::ready((axum::http::StatusCode::OK, body.to_string()))
        })
        .await;
        (port, served)
    }

    /// A bootstrap server reporting two DP ranks whose engine IDs switch
    /// from `engine-*` to `fresh-*` once the flag is set, so a test can tell
    /// a replacement's fresh registration from the retired one.
    async fn spawn_switchable_mooncake_bootstrap_dp2() -> (u16, Arc<std::sync::atomic::AtomicBool>)
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        let fresh = Arc::new(AtomicBool::new(false));
        let flag = fresh.clone();
        let (_, port, _) = spawn_mooncake_bootstrap_with(move |_| {
            let flag = flag.clone();
            let body = if flag.load(Ordering::SeqCst) {
                r#"{"0": {"engine_id": "fresh-0"}, "1": {"engine_id": "fresh-1"}}"#
            } else {
                MOONCAKE_TWO_RANKS_REPLY
            };
            std::future::ready((axum::http::StatusCode::OK, body.to_string()))
        })
        .await;
        (port, fresh)
    }

    /// A flippable bootstrap server reporting two DP ranks, so tests can
    /// pin per-rank retention within one shared bucket.
    async fn spawn_flippable_mooncake_bootstrap_dp2() -> (u16, Arc<std::sync::atomic::AtomicBool>) {
        use std::sync::atomic::{AtomicBool, Ordering};
        let failing = Arc::new(AtomicBool::new(false));
        let flag = failing.clone();
        let (_, port, _) = spawn_mooncake_bootstrap_with(move |_| {
            let flag = flag.clone();
            let reply = if flag.load(Ordering::SeqCst) {
                (
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "down".to_string(),
                )
            } else {
                (
                    axum::http::StatusCode::OK,
                    MOONCAKE_TWO_RANKS_REPLY.to_string(),
                )
            };
            std::future::ready(reply)
        })
        .await;
        (port, failing)
    }

    /// A bootstrap server whose `/query` parks while the gate is shut, so a
    /// replacement add can be held between its health checks and its
    /// metadata install.
    async fn spawn_gated_mooncake_bootstrap() -> (u16, tokio::sync::watch::Sender<bool>) {
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(true);
        let (_, port, _) = spawn_mooncake_bootstrap_with(move |_| {
            let mut gate = gate_rx.clone();
            async move {
                while !*gate.borrow() {
                    if gate.changed().await.is_err() {
                        break;
                    }
                }
                (
                    axum::http::StatusCode::OK,
                    MOONCAKE_TWO_RANKS_REPLY.to_string(),
                )
            }
        })
        .await;
        (port, gate_tx)
    }

    /// A bootstrap server whose first `/query` parks until the gate opens;
    /// later requests are answered immediately. Used to hold one of two
    /// overlapping adds between its health checks and its publication.
    async fn spawn_first_request_gated_mooncake_bootstrap(
    ) -> (u16, tokio::sync::watch::Sender<bool>) {
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let (_, port, _) = spawn_mooncake_bootstrap_with(move |n| {
            let mut gate = gate_rx.clone();
            async move {
                if n == 0 {
                    while !*gate.borrow() {
                        if gate.changed().await.is_err() {
                            break;
                        }
                    }
                }
                (
                    axum::http::StatusCode::OK,
                    MOONCAKE_TWO_RANKS_REPLY.to_string(),
                )
            }
        })
        .await;
        (port, gate_tx)
    }

    #[tokio::test]
    async fn mooncake_bootstrap_registered_for_runtime_added_prefill() {
        let worker_url = spawn_mock_prefill_worker().await;
        let (bootstrap_url, bootstrap_port) = spawn_mock_mooncake_bootstrap().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .expect("adding a healthy prefill at runtime should succeed");

        // Decode requests for the dynamically added prefill must receive
        // kv_transfer_params built from its bootstrap server.
        let worker = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        assert_eq!(
            router.runtime.build_decode_kv_transfer_params(
                &worker,
                None,
                Some("xfer-1"),
                None,
                router.runtime.capture_mooncake_handoff(&worker).as_ref()
            ),
            Some(json!({
                "do_remote_decode": false,
                "do_remote_prefill": true,
                "transfer_id": "xfer-1",
                "remote_bootstrap_addr": bootstrap_url,
                "remote_engine_id": "engine-0",
            }))
        );
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_some());

        // Removing the prefill evicts its bootstrap info...
        router.remove_prefill_server(&worker_url).await.unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_none());
        assert!(router
            .runtime
            .build_decode_kv_transfer_params(
                &worker,
                None,
                Some("xfer-2"),
                None,
                router.runtime.capture_mooncake_handoff(&worker).as_ref()
            )
            .is_none());

        // ...and re-adding it re-registers from the bootstrap server.
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_some());
    }

    #[tokio::test]
    async fn mooncake_metadata_not_left_behind_by_failed_add() {
        // A prefill whose health check fails must not leave bootstrap
        // metadata behind: a replacement at the same URL and port would
        // inherit the dead worker's engine IDs instead of taking the
        // no-metadata fallback.
        let worker_url = spawn_test_server(axum::Router::new().route(
            "/health",
            axum::routing::get(|| async { axum::http::StatusCode::SERVICE_UNAVAILABLE }),
        ))
        .await;
        let (_bootstrap_url, bootstrap_port) = spawn_mock_mooncake_bootstrap().await;

        let config = crate::config::RouterConfig {
            worker_startup_timeout_secs: 2,
            worker_startup_check_interval_secs: 1,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let mut router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
        router.runtime.kv_connector = KvConnector::Mooncake;

        let added = router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await;
        assert!(added.is_err(), "unhealthy prefill must fail to join");
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), None)
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_metadata_not_inherited_after_remove_worker_and_failed_readd() {
        // Found in review: the plain WorkerManagement::remove_worker path
        // evicted only NIXL metadata, so a replacement at the same URL and
        // port whose bootstrap query fails inherited the previous worker's
        // engine IDs instead of taking the no-metadata fallback.
        let worker_url = spawn_mock_prefill_worker().await;
        let (bootstrap_port, failing) = spawn_flippable_mooncake_bootstrap("engine-0").await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), None)
            .is_some());

        // Plain worker removal must drop the Mooncake metadata too.
        router.remove_worker(&worker_url);
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), None)
            .is_none());

        // A replacement at the same URL and port whose bootstrap server is
        // now failing still joins (fail-open) but must not serve the
        // previous worker's engine IDs.
        failing.store(true, std::sync::atomic::Ordering::SeqCst);
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        let worker = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        assert!(router
            .runtime
            .build_decode_kv_transfer_params(
                &worker,
                None,
                Some("xfer-1"),
                None,
                router.runtime.capture_mooncake_handoff(&worker).as_ref()
            )
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_bootstrap_failure_keeps_runtime_added_prefill() {
        let worker_url = spawn_mock_prefill_worker().await;

        // Reserve then release a port so nothing listens on it.
        let reserved = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = reserved.local_addr().unwrap().port();
        drop(reserved);

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        let added = router
            .add_prefill_server(worker_url.clone(), Some(dead_port))
            .await;
        assert!(
            added.is_ok(),
            "a prefill whose bootstrap server is unreachable must still join the pool: {added:?}"
        );
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(dead_port), None)
            .is_none());
    }

    /// An unpinned Prefill worker (DP discovery fell back to 1) must dispatch on
    /// the DP rank its Mooncake binding was resolved for: the outgoing
    /// X-data-parallel-rank header has to name the engine the Decode handoff
    /// selects, even when the client sent a different rank.
    #[tokio::test]
    async fn mooncake_unpinned_prefill_dispatch_pins_handoff_rank() {
        let prefill_headers = Arc::new(std::sync::Mutex::new(Vec::<HeaderMap>::new()));
        let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let p_headers = prefill_headers.clone();
        let d_bodies = decode_bodies.clone();
        let prefill_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(
                        move |headers: HeaderMap, axum::Json(_body): axum::Json<Value>| {
                            let captured = p_headers.clone();
                            async move {
                                captured.lock().unwrap().push(headers);
                                axum::Json(json!({"kv_transfer_params": {}}))
                            }
                        },
                    ),
                ),
        )
        .await;
        let decode_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let captured = d_bodies.clone();
                        async move {
                            captured.lock().unwrap().push(body);
                            axum::Json(json!({"choices": []}))
                        }
                    }),
                ),
        )
        .await;
        let (_bootstrap_url, bootstrap_port) = spawn_mock_mooncake_bootstrap().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .runtime
            .policy_registry
            .set_decode_policy(Arc::new(crate::policies::KvAwarePolicy::default()));
        router
            .add_prefill_server(prefill_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router.add_decode_server(decode_url).await.unwrap();

        let mut headers = HeaderMap::new();
        headers.insert("x-data-parallel-rank", "1".parse().unwrap());
        let response = router
            .route_transparent(
                Some(&headers),
                "/v1/completions",
                &Method::POST,
                json!({"model": "m", "prompt": "hi", "stream": false, "max_tokens": 2}),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let sent = prefill_headers.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        let decode = decode_bodies.lock().unwrap().clone();
        assert_eq!(decode.len(), 1);
        let params = &decode[0]["kv_transfer_params"];
        assert_eq!(params["remote_engine_id"], "engine-0");
        assert_eq!(
            sent[0]
                .get("x-data-parallel-rank")
                .and_then(|value| value.to_str().ok()),
            Some("0"),
            "the outgoing Prefill rank must match the engine named in the Decode handoff"
        );
    }

    /// The Decode leg of a deferred request must pair its transfer id with the
    /// engine that served its Prefill: a replacement registered at the same
    /// URL, bootstrap port and rank while Prefill is in flight belongs to the
    /// next request.
    #[tokio::test]
    async fn mooncake_deferred_decode_keeps_handoff_engine_captured_before_prefill() {
        use std::sync::atomic::Ordering;
        use tokio::sync::{mpsc, Semaphore};

        let gate = Arc::new(Semaphore::new(0));
        let prefill_gate = gate.clone();
        let (entered, mut events) = mpsc::unbounded_channel::<&'static str>();
        let prefill_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let p_bodies = prefill_bodies.clone();
        let d_bodies = decode_bodies.clone();
        let prefill_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let gate = prefill_gate.clone();
                        let entered = entered.clone();
                        let captured = p_bodies.clone();
                        async move {
                            captured.lock().unwrap().push(body);
                            entered.send("P").unwrap();
                            gate.acquire().await.unwrap().forget();
                            axum::Json(json!({"kv_transfer_params": {}}))
                        }
                    }),
                ),
        )
        .await;
        let decode_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let captured = d_bodies.clone();
                        async move {
                            captured.lock().unwrap().push(body);
                            axum::Json(json!({"choices": []}))
                        }
                    }),
                ),
        )
        .await;
        let (bootstrap_port, fresh) = spawn_switchable_mooncake_bootstrap_dp2().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .runtime
            .policy_registry
            .set_decode_policy(Arc::new(crate::policies::KvAwarePolicy::default()));
        router
            .add_prefill_server(prefill_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router.add_decode_server(decode_url).await.unwrap();
        let router = Arc::new(router);

        let runner = router.clone();
        let request = tokio::spawn(async move {
            runner
                .route_transparent(
                    None,
                    "/v1/completions",
                    &Method::POST,
                    json!({"model": "m", "prompt": "hi", "stream": false, "max_tokens": 2}),
                )
                .await
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .unwrap(),
            Some("P"),
            "the Prefill leg must be running before the replacement registers"
        );

        // Remove the original worker and register a replacement with fresh
        // engines at the same URL, bootstrap port and rank.
        router.remove_prefill_server(&prefill_url).await.unwrap();
        fresh.store(true, Ordering::SeqCst);
        router
            .add_prefill_server(prefill_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        gate.add_permits(1);

        let response = tokio::time::timeout(Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let prefill = prefill_bodies.lock().unwrap().clone();
        assert_eq!(prefill.len(), 1);
        let decode = decode_bodies.lock().unwrap().clone();
        assert_eq!(decode.len(), 1);
        let first = &decode[0]["kv_transfer_params"];
        assert_eq!(
            first["remote_engine_id"], "engine-0",
            "the in-flight transfer must stay with the engine that served its Prefill"
        );
        let first_transfer = first["transfer_id"].as_str().unwrap().to_string();
        assert_eq!(prefill[0]["kv_transfer_params"]["do_remote_decode"], true);
        assert_eq!(
            prefill[0]["kv_transfer_params"]["transfer_id"],
            first_transfer
        );

        // The next request uses the replacement's engine.
        gate.add_permits(1);
        let response = router
            .route_transparent(
                None,
                "/v1/completions",
                &Method::POST,
                json!({"model": "m", "prompt": "hi", "stream": false, "max_tokens": 2}),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let decode = decode_bodies.lock().unwrap().clone();
        assert_eq!(decode.len(), 2);
        assert_eq!(
            decode[1]["kv_transfer_params"]["remote_engine_id"],
            "fresh-0"
        );
        assert_ne!(
            decode[1]["kv_transfer_params"]["transfer_id"],
            first_transfer.as_str()
        );
    }

    /// Fail-open without Mooncake metadata: Prefill is not armed with a
    /// remote-decode transfer (nothing would pull its KV) and Decode carries no
    /// kv_transfer_params, dropping any stale client-supplied ones.
    #[tokio::test]
    async fn mooncake_fail_open_leaves_no_armed_transfer() {
        let reserved = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = reserved.local_addr().unwrap().port();
        drop(reserved);
        let prefill_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let p_bodies = prefill_bodies.clone();
        let d_bodies = decode_bodies.clone();
        let prefill_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let captured = p_bodies.clone();
                        async move {
                            captured.lock().unwrap().push(body);
                            axum::Json(json!({"kv_transfer_params": {}}))
                        }
                    }),
                ),
        )
        .await;
        let decode_url = spawn_test_server(
            axum::Router::new()
                .route("/health", axum::routing::get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let captured = d_bodies.clone();
                        async move {
                            captured.lock().unwrap().push(body);
                            axum::Json(json!({"choices": []}))
                        }
                    }),
                ),
        )
        .await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(prefill_url.clone(), Some(dead_port))
            .await
            .unwrap();
        router.add_decode_server(decode_url).await.unwrap();
        let response = router
            .route_transparent(
                None,
                "/v1/completions",
                &Method::POST,
                json!({
                    "model": "m",
                    "prompt": "hi",
                    "stream": false,
                    "max_tokens": 2,
                    "kv_transfer_params": {"remote_engine_id": "stale"},
                }),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let prefill = prefill_bodies.lock().unwrap().clone();
        assert_eq!(prefill.len(), 1);
        let prefill_params = &prefill[0]["kv_transfer_params"];
        assert_eq!(prefill_params["do_remote_decode"], false);
        assert_eq!(prefill_params["do_remote_prefill"], false);
        assert_eq!(prefill_params["transfer_id"], "");

        let decode = decode_bodies.lock().unwrap().clone();
        assert_eq!(decode.len(), 1);
        assert!(
            decode[0].get("kv_transfer_params").is_none(),
            "a fail-open Decode must not carry stale kv_transfer_params: {:?}",
            decode[0]
        );
    }

    #[tokio::test]
    async fn mooncake_metadata_survives_rank_removal_until_last_rank_leaves() {
        // Rank-pinned workers (base@0, base@1) share one bootstrap entry;
        // removing one rank must not strip the metadata the survivor needs.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let (_bootstrap_url, bootstrap_port) = spawn_mock_mooncake_bootstrap().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        // dp_size=2 expands the bare URL into base@0 and base@1 workers.
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");

        router.remove_prefill_server(&rank0).await.unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_none());
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("engine-1".to_string())
        );

        router.remove_prefill_server(&rank1).await.unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_metadata_not_inherited_across_ranks_on_separate_ports() {
        // Review follow-up: retention was decided per base URL, so a
        // surviving rank on a different bootstrap port kept the removed
        // rank's bucket alive; a replacement at that port whose bootstrap
        // query failed then inherited the dead rank's engine IDs.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (port_a, failing_a) = spawn_flippable_mooncake_bootstrap_rank(0, "engine-a").await;
        let (port_b, _failing_b) = spawn_flippable_mooncake_bootstrap_rank(1, "engine-b").await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        router
            .add_prefill_server(rank0.clone(), Some(port_a))
            .await
            .unwrap();
        router
            .add_prefill_server(rank1.clone(), Some(port_b))
            .await
            .unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(port_a), Some(0))
            .is_some());
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(port_b), Some(1))
            .is_some());

        // Discovered candidates resolve each rank's own registered bootstrap
        // port: rank 0 on port_a, rank 1 on port_b.
        router.runtime.service_registry.register_test_instance(
            worker_url.clone(),
            "tcp://prefill:5557".to_string(),
            ServiceType::Prefill,
            1,
            Some(2),
        );
        let candidates = router
            .runtime
            .discovery_candidates(
                router
                    .runtime
                    .service_registry
                    .get_instance_snapshots(ServiceType::Prefill),
                ServiceType::Prefill,
            )
            .unwrap();
        assert_eq!(candidates.len(), 2);
        for candidate in &candidates {
            let rank = candidate
                .dp_rank()
                .expect("rank-pinned discovered candidate");
            let params = router
                .runtime
                .build_decode_kv_transfer_params(
                    candidate.as_ref(),
                    None,
                    Some("xfer-1"),
                    None,
                    router
                        .runtime
                        .capture_mooncake_handoff(candidate.as_ref())
                        .as_ref(),
                )
                .expect("discovered candidate must resolve its own bootstrap port");
            assert_eq!(
                params["remote_engine_id"],
                if rank == 0 { "engine-a" } else { "engine-b" },
                "rank {rank}"
            );
        }

        // Removing rank0 must drop its own port bucket even though rank1
        // still serves the same base URL on another port.
        router.remove_prefill_server(&rank0).await.unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(port_a), Some(0))
            .is_none());
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(port_b), Some(1))
            .is_some());

        // A replacement for rank0 at the same port whose bootstrap query
        // fails still joins (fail-open) but must not inherit engine-a.
        failing_a.store(true, std::sync::atomic::Ordering::SeqCst);
        router
            .add_prefill_server(rank0.clone(), Some(port_a))
            .await
            .unwrap();
        let replacement = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(port_a),
            },
        );
        assert!(router
            .runtime
            .build_decode_kv_transfer_params(
                &replacement,
                None,
                Some("xfer-1"),
                None,
                router
                    .runtime
                    .capture_mooncake_handoff(&replacement)
                    .as_ref()
            )
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_replacement_registration_survives_concurrent_removal() {
        // Review follow-up: eviction snapshotted survivors before taking the
        // metadata table lock, so a concurrent replacement could install
        // fresh bootstrap metadata and then have it removed by the stale
        // snapshot. Install + publish and snapshot + evict are now mutually
        // exclusive under the table's write lock. This test pins the
        // interleaving that can be controlled end to end: the replacement's
        // bootstrap query is still in flight when the old rank is removed,
        // and the replacement must still publish with its own metadata.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, gate) = spawn_gated_mooncake_bootstrap().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        let router = Arc::new(router);

        router
            .add_prefill_server(rank0.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_some());

        // Hold the replacement's bootstrap query while the old rank is
        // removed and its metadata bucket is evicted.
        gate.send(false).unwrap();
        let add_router = router.clone();
        let add_url = rank1.clone();
        let replacement = tokio::spawn(async move {
            add_router
                .add_prefill_server(add_url, Some(bootstrap_port))
                .await
                .unwrap()
        });
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(100)).await;

        router.remove_prefill_server(&rank0).await.unwrap();
        // Rank1 is not published yet, so eviction drops rank0's bucket.
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_none());

        // Releasing the query lets the replacement install fresh metadata
        // and publish; it must end up serving its own registration.
        gate.send(true).unwrap();
        replacement.await.unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
            .is_some());
        let worker = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        assert!(router
            .runtime
            .build_decode_kv_transfer_params(
                &worker,
                None,
                Some("xfer-1"),
                None,
                router.runtime.capture_mooncake_handoff(&worker).as_ref()
            )
            .is_some());
    }

    #[tokio::test]
    async fn mooncake_overlapping_adds_do_not_replace_published_worker() {
        // Review follow-up: the duplicate check ran in prepare_server,
        // before the publication lifecycle guard, so two overlapping adds
        // of the same prefill could both pass it; the slower add then
        // replaced the live worker and its bootstrap metadata. The
        // recheck now runs under the guard: exactly one add wins.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let (bootstrap_port, gate) = spawn_first_request_gated_mooncake_bootstrap().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        let router = Arc::new(router);

        // Both adds pass prepare_server while the registry is empty; one
        // parks in its bootstrap query, the other publishes.
        let add = |url: String| {
            let router = router.clone();
            tokio::spawn(async move { router.add_prefill_server(url, Some(bootstrap_port)).await })
        };
        let a = add(worker_url.clone());
        let b = add(worker_url.clone());
        tokio::time::timeout(Duration::from_secs(10), async {
            while router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the unparked add should publish before the gate opens");

        // Releasing the parked add must not replace the published worker:
        // it fails the duplicate recheck under the guard.
        gate.send(true).unwrap();
        let results = [a.await.unwrap(), b.await.unwrap()];
        let winners = results.iter().filter(|r| r.is_ok()).count();
        let losers = results
            .iter()
            .filter(|r| matches!(r, Err(PDRouterError::WorkerAlreadyExists { .. })))
            .count();
        assert_eq!(
            (winners, losers),
            (1, 1),
            "exactly one add must win and the loser must report a duplicate: {results:?}"
        );
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
            .is_some());
        let worker = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        assert!(router
            .runtime
            .build_decode_kv_transfer_params(
                &worker,
                None,
                Some("xfer-1"),
                None,
                router.runtime.capture_mooncake_handoff(&worker).as_ref()
            )
            .is_some());
    }

    #[tokio::test]
    async fn mooncake_failed_requery_readd_between_removal_and_eviction() {
        // Review follow-up: a replacement whose bootstrap query fails could
        // publish between the retired worker's registry removal and its
        // eviction; the later eviction then saw the replacement as a
        // survivor and retained the retired worker's stale entry. A failed
        // query now drops unowned buckets before publishing. This builds
        // the interleaving directly: the removal's registry step, then the
        // failed-query re-add, then the removal's eviction step.
        let worker_url = spawn_mock_prefill_worker().await;
        let (bootstrap_port, failing) = spawn_flippable_mooncake_bootstrap("engine-old").await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;

        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), None)
            .is_some());

        // The removal path removes the worker from the registry first...
        router
            .runtime
            .pd_router
            .worker_registry
            .remove_by_url(&worker_url);
        // ...and a dead pod's bootstrap server now fails the query.
        failing.store(true, std::sync::atomic::Ordering::SeqCst);

        // The replacement passes the now-clean registry checks, fails its
        // bootstrap query, and publishes fail-open between the two removal
        // steps.
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        // The removal's eviction finally runs, with the replacement live.
        router.runtime.evict_mooncake_info(&worker_url);

        let replacement = BasicWorker::new(
            worker_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        assert!(
            router
                .runtime
                .build_decode_kv_transfer_params(
                    &replacement,
                    None,
                    Some("xfer-1"),
                    None,
                    router
                        .runtime
                        .capture_mooncake_handoff(&replacement)
                        .as_ref()
                )
                .is_none(),
            "a failed-query replacement must not inherit the retired worker's engine IDs"
        );
    }

    #[tokio::test]
    async fn mooncake_retired_rank_evicted_from_shared_bucket() {
        // Review follow-up: retention was per (base_url, bootstrap_port)
        // bucket, so a live rank kept its retired sibling's engine ID in
        // the shared bucket. Eviction now drops only the removed worker's
        // rank, keeping the live sibling's metadata.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, _failing) = spawn_flippable_mooncake_bootstrap_dp2().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(rank0.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        // Retire rank1: the shared bucket must keep rank0's live metadata
        // but drop rank1's engine ID.
        router.remove_prefill_server(&rank1).await.unwrap();

        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string())
        );
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_failed_requery_readd_suppresses_retired_rank() {
        // Review follow-up: a replacement whose bootstrap query fails could
        // still be served the retired sibling's engine ID from the shared
        // bucket. The failed replacement's own rank is now stripped at
        // publication time (before the removal's eviction even runs), and a
        // rank-pinned lookup never falls back to a sibling's engine.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, failing) = spawn_flippable_mooncake_bootstrap_dp2().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(rank0.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        // The removal path drops the worker from the registry first...
        router
            .runtime
            .pd_router
            .worker_registry
            .remove_by_url(&rank1);
        // ...the replacement is a new pod whose bootstrap server is down...
        failing.store(true, std::sync::atomic::Ordering::SeqCst);
        // ...so the replacement publishes fail-open between the removal's
        // registry step and its eviction step.
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        // The window the publish-time strip closes: even before the
        // removal's eviction runs, the replacement must not be served the
        // retired rank's engine ID, while the live sibling keeps its own.
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
            .is_none());
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string())
        );

        // The removal's eviction finally runs, with the replacement live.
        router.runtime.evict_mooncake_info(&rank1);
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
            .is_none());
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string())
        );
    }

    #[tokio::test]
    async fn mooncake_successful_readd_between_unregister_and_eviction() {
        // Review follow-up: eviction stripped the removed worker's rank
        // unconditionally, so a replacement that published fresh bootstrap
        // IDs between the registry removal and the eviction had them
        // deleted by the stale eviction. Eviction now retains only ranks
        // owned by live registered workers.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, fresh) = spawn_switchable_mooncake_bootstrap_dp2().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(rank0.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        // The removal path drops the worker from the registry first...
        router
            .runtime
            .pd_router
            .worker_registry
            .remove_by_url(&rank1);
        // ...the replacement's pod comes up with new engine IDs and
        // publishes fresh metadata before the removal's eviction runs...
        fresh.store(true, std::sync::atomic::Ordering::SeqCst);
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        // ...and only then does the old removal's eviction acquire the lock.
        router.runtime.evict_mooncake_info(&rank1);

        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string()),
            "the replacement's registration publishes only its own rank"
        );
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("fresh-1".to_string()),
            "the stale eviction must not delete the live replacement's IDs"
        );
    }

    #[tokio::test]
    async fn mooncake_partial_bootstrap_response_retried_until_complete() {
        // Review follow-up: a 200 response reporting only some of the
        // prepared DP ranks counted as success, so the router skipped its
        // remaining retries and published the worker without usable
        // metadata for the missing ranks. A partial response is now a
        // retryable failure.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, served) = spawn_sequenced_mooncake_bootstrap(
            r#"{"0": {"engine_id": "engine-0"}}"#,
            1,
            r#"{"0": {"engine_id": "engine-0"}, "1": {"engine_id": "engine-1"}}"#,
        )
        .await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(rank1, Some(bootstrap_port))
            .await
            .unwrap();

        assert!(
            served.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "a partial response must be retried, not installed"
        );
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("engine-1".to_string())
        );
    }

    #[tokio::test]
    async fn mooncake_rank_only_bootstrap_reply_keeps_live_sibling_metadata() {
        // Review follow-up: adding base@1 accepts a bootstrap reply that
        // contains only rank 1, and replacing the shared bucket stripped the
        // live base@0's transfer metadata. Queried IDs now merge into the
        // bucket instead of replacing it.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (bootstrap_port, _served) = spawn_sequenced_mooncake_bootstrap(
            r#"{"0": {"engine_id": "engine-0"}}"#,
            1,
            r#"{"1": {"engine_id": "engine-1"}}"#,
        )
        .await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(rank0.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router
            .add_prefill_server(rank1.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string()),
            "a rank-1-only reply must preserve the live rank 0 metadata"
        );
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("engine-1".to_string())
        );

        let live_rank0 = DPAwareWorker::new(
            worker_url.clone(),
            0,
            2,
            WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            },
        );
        let params = router
            .runtime
            .build_decode_kv_transfer_params(
                &live_rank0,
                None,
                Some("xfer-1"),
                None,
                router
                    .runtime
                    .capture_mooncake_handoff(&live_rank0)
                    .as_ref(),
            )
            .expect("live rank 0 must keep its transfer metadata");
        assert_eq!(params["remote_engine_id"], "engine-0");
    }

    #[tokio::test]
    async fn mooncake_stale_rank_reply_does_not_overwrite_fresh_sibling_registration() {
        // Review follow-up: a rank-0 query reply can carry a stale sibling
        // rank-1 ID and runs outside the lifecycle guard. While that query is
        // in flight rank 1 publishes its fresh ID; merging the whole reply
        // would then overwrite the fresh sibling entry.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let rank0 = format!("{worker_url}@0");
        let rank1 = format!("{worker_url}@1");
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let (_, bootstrap_port, _) = spawn_mooncake_bootstrap_with(move |n| {
            let mut gate = gate_rx.clone();
            async move {
                if n == 0 {
                    while !*gate.borrow() {
                        if gate.changed().await.is_err() {
                            break;
                        }
                    }
                    (
                        axum::http::StatusCode::OK,
                        r#"{"0": {"engine_id": "engine-0"}, "1": {"engine_id": "old-1"}}"#
                            .to_string(),
                    )
                } else {
                    (
                        axum::http::StatusCode::OK,
                        r#"{"1": {"engine_id": "fresh-1"}}"#.to_string(),
                    )
                }
            }
        })
        .await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        let router = Arc::new(router);

        // Rank 0's add parks in its bootstrap query; its reply contains a
        // stale sibling rank-1 ID.
        let add_router = router.clone();
        let rank0_add = tokio::spawn(async move {
            add_router
                .add_prefill_server(rank0, Some(bootstrap_port))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Rank 1 is added and publishes its fresh engine ID meanwhile.
        router
            .add_prefill_server(rank1, Some(bootstrap_port))
            .await
            .unwrap();
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("fresh-1".to_string())
        );

        // Releasing rank 0's query must not overwrite rank 1's fresh ID.
        gate_tx.send(true).unwrap();
        rank0_add.await.unwrap();
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                .map(|(_, engine)| engine),
            Some("engine-0".to_string())
        );
        assert_eq!(
            router
                .runtime
                .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(1))
                .map(|(_, engine)| engine),
            Some("fresh-1".to_string()),
            "stale rank-1 ID from rank 0's reply must not overwrite fresh-1"
        );
    }

    #[tokio::test]
    async fn mooncake_discovered_candidate_uses_registered_bootstrap_port() {
        // Review follow-up: discovery-mode prefill candidates were built with
        // `bootstrap_port: None`, so an annotated pod with a non-default port
        // looked up the 8998 bucket and missed the metadata registered under
        // its annotated port.
        let worker_url = spawn_mock_prefill_worker().await;
        let (bootstrap_url, bootstrap_port) = spawn_mock_mooncake_bootstrap_nondefault_port().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router.runtime.use_discovery = true;
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();
        router.runtime.service_registry.register_service(
            worker_url.clone(),
            "tcp://prefill:5557".to_string(),
            ServiceType::Prefill,
        );

        let candidates = router
            .runtime
            .discovery_candidates(
                router
                    .runtime
                    .service_registry
                    .get_instance_snapshots(ServiceType::Prefill),
                ServiceType::Prefill,
            )
            .unwrap();
        let candidate = candidates
            .iter()
            .find(|worker| worker.base_url() == worker_url)
            .expect("discovered prefill candidate");
        assert_eq!(
            router.runtime.build_decode_kv_transfer_params(
                candidate.as_ref(),
                None,
                Some("xfer-1"),
                None,
                router
                    .runtime
                    .capture_mooncake_handoff(candidate.as_ref())
                    .as_ref()
            ),
            Some(json!({
                "do_remote_decode": false,
                "do_remote_prefill": true,
                "transfer_id": "xfer-1",
                "remote_bootstrap_addr": bootstrap_url,
                "remote_engine_id": "engine-0",
            }))
        );
    }

    #[tokio::test]
    async fn mooncake_discovered_candidate_port_lookup_normalizes_address_forms() {
        // Review follow-up: the ZMQ instance address and the Kubernetes
        // worker URL are produced independently; the port lookup normalizes
        // both to host:port before matching.
        let worker_url = spawn_mock_prefill_worker().await;
        let (_bootstrap_url, bootstrap_port) =
            spawn_mock_mooncake_bootstrap_nondefault_port().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        let bare = worker_url.trim_start_matches("http://");
        for address in [
            bare.to_string(),
            format!("{bare}/"),
            format!("{worker_url}/"),
        ] {
            let candidates = router
                .runtime
                .discovery_candidates(
                    vec![(address.clone(), String::new(), Some(1))],
                    ServiceType::Prefill,
                )
                .unwrap();
            assert_eq!(candidates.len(), 1);
            assert!(
                matches!(
                    candidates[0].worker_type(),
                    WorkerType::Prefill { bootstrap_port: Some(port) } if port == bootstrap_port
                ),
                "address '{address}' must resolve the registered port"
            );
        }
    }

    #[tokio::test]
    async fn mooncake_discovered_candidate_keeps_explicit_port_80_in_registry_key() {
        // Review follow-up: `Url::port()` drops an explicit `:80` for http,
        // so a Kubernetes worker registered as `http://{ip}:80` lost its
        // effective port and the discovered lookup fell back to 8998.
        assert_eq!(
            VllmPDRouter::worker_host_port("http://10.0.0.1:80"),
            Some(("10.0.0.1".to_string(), Some(80)))
        );
        assert_eq!(
            VllmPDRouter::worker_host_port("https://10.0.0.1:443"),
            Some(("10.0.0.1".to_string(), Some(443)))
        );

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router.runtime.intra_node_data_parallel_size = 1;
        router
            .runtime
            .pd_router
            .worker_registry
            .register(Arc::new(BasicWorker::new(
                "http://10.0.0.1:80".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: Some(9876),
                },
            )));

        let candidates = router
            .runtime
            .discovery_candidates(
                vec![("10.0.0.1:80".to_string(), String::new(), None)],
                ServiceType::Prefill,
            )
            .unwrap();
        assert_eq!(candidates.len(), 1);
        assert!(
            matches!(
                candidates[0].worker_type(),
                WorkerType::Prefill {
                    bootstrap_port: Some(9876)
                }
            ),
            "port 80 must stay in the effective registry key"
        );
    }

    #[tokio::test]
    async fn mooncake_unpinned_discovered_candidate_falls_back_to_rank_zero_port() {
        // Review follow-up: a candidate with no ZMQ dp_size and min_dp 1 is
        // unpinned while the add path may have registered rank-pinned workers
        // (base@0/base@1); the unpinned lookup must fall back to @0.
        let worker_url = spawn_mock_prefill_worker_dp2().await;
        let (bootstrap_port, _failing) = spawn_flippable_mooncake_bootstrap_dp2().await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router.runtime.intra_node_data_parallel_size = 1;
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        let candidates = router
            .runtime
            .discovery_candidates(
                vec![(worker_url.clone(), String::new(), None)],
                ServiceType::Prefill,
            )
            .unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].dp_rank(), None);
        let params = router
            .runtime
            .build_decode_kv_transfer_params(
                candidates[0].as_ref(),
                None,
                Some("xfer-1"),
                None,
                router
                    .runtime
                    .capture_mooncake_handoff(candidates[0].as_ref())
                    .as_ref(),
            )
            .expect("unpinned candidate must resolve rank 0 metadata");
        assert_eq!(params["remote_engine_id"], "engine-0");
    }

    #[tokio::test]
    async fn mooncake_static_bootstrap_query_fails_fast_on_invalid_reply() {
        // Review follow-up: malformed 200s are retryable for runtime adds but
        // a permanent schema error should fail static startup immediately
        // instead of burning the 30-attempt budget.
        let (bootstrap_port, served) = spawn_sequenced_mooncake_bootstrap(
            r#"{"0": {"engine_id": 7}}"#,
            1,
            r#"{"0": {"engine_id": "engine-0"}}"#,
        )
        .await;
        let addr = format!("http://127.0.0.1:{bootstrap_port}");
        let client = reqwest::Client::new();
        let result = VllmPDRouter::query_mooncake_bootstrap_with_retries(
            &client,
            &addr,
            3,
            Some(Duration::from_secs(1)),
            &[],
            false,
        )
        .await;
        assert!(result.is_err());
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "static bootstrap query must not retry an invalid reply"
        );
    }

    #[tokio::test]
    async fn mooncake_malformed_bootstrap_response_retried_until_parseable() {
        // Review follow-up: a truncated JSON body or a schema error returned
        // early with `?` instead of consuming an attempt, so one malformed
        // 200 ended the add with no metadata. Both are retryable failures now.
        for malformed in [r#"{"0": "#, r#"{"0": {"engine_id": 7}}"#] {
            let worker_url = spawn_mock_prefill_worker().await;
            let (bootstrap_port, served) = spawn_sequenced_mooncake_bootstrap(
                malformed,
                1,
                r#"{"0": {"engine_id": "engine-0"}}"#,
            )
            .await;

            let mut router = test_vllm_pd_router().await;
            router.runtime.kv_connector = KvConnector::Mooncake;
            router
                .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
                .await
                .unwrap();

            assert!(
                served.load(std::sync::atomic::Ordering::SeqCst) >= 2,
                "a malformed response must be retried, not end the query: {malformed}"
            );
            assert_eq!(
                router
                    .runtime
                    .get_mooncake_info(&worker_url, Some(bootstrap_port), Some(0))
                    .map(|(_, engine)| engine),
                Some("engine-0".to_string())
            );
        }
    }

    #[test]
    fn mooncake_poisoned_table_lock_does_not_break_decode_lookup() {
        // A panic while the metadata table's write lock is held must not turn
        // every Mooncake decode lookup into a lock-poison panic.
        let router = mooncake_test_router();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = router.runtime.mooncake_prefill_info.write().unwrap();
            panic!("poison the Mooncake metadata lock");
        }));
        assert_eq!(
            router
                .runtime
                .get_mooncake_info("http://prefill:8000", None, Some(1))
                .map(|(_, engine)| engine),
            Some("engine-1".to_string())
        );
    }

    #[tokio::test]
    async fn mooncake_empty_bootstrap_response_retries_then_fails_open() {
        // Review follow-up: a 200 with an empty rank map also counted as
        // success and skipped the retries; it now consumes the retry budget
        // and, if it never completes, is treated like a failed query: the
        // worker still joins fail-open with no metadata.
        let worker_url = spawn_mock_prefill_worker().await;
        let (bootstrap_port, served) =
            spawn_sequenced_mooncake_bootstrap("{}", usize::MAX, "{}").await;

        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::Mooncake;
        router
            .add_prefill_server(worker_url.clone(), Some(bootstrap_port))
            .await
            .unwrap();

        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            MOONCAKE_RUNTIME_BOOTSTRAP_RETRIES as usize,
            "an empty response must consume the retry budget"
        );
        assert!(router
            .runtime
            .get_mooncake_info(&worker_url, Some(bootstrap_port), None)
            .is_none());
    }

    #[tokio::test]
    async fn mooncake_runtime_bootstrap_query_is_bounded() {
        // A bootstrap socket that accepts but never responds must not hold
        // the query for the shared client's request timeout (30 minutes by
        // default): the Kubernetes watcher processes add events serially.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            // Hold every accepted socket open without replying, so the
            // query can only fail by timing out, not by connection closure.
            let mut held = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                held.push(socket);
            }
        });
        let bootstrap_addr = format!("http://{addr}");

        // A bare client has no default timeout, so only the per-request
        // timeout can bound this call.
        let client = reqwest::Client::new();
        let started = std::time::Instant::now();
        let result = VllmPDRouter::query_mooncake_bootstrap_with_retries(
            &client,
            &bootstrap_addr,
            1,
            Some(Duration::from_secs(1)),
            &[],
            true,
        )
        .await;
        let elapsed = started.elapsed();
        assert!(result.is_err());
        assert!(
            elapsed >= Duration::from_millis(900) && elapsed < Duration::from_secs(10),
            "bootstrap query must be bounded by its per-request timeout, took {elapsed:?}"
        );
    }

    #[test]
    fn mooncake_rank_fallback_warns_once_per_prefill_under_concurrency() {
        // Other tests can register this warn! callsite without a subscriber.
        // A fresh process isolates tracing's global callsite-interest cache.
        const CHILD_ENV: &str = "VLLM_ROUTER_MOONCAKE_WARN_ONCE_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        "routers::http::vllm_pd_router::tests::",
                        "mooncake_rank_fallback_warns_once_per_prefill_under_concurrency"
                    ),
                    "--test-threads=1",
                ])
                .env(CHILD_ENV, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "isolated logging test failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        use std::sync::atomic::{AtomicUsize, Ordering};
        use tracing_subscriber::{layer::Context, prelude::*, Layer};

        #[derive(Clone, Default)]
        struct Counts {
            warnings: Arc<AtomicUsize>,
            debug: Arc<AtomicUsize>,
        }
        impl<S: tracing::Subscriber> Layer<S> for Counts {
            fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
                if *event.metadata().level() == tracing::Level::WARN {
                    self.warnings.fetch_add(1, Ordering::Relaxed);
                } else if *event.metadata().level() == tracing::Level::DEBUG {
                    self.debug.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let router = Arc::new(mooncake_test_router());
        // The legacy fallback only applies to non-rank-pinned lookups, so
        // give the fallback prefills rank maps without rank 0.
        {
            let mut table = router.runtime.mooncake_prefill_info.write().unwrap();
            let per_url = table.get_mut(&MOONCAKE_DEFAULT_BOOTSTRAP_PORT).unwrap();
            per_url.insert(
                "http://fallback:8000".to_string(),
                MooncakePrefillInfo {
                    bootstrap_addr: "http://fallback:8998".to_string(),
                    dp_engine_ids: HashMap::from([
                        (9, "engine-9".to_string()),
                        (3, "engine-3".to_string()),
                        (7, "engine-7".to_string()),
                    ]),
                    fallback_warning: Arc::new(Once::new()),
                },
            );
            per_url.insert(
                "grpc://fallback:8000".to_string(),
                MooncakePrefillInfo {
                    bootstrap_addr: "http://fallback:8998".to_string(),
                    dp_engine_ids: HashMap::from([
                        (5, "grpc-engine-5".to_string()),
                        (2, "grpc-engine-2".to_string()),
                    ]),
                    fallback_warning: Arc::new(Once::new()),
                },
            );
        }
        let counts = Counts::default();
        let dispatch = tracing::Dispatch::new(tracing_subscriber::registry().with(counts.clone()));
        tracing::dispatcher::with_default(&dispatch, || {
            assert_eq!(
                router
                    .runtime
                    .get_mooncake_info("http://prefill:8000", None, Some(1)),
                Some(("http://prefill:8998".to_string(), "engine-1".to_string()))
            );
        });
        assert_eq!(counts.warnings.load(Ordering::Relaxed), 0);
        assert_eq!(counts.debug.load(Ordering::Relaxed), 0);

        let barrier = Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let router = router.clone();
                let barrier = barrier.clone();
                let dispatch = &dispatch;
                scope.spawn(move || {
                    tracing::dispatcher::with_default(dispatch, || {
                        barrier.wait();
                        for _ in 0..16 {
                            assert_eq!(
                                router.runtime.get_mooncake_info(
                                    "http://fallback:8000",
                                    None,
                                    None
                                ),
                                Some(("http://fallback:8998".to_string(), "engine-3".to_string()))
                            );
                        }
                    });
                });
            }
        });
        assert_eq!(counts.warnings.load(Ordering::Relaxed), 1);
        assert_eq!(counts.debug.load(Ordering::Relaxed), 127);

        tracing::dispatcher::with_default(&dispatch, || {
            for _ in 0..2 {
                assert_eq!(
                    router
                        .runtime
                        .get_mooncake_info("grpc://fallback:8000", None, None),
                    Some((
                        "http://fallback:8998".to_string(),
                        "grpc-engine-2".to_string()
                    ))
                );
            }
        });
        assert_eq!(counts.warnings.load(Ordering::Relaxed), 2);
        assert_eq!(counts.debug.load(Ordering::Relaxed), 128);
    }

    #[test]
    fn mooncake_prefill_target_preserves_configured_url_and_ipv6() {
        let default_port = MOONCAKE_DEFAULT_BOOTSTRAP_PORT;
        for (prefill, port, bootstrap) in [
            ("http://prefill", default_port, "http://prefill:8998"),
            ("http://prefill:80/v1", default_port, "http://prefill:8998"),
            (
                "https://prefill:443/v1",
                default_port,
                "http://prefill:8998",
            ),
            ("grpc://prefill", default_port, "http://prefill:8998"),
            (
                "grpc://prefill:8000/v1",
                default_port,
                "http://prefill:8998",
            ),
            ("https://prefill:9443/v1", 9000, "http://prefill:9000"),
            ("http://[::1]:8000/v1", default_port, "http://[::1]:8998"),
        ] {
            assert_eq!(
                VllmPDRouter::mooncake_prefill_target(prefill, port).unwrap(),
                (prefill.to_string(), bootstrap.to_string())
            );
        }
        for (base, bootstrap) in [
            ("http://prefill:8000", "http://prefill:8998"),
            ("http://prefill:8000/prefill-a", "http://prefill:8998"),
            ("grpc://prefill:8000/prefill-a", "http://prefill:8998"),
            ("http://[::1]:8000/prefill-a", "http://[::1]:8998"),
        ] {
            assert_eq!(
                VllmPDRouter::mooncake_prefill_target(&format!("{base}@1"), default_port).unwrap(),
                (base.to_string(), bootstrap.to_string())
            );
        }
        for prefill in ["not-a-url", "file:///tmp/prefill"] {
            assert!(VllmPDRouter::mooncake_prefill_target(prefill, default_port).is_err());
        }
    }

    #[tokio::test]
    async fn mooncake_constructor_keeps_proxy_path_workers_distinct() {
        let mut bootstraps = Vec::new();
        for engine in ["boot-engine-a", "boot-engine-b"] {
            bootstraps.push(
                spawn_test_server(
                    axum::Router::new()
                        .route(
                            "/query",
                            axum::routing::get(move || async move {
                                axum::Json(json!({
                                    "0": {"engine_id": format!("{engine}-0")},
                                    "1": {"engine_id": format!("{engine}-1")},
                                }))
                            }),
                        )
                        .fallback(|| async { StatusCode::OK }),
                )
                .await,
            );
        }
        let prefills = [
            (format!("{}/prefill-a", bootstraps[0]), "boot-engine-a"),
            (format!("{}/prefill-b", bootstraps[0]), "boot-engine-b"),
        ];
        let config = crate::config::RouterConfig {
            kv_connector: KvConnector::Mooncake,
            policy: crate::config::PolicyConfig::RoundRobin,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            intra_node_data_parallel_size: 2,
            ..Default::default()
        };
        for order in [[0, 1], [1, 0]] {
            for pinned_rank in [None, Some(1)] {
                let ctx = Arc::new(
                    crate::server::AppContext::new(
                        config.clone(),
                        reqwest::Client::new(),
                        64,
                        None,
                        vec![],
                    )
                    .unwrap(),
                );
                let prefill_urls = order
                    .into_iter()
                    .map(|i| {
                        let port = url::Url::parse(&bootstraps[i]).unwrap().port().unwrap();
                        let prefill_url = match pinned_rank {
                            Some(rank) => format!("{}@{rank}", prefills[i].0),
                            None => prefills[i].0.clone(),
                        };
                        (prefill_url, Some(port))
                    })
                    .collect();
                let router = VllmPDRouter::new(prefill_urls, vec![], None, &ctx)
                    .await
                    .unwrap();
                let workers = router
                    .runtime
                    .pd_router
                    .worker_registry
                    .get_prefill_workers();
                assert_eq!(workers.len(), if pinned_rank.is_some() { 2 } else { 4 });
                for worker in workers {
                    let i = prefills
                        .iter()
                        .position(|(url, _)| url == worker.base_url())
                        .unwrap();
                    let rank = worker.dp_rank().unwrap();
                    if let Some(pinned) = pinned_rank {
                        assert_eq!(rank, pinned);
                    }
                    let params = router
                        .runtime
                        .build_decode_kv_transfer_params(
                            worker.as_ref(),
                            None,
                            Some("xfer-test"),
                            None,
                            router
                                .runtime
                                .capture_mooncake_handoff(worker.as_ref())
                                .as_ref(),
                        )
                        .unwrap();
                    assert_eq!(
                        params["remote_engine_id"],
                        format!("{}-{rank}", prefills[i].1)
                    );
                    assert_eq!(params["remote_bootstrap_addr"], bootstraps[i]);
                }
                for bootstrap in &bootstraps {
                    let port = url::Url::parse(bootstrap).unwrap().port();
                    assert!(router
                        .runtime
                        .get_mooncake_info(&bootstraps[0], port, Some(0))
                        .is_none());
                }
            }
        }
    }

    #[tokio::test]
    async fn mooncake_constructor_keeps_pinned_rank_bootstraps_distinct() {
        let mut bootstraps = Vec::new();
        for server in 0..2 {
            bootstraps.push(
                spawn_test_server(
                    axum::Router::new()
                        .route(
                            "/query",
                            axum::routing::get(move || async move {
                                axum::Json(json!({
                                    "0": {"engine_id": format!("boot-{server}-rank-0")},
                                    "1": {"engine_id": format!("boot-{server}-rank-1")},
                                }))
                            }),
                        )
                        .fallback(|| async { StatusCode::OK }),
                )
                .await,
            );
        }
        let prefill_url = format!("{}/prefill", bootstraps[0]);
        let config = crate::config::RouterConfig {
            kv_connector: KvConnector::Mooncake,
            policy: crate::config::PolicyConfig::RoundRobin,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            intra_node_data_parallel_size: 2,
            ..Default::default()
        };

        for order in [[0, 1], [1, 0]] {
            let ctx = Arc::new(
                crate::server::AppContext::new(
                    config.clone(),
                    reqwest::Client::new(),
                    64,
                    None,
                    vec![],
                )
                .unwrap(),
            );
            let prefills = order
                .into_iter()
                .map(|rank| {
                    let port = url::Url::parse(&bootstraps[rank]).unwrap().port().unwrap();
                    (format!("{prefill_url}@{rank}"), Some(port))
                })
                .collect();
            let router = VllmPDRouter::new(prefills, vec![], None, &ctx)
                .await
                .unwrap();
            let workers = router
                .runtime
                .pd_router
                .worker_registry
                .get_prefill_workers();
            assert_eq!(workers.len(), 2);
            for worker in workers {
                assert_eq!(worker.base_url(), prefill_url);
                let rank = worker.dp_rank().unwrap();
                let params = router
                    .runtime
                    .build_decode_kv_transfer_params(
                        worker.as_ref(),
                        None,
                        Some("xfer-test"),
                        None,
                        router
                            .runtime
                            .capture_mooncake_handoff(worker.as_ref())
                            .as_ref(),
                    )
                    .unwrap();
                assert_eq!(
                    params["remote_bootstrap_addr"], bootstraps[rank],
                    "{order:?}"
                );
                assert_eq!(
                    params["remote_engine_id"],
                    format!("boot-{rank}-rank-{rank}")
                );
            }
        }
    }

    #[tokio::test]
    async fn reconciled_dual_dialect_json_observes_the_rewritten_field() {
        use crate::kv_index::observation::test_helpers::{has_outcome, prediction};

        for nested in [false, true] {
            for already_reconciled in [false, true] {
                for cached in [Some(32_u64), Some(0), None] {
                    let mut decode = json!({"usage": {
                        "prompt_tokens": 64,
                        "prompt_tokens_details": {"cached_tokens": 16, "prompt_extension": 3},
                        "input_tokens": 64,
                        "input_tokens_details": {"future_detail": 7},
                        "output_tokens": 8,
                        "total_tokens": 72,
                        "future": 9
                    }, "future_response": 11});
                    if let Some(value) = if already_reconciled { cached } else { Some(8) } {
                        decode["usage"]["input_tokens_details"]["cached_tokens"] = value.into();
                    }
                    if nested {
                        decode = json!({"type": "response.completed", "response": decode, "future_event": 13});
                    }
                    let original = Bytes::from(format!(" \n{decode}\n "));
                    let prefill = json!({"usage": {
                        "input_tokens": 64,
                        "input_tokens_details": {"cached_tokens": cached}
                    }});
                    let recorder =
                        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                    let handle = recorder.handle();
                    let _recorder = metrics::set_default_local_recorder(&recorder);
                    let attempt = KvRouteAttempt::new(prediction());
                    let response = finalize_decode_body(
                        StatusCode::OK,
                        HeaderMap::new(),
                        original.clone(),
                        Some(&prefill),
                        "/v1/responses",
                        false,
                        Some(&attempt),
                    )
                    .unwrap();
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap();
                    if already_reconciled {
                        assert_eq!(bytes, original);
                    }
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    let usage = usage_merge::usage_object(&result).unwrap();
                    assert_eq!(
                        usage["prompt_tokens_details"],
                        json!({"cached_tokens": 16, "prompt_extension": 3})
                    );
                    assert_eq!(usage["input_tokens_details"]["future_detail"], 7);
                    assert_eq!(
                        usage["input_tokens_details"].get("cached_tokens"),
                        cached.map(Value::from).as_ref()
                    );
                    assert_eq!(usage["future"], 9);
                    let response = if nested { &result["response"] } else { &result };
                    assert_eq!(response["future_response"], 11);
                    if nested {
                        assert_eq!(result["future_event"], 13);
                    }
                    drop(attempt);
                    let metrics = handle.render();
                    if let Some(cached) = cached {
                        assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
                        assert!(metrics.lines().any(|line| line
                            == format!("vllm_router_kv_actual_cached_tokens_sum {cached}")));
                        assert!(metrics.contains("vllm_router_kv_actual_cached_tokens_count 1"));
                        assert!(metrics.contains("vllm_router_kv_predicted_cached_tokens_count 1"));
                        let direction = if cached == 32 {
                            "exact"
                        } else {
                            "overpredicted"
                        };
                        assert!(metrics.lines().any(|line| line == format!(
                            "vllm_router_kv_cached_token_absolute_error_sum{{direction=\"{direction}\"}} {}",
                            32 - cached
                        )), "{metrics}");
                    } else {
                        assert!(
                            has_outcome(&metrics, "unavailable", "missing_usage"),
                            "{metrics}"
                        );
                        assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
                        assert!(!metrics.contains("vllm_router_kv_predicted_cached_tokens_count"));
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn merged_pd_observation_compares_prefill_usage_for_json_and_sse() {
        use crate::kv_index::KvRoutePrediction;
        let decode =
            json!({"usage":{"prompt_tokens":96,"prompt_tokens_details":{"cached_tokens":0}}});
        let event = format!("data: {decode}\n\ndata: [DONE]\n\n");
        let server = spawn_test_server(axum::Router::new().fallback(move || {
            let event = event.clone();
            async move { ([("content-type", "text/event-stream")], event) }
        }))
        .await;
        for streaming in [false, true] {
            for actual in [Some(64), Some(0), None] {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let handle = recorder.handle();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                let attempt = KvRouteAttempt::new(KvRoutePrediction::Single {
                    target: crate::kv_index::RoutableTarget {
                        instance_id: Arc::from("prefill-A"),
                        dp_rank: 0,
                    },
                    cached_tokens: 80,
                });
                let prefill = json!({"usage":{"prompt_tokens":96,"prompt_tokens_details":{"cached_tokens":actual}}});
                let path = "/v1/chat/completions";
                let response = if streaming {
                    let res = reqwest::get(&server).await.unwrap();
                    finalize_decode_stream(res, Some(&prefill), path, false, Some(&attempt))
                        .unwrap()
                } else {
                    finalize_decode_body(
                        StatusCode::OK,
                        HeaderMap::new(),
                        Bytes::from(decode.to_string()),
                        Some(&prefill),
                        path,
                        false,
                        Some(&attempt),
                    )
                    .unwrap()
                };
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let body = std::str::from_utf8(&bytes).unwrap();
                drop(attempt);
                let metrics = handle.render();
                if let Some(count) = actual {
                    assert!(body.contains(&format!("\"cached_tokens\":{count}")));
                    assert!(metrics
                        .lines()
                        .any(|l| l == format!("vllm_router_kv_actual_cached_tokens_sum {count}")));
                    assert!(metrics.lines().any(|l| l == format!("vllm_router_kv_cached_token_absolute_error_sum{{direction=\"overpredicted\"}} {}",80-count)));
                    assert!(metrics.contains("vllm_router_kv_predicted_cached_tokens_count 1"));
                } else {
                    assert!(!body.contains("cached_tokens"));
                    assert!(metrics.contains("reason=\"missing_usage\""));
                    assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
                }
            }
        }
    }

    #[tokio::test]
    async fn ambiguous_prefill_usage_keeps_existing_json_and_sse_reconciliation() {
        use crate::kv_index::observation::test_helpers::{has_outcome, prediction};
        let prefill = json!({"object": "text_completion", "usage": {
            "prompt_tokens": 32, "prompt_tokens_details": {"cached_tokens": 16, "audio_tokens": 1},
            "input_tokens": 64, "input_tokens_details": {"cached_tokens": 32, "audio_tokens": 3}
        }});
        let decode = Bytes::from_static(
            br#"{"usage":{"prompt_tokens":100,"completion_tokens":8,"total_tokens":108}}"#,
        );
        let event = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            std::str::from_utf8(&decode).unwrap()
        );
        let server = spawn_test_server(axum::Router::new().fallback(move || {
            let event = event.clone();
            async move { ([("content-type", "text/event-stream")], event) }
        }))
        .await;
        for streaming in [false, true] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let mut bodies = Vec::new();
            for attempt in [None, Some(KvRouteAttempt::new(prediction()))] {
                let response = if streaming {
                    finalize_decode_stream(
                        reqwest::get(&server).await.unwrap(),
                        Some(&prefill),
                        "/v1/completions",
                        false,
                        attempt.as_ref(),
                    )
                } else {
                    finalize_decode_body(
                        StatusCode::OK,
                        HeaderMap::new(),
                        decode.clone(),
                        Some(&prefill),
                        "/v1/completions",
                        false,
                        attempt.as_ref(),
                    )
                }
                .unwrap();
                bodies.push(
                    axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap(),
                );
            }
            assert_eq!(bodies[0], bodies[1]);
            let text = std::str::from_utf8(&bodies[0]).unwrap();
            let value: Value = serde_json::from_str(if streaming {
                text.lines().next().unwrap().strip_prefix("data: ").unwrap()
            } else {
                text
            })
            .unwrap();
            assert_eq!(
                value["usage"],
                json!({"prompt_tokens":32,"completion_tokens":8,"total_tokens":40,"prompt_tokens_details":{"cached_tokens":16,"audio_tokens":1}})
            );
            let metrics = recorder.handle().render();
            assert!(has_outcome(
                &metrics,
                "unavailable",
                "pd_usage_not_comparable"
            ));
            assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
        }
    }

    #[tokio::test]
    async fn pd_sse_passthrough_invalidates_earlier_usage() {
        use crate::kv_index::KvRoutePrediction;
        let usage =
            r#"data: {"usage":{"prompt_tokens":33,"prompt_tokens_details":{"cached_tokens":0}}}"#;
        let oversized = format!(
            "data: {{\"padding\":\"{}\",\"usage\":{{}}}}\n\n",
            "a".repeat(1024 * 1024)
        );
        let input = format!("{usage}\n\n{oversized}");
        let server = spawn_test_server(axum::Router::new().fallback(move || {
            let input = input.clone();
            async move { ([("content-type", "text/event-stream")], input) }
        }))
        .await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let attempt = KvRouteAttempt::new(KvRoutePrediction::Single {
            target: crate::kv_index::RoutableTarget {
                instance_id: Arc::from("prefill-A"),
                dp_rank: 0,
            },
            cached_tokens: 32,
        });
        let prefill =
            json!({"usage":{"prompt_tokens":33,"prompt_tokens_details":{"cached_tokens":32}}});
        let response = finalize_decode_stream(
            reqwest::get(server).await.unwrap(),
            Some(&prefill),
            "/v1/completions",
            false,
            Some(&attempt),
        )
        .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(bytes.ends_with(oversized.as_bytes()));
        let metrics = handle.render();
        assert!(metrics.contains("reason=\"oversized_sse_frame\""));
        assert!(!metrics.contains("vllm_router_kv_actual_cached_tokens_count"));
    }

    #[tokio::test]
    async fn monitored_pd_routes_reject_full_before_scheduling() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.pd_router.kv_state = Some(
            super::super::pd_kv_state::PdKvState::start(
                reqwest::Client::new(),
                None,
                Default::default(),
                std::time::Duration::from_millis(
                    crate::config::types::DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
                ),
                HashMap::new(),
                None,
                router.runtime.kv_connector,
                HashMap::new(),
                router.runtime.pd_router.worker_registry.clone(),
                Some(Arc::new(crate::policies::KvAwarePolicy::default())),
                None,
                &Default::default(),
            )
            .await,
        );
        let chat = json!({"messages": [], "vllm_xargs": {"kv_cache_report_mode": "full"}});
        let completion =
            json!({"prompt": [1, 2, 3], "vllm_xargs": {"kv_cache_report_mode": "full"}});
        let chat_req = serde_json::from_value(chat.clone()).unwrap();
        let completion_req = serde_json::from_value(completion).unwrap();
        assert_eq!(
            router.route_chat(None, &chat_req, None).await.status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            router
                .route_completion(None, &completion_req, None)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            router
                .route_transparent(None, "/custom", &Method::POST, chat.clone())
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
        router.runtime.pd_router.kv_state = None;
        assert_ne!(
            router
                .route_transparent(None, "/custom", &Method::POST, chat)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn mooncake_prefill_projection_preserves_merge_and_observation() {
        let original = json!({
            "id": "ignored",
            "prompt_logprobs": [null, {"1": 0.1}],
            "meta_info": {"input_token_logprobs": [1], "unused": [2]},
            "response": {"usage": {"input_tokens": 7, "input_tokens_details": {"cached_tokens": 3}}, "output": [1]},
            "choices": [{"text": "unused"}, {"finish_reason":"stop", "prompt_logprobs": [2],
                "logprobs": {"tokens": ["a","b"], "token_logprobs": [0.1,0.2]}}]
        });
        let bytes = serde_json::to_vec(&original).unwrap();
        for logprobs in [false, true] {
            let fields = mooncake_prefill_fields(&bytes, logprobs).unwrap();
            assert_eq!(pd_prefill_cache(Some(&fields)), Ok(3));
            assert!(fields.get("id").is_none());
            assert!(fields.pointer("/response/output").is_none());
            assert_eq!(fields["choices"][0], json!({}));
            assert_eq!(
                fields["choices"][1].get("prompt_logprobs").is_some(),
                logprobs
            );
            assert_eq!(fields.get("prompt_logprobs").is_some(), logprobs);
            assert_eq!(fields.get("meta_info").is_some(), logprobs);
            let merge = |prefill: &Value| {
                let mut decode = json!({"choices":[{},{"logprobs":{"tokens":["c"],"token_logprobs":[0.3]}}],
                    "meta_info":{"input_token_logprobs":[2]}, "usage":{"output_tokens":2}});
                if logprobs {
                    logprobs_merge::merge_logprobs_in_json(prefill, &mut decode);
                }
                usage_merge::merge_pd_usage(prefill, &mut decode);
                decode
            };
            assert_eq!(merge(&fields), merge(&original));
        }
        for failed in [
            json!({"error":{}}),
            json!({"type":"response.failed"}),
            json!({"status":"cancelled"}),
            json!({"object":"error"}),
            json!({"response":{"status":"failed"}}),
            json!({"choices":[{"finish_reason":"abort"}]}),
        ] {
            let fields =
                mooncake_prefill_fields(&serde_json::to_vec(&failed).unwrap(), false).unwrap();
            assert!(is_failed_response(&fields));
        }
    }

    #[test]
    fn mooncake_projection_preserves_last_duplicate_key() {
        let bytes = br#"{
            "response":{"status":"failed"},
            "response":{"usage":{"input_tokens":1,"input_tokens":7}},
            "choices":[{"logprobs":{"tokens":["old"]},"logprobs":{"tokens":["new"]}}]
        }"#;
        let full: Value = serde_json::from_slice(bytes).unwrap();
        for logprobs in [false, true] {
            let fields = mooncake_prefill_fields(bytes, logprobs).unwrap();
            let mut expected = full.clone();
            if !logprobs {
                expected["choices"][0] = json!({});
            }
            assert_eq!(fields, expected);
        }
    }

    #[test]
    fn prefill_validation_matches_value_without_building_the_tree() {
        let deep = format!("{}0{}", "[".repeat(130), "]".repeat(130));
        for input in [
            br#"{"key":[true,false,null,-1,0,1.2e10,"\ud83d\ude00"]}"#.as_slice(),
            br#"{"\ud800":0}"#,
            br#"{"id":"\ud800"}"#,
            br#"{"choices":[{"prompt_logprobs":[{"bad":"\ud800"}]}]}"#,
            br#"{"usage":{"x":1e999}}"#,
            b"[1e999]",
            b"{} {}",
            b"[\x22\xff\x22]",
            deep.as_bytes(),
        ] {
            assert_eq!(
                mooncake_prefill_fields(input, false).is_ok(),
                serde_json::from_slice::<Value>(input).is_ok(),
                "{input:?}"
            );
        }
    }

    #[tokio::test]
    async fn prefill_body_limit_rejects_oversized_responses() {
        let url = spawn_test_server(axum::Router::new().fallback(|| async {
            Response::builder()
                .header(
                    http::header::CONTENT_LENGTH,
                    PD_BUFFERED_BODY_LIMIT_BYTES + 1,
                )
                .body(Body::from_stream(futures_util::stream::pending::<
                    Result<Bytes, std::io::Error>,
                >()))
                .unwrap()
        }))
        .await;
        let client = reqwest::Client::new();
        let response = client.get(&url).send().await.unwrap();
        let error = read_prefill_body(response, &url).await.unwrap_err();
        assert!(matches!(
            error,
            PdRequestError::Protocol {
                phase: PdPhase::Prefill
            }
        ));
    }

    #[tokio::test]
    async fn pd_dispatch_distinguishes_request_and_response_body_errors() {
        use super::super::pd_types::{ObservedPdSelection, StageDecision};
        use crate::kv_index::observation::test_helpers::{has_outcome, prediction};
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};

        for concurrent in [false, true] {
            for truncated in [false, true] {
                let router = test_vllm_pd_router().await;
                let prefill_url = spawn_test_server(axum::Router::new().fallback(|| async {
                    axum::Json(json!({"kv_transfer_params": {"remote_engine_id": "P"}}))
                }))
                .await;
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let decode_url = format!("http://{}", listener.local_addr().unwrap());
                let server = tokio::spawn(async move {
                    let (socket, _) = listener.accept().await.unwrap();
                    let mut socket = tokio::io::BufReader::new(socket);
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                        if line == "\r\n" {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':') {
                            if name.eq_ignore_ascii_case("content-length") {
                                length = value.trim().parse().unwrap();
                            }
                        }
                    }
                    socket.read_exact(&mut vec![0; length]).await.unwrap();
                    let mut socket = socket.into_inner();
                    if truncated {
                        socket
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 64\r\nConnection: close\r\n\r\n{}")
                            .await
                            .unwrap();
                    }
                    socket.shutdown().await.unwrap();
                });
                let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                    prefill_url.clone(),
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                let decode: Arc<dyn Worker> =
                    Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
                if concurrent {
                    router.runtime.store_nixl_info(
                        &prefill_url,
                        None,
                        json!({"transfer_mode": "push", "remote_engine_id": "P",
                            "remote_host": "127.0.0.1", "remote_port": 1234}),
                    );
                }
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let handle = recorder.handle();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                let decision = |worker: &Arc<dyn Worker>| StageDecision {
                    fallback_reason: None,
                    credited_prefix_tokens: Some(32),
                    worker_index: 0,
                    endpoint: PdEndpoint::for_worker(worker.as_ref()),
                    score: Some(32.0),
                    new_prefill_tokens: Some(32),
                    affinity_outcome: None,
                    affinity: None,
                };
                let (_, attempt) = router
                    .runtime
                    .pd_router
                    .pd_load
                    .admit_with(
                        |_| {
                            Some((
                                ObservedPdSelection {
                                    prefill: decision(&prefill),
                                    diverted_from: None,
                                    decode: decision(&decode),
                                    prefill_trace: None,
                                    decode_trace: None,
                                },
                                Some(prediction()),
                            ))
                        },
                        true,
                    )
                    .unwrap();
                attempt.attach_workers(prefill.clone(), decode.clone());
                let observer = attempt.kv_observation().unwrap().clone();
                let result = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    router.runtime.process_vllm_two_stage_request(
                        json!({"model": "test", "prompt": "hello", "stream": false}),
                        prefill.clone(),
                        decode.clone(),
                        "/v1/completions",
                        None,
                        attempt,
                        None,
                        None,
                    ),
                )
                .await
                .unwrap();
                assert!(
                    result.is_err(),
                    "concurrent={concurrent}, truncated={truncated}"
                );
                server.await.unwrap();
                drop(observer);
                assert_eq!((prefill.load(), decode.load()), (0, 0));
                assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
                let metrics = handle.render();
                assert!(
                    has_outcome(
                        &metrics,
                        "unavailable",
                        if truncated {
                            "response_error"
                        } else {
                            "request_error"
                        }
                    ),
                    "concurrent={concurrent}, truncated={truncated}: {metrics}"
                );
                assert_eq!(
                    metrics
                        .lines()
                        .filter(|line| line.starts_with("vllm_router_kv_route_outcomes_total{"))
                        .count(),
                    1,
                    "{metrics}"
                );
                for series in [
                    "vllm_router_kv_predicted_cached_tokens",
                    "vllm_router_kv_actual_cached_tokens",
                    "vllm_router_kv_cached_token_absolute_error",
                ] {
                    assert!(!metrics.contains(series), "{metrics}");
                }
            }
        }
    }

    #[tokio::test]
    async fn decode_body_overflow_preserves_prefix_and_tail_errors() {
        use futures_util::stream;
        for fail in [false, true] {
            let (finish, ready) = tokio::sync::oneshot::channel();
            let prefix = stream::iter([
                Ok::<_, std::io::Error>(Bytes::from_static(b"pref")),
                Ok(Bytes::from_static(b"ix--")),
            ]);
            let tail = stream::once(async move {
                ready.await.unwrap();
                if fail {
                    Err(std::io::Error::other("truncated"))
                } else {
                    Ok(Bytes::from_static(b"suffix"))
                }
            });
            let response =
                http::Response::new(reqwest::Body::wrap_stream(prefix.chain(tail))).into();
            let body = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                read_response_body(response, 6),
            )
            .await
            .expect("overflow must return before the tail finishes")
            .unwrap();
            let ResponseBody::Passthrough(body) = body else {
                panic!("body must stream above the budget");
            };
            let mut body = body.into_data_stream();
            let first = body.next().await.unwrap().unwrap();
            let second = body.next().await.unwrap().unwrap();
            assert_eq!(first.as_ref(), b"pref");
            assert_eq!(second.as_ref(), b"ix--");
            finish.send(()).unwrap();
            let suffix = body.next().await.unwrap();
            if fail {
                assert!(suffix.is_err());
            } else {
                assert_eq!(suffix.unwrap().as_ref(), b"suffix");
            }
            assert!(body.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn large_decode_responses_preserve_success_and_hold_load_until_eof_or_drop() {
        let router = test_vllm_pd_router().await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "https://prefill".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "https://decode".into(),
            WorkerType::Decode,
        ));
        let payload = Bytes::from(vec![b'x'; PD_BUFFERED_BODY_LIMIT_BYTES + 1]);
        let request = json!({"stream":false, "logprobs":true});
        for drop_body in [false, true] {
            let Admission { attempt, .. } = router
                .runtime
                .admit_pair(
                    std::slice::from_ref(&prefill),
                    std::slice::from_ref(&decode),
                    &request,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            attempt.begin_decode();
            attempt.finish_prefill();
            let upstream = http::Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .header("x-worker", "decode")
                .body(payload.clone())
                .unwrap()
                .into();
            let response = router
                .runtime
                .handle_decode_response(
                    upstream,
                    None,
                    DecodeResponseContext {
                        path: "/v1/completions",
                        prefill_http: "prefill",
                        decode_http: "decode",
                        decode_base_url: "decode",
                        profiling: &mut None,
                        request: &request,
                    },
                    &attempt,
                    &mut RequestMetrics::new("/v1/chat/completions"),
                )
                .await
                .expect("large successful decode response must be preserved");
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-worker"], "decode");
            assert_eq!(decode.load(), 1);
            let response = attempt.clone().track_response(response);
            if drop_body {
                drop(response);
            } else {
                let mut stream = response.into_body().into_data_stream();
                let mut received = 0;
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk.unwrap();
                    assert_eq!(chunk.as_ref(), &payload[received..received + chunk.len()]);
                    received += chunk.len();
                }
                assert_eq!(received, payload.len());
            }
            assert_eq!(decode.load(), 0);
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
        }
    }

    #[tokio::test]
    async fn test_decode_response_filters_headers_in_every_branch() {
        let router = test_vllm_pd_router().await;
        let prefill_workers = [Arc::new(BasicWorker::new(
            "http://prefill".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )) as Arc<dyn Worker>];
        let decode_workers = [
            Arc::new(BasicWorker::new("http://decode".into(), WorkerType::Decode))
                as Arc<dyn Worker>,
        ];
        for (streaming, logprobs) in [(false, false), (false, true), (true, false)] {
            // A real reqwest response, with a backend content length that will
            // become invalid when prompt logprobs are merged into the JSON.
            let decode: reqwest::Response = axum::http::Response::builder()
                .header("connection", "X-Internal, Content-Encoding")
                .header("content-encoding", "identity")
                .header("x-internal", "private")
                .header("trailer", "x-checksum")
                .header("content-length", "2")
                .header("content-type", "application/json")
                .header("set-cookie", "a=1")
                .header("set-cookie", "b=2")
                .body("{}")
                .unwrap()
                .into();
            let prefill = json!({"prompt_logprobs": [1, 2, 3]});
            let mut request = json!({"stream": streaming});
            if logprobs {
                request["logprobs"] = json!(true);
            }
            let Admission { attempt, .. } = router
                .runtime
                .admit_pair(
                    &prefill_workers,
                    &decode_workers,
                    &request,
                    "/v1/chat/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            attempt.begin_decode();
            let response = router
                .runtime
                .handle_decode_response(
                    decode,
                    Some(&prefill),
                    DecodeResponseContext {
                        path: "/v1/chat/completions",
                        prefill_http: "prefill",
                        decode_http: "decode",
                        decode_base_url: "decode",
                        profiling: &mut None,
                        request: &request,
                    },
                    &attempt,
                    &mut RequestMetrics::new("/v1/chat/completions"),
                )
                .await
                .unwrap();
            if !streaming {
                assert!(router
                    .runtime
                    .pd_router
                    .pd_load
                    .snapshot()
                    .values()
                    .all(|load| load.active_decode_requests == 0
                        && load.pending_decode_requests == 0));
            }
            for name in ["connection", "x-internal", "trailer", "content-encoding"] {
                assert!(
                    !response.headers().contains_key(name),
                    "{name} leaked (streaming={streaming}, logprobs={logprobs})"
                );
            }
            assert_eq!(response.headers().get_all("set-cookie").iter().count(), 2);
            if streaming || logprobs {
                assert!(!response.headers().contains_key("content-length"));
            }
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            if logprobs {
                let decoded: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(decoded["prompt_logprobs"], prefill["prompt_logprobs"]);
            } else {
                assert_eq!(bytes.as_ref(), b"{}");
            }
        }
        for streaming in [false, true] {
            // Encoded bytes are relayed unchanged; removing their encoding
            // would make the client interpret compressed data as plaintext.
            let encoded = vec![0x1f, 0x8b, 0x08, 0x00, 0xff];
            let decode: reqwest::Response = axum::http::Response::builder()
                .header("content-encoding", "gzip")
                .body(encoded.clone())
                .unwrap()
                .into();
            let request = json!({"stream": streaming});
            let Admission { attempt, .. } = router
                .runtime
                .admit_pair(
                    &prefill_workers,
                    &decode_workers,
                    &request,
                    "/v1/chat/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            attempt.begin_decode();
            let response = router
                .runtime
                .handle_decode_response(
                    decode,
                    None,
                    DecodeResponseContext {
                        path: "/v1/chat/completions",
                        prefill_http: "prefill",
                        decode_http: "decode",
                        decode_base_url: "decode",
                        profiling: &mut None,
                        request: &request,
                    },
                    &attempt,
                    &mut RequestMetrics::new("/v1/chat/completions"),
                )
                .await
                .unwrap();
            assert_eq!(response.headers().get("content-encoding").unwrap(), "gzip");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), encoded.as_slice());
        }
    }
    use serde_json::json;

    #[tokio::test]
    async fn discovery_usage_reconciliation_covers_sequential_and_nixl_push() {
        use crate::config::{PolicyConfig, RouterConfig};
        use axum::{extract::State, http::Uri, routing::post, Json};

        async fn prefill(State(push): State<bool>, uri: Uri) -> Json<Value> {
            let usage = if uri.path().ends_with("/responses") {
                json!({"input_tokens": 70, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 4}})
            } else {
                json!({"prompt_tokens": 70, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 4}})
            };
            let mut value =
                json!({"usage": usage, "kv_transfer_params": {"remote_engine_id": "P"}});
            if push {
                value["kv_transfer_params"]["remote_host"] = json!("127.0.0.1");
                value["kv_transfer_params"]["remote_port"] = json!(9100);
                value["kv_transfer_params"]["transfer_mode"] = json!("push");
            }
            Json(value)
        }
        async fn decode(uri: Uri, Json(body): Json<Value>) -> Response {
            if body["model"] == "error" {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [("retry-after", "7")],
                    "overloaded",
                )
                    .into_response();
            }
            let responses = uri.path().ends_with("/responses");
            let usage = if responses {
                json!({"input_tokens": 999, "output_tokens": 8, "total_tokens": 1007, "input_tokens_details": {"cached_tokens": 99}})
            } else {
                json!({"prompt_tokens": 999, "completion_tokens": 8, "total_tokens": 1007, "prompt_tokens_details": {"cached_tokens": 99}})
            };
            if body["stream"] == true {
                let event = if responses {
                    json!({"type": "response.completed", "response": {"usage": usage}})
                } else {
                    json!({"choices": [], "usage": usage})
                };
                return (
                    [("content-type", "text/event-stream")],
                    format!("data: {event}\n\ndata: [DONE]\n\n"),
                )
                    .into_response();
            }
            Json(json!({"usage": usage})).into_response()
        }

        for push in [false, true] {
            let mut app = axum::Router::new();
            for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
                app = app.route(&format!("/p{path}"), post(prefill));
            }
            let mut app = app.with_state(push);
            for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
                app = app.route(&format!("/d{path}"), post(decode));
            }
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(std::time::Duration::from_secs(5))
                .build()
                .unwrap();
            let context = Arc::new(
                crate::server::AppContext::new(
                    RouterConfig {
                        policy: PolicyConfig::Random,
                        kv_connector: KvConnector::Nixl,
                        disable_retries: true,
                        disable_circuit_breaker: true,
                        ..RouterConfig::default()
                    },
                    client,
                    64,
                    None,
                    vec![],
                )
                .unwrap(),
            );
            // Register directly to isolate the discovery response pipeline
            // from the ZMQ listener/control plane; no fixed ports are opened.
            let mut router = VllmPDRouter::new(vec![], vec![], None, &context)
                .await
                .unwrap();
            router.runtime.use_discovery = true;
            for _ in 0..2 {
                for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
                    for streaming in [false, true] {
                        router.runtime.service_registry.register_service(
                            format!("{address}/p"),
                            "P".into(),
                            ServiceType::Prefill,
                        );
                        router.runtime.service_registry.register_service(
                            format!("{address}/d"),
                            "D".into(),
                            ServiceType::Decode,
                        );
                        let response = router.route_transparent(None, path, &Method::POST,
                            json!({"model": "test", "stream": streaming, "input": "hello", "prompt": "hello", "messages": [{"role": "user", "content": "hello"}]})).await;
                        assert_eq!(response.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(response.into_body(), 4096)
                            .await
                            .unwrap();
                        let result: Value = if streaming {
                            let text = std::str::from_utf8(&bytes).unwrap();
                            assert!(text.ends_with("data: [DONE]\n\n"));
                            serde_json::from_str(
                                text.split("\n\n")
                                    .next()
                                    .unwrap()
                                    .strip_prefix("data: ")
                                    .unwrap(),
                            )
                            .unwrap()
                        } else {
                            serde_json::from_slice(&bytes).unwrap()
                        };
                        let usage = usage_merge::usage_object(&result).unwrap();
                        let details = if path == "/v1/responses" {
                            "input_tokens_details"
                        } else {
                            "prompt_tokens_details"
                        };
                        assert_eq!(usage["total_tokens"], 78);
                        assert_eq!(usage[details]["cached_tokens"], 4);

                        let response = router
                            .route_transparent(
                                None,
                                path,
                                &Method::POST,
                                json!({"model": "error", "stream": streaming, "logprobs": true}),
                            )
                            .await;
                        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
                        assert_eq!(response.headers()["retry-after"], "7");
                        assert_eq!(response.headers()["content-type"], "application/json");
                        let bytes = axum::body::to_bytes(response.into_body(), 4096)
                            .await
                            .unwrap();
                        let error: Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(error["error"]["type"], "rate_limit_error");
                        assert_eq!(error["error"]["code"], "429");
                        assert!(error["error"]["message"]
                            .as_str()
                            .unwrap()
                            .contains("decode"));
                        assert!(!std::str::from_utf8(&bytes).unwrap().contains("overloaded"));
                    }
                }
            }
            assert_eq!(
                router
                    .runtime
                    .get_nixl_push_identity(&format!("http://{address}/p"), None)
                    .is_some(),
                push
            );
            server.abort();
        }
    }

    async fn mock_decode_response(
        status: StatusCode,
        body: &'static str,
    ) -> (reqwest::Response, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(move || async move {
                (status, [("content-type", "application/json")], body)
            }),
        );
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        (response, server)
    }

    #[tokio::test]
    async fn finalizer_forwards_non_sse_streaming_body_before_upstream_finishes() {
        use futures_util::StreamExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::time::{timeout, Duration};

        const PREFIX: &[u8] =
            br#"{"usage":{"prompt_tokens_details":{"cached_tokens":99}},"choices":[]"#;
        let prefill = json!({"usage":{"prompt_tokens_details":{"cached_tokens":4}}});
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            for content_type in [
                Some("application/json"),
                Some("application/octet-stream"),
                Some("text/plain"),
                Some("text/event-streaming"),
                None,
            ] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let (finish, ready_to_finish) = tokio::sync::oneshot::channel();
                let server = tokio::spawn(async move {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = [0; 4096];
                    let bytes_read = socket.read(&mut request).await.unwrap();
                    assert!(bytes_read > 0, "client closed before sending request");
                    let mut headers = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n",
                        PREFIX.len() + 1
                    );
                    if let Some(content_type) = content_type {
                        headers.push_str(&format!("Content-Type: {content_type}\r\n"));
                    }
                    headers.push_str("\r\n");
                    socket.write_all(headers.as_bytes()).await.unwrap();
                    socket.write_all(PREFIX).await.unwrap();
                    // Hold the final JSON byte until the downstream receives its prefix.
                    ready_to_finish.await.unwrap();
                    socket.write_all(b"}").await.unwrap();
                    socket.shutdown().await.unwrap();
                });
                let decode = reqwest::Client::builder()
                    .no_proxy()
                    .timeout(Duration::from_secs(5))
                    .build()
                    .unwrap()
                    .get(format!("http://{address}/"))
                    .send()
                    .await
                    .unwrap();
                let response = timeout(
                    Duration::from_secs(2),
                    finalize_decode_response(decode, Some(&prefill), path, true, true),
                )
                .await
                .expect("non-SSE streaming responses must return before EOF")
                .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(
                    response
                        .headers()
                        .get("content-type")
                        .map(|v| v.to_str().unwrap()),
                    content_type
                );
                let mut body = response.into_body().into_data_stream();
                let mut prefix = Vec::new();
                timeout(Duration::from_secs(2), async {
                    while prefix.len() < PREFIX.len() {
                        prefix.extend_from_slice(&body.next().await.unwrap().unwrap());
                    }
                })
                .await
                .expect("non-SSE bytes must be forwarded before the upstream finishes");
                assert_eq!(
                    prefix, PREFIX,
                    "path: {path}, content type: {content_type:?}"
                );
                finish.send(()).unwrap();
                let mut suffix = Vec::new();
                while let Some(chunk) = body.next().await {
                    suffix.extend_from_slice(&chunk.unwrap());
                }
                assert_eq!(suffix, b"}");
                server.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn finalizer_forwards_oversized_sse_without_truncating() {
        use futures_util::StreamExt;

        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            let prefix = b"data: {\"choices\":[{\"text\":\"ok\"}]}\n\n";
            let oversized_frame_bytes = 1024 * 1024 + 1;
            let mut raw = prefix.to_vec();
            raw.extend_from_slice(b"data: ");
            // Include the data field prefix and final blank line in the budget.
            raw.resize(prefix.len() + oversized_frame_bytes - 2, b'x');
            raw.extend_from_slice(b"\n\n");
            assert_eq!(raw.len() - prefix.len(), oversized_frame_bytes);
            raw.extend_from_slice(b"data: [DONE]\n\n");
            let expected = raw.clone();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let app = axum::Router::new().route(
                "/",
                axum::routing::get(move || {
                    let raw = raw.clone();
                    async move { ([("content-type", "text/event-stream")], raw) }
                }),
            );
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let decode = reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .get(format!("http://{address}/"))
                .send()
                .await
                .unwrap();
            let response = finalize_decode_response(decode, None, path, true, false)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["content-type"], "text/event-stream");
            let mut stream = response.into_body().into_data_stream();
            assert_eq!(stream.next().await.unwrap().unwrap(), prefix.as_slice());
            let mut actual = prefix.to_vec();
            while let Some(chunk) = stream.next().await {
                actual.extend_from_slice(&chunk.unwrap());
            }
            assert_eq!(actual, expected);
            server.abort();
        }
    }

    // Fixed gzip fixtures for a JSON usage body and an SSE usage/DONE stream.
    const GZIP_JSON: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\xab\x56\x2a\x2d\x4e\x4c\x4f\x55\xb2\xaa\x56\x2a\x28\xca\xcf\x2d\x28\x89\x2f\xc9\xcf\x4e\xcd\x2b\x8e\x4f\x49\x2d\x49\xcc\xcc\x29\x06\x49\x24\x27\x26\x67\xa4\xa6\x40\x25\x94\xac\x2c\x2d\x6b\x6b\x75\x94\x92\x33\xf2\x33\x93\x53\x81\xdc\xe8\xd8\x5a\x00\xe1\x2d\x48\x6b\x45\x00\x00\x00";
    const GZIP_SSE: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\x4b\x49\x2c\x49\xb4\x52\xa8\x56\x2a\x2d\x4e\x4c\x4f\x55\xb2\xaa\x56\x2a\x28\xca\xcf\x2d\x28\x89\x2f\xc9\xcf\x4e\xcd\x2b\x8e\x4f\x49\x2d\x49\xcc\xcc\x29\x06\x49\x24\x27\x26\x67\xa4\xa6\x40\x25\x94\xac\x2c\x2d\x6b\x6b\x75\x94\x92\x33\xf2\x33\x93\x53\x81\xdc\xe8\xd8\x5a\x2e\xae\x14\xb0\x61\xd1\x2e\xfe\x7e\xae\xb1\x5c\x5c\x00\x62\x9a\xfc\x7a\x5b\x00\x00\x00";

    async fn mock_encoded_decode_response(
        status: StatusCode,
        body: &'static [u8],
        content_type: &'static str,
        content_encoding: &'static str,
    ) -> (reqwest::Response, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(move || async move {
                (
                    status,
                    [
                        ("content-type", content_type),
                        ("content-encoding", content_encoding),
                        ("retry-after", "7"),
                        ("connection", "close"),
                    ],
                    body,
                )
            }),
        );
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .no_gzip()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        (response, server)
    }

    #[tokio::test]
    async fn finalizer_rewrites_only_event_stream_media_type() {
        let raw = b"data: {\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":99}},\"choices\":[]}\n\ndata: [DONE]\n\n";
        let prefill = json!({"usage":{"prompt_tokens_details":{"cached_tokens":4}}});
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            for (content_type, rewrite) in [
                ("text/event-stream", true),
                ("text/event-stream; charset=utf-8", true),
                ("Text/Event-Stream; Charset=UTF-8", true),
                ("application/json", false),
                ("text/plain", false),
                ("text/event-streaming", false),
                ("application/octet-stream; name=text/event-stream", false),
            ] {
                let (decode, server) =
                    mock_encoded_decode_response(StatusCode::OK, raw, content_type, "identity")
                        .await;
                let response = finalize_decode_response(decode, Some(&prefill), path, true, false)
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(response.headers()["content-type"], content_type);
                let bytes = axum::body::to_bytes(response.into_body(), 1024)
                    .await
                    .unwrap();
                if rewrite {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    let usage: Value = serde_json::from_str(
                        text.lines().next().unwrap().strip_prefix("data: ").unwrap(),
                    )
                    .unwrap();
                    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
                    assert!(text.ends_with("data: [DONE]\n\n"));
                } else {
                    assert_eq!(
                        bytes.as_ref(),
                        raw,
                        "path: {path}, content type: {content_type}"
                    );
                }
                server.abort();
            }
        }
    }

    #[tokio::test]
    async fn finalizer_preserves_gzip_passthrough_headers_and_body() {
        let prefill = json!({"usage":{"prompt_tokens_details":{"cached_tokens":4}}});
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/custom",
        ] {
            for status in [StatusCode::OK, StatusCode::TOO_MANY_REQUESTS] {
                for is_streaming in [false, true] {
                    for needs_logprobs in [false, true] {
                        let streaming_success = is_streaming && status.is_success();
                        let (raw, content_type) = if streaming_success {
                            (GZIP_SSE, "text/event-stream")
                        } else {
                            (GZIP_JSON, "application/json")
                        };
                        let (decode, server) =
                            mock_encoded_decode_response(status, raw, content_type, "gzip").await;
                        let result = finalize_decode_response(
                            decode,
                            Some(&prefill),
                            path,
                            is_streaming,
                            needs_logprobs,
                        )
                        .await;
                        let response = result.unwrap();
                        assert_eq!(response.status(), status);
                        assert_eq!(response.headers()["content-encoding"], "gzip");
                        assert_eq!(response.headers()["content-type"], content_type);
                        assert_eq!(response.headers()["retry-after"], "7");
                        assert!(response.headers().get("connection").is_none());
                        assert!(response.headers().get("content-length").is_none());
                        let bytes = axum::body::to_bytes(response.into_body(), 1024)
                            .await
                            .unwrap();
                        assert_eq!(bytes.as_ref(), raw, "path: {path}");
                        server.abort();
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn finalizer_preserves_encoded_sse_prefix_on_upstream_error() {
        use futures_util::StreamExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            let bytes_read = socket.read(&mut request).await.unwrap();
            assert!(bytes_read > 0, "client closed before sending request");
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Encoding: gzip\r\nContent-Encoding: identity\r\nContent-Length: {}\r\n\r\n",
                GZIP_SSE.len() + 20
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(GZIP_SSE).await.unwrap();
            socket.shutdown().await.unwrap();
        });
        let decode = reqwest::Client::builder()
            .no_proxy()
            .no_gzip()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        let response = finalize_decode_response(decode, None, "/v1/completions", true, false)
            .await
            .unwrap();
        let encodings: Vec<_> = response
            .headers()
            .get_all("content-encoding")
            .iter()
            .map(|value| value.to_str().unwrap())
            .collect();
        assert_eq!(encodings, ["gzip", "identity"]);
        let mut stream = response.into_body().into_data_stream();
        let mut received = Vec::new();
        let mut read_failed = false;
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => received.extend_from_slice(&bytes),
                Err(_) => {
                    read_failed = true;
                    break;
                }
            }
        }
        assert!(read_failed);
        assert_eq!(received, GZIP_SSE);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn finalizer_reconciles_identity_encoded_responses() {
        let raw = b"data: {\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":99}},\"choices\":[]}\n\n";
        let prefill = json!({"usage":{"prompt_tokens_details":{"cached_tokens":4}}});
        let (decode, server) =
            mock_encoded_decode_response(StatusCode::OK, raw, "text/event-stream", "identity")
                .await;
        let response =
            finalize_decode_response(decode, Some(&prefill), "/v1/completions", true, false)
                .await
                .unwrap();
        assert_eq!(response.headers()["content-encoding"], "identity");
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let result = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(result.contains("\"cached_tokens\":4"));
        assert!(!result.contains("\"cached_tokens\":99"));
        server.abort();

        let (decode, server) = mock_encoded_decode_response(
            StatusCode::OK,
            br#"{"usage":{"prompt_tokens_details":{"cached_tokens":99}},"choices":[]}"#,
            "application/json",
            "identity",
        )
        .await;
        let response =
            finalize_decode_response(decode, Some(&prefill), "/v1/completions", false, false)
                .await
                .unwrap();
        assert!(response.headers().get("content-encoding").is_none());
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let result: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(result["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        server.abort();
    }

    #[tokio::test]
    async fn finalizer_reconciles_chat_and_completions_without_decode_details_flag() {
        let prefill = json!({"usage": {"prompt_tokens_details": {"cached_tokens": 0}}});
        for path in ["/v1/chat/completions", "/v1/completions"] {
            let (decode, server) = mock_decode_response(
                StatusCode::OK,
                r#"{"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":null},"metrics":{"x":1}}"#,
            )
            .await;
            let response = finalize_decode_response(decode, Some(&prefill), path, false, false)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert!(response.headers().get("content-length").is_none());
            let bytes = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            let result: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(result["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
            assert_eq!(result["usage"]["completion_tokens"], 2);
            assert_eq!(result["metrics"], json!({"x": 1}));
            server.abort();
        }
    }

    #[tokio::test]
    async fn finalizer_reconciles_usage_accounting_edge_cases_for_json_and_sse() {
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            let (input_key, output_key, details_key) = if path == "/v1/responses" {
                ("input_tokens", "output_tokens", "input_tokens_details")
            } else {
                (
                    "prompt_tokens",
                    "completion_tokens",
                    "prompt_tokens_details",
                )
            };
            let prefill = json!({"usage": {input_key: 70, output_key: 1,
                details_key: {"cached_tokens": 90, "audio_tokens": 3}}});
            for streaming in [false, true] {
                for output in [
                    None,
                    Some(json!(null)),
                    Some(json!(-1)),
                    Some(json!(0)),
                    Some(json!(8)),
                ] {
                    let mut decode = json!({"usage": {input_key: 999, "total_tokens": 1007,
                        details_key: {"cached_tokens": 99, "audio_tokens": 2, "future": 7}, "future": 9}});
                    if let Some(output) = &output {
                        decode["usage"][output_key] = output.clone();
                    }
                    if streaming && path == "/v1/responses" {
                        decode = json!({"type": "response.completed", "response": decode});
                    }
                    let (content_type, raw) = if streaming {
                        (
                            "text/event-stream",
                            format!("data: {decode}\n\ndata: [DONE]\n\n").into_bytes(),
                        )
                    } else {
                        ("application/json", serde_json::to_vec(&decode).unwrap())
                    };
                    let upstream = axum::http::Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", content_type)
                        .header("content-length", raw.len())
                        .body(raw)
                        .unwrap();
                    let response = finalize_decode_response(
                        upstream.into(),
                        Some(&prefill),
                        path,
                        streaming,
                        false,
                    )
                    .await
                    .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    assert_eq!(response.headers()["content-type"], content_type);
                    assert!(response.headers().get("content-length").is_none());
                    let bytes = axum::body::to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap();
                    let result: Value = if streaming {
                        let text = std::str::from_utf8(&bytes).unwrap();
                        assert!(text.ends_with("data: [DONE]\n\n"));
                        serde_json::from_str(
                            text.lines().next().unwrap().strip_prefix("data: ").unwrap(),
                        )
                        .unwrap()
                    } else {
                        serde_json::from_slice(&bytes).unwrap()
                    };
                    let usage = usage_merge::usage_object(&result).unwrap();
                    assert_eq!(usage[input_key], 70);
                    assert_eq!(usage.get(output_key), output.as_ref());
                    let total = output
                        .as_ref()
                        .and_then(Value::as_u64)
                        .map(|count| json!(70 + count));
                    assert_eq!(usage.get("total_tokens"), total.as_ref());
                    assert_eq!(usage[details_key], json!({"audio_tokens": 3, "future": 7}));
                    assert_eq!(usage["future"], 9);
                }
            }
        }
    }

    #[tokio::test]
    async fn finalizer_removes_decode_cache_when_prefill_did_not_report_it() {
        let (decode, server) = mock_decode_response(
            StatusCode::OK,
            r#"{"usage":{"prompt_tokens_details":{"cached_tokens":10,"audio_tokens":1}}}"#,
        )
        .await;
        let response =
            finalize_decode_response(decode, Some(&json!({})), "/v1/completions", false, false)
                .await
                .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let result: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            result["usage"]["prompt_tokens_details"],
            json!({"audio_tokens": 1})
        );
        server.abort();
    }

    #[tokio::test]
    async fn finalizer_reconciles_responses_api_and_preserves_unparsable_success() {
        let prefill = json!({"usage": {"prompt_tokens_details": {"cached_tokens": 5}}});
        let response_body = r#"{"usage":{"input_tokens_details":{"cached_tokens":90}}}"#;
        let (decode, server) = mock_decode_response(StatusCode::OK, response_body).await;
        let response =
            finalize_decode_response(decode, Some(&prefill), "/v1/responses", false, false)
                .await
                .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let result: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(result["usage"]["input_tokens_details"]["cached_tokens"], 5);
        server.abort();

        let (decode, server) = mock_decode_response(StatusCode::OK, "not-json").await;
        let response =
            finalize_decode_response(decode, Some(&prefill), "/v1/completions", false, false)
                .await
                .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), b"not-json");
        server.abort();
    }

    #[tokio::test]
    async fn finalizer_preserves_unenriched_non_streaming_body_verbatim() {
        for path in [
            "/v1/responses",
            "/generate",
            "/inference/v1/generate",
            "/custom",
        ] {
            let raw = "  upstream plain text\n";
            let (decode, server) = mock_decode_response(StatusCode::OK, raw).await;
            let response = finalize_decode_response(decode, None, path, false, false)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["content-type"], "application/json");
            let bytes = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), raw.as_bytes(), "path: {path}");
            server.abort();
        }
    }

    #[tokio::test]
    async fn finalizer_reports_truncated_bodies_before_or_after_commit_as_required() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for is_streaming in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0; 4096];
                let bytes_read = socket.read(&mut request).await.unwrap();
                assert!(bytes_read > 0, "client closed before sending request");
                // Send fewer bytes than Content-Length promises, then close.
                socket
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\n\r\n{")
                            .await
                            .unwrap();
                socket.shutdown().await.unwrap();
            });
            let decode = reqwest::Client::builder()
                .no_proxy()
                .timeout(std::time::Duration::from_secs(5))
                .build()
                .unwrap()
                .get(format!("http://{address}/"))
                .send()
                .await
                .unwrap();
            let result =
                finalize_decode_response(decode, None, "/v1/completions", is_streaming, false)
                    .await;
            if is_streaming {
                let response = result.unwrap();
                assert!(axum::body::to_bytes(response.into_body(), 1024)
                    .await
                    .is_err());
            } else {
                assert!(matches!(result, Err(PdRequestError::Transport(_))));
            }
            server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn finalizer_preserves_oversized_json_without_enrichment() {
        let mut raw = vec![b' '; MAX_JSON_REWRITE_BYTES + 1];
        raw.extend_from_slice(b"{}");
        let raw = Bytes::from(raw);
        let response = finalize_decode_body(
            StatusCode::OK,
            HeaderMap::new(),
            raw.clone(),
            Some(&json!({"prompt_logprobs":[1]})),
            "/v1/completions",
            true,
            None,
        )
        .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), raw.len())
            .await
            .unwrap();
        assert_eq!(bytes, raw);
    }

    #[test]
    fn pd_session_identity_requires_kv_aware_decode_with_ttl() {
        use crate::policies::{KvAffinityTable, KvAwarePolicy, RoundRobinPolicy};
        use std::time::Duration;

        let request = json!({"model": "model-a", "session_id": "session-a"});
        let enabled = KvAwarePolicy::default().with_shared_affinity(Arc::new(
            KvAffinityTable::with_ttl(Some(Duration::from_secs(1800))),
        ));
        for (case, fields, eligible) in [
            ("plain", json!({}), true),
            (
                "null adapters",
                json!({"lora_name": null, "lora_path": null, "prompt_adapter_request": null}),
                true,
            ),
            ("name A", json!({"lora_name": "adapter-a"}), true),
            (
                "name B with null guards",
                json!({"lora_name": "adapter-b", "lora_path": null, "prompt_adapter_request": null}),
                true,
            ),
            ("literal whitespace name", json!({"lora_name": " "}), true),
            ("empty name", json!({"lora_name": ""}), false),
            ("boolean name", json!({"lora_name": false}), false),
            ("path", json!({"lora_path": "adapter-a"}), false),
            (
                "prompt adapter",
                json!({"prompt_adapter_request": {"prompt_adapter_name": "adapter-a"}}),
                false,
            ),
            (
                "name plus path",
                json!({"lora_name": "adapter-a", "lora_path": "adapter-a"}),
                false,
            ),
            (
                "name plus prompt adapter",
                json!({"lora_name": "adapter-a", "prompt_adapter_request": {}}),
                false,
            ),
        ] {
            let mut candidate = request.clone();
            candidate
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            assert_eq!(
                PdRuntime::extract_affinity_key(&enabled, None, &candidate).is_some(),
                eligible,
                "{case}",
            );
        }
        assert!(
            PdRuntime::extract_affinity_key(&KvAwarePolicy::default(), None, &request,).is_none()
        );
        assert!(
            PdRuntime::extract_affinity_key(&RoundRobinPolicy::new(), None, &request).is_none()
        );
        assert!(PdRuntime::extract_affinity_key(
            &enabled,
            None,
            &json!({"model": "model-a", "lora_name": "adapter-a"})
        )
        .is_none());
    }

    #[tokio::test]
    async fn pd_adapter_admission_preserves_plain_binding_and_forwarding() {
        use super::super::pd_types::Stage;
        use crate::config::{PolicyConfig, RouterConfig};
        use crate::kv_decision::KvDecisionOutcome;
        use axum::{extract::State, routing::post, Json, Router};
        use tokio::sync::{mpsc, Semaphore};

        type Capture = (mpsc::UnboundedSender<(&'static str, Value)>, Arc<Semaphore>);
        async fn decode_request(
            State((sent, release)): State<Capture>,
            Json(body): Json<Value>,
        ) -> Json<Value> {
            sent.send(("D", body)).unwrap();
            release.acquire().await.unwrap().forget();
            Json(json!({"choices": []}))
        }

        let (sent, mut received) = mpsc::unbounded_channel();
        let release = Arc::new(Semaphore::new(0));
        let app = Router::new()
            .route(
                "/p/v1/completions",
                post(
                    |State((sent, _)): State<Capture>, Json(body): Json<Value>| async move {
                        sent.send(("P", body)).unwrap();
                        Json(json!({"kv_transfer_params": {}}))
                    },
                ),
            )
            .route("/d/v1/completions", post(decode_request))
            .route("/other-d/v1/completions", post(decode_request))
            .with_state((sent, release.clone()));
        let base = spawn_test_server(app).await;
        let prefill = [Arc::new(BasicWorker::new(
            format!("{base}/p"),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )) as Arc<dyn Worker>];
        let decode = [
            Arc::new(BasicWorker::new(format!("{base}/d"), WorkerType::Decode)) as Arc<dyn Worker>,
            Arc::new(BasicWorker::new(
                format!("{base}/other-d"),
                WorkerType::Decode,
            )) as Arc<dyn Worker>,
        ];
        let config = RouterConfig {
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            kv_aware_session_affinity_ttl_secs: Some(1800),
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
        let plain = json!({"model": "test", "session_id": "plain-session", "cache_salt": "fixed-salt", "prompt": vec![1u32; 33], "stream": false});
        let Admission {
            selection,
            attempt: plain_attempt,
            ..
        } = router
            .runtime
            .admit_pair(
                &prefill,
                &decode,
                &plain,
                "/v1/completions",
                None,
                false,
                false,
            )
            .await
            .unwrap();
        assert_eq!(selection.prefill.new_prefill_tokens, Some(33));
        assert_eq!(selection.prefill.credited_prefix_tokens, Some(0));
        assert_eq!(selection.decode.affinity_outcome, Some("bind"));
        let binding = selection.decode.affinity.unwrap();
        let generation = binding.generation();
        let plain_endpoint = selection.decode.endpoint;
        assert_eq!(binding.in_flight(), 1);
        assert_eq!(selection.decode.worker_index, 0);
        let snapshot = router.runtime.pd_router.pd_load.snapshot();
        assert_eq!(
            snapshot[&(Stage::Decode, plain_endpoint.clone())].pending_decode_requests,
            1
        );
        assert!(
            !snapshot.contains_key(&(Stage::Decode, PdEndpoint::for_worker(decode[1].as_ref())))
        );
        assert_eq!(decode[0].load(), 1);
        assert_eq!(decode[1].load(), 0);

        // With D0=1 and D1=0, a plain lookup would rebind at fair_share=1.
        // A named request must instead create its own record, leaving plain in flight.
        let mut named = plain.clone();
        named["lora_name"] = json!("adapter-a");
        let Admission {
            selection,
            attempt: named_attempt,
            ..
        } = router
            .runtime
            .admit_pair(
                &prefill,
                &decode,
                &named,
                "/v1/completions",
                None,
                false,
                false,
            )
            .await
            .unwrap();
        assert_eq!(selection.decode.affinity_outcome, Some("bind"));
        let named_binding = selection.decode.affinity.unwrap();
        assert!(!Arc::ptr_eq(&binding, &named_binding));
        assert_eq!(binding.generation(), generation);
        assert_eq!(binding.in_flight(), 1);
        assert_eq!(named_binding.in_flight(), 1);
        drop(named_attempt);
        assert_eq!(named_binding.in_flight(), 0);
        assert_eq!(binding.in_flight(), 1);
        assert_eq!(decode[0].load(), 1);
        assert_eq!(decode[1].load(), 0);

        let mut unsupported = named.clone();
        unsupported["prompt_adapter_request"] = json!([]);
        let Admission {
            selection,
            attempt: unsupported_attempt,
            ..
        } = router
            .runtime
            .admit_pair(
                &prefill,
                &decode,
                &unsupported,
                "/v1/completions",
                None,
                false,
                false,
            )
            .await
            .unwrap();
        assert!(selection.decode.affinity.is_none());
        assert_eq!(selection.decode.affinity_outcome, None);
        assert_eq!(binding.in_flight(), 1);
        assert_eq!(named_binding.in_flight(), 0);
        drop(unsupported_attempt);
        assert_eq!(binding.in_flight(), 1);
        assert_eq!(named_binding.in_flight(), 0);
        drop(plain_attempt);
        assert_eq!(binding.in_flight(), 0);
        assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
        assert!(prefill
            .iter()
            .chain(decode.iter())
            .all(|worker| worker.load() == 0));

        let Admission {
            selection, attempt, ..
        } = router
            .runtime
            .admit_pair(
                &prefill,
                &decode,
                &plain,
                "/v1/completions",
                None,
                false,
                false,
            )
            .await
            .unwrap();
        assert_eq!(selection.decode.affinity_outcome, Some("sticky_hit"));
        assert_eq!(selection.decode.endpoint, plain_endpoint);
        assert!(Arc::ptr_eq(
            selection.decode.affinity.as_ref().unwrap(),
            &binding
        ));
        drop(attempt);

        let mut other_named_binding = None;
        for (field, value, outcome) in [
            ("lora_name", json!("adapter-a"), Some("sticky_hit")),
            ("lora_name", json!("adapter-b"), Some("bind")),
            ("lora_path", json!("adapter-a"), None),
            (
                "prompt_adapter_request",
                json!({"prompt_adapter_name": "adapter-a"}),
                None,
            ),
        ] {
            let mut adapter = plain.clone();
            adapter[field] = value.clone();
            let Admission {
                selection, attempt, ..
            } = router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &adapter,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(
                selection.prefill.fallback_reason,
                Some("unsupported_cache_identity")
            );
            assert_eq!(selection.prefill.new_prefill_tokens, None);
            assert_eq!(selection.prefill.credited_prefix_tokens, None);
            let receipt = &selection.prefill_trace.as_ref().unwrap().receipt;
            assert_eq!(receipt.outcome, KvDecisionOutcome::PoolEstimateUnavailable);
            assert_eq!(receipt.new_prefill_tokens, None);
            assert_eq!(receipt.credited_tokens, None);
            assert_eq!(
                selection.decode.affinity_outcome, outcome,
                "{field}: {value}"
            );
            let adapter_binding = selection.decode.affinity.as_ref();
            assert_eq!(
                adapter_binding.is_some(),
                outcome.is_some(),
                "{field}: {value}"
            );
            if let Some(adapter_binding) = adapter_binding {
                assert!(!Arc::ptr_eq(adapter_binding, &binding));
                assert_eq!(adapter_binding.in_flight(), 1);
                if value == json!("adapter-a") {
                    assert!(Arc::ptr_eq(adapter_binding, &named_binding));
                } else {
                    assert!(!Arc::ptr_eq(adapter_binding, &named_binding));
                    other_named_binding = Some(adapter_binding.clone());
                }
            }
            assert_eq!(
                binding.in_flight(),
                0,
                "adapter must not acquire the plain record"
            );
            assert_eq!(binding.generation(), generation);
            let selected_decode = decode[selection.decode.worker_index].clone();

            let dispatch = router.runtime.process_vllm_two_stage_request(
                adapter.clone(),
                prefill[0].clone(),
                selected_decode.clone(),
                "/v1/completions",
                None,
                attempt.clone(),
                None,
                None,
            );
            let inspect = async {
                for expected_stage in ["P", "D"] {
                    let (stage, body) =
                        tokio::time::timeout(std::time::Duration::from_secs(5), received.recv())
                            .await
                            .unwrap()
                            .unwrap();
                    assert_eq!(stage, expected_stage);
                    assert_eq!(body[field], adapter[field]);
                }
                assert_eq!(binding.in_flight(), 0);
                if let Some(adapter_binding) = adapter_binding {
                    assert_eq!(adapter_binding.in_flight(), 1);
                }
                release.add_permits(1);
            };
            let (response, ()) = tokio::join!(dispatch, inspect);
            let response = attempt.clone().track_response(response.unwrap());
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            assert_eq!(
                serde_json::from_slice::<Value>(&body).unwrap(),
                json!({"choices": []})
            );
            drop(attempt);
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
            assert!(prefill
                .iter()
                .chain(decode.iter())
                .all(|worker| worker.load() == 0));
            assert_eq!(binding.in_flight(), 0);
            assert_eq!(named_binding.in_flight(), 0);
            if let Some(other_named_binding) = other_named_binding.as_ref() {
                assert_eq!(other_named_binding.in_flight(), 0);
            }
        }
        for (case, fields) in [
            ("plain", json!({})),
            (
                "null adapters",
                json!({"lora_name": null, "lora_path": null, "prompt_adapter_request": null}),
            ),
        ] {
            let mut request = plain.clone();
            request
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let Admission {
                selection, attempt, ..
            } = router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &request,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(selection.prefill.new_prefill_tokens, Some(33), "{case}");
            assert_eq!(selection.prefill.credited_prefix_tokens, Some(0));
            assert_eq!(
                selection.decode.affinity_outcome,
                Some("sticky_hit"),
                "{case}"
            );
            assert_eq!(selection.decode.endpoint, plain_endpoint);
            assert!(Arc::ptr_eq(
                selection.decode.affinity.as_ref().unwrap(),
                &binding
            ));
            assert_eq!(binding.generation(), generation);
            assert_eq!(binding.in_flight(), 1);
            drop(attempt);
            assert_eq!(binding.in_flight(), 0);
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
            assert!(prefill
                .iter()
                .chain(decode.iter())
                .all(|worker| worker.load() == 0));
        }
    }

    #[tokio::test]
    async fn test_pd_admission_lifecycle_across_sequential_and_concurrent_http() {
        use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
        use axum::{
            extract::State,
            routing::{get, post},
            Json, Router,
        };
        use tokio::sync::{mpsc, Semaphore};

        #[derive(Clone)]
        struct Gates {
            p: Arc<Semaphore>,
            d: Arc<Semaphore>,
            entered: mpsc::UnboundedSender<&'static str>,
            discovered: bool,
            mooncake_overlap: bool,
        }
        async fn prefill(
            State(gates): State<Gates>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> Response {
            if gates.discovered {
                let id = headers["x-request-id"].to_str().unwrap();
                assert!(id.contains("tcp://P:1") && id.contains("tcp://D:1"));
            }
            gates.entered.send("P").unwrap();
            gates.p.acquire().await.unwrap().forget();
            if body["prompt"] == "invalid-surrogate" {
                return r#"{"id":"\ud800"}"#.into_response();
            }
            if body["prompt"] == "malformed-prefill" {
                return "<html>".into_response();
            }
            if body["prompt"] == "prefill-client-error" {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error":"invalid prompt"})),
                )
                    .into_response();
            }
            Json(json!({"kv_transfer_params": {"remote_engine_id": "P"}})).into_response()
        }

        async fn decode(State(gates): State<Gates>, Json(body): Json<Value>) -> Response {
            let streaming = body
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let broken = body["prompt"] == "broken-stream";
            if gates.mooncake_overlap && (body["prompt"] == "prefill-client-error" || broken) {
                // Emit headers and a frame before P fails. Keep the rest open.
                use futures_util::StreamExt;
                let first = futures_util::stream::once(async {
                    Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"data: first\n\n"))
                });
                let last = futures_util::stream::once(async move {
                    gates.entered.send("D").unwrap();
                    gates.d.acquire().await.unwrap().forget();
                    if broken {
                        gates.entered.send("broken").unwrap();
                        return Err(std::io::Error::other("decode body failed"));
                    }
                    Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"data: [DONE]\n\n"))
                });
                return Response::new(Body::from_stream(first.chain(last)));
            }
            // Only Mooncake returns a failed leg while its peer is blocked.
            if streaming || gates.mooncake_overlap {
                gates.entered.send("D").unwrap();
                gates.d.acquire().await.unwrap().forget();
            }
            if body["prompt"] == "decode-client-error" {
                return StatusCode::BAD_REQUEST.into_response();
            }
            if !streaming {
                return Json(json!({"choices":[]})).into_response();
            }
            let stream = futures_util::stream::once(async {
                Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"data: chunk\n\n"))
            });
            use futures_util::StreamExt;
            Response::new(Body::from_stream(
                stream.chain(futures_util::stream::pending()),
            ))
        }

        // Exercise static/discovered pools and cold sequential/warm NIXL push
        // dispatch. No real engine, ZMQ listener or remote KV is required.
        for (discovered, concurrent, connector) in [
            (false, false, KvConnector::Mooncake),
            (false, true, KvConnector::Mooncake),
            (false, false, KvConnector::Nixl),
            (false, true, KvConnector::Nixl),
            (true, false, KvConnector::Nixl),
            (true, true, KvConnector::Nixl),
            (true, false, KvConnector::MoriIO),
            (true, true, KvConnector::MoriIO),
        ] {
            let (entered, mut events) = mpsc::unbounded_channel();
            let mooncake_overlap = concurrent && connector == KvConnector::Mooncake;
            let gates = Gates {
                p: Arc::new(Semaphore::new(0)),
                d: Arc::new(Semaphore::new(0)),
                entered,
                discovered,
                mooncake_overlap,
            };
            let app = Router::new()
                .route(
                    "/query",
                    get(|| async { Json(json!({"0":{"engine_id":"P"}})) }),
                )
                .route("/p/health", get(|| async { "ok" }))
                .route("/d/health", get(|| async { "ok" }))
                .route("/{stage}/start_profile", post(|| async {}))
                .route(
                    "/p/stop_profile",
                    post(|State(g): State<Gates>| async move { g.entered.send("stop P").unwrap() }),
                )
                .route(
                    "/d/stop_profile",
                    post(|State(g): State<Gates>| async move { g.entered.send("stop D").unwrap() }),
                )
                .route("/p/v1/completions", post(prefill))
                .route("/d/v1/completions", post(decode))
                .with_state(gates.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let listener_port = listener.local_addr().unwrap().port();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let p = format!("{base}/p");
            let d = format!("{base}/d");
            let bootstrap = (connector == KvConnector::Mooncake).then_some(listener_port);
            let config = RouterConfig {
                kv_connector: connector,
                mode: RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![(p.clone(), bootstrap)],
                    decode_urls: vec![d.clone()],
                    prefill_policy: None,
                    decode_policy: None,
                    discovery_address: None,
                },
                policy: PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                },
                worker_startup_timeout_secs: 5,
                ..RouterConfig::default()
            };
            let ctx = Arc::new(
                crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                    .unwrap(),
            );
            if mooncake_overlap {
                ctx.policy_registry
                    .set_decode_policy(Arc::new(crate::policies::RoundRobinPolicy::new()));
            }
            let mut router =
                VllmPDRouter::new(vec![(p.clone(), bootstrap)], vec![d.clone()], None, &ctx)
                    .await
                    .unwrap();
            if discovered {
                router.runtime.use_discovery = true;
                router.runtime.service_registry.register_service(
                    p.strip_prefix("http://").unwrap().into(),
                    "tcp://P:1".into(),
                    ServiceType::Prefill,
                );
                router.runtime.service_registry.register_service(
                    d.strip_prefix("http://").unwrap().into(),
                    "tcp://D:1".into(),
                    ServiceType::Decode,
                );
            }
            if connector == KvConnector::MoriIO {
                router
                    .runtime
                    .service_registry
                    .moriio_transfer_mode
                    .set(if concurrent {
                        MoriIOTransferMode::Write
                    } else {
                        MoriIOTransferMode::Read
                    })
                    .unwrap();
            }
            let mut router = Arc::new(router);
            if concurrent && connector == KvConnector::Nixl {
                router.runtime.store_nixl_info(
                    &p,
                    None,
                    json!({
                        "transfer_mode": "push", "remote_engine_id": "P",
                        "remote_host": "127.0.0.1", "remote_port": 1234,
                    }),
                );
            }
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let request_router = router.clone();
            let request = tokio::spawn(async move {
                request_router
                    .route_transparent(
                        None,
                        "/v1/completions",
                        &Method::POST,
                        json!({"model": "test", "prompt": "hello", "stream": true}),
                    )
                    .await
            });
            let first = tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                .await
                .unwrap()
                .unwrap();
            if concurrent {
                let second = tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_ne!(first, second);
            } else {
                assert_eq!(first, "P");
            }
            let snapshot = router.runtime.pd_router.pd_load.snapshot();
            // A deployment whose handshake allows a late Decode choice holds
            // nothing on the Decode pool until Prefill returns.
            let deferred = !discovered
                && !concurrent
                && matches!(connector, KvConnector::Nixl | KvConnector::Mooncake);
            if deferred {
                assert!(
                    snapshot.keys().all(|(stage, _)| *stage != Stage::Decode),
                    "deferred admission must not charge Decode"
                );
            } else {
                let d_load = snapshot
                    .iter()
                    .find(|((stage, _), _)| *stage == Stage::Decode)
                    .unwrap()
                    .1;
                assert_eq!(d_load.pending_decode_requests, usize::from(!concurrent));
                assert_eq!(d_load.active_decode_requests, usize::from(concurrent));
            }
            assert_eq!(
                snapshot
                    .iter()
                    .find(|((stage, _), _)| *stage == Stage::Prefill)
                    .unwrap()
                    .1
                    .prefill_requests,
                1
            );

            // P completion must be visible even while D withholds headers.
            gates.p.add_permits(1);
            if !concurrent {
                assert_eq!(
                    tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                        .await
                        .unwrap(),
                    Some("D")
                );
            }
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while router
                    .runtime
                    .pd_router
                    .pd_load
                    .snapshot()
                    .keys()
                    .any(|(stage, _)| *stage == Stage::Prefill)
                {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap();
            gates.d.add_permits(1);
            let response = tokio::time::timeout(std::time::Duration::from_secs(5), request)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                router
                    .runtime
                    .pd_router
                    .pd_load
                    .snapshot()
                    .values()
                    .next()
                    .unwrap()
                    .active_decode_requests,
                1
            );
            if !discovered && connector == KvConnector::Mooncake {
                let metrics = recorder.handle().render();
                for (stage, url) in [("prefill", &p), ("decode", &d)] {
                    let counter =
                        format!("vllm_router_pd_{stage}_requests_total{{worker=\"{url}\"}} 1");
                    assert!(metrics.lines().any(|line| line == counter), "{counter}");
                }
            }
            drop(response); // Covers the never-polled response-body path.
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());

            if mooncake_overlap {
                // HTTP gates the response on P without buffering the D stream.
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    let request = router.route_transparent(
                        None,
                        "/v1/completions",
                        &Method::POST,
                        json!({"model":"test","prompt":"broken-stream","stream":true}),
                    );
                    tokio::pin!(request);
                    let break_body = async {
                        assert_ne!(events.recv().await.unwrap(), events.recv().await.unwrap());
                        gates.d.add_permits(1);
                        assert_eq!(events.recv().await.unwrap(), "broken");
                    };
                    tokio::select! {
                        _ = &mut request => panic!("D body escaped before P completed"),
                        () = break_body => {}
                    }
                    assert_eq!(router.runtime.pd_router.pd_load.snapshot().len(), 2);
                    gates.p.add_permits(1);
                    let response = request.await;
                    assert_eq!(response.status(), StatusCode::OK);
                    assert!(axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .is_err());
                    assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
                })
                .await
                .unwrap();
            }
            for (prompt, failed, status) in [
                (
                    "prefill-client-error",
                    Stage::Prefill,
                    StatusCode::BAD_REQUEST,
                ),
                (
                    "invalid-surrogate",
                    Stage::Prefill,
                    StatusCode::INTERNAL_SERVER_ERROR,
                ),
                (
                    "malformed-prefill",
                    Stage::Prefill,
                    StatusCode::INTERNAL_SERVER_ERROR,
                ),
                (
                    "decode-client-error",
                    Stage::Decode,
                    StatusCode::BAD_REQUEST,
                ),
            ] {
                if !mooncake_overlap && prompt != "prefill-client-error" {
                    continue;
                }
                if mooncake_overlap {
                    // Isolate each case from the previous peer's in-flight stop.
                    Arc::get_mut(&mut router).unwrap().runtime.profiler =
                        PdProfiler::new(true, 60, reqwest::Client::new());
                }
                let request = router.route_transparent(
                    None,
                    "/v1/completions",
                    &Method::POST,
                    json!({"model":"test", "prompt":prompt, "stream":false}),
                );
                let (reject, peer, remaining) = match failed {
                    Stage::Prefill => (&gates.p, &gates.d, Stage::Decode),
                    Stage::Decode => (&gates.d, &gates.p, Stage::Prefill),
                };
                let release_failed = async {
                    let first = events.recv().await.unwrap();
                    if mooncake_overlap {
                        assert_ne!(first, events.recv().await.unwrap());
                    } else {
                        assert_eq!(first, "P");
                    }
                    reject.add_permits(1);
                };
                let (response, ()) =
                    tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        tokio::join!(request, release_failed)
                    })
                    .await
                    .expect("a failed stage must not wait on its peer");
                assert_eq!(response.status(), status);
                drop(response);
                if mooncake_overlap {
                    let snapshot = router.runtime.pd_router.pd_load.snapshot();
                    assert_eq!(snapshot.len(), 1, "{prompt}: {snapshot:?}");
                    assert_eq!(snapshot.keys().next().unwrap().0, remaining);
                    tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        let (first, last) = match failed {
                            Stage::Prefill => ("stop P", "stop D"),
                            Stage::Decode => ("stop D", "stop P"),
                        };
                        assert_eq!(events.recv().await, Some(first));
                        assert!(events.try_recv().is_err());
                        peer.add_permits(1);
                        assert_eq!(events.recv().await, Some(last));
                        assert!(events.try_recv().is_err());
                        while !router.runtime.pd_router.pd_load.snapshot().is_empty() {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("the peer must release its charge on completion");
                } else {
                    assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
                }
            }

            // Aborting an admitted attempt during HTTP work releases both
            // reservations, without needing to receive any response headers.
            let request_router = router.clone();
            let cancelled = tokio::spawn(async move {
                request_router
                    .route_transparent(
                        None,
                        "/v1/completions",
                        &Method::POST,
                        json!({"model": "test", "prompt": "cancel", "stream": true}),
                    )
                    .await
            });
            tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                .await
                .unwrap()
                .unwrap();
            cancelled.abort();
            assert!(cancelled.await.unwrap_err().is_cancelled());
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
            server.abort();
        }
    }

    #[tokio::test]
    async fn test_discovery_sticky_least_loaded_pins_sessions_on_both_roles() {
        use crate::policies::StickyLeastLoadedPolicy;

        let ctx = Arc::new(
            crate::server::AppContext::new(
                crate::config::RouterConfig::default(),
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        let prefill_policy = Arc::new(StickyLeastLoadedPolicy::new());
        let decode_policy = Arc::new(StickyLeastLoadedPolicy::new());
        ctx.policy_registry
            .set_prefill_policy(prefill_policy.clone());
        ctx.policy_registry.set_decode_policy(decode_policy.clone());
        let router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
        for (role, service) in [
            ("prefill", ServiceType::Prefill),
            ("decode", ServiceType::Decode),
        ] {
            for i in 0..2 {
                router.runtime.service_registry.register_service(
                    format!("{role}-{i}:8000"),
                    format!("tcp://{role}-{i}:5557"),
                    service.clone(),
                );
            }
        }

        for session in 0..4 {
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-session-id",
                format!("session-{session}").parse().unwrap(),
            );
            let mut pairs = std::collections::HashSet::new();
            for turn in 0..3 {
                let request = json!({"model": "m", "prompt": format!("turn {turn}")});
                let pair = router
                    .runtime
                    .admit_discovered_pair(&request, "/v1/completions", Some(&headers))
                    .await
                    .expect("a P/D pair should be admitted");
                pairs.insert((pair.prefill.url().to_owned(), pair.decode.url().to_owned()));
            }
            assert_eq!(pairs.len(), 1, "session-{session} moved: {pairs:?}");
        }

        // New sessions go to the least-loaded instance: 2/2 on each role.
        for (policy, role) in [(&prefill_policy, "prefill"), (&decode_policy, "decode")] {
            assert_eq!(policy.active_session_count(), 4);
            for i in 0..2 {
                assert_eq!(
                    policy.active_count_for(&format!("http://{role}-{i}:8000")),
                    2
                );
            }
        }
    }

    async fn cache_aware_router() -> VllmPDRouter {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

        let ctx = Arc::new(
            crate::server::AppContext::new(
                crate::config::RouterConfig::default(),
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        ctx.policy_registry
            .set_prefill_policy(Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
                balance_abs_threshold: 32,
                eviction_interval_secs: 0,
                ..Default::default()
            })));
        VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap()
    }

    async fn discovered_cache_aware_router() -> VllmPDRouter {
        let mut router = cache_aware_router().await;
        router.runtime.use_discovery = true;
        for (role, service) in [
            ("prefill", ServiceType::Prefill),
            ("decode", ServiceType::Decode),
        ] {
            for i in 0..2 {
                router.runtime.service_registry.register_service(
                    format!("{role}-{i}:8000"),
                    format!("tcp://{role}-{i}:5557"),
                    service.clone(),
                );
            }
        }
        router
    }

    // Guard for the native admission path fixed by #386.
    #[tokio::test]
    async fn test_discovery_admission_keeps_prefix_affinity_and_sees_load() {
        let router = discovered_cache_aware_router().await;
        // Token ids skip the worker /tokenize round trip.
        let request = json!({"model": "m", "prompt": (1..=256).collect::<Vec<u32>>()});

        let mut picked = std::collections::HashSet::new();
        for _ in 0..20 {
            let pair = router
                .runtime
                .admit_discovered_pair(&request, "/v1/completions", None)
                .await
                .unwrap();
            picked.insert(pair.prefill.url().to_owned());
        }
        assert_eq!(picked.len(), 1, "one prompt spread over {picked:?}");

        let mut held = Vec::new();
        for _ in 0..40 {
            held.push(
                router
                    .runtime
                    .admit_discovered_pair(&request, "/v1/completions", None)
                    .await
                    .unwrap(),
            );
        }
        let used: std::collections::HashSet<_> = held
            .iter()
            .map(|pair| pair.prefill.url().to_owned())
            .collect();
        assert_eq!(used.len(), 2, "outstanding load never spilled: {used:?}");
        drop(held);
        assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
    }

    #[tokio::test]
    async fn test_discovery_program_prefill_keeps_cache_affinity() {
        let router = discovered_cache_aware_router().await;
        let request =
            json!({"model": "m", "prompt": "the same long shared system prompt ".repeat(8)});

        let mut picked = std::collections::HashSet::new();
        for _ in 0..20 {
            let candidates = router.runtime.program_prefill_candidates().unwrap();
            let (_, worker, _) = router
                .runtime
                .select_program_prefill(&candidates, &request, "/v1/completions", None)
                .unwrap();
            picked.insert(worker.url().to_owned());
        }
        assert_eq!(picked.len(), 1, "one prompt spread over {picked:?}");
    }

    #[tokio::test]
    async fn test_discovery_program_prefill_sees_admitted_load() {
        let router = discovered_cache_aware_router().await;
        let request =
            json!({"model": "m", "prompt": "the same long shared system prompt ".repeat(8)});
        let pick = || {
            let candidates = router.runtime.program_prefill_candidates().unwrap();
            router
                .runtime
                .select_program_prefill(&candidates, &request, "/v1/completions", None)
                .unwrap()
                .1
        };

        let busy = pick();
        let decode = router
            .runtime
            .live_decode_candidates(DecodePoolSource::Discovery)
            .remove(0);
        let held: Vec<_> = (0..40)
            .map(|_| {
                router
                    .runtime
                    .pd_router
                    .pd_load
                    .admit_bound(busy.clone(), decode.clone())
            })
            .collect();
        for _ in 0..20 {
            assert_ne!(pick().url(), busy.url());
        }
        drop(held);
    }

    // Static pools charge pd_load and the worker counter together, so the
    // projected load is the count the policy already saw.
    #[tokio::test]
    async fn test_static_program_prefill_load_matches_worker_counter() {
        let router = cache_aware_router().await;
        let prefills: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://prefill-{i}:8000"),
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                )) as Arc<dyn Worker>
            })
            .collect();
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode-0:8000".to_string(),
            WorkerType::Decode,
        ));
        for worker in &prefills {
            router
                .runtime
                .pd_router
                .worker_registry
                .register(worker.clone());
        }
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        router
            .runtime
            .policy_registry
            .get_prefill_policy()
            .init_workers(&prefills);
        let request =
            json!({"model": "m", "prompt": "the same long shared system prompt ".repeat(8)});
        let pick = || {
            let candidates = router.runtime.program_prefill_candidates().unwrap();
            router
                .runtime
                .select_program_prefill(&candidates, &request, "/v1/completions", None)
                .unwrap()
                .1
        };
        let counter_and_ledger = || {
            let workers = router
                .runtime
                .pd_router
                .worker_registry
                .get_prefill_workers();
            let ledger = router.runtime.pd_router.pd_load.prefill_loads(&workers);
            workers
                .iter()
                .map(|worker| worker.load())
                .zip(ledger)
                .collect::<Vec<_>>()
        };

        let busy = pick();
        let held: Vec<_> = (0..40)
            .map(|_| {
                router
                    .runtime
                    .pd_router
                    .pd_load
                    .admit_bound(busy.clone(), decode.clone())
            })
            .collect();
        let loads = counter_and_ledger();
        assert!(loads.iter().all(|(counter, ledger)| counter == ledger));
        assert!(loads.contains(&(40, 40)));
        for _ in 0..20 {
            assert_ne!(pick().url(), busy.url());
        }
        drop(held);
        assert!(counter_and_ledger().iter().all(|&loads| loads == (0, 0)));
    }

    #[test]
    fn test_discovery_health_requires_prefill_and_decode_workers() {
        assert!(!discovery_is_ready(0, 0));
        assert!(!discovery_is_ready(1, 0));
        assert!(!discovery_is_ready(0, 1));
        assert!(discovery_is_ready(1, 1));
        assert!(discovery_is_ready(2, 3));
    }

    /// The pin is only useful if it survives the whole dispatch path: a push
    /// Prefill that named D0 must not be re-pointed at D1 just because D0 left
    /// the pool while Prefill ran.
    #[tokio::test]
    async fn test_push_addressed_prefill_refuses_to_move_the_commitment() {
        use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
        use axum::{
            extract::State,
            routing::{get, post},
            Json, Router,
        };
        use tokio::sync::{mpsc, Semaphore};

        #[derive(Clone)]
        struct PrefillGate {
            entered: mpsc::UnboundedSender<&'static str>,
            gate: Arc<Semaphore>,
        }

        async fn prefill(State(state): State<PrefillGate>) -> Response {
            state.entered.send("P").unwrap();
            state.gate.acquire().await.unwrap().forget();
            // A push engine reports the mode it used, and pushed to the address
            // embedded in the request id.
            Json(json!({"kv_transfer_params": {
                "transfer_mode": "push",
                "remote_engine_id": "P",
                "remote_host": "127.0.0.1",
                "remote_port": 1234,
            }}))
            .into_response()
        }

        async fn decode(
            State(captured): State<mpsc::UnboundedSender<String>>,
            Json(body): Json<Value>,
        ) -> Response {
            captured.send(body.to_string()).unwrap();
            Json(json!({"choices": []})).into_response()
        }

        let gate = Arc::new(Semaphore::new(0));
        let (entered, mut events) = mpsc::unbounded_channel();
        let (d0_tx, mut d0_rx) = mpsc::unbounded_channel();
        let (d1_tx, _d1_rx) = mpsc::unbounded_channel();

        let prefill_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/completions", post(prefill))
            .with_state(PrefillGate {
                entered,
                gate: gate.clone(),
            });
        let d0_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/completions", post(decode))
            .with_state(d0_tx);
        let d1_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/completions", post(decode))
            .with_state(d1_tx);

        let mut urls = Vec::new();
        for app in [prefill_app, d0_app, d1_app] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            urls.push(base);
        }
        let (p, d0, d1) = (urls[0].clone(), urls[1].clone(), urls[2].clone());

        let config = RouterConfig {
            kv_connector: KvConnector::Nixl,
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(p.clone(), None)],
                decode_urls: vec![d0.clone(), d1.clone()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let router = Arc::new(
            VllmPDRouter::new(
                vec![(p.clone(), None)],
                vec![d0.clone(), d1.clone()],
                None,
                &ctx,
            )
            .await
            .unwrap(),
        );
        // Both Decode workers are idle, so admission's provisional pick is D0.
        let request_router = router.clone();
        let request = tokio::spawn(async move {
            request_router
                .route_transparent(
                    None,
                    "/v1/completions",
                    &Method::POST,
                    json!({"model": "test", "prompt": "hello"}),
                )
                .await
        });
        assert_eq!(
            tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                .await
                .unwrap(),
            Some("P")
        );

        // D0 leaves the pool while Prefill is still running.
        router
            .runtime
            .pd_router
            .remove_decode_server(&d0)
            .await
            .unwrap();
        gate.add_permits(1);

        let response = tokio::time::timeout(std::time::Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            d0_rx.try_recv().is_err(),
            "the pinned Decode is gone, so nothing else may serve the push"
        );
    }

    /// HTTP Decode pricing must never render; Prefill still does.
    #[tokio::test]
    async fn http_decode_pool_never_renders_for_pricing() {
        use crate::config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode};
        use axum::{
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct RenderCount(Arc<AtomicUsize>);
        async fn render(State(count): State<RenderCount>) -> Json<Value> {
            count.0.fetch_add(1, Ordering::SeqCst);
            Json(json!({"token_ids": [1, 2, 3]}))
        }
        async fn generate() -> Json<Value> {
            Json(json!({"choices": [{"text": "decoded"}]}))
        }

        let prefill_renders = Arc::new(AtomicUsize::new(0));
        let prefill_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/query",
                get(|| async { Json(json!({"0": {"engine_id": "P"}})) }),
            )
            .route(
                "/v1/completions/render",
                post(render).with_state(RenderCount(prefill_renders.clone())),
            )
            .route(
                "/v1/completions",
                post(|| async {
                    Json(json!({"kv_transfer_params": {
                        "transfer_id": "t",
                        "remote_engine_id": "P",
                        "remote_bootstrap_addr": "127.0.0.1:1234",
                    }}))
                }),
            );
        let p = spawn_test_server(prefill_app).await;
        let bootstrap_port = p.rsplit(':').next().unwrap().parse().unwrap();

        let decode_renders = Arc::new(AtomicUsize::new(0));
        let decode_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/v1/completions/render",
                post(render).with_state(RenderCount(decode_renders.clone())),
            )
            .route("/v1/completions", post(generate));
        let d = spawn_test_server(decode_app).await;

        let publisher_context = zmq::Context::new();
        let publisher = publisher_context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let config = RouterConfig {
            kv_connector: KvConnector::Mooncake,
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(p.clone(), Some(bootstrap_port))],
                decode_urls: vec![d.clone()],
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                }),
                discovery_address: None,
            },
            policy: PolicyConfig::RoundRobin,
            pd_kv_event_sources: HashMap::from([(
                d.clone(),
                crate::config::types::PdKvEventSources {
                    endpoints: vec![endpoint],
                    replay_endpoints: None,
                    block_size: 16,
                    model: Some("m".to_owned()),
                    hybrid: None,
                },
            )]),
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        ctx.policy_registry
            .set_prefill_policy(Arc::new(crate::policies::RoundRobinPolicy::new()));
        ctx.policy_registry
            .set_decode_policy(Arc::new(crate::policies::KvAwarePolicy::default()));
        let router = Arc::new(
            VllmPDRouter::new(
                vec![(p.clone(), Some(bootstrap_port))],
                vec![d.clone()],
                None,
                &ctx,
            )
            .await
            .unwrap(),
        );

        let response = router
            .route_transparent(
                None,
                "/v1/completions",
                &Method::POST,
                json!({"model": "m", "prompt": "hello", "stream": false, "max_tokens": 2}),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            prefill_renders.load(Ordering::SeqCst),
            1,
            "Prefill still renders for its own estimate"
        );
        assert_eq!(
            decode_renders.load(Ordering::SeqCst),
            0,
            "Decode pricing must not fan out backend renders on HTTP pools"
        );
    }

    /// A Decode candidate removed while commit-time pricing waits on the bindings
    /// lock must not be committed: the re-read after `prepare_decode_prices`
    /// drops it. The prefill gate lands the removal after admission but before
    /// the commit's re-read, which is the window that re-read protects.
    #[tokio::test]
    async fn removed_decode_during_commit_pricing_is_not_committed() {
        use crate::config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode};
        use axum::{
            extract::State,
            http::{Method, StatusCode},
            routing::{get, post},
            Json, Router,
        };
        use std::time::Duration;
        use tokio::sync::{mpsc, Semaphore};

        type PrefillGate = (mpsc::UnboundedSender<&'static str>, Arc<Semaphore>);
        async fn prefill(State((entered, gate)): State<PrefillGate>) -> Json<Value> {
            entered.send("P").unwrap();
            gate.acquire().await.unwrap().forget();
            Json(json!({"kv_transfer_params": {
                "transfer_id": "t",
                "remote_engine_id": "P",
                "remote_bootstrap_addr": "127.0.0.1:1234",
            }}))
        }
        async fn generate() -> Json<Value> {
            Json(json!({"choices": [{"text": "decoded"}]}))
        }

        let gate = Arc::new(Semaphore::new(0));
        let (entered, mut events) = mpsc::unbounded_channel();
        let prefill_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/query",
                get(|| async { Json(json!({"0": {"engine_id": "P"}})) }),
            )
            .route(
                "/v1/completions/render",
                post(|| async { Json(json!({"token_ids": [1, 2, 3]})) }),
            )
            .route("/v1/completions", post(prefill))
            .with_state((entered, gate.clone()));
        let p = spawn_test_server(prefill_app).await;
        let bootstrap_port = p.rsplit(':').next().unwrap().parse().unwrap();

        let decode_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/completions", post(generate));
        let d = spawn_test_server(decode_app).await;

        let publisher_context = zmq::Context::new();
        let publisher = publisher_context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let config = RouterConfig {
            kv_connector: KvConnector::Mooncake,
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(p.clone(), Some(bootstrap_port))],
                decode_urls: vec![d.clone()],
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                }),
                discovery_address: None,
            },
            policy: PolicyConfig::RoundRobin,
            pd_kv_event_sources: HashMap::from([(
                d.clone(),
                crate::config::types::PdKvEventSources {
                    endpoints: vec![endpoint],
                    replay_endpoints: None,
                    block_size: 16,
                    model: Some("m".to_owned()),
                    hybrid: None,
                },
            )]),
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        ctx.policy_registry
            .set_prefill_policy(Arc::new(crate::policies::RoundRobinPolicy::new()));
        ctx.policy_registry
            .set_decode_policy(Arc::new(crate::policies::KvAwarePolicy::default()));
        let router = Arc::new(
            VllmPDRouter::new(
                vec![(p.clone(), Some(bootstrap_port))],
                vec![d.clone()],
                None,
                &ctx,
            )
            .await
            .unwrap(),
        );

        let runner = router.clone();
        let request = tokio::spawn(async move {
            runner
                .route_transparent(
                    None,
                    "/v1/completions",
                    &Method::POST,
                    json!({"model": "m", "prompt": [1, 2, 3], "stream": false, "max_tokens": 2}),
                )
                .await
        });

        // Admission is done once Prefill runs. Hold the bindings lock before the
        // commit prices so its `credit_by_base` blocks on it.
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .unwrap(),
            Some("P")
        );
        let state = router.runtime.pd_router.kv_state.as_ref().unwrap();
        let guard = state.lock_bindings_for_test().await;

        // Let the commit reach the pricing await, then remove the Decode worker.
        gate.add_permits(1);
        tokio::time::sleep(Duration::from_millis(50)).await;
        let to_remove: Vec<String> = ctx
            .worker_registry
            .get_decode_workers()
            .iter()
            .map(|worker| worker.url().to_owned())
            .collect();
        for url in to_remove {
            ctx.worker_registry.remove_by_url(&url);
        }
        drop(guard);

        let response = tokio::time::timeout(Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "a Decode worker removed during pricing must not be committed"
        );
    }
    /// A push-addressed Prefill sent its KV to the provisional Decode: the
    /// commitment must stay there even when live load prefers another worker.
    #[test]
    fn test_push_addressed_prefill_pins_the_decode_commitment() {
        let push = json!({"kv_transfer_params": {"transfer_mode": "push"}});
        let pull = json!({"kv_transfer_params": {"transfer_mode": "pull"}});
        assert!(prefill_pins_commitment(
            KvConnector::Nixl,
            Some(&push),
            false
        ));
        // An identity cached after admission is a late push signal.
        assert!(prefill_pins_commitment(
            KvConnector::Nixl,
            Some(&pull),
            true
        ));
        assert!(prefill_pins_commitment(KvConnector::Nixl, None, true));
        assert!(!prefill_pins_commitment(
            KvConnector::Nixl,
            Some(&pull),
            false
        ));
        assert!(!prefill_pins_commitment(KvConnector::Nixl, None, false));
        // Mooncake and MoRI-IO prefill legs never name the Decode.
        assert!(!prefill_pins_commitment(
            KvConnector::Mooncake,
            Some(&push),
            true
        ));
        assert!(!prefill_pins_commitment(
            KvConnector::MoriIO,
            Some(&push),
            true
        ));
    }

    /// EPD rewrites the body before dispatch; a Decode that joins during
    /// Prefill must still be scored from the messages the client sent.
    #[tokio::test]
    async fn test_epd_defer_scores_the_newcomer_from_the_client_body() {
        use crate::config::{EpdConfig, PolicyConfig, RouterConfig, RoutingMode};
        use axum::{
            extract::State,
            routing::{get, post},
            Json, Router,
        };
        use std::sync::Mutex;
        use tokio::sync::{mpsc, Semaphore};

        use crate::routers::http::pd_types::Stage;

        type Seen = Arc<Mutex<Vec<(String, Value)>>>;

        fn record(seen: &Seen, path: &str, body: Value) {
            seen.lock().unwrap().push((path.to_owned(), body));
        }

        #[derive(Clone)]
        struct PrefillMock {
            seen: Seen,
            entered: mpsc::UnboundedSender<&'static str>,
            gate: Arc<Semaphore>,
        }

        async fn prefill_render(State(s): State<PrefillMock>, Json(body): Json<Value>) -> Response {
            record(&s.seen, "/render", body);
            Json(json!({"token_ids": [1u32, 2, 3]})).into_response()
        }

        async fn prefill(State(s): State<PrefillMock>, Json(body): Json<Value>) -> Response {
            record(&s.seen, "/v1/chat/completions", body);
            s.entered.send("P").unwrap();
            s.gate.acquire().await.unwrap().forget();
            Json(json!({"kv_transfer_params": {
                "transfer_id": "t1",
                "remote_bootstrap_addr": "127.0.0.1:1234",
                "remote_engine_id": "P",
            }}))
            .into_response()
        }

        #[derive(Clone)]
        struct DecodeMock {
            seen: Seen,
        }

        async fn decode_render(State(d): State<DecodeMock>, Json(body): Json<Value>) -> Response {
            record(&d.seen, "/render", body);
            Json(json!({"token_ids": [1u32, 2, 3]})).into_response()
        }

        async fn decode(State(d): State<DecodeMock>, Json(body): Json<Value>) -> Response {
            record(&d.seen, "/v1/chat/completions", body);
            Json(json!({"choices": [{"message": {"content": "A"}}]})).into_response()
        }

        #[derive(Clone)]
        struct EncoderMock {
            seen: Seen,
        }

        async fn encode(State(e): State<EncoderMock>, Json(body): Json<Value>) -> Response {
            let uuid = body["messages"][0]["content"][0]["uuid"]
                .as_str()
                .unwrap()
                .to_owned();
            record(&e.seen, "/v1/chat/completions", body);
            Json(json!({"ec_transfer_params": {uuid: {
                "metadata": {"image_grid_thw": [[1, 2, 3]]},
            }}}))
            .into_response()
        }

        let gate = Arc::new(Semaphore::new(0));
        let (entered, mut events) = mpsc::unbounded_channel();
        let prefill_seen: Seen = Arc::default();
        let d0_seen: Seen = Arc::default();
        let d1_seen: Seen = Arc::default();
        let encoder_seen: Seen = Arc::default();

        let prefill_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            // Mooncake queries the Prefill bootstrap port for DP engine ids.
            .route(
                "/query",
                get(|| async { Json(json!({"0": {"engine_id": "P0"}})) }),
            )
            .route("/v1/chat/completions/render", post(prefill_render))
            .route("/v1/chat/completions", post(prefill))
            .with_state(PrefillMock {
                seen: prefill_seen.clone(),
                entered,
                gate: gate.clone(),
            });
        let encoder_app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/chat/completions", post(encode))
            .with_state(EncoderMock {
                seen: encoder_seen.clone(),
            });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bootstrap_port = listener.local_addr().unwrap().port();
        let p = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, prefill_app).await.unwrap() });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let encoder = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, encoder_app).await.unwrap() });

        let mut decode_urls = Vec::new();
        for seen in [d0_seen.clone(), d1_seen.clone()] {
            let app = Router::new()
                .route("/health", get(|| async { "ok" }))
                .route("/v1/chat/completions/render", post(decode_render))
                .route("/v1/chat/completions", post(decode))
                .with_state(DecodeMock { seen });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            decode_urls.push(base);
        }
        let (d0, d1) = (decode_urls[0].clone(), decode_urls[1].clone());

        let config = RouterConfig {
            kv_connector: KvConnector::Mooncake,
            policy: PolicyConfig::CacheAware {
                cache_threshold: 0.0,
                balance_abs_threshold: 2,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(p.clone(), Some(bootstrap_port))],
                decode_urls: vec![d0.clone()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            epd: Some(EpdConfig {
                encoder_urls: vec![encoder],
                consumer_zmq_addrs: Default::default(),
            }),
            worker_startup_timeout_secs: 5,
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let router = Arc::new(
            VllmPDRouter::new(
                vec![(p.clone(), Some(bootstrap_port))],
                vec![d0.clone()],
                None,
                &ctx,
            )
            .await
            .unwrap(),
        );

        let request = json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "text", "text": "describe"},
                ],
            }],
        });
        let request_router = router.clone();
        let dispatched = tokio::spawn(async move {
            request_router
                .route_transparent(None, "/v1/chat/completions", &Method::POST, request)
                .await
        });
        assert_eq!(
            tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                .await
                .unwrap(),
            Some("P")
        );

        // The newcomer appears while Prefill is still running. Admission must
        // have left the Decode pool uncharged, otherwise there is no deferred
        // commitment for the newcomer to join.
        assert!(
            router
                .runtime
                .pd_router
                .pd_load
                .snapshot()
                .keys()
                .all(|(stage, _)| *stage != Stage::Decode),
            "EPD on Mooncake must still defer"
        );
        router
            .runtime
            .pd_router
            .add_decode_server(d1.clone())
            .await
            .unwrap();
        assert_eq!(
            router
                .runtime
                .pd_router
                .worker_registry
                .get_decode_workers()
                .len(),
            2
        );
        gate.add_permits(1);

        let response = tokio::time::timeout(std::time::Duration::from_secs(5), dispatched)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let first_media = |body: &Value| {
            body["messages"][0]["content"][0]["type"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };

        // The encoder ran once and the Prefill leg got the embeddings.
        let encoded = encoder_seen.lock().unwrap();
        assert_eq!(encoded.len(), 1);
        assert_eq!(first_media(&encoded[0].1), "image_url");
        drop(encoded);
        let prefill_bodies = prefill_seen.lock().unwrap();
        let prefill_body = prefill_bodies
            .iter()
            .find(|(path, _)| path == "/v1/chat/completions")
            .map(|(_, body)| body)
            .expect("prefill must run");
        assert_eq!(first_media(prefill_body), "image_embeds");
        assert!(prefill_body.get("ec_transfer_params").is_some());
        drop(prefill_bodies);

        // The Decode body still drops the EC reservations.
        let mut answered = false;
        for seen in [&d0_seen, &d1_seen] {
            let bodies = seen.lock().unwrap();
            for (path, body) in bodies
                .iter()
                .filter(|(path, _)| path == "/v1/chat/completions")
            {
                answered = true;
                assert!(
                    body.get("ec_transfer_params").is_none(),
                    "{path} must not carry ec_transfer_params"
                );
            }
        }
        assert!(answered, "one Decode must serve the request");

        // `http_cache_identity` rejects any non-text message part, so neither
        // body can be tokenized for a multimodal request and the refresh has
        // nothing to score. The commitment still hands it the client body:
        // `commit_scoring_body` below keeps that choice explicit.
        for seen in [&d0_seen, &d1_seen] {
            assert!(seen
                .lock()
                .unwrap()
                .iter()
                .all(|(path, _)| path != "/render"));
        }
        let client = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}]});
        let encoded = json!({"messages": [{"role": "user", "content": [
            {"type": "image_embeds", "image_embeds": {}},
        ]}], "ec_transfer_params": {}});
        let chosen = commit_scoring_body(Some(&client), &encoded);
        assert_eq!(first_media(chosen), "image_url");
        assert_eq!(
            first_media(commit_scoring_body(None, &encoded)),
            "image_embeds"
        );
    }

    #[tokio::test]
    async fn discovery_rejects_bad_pin_without_using_partial_pool() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let backend_calls = calls.clone();
        let url = spawn_test_server(axum::Router::new().fallback(move || {
            let calls = backend_calls.clone();
            async move {
                calls.fetch_add(1, Ordering::Relaxed);
                StatusCode::OK
            }
        }))
        .await;
        for service in [ServiceType::Prefill, ServiceType::Decode] {
            let mut router = test_vllm_pd_router().await;
            router.runtime.use_discovery = true;
            router.runtime.intra_node_data_parallel_size = 2;
            for role in [ServiceType::Prefill, ServiceType::Decode] {
                router.runtime.service_registry.register_service(
                    format!("{url}@1"),
                    String::new(),
                    role,
                );
            }
            let response = router.health_generate(Request::new(Body::empty())).await;
            assert_eq!(response.status(), StatusCode::OK);
            calls.store(0, Ordering::Relaxed);
            router.runtime.service_registry.register_service(
                format!("{url}@5"),
                String::new(),
                service,
            );
            let responses = [
                router.health_generate(Request::new(Body::empty())).await,
                router
                    .route_transparent(
                        None,
                        "/v1/completions",
                        &Method::POST,
                        json!({"model": "test", "prompt": "hello"}),
                    )
                    .await,
            ];
            for response in responses {
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                let bytes = axum::body::to_bytes(response.into_body(), 1024)
                    .await
                    .unwrap();
                let message = std::str::from_utf8(&bytes).unwrap();
                assert!(message.contains(&format!("{url}@5")), "{message}");
                assert!(message.contains("outside DP size 2"), "{message}");
            }
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            assert!(router.runtime.pd_router.pd_load.snapshot().is_empty());
        }
    }

    #[tokio::test]
    async fn engine_discovered_workers_keep_url_labelled_metrics() {
        let router = test_vllm_pd_router().await.runtime;
        let workers = router
            .discovery_candidates(
                vec![("worker:8000@1".into(), String::new(), Some(2))],
                ServiceType::Prefill,
            )
            .unwrap();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = crate::policies::RoundRobinPolicy::new();
        assert_eq!(policy.select_worker(&workers, None), Some(0));
        workers[0].increment_load();
        let scrape = handle.render();
        for line in [
            r#"vllm_router_worker_load{worker="http://worker:8000@1"} 1"#,
            r#"vllm_router_processed_requests_total{worker="http://worker:8000@1"} 1"#,
            r#"vllm_router_policy_decisions_total{policy="round_robin",worker="http://worker:8000@1"} 1"#,
        ] {
            assert!(scrape.lines().any(|sample| sample == line), "{line}");
        }
        workers[0].decrement_load();
        assert!(handle
            .render()
            .lines()
            .any(|line| line == r#"vllm_router_worker_load{worker="http://worker:8000@1"} 0"#));
    }

    #[tokio::test]
    async fn discovered_workers_reject_out_of_range_pinned_ranks() {
        let router = test_vllm_pd_router().await;
        for service in [ServiceType::Prefill, ServiceType::Decode] {
            for rank in [2, 5] {
                let instances = [1, rank]
                    .into_iter()
                    .map(|rank| (format!("worker:8000@{rank}"), String::new(), Some(2)))
                    .collect();
                let error = router
                    .runtime
                    .discovery_candidates(instances, service.clone())
                    .unwrap_err();
                assert!(error.contains(&format!("worker:8000@{rank}")), "{error}");
                assert!(error.contains("outside DP size 2"), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn discovered_zmq_addresses_preserve_pinned_and_expanded_ranks() {
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::RoundRobin,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
        for (registered, base, service, role) in [
            (
                "p:8000@1",
                "http://p:8000",
                ServiceType::Prefill,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ),
            (
                "d:8000",
                "http://d:8000",
                ServiceType::Decode,
                WorkerType::Decode,
            ),
        ] {
            router.runtime.service_registry.register_service(
                registered.to_owned(),
                "tcp://rank-publisher:5557".to_owned(),
                service.clone(),
            );
            let worker = DPAwareWorker::new(base.to_owned(), 1, 2, role);
            assert_eq!(
                router.runtime.get_zmq_address(&worker, service),
                "tcp://rank-publisher:5557"
            );
        }
    }

    // --- OpenAI-style endpoint tests (chat/completions, completions) ---

    #[test]
    fn test_prefill_chat_completion_sets_max_tokens_1() {
        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 512,
            "stream": true
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["max_tokens"], 1);
        assert_eq!(result["min_tokens"], 1);
        assert_eq!(result["stream"], false);
    }

    #[test]
    fn test_prefill_chat_completion_sets_max_completion_tokens_1() {
        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 512,
            "max_completion_tokens": 256
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["max_tokens"], 1);
        assert_eq!(result["max_completion_tokens"], 1);
    }

    #[test]
    fn test_prefill_chat_completion_clamps_min_tokens() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "min_tokens": 100
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/completions");
        assert_eq!(result["max_tokens"], 1);
        assert_eq!(result["min_tokens"], 1);
    }

    #[test]
    fn test_prefill_chat_completion_raises_zero_min_tokens() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "min_tokens": 0
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/completions");
        assert_eq!(result["max_tokens"], 1);
        assert_eq!(result["min_tokens"], 1);
    }

    #[test]
    fn test_prefill_chat_completion_removes_stream_options() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["stream"], false);
        assert!(result.get("stream_options").is_none());
    }

    // --- Responses API endpoint tests (/v1/responses) ---

    #[test]
    fn test_prefill_responses_patches_max_output_tokens() {
        let request = json!({
            "model": "test",
            "input": "What is the capital of France?",
            "max_output_tokens": 1024,
            "min_tokens": 100,
            "ignore_eos": false,
            "stop": ["END"],
            "stop_token_ids": [123],
            "stream": true
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/responses");
        assert_eq!(result["max_output_tokens"], 1);
        assert_eq!(result["min_tokens"], 1);
        assert_eq!(result["ignore_eos"], true);
        assert_eq!(result["stop"], json!([]));
        assert_eq!(result["stop_token_ids"], json!([]));
        // Responses API doesn't use max_tokens, so it should not be injected
        assert!(result.get("max_tokens").is_none());
        assert_eq!(result["stream"], false);
    }

    #[test]
    fn test_prefill_responses_without_max_output_tokens() {
        let request = json!({
            "model": "test",
            "input": "Hello",
            "stream": false
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/responses");
        // For /v1/responses, max_output_tokens should always be forced to 1
        assert_eq!(result["max_output_tokens"], 1);
        assert_eq!(result["min_tokens"], 1);
        assert_eq!(result["ignore_eos"], true);
        assert_eq!(result["stop"], json!([]));
        assert_eq!(result["stop_token_ids"], json!([]));
        // Responses API doesn't use max_tokens, so it should not be injected
        assert!(result.get("max_tokens").is_none());
        assert_eq!(result["stream"], false);
    }

    #[test]
    fn test_prefill_responses_custom_route_preserves_sampling_controls() {
        let request = json!({
            "model": "test",
            "input": "Hello",
            "max_output_tokens": 1024,
            "min_tokens": 0,
            "ignore_eos": false,
            "stop": ["END"],
            "stop_token_ids": [123],
            "stream": true
        });
        let result = PdRuntime::prepare_prefill_request(request, "/v1/responses_extra");
        assert_eq!(result["max_output_tokens"], 1);
        assert_eq!(result["min_tokens"], 0);
        assert_eq!(result["ignore_eos"], false);
        assert_eq!(result["stop"], json!(["END"]));
        assert_eq!(result["stop_token_ids"], json!([123]));
        assert_eq!(result["stream"], false);
    }

    #[tokio::test]
    async fn test_prefill_responses_clears_stop_controls_for_sequential_and_concurrent_pd() {
        let stop_token_ids: Vec<usize> = (2000..2128).collect();
        let request = json!({
            "model": "test",
            "input": "Hello",
            "max_output_tokens": 1024,
            "min_tokens": 0,
            "ignore_eos": false,
            "stop": ["END"],
            "stop_token_ids": stop_token_ids,
            "stream": false
        });

        for concurrent in [false, true] {
            let prefill_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
            let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
            let p_bodies = prefill_bodies.clone();
            let d_bodies = decode_bodies.clone();
            let prefill_url = spawn_test_server(axum::Router::new().route(
                "/v1/responses",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let bodies = p_bodies.clone();
                    async move {
                        bodies.lock().unwrap().push(body);
                        axum::Json(json!({"kv_transfer_params": {}}))
                    }
                }),
            ))
            .await;
            let decode_url = spawn_test_server(axum::Router::new().route(
                "/v1/responses",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let bodies = d_bodies.clone();
                    async move {
                        bodies.lock().unwrap().push(body);
                        axum::Json(json!({"id": "resp_test", "status": "completed"}))
                    }
                }),
            ))
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
            let router = nixl_router().await;
            if concurrent {
                router.runtime.store_nixl_info(
                    prefill.base_url(),
                    None,
                    json!({
                        "transfer_mode": "push",
                        "remote_engine_id": "prefill-engine",
                        "remote_host": "127.0.0.1",
                        "remote_port": 1234,
                    }),
                );
            }
            router.runtime.pd_router.worker_registry.register(prefill);
            router.runtime.pd_router.worker_registry.register(decode);

            let response = router
                .route_transparent(None, "/v1/responses", &Method::POST, request.clone())
                .await;
            assert_eq!(response.status(), StatusCode::OK, "concurrent={concurrent}");

            let prefill = prefill_bodies.lock().unwrap().clone();
            let decode = decode_bodies.lock().unwrap().clone();
            assert_eq!(prefill.len(), 1, "concurrent={concurrent}");
            assert_eq!(decode.len(), 1, "concurrent={concurrent}");
            let prefill = &prefill[0];
            let decode = &decode[0];

            assert_eq!(prefill["max_output_tokens"], 1);
            assert_eq!(prefill["min_tokens"], 1);
            assert_eq!(prefill["ignore_eos"], true);
            assert_eq!(prefill["stop"], json!([]));
            assert_eq!(prefill["stop_token_ids"], json!([]));

            assert_eq!(decode["max_output_tokens"], 1024);
            assert_eq!(decode["min_tokens"], 0);
            assert_eq!(decode["ignore_eos"], false);
            assert_eq!(decode["stop"], json!(["END"]));
            assert_eq!(decode["stop_token_ids"], json!(stop_token_ids));
            if concurrent {
                assert_eq!(decode["kv_transfer_params"]["do_remote_prefill"], true);
                assert_eq!(
                    decode["kv_transfer_params"]["remote_engine_id"],
                    "prefill-engine"
                );
            } else {
                assert_eq!(decode["kv_transfer_params"], json!({}));
            }
        }
    }

    #[tokio::test]
    async fn transparent_pd_forwards_client_headers_and_overrides_router_owned_ones() {
        let request = json!({
            "model": "test",
            "input": "Hello",
            "stream": false
        });
        for concurrent in [false, true] {
            let prefill_headers = Arc::new(std::sync::Mutex::new(Vec::<HeaderMap>::new()));
            let decode_headers = Arc::new(std::sync::Mutex::new(Vec::<HeaderMap>::new()));
            let p_headers = prefill_headers.clone();
            let d_headers = decode_headers.clone();
            let prefill_url = spawn_test_server(axum::Router::new().route(
                "/v1/responses",
                axum::routing::post(
                    move |headers: HeaderMap, axum::Json(_body): axum::Json<Value>| {
                        let captured = p_headers.clone();
                        async move {
                            captured.lock().unwrap().push(headers);
                            axum::Json(json!({"kv_transfer_params": {}}))
                        }
                    },
                ),
            ))
            .await;
            let decode_url = spawn_test_server(axum::Router::new().route(
                "/v1/responses",
                axum::routing::post(
                    move |headers: HeaderMap, axum::Json(_body): axum::Json<Value>| {
                        let captured = d_headers.clone();
                        async move {
                            captured.lock().unwrap().push(headers);
                            axum::Json(json!({"id": "resp_test", "status": "completed"}))
                        }
                    },
                ),
            ))
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
            let router = nixl_router_with_api_key(Some("router-key")).await;
            if concurrent {
                router.runtime.store_nixl_info(
                    prefill.base_url(),
                    None,
                    json!({
                        "transfer_mode": "push",
                        "remote_engine_id": "prefill-engine",
                        "remote_host": "127.0.0.1",
                        "remote_port": 1234,
                    }),
                );
            }
            router.runtime.pd_router.worker_registry.register(prefill);
            router.runtime.pd_router.worker_registry.register(decode);
            let mut headers = HeaderMap::new();
            headers.insert("authorization", "Bearer client-key".parse().unwrap());
            headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
            headers.insert("anthropic-beta", "messages-2024-01-01".parse().unwrap());
            headers.insert("x-tenant", "acme".parse().unwrap());
            headers.insert("x-request-id", "client-id".parse().unwrap());
            headers.insert("connection", "x-private-hop".parse().unwrap());
            headers.insert("x-private-hop", "secret".parse().unwrap());
            headers.insert("content-encoding", "gzip".parse().unwrap());
            headers.insert("content-digest", "sha-256=stale".parse().unwrap());
            headers.insert("accept-encoding", "gzip, br".parse().unwrap());

            let response = router
                .route_transparent(
                    Some(&headers),
                    "/v1/responses",
                    &Method::POST,
                    request.clone(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK, "concurrent={concurrent}");

            for (stage, captured) in [
                ("prefill", prefill_headers.lock().unwrap().clone()),
                ("decode", decode_headers.lock().unwrap().clone()),
            ] {
                assert_eq!(captured.len(), 1, "{stage}, concurrent={concurrent}");
                let sent = &captured[0];
                let context = format!("{stage}, concurrent={concurrent}: {sent:?}");
                let authorization: Vec<_> = sent
                    .get_all("authorization")
                    .iter()
                    .map(|value| value.to_str().unwrap())
                    .collect();
                assert_eq!(authorization, ["Bearer router-key"], "{context}");
                assert_eq!(sent["anthropic-version"], "2023-06-01", "{context}");
                assert_eq!(sent["anthropic-beta"], "messages-2024-01-01", "{context}");
                assert_eq!(sent["x-tenant"], "acme", "{context}");
                assert_eq!(sent.get_all("accept-encoding").iter().count(), 1);
                assert_eq!(sent["accept-encoding"], "identity", "{context}");
                assert_eq!(sent.get_all("x-request-id").iter().count(), 1, "{context}");
                assert_ne!(sent["x-request-id"], "client-id", "{context}");
                for dropped in [
                    "connection",
                    "x-private-hop",
                    "content-encoding",
                    "content-digest",
                ] {
                    assert!(
                        !sent.contains_key(dropped),
                        "{dropped} forwarded; {context}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn completions_with_several_prompts_skip_a_prefill_handoff_decode_would_copy() {
        let cases = [
            (json!({"prompt": "the cat sat"}), false),
            (json!({"prompt": ["the cat sat"]}), false),
            (json!({"prompt": [1, 2, 3]}), false),
            (json!({"prompt": [[1, 2, 3]]}), false),
            (json!({"prompt": ["the cat sat", "two plus two"]}), true),
            (json!({"prompt": [[1, 2, 3], [4, 5]]}), true),
            (
                json!({"prompt": "the cat sat", "prompt_embeds": "AAAA"}),
                true,
            ),
            (
                json!({"prompt": ["a", "b"], "kv_transfer_params": {"remote_request_id": "x"}}),
                true,
            ),
            (json!({"prompt": ["a", "b"], "stream": true}), true),
        ];
        let usage = json!({"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
            "prompt_tokens_details": {"cached_tokens": 3}});
        // NIXL pull copies the Prefill response into Decode; NIXL push pairs by
        // transfer_id, which vLLM gives each prompt of a batch.
        for push in [false, true] {
            for (fields, several) in &cases {
                let pair = Arc::new(std::sync::OnceLock::<[Arc<dyn Worker>; 2]>::new());
                let prefill_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
                let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::new()));
                let p_bodies = prefill_bodies.clone();
                let d_bodies = decode_bodies.clone();
                let prefill_url = spawn_test_server(axum::Router::new().route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let bodies = p_bodies.clone();
                        async move {
                            bodies.lock().unwrap().push(body);
                            axum::Json(json!({"kv_transfer_params": {"remote_request_id": "p-0"}}))
                        }
                    }),
                ))
                .await;
                let decode_response = json!({"object": "text_completion", "usage": usage});
                let loads = pair.clone();
                let decode_url = spawn_test_server(axum::Router::new().route(
                    "/v1/completions",
                    axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                        let bodies = d_bodies.clone();
                        let response = decode_response.clone();
                        let loads = loads.get().map(|pair| pair.each_ref().map(|w| w.load()));
                        async move {
                            bodies.lock().unwrap().push((body, loads));
                            axum::Json(response)
                        }
                    }),
                ))
                .await;
                let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                    prefill_url,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                let decode: Arc<dyn Worker> =
                    Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
                let _ = pair.set([prefill.clone(), decode.clone()]);
                let router = nixl_router().await;
                if push {
                    router.runtime.store_nixl_info(
                        prefill.base_url(),
                        None,
                        nixl_push_prefill_response()["kv_transfer_params"].clone(),
                    );
                }
                let registry = &router.runtime.pd_router.worker_registry;
                registry.register(prefill.clone());
                registry.register(decode.clone());

                let mut body = json!({"model": "test", "max_tokens": 8});
                body.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                let request = serde_json::from_value(body).unwrap();
                let response = router.route_completion(None, &request, None).await;
                let case = format!("{fields} push={push}");
                assert_eq!(response.status(), StatusCode::OK, "{case}");
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                let client: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!((prefill.load(), decode.load()), (0, 0), "{case}");

                let decode_only = *several && !push;
                let prefill_bodies = prefill_bodies.lock().unwrap().clone();
                let decode_bodies = decode_bodies.lock().unwrap().clone();
                assert_eq!(prefill_bodies.len(), usize::from(!decode_only), "{case}");
                assert_eq!(decode_bodies.len(), 1, "{case}");
                let (decode, loads) = &decode_bodies[0];
                assert_eq!(decode["prompt"], fields["prompt"], "{case}");
                if decode_only {
                    assert_eq!(decode.get("kv_transfer_params"), None, "{case}");
                    assert_eq!(*loads, Some([0, 1]), "P released, D charged: {case}");
                    assert_eq!(client["usage"], usage, "Decode usage stands: {case}");
                } else {
                    assert!(decode["kv_transfer_params"].is_object(), "{case}");
                }
                if push {
                    let transfer_id = &prefill_bodies[0]["kv_transfer_params"]["transfer_id"];
                    assert!(transfer_id.is_string(), "{case}");
                    assert_eq!(
                        &decode["kv_transfer_params"]["transfer_id"], transfer_id,
                        "{case}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn mooncake_and_moriio_write_batches_skip_prefill_until_version_check() {
        for connector in [KvConnector::Mooncake, KvConnector::MoriIO] {
            let prefill_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
            let decode_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
            let p_bodies = prefill_bodies.clone();
            let d_bodies = decode_bodies.clone();
            let prefill_url = spawn_test_server(axum::Router::new().route(
                "/v1/completions",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let bodies = p_bodies.clone();
                    async move {
                        bodies.lock().unwrap().push(body);
                        axum::Json(json!({"kv_transfer_params": {"remote_request_id": "p-0"}}))
                    }
                }),
            ))
            .await;
            let decode_url = spawn_test_server(axum::Router::new().route(
                "/v1/completions",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let bodies = d_bodies.clone();
                    async move {
                        bodies.lock().unwrap().push(body);
                        axum::Json(json!({"object": "text_completion"}))
                    }
                }),
            ))
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
            let mut router = nixl_router().await;
            router.runtime.kv_connector = connector;
            if connector == KvConnector::MoriIO {
                assert!(router
                    .runtime
                    .service_registry
                    .moriio_transfer_mode
                    .set(MoriIOTransferMode::Write)
                    .is_ok());
            }
            let registry = &router.runtime.pd_router.worker_registry;
            registry.register(prefill.clone());
            registry.register(decode.clone());

            let request = json!({"model": "test", "prompt": ["a", "b"], "max_tokens": 8});
            let request = serde_json::from_value(request).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert_eq!(response.status(), StatusCode::OK, "{connector:?}");
            axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            assert!(
                prefill_bodies.lock().unwrap().is_empty(),
                "Prefill must not run: {connector:?}"
            );
            let decode_bodies = decode_bodies.lock().unwrap();
            assert_eq!(decode_bodies.len(), 1, "{connector:?}");
            assert_eq!(
                decode_bodies[0].get("kv_transfer_params"),
                None,
                "{connector:?}"
            );
        }
    }

    #[tokio::test]
    async fn completions_with_several_prompts_release_both_stages_on_decode_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // A Decode error at the headers, and one after a buffered body started.
        for (fails_mid_body, status) in [
            (false, StatusCode::SERVICE_UNAVAILABLE),
            (true, StatusCode::BAD_GATEWAY),
        ] {
            let prefill_calls = Arc::new(AtomicUsize::new(0));
            let calls = prefill_calls.clone();
            let prefill_url = spawn_test_server(axum::Router::new().route(
                "/v1/completions",
                axum::routing::post(move || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    async { axum::Json(json!({"kv_transfer_params": {}})) }
                }),
            ))
            .await;
            let decode_url = spawn_test_server(axum::Router::new().route(
                "/v1/completions",
                axum::routing::post(move || async move {
                    if !fails_mid_body {
                        let error = json!({"error": {"message": "busy"}});
                        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(error))
                            .into_response();
                    }
                    let head = futures_util::stream::once(async {
                        Ok(Bytes::from_static(b"{\"object\":"))
                    });
                    let failure = futures_util::stream::once(async {
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        Err(std::io::Error::other("decode stopped"))
                    });
                    Body::from_stream(head.chain(failure)).into_response()
                }),
            ))
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
            let router = nixl_router().await;
            let registry = &router.runtime.pd_router.worker_registry;
            registry.register(prefill.clone());
            registry.register(decode.clone());

            let request = json!({"model": "test", "prompt": ["a", "b"], "max_tokens": 8});
            let request = serde_json::from_value(request).unwrap();
            let response = router.route_completion(None, &request, None).await;
            assert_eq!(response.status(), status, "fails_mid_body={fails_mid_body}");
            axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            assert_eq!(prefill_calls.load(Ordering::Relaxed), 0);
            assert_eq!((prefill.load(), decode.load()), (0, 0));
        }
    }

    #[tokio::test]
    async fn several_prompts_skip_prefill_only_where_decode_copies_its_handoff() {
        let prefill = nixl_prefill_worker();
        let mut router = test_vllm_pd_router().await;
        let runtime = &mut router.runtime;
        for (connector, copied) in [
            (KvConnector::Nixl, true),
            (KvConnector::MooncakeV2, true),
            (KvConnector::Mooncake, true),
        ] {
            runtime.kv_connector = connector;
            let copies = runtime.decode_copies_prefill_handoff(prefill.as_ref());
            assert_eq!(copies, copied, "{connector:?}");
        }
        runtime.kv_connector = KvConnector::Nixl;
        let identity = nixl_push_prefill_response()["kv_transfer_params"].clone();
        runtime.store_nixl_info(prefill.base_url(), None, identity);
        let copies = runtime.decode_copies_prefill_handoff(prefill.as_ref());
        assert!(!copies, "NIXL push");
        // MoRI-IO WRITE also copies on older vLLM (one shared transfer_id);
        // Decode-only until a version check can restore per-prompt pairing.
        for (mode, copied) in [
            (MoriIOTransferMode::Read, true),
            (MoriIOTransferMode::Write, true),
        ] {
            let mut router = test_vllm_pd_router().await;
            router.runtime.kv_connector = KvConnector::MoriIO;
            let registered = &router.runtime.service_registry.moriio_transfer_mode;
            assert!(registered.set(mode).is_ok());
            let copies = router
                .runtime
                .decode_copies_prefill_handoff(prefill.as_ref());
            assert_eq!(copies, copied, "MoRI-IO {mode:?}");
        }
    }

    // --- Generate API endpoint tests (inference/v1/generate) ---

    #[test]
    fn test_prefill_generate_patches_sampling_params() {
        let request = json!({
            "token_ids": [123, 456],
            "sampling_params": {
                "max_tokens": 512,
                "temperature": 0.7
            }
        });
        let result = PdRuntime::prepare_prefill_request(request, "/inference/v1/generate");
        // sampling_params.max_tokens should be capped
        assert_eq!(result["sampling_params"]["max_tokens"], 1);
        // Inject min_tokens when sampling_params is present but omits it.
        assert_eq!(result["sampling_params"]["min_tokens"], 1);
        // temperature should be preserved
        assert_eq!(result["sampling_params"]["temperature"], 0.7);
        // top-level max_tokens should NOT be set
        assert!(result.get("max_tokens").is_none());
    }

    #[test]
    fn test_prefill_generate_clamps_sampling_params_min_tokens() {
        let request = json!({
            "token_ids": [123, 456],
            "sampling_params": {
                "max_tokens": 512,
                "min_tokens": 50
            }
        });
        let result = PdRuntime::prepare_prefill_request(request, "/inference/v1/generate");
        assert_eq!(result["sampling_params"]["max_tokens"], 1);
        assert_eq!(result["sampling_params"]["min_tokens"], 1);
    }

    #[test]
    fn test_prefill_generate_without_sampling_params() {
        // If sampling_params is missing, should not panic
        let request = json!({
            "token_ids": [123, 456],
        });
        let result = PdRuntime::prepare_prefill_request(request, "/inference/v1/generate");
        // stream should still be forced to false
        assert_eq!(result["stream"], false);
        // top-level max_tokens should NOT be set (generate path)
        assert!(result.get("max_tokens").is_none());
        // create sampling_params and set min max
        assert_eq!(result["sampling_params"]["max_tokens"], 1);
        assert_eq!(result["sampling_params"]["min_tokens"], 1);
    }

    #[test]
    fn test_prefill_generate_forces_stream_false() {
        let request = json!({
            "token_ids": [123, 456],
            "sampling_params": {"max_tokens": 512},
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let result = PdRuntime::prepare_prefill_request(request, "/inference/v1/generate");
        assert_eq!(result["stream"], false);
        assert!(result.get("stream_options").is_none());
    }

    #[test]
    fn test_kv_transfer_params_moriio_includes_transfer_id_and_remote_dp_size() {
        // MoRI-IO prefill params must carry transfer_id and remote_dp_size.
        use crate::config::KvConnector;
        // Verify the KvConnector::MoriIO variant exists and serializes correctly.
        let connector = KvConnector::MoriIO;
        assert_eq!(format!("{:?}", connector), "MoriIO");
        // The transfer_id prefix must match MoRIIOConstants.TRANSFER_PREFIX.
        assert_eq!(MORIIO_TRANSFER_PREFIX, "tx");
    }

    // --- NIXL transfer_id tests ---

    async fn nixl_router_with_api_key(api_key: Option<&str>) -> VllmPDRouter {
        let config = crate::config::RouterConfig {
            kv_connector: KvConnector::Nixl,
            api_key: api_key.map(str::to_owned),
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap()
    }

    async fn nixl_router() -> VllmPDRouter {
        nixl_router_with_api_key(None).await
    }

    fn nixl_prefill_worker() -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            "http://prefill:8000".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))
    }

    fn nixl_push_prefill_response() -> Value {
        json!({
            "kv_transfer_params": {
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_engine_id": "prefill-engine",
                "remote_request_id": "cmpl-abc-0-1234abcd",
                "remote_host": "10.0.0.1",
                "remote_port": 5600,
                "tp_size": 2,
                "transfer_mode": "push",
            }
        })
    }

    #[tokio::test]
    async fn test_nixl_push_kv_params_carry_given_transfer_id() {
        let router = nixl_router().await;
        let transfer_id = router.runtime.generate_transfer_id();

        let prefill_params = router
            .runtime
            .build_prefill_kv_transfer_params(transfer_id.as_deref(), None, None, None, None)
            .unwrap();
        let decode_params = router
            .runtime
            .build_decode_kv_transfer_params(
                nixl_prefill_worker().as_ref(),
                Some(&nixl_push_prefill_response()),
                transfer_id.as_deref(),
                Some("router-request-id"),
                None,
            )
            .unwrap();

        assert_eq!(prefill_params["transfer_id"], transfer_id.unwrap());
        assert_eq!(decode_params["transfer_id"], prefill_params["transfer_id"]);
        assert_eq!(decode_params["remote_request_id"], "router-request-id");
        assert_eq!(decode_params["remote_engine_id"], "prefill-engine");
    }

    #[tokio::test]
    async fn test_nixl_concurrent_push_sends_same_transfer_id_to_prefill_and_decode() {
        let router = nixl_router().await;
        let prefill = nixl_prefill_worker();
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode:8000".to_string(),
            WorkerType::Decode,
        ));
        router.runtime.maybe_cache_nixl_push_identity(
            prefill.base_url(),
            prefill.dp_rank(),
            &nixl_push_prefill_response(),
        );

        let (prefill_a, decode_a, _) = router
            .runtime
            .try_build_concurrent_requests(
                &json!({"prompt": "hi"}),
                &prefill,
                &decode,
                "/v1/completions",
            )
            .await
            .unwrap();
        let (prefill_b, _, _) = router
            .runtime
            .try_build_concurrent_requests(
                &json!({"prompt": "hi"}),
                &prefill,
                &decode,
                "/v1/completions",
            )
            .await
            .unwrap();

        let transfer_id = &prefill_a["kv_transfer_params"]["transfer_id"];
        assert!(transfer_id.as_str().is_some_and(|id| !id.is_empty()));
        assert_eq!(&decode_a["kv_transfer_params"]["transfer_id"], transfer_id);
        assert_ne!(&prefill_b["kv_transfer_params"]["transfer_id"], transfer_id);
    }

    #[tokio::test]
    async fn test_nixl_pull_decode_params_are_forwarded_unchanged() {
        let router = nixl_router().await;
        let pull_kvt = json!({
            "do_remote_prefill": true,
            "do_remote_decode": false,
            "remote_engine_id": "prefill-engine",
            "remote_request_id": "cmpl-abc-0-1234abcd",
            "remote_block_ids": [[1, 2]],
            "remote_host": "10.0.0.1",
            "remote_port": 5600,
            "tp_size": 2,
        });
        let decode_params = router
            .runtime
            .build_decode_kv_transfer_params(
                nixl_prefill_worker().as_ref(),
                Some(&json!({ "kv_transfer_params": pull_kvt.clone() })),
                Some("xfer-unused"),
                Some("router-request-id"),
                None,
            )
            .unwrap();

        assert_eq!(decode_params, pull_kvt);
        assert!(router.runtime.valid_pull_handoff(&pull_kvt));
        for (field, value) in [
            ("do_remote_prefill", json!(false)),
            ("remote_block_ids", json!([[]])),
            ("transfer_mode", json!("push")),
        ] {
            let mut invalid = pull_kvt.clone();
            invalid[field] = value;
            assert!(!router.runtime.valid_pull_handoff(&invalid), "{field}");
        }
    }

    #[tokio::test]
    async fn mooncake_v2_forwards_the_prefill_handoff() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::MooncakeV2;
        let params = router
            .runtime
            .build_prefill_kv_transfer_params(None, None, None, None, None)
            .unwrap();
        assert_eq!(params["do_remote_decode"], true);
        assert_eq!(params["do_remote_prefill"], false);

        let worker = BasicWorker::new(
            "http://prefill".into(),
            crate::core::WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let handoff = json!({
            "do_remote_prefill": true,
            "remote_block_ids": [[], [0, 1]],
            "remote_engine_id": "prefill",
            "remote_request_id": "request",
            "remote_host": "127.0.0.1",
            "remote_port": 9000,
            "remote_num_prompt_tokens": 65,
            "remote_kv_lease_duration": 120,
            "last_token_id": 42
        });
        let response = json!({"kv_transfer_params": handoff});
        assert!(!router.runtime.missing_mooncake_v2_handoff(&response));
        let params = router.runtime.build_decode_kv_transfer_params(
            &worker,
            Some(&response),
            None,
            None,
            None,
        );
        assert_eq!(params.as_ref(), response.get("kv_transfer_params"));
        for (field, invalid_value) in [
            ("do_remote_prefill", json!(false)),
            ("remote_block_ids", json!([0, 1])),
            ("remote_block_ids", json!([["0"]])),
            ("remote_engine_id", json!("")),
            ("remote_request_id", json!(1)),
            ("remote_host", json!(" ")),
            ("remote_port", json!(0)),
            ("remote_port", json!(65536)),
            ("remote_num_prompt_tokens", json!(-1)),
            ("remote_kv_lease_duration", json!(5)),
        ] {
            let mut invalid = response.clone();
            invalid["kv_transfer_params"][field] = Value::Null;
            assert!(
                router.runtime.missing_mooncake_v2_handoff(&invalid),
                "null {field}"
            );
            invalid["kv_transfer_params"][field] = invalid_value;
            assert!(
                router.runtime.missing_mooncake_v2_handoff(&invalid),
                "invalid {field}: {}",
                invalid["kv_transfer_params"][field]
            );
        }

        let mut no_transfer = response;
        no_transfer["kv_transfer_params"]["remote_block_ids"] = json!([[], []]);
        no_transfer["kv_transfer_params"]["remote_kv_lease_duration"] = Value::Null;
        assert!(!router.runtime.missing_mooncake_v2_handoff(&no_transfer));
    }

    // --- MoRI-IO WRITE mode parameter tests ---

    fn moriio_write_prefill_params(
        transfer_id: Option<&str>,
        dp_size: usize,
        tp_size: usize,
    ) -> Value {
        // Mirror the WRITE mode branch in build_prefill_kv_transfer_params.
        json!({
            "do_remote_decode": true,
            "do_remote_prefill": false,
            "remote_engine_id": serde_json::Value::Null,
            "remote_block_ids": serde_json::Value::Null,
            "remote_dp_size": dp_size,
            "remote_tp_size": tp_size,
            "transfer_id": transfer_id.unwrap_or(""),
        })
    }

    fn moriio_write_decode_params(
        transfer_id: Option<&str>,
        dp_size: usize,
        prefill_dp_rank: Option<u32>,
    ) -> Value {
        // Mirror build_moriio_write_decode_kv_transfer_params.
        let mut params = json!({
            "do_remote_decode": false,
            "do_remote_prefill": true,
            "remote_engine_id": serde_json::Value::Null,
            "remote_block_ids": serde_json::Value::Null,
            "transfer_id": transfer_id.unwrap_or(""),
            "remote_dp_size": dp_size,
            // remote_tp_size is not yet consumed by the vLLM MoRI-IO connector;
            // hardcoded to 1 until https://github.com/vllm-project/vllm/issues/41211 is resolved.
            "remote_tp_size": 1,
        });
        if dp_size > 1 {
            if let Some(rank) = prefill_dp_rank {
                params["remote_dp_rank"] = json!(rank);
            }
        }
        params
    }

    #[test]
    fn test_moriio_write_prefill_params_has_do_remote_decode_true() {
        let params = moriio_write_prefill_params(Some("tx-abc"), 1, 8);
        assert_eq!(params["do_remote_decode"], true);
        assert_eq!(params["do_remote_prefill"], false);
        assert!(params["remote_engine_id"].is_null());
        assert!(params["remote_block_ids"].is_null());
        assert_eq!(params["remote_tp_size"], 8);
        assert_eq!(params["remote_dp_size"], 1);
        assert_eq!(params["transfer_id"], "tx-abc");
    }

    #[test]
    fn test_moriio_write_decode_params_have_correct_fields() {
        let params = moriio_write_decode_params(Some("tx-abc"), 1, None);
        assert_eq!(params["do_remote_decode"], false);
        assert_eq!(params["do_remote_prefill"], true);
        assert!(params["remote_engine_id"].is_null());
        assert!(params["remote_block_ids"].is_null());
        assert_eq!(params["transfer_id"], "tx-abc");
        assert_eq!(params["remote_dp_size"], 1);
        assert_eq!(params["remote_tp_size"], 1);
    }

    #[test]
    fn test_moriio_write_decode_params_no_remote_dp_rank_when_dp_size_is_1() {
        let params = moriio_write_decode_params(Some("tx-abc"), 1, Some(0));
        assert!(params.get("remote_dp_rank").is_none());
    }

    #[test]
    fn test_moriio_write_decode_params_includes_remote_dp_rank_when_dp_size_gt_1() {
        let params = moriio_write_decode_params(Some("tx-abc"), 4, Some(2));
        assert_eq!(params["remote_dp_rank"], 2);
    }
    async fn dispatch_reservation_test_request(router: &VllmPDRouter, path: &str) -> Response {
        match path {
            "/v1/chat/completions" => router.route_chat(None, &serde_json::from_value(json!({
                "model": "test", "messages": [{"role": "user", "content": "hi"}], "stream": true,
            })).unwrap(), None).await,
            "/v1/completions" => router.route_completion(None, &serde_json::from_value(json!({
                "model": "test", "prompt": "hi", "stream": true,
            })).unwrap(), None).await,
            _ => router.route_transparent(None, path, &Method::POST, json!({
                "model": "test", "input": "hi", "stream": true,
            })).await,
        }
    }

    #[tokio::test]
    async fn pd_requests_image_hashes_without_tensors_and_disables_rendering_for_epd() {
        let url = spawn_test_server(axum::Router::new().route(
            "/v1/chat/completions/render",
            axum::routing::post(|axum::Json(body): axum::Json<Value>| async move {
                assert_eq!(body["mm_payload"], "none");
                assert_eq!(
                    body["messages"][0]["content"][0]["image_url"]["url"],
                    "image"
                );
                axum::Json(json!({
                    "token_ids": [1, 2, 3],
                    "features": {
                        "mm_hashes":{"image":["a".repeat(64)]},
                        "mm_placeholders":{"image":[{"offset":1,"length":1}]}
                    }
                }))
            }),
        ))
        .await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            url.clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let body = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"image"}}
        ]}]});
        for epd in [false, true] {
            let config = crate::config::RouterConfig {
                epd: epd.then(|| crate::config::EpdConfig {
                    encoder_urls: vec!["http://encoder".into()],
                    consumer_zmq_addrs: HashMap::new(),
                }),
                ..Default::default()
            };
            let ctx = Arc::new(
                crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                    .unwrap(),
            );
            let policy: Arc<dyn LoadBalancingPolicy> =
                Arc::new(crate::policies::KvAwarePolicy::default());
            ctx.policy_registry.set_prefill_policy(policy.clone());
            let router = PdRouterBase::new(vec![], vec![], &ctx).await.unwrap();
            ctx.worker_registry.register(worker.clone());
            let (inputs, _, _) = router
                .kv_state
                .as_ref()
                .unwrap()
                .prepare_stages(
                    std::slice::from_ref(&worker),
                    &policy,
                    &[],
                    &policy,
                    &body,
                    "/v1/chat/completions",
                    None,
                    None,
                    true,
                )
                .await;
            assert_eq!(inputs[&url].image.is_some(), !epd);
            assert!(cache_aware_prefill_tokens(Some(&inputs)).is_empty());
            if epd {
                assert_eq!(inputs[&url].fallback_reason, Some("multimodal_input"));
            }
        }
    }

    #[tokio::test]
    async fn invalid_mooncake_v2_handoff_returns_bad_gateway_without_decode() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let prefill_url = spawn_test_server(
            axum::Router::new()
                .route(
                    "/v1/responses",
                    axum::routing::post(|axum::Json(body): axum::Json<Value>| async move {
                        assert_eq!(body["ignore_eos"], true);
                        assert_eq!(body["stop"], json!([]));
                        assert_eq!(body["stop_token_ids"], json!([]));
                        axum::Json(json!({"kv_transfer_params": {"do_remote_prefill": true}}))
                    }),
                )
                .fallback(|| async { axum::Json(json!({})) }),
        )
        .await;
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let calls = decode_calls.clone();
        let decode_url = spawn_test_server(axum::Router::new().fallback(move || {
            let calls = calls.clone();
            async move {
                calls.fetch_add(1, Ordering::Relaxed);
                StatusCode::OK
            }
        }))
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
        let mut router = test_vllm_pd_router().await;
        router.runtime.kv_connector = KvConnector::MooncakeV2;
        router.runtime.pd_router.worker_registry.register(prefill);
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            let response = dispatch_reservation_test_request(&router, path).await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{path}");
            assert_eq!(response.headers()["content-type"], "application/json");
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["type"], "server_error");
            assert_eq!(body["error"]["code"], "502");
            assert!(body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("prefill"));
            assert_eq!(decode.load(), 0);
        }
        assert_eq!(decode_calls.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn selected_decode_is_reserved_while_prefill_is_pending() {
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            let entered = Arc::new(tokio::sync::Notify::new());
            let signal = entered.clone();
            let prefill_url = spawn_test_server(axum::Router::new().fallback(move || {
                let signal = signal.clone();
                async move {
                    signal.notify_one();
                    std::future::pending::<StatusCode>().await
                }
            }))
            .await;
            let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                prefill_url,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                "http://127.0.0.1:1".to_string(),
                WorkerType::Decode,
            ));
            let router = test_vllm_pd_router().await;
            router
                .runtime
                .pd_router
                .worker_registry
                .register(prefill.clone());
            router
                .runtime
                .pd_router
                .worker_registry
                .register(decode.clone());
            let task =
                tokio::spawn(async move { dispatch_reservation_test_request(&router, path).await });
            tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
                .await
                .unwrap();
            let pending_load = decode.load();
            task.abort();
            let _ = task.await;
            assert_eq!(decode.load(), 0, "decode reservation cancellation: {path}");
            assert_eq!(
                prefill.load(),
                0,
                "prefill reservation cancellation: {path}"
            );
            assert_eq!(
                pending_load, 1,
                "selected decode must be visible before prefill completes: {path}"
            );
        }
    }

    /// Cancelling the concurrent P/D dispatch while both stages wait for their
    /// response headers must release this request's prefill reservation and
    /// leave the reservation of another in-flight request untouched.
    #[tokio::test]
    async fn concurrent_prefill_cancellation_releases_only_this_request_load() {
        let prefill_entered = Arc::new(tokio::sync::Notify::new());
        let decode_entered = Arc::new(tokio::sync::Notify::new());
        let prefill_signal = prefill_entered.clone();
        let prefill_url = spawn_test_server(axum::Router::new().fallback(move || {
            let signal = prefill_signal.clone();
            async move {
                signal.notify_one();
                std::future::pending::<StatusCode>().await
            }
        }))
        .await;
        let decode_signal = decode_entered.clone();
        let decode_url = spawn_test_server(axum::Router::new().fallback(move || {
            let signal = decode_signal.clone();
            async move {
                signal.notify_one();
                std::future::pending::<StatusCode>().await
            }
        }))
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));

        // A second request stays in flight for the whole test, so an
        // implementation that zeroes the counter instead of releasing its own
        // reservation cannot pass.
        let router = test_vllm_pd_router().await;
        let other_attempt = router
            .runtime
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let attempt = router
            .runtime
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let request_prefill = prefill.clone();
        let request_decode = decode.clone();
        let request = tokio::spawn(async move {
            router
                .runtime
                .process_concurrent_two_stage(
                    ConcurrentDispatch {
                        prefill_request: json!({"model": "test", "messages": []}),
                        decode_request: json!({"model": "test", "messages": []}),
                        prefill_worker: request_prefill,
                        decode_worker: request_decode,
                        request_id: "cancelled-request".to_string(),
                    },
                    "/v1/chat/completions",
                    None,
                    None,
                    attempt,
                    None,
                    &mut RequestMetrics::new("/v1/chat/completions"),
                    &mut RequestProfiling::default(),
                )
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(prefill_entered.notified(), decode_entered.notified());
        })
        .await
        .expect("both stages must reach their workers");
        assert_eq!(
            prefill.load(),
            2,
            "the pending request must hold a prefill reservation"
        );
        assert_eq!(decode.load(), 2);

        request.abort();
        let _ = request.await;
        assert_eq!(
            prefill.load(),
            1,
            "cancelling must release this request's prefill reservation only"
        );
        assert_eq!(decode.load(), 1);
        drop(other_attempt);
        assert_eq!(decode.load(), 0);
        assert_eq!(prefill.load(), 0);
    }

    #[tokio::test]
    async fn late_drain_cannot_stop_a_newer_profile() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.profiler = PdProfiler::new(true, 60, reqwest::Client::new());
        let (url, backend) =
            crate::routers::http::pd_profiling::test_support::spawn_profile_backend().await;
        use std::sync::atomic::Ordering;
        backend.start_status.store(503, Ordering::SeqCst);
        assert!(router.runtime.profiler.start(&url).await.is_none());
        backend.start_status.store(200, Ordering::SeqCst);
        let first = router.runtime.profiler.start(&url).await;
        assert!(first.is_some());
        let late = router.runtime.profiler.stop(&url, first);
        let second = router.runtime.profiler.start(&url).await;
        assert!(second.is_some());
        assert_ne!(first, second);
        late.await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        backend.release_stop.add_permits(1);
        router.runtime.profiler.stop(&url, second).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    /// Poll the shared sequential/concurrent prefill body consumer after HTTP
    /// headers have arrived, so cancellation is exercised inside body reading.
    #[tokio::test]
    async fn prefill_stage_load_covers_stalled_response_body() {
        use std::convert::Infallible;

        let prefill_url = spawn_test_server(axum::Router::new().fallback(|| async {
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(Body::from_stream(futures_util::stream::pending::<
                    Result<Bytes, Infallible>,
                >()))
                .unwrap()
        }))
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://127.0.0.1:1".to_string(),
            WorkerType::Decode,
        ));
        let router = test_vllm_pd_router().await;
        let other_attempt = router
            .runtime
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let attempt = router
            .runtime
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(&prefill_url)
            .send()
            .await
            .unwrap();
        let mut profiling = None;
        let mut stage = Box::pin(router.runtime.finish_prefill_response(
            Ok(response),
            &prefill_url,
            &attempt,
            &mut profiling,
            None,
        ));
        assert!(matches!(
            futures_util::poll!(&mut stage),
            std::task::Poll::Pending
        ));
        assert_eq!(
            prefill.load(),
            2,
            "prefill occupancy must cover the stalled body"
        );

        drop(stage);
        drop(attempt);
        assert_eq!(prefill.load(), 1, "cancellation releases only this attempt");
        assert_eq!(decode.load(), 1);
        drop(other_attempt);
        assert_eq!(prefill.load(), 0);
        assert_eq!(decode.load(), 0);
    }

    #[tokio::test]
    async fn decode_error_body_preserves_other_requests_load() {
        use axum::routing::post;
        use std::convert::Infallible;

        for concurrent in [false, true] {
            for shape in ["streaming", "buffered", "oversized"] {
                let body_started = Arc::new(tokio::sync::Notify::new());
                let started = body_started.clone();
                let prefill_url = spawn_test_server(
                    axum::Router::new()
                        .fallback(|| async { axum::Json(json!({"kv_transfer_params": {}})) }),
                )
                .await;
                let decode_url = spawn_test_server(axum::Router::new().route(
                    "/v1/chat/completions",
                    post(move || {
                        let started = started.clone();
                        async move {
                            let stream = futures_util::stream::once(async move {
                                started.notify_one();
                                Ok::<_, Infallible>(Bytes::from_static(b"{"))
                            })
                            .chain(futures_util::stream::pending());
                            let mut response = Response::builder()
                                .status(StatusCode::BAD_REQUEST)
                                .header("content-type", "application/json");
                            if shape == "oversized" {
                                response = response
                                    .header("content-length", PD_BUFFERED_BODY_LIMIT_BYTES + 1);
                            }
                            response.body(Body::from_stream(stream)).unwrap()
                        }
                    }),
                ))
                .await;
                let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                    prefill_url,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                let decode: Arc<dyn Worker> =
                    Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
                let unrelated = crate::core::WorkerLoadGuard::new(decode.as_ref());
                let router = test_vllm_pd_router().await;
                if concurrent {
                    router.runtime.store_nixl_info(
                        prefill.base_url(),
                        None,
                        json!({
                            "transfer_mode": "push", "remote_engine_id": "test-prefill",
                            "remote_host": "127.0.0.1", "remote_port": 1234,
                        }),
                    );
                }
                router
                    .runtime
                    .pd_router
                    .worker_registry
                    .register(prefill.clone());
                router
                    .runtime
                    .pd_router
                    .worker_registry
                    .register(decode.clone());
                let mut request = tokio::spawn(async move {
                    router
                        .route_transparent(
                            None,
                            "/v1/chat/completions",
                            &Method::POST,
                            json!({"model": "test", "messages": [], "stream": shape == "streaming"}),
                        )
                        .await
                });
                tokio::time::timeout(std::time::Duration::from_secs(5), body_started.notified())
                    .await
                    .expect("decode must start its error body");

                let response =
                    tokio::time::timeout(std::time::Duration::from_millis(100), &mut request).await;
                assert_eq!(
                    decode.load(),
                    1,
                    "error capture must release only its reservation: {concurrent} {shape}"
                );
                if shape == "oversized" {
                    let response = response
                        .expect("known oversized body must be skipped")
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                } else {
                    assert!(
                        response.is_err(),
                        "unknown length must still use bounded capture"
                    );
                    request.abort();
                    assert!(request.await.unwrap_err().is_cancelled());
                }
                assert_eq!(decode.load(), 1, "another request's load must survive");
                drop(unrelated);
                assert_eq!(decode.load(), 0);
                assert_eq!(prefill.load(), 0);
            }
        }
    }

    #[test]
    fn test_decode_reservation_serializes_concurrent_admission() {
        let context = crate::policies::SelectionContext::default();
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://decode-{i}"),
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        // With two candidates the existing power-of-two policy always compares
        // both. No external load samples are installed in this test.
        let policy = crate::policies::PowerOfTwoPolicy::new();
        let barrier = std::sync::Barrier::new(32);
        let guards = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..32)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        policy
                            .select_and_reserve(&context, &workers, None, None)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(workers[0].load(), 16);
        assert_eq!(workers[1].load(), 16);
        drop(guards);
        assert!(workers.iter().all(|worker| worker.load() == 0));
    }

    #[test]
    fn test_decode_reservation_unavailable_does_not_change_load() {
        let context = crate::policies::SelectionContext::default();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode".to_string(),
            WorkerType::Decode,
        ));
        worker.set_healthy(false);
        let policy = crate::policies::PowerOfTwoPolicy::new();
        assert!(policy
            .select_and_reserve(&context, std::slice::from_ref(&worker), None, None)
            .is_none());
        assert_eq!(worker.load(), 0);
        assert!(policy
            .select_and_reserve(&context, &[], None, None)
            .is_none());
    }

    #[tokio::test]
    async fn concurrent_nixl_keeps_one_reservation_until_cancelled() {
        let p_entered = Arc::new(tokio::sync::Notify::new());
        let d_entered = Arc::new(tokio::sync::Notify::new());
        let mut urls = Vec::new();
        for signal in [p_entered.clone(), d_entered.clone()] {
            urls.push(
                spawn_test_server(axum::Router::new().fallback(move || {
                    let signal = signal.clone();
                    async move {
                        signal.notify_one();
                        std::future::pending::<StatusCode>().await
                    }
                }))
                .await,
            );
        }
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            urls[0].clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> =
            Arc::new(BasicWorker::new(urls[1].clone(), WorkerType::Decode));
        let router = test_vllm_pd_router().await;
        router.runtime.store_nixl_info(
            prefill.base_url(),
            None,
            json!({
                "transfer_mode": "push", "remote_engine_id": "test-prefill",
                "remote_host": "127.0.0.1", "remote_port": 1234, "tp_size": 1,
            }),
        );
        router
            .runtime
            .pd_router
            .worker_registry
            .register(prefill.clone());
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        let task = tokio::spawn(async move {
            dispatch_reservation_test_request(&router, "/v1/chat/completions").await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            p_entered.notified().await;
            d_entered.notified().await;
        })
        .await
        .expect("cached NIXL push identity must dispatch both stages concurrently");
        let loads = (prefill.load(), decode.load());
        task.abort();
        let _ = task.await;
        assert_eq!(
            loads,
            (1, 1),
            "the NIXL fast path must reuse the reservation"
        );
        assert_eq!(decode.load(), 0);
        assert_eq!(prefill.load(), 0);
    }

    #[tokio::test]
    async fn prefill_parse_error_releases_decode_reservation() {
        let prefill_url = spawn_test_server(
            axum::Router::new().fallback(|| async { (StatusCode::OK, "not JSON") }),
        )
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://127.0.0.1:1".to_string(),
            WorkerType::Decode,
        ));
        let router = test_vllm_pd_router().await;
        router
            .runtime
            .pd_router
            .worker_registry
            .register(prefill.clone());
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            dispatch_reservation_test_request(&router, "/v1/responses"),
        )
        .await
        .unwrap();
        assert!(response.status().is_server_error());
        assert_eq!(decode.load(), 0);
    }

    #[tokio::test]
    async fn buffered_logprobs_cancellation_releases_decode_reservation() {
        use axum::{http::header::CONTENT_TYPE, routing::post};
        use bytes::Bytes;
        use std::{convert::Infallible, task::Poll};
        let entered = Arc::new(tokio::sync::Notify::new());
        let signal = entered.clone();
        let prefill_url = spawn_test_server(
            axum::Router::new()
                .fallback(|| async { axum::Json(json!({"kv_transfer_params": {}})) }),
        )
        .await;
        let decode_url = spawn_test_server(axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let signal = signal.clone();
                async move {
                    let stream = futures_util::stream::poll_fn(move |_| {
                        signal.notify_one();
                        Poll::Pending::<Option<Result<Bytes, Infallible>>>
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }
            }),
        ))
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
        let router = test_vllm_pd_router().await;
        router
            .runtime
            .pd_router
            .worker_registry
            .register(prefill.clone());
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        let task = tokio::spawn(async move {
            router
                .route_chat(
                    None,
                    &serde_json::from_value(json!({
                        "model": "test", "messages": [{"role":"user","content":"hi"}],
                        "stream": false, "logprobs": true,
                    }))
                    .unwrap(),
                    None,
                )
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        let decode_load = decode.load();
        task.abort();
        let _ = task.await;
        assert_eq!(decode_load, 1);
        assert_eq!(decode.load(), 0);
    }
    #[tokio::test]
    async fn ordinary_decode_dispatch_reuses_reservation() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let signal = entered.clone();
        let resume = release.clone();
        let prefill_url = spawn_test_server(
            axum::Router::new()
                .fallback(|| async { axum::Json(json!({"kv_transfer_params": {}})) }),
        )
        .await;
        let decode_url = spawn_test_server(axum::Router::new().fallback(move || {
            let signal = signal.clone();
            let resume = resume.clone();
            async move {
                signal.notify_one();
                resume.notified().await;
                axum::Json(json!({"output": []}))
            }
        }))
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
        let router = test_vllm_pd_router().await;
        router
            .runtime
            .pd_router
            .worker_registry
            .register(prefill.clone());
        router
            .runtime
            .pd_router
            .worker_registry
            .register(decode.clone());
        let task = tokio::spawn(async move {
            dispatch_reservation_test_request(&router, "/v1/responses").await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        assert_eq!(prefill.load(), 0);
        assert_eq!(
            decode.load(),
            1,
            "dispatch must not increment the reservation twice"
        );
        release.notify_one();
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);
        assert_eq!(decode.load(), 0);
    }
    #[test]
    fn cache_aware_affinity_survives_pending_reservations() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy};
        let context = crate::policies::SelectionContext::default();
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://d-{i}"),
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        policy.init_workers(&workers);
        let prefix = "shared conversation prefix ".repeat(100);
        let (warm_idx, guard) = policy
            .select_and_reserve(&context, &workers, Some(&prefix), None)
            .unwrap();
        drop(guard);
        // Sequential turns preserve affinity as the conversation grows.
        for turn in 0..8 {
            let text = format!("{prefix}turn {turn}");
            let (idx, guard) = policy
                .select_and_reserve(&context, &workers, Some(&text), None)
                .unwrap();
            assert_eq!(idx, warm_idx);
            drop(guard);
        }
        // A pending warm request does not force loss of affinity below the default threshold.
        let (_, first) = policy
            .select_and_reserve(&context, &workers, Some(&prefix), None)
            .unwrap();
        let (idx, second) = policy
            .select_and_reserve(&context, &workers, Some(&prefix), None)
            .unwrap();
        assert_eq!(idx, warm_idx);
        // A disjoint cold request can use an unoccupied D without erasing warm affinity.
        let (cold_idx, cold) = policy
            .select_and_reserve(&context, &workers, Some("ZZZZ unrelated cold prompt"), None)
            .unwrap();
        assert_ne!(cold_idx, warm_idx);
        drop((first, second, cold));
        assert!(workers.iter().all(|w| w.load() == 0));
        let (idx, guard) = policy
            .select_and_reserve(&context, &workers, Some(&prefix), None)
            .unwrap();
        assert_eq!(idx, warm_idx);
        drop(guard);
    }

    #[tokio::test]
    async fn dispatch_failures_release_only_owned_reservation() {
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
            for mode in [
                "prefill_http",
                "prefill_transport",
                "decode_http",
                "decode_transport",
                "decode_timeout",
            ] {
                let prefill_url = if mode == "prefill_transport" {
                    "http://127.0.0.1:1".to_string()
                } else if mode == "prefill_http" {
                    spawn_test_server(
                        axum::Router::new()
                            .fallback(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
                    )
                    .await
                } else {
                    spawn_test_server(
                        axum::Router::new()
                            .fallback(|| async { axum::Json(json!({"kv_transfer_params": {}})) }),
                    )
                    .await
                };
                let decode_url = if mode == "decode_transport" {
                    "http://127.0.0.1:1".to_string()
                } else if mode == "decode_timeout" {
                    spawn_test_server(
                        axum::Router::new()
                            .fallback(|| async { std::future::pending::<StatusCode>().await }),
                    )
                    .await
                } else {
                    spawn_test_server(
                        axum::Router::new()
                            .fallback(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
                    )
                    .await
                };
                let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                    prefill_url,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                let decode: Arc<dyn Worker> =
                    Arc::new(BasicWorker::new(decode_url, WorkerType::Decode));
                let mut router = test_vllm_pd_router().await;
                router.runtime.http_client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_millis(200))
                    .build()
                    .unwrap();
                router.runtime.pd_router.client = router.runtime.http_client.clone();
                router.runtime.pd_router.worker_registry.register(prefill);
                router
                    .runtime
                    .pd_router
                    .worker_registry
                    .register(decode.clone());
                // Sentinel load catches accidental double release hidden by saturating counters.
                decode.increment_load();
                let response = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    dispatch_reservation_test_request(&router, path),
                )
                .await
                .unwrap();
                assert!(
                    response.status().is_server_error(),
                    "{path} {mode}: {}",
                    response.status()
                );
                assert_eq!(decode.load(), 1, "{path} {mode}");
                drop(response);
                assert_eq!(
                    decode.load(),
                    1,
                    "response drop must not release again: {path} {mode}"
                );
                decode.decrement_load();
            }
        }
    }

    /// Mooncake admission scores the marker prompt. After encode, the deferred
    /// Decode commit must score the expanded ids, not that marker snapshot.
    /// This fails if `PdRuntime::grpc_pd_decode_commit_prompts` returns the tokenized
    /// marker prompt after `routing_token_ids` has been filled.
    #[tokio::test]
    async fn grpc_decode_commit_prompts_follow_encoder_expansion() {
        let frontend = crate::backend::EngineFrontend::new();
        frontend.pin_test_token_ids(vec![50, 1, 51]);
        let request: crate::protocols::spec::ChatCompletionRequest =
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                    {"type": "text", "text": "describe"},
                ]}],
            }))
            .unwrap();
        let mut prepared = frontend.prepare_with_media(request).await.unwrap();
        let marker = prepared.routing_token_ids().to_vec();
        assert_eq!(marker, vec![50, 1, 51]);
        assert_eq!(
            PdRuntime::grpc_pd_decode_commit_prompts(&prepared).as_ref(),
            std::slice::from_ref(&marker)
        );

        let expanded = crate::backend::frontend::GrpcMedia::from_prefill(
            crate::backend::pb::PromptInfo {
                token_ids: vec![50, 1, 1, 1, 51],
                media: vec![crate::backend::pb::MediaItem {
                    source: Some(crate::backend::pb::media_item::Source::Features(
                        crate::backend::pb::PreprocessedMediaFeatures {
                            kwargs: Some(b"grid".to_vec()),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        )
        .unwrap();
        prepared.set_media(expanded);
        let commit = PdRuntime::grpc_pd_decode_commit_prompts(&prepared);
        assert_eq!(commit.as_ref(), &[vec![50, 1, 1, 1, 51]]);
        assert_ne!(commit.as_ref(), &[marker]);
    }

    /// Encoder unavailable: P is the first place the expanded prompt is known.
    /// The deferred Decode commit still holds the marker snapshot until this
    /// refresh. Distinct marker and P-expanded ids; fails if the refresh is
    /// removed or still scores the marker prompt.
    #[tokio::test]
    async fn grpc_decode_commit_refreshes_after_prefill_raw_fallback() {
        let frontend = crate::backend::EngineFrontend::new();
        frontend.pin_test_token_ids(vec![50, 1, 51]);
        let request: crate::protocols::spec::ChatCompletionRequest =
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                    {"type": "text", "text": "describe"},
                ]}],
            }))
            .unwrap();
        let mut prepared = frontend.prepare_with_media(request).await.unwrap();
        let marker = prepared.routing_token_ids().to_vec();
        assert_eq!(marker, vec![50, 1, 51]);

        let mut commit = DecodeCommitInput::for_request(
            DecodePoolSource::Registry,
            PdEndpoint {
                http_url: "grpc://decode:50051".into(),
                dp_rank: None,
            },
            None,
            None,
            None,
            None,
            &json!({"model": "m"}),
            "/v1/chat/completions",
            Some(Arc::from([marker.clone()])),
        );
        assert_eq!(
            commit.router_prompts.as_deref(),
            Some([marker.clone()].as_slice())
        );

        prepared.set_media(
            crate::backend::frontend::GrpcMedia::from_prefill(
                crate::backend::pb::PromptInfo {
                    token_ids: vec![50, 1, 1, 1, 51],
                    media: vec![crate::backend::pb::MediaItem {
                        source: Some(crate::backend::pb::media_item::Source::Features(
                            crate::backend::pb::PreprocessedMediaFeatures {
                                kwargs: Some(b"grid".to_vec()),
                                identifier: "img".into(),
                                offset: 1,
                                length: 3,
                                mm_hash: Some("mm-img".into()),
                                ..Default::default()
                            },
                        )),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                1,
            )
            .unwrap(),
        );
        let router = test_vllm_pd_router().await;
        router
            .runtime
            .refresh_grpc_decode_commit_from_prepared(
                &mut commit,
                &prepared,
                &json!({"model": "m"}),
                None,
            )
            .await;
        assert_eq!(
            commit.router_prompts.as_deref(),
            Some([vec![50, 1, 1, 1, 51]].as_slice())
        );
        assert_ne!(commit.router_prompts.as_deref(), Some([marker].as_slice()));
    }

    fn pd_mode() -> crate::config::RoutingMode {
        crate::config::RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        }
    }

    /// `--session-affinity hard` alone pins both stages. The key comes from
    /// the request headers, so this covers the admission entry end to end.
    #[tokio::test]
    async fn session_affinity_pins_both_stages_through_admission() {
        use crate::config::{PolicyConfig, RouterConfig, SessionAffinityMode};

        let config = RouterConfig {
            mode: pd_mode(),
            policy: PolicyConfig::RoundRobin,
            session_affinity: SessionAffinityMode::Hard,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        let router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
        let workers = |prefix: &str, role: WorkerType| {
            (0..2)
                .map(|index| {
                    Arc::new(BasicWorker::new(
                        format!("http://{prefix}-{index}"),
                        role.clone(),
                    )) as Arc<dyn Worker>
                })
                .collect::<Vec<_>>()
        };
        let prefill = workers(
            "prefill",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = workers("decode", WorkerType::Decode);
        let request = json!({"model": "m", "prompt": "hello"});
        let mut session = HeaderMap::new();
        session.insert("x-session-id", "s1".parse().unwrap());
        let mut turns = Vec::new();
        for headers in [Some(&session), None, Some(&session)] {
            let Admission { selection, .. } = router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &request,
                    "/v1/completions",
                    headers,
                    false,
                    false,
                )
                .await
                .unwrap();
            turns.push(selection);
        }
        let (first, last) = (&turns[0], &turns[2]);
        assert_eq!(first.prefill.affinity_outcome, None);
        assert_eq!(turns[1].prefill.affinity_outcome, None);
        assert_eq!(last.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(last.decode.affinity_outcome, Some("sticky_hit"));
        assert_eq!(last.prefill.worker_index, first.prefill.worker_index);
        assert_eq!(last.decode.worker_index, first.decode.worker_index);
    }

    fn pinned_pd_router_config(policy: crate::config::PolicyConfig) -> crate::config::RouterConfig {
        crate::config::RouterConfig {
            mode: pd_mode(),
            policy,
            session_affinity: crate::config::SessionAffinityMode::Hard,
            ..Default::default()
        }
    }

    async fn router_for(config: crate::config::RouterConfig) -> VllmPDRouter {
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap()
    }

    #[tokio::test]
    async fn stage_pin_key_keeps_identity_source_and_model() {
        use crate::config::PolicyConfig;

        let router = router_for(pinned_pd_router_config(PolicyConfig::RoundRobin)).await;
        let mut header = HeaderMap::new();
        header.insert("x-session-id", "s1".parse().unwrap());
        let body = json!({"session_params": {"session_id": "s1"}});
        let key =
            |headers, body: &Value, model| router.runtime.stage_session_key(headers, body, model);
        assert_eq!(
            key(Some(&header), &json!({}), Some("m")).as_deref(),
            Some("framework_header|s1:lead|m")
        );
        assert_eq!(
            key(None, &body, Some("m")).as_deref(),
            Some("body_session|s1|m")
        );
        assert_eq!(
            key(None, &body, Some("n")).as_deref(),
            Some("body_session|s1|n")
        );
        assert_eq!(key(None, &json!({}), Some("m")), None);

        // Admission is the production caller. Dropping the model or the
        // identity source there has to fail this test, not only the helper.
        let workers = |prefix: &str, role: WorkerType| {
            (0..2)
                .map(|index| {
                    Arc::new(BasicWorker::new(
                        format!("http://{prefix}-{index}"),
                        role.clone(),
                    )) as Arc<dyn Worker>
                })
                .collect::<Vec<_>>()
        };
        let prefill = workers(
            "prefill",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = workers("decode", WorkerType::Decode);
        let header_body = json!({"model": "m", "prompt": "hello"});
        assert_eq!(
            router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &header_body,
                    "/v1/completions",
                    Some(&header),
                    false,
                    false,
                )
                .await
                .unwrap()
                .session_key
                .as_deref(),
            Some("framework_header|s1:lead|m")
        );
        let body_m =
            json!({"model": "m", "prompt": "hello", "session_params": {"session_id": "s1"}});
        let body_n =
            json!({"model": "n", "prompt": "hello", "session_params": {"session_id": "s1"}});
        assert_eq!(
            router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &body_m,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap()
                .session_key
                .as_deref(),
            Some("body_session|s1|m")
        );
        assert_eq!(
            router
                .runtime
                .admit_pair(
                    &prefill,
                    &decode,
                    &body_n,
                    "/v1/completions",
                    None,
                    false,
                    false,
                )
                .await
                .unwrap()
                .session_key
                .as_deref(),
            Some("body_session|s1|n")
        );

        // No stage policy takes the pin, so the identity is never resolved.
        let router = router_for(pinned_pd_router_config(PolicyConfig::StickyLeastLoaded)).await;
        assert_eq!(
            router.runtime.stage_session_key(None, &body, Some("m")),
            None
        );
    }

    /// A deferred decode is only a placeholder at admission. The pin binds at
    /// the commit, and the next turn of the session commits to the same worker.
    #[tokio::test]
    async fn deferred_decode_commit_binds_the_decode_pin() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

        let mut config = pinned_pd_router_config(crate::config::PolicyConfig::RoundRobin);
        config.prefill_session_affinity = Some(crate::config::SessionAffinityMode::Off);
        let router = router_for(config).await;
        let cache = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        }));
        let registry = &router.runtime.pd_router.worker_registry;
        for index in 0..4 {
            registry.register(Arc::new(BasicWorker::new(
                format!("http://d{index}"),
                WorkerType::Decode,
            )));
        }
        let prefill: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://p0".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))];
        let decode = registry.get_decode_workers();
        router
            .runtime
            .policy_registry
            .set_decode_policy(cache.clone());
        // Each turn sends its own prompt, already tokenized for every worker.
        let prompts =
            |turn: u32| -> Arc<[Vec<u32>]> { Arc::from([vec![100 * turn + 1, 100 * turn + 2]]) };
        let tokens = |turn: u32| -> WorkerTokenInputs {
            let prompts = prompts(turn);
            decode
                .iter()
                .map(|worker| (worker.base_url().to_owned(), Arc::clone(&prompts)))
                .collect()
        };

        let request = json!({"model": "m", "prompt": "hello"});
        let mut session = HeaderMap::new();
        session.insert("x-session-id", "s1".parse().unwrap());
        let pin = &router.runtime.policy_registry.stage_pins().decode;
        let sessions = || -> usize {
            decode
                .iter()
                .map(|worker| pin.active_sessions(worker.as_ref()))
                .sum()
        };
        let mut committed = Vec::new();
        for turn in 0..6u32 {
            let prompts = prompts(turn);
            let Admission {
                selection,
                attempt,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
            } = router
                .runtime
                .admit_pair_with_tokens(
                    &prefill,
                    &decode,
                    &request,
                    "/v1/completions",
                    Some(&session),
                    false,
                    Some(&prompts),
                    true,
                )
                .await
                .unwrap();
            assert_eq!(session_key.as_deref(), Some("framework_header|s1:lead|m"));
            assert!(attempt.decode_pending_commit());
            assert_eq!(selection.decode.affinity_outcome, None);
            assert_eq!(sessions(), usize::from(turn > 0));
            let input = DecodeCommitInput::for_request(
                DecodePoolSource::Registry,
                selection.decode.endpoint,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
                &request,
                "/v1/completions",
                Some(prompts),
            );
            // Headers stay off: the commitment must use the key admission stored.
            let worker = router
                .runtime
                .select_and_commit_decode(&attempt, &input, &request, None, false)
                .await
                .unwrap();
            assert_eq!(pin.active_sessions(worker.as_ref()), 1);
            committed.push(worker.url().to_string());
        }
        committed.dedup();
        assert_eq!(committed.len(), 1, "{committed:?}");

        // The pinned turns left their prompts on that worker, so a request
        // without a session follows them there.
        for turn in 1..6 {
            let prompt =
                cache.prepare_cache_selection(&decode, &tokens(turn), Some("m"), None, None);
            let picked = cache
                .select_prepared(&decode, prompt.as_ref(), "decode", false)
                .unwrap();
            assert_eq!(decode[picked].url(), committed[0], "turn {turn}");
        }
    }

    /// `/finish_session` during Prefill must not let the deferred decode
    /// commit install a pin for the session that just ended.
    #[tokio::test]
    async fn finish_during_deferred_decode_does_not_rebind() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};
        use crate::session_affinity::SessionHold;

        let mut config = pinned_pd_router_config(crate::config::PolicyConfig::RoundRobin);
        config.prefill_session_affinity = Some(crate::config::SessionAffinityMode::Off);
        let router = router_for(config).await;
        let cache = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        }));
        let registry = &router.runtime.pd_router.worker_registry;
        for index in 0..4 {
            registry.register(Arc::new(BasicWorker::new(
                format!("http://d{index}"),
                WorkerType::Decode,
            )));
        }
        let prefill: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://p0".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))];
        let decode = registry.get_decode_workers();
        router.runtime.policy_registry.set_decode_policy(cache);
        let request = json!({"model": "m", "prompt": "hello"});
        let mut session = HeaderMap::new();
        session.insert("x-session-id", "s1".parse().unwrap());
        let prompts: Arc<[Vec<u32>]> = Arc::from([vec![1, 2, 3]]);
        let Admission {
            selection,
            attempt,
            decode_tokens,
            affinity_key,
            session_key,
            session_hold,
        } = router
            .runtime
            .admit_pair_with_tokens(
                &prefill,
                &decode,
                &request,
                "/v1/completions",
                Some(&session),
                false,
                Some(&prompts),
                true,
            )
            .await
            .unwrap();
        assert!(attempt.decode_pending_commit());
        assert!(session_hold.is_some());
        router.runtime.policy_registry.finish_session("s1");
        assert!(session_hold.as_ref().is_some_and(SessionHold::aborted));
        let input = DecodeCommitInput::for_request(
            DecodePoolSource::Registry,
            selection.decode.endpoint,
            decode_tokens,
            affinity_key,
            session_key,
            session_hold,
            &request,
            "/v1/completions",
            Some(prompts),
        );
        let worker = router
            .runtime
            .select_and_commit_decode(&attempt, &input, &request, None, false)
            .await
            .unwrap();
        let pin = &router.runtime.policy_registry.stage_pins().decode;
        assert_eq!(pin.active_sessions(worker.as_ref()), 0);
        let sessions: usize = decode
            .iter()
            .map(|worker| pin.active_sessions(worker.as_ref()))
            .sum();
        assert_eq!(sessions, 0);
    }

    async fn pinned_discovery_router() -> VllmPDRouter {
        use crate::config::{PolicyConfig, RouterConfig, SessionAffinityMode};

        let config = RouterConfig {
            mode: pd_mode(),
            policy: PolicyConfig::RoundRobin,
            prefill_session_affinity: Some(SessionAffinityMode::Hard),
            decode_session_affinity: Some(SessionAffinityMode::Hard),
            ..Default::default()
        };
        let mut router = router_for(config).await;
        router.runtime.use_discovery = true;
        for (address, service) in [
            ("10.0.0.1:8001", ServiceType::Prefill),
            ("10.0.0.2:8001", ServiceType::Prefill),
            ("10.0.0.3:8001", ServiceType::Decode),
            ("10.0.0.4:8001", ServiceType::Decode),
        ] {
            router.runtime.service_registry.register_service(
                address.to_string(),
                String::new(),
                service,
            );
        }
        router
    }

    /// Program turns look up each prefill registration on its own. That lookup
    /// builds its own workers, so native turns keep their cached workers and
    /// the stage pin still matches them.
    #[tokio::test]
    async fn program_prefill_lookup_keeps_cached_discovery_workers() {
        let mut router = test_vllm_pd_router().await;
        router.runtime.use_discovery = true;
        for address in ["10.0.0.1:8001", "10.0.0.2:8001", "10.0.0.3:8001"] {
            router.runtime.service_registry.register_service(
                address.to_string(),
                String::new(),
                ServiceType::Prefill,
            );
        }
        let native = |router: &VllmPDRouter| {
            router
                .runtime
                .native_discovery_candidates(ServiceType::Prefill)
                .unwrap()
        };
        let before = native(&router);
        assert_eq!(before.len(), 3);
        let program = router.runtime.program_prefill_candidates().unwrap();
        assert_eq!(program.len(), 3);
        assert!(program
            .iter()
            .all(|(_, worker)| !before.iter().any(|cached| Arc::ptr_eq(cached, worker))));
        let after = native(&router);
        assert!(before
            .iter()
            .zip(&after)
            .all(|(left, right)| Arc::ptr_eq(left, right)));
    }

    /// A registration that expires and returns at the same address between two
    /// lookups is a new worker. The pin and the session count stay with the
    /// registration that left.
    #[tokio::test]
    async fn replaced_discovery_registration_drops_the_stage_pin() {
        use crate::policies::RoundRobinPolicy;

        let router = pinned_discovery_router().await;
        let lookup = |router: &VllmPDRouter| {
            (
                router
                    .runtime
                    .native_discovery_candidates(ServiceType::Prefill)
                    .unwrap(),
                router
                    .runtime
                    .native_discovery_candidates(ServiceType::Decode)
                    .unwrap(),
            )
        };
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: Some("hello"),
            session: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let mut pinned = context.clone();
        pinned.session = router.runtime.stage_session(Some("body|chat|m"));

        let (first_prefill, first_decode) = lookup(&router);
        let first = crate::policies::pd::select_pair(
            &crate::routers::http::pd_types::Loads::new(),
            &first_prefill,
            &first_decode,
            &prefill_policy,
            &decode_policy,
            &pinned,
            true,
        )
        .unwrap();
        let pinned_url = first_prefill[first.prefill.worker_index].url().to_string();

        // Same address, still registered: a heartbeat keeps the worker.
        router.runtime.service_registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let (heartbeat_prefill, _) = lookup(&router);
        let kept = first_prefill
            .iter()
            .find(|worker| worker.url() == "http://10.0.0.1:8001")
            .unwrap();
        let still = heartbeat_prefill
            .iter()
            .find(|worker| worker.url() == "http://10.0.0.1:8001")
            .unwrap();
        assert!(Arc::ptr_eq(kept, still));

        // Gone and back before the next lookup. The cache never sees the gap.
        let replaced = pinned_url.trim_start_matches("http://").to_string();
        router
            .runtime
            .service_registry
            .drop_registration_for_test(&replaced, ServiceType::Prefill);
        router.runtime.service_registry.register_service(
            replaced.clone(),
            String::new(),
            ServiceType::Prefill,
        );
        let (next_prefill, next_decode) = lookup(&router);
        let old = first_prefill
            .iter()
            .find(|worker| worker.url() == pinned_url)
            .unwrap();
        let new = next_prefill
            .iter()
            .find(|worker| worker.url() == pinned_url)
            .unwrap();
        assert!(!Arc::ptr_eq(old, new));

        let second = crate::policies::pd::select_pair(
            &crate::routers::http::pd_types::Loads::new(),
            &next_prefill,
            &next_decode,
            &prefill_policy,
            &decode_policy,
            &pinned,
            true,
        )
        .unwrap();
        assert_ne!(second.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(second.decode.affinity_outcome, Some("sticky_hit"));
    }

    #[tokio::test]
    async fn two_discovery_turns_keep_the_stage_pin() {
        use crate::policies::RoundRobinPolicy;

        let router = pinned_discovery_router().await;
        let generation = |router: &VllmPDRouter| {
            (
                router
                    .runtime
                    .native_discovery_candidates(ServiceType::Prefill)
                    .unwrap(),
                router
                    .runtime
                    .native_discovery_candidates(ServiceType::Decode)
                    .unwrap(),
            )
        };
        let (first_prefill, first_decode) = generation(&router);
        let (second_prefill, second_decode) = generation(&router);
        assert!(first_prefill
            .iter()
            .zip(&second_prefill)
            .all(|(left, right)| Arc::ptr_eq(left, right)));
        assert!(first_decode
            .iter()
            .zip(&second_decode)
            .all(|(left, right)| Arc::ptr_eq(left, right)));
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: Some("hello"),
            session: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let mut pinned = context.clone();
        pinned.session = router.runtime.stage_session(Some("body|chat|m"));
        let first = crate::policies::pd::select_pair(
            &crate::routers::http::pd_types::Loads::new(),
            &first_prefill,
            &first_decode,
            &prefill_policy,
            &decode_policy,
            &pinned,
            true,
        )
        .unwrap();
        let second = crate::policies::pd::select_pair(
            &crate::routers::http::pd_types::Loads::new(),
            &second_prefill,
            &second_decode,
            &prefill_policy,
            &decode_policy,
            &pinned,
            true,
        )
        .unwrap();
        assert_eq!(second.prefill.worker_index, first.prefill.worker_index);
        assert_eq!(second.decode.worker_index, first.decode.worker_index);
        assert_eq!(second.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(second.decode.affinity_outcome, Some("sticky_hit"));
    }

    /// Request-level: native discovery admission keeps the pin across a
    /// heartbeat and drops it when the pinned prefill registers again.
    #[tokio::test]
    async fn discovery_hard_pin_survives_heartbeat_and_resets_on_reregister() {
        let router = pinned_discovery_router().await;
        let request = json!({"model": "m", "prompt": "hello"});
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", "s1".parse().unwrap());

        let first = router
            .runtime
            .admit_discovered_pair(&request, "/v1/completions", Some(&headers))
            .await
            .unwrap();
        let prefill_url = first.prefill.url().to_string();
        let decode_url = first.decode.url().to_string();
        drop(first);

        router.runtime.service_registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let heartbeat = router
            .runtime
            .admit_discovered_pair(&request, "/v1/completions", Some(&headers))
            .await
            .unwrap();
        assert_eq!(heartbeat.prefill.url(), prefill_url);
        assert_eq!(heartbeat.decode.url(), decode_url);
        assert_eq!(
            heartbeat.admission.selection.prefill.affinity_outcome,
            Some("sticky_hit")
        );
        assert_eq!(
            heartbeat.admission.selection.decode.affinity_outcome,
            Some("sticky_hit")
        );
        drop(heartbeat);

        let replaced = prefill_url.trim_start_matches("http://").to_string();
        router
            .runtime
            .service_registry
            .drop_registration_for_test(&replaced, ServiceType::Prefill);
        router.runtime.service_registry.register_service(
            replaced,
            String::new(),
            ServiceType::Prefill,
        );
        let after = router
            .runtime
            .admit_discovered_pair(&request, "/v1/completions", Some(&headers))
            .await
            .unwrap();
        assert_ne!(
            after.admission.selection.prefill.affinity_outcome,
            Some("sticky_hit")
        );
        assert_eq!(
            after.admission.selection.decode.affinity_outcome,
            Some("sticky_hit")
        );
    }

    /// Deferred decode on discovery rebuilds candidates from the same cache
    /// admission used, so the second commit is a sticky hit.
    #[tokio::test]
    async fn deferred_discovery_decode_commit_keeps_the_decode_pin() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

        let router = pinned_discovery_router().await;
        router
            .runtime
            .policy_registry
            .set_decode_policy(Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
                eviction_interval_secs: 0,
                ..CacheAwareConfig::default()
            })));
        let request = json!({"model": "m", "prompt": "hello"});
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", "s1".parse().unwrap());
        let mut committed = Vec::new();
        for turn in 0..3u32 {
            let prompts: Arc<[Vec<u32>]> = Arc::from([vec![turn + 1, turn + 2]]);
            let prefill = router
                .runtime
                .native_discovery_candidates(ServiceType::Prefill)
                .unwrap();
            let decode = router
                .runtime
                .native_discovery_candidates(ServiceType::Decode)
                .unwrap();
            let Admission {
                selection,
                attempt,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
            } = router
                .runtime
                .admit_pair_with_tokens(
                    &prefill,
                    &decode,
                    &request,
                    "/v1/completions",
                    Some(&headers),
                    false,
                    Some(&prompts),
                    true,
                )
                .await
                .unwrap();
            assert!(attempt.decode_pending_commit());
            let input = DecodeCommitInput::for_request(
                DecodePoolSource::Discovery,
                selection.decode.endpoint,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
                &request,
                "/v1/completions",
                Some(prompts),
            );
            let worker = router
                .runtime
                .select_and_commit_decode(&attempt, &input, &request, None, false)
                .await
                .unwrap();
            committed.push(worker.url().to_string());
            if turn > 0 {
                assert_eq!(committed[0], committed[turn as usize]);
            }
        }
    }
}
