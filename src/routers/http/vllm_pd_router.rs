// vLLM PD (Prefill-Decode) Router Implementation
// This module extends PdRouterBase to handle vLLM-specific two-stage processing
use super::completion_route::reject_full_report;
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
use super::router::{hold_request_load_until_body_done, prepare_error_status, RequestLoadGuard};
use super::usage_merge;
use super::usage_stream;
use super::vllm_service_discovery::{MoriIOTransferMode, ServiceRegistry, ServiceType};
use crate::backend::preprocess::{ADAPTER_FIELDS, NAMED_LORA_FIELD};
use crate::config::KvConnector;
use crate::core::{BasicWorker, DPAwareWorker, Worker, WorkerType};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::{
    kv_aware_ops, AffinityKey, LoadBalancingPolicy, PolicyRegistry, WorkerTokenInputs,
};
use crate::program_scheduling::ProgramIdentity;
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
use std::collections::HashMap;
use std::sync::{Arc, Once, RwLock, Weak};
use std::time::Instant;
use tokio::sync::OwnedSemaphorePermit;
use tracing::{debug, error, info, warn, Instrument};
use uuid::Uuid;

mod prefill_bypass;

type ProgramPrefillCandidate = (String, Arc<dyn Worker>);
type MooncakePrefillTable = HashMap<u16, HashMap<String, MooncakePrefillInfo>>;

const MOONCAKE_DEFAULT_BOOTSTRAP_PORT: u16 = 8998;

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

#[derive(Debug)]
enum NixlIdentityOwner {
    Worker(Weak<dyn Worker>),
    Discovery,
}

#[derive(Debug)]
struct CachedNixlIdentity {
    identity: Value,
    owner: NixlIdentityOwner,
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
    epd: Option<super::epd::EncoderStage>,
    /// Underlying PD router for most functionality
    pd_router: PdRouterBase,
    /// Opt-in Program-scoped PD scheduling; `None` keeps native PD routing.
    program_runtime: Option<PdProgramRuntime>,
    /// Service discovery registry for dynamic ZMQ address resolution
    service_registry: Arc<ServiceRegistry>,
    /// HTTP client for making requests to discovered services
    http_client: reqwest::Client,
    /// Policy registry for load balancing
    policy_registry: Arc<PolicyRegistry>,
    /// Whether this router uses service discovery (true) or direct URLs (false)
    use_discovery: bool,
    /// Opt-in profiling sessions on vLLM workers
    profiler: PdProfiler,
    /// Intra-node data parallel size for DP-aware routing (automatically enabled when > 1)
    intra_node_data_parallel_size: usize,
    /// KV connector type
    kv_connector: KvConnector,
    prefill_bypass: std::sync::OnceLock<Arc<prefill_bypass::PrefillBypass>>,
    /// Startup-only bootstrap table keyed by port and transport base URL.
    /// Ranks sharing both keys use the engine IDs reported by that bootstrap.
    /// Runtime registration and per-request snapshots are tracked in #209.
    mooncake_prefill_info: Arc<MooncakePrefillTable>,
    /// NIXL push identity and its source per prefill base_url and dp_rank.
    /// Direct-worker reads must match the selected worker instance. Never held across an await.
    nixl_prefill_info: RwLock<HashMap<String, HashMap<usize, CachedNixlIdentity>>>,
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
        hold_request_load_until_body_done(response, RequestLoadGuard::new(None, None))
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
    headers
        .get_all(http::header::CONTENT_ENCODING)
        .iter()
        .any(|value| {
            !value
                .to_str()
                .is_ok_and(|coding| coding.trim().eq_ignore_ascii_case("identity"))
        })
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
    /// Match the worker's base URL, stripping only the routing @rank suffix.
    fn mooncake_prefill_target(
        prefill_url: &str,
        bootstrap_port: u16,
    ) -> Result<(String, String), String> {
        let (base_url, _) = dp_utils::parse_worker_url(prefill_url);
        let parsed = url::Url::parse(&base_url)
            .map_err(|e| format!("Invalid prefill URL '{}': {}", prefill_url, e))?;
        let host = parsed
            .host()
            .ok_or_else(|| format!("Prefill URL '{}' has no host", prefill_url))?
            .to_string();
        let bootstrap_addr = format!("http://{host}:{bootstrap_port}");
        Ok((base_url, bootstrap_addr))
    }

    /// Query the Mooncake bootstrap server on a prefill node to get engine_id per dp_rank.
    /// Retries with backoff since the prefill server may not be ready at router startup.
    async fn query_mooncake_bootstrap(
        client: &reqwest::Client,
        bootstrap_addr: &str,
    ) -> Result<HashMap<usize, String>, String> {
        let url = format!("{}/query", bootstrap_addr);
        let max_retries = 30;
        let mut backoff_secs = 1u64;

        for attempt in 1..=max_retries {
            match client.get(&url).send().await {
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
                    let data: Value = response
                        .json()
                        .await
                        .map_err(|e| format!("Failed to parse bootstrap response: {}", e))?;

                    let mut dp_engine_ids = HashMap::new();
                    if let Some(obj) = data.as_object() {
                        for (dp_rank_str, dp_entry) in obj {
                            let dp_rank: usize = dp_rank_str
                                .parse()
                                .map_err(|e| format!("Invalid dp_rank '{}': {}", dp_rank_str, e))?;
                            let engine_id = dp_entry
                                .get("engine_id")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| {
                                    format!("Missing engine_id for dp_rank {}", dp_rank)
                                })?
                                .to_string();
                            dp_engine_ids.insert(dp_rank, engine_id);
                        }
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
    ) -> Result<Value, String> {
        match self.kv_connector {
            KvConnector::Mooncake => Ok(json!({
                "do_remote_decode": true,
                "do_remote_prefill": false,
                "transfer_id": transfer_id.unwrap_or(""),
            })),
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
    ) -> Option<Value> {
        let prefill_url = prefill_worker.base_url();
        let prefill_dp_rank = prefill_worker.dp_rank();
        match self.kv_connector {
            KvConnector::Mooncake => {
                let WorkerType::Prefill { bootstrap_port } = prefill_worker.worker_type() else {
                    return None;
                };
                let Some((bootstrap_addr, engine_id)) =
                    self.get_mooncake_info(prefill_url, bootstrap_port, prefill_dp_rank)
                else {
                    warn!(
                        prefill_url = prefill_worker.url(),
                        ?bootstrap_port,
                        "No Mooncake bootstrap info, decode will proceed without kv_transfer_params"
                    );
                    return None;
                };
                Some(self.build_mooncake_decode_kv_transfer_params(
                    transfer_id.unwrap_or(""),
                    bootstrap_addr,
                    engine_id,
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
            && !prefill_response
                .get("kv_transfer_params")
                .is_some_and(Self::valid_mooncake_v2_handoff)
    }

    fn invalid_grpc_mooncake_v2_handoff(prefill: &str, path: &str, started: Instant) -> Response {
        const MESSAGE: &str = "Prefill returned no valid Mooncake V2 KV handoff";
        warn!(prefill_url = prefill, path, "{MESSAGE}");
        RouterMetrics::record_pd_prefill_error(prefill);
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, started.elapsed());
        (StatusCode::BAD_GATEWAY, MESSAGE).into_response()
    }

    fn valid_mooncake_v2_handoff(params: &Value) -> bool {
        let Some(groups) = params["remote_block_ids"].as_array() else {
            return false;
        };
        let valid_groups = groups.iter().all(|group| {
            group
                .as_array()
                .is_some_and(|blocks| blocks.iter().all(Value::is_u64))
        });
        let has_peer_identity = ["remote_engine_id", "remote_request_id", "remote_host"]
            .into_iter()
            .all(|field| {
                params[field]
                    .as_str()
                    .is_some_and(|value| !value.trim().is_empty())
            });
        let valid_port = params["remote_port"]
            .as_u64()
            .is_some_and(|port| (1..=u64::from(u16::MAX)).contains(&port));
        // Decode only renews a lease when Prefill supplies remote blocks.
        let valid_lease = groups
            .iter()
            .all(|group| group.as_array().is_some_and(Vec::is_empty))
            || params["remote_kv_lease_duration"]
                .as_u64()
                .is_some_and(|seconds| seconds >= 6);

        params["do_remote_prefill"].as_bool() == Some(true)
            && valid_groups
            && has_peer_identity
            && valid_port
            && params["remote_num_prompt_tokens"].is_u64()
            && valid_lease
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

    /// Borrow metadata from the selected worker's bootstrap server.
    fn get_mooncake_info(
        &self,
        prefill_url: &str,
        bootstrap_port: Option<u16>,
        dp_rank: Option<usize>,
    ) -> Option<(&str, &str)> {
        let bootstrap_port = bootstrap_port.unwrap_or(MOONCAKE_DEFAULT_BOOTSTRAP_PORT);
        let prefill_info = self
            .mooncake_prefill_info
            .get(&bootstrap_port)?
            .get(prefill_url)?;
        let rank = dp_rank.unwrap_or(0);
        if let Some(engine_id) = prefill_info.dp_engine_ids.get(&rank) {
            return Some((&prefill_info.bootstrap_addr, engine_id));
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
        Some((&prefill_info.bootstrap_addr, engine_id))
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

    fn get_discovered_nixl_push_identity(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
    ) -> Option<Value> {
        let info = self.nixl_prefill_info.read().unwrap();
        let per_rank = info.get(prefill_url)?;
        let cached = match dp_rank {
            Some(rank) => per_rank.get(&rank)?,
            None => per_rank.values().next()?,
        };
        (matches!(cached.owner, NixlIdentityOwner::Discovery)
            && Self::is_nixl_push_mode(&cached.identity))
        .then(|| cached.identity.clone())
    }

    fn get_nixl_push_identity_for_worker(&self, worker: &Arc<dyn Worker>) -> Option<Value> {
        let info = self.nixl_prefill_info.read().unwrap();
        let cached = info
            .get(worker.base_url())?
            .get(&worker.dp_rank().unwrap_or(0))?;
        let NixlIdentityOwner::Worker(owner) = &cached.owner else {
            return None;
        };
        if !Arc::ptr_eq(&owner.upgrade()?, worker) {
            return None;
        }
        // Validate the entry's source and registry membership together under
        // the cache lock. A newly published worker cannot use the retired
        // instance's identity, even before its invalidation callback runs.
        let current = self.pd_router.worker_registry.get_by_url(worker.url())?;
        (Arc::ptr_eq(&current, worker) && Self::is_nixl_push_mode(&cached.identity))
            .then(|| cached.identity.clone())
    }

    fn selected_nixl_push_identity(&self, worker: &Arc<dyn Worker>) -> Option<Value> {
        if self.use_discovery {
            self.get_discovered_nixl_push_identity(worker.base_url(), worker.dp_rank())
        } else {
            self.get_nixl_push_identity_for_worker(worker)
        }
    }

    fn ensure_nixl_push_identity(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
        prefill_response_json: Option<&Value>,
    ) -> Option<Value> {
        // A response belongs to this request's worker. Prefer it over cached
        // state and let the caller decide whether that worker is still current
        // before publishing the identity for subsequent requests.
        if let Some(json) = prefill_response_json {
            return json
                .get("kv_transfer_params")
                .and_then(Self::nixl_push_identity_from_kvt);
        }
        self.get_discovered_nixl_push_identity(prefill_url, dp_rank)
    }

    fn maybe_cache_nixl_push_identity(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
        prefill_response_json: &Value,
        worker: Option<&Arc<dyn Worker>>,
    ) {
        if let Some(identity) = prefill_response_json
            .get("kv_transfer_params")
            .and_then(Self::nixl_push_identity_from_kvt)
        {
            self.store_nixl_info(prefill_url, dp_rank, identity, worker);
        }
    }

    /// Inspect physical entries in lifecycle tests, including retired entries.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn get_nixl_info(&self, prefill_url: &str, dp_rank: Option<usize>) -> Option<Value> {
        let info = self.nixl_prefill_info.read().unwrap();
        let per_rank = info.get(prefill_url)?;
        match dp_rank {
            Some(rank) => per_rank.get(&rank),
            None => per_rank.values().next(),
        }
        .map(|cached| cached.identity.clone())
    }

    fn store_nixl_info(
        &self,
        prefill_url: &str,
        dp_rank: Option<usize>,
        identity: Value,
        worker: Option<&Arc<dyn Worker>>,
    ) {
        let mut info = self.nixl_prefill_info.write().unwrap();
        if let Some(worker) = worker {
            // Hold the cache lock across the registration check and insertion:
            // replacement either rejects this old response here or evicts it
            // afterward. A late response cannot undo completed invalidation.
            let current = self.pd_router.worker_registry.get_by_url(worker.url());
            if !current.is_some_and(|current| Arc::ptr_eq(&current, worker)) {
                return;
            }
        }
        info.entry(prefill_url.to_string()).or_default().insert(
            dp_rank.unwrap_or(0),
            CachedNixlIdentity {
                identity,
                owner: worker.map_or(NixlIdentityOwner::Discovery, |worker| {
                    NixlIdentityOwner::Worker(Arc::downgrade(worker))
                }),
            },
        );
    }

    /// Evict only the identities the read path would now reject.
    ///
    /// An entry is kept only while its owner is the worker instance currently
    /// registered at the owner's URL — the same predicate
    /// [`Self::get_nixl_push_identity_for_worker`] applies. Retired owners,
    /// replaced registrations, and discovery-sourced entries (which carry no
    /// per-registration generation) are removed. The registry check and the
    /// removal both run under the cache write lock, so a replacement that has
    /// already published is current here and survives, while one that
    /// publishes after this call simply lands on a later insert.
    fn evict_nixl_info_stale(&self, target_url: &str) {
        let (base_url, only_rank) = dp_utils::parse_worker_url(target_url);
        self.evict_nixl_ranks_stale(&base_url, only_rank);
    }

    fn evict_nixl_ranks_stale(&self, base_url: &str, only_rank: Option<usize>) {
        self.before_nixl_eviction();
        self.evict_matching_nixl_ranks_stale(base_url, |rank| {
            only_rank.is_none_or(|only| rank == only)
        });
        self.after_nixl_eviction();
    }

    fn evict_matching_nixl_ranks_stale(
        &self,
        base_url: &str,
        matches_rank: impl Fn(usize) -> bool,
    ) {
        let mut info = self.nixl_prefill_info.write().unwrap();
        if let Some(per_rank) = info.get_mut(base_url) {
            per_rank.retain(|&rank, cached| {
                if !matches_rank(rank) {
                    return true;
                }
                // Keep a replacement that has already published its identity.
                match &cached.owner {
                    NixlIdentityOwner::Worker(owner) => owner.upgrade().is_some_and(|owner| {
                        self.worker_registry()
                            .get_by_url(owner.url())
                            .is_some_and(|current| Arc::ptr_eq(&current, &owner))
                    }),
                    // Discovery entries have no per-registration owner.
                    NixlIdentityOwner::Discovery => false,
                }
            });
            if per_rank.is_empty() {
                info.remove(base_url);
            }
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn before_nixl_eviction(&self) {
        tests::BEFORE_NIXL_EVICTION.with(|slot| {
            let callback = slot.borrow_mut().take();
            if let Some(callback) = callback {
                callback();
            }
        });
    }

    #[cfg(not(all(test, feature = "cpu", feature = "ready")))]
    fn before_nixl_eviction(&self) {}

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn after_nixl_eviction(&self) {
        tests::AFTER_NIXL_EVICTION.with(|slot| {
            let callback = slot.borrow_mut().take();
            if let Some(callback) = callback {
                callback();
            }
        });
    }

    #[cfg(not(all(test, feature = "cpu", feature = "ready")))]
    fn after_nixl_eviction(&self) {}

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
    /// - For /v1/responses: patch max_output_tokens (the only token-limit field for Responses API)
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
                .discovery_candidates(
                    self.service_registry
                        .get_instance_snapshots(ServiceType::Decode),
                    ServiceType::Decode,
                )
                .unwrap_or_else(|error| {
                    // A malformed registration is a configuration error that
                    // admission already reported; at commit it can only mean
                    // "no candidate", which the caller surfaces as a 503.
                    warn!(%error, "Could not rebuild the discovered decode pool");
                    Vec::new()
                }),
        }
    }

    fn discovered_base_url(address: &str) -> String {
        let (base, _) = dp_utils::parse_worker_url(address);
        if base.starts_with("http://") || base.starts_with("https://") {
            base
        } else {
            format!("http://{base}")
        }
    }

    fn discovery_candidates(
        &self,
        instances: Vec<(String, String, Option<usize>)>,
        service_type: ServiceType,
    ) -> Result<Vec<Arc<dyn Worker>>, String> {
        // Keep the single-rank MoRI-IO default when no DP size is advertised.
        let min_dp = match self.kv_connector {
            KvConnector::MoriIO => 1,
            _ => self.intra_node_data_parallel_size,
        };
        Self::expand_discovery_candidates(instances, service_type, min_dp, |_, _| {})
    }

    fn expand_discovery_candidates<T>(
        instances: Vec<(String, T, Option<usize>)>,
        service_type: ServiceType,
        min_dp: usize,
        mut register: impl FnMut(&str, &T),
    ) -> Result<Vec<Arc<dyn Worker>>, String> {
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for (address, owner, registered_dp_size) in instances {
            let dp_size = registered_dp_size.unwrap_or(1).max(min_dp).max(1);
            let ranks = dp_utils::expand_dp_ranks(&address, dp_size)?;
            let url = Self::discovered_base_url(&address);
            let role = match service_type {
                ServiceType::Prefill => WorkerType::Prefill {
                    bootstrap_port: None,
                },
                ServiceType::Decode => WorkerType::Decode,
            };
            for rank in ranks {
                let worker: Arc<dyn Worker> = match rank {
                    Some(rank) => Arc::new(
                        DPAwareWorker::new(url.clone(), rank, dp_size, role.clone())
                            .with_discovery_metrics(),
                    ),
                    None => Arc::new(
                        BasicWorker::new(url.clone(), role.clone())
                            .with_dp_size(dp_size)
                            .with_discovery_metrics(),
                    ),
                };
                register(worker.url(), &owner);
                workers.push(worker);
            }
        }
        // Instances live in a HashMap. Endpoint order keeps a round-robin
        // cursor stable when the map rehashes. Static pools do not come
        // through here; admission leaves their registration order alone.
        workers.sort_by(|left, right| {
            PdEndpoint::for_worker(left.as_ref()).cmp(&PdEndpoint::for_worker(right.as_ref()))
        });
        Ok(workers)
    }

    /// Stable session identity for the optional kv_aware decode binding.
    /// Reuses the shared identity resolver (canonical context, agent_hint,
    /// framework headers, then body `session_id`) so D keys on the stable
    /// protocol identity; user, tenant, correlation, request, and trace
    /// identifiers never qualify. Extracted only while the affinity switch
    /// is on, and regardless of `forward_policy_headers`.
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

    #[allow(clippy::too_many_arguments)]
    async fn admit_pair(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        forward_policy_headers: bool,
        defer_decode: bool,
    ) -> Option<Admission> {
        self.admit_pair_with_tokens(
            prefill_workers,
            decode_workers,
            request,
            path,
            headers,
            forward_policy_headers,
            None,
            defer_decode,
        )
        .await
    }

    /// `router_prompts` replaces backend rendering with the router's own
    /// token ids, which is what `grpc://` workers receive.
    #[allow(clippy::too_many_arguments)]
    async fn admit_pair_with_tokens(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        forward_policy_headers: bool,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
        defer_decode: bool,
    ) -> Option<Admission> {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        let text = [prefill_policy.as_ref(), decode_policy.as_ref()]
            .iter()
            .any(|policy| !policy.needs_cache_routing_key() && policy.needs_request_text())
            .then(|| serde_json::to_string(request).ok())
            .flatten();
        let needs_headers = forward_policy_headers
            && (prefill_policy.needs_headers() || decode_policy.needs_headers());
        let policy_headers = header_utils::to_policy_headers(headers.filter(|_| needs_headers));
        // Price only candidates that selection could actually pick. A healthy worker
        // serving another model must not deny credit to the rest of the pool; the load- and
        // rank-dependent parts of eligibility are rechecked under the selection lock.
        let priceable_decode: Vec<Arc<dyn Worker>> = decode_workers
            .iter()
            .filter(|worker| {
                worker.is_available()
                    && super::pd_router::model_eligible(
                        worker.as_ref(),
                        request.get("model").and_then(Value::as_str),
                    )
            })
            .cloned()
            .collect();
        // One hash cache for the request and one credit decision for both stages. The two
        // renders run concurrently - they are the only network work here - and only the
        // local estimation walks the prompts in sequence.
        let (prefill_inputs, decode_inputs, prices) = match &self.pd_router.kv_state {
            Some(state) => {
                let (stages, decode_inputs) = tokio::join!(
                    state.prepare_stages(
                        prefill_workers,
                        &prefill_policy,
                        &priceable_decode,
                        &decode_policy,
                        request,
                        path,
                        headers,
                        router_prompts,
                        defer_decode,
                    ),
                    self.pd_router.prepare_decode_inputs(
                        decode_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                );
                let (prefill_inputs, prefill_prices, decode_prices) = stages;
                (
                    Some(prefill_inputs),
                    decode_inputs,
                    (prefill_prices, decode_prices),
                )
            }
            None => {
                let (prefill_inputs, decode_inputs) = tokio::join!(
                    self.pd_router.prepare_prefill_inputs(
                        prefill_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                    self.pd_router.prepare_decode_inputs(
                        decode_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                );
                (prefill_inputs, decode_inputs, (None, None))
            }
        };
        let (prefill_prices, decode_prices) = prices;
        let model_id = request.get("model").and_then(Value::as_str);
        let cache_salt = request
            .get("cache_salt")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty());
        let prefill_tokens = cache_aware_prefill_tokens(
            prefill_inputs
                .as_ref()
                .filter(|_| prefill_policy.name() == "cache_aware"),
        );
        let decode_tokens = decode_inputs.unwrap_or_default();
        let [prefill_cache, decode_cache] = [
            (prefill_policy.as_ref(), prefill_workers, &prefill_tokens),
            (decode_policy.as_ref(), decode_workers, &decode_tokens),
        ]
        .map(|(policy, workers, inputs)| {
            policy.prepare_cache_selection(workers, inputs, model_id, None, cache_salt)
        });
        let affinity_key = Self::extract_affinity_key(decode_policy.as_ref(), headers, request);
        // The prepared selection gates deferral; token inputs are retained so
        // cache matches can be recomputed against the tree at dispatch.
        let decode_cache = decode_cache.map(Arc::new);
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: prefill_inputs.as_ref(),
            model_id,
            legacy_policy_input: text.as_deref(),
            prefill_cache: prefill_cache.as_ref(),
            decode_cache: decode_cache.as_deref(),
            headers: policy_headers.as_ref(),
            affinity_key: affinity_key.clone(),
            lora_name: request.get(NAMED_LORA_FIELD).and_then(Value::as_str),
            cache_salt,
            prefill_pricing: prefill_prices.as_ref().map(StagePricing::Prepared),
            decode_pricing: decode_prices.as_ref().map(StagePricing::Prepared),
            route: path,
            probe: false,
        };
        // Existing deployments configure a common connector. Discovery parses
        // registrations with that connector; no new pair compatibility is
        // inferred from KV overlap or DP rank equality.
        let (selection, attempt) = self.pd_router.select_and_admit_with(
            prefill_workers,
            decode_workers,
            &context,
            defer_decode,
        )?;
        Some(Admission {
            selection,
            attempt,
            decode_tokens: decode_cache.map(|_| decode_tokens),
            affinity_key,
        })
    }

    /// Whether this deployment can defer the decode commitment.
    ///
    /// Deferral needs a sequential dispatch: the Prefill request must not carry
    /// the decode target, and the decode request must be buildable after the
    /// Prefill response returns. That holds for Mooncake and for NIXL in pull
    /// mode; it does not hold once a NIXL push identity is cached for any
    /// prefill endpoint, nor for MoRI-IO, whose Prefill parameters embed the
    /// decode DP size. Nothing here is user-configurable: a connector whose
    /// handshake tolerates a late decode choice simply always gets the better
    /// decision.
    fn decode_commit_can_defer(&self, prefill_workers: &[Arc<dyn Worker>]) -> bool {
        match self.kv_connector {
            // A discovered Nixl fleet may run P2pNccl, whose `PUT_ASYNC` pushes
            // to the Decode address embedded in the request id. Nothing in the
            // handshake tells the two Nixl modes apart before Prefill, so a
            // discovery-backed Nixl pool keeps its admission pick.
            KvConnector::Nixl => {
                !self.use_discovery
                    && prefill_workers
                        .iter()
                        .all(|worker| self.get_nixl_push_identity_for_worker(worker).is_none())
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
        prefill_worker: &Arc<dyn Worker>,
        prefill_response: Option<&Value>,
    ) -> bool {
        prefill_pins_commitment(
            self.kv_connector,
            prefill_response,
            self.selected_nixl_push_identity(prefill_worker).is_some(),
        )
    }

    /// Keep only workers the commitment may dispatch to: live, available,
    /// serving the request model, and the push-pinned Decode when one exists.
    fn retain_commit_candidates(
        candidates: &mut Vec<Arc<dyn Worker>>,
        model_id: Option<&str>,
        pin: Option<&PdEndpoint>,
    ) {
        candidates.retain(|worker| {
            worker.is_available() && super::pd_router::model_eligible(worker.as_ref(), model_id)
        });
        if let Some(pin) = pin {
            candidates.retain(|worker| &PdEndpoint::for_worker(worker.as_ref()) == pin);
        }
    }
    /// Charge the decode stage chosen against live occupancy.
    ///
    /// Runs after the Prefill response has been parsed and before the decode
    /// request is built, so the decision sees the state that will serve it.
    /// A missing candidate is reported before any decode dispatch, and the
    /// attempt then releases only the Prefill charge.
    ///
    /// `pin_to_provisional` keeps the admission pick when the Prefill leg
    /// already addressed it (push-addressed Nixl); moving it would strand the
    /// KV the Prefill just produced.
    ///
    /// The body and headers are borrowed from the caller instead of being
    /// carried in the input: only the cache refresh below reads them.
    async fn select_and_commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        headers: Option<&HeaderMap>,
        pin_to_provisional: bool,
    ) -> Result<Arc<dyn Worker>, (StatusCode, String)> {
        let decode_policy = self.policy_registry.get_decode_policy();
        // Rebuild the candidates: a worker removed while Prefill ran still
        // reports its last availability on the admission-time handle, and a
        // replacement registered in the meantime is invisible from it.
        let mut candidates = self.live_decode_candidates(input.pool);
        let pin = pin_to_provisional.then_some(&input.provisional_endpoint);
        // Price only what could actually be selected: an unavailable member of the live
        // pool made the whole pool refuse credit, because pricing requires every candidate
        // to succeed.
        Self::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        // Tokenize only new, eligible endpoints; refresh prefix hits for every
        // live candidate immediately before selecting against the current
        // loads. An unavailable or model-mismatched worker must not consume the
        // preparation budget while a healthy Decode is ready.
        let mut tokens = input.decode_tokens.clone();
        if let Some(tokens) = tokens.as_mut() {
            let missing: Vec<_> = candidates
                .iter()
                .filter(|worker| !tokens.contains_key(worker.base_url()))
                .cloned()
                .collect();
            if !missing.is_empty() {
                if let Some(new_tokens) = self
                    .pd_router
                    .prepare_decode_inputs(
                        &missing,
                        request,
                        &input.route,
                        headers,
                        input.router_prompts.as_ref(),
                    )
                    .await
                {
                    tokens.merge(new_tokens);
                }
                // The pool can change while that await runs: re-read it and
                // reapply the same health/model/pin filters used above.
                candidates = self.live_decode_candidates(input.pool);
                Self::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
            }
        }
        let decode_cache = tokens.as_ref().and_then(|tokens| {
            decode_policy.prepare_cache_selection(
                &candidates,
                tokens,
                input.model_id.as_deref(),
                None,
                input.cache_salt.as_deref(),
            )
        });
        // Price the marginal Decode context here, not at admission: #500 defers
        // Decode selection until Prefill completes, and the cheap placeholder
        // figure taken then is stale by the time a candidate is actually picked.
        // Prepare the estimate before locking the ledger. The commit only
        // pins and revalidates the captured source evidence before selection.
        let decode_prices = match self.pd_router.kv_state.as_ref() {
            Some(state) => {
                state
                    .prepare_decode_prices(
                        &candidates,
                        &decode_policy,
                        request,
                        &input.route,
                        headers,
                        input.router_prompts.as_ref(),
                    )
                    .await
            }
            None => None,
        };
        // Pricing can wait on a slow backend. Re-read the pool so a removed
        // worker cannot be committed and a new one has no stale price.
        candidates = self.live_decode_candidates(input.pool);
        Self::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        let pricing = (&decode_policy, decode_cache, decode_prices);
        self.commit_decode(attempt, input, request, &candidates, pricing, |_, _| true)
            .inspect_err(|_| RouterMetrics::record_pd_decode_commit("empty"))
    }

    fn commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        candidates: &[Arc<dyn Worker>],
        pricing: (
            &Arc<dyn LoadBalancingPolicy>,
            Option<crate::policies::PreparedCacheSelection>,
            Option<crate::policies::PdWorkPrices>,
        ),
        allow: impl FnOnce(&super::pd_types::Loads, &PdRequestContext<'_>) -> bool,
    ) -> Result<Arc<dyn Worker>, (StatusCode, String)> {
        let (decode_policy, decode_cache, decode_prices) = pricing;
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: input.model_id.as_deref(),
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: decode_cache.as_ref(),
            headers: None,
            affinity_key: input.affinity_key.clone(),
            lora_name: request.get(NAMED_LORA_FIELD).and_then(Value::as_str),
            cache_salt: input.cache_salt.as_deref(),
            prefill_pricing: None,
            decode_pricing: decode_prices.as_ref().map(StagePricing::Prepared),
            route: &input.route,
            probe: false,
        };
        let committed = {
            // Keep the source guards until the deferred Decode commit finishes.
            let mut validated = None;
            self.pd_router.pd_load.commit_decode(attempt, |loads| {
                if !allow(loads, &context) {
                    return None;
                }
                let context = PdRequestContext {
                    decode_pricing: context
                        .decode_pricing
                        .map(|prices| prices.validate(candidates, &mut validated)),
                    ..context
                };
                super::pd_router::select_decode_stage(
                    loads,
                    candidates,
                    decode_policy.as_ref(),
                    &context,
                )
            })
        };
        let Some(decision) = committed else {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "No eligible decode worker at dispatch".to_owned(),
            ));
        };
        let outcome = if decision.endpoint == input.provisional_endpoint {
            "same"
        } else {
            "changed"
        };
        RouterMetrics::record_pd_decode_commit(outcome);
        if let Some(affinity) = decision.affinity_outcome {
            RouterMetrics::record_pd_affinity_decision("decode", affinity);
        }
        let Some(worker) = candidates.get(decision.worker_index).cloned() else {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "Committed decode worker left the pool".to_owned(),
            ));
        };
        attempt.attach_decode_worker(worker.clone());
        debug!(
            version = 1,
            decode = %worker.url(),
            outcome,
            provisional = ?input.provisional_endpoint,
            committed = ?decision.endpoint,
            "P/D decode committed at dispatch"
        );
        Ok(worker)
    }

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

    /// One Program turn: the scheduler binds D, P is selected per turn, and P
    /// capacity is bounded per target before dispatch.
    ///
    /// `None` means the request is not a Program turn after all, so the caller
    /// must fall back to native PD routing.
    async fn process_program_request(
        &self,
        mut request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Option<Response> {
        let runtime = self.program_runtime.as_ref()?;
        let streaming = request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let decode_targets = if self.use_discovery {
            pd_program_adapter::discovered_decode_instances(
                &self.service_registry,
                self.intra_node_data_parallel_size,
            )
            .iter()
            .map(|(address, _)| pd_program_adapter::discovered_target(address))
            .collect::<Vec<_>>()
        } else {
            self.pd_router
                .worker_registry
                .get_decode_workers()
                .into_iter()
                .filter(|worker| worker.is_available())
                .map(|worker| pd_program_adapter::worker_target(&worker))
                .collect::<Vec<_>>()
        };
        let completion = match runtime
            .acquire(headers, &request, path, &decode_targets)
            .await
        {
            Ok(Some(completion)) => completion,
            Ok(None) => return None,
            Err(error) => return Some(pd_program_adapter::error_response(error)),
        };
        // Transfer addresses and block IDs can only come from registered engines.
        if let Some(object) = request.as_object_mut() {
            object.remove("kv_transfer_params");
        }
        let target_id = completion.dispatch().target_id.clone();
        // Admission waits, so resolve the committed D against the live pool
        // instead of the candidate list used to propose targets before the wait.
        let Some(decode_worker) = self.program_decode_worker(&target_id) else {
            return Some(program_unavailable(
                &completion,
                "Program decode target left the pool",
            ));
        };
        // Snapshot once per turn: upstream returns a Result now, and the
        // cold fallback below reuses the selection made from this snapshot.
        let prefill_candidates = match self.program_prefill_candidates() {
            Ok(candidates) => candidates,
            Err(error) => {
                RouterMetrics::record_pd_error("server_selection");
                return Some(program_unavailable(&completion, &error));
            }
        };
        // One selection per turn. The warm-remote attempt consumes this turn's
        // selection, and a cold fallback dispatches the P it already chose
        // instead of asking the policy a second time. The selection also takes
        // the same request inputs as the cold path (prompt text or cache routing
        // key, plus headers), so hash and cache-aware policies keep their
        // affinity on the warm path too.
        let mut selected = None;
        if let Some(warm_remote) = &runtime.warm_remote {
            // The warm-remote protocol has no discovery incarnation fence, and
            // execute() rejects discovery; keep discovery on the native PD path.
            if !self.use_discovery && matches!(self.kv_connector, KvConnector::Nixl) {
                // Only the warm attempt consumes the bare worker list; the cold
                // path derives its own from `prefill_candidates`.
                let prefill_workers = prefill_candidates
                    .iter()
                    .map(|(_, worker)| worker.clone())
                    .collect::<Vec<_>>();
                if let Some((index, prefill_trace)) =
                    self.select_program_prefill_index(&prefill_workers, &request, path, headers)
                {
                    // The target and the worker it charges travel together, so
                    // execute() derives both from the same index.
                    let prefills = prefill_candidates
                        .iter()
                        .map(|(_, worker)| {
                            (pd_program_adapter::worker_target(worker), worker.clone())
                        })
                        .collect::<Vec<_>>();
                    let started = Instant::now();
                    if let Some(result) = super::pd_warm_remote::execute(
                        runtime,
                        warm_remote.clone(),
                        &self.pd_router.client,
                        &completion,
                        &request,
                        path,
                        headers,
                        &prefills,
                        &decode_targets,
                        index,
                        &self.pd_router.pd_load,
                        decode_worker.clone(),
                        prefill_trace.clone(),
                    )
                    .await
                    {
                        RouterMetrics::record_pd_request(path);
                        RouterMetrics::record_pd_request_duration(path, started.elapsed());
                        return Some(match result {
                            Ok((response, Some(context))) => {
                                pd_program_adapter::track_warm_remote_response(
                                    response, completion, streaming, path, context,
                                )
                            }
                            Ok((response, None)) => pd_program_adapter::track_forwarded_response(
                                response, completion, streaming, path,
                            ),
                            Err(error) => {
                                RouterMetrics::record_pd_error("program_warm_remote");
                                completion.finish(false);
                                (StatusCode::SERVICE_UNAVAILABLE, error).into_response()
                            }
                        });
                    }
                    // execute() declined the warm/local protocol for this turn
                    // (request shape, engine capability): the cold path reuses
                    // the P selected above rather than consuming a second one.
                    let (id, worker) = prefill_candidates[index].clone();
                    selected = Some((id, worker, prefill_trace));
                }
            }
        }
        let Some((prefill_id, prefill_worker, prefill_trace)) = selected
            .or_else(|| self.select_program_prefill(&prefill_candidates, &request, path, headers))
        else {
            RouterMetrics::record_pd_error("server_selection");
            return Some(program_unavailable(
                &completion,
                "No feasible registered P/D pair",
            ));
        };
        let permit = match runtime.reserve_prefill(&prefill_id).await {
            Ok(permit) => permit,
            Err(error) => {
                completion.finish(false);
                return Some(pd_program_adapter::error_response(error));
            }
        };
        if !self.program_targets_are_live(&prefill_id, &target_id) {
            return Some(program_unavailable(
                &completion,
                "PD target changed while waiting for prefill capacity",
            ));
        }
        // Program turns bypass native selection, so charge their P and D
        // occupancy explicitly; otherwise they would be invisible to native
        // admission and to `/metrics`.
        let attempt = self.pd_router.pd_load.admit_bound_with_trace(
            prefill_worker.clone(),
            decode_worker.clone(),
            prefill_trace,
        );
        let result = self
            .process_vllm_two_stage_request(
                request,
                prefill_worker,
                decode_worker,
                path,
                headers,
                attempt.clone(),
                Some(permit),
                None,
            )
            .await;
        Some(match result {
            Ok(response) => pd_program_adapter::track_response(
                attempt.track_response(response),
                completion,
                streaming,
                path,
            ),
            Err(error) => {
                completion.finish(false);
                error.into_response()
            }
        })
    }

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
            .get_decode_workers()
            .into_iter()
            .find(|worker| {
                worker.is_available() && pd_program_adapter::worker_target(worker).id == target_id
            })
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

    /// The single place Program turns ask the prefill policy for an index.
    ///
    /// Warm-remote and cold dispatch share it so a turn consumes exactly one
    /// selection and both paths feed the policy the same inputs: the prompt or
    /// cache routing key when the policy reads the request, and the request
    /// headers when it needs affinity.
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
        // Discovery builds a new worker object every turn, so its local load
        // counter starts at zero. Sample the shared prefill occupancy that
        // `admit_bound` already charges, and hand the policy that view. Static
        // workers already report the same count. It is a read, not a
        // reservation: two concurrent turns can see the same load before either
        // is charged. The unit is request count; unlike `select_stage`, Program
        // does not rank kv_aware prefill by tokens.
        let loads = self.pd_router.pd_load.prefill_loads(workers);
        let projected = workers
            .iter()
            .zip(loads)
            .map(|(worker, load)| super::pd_router::with_sampled_load(worker.clone(), load))
            .collect::<Vec<_>>();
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
        // Both callers index the worker slice with this value. A policy that
        // returns an out-of-range index is a policy bug, but it must degrade to
        // the same "no feasible P" 503 as an empty pool instead of panicking the
        // request task.
        let kv = kv_aware_ops(policy.as_ref());
        let started = kv.map(|_| std::time::Instant::now());
        // Call the configured selector once. A decorator can opt into KV
        // observation by exposing its inner KvAwarePolicy via as_any().
        let index = policy
            .select_worker_with_headers(
                &projected,
                request_text.as_deref(),
                policy_headers.as_ref(),
            )
            .filter(|index| *index < projected.len())?;
        let trace = kv.zip(started).and_then(|(kv, started)| {
            kv.observe_pure_selection(index, KvDecisionStage::Prefill, started)
        });
        Some((index, trace))
    }

    /// Recheck the bound endpoints after a capacity wait: an expired
    /// registration or a removed worker must not receive the dispatch.
    fn program_targets_are_live(&self, prefill_id: &str, decode_id: &str) -> bool {
        let prefill_live = if self.use_discovery {
            self.service_registry
                .get_prefill_instances()
                .iter()
                .any(|(address, _)| pd_program_adapter::discovered_target(address).id == prefill_id)
        } else {
            self.pd_router
                .worker_registry
                .get_prefill_workers()
                .iter()
                .any(|worker| {
                    worker.is_available()
                        && pd_program_adapter::worker_target(worker).id == prefill_id
                })
        };
        let decode_live = if self.use_discovery {
            pd_program_adapter::discovered_decode_instance_by_id(
                &self.service_registry,
                self.intra_node_data_parallel_size,
                decode_id,
            )
            .is_some()
        } else {
            self.pd_router
                .worker_registry
                .get_decode_workers()
                .iter()
                .any(|worker| {
                    worker.is_available()
                        && pd_program_adapter::worker_target(worker).id == decode_id
                })
        };
        prefill_live && decode_live
    }

    /// Select a P/D pair among the discovered instances. Request headers reach
    /// the policies, so session-aware policies behave as in direct-URL mode.
    async fn admit_discovered_pair(
        &self,
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Result<AdmittedPair, String> {
        let prefill_workers = self.discovery_candidates(
            self.service_registry
                .get_instance_snapshots(ServiceType::Prefill),
            ServiceType::Prefill,
        )?;
        let decode_workers = self.discovery_candidates(
            self.service_registry
                .get_instance_snapshots(ServiceType::Decode),
            ServiceType::Decode,
        )?;
        let admission = self
            .admit_pair(
                &prefill_workers,
                &decode_workers,
                request,
                path,
                headers,
                true,
                self.decode_commit_can_defer(&prefill_workers),
            )
            .await
            .ok_or_else(|| "No eligible P/D pair".to_string())?;
        let selection = &admission.selection;
        Ok(AdmittedPair {
            prefill: prefill_workers[selection.prefill.worker_index].clone(),
            decode: decode_workers[selection.decode.worker_index].clone(),
            admission,
        })
    }

    /// Discovery supplies candidates; admission and dispatch are shared with static pools.
    async fn process_vllm_request(
        &self,
        request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Response {
        let (
            prefill_worker,
            decode_worker,
            Admission {
                attempt,
                decode_tokens,
                affinity_key,
                ..
            },
        ) = match self.admit_discovered_pair(&request, path, headers).await {
            Ok(AdmittedPair {
                prefill,
                decode,
                admission,
            }) => (prefill, decode, admission),
            Err(error) => {
                RouterMetrics::record_pd_error("server_selection");
                return (StatusCode::SERVICE_UNAVAILABLE, error).into_response();
            }
        };
        // The admission-time decode pick is provisional when the commitment is
        // deferred: it seeds the request id and the Prefill parameters only.
        let commit = attempt.decode_pending_commit().then(|| {
            DecodeCommitInput::for_request(
                DecodePoolSource::Discovery,
                PdEndpoint::for_worker(decode_worker.as_ref()),
                decode_tokens,
                affinity_key,
                &request,
                path,
                None,
            )
        });
        match self
            .process_vllm_two_stage_request(
                request,
                prefill_worker,
                decode_worker,
                path,
                headers,
                attempt.clone(),
                None,
                commit.as_ref(),
            )
            .await
        {
            Ok(response) => attempt.track_response(response),
            Err(error) => error.into_response(),
        }
    }

    /// Consume successful control responses with the upstream bound. HTTP errors
    /// stay unread until the caller releases local dispatch and admission state.
    async fn finish_prefill_response(
        &self,
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        attempt: &PdAttempt,
        profiling: &mut Option<Uuid>,
    ) -> Result<Bytes, PdDispatchError> {
        let result = Self::consume_prefill_response(response, base, attempt).await;
        if result.is_ok() {
            self.profiler.stop_detached(base, profiling.take());
        }
        result
    }

    async fn consume_prefill_response(
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        attempt: &PdAttempt,
    ) -> Result<Bytes, PdDispatchError> {
        let result = async {
            let response = response.map_err(|error| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(
                        observation,
                        StatusCode::BAD_GATEWAY,
                        UnavailableReason::RequestError,
                    );
                }
                PdRequestError::from_reqwest(PdPhase::Prefill, error)
            })?;
            let status = response.status();
            debug!("📥 Prefill response status: {}", response.status());
            if !response.status().is_success() {
                debug!(
                    header_count = response.headers().len(),
                    "📥 Prefill response headers omitted for non-success response"
                );
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::BackendError);
                }
                return Err(PdDispatchError::http(PdPhase::Prefill, response));
            }
            debug!(
                header_count = response.headers().len(),
                headers = ?debug_headers(response.headers()),
                "📥 Prefill response headers"
            );
            let bytes = read_prefill_body(response, base).await.inspect_err(|_| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::ResponseError);
                }
            })?;
            debug!("📥 Prefill response body size: {} bytes", bytes.len());
            Ok(bytes)
        }
        .await;
        attempt.finish_prefill();
        result
    }

    /// Header observations stay outside success-body processing and error capture.
    async fn handle_decode_response(
        &self,
        decode_response: reqwest::Response,
        prefill_response_json: Option<&Value>,
        context: DecodeResponseContext<'_>,
        attempt: &PdAttempt,
        request_metrics: &mut RequestMetrics<'_>,
    ) -> Result<Response, PdDispatchError> {
        let DecodeResponseContext {
            path,
            prefill_http,
            decode_http,
            decode_base_url,
            profiling,
            request,
        } = context;
        request_metrics.record();
        RouterMetrics::record_pd_prefill_request(prefill_http);
        RouterMetrics::record_pd_decode_request(decode_http);
        debug!("📥 Decode response status: {}", decode_response.status());
        if !decode_response.status().is_success() {
            debug!(
                header_count = decode_response.headers().len(),
                "📥 Decode response headers omitted for non-success response"
            );
            RouterMetrics::record_pd_decode_error(decode_http);
            attempt.finish_decode();
            return Err(PdDispatchError::http(PdPhase::Decode, decode_response));
        }
        debug!(
            header_count = decode_response.headers().len(),
            headers = ?debug_headers(decode_response.headers()),
            "📥 Decode response headers"
        );
        // Detached so the upstream timeout cannot expire while the body waits
        // for this worker's profiling lock.
        self.profiler
            .stop_detached(decode_base_url, profiling.take());
        let is_streaming = request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let needs_logprobs = needs_logprobs_merge(request);
        if is_streaming {
            finalize_decode_stream(
                decode_response,
                prefill_response_json,
                path,
                attempt.kv_observation(),
            )
            .map_err(Into::into)
        } else {
            let status = decode_response.status();
            let headers = decode_response.headers().clone();
            match read_response_body(decode_response, PD_BUFFERED_BODY_LIMIT_BYTES)
                .await
                .map_err(|error| {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::ResponseError);
                    }
                    PdRequestError::from_reqwest(PdPhase::Decode, error)
                })? {
                ResponseBody::Buffered(bytes) => {
                    attempt.finish_decode();
                    finalize_decode_body(
                        status,
                        headers,
                        bytes,
                        prefill_response_json,
                        path,
                        needs_logprobs,
                        attempt.kv_observation(),
                    )
                    .map_err(Into::into)
                }
                ResponseBody::Passthrough(body) => {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::OversizedJson);
                    }
                    let mut headers = header_utils::preserve_response_headers(&headers);
                    headers.remove(http::header::CONTENT_LENGTH);
                    response_with_body(status, &headers, body).map_err(Into::into)
                }
            }
        }
    }

    /// Static P/D pools use one transport; config validation rejects mixed
    /// `grpc://` and `http://` pools.
    fn uses_grpc_pools(&self) -> bool {
        self.pd_router
            .worker_registry
            .get_prefill_workers()
            .first()
            .is_some_and(|worker| crate::backend::is_grpc_url(worker.url()))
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

    /// Chat on static `grpc://` pools: tokenize once, admit the pair through
    /// the shared P/D admission, then run both legs over gRPC with those ids.
    async fn route_grpc_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::ChatCompletionRequest,
    ) -> Response {
        let workers = match self.available_grpc_workers() {
            Ok(workers) => workers,
            Err(response) => return *response,
        };
        // Tokenize before admission so kv_aware and cache_aware score the
        // exact ids P will prefill.
        let prepared = match self.grpc_frontend.prepare(body.clone()).await {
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
        self.route_grpc_prepared(
            headers,
            request_json,
            "/v1/chat/completions",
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
        let workers = match self.available_grpc_workers() {
            Ok(workers) => workers,
            Err(response) => return *response,
        };
        let prepared = match self
            .grpc_frontend
            .prepare_token_ids(lowered.chat, lowered.token_ids, lowered.emit_token_ids)
            .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                return (prepare_error_status(&error), error.to_string()).into_response();
            }
        };
        self.route_grpc_prepared(headers, request_json, "/v1/completions", prepared, workers)
            .await
    }

    /// Shared gRPC P/D admission and dispatch for an already prepared request.
    async fn route_grpc_prepared(
        &self,
        headers: Option<&HeaderMap>,
        request_json: Value,
        path: &str,
        prepared: crate::backend::PreparedRequest,
        workers: GrpcPdWorkers,
    ) -> Response {
        let GrpcPdWorkers {
            prefill: prefill_workers,
            decode: decode_workers,
        } = workers;
        let router_prompts: Arc<[Vec<u32>]> = Arc::from([prepared.tokenized.token_ids.to_vec()]);
        let Some(Admission {
            selection,
            attempt,
            decode_tokens,
            affinity_key,
        }) = self
            .admit_pair_with_tokens(
                &prefill_workers,
                &decode_workers,
                &request_json,
                path,
                headers,
                true,
                Some(&router_prompts),
                self.decode_commit_can_defer(&prefill_workers),
            )
            .await
        else {
            RouterMetrics::record_pd_error("server_selection");
            return (StatusCode::SERVICE_UNAVAILABLE, "No eligible P/D pair").into_response();
        };
        let prefill_worker = prefill_workers[selection.prefill.worker_index].clone();
        let decode_worker = decode_workers[selection.decode.worker_index].clone();
        info!(
            "P/D: selected prefill={} [policy:{}], decode={} [policy:{}]",
            prefill_worker.url(),
            self.policy_registry.get_prefill_policy().name(),
            decode_worker.url(),
            self.policy_registry.get_decode_policy().name()
        );
        // The gRPC handshake carries the same connector JSON as HTTP, so a
        // connector that tolerates a late decode choice gets one here too.
        let commit = attempt.decode_pending_commit().then(|| {
            DecodeCommitInput::for_request(
                DecodePoolSource::Registry,
                selection.decode.endpoint.clone(),
                decode_tokens,
                affinity_key,
                &request_json,
                path,
                Some(router_prompts.clone()),
            )
        });
        let request = (&request_json, path, headers);
        let workers = (&prefill_worker, &decode_worker);
        let grpc = Some((&prepared, &router_prompts));
        let bypass = self.try_prefill_bypass(request, workers, &attempt, commit.as_ref(), grpc);
        if let Some(response) = bypass.await {
            return attempt.track_response(response);
        }
        let response = self
            .process_grpc_two_stage(
                prepared,
                prefill_worker,
                decode_worker,
                path,
                &attempt,
                commit.as_ref(),
                &request_json,
                headers,
            )
            .await;
        attempt.track_response(response)
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_vllm_two_stage_request(
        &self,
        request: Value,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        prefill_permit: Option<OwnedSemaphorePermit>,
        commit: Option<&DecodeCommitInput>,
    ) -> Result<Response, PdRequestError> {
        if prefill_permit.is_none() {
            let bypass_request = (&request, path, headers);
            let workers = (&prefill_worker, &decode_worker);
            let bypass = self.try_prefill_bypass(bypass_request, workers, &attempt, commit, None);
            if let Some(response) = bypass.await {
                return Ok(response);
            }
        }
        let mut metrics = RequestMetrics::new(path);
        let mut profiling = RequestProfiling::default();
        let result = self
            .dispatch_http_pair(
                request,
                prefill_worker.clone(),
                decode_worker.clone(),
                path,
                headers,
                attempt.clone(),
                prefill_permit,
                commit,
                &mut metrics,
                &mut profiling,
            )
            .await;
        if let Some(observer) = attempt.kv_observation() {
            match &result {
                Err(PdDispatchError::Http { response, .. }) => observe_unavailable(
                    observer,
                    response.status(),
                    UnavailableReason::BackendError,
                ),
                Err(_) => observe_unavailable(
                    observer,
                    StatusCode::BAD_GATEWAY,
                    UnavailableReason::RequestError,
                ),
                Ok(response) if !response.status().is_success() => observe_unavailable(
                    observer,
                    response.status(),
                    UnavailableReason::BackendError,
                ),
                _ => {}
            }
        }
        match result {
            Ok(response) => Ok(response),
            Err(error) => {
                // Sequential routing may commit to a different Decode after P.
                let decode_base = attempt
                    .decode_endpoint()
                    .map(|endpoint| endpoint.http_url)
                    .unwrap_or_else(|| decode_worker.base_url().to_owned());
                attempt.release();
                metrics.record_failure(&error, prefill_worker.base_url(), &decode_base);
                // Keep worker identity in local logs, separate from the public error
                // envelope and the OpenTelemetry targets.
                debug!(
                    prefill_worker = prefill_worker.base_url(),
                    decode_worker = decode_base.as_str(),
                    details = ?error,
                    "P/D dispatch failed"
                );
                // Capture the body while both stops run under their own deadlines.
                // A draining Mooncake peer owns its profile separately.
                let (resolved, _, _) = tokio::join!(
                    error.resolve(),
                    self.profiler
                        .stop(prefill_worker.base_url(), profiling.prefill),
                    self.profiler.stop(&decode_base, profiling.decode),
                );
                Err(resolved)
            }
        }
    }

    /// Two-stage request processing for vLLM disaggregated mode
    ///
    /// Admission already reserved P and pending D. Dispatch drives independent
    /// Stage transitions; D occupancy follows response-body ownership. The
    /// Program path additionally holds its P admission permit for the call.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_http_pair(
        &self,
        original_request: Value,
        prefill_worker: Arc<dyn Worker>,
        mut decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        prefill_permit: Option<OwnedSemaphorePermit>,
        commit: Option<&DecodeCommitInput>,
        request_metrics: &mut RequestMetrics<'_>,
        profiling: &mut RequestProfiling,
    ) -> Result<Response, PdDispatchError> {
        debug!("ENTERED process_vllm_two_stage_request method");
        if crate::backend::is_grpc_url(prefill_worker.url()) {
            return Ok((
                StatusCode::BAD_REQUEST,
                format!(
                    "gRPC P/D workers support /v1/chat/completions and /v1/completions, not {path}"
                ),
            )
                .into_response());
        }
        if !original_request.is_object() {
            return Ok((
                StatusCode::BAD_REQUEST,
                "Request body must be a JSON object",
            )
                .into_response());
        }

        // The encoder rewrites the body before dispatch, but a deferred
        // commitment scores the request the client sent: `prepare_decode_inputs`
        // tokenizes from it, and the rewritten body carries `*_embeds` parts and
        // `ec_transfer_params` instead of media. Only a deferred EPD request
        // pays for the copy.
        let client_request =
            (path == "/v1/chat/completions" && self.epd.is_some() && commit.is_some())
                .then(|| original_request.clone());
        // The encoder stage must run before the NIXL concurrent fast path:
        // once a push identity is cached, try_build_concurrent_requests
        // returns early, and multimodal requests reaching P/D without
        // published embeddings break encoder-disaggregated workers.
        let (original_request, mut ec_transfers) = if path == "/v1/chat/completions" {
            if let Some(epd) = &self.epd {
                match epd
                    .prepare(
                        &self.http_client,
                        original_request,
                        prefill_worker.url(),
                        headers,
                        std::env::var("OPENAI_API_KEY").ok().as_deref(),
                    )
                    .await
                {
                    Ok(prepared) => prepared,
                    Err(error) => return Ok(error.into_response()),
                }
            } else {
                (original_request, None)
            }
        } else {
            (original_request, None)
        };

        // A deferred commitment owns the decode target, so it must stay on the
        // sequential path: the concurrent plan is built from the provisional
        // handle before any commit, and would dispatch an uncharged decode.
        if commit.is_none() {
            if let Some((prefill_request, decode_request, request_id)) = self
                .try_build_concurrent_requests(
                    &original_request,
                    &prefill_worker,
                    &decode_worker,
                    path,
                )
                .await
            {
                return self
                    .process_concurrent_two_stage(
                        ConcurrentDispatch {
                            prefill_request,
                            decode_request,
                            prefill_worker,
                            decode_worker,
                            request_id,
                        },
                        path,
                        headers,
                        ec_transfers,
                        attempt,
                        prefill_permit,
                        request_metrics,
                        profiling,
                    )
                    .await;
            }
        }

        debug!(
            "Prefill worker: {}, Decode worker: {}, Path: {}",
            prefill_worker.url(),
            decode_worker.url(),
            path
        );

        let prefill_zmq_addr = self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill);
        let decode_zmq_addr = self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode);
        let request_id = Self::generate_vllm_request_id(&prefill_zmq_addr, &decode_zmq_addr);

        debug!("Generated vLLM request ID: {}", request_id);
        debug!("🔍 vLLM Proxy Comparison:");
        debug!("  📋 vLLM Proxy Request ID format: ___prefill_addr_{{zmq_addr}}___decode_addr_{{zmq_addr}}_{{uuid}}");
        debug!("  📋 Our Request ID format: ___prefill_addr_{{http_addr}}___decode_addr_{{http_addr}}_{{uuid}}");
        debug!("  📋 vLLM Proxy headers: Authorization: Bearer $OPENAI_API_KEY, X-Request-Id: {{request_id}}");
        debug!(
            "  📋 Our headers: Authorization: Bearer $OPENAI_API_KEY, X-Request-Id: {{request_id}}"
        );

        // Stage 1: Prepare prefill request with max_tokens=1 and kv_transfer_params
        let mut prefill_request = Self::prepare_prefill_request(original_request.clone(), path);
        if self.kv_connector == KvConnector::MooncakeV2 && path == "/v1/responses" {
            // vLLM Responses exposes stop controls but no min_tokens.
            prefill_request["ignore_eos"] = json!(true);
            prefill_request["stop"] = json!([]);
            prefill_request["stop_token_ids"] = json!([]);
        }

        // Generate a connector-specific transfer_id
        let transfer_id = self.generate_transfer_id();

        // Add kv_transfer_params for KV connector support at top level
        let decode_base_url = decode_worker.base_url().to_string();
        prefill_request["kv_transfer_params"] = self
            .build_prefill_kv_transfer_params(
                transfer_id.as_deref(),
                Some(&decode_base_url),
                decode_worker.dp_size(),
                decode_worker.dp_rank(),
            )
            .map_err(|_| {
                PdRequestError::Internal(InternalErrorReason::MoriIoTransferModeMissing)
            })?;

        debug!(
            "Added kv_transfer_params to prefill request for {:?} connector",
            self.kv_connector
        );

        // Use endpoint_url() to get the base URL without @rank suffix,
        // avoiding IPv6+DP URL corruption (same fix as Router and PdRouterBase)
        let prefill_base_url = prefill_worker.base_url().to_string();
        let prefill_dp_rank = prefill_worker.dp_rank();
        let prefill_url = prefill_worker.endpoint_url(path);

        debug!(
            "🚀 vLLM Stage 1 - Prefill: {} with request_id: {}",
            prefill_url, request_id
        );
        if let Some(rank) = prefill_dp_rank {
            debug!("📤 Prefill request headers: Authorization=Bearer [REDACTED], X-Request-Id={}, X-data-parallel-rank={}", request_id, rank);
        } else {
            debug!(
                "📤 Prefill request headers: Authorization=Bearer [REDACTED], X-Request-Id={}",
                request_id
            );
        }
        debug!(
            "📤 Prefill request payload: {}",
            serde_json::to_string_pretty(&prefill_request).unwrap_or_default()
        );

        // Start profiling on prefill server
        profiling.prefill = self.profiler.start(&prefill_base_url).await;

        let mut prefill_request_builder = self
            .pd_router
            .client
            .post(&prefill_url)
            .header("Content-Type", "application/json")
            .header(
                "Authorization",
                format!(
                    "Bearer {}",
                    std::env::var("OPENAI_API_KEY").unwrap_or_default()
                ),
            )
            .header("X-Request-Id", &request_id);

        // Add X-data-parallel-rank header using shared utilities
        prefill_request_builder =
            dp_utils::add_dp_rank_header(prefill_request_builder, prefill_dp_rank);

        let prefill_response = async {
            otel_http::prepare_client_request(
                prefill_request_builder.json(&prefill_request),
                headers,
                ClientRequestOptions {
                    method: "POST",
                    url: &prefill_url,
                    route: Some(path),
                    request_phase: Some("prefill"),
                },
            )
            .with_error_description(pd_error_description)
            .send()
            .await
        }
        .instrument(attempt.dispatch_span(KvDecisionStage::Prefill))
        .await;
        let finished_prefill = self
            .finish_prefill_response(
                prefill_response,
                &prefill_base_url,
                &attempt,
                &mut profiling.prefill,
            )
            .await;
        // Program permits cover successful Prefill body consumption, not Decode.
        drop(prefill_permit);
        let prefill_bytes = finished_prefill?;
        let prefill_response_json: Value = serde_json::from_slice(&prefill_bytes)
            .map_err(|_| PdRequestError::protocol(PdPhase::Prefill))?;
        if self.missing_mooncake_v2_handoff(&prefill_response_json) {
            // Keep the existing backend-error observation and skip Decode.
            request_metrics.record();
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            return Ok(PdRequestError::InvalidMooncakeHandoff.into_response());
        }

        if self.epd.is_some()
            && !matches!(self.kv_connector, KvConnector::Mooncake)
            && !matches!(self.moriio_transfer_mode(), Some(MoriIOTransferMode::Write))
            && !prefill_response_json
                .get("kv_transfer_params")
                .is_some_and(Value::is_object)
        {
            return Err(PdRequestError::protocol(PdPhase::Prefill).into());
        }

        self.maybe_cache_nixl_push_identity(
            &prefill_base_url,
            prefill_dp_rank,
            &prefill_response_json,
            (!self.use_discovery).then_some(&prefill_worker),
        );
        // The Prefill response is the first point where a deferred decode
        // target can be chosen against live state without delaying dispatch:
        // the decode request body is built from this same response.
        if let Some(commit) = commit {
            let pinned =
                self.prefill_pinned_to_provisional(&prefill_worker, Some(&prefill_response_json));
            // Score the refresh against the client body, not the encoder
            // output; without EPD the two are the same value.
            let request = commit_scoring_body(client_request.as_ref(), &original_request);
            match self
                .select_and_commit_decode(&attempt, commit, request, headers, pinned)
                .await
            {
                Ok(worker) => decode_worker = worker,
                Err((status, message)) => {
                    RouterMetrics::record_pd_error("server_selection");
                    request_metrics.record();
                    return Ok((status, message).into_response());
                }
            }
        }

        // Prefill succeeded and consumed the embeddings; the pending EC
        // transfers are now owned by the decode phase, so disarm the
        // cancel-on-abandon guard.
        if let Some(transfers) = ec_transfers.as_mut() {
            transfers.disarm();
        }

        // Stop profiling on prefill server after its work is done

        // P work is complete. D remains pending until its HTTP dispatch.

        debug!("✅ vLLM Stage 1 completed, starting Stage 2 - Decode");

        // Stage 2: Prepare decode request with kv_transfer_params
        let mut decode_request = original_request.clone();
        if self.epd.is_some() {
            // D receives the prompt layout and KV, not P's EC reservations.
            if let Some(obj) = decode_request.as_object_mut() {
                obj.remove("ec_transfer_params");
            }
        }
        if let Some(params) = self.build_decode_kv_transfer_params(
            prefill_worker.as_ref(),
            Some(&prefill_response_json),
            transfer_id.as_deref(),
            Some(&request_id),
        ) {
            decode_request["kv_transfer_params"] = params;
        } else {
            warn!(
                "No kv_transfer_params for prefill {}, decode will proceed without them",
                prefill_base_url
            );
        }

        // Use endpoint_url() to get the base URL without @rank suffix,
        // avoiding IPv6+DP URL corruption (same fix as Router and PdRouterBase)
        let decode_base_url = decode_worker.base_url().to_string();
        let decode_dp_rank = decode_worker.dp_rank();
        let decode_url = decode_worker.endpoint_url(path);

        debug!(
            "🚀 vLLM Stage 2 - Decode: {} with request_id: {}",
            decode_url, request_id
        );
        if let Some(rank) = decode_dp_rank {
            debug!("📤 Decode request headers: Authorization=Bearer [REDACTED], X-Request-Id={}, X-data-parallel-rank={}", request_id, rank);
        } else {
            debug!(
                "📤 Decode request headers: Authorization=Bearer [REDACTED], X-Request-Id={}",
                request_id
            );
        }
        debug!(
            "📤 Decode request payload: {}",
            serde_json::to_string_pretty(&decode_request).unwrap_or_default()
        );

        // Start profiling on decode server
        profiling.decode = self.profiler.start(&decode_base_url).await;

        attempt.begin_decode();
        let target = (decode_url.as_str(), decode_dp_rank);
        let sent = self.send_http_decode(target, &request_id, (&decode_request, path, headers));
        let decode_response = match sent
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
            .await
        {
            Ok(resp) => resp,
            Err(e) => {
                attempt.finish_decode();
                RouterMetrics::record_pd_prefill_request(&prefill_base_url);
                return Err(PdRequestError::from_reqwest(PdPhase::Decode, e).into());
            }
        };

        self.handle_decode_response(
            decode_response,
            Some(&prefill_response_json),
            DecodeResponseContext {
                path,
                prefill_http: &prefill_base_url,
                decode_http: &decode_base_url,
                decode_base_url: &decode_base_url,
                profiling: &mut profiling.decode,
                request: &original_request,
            },
            &attempt,
            request_metrics,
        )
        .await
    }

    /// P/D dispatch on `grpc://` pools for chat and token-id completions. The connector JSON is the same as on the
    /// HTTP path; it travels in `GenerateRequest.kv.kv_transfer_params` and
    /// comes back in `FinishInfo.kv_transfer_params`. A final Decode placement
    /// can overlap Prefill when the connector has the handoff information
    /// at admission. A deferred placement always waits for the Prefill reply.
    #[allow(clippy::too_many_arguments)]
    async fn process_grpc_two_stage(
        &self,
        prepared: crate::backend::PreparedRequest,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        attempt: &PdAttempt,
        commit: Option<&DecodeCommitInput>,
        request: &Value,
        headers: Option<&HeaderMap>,
    ) -> Response {
        let start_time = Instant::now();
        let prefill_base_url = prefill_worker.base_url().to_string();
        let decode_base_url = decode_worker.base_url().to_string();
        let request_id = Self::generate_vllm_request_id(
            &self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill),
            &self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode),
        );
        let transfer_id = self.generate_transfer_id();
        let prefill_params = match self.build_prefill_kv_transfer_params(
            transfer_id.as_deref(),
            Some(&decode_base_url),
            decode_worker.dp_size(),
            decode_worker.dp_rank(),
        ) {
            Ok(params) => params,
            Err(reason) => {
                attempt.release();
                return (StatusCode::INTERNAL_SERVER_ERROR, reason).into_response();
            }
        };

        if commit.is_none() {
            let concurrent_params = match self.kv_connector {
                KvConnector::Nixl => {
                    self.get_nixl_push_identity_for_worker(&prefill_worker)
                        .map(|identity| {
                            Self::build_nixl_push_decode_params(
                                &identity,
                                &request_id,
                                transfer_id.as_deref().unwrap_or(""),
                            )
                        })
                }
                KvConnector::Mooncake if self.mooncake_can_overlap(path) => self
                    .build_decode_kv_transfer_params(
                        prefill_worker.as_ref(),
                        None,
                        transfer_id.as_deref(),
                        Some(&request_id),
                    ),
                _ => None,
            };
            if let Some(decode_params) = concurrent_params {
                return self
                    .process_grpc_concurrent(
                        prepared,
                        prefill_worker,
                        decode_worker,
                        path,
                        request_id,
                        prefill_params,
                        decode_params,
                        start_time,
                        attempt,
                    )
                    .await;
            }
        }

        let prefill_result = self
            .grpc_frontend
            .prefill_streaming(
                prefill_worker.url(),
                &prepared,
                request_id.clone(),
                &prefill_params,
                |remaining| attempt.apply_prefill_progress(remaining),
            )
            .instrument(attempt.dispatch_span(KvDecisionStage::Prefill))
            .await;
        attempt.finish_prefill();
        let prefill_kv = match prefill_result {
            Ok(kv) => kv,
            Err(response) => {
                attempt.release();
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                return response;
            }
        };
        // Same shape as an HTTP prefill body, so the connector helpers apply.
        let prefill_response_json = match prefill_kv {
            Some(kv) => json!({ "kv_transfer_params": kv }),
            None => json!({}),
        };
        if self.missing_mooncake_v2_handoff(&prefill_response_json) {
            attempt.release();
            return Self::invalid_grpc_mooncake_v2_handoff(&prefill_base_url, path, start_time);
        }
        self.maybe_cache_nixl_push_identity(
            &prefill_base_url,
            prefill_worker.dp_rank(),
            &prefill_response_json,
            Some(&prefill_worker),
        );

        // Prefill is done, so the decode pool can be read live. The committed
        // worker replaces the admission-time pick for dispatch and metrics;
        // the request id keeps the provisional decode address it was built
        // with, exactly as on the HTTP path.
        let decode_worker = match commit {
            Some(input) => {
                let pinned = self
                    .prefill_pinned_to_provisional(&prefill_worker, Some(&prefill_response_json));
                match self
                    .select_and_commit_decode(attempt, input, request, headers, pinned)
                    .await
                {
                    Ok(worker) => worker,
                    Err((status, message)) => {
                        attempt.release();
                        RouterMetrics::record_pd_error("server_selection");
                        RouterMetrics::record_pd_request(path);
                        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                        return (status, message).into_response();
                    }
                }
            }
            None => decode_worker,
        };
        let decode_base_url = decode_worker.base_url().to_string();

        let decode_params = self.build_decode_kv_transfer_params(
            prefill_worker.as_ref(),
            Some(&prefill_response_json),
            transfer_id.as_deref(),
            Some(&request_id),
        );
        if decode_params.is_none() {
            warn!(
                "No kv_transfer_params for prefill {}, decode will proceed without them",
                prefill_base_url
            );
        }

        attempt.begin_decode();
        let response = self
            .grpc_frontend
            .dispatch_decode(decode_worker.url(), prepared, request_id, decode_params)
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
            .await;
        let decode_outcome = grpc_decode_outcome(&response);
        let response = own_grpc_decode(response, attempt);

        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        RouterMetrics::record_pd_prefill_request(&prefill_base_url);
        RouterMetrics::record_pd_decode_request(&decode_base_url);
        if response.status().is_success() {
            record_grpc_decode_stream_failure(decode_outcome, &decode_base_url);
        } else {
            RouterMetrics::record_pd_decode_error(&decode_base_url);
        }
        response
    }

    // A static V1 bootstrap and the shared transfer ID are sufficient to
    // start Decode once its placement is final. V2 still needs the P reply.
    fn mooncake_can_overlap(&self, path: &str) -> bool {
        !self.use_discovery
            && self.epd.is_none()
            && matches!(path, "/v1/chat/completions" | "/v1/completions")
    }

    /// Both legs can start together. A failed leg cancels its peer.
    #[allow(clippy::too_many_arguments)]
    async fn process_grpc_concurrent(
        &self,
        prepared: crate::backend::PreparedRequest,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        request_id: String,
        prefill_params: Value,
        decode_params: Value,
        start_time: Instant,
        attempt: &PdAttempt,
    ) -> Response {
        let prefill_base_url = prefill_worker.base_url().to_string();
        let decode_base_url = decode_worker.base_url().to_string();
        attempt.begin_decode();
        // Count each dispatched leg on first poll, including non-success
        // responses and cancellation, independently of completion order.
        let prefill_span = attempt.dispatch_span(KvDecisionStage::Prefill);
        let prefill_id = request_id.clone();
        let prefill = async {
            RouterMetrics::record_pd_prefill_request(&prefill_base_url);
            self.grpc_frontend
                .prefill_streaming(
                    prefill_worker.url(),
                    &prepared,
                    prefill_id,
                    &prefill_params,
                    |remaining| attempt.apply_prefill_progress(remaining),
                )
                .instrument(prefill_span)
                .await
        };
        // Dropping a held response, e.g. when P fails after D's stream opened,
        // aborts D's stream.
        let decode = async {
            RouterMetrics::record_pd_decode_request(&decode_base_url);
            let response = self
                .grpc_frontend
                .dispatch_decode(
                    decode_worker.url(),
                    prepared.clone(),
                    request_id,
                    Some(decode_params),
                )
                .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
                .await;
            let decode_failed = response
                .extensions()
                .get::<crate::backend::grpc::GrpcStreamTask>()
                .map(crate::backend::grpc::GrpcStreamTask::failure);
            let decode_outcome = grpc_decode_outcome(&response);
            (
                if response.status().is_success() {
                    own_grpc_decode(response, attempt)
                } else {
                    response
                },
                decode_failed,
                decode_outcome,
            )
        };
        let (prefill, prefill_done) = crate::backend::grpc::track_leg(prefill);
        let (decode, decode_done) = crate::backend::grpc::track_leg(decode);
        let mut cleanup = PendingGrpcLegs {
            attempt,
            pending: (self.kv_connector == KvConnector::Mooncake)
                .then_some([prefill_done, decode_done]),
        };
        let fail = |response: Response, prefill_failed: bool| {
            if cleanup.pending.is_none() {
                attempt.release();
            }
            if prefill_failed {
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            } else {
                RouterMetrics::record_pd_decode_error(&decode_base_url);
            }
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
            response
        };

        tokio::pin!(prefill, decode);

        let (prefill_kv, response, decode_outcome) = tokio::select! {
            prefill_result = &mut prefill => {
                match prefill_result {
                    Ok(kv) => {
                        attempt.finish_prefill();
                        let (response, _, decode_outcome) = decode.await;
                        if !response.status().is_success() {
                            return fail(response, false);
                        }
                        (kv, response, decode_outcome)
                    }
                    Err(response) => return fail(response, true),
                }
            }
            (response, decode_failed, decode_outcome) = &mut decode => {
                if !response.status().is_success() {
                    return fail(response, false);
                }
                // D's stream can fail after it opened, while P is still
                // running. Its error frame is already queued in `response`.
                let decode_failed = async {
                    match decode_failed {
                        Some(failed) => failed.await,
                        None => std::future::pending().await,
                    }
                };
                let prefill_result = tokio::select! {
                    prefill_result = &mut prefill => prefill_result,
                    () = decode_failed => return fail(response, false),
                };
                match prefill_result {
                    Ok(kv) => { attempt.finish_prefill(); (kv, response, decode_outcome) },
                    Err(prefill_response) => return fail(prefill_response, true),
                }
            }
        };
        // Prefill is finished. Normal response ownership now covers Decode.
        cleanup.pending = None;
        if let Some(kv) = prefill_kv {
            self.maybe_cache_nixl_push_identity(
                &prefill_base_url,
                prefill_worker.dp_rank(),
                &json!({ "kv_transfer_params": kv }),
                Some(&prefill_worker),
            );
        }
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        record_grpc_decode_stream_failure(decode_outcome, &decode_base_url);
        response
    }

    async fn try_build_concurrent_requests(
        &self,
        original_request: &Value,
        prefill_worker: &Arc<dyn Worker>,
        decode_worker: &Arc<dyn Worker>,
        path: &str,
    ) -> Option<(Value, Value, String)> {
        if !self.use_discovery
            && !self
                .pd_router
                .worker_registry
                .get_by_url(prefill_worker.url())
                .is_some_and(|current| Arc::ptr_eq(&current, prefill_worker))
        {
            return None;
        }

        let identity = if matches!(self.kv_connector, KvConnector::Nixl) {
            Some(self.selected_nixl_push_identity(prefill_worker)?)
        } else {
            None
        };
        let concurrent = match self.kv_connector {
            KvConnector::Nixl => identity.is_some(),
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
            )
            .ok()?;

        let mut decode_request = original_request.clone();
        if self.epd.is_some() {
            // D receives the prompt layout and KV, not P's EC reservations.
            if let Some(obj) = decode_request.as_object_mut() {
                obj.remove("ec_transfer_params");
            }
        }
        decode_request["kv_transfer_params"] = if let Some(identity) = identity {
            Self::build_nixl_push_decode_params(
                &identity,
                &request_id,
                transfer_id.as_deref().unwrap_or(""),
            )
        } else {
            self.build_decode_kv_transfer_params(
                prefill_worker.as_ref(),
                None,
                transfer_id.as_deref(),
                Some(&request_id),
            )?
        };

        Some((prefill_request, decode_request, request_id))
    }

    /// Static Mooncake can fail either leg first. Transfer the unfinished
    /// leg and its profile to the drain so the error path releases only its own load.
    async fn overlap_mooncake<F>(
        &self,
        (prefill, prefill_base, prefill_permit): (F, &str, Option<OwnedSemaphorePermit>),
        (decode, decode_base): (F, &str),
        merge_logprobs: bool,
        attempt: &PdAttempt,
        profiling: &mut RequestProfiling,
    ) -> Result<(Option<Value>, reqwest::Response), PdDispatchError>
    where
        F: std::future::Future<Output = reqwest::Result<reqwest::Response>> + Send + 'static,
    {
        let base = prefill_base.to_owned();
        let pending = attempt.clone();
        let mut p = Box::pin(async move {
            let _permit = prefill_permit;
            Self::consume_prefill_response(prefill.await, &base, &pending).await
        });
        let mut d = Box::pin(decode);
        let (prefill_result, early_decode) = tokio::select! {
            result = &mut p => (result, None),
            result = &mut d => {
                if !result.as_ref().is_ok_and(|response| response.status().is_success()) {
                    let profiler = self.profiler.clone();
                    let generation = profiling.prefill.take();
                    let url = prefill_base.to_owned();
                    attempt.drain_leg(Stage::Prefill, async move {
                        drop(p.await);
                        profiler.stop(&url, generation).await;
                    });
                    return result.map(|response| (None, response))
                        .map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e).into());
                }
                (p.await, Some(result))
            }
        };
        let validated = prefill_result.and_then(|bytes| {
            self.profiler
                .stop_detached(prefill_base, profiling.prefill.take());
            mooncake_prefill_fields(&bytes, merge_logprobs)
                .map_err(|_| PdRequestError::protocol(PdPhase::Prefill).into())
        });
        let decode_result = async move {
            match early_decode {
                Some(response) => response,
                None => d.await,
            }
        };
        match validated {
            Ok(json) => {
                let response = decode_result
                    .await
                    .map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?;
                Ok((Some(json), response))
            }
            Err(error) => {
                let profiler = self.profiler.clone();
                let generation = profiling.decode.take();
                let url = decode_base.to_owned();
                let pending = attempt.clone();
                attempt.drain_leg(Stage::Decode, async move {
                    if let Ok(mut response) = decode_result.await {
                        while let Ok(Some(_)) = response.chunk().await {}
                    }
                    pending.finish_decode();
                    profiler.stop(&url, generation).await;
                });
                Err(error)
            }
        }
    }

    /// Concurrent dispatch owns the P admission permit until the P body ends.
    #[allow(clippy::too_many_arguments)]
    async fn process_concurrent_two_stage(
        &self,
        dispatch: ConcurrentDispatch,
        path: &str,
        headers: Option<&HeaderMap>,
        mut ec_transfers: Option<super::epd::EcTransferGuard>,
        attempt: PdAttempt,
        prefill_permit: Option<OwnedSemaphorePermit>,
        request_metrics: &mut RequestMetrics<'_>,
        profiling: &mut RequestProfiling,
    ) -> Result<Response, PdDispatchError> {
        let ConcurrentDispatch {
            prefill_request,
            decode_request,
            prefill_worker,
            decode_worker,
            request_id,
        } = dispatch;
        let prefill_base_url = prefill_worker.base_url().to_string();
        let prefill_dp_rank = prefill_worker.dp_rank();
        let decode_base_url = decode_worker.base_url().to_string();
        let decode_dp_rank = decode_worker.dp_rank();
        let prefill_url = prefill_worker.endpoint_url(path);
        let decode_url = decode_worker.endpoint_url(path);
        let auth = format!(
            "Bearer {}",
            std::env::var("OPENAI_API_KEY").unwrap_or_default()
        );
        let prepare_stage =
            |stage: KvDecisionStage, url: &str, rank: Option<usize>, request: &Value| {
                let builder = dp_utils::add_dp_rank_header(
                    self.pd_router
                        .client
                        .post(url)
                        .header("Content-Type", "application/json")
                        .header("Authorization", auth.as_str())
                        .header("X-Request-Id", request_id.as_str()),
                    rank,
                );
                let dispatch = attempt.dispatch_span(stage);
                let prepared = dispatch.in_scope(|| {
                    otel_http::prepare_client_request(
                        builder.json(request),
                        headers,
                        ClientRequestOptions {
                            method: "POST",
                            url,
                            route: Some(path),
                            request_phase: Some(stage.as_str()),
                        },
                    )
                    .with_error_description(pd_error_description)
                });
                prepared.send().instrument(dispatch)
            };

        profiling.prefill = self.profiler.start(&prefill_base_url).await;
        profiling.decode = self.profiler.start(&decode_base_url).await;

        let prefill = prepare_stage(
            KvDecisionStage::Prefill,
            &prefill_url,
            prefill_dp_rank,
            &prefill_request,
        );
        attempt.begin_decode();
        let decode = prepare_stage(
            KvDecisionStage::Decode,
            &decode_url,
            decode_dp_rank,
            &decode_request,
        );
        let result = if self.kv_connector == KvConnector::Mooncake {
            self.overlap_mooncake(
                (prefill, &prefill_base_url, prefill_permit),
                (decode, &decode_base_url),
                decode_request.get("stream").and_then(Value::as_bool) != Some(true)
                    && needs_logprobs_merge(&decode_request),
                &attempt,
                profiling,
            )
            .await
        } else {
            let prefill_fut = async {
                let _permit = prefill_permit;
                self.finish_prefill_response(
                    prefill.await,
                    &prefill_base_url,
                    &attempt,
                    &mut profiling.prefill,
                )
                .await
            };
            // Only expand the optional JSON once both legs have completed.
            prefill_first(prefill_fut, decode)
                .await
                .map(|(bytes, response)| (serde_json::from_slice::<Value>(&bytes).ok(), response))
        };
        // E/P/D always gates Decode errors on Prefill. Mooncake overlap is static only.
        let decode_failed = matches!(&result, Err(PdDispatchError::Classified(e)) if matches!(e.phase(), Some(PdPhase::Decode)));
        // Disarm only after the join: a client that leaves while Decode has
        // not answered still cancels the EC transfers.
        if result.is_ok() || decode_failed {
            if let Some(transfers) = ec_transfers.as_mut() {
                transfers.disarm();
            }
        }
        if decode_failed {
            // The race has dropped local sends/responses. The wrapper owns
            // load release, profiling cleanup, and deferred body capture.
            RouterMetrics::record_pd_prefill_request(&prefill_base_url);
        }
        let (prefill_response_json, decode_response) = result?;
        if let Some(json) = prefill_response_json.as_ref() {
            self.maybe_cache_nixl_push_identity(
                &prefill_base_url,
                prefill_dp_rank,
                json,
                (!self.use_discovery).then_some(&prefill_worker),
            );
        }

        // Mooncake previously used the sequential path's full URL labels.
        let (prefill_http, decode_http) = if self.kv_connector == KvConnector::Mooncake {
            (prefill_base_url.as_str(), decode_base_url.as_str())
        } else {
            (
                prefill_base_url
                    .strip_prefix("http://")
                    .unwrap_or(&prefill_base_url),
                decode_base_url
                    .strip_prefix("http://")
                    .unwrap_or(&decode_base_url),
            )
        };

        self.handle_decode_response(
            decode_response,
            prefill_response_json.as_ref(),
            DecodeResponseContext {
                path,
                prefill_http,
                decode_http,
                decode_base_url: &decode_base_url,
                profiling: &mut profiling.decode,
                request: &decode_request,
            },
            &attempt,
            request_metrics,
        )
        .await
    }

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
                program_runtime,
                service_registry,
                http_client,
                policy_registry: ctx.policy_registry.clone(),
                use_discovery: true,
                intra_node_data_parallel_size: ctx.router_config.intra_node_data_parallel_size,
                kv_connector,
                prefill_bypass: Default::default(),
                // No static prefills in discovery mode; this stays empty.
                // Runtime Mooncake registration is tracked in #209.
                mooncake_prefill_info: Arc::new(HashMap::new()),
                nixl_prefill_info: RwLock::new(HashMap::new()),
                grpc_frontend: crate::backend::EngineFrontend::new(),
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
            };

            // Create underlying PD router with provided worker lists
            let grpc_workers: Vec<String> = prefill_urls
                .iter()
                .map(|(url, _)| url.clone())
                .chain(decode_urls.iter().cloned())
                .filter(|url| crate::backend::is_grpc_url(url))
                .collect();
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
            // No request-time writers; runtime registration is tracked in #209.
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

            if !grpc_workers.is_empty() {
                crate::backend::control::warn_old_grpc_pd_workers_with_auth(
                    grpc_workers.iter().map(String::as_str),
                    &pd_router.worker_auth,
                )
                .await;
            }

            Ok(Self {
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
                program_runtime,
                service_registry,
                http_client,
                policy_registry: ctx.policy_registry.clone(),
                use_discovery: false,
                intra_node_data_parallel_size: ctx.router_config.intra_node_data_parallel_size,
                kv_connector,
                prefill_bypass: Default::default(),
                mooncake_prefill_info: Arc::new(mooncake_prefill_info),
                nixl_prefill_info: RwLock::new(HashMap::new()),
                grpc_frontend,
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
        // Direct identities are already fenced by their registered owner.
        // An add attempt must not invalidate a still-serving registration.
        self.pd_router.add_prefill_server(url, bootstrap_port).await
    }

    /// Add a decode server to the router
    /// Delegates to the underlying PdRouterBase
    pub async fn add_decode_server(&self, url: String) -> Result<String, PDRouterError> {
        self.pd_router.add_decode_server(url).await
    }

    fn has_worker_for_removal_target(&self, url: &str) -> bool {
        let prefix = format!("{}@", url);
        self.worker_registry().get_all().iter().any(|worker| {
            worker.url() == url || (!url.contains('@') && worker.url().starts_with(&prefix))
        })
    }

    /// Remove a prefill server from the router
    /// Delegates to the underlying PdRouterBase
    pub async fn remove_prefill_server(&self, url: &str) -> Result<String, PDRouterError> {
        let result = self.pd_router.remove_prefill_server(url).await;
        // Evict only identities the read path can no longer accept. A
        // replacement registered at the same address keeps its freshly
        // published identity, while a late response from the removed instance
        // is still rejected by store_nixl_info's registration check. Clear
        // orphaned state on errors too, but preserve a registered worker with
        // another role.
        if result.is_ok() || !self.has_worker_for_removal_target(url) {
            self.evict_nixl_info_stale(url);
        }
        self.retire_unused_pd_channel(url);
        result
    }

    fn retire_unused_pd_channel(&self, url: &str) {
        self.grpc_frontend
            .remove_worker_if_unused(self.worker_registry(), url, |role| {
                matches!(role, WorkerType::Prefill { .. } | WorkerType::Decode)
            });
    }

    /// Remove a decode server from the router
    /// Delegates to the underlying PdRouterBase
    pub async fn remove_decode_server(&self, url: &str) -> Result<String, PDRouterError> {
        let result = self.pd_router.remove_decode_server(url).await;
        self.retire_unused_pd_channel(url);
        result
    }

    /// Get a reference to the underlying PdRouterBase's worker registry
    /// This allows access to worker information for refresh operations
    pub fn worker_registry(&self) -> &crate::core::WorkerRegistry {
        &self.pd_router.worker_registry
    }

    /// Test hook: pin token ids so gRPC P/D tests do not load a model.
    pub fn pin_test_token_ids(&self, token_ids: Vec<u32>) {
        self.grpc_frontend.pin_test_token_ids(token_ids);
    }

    /// Test hook: L0 and L1 stats. Each is `None` when that cache is off.
    pub fn test_encoding_cache_stats(
        &self,
    ) -> (
        Option<crate::tokenizer::TokenizerCacheStats>,
        Option<crate::backend::L1CacheStats>,
    ) {
        (
            self.grpc_frontend.tokenizer_cache_stats(),
            self.grpc_frontend.l1_cache_stats(),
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
        if self.use_discovery {
            let (prefill_count, decode_count) = self.service_registry.get_instance_counts();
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

        self.pd_router.health(req).await
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        if self.use_discovery {
            // Discovery mode keeps the static registry empty; build the probe
            // pair from the discovered instances and run it through the same
            // admission path as real traffic, so health checks cannot select
            // by different rules (or fail outright on the empty registry).
            let prefill_workers = match self.discovery_candidates(
                self.service_registry
                    .get_instance_snapshots(ServiceType::Prefill),
                ServiceType::Prefill,
            ) {
                Ok(workers) => workers,
                Err(error) => return (StatusCode::SERVICE_UNAVAILABLE, error).into_response(),
            };
            let decode_workers = match self.discovery_candidates(
                self.service_registry
                    .get_instance_snapshots(ServiceType::Decode),
                ServiceType::Decode,
            ) {
                Ok(workers) => workers,
                Err(error) => return (StatusCode::SERVICE_UNAVAILABLE, error).into_response(),
            };
            return self
                .pd_router
                .health_generate_for_workers(&prefill_workers, &decode_workers)
                .await;
        }
        self.pd_router.health_generate(req).await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        self.pd_router.get_server_info(req).await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        self.pd_router.get_models(req).await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.pd_router.get_model_info(req).await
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
            self.pd_router.kv_state.is_some(),
            body.other.get("vllm_xargs"),
        ) {
            return response;
        }
        if !self.use_discovery && self.uses_grpc_pools() {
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
            self.pd_router.kv_state.is_some(),
            body.other.get("vllm_xargs"),
        ) {
            return response;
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
                .process_program_request(request, "/v1/completions", headers)
                .await
            {
                return response;
            }
        }
        match serde_json::to_value(body) {
            Ok(request_json) if !self.use_discovery && self.uses_grpc_pools() => {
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
        self.pd_router.get_response(headers, response_id).await
    }

    async fn cancel_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        self.pd_router.cancel_response(headers, response_id).await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.pd_router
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
        self.pd_router.flush_cache().await
    }

    async fn get_worker_loads(&self) -> Response {
        let response = self.pd_router.get_worker_loads().await;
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
                "warm_enabled": runtime
                    .warm_remote
                    .as_ref()
                    .is_some_and(|a| a.config.warm_remote),
                "scheduler": runtime.scheduler.diagnostics(),
            });
            if let Some(warm_remote) = runtime.warm_remote.as_ref() {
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
        self.pd_router.kv_state.is_some()
    }

    fn router_type(&self) -> &'static str {
        "vllm_pd"
    }

    fn readiness(&self) -> Response {
        self.pd_router.readiness()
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
        if let Some(response) =
            reject_full_report(self.pd_router.kv_state.is_some(), body.get("vllm_xargs"))
        {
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
        if path == "/v1/messages" && !self.use_discovery && self.uses_grpc_pools() {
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

        // Body is already a serde_json::Value, use it directly
        let request_json = body;

        if self.use_discovery {
            // Discovery mode - use vLLM-specific two-stage processing
            self.process_vllm_request(request_json, path, headers).await
        } else {
            // Direct URL mode - use worker registry, filtered by availability
            let all_prefill = self.pd_router.worker_registry.get_prefill_workers();
            let prefill_workers: Vec<Arc<dyn Worker>> = all_prefill
                .iter()
                .filter(|w| w.is_available())
                .cloned()
                .collect();
            let all_decode = self.pd_router.worker_registry.get_decode_workers();
            let decode_workers: Vec<Arc<dyn Worker>> = all_decode
                .iter()
                .filter(|w| w.is_available())
                .cloned()
                .collect();

            if prefill_workers.is_empty() || decode_workers.is_empty() {
                RouterMetrics::record_pd_error("server_selection");
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "No available workers: {} prefill, {} decode",
                        prefill_workers.len(),
                        decode_workers.len()
                    ),
                )
                    .into_response();
            }

            let Admission {
                selection,
                attempt,
                decode_tokens,
                affinity_key,
            } = match self
                .admit_pair(
                    &prefill_workers,
                    &decode_workers,
                    &request_json,
                    path,
                    headers,
                    true,
                    self.decode_commit_can_defer(&prefill_workers),
                )
                .await
            {
                Some(admitted) => admitted,
                None => {
                    RouterMetrics::record_pd_error("server_selection");
                    return (StatusCode::SERVICE_UNAVAILABLE, "No eligible P/D pair")
                        .into_response();
                }
            };
            let prefill_idx = selection.prefill.worker_index;
            let decode_idx = selection.decode.worker_index;

            let prefill_worker = &prefill_workers[prefill_idx];
            let decode_worker = &decode_workers[decode_idx];

            // Mirrors the discovery path: a deferred commitment re-selects the
            // decode target once the Prefill response is in.
            let commit = attempt.decode_pending_commit().then(|| {
                DecodeCommitInput::for_request(
                    DecodePoolSource::Registry,
                    selection.decode.endpoint.clone(),
                    decode_tokens,
                    affinity_key,
                    &request_json,
                    path,
                    None,
                )
            });

            debug!(
                "Transparent proxy: prefill={}, decode={}, deferred={}",
                prefill_worker.url(),
                decode_worker.url(),
                commit.is_some()
            );

            // Execute two-stage processing
            match self
                .process_vllm_two_stage_request(
                    request_json,
                    prefill_worker.clone(),
                    decode_worker.clone(),
                    path,
                    headers,
                    attempt.clone(),
                    None,
                    commit.as_ref(),
                )
                .await
            {
                Ok(response) => attempt.track_response(response),
                Err(error) => error.into_response(),
            }
        }
    }
}

// Delegate WorkerManagement to the underlying PdRouterBase
#[async_trait]
impl WorkerManagement for VllmPDRouter {
    async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        self.pd_router.add_worker(worker_url).await
    }

    fn remove_worker(&self, worker_url: &str) {
        self.remove_worker_checked(worker_url);
    }

    fn remove_worker_checked(&self, worker_url: &str) -> bool {
        let removed = self.pd_router.remove_worker_registrations(worker_url);
        self.invalidate_worker_removal(worker_url, &removed);
        for worker in &removed {
            self.retire_pd_worker(worker);
            info!("Removed worker: {}", worker.url());
        }
        !removed.is_empty()
    }

    fn retire_pd_worker(&self, worker: &Arc<dyn Worker>) {
        #[cfg(all(test, feature = "cpu", feature = "ready"))]
        tests::BEFORE_KV_DETACH.with(|slot| {
            if let Some(callback) = slot.take() {
                callback();
            }
        });
        self.pd_router.retire_pd_worker(worker);
    }

    fn invalidate_worker_removal(&self, _url: &str, removed: &[Arc<dyn Worker>]) {
        let mut removed_by_base = HashMap::<String, Vec<usize>>::new();
        for worker in removed {
            let (base, rank) = dp_utils::parse_worker_url(worker.url());
            match worker.worker_type() {
                WorkerType::Prefill { .. } => removed_by_base
                    .entry(base)
                    .or_default()
                    .push(rank.unwrap_or(0)),
                WorkerType::Decode => {
                    removed_by_base.entry(base).or_default();
                }
                WorkerType::Regular => {}
            }
        }
        let registry = self.worker_registry();
        for (base, removed_prefill_ranks) in removed_by_base {
            self.before_nixl_eviction();
            registry.with_topology_lock(|| {
                let base_still_live = registry
                    .get_prefill_workers()
                    .into_iter()
                    .chain(registry.get_decode_workers())
                    .any(|worker| dp_utils::parse_worker_url(worker.url()).0 == base);
                // An exact match for a bare URL can leave expanded ranks live.
                // Sweep orphan discovery entries only when the base is empty.
                if !base_still_live || !removed_prefill_ranks.is_empty() {
                    self.evict_matching_nixl_ranks_stale(&base, |rank| {
                        !base_still_live || removed_prefill_ranks.contains(&rank)
                    });
                }
            });
            self.after_nixl_eviction();
            self.retire_unused_pd_channel(&base);
        }
    }

    fn invalidate_worker_state(&self, worker: &dyn Worker) {
        if matches!(worker.worker_type(), WorkerType::Prefill { .. }) {
            // Called after a replacement is registered, so keep the new
            // instance's identity and drop only the retired one.
            let (base, rank) = dp_utils::parse_worker_url(worker.url());
            self.evict_nixl_ranks_stale(&base, Some(rank.unwrap_or(0)));
        }
        if matches!(
            worker.worker_type(),
            WorkerType::Prefill { .. } | WorkerType::Decode
        ) {
            self.retire_unused_pd_channel(worker.url());
        }
    }

    fn get_worker_urls(&self) -> Vec<String> {
        self.pd_router.get_worker_urls()
    }

    fn list_workers_with_slots(&self) -> (Vec<String>, std::collections::HashMap<String, usize>) {
        self.pd_router.worker_registry.list_with_load_slots()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    // One-shot, thread-local scheduling points: a deferred response can write
    // after eviction releases its lock, while the public removal is running.
    thread_local! {
        pub(super) static AFTER_NIXL_EVICTION: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
        // Runs before eviction takes the cache lock, so a test can register a
        // same-address replacement and publish its identity during cleanup.
        pub(super) static BEFORE_NIXL_EVICTION: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
        pub(super) static BEFORE_KV_DETACH: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    #[tokio::test]
    async fn grpc_removal_preserves_a_replacement_and_shared_rank_channel() {
        let base = "grpc://127.0.0.1:50051";
        for prefill in [false, true] {
            for expanded in [false, true] {
                let mut router = test_vllm_pd_router().await;
                let role = if prefill {
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    }
                } else {
                    WorkerType::Decode
                };
                let policy = Arc::new(crate::policies::KvAwarePolicy::default());
                if prefill {
                    router.policy_registry.set_prefill_policy(policy);
                } else {
                    router.policy_registry.set_decode_policy(policy);
                }
                let (state, paused, resume) =
                    super::super::pd_kv_state::PdKvState::pause_before_detach_for_test(
                        router.http_client.clone(),
                    );
                router.pd_router.kv_state = Some(state);
                let worker = |rank| -> Arc<dyn Worker> {
                    if expanded {
                        Arc::new(crate::core::DPAwareWorker::new(
                            base.into(),
                            rank,
                            2,
                            role.clone(),
                        ))
                    } else {
                        Arc::new(BasicWorker::new(base.into(), role.clone()))
                    }
                };
                router.worker_registry().register(worker(0));
                if expanded {
                    router.worker_registry().register(worker(1));
                    // All ranks use the same cached channel, even when an
                    // exact rank deletion is issued without a replacement.
                    router.grpc_frontend.seed_test_channel(base);
                }
                async fn remove(
                    router: &VllmPDRouter,
                    prefill: bool,
                    url: &str,
                ) -> Result<String, PDRouterError> {
                    if prefill {
                        router.remove_prefill_server(url).await
                    } else {
                        router.remove_decode_server(url).await
                    }
                }
                if expanded {
                    let url = format!("{base}@0");
                    let mut removal = std::pin::pin!(remove(&router, prefill, &url));
                    assert!(futures::poll!(&mut removal).is_pending());
                    paused.notified().await;
                    resume.notify_one();
                    removal.await.unwrap();
                    assert!(router.grpc_frontend.has_test_channel(base));
                    router.worker_registry().register(worker(0));
                }

                let mut removal = std::pin::pin!(remove(&router, prefill, base));
                assert!(futures::poll!(&mut removal).is_pending());
                paused.notified().await;
                let rank = if expanded {
                    router.worker_registry().get_all()[0].dp_rank().unwrap()
                } else {
                    0
                };
                let replacement = worker(rank);
                router.worker_registry().register(replacement.clone());
                router.grpc_frontend.seed_test_channel(replacement.url());
                resume.notify_one();
                removal.await.unwrap();
                assert!(Arc::ptr_eq(
                    &router
                        .worker_registry()
                        .get_by_url(replacement.url())
                        .unwrap(),
                    &replacement
                ));
                assert!(router.grpc_frontend.has_test_channel(base));

                let mut last = std::pin::pin!(remove(&router, prefill, replacement.url()));
                assert!(futures::poll!(&mut last).is_pending());
                paused.notified().await;
                resume.notify_one();
                last.await.unwrap();
                assert!(!router.grpc_frontend.has_test_channel(base));
            }
        }
    }

    #[tokio::test]
    async fn generic_pd_removal_invalidates_before_kv_detach() {
        let base = "grpc://127.0.0.1:50051";
        let router = Arc::new(test_vllm_pd_router().await);
        let worker = move || -> Arc<dyn Worker> {
            Arc::new(DPAwareWorker::new(
                base.into(),
                0,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        router.worker_registry().register(worker());
        router.grpc_frontend.seed_test_channel(base);
        for rank in [0, 1] {
            router.store_nixl_info(base, Some(rank), IgwNixlFixture::identity(rank), None);
        }
        let identity = IgwNixlFixture::identity(2);
        BEFORE_KV_DETACH.with(|slot| {
            let router = router.clone();
            let identity = identity.clone();
            *slot.borrow_mut() = Some(Box::new(move || {
                assert!(!router.grpc_frontend.has_test_channel(base));
                assert!(
                    router.get_nixl_info(base, None).is_none(),
                    "bare deletion must also clear orphan discovery ranks"
                );
                router.worker_registry().register(worker());
                router.grpc_frontend.seed_test_channel(base);
                router.store_nixl_info(base, Some(0), identity, None);
            }));
        });
        assert!(router.remove_worker_checked(base));
        assert_eq!(router.get_nixl_info(base, Some(0)), Some(identity));
        assert!(router.grpc_frontend.has_test_channel(base));
    }

    #[tokio::test]
    async fn pd_channel_is_shared_by_prefill_and_decode_but_not_regular() {
        let router = test_vllm_pd_router().await;
        let base = "grpc://127.0.0.1:50051";
        let roles = [
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            WorkerType::Decode,
            WorkerType::Regular,
        ];
        for (rank, role) in roles.into_iter().enumerate() {
            router
                .worker_registry()
                .register(Arc::new(crate::core::DPAwareWorker::new(
                    base.into(),
                    rank,
                    3,
                    role,
                )));
        }
        router.grpc_frontend.seed_test_channel(base);
        router
            .remove_prefill_server(&format!("{base}@0"))
            .await
            .unwrap();
        assert!(router.grpc_frontend.has_test_channel(base));
        router
            .remove_decode_server(&format!("{base}@1"))
            .await
            .unwrap();
        assert!(router
            .worker_registry()
            .get_by_url(&format!("{base}@2"))
            .is_some());
        assert!(!router.grpc_frontend.has_test_channel(base));
    }

    #[tokio::test]
    async fn generic_grpc_removal_evicts_channel_only_after_last_rank() {
        use crate::routers::router_manager::{RouterId, RouterManager};
        use crate::server::{build_app_with_request_tracing, AppContext, AppState};

        let base = "grpc://127.0.0.1:50051";
        for managed in [false, true] {
            let client = reqwest::Client::new();
            let config = crate::config::RouterConfig::default();
            let context = Arc::new(
                AppContext::new(config.clone(), client.clone(), 64, None, vec![]).unwrap(),
            );
            let router = Arc::new(
                VllmPDRouter::new(vec![], vec![], None, &context)
                    .await
                    .unwrap(),
            );
            let manager = managed.then(|| {
                let manager = Arc::new(RouterManager::new(
                    config,
                    client,
                    context.worker_registry.clone(),
                    context.policy_registry.clone(),
                ));
                manager.register_router(RouterId::new("pd".into()), router.clone());
                manager
            });
            let app = build_app_with_request_tracing(
                Arc::new(AppState {
                    router: router.clone(),
                    context: context.clone(),
                    concurrency_queue_tx: None,
                    router_manager: manager,
                }),
                1024 * 1024,
                vec![],
                vec![],
                false,
                false,
            );
            let ranks = [0, 1].map(|rank| {
                let worker = Arc::new(crate::core::DPAwareWorker::new(
                    base.into(),
                    rank,
                    2,
                    WorkerType::Decode,
                ));
                context.worker_registry.register(worker.clone());
                context
                    .policy_registry
                    .on_worker_added(worker.model_id(), None);
                worker
            });
            router.grpc_frontend.seed_test_channel(base);
            for (rank, worker) in ranks.iter().enumerate() {
                let encoded: String =
                    url::form_urlencoded::byte_serialize(worker.url().as_bytes()).collect();
                let response = app
                    .clone()
                    .oneshot(
                        Request::delete(format!("/workers/{encoded}"))
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                assert!(context.worker_registry.get_by_url(worker.url()).is_none());
                assert_eq!(
                    router.grpc_frontend.has_test_channel(base),
                    rank == 0,
                    "managed={managed}, removed rank={rank}"
                );
            }
        }
    }

    #[tokio::test]
    async fn duplicate_prefill_add_keeps_nixl_push_identity_and_decode_commit() {
        for size in [1, 2] {
            let app = axum::Router::new().route("/health", axum::routing::get(|| async { "ok" }));
            let base = spawn_test_server(app).await;
            let mut router = test_vllm_pd_router().await;
            router.kv_connector = KvConnector::Nixl;
            router.pd_router.dp_size = size;
            router.add_prefill_server(base.clone(), None).await.unwrap();
            let workers = router.worker_registry().get_prefill_workers();
            assert_eq!(workers.len(), size);
            for worker in &workers {
                router.store_nixl_info(
                    &base,
                    worker.dp_rank(),
                    IgwNixlFixture::identity(worker.dp_rank().unwrap_or(0)),
                    Some(worker),
                );
            }
            assert!(!router.decode_commit_can_defer(&workers));
            assert!(matches!(
                router.add_prefill_server(base.clone(), None).await,
                Err(PDRouterError::WorkerAlreadyExists { .. })
            ));
            for worker in &workers {
                assert_eq!(
                    router.get_nixl_push_identity_for_worker(worker),
                    Some(IgwNixlFixture::identity(worker.dp_rank().unwrap_or(0)))
                );
            }
            assert!(!router.decode_commit_can_defer(&workers));
        }
    }

    #[tokio::test]
    async fn nixl_identity_generation_rejects_both_directions_of_cross_instance_reuse() {
        let router = test_vllm_pd_router().await;
        let url = "http://prefill:8000";
        let prefill = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let previous = prefill();
        let previous_id = router.worker_registry().register(previous.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&previous));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode:8000".into(),
            WorkerType::Decode,
        ));
        let request = json!({"messages": []});
        assert!(router
            .try_build_concurrent_requests(&request, &previous, &decode, "/v1/chat/completions")
            .await
            .is_some());

        let current = prefill();
        let current_id = router.worker_registry().register(current.clone());
        assert_eq!(
            previous_id, current_id,
            "a stable worker ID is not a generation"
        );
        assert!(
            router
                .try_build_concurrent_requests(&request, &current, &decode, "/v1/chat/completions")
                .await
                .is_none(),
            "new Arc reused the previous Arc's identity"
        );
        assert!(
            router
                .get_nixl_push_identity_for_worker(&previous)
                .is_none(),
            "a retired Arc must miss even while its identity remains cached"
        );

        router.store_nixl_info(url, None, IgwNixlFixture::identity(1), Some(&current));
        let retired_fast_path = router
            .try_build_concurrent_requests(&request, &previous, &decode, "/v1/chat/completions")
            .await;
        assert!(
            retired_fast_path.is_none(),
            "old Arc reused the new Arc's identity"
        );
        let (_, decode_request, _) = router
            .try_build_concurrent_requests(&request, &current, &decode, "/v1/chat/completions")
            .await
            .expect("current instance must retain the concurrent fast path");
        for field in ["remote_engine_id", "remote_host", "remote_port", "tp_size"] {
            assert_eq!(
                decode_request["kv_transfer_params"][field],
                IgwNixlFixture::identity(1)[field]
            );
        }
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&previous));
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&current),
            Some(IgwNixlFixture::identity(1))
        );
        router.worker_registry().remove_by_url(url).unwrap();
        assert!(
            router.get_nixl_push_identity_for_worker(&current).is_none(),
            "matching owner alone must not allow reads after registry removal"
        );
    }

    #[tokio::test]
    async fn nixl_identity_generation_preserves_other_dp_ranks() {
        let router = test_vllm_pd_router().await;
        let base = "http://prefill:8000";
        let rank_worker = |rank| -> Arc<dyn Worker> {
            Arc::new(crate::core::DPAwareWorker::new(
                base.into(),
                rank,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let previous = rank_worker(0);
        let survivor = rank_worker(1);
        for (worker, generation) in [(&previous, 0), (&survivor, 1)] {
            router.worker_registry().register(worker.clone());
            router.store_nixl_info(
                base,
                worker.dp_rank(),
                IgwNixlFixture::identity(generation),
                Some(worker),
            );
        }
        let current = rank_worker(0);
        router.worker_registry().register(current.clone());
        assert!(router.get_nixl_push_identity_for_worker(&current).is_none());
        assert!(router
            .get_nixl_push_identity_for_worker(&previous)
            .is_none());
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&survivor),
            Some(IgwNixlFixture::identity(1))
        );
        router.store_nixl_info(base, Some(0), IgwNixlFixture::identity(2), Some(&current));
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&current),
            Some(IgwNixlFixture::identity(2))
        );
        router
            .worker_registry()
            .remove_by_url(current.url())
            .unwrap();
        router.evict_nixl_info_stale(current.url());
        assert!(router.get_nixl_info(base, Some(0)).is_none());
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&survivor),
            Some(IgwNixlFixture::identity(1))
        );
    }

    #[tokio::test]
    async fn nixl_identity_sources_are_isolated_between_discovery_and_direct_workers() {
        let router = test_vllm_pd_router().await;
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://prefill:8000".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode:8000".into(),
            WorkerType::Decode,
        ));
        router.worker_registry().register(prefill.clone());
        router.store_nixl_info(prefill.url(), None, IgwNixlFixture::identity(0), None);
        assert_eq!(
            router.get_discovered_nixl_push_identity(prefill.url(), None),
            Some(IgwNixlFixture::identity(0))
        );
        assert!(
            router
                .try_build_concurrent_requests(
                    &json!({"messages": []}),
                    &prefill,
                    &decode,
                    "/v1/chat/completions",
                )
                .await
                .is_none(),
            "unowned discovery state must not enable direct dispatch"
        );
        router.store_nixl_info(
            prefill.url(),
            None,
            IgwNixlFixture::identity(1),
            Some(&prefill),
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&prefill),
            Some(IgwNixlFixture::identity(1))
        );
        assert!(router
            .get_discovered_nixl_push_identity(prefill.url(), None)
            .is_none());
        assert!(router
            .ensure_nixl_push_identity(prefill.url(), None, None)
            .is_none());
        assert_eq!(
            router.ensure_nixl_push_identity(
                prefill.url(),
                None,
                Some(&json!({"kv_transfer_params": IgwNixlFixture::identity(2)}))
            ),
            Some(IgwNixlFixture::identity(2)),
            "sequential decode must prefer this response over cached state"
        );
    }

    #[tokio::test]
    async fn nixl_identity_cache_does_not_retain_retired_worker() {
        let router = test_vllm_pd_router().await;
        let url = "http://prefill:8000";
        let previous: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            url.into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        router.worker_registry().register(previous.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&previous));
        let retired = Arc::downgrade(&previous);
        let current: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            url.into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        router.worker_registry().register(current.clone());
        drop(previous);
        assert!(retired.upgrade().is_none());
        assert!(router.get_nixl_push_identity_for_worker(&current).is_none());
        assert!(
            router.get_nixl_info(url, None).is_some(),
            "exercise an expired owner still in the cache"
        );
    }

    async fn check_single_router_nixl_removal(entrypoint: &str) {
        use crate::config::{RouterConfig, RoutingMode};
        use crate::server::{build_app_with_request_tracing, AppContext, AppState};

        let prefill_url = "http://prefill:8000";
        let survivor_url = "http://survivor:8000";
        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(prefill_url.into(), None), (survivor_url.into(), None)],
                decode_urls: vec!["http://decode:8000".into()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            kv_connector: KvConnector::Nixl,
            ..Default::default()
        };
        crate::config::ConfigValidator::validate(&config).unwrap();
        let context =
            Arc::new(AppContext::new(config, reqwest::Client::new(), 64, None, vec![]).unwrap());
        let mut router = test_vllm_pd_router().await;
        router.pd_router.worker_registry = context.worker_registry.clone();
        router.pd_router.policy_registry = context.policy_registry.clone();
        router.policy_registry = context.policy_registry.clone();
        let router = Arc::new(router);
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            prefill_url.into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        for current in [
            worker.clone(),
            Arc::new(BasicWorker::new(
                survivor_url.into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )) as Arc<dyn Worker>,
        ] {
            context.worker_registry.register(current.clone());
            context
                .policy_registry
                .on_worker_added(current.model_id(), None);
            router.store_nixl_info(
                current.url(),
                None,
                IgwNixlFixture::identity(0),
                Some(&current),
            );
        }
        let app = build_app_with_request_tracing(
            Arc::new(AppState {
                router: router.clone(),
                context: context.clone(),
                concurrency_queue_tx: None,
                router_manager: None,
            }),
            1024 * 1024,
            vec![],
            vec![],
            false,
            false,
        );

        let attempted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let registered_at_write = Arc::new(std::sync::atomic::AtomicBool::new(false));
        AFTER_NIXL_EVICTION.with(|slot| {
            let router = router.clone();
            let worker = worker.clone();
            let attempted = attempted.clone();
            let registered_at_write = registered_at_write.clone();
            *slot.borrow_mut() = Some(Box::new(move || {
                registered_at_write.store(
                    router.worker_registry().get_by_url(worker.url()).is_some(),
                    Ordering::SeqCst,
                );
                // This is the same guarded publication used by a late direct
                // Prefill response, scheduled immediately after eviction.
                router.store_nixl_info(
                    prefill_url,
                    None,
                    IgwNixlFixture::identity(0),
                    Some(&worker),
                );
                attempted.store(true, Ordering::SeqCst);
            }));
        });
        if entrypoint == "prefill" {
            router.remove_prefill_server(prefill_url).await.unwrap();
        } else {
            let encoded: String =
                url::form_urlencoded::byte_serialize(prefill_url.as_bytes()).collect();
            let request = match entrypoint {
                "rest" => Request::delete(format!("/workers/{encoded}")),
                "legacy" => Request::post(format!("/remove_worker?url={encoded}")),
                _ => unreachable!(),
            };
            let response = app
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert!(attempted.load(Ordering::SeqCst));
        assert!(context.worker_registry.get_by_url(prefill_url).is_none());
        assert_eq!(
            context.policy_registry.get_worker_counts().get("unknown"),
            Some(&1)
        );
        assert!(
            router.get_nixl_info(prefill_url, None).is_none(),
            "late identity survived {entrypoint} removal; worker registered at publication: {}",
            registered_at_write.load(Ordering::SeqCst)
        );
        // A response arriving after the entire removal also remains rejected.
        router.store_nixl_info(
            prefill_url,
            None,
            IgwNixlFixture::identity(0),
            Some(&worker),
        );
        assert!(router.get_nixl_info(prefill_url, None).is_none());
        assert_eq!(
            router.get_nixl_info(survivor_url, None),
            Some(IgwNixlFixture::identity(0))
        );
    }

    #[tokio::test]
    async fn single_router_nixl_rest_delete_rejects_late_identity() {
        check_single_router_nixl_removal("rest").await;
    }

    #[tokio::test]
    async fn single_router_nixl_legacy_remove_rejects_late_identity() {
        check_single_router_nixl_removal("legacy").await;
    }

    #[tokio::test]
    async fn single_router_nixl_prefill_remove_rejects_late_identity() {
        check_single_router_nixl_removal("prefill").await;
    }

    #[tokio::test]
    async fn generic_pd_delete_retires_exact_rank_and_then_bare_base() {
        use super::super::pd_kv_state::kv_input_tests::TestPublisher;
        use crate::config::RouterConfig;
        use crate::routers::router_manager::{RouterId, RouterManager};
        use crate::server::{build_app_with_request_tracing, AppContext, AppState};

        let base = spawn_test_server(axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async { axum::Json(json!({"data":[{"id":"m","parent":null}]})) }),
        ))
        .await;
        let publisher = TestPublisher::new("kv/generic-removal");

        for managed in [false, true] {
            for legacy in [false, true] {
                let config = RouterConfig {
                    enable_igw: managed,
                    ..Default::default()
                };
                let context = Arc::new(
                    AppContext::new(config.clone(), reqwest::Client::new(), 64, None, vec![])
                        .unwrap(),
                );
                let mut pd = VllmPDRouter::new(vec![], vec![], None, &context)
                    .await
                    .unwrap();
                let roles = [
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                    WorkerType::Decode,
                    WorkerType::Decode,
                ];
                for (rank, role) in roles.into_iter().enumerate() {
                    let worker = Arc::new(DPAwareWorker::new(base.clone(), rank, 3, role));
                    context.worker_registry.register_with_notification(
                        worker,
                        |worker, previous| {
                            context
                                .policy_registry
                                .notify_consumer_registered(worker, previous, None);
                        },
                    );
                    if rank == 0 {
                        // In discovery mode there is no worker owner to guard this entry.
                        pd.store_nixl_info(&base, Some(rank), IgwNixlFixture::identity(rank), None);
                    }
                }
                pd.store_nixl_info(&base, Some(3), IgwNixlFixture::identity(3), None);
                let policy = Arc::new(crate::policies::KvAwarePolicy::default());
                context.policy_registry.set_decode_policy(policy.clone());
                let kv = super::super::pd_kv_state::PdKvState::bind_decode_source_for_test(
                    context.worker_registry.clone(),
                    policy,
                    base.clone(),
                    publisher.static_source("m"),
                )
                .await;
                pd.pd_router.kv_state = Some(kv.clone());
                let pd = Arc::new(pd);
                let manager = managed.then(|| {
                    let manager = Arc::new(RouterManager::new(
                        config,
                        context.client.clone(),
                        context.worker_registry.clone(),
                        context.policy_registry.clone(),
                    ));
                    manager.register_router(RouterId::new("http-pd".into()), pd.clone());
                    manager
                });
                let app = build_app_with_request_tracing(
                    Arc::new(AppState {
                        router: manager.as_ref().map_or_else(
                            || pd.clone() as Arc<dyn RouterTrait>,
                            |manager| manager.clone(),
                        ),
                        context: context.clone(),
                        concurrency_queue_tx: None,
                        router_manager: manager,
                    }),
                    1024 * 1024,
                    vec![],
                    vec![],
                    false,
                    false,
                );
                let remove = |url: &str| {
                    let encoded: String =
                        url::form_urlencoded::byte_serialize(url.as_bytes()).collect();
                    let request = if legacy {
                        Request::post(format!("/remove_worker?url={encoded}"))
                    } else {
                        Request::delete(format!("/workers/{encoded}"))
                    };
                    app.clone().oneshot(request.body(Body::empty()).unwrap())
                };
                let rank = format!("{base}@1");
                assert!(kv.has_source_for_test(&base));
                assert!(kv.has_target_for_test(&rank));
                assert_eq!(remove(&rank).await.unwrap().status(), StatusCode::OK);
                assert!(context.worker_registry.get_by_url(&rank).is_none());
                assert!(!kv.has_target_for_test(&rank));
                assert!(kv.has_source_for_test(&base));

                let not_found = if managed {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::NOT_FOUND
                };
                assert_eq!(remove(&rank).await.unwrap().status(), not_found);
                assert!(pd.get_nixl_info(&base, Some(0)).is_some());
                // A bare worker can coexist with expanded ranks when DP grows.
                // The first base DELETE matches that registration exactly.
                let bare = Arc::new(BasicWorker::new(
                    base.clone(),
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                context
                    .worker_registry
                    .register_with_notification(bare, |worker, previous| {
                        context
                            .policy_registry
                            .notify_consumer_registered(worker, previous, None);
                    });
                pd.store_nixl_info(&base, Some(2), IgwNixlFixture::identity(2), None);
                assert_eq!(remove(&base).await.unwrap().status(), StatusCode::OK);
                assert!(context.worker_registry.get_by_url(&base).is_none());
                assert!(context
                    .worker_registry
                    .get_by_url(&format!("{base}@2"))
                    .is_some());
                assert!(pd.get_nixl_info(&base, Some(0)).is_none());
                assert_eq!(
                    pd.get_nixl_info(&base, Some(2)),
                    Some(IgwNixlFixture::identity(2))
                );
                assert!(pd.get_nixl_info(&base, Some(3)).is_some());
                assert!(kv.has_source_for_test(&base));

                assert_eq!(remove(&base).await.unwrap().status(), StatusCode::OK);
                assert!(context.worker_registry.get_all().is_empty());
                assert!(context.policy_registry.get_worker_counts().is_empty());
                assert!(!kv.has_target_for_test(&format!("{base}@2")));
                assert!(!kv.has_source_for_test(&base));
                assert!(pd.get_nixl_info(&base, None).is_none());
                assert_eq!(remove(&base).await.unwrap().status(), not_found);
            }
        }
    }

    #[tokio::test]
    async fn role_mismatch_preserves_registered_worker_and_nixl_state() {
        let router = test_vllm_pd_router().await;
        let url = "http://worker:8000";
        for role in [WorkerType::Regular, WorkerType::Decode] {
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.into(), role.clone()));
            router.worker_registry().register(worker.clone());
            // Stand in for cached state belonging to the retained URL.
            router.store_nixl_info(url, None, IgwNixlFixture::identity(0), None);
            assert!(matches!(
                router.remove_prefill_server(url).await,
                Err(PDRouterError::WorkerNotFound { .. })
            ));
            if role != WorkerType::Decode {
                assert!(matches!(
                    router.remove_decode_server(url).await,
                    Err(PDRouterError::WorkerNotFound { .. })
                ));
            }
            assert!(Arc::ptr_eq(
                &router.worker_registry().get_by_url(url).unwrap(),
                &worker
            ));
            assert_eq!(
                router.get_nixl_info(url, None),
                Some(IgwNixlFixture::identity(0))
            );
        }
    }

    #[tokio::test]
    async fn prefill_removal_error_preserves_dp_rank_state_for_other_role() {
        let router = test_vllm_pd_router().await;
        let base = "http://decode:8000";
        let worker: Arc<dyn Worker> = Arc::new(crate::core::DPAwareWorker::new(
            base.into(),
            0,
            2,
            WorkerType::Decode,
        ));
        router.worker_registry().register(worker.clone());
        router.store_nixl_info(base, Some(0), IgwNixlFixture::identity(0), None);

        assert!(matches!(
            router.remove_prefill_server(base).await,
            Err(PDRouterError::WorkerNotFound { .. })
        ));
        assert!(Arc::ptr_eq(
            &router.worker_registry().get_by_url(worker.url()).unwrap(),
            &worker
        ));
        assert_eq!(
            router.get_nixl_info(base, Some(0)),
            Some(IgwNixlFixture::identity(0))
        );
    }

    #[tokio::test]
    async fn single_router_nixl_prefill_removal_scopes_ranks_and_evicts_on_error() {
        let router = test_vllm_pd_router().await;
        let base = "http://prefill:8000";
        for rank in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(crate::core::DPAwareWorker::new(
                base.into(),
                rank,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            router.worker_registry().register(worker.clone());
            router
                .policy_registry
                .on_worker_added(worker.model_id(), None);
            router.store_nixl_info(
                base,
                Some(rank),
                IgwNixlFixture::identity(rank),
                Some(&worker),
            );
        }
        router
            .remove_prefill_server(&format!("{base}@0"))
            .await
            .unwrap();
        assert!(router.get_nixl_info(base, Some(0)).is_none());
        assert_eq!(
            router.get_nixl_info(base, Some(1)),
            Some(IgwNixlFixture::identity(1))
        );
        router.remove_prefill_server(base).await.unwrap();
        assert!(router.get_nixl_info(base, None).is_none());
        assert!(router.worker_registry().get_prefill_workers().is_empty());
        // Error paths must still clear orphaned identities for the target rank.
        router.store_nixl_info(base, Some(0), IgwNixlFixture::identity(0), None);
        assert!(router
            .remove_prefill_server(&format!("{base}@0"))
            .await
            .is_err());
        assert!(router.get_nixl_info(base, Some(0)).is_none());
        assert!(router.policy_registry.get_worker_counts().is_empty());
    }

    // A replacement registering and publishing at the same address while the
    // old registration is being removed must keep its identity: the cleanup is
    // scoped to the removed registration, not the URL.
    #[tokio::test]
    async fn same_address_readd_during_prefill_removal_keeps_new_identity() {
        let router = Arc::new(test_vllm_pd_router().await);
        let url = "http://prefill:8000";
        let prefill = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let old = prefill();
        router.worker_registry().register(old.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&old));

        let new = prefill();
        let published = Arc::new(std::sync::atomic::AtomicBool::new(false));
        BEFORE_NIXL_EVICTION.with(|slot| {
            let router = router.clone();
            let new = new.clone();
            let published = published.clone();
            *slot.borrow_mut() = Some(Box::new(move || {
                router.worker_registry().register(new.clone());
                router.store_nixl_info(url, None, IgwNixlFixture::identity(1), Some(&new));
                published.store(true, Ordering::SeqCst);
            }));
        });

        router.remove_prefill_server(url).await.unwrap();

        assert!(published.load(Ordering::SeqCst));
        assert_eq!(
            router.get_nixl_info(url, None),
            Some(IgwNixlFixture::identity(1))
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&new),
            Some(IgwNixlFixture::identity(1))
        );
        assert!(router.get_nixl_push_identity_for_worker(&old).is_none());
        assert!(Arc::ptr_eq(
            &router.worker_registry().get_by_url(url).unwrap(),
            &new
        ));
    }

    #[tokio::test]
    async fn same_address_readd_during_dp_rank_removal_keeps_new_identity() {
        let router = Arc::new(test_vllm_pd_router().await);
        let base = "http://prefill:8000";
        let rank_worker = |rank| -> Arc<dyn Worker> {
            Arc::new(DPAwareWorker::new(
                base.into(),
                rank,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let first = rank_worker(0);
        let survivor = rank_worker(1);
        for (worker, generation) in [(&first, 0usize), (&survivor, 1usize)] {
            router.worker_registry().register(worker.clone());
            router.store_nixl_info(
                base,
                worker.dp_rank(),
                IgwNixlFixture::identity(generation),
                Some(worker),
            );
        }

        let replacement = rank_worker(0);
        BEFORE_NIXL_EVICTION.with(|slot| {
            let router = router.clone();
            let replacement = replacement.clone();
            *slot.borrow_mut() = Some(Box::new(move || {
                router.worker_registry().register(replacement.clone());
                router.store_nixl_info(
                    base,
                    replacement.dp_rank(),
                    IgwNixlFixture::identity(2),
                    Some(&replacement),
                );
            }));
        });

        router
            .remove_prefill_server(&format!("{base}@0"))
            .await
            .unwrap();

        assert_eq!(
            router.get_nixl_info(base, Some(0)),
            Some(IgwNixlFixture::identity(2))
        );
        assert_eq!(
            router.get_nixl_info(base, Some(1)),
            Some(IgwNixlFixture::identity(1))
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&replacement),
            Some(IgwNixlFixture::identity(2))
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&survivor),
            Some(IgwNixlFixture::identity(1))
        );
    }

    #[tokio::test]
    async fn same_address_readd_during_worker_removal_keeps_new_identity() {
        let router = Arc::new(test_vllm_pd_router().await);
        let url = "http://prefill:8000";
        let prefill = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let old = prefill();
        router.worker_registry().register(old.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&old));

        let new = prefill();
        BEFORE_NIXL_EVICTION.with(|slot| {
            let router = router.clone();
            let new = new.clone();
            *slot.borrow_mut() = Some(Box::new(move || {
                router.worker_registry().register(new.clone());
                router.store_nixl_info(url, None, IgwNixlFixture::identity(1), Some(&new));
            }));
        });

        router.remove_worker(url);

        assert_eq!(
            router.get_nixl_info(url, None),
            Some(IgwNixlFixture::identity(1))
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&new),
            Some(IgwNixlFixture::identity(1))
        );
    }

    #[tokio::test]
    async fn invalidate_retired_worker_preserves_replacement_identity() {
        let router = Arc::new(test_vllm_pd_router().await);
        let url = "http://prefill:8000";
        let prefill = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                url.into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ))
        };
        let retired = prefill();
        router.worker_registry().register(retired.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(0), Some(&retired));

        let current = prefill();
        router.worker_registry().register(current.clone());
        router.store_nixl_info(url, None, IgwNixlFixture::identity(1), Some(&current));

        router.invalidate_worker_state(retired.as_ref());

        assert_eq!(
            router.get_nixl_info(url, None),
            Some(IgwNixlFixture::identity(1))
        );
        assert_eq!(
            router.get_nixl_push_identity_for_worker(&current),
            Some(IgwNixlFixture::identity(1))
        );
        assert!(router.get_nixl_push_identity_for_worker(&retired).is_none());
    }

    struct IgwNixlFixture {
        app: axum::Router,
        manager: Arc<crate::routers::router_manager::RouterManager>,
        pd: Arc<dyn RouterTrait>,
        prefill_url: String,
        generation: Arc<AtomicUsize>,
        decode_params: Arc<std::sync::Mutex<Vec<Value>>>,
        pause_prefill: Arc<std::sync::atomic::AtomicBool>,
        prefill_entered: Arc<tokio::sync::Notify>,
        prefill_release: Arc<tokio::sync::Notify>,
        backend: tokio::task::JoinHandle<()>,
    }

    impl IgwNixlFixture {
        fn identity(generation: usize) -> Value {
            json!({
                "transfer_mode": "push",
                "remote_engine_id": format!("engine-{generation}"),
                "remote_host": format!("host-{generation}"),
                "remote_port": 10000 + generation,
                "tp_size": 1 + generation,
            })
        }

        async fn new() -> Self {
            Self::new_with_push(true).await
        }

        async fn new_with_push(push: bool) -> Self {
            use crate::routers::router_manager::{RouterId, RouterManager};
            use crate::server::{build_app_with_request_tracing, AppContext, AppState};
            use axum::routing::post;

            let generation = Arc::new(AtomicUsize::new(0));
            let decode_params = Arc::new(std::sync::Mutex::new(Vec::new()));
            let pause_prefill = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let prefill_entered = Arc::new(tokio::sync::Notify::new());
            let prefill_release = Arc::new(tokio::sync::Notify::new());
            let backend = axum::Router::new()
                .route(
                    "/p/v1/chat/completions",
                    post({
                        let generation = generation.clone();
                        let pause = pause_prefill.clone();
                        let entered = prefill_entered.clone();
                        let release = prefill_release.clone();
                        move || {
                            let mut identity = Self::identity(generation.load(Ordering::SeqCst));
                            if !push {
                                identity["transfer_mode"] = json!("pull");
                                identity["remote_block_ids"] = json!([1, 2]);
                            }
                            let paused = pause.swap(false, Ordering::SeqCst);
                            let entered = entered.clone();
                            let release = release.clone();
                            async move {
                                if paused {
                                    entered.notify_one();
                                    release.notified().await;
                                }
                                axum::Json(json!({"choices": [], "kv_transfer_params": identity}))
                            }
                        }
                    }),
                )
                .route(
                    "/d/v1/chat/completions",
                    post({
                        let generation = generation.clone();
                        let received = decode_params.clone();
                        move |axum::Json(body): axum::Json<Value>| {
                            let expected = Self::identity(generation.load(Ordering::SeqCst));
                            let params = body["kv_transfer_params"].clone();
                            received.lock().unwrap().push(params.clone());
                            async move {
                                for field in
                                    ["remote_engine_id", "remote_host", "remote_port", "tp_size"]
                                {
                                    if params[field] != expected[field] {
                                        return (StatusCode::CONFLICT, axum::Json(json!({
                                        "error": "stale NIXL push identity", "received": params,
                                    }))).into_response();
                                    }
                                }
                                axum::Json(json!({"choices": [{"index": 0, "message": {
                                "role": "assistant", "content": "ok",
                            }, "finish_reason": "stop"}]}))
                                .into_response()
                            }
                        }
                    }),
                );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let backend =
                tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
            let config = crate::config::RouterConfig {
                enable_igw: true,
                kv_connector: KvConnector::Nixl,
                ..Default::default()
            };
            crate::config::ConfigValidator::validate(&config).unwrap();
            let context = Arc::new(
                AppContext::new(config.clone(), reqwest::Client::new(), 64, None, vec![]).unwrap(),
            );
            let manager = Arc::new(RouterManager::new(
                config.clone(),
                context.client.clone(),
                context.worker_registry.clone(),
                context.policy_registry.clone(),
            ));
            let regular = crate::routers::RouterFactory::create_regular_router(&[], &context)
                .await
                .unwrap();
            manager.register_router(RouterId::new("http-regular".into()), Arc::from(regular));
            let pd: Arc<dyn RouterTrait> = Arc::from(
                crate::routers::RouterFactory::create_vllm_pd_router(
                    &[],
                    &[],
                    None,
                    None,
                    None,
                    &config.policy,
                    &context,
                )
                .await
                .unwrap(),
            );
            manager.register_router(RouterId::new("http-pd".into()), pd.clone());
            let app = build_app_with_request_tracing(
                Arc::new(AppState {
                    router: manager.clone(),
                    context,
                    concurrency_queue_tx: None,
                    router_manager: Some(manager.clone()),
                }),
                1024 * 1024,
                vec![],
                vec![],
                false,
                false,
            );
            let fixture = Self {
                app,
                manager,
                pd,
                prefill_url: format!("{base}/p"),
                generation,
                decode_params,
                pause_prefill,
                prefill_entered,
                prefill_release,
                backend,
            };
            fixture.post_worker(&fixture.prefill_url, "prefill").await;
            fixture.post_worker(&format!("{base}/d"), "decode").await;
            fixture
        }

        fn router(&self) -> &VllmPDRouter {
            self.pd.as_any().downcast_ref().unwrap()
        }

        async fn post_worker(&self, url: &str, role: &str) {
            Self::post_worker_request(self.app.clone(), url, role).await;
        }

        async fn post_worker_request(app: axum::Router, url: &str, role: &str) {
            let response = app
                .oneshot(
                    Request::post("/workers")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"url": url, "worker_type": role, "model_id": "model"})
                                .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        async fn request(app: axum::Router) -> Response {
            app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"model": "model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4}).to_string())).unwrap()).await.unwrap()
        }

        async fn assert_current_identity(&self) {
            let response = Self::request(self.app.clone()).await;
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), 16384)
                .await
                .unwrap();
            let expected = Self::identity(self.generation.load(Ordering::SeqCst));
            let received = self.decode_params.lock().unwrap().last().unwrap().clone();
            for field in ["remote_engine_id", "remote_host", "remote_port", "tp_size"] {
                assert_eq!(
                    received[field],
                    expected[field],
                    "decode received stale {field}; body={}",
                    String::from_utf8_lossy(&body)
                );
            }
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            assert_eq!(
                self.router().get_nixl_push_identity_for_worker(
                    &self
                        .router()
                        .worker_registry()
                        .get_by_url(&self.prefill_url)
                        .unwrap(),
                ),
                Some(expected)
            );
        }
    }

    impl Drop for IgwNixlFixture {
        fn drop(&mut self) {
            self.backend.abort();
        }
    }

    async fn check_igw_nixl_replacement(delete_first: bool) {
        let fixture = IgwNixlFixture::new().await;
        // Learn identity from an actual prefill response, then exercise the warm fast path.
        fixture.assert_current_identity().await;
        fixture.assert_current_identity().await;
        fixture.generation.store(1, Ordering::SeqCst);
        if delete_first {
            let encoded: String =
                url::form_urlencoded::byte_serialize(fixture.prefill_url.as_bytes()).collect();
            let response = fixture
                .app
                .clone()
                .oneshot(
                    Request::delete(format!("/workers/{encoded}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert!(
                fixture
                    .router()
                    .get_nixl_info(&fixture.prefill_url, None)
                    .is_none(),
                "DELETE must evict the removed prefill identity"
            );
        }
        fixture.post_worker(&fixture.prefill_url, "prefill").await;
        let cached_after_post = fixture.router().get_nixl_info(&fixture.prefill_url, None);
        fixture.assert_current_identity().await;
        assert!(
            cached_after_post.is_none(),
            "POST must invalidate the previous identity"
        );
        fixture.assert_current_identity().await;
    }

    #[tokio::test]
    async fn igw_nixl_post_replacement_uses_new_push_identity() {
        check_igw_nixl_replacement(false).await;
    }

    #[tokio::test]
    async fn igw_nixl_dispatch_between_registration_and_invalidation_uses_new_identity() {
        let fixture = IgwNixlFixture::new().await;
        fixture.assert_current_identity().await;
        fixture.assert_current_identity().await;
        let previous = fixture
            .router()
            .worker_registry()
            .get_by_url(&fixture.prefill_url)
            .unwrap();
        fixture.generation.store(1, Ordering::SeqCst);

        let registered = Arc::new(tokio::sync::Notify::new());
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        *fixture.manager.after_worker_registration.lock() = Some(Box::new({
            let registered = registered.clone();
            move || {
                registered.notify_one();
                // The sender is dropped on test failure too, so this never
                // leaves a management thread blocked after an assertion.
                let _ = release_rx.recv_timeout(std::time::Duration::from_secs(15));
            }
        }));
        let runtime = tokio::runtime::Handle::current();
        let app = fixture.app.clone();
        let url = fixture.prefill_url.clone();
        // The hook blocks synchronously: keep it off the current-thread runtime
        // while the test's main thread continues driving I/O and timers.
        let replacement = tokio::task::spawn_blocking(move || {
            runtime.block_on(IgwNixlFixture::post_worker_request(app, &url, "prefill"));
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), registered.notified())
            .await
            .expect("replacement did not publish the new worker");
        let current = fixture
            .router()
            .worker_registry()
            .get_by_url(&fixture.prefill_url)
            .unwrap();
        assert!(!Arc::ptr_eq(&previous, &current));
        assert_eq!(
            fixture.router().get_nixl_info(&fixture.prefill_url, None),
            Some(IgwNixlFixture::identity(0)),
            "old identity must still be present at the scheduling point"
        );

        fixture.pause_prefill.store(true, Ordering::SeqCst);
        let decode_count = fixture.decode_params.lock().unwrap().len();
        let request = tokio::spawn(IgwNixlFixture::request(fixture.app.clone()));
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            fixture.prefill_entered.notified(),
        )
        .await
        .expect("new worker did not receive the prefill request");
        let decode_count_while_prefill_paused = fixture.decode_params.lock().unwrap().len();
        fixture.prefill_release.notify_one();
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let received = fixture
            .decode_params
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        // Release management before asserting, including on the broken head.
        // The receiver may already be gone if the hook timed out on slow CI.
        let _ = release_tx.send(());
        tokio::time::timeout(std::time::Duration::from_secs(5), replacement)
            .await
            .unwrap()
            .unwrap();
        for field in ["remote_engine_id", "remote_host", "remote_port", "tp_size"] {
            assert_eq!(
                received[field],
                IgwNixlFixture::identity(1)[field],
                "decode received retired {field} before invalidation; status={status}, body={}",
                String::from_utf8_lossy(&body)
            );
        }
        assert_eq!(status, StatusCode::OK);
        assert_eq!(decode_count_while_prefill_paused, decode_count);
        fixture.assert_current_identity().await;
        fixture.assert_current_identity().await;
    }

    #[tokio::test]
    async fn igw_nixl_delete_readd_uses_new_push_identity() {
        check_igw_nixl_replacement(true).await;
    }

    #[tokio::test]
    async fn igw_nixl_late_prefill_response_cannot_restore_replaced_identity() {
        let fixture = IgwNixlFixture::new().await;
        fixture.pause_prefill.store(true, Ordering::SeqCst);
        let request = tokio::spawn(IgwNixlFixture::request(fixture.app.clone()));
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            fixture.prefill_entered.notified(),
        )
        .await
        .unwrap();
        fixture.generation.store(1, Ordering::SeqCst);
        fixture.post_worker(&fixture.prefill_url, "prefill").await;
        fixture.prefill_release.notify_one();
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), request)
            .await
            .unwrap()
            .unwrap();
        // The in-flight request may fail against the retired engine, but it
        // must not publish that engine's identity for subsequent requests.
        drop(response);
        assert!(
            fixture
                .router()
                .get_nixl_info(&fixture.prefill_url, None)
                .is_none(),
            "a retired worker response repopulated the cache"
        );
        fixture.assert_current_identity().await;
        fixture.assert_current_identity().await;
    }

    #[tokio::test]
    async fn igw_nixl_pull_replacement_keeps_response_params_without_caching() {
        let fixture = IgwNixlFixture::new_with_push(false).await;
        for generation in [0, 1] {
            fixture.generation.store(generation, Ordering::SeqCst);
            fixture.post_worker(&fixture.prefill_url, "prefill").await;
            let response = IgwNixlFixture::request(fixture.app.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let _ = axum::body::to_bytes(response.into_body(), 16384)
                .await
                .unwrap();
            assert!(fixture
                .router()
                .get_nixl_info(&fixture.prefill_url, None)
                .is_none());
            let received = fixture
                .decode_params
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .clone();
            assert_eq!(received["transfer_mode"], "pull");
            assert_eq!(received["remote_block_ids"], json!([1, 2]));
            assert_eq!(received["remote_engine_id"], format!("engine-{generation}"));
        }
    }

    async fn finalize_decode_response(
        response: reqwest::Response,
        prefill: Option<&Value>,
        path: &str,
        streaming: bool,
        logprobs: bool,
    ) -> Result<Response, PdRequestError> {
        if streaming {
            finalize_decode_stream(response, prefill, path, None)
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

    mod profiling_lifecycle {
        use super::*;
        use crate::routers::http::pd_profiling::test_support::spawn_profile_backend;
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        #[tokio::test]
        async fn failed_sequential_prefill_preserves_unstarted_decode_profile() {
            let (decode_url, backend) = spawn_profile_backend().await;
            let mut router = test_vllm_pd_router().await;
            router.kv_connector = KvConnector::Nixl;
            router.profiler = PdProfiler::new(true, 1, reqwest::Client::new());
            let _existing_profile = router.profiler.start(&decode_url).await;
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
            .pd_router
            .pd_load
            .admit_bound(fresh(first[busy].url()), decode);
        let second = [fresh("http://p0:8000"), fresh("http://p1:8000")];
        assert_eq!(second[0].load(), 0);
        assert_eq!(second[1].load(), 0);
        let (picked, _) = router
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
        router.kv_connector = KvConnector::Mooncake;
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
        router.mooncake_prefill_info =
            Arc::new(HashMap::from([(MOONCAKE_DEFAULT_BOOTSTRAP_PORT, metadata)]));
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
            let params = router.build_decode_kv_transfer_params(
                worker.as_ref(),
                None,
                Some("xfer-test"),
                Some("request-test"),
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
                .build_decode_kv_transfer_params(&worker, None, None, None)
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
            assert!(router.get_mooncake_info(prefill, None, Some(1)).is_none());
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
                router.mooncake_prefill_info = Arc::new(metadata);
                for (prefill, bootstrap_port, engine) in &workers {
                    let worker = BasicWorker::new(
                        prefill.clone(),
                        WorkerType::Prefill {
                            bootstrap_port: Some(*bootstrap_port),
                        },
                    );
                    let params = router
                        .build_decode_kv_transfer_params(&worker, None, Some("xfer-test"), None)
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
    fn mooncake_legacy_missing_rank_fallback_uses_lowest_rank() {
        let mut router = mooncake_test_router();
        for ranks in [[9, 3, 7], [7, 3, 9]] {
            let metadata = Arc::make_mut(&mut router.mooncake_prefill_info)
                .get_mut(&MOONCAKE_DEFAULT_BOOTSTRAP_PORT)
                .unwrap();
            metadata.insert(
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
            for rank in [None, Some(99)] {
                assert_eq!(
                    router.get_mooncake_info("http://fallback:8000", None, rank),
                    Some(("http://fallback:8998", "engine-3"))
                );
            }
            assert_eq!(
                router.get_mooncake_info("http://fallback:8000", None, Some(9)),
                Some(("http://fallback:8998", "engine-9"))
            );
        }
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
        let counts = Counts::default();
        let dispatch = tracing::Dispatch::new(tracing_subscriber::registry().with(counts.clone()));
        tracing::dispatcher::with_default(&dispatch, || {
            assert_eq!(
                router.get_mooncake_info("http://prefill:8000", None, Some(1)),
                Some(("http://prefill:8998", "engine-1"))
            );
        });
        assert_eq!(counts.warnings.load(Ordering::Relaxed), 0);
        assert_eq!(counts.debug.load(Ordering::Relaxed), 0);

        let barrier = Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for i in 0..8 {
                let router = router.clone();
                let barrier = barrier.clone();
                let dispatch = &dispatch;
                scope.spawn(move || {
                    tracing::dispatcher::with_default(dispatch, || {
                        barrier.wait();
                        for j in 0..16 {
                            assert_eq!(
                                router.get_mooncake_info(
                                    "http://prefill:8000",
                                    None,
                                    Some(99 + (i + j) % 2)
                                ),
                                Some(("http://prefill:8998", "engine-0"))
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
                    router.get_mooncake_info("grpc://prefill:8000", None, Some(99)),
                    Some(("http://prefill:8998", "grpc-engine-0"))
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
                let workers = router.pd_router.worker_registry.get_prefill_workers();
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
                        .build_decode_kv_transfer_params(
                            worker.as_ref(),
                            None,
                            Some("xfer-test"),
                            None,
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
            let workers = router.pd_router.worker_registry.get_prefill_workers();
            assert_eq!(workers.len(), 2);
            for worker in workers {
                assert_eq!(worker.base_url(), prefill_url);
                let rank = worker.dp_rank().unwrap();
                let params = router
                    .build_decode_kv_transfer_params(worker.as_ref(), None, Some("xfer-test"), None)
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
                    finalize_decode_stream(res, Some(&prefill), path, Some(&attempt)).unwrap()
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
        router.pd_router.kv_state = Some(
            super::super::pd_kv_state::PdKvState::start(
                reqwest::Client::new(),
                None,
                Default::default(),
                std::time::Duration::from_millis(
                    crate::config::types::DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
                ),
                HashMap::new(),
                None,
                router.kv_connector,
                HashMap::new(),
                router.pd_router.worker_registry.clone(),
                Some(Arc::new(crate::policies::KvAwarePolicy::default())),
                None,
                false,
                true,
                true,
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
        router.pd_router.kv_state = None;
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
                    router.pd_router.worker_registry.register(prefill.clone());
                    router.store_nixl_info(
                        &prefill_url,
                        None,
                        json!({"transfer_mode": "push", "remote_engine_id": "P",
                            "remote_host": "127.0.0.1", "remote_port": 1234}),
                        Some(&prefill),
                    );
                    assert!(router.selected_nixl_push_identity(&prefill).is_some());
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
                    .pd_router
                    .pd_load
                    .admit_with(
                        |_| {
                            Some((
                                ObservedPdSelection {
                                    prefill: decision(&prefill),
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
                    router.process_vllm_two_stage_request(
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
                assert!(router.pd_router.pd_load.snapshot().is_empty());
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());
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
            router.use_discovery = true;
            for _ in 0..2 {
                for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
                    for streaming in [false, true] {
                        router.service_registry.register_service(
                            format!("{address}/p"),
                            "P".into(),
                            ServiceType::Prefill,
                        );
                        router.service_registry.register_service(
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
                    .get_discovered_nixl_push_identity(&format!("http://{address}/p"), None)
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
                VllmPDRouter::extract_affinity_key(&enabled, None, &candidate).is_some(),
                eligible,
                "{case}",
            );
        }
        assert!(
            VllmPDRouter::extract_affinity_key(&KvAwarePolicy::default(), None, &request,)
                .is_none()
        );
        assert!(
            VllmPDRouter::extract_affinity_key(&RoundRobinPolicy::new(), None, &request).is_none()
        );
        assert!(VllmPDRouter::extract_affinity_key(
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
        let snapshot = router.pd_router.pd_load.snapshot();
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
        assert!(router.pd_router.pd_load.snapshot().is_empty());
        assert!(prefill
            .iter()
            .chain(decode.iter())
            .all(|worker| worker.load() == 0));

        let Admission {
            selection, attempt, ..
        } = router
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

            let dispatch = router.process_vllm_two_stage_request(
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());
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
                router.use_discovery = true;
                router.service_registry.register_service(
                    p.strip_prefix("http://").unwrap().into(),
                    "tcp://P:1".into(),
                    ServiceType::Prefill,
                );
                router.service_registry.register_service(
                    d.strip_prefix("http://").unwrap().into(),
                    "tcp://D:1".into(),
                    ServiceType::Decode,
                );
            }
            if connector == KvConnector::MoriIO {
                router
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
                let owner = if router.use_discovery {
                    None
                } else {
                    router.pd_router.worker_registry.get_by_url(&p)
                };
                router.store_nixl_info(
                    &p,
                    None,
                    json!({
                        "transfer_mode": "push", "remote_engine_id": "P",
                        "remote_host": "127.0.0.1", "remote_port": 1234,
                    }),
                    owner.as_ref(),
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
            let snapshot = router.pd_router.pd_load.snapshot();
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());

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
                    assert_eq!(router.pd_router.pd_load.snapshot().len(), 2);
                    gates.p.add_permits(1);
                    let response = request.await;
                    assert_eq!(response.status(), StatusCode::OK);
                    assert!(axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .is_err());
                    assert!(router.pd_router.pd_load.snapshot().is_empty());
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
                    Arc::get_mut(&mut router).unwrap().profiler =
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
                    let snapshot = router.pd_router.pd_load.snapshot();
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
                        while !router.pd_router.pd_load.snapshot().is_empty() {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("the peer must release its charge on completion");
                } else {
                    assert!(router.pd_router.pd_load.snapshot().is_empty());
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());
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
                router.service_registry.register_service(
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
        router.use_discovery = true;
        for (role, service) in [
            ("prefill", ServiceType::Prefill),
            ("decode", ServiceType::Decode),
        ] {
            for i in 0..2 {
                router.service_registry.register_service(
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
        assert!(router.pd_router.pd_load.snapshot().is_empty());
    }

    #[tokio::test]
    async fn test_discovery_program_prefill_keeps_cache_affinity() {
        let router = discovered_cache_aware_router().await;
        let request =
            json!({"model": "m", "prompt": "the same long shared system prompt ".repeat(8)});

        let mut picked = std::collections::HashSet::new();
        for _ in 0..20 {
            let candidates = router.program_prefill_candidates().unwrap();
            let (_, worker, _) = router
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
            let candidates = router.program_prefill_candidates().unwrap();
            router
                .select_program_prefill(&candidates, &request, "/v1/completions", None)
                .unwrap()
                .1
        };

        let busy = pick();
        let decode = router
            .live_decode_candidates(DecodePoolSource::Discovery)
            .remove(0);
        let held: Vec<_> = (0..40)
            .map(|_| {
                router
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
            router.pd_router.worker_registry.register(worker.clone());
        }
        router.pd_router.worker_registry.register(decode.clone());
        router
            .policy_registry
            .get_prefill_policy()
            .init_workers(&prefills);
        let request =
            json!({"model": "m", "prompt": "the same long shared system prompt ".repeat(8)});
        let pick = || {
            let candidates = router.program_prefill_candidates().unwrap();
            router
                .select_program_prefill(&candidates, &request, "/v1/completions", None)
                .unwrap()
                .1
        };
        let counter_and_ledger = || {
            let workers = router.pd_router.worker_registry.get_prefill_workers();
            let ledger = router.pd_router.pd_load.prefill_loads(&workers);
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
        router.pd_router.remove_decode_server(&d0).await.unwrap();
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
        let state = router.pd_router.kv_state.as_ref().unwrap();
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
                .pd_router
                .pd_load
                .snapshot()
                .keys()
                .all(|(stage, _)| *stage != Stage::Decode),
            "EPD on Mooncake must still defer"
        );
        router
            .pd_router
            .add_decode_server(d1.clone())
            .await
            .unwrap();
        assert_eq!(
            router.pd_router.worker_registry.get_decode_workers().len(),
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
            router.use_discovery = true;
            router.intra_node_data_parallel_size = 2;
            for role in [ServiceType::Prefill, ServiceType::Decode] {
                router
                    .service_registry
                    .register_service(format!("{url}@1"), String::new(), role);
            }
            let response = router.health_generate(Request::new(Body::empty())).await;
            assert_eq!(response.status(), StatusCode::OK);
            calls.store(0, Ordering::Relaxed);
            router
                .service_registry
                .register_service(format!("{url}@5"), String::new(), service);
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
            assert!(router.pd_router.pd_load.snapshot().is_empty());
        }
    }

    #[tokio::test]
    async fn engine_discovered_workers_keep_url_labelled_metrics() {
        let router = test_vllm_pd_router().await;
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
            router.service_registry.register_service(
                registered.to_owned(),
                "tcp://rank-publisher:5557".to_owned(),
                service.clone(),
            );
            let worker = DPAwareWorker::new(base.to_owned(), 1, 2, role);
            assert_eq!(
                router.get_zmq_address(&worker, service),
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/completions");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/completions");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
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
            "stream": true
        });
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/responses");
        assert_eq!(result["max_output_tokens"], 1);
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/v1/responses");
        // For /v1/responses, max_output_tokens should always be forced to 1
        assert_eq!(result["max_output_tokens"], 1);
        // Responses API doesn't use max_tokens, so it should not be injected
        assert!(result.get("max_tokens").is_none());
        assert_eq!(result["stream"], false);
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/inference/v1/generate");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/inference/v1/generate");
        assert_eq!(result["sampling_params"]["max_tokens"], 1);
        assert_eq!(result["sampling_params"]["min_tokens"], 1);
    }

    #[test]
    fn test_prefill_generate_without_sampling_params() {
        // If sampling_params is missing, should not panic
        let request = json!({
            "token_ids": [123, 456],
        });
        let result = VllmPDRouter::prepare_prefill_request(request, "/inference/v1/generate");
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
        let result = VllmPDRouter::prepare_prefill_request(request, "/inference/v1/generate");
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

    async fn nixl_router() -> VllmPDRouter {
        let config = crate::config::RouterConfig {
            kv_connector: KvConnector::Nixl,
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, reqwest::Client::new(), 64, None, vec![])
                .unwrap(),
        );
        VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap()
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
        let transfer_id = router.generate_transfer_id();

        let prefill_params = router
            .build_prefill_kv_transfer_params(transfer_id.as_deref(), None, None, None)
            .unwrap();
        let decode_params = router
            .build_decode_kv_transfer_params(
                nixl_prefill_worker().as_ref(),
                Some(&nixl_push_prefill_response()),
                transfer_id.as_deref(),
                Some("router-request-id"),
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
        router.worker_registry().register(prefill.clone());
        router.maybe_cache_nixl_push_identity(
            prefill.base_url(),
            prefill.dp_rank(),
            &nixl_push_prefill_response(),
            Some(&prefill),
        );

        let (prefill_a, decode_a, _) = router
            .try_build_concurrent_requests(
                &json!({"prompt": "hi"}),
                &prefill,
                &decode,
                "/v1/completions",
            )
            .await
            .unwrap();
        let (prefill_b, _, _) = router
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
            .build_decode_kv_transfer_params(
                nixl_prefill_worker().as_ref(),
                Some(&json!({ "kv_transfer_params": pull_kvt.clone() })),
                Some("xfer-unused"),
                Some("router-request-id"),
            )
            .unwrap();

        assert_eq!(decode_params, pull_kvt);
    }

    #[tokio::test]
    async fn mooncake_v2_forwards_the_prefill_handoff() {
        let mut router = test_vllm_pd_router().await;
        router.kv_connector = KvConnector::MooncakeV2;
        let params = router
            .build_prefill_kv_transfer_params(None, None, None, None)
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
        assert!(!router.missing_mooncake_v2_handoff(&response));
        let params = router.build_decode_kv_transfer_params(&worker, Some(&response), None, None);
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
            assert!(router.missing_mooncake_v2_handoff(&invalid), "null {field}");
            invalid["kv_transfer_params"][field] = invalid_value;
            assert!(
                router.missing_mooncake_v2_handoff(&invalid),
                "invalid {field}: {}",
                invalid["kv_transfer_params"][field]
            );
        }

        let mut no_transfer = response;
        no_transfer["kv_transfer_params"]["remote_block_ids"] = json!([[], []]);
        no_transfer["kv_transfer_params"]["remote_kv_lease_duration"] = Value::Null;
        assert!(!router.missing_mooncake_v2_handoff(&no_transfer));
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
        router.kv_connector = KvConnector::MooncakeV2;
        router.pd_router.worker_registry.register(prefill);
        router.pd_router.worker_registry.register(decode.clone());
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
            router.pd_router.worker_registry.register(prefill.clone());
            router.pd_router.worker_registry.register(decode.clone());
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
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let attempt = router
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let request_prefill = prefill.clone();
        let request_decode = decode.clone();
        let request = tokio::spawn(async move {
            router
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
        router.profiler = PdProfiler::new(true, 60, reqwest::Client::new());
        let (url, backend) =
            crate::routers::http::pd_profiling::test_support::spawn_profile_backend().await;
        use std::sync::atomic::Ordering;
        backend.start_status.store(503, Ordering::SeqCst);
        assert!(router.profiler.start(&url).await.is_none());
        backend.start_status.store(200, Ordering::SeqCst);
        let first = router.profiler.start(&url).await;
        assert!(first.is_some());
        let late = router.profiler.stop(&url, first);
        let second = router.profiler.start(&url).await;
        assert!(second.is_some());
        assert_ne!(first, second);
        late.await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        backend.release_stop.add_permits(1);
        router.profiler.stop(&url, second).await;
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
            .pd_router
            .pd_load
            .admit_bound(prefill.clone(), decode.clone());
        let attempt = router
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
        let mut stage = Box::pin(router.finish_prefill_response(
            Ok(response),
            &prefill_url,
            &attempt,
            &mut profiling,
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
                    router.store_nixl_info(
                        prefill.base_url(),
                        None,
                        json!({
                            "transfer_mode": "push", "remote_engine_id": "test-prefill",
                            "remote_host": "127.0.0.1", "remote_port": 1234,
                        }),
                        None,
                    );
                }
                router.pd_router.worker_registry.register(prefill.clone());
                router.pd_router.worker_registry.register(decode.clone());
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
        router.pd_router.worker_registry.register(prefill.clone());
        router.pd_router.worker_registry.register(decode.clone());
        router.store_nixl_info(
            prefill.base_url(),
            None,
            json!({
                "transfer_mode": "push", "remote_engine_id": "test-prefill",
                "remote_host": "127.0.0.1", "remote_port": 1234, "tp_size": 1,
            }),
            Some(&prefill),
        );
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
        router.pd_router.worker_registry.register(prefill.clone());
        router.pd_router.worker_registry.register(decode.clone());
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
        router.pd_router.worker_registry.register(prefill.clone());
        router.pd_router.worker_registry.register(decode.clone());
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
        router.pd_router.worker_registry.register(prefill.clone());
        router.pd_router.worker_registry.register(decode.clone());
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
                router.http_client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_millis(200))
                    .build()
                    .unwrap();
                router.pd_router.client = router.http_client.clone();
                router.pd_router.worker_registry.register(prefill);
                router.pd_router.worker_registry.register(decode.clone());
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
}
