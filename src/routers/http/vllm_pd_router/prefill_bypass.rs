//! Native HTTP and gRPC prefill bypass. Both paths use the same P/D admission.

use super::super::pd_request_error::{capture_upstream_error, PdPhase, PdRequestError};
use super::super::pd_types::{Loads, Stage};
use super::{
    dp_utils, grpc_decode_outcome, header_utils, otel_http, own_grpc_decode, pd_error_description,
    read_response_body, record_grpc_decode_stream_failure, Body, ClientRequestOptions,
    DecodeCommitInput, HeaderMap, IntoResponse, KvConnector, Method, PdAttempt, PdEndpoint,
    PdRequestContext, Response, ResponseBody, RouterMetrics, RouterTrait, ServiceType, StatusCode,
    UnavailableReason, VllmPDRouter, Worker, PD_BUFFERED_BODY_LIMIT_BYTES,
};
use crate::backend::preprocess::http_cache_read_fallback;
use crate::backend::{control::get_grpc_server_info_with_auth, is_grpc_url, PreparedRequest};
use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
use crate::core::worker::worker_get;
use crate::kv_decision::KvDecisionStage;
use crate::kv_index::discovery::{split_worker_rank, CONTROL_TIMEOUT};
use crate::policies::{KvAwareOps, KvAwarePolicy, PromptHashes};
use crate::server::{PdPrefillBypassConfig, PdPrefillBypassPolicy};
use futures_util::{stream, FutureExt, StreamExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tracing::Instrument;

const REFRESH: Duration = Duration::from_secs(5);
const ERROR_CODE: &str = "local_prefill_limit_exceeded";
const ERROR_HEADER: &str = "x-vllm-error-code";

#[derive(Debug)]
struct Capacity {
    tokens: Option<u64>,
    observed: Instant,
    revision: u64,
    owners: Vec<Weak<[u8]>>,
}

#[derive(Debug)]
pub struct PrefillBypass {
    config: PdPrefillBypassConfig,
    budgets: parking_lot::RwLock<HashMap<String, Capacity>>,
}

impl PdPrefillBypassConfig {
    /// Validate the policy before worker startup. A missing policy leaves bypass off.
    pub fn prepare(self, router: &RouterConfig) -> Result<Option<PrefillBypass>, String> {
        let Some(policy) = self.policy else {
            return Ok(None);
        };
        if self.max_tokens < 2 {
            return Err("--pd-bypass-d-max-tokens must be at least 2".into());
        }
        if !(0.0 < self.max_ratio && self.max_ratio <= 1.0) {
            return Err("--pd-bypass-d-max-ratio must be in (0, 1]".into());
        }
        if let Some(ratio) = self.p_busy_token_ratio {
            if !ratio.is_finite() || ratio < 0.0 {
                return Err("--pd-bypass-p-busy-ratio must be finite and non-negative".into());
            }
        } else if policy != PdPrefillBypassPolicy::ShortSuffix {
            return Err("Load-based bypass requires --pd-bypass-p-busy-ratio".into());
        }
        let RoutingMode::VllmPrefillDecode { decode_urls, .. } = &router.mode else {
            return Err("prefill bypass requires vLLM P/D".into());
        };
        let decode = router.mode.get_decode_policy(&router.policy);
        let native =
            !router.enable_igw && router.epd.is_none() && router.kv_connector == KvConnector::Nixl;
        if !native || !matches!(decode, PolicyConfig::KvAware { .. }) {
            return Err("bypass requires NIXL P/D, kv_aware Decode and no EPD or IGW".into());
        }
        let sources = &router.pd_kv_event_sources;
        for url in decode_urls {
            if sources.contains_key(split_worker_rank(url).0) {
                tracing::warn!(worker = %url, "Static KV sources disable prefill bypass for this Decode");
            }
        }
        Ok(Some(PrefillBypass {
            config: self,
            budgets: Default::default(),
        }))
    }

    // Convert the strict thresholds to an inclusive limit for guarded workers.
    fn limit(&self, prompt: usize, remaining: usize, load: Option<f64>) -> Option<usize> {
        use PdPrefillBypassPolicy::*;
        let busy = matches!(load.zip(self.p_busy_token_ratio), Some((p, limit)) if p > limit);
        let bound = self.max_tokens.min(prompt);
        let exclusive = match self.policy? {
            BusyPrefill | ShortSuffixOrBusyPrefill if busy => bound,
            BusyPrefill => return None,
            _ => {
                let n = prompt as f64;
                let whole = (self.max_ratio * n).floor();
                bound.min(whole as usize + usize::from(whole / n < self.max_ratio))
            }
        };
        (remaining < exclusive).then(|| exclusive - 1)
    }
}

fn eligible_request(path: &str, request: &Value) -> bool {
    fn supported(body: &Value) -> bool {
        let Some(fields) = body.as_object() else {
            return false;
        };
        fields.iter().all(|(k, v)| match k.as_str() {
            _ if v.is_null() => true,
            "n" | "best_of" => v.as_u64() == Some(1),
            "use_beam_search" | "echo" | "logprobs" | "top_logprobs" => v == false,
            "kv_transfer_params" | "ec_transfer_params" | "prompt_embeds" => false,
            "truncate_prompt_tokens" | "suffix" => false,
            "extra_body" | "sampling_params" | "sampling_parameters" => supported(v),
            _ => true,
        })
    }
    if http_cache_read_fallback(request).is_some() || !supported(request) {
        return false;
    }
    fn nonempty(items: &Value, valid: fn(&Value) -> bool) -> bool {
        matches!(items.as_array(), Some(xs) if !xs.is_empty() && xs.iter().all(valid))
    }
    let prompt = &request["prompt"];
    match path {
        "/v1/chat/completions" => nonempty(&request["messages"], |m| {
            let content = &m["content"];
            m["tool_calls"].is_null()
                && m["function_call"].is_null()
                && (content.is_string() || nonempty(content, |part| part["type"] == "text"))
        }),
        "/v1/completions" => prompt.is_string() || nonempty(prompt, Value::is_u64),
        _ => false,
    }
}

// Both HTTP control endpoints share one deadline and the normal P/D body limit reader.
async fn prefill_budget(client: &reqwest::Client, base: &str, key: Option<&str>) -> Option<u64> {
    if is_grpc_url(base) {
        let info = get_grpc_server_info_with_auth(base, key, CONTROL_TIMEOUT)
            .await
            .ok()?;
        return (info.max_batched_tokens > 0).then_some(info.max_batched_tokens);
    }
    let fetch = |path: &'static str| async move {
        let url = format!("{}/{path}", base.trim_end_matches('/'));
        let resp = worker_get(client, &url, key).send().await.ok()?;
        let resp = resp.status().is_success().then_some(resp)?;
        let body = read_response_body(resp, 1024 * 1024).await.ok()?;
        let ResponseBody::Buffered(bytes) = body else {
            return None;
        };
        let info: Value = serde_json::from_slice(&bytes).ok()?;
        let budget = match path {
            "get_server_info" => info["max_num_batched_tokens"]
                .as_u64()
                .or(info["max_batched_tokens"].as_u64()),
            _ => info["vllm_config"]["scheduler_config"]["max_num_batched_tokens"].as_u64(),
        };
        budget.filter(|&n| n > 0)
    };
    let endpoints = ["get_server_info", "server_info?config_format=json"];
    let mut hits = std::pin::pin!(stream::iter(endpoints).filter_map(fetch));
    let result = tokio::time::timeout(CONTROL_TIMEOUT, hits.next()).await;
    result.ok()?
}

tokio::task_local! {
    // Disable bypass only in the one retry after a typed refusal.
    static SPLIT_RETRY: ();
}

impl PrefillBypass {
    /// Install once before serving requests. Capacity probes require a Tokio runtime.
    pub fn install(self, router: &dyn RouterTrait) -> Result<(), String> {
        let pd = router.as_any().downcast_ref::<VllmPDRouter>();
        let pd = pd.filter(|p| p.kv_connector == KvConnector::Nixl && p.epd.is_none());
        let pd = pd.ok_or("prefill bypass requires vLLM NIXL P/D without EPD")?;
        let load_aware = self.config.policy != Some(PdPrefillBypassPolicy::ShortSuffix);
        if load_aware && tokio::runtime::Handle::try_current().is_err() {
            return Err("Prefill capacity probing requires a Tokio runtime".into());
        }
        let state = pd.pd_router.kv_state.as_ref().ok_or("missing KV state")?;
        let services = pd.use_discovery.then(|| pd.service_registry.clone());
        if let Some(registry) = services.clone() {
            use ServiceType::Decode;
            let dp = pd.intra_node_data_parallel_size;
            state.track_zmq_decodes(Box::new(move |registrations| {
                let instances = registry.registrations(Decode);
                VllmPDRouter::expand_discovery_candidates(instances, Decode, dp, |url, owner| {
                    registrations.insert(url.to_owned(), owner.clone());
                })
            }));
        }
        let feature = Arc::new(self);
        pd.prefill_bypass
            .set(feature.clone())
            .map_err(|_| "prefill bypass is already configured")?;
        RouterMetrics::init_prefill_bypass();
        tracing::info!(config = ?feature.config, "Prefill bypass enabled");
        if load_aware {
            let weak = Arc::downgrade(&feature);
            let router = pd.pd_router.clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(REFRESH);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    interval.tick().await;
                    let Some(feature) = weak.upgrade() else { break };
                    let mut targets = HashMap::<_, Vec<_>>::new();
                    let revision = router.worker_registry.revision();
                    if let Some(services) = &services {
                        for (url, owner, _) in services.registrations(ServiceType::Prefill) {
                            let base = VllmPDRouter::discovered_base_url(&url);
                            targets.entry(base).or_default().push(owner);
                        }
                    } else {
                        for worker in router.worker_registry.get_prefill_workers() {
                            targets.entry(worker.base_url().to_owned()).or_default();
                        }
                    }
                    let (router, budgets) = (&router, &feature.budgets);
                    budgets.write().retain(|url, _| targets.contains_key(url));
                    stream::iter(targets).for_each_concurrent(8, |(base, owners)| async move {
                        let tokens = prefill_budget(&router.client, &base, router.probe_key(&base)).await;
                        let sample = Capacity { tokens, revision, owners, observed: Instant::now() };
                        let previous = budgets.write().insert(base.clone(), sample);
                        if tokens.is_none() && previous.is_none_or(|s| s.tokens.is_some()) {
                            tracing::warn!(worker = %base, "Prefill bypass batch token capacity unavailable");
                        }
                    }).await;
                }
            });
        }
        Ok(())
    }
}

impl VllmPDRouter {
    /// Use the same HTTP Decode request setup for bypass and split dispatch.
    pub(super) async fn send_http_decode(
        &self,
        (url, rank): (&str, Option<usize>),
        request_id: &str,
        (request, path, headers): (&Value, &str, Option<&HeaderMap>),
    ) -> reqwest::Result<reqwest::Response> {
        let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        let builder = self.pd_router.client.post(url).bearer_auth(key);
        let builder = builder.header("X-Request-Id", request_id).json(request);
        otel_http::prepare_client_request(
            dp_utils::add_dp_rank_header(builder, rank),
            headers,
            ClientRequestOptions {
                method: "POST",
                url,
                route: Some(path),
                request_phase: Some("decode"),
            },
        )
        .with_error_description(pd_error_description)
        .send()
        .await
    }

    pub(super) async fn try_prefill_bypass(
        &self,
        (request, path, headers): (&Value, &str, Option<&HeaderMap>),
        (prefill, decode): (&Arc<dyn Worker>, &Arc<dyn Worker>),
        attempt: &PdAttempt,
        commit: Option<&DecodeCommitInput>,
        grpc: Option<(&PreparedRequest, &Arc<[Vec<u32>]>)>,
    ) -> Option<Response> {
        let feature = self.prefill_bypass.get()?;
        let state = self.pd_router.kv_state.as_deref()?;
        if SPLIT_RETRY.try_with(|_| ()).is_ok() {
            return None;
        }
        let pinned = self.prefill_pinned_to_provisional(prefill.as_ref(), None);
        if pinned || !eligible_request(path, request) {
            return skip_bypass("ineligible");
        }
        let config = feature.config;
        let capacity = || {
            config.p_busy_token_ratio?;
            let budgets = feature.budgets.read();
            let sample = budgets.get(prefill.base_url())?;
            let live = if self.use_discovery {
                sample.owners.iter().all(|w| w.strong_count() > 0)
            } else {
                sample.revision == self.pd_router.worker_registry.revision()
                    && state.is_current_worker(prefill)
            };
            (live && sample.observed.elapsed() <= REFRESH * 2).then_some(sample.tokens)?
        };
        if config.policy != Some(PdPrefillBypassPolicy::ShortSuffix) {
            let available = capacity().is_some();
            metrics::counter!(CAPACITY, "available" => if available { "true" } else { "false" })
                .increment(1);
            if !available && config.policy == Some(PdPrefillBypassPolicy::BusyPrefill) {
                return skip_bypass("capacity_unavailable");
            }
        }

        let d_key = (Stage::Decode, PdEndpoint::for_worker(decode.as_ref()));
        let reserved = commit.is_none().then_some(&d_key.1);
        // A pending slot held by this request does not count as competing Decode work.
        let idle = |loads: &Loads| {
            loads.get(&d_key).map_or(0, |s| s.occupancy(Stage::Decode))
                == usize::from(reserved.is_some())
        };
        if !attempt.check_decode_reservation(reserved, idle) {
            return skip_bypass("decode_busy");
        }
        let policy = self.policy_registry.get_decode_policy();
        let base = decode.base_url();
        let Some(binding) = state.local_prefill(decode.as_ref()) else {
            return skip_bypass("unverified_kv");
        };
        let bases = vec![base.to_owned()];
        if state.credit_by_base(&bases, request).await.get(base) != Some(&true) {
            return skip_bypass("unverified_kv");
        }
        let auth = (None, self.pd_router.probe_key(base));
        let tokens = grpc.map(|(_, prompts)| prompts);
        let inputs = state.tokenize(bases, request, path, auth, tokens).await;
        let prompts = &inputs.get(base)?.as_ref().ok()?.prompts;
        let [prompt] = prompts.as_ref() else {
            return skip_bypass("ineligible");
        };
        let candidate = [(decode.as_ref(), prompts.as_ref(), true)];
        let kv = policy.as_any().downcast_ref::<KvAwarePolicy>()?;
        let estimates = kv.estimate_decode_work(&candidate, &mut PromptHashes::new());
        let remaining = usize::try_from(estimates.first()?.additional_tokens?).ok()?;
        if remaining >= config.max_tokens.min(prompt.len()) {
            return skip_bypass("token_limit");
        }
        if !decode.is_available() || (!self.use_discovery && !state.is_current_worker(decode)) {
            return skip_bypass("worker_changed");
        }

        let p_key = (Stage::Prefill, PdEndpoint::for_worker(prefill.as_ref()));
        // No prefill has been sent yet. Read the charge before the reservation locks.
        let own = attempt.prefill_token_charge();
        let mut limit = None;
        let mut allows = |loads: &Loads| {
            if !idle(loads) || state.local_prefill(decode.as_ref()) != Some(binding) {
                return false;
            }
            let ratio = capacity().and_then(|budget| {
                let load = loads.get(&p_key)?;
                if load.unknown_prefill_requests != usize::from(own.is_none()) {
                    return None;
                }
                let other = load.active_prefill_tokens.checked_sub(own.unwrap_or(0))?;
                Some(other as f64 / budget as f64)
            });
            limit = config.limit(prompt.len(), remaining, ratio);
            limit.is_some()
        };
        let admitted = if let Some(input) = commit {
            let workers = std::slice::from_ref(decode);
            let guard = |loads: &Loads, ctx: &PdRequestContext<'_>| {
                allows(loads)
                    && ctx.affinity_key.as_ref().is_none_or(|key| {
                        let digest = key.staged_digest("decode", ctx.lora_name, ctx.cache_salt);
                        kv.allows_decode_pin(workers, &digest)
                    })
            };
            let pricing = (&policy, None, None);
            self.commit_decode(attempt, input, request, workers, pricing, guard)
                .is_ok()
        } else {
            attempt.check_decode_reservation(reserved, allows)
        };
        if !admitted {
            return skip_bypass("admission");
        }

        let start = Instant::now();
        // Stock NIXL runs local prefill when the request has no KV handoff.
        let limit = limit?;
        let params = binding.guarded.then(|| json!({
            "do_remote_prefill": false, "do_remote_decode": false, "max_local_prefill_tokens": limit,
        }));
        if let Some(obs) = attempt.kv_observation() {
            obs.record_once(Err(UnavailableReason::PdUsageNotComparable));
        }
        attempt.finish_prefill();
        attempt.begin_decode();
        let id = uuid::Uuid::new_v4().to_string();
        let mut grpc_outcome = None;
        let duration;
        let dispatch = attempt.dispatch_span(KvDecisionStage::Decode);
        let response = if let Some((prepared, _)) = grpc {
            let response = self
                .grpc_frontend
                .dispatch_decode(decode.url(), prepared.clone(), id, params)
                .instrument(dispatch)
                .await;
            duration = start.elapsed();
            RouterMetrics::record_pd_decode_request(base);
            let status = response.extensions().get::<tonic::Status>();
            let refusal = binding.guarded
                && status.is_some_and(|s| {
                    let code = s.metadata().get(ERROR_HEADER);
                    s.code() == tonic::Code::FailedPrecondition
                        && code.is_some_and(|v| v == ERROR_CODE)
                });
            (!refusal).then(|| {
                grpc_outcome = grpc_decode_outcome(&response);
                own_grpc_decode(response, attempt)
            })
        } else {
            let mut body = std::borrow::Cow::Borrowed(request);
            if let Some(params) = params {
                body.to_mut()["kv_transfer_params"] = params;
            }
            let profiling = self.profiler.start(base).await;
            let url = decode.endpoint_url(path);
            let target = (url.as_str(), decode.dp_rank());
            let sent = self.send_http_decode(target, &id, (&body, path, headers));
            let response = sent.instrument(dispatch).await;
            // A 2xx body is still unread under the upstream timeout; see PdProfiler::stop_detached.
            let success = matches!(&response, Ok(r) if r.status().is_success());
            let local = local_http_response(
                response,
                request["stream"] == true,
                attempt,
                base,
                binding.guarded,
            );
            let result = if success {
                self.profiler.stop_detached(base, profiling);
                duration = start.elapsed();
                local.await
            } else {
                // Read diagnostics during cleanup, keeping the legacy timing boundary.
                let cleanup = async {
                    self.profiler.stop(base, profiling).await;
                    start.elapsed()
                };
                let (result, elapsed) = tokio::join!(local, cleanup);
                duration = elapsed;
                result
            };
            match result {
                Ok(response) => response,
                Err(error) => {
                    attempt.finish_decode();
                    Some(PdRequestError::from_reqwest(PdPhase::Decode, error).into_response())
                }
            }
        };
        let Some(response) = response else {
            attempt.release();
            RouterMetrics::pd_bypass("refused").increment(1);
            let body = request.clone();
            let Some((prepared, _)) = grpc else {
                let retry = self.route_transparent(headers, path, &Method::POST, body);
                return Some(SPLIT_RETRY.scope((), retry).await);
            };
            let workers = match self.available_grpc_workers() {
                Ok(workers) => workers,
                Err(response) => return Some(*response),
            };
            let retry = self.route_grpc_prepared(headers, body, path, prepared.clone(), workers);
            return Some(SPLIT_RETRY.scope((), Box::pin(retry)).await);
        };
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, duration);
        if !response.status().is_success() {
            RouterMetrics::record_pd_decode_error(base);
            RouterMetrics::pd_bypass("failed").increment(1);
        } else if let Some(outcome) = grpc_outcome {
            let outcome = outcome.inspect(|failed| {
                RouterMetrics::pd_bypass(if *failed { "stream_failed" } else { "accepted" })
                    .increment(1)
            });
            record_grpc_decode_stream_failure(Some(outcome), base);
        } else if grpc.is_some() {
            RouterMetrics::pd_bypass("accepted").increment(1);
        }
        Some(response)
    }
}

// Keep Decode's own usage intact. Only a tagged refusal permits a split retry.
async fn local_http_response(
    result: reqwest::Result<reqwest::Response>,
    streaming: bool,
    attempt: &PdAttempt,
    base: &str,
    guarded: bool,
) -> reqwest::Result<Option<Response>> {
    let response = result?;
    RouterMetrics::record_pd_decode_request(base);
    let status = response.status();
    let code = response.headers().get(ERROR_HEADER);
    if guarded
        && status == StatusCode::UNPROCESSABLE_ENTITY
        && code.is_some_and(|v| v == ERROR_CODE)
    {
        return Ok(None);
    }
    if !status.is_success() {
        attempt.finish_decode();
        let error = capture_upstream_error(PdPhase::Decode, response).await;
        return Ok(Some(error.into_response()));
    }
    let mut headers = header_utils::preserve_response_headers(response.headers());
    headers.remove(ERROR_HEADER);
    headers.remove(http::header::CONTENT_LENGTH);
    let body = if streaming {
        ResponseBody::Passthrough(Body::from_stream(response.bytes_stream()))
    } else {
        read_response_body(response, PD_BUFFERED_BODY_LIMIT_BYTES).await?
    };
    let body = match body {
        ResponseBody::Buffered(bytes) => {
            attempt.finish_decode();
            RouterMetrics::pd_bypass("accepted").increment(1);
            Body::from(bytes)
        }
        ResponseBody::Passthrough(body) => {
            let state = (body.into_data_stream(), base.to_owned());
            Body::from_stream(stream::try_unfold(state, |(mut source, base)| async move {
                let Some(chunk) = source.next().await else {
                    RouterMetrics::pd_bypass("accepted").increment(1);
                    return Ok(None);
                };
                let bytes = chunk.inspect_err(|_| {
                    RouterMetrics::record_pd_decode_error(&base);
                    RouterMetrics::pd_bypass("stream_failed").increment(1);
                })?;
                Ok::<_, axum::Error>(Some((bytes, (source, base))))
            }))
        }
    };
    Ok(Some((status, headers, body).into_response()))
}

const BYPASS: &str = "vllm_router_pd_prefill_bypass_total";
const SKIPPED: &str = "vllm_router_pd_prefill_bypass_skipped_total";
const CAPACITY: &str = "vllm_router_pd_prefill_capacity_checks_total";

impl RouterMetrics {
    fn pd_bypass(result: &'static str) -> metrics::Counter {
        metrics::counter!(BYPASS, "result" => result)
    }
    fn init_prefill_bypass() {
        metrics::describe_counter!(BYPASS, "Direct Decode dispatches by result");
        metrics::describe_counter!(SKIPPED, "Prefill bypass skips by reason");
        metrics::describe_counter!(CAPACITY, "Prefill capacity checks by budget availability");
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
            metrics::counter!(SKIPPED, "reason" => reason).increment(0);
        }
        for available in ["true", "false"] {
            metrics::counter!(CAPACITY, "available" => available).increment(0);
        }
    }
}

fn skip_bypass(reason: &'static str) -> Option<Response> {
    metrics::counter!(SKIPPED, "reason" => reason).increment(1);
    None
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn bypass_limits_are_strict_even_when_the_ratio_rounds_up() {
    let config = PdPrefillBypassConfig {
        policy: Some(PdPrefillBypassPolicy::ShortSuffixOrBusyPrefill),
        max_tokens: 64,
        max_ratio: 0.017,
        p_busy_token_ratio: Some(0.8),
    };
    assert_eq!(config.limit(3000, 50, None), Some(50));
    assert_eq!(config.limit(3000, 51, Some(0.8)), None);
    assert_eq!(config.limit(3000, 63, Some(0.9)), Some(63));
    assert_eq!(config.limit(3000, 64, Some(0.9)), None);
}
