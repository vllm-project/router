//! Native HTTP and gRPC prefill bypass. Both paths use the same P/D admission.

use super::super::pd_types::{error_chain, Loads, PdAttempt, PdEndpoint, PdRequestContext, Stage};
use super::{
    grpc_decode_outcome, own_grpc_decode, read_response_body, record_grpc_decode_stream_failure,
    DecodeCommitInput, ResponseBody, VllmPDRouter, PD_BUFFERED_BODY_LIMIT_BYTES,
};
use crate::backend::preprocess::http_cache_read_fallback;
use crate::backend::{control::get_grpc_server_info, is_grpc_url, PreparedRequest};
use crate::config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode};
use crate::core::Worker;
use crate::kv_index::discovery::{split_worker_rank, CONTROL_TIMEOUT};
use crate::kv_index::observation::UnavailableReason;
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::{kv_aware_ops, KvAwarePolicy, PromptHashes};
use crate::routers::http::{dp_utils, pd_kv_state::PdKvState, vllm_service_discovery::ServiceType};
use crate::routers::{header_utils, RouterTrait};
use crate::server::{PdPrefillBypassConfig, PdPrefillBypassPolicy};
use axum::body::Body;
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::{stream, FutureExt, StreamExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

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

    // The worker enforces an inclusive limit. Keep the ratio strict even for 0.017 * 3000.
    fn limit(&self, prompt: usize, remaining: usize, load: Option<f64>) -> Option<usize> {
        use PdPrefillBypassPolicy::*;
        let busy = matches!(load.zip(self.p_busy_token_ratio), Some((p, limit)) if p > limit);
        let mut limit = self.max_tokens.min(prompt).checked_sub(1)?;
        match self.policy? {
            BusyPrefill | ShortSuffixOrBusyPrefill if busy => {}
            BusyPrefill => return None,
            _ => {
                let whole = (self.max_ratio * prompt as f64).floor();
                let exclusive =
                    whole as usize + usize::from(whole / (prompt as f64) < self.max_ratio);
                limit = limit.min(exclusive.checked_sub(1)?);
            }
        }
        (remaining <= limit).then_some(limit)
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
    match path {
        "/v1/chat/completions" => request["messages"].as_array().is_some_and(|messages| {
            !messages.is_empty()
                && messages.iter().all(|m| {
                    let content = &m["content"];
                    m["tool_calls"].is_null()
                        && m["function_call"].is_null()
                        && (content.is_string()
                            || content.as_array().is_some_and(|parts| {
                                !parts.is_empty() && parts.iter().all(|p| p["type"] == "text")
                            }))
                })
        }),
        "/v1/completions" => match &request["prompt"] {
            Value::String(_) => true,
            Value::Array(ids) => !ids.is_empty() && ids.iter().all(Value::is_u64),
            _ => false,
        },
        _ => false,
    }
}

// Both HTTP control endpoints share one deadline and the normal P/D body limit reader.
async fn query_prefill_capacity(state: &PdKvState, base: &str) -> Option<u64> {
    if is_grpc_url(base) {
        let info = get_grpc_server_info(base, CONTROL_TIMEOUT).await.ok()?;
        return (info.max_batched_tokens > 0).then_some(info.max_batched_tokens);
    }
    let base = base.trim_end_matches('/');
    let fetch = async |path: &str| {
        let probe = state.worker_probe(&format!("{base}/{path}"));
        let resp = probe.send().await.ok()?;
        let resp = resp.status().is_success().then_some(resp)?;
        let body = read_response_body(resp, 1024 * 1024).await.ok()?;
        let ResponseBody::Buffered(bytes) = body else {
            return None;
        };
        let info: Value = serde_json::from_slice(&bytes).ok()?;
        let budget = if path == "get_server_info" {
            info["max_num_batched_tokens"]
                .as_u64()
                .or(info["max_batched_tokens"].as_u64())
        } else {
            info["vllm_config"]["scheduler_config"]["max_num_batched_tokens"].as_u64()
        };
        budget.filter(|&n| n > 0)
    };
    let probe = async {
        match fetch("get_server_info").await {
            Some(n) => Some(n),
            None => fetch("server_info?config_format=json").await,
        }
    };
    tokio::time::timeout(CONTROL_TIMEOUT, probe).await.ok()?
}

tokio::task_local! {
    // Disable bypass only in the one retry after a typed refusal.
    static SPLIT_RETRY: ();
}

impl PrefillBypass {
    /// Install once before serving requests. Capacity probes require a Tokio runtime.
    pub fn install(self, router: &dyn RouterTrait) -> Result<(), String> {
        let pd = router.as_any().downcast_ref::<VllmPDRouter>();
        let pd = pd.ok_or("prefill bypass requires vLLM P/D")?;
        let config = self.config;
        let load_aware = config.policy != Some(PdPrefillBypassPolicy::ShortSuffix);
        if load_aware && tokio::runtime::Handle::try_current().is_err() {
            return Err("Prefill capacity probing requires a Tokio runtime".into());
        }
        if pd.kv_connector != KvConnector::Nixl || pd.epd.is_some() {
            return Err("prefill bypass requires NIXL P/D without EPD".into());
        }
        let state = pd.pd_router.kv_state.as_ref().ok_or("missing KV state")?;
        let feature = Arc::new(self);
        pd.prefill_bypass
            .set(feature.clone())
            .map_err(|_| "prefill bypass is already configured")?;
        RouterMetrics::init_prefill_bypass();
        tracing::info!(policy = ?config.policy, p_busy_ratio = ?config.p_busy_token_ratio,
            "Prefill bypass enabled max_tokens={} max_ratio={}", config.max_tokens, config.max_ratio);
        let services = pd.use_discovery.then(|| pd.service_registry.clone());
        if let Some(registry) = services.clone() {
            use ServiceType::Decode;
            let dp_size = pd.intra_node_data_parallel_size;
            state.track_discovered_decodes(Box::new(move |registrations| {
                let instances = registry.registrations(Decode);
                let bind = |url: &str, owner: &Weak<[u8]>| {
                    registrations.insert(url.to_owned(), owner.clone());
                };
                VllmPDRouter::expand_discovery_candidates(instances, Decode, dp_size, bind)
            }));
        }
        if load_aware {
            let weak = Arc::downgrade(&feature);
            let registry = pd.pd_router.worker_registry.clone();
            let state = state.clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(REFRESH);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    interval.tick().await;
                    let Some(feature) = weak.upgrade() else { break };
                    let mut targets = HashMap::<_, Vec<_>>::new();
                    let revision = registry.revision();
                    if let Some(services) = &services {
                        for (url, owner, _) in services.registrations(ServiceType::Prefill) {
                            let base = VllmPDRouter::discovered_base_url(&url);
                            targets.entry(base).or_default().push(owner);
                        }
                    } else {
                        for worker in registry.get_prefill_workers() {
                            targets.entry(worker.base_url().to_owned()).or_default();
                        }
                    }
                    let (state, budgets) = (&state, &feature.budgets);
                    budgets.write().retain(|url, _| targets.contains_key(url));
                    stream::iter(targets).for_each_concurrent(8, |(base, owners)| async move {
                        let tokens = query_prefill_capacity(state, &base).await;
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
        let revision = state.local_prefill_revision(decode.as_ref());
        let bases = vec![base.to_owned()];
        if revision.is_none()
            || state.credit_by_base(&bases, request).await.get(base) != Some(&true)
        {
            return skip_bypass("unverified_kv");
        }
        let inputs = state
            .tokenize(bases, request, path, headers, grpc.map(|(_, p)| p))
            .await;
        let prompts = &inputs.get(base)?.as_ref().ok()?.prompts;
        let [prompt] = prompts.as_ref() else {
            return skip_bypass("ineligible");
        };
        let candidate = [(decode.as_ref(), prompts.as_ref(), true)];
        let kv = kv_aware_ops(policy.as_ref())?;
        let estimates = kv.estimate_decode_work(&candidate, &mut PromptHashes::new());
        let remaining = usize::try_from(estimates.first()?.additional_tokens?).ok()?;
        if remaining >= config.max_tokens.min(prompt.len()) {
            return skip_bypass("token_limit");
        }
        if !decode.is_available() || (!self.use_discovery && !state.is_current_worker(decode)) {
            return skip_bypass("worker_changed");
        }

        let p_key = (Stage::Prefill, PdEndpoint::for_worker(prefill.as_ref()));
        let mut limit = None;
        let mut allows = |loads: &Loads| {
            if !idle(loads) || state.local_prefill_revision(decode.as_ref()) != revision {
                return false;
            }
            let ratio = capacity().and_then(|budget| {
                let load = loads.get(&p_key)?;
                let own = attempt.prefill_token_charge();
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
                        KvAwarePolicy::allows_decode_pin(policy.as_ref(), workers, &digest)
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
        let params = json!({
            "do_remote_prefill": false, "do_remote_decode": false, "max_local_prefill_tokens": limit?,
        });
        if let Some(obs) = attempt.kv_observation() {
            obs.record_once(Err(UnavailableReason::PdUsageNotComparable));
        }
        attempt.finish_prefill();
        attempt.begin_decode();
        let id = uuid::Uuid::new_v4().to_string();
        let mut grpc_outcome = None;
        let duration;
        let response = if let Some((prepared, _)) = grpc {
            let response = self
                .grpc_frontend
                .dispatch_decode(decode.url(), prepared.clone(), id, Some(params))
                .await;
            duration = start.elapsed();
            RouterMetrics::record_pd_decode_request(base);
            let status = response.extensions().get::<tonic::Status>();
            let refusal = status.is_some_and(|s| {
                let code = s.metadata().get(ERROR_HEADER);
                s.code() == tonic::Code::FailedPrecondition && code.is_some_and(|v| v == ERROR_CODE)
            });
            (!refusal).then(|| {
                grpc_outcome = grpc_decode_outcome(&response);
                own_grpc_decode(response, attempt)
            })
        } else {
            let mut body = request.clone();
            body["kv_transfer_params"] = params;
            self.start_profiling(base).await;
            let url = decode.endpoint_url(path);
            let target = (url.as_str(), decode.dp_rank());
            let sent = self.send_http_decode(target, &id, (&body, path, headers));
            let response = sent.await;
            self.stop_profiling(base).await;
            duration = start.elapsed();
            match local_http_response(response, request["stream"] == true, attempt, base).await {
                Ok(response) => response,
                Err(error) => {
                    attempt.finish_decode();
                    let status = if error.is_timeout() {
                        StatusCode::GATEWAY_TIMEOUT
                    } else {
                        StatusCode::BAD_GATEWAY
                    };
                    let msg = format!("Decode request failed to {base}: {}", error_chain(&error));
                    Some((status, msg).into_response())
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
) -> reqwest::Result<Option<Response>> {
    let response = result?;
    RouterMetrics::record_pd_decode_request(base);
    let status = response.status();
    let code = response.headers().get(ERROR_HEADER);
    if status == StatusCode::UNPROCESSABLE_ENTITY && code.is_some_and(|v| v == ERROR_CODE) {
        return Ok(None);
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
            if status.is_success() {
                RouterMetrics::pd_bypass("accepted").increment(1);
            }
            Body::from(bytes)
        }
        ResponseBody::Passthrough(body) if status.is_success() => {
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
        ResponseBody::Passthrough(body) => body,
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
