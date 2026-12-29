//! Native HTTP and gRPC prefill bypass. Both paths use the same P/D admission.

use super::super::pd_request_error::{capture_upstream_error, PdPhase, PdRequestError};
use super::super::pd_types::{Loads, ProgramWork, Stage};
use super::{
    dp_utils, grpc_decode_outcome, header_utils, otel_http, own_grpc_decode, pd_error_description,
    read_response_body, record_grpc_decode_stream_failure, Body, ClientRequestOptions,
    DecodeCommitInput, HeaderMap, IntoResponse, KvConnector, PdAttempt, PdEndpoint,
    PdRequestContext, PdRuntime, Response, ResponseBody, RouterMetrics, RouterTrait, ServiceType,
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
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tracing::Instrument;

const REFRESH: Duration = Duration::from_secs(5);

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
    guarded: parking_lot::RwLock<HashMap<String, GuardObservation>>,
}

#[derive(Debug)]
struct GuardObservation {
    revision: u64,
    worker: Weak<dyn Worker>,
    confirmed: bool,
    observed: Instant,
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
            if sources
                .get(split_worker_rank(url).0)
                .is_some_and(|source| !source.supports_prefill_bypass(url))
            {
                tracing::warn!(worker = %url, "Static KV sources for bypass require HTTP and a full-attention layout with per-rank publishers and replay");
            }
        }
        Ok(Some(PrefillBypass {
            config: self,
            budgets: Default::default(),
            guarded: Default::default(),
        }))
    }

    fn allows(&self, prompt: usize, remaining: usize, load: Option<f64>) -> bool {
        use PdPrefillBypassPolicy::*;
        let short = remaining as f64 / (prompt as f64) < self.max_ratio;
        let busy = matches!(load.zip(self.p_busy_token_ratio), Some((p, limit)) if p > limit);
        match self.policy {
            Some(ShortSuffix) => short,
            Some(BusyPrefill) => busy,
            Some(ShortSuffixOrBusyPrefill) => short || busy,
            None => false,
        }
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

async fn control_json(client: &reqwest::Client, url: &str, key: Option<&str>) -> Option<Value> {
    let resp = worker_get(client, url, key)
        .timeout(CONTROL_TIMEOUT)
        .send()
        .await
        .ok()?;
    let resp = resp.status().is_success().then_some(resp)?;
    let ResponseBody::Buffered(bytes) = read_response_body(resp, 1024 * 1024).await.ok()? else {
        return None;
    };
    serde_json::from_slice(&bytes).ok()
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
        let info = control_json(client, &url, key).await?;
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

impl PrefillBypass {
    /// Install once before serving requests. Capacity probes require a Tokio runtime.
    pub fn install(self, router: &dyn RouterTrait) -> Result<(), String> {
        let pd = router
            .as_any()
            .downcast_ref::<VllmPDRouter>()
            .map(|router| &router.runtime);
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
                super::super::discovered_workers::expand(instances, Decode, dp, |url, owner| {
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
                            let base = super::super::discovered_workers::base_url(&url);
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

/// Only a native attempt with an existing reservation owns a pending slot.
/// Program checks the ledger before its atomic validation and charge.
fn decode_idle(loads: &Loads, key: &(Stage, PdEndpoint), own_pending: bool) -> bool {
    let load = loads.get(key).copied().unwrap_or_default();
    load.active_decode_requests == 0 && load.pending_decode_requests == usize::from(own_pending)
}

impl PdRuntime {
    /// Try local prefill on an already bound static gRPC Decode rank. A refusal
    /// is carried back to the Program caller, which owns the only remote retry.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_program_local_prefill(
        &self,
        (request, path): (&Value, &str),
        plan: &mut super::program_prefill::ProgramPrefillPlan,
        decode: &Arc<dyn Worker>,
        prepared: &PreparedRequest,
        prompts: &[Vec<u32>],
        turn: &crate::routers::http::program_adapter::ProgramCompletion,
        runtime: &super::pd_program_adapter::PdProgramExecution,
        permit: Option<Arc<super::super::pd_request_gate::Permit>>,
    ) -> Option<Response> {
        use crate::backend::grpc::LocalPrefillRefused;

        let feature = self.prefill_bypass.get()?;
        let config = feature.config;
        let dispatch = turn.dispatch();
        if !runtime.guarded_local_prefill
            || self.use_discovery
            || self.kv_connector != KvConnector::Nixl
            || !eligible_request(path, request)
            || self
                .get_nixl_push_identity(plan.worker.base_url(), plan.worker.dp_rank())
                .is_some()
        {
            return None;
        }
        let d_key = (Stage::Decode, PdEndpoint::for_worker(decode.as_ref()));
        let idle = |loads: &Loads| decode_idle(loads, &d_key, false);
        if !self.pd_router.pd_load.read_loads(idle) {
            return None;
        }
        let state = self.pd_router.kv_state.as_deref()?;
        let revision = state.local_prefill_revision(decode.as_ref())?;
        let p_key = (Stage::Prefill, PdEndpoint::for_worker(plan.worker.as_ref()));
        let worker = std::slice::from_ref(decode);
        let prompt = prepared.tokenized.token_ids.len();
        let absolute_limit = config.max_tokens.min(prompt).checked_sub(1)?;
        let short_limit = ((config.max_ratio * prompt as f64).ceil() as usize)
            .checked_sub(1)
            .map(|limit| limit.min(absolute_limit))
            .and_then(|limit| {
                if (limit as f64) / (prompt as f64) < config.max_ratio {
                    Some(limit)
                } else {
                    limit.checked_sub(1)
                }
            });
        let deadline = runtime.queue_deadline(dispatch);
        let cached = feature.guarded.read().get(decode.url()).and_then(|sample| {
            (sample.revision == revision
                && sample.worker.ptr_eq(&Arc::downgrade(decode))
                && sample.observed.elapsed() <= REFRESH)
                .then_some(sample.confirmed)
        });
        let confirmed = if let Some(confirmed) = cached {
            confirmed
        } else {
            let probe = state.verify_local_prefill_guard(
                decode.as_ref(),
                revision,
                self.pd_router.probe_key(decode.base_url()),
            );
            let confirmed = tokio::time::timeout_at(deadline, probe).await.ok()?;
            feature.guarded.write().insert(
                decode.url().to_owned(),
                GuardObservation {
                    revision,
                    worker: Arc::downgrade(decode),
                    confirmed,
                    observed: Instant::now(),
                },
            );
            confirmed
        };
        if !confirmed {
            return None;
        }
        let prices = state.reprice_grpc_prefill(Stage::Decode, decode, request, prompts)?;
        let mut worker_limit = 0;
        let attempt = self.pd_router.pd_load.admit_program_if(
            plan.worker.clone(),
            decode.clone(),
            true,
            None,
            None,
            ProgramWork {
                context_tokens: Some(prompt as u64),
                ..Default::default()
            },
            |loads, _| {
                if !idle(loads)
                    || self
                        .live_program_targets(&plan.id, &dispatch.target_id, &plan.worker, decode)
                        .is_none()
                    || state.local_prefill_revision(decode.as_ref()) != Some(revision)
                    || !runtime.observations.dispatch_is_current(dispatch)
                    || tokio::time::Instant::now() >= deadline
                {
                    return None;
                }
                let busy = config
                    .p_busy_token_ratio
                    .and_then(|minimum| {
                        let budgets = feature.budgets.read();
                        let budget = budgets.get(plan.worker.base_url())?;
                        let current = budget.revision == self.pd_router.worker_registry.revision()
                            && budget.observed.elapsed() <= REFRESH * 2;
                        let sample = loads.get(&p_key)?;
                        Some(
                            current
                                && sample.unknown_prefill_requests == 0
                                && sample.active_prefill_tokens as f64 / budget.tokens? as f64
                                    > minimum,
                        )
                    })
                    .unwrap_or(false);
                use PdPrefillBypassPolicy::*;
                let limit = match config.policy {
                    Some(BusyPrefill | ShortSuffixOrBusyPrefill) if busy => Some(absolute_limit),
                    Some(ShortSuffix | ShortSuffixOrBusyPrefill) => short_limit,
                    _ => None,
                };
                let priced = prices.validate(worker);
                worker_limit = limit.filter(|limit| {
                    priced
                        .tokens()
                        .get(decode.url())
                        .is_some_and(|remaining| *remaining <= *limit as u64)
                })?;
                Some(priced)
            },
        )?;
        drop(plan.reservation.take());
        attempt.hold_program_decode_permit(permit);
        attempt.begin_decode();
        let start = Instant::now();
        RouterMetrics::record_pd_decode_request(decode.base_url());
        let rpc = self.grpc_frontend.dispatch_decode_observed(
            decode.url(),
            prepared.clone(),
            uuid::Uuid::new_v4().to_string(),
            Some(serde_json::json!({
                "do_remote_prefill": false,
                "do_remote_decode": false,
                "max_local_prefill_tokens": worker_limit,
            })),
            Some(turn.engine_observer()),
        );
        let response = attempt.program_decode(rpc).await;
        let outcome = if response.extensions().get::<LocalPrefillRefused>().is_some() {
            "refused"
        } else {
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, start.elapsed());
            if !response.status().is_success() {
                RouterMetrics::record_pd_decode_error(decode.base_url());
            }
            record_grpc_decode_stream_failure(grpc_decode_outcome(&response), decode.base_url());
            "dispatched"
        };
        metrics::counter!("vllm_router_pd_program_bypass_total", "outcome" => outcome).increment(1);
        Some(super::super::producer_stream::own_grpc_producer(response))
    }

    /// ZMQ registrations omit the engine version and connector name. Probe
    /// the selected Decode endpoint without forwarding credentials.
    pub(super) async fn supports_decode_only_batch(&self, decode: &dyn Worker) -> bool {
        use super::MoriIOTransferMode;

        let probe = |path: &'static str| async move {
            control_json(&self.http_client, &decode.endpoint_url(path), None).await
        };
        match self.kv_connector {
            // Older consumers assume remote KV even without transfer parameters.
            KvConnector::MoriIO => {
                let floor = match self.moriio_transfer_mode() {
                    Some(MoriIOTransferMode::Write) => (0, 32, 0),
                    Some(MoriIOTransferMode::Read) => (0, 33, 0),
                    None => return false,
                };
                let Some(info) = probe("/version").await else {
                    return false;
                };
                info["version"]
                    .as_str()
                    .and_then(|v| crate::backend::control::vllm_release_at_least(v, floor))
                    == Some(true)
            }
            // P2pNccl also registers under the default setting and needs a P address.
            KvConnector::Nixl if self.use_discovery => {
                let Some(info) = probe("/server_info?config_format=json").await else {
                    return false;
                };
                matches!(
                    info["vllm_config"]["kv_transfer_config"]["kv_connector"].as_str(),
                    Some("NixlConnector" | "NixlPullConnector" | "NixlPushConnector")
                )
            }
            _ => true,
        }
    }

    /// Use the same HTTP Decode request setup for bypass and split dispatch.
    pub(super) async fn send_http_decode(
        &self,
        target: (&str, Option<usize>),
        request_id: &str,
        input: (&Value, &str, Option<&HeaderMap>),
    ) -> reqwest::Result<reqwest::Response> {
        self.prepare_http_decode(target, request_id, input)
            .send()
            .await
    }

    pub(super) fn prepare_http_decode(
        &self,
        (url, rank): (&str, Option<usize>),
        request_id: &str,
        (request, path, headers): (&Value, &str, Option<&HeaderMap>),
    ) -> otel_http::PreparedClientRequest {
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
        let idle = |loads: &Loads| decode_idle(loads, &d_key, reserved.is_some());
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
        let allows = |loads: &Loads| {
            if !idle(loads) || state.local_prefill_revision(decode.as_ref()) != revision {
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
            config.allows(prompt.len(), remaining, ratio)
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
        if let Some(obs) = attempt.kv_observation() {
            obs.record_once(Err(UnavailableReason::PdUsageNotComparable));
        }
        attempt.finish_prefill();
        attempt.begin_decode();
        let id = uuid::Uuid::new_v4().to_string();
        let mut grpc_outcome = None;
        let duration;
        let dispatch = attempt.dispatch_span(KvDecisionStage::Decode);
        // Send the full prompt without a KV handoff so vLLM can reuse its local prefix.
        let response = if let Some((prepared, _)) = grpc {
            let response = self
                .grpc_frontend
                .dispatch_decode(decode.url(), prepared.clone(), id, None)
                .instrument(dispatch)
                .await;
            duration = start.elapsed();
            RouterMetrics::record_pd_decode_request(base);
            grpc_outcome = grpc_decode_outcome(&response);
            own_grpc_decode(response, attempt)
        } else {
            let profiling = self.profiler.start(base).await;
            let url = decode.endpoint_url(path);
            let target = (url.as_str(), decode.dp_rank());
            let sent = self.send_http_decode(target, &id, (request, path, headers));
            let response = sent.instrument(dispatch).await;
            // A 2xx body is still unread under the upstream timeout; see PdProfiler::stop_detached.
            let success = matches!(&response, Ok(r) if r.status().is_success());
            let local = local_http_response(response, request["stream"] == true, attempt, base);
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
                    PdRequestError::from_reqwest(PdPhase::Decode, error).into_response()
                }
            }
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

// Keep Decode's own usage intact.
async fn local_http_response(
    result: reqwest::Result<reqwest::Response>,
    streaming: bool,
    attempt: &PdAttempt,
    base: &str,
) -> reqwest::Result<Response> {
    let response = result?;
    RouterMetrics::record_pd_decode_request(base);
    let status = response.status();
    if !status.is_success() {
        attempt.finish_decode();
        let error = capture_upstream_error(PdPhase::Decode, response).await;
        return Ok(error.into_response());
    }
    let mut headers = header_utils::preserve_response_headers(response.headers());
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
    Ok((status, headers, body).into_response())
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
        for result in ["accepted", "failed", "stream_failed"] {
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
fn bypass_excludes_only_its_own_pending_decode_slot() {
    use super::super::pd_types::PdLoadManager;
    use crate::core::{BasicWorker, WorkerType};

    let ledger = PdLoadManager::default();
    let p = Arc::new(BasicWorker::new(
        "http://p".into(),
        WorkerType::Prefill {
            bootstrap_port: None,
        },
    ));
    let d = Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode));
    let key = (Stage::Decode, PdEndpoint::for_worker(d.as_ref()));
    let own = ledger.admit_bound(p.clone(), d.clone());
    let idle = |loads: &Loads| decode_idle(loads, &key, true);
    assert!(own.check_decode_reservation(Some(&key.1), idle));
    assert!(!ledger.read_loads(|loads| decode_idle(loads, &key, false)));
    let other = ledger.admit_bound(p, d);
    assert!(!own.check_decode_reservation(Some(&key.1), idle));
    drop(own);
    other.begin_decode();
    assert!(!ledger.read_loads(idle));
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn bypass_ratios_are_strict() {
    let config = PdPrefillBypassConfig {
        policy: Some(PdPrefillBypassPolicy::ShortSuffixOrBusyPrefill),
        max_tokens: 64,
        max_ratio: 0.017,
        p_busy_token_ratio: Some(0.8),
    };
    assert!(config.allows(3000, 50, None));
    assert!(!config.allows(3000, 51, Some(0.8)));
    assert!(config.allows(3000, 51, Some(0.9)));
}
