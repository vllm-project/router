//! Native P/D adapter for optional Prefill bypass.

use std::sync::Arc;
use std::time::Instant;

use axum::{
    body::Body,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::Value;
use uuid::Uuid;

use super::super::{
    pd_kv_state::PdKvState,
    pd_types::{
        error_chain, Loads, PdAttempt, PdEndpoint, PdLoadManager, PdLoadSample, PdRequestContext,
        Stage,
    },
};
use super::prefill_bypass::{
    grpc_rejected, http_rejected, PdPrefillBypassConfig, PrefillBypass, PrefillEstimate,
    ERROR_HEADER,
};
use super::{
    grpc_decode_outcome, own_grpc_decode, read_response_body, record_grpc_decode_stream_failure,
    response_with_body, DecodeCommitInput, DecodePoolSource, PDRouterError, ResponseBody,
    ServiceType, Transport, VllmPDRouter, NAMED_LORA_FIELD, PD_BUFFERED_BODY_LIMIT_BYTES,
};
use crate::backend::PreparedRequest;
use crate::config::{KvConnector, PolicyConfig, RouterConfig};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use crate::policies::pd::select_decode_stage;
use crate::policies::{kv_aware_ops, LoadBalancingPolicy, PromptHashes};
use crate::routers::{header_utils, RouterTrait};

pub(crate) fn prepare_prefill_bypass(
    config: PdPrefillBypassConfig,
    router: &RouterConfig,
) -> Result<Option<PrefillBypass>, String> {
    let feature = PrefillBypass::from_config(config)?;
    if feature.is_some()
        && (!router.mode.is_pd_mode()
            || router.kv_connector != KvConnector::Nixl
            || !(router.uses_program_kv_binding()
                || matches!(router.policy.native_decode(), PolicyConfig::KvAware { .. })))
    {
        return Err("prefill bypass requires vLLM P/D with NIXL and kv_aware Decode".into());
    }
    Ok(feature)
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

pub(super) struct SelectedPair<'a> {
    pub(super) prefill: &'a Arc<dyn Worker>,
    pub(super) decode: &'a Arc<dyn Worker>,
    pub(super) attempt: &'a PdAttempt,
    pub(super) commit: Option<&'a DecodeCommitInput>,
}

#[derive(Clone, Copy)]
struct BeforePrefill<'a> {
    request: &'a Value,
    path: &'a str,
    headers: Option<&'a HeaderMap>,
    transport: Transport<'a>,
}

enum BypassResult {
    Done(Response),
    Refused,
}

tokio::task_local! {
    // The split retry reuses native admission with bypass disabled only for that future.
    static SPLIT_RETRY: ();
}

fn program_turn(program: Option<&super::ProgramCompletion>) -> &'static str {
    match program {
        None => "native",
        Some(p) if p.dispatch().is_continuation() => "continuation",
        Some(_) => "first",
    }
}

impl VllmPDRouter {
    /// Install the optional policy before the router serves requests.
    pub fn configure_prefill_bypass(&self, config: PdPrefillBypassConfig) -> Result<(), String> {
        if let Some(feature) = PrefillBypass::from_config(config)? {
            self.set_prefill_bypass(feature)?;
        }
        Ok(())
    }

    fn set_prefill_bypass(&self, feature: PrefillBypass) -> Result<(), String> {
        self.prefill_bypass
            .set(feature)
            .map_err(|_| "prefill bypass is already configured".to_string())?;
        if self.use_discovery {
            if let Some(state) = &self.pd_router.kv_state {
                let registry = self.service_registry.clone();
                let connector = self.kv_connector;
                let dp_size = self.intra_node_data_parallel_size;
                state.track_discovered_decodes(move || {
                    Self::expand_discovery_candidates(
                        registry.get_instance_snapshots(ServiceType::Decode),
                        ServiceType::Decode,
                        connector,
                        dp_size,
                    )
                    .unwrap_or_default()
                });
            }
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
        };
        let pair = SelectedPair {
            prefill: &prefill,
            decode: &decode,
            attempt: &attempt,
            commit,
        };
        let policy = self.policy_registry.get_decode_policy();
        match self
            .try_prefill_bypass(input, pair, policy.as_ref(), None)
            .await
        {
            Some(BypassResult::Done(response)) => return Ok(response),
            Some(BypassResult::Refused) => {
                return Ok(SPLIT_RETRY
                    .scope(
                        (),
                        self.route_transparent(headers, path, &Method::POST, request),
                    )
                    .await);
            }
            None => {}
        }
        self.process_vllm_two_stage_request(
            request, prefill, decode, path, headers, attempt, None, commit,
        )
        .await
    }

    pub(super) async fn try_grpc_prefill_bypass(
        &self,
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        prepared: &PreparedRequest,
        prompts: &Arc<[Vec<u32>]>,
        pair: SelectedPair<'_>,
    ) -> Option<Response> {
        let policy = self.policy_registry.get_decode_policy();
        match self
            .try_prefill_bypass(
                BeforePrefill {
                    request,
                    path,
                    headers,
                    transport: Transport::Grpc { prepared, prompts },
                },
                pair,
                policy.as_ref(),
                None,
            )
            .await?
        {
            BypassResult::Done(response) => Some(response),
            BypassResult::Refused => {
                let workers = match self.available_grpc_workers() {
                    Ok(workers) => workers,
                    Err(error) => return Some(*error),
                };
                Some(
                    SPLIT_RETRY
                        .scope(
                            (),
                            Box::pin(self.route_grpc_prepared(
                                headers,
                                request.clone(),
                                path,
                                prepared.clone(),
                                workers,
                            )),
                        )
                        .await,
                )
            }
        }
    }

    /// A Program owns the Decode admission across a refused bypass and its split retry.
    /// Check before waiting for a P permit; a direct Decode never uses one.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_program_prefill_bypass(
        &self,
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        completion: &super::ProgramCompletion,
        transport: Transport<'_>,
        prefill_work: impl FnOnce() -> PdAttempt,
    ) -> Option<Response> {
        let feature = self.prefill_bypass.get()?;
        let turn = program_turn(Some(completion));
        // These gates precede our own D reservation. Do not acquire one just to measure load.
        let early_skip = |reason| {
            feature.record_short_suffix(turn, reason, || {
                let load = self
                    .pd_router
                    .pd_load
                    .decode_load(&PdEndpoint::for_worker(decode.as_ref()));
                DecodeReservation::Deferred.idle(load)
            });
            None
        };
        let Some(state) = self.pd_router.kv_state.as_ref() else {
            return early_skip("state_unavailable");
        };
        if state.local_prefill_revision(decode.as_ref()).is_none() {
            return early_skip("source_unavailable");
        }
        let Some(policy) = state.decode_policy.as_deref() else {
            return early_skip("policy_unavailable");
        };
        let attempt = prefill_work();
        let result = self
            .try_prefill_bypass(
                BeforePrefill {
                    request,
                    path,
                    headers,
                    transport,
                },
                SelectedPair {
                    prefill,
                    decode,
                    attempt: &attempt,
                    commit: None,
                },
                policy,
                Some(completion),
            )
            .await;
        match result {
            Some(BypassResult::Done(response)) => Some(attempt.track_response(response)),
            Some(BypassResult::Refused) | None => None,
        }
    }

    async fn try_prefill_bypass(
        &self,
        input: BeforePrefill<'_>,
        pair: SelectedPair<'_>,
        policy: &dyn LoadBalancingPolicy,
        program: Option<&super::ProgramCompletion>,
    ) -> Option<BypassResult> {
        let feature = self.prefill_bypass.get()?;
        let turn = program_turn(program);
        if SPLIT_RETRY.try_with(|_| ()).is_ok() {
            return None; // Already counted the original decision.
        }
        let endpoint = PdEndpoint::for_worker(pair.decode.as_ref());
        let reservation = if pair.commit.is_some() {
            DecodeReservation::Deferred
        } else {
            DecodeReservation::Held
        };
        let skip = |reason| {
            feature.record_short_suffix(turn, reason, || {
                reservation.idle(self.pd_router.pd_load.decode_load(&endpoint))
            });
            None
        };
        let Some(state) = self.pd_router.kv_state.as_deref() else {
            return skip("state_unavailable");
        };
        let BeforePrefill {
            request,
            path,
            headers,
            transport,
        } = input;
        if self.kv_connector != KvConnector::Nixl || self.epd.is_some() {
            return skip("transport_ineligible");
        }
        if !PrefillBypass::eligible_request(path, request) {
            return skip("request_ineligible");
        }
        if self
            .get_nixl_push_identity(pair.prefill.base_url(), pair.prefill.dp_rank())
            .is_some()
        {
            return skip("prefill_push");
        }

        let (estimate, revision) =
            match prepare_estimate(state, pair.decode.as_ref(), policy, input).await {
                Ok(facts) => facts,
                Err(reason) => return skip(reason),
            };
        if !feature.within_limit(estimate) {
            if feature.is_short_suffix()
                && state.local_prefill_revision(pair.decode.as_ref()) != Some(revision)
            {
                return skip("source_changed");
            }
            return skip("cache_shortfall");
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
            .find(|worker| self.use_discovery || Arc::ptr_eq(worker, pair.decode))
        else {
            return skip("target_unavailable");
        };
        let prefill_endpoint = PdEndpoint::for_worker(pair.prefill.as_ref());
        let attempt = pair.attempt;
        let own_prefill_tokens = attempt.prefill_charge();
        // Capture the load used for the decision under the same reservation lock.
        // Publish after releasing it. A failed commit can also skip the closure entirely.
        let mut gated = None;
        let mut busy_guard = None;
        let mut allows = |loads: &Loads, reservation: DecodeReservation| {
            let current = state.local_prefill_revision(worker.as_ref()) == Some(revision);
            let mut allowed = current
                && load_allows(
                    feature,
                    loads,
                    &prefill_endpoint,
                    &endpoint,
                    reservation,
                    estimate,
                    own_prefill_tokens,
                );
            let load = decode_load(loads, &endpoint);
            let idle = reservation.idle(load);
            if !allowed && current && !idle && feature.is_short_suffix()
                && matches!(transport, Transport::Grpc { .. }) && feature.allows(estimate, true, None, None) {
                if let (Some(completion), Some(runtime)) = (program, self.program_runtime.as_ref()) {
                    let own = usize::from(matches!(reservation, DecodeReservation::Held));
                    if let Some(pending) = load.pending_decode_requests.checked_sub(own) {
                        busy_guard = runtime.try_busy_local_prefill(&completion.dispatch().target_id,
                            load.active_decode_requests.saturating_add(pending), estimate.remaining_tokens);
                        allowed = busy_guard.is_some();
                    }
                }
            }
            if feature.is_short_suffix() && !allowed {
                let reason = if !current {
                    "source_changed"
                } else if feature.allows(estimate, true, None, None) {
                    "decode_busy"
                } else {
                    "cache_shortfall"
                };
                gated = Some((reason, idle));
            }
            allowed
        };
        let committed = if let Some(commit) = pair.commit {
            commit_decode(
                &self.pd_router.pd_load,
                attempt,
                commit,
                &worker,
                policy,
                input,
                |loads| allows(loads, DecodeReservation::Deferred),
            )
            .is_some()
        } else {
            attempt.check_reserved_decode(&endpoint, |loads| allows(loads, DecodeReservation::Held))
        };
        if !committed {
            if let Some((reason, idle)) = gated {
                feature.record_short_suffix(turn, reason, || idle);
                return None;
            }
            return skip("reservation_changed");
        }

        let start = Instant::now();
        let busy = busy_guard.is_some();
        let params = match busy_guard.as_ref() {
            Some((_, limit)) => feature.transfer_params_with_limit(estimate.prompt_tokens, *limit),
            None => feature.transfer_params(estimate.prompt_tokens),
        };
        attempt.finish_prefill();
        attempt.begin_decode();
        let dispatch_duration;
        let response = match transport {
            Transport::Http => {
                let url = worker.endpoint_url(path);
                let mut body = request.clone();
                body["kv_transfer_params"] = params;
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
                    .dispatch_decode_observed(
                        worker.url(),
                        prepared.clone(),
                        Uuid::new_v4().to_string(),
                        Some(params),
                        program.map(|p| p.engine_observer()),
                    )
                    .await;
                dispatch_duration = start.elapsed();
                if response
                    .extensions()
                    .get::<tonic::Status>()
                    .is_some_and(grpc_rejected)
                {
                    None
                } else {
                    if response.status().is_success() {
                        record_grpc_decode_stream_failure(
                            grpc_decode_outcome(&response),
                            worker.base_url(),
                        );
                    }
                    Some(own_grpc_decode(response, attempt))
                }
            }
        };
        // Guarded gRPC streams return only after output or an authoritative refusal.
        drop(busy_guard);
        let worker_url = worker.base_url();
        RouterMetrics::record_pd_decode_request(worker_url);
        if let Some(response) = response {
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, dispatch_duration);
            if response.status().is_success() {
                feature.record_short_suffix(turn, "accepted", || !busy);
                record_bypass("accepted");
            } else {
                RouterMetrics::record_pd_decode_error(worker_url);
                feature.record_short_suffix(turn, "failed", || !busy);
                record_bypass("failed");
            }
            Some(BypassResult::Done(response))
        } else {
            attempt.release();
            feature.record_short_suffix(turn, "worker_refused", || !busy);
            record_bypass("refused");
            Some(BypassResult::Refused)
        }
    }
}

impl PrefillBypass {
    fn record_short_suffix(
        &self,
        turn: &'static str,
        reason: &'static str,
        idle: impl FnOnce() -> bool,
    ) {
        if self.is_short_suffix() {
            metrics::counter!("vllm_router_pd_short_suffix_decisions_total",
                "turn" => turn, "reason" => reason, "decode_load" => if idle() { "idle" } else { "busy" })
                .increment(1);
        }
    }
}

fn record_bypass(result: &'static str) {
    metrics::counter!("vllm_router_pd_prefill_bypass_total", "result" => result).increment(1);
}

#[derive(Clone, Copy)]
enum DecodeReservation {
    Deferred,
    Held,
}

impl DecodeReservation {
    fn idle(self, load: PdLoadSample) -> bool {
        // Exclude this attempt's pending slot if it already owns one.
        let own_pending = usize::from(matches!(self, Self::Held));
        load.active_decode_requests == 0 && load.pending_decode_requests == own_pending
    }
}

fn decode_load(loads: &Loads, decode: &PdEndpoint) -> PdLoadSample {
    loads
        .get(&(Stage::Decode, decode.clone()))
        .copied()
        .unwrap_or_default()
}

fn load_allows(
    feature: &PrefillBypass,
    loads: &Loads,
    prefill: &PdEndpoint,
    decode: &PdEndpoint,
    reservation: DecodeReservation,
    estimate: PrefillEstimate,
    (own_requests, own_prefill_tokens): (usize, Option<u64>),
) -> bool {
    let decode_idle = reservation.idle(decode_load(loads, decode));
    let prefill_load = feature
        .needs_prefill_load()
        .then(|| loads.get(&(Stage::Prefill, prefill.clone())))
        .flatten();
    let prefill_load = prefill_load.copied().unwrap_or_default();
    let other_prefills = prefill_load.prefill_requests.checked_sub(own_requests);
    // A missing charge for this request does not obscure known work from others.
    let other_prefill_tokens = (prefill_load.unknown_prefill_requests
        == usize::from(own_requests != 0 && own_prefill_tokens.is_none()))
    .then(|| {
        prefill_load
            .active_prefill_tokens
            .checked_sub(own_prefill_tokens.unwrap_or(0))
    })
    .flatten();
    feature.allows(estimate, decode_idle, other_prefills, other_prefill_tokens)
}

async fn prepare_estimate(
    state: &PdKvState,
    worker: &dyn Worker,
    policy: &dyn LoadBalancingPolicy,
    input: BeforePrefill<'_>,
) -> Result<(PrefillEstimate, u64), &'static str> {
    let BeforePrefill {
        request,
        path,
        headers,
        transport,
    } = input;
    let prompts = transport.prompts();
    let worker_revision = state
        .local_prefill_revision(worker)
        .ok_or("source_unavailable")?;
    let policy = kv_aware_ops(policy).ok_or("policy_unavailable")?;
    let bases = vec![worker.base_url().to_owned()];
    let verified = state.credit_by_base(&bases, request).await;
    if verified.get(worker.base_url()) != Some(&true) {
        return Err("model_unverified");
    }
    let inputs = state.tokenize(bases, request, path, headers, prompts).await;
    let prompts = &inputs
        .get(worker.base_url())
        .and_then(|entry| entry.as_ref().ok())
        .ok_or("prompt_unavailable")?
        .prompts;
    let [prompt] = prompts.as_ref() else {
        return Err("prompt_unavailable");
    };
    let estimates =
        policy.estimate_decode_work(&[(worker, prompts, true)], &mut PromptHashes::new());
    let remaining_tokens = estimates
        .first()
        .and_then(|e| e.additional_tokens)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("estimate_unverified")?;
    Ok((
        PrefillEstimate {
            prompt_tokens: prompt.len(),
            remaining_tokens,
        },
        worker_revision,
    ))
}

fn commit_decode(
    load: &PdLoadManager,
    attempt: &PdAttempt,
    commit: &DecodeCommitInput,
    worker: &Arc<dyn Worker>,
    policy: &dyn LoadBalancingPolicy,
    input: BeforePrefill<'_>,
    allows: impl FnOnce(&Loads) -> bool,
) -> Option<()> {
    // Only the rank whose local KV was checked can take this commitment.
    let context = PdRequestContext {
        worker_pairs: None,
        prefill_inputs: None,
        model_id: commit.model_id.as_deref(),
        legacy_policy_input: None,
        prefill_cache: None,
        decode_cache: None,
        headers: None,
        affinity_key: commit.affinity_key.clone(),
        lora_name: input.request.get(NAMED_LORA_FIELD).and_then(Value::as_str),
        cache_salt: commit.cache_salt.as_deref(),
        prefill_pricing: None,
        decode_pricing: None,
        route: input.path,
        probe: false,
    };
    let decision = load.commit_decode(attempt, |loads| {
        if !allows(loads) {
            return None;
        }
        select_decode_stage(loads, std::slice::from_ref(worker), policy, &context)
    })?;
    RouterMetrics::record_pd_decode_commit("same");
    if let Some(affinity) = decision.affinity_outcome {
        RouterMetrics::record_pd_affinity_decision("decode", affinity);
    }
    attempt.attach_decode_worker(worker.clone());
    Some(())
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
    use crate::routers::http::pd_types::{PdSelection, StageDecision};

    #[tokio::test]
    async fn split_retry_marker_is_local_to_its_future() {
        let (entered, in_retry) = tokio::sync::oneshot::channel();
        tokio::join!(
            SPLIT_RETRY.scope((), async {
                assert!(SPLIT_RETRY.try_with(|_| ()).is_ok());
                entered.send(()).unwrap();
                tokio::task::yield_now().await;
                assert!(SPLIT_RETRY.try_with(|_| ()).is_ok());
            }),
            async {
                in_retry.await.unwrap();
                assert!(SPLIT_RETRY.try_with(|_| ()).is_err());
            },
        );
        assert!(SPLIT_RETRY.try_with(|_| ()).is_err());
    }

    #[test]
    fn bypass_rejects_other_pending_and_active_decode_requests() {
        let endpoint = PdEndpoint {
            http_url: "http://worker".into(),
            dp_rank: None,
        };
        let decision = StageDecision {
            fallback_reason: None,
            credited_prefix_tokens: None,
            worker_index: 0,
            endpoint: endpoint.clone(),
            score: None,
            new_prefill_tokens: Some(8),
            affinity_outcome: None,
            affinity: None,
        };
        let select = || {
            Some(PdSelection {
                prefill: decision.clone(),
                decode: decision.clone(),
            })
        };
        let bypass = PrefillBypass::from_config(PdPrefillBypassConfig {
            enabled: true,
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        let estimate = PrefillEstimate {
            prompt_tokens: 8,
            remaining_tokens: 1,
        };

        for reservation in [DecodeReservation::Deferred, DecodeReservation::Held] {
            let ledger = PdLoadManager::default();
            let (_, attempt) = ledger
                .admit_with(|_| select(), matches!(reservation, DecodeReservation::Held))
                .unwrap();
            let allowed = || {
                let own_tokens = attempt.prefill_charge();
                let check = |loads: &Loads| {
                    load_allows(
                        &bypass,
                        loads,
                        &endpoint,
                        &endpoint,
                        reservation,
                        estimate,
                        own_tokens,
                    )
                };
                match reservation {
                    DecodeReservation::Deferred => {
                        // Inspect the commit snapshot without adding a reservation.
                        let mut allowed = false;
                        ledger.commit_decode(&attempt, |loads| {
                            allowed = check(loads);
                            None
                        });
                        allowed
                    }
                    DecodeReservation::Held => attempt.check_reserved_decode(&endpoint, check),
                }
            };
            assert!(allowed());
            let (_, other) = ledger.admit(|_| select()).unwrap();
            assert!(!allowed(), "another pending Decode must block bypass");
            other.begin_decode();
            assert!(!allowed(), "another active Decode must block bypass");
            other.release();
            assert!(allowed());
        }
    }

    #[test]
    fn token_ratio_uses_only_known_work_from_other_prefills() {
        let endpoint = PdEndpoint {
            http_url: "http://worker".into(),
            dp_rank: None,
        };
        let ledger = PdLoadManager::default();
        let admit = |new_prefill_tokens| {
            let decision = StageDecision {
                endpoint: endpoint.clone(),
                new_prefill_tokens,
                worker_index: 0,
                fallback_reason: None,
                credited_prefix_tokens: None,
                score: None,
                affinity_outcome: None,
                affinity: None,
            };
            ledger
                .admit_with(
                    |_| {
                        Some(PdSelection {
                            prefill: decision.clone(),
                            decode: decision,
                        })
                    },
                    false,
                )
                .unwrap()
                .1
        };
        let bypass = PrefillBypass::from_config(PdPrefillBypassConfig {
            enabled: true,
            policy: super::super::PdPrefillBypassPolicy::BusyPrefill,
            p_busy_token_ratio: Some(0.8),
            p_token_capacity: Some(10),
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        let allowed = |attempt: &PdAttempt| {
            let own_tokens = attempt.prefill_charge();
            let mut allowed = false;
            ledger.commit_decode(attempt, |loads| {
                allowed = load_allows(
                    &bypass,
                    loads,
                    &endpoint,
                    &endpoint,
                    DecodeReservation::Deferred,
                    PrefillEstimate {
                        prompt_tokens: 10,
                        remaining_tokens: 8,
                    },
                    own_tokens,
                );
                None
            });
            allowed
        };

        let attempt = admit(Some(9));
        let short = admit(Some(2));
        assert!(!allowed(&attempt));
        short.release();

        let long = admit(Some(8));
        assert!(allowed(&attempt));
        let unknown = admit(None);
        assert!(!allowed(&attempt));

        attempt.release();
        assert!(allowed(&unknown));
        long.release();
        assert!(!allowed(&unknown));
    }
}
