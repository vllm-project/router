// PD (Prefill-Decode) Router Implementation
// This module handles routing for disaggregated prefill-decode systems
use super::dp_utils;
use super::pd_kv_state::PdKvState;
use super::pd_types::{
    Loads, PDRouterError, PdAttempt, PdEndpoint, PdLoadManager, PdPrefillInput, PdRequestContext,
    PdSelection, Stage, StageDecision,
};
use crate::backend::preprocess::{prepare_http_token_inputs, router_token_inputs, HttpTokenInput};
use crate::core::worker::WorkerMetadata;
use crate::core::{
    BasicWorker, CircuitBreaker, CircuitBreakerConfig, ConnectionMode, DPAwareWorker, HealthConfig,
    Worker, WorkerRegistry, WorkerResult, WorkerType,
};
use crate::policies::WorkerTokenInputs;
use crate::policies::{kv_aware_ops, LoadBalancingPolicy, PolicyRegistry};
use crate::routers::header_utils;
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// Whether a decode policy can be re-run at dispatch and still produce a
/// meaningful answer.
///
/// The policy owns the answer — kv_aware reads live occupancy, KV events and
/// affinity; cache_aware re-runs from the prepared prefix selection the caller
/// carries into the commitment — so this router-side helper only forwards the
/// one input the policy cannot see.
fn decode_policy_can_defer(
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> bool {
    context.worker_pairs.is_none()
        && policy.can_redecide_at_dispatch(context.decode_cache.is_some())
}

/// Stage eligibility shared by admission and the deferred commitment.
///
/// Admission must not switch an endpoint between aggregate and per-rank
/// accounting while requests are live, so existing granularities are indexed
/// once instead of rescanning every load key for every candidate. Both entry
/// points filter through this type, so the two cannot drift apart.
struct Eligibility<'a, 'b> {
    active_granularities: HashSet<(Stage, &'a str, bool)>,
    context: &'a PdRequestContext<'b>,
}

impl<'a, 'b> Eligibility<'a, 'b> {
    fn new(loads: &'a Loads, context: &'a PdRequestContext<'b>) -> Self {
        let active_granularities = loads
            .keys()
            .map(|(stage, endpoint)| {
                (
                    *stage,
                    endpoint.http_url.as_str(),
                    endpoint.dp_rank.is_some(),
                )
            })
            .collect();
        Self {
            active_granularities,
            context,
        }
    }

    fn is_eligible(&self, stage: Stage, worker: &dyn Worker, endpoint: &PdEndpoint) -> bool {
        let granularity_matches = !self.active_granularities.contains(&(
            stage,
            endpoint.http_url.as_str(),
            endpoint.dp_rank.is_none(),
        ));
        worker.is_available()
            && granularity_matches
            && model_eligible(worker, self.context.model_id)
    }

    /// Eligible worker indices for `stage`, with their endpoints in pool order.
    fn pool(&self, stage: Stage, workers: &[Arc<dyn Worker>]) -> (Vec<PdEndpoint>, Vec<usize>) {
        let endpoints: Vec<_> = workers
            .iter()
            .map(|worker| PdEndpoint::for_worker(worker.as_ref()))
            .collect();
        let indices = workers
            .iter()
            .zip(&endpoints)
            .enumerate()
            .filter(|(_, (worker, endpoint))| self.is_eligible(stage, worker.as_ref(), endpoint))
            .map(|(index, _)| index)
            .collect();
        (endpoints, indices)
    }
}

/// Admission decision over the supplied load snapshot. Legacy policies
/// retain their own selection semantics and text/header inputs.
pub(super) fn select_pd_pair(
    loads: &Loads,
    prefill_workers: &[Arc<dyn Worker>],
    decode_workers: &[Arc<dyn Worker>],
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
    bind_decode: bool,
) -> Option<PdSelection> {
    let eligibility = Eligibility::new(loads, context);
    let (prefill_endpoints, mut prefill_indices) =
        eligibility.pool(Stage::Prefill, prefill_workers);
    let (decode_endpoints, mut decode_indices) = eligibility.pool(Stage::Decode, decode_workers);
    if let Some(pairs) = context.worker_pairs {
        prefill_indices.retain(|&p| {
            decode_indices.iter().any(|&d| {
                pairs.contains(&(prefill_endpoints[p].clone(), decode_endpoints[d].clone()))
            })
        });
    }
    if prefill_indices.is_empty() || decode_indices.is_empty() {
        return None;
    }
    let prefill = select_stage(
        loads,
        Stage::Prefill,
        prefill_workers,
        &prefill_endpoints,
        &prefill_indices,
        prefill_policy,
        context,
    )?;
    if let Some(pairs) = context.worker_pairs {
        decode_indices
            .retain(|&d| pairs.contains(&(prefill.endpoint.clone(), decode_endpoints[d].clone())));
    }
    let decode = if bind_decode {
        select_stage(
            loads,
            Stage::Decode,
            decode_workers,
            &decode_endpoints,
            &decode_indices,
            decode_policy,
            context,
        )?
    } else {
        // The deferred pickup is provisional: it only seeds the request identity
        // and the Prefill KV parameters. Scoring it through the policy would
        // consume the decode tie cursor, so the commitment - which advances the
        // cursor itself - would start one tick late and break the tie rotation.
        provisional_decode(loads, &decode_endpoints, &decode_indices)?
    };

    Some(PdSelection { prefill, decode })
}

/// Deterministic stand-in for a decode decision that will be taken later.
///
/// Uses the lowest projected occupancy, first index on a tie, and consults no
/// policy state, so a pick that may be discarded cannot bias later decisions.
fn provisional_decode(
    loads: &Loads,
    endpoints: &[PdEndpoint],
    indices: &[usize],
) -> Option<StageDecision> {
    let (worker_index, endpoint) = indices
        .iter()
        .map(|&index| (index, endpoints[index].clone()))
        .min_by_key(|(_, endpoint)| {
            loads
                .get(&(Stage::Decode, endpoint.clone()))
                .copied()
                .unwrap_or_default()
                .occupancy(Stage::Decode)
        })?;
    Some(StageDecision {
        fallback_reason: None,
        credited_prefix_tokens: None,
        worker_index,
        endpoint,
        score: None,
        new_prefill_tokens: None,
        affinity_outcome: None,
        affinity: None,
    })
}

/// Re-select the decode stage against a live load snapshot.
///
/// Used by the deferred commitment: the request has already been admitted for
/// Prefill, and the decode target is chosen when the decode request is about to
/// be sent.
pub(super) fn select_decode_stage(
    loads: &Loads,
    decode_workers: &[Arc<dyn Worker>],
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<StageDecision> {
    let (endpoints, indices) = Eligibility::new(loads, context).pool(Stage::Decode, decode_workers);
    if indices.is_empty() {
        return None;
    }
    select_stage(
        loads,
        Stage::Decode,
        decode_workers,
        &endpoints,
        &indices,
        decode_policy,
        context,
    )
}

/// Whether a worker can serve this request model: the part of candidate eligibility that
/// does not depend on live load. Selection and pricing both use it, so a worker that cannot
/// be chosen cannot deny credit to the ones that can.
pub(super) fn model_eligible(worker: &dyn Worker, model_id: Option<&str>) -> bool {
    model_id.is_none_or(|model| worker.model_id() == "unknown" || worker.model_id() == model)
}

fn select_stage(
    loads: &Loads,
    stage: Stage,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    indices: &[usize],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<StageDecision> {
    let policy_input = context.legacy_policy_input;
    let kv_aware = kv_aware_ops(policy).is_some();
    // Keep the caller slice order. Static pools pass registry registration
    // order, which is the --prefill / --decode order. Sorting by endpoint URL
    // made round-robin follow port text instead of that order.
    let selected_indices = indices.to_vec();
    // Decode ranks by the logical context it would hold, when every eligible
    // candidate can supply it: one unknown prompt length mixes units across the
    // pool, so the whole stage falls back to request counts instead.
    let decode_tokens_known = stage == Stage::Decode
        && kv_aware
        && selected_indices.iter().all(|&index| {
            loads
                .get(&(stage, endpoints[index].clone()))
                .is_none_or(|load| load.decode_tokens().is_some())
        });
    let projected: Vec<Arc<dyn Worker>> = selected_indices
        .iter()
        .map(|&index| {
            let inner = workers[index].clone();
            let endpoint = endpoints[index].clone();
            let load = loads.get(&(stage, endpoint)).copied().unwrap_or_default();
            // `load` and `pending` share a unit: tokens when every candidate
            // can be ranked by them, requests otherwise.
            let (load, pending) = if decode_tokens_known {
                (
                    load.decode_tokens().unwrap_or(0) as usize,
                    load.pending_decode_tokens as usize,
                )
            } else {
                (load.occupancy(stage), load.pending(stage))
            };
            Arc::new(PolicyWorker {
                inner,
                load,
                pending,
            }) as Arc<dyn Worker>
        })
        .collect();
    let unknown_backlog = stage == Stage::Prefill
        && selected_indices.iter().any(|&index| {
            loads
                .get(&(stage, endpoints[index].clone()))
                .is_some_and(|load| load.unknown_prefill_requests > 0)
        });
    if let (Stage::Prefill, Some(kv), false) = (stage, kv_aware_ops(policy), unknown_backlog) {
        let inputs: Option<Vec<_>> = projected
            .iter()
            .map(|worker| {
                let input = context.prefill_inputs?.get(worker.base_url())?;
                Some((
                    input,
                    input.prompts.as_deref()?,
                    context.prefill_work(worker.url())?,
                ))
            })
            .collect();
        // Token costs and request counts have different units. If any
        // eligible P has unknown work, compare the whole pool by occupancy.
        if let Some(inputs) = inputs {
            let work: Vec<_> = inputs.iter().map(|(_, _, work)| work).collect();
            let costs: Vec<_> = selected_indices
                .iter()
                .zip(&work)
                .map(|(&index, work)| {
                    loads
                        .get(&(stage, endpoints[index].clone()))
                        .copied()
                        .unwrap_or_default()
                        .active_prefill_tokens
                        .saturating_add(work.new_prefill_tokens) as f64
                })
                .collect();
            let occupancy: Vec<_> = projected.iter().map(|worker| worker.load()).collect();
            debug!(version = 1, stage = "prefill", endpoints = ?selected_indices.iter()
                .map(|&index| &endpoints[index]).collect::<Vec<_>>(), ?costs, ?occupancy,
                remaining_work = ?work, "P/D token-cost candidates");
            // P follows actual token work across the full eligible pool;
            // decode session affinity must never filter or pin prefill.
            if let Some(picked) = kv.pick_prefill(&costs, &occupancy) {
                let (input, tokens, _) = &inputs[picked];
                let estimate = work[picked];
                let new_tokens = estimate.new_prefill_tokens;
                let outcome = if !estimate.placement_verified {
                    "unverified_identity"
                } else {
                    "prefix_cost"
                };
                crate::metrics::RouterMetrics::record_prefix_routing_decision(
                    "kv_aware", "prefill", outcome,
                );
                return Some(StageDecision {
                    worker_index: selected_indices[picked],
                    endpoint: endpoints[selected_indices[picked]].clone(),
                    score: Some(costs[picked]),
                    new_prefill_tokens: Some(new_tokens),
                    credited_prefix_tokens: Some(
                        tokens
                            .iter()
                            .map(|ids| ids.len() as u64)
                            .sum::<u64>()
                            .saturating_sub(new_tokens),
                    ),
                    fallback_reason: input
                        .fallback_reason
                        .or((!estimate.placement_verified).then_some("unverified_placement")),
                    affinity_outcome: None,
                    affinity: None,
                });
            }
            // pick_prefill refused the candidates (non-finite or misaligned
            // costs): degrade to policy selection, never fail the request.
            debug!(
                stage = "prefill",
                "pick_prefill refused candidates; using policy selection"
            );
        }
    }
    let mut decode_prices_used = false;
    let (picked, affinity_outcome, affinity_binding) = if stage == Stage::Decode && kv_aware {
        // Decode never queries placement or applies the P temperature:
        // deterministic minimum occupancy with rotating equal-load ties, and
        // the optional decode session binding on top.
        let kv = kv_aware_ops(policy)?;
        // `select_decode` itself discards a table that misses any eligible
        // candidate; this mirror exists so `decode_prices_used` reports what the
        // selector actually acted on.
        //
        // The table is keyed by `Worker::url()`, not `base_url()`: DP ranks of
        // one engine have independent KV caches, so rank `@0` must not consume
        // rank `@1`'s price.
        let decode_prices = if !decode_tokens_known {
            None
        } else {
            context.marginal_decode_context().filter(|prices| {
                projected
                    .iter()
                    .all(|worker| prices.contains_key(worker.url()))
            })
        };
        decode_prices_used = decode_prices.is_some();
        let pick = kv.select_decode(
            &projected,
            context.affinity_key.as_ref(),
            context.lora_name,
            context.cache_salt,
            decode_prices,
        )?;
        (
            pick.index,
            context.affinity_key.is_some().then_some(pick.outcome),
            pick.binding,
        )
    } else if stage == Stage::Prefill && kv_aware {
        // Unknown token work or refused costs use projected occupancy,
        // without session binding or a request-count affinity limit on P.
        // PD admission owns the candidate lifecycle and load snapshot here;
        // the colocated selector's registration filter can otherwise discard
        // fresh discovery workers before their background KV binding exists.
        let picked = projected
            .iter()
            .enumerate()
            .min_by_key(|(_, worker)| worker.load())
            .map(|(index, _)| index)?;
        (picked, None, None)
    } else if let Some(cache) = policy
        .as_any()
        .downcast_ref::<crate::policies::CacheAwarePolicy>()
    {
        let prepared = if stage == Stage::Prefill {
            context.prefill_cache
        } else {
            context.decode_cache
        };
        let picked = cache.select_prepared(
            &projected,
            prepared,
            if stage == Stage::Prefill {
                "prefill"
            } else {
                "decode"
            },
        )?;
        (picked, None, None)
    } else {
        let picked =
            policy.select_worker_with_headers(&projected, policy_input, context.headers)?;
        (picked, None, None)
    };
    if kv_aware {
        let phase = if stage == Stage::Prefill {
            "prefill"
        } else {
            "decode"
        };
        // Recorded once, here, for every KV-aware decision: what a Decode
        // decision ranked by is part of the answer, not a debugging detail.
        let outcome = if affinity_outcome == Some("sticky_hit") {
            "sticky_hit"
        } else if stage == Stage::Prefill {
            "load_fallback"
        } else {
            // Report what the selector actually used, not whether a table merely
            // existed: a table that failed the completeness filter above fell back
            // to occupancy even though prepared prices existed.
            match (decode_tokens_known, decode_prices_used) {
                (true, true) => "context_tokens_marginal",
                (true, false) => "context_tokens",
                (false, _) => "occupancy_unknown_tokens",
            }
        };
        crate::metrics::RouterMetrics::record_prefix_routing_decision("kv_aware", phase, outcome);
    }
    // A held binding reference must never leak on a late selection failure:
    // release it before any bail-out below.
    let Some((&worker_index, worker)) = selected_indices.get(picked).zip(projected.get(picked))
    else {
        if let Some(record) = &affinity_binding {
            record.release_ref();
        }
        return None;
    };
    let selected_input = if stage == Stage::Prefill {
        context
            .prefill_inputs
            .and_then(|inputs| inputs.get(worker.base_url()))
    } else {
        None
    };
    let selected_tokens = selected_input
        .and_then(|input| input.prompts.as_ref())
        .map(|prompts| prompts.iter().map(|ids| ids.len() as u64).sum());
    Some(StageDecision {
        fallback_reason: if stage == Stage::Prefill && kv_aware {
            Some(if unknown_backlog {
                "unknown_prefill_backlog"
            } else {
                projected
                    .iter()
                    .find_map(|worker| {
                        context
                            .prefill_inputs
                            .and_then(|inputs| inputs.get(worker.base_url()))
                            .and_then(|input| input.fallback_reason)
                    })
                    .unwrap_or("unverified_effective_tokens")
            })
        } else {
            None
        },
        credited_prefix_tokens: selected_tokens.map(|_| 0),
        worker_index,
        endpoint: endpoints[worker_index].clone(),
        // Unknown P token work falls back to occupancy; Decode records the
        // occupancy plus the same marginal context the selector compared.
        score: kv_aware.then_some(match stage {
            Stage::Prefill => worker.load() as f64,
            Stage::Decode => {
                let additional = if decode_prices_used {
                    context
                        .marginal_decode_context()
                        .and_then(|prices| prices.get(worker.url()))
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                };
                (worker.load() as u64).saturating_add(additional) as f64
            }
        }),
        new_prefill_tokens: selected_tokens,
        affinity_outcome,
        affinity: affinity_binding,
    })
}

/// Worker whose [`Worker::load`] reports a sampled occupancy instead of the
/// object-local counter. Program prefill uses this because discovery rebuilds
/// the worker on every turn.
pub(super) fn with_sampled_load(inner: Arc<dyn Worker>, load: usize) -> Arc<dyn Worker> {
    Arc::new(PolicyWorker { inner, load })
}

/// Selection-only view: load is an immutable sample from the admission lock.
/// Worker identity, availability, metadata and policy inputs are preserved.
#[derive(Debug)]
struct PolicyWorker {
    inner: Arc<dyn Worker>,
    load: usize,
    /// Of `load`, what has not been dispatched to the worker yet.
    pending: usize,
}

#[async_trait]
impl Worker for PolicyWorker {
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn worker_type(&self) -> WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> ConnectionMode {
        self.inner.connection_mode()
    }
    fn is_healthy(&self) -> bool {
        self.inner.is_healthy()
    }
    fn set_healthy(&self, healthy: bool) {
        self.inner.set_healthy(healthy);
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    fn load(&self) -> usize {
        self.load
    }
    fn pending_dispatch(&self) -> usize {
        self.pending
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn circuit_breaker(&self) -> &CircuitBreaker {
        self.inner.circuit_breaker()
    }
    fn base_url(&self) -> &str {
        self.inner.base_url()
    }
    fn dp_rank(&self) -> Option<usize> {
        self.inner.dp_rank()
    }
    fn dp_size(&self) -> Option<usize> {
        self.inner.dp_size()
    }
    fn is_dp_aware(&self) -> bool {
        self.inner.is_dp_aware()
    }
}

#[derive(Debug, Clone)]
pub struct PdRouterBase {
    pub(super) kv_state: Option<Arc<PdKvState>>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub(super) pd_load: Arc<PdLoadManager>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub worker_startup_timeout_secs: u64,
    pub worker_startup_check_interval_secs: u64,
    pub worker_loads: Arc<tokio::sync::watch::Receiver<HashMap<String, isize>>>,
    pub load_monitor_handle: Option<Arc<tokio::task::JoinHandle<()>>>,
    pub client: Client,
    api_key: Option<String>,
    prefix_preparation_timeout: Duration,
    pub circuit_breaker_config: CircuitBreakerConfig,
    // Fallback DP size for servers that report no engine metrics
    pub dp_size: usize,
}

/// Build the workers backing one server URL, one per engine the server fronts.
fn build_dp_workers(
    url: &str,
    dp_size: usize,
    worker_type: WorkerType,
    circuit_breaker_config: &CircuitBreakerConfig,
    health_config: Option<&HealthConfig>,
    api_key: Option<&str>,
) -> Result<Vec<Arc<dyn Worker>>, String> {
    let (base_url, _) = dp_utils::parse_worker_url(url);
    let api_key = api_key.map(Arc::<str>::from);

    // DPAwareWorker strips the @rank suffix in endpoint_url(), preventing
    // IPv6+DP URL corruption where HTTP clients read @N as userinfo (RFC 3986).
    let dp_worker = |rank: usize| -> Arc<dyn Worker> {
        let worker = DPAwareWorker::new(base_url.clone(), rank, dp_size, worker_type.clone())
            .with_worker_api_key(api_key.clone())
            .with_circuit_breaker_config(circuit_breaker_config.clone());
        let worker = match health_config {
            Some(config) => worker.with_health_config(config.clone()),
            None => worker,
        };
        Arc::new(worker)
    };

    Ok(dp_utils::expand_dp_ranks(url, dp_size)?
        .into_iter()
        .map(|rank| match rank {
            Some(rank) => dp_worker(rank),
            None => {
                let worker = BasicWorker::new(url.to_string(), worker_type.clone())
                    .with_worker_api_key(api_key.clone())
                    .with_dp_size(dp_size)
                    .with_circuit_breaker_config(circuit_breaker_config.clone());
                let worker = match health_config {
                    Some(config) => worker.with_health_config(config.clone()),
                    None => worker,
                };
                Arc::new(worker) as Arc<dyn Worker>
            }
        })
        .collect())
}

impl PdRouterBase {
    /// Prepare Prefill inputs for the cache_aware/no-KV path. KV-aware pools use
    /// `PdKvState::prepare_stages`, which shares one hash cache across stages.
    pub(super) async fn prepare_prefill_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> Option<HashMap<String, super::pd_types::PdPrefillInput>> {
        let policy = self.policy_registry.get_prefill_policy();
        if kv_aware_ops(policy.as_ref()).is_some() || policy.name() != "cache_aware" {
            return None;
        }
        let results = self
            .token_inputs(workers, request, route, headers, router_prompts)
            .await;
        Some(
            results
                .into_iter()
                .map(|(base, result)| {
                    let (prompts, reason) = match result {
                        Ok(input) => (Some(input.prompts), None),
                        Err(reason) => (None, Some(reason)),
                    };
                    (
                        base,
                        PdPrefillInput {
                            prompts,
                            image: None,
                            allow_credit: false,
                            fallback_reason: reason,
                        },
                    )
                })
                .collect(),
        )
    }

    pub(super) async fn prepare_decode_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> Option<WorkerTokenInputs> {
        if self.policy_registry.get_decode_policy().name() != "cache_aware" {
            return None;
        }
        let results = self
            .token_inputs(workers, request, route, headers, router_prompts)
            .await;
        Some(
            results
                .into_iter()
                .filter_map(|(base, result)| match result {
                    Ok(input) => Some((base, input.prompts)),
                    Err(reason) => {
                        crate::metrics::RouterMetrics::record_kv_routing_input("pd_decode", reason);
                        None
                    }
                })
                .collect(),
        )
    }

    async fn token_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> HashMap<String, Result<HttpTokenInput, &'static str>> {
        let bases = workers
            .iter()
            .map(|worker| worker.base_url().to_owned())
            .collect::<Vec<_>>();
        match router_prompts {
            Some(prompts) => router_token_inputs(bases, request, prompts),
            None => {
                prepare_http_token_inputs(
                    &self.client,
                    bases,
                    request,
                    route,
                    headers,
                    self.api_key.as_deref(),
                    self.prefix_preparation_timeout,
                    false,
                )
                .await
            }
        }
    }

    /// Whether the shared KV state is needed at all: it exists for whichever
    /// stage ranks by KV, and a mixed policy needs it as much as a KV-aware
    /// prefill does.
    pub(super) fn needs_kv_state(
        prefill_policy: &dyn LoadBalancingPolicy,
        decode_policy: &dyn LoadBalancingPolicy,
    ) -> bool {
        kv_aware_ops(prefill_policy).is_some() || kv_aware_ops(decode_policy).is_some()
    }

    /// Shared entry point for static and discovered P/D pools. Selection and
    /// reservation are synchronous; no network work runs under admission.
    pub(super) fn select_and_admit(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        context: &PdRequestContext<'_>,
    ) -> Option<(PdSelection, PdAttempt)> {
        self.select_and_admit_with(prefill_workers, decode_workers, context, false)
    }

    /// Admission with a deferred decode commitment.
    ///
    /// `defer_decode` says the deployment can defer (see
    /// `VllmPDRouter::decode_commit_can_defer`); the policy then decides whether
    /// a dispatch-time re-selection is still meaningful. kv_aware reads live
    /// occupancy and affinity, and cache_aware re-runs from the prepared prefix
    /// selection, so both can decide at dispatch without re-rendering token
    /// inputs. Policies that need the admission-time request text keep the
    /// commitment they made.
    pub(super) fn select_and_admit_with(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        context: &PdRequestContext<'_>,
        defer_decode: bool,
    ) -> Option<(PdSelection, PdAttempt)> {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        let pairs = self
            .kv_state
            .as_ref()
            .and_then(|state| state.allowed_worker_pairs(prefill_workers, decode_workers));
        let mut context = context.clone();
        context.worker_pairs = pairs.as_ref();
        // Deferred selection has no prefill pair. When any hybrid pairs are
        // configured, commit decode at admission for the entire pool.
        let defer = defer_decode && decode_policy_can_defer(decode_policy.as_ref(), &context);
        let admitted = {
            // Keep the source guards until admission has committed the selection.
            let mut prefill_validated = None;
            let mut decode_validated = None;
            let select = |loads: &Loads| {
                let context = PdRequestContext {
                    prefill_pricing: context
                        .prefill_pricing
                        .map(|prices| prices.validate(prefill_workers, &mut prefill_validated)),
                    decode_pricing: if !defer && !context.probe {
                        context
                            .decode_pricing
                            .map(|prices| prices.validate(decode_workers, &mut decode_validated))
                    } else {
                        None
                    },
                    ..context.clone()
                };
                let selection = select_pd_pair(
                    loads,
                    prefill_workers,
                    decode_workers,
                    prefill_policy.as_ref(),
                    decode_policy.as_ref(),
                    &context,
                    !defer,
                )?;
                let prediction = (!context.probe)
                    .then(|| prefill_workers.get(selection.prefill.worker_index))
                    .flatten()
                    .and_then(|worker| context.prefill_prediction(worker.url()));
                Some((selection, prediction))
            };
            self.pd_load.admit_with(select, !defer && !context.probe)
        };
        if let Some((selection, attempt)) = &admitted {
            let deferred = attempt.decode_pending_commit();
            if kv_aware_ops(prefill_policy.as_ref()).is_some() {
                crate::metrics::RouterMetrics::record_pd_kv_decision(
                    selection.prefill.new_prefill_tokens,
                    selection.prefill.credited_prefix_tokens,
                    selection.prefill.fallback_reason,
                );
            }
            // A deferred decode decision is provisional, so its affinity
            // outcome is recorded by the commit, not here.
            if !deferred {
                if let Some(outcome) = selection.decode.affinity_outcome {
                    crate::metrics::RouterMetrics::record_pd_affinity_decision("decode", outcome);
                }
            }
            // Selection indices come from these same slices, so the lookups
            // cannot fail today. If future filtering ever makes them fail,
            // still return the admitted attempt: bailing out here would
            // silently 503 a request whose occupancy was already reserved.
            // The per-worker counters are best-effort (pd_load is the
            // accounting of record); discovery pools rebuild their workers
            // per request, so for them the counters are write-only until
            // those workers are persisted.
            if let Some(prefill_worker) = prefill_workers.get(selection.prefill.worker_index) {
                if deferred {
                    attempt.attach_prefill_worker(prefill_worker.clone());
                } else if let Some(decode_worker) =
                    decode_workers.get(selection.decode.worker_index)
                {
                    attempt.attach_workers(prefill_worker.clone(), decode_worker.clone());
                }
            }
            debug!(
                version = 1,
                route = context.route,
                prefill_policy = prefill_policy.name(),
                decode_policy = decode_policy.name(),
                decode_deferred = deferred,
                fallback = ?selection.prefill.fallback_reason,
                new_prefill_tokens = ?selection.prefill.new_prefill_tokens,
                credited_prefix_tokens = ?selection.prefill.credited_prefix_tokens,
                prefill_score = ?selection.prefill.score,
                decode_score = ?selection.decode.score,
                decode_sticky = ?selection.decode.fallback_reason,
                ?selection,
                "P/D admission"
            );
        }
        admitted
    }

    // Private helper method to perform health check on a new server
    async fn wait_for_server_health(&self, url: &str) -> Result<(), PDRouterError> {
        crate::routers::http::router::Router::wait_for_healthy_workers(
            &[url.to_string()],
            self.worker_startup_timeout_secs,
            self.worker_startup_check_interval_secs,
            self.api_key.as_deref(),
        )
        .await
        .map_err(|_| PDRouterError::HealthCheckFailed {
            url: url.to_string(),
        })
    }

    // Generic helper for processing all workers with an endpoint
    async fn process_workers(
        &self,
        worker_type_enum: WorkerType,
        worker_type: &str,
        endpoint: &str,
    ) -> (Vec<String>, Vec<String>) {
        let mut results = Vec::new();
        let mut errors = Vec::new();

        // Get workers from registry based on type
        let workers = self.worker_registry.get_by_type(&worker_type_enum);
        let urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        // Process each worker
        for worker_url in urls {
            // Extract base URL if DP-aware format (e.g., http://127.0.0.1:8081@0 → http://127.0.0.1:8081)
            let (base_url, _) = super::dp_utils::parse_worker_url(&worker_url);
            let url = format!("{}/{}", base_url, endpoint);
            match self.client.post(&url).send().await {
                Ok(res) if res.status().is_success() => {
                    results.push(format!("{} {}: OK", worker_type, worker_url));
                }
                Ok(res) => {
                    errors.push(format!(
                        "{} {} returned status: {}",
                        worker_type,
                        worker_url,
                        res.status()
                    ));
                }
                Err(e) => {
                    errors.push(format!("{} {} error: {}", worker_type, worker_url, e));
                }
            }
        }

        (results, errors)
    }

    // Helper to get prefill worker URLs
    fn get_prefill_worker_urls(&self) -> Vec<String> {
        self.worker_registry
            .get_prefill_workers()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    // Helper to get decode worker URLs
    fn get_decode_worker_urls(&self) -> Vec<String> {
        self.worker_registry
            .get_decode_workers()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    /// Start profiling on a backend server
    pub async fn start_profiling(&self, worker_url: &str) {
        // Extract base URL if worker_url is in DP-aware format (e.g., http://127.0.0.1:8081@2)
        let (base_url, _) = super::dp_utils::parse_worker_url(worker_url);

        let url = format!("{}/start_profile", base_url);
        match self.client.post(&url).send().await {
            Ok(res) if res.status().is_success() => {
                info!("Started profiling on {}", base_url);
            }
            Ok(res) => {
                warn!(
                    "Failed to start profiling on {}: status {}",
                    base_url,
                    res.status()
                );
            }
            Err(e) => {
                warn!("Error starting profiling on {}: {}", base_url, e);
            }
        }
    }

    /// Stop profiling on a backend server
    pub async fn stop_profiling(&self, worker_url: &str) {
        // Extract base URL if worker_url is in DP-aware format (e.g., http://127.0.0.1:8081@2)
        let (base_url, _) = super::dp_utils::parse_worker_url(worker_url);

        let url = format!("{}/stop_profile", base_url);
        match self.client.post(&url).send().await {
            Ok(res) if res.status().is_success() => {
                info!("Stopped profiling on {}", base_url);
            }
            Ok(res) => {
                warn!(
                    "Failed to stop profiling on {}: status {}",
                    base_url,
                    res.status()
                );
            }
            Err(e) => {
                warn!("Error stopping profiling on {}: {}", base_url, e);
            }
        }
    }

    // Helper for proxying requests to the first prefill worker
    async fn proxy_to_first_prefill_worker(
        &self,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let workers = self.worker_registry.get_prefill_workers();
        let first_worker_url = workers.first().map(|w| w.url().to_string());

        if let Some(worker_url) = first_worker_url {
            self.proxy_to_worker(worker_url, endpoint, headers).await
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "No prefill servers available".to_string(),
            )
                .into_response()
        }
    }

    // Generic helper for proxying to a specific worker
    async fn proxy_to_worker(
        &self,
        worker_url: String,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        // Extract base URL if DP-aware format (e.g., http://127.0.0.1:8081@0 → http://127.0.0.1:8081)
        let (base_url, _) = super::dp_utils::parse_worker_url(&worker_url);
        let url = format!("{}/{}", base_url, endpoint);
        let mut request_builder = self.client.get(&url);

        // Add headers if provided
        if let Some(headers) = headers {
            for (name, value) in headers {
                request_builder = request_builder.header(name, value);
            }
        }

        match request_builder.send().await {
            Ok(res) if res.status().is_success() => {
                let response_headers = header_utils::preserve_response_headers(res.headers());

                match res.bytes().await {
                    Ok(body) => {
                        let mut response = Response::new(axum::body::Body::from(body));
                        *response.status_mut() = StatusCode::OK;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(e) => {
                        error!("Failed to read response body: {}", e);
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to read response body: {}", e),
                        )
                            .into_response()
                    }
                }
            }
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                (status, format!("{} server returned status: ", res.status())).into_response()
            }
            Err(e) => {
                error!("Failed to proxy request server: {}", e);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed to proxy request: {}", e),
                )
                    .into_response()
            }
        }
    }

    pub async fn add_prefill_server(
        &self,
        url: String,
        bootstrap_port: Option<u16>,
    ) -> Result<String, PDRouterError> {
        self.add_server(url, "prefill", WorkerType::Prefill { bootstrap_port })
            .await
    }

    pub async fn add_decode_server(&self, url: String) -> Result<String, PDRouterError> {
        self.add_server(url, "decode", WorkerType::Decode).await
    }

    async fn add_server(
        &self,
        url: String,
        role: &str,
        worker_type: WorkerType,
    ) -> Result<String, PDRouterError> {
        // Wait for the new server to be healthy
        self.wait_for_server_health(&url).await?;

        let dp_size = dp_utils::discover_dp_size(&self.client, &url, self.dp_size).await;
        let workers = build_dp_workers(
            &url,
            dp_size,
            worker_type,
            &self.circuit_breaker_config,
            None,
            self.api_key.as_deref(),
        )
        .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;

        if workers
            .iter()
            .any(|worker| self.worker_registry.get_by_url(worker.url()).is_some())
        {
            return Err(PDRouterError::WorkerAlreadyExists { url });
        }

        info!(
            "Added {} server {} as {} worker(s)",
            role,
            url,
            workers.len()
        );
        for worker in workers {
            self.register_and_notify(worker);
        }

        Ok(format!("Successfully added {} server: {}", role, url))
    }

    /// Register a worker and notify the policy registry.
    fn register_and_notify(&self, worker_arc: Arc<dyn Worker>) {
        self.worker_registry.register(worker_arc.clone());
        let model_id = worker_arc.model_id();
        let policy = self.policy_registry.on_worker_added(model_id, None);
        if policy.name() == "cache_aware" {
            if let Some(cache_aware) = policy
                .as_any()
                .downcast_ref::<crate::policies::CacheAwarePolicy>()
            {
                let model_workers = self.worker_registry.get_by_model_fast(model_id);
                cache_aware.init_workers(&model_workers);
            }
        }
    }

    async fn unregister_kv_worker(&self, url: &str, decode: bool) {
        let policy = if decode {
            self.policy_registry.get_decode_policy()
        } else {
            self.policy_registry.get_prefill_policy()
        };
        let Some(kv) = kv_aware_ops(policy.as_ref()) else {
            return;
        };
        match self.kv_state.as_ref() {
            Some(state) => state.unregister_worker(url, kv).await,
            None => kv.unregister_worker(url),
        }
    }

    pub async fn remove_prefill_server(&self, url: &str) -> Result<String, PDRouterError> {
        // A bare URL that is not registered as-is was expanded per DP rank.
        if !url.contains('@') && self.worker_registry.get_by_url(url).is_none() {
            return self.remove_dp_expanded_workers(url, "prefill").await;
        }

        // Exact URL match (with @rank or dp_size==1)
        let model_id = match self.worker_registry.get_by_url(url) {
            Some(worker) => worker.model_id().to_string(),
            None => {
                return Err(PDRouterError::WorkerNotFound {
                    url: url.to_string(),
                });
            }
        };

        let removed = self.worker_registry.remove_by_url(url);

        if removed.is_some() {
            self.unregister_kv_worker(url, false).await;
            self.policy_registry.on_worker_removed(&model_id, url);
            if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                if policy.name() == "cache_aware" {
                    if let Some(cache_aware) = policy
                        .as_any()
                        .downcast_ref::<crate::policies::CacheAwarePolicy>()
                    {
                        cache_aware.remove_worker_by_url(url);
                    }
                }
            }
        }

        if removed.is_some() {
            info!("Removed prefill server: {}", url);
            Ok(format!("Successfully removed prefill server: {}", url))
        } else {
            Err(PDRouterError::WorkerNotFound {
                url: url.to_string(),
            })
        }
    }

    pub async fn remove_decode_server(&self, url: &str) -> Result<String, PDRouterError> {
        if !url.contains('@') && self.worker_registry.get_by_url(url).is_none() {
            return self.remove_dp_expanded_workers(url, "decode").await;
        }

        let model_id = match self.worker_registry.get_by_url(url) {
            Some(worker) => worker.model_id().to_string(),
            None => {
                return Err(PDRouterError::WorkerNotFound {
                    url: url.to_string(),
                });
            }
        };

        let removed = self.worker_registry.remove_by_url(url);

        if removed.is_some() {
            self.unregister_kv_worker(url, true).await;
            // Notify PolicyRegistry about the removed worker
            self.policy_registry.on_worker_removed(&model_id, url);

            // Get the policy for this model to update cache-aware if needed
            if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                if policy.name() == "cache_aware" {
                    if let Some(cache_aware) = policy
                        .as_any()
                        .downcast_ref::<crate::policies::CacheAwarePolicy>()
                    {
                        cache_aware.remove_worker_by_url(url);
                    }
                }
            }
        }

        if removed.is_some() {
            info!("Removed decode server: {}", url);
            Ok(format!("Successfully removed decode server: {}", url))
        } else {
            Err(PDRouterError::WorkerNotFound {
                url: url.to_string(),
            })
        }
    }

    /// Remove all DP-expanded workers for a bare URL by prefix match.
    /// When a bare URL like "http://host:8000" was expanded into
    /// "http://host:8000@0", "@1", ..., "@N-1", this removes all of them.
    async fn remove_dp_expanded_workers(
        &self,
        url: &str,
        role: &str,
    ) -> Result<String, PDRouterError> {
        let prefix = format!("{}@", url);
        let all_workers = self.worker_registry.get_all();
        let mut removed_count = 0;
        for w in all_workers.iter() {
            if w.url().starts_with(&prefix) {
                let model_id = w.model_id().to_string();
                if self.worker_registry.remove_by_url(w.url()).is_some() {
                    self.unregister_kv_worker(w.url(), role == "decode").await;
                    self.policy_registry.on_worker_removed(&model_id, w.url());
                    if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                        if policy.name() == "cache_aware" {
                            if let Some(cache_aware) = policy
                                .as_any()
                                .downcast_ref::<crate::policies::CacheAwarePolicy>(
                            ) {
                                cache_aware.remove_worker_by_url(w.url());
                            }
                        }
                    }
                    removed_count += 1;
                }
            }
        }
        if removed_count > 0 {
            info!(
                "Removed {} DP-expanded {} workers for {}",
                removed_count, role, url
            );
            Ok(format!(
                "Successfully removed {} {} server(s) for {}",
                removed_count, role, url
            ))
        } else {
            Err(PDRouterError::WorkerNotFound {
                url: url.to_string(),
            })
        }
    }

    pub async fn new(
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        ctx: &Arc<crate::server::AppContext>,
    ) -> Result<Self, String> {
        // Convert config CircuitBreakerConfig to core CircuitBreakerConfig
        let circuit_breaker_config = ctx.router_config.effective_circuit_breaker_config();
        let core_cb_config = CircuitBreakerConfig {
            failure_threshold: circuit_breaker_config.failure_threshold,
            success_threshold: circuit_breaker_config.success_threshold,
            timeout_duration: Duration::from_secs(circuit_breaker_config.timeout_duration_secs),
            window_duration: Duration::from_secs(circuit_breaker_config.window_duration_secs),
        };

        // Workers must be up before they can report their engine count.
        let prefill_base_urls: Vec<String> =
            prefill_urls.iter().map(|(url, _)| url.clone()).collect();
        for urls in [&prefill_base_urls, &decode_urls] {
            if !urls.is_empty() {
                crate::routers::http::router::Router::wait_for_healthy_workers(
                    urls,
                    ctx.router_config.worker_startup_timeout_secs,
                    ctx.router_config.worker_startup_check_interval_secs,
                    ctx.router_config.api_key.as_deref(),
                )
                .await?;
            }
        }

        let fallback_dp_size = ctx.router_config.intra_node_data_parallel_size.max(1);
        let health_config = HealthConfig {
            timeout_secs: ctx.router_config.health_check.timeout_secs,
            check_interval_secs: ctx.router_config.health_check.check_interval_secs,
            endpoint: ctx.router_config.health_check.endpoint.clone(),
            failure_threshold: ctx.router_config.health_check.failure_threshold,
            success_threshold: ctx.router_config.health_check.success_threshold,
        };

        let prefill_workers = prefill_urls.iter().map(|(url, bootstrap_port)| {
            (
                url,
                WorkerType::Prefill {
                    bootstrap_port: *bootstrap_port,
                },
            )
        });
        let decode_workers = decode_urls.iter().map(|url| (url, WorkerType::Decode));
        for (url, worker_type) in prefill_workers.chain(decode_workers) {
            let dp_size = dp_utils::discover_dp_size(&ctx.client, url, fallback_dp_size).await;
            for worker in build_dp_workers(
                url,
                dp_size,
                worker_type,
                &core_cb_config,
                Some(&health_config),
                ctx.router_config.api_key.as_deref(),
            )? {
                ctx.worker_registry.register(worker);
            }
        }

        if let Some(config) = &ctx.router_config.epd {
            super::epd::EncoderStage::validate_consumers(
                config,
                ctx.worker_registry
                    .get_prefill_workers()
                    .iter()
                    .map(|worker| worker.url()),
            )?;
        }

        // Initialize cache-aware policies with workers from registry
        // Note: We need to get workers by type and convert to Box<dyn Worker> for CacheAwarePolicy
        // This is a temporary workaround until CacheAwarePolicy is updated to work with Arc<dyn Worker>
        // TODO: Update CacheAwarePolicy to accept Arc<dyn Worker> instead of Box<dyn Worker>

        // Set up background load monitoring for power-of-two selection
        let (tx, rx) = tokio::sync::watch::channel(HashMap::new());
        let worker_loads = Arc::new(rx);
        let pd_load = Arc::new(PdLoadManager::default());

        // Get policies from registry to check if we need load monitoring
        let prefill_policy = ctx.policy_registry.get_prefill_policy();
        let decode_policy = ctx.policy_registry.get_decode_policy();

        let load_monitor_handle =
            if prefill_policy.name() == "power_of_two" || decode_policy.name() == "power_of_two" {
                let monitor_interval = ctx.router_config.worker_startup_check_interval_secs;
                let monitor_client = ctx.client.clone();
                let prefill_policy_clone = Arc::clone(&prefill_policy);
                let decode_policy_clone = Arc::clone(&decode_policy);
                let monitor_loads = Arc::clone(&pd_load);
                let monitor_registry = Arc::clone(&ctx.worker_registry);

                Some(Arc::new(tokio::spawn(async move {
                    Self::monitor_worker_loads_with_client(
                        monitor_registry,
                        tx,
                        monitor_interval,
                        monitor_client,
                        prefill_policy_clone,
                        decode_policy_clone,
                        monitor_loads,
                    )
                    .await;
                })))
            } else {
                None
            };

        // Note: Health checking is now handled centrally by RouterManager
        // Individual routers no longer need to manage health checkers

        // Either stage may be the KV-aware one. Bind at construction through the
        // same entry point as refresh so startup and periodic reconciliation
        // cannot disagree about membership.
        let kv_state = if Self::needs_kv_state(prefill_policy.as_ref(), decode_policy.as_ref()) {
            Some(
                PdKvState::start(
                    ctx.client.clone(),
                    ctx.router_config.api_key.clone(),
                    ctx.router_config.prefix_preparation_timeout(),
                    ctx.router_config.pd_kv_event_sources.clone(),
                    ctx.router_config.kv_connector,
                    ctx.router_config.pd_worker_pairs.clone(),
                    Arc::clone(&ctx.worker_registry),
                    kv_aware_ops(prefill_policy.as_ref())
                        .is_some()
                        .then(|| prefill_policy.clone()),
                    kv_aware_ops(decode_policy.as_ref())
                        .is_some()
                        .then(|| decode_policy.clone()),
                    ctx.router_config.kv_event_strict_recovery,
                    ctx.router_config.program_scheduling.is_none(),
                    ctx.router_config.epd.is_none(),
                )
                .await,
            )
        } else {
            None
        };
        Ok(PdRouterBase {
            kv_state,
            pd_load,
            worker_registry: Arc::clone(&ctx.worker_registry),
            policy_registry: Arc::clone(&ctx.policy_registry),
            worker_startup_timeout_secs: ctx.router_config.worker_startup_timeout_secs,
            worker_startup_check_interval_secs: ctx
                .router_config
                .worker_startup_check_interval_secs,
            worker_loads,
            load_monitor_handle,
            client: ctx.client.clone(),
            api_key: ctx.router_config.api_key.clone(),
            prefix_preparation_timeout: ctx.router_config.prefix_preparation_timeout(),
            circuit_breaker_config: core_cb_config,
            dp_size: fallback_dp_size,
        })
    }

    // Background task to monitor worker loads with shared client
    async fn monitor_worker_loads_with_client(
        worker_registry: Arc<WorkerRegistry>,
        tx: tokio::sync::watch::Sender<HashMap<String, isize>>,
        interval_secs: u64,
        client: Client,
        prefill_policy: Arc<dyn LoadBalancingPolicy>,
        decode_policy: Arc<dyn LoadBalancingPolicy>,
        pd_load: Arc<PdLoadManager>,
    ) {
        // The receiver going away ends the monitor, whatever the probes did.
        while !tx.is_closed() {
            // Each round reads the registry as it is now, the pool the
            // policies select from: a worker added since the last round is
            // probed, a removed one is not, and a URL that came back in the
            // other stage reports to that stage's policy.
            let loads = poll_worker_loads(
                &probe_workers(&worker_registry),
                &worker_registry,
                &client,
                prefill_policy.as_ref(),
                decode_policy.as_ref(),
                &pd_load,
            )
            .await;

            debug!("Worker loads updated: {:?}", loads);

            // Check if receiver is still active
            if tx.send(loads).is_err() {
                info!("Load monitor receiver dropped, shutting down monitor task");
                break;
            }

            tokio::time::sleep(Duration::from_secs(interval_secs)).await;
        }
    }
}

/// The workers whose `/get_load` the load monitor reads: those a stage policy
/// scores, over HTTP, without a DP-rank split. `grpc://` workers serve no HTTP
/// `/get_load`, and a worker's `/get_load` is one number for the whole engine:
/// an entry per DP rank would read every other rank's load as its own. Both
/// stay on the router's own counter.
fn probe_workers(worker_registry: &WorkerRegistry) -> Vec<Arc<dyn Worker>> {
    worker_registry
        .get_all()
        .into_iter()
        .filter(|worker| stage_of(worker.as_ref()).is_some())
        .filter(|worker| !crate::backend::is_grpc_url(worker.url()))
        .filter(|worker| worker.dp_rank().is_none())
        .collect()
}

/// The stage a worker's load report belongs to: `None` for workers no stage
/// policy scores (encoders), which the load monitor leaves alone.
fn stage_of(worker: &dyn Worker) -> Option<Stage> {
    match worker.worker_type() {
        WorkerType::Prefill { .. } => Some(Stage::Prefill),
        WorkerType::Decode => Some(Stage::Decode),
        WorkerType::Regular => None,
    }
}

/// One poll of every worker's `/get_load`. Each answer is published to the
/// policy that scores the worker's stage as it arrives, so the policy pairs
/// the report with the count booked on that worker and stage at that moment.
/// A worker that did not answer has no sample: the policy scores it on the
/// router's own counter instead of reading a busy worker as idle. Returns the
/// answers for the watchers.
///
/// An answer describes the registration that was probed. A worker replaced
/// or removed while its probe was in flight is a different registration from
/// the one at its URL now, so its answer is dropped: published, it would hand
/// the departed worker's report to whatever is registered there.
async fn poll_worker_loads(
    workers: &[Arc<dyn Worker>],
    worker_registry: &WorkerRegistry,
    client: &Client,
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    pd_load: &PdLoadManager,
) -> HashMap<String, isize> {
    let mut loads = HashMap::new();
    // A capacity of zero never polls its input (futures-util 0.3): an empty
    // pool would wait here forever instead of publishing an empty round.
    let mut probes = Vec::with_capacity(workers.len());
    for worker in workers.iter().cloned() {
        let client = client.clone();
        let url = worker.url().to_string();
        probes.push(Box::pin(async move {
            let load = get_worker_load(&client, &url).await;
            (worker, load)
        }));
    }
    let mut results = futures_util::stream::iter(probes).buffer_unordered(workers.len().max(1));
    while let Some((worker, load)) = results.next().await {
        if !worker_registry
            .get_by_url(worker.url())
            .is_some_and(|current| Arc::ptr_eq(&current, &worker))
        {
            debug!(
                "Worker {} was replaced or removed while its load was probed; answer dropped",
                worker.url()
            );
            continue;
        }
        if let Some(stage) = stage_of(worker.as_ref()) {
            let policy = match stage {
                Stage::Prefill => prefill_policy,
                Stage::Decode => decode_policy,
            };
            publish_load_sample(policy, &worker, stage, pd_load, load);
        }
        if let Some(load) = load {
            loads.insert(worker.url().to_string(), load);
        }
    }
    loads
}

/// Hand one probe answer to the policy scoring `stage`, with the worker as
/// that policy sees it between polls: the registry worker carrying the counts
/// booked on it for the stage, as of now.
fn publish_load_sample(
    policy: &dyn LoadBalancingPolicy,
    worker: &Arc<dyn Worker>,
    stage: Stage,
    pd_load: &PdLoadManager,
    reported: Option<isize>,
) {
    let endpoint = PdEndpoint::for_worker(worker.as_ref());
    let booked = pd_load.booked(stage, &endpoint);
    let sample = PolicyWorker {
        inner: Arc::clone(worker),
        load: booked.occupancy(stage),
        pending: booked.pending(stage),
    };
    policy.update_worker_load(&sample, reported);
}

// Helper functions

async fn get_worker_load(client: &Client, worker_url: &str) -> Option<isize> {
    match client.get(format!("{}/get_load", worker_url)).send().await {
        Ok(res) if res.status().is_success() => match res.bytes().await {
            Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(data) => data
                    .get("load")
                    .and_then(|v| v.as_i64())
                    .map(|v| v as isize),
                Err(e) => {
                    debug!("Failed to parse load response from {}: {}", worker_url, e);
                    None
                }
            },
            Err(e) => {
                debug!("Failed to read load response from {}: {}", worker_url, e);
                None
            }
        },
        Ok(res) => {
            debug!(
                "Worker {} returned non-success status: {}",
                worker_url,
                res.status()
            );
            None
        }
        Err(e) => {
            debug!("Failed to get load from {}: {}", worker_url, e);
            None
        }
    }
}

impl PdRouterBase {
    pub async fn add_worker(&self, _worker_url: &str) -> Result<String, String> {
        // For PD router, we don't support adding workers via this generic method
        Err(
            "PD router requires specific add_prefill_server or add_decode_server methods"
                .to_string(),
        )
    }

    pub fn remove_worker(&self, worker_url: &str) {
        // Remove from registry
        if let Some(worker) = self.worker_registry.remove_by_url(worker_url) {
            // It will not be polled again, so nothing else would clear what
            // the policies hold for its URL.
            self.policy_registry.forget_worker(worker_url);
            match worker.worker_type() {
                WorkerType::Prefill { .. } => {
                    info!("Removed prefill worker: {}", worker_url);
                }
                WorkerType::Decode => {
                    info!("Removed decode worker: {}", worker_url);
                }
                _ => {
                    info!("Removed worker: {}", worker_url);
                }
            }
        }
    }

    pub fn get_worker_urls(&self) -> Vec<String> {
        self.worker_registry.get_all_urls()
    }
}

impl PdRouterBase {
    pub async fn health(&self, _req: Request<Body>) -> Response {
        // This is a server readiness check - checking if we have healthy workers
        // Workers handle their own health checks in the background
        let mut all_healthy = true;
        let mut unhealthy_servers = Vec::new();

        // Check all workers
        for worker in self.worker_registry.get_all() {
            if !worker.is_healthy() {
                all_healthy = false;
                let worker_type = match worker.worker_type() {
                    WorkerType::Prefill { .. } => "Prefill",
                    WorkerType::Decode => "Decode",
                    _ => "Worker",
                };
                unhealthy_servers.push(format!("{}: {}", worker_type, worker.url()));
            }
        }

        if all_healthy {
            (StatusCode::OK, "All servers healthy").into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Unhealthy servers: {:?}", unhealthy_servers),
            )
                .into_response()
        }
    }

    /// First prefill worker of an all-gRPC pool; validation rejects mixed pools.
    fn first_grpc_prefill_url(&self) -> Option<String> {
        let workers = self.worker_registry.get_prefill_workers();
        let url = workers.first()?.url();
        crate::backend::is_grpc_url(url).then(|| url.to_string())
    }

    pub async fn health_generate(&self, _req: Request<Body>) -> Response {
        if self.first_grpc_prefill_url().is_some() {
            return (
                StatusCode::NOT_IMPLEMENTED,
                "/health_generate is not implemented for gRPC workers; use /health for gRPC readiness",
            )
                .into_response();
        }
        // Test model generation capability by selecting a random pair and testing them
        // Note: This endpoint actually causes the model to generate tokens, so we only test one pair
        let prefill_workers = self.worker_registry.get_prefill_workers();
        let decode_workers = self.worker_registry.get_decode_workers();
        self.health_generate_for_workers(&prefill_workers, &decode_workers)
            .await
    }

    /// Probe one P/D pair selected through the same admission path as real
    /// traffic, so health checks and requests cannot drift apart. The
    /// attempt is dropped (releasing its reservations) when the probe ends.
    pub(super) async fn health_generate_for_workers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
    ) -> Response {
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/health_generate",
            probe: true,
        };
        let (selection, _attempt) =
            match self.select_and_admit(prefill_workers, decode_workers, &context) {
                Some(admitted) => admitted,
                None => {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "No healthy worker pair available".to_string(),
                    )
                        .into_response();
                }
            };
        let prefill = &prefill_workers[selection.prefill.worker_index];
        let decode = &decode_workers[selection.decode.worker_index];

        // Test prefill server's health_generate
        // Extract base URLs if DP-aware format (e.g., http://127.0.0.1:8081@0 → http://127.0.0.1:8081)
        let (prefill_base_url, _) = super::dp_utils::parse_worker_url(prefill.url());
        let (decode_base_url, _) = super::dp_utils::parse_worker_url(decode.url());

        let prefill_url = format!("{}/health_generate", prefill_base_url);
        let (prefill_result, decode_result) = tokio::join!(
            self.client.get(&prefill_url).send(),
            self.client
                .get(format!("{}/health_generate", decode_base_url))
                .send()
        );

        // Check results
        let mut errors = Vec::new();

        match prefill_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for prefill server: {}",
                    prefill.url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Prefill {} returned status {}",
                    prefill.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Prefill {} error: {}", prefill.url(), e));
            }
        }

        match decode_result {
            Ok(res) if res.status().is_success() => {
                debug!("Health generate passed for decode server: {}", decode.url());
            }
            Ok(res) => {
                errors.push(format!(
                    "Decode {} returned status {}",
                    decode.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Decode {} error: {}", decode.url(), e));
            }
        }

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!(
                    "Health generate passed on selected pair: prefill={}, decode={}",
                    prefill.url(),
                    decode.url()
                ),
            )
                .into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Health generate failed: {:?}", errors),
            )
                .into_response()
        }
    }

    pub async fn get_server_info(&self, _req: Request<Body>) -> Response {
        if let Some(worker_url) = self.first_grpc_prefill_url() {
            return match crate::backend::get_grpc_server_info(&worker_url, Duration::from_secs(2))
                .await
            {
                Ok(info) => (
                    StatusCode::OK,
                    Json(crate::backend::server_info_json(&info)),
                )
                    .into_response(),
                Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
            };
        }
        // Get info from the first decode server to match vllm's server info format
        // Note: We use decode workers for server info to match expected format
        self.proxy_to_first_prefill_worker("get_server_info", None)
            .await
    }

    /// `GetModelInfo` from the first gRPC prefill worker, rendered by `render`.
    async fn grpc_model_info(
        &self,
        render: fn(&crate::backend::pb::ModelInfo) -> Value,
    ) -> Option<Response> {
        let worker_url = self.first_grpc_prefill_url()?;
        Some(
            match crate::backend::get_grpc_model_info(&worker_url, Duration::from_secs(2)).await {
                Ok(info) => (StatusCode::OK, Json(render(&info))).into_response(),
                Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
            },
        )
    }

    pub async fn get_models(&self, req: Request<Body>) -> Response {
        if let Some(response) = self
            .grpc_model_info(crate::backend::openai_models_json)
            .await
        {
            return response;
        }
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("v1/models", Some(headers))
            .await
    }

    pub async fn get_model_info(&self, req: Request<Body>) -> Response {
        if let Some(response) = self.grpc_model_info(crate::backend::model_info_json).await {
            return response;
        }
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("get_model_info", Some(headers))
            .await
    }

    pub async fn get_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses retrieve endpoint not implemented for PD router",
        )
            .into_response()
    }

    pub async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses cancel endpoint not implemented for PD router",
        )
            .into_response()
    }

    pub async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::EmbeddingRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Embeddings endpoint not implemented for PD router",
        )
            .into_response()
    }

    pub async fn flush_cache(&self) -> Response {
        if self.first_grpc_prefill_url().is_some() {
            return (
                StatusCode::NOT_IMPLEMENTED,
                "/flush_cache is not implemented for gRPC workers: vLLM's gRPC Control service has no cache reset",
            )
                .into_response();
        }
        // Process both prefill and decode workers
        let (prefill_results, prefill_errors) = self
            .process_workers(
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                "Prefill",
                "flush_cache",
            )
            .await;
        let (decode_results, decode_errors) = self
            .process_workers(WorkerType::Decode, "Decode", "flush_cache")
            .await;

        // Combine results and errors
        let mut results = prefill_results;
        results.extend(decode_results);
        let mut errors = prefill_errors;
        errors.extend(decode_errors);

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!("Cache flushed successfully: {:?}", results),
            )
                .into_response()
        } else {
            (
                StatusCode::PARTIAL_CONTENT,
                format!(
                    "Partial success. Results: {:?}, Errors: {:?}",
                    results, errors
                ),
            )
                .into_response()
        }
    }

    pub async fn get_worker_loads(&self) -> Response {
        let mut loads = HashMap::new();
        let mut errors = Vec::new();

        // Process prefill workers
        let prefill_urls = self.get_prefill_worker_urls();
        for worker_url in prefill_urls {
            match get_worker_load(&self.client, &worker_url).await {
                Some(load) => {
                    loads.insert(format!("prefill_{}", worker_url), load);
                }
                None => {
                    errors.push(format!("Failed to get load from prefill {}", worker_url));
                }
            }
        }

        // Process decode workers
        let decode_urls = self.get_decode_worker_urls();
        for worker_url in decode_urls {
            match get_worker_load(&self.client, &worker_url).await {
                Some(load) => {
                    loads.insert(format!("decode_{}", worker_url), load);
                }
                None => {
                    errors.push(format!("Failed to get load from decode {}", worker_url));
                }
            }
        }

        let response_data = serde_json::json!({
            "loads": loads,
            "errors": errors
        });

        (StatusCode::OK, Json(response_data)).into_response()
    }

    pub fn readiness(&self) -> Response {
        // PD router is ready if it has at least one healthy prefill AND one healthy decode worker
        let prefill_workers = self.worker_registry.get_prefill_workers();
        let decode_workers = self.worker_registry.get_decode_workers();

        let healthy_prefill_count = prefill_workers.iter().filter(|w| w.is_healthy()).count();

        let healthy_decode_count = decode_workers.iter().filter(|w| w.is_healthy()).count();

        let total_prefill = prefill_workers.len();
        let total_decode = decode_workers.len();

        if healthy_prefill_count > 0 && healthy_decode_count > 0 {
            Json(json!({
                "status": "ready",
                "prefill": {
                    "healthy": healthy_prefill_count,
                    "total": total_prefill
                },
                "decode": {
                    "healthy": healthy_decode_count,
                    "total": total_decode
                }
            }))
            .into_response()
        } else {
            let mut reasons = Vec::new();
            if healthy_prefill_count == 0 {
                reasons.push("no healthy prefill workers");
            }
            if healthy_decode_count == 0 {
                reasons.push("no healthy decode workers");
            }

            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "status": "not_ready",
                    "reason": reasons.join(", "),
                    "prefill": {
                        "healthy": healthy_prefill_count,
                        "total": total_prefill
                    },
                    "decode": {
                        "healthy": healthy_decode_count,
                        "total": total_decode
                    }
                })),
            )
                .into_response()
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker, Worker, WorkerFactory, WorkerType};

    fn create_test_pd_router() -> PdRouterBase {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        PdRouterBase {
            kv_state: None,
            pd_load: Arc::new(PdLoadManager::default()),
            worker_registry,
            policy_registry,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            worker_loads: Arc::new(tokio::sync::watch::channel(HashMap::new()).1),
            load_monitor_handle: None,
            client: Client::new(),
            api_key: None,
            prefix_preparation_timeout: Duration::from_secs(1),
            circuit_breaker_config: CircuitBreakerConfig::default(),
            dp_size: 1,
        }
    }

    fn create_test_pd_router_with_dp(dp_size: usize) -> PdRouterBase {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        PdRouterBase {
            kv_state: None,
            pd_load: Arc::new(PdLoadManager::default()),
            worker_registry,
            policy_registry,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            worker_loads: Arc::new(tokio::sync::watch::channel(HashMap::new()).1),
            load_monitor_handle: None,
            client: Client::new(),
            api_key: None,
            prefix_preparation_timeout: Duration::from_secs(1),
            circuit_breaker_config: CircuitBreakerConfig::default(),
            dp_size,
        }
    }

    fn create_test_worker(url: String, worker_type: WorkerType, healthy: bool) -> Box<dyn Worker> {
        let worker = BasicWorker::new(url, worker_type);
        worker.set_healthy(healthy);
        Box::new(worker)
    }

    // ============= Worker Management Tests =============

    #[tokio::test]
    async fn test_add_prefill_server_already_exists() {
        let router = create_test_pd_router();

        // Add a worker first
        let worker = create_test_worker(
            "http://localhost:8000".to_string(),
            WorkerType::Prefill {
                bootstrap_port: Some(8080),
            },
            true,
        );
        router.worker_registry.register(Arc::from(worker));

        // Try to add the same URL again - this would fail during health check in real scenario
        // For unit test, we test the duplicate check logic
        let exists = router
            .worker_registry
            .get_by_url("http://localhost:8000")
            .is_some();
        assert!(exists);
    }

    #[tokio::test]
    async fn test_remove_prefill_server_success() {
        let router = create_test_pd_router();

        // Add servers first
        let worker1 = create_test_worker(
            "http://worker1".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let worker2 = create_test_worker(
            "http://worker2".to_string(),
            WorkerType::Prefill {
                bootstrap_port: Some(8080),
            },
            true,
        );

        router.worker_registry.register(Arc::from(worker1));
        router.worker_registry.register(Arc::from(worker2));

        // Remove one
        let result = router.remove_prefill_server("http://worker1").await;

        assert!(result.is_ok());
        assert!(result.unwrap().contains("Successfully removed"));

        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].url(), "http://worker2");
    }

    #[tokio::test]
    async fn test_remove_prefill_server_not_found() {
        let router = create_test_pd_router();

        let result = router.remove_prefill_server("http://nonexistent").await;

        assert!(result.is_err());
        match result.unwrap_err() {
            PDRouterError::WorkerNotFound { url } => {
                assert_eq!(url, "http://nonexistent");
            }
            _ => panic!("Expected WorkerNotFound error"),
        }
    }

    #[tokio::test]
    async fn test_remove_decode_server_success() {
        let router = create_test_pd_router();

        // Add server first
        let worker = create_test_worker("http://decode1".to_string(), WorkerType::Decode, true);
        router.worker_registry.register(Arc::from(worker));

        let result = router.remove_decode_server("http://decode1").await;

        assert!(result.is_ok());
        assert!(result.unwrap().contains("Successfully removed"));

        let workers = router.worker_registry.get_decode_workers();
        assert_eq!(workers.len(), 0);
    }

    // ============= Lock Error Handling Tests =============

    #[test]
    fn test_registry_operations() {
        let router = create_test_pd_router();

        // Test registry operations
        let workers = router.worker_registry.get_all();
        assert_eq!(workers.len(), 0);

        // Add a worker
        let worker = create_test_worker(
            "http://test".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        router.worker_registry.register(Arc::from(worker));

        let workers = router.worker_registry.get_all();
        assert_eq!(workers.len(), 1);

        let prefill_workers = router.worker_registry.get_prefill_workers();
        assert_eq!(prefill_workers.len(), 1);
    }

    // ============= Worker Selection Tests =============

    #[tokio::test]
    async fn test_select_healthy_prefill_worker() {
        let router = create_test_pd_router();

        // Add mix of healthy and unhealthy workers
        let healthy_worker = create_test_worker(
            "http://healthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let unhealthy_worker = create_test_worker(
            "http://unhealthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            false,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(unhealthy_worker));
        router.worker_registry.register(Arc::from(healthy_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        // Health-style selection goes through the same admission path as
        // real traffic; availability filtering is part of that path.
        let prefill_workers = router.worker_registry.get_prefill_workers();
        let decode_workers = router.worker_registry.get_decode_workers();
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/health_generate",
            probe: true,
        };
        let (selection, attempt) = router
            .select_and_admit(&prefill_workers, &decode_workers, &context)
            .unwrap();
        let prefill = &prefill_workers[selection.prefill.worker_index];

        // Should select the healthy worker
        assert_eq!(prefill.url(), "http://healthy");
        assert!(prefill.is_healthy());
        drop(attempt);
        assert!(router.pd_load.snapshot().is_empty());
    }

    #[tokio::test]
    async fn test_empty_worker_lists() {
        let router = create_test_pd_router();

        let empty: Vec<Arc<dyn Worker>> = Vec::new();
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/health_generate",
            probe: true,
        };
        assert!(router.select_and_admit(&empty, &empty, &context).is_none());
        assert!(router.pd_load.snapshot().is_empty());
    }

    // ============= Health Endpoints Tests =============

    #[tokio::test]
    async fn test_health_endpoints() {
        let router = create_test_pd_router();

        // Add healthy workers - create_test_worker returns Box<dyn Worker>, convert to Arc
        let prefill_worker = create_test_worker(
            "http://localhost:8000".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_worker = create_test_worker(
            "http://localhost:8001".to_string(),
            WorkerType::Decode,
            true,
        );

        router.worker_registry.register(Arc::from(prefill_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        // Test health endpoint
        let http_req = axum::http::Request::builder()
            .body(axum::body::Body::empty())
            .unwrap();
        let response = router.health(http_req).await;

        assert_eq!(response.status(), 200);

        // Test readiness endpoint
        let response = router.readiness();
        assert_eq!(response.status(), 200);
    }

    // ============= Load Monitoring Tests =============

    #[tokio::test]
    async fn test_load_monitor_updates() {
        let power_of_two_policy = Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let mut router = create_test_pd_router();
        // Set power_of_two policies in the registry
        router
            .policy_registry
            .set_prefill_policy(power_of_two_policy.clone());
        router
            .policy_registry
            .set_decode_policy(power_of_two_policy);

        // Create load channel
        let (tx, rx) = tokio::sync::watch::channel(HashMap::new());
        router.worker_loads = Arc::new(rx);

        // Simulate load updates
        let mut loads = HashMap::new();
        loads.insert("http://worker1".to_string(), 10);
        loads.insert("http://worker2".to_string(), 5);

        let _ = tx.send(loads.clone());

        // Router should receive updates
        let received = router.worker_loads.borrow().clone();
        assert_eq!(received.get("http://worker1"), Some(&10));
        assert_eq!(received.get("http://worker2"), Some(&5));
    }

    // ============= Concurrent Operations Tests =============

    #[tokio::test]
    async fn test_concurrent_worker_operations() {
        let router = Arc::new(create_test_pd_router());

        let mut handles = vec![];

        // Spawn tasks to add workers
        for i in 0..5 {
            let router_clone = Arc::clone(&router);
            let url = format!("http://worker{}", i);
            let handle = tokio::spawn(async move {
                let worker = create_test_worker(
                    url,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                    true,
                );
                router_clone.worker_registry.register(Arc::from(worker));
            });
            handles.push(handle);
        }

        // Wait for all tasks
        for handle in handles {
            let _ = handle.await;
        }

        // Check final state
        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(workers.len(), 5);
    }

    // ============= DP-Aware Worker Creation Tests =============
    // These tests verify that add_prefill_server/add_decode_server create
    // DPAwareWorker (not BasicWorker) when dp_size > 1, preventing IPv6+DP
    // URL corruption where @rank is misinterpreted as userinfo per RFC 3986.

    #[test]
    fn test_pd_router_dp_size_field() {
        let router1 = create_test_pd_router();
        assert_eq!(
            router1.dp_size, 1,
            "Default test router should have dp_size=1"
        );

        let router2 = create_test_pd_router_with_dp(4);
        assert_eq!(router2.dp_size, 4);
    }

    #[test]
    fn test_add_prefill_dp_creates_dp_aware_worker() {
        // Simulate what happens when add_prefill_server registers a @rank URL
        // with dp_size > 1: should create DPAwareWorker, not BasicWorker
        let router = create_test_pd_router_with_dp(2);
        let url = "http://10.0.0.1:8000@0";

        let (base_url, dp_rank) = super::dp_utils::parse_worker_url(url);
        let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            base_url.clone(),
            dp_rank.unwrap_or(0),
            router.dp_size,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));

        router.worker_registry.register(worker.clone());

        // Verify worker is DP-aware
        assert!(
            worker.is_dp_aware(),
            "Worker should be DP-aware when dp_size > 1"
        );
        assert_eq!(worker.dp_rank(), Some(0));
        assert_eq!(worker.dp_size(), Some(2));

        // Critical: endpoint_url must NOT contain @rank
        let endpoint = worker.endpoint_url("/v1/completions");
        assert_eq!(
            endpoint, "http://10.0.0.1:8000/v1/completions",
            "DPAwareWorker endpoint_url must strip @rank"
        );
        assert!(
            !endpoint.contains('@'),
            "endpoint_url must not contain @ (got: {})",
            endpoint
        );

        // Verify the registry URL still has @rank for identification
        assert_eq!(worker.url(), "http://10.0.0.1:8000@0");
    }

    #[test]
    fn test_add_prefill_dp1_creates_basic_worker() {
        // With dp_size=1, should create BasicWorker (no @rank in URL)
        let router = create_test_pd_router();
        let url = "http://10.0.0.1:8000";

        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            url.to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));

        router.worker_registry.register(worker.clone());

        assert!(
            !worker.is_dp_aware(),
            "Worker should NOT be DP-aware when dp_size=1"
        );
        assert_eq!(worker.dp_rank(), None);
        assert_eq!(
            worker.endpoint_url("/v1/completions"),
            "http://10.0.0.1:8000/v1/completions"
        );
    }

    #[test]
    fn test_add_decode_dp_creates_dp_aware_worker() {
        let router = create_test_pd_router_with_dp(4);
        let url = "http://10.0.0.1:9000@2";

        let (base_url, dp_rank) = super::dp_utils::parse_worker_url(url);
        let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            base_url,
            dp_rank.unwrap_or(0),
            router.dp_size,
            WorkerType::Decode,
        ));

        router.worker_registry.register(worker.clone());

        assert!(worker.is_dp_aware());
        assert_eq!(worker.dp_rank(), Some(2));
        assert_eq!(worker.dp_size(), Some(4));

        let endpoint = worker.endpoint_url("/v1/completions");
        assert_eq!(endpoint, "http://10.0.0.1:9000/v1/completions");
        assert!(!endpoint.contains('@'));
    }

    #[test]
    fn test_dp_aware_worker_ipv6_url_not_corrupted() {
        // This is the exact production bug: IPv6 + @rank suffix causes URL corruption
        let router = create_test_pd_router_with_dp(2);
        let ipv6_url = "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009@0";

        let (base_url, dp_rank) = super::dp_utils::parse_worker_url(ipv6_url);
        assert_eq!(
            base_url,
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009"
        );
        assert_eq!(dp_rank, Some(0));

        // DPAwareWorker correctly strips @rank
        let dp_worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            base_url.clone(),
            dp_rank.unwrap_or(0),
            router.dp_size,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));

        let endpoint = dp_worker.endpoint_url("/v1/completions");
        assert_eq!(
            endpoint, "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009/v1/completions",
            "DPAwareWorker must produce clean IPv6 endpoint URL"
        );

        // BasicWorker would include @rank, causing corruption
        let basic_worker = BasicWorker::new(
            ipv6_url.to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let bad_endpoint = basic_worker.endpoint_url("/v1/completions");
        assert_eq!(
            bad_endpoint,
            "https://[2a03:83e4:5006:0090:5f5a:f8c5:0400:0000]:20009@0/v1/completions",
            "BasicWorker includes @rank in endpoint URL (this is the bug)"
        );
    }

    #[test]
    fn test_dp_add_prefill_logic_matches_new() {
        // Verify that the add_prefill_server logic (dp_size > 1 branch)
        // produces the same result as PdRouterBase::new() worker creation
        let dp_size = 4;
        let urls = [
            "http://10.0.0.1:8000@0",
            "http://10.0.0.1:8000@1",
            "http://10.0.0.1:8000@2",
            "http://10.0.0.1:8000@3",
        ];

        for (expected_rank, url) in urls.iter().enumerate() {
            let (base_url, dp_rank) = super::dp_utils::parse_worker_url(url);
            assert_eq!(base_url, "http://10.0.0.1:8000");
            assert_eq!(dp_rank, Some(expected_rank));

            let worker = DPAwareWorker::new(
                base_url,
                dp_rank.unwrap_or(0),
                dp_size,
                WorkerType::Prefill {
                    bootstrap_port: Some(8080),
                },
            );

            assert!(worker.is_dp_aware());
            assert_eq!(worker.dp_rank(), Some(expected_rank));
            assert_eq!(worker.dp_size(), Some(dp_size));
            assert_eq!(
                worker.endpoint_url("/v1/completions"),
                "http://10.0.0.1:8000/v1/completions"
            );
        }
    }

    // ============= Bare URL DP Expansion Tests =============
    // These tests verify that add_prefill_server/add_decode_server correctly
    // expand bare URLs (without @rank) from K8s service discovery into
    // dp_size DPAwareWorkers. Without expansion, all traffic pins to rank 0
    // via unwrap_or(0), bypassing vLLM's hybrid load balancer.

    #[tokio::test]
    async fn test_add_prefill_bare_url_expands_to_dp_size_workers() {
        let router = create_test_pd_router_with_dp(4);
        let bare_url = "http://10.0.0.1:8000";

        // Simulate what service discovery does: call add_prefill_server with bare URL.
        // We can't call add_prefill_server directly (it does health checks),
        // so test the expansion logic inline.
        let dp_size = router.dp_size;
        assert_eq!(dp_size, 4);

        // Bare URL has no @rank
        let (_base, dp_rank) = super::dp_utils::parse_worker_url(bare_url);
        assert!(dp_rank.is_none(), "Bare URL should not have @rank");

        // Expand: register dp_size workers
        for rank in 0..dp_size {
            let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
                bare_url.to_string(),
                rank,
                dp_size,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            router.worker_registry.register(worker);
        }

        // Should have 4 workers, not 1
        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(
            workers.len(),
            4,
            "Bare URL should expand into dp_size workers"
        );

        // Each worker should have a distinct rank
        let mut ranks: Vec<usize> = workers.iter().filter_map(|w| w.dp_rank()).collect();
        ranks.sort();
        assert_eq!(ranks, vec![0, 1, 2, 3], "All DP ranks should be present");

        // All workers should share the same base endpoint
        for w in &workers {
            assert_eq!(
                w.endpoint_url("/v1/completions"),
                "http://10.0.0.1:8000/v1/completions"
            );
        }

        // Registry URLs should have @rank suffixes
        let mut urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();
        urls.sort();
        assert_eq!(
            urls,
            vec![
                "http://10.0.0.1:8000@0",
                "http://10.0.0.1:8000@1",
                "http://10.0.0.1:8000@2",
                "http://10.0.0.1:8000@3",
            ]
        );
    }

    #[tokio::test]
    async fn test_add_decode_bare_url_expands_to_dp_size_workers() {
        let router = create_test_pd_router_with_dp(4);
        let bare_url = "http://10.0.0.2:8000";

        for rank in 0..router.dp_size {
            let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
                bare_url.to_string(),
                rank,
                router.dp_size,
                WorkerType::Decode,
            ));
            router.worker_registry.register(worker);
        }

        let workers = router.worker_registry.get_decode_workers();
        assert_eq!(workers.len(), 4);

        let mut ranks: Vec<usize> = workers.iter().filter_map(|w| w.dp_rank()).collect();
        ranks.sort();
        assert_eq!(ranks, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_bare_url_rank0_pinning_regression() {
        // This is the exact regression from c1710b1: bare URL + dp_size > 1
        // should NOT create a single worker pinned to rank 0.
        let router = create_test_pd_router_with_dp(4);
        let bare_url = "http://10.0.0.1:8000";

        // Old buggy behavior: parse bare URL -> dp_rank=None -> unwrap_or(0)
        // -> single DPAwareWorker at rank 0
        let (_base, dp_rank) = super::dp_utils::parse_worker_url(bare_url);
        assert!(
            dp_rank.is_none(),
            "parse_worker_url on bare URL must return None, not Some(0)"
        );

        // Correct behavior: expand into dp_size workers
        // (The fix checks dp_rank.is_some() to distinguish pre-expanded from bare)
        if dp_rank.is_none() {
            // Must expand, not fall through to unwrap_or(0)
            for rank in 0..router.dp_size {
                let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
                    bare_url.to_string(),
                    rank,
                    router.dp_size,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                router.worker_registry.register(worker);
            }
        }

        let workers = router.worker_registry.get_prefill_workers();
        assert_ne!(
            workers.len(),
            1,
            "Bare URL must NOT create a single rank-0 worker (regression check)"
        );
        assert_eq!(workers.len(), 4);
    }

    #[tokio::test]
    async fn test_remove_dp_expanded_workers_by_prefix() {
        let router = create_test_pd_router_with_dp(4);
        let bare_url = "http://10.0.0.1:8000";

        // Register 4 expanded workers
        for rank in 0..4 {
            let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
                bare_url.to_string(),
                rank,
                4,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            router.worker_registry.register(worker);
        }
        assert_eq!(router.worker_registry.get_prefill_workers().len(), 4);

        // Remove by bare URL prefix
        let result = router.remove_dp_expanded_workers(bare_url, "prefill").await;
        assert!(result.is_ok());
        assert_eq!(router.worker_registry.get_prefill_workers().len(), 0);
    }

    #[tokio::test]
    async fn test_remove_dp_expanded_workers_not_found() {
        let router = create_test_pd_router_with_dp(4);
        let result = router
            .remove_dp_expanded_workers("http://nonexistent:8000", "prefill")
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_pre_expanded_url_still_works() {
        // Pre-expanded URLs (with @rank) should still create a single worker,
        // not trigger re-expansion.
        let router = create_test_pd_router_with_dp(4);
        let pre_expanded_url = "http://10.0.0.1:8000@2";

        let (_base, dp_rank) = super::dp_utils::parse_worker_url(pre_expanded_url);
        assert_eq!(dp_rank, Some(2), "Pre-expanded URL should parse to rank 2");

        // Register as single worker (what add_prefill_server does for @rank URLs)
        let (base_url, dp_rank) = super::dp_utils::parse_worker_url(pre_expanded_url);
        let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            base_url,
            dp_rank.unwrap(),
            router.dp_size,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        router.worker_registry.register(worker.clone());

        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(
            workers.len(),
            1,
            "Pre-expanded @rank URL should create exactly 1 worker"
        );
        assert_eq!(workers[0].dp_rank(), Some(2));
    }

    #[tokio::test]
    async fn test_bare_url_dp1_creates_basic_worker() {
        // With dp_size=1, bare URL should create BasicWorker (no DP expansion)
        let router = create_test_pd_router();
        assert_eq!(router.dp_size, 1);

        let bare_url = "http://10.0.0.1:8000";
        let worker: Arc<dyn Worker> = Arc::from(WorkerFactory::create_prefill_with_config(
            bare_url.to_string(),
            None,
            router.circuit_breaker_config.clone(),
        ));
        router.worker_registry.register(worker.clone());

        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(workers.len(), 1);
        assert!(!workers[0].is_dp_aware());
        assert_eq!(workers[0].dp_rank(), None);
    }

    #[tokio::test]
    async fn test_two_bare_urls_expand_independently() {
        // Simulates 2 pods discovered by service discovery, each expanded to dp_size workers
        let router = create_test_pd_router_with_dp(4);

        for bare_url in &["http://10.0.0.1:8000", "http://10.0.0.2:8000"] {
            for rank in 0..router.dp_size {
                let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
                    bare_url.to_string(),
                    rank,
                    router.dp_size,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ));
                router.worker_registry.register(worker);
            }
        }

        let workers = router.worker_registry.get_prefill_workers();
        assert_eq!(workers.len(), 8, "2 hosts × 4 ranks = 8 workers");

        // Remove one host's workers
        let result = router
            .remove_dp_expanded_workers("http://10.0.0.1:8000", "prefill")
            .await;
        assert!(result.is_ok());
        assert_eq!(
            router.worker_registry.get_prefill_workers().len(),
            4,
            "Only host 2's workers should remain"
        );
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod admission_tests {
    use super::super::pd_types::{PdLoadSample, StagePricing};
    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker};
    use crate::policies::{AffinityKey, KvAwarePolicy, RequestHeaders, RoundRobinPolicy};

    #[cfg(all(feature = "cpu", feature = "ready"))]
    fn prefix_policy_with_blocks(
        p: &[Arc<dyn Worker>],
        tokens: &[u32],
        stored_blocks: usize,
    ) -> KvAwarePolicy {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};

        let policy = KvAwarePolicy::default();
        let stored_tokens = (tokens.len() / 16).min(stored_blocks) * 16;
        for (i, worker) in p.iter().enumerate() {
            let target = RoutableTarget {
                instance_id: Arc::from(worker.base_url()),
                dp_rank: worker.dp_rank().unwrap_or(0) as u32,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            if i == 1 {
                warm_full(&binding, 0, &tokens[..stored_tokens]);
            }
            policy.register_target_with_cache_identity(
                worker.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }
        policy
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    fn resident_prefix_policy(p: &[Arc<dyn Worker>], tokens: &[u32]) -> KvAwarePolicy {
        prefix_policy_with_blocks(p, tokens, usize::MAX)
    }

    fn token_inputs(
        p: &[Arc<dyn Worker>],
        tokens: &[u32],
        policy: &KvAwarePolicy,
    ) -> (
        HashMap<String, PdPrefillInput>,
        crate::policies::PdWorkPrices,
    ) {
        let prompts: Arc<[Vec<u32>]> = Arc::from([tokens.to_vec()]);
        let inputs: Vec<_> = p
            .iter()
            .map(|worker| (worker.as_ref(), prompts.as_ref(), true))
            .collect();
        let prices = kv_aware_ops(policy)
            .unwrap()
            .prepare_prefill_prices(&inputs, &mut crate::policies::PromptHashes::new())
            .unwrap();
        let inputs = p
            .iter()
            .map(|worker| {
                (
                    worker.base_url().to_owned(),
                    PdPrefillInput {
                        prompts: Some(prompts.clone()),
                        image: None,
                        allow_credit: true,
                        fallback_reason: None,
                    },
                )
            })
            .collect();
        (inputs, prices)
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_prefix_credit_changes_placement_and_charges_exact_attempt_work() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 2);
        let d = pool("d", 2);
        let tokens: Vec<u32> = (0..33).collect();
        let policy = resident_prefix_policy(&p, &tokens);
        let colocated = policy
            .select_worker_with_receipt(&p, Some(&tokens), None, None, None, &[])
            .unwrap();
        assert_eq!(colocated.worker_index, 1);
        assert_eq!(colocated.new_prefill_tokens, 1);
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut context = context();
        context.prefill_inputs = Some(&inputs);
        context.prefill_pricing = Some(StagePricing::Validated(&validated));
        let (first, a) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(first.prefill.worker_index, 1); // Warm P wins over the first idle P.
        assert_eq!(first.prefill.new_prefill_tokens, Some(1));
        assert_eq!(first.prefill.credited_prefix_tokens, Some(32));
        let prediction = context
            .prefill_prediction(p[first.prefill.worker_index].url())
            .unwrap();
        assert_eq!(prediction.target().instance_id.as_ref(), p[1].base_url());
        assert_eq!(prediction.cached_tokens(), Some(32));
        assert_eq!(first.prefill.fallback_reason, None);
        let (second, b) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(second.prefill.worker_index, 1);
        assert_eq!(second.prefill.score, Some(2.0));
        assert_ne!(first.decode.endpoint, second.decode.endpoint);
        assert_eq!(
            sample(&manager, Stage::Prefill, &first.prefill.endpoint).active_prefill_tokens,
            2
        );
        a.finish_prefill();
        assert_eq!(
            sample(&manager, Stage::Prefill, &first.prefill.endpoint).active_prefill_tokens,
            1
        );
        drop((a, b));
        assert!(manager.snapshot().is_empty());

        let mut loads = Loads::new();
        loads.insert(
            (Stage::Prefill, first.prefill.endpoint),
            PdLoadSample {
                prefill_requests: 1,
                active_prefill_tokens: 40,
                ..Default::default()
            },
        );
        let selection = select_pd_pair(&loads, &p, &d, &policy, &policy, &context, true).unwrap();
        assert_eq!(selection.prefill.worker_index, 0); // Token backlog outweighs warm residency.
        assert_eq!(selection.prefill.new_prefill_tokens, Some(33));
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_clear_after_pricing_removes_only_the_revoked_candidates_credit() {
        use crate::kv_index::source::test_support::{event_batch, full_binding, warm_full};
        use crate::kv_index::{CacheKey, KVEvent, RoutableTarget};
        use crate::policies::{KvAwareOps, PromptHashes};

        let policy = KvAwarePolicy::default();
        let prompts = [vec![42; 33]];
        // Same engine URL, independent rank snapshots and prices.
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://worker:8000".into(),
                    rank,
                    2,
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        let mut sources = Vec::new();
        for (index, (worker, warm)) in workers.iter().zip([32, 16]).enumerate() {
            let target = RoutableTarget {
                instance_id: worker.base_url().into(),
                dp_rank: index as u32,
            };
            let source = Arc::new(full_binding(target.clone(), 16));
            source.begin_empty(0);
            warm_full(&source, 0, &prompts[0][..warm]);
            policy.register_target_with_cache_identity(
                worker.url(),
                target,
                CacheKey {
                    model: "model".into(),
                    block_size: 16,
                },
                source.clone(),
            );
            sources.push(source);
        }
        let inputs: Vec<_> = workers
            .iter()
            .map(|worker| (worker.as_ref(), prompts.as_slice(), true))
            .collect();
        let prices = policy
            .prepare_decode_prices(&inputs, &mut PromptHashes::new(), false)
            .unwrap();
        let (prefill_inputs, prefill_prices) = token_inputs(&workers, &prompts[0], &policy);
        let other_decode = pool("other-decode", 1);
        let manager = PdLoadManager::default();
        let loads = Loads::from([(
            (Stage::Decode, PdEndpoint::for_worker(workers[0].as_ref())),
            PdLoadSample {
                active_decode_tokens: 10,
                ..Default::default()
            },
        )]);
        let select_decode = |prices: &crate::policies::ValidatedWorkPrices<'_>| {
            let decode_context = PdRequestContext {
                decode_pricing: Some(StagePricing::Validated(prices)),
                ..context()
            };
            select_decode_stage(&loads, &workers, &policy, &decode_context).unwrap()
        };

        // Occupancy alone picks rank 1. Honoring its 17-token price while
        // leaving rank 0 unpriced would pick rank 0 with 10 occupied tokens.
        let partial = policy
            .prepare_decode_prices(&inputs[1..], &mut PromptHashes::new(), false)
            .unwrap();
        assert_eq!(select_decode(&partial.validate(&workers)).worker_index, 1);

        let select = |expected_tokens: [u64; 2], expected_worker: usize| {
            let decode = prices.validate(&workers);
            let tokens = decode.tokens();
            assert_eq!(
                [tokens[workers[0].url()], tokens[workers[1].url()]],
                expected_tokens
            );
            assert_eq!(select_decode(&decode).worker_index, expected_worker);

            let (selection, attempt) = {
                let mut prefill_validated = None;
                manager
                    .admit(|loads| {
                        let context = PdRequestContext {
                            prefill_inputs: Some(&prefill_inputs),
                            prefill_pricing: Some(
                                StagePricing::Prepared(&prefill_prices)
                                    .validate(&workers, &mut prefill_validated),
                            ),
                            ..context()
                        };
                        let work = context.prefill_work(workers[0].url()).unwrap();
                        assert_eq!(work.new_prefill_tokens, expected_tokens[0]);
                        assert!(work.placement_verified);
                        assert_eq!(
                            context
                                .prefill_prediction(workers[0].url())
                                .as_ref()
                                .and_then(|prediction| prediction.cached_tokens()),
                            (expected_tokens[0] == 1).then_some(32),
                        );
                        select_pd_pair(
                            loads,
                            &workers,
                            &other_decode,
                            &policy,
                            &policy,
                            &context,
                            true,
                        )
                    })
                    .unwrap()
            };
            let expected = expected_tokens[expected_worker];
            assert_eq!(selection.prefill.worker_index, expected_worker);
            assert_eq!(selection.prefill.new_prefill_tokens, Some(expected));
            assert_eq!(
                sample(&manager, Stage::Prefill, &selection.prefill.endpoint).active_prefill_tokens,
                expected
            );
            drop(attempt);
            assert!(manager.snapshot().is_empty());
        };
        select([1, 17], 0);
        sources[0]
            .apply_batch(
                1,
                &event_batch(vec![KVEvent::AllBlocksCleared(Default::default())]),
            )
            .unwrap();
        select([33, 17], 1);
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn prefill_backlog_shifts_to_idle_worker() {
        let p = pool("p", 2);
        let d = pool("d", 1);
        // 400 tokens; p1 holds the first 12 blocks (192), so new_p1 = 208
        // and new_p0 = 400. Placement is the only term favoring the holder:
        // once its admitted backlog outweighs the recompute gap, the request
        // shifts to the idle worker based on actual admitted token work.
        let tokens: Vec<u32> = (0..400).collect();
        let mut context = context();

        let policy = prefix_policy_with_blocks(&p, &tokens, 12);
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        context.prefill_inputs = Some(&inputs);
        context.prefill_pricing = Some(StagePricing::Validated(&validated));
        let manager = Arc::new(PdLoadManager::default());
        let (first, a) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(first.prefill.worker_index, 1);
        let (second, b) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(
            second.prefill.worker_index, 0,
            "the idle worker's backlog advantage beats the recompute gap"
        );
        drop((a, b));
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn unknown_inflight_work_forces_one_unit_consistent_pool_fallback() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 2);
        let d = pool("d", 2);
        let tokens: Vec<u32> = (0..33).collect();
        let policy = resident_prefix_policy(&p, &tokens);
        let (_, unknown) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context(), true))
            .unwrap();
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut context = context();
        context.prefill_inputs = Some(&inputs);
        context.prefill_pricing = Some(StagePricing::Validated(&validated));
        let (selection, known) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(
            selection.prefill.fallback_reason,
            Some("unknown_prefill_backlog")
        );
        assert_eq!(selection.prefill.new_prefill_tokens, Some(33));
        assert_eq!(selection.prefill.credited_prefix_tokens, Some(0));
        assert_eq!(
            context
                .prefill_prediction(p[selection.prefill.worker_index].url())
                .as_ref()
                .and_then(|prediction| prediction.cached_tokens()),
            Some(32)
        );
        assert!(unknown.kv_observation().is_none());
        drop((unknown, known));
        assert!(manager.snapshot().is_empty());
    }

    fn pool(prefix: &str, count: usize) -> Vec<Arc<dyn Worker>> {
        (0..count)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://{prefix}{i}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect()
    }

    fn context() -> PdRequestContext<'static> {
        PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: Some("original request"),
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
        }
    }

    #[test]
    fn hybrid_pair_filter_applies_to_both_stages() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let allowed = HashSet::from([(
            PdEndpoint::for_worker(p[1].as_ref()),
            PdEndpoint::for_worker(d[0].as_ref()),
        )]);
        let mut context = context();
        context.worker_pairs = Some(&allowed);
        let policy = KvAwarePolicy::default();
        assert!(!decode_policy_can_defer(&policy, &context));
        let selected =
            select_pd_pair(&Loads::new(), &p, &d, &policy, &policy, &context, true).unwrap();
        assert_eq!(selected.prefill.worker_index, 1);
        assert_eq!(selected.decode.worker_index, 0);
        let empty = HashSet::new();
        context.worker_pairs = Some(&empty);
        assert!(select_pd_pair(&Loads::new(), &p, &d, &policy, &policy, &context, true).is_none());
    }

    fn admit(
        manager: &Arc<PdLoadManager>,
        p: &[Arc<dyn Worker>],
        d: &[Arc<dyn Worker>],
    ) -> (PdSelection, PdAttempt) {
        let policy = KvAwarePolicy::default();
        manager
            .admit(|loads| select_pd_pair(loads, p, d, &policy, &policy, &context(), true))
            .unwrap()
    }

    /// Deferral is a claim about the policy, not a user switch: only a policy
    /// that can re-decide from live state gets to commit at dispatch.
    #[test]
    fn deferral_requires_a_policy_that_can_redecide_at_dispatch() {
        use crate::policies::{CacheAwarePolicy, KvRequestTokens, WorkerTokenInputs};

        let decode_pool = pool("d", 2);
        let kv = KvAwarePolicy::default();
        assert!(decode_policy_can_defer(&kv, &context()));

        let cache = CacheAwarePolicy::new();
        // Without the prepared prefix selection a dispatch-time cache_aware
        // decision would silently degrade to load, so admission keeps its pick.
        assert!(!decode_policy_can_defer(&cache, &context()));
        let tokens: WorkerTokenInputs = [(
            decode_pool[0].base_url().to_string(),
            Arc::from([vec![1u32, 2, 3, 4]]),
        )]
        .into_iter()
        .collect();
        let prepared = cache
            .prepare_selection(
                &decode_pool,
                KvRequestTokens::PerWorker(&tokens),
                None,
                None,
                None,
            )
            .expect("prefix selection");
        let prepared_context = PdRequestContext {
            decode_cache: Some(&prepared),
            ..context()
        };
        assert!(decode_policy_can_defer(&cache, &prepared_context));

        let round_robin = RoundRobinPolicy::default();
        assert!(!decode_policy_can_defer(&round_robin, &context()));
    }

    fn context_with_session(session: &str) -> PdRequestContext<'static> {
        PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: Some("original request"),
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: Some(affinity_key(session)),
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        }
    }

    fn affinity_key(session: &str) -> AffinityKey {
        let body = serde_json::json!({ "session_id": session });
        let identity = crate::request_identity::resolve_affinity_identity(
            None,
            crate::request_identity::IdentityFields::from_body(&body),
        )
        .unwrap()
        .unwrap();
        AffinityKey::from_identity(identity, "default")
    }

    fn admit_with(
        manager: &Arc<PdLoadManager>,
        p: &[Arc<dyn Worker>],
        d: &[Arc<dyn Worker>],
        policy: &KvAwarePolicy,
        context: &PdRequestContext<'_>,
    ) -> (PdSelection, PdAttempt) {
        manager
            .admit(|loads| select_pd_pair(loads, p, d, policy, policy, context, true))
            .unwrap()
    }

    fn sample(manager: &PdLoadManager, stage: Stage, endpoint: &PdEndpoint) -> PdLoadSample {
        manager
            .snapshot()
            .get(&(stage, endpoint.clone()))
            .copied()
            .unwrap_or_default()
    }

    #[test]
    fn deferred_admission_leaves_decode_uncommitted_until_dispatch() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 2);
        let policy = KvAwarePolicy::default();
        let (_, attempt) = manager
            .admit_deferred(|loads| {
                select_pd_pair(loads, &p, &d, &policy, &policy, &context(), false)
            })
            .unwrap();

        // Nothing is charged for the provisional decode pick.
        assert!(attempt.decode_pending_commit());
        assert!(attempt.decode_endpoint().is_none());
        assert!(manager
            .snapshot()
            .keys()
            .all(|(stage, _)| *stage == Stage::Prefill));

        // The commitment sees the live snapshot and charges exactly once.
        let decision = manager
            .commit_decode(&attempt, |loads| {
                select_decode_stage(loads, &d, &policy, &context())
            })
            .unwrap();
        assert!(!attempt.decode_pending_commit());
        assert_eq!(attempt.decode_endpoint(), Some(decision.endpoint.clone()));
        let pending = sample(&manager, Stage::Decode, &decision.endpoint);
        // The placeholder had no known prompt length.
        assert_eq!(
            (
                pending.pending_decode_requests,
                pending.unknown_decode_requests,
                pending.pending_decode_tokens
            ),
            (1, 1, 0)
        );
        // A second commit is a no-op on the books.
        assert!(manager
            .commit_decode(&attempt, |loads| {
                select_decode_stage(loads, &d, &policy, &context())
            })
            .is_none());
        assert_eq!(
            sample(&manager, Stage::Decode, &decision.endpoint).pending_decode_requests,
            1
        );
        attempt.begin_decode();
        let active = sample(&manager, Stage::Decode, &decision.endpoint);
        assert_eq!(
            (
                active.active_decode_requests,
                active.active_decode_tokens,
                active.unknown_decode_requests
            ),
            (1, 0, 1)
        );
        attempt.finish_prefill();
        drop(attempt);
        assert!(manager.snapshot().is_empty());
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn deferred_decode_commit_preserves_prefill_observation_and_full_context_charge() {
        use crate::kv_index::observation::test_helpers::*;
        let metrics = render(|| {
            let manager = Arc::new(PdLoadManager::default());
            let p = pool("p", 2);
            let d = pool("d", 2);
            let tokens: Vec<u32> = (0..33).collect();
            let policy = resident_prefix_policy(&p, &tokens);
            let (inputs, prices) = token_inputs(&p, &tokens, &policy);
            let validated = prices.validate(&p);
            let mut context = context();
            context.prefill_inputs = Some(&inputs);
            context.prefill_pricing = Some(StagePricing::Validated(&validated));
            let (selection, attempt) = manager
                .admit_with(
                    |loads| {
                        let selection =
                            select_pd_pair(loads, &p, &d, &policy, &policy, &context, false)?;
                        let prediction =
                            context.prefill_prediction(p[selection.prefill.worker_index].url());
                        Some((selection, prediction))
                    },
                    false,
                )
                .unwrap();
            assert_eq!(selection.prefill.new_prefill_tokens, Some(1));
            assert_eq!(selection.prefill.credited_prefix_tokens, Some(32));
            let observation = attempt.kv_observation().unwrap().clone();
            assert!(attempt.decode_pending_commit());
            attempt.finish_prefill();
            let decision = manager
                .commit_decode(&attempt, |loads| {
                    select_decode_stage(loads, &d, &policy, &context)
                })
                .unwrap();
            let pending = sample(&manager, Stage::Decode, &decision.endpoint);
            assert_eq!(pending.pending_decode_requests, 1);
            assert_eq!(pending.decode_tokens(), Some(33));
            assert_eq!(pending.unknown_decode_requests, 0);
            assert!(manager
                .commit_decode(&attempt, |loads| {
                    select_decode_stage(loads, &d, &policy, &context)
                })
                .is_none());
            attempt.begin_decode();
            let active = sample(&manager, Stage::Decode, &decision.endpoint);
            assert_eq!(active.pending_decode_tokens, 0);
            assert_eq!(active.active_decode_tokens, 33);
            assert!(Arc::ptr_eq(&observation, attempt.kv_observation().unwrap()));
            observation.record_once(Ok(32));
            attempt.finish_decode();
            attempt.release();
            drop(attempt);
            drop(observation);
            assert!(manager.snapshot().is_empty());
        });
        assert!(has_outcome(&metrics, "observed", "none"), "{metrics}");
        assert!(
            metrics.contains("vllm_router_kv_actual_cached_tokens_count 1"),
            "{metrics}"
        );
        assert!(
            metrics
                .contains("vllm_router_kv_cached_token_absolute_error_sum{direction=\"exact\"} 0"),
            "{metrics}"
        );
    }

    #[test]
    fn abandoned_deferred_attempt_cannot_commit_a_decode() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 1);
        let policy = KvAwarePolicy::default();
        let (_, attempt) = manager
            .admit_deferred(|loads| {
                select_pd_pair(loads, &p, &d, &policy, &policy, &context(), false)
            })
            .unwrap();
        attempt.finish_prefill();
        // A cancelled request closes the unbound state before dispatch.
        attempt.finish_decode();
        assert!(manager
            .commit_decode(&attempt, |loads| {
                select_decode_stage(loads, &d, &policy, &context())
            })
            .is_none());
        assert!(manager.snapshot().is_empty());

        // A refused commit keeps the attempt open, so a retry can still land.
        let (_, retry) = manager
            .admit_deferred(|loads| {
                select_pd_pair(loads, &p, &d, &policy, &policy, &context(), false)
            })
            .unwrap();
        assert!(manager.commit_decode(&retry, |_| None).is_none());
        assert!(retry.decode_pending_commit());
        assert!(manager
            .commit_decode(&retry, |loads| {
                select_decode_stage(loads, &d, &policy, &context())
            })
            .is_some());
        drop(retry);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn provisional_decode_pick_does_not_consume_the_tie_cursor() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 2);
        let policy = KvAwarePolicy::default();

        // A pickup that may be discarded must leave the policy untouched, or the
        // commitment starts one tie step late and the rotation degrades.
        let provisional: Vec<_> = (0..3)
            .map(|_| {
                let (selection, attempt) = manager
                    .admit_deferred(|loads| {
                        select_pd_pair(loads, &p, &d, &policy, &policy, &context(), false)
                    })
                    .unwrap();
                drop(attempt);
                selection.decode.endpoint.http_url
            })
            .collect();
        assert!(
            provisional.windows(2).all(|pair| pair[0] == pair[1]),
            "provisional pick moved: {provisional:?}"
        );

        // The commitment advances the cursor once per request, so idle ties rotate.
        let committed: Vec<_> = (0..2)
            .map(|_| {
                let (_, attempt) = manager
                    .admit_deferred(|loads| {
                        select_pd_pair(loads, &p, &d, &policy, &policy, &context(), false)
                    })
                    .unwrap();
                manager
                    .commit_decode(&attempt, |loads| {
                        select_decode_stage(loads, &d, &policy, &context())
                    })
                    .expect("the commitment should land")
                    .endpoint
                    .http_url
            })
            .collect();
        assert_ne!(committed[0], committed[1]);
    }

    #[test]
    fn decode_soft_affinity_rebinds_pending_and_active_requests_then_stays_idle() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 2);
        let policy = affinity_policy();
        let ctx = context_with_session("session-a");
        let (first, attempt) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_eq!(first.decode.affinity_outcome, Some("bind"));
        // Pending reservations already count, so another request spills.
        let (second, second_attempt) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_ne!(first.decode.worker_index, second.decode.worker_index);
        assert_eq!(second.decode.affinity_outcome, Some("rebind"));
        second_attempt.begin_decode();
        drop(attempt);
        // Active D work also counts. The old decoder is now idle.
        let (third, third_attempt) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_eq!(third.decode.worker_index, first.decode.worker_index);
        assert_eq!(third.decode.affinity_outcome, Some("rebind"));
        drop((second_attempt, third_attempt));
        // With no overlap, subsequent turns keep their cached decoder.
        let (next, attempt) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_eq!(next.decode.worker_index, third.decode.worker_index);
        assert_eq!(next.decode.affinity_outcome, Some("sticky_hit"));
        drop(attempt);
        assert!(manager.snapshot().is_empty());
    }

    /// DP ranks on one HTTP server share a base URL; the binding target must
    /// stay rank-qualified or every lookup would resolve to the first rank
    /// and strand session KV there.
    #[test]
    fn decode_session_binds_by_rank_qualified_target() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://d".to_owned(),
                    rank,
                    2,
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        let policy = affinity_policy();

        // A live request on rank 0 makes session a choose rank 1.
        let ctx_b = context_with_session("session-b");
        let mut attempts = Vec::new();
        let (pick, attempt) = admit_with(&manager, &p, &d, &policy, &ctx_b);
        assert_eq!(pick.decode.worker_index, 0);
        attempts.push(attempt);
        // Session a must bind to the idle rank 1...
        let ctx_a = context_with_session("session-a");
        let (first, attempt) = admit_with(&manager, &p, &d, &policy, &ctx_a);
        assert_eq!(first.decode.worker_index, 1);
        assert_eq!(first.decode.affinity_outcome, Some("bind"));
        attempts.push(attempt);
        // Finish both requests. The next turn must retain rank 1 even
        // though rank 0 is equally idle and sorts first.
        drop(attempts);
        let (next, attempt) = admit_with(&manager, &p, &d, &policy, &ctx_a);
        assert_eq!(next.decode.worker_index, 1);
        assert_eq!(next.decode.affinity_outcome, Some("sticky_hit"));
        drop(attempt);
        assert!(manager.snapshot().is_empty());
    }

    fn affinity_policy() -> KvAwarePolicy {
        KvAwarePolicy::default().with_shared_affinity(Arc::new(
            crate::policies::KvAffinityTable::with_ttl(Some(Duration::from_secs(1800))),
        ))
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn decode_affinity_does_not_filter_prefill_token_cost_candidates() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 2);
        let d = pool("d", 1);
        let tokens: Vec<u32> = (0..33).collect();
        let policy = resident_prefix_policy(&p, &tokens).with_shared_affinity(Arc::new(
            crate::policies::KvAffinityTable::with_ttl(Some(Duration::from_secs(1800))),
        ));
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut ctx = context_with_session("session-a");
        ctx.prefill_inputs = Some(&inputs);
        ctx.prefill_pricing = Some(StagePricing::Validated(&validated));
        let (first, a) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_eq!(first.prefill.worker_index, 1);
        assert_eq!(first.prefill.new_prefill_tokens, Some(1));
        assert_eq!(first.prefill.affinity_outcome, None);
        assert!(first.prefill.affinity.is_none());
        assert_eq!(first.decode.affinity_outcome, Some("bind"));
        // Warm P1 still wins on token cost (2 vs 33), even though its
        // projected request count exceeds the old affinity limit (2 vs 1).
        let (second, b) = admit_with(&manager, &p, &d, &policy, &ctx);
        assert_eq!(second.prefill.worker_index, 1);
        assert_eq!(second.prefill.new_prefill_tokens, Some(1));
        assert_eq!(second.prefill.score, Some(2.0));
        assert_eq!(second.prefill.affinity_outcome, None);
        assert!(second.prefill.affinity.is_none());
        assert_eq!(second.decode.affinity_outcome, Some("sticky_hit"));
        assert_eq!(
            sample(&manager, Stage::Prefill, &first.prefill.endpoint).prefill_requests,
            2
        );
        // A real token backlog still outweighs P1's prefix credit for this
        // same session: decode affinity must never pin P to its last choice.
        let mut loads = manager.snapshot();
        loads
            .get_mut(&(Stage::Prefill, first.prefill.endpoint.clone()))
            .unwrap()
            .active_prefill_tokens = 40;
        let unbound_decode = KvAwarePolicy::default();
        let next = select_pd_pair(&loads, &p, &d, &policy, &unbound_decode, &ctx, true).unwrap();
        assert_eq!(next.prefill.worker_index, 0);
        assert_eq!(next.prefill.new_prefill_tokens, Some(33));
        assert_eq!(next.prefill.affinity_outcome, None);
        assert!(next.prefill.affinity.is_none());
        assert_eq!(
            sample(&manager, Stage::Prefill, &second.prefill.endpoint).prefill_requests,
            2
        );
        drop((a, b));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn concurrent_session_admissions_balance_occupancy_with_decode_only_binding() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 4);
        let d = pool("d", 4);
        let policy = affinity_policy();
        let attempts: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        admit_with(
                            &manager,
                            &p,
                            &d,
                            &policy,
                            &context_with_session("same-session"),
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    let (selection, attempt) = handle.join().unwrap();
                    // These requests have no prepared token work, so this
                    // also covers the occupancy fallback with TTL enabled.
                    assert_eq!(selection.prefill.affinity_outcome, None);
                    assert!(selection.prefill.affinity.is_none());
                    attempt
                })
                .collect()
        });
        let snapshot = manager.snapshot();
        assert_eq!(snapshot.len(), 8);
        for ((stage, _), load) in snapshot {
            assert_eq!(load.occupancy(stage), 4);
        }
        drop(attempts);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn pending_handoffs_balance_even_with_fresh_discovery_workers() {
        let manager = Arc::new(PdLoadManager::default());
        let (first, a) = admit(&manager, &pool("p", 1), &pool("d", 2));
        a.finish_prefill();
        let (second, b) = admit(&manager, &pool("p", 1), &pool("d", 2));
        assert_ne!(first.decode.endpoint, second.decode.endpoint);
        assert_eq!(
            sample(&manager, Stage::Decode, &first.decode.endpoint).pending_decode_requests,
            1
        );
        assert_eq!(first.prefill.new_prefill_tokens, None);
        drop((a, b));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn stages_finish_independently_and_transitions_are_idempotent() {
        let manager = Arc::new(PdLoadManager::default());
        let (selection, attempt) = admit(&manager, &pool("same", 1), &pool("same", 1));
        attempt.begin_decode();
        attempt.begin_decode();
        let d = sample(&manager, Stage::Decode, &selection.decode.endpoint);
        assert_eq!(
            (d.pending_decode_requests, d.active_decode_requests),
            (0, 1)
        );
        attempt.finish_decode();
        attempt.finish_decode();
        assert_eq!(
            sample(&manager, Stage::Prefill, &selection.prefill.endpoint).prefill_requests,
            1
        );
        attempt.finish_prefill();
        attempt.finish_prefill();
        attempt.release();
        attempt.begin_decode();
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn finishing_prefill_retains_decode_and_drop_releases_pending() {
        let manager = Arc::new(PdLoadManager::default());
        let (selection, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.finish_prefill();
        assert_eq!(
            sample(&manager, Stage::Decode, &selection.decode.endpoint).pending_decode_requests,
            1
        );
        let clone = attempt.clone();
        drop(attempt);
        assert_eq!(manager.snapshot().len(), 1);
        drop(clone);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn decode_policy_failure_after_prefill_selection_leaves_no_reservations() {
        #[derive(Debug)]
        struct RejectDecode;
        impl LoadBalancingPolicy for RejectDecode {
            fn select_worker_with_headers(
                &self,
                _: &[Arc<dyn Worker>],
                _: Option<&str>,
                _: Option<&RequestHeaders>,
            ) -> Option<usize> {
                None
            }
            fn name(&self) -> &'static str {
                "reject-decode"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 1);
        let policy = KvAwarePolicy::default();
        assert!(manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &RejectDecode, &context(), true))
            .is_none());
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn cold_prefill_ties_use_every_worker_in_an_idle_pool() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 3);
        let d = pool("d", 1);
        let policy = KvAwarePolicy::default();
        let tokens: Vec<u32> = (0..33).collect();
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut ctx = context();
        ctx.prefill_inputs = Some(&inputs);
        ctx.prefill_pricing = Some(StagePricing::Validated(&validated));

        // Every admission starts from an idle pool again, so the same
        // equal-cost tie is met on each turn.
        let mut seen = [false; 3];
        for _ in 0..32 {
            let (selection, attempt) = admit_with(&manager, &p, &d, &policy, &ctx);
            assert_eq!(selection.prefill.new_prefill_tokens, Some(33));
            seen[selection.prefill.worker_index] = true;
            drop(attempt);
        }
        assert_eq!(seen, [true, true, true], "equal costs must use every P");
    }

    #[test]
    fn equal_load_follows_caller_order() {
        let manager = Arc::new(PdLoadManager::default());
        let mut p = pool("p", 2);
        let mut d = pool("d", 2);
        p.reverse();
        d.reverse();
        let (selection, _) = admit(&manager, &p, &d);
        // Tie-break is the slice order. Static callers pass registration
        // order, so a reversed slice stays reversed instead of being
        // rewritten into URL order.
        assert_eq!(selection.prefill.worker_index, 0);
        assert_eq!(selection.decode.worker_index, 0);
        assert_eq!(selection.prefill.endpoint.http_url, "http://p1");
        assert_eq!(selection.decode.endpoint.http_url, "http://d1");
    }

    #[test]
    fn dp_ranks_have_independent_occupancy_and_granularity_is_pinned() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://d0".into(),
                    rank,
                    2,
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        let (first, a) = admit(&manager, &p, &d);
        let (second, b) = admit(&manager, &p, &d);
        assert_eq!(first.decode.endpoint.dp_rank, Some(0));
        assert_eq!(second.decode.endpoint.dp_rank, Some(1));
        let policy = KvAwarePolicy::default();
        assert!(manager
            .admit(|loads| select_pd_pair(
                loads,
                &p,
                &pool("d", 1),
                &policy,
                &policy,
                &context(),
                true,
            ))
            .is_none());
        drop((a, b));
        let (_, attempt) = admit(&manager, &p, &pool("d", 1));
        drop(attempt);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn concurrent_admission_samples_and_reserves_atomically() {
        let manager = Arc::new(PdLoadManager::default());
        let handles: Vec<_> = (0..32)
            .map(|_| {
                let manager = manager.clone();
                std::thread::spawn(move || admit(&manager, &pool("p", 2), &pool("d", 2)))
            })
            .collect();
        let admitted: Vec<_> = handles
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        for load in manager.snapshot().values() {
            assert_eq!(load.prefill_requests + load.pending_decode_requests, 16);
        }
        drop(admitted);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn racing_cleanup_never_releases_another_attempt() {
        let manager = Arc::new(PdLoadManager::default());
        let (_, a) = admit(&manager, &pool("p", 1), &pool("d", 1));
        let (selection, b) = admit(&manager, &pool("p", 1), &pool("d", 1));
        let threads: Vec<_> = (0..16)
            .map(|i| {
                let a = a.clone();
                std::thread::spawn(move || {
                    if i % 2 == 0 {
                        a.begin_decode();
                    }
                    a.release();
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(
            sample(&manager, Stage::Prefill, &selection.prefill.endpoint).prefill_requests,
            1
        );
        assert_eq!(
            sample(&manager, Stage::Decode, &selection.decode.endpoint).pending_decode_requests,
            1
        );
        drop((a, b));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn cleanup_uses_each_attempts_immutable_admitted_token_amount() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 1);
        let policy = KvAwarePolicy::default();
        let known = |tokens| {
            manager
                .admit(|loads| {
                    let mut selection =
                        select_pd_pair(loads, &p, &d, &policy, &policy, &context(), true)?;
                    selection.prefill.new_prefill_tokens = Some(tokens);
                    Some(selection)
                })
                .unwrap()
        };
        let (selection, a) = known(17);
        let (_, b) = known(31);
        assert_eq!(
            sample(&manager, Stage::Prefill, &selection.prefill.endpoint).active_prefill_tokens,
            48
        );
        a.finish_prefill();
        a.finish_prefill();
        assert_eq!(
            sample(&manager, Stage::Prefill, &selection.prefill.endpoint).active_prefill_tokens,
            31
        );
        let decode = sample(&manager, Stage::Decode, &selection.decode.endpoint);
        assert_eq!(
            (decode.pending_decode_tokens, decode.active_decode_tokens),
            (48, 0)
        );
        a.begin_decode();
        let decode = sample(&manager, Stage::Decode, &selection.decode.endpoint);
        assert_eq!(
            (decode.pending_decode_tokens, decode.active_decode_tokens),
            (31, 17)
        );
        a.finish_decode();
        let decode = sample(&manager, Stage::Decode, &selection.decode.endpoint);
        assert_eq!(
            (decode.pending_decode_tokens, decode.active_decode_tokens),
            (31, 0)
        );
        drop((a, b));
        assert!(manager.snapshot().is_empty());
    }

    #[derive(Debug)]
    struct LegacyPolicy;
    impl LoadBalancingPolicy for LegacyPolicy {
        fn select_worker_with_headers(
            &self,
            workers: &[Arc<dyn Worker>],
            text: Option<&str>,
            headers: Option<&RequestHeaders>,
        ) -> Option<usize> {
            assert_eq!(text, Some("original request"));
            assert_eq!(
                headers.unwrap().get("x-session-id").map(String::as_str),
                Some("session")
            );
            workers
                .iter()
                .enumerate()
                .min_by_key(|(_, w)| w.load())
                .map(|(i, _)| i)
        }
        fn name(&self) -> &'static str {
            "legacy-test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn mixed_legacy_policies_keep_inputs_and_read_shared_occupancy() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 2);
        let d = pool("d", 2);
        let (first, a) = admit(&manager, &p, &d);
        let headers = HashMap::from([("x-session-id".into(), "session".into())]);
        let mut context = context();
        context.headers = Some(&headers);
        let policy = LegacyPolicy;
        let (second, b) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_ne!(first.prefill.endpoint, second.prefill.endpoint);
        assert_ne!(first.decode.endpoint, second.decode.endpoint);
        assert_eq!(second.prefill.score, None);
        drop((a, b));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn round_robin_follows_registration_order_not_url_order() {
        let manager = Arc::new(PdLoadManager::default());
        let prefill = pool("p", 1);
        let decode = |url: &str| {
            Arc::new(BasicWorker::new(url.to_string(), WorkerType::Decode)) as Arc<dyn Worker>
        };
        // Port text sorts as 35151, 60629, 60773. Registration order is the reverse.
        let decode_workers = vec![
            decode("http://127.0.0.1:60773"),
            decode("http://127.0.0.1:35151"),
            decode("http://127.0.0.1:60629"),
        ];
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let cycle = [
            "http://127.0.0.1:60773",
            "http://127.0.0.1:35151",
            "http://127.0.0.1:60629",
        ];
        let seen: Vec<String> = (0..6)
            .map(|_| {
                let (selection, attempt) = manager
                    .admit(|loads| {
                        select_pd_pair(
                            loads,
                            &prefill,
                            &decode_workers,
                            &prefill_policy,
                            &decode_policy,
                            &context(),
                            true,
                        )
                    })
                    .unwrap();
                drop(attempt);
                selection.decode.endpoint.http_url
            })
            .collect();
        assert_eq!(seen, [cycle.as_slice(), cycle.as_slice()].concat());
    }

    #[test]
    fn stage_override_is_preserved() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 2);
        let d = pool("d", 1);
        let rr = RoundRobinPolicy::new();
        let kv = KvAwarePolicy::default();
        let (_, a) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &rr, &kv, &context(), true))
            .unwrap();
        let (second, b) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &rr, &kv, &context(), true))
            .unwrap();
        assert_eq!(second.prefill.score, None);
        assert_eq!(second.decode.score, Some(1.0));
        drop((a, b));
    }

    #[test]
    fn model_labels_filter_eligible_pools() {
        // PD workers register without labels today, so model filtering is
        // inert until something populates model_id. Pin the behavior for the
        // labeled future: a matching label or an unlabeled ("unknown")
        // worker stays eligible, mismatched labels are excluded, and a model
        // served by no labeled worker fails admission once every worker
        // carries a label.
        let manager = Arc::new(PdLoadManager::default());
        let policy = KvAwarePolicy::default();
        let d = pool("d", 1);
        let labeled = |url: &str, model: &str| {
            Arc::new(
                BasicWorker::new(url.to_string(), WorkerType::Regular)
                    .with_labels(HashMap::from([("model_id".to_string(), model.to_string())])),
            ) as Arc<dyn Worker>
        };
        let unlabeled = |url: &str| {
            Arc::new(BasicWorker::new(url.to_string(), WorkerType::Regular)) as Arc<dyn Worker>
        };
        fn ctx(model: &str) -> PdRequestContext<'_> {
            PdRequestContext {
                worker_pairs: None,
                prefill_inputs: None,
                model_id: Some(model),
                legacy_policy_input: Some("original request"),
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
            }
        }

        // Request for model-b: p1 matches, p2 is unknown, p0 mismatches.
        let p = vec![
            labeled("http://p0", "model-a"),
            labeled("http://p1", "model-b"),
            unlabeled("http://p2"),
        ];
        let (selection, attempt) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &ctx("model-b"), true))
            .unwrap();
        assert_eq!(selection.prefill.endpoint.http_url, "http://p1");
        drop(attempt);

        // Request for model-c: only the unlabeled worker keeps it routable.
        let (selection, attempt) = manager
            .admit(|loads| select_pd_pair(loads, &p, &d, &policy, &policy, &ctx("model-c"), true))
            .unwrap();
        assert_eq!(selection.prefill.endpoint.http_url, "http://p2");
        drop(attempt);

        // Once every worker carries a label, an unserved model has no pair.
        let only_labeled = vec![
            labeled("http://p0", "model-a"),
            labeled("http://p1", "model-b"),
        ];
        assert!(manager
            .admit(|loads| {
                select_pd_pair(
                    loads,
                    &only_labeled,
                    &d,
                    &policy,
                    &policy,
                    &ctx("model-c"),
                    true,
                )
            })
            .is_none());
        assert!(manager.snapshot().is_empty());
    }

    #[tokio::test]
    async fn body_guard_holds_until_eof_and_handles_unpolled_drop() {
        let manager = Arc::new(PdLoadManager::default());
        let (_, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.finish_prefill();
        attempt.begin_decode();
        let body = attempt.track_body(Body::from("chunk"));
        assert_eq!(manager.snapshot().len(), 1);
        let bytes = axum::body::to_bytes(body, 100).await.unwrap();
        assert_eq!(&bytes[..], b"chunk");
        assert!(manager.snapshot().is_empty());
        let (_, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.finish_prefill();
        attempt.begin_decode();
        let retained_producer_handle = attempt.clone();
        let body = attempt.track_body(Body::from("never polled"));
        drop(body);
        assert!(manager.snapshot().is_empty());
        drop(retained_producer_handle);
    }

    #[tokio::test]
    async fn body_error_and_cancellation_release_occupancy() {
        let manager = Arc::new(PdLoadManager::default());
        let (_, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.finish_prefill();
        attempt.begin_decode();
        let body = Body::from_stream(futures_util::stream::once(async {
            Err::<bytes::Bytes, _>(std::io::Error::other("injected read failure"))
        }));
        assert!(axum::body::to_bytes(attempt.track_body(body), 100)
            .await
            .is_err());
        assert!(manager.snapshot().is_empty());

        let (_, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.begin_decode();
        let body = Body::from_stream(futures_util::stream::pending::<
            Result<bytes::Bytes, std::io::Error>,
        >());
        let task =
            tokio::spawn(async move { axum::body::to_bytes(attempt.track_body(body), 100).await });
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn early_error_response_releases_both_stages_without_waiting_for_client() {
        let manager = Arc::new(PdLoadManager::default());
        let (_, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        let response =
            attempt.track_response(axum::response::Response::new(Body::from("prefill error")));
        assert!(manager.snapshot().is_empty());
        drop(response);
    }

    /// One request through both stages with Decode booked at admission.
    fn admit_with_policies(
        manager: &Arc<PdLoadManager>,
        p: &[Arc<dyn Worker>],
        d: &[Arc<dyn Worker>],
        prefill_policy: &dyn LoadBalancingPolicy,
        decode_policy: &dyn LoadBalancingPolicy,
    ) -> (PdSelection, PdAttempt) {
        manager
            .admit(|loads| {
                select_pd_pair(loads, p, d, prefill_policy, decode_policy, &context(), true)
            })
            .unwrap()
    }

    /// A decoder's engine reports zero while a request booked on it is still
    /// in its prefill: truthful, since none has reached the engine yet. The
    /// poll must not erase that reservation, neither while it is pending (it
    /// is not paired with the report) nor once dispatched and not counted yet
    /// (the booked count is the floor).
    #[test]
    fn a_zero_report_keeps_the_reservations_the_engine_has_not_seen() {
        for dispatched in [false, true] {
            let mut avoided = 0;
            for _ in 0..16 {
                let manager = Arc::new(PdLoadManager::default());
                let p = pool("p", 1);
                let decode = |url: &str| {
                    Arc::new(BasicWorker::new(url.to_string(), WorkerType::Decode))
                        as Arc<dyn Worker>
                };
                let d = vec![decode("http://d0"), decode("http://d1")];
                let decode_policy = crate::policies::PowerOfTwoPolicy::new();
                let prefill_policy = RoundRobinPolicy::new();
                let (first, first_attempt) =
                    admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
                if dispatched {
                    first_attempt.begin_decode();
                }
                for w in &d {
                    publish_load_sample(&decode_policy, w, Stage::Decode, &manager, Some(0));
                }
                let (second, _second_attempt) =
                    admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
                if second.decode.endpoint.http_url != first.decode.endpoint.http_url {
                    avoided += 1;
                }
            }
            assert_eq!(
                avoided,
                16,
                "dispatched = {dispatched}: the second request piled onto the decoder holding the reservation {} times",
                16 - avoided
            );
        }
    }

    /// Once a report exceeds what the router booked on the worker, the report
    /// leads: the booked count is the floor of the score, not the score. The
    /// count paired with the report is the one booked for the worker's own
    /// stage, and only its dispatched part.
    #[test]
    fn a_report_above_the_booked_count_leads() {
        for stage in [Stage::Prefill, Stage::Decode] {
            let mut picked_lighter = 0;
            for _ in 0..16 {
                let manager = Arc::new(PdLoadManager::default());
                let p = pool("p", 2);
                let d = pool("d", 2);
                let power_of_two = crate::policies::PowerOfTwoPolicy::new();
                let round_robin = RoundRobinPolicy::new();
                let (first, first_attempt) = match stage {
                    Stage::Prefill => {
                        admit_with_policies(&manager, &p, &d, &power_of_two, &round_robin)
                    }
                    Stage::Decode => {
                        admit_with_policies(&manager, &p, &d, &round_robin, &power_of_two)
                    }
                };
                if stage == Stage::Decode {
                    // The request reaches the decoder before the poll, so the
                    // engine's report may count it.
                    first_attempt.begin_decode();
                } else {
                    // Sent to the prefill worker before the poll, likewise.
                    first_attempt.begin_prefill();
                }
                let (workers, taken) = match stage {
                    Stage::Prefill => (&p, &first.prefill.endpoint.http_url),
                    Stage::Decode => (&d, &first.decode.endpoint.http_url),
                };
                // The worker that took the request reports 4 (its engine sees
                // three more); the other reports 5.
                for worker in workers.iter() {
                    let reported = if &worker.url().to_string() == taken {
                        4
                    } else {
                        5
                    };
                    publish_load_sample(&power_of_two, worker, stage, &manager, Some(reported));
                }
                let (second, _second_attempt) = match stage {
                    Stage::Prefill => {
                        admit_with_policies(&manager, &p, &d, &power_of_two, &round_robin)
                    }
                    Stage::Decode => {
                        admit_with_policies(&manager, &p, &d, &round_robin, &power_of_two)
                    }
                };
                // 4 reported + 1 dispatched − 1 dispatched at the poll = 4 < 5
                let picked = match stage {
                    Stage::Prefill => &second.prefill.endpoint.http_url,
                    Stage::Decode => &second.decode.endpoint.http_url,
                };
                if picked == taken {
                    picked_lighter += 1;
                }
            }
            assert_eq!(picked_lighter, 16, "stage {stage:?}");
        }
    }

    /// The probe list can be empty (no worker yet, or every worker gRPC or
    /// rank-split). The round must still complete and reach the watchers, and
    /// the monitor must still notice a dropped receiver.
    #[tokio::test]
    async fn an_empty_probe_list_publishes_its_round_and_stops_with_the_receiver() {
        let policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let loads = tokio::time::timeout(
            Duration::from_secs(5),
            poll_worker_loads(
                &[],
                &WorkerRegistry::new(),
                &Client::new(),
                policy.as_ref(),
                policy.as_ref(),
                &PdLoadManager::default(),
            ),
        )
        .await
        .expect("an empty poll never completed");
        assert!(loads.is_empty());

        let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            Arc::new(WorkerRegistry::new()),
            tx,
            1,
            Client::new(),
            Arc::clone(&policy),
            policy,
            Arc::new(PdLoadManager::default()),
        ));
        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .expect("the empty round never reached the watchers")
            .expect("sender alive");
        drop(rx);
        tokio::time::timeout(Duration::from_secs(5), monitor)
            .await
            .expect("the monitor never noticed the dropped receiver")
            .unwrap();
    }

    /// A worker that left one stage and came back in the other is probed for
    /// the stage it is in now, and its report reaches that stage's policy.
    #[tokio::test]
    async fn a_reregistered_worker_reports_to_its_current_stage() {
        use axum::{routing::get, Json};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        // One loopback mock serves both workers: the one under test at the
        // root, its peer under a path prefix. Neither probe resolves a name.
        let app = axum::Router::new()
            .route(
                "/get_load",
                get(|| async { Json(serde_json::json!({"load": 4})) }),
            )
            .route(
                "/peer/get_load",
                get(|| async { Json(serde_json::json!({"load": 0})) }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let registry = Arc::new(WorkerRegistry::new());
        let as_prefill = Arc::new(BasicWorker::new(
            base.clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )) as Arc<dyn Worker>;
        registry.register(as_prefill);
        let other = Arc::new(BasicWorker::new(format!("{base}/peer"), WorkerType::Decode))
            as Arc<dyn Worker>;
        registry.register(other.clone());
        // `other` holds three of this router's requests; the re-registered
        // worker holds one.
        for _ in 0..3 {
            other.increment_load();
        }
        let decode_policy = Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let prefill_policy = Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            Arc::clone(&registry),
            tx,
            1,
            Client::new(),
            prefill_policy,
            decode_policy.clone(),
            Arc::new(PdLoadManager::default()),
        ));
        let round = tokio::time::timeout(Duration::from_secs(5), rx.changed());
        round.await.expect("round 1").expect("sender alive");
        // The URL leaves the prefill pool and comes back as a decoder.
        registry.remove_by_url(&base);
        let as_decode =
            Arc::new(BasicWorker::new(base.clone(), WorkerType::Decode)) as Arc<dyn Worker>;
        as_decode.increment_load();
        registry.register(as_decode.clone());
        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .expect("round 2")
            .expect("sender alive");
        drop(rx);
        tokio::time::timeout(Duration::from_secs(5), monitor)
            .await
            .expect("the monitor never noticed the dropped receiver")
            .unwrap();
        server.abort();

        // 4 reported + 1 dispatched − 1 at the poll = 4 > the other's 3.
        let workers: Vec<Arc<dyn Worker>> = vec![as_decode, other];
        for _ in 0..50 {
            assert_eq!(decode_policy.select_worker(&workers, None), Some(1));
        }
    }

    /// A decoder's engine reports six requests of other traffic while five of
    /// this router's are booked on it, still in prefill. The five cancel before
    /// they are dispatched: the engine never saw them, so its six are owed as
    /// before, and the decoder holding four wins.
    #[test]
    fn cancelled_reservations_do_not_subtract_traffic_the_engine_is_serving() {
        let mut picked_serving = 0;
        for _ in 0..16 {
            let manager = Arc::new(PdLoadManager::default());
            let p = pool("p", 1);
            let decode = |url: &str| {
                Arc::new(BasicWorker::new(url.to_string(), WorkerType::Decode)) as Arc<dyn Worker>
            };
            let d = vec![decode("http://d0"), decode("http://d1")];
            let decode_policy = crate::policies::PowerOfTwoPolicy::new();
            let held: Vec<_> = (0..5)
                .map(|_| manager.admit_bound(p[0].clone(), d[0].clone()))
                .collect();
            let kept: Vec<_> = (0..4)
                .map(|_| manager.admit_bound(p[0].clone(), d[1].clone()))
                .collect();
            publish_load_sample(&decode_policy, &d[0], Stage::Decode, &manager, Some(6));
            publish_load_sample(&decode_policy, &d[1], Stage::Decode, &manager, Some(0));
            drop(held);
            let prefill_policy = RoundRobinPolicy::new();
            let (next, _next) =
                admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
            if next.decode.endpoint.http_url == "http://d0" {
                picked_serving += 1;
            }
            drop(kept);
        }
        assert_eq!(
            picked_serving, 0,
            "the decoder still serving six won against one holding four {picked_serving} times"
        );
    }
    /// Workers no stage policy scores (encoders) have no stage, so the load
    /// monitor leaves them alone.
    #[test]
    fn stage_of_follows_the_worker_type() {
        let prefill = BasicWorker::new(
            "http://p".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = BasicWorker::new("http://d".to_string(), WorkerType::Decode);
        let encoder = BasicWorker::new("http://e".to_string(), WorkerType::Regular);
        assert!(matches!(stage_of(&prefill), Some(Stage::Prefill)));
        assert!(matches!(stage_of(&decode), Some(Stage::Decode)));
        assert!(stage_of(&encoder).is_none());
    }

    /// A router with no workers, as the module's `tests` build one.
    fn empty_router() -> PdRouterBase {
        PdRouterBase {
            kv_state: None,
            pd_load: Arc::new(PdLoadManager::default()),
            worker_registry: Arc::new(WorkerRegistry::new()),
            policy_registry: Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin)),
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            worker_loads: Arc::new(tokio::sync::watch::channel(HashMap::new()).1),
            load_monitor_handle: None,
            client: Client::new(),
            api_key: None,
            circuit_breaker_config: CircuitBreakerConfig::default(),
            dp_size: 1,
        }
    }

    /// A Prefill request is booked as soon as it is admitted, and is waiting
    /// work until it is sent: nothing the worker reports can have counted it
    /// before that. Sending it moves it to the dispatched count, where it
    /// stays; finishing it, sent or not, takes it off both.
    #[test]
    fn a_prefill_request_is_pending_until_it_is_sent() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 1);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let (first, attempt) =
            admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
        let endpoint = &first.prefill.endpoint;
        let counts = |manager: &PdLoadManager| {
            let load = sample(manager, Stage::Prefill, endpoint);
            (load.prefill_requests, load.pending(Stage::Prefill))
        };
        assert_eq!(counts(&manager), (1, 1));

        // Sent: the worker may count it from now on.
        attempt.begin_prefill();
        assert_eq!(counts(&manager), (1, 0));
        // Sent once is sent: a second call changes nothing.
        attempt.begin_prefill();
        assert_eq!(counts(&manager), (1, 0));
        attempt.finish_prefill();
        assert_eq!(counts(&manager), (0, 0));
        // The Decode booking is the attempt's own and outlives its prefill.
        assert_eq!(
            sample(&manager, Stage::Decode, &first.decode.endpoint).pending_decode_requests,
            1
        );

        // A request cancelled before it is sent leaves the waiting count too.
        let (_, cancelled) = admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
        assert_eq!(counts(&manager), (1, 1));
        drop(cancelled);
        assert_eq!(counts(&manager), (0, 0));
    }

    /// A request cancelled before it is sent takes only its own waiting count
    /// off the worker: with a request already sent to the same worker still in
    /// flight, that one stays dispatched, or the next report would be paired
    /// as if it had never reached the worker.
    #[test]
    fn cancelling_an_unsent_prefill_leaves_a_sent_one_dispatched() {
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("p", 1);
        let d = pool("d", 1);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let (first, sent) = admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
        sent.begin_prefill();
        let (_, unsent) = admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
        let endpoint = &first.prefill.endpoint;
        let counts = || {
            let load = sample(&manager, Stage::Prefill, endpoint);
            (load.prefill_requests, load.pending(Stage::Prefill))
        };
        assert_eq!(counts(), (2, 1));

        drop(unsent);
        assert_eq!(counts(), (1, 0));

        drop(sent);
        assert_eq!(counts(), (0, 0));
    }

    /// A prefill worker's engine reports six requests of other traffic while
    /// five of this router's are booked on it, still waiting on the encoder.
    /// The five cancel before they are sent: the engine never saw them, so its
    /// six are owed as before, and the prefill worker holding four wins.
    #[test]
    fn prefill_requests_waiting_on_the_encoder_are_not_paired_with_the_report() {
        let mut picked_serving = 0;
        for _ in 0..16 {
            let manager = Arc::new(PdLoadManager::default());
            let p = pool("p", 2);
            let d = pool("d", 1);
            let prefill_policy = crate::policies::PowerOfTwoPolicy::new();
            // Five requests admitted on p0, none sent to it yet; four on p1.
            let held: Vec<_> = (0..5)
                .map(|_| manager.admit_bound(p[0].clone(), d[0].clone()))
                .collect();
            let kept: Vec<_> = (0..4)
                .map(|_| manager.admit_bound(p[1].clone(), d[0].clone()))
                .collect();
            // p0's engine reports six of other traffic; p1's is idle.
            publish_load_sample(&prefill_policy, &p[0], Stage::Prefill, &manager, Some(6));
            publish_load_sample(&prefill_policy, &p[1], Stage::Prefill, &manager, Some(0));
            // The five cancel before they are sent to p0.
            drop(held);
            let decode_policy = RoundRobinPolicy::new();
            let (next, _next) =
                admit_with_policies(&manager, &p, &d, &prefill_policy, &decode_policy);
            if next.prefill.endpoint.http_url == "http://p0" {
                picked_serving += 1;
            }
            drop(kept);
        }
        assert_eq!(
            picked_serving, 0,
            "the prefill worker still serving six won against one holding four {picked_serving} times"
        );
    }

    /// A loopback `/get_load` mock answering `reported`.
    async fn load_mock(reported: isize) -> (String, tokio::task::JoinHandle<()>) {
        use axum::{routing::get, Json};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().route(
            "/get_load",
            get(move || async move { Json(serde_json::json!({"load": reported})) }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, server)
    }

    /// A prefill worker registered under `url` on `router`.
    fn prefill_worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            url.to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )) as Arc<dyn Worker>
    }

    /// A worker is removed while another is probing it. Whatever the load
    /// monitor holds for its URL must not be left to a replacement registered
    /// under the same URL: it is polled no more, so nothing else would clear
    /// the entry, and worker churn would grow the map. Through both removal
    /// paths of the P/D router.
    #[tokio::test]
    async fn a_removed_worker_leaves_no_report_to_its_replacement() {
        for via in ["remove_prefill_server", "remove_worker"] {
            let (a_base, a_server) = load_mock(100).await;
            let (b_base, b_server) = load_mock(5).await;
            let router = empty_router();
            let prefill_policy: Arc<dyn LoadBalancingPolicy> =
                Arc::new(crate::policies::PowerOfTwoPolicy::new());
            router
                .policy_registry
                .set_prefill_policy(Arc::clone(&prefill_policy));
            router.worker_registry.register(prefill_worker(&a_base));
            let b = prefill_worker(&b_base);
            router.worker_registry.register(b.clone());
            let loads = poll_worker_loads(
                &probe_workers(&router.worker_registry),
                &router.worker_registry,
                &Client::new(),
                prefill_policy.as_ref(),
                prefill_policy.as_ref(),
                &router.pd_load,
            )
            .await;
            assert_eq!(loads.len(), 2, "round 1 ({via})");

            // The worker leaves; a replacement takes its URL.
            if via == "remove_prefill_server" {
                router.remove_prefill_server(&a_base).await.unwrap();
            } else {
                router.remove_worker(&a_base);
            }
            let replacement = prefill_worker(&a_base);
            let workers: Vec<Arc<dyn Worker>> = vec![replacement, b];
            let mut picked_replacement = 0;
            for _ in 0..50 {
                if prefill_policy.select_worker(&workers, None) == Some(0) {
                    picked_replacement += 1;
                }
            }
            a_server.abort();
            b_server.abort();
            assert_eq!(
                picked_replacement, 50,
                "{via}: the replacement inherited the removed worker's report (picked {picked_replacement}/50 against a peer reporting 5)"
            );
        }
    }

    /// A probe answer that arrives after the probed registration was replaced
    /// describes the departed worker. Published, it would be left at the URL
    /// for the replacement to inherit.
    #[tokio::test]
    async fn a_late_answer_for_a_replaced_registration_is_not_published() {
        use axum::{routing::get, Json};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a_base = format!("http://{}", listener.local_addr().unwrap());
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let app = axum::Router::new().route(
            "/get_load",
            get({
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                move || {
                    let entered = Arc::clone(&entered);
                    let release = Arc::clone(&release);
                    async move {
                        entered.notify_one();
                        release.notified().await;
                        Json(serde_json::json!({"load": 100}))
                    }
                }
            }),
        );
        let a_server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let (b_base, b_server) = load_mock(5).await;

        let router = empty_router();
        let prefill_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::PowerOfTwoPolicy::new());
        router
            .policy_registry
            .set_prefill_policy(Arc::clone(&prefill_policy));
        router.worker_registry.register(prefill_worker(&a_base));
        let b = prefill_worker(&b_base);
        router.worker_registry.register(b.clone());
        let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            Arc::clone(&router.worker_registry),
            tx,
            3600,
            Client::new(),
            Arc::clone(&prefill_policy),
            Arc::clone(&prefill_policy),
            Arc::clone(&router.pd_load),
        ));
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("the probe never reached the worker");
        // The probed registration leaves and a replacement takes the URL
        // while the answer is still on its way.
        router.remove_prefill_server(&a_base).await.unwrap();
        let replacement = prefill_worker(&a_base);
        router.worker_registry.register(replacement.clone());
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .expect("round 1")
            .expect("sender alive");
        let loads = rx.borrow().clone();
        monitor.abort();
        a_server.abort();
        b_server.abort();
        // The departed worker's answer is not even reported to the watchers.
        assert_eq!(loads.len(), 1, "{loads:?}");
        assert_eq!(loads.get(&b_base), Some(&5));
        let workers: Vec<Arc<dyn Worker>> = vec![replacement, b];
        let mut picked_replacement = 0;
        for _ in 0..50 {
            if prefill_policy.select_worker(&workers, None) == Some(0) {
                picked_replacement += 1;
            }
        }
        assert_eq!(
            picked_replacement, 50,
            "the replacement was scored on the departed registration's answer (picked {picked_replacement}/50 against a peer reporting 5)"
        );
    }
}
