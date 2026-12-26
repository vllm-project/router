//! Opt-in, one-way PD Program scheduling and response-lifetime settlement.
use super::dp_utils;
use super::pd_request_gate::{gate_key, Cost, Permit, RequestGates};
use super::pd_types::ProgramWork;
use super::pd_warm_remote::{PdResponseContext, PdWarmRemoteRuntime};
use super::program_adapter::{ProgramCompletion, StreamEnd};
use super::vllm_service_discovery::{ServiceRegistry, ServiceType};
use crate::core::{BasicWorker, DPAwareWorker, Worker, WorkerRegistry, WorkerType};
use crate::kv_index::KvIndexSupervisor;
use crate::program_core::binding::ProgramTargetEligibility;
use crate::program_core::{
    max_prometheus_gauge, sum_prometheus_gauge, BackendObservationProvider, ProgramDispatch,
    ProgramIdentity, ProgramSchedulerConfig, ProgramTarget, ScheduleError,
    VllmMetricsObservationProvider,
};
use crate::routers::program::ProgramScheduler;
use crate::server::AppContext;
use crate::token_estimator::{MomentumTokenEstimator, TokenEstimateScope};
use axum::{
    body::Body,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::warn;

#[derive(Debug)]
pub(super) struct PdProgramRuntime {
    pub scheduler: Arc<ProgramScheduler>,
    pub execution: PdProgramExecution,
    estimator: Arc<MomentumTokenEstimator>,
    observer: tokio::task::AbortHandle,
    kv_observer: Option<tokio::task::AbortHandle>,
    prefill_observer: Option<tokio::task::AbortHandle>,
}

/// Capabilities carried across the dispatch boundary. A transport can check
/// an attempt and wait for a worker, but cannot enqueue or complete a turn.
#[derive(Debug)]
pub(super) struct PdProgramExecution {
    pub observations: PdObservations,
    pub warm_remote: Option<Arc<PdWarmRemoteRuntime>>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub discovery: bool,
    prefill_gates: Arc<Mutex<HashMap<String, Arc<Semaphore>>>>,
    prefill_limit: usize,
    decode_gates: RequestGates,
    decode_priority_chunk_tokens: u32,
    pub needs_decode_priority_cost: bool,
    pub worker_check_interval: Duration,
    pub reserve_prefill_work: bool,
    pub prefill_recompute_weight: u32,
    pub guarded_local_prefill: bool,
    queue_timeout: Duration,
}

/// Response bodies outlive the request handler and need fresh measurements
/// and attempt checks without access to the scheduling write API.
#[derive(Debug, Clone)]
pub(super) struct PdObservations(Arc<ProgramScheduler>);

impl PdObservations {
    pub fn dispatch_is_current(&self, dispatch: &ProgramDispatch) -> bool {
        self.0.dispatch_is_current(dispatch)
    }

    pub fn pd_rank_load(&self, target: &str) -> Option<usize> {
        self.0.pd_rank_load(target)
    }

    pub fn pd_prefill_load(&self, target: &str) -> Option<usize> {
        self.0.pd_prefill_load(target)
    }

    pub fn pd_prefill_kv_usage(&self, target: &str) -> Option<f64> {
        self.0.pd_prefill_kv_usage(target)
    }

    pub fn pd_ttl_factors(&self, target: &str) -> (Vec<f64>, usize, f64) {
        self.0.pd_ttl_factors(target)
    }

    pub fn pd_fitted_ttl(&self, target: &str, tokens: usize) -> Option<Duration> {
        self.0.pd_fitted_ttl(target, tokens)
    }

    pub fn pd_explicit_ttl_enabled(&self) -> bool {
        self.0.pd_explicit_ttl_enabled()
    }
}

impl PdProgramRuntime {
    pub fn new(
        ctx: &Arc<AppContext>,
        services: Arc<ServiceRegistry>,
        discovery: bool,
    ) -> Result<Option<Self>, String> {
        let Some(config) = ctx.router_config.program_scheduling.as_ref() else {
            return Ok(None);
        };
        let warm_remote = config
            .pd
            .warm_remote_enabled()
            .then(|| Arc::new(PdWarmRemoteRuntime::new(config.pd.clone())));
        if let Some(warm_remote) = &warm_remote {
            warm_remote.set_event_tracking(config.pd.kv_events);
        }
        let observer_warm_remote = warm_remote.clone();
        let scheduler = Arc::new(ProgramScheduler::new(
            ProgramSchedulerConfig::from_program_config(config, true),
        ));
        let observation_scheduler = scheduler.clone();
        let workers = ctx.worker_registry.clone();
        let dp_size = ctx.router_config.intra_node_data_parallel_size;
        let provider = VllmMetricsObservationProvider::new(
            ctx.client.clone(),
            ctx.router_config.api_key.clone(),
        )
        .with_metrics_base_urls(scheduler.metrics_base_urls());
        let mut default_headers = HeaderMap::new();
        if let Some(key) = &ctx.router_config.api_key {
            if let Ok(value) = format!("Bearer {key}").parse() {
                default_headers.insert(axum::http::header::AUTHORIZATION, value);
            }
        }
        let kv_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .default_headers(default_headers)
            .build()
            .map_err(|error| format!("PD KV client initialization failed: {error}"))?;
        let kv_workers_registry = workers.clone();
        let kv_services = services.clone();
        let kv_interval = scheduler.metrics_interval().max(Duration::from_secs(1));
        let kv_warm_remote = warm_remote.clone();
        let kv_observer = if config.pd.kv_events {
            Some(
                tokio::spawn(async move {
                    let (supervisor, mut signals) = KvIndexSupervisor::new_observer(kv_client);
                    let mut previous = BTreeSet::new();
                    let mut subscribed = BTreeSet::new();
                    let mut loss_epoch = crate::kv_index::signal_loss_epoch();
                    let mut interval = tokio::time::interval(kv_interval);
                    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    loop {
                        interval.tick().await;
                        while let Ok(signal) = signals.try_recv() {
                            use crate::kv_index::IngestionSignal;
                            if let Some(warm_remote) = &kv_warm_remote {
                                let (source, rank) = match signal {
                                    IngestionSignal::Invalidated {
                                        source, dp_rank, ..
                                    } => (source, Some(dp_rank as usize)),
                                    IngestionSignal::Gap { source, .. }
                                    | IngestionSignal::IncarnationReset { source, .. } => {
                                        (source, None)
                                    }
                                };
                                for url in supervisor.worker_urls_for_source(&source) {
                                    warm_remote.invalidate_target(&url, rank);
                                }
                            }
                        }
                        let current_loss = crate::kv_index::signal_loss_epoch();
                        if current_loss != loss_epoch {
                            if let Some(warm_remote) = &kv_warm_remote {
                                warm_remote.invalidate_all();
                            }
                            loss_epoch = current_loss;
                        }
                        let urls = all_worker_bases(&kv_workers_registry, &kv_services, discovery);
                        for removed in previous.difference(&urls) {
                            if let Some(warm_remote) = &kv_warm_remote {
                                warm_remote.invalidate_target(removed, None);
                            }
                        }
                        refresh_kv_workers(&supervisor, &mut previous, &mut subscribed, urls).await;
                    }
                })
                .abort_handle(),
            )
        } else {
            None
        };
        let pressure_workers = workers.clone();
        let pressure_services = services.clone();
        let pressure_client = ctx.client.clone();
        let pressure_urls = scheduler.metrics_base_urls();
        let pressure_scheduler = scheduler.clone();
        let pressure_interval =
            Duration::from_secs_f64(config.pd.prefill_kv_window_seconds.max(1.0));
        let prefill_observer = if config.pd.prefill_kv_high_watermark > 0.0 || warm_remote.is_some()
        {
            Some(
                tokio::spawn(async move {
                    let mut interval = tokio::time::interval(pressure_interval);
                    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    loop {
                        interval.tick().await;
                        let mut kv_pressure: Option<f64> = None;
                        for url in
                            prefill_base_urls(&pressure_workers, &pressure_services, discovery)
                        {
                            let metrics_url = pressure_urls.get(&url).unwrap_or(&url);
                            let endpoint = format!("{}/metrics", metrics_url.trim_end_matches('/'));
                            let text = match pressure_client
                                .get(endpoint)
                                .timeout(Duration::from_secs(2))
                                .send()
                                .await
                            {
                                Ok(response) if response.status().is_success() => {
                                    response.text().await.ok()
                                }
                                _ => None,
                            };
                            let Some(text) = text else { continue };
                            let usage = max_prometheus_gauge(&text, "vllm:kv_cache_usage_perc");
                            let running = sum_prometheus_gauge(&text, "vllm:num_requests_running")
                                .and_then(|n| usize::try_from(n).ok());
                            if usage.is_some() || running.is_some() {
                                pressure_scheduler.observe_prefill_target(&url, usage, running);
                            }
                            if let Some(usage) = usage {
                                kv_pressure = Some(
                                    kv_pressure.map_or(usage, |current: f64| current.max(usage)),
                                );
                            }
                        }
                        if let Some(usage) = kv_pressure {
                            pressure_scheduler.observe_prefill_kv_usage(usage);
                        }
                    }
                })
                .abort_handle(),
            )
        } else {
            None
        };
        let prefill_gates = Arc::new(Mutex::new(HashMap::<String, Arc<Semaphore>>::new()));
        let observer_gates = prefill_gates.clone();
        let prefill_limit = config.pd.max_prefill_requests_per_target;
        let observer = tokio::spawn(async move {
            let mut interval = tokio::time::interval(observation_scheduler.metrics_interval());
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let targets = decode_targets(&workers, &services, discovery, dp_size);
                if let Some(warm_remote) = &observer_warm_remote {
                    warm_remote.retain_sources(&targets);
                }
                for pool in observation_scheduler.model_pools() {
                    observation_scheduler.sync_targets(&pool, &targets);
                }
                let mut epoch = observation_scheduler.begin_observation(&targets);
                if discovery {
                    let mut owners = decode_registration_owners(&services, dp_size);
                    epoch.guard_sources(|id| {
                        let owner = owners.remove(id)?;
                        Some(move || owner.strong_count() > 0)
                    });
                } else {
                    super::program_adapter::guard_registered_samples(
                        &mut epoch,
                        &workers,
                        WorkerType::Decode,
                    );
                }
                let (observations, failures) = provider.observe(&targets).await;
                for failure in failures {
                    warn!(error = %failure.error, "PD metrics scrape failed");
                }
                observation_scheduler.apply_observations(epoch, observations);
                observation_scheduler.tick();
                let live_prefill: BTreeSet<String> = if discovery {
                    services
                        .get_prefill_instances()
                        .iter()
                        .map(|(url, _)| gate_key(&discovered_target(url).id))
                        .collect()
                } else {
                    workers
                        .get_prefill_workers()
                        .iter()
                        .map(|w| gate_key(w.url()))
                        .collect()
                };
                observer_gates.lock().retain(|id, gate| {
                    live_prefill.contains(id)
                        || Arc::strong_count(gate) > 1
                        || gate.available_permits() != prefill_limit
                });
            }
        })
        .abort_handle();
        Ok(Some(Self {
            execution: PdProgramExecution {
                observations: PdObservations(scheduler.clone()),
                warm_remote,
                worker_registry: ctx.worker_registry.clone(),
                discovery,
                prefill_gates,
                prefill_limit: config.pd.max_prefill_requests_per_target,
                decode_gates: RequestGates::new(
                    config.pd.max_decode_requests_per_target,
                    config.pd.decode_priority_max_wait_seconds,
                ),
                decode_priority_chunk_tokens: config.pd.decode_priority_chunk_tokens,
                guarded_local_prefill: config.pd.guarded_local_prefill,
                worker_check_interval: scheduler.metrics_interval().min(Duration::from_millis(100)),
                needs_decode_priority_cost: config.pd.decode_priority_max_wait_seconds > 0,
                reserve_prefill_work: config.pd.reserve_prefill_work,
                prefill_recompute_weight: config.pd.prefill_recompute_weight,
                queue_timeout: Duration::from_secs_f64(config.queue_timeout_seconds),
            },
            scheduler,
            estimator: Arc::new(MomentumTokenEstimator::default()),
            observer,
            kv_observer,
            prefill_observer,
        }))
    }

    pub async fn acquire(
        &self,
        headers: Option<&HeaderMap>,
        request: &Value,
        path: &str,
        (targets, eligibility): (&[ProgramTarget], Option<Arc<dyn ProgramTargetEligibility>>),
        prepared_prompts: Option<&[Vec<u32>]>,
        scorer: Option<&dyn crate::program_scheduling::SessionRankScorer>,
    ) -> Result<Option<ProgramCompletion>, ScheduleError> {
        let pool = model_pool(headers, request, eligibility.is_some());
        let Some(mut identity) = ProgramIdentity::from_request_with_enable_key(
            headers,
            Some(request),
            Some(&pool),
            self.scheduler.enable_key(),
        )?
        else {
            return Ok(None);
        };
        if eligibility
            .as_ref()
            .is_some_and(|eligibility| !targets.iter().any(|target| eligibility.allows(&target.id)))
        {
            return Err(ScheduleError::NoTargets);
        }
        // The whole request includes templates, tools and multimodal envelopes.
        // HTTP token estimation is advisory; engine physical limits remain authoritative.
        let prepared_tokens = prepared_prompts.map(|batch| batch.iter().map(Vec::len).sum());
        let (tokens, calibration) = if let Some(tokens) =
            prepared_tokens.or_else(|| explicit_completion_tokens(request, path))
        {
            // gRPC has already truncated the prompt to the dispatched IDs.
            // A flat HTTP token-ID prompt is also tokenized. Counting its JSON
            // digits over-reserves admission and can strand first-turn waiters.
            // Empty calibration input keeps this exact count from changing the
            // byte estimator used for text/chat requests in the same pool.
            let (_, calibration) = self
                .estimator
                .estimate(TokenEstimateScope::new(&pool, path), "");
            (tokens, calibration)
        } else {
            let input = serde_json::to_string(request).unwrap_or_default();
            self.estimator
                .estimate(TokenEstimateScope::new(&pool, path), &input)
        };
        let default_output = self.scheduler.decode_buffer_tokens();
        reserve_output_budget(
            &mut identity,
            request,
            path,
            default_output,
            prepared_tokens.is_some(),
        );
        let routing_text = self
            .scheduler
            .uses_cache_aware_binding()
            .then(|| program_prefix(request, path, prepared_prompts));
        self.scheduler.sync_targets(identity.model_pool(), targets);
        let dispatch = self
            .scheduler
            .acquire_with_scorer(
                identity,
                crate::program_core::ContextTokens::estimated(tokens),
                targets,
                routing_text,
                scorer,
                eligibility,
            )
            .await?;
        Ok(Some(ProgramCompletion::new(
            self.scheduler.clone(),
            dispatch,
            self.estimator.clone(),
            calibration,
        )))
    }
}

impl PdProgramExecution {
    /// Admission and P consume the same budget, including a pre-output retry.
    pub fn queue_deadline(&self, dispatch: &ProgramDispatch) -> tokio::time::Instant {
        let arrival = dispatch.request_arrived_at();
        arrival
            .checked_add(self.queue_timeout)
            .unwrap_or(arrival)
            .into()
    }

    /// Some paths reuse a permit or run only D. Check the same deadline
    /// after asynchronous preparation, before starting work or a fresh attempt.
    pub fn check_queue_budget(&self, dispatch: &ProgramDispatch) -> Result<(), ScheduleError> {
        check_queue_deadline(self.queue_deadline(dispatch))
    }

    pub async fn reserve_decode(
        &self,
        dispatch: &ProgramDispatch,
        work: ProgramWork,
    ) -> Result<Option<Arc<Permit>>, ScheduleError> {
        if !self.decode_gates.enabled() {
            return Ok(None);
        }
        let remaining = self
            .queue_deadline(dispatch)
            .saturating_duration_since(tokio::time::Instant::now());
        // Reuse admission's estimate for ordering when HTTP text has no measured cost.
        let context = work.context_tokens.or_else(|| {
            self.needs_decode_priority_cost
                .then(|| dispatch.context_tokens() as u64)
        });
        let cost = Cost::new(
            work.missing_tokens.or(context),
            context,
            self.decode_priority_chunk_tokens,
        );
        self.decode_gates
            .acquire(
                &dispatch.target_id,
                cost,
                Some(dispatch.request_arrived_at()),
                remaining,
            )
            .await
            .map(|permit| Some(Arc::new(permit)))
    }

    pub async fn reserve_prefill(
        &self,
        worker_id: &str,
        dispatch: &ProgramDispatch,
    ) -> Result<OwnedSemaphorePermit, ScheduleError> {
        self.check_queue_budget(dispatch)?;
        let deadline = self.queue_deadline(dispatch);
        let key = gate_key(worker_id);
        let gate = self
            .prefill_gates
            .lock()
            .entry(key)
            .or_insert_with(|| Arc::new(Semaphore::new(self.prefill_limit)))
            .clone();
        within_queue_deadline(deadline, gate.acquire_owned())
            .await?
            .map_err(|_| ScheduleError::NoTargets)
    }
}

pub(super) async fn within_queue_deadline<T>(
    deadline: tokio::time::Instant,
    prepare: impl std::future::Future<Output = T>,
) -> Result<T, ScheduleError> {
    check_queue_deadline(deadline)?;
    let prepared = tokio::time::timeout_at(deadline, prepare)
        .await
        .map_err(|_| ScheduleError::QueueTimeout)?;
    // A future can be ready on the same poll as the deadline.
    check_queue_deadline(deadline)?;
    Ok(prepared)
}

pub(super) fn check_queue_deadline(deadline: tokio::time::Instant) -> Result<(), ScheduleError> {
    if tokio::time::Instant::now() >= deadline {
        return Err(ScheduleError::QueueTimeout);
    }
    Ok(())
}

async fn refresh_kv_workers(
    supervisor: &KvIndexSupervisor,
    previous: &mut BTreeSet<String>,
    subscribed: &mut BTreeSet<String>,
    urls: BTreeSet<String>,
) {
    for removed in previous.difference(&urls) {
        supervisor.on_worker_removed(removed);
        subscribed.remove(removed);
    }
    // Discovery can fail or soft-skip while an engine starts. Only successful
    // subscriptions are complete; other registered workers are retried later.
    let pending = urls.difference(subscribed).cloned().collect::<Vec<_>>();
    for worker in pending {
        match supervisor.on_worker_added(&worker).await {
            Ok(info) if info.cache_key.is_some() && !info.ranks.is_empty() => {
                subscribed.insert(worker);
            }
            Ok(_) => {}
            Err(error) => warn!(%error, "PD KV discovery failed"),
        }
    }
    *previous = urls;
}

pub(super) fn explicit_completion_tokens(request: &Value, path: &str) -> Option<usize> {
    if path != "/v1/completions" {
        return None;
    }
    let tokens = request.get("prompt")?.as_array()?;
    if tokens.is_empty() {
        return None;
    }
    let valid_id = |token: &Value| token.as_u64().is_some_and(|id| id <= u32::MAX as u64);
    if tokens.iter().all(valid_id) {
        return Some(tokens.len());
    }
    let mut total = 0usize;
    for prompt in tokens {
        let prompt = prompt.as_array()?;
        if !prompt.iter().all(valid_id) {
            return None;
        }
        total = total.saturating_add(prompt.len());
    }
    Some(total)
}

fn completion_prompt_count(request: &Value, path: &str) -> usize {
    if path != "/v1/completions" {
        return 1;
    }
    match request.get("prompt").and_then(Value::as_array) {
        Some(prompts)
            if prompts
                .first()
                .is_some_and(|prompt| prompt.is_string() || prompt.is_array()) =>
        {
            prompts.len()
        }
        _ => 1,
    }
}

fn reserve_output_budget(
    identity: &mut ProgramIdentity,
    request: &Value,
    path: &str,
    default_output: usize,
    grpc: bool,
) {
    let wire_limit = request
        .get("max_completion_tokens")
        .or_else(|| request.get("max_tokens"))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        // GenerateStream encodes both omission and zero as max_new_tokens = 0.
        .filter(|&n| !grpc || n != 0);
    let choices = request.get("n").and_then(Value::as_u64).unwrap_or(1).max(1);
    let best_of = if path == "/v1/completions" {
        request
            .get("best_of")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1)
    } else {
        1
    };
    // `n` returns choices and `best_of` samples candidates; both consume an
    // independent output budget. Without a wire limit the configured decode
    // buffer is the per-choice fallback, so multiply it by the choice count.
    // Saturate instead of wrapping: an impossible budget must fail closed at
    // admission, not under-reserve.
    let choices = usize::try_from(choices.max(best_of)).unwrap_or(usize::MAX);
    let prompt_count = completion_prompt_count(request, path);
    if wire_limit.is_some() || choices > 1 || prompt_count > 1 {
        identity.reserve_pd_output(
            wire_limit
                .unwrap_or(default_output)
                .saturating_mul(choices)
                .saturating_mul(prompt_count),
        );
    }
}

impl Drop for PdProgramRuntime {
    fn drop(&mut self) {
        self.observer.abort();
        if let Some(observer) = &self.kv_observer {
            observer.abort();
        }
        if let Some(observer) = &self.prefill_observer {
            observer.abort();
        }
    }
}

/// HTTP uses the protocol's content key, ignoring generation options. Prepared
/// requests must use exactly the post-truncation token sequence sent to the Engine.
pub(super) fn program_prefix(request: &Value, path: &str, prepared: Option<&[Vec<u32>]>) -> String {
    use crate::protocols::spec::cache_routing;
    match prepared {
        None => cache_routing::for_route(request, path),
        Some(batch) => batch
            .first()
            .map_or_else(String::new, |ids| cache_routing::token_ids(ids)),
    }
}

fn model_pool(
    headers: Option<&HeaderMap>,
    request: &Value,
    distinguish_missing_model: bool,
) -> String {
    // Isolate credentials without retaining or logging them. With gateway auth,
    // deploy one authoritative Router shard per authenticated tenant/pool.
    let principal = headers
        .and_then(|h| h.get(axum::http::header::AUTHORIZATION))
        .map(|v| v.as_bytes())
        .unwrap_or_default();
    let model = request.get("model").and_then(Value::as_str);
    let mut digest = Sha256::new();
    digest.update((principal.len() as u64).to_le_bytes());
    digest.update(principal);
    // Model-aware admission can use any worker when no model is named. Its
    // eligibility differs from an explicit model named "default".
    digest.update(match model {
        Some(model) => model.as_bytes(),
        None if distinguish_missing_model => &[0xff],
        None => b"default",
    });
    format!("pd:{:x}", digest.finalize())
}

pub(super) fn worker_target(worker: &Arc<dyn Worker>) -> ProgramTarget {
    let (base_url, rank) = dp_utils::parse_worker_url(worker.url());
    ProgramTarget {
        id: worker.url().to_string(),
        base_url,
        dp_rank: worker.dp_rank().or(rank),
    }
}

pub(super) fn discovered_target(address: &str) -> ProgramTarget {
    let url = if address.starts_with("http://") || address.starts_with("https://") {
        address.to_string()
    } else {
        format!("http://{address}")
    };
    let (base_url, dp_rank) = dp_utils::parse_worker_url(&url);
    ProgramTarget {
        id: url,
        base_url,
        dp_rank,
    }
}

/// Explicit rank selection keeps discovered internal DP D affinity independent of P.
pub(super) fn discovered_decode_instances(
    services: &ServiceRegistry,
    configured_dp: usize,
) -> Vec<(String, String)> {
    decode_instance_entries(
        services.get_instance_snapshots(ServiceType::Decode),
        configured_dp,
    )
    .into_iter()
    .map(|(address, zmq, _)| (address, zmq))
    .collect()
}

/// Build the decode worker bound by the scheduler, using the same rank
/// expansion and DP-size fallback as the candidate list it was chosen from.
pub(super) fn discovered_decode_worker(
    services: &ServiceRegistry,
    configured_dp: usize,
    target_id: &str,
) -> Option<Arc<dyn Worker>> {
    let (address, owner, size) =
        decode_instance_entries(services.registrations(ServiceType::Decode), configured_dp)
            .into_iter()
            .find(|(url, _, _)| discovered_target(url).id == target_id)?;
    let (base, rank) = dp_utils::parse_worker_url(&address);
    let url = if base.starts_with("http://") || base.starts_with("https://") {
        base.clone()
    } else {
        format!("http://{base}")
    };
    Some(match rank {
        // DPAwareWorker strips the `@rank` suffix from dispatched URLs, so the
        // bound rank survives endpoint construction.
        Some(rank) => {
            Arc::new(DPAwareWorker::new(url, rank, size, WorkerType::Decode).with_discovery(owner))
        }
        None => Arc::new(
            BasicWorker::new(url, WorkerType::Decode)
                .with_dp_size(size)
                .with_discovery(owner),
        ),
    })
}

/// The actual discovery registration, shared by its expanded DP ranks.
pub(super) fn decode_registration_owners(
    services: &ServiceRegistry,
    configured_dp: usize,
) -> HashMap<String, std::sync::Weak<[u8]>> {
    decode_instance_entries(services.registrations(ServiceType::Decode), configured_dp)
        .into_iter()
        .map(|(address, owner, _)| (discovered_target(&address).id, owner))
        .collect()
}

/// Registered decode endpoints expanded to one entry per schedulable DP rank,
/// carrying the DP size the scheduler will bind against.
fn decode_instance_entries<T: Clone>(
    snapshots: Vec<(String, T, Option<usize>)>,
    configured_dp: usize,
) -> Vec<(String, T, usize)> {
    let mut entries = Vec::new();
    for (address, zmq, reported_dp) in snapshots {
        let size = decode_instance_size(reported_dp, configured_dp);
        let ranks = match dp_utils::expand_dp_ranks(&address, size) {
            Ok(ranks) => ranks,
            Err(error) => {
                warn!(%error, "Ignoring Decode registration with an invalid DP rank");
                continue;
            }
        };
        // A pinned registration and an unranked single engine keep their original IDs.
        if ranks.len() == 1 {
            entries.push((address, zmq, size));
        } else {
            entries.extend(
                ranks
                    .into_iter()
                    .flatten()
                    .map(|rank| (format!("{address}@{rank}"), zmq.clone(), size)),
            );
        }
    }
    entries
}

pub(super) fn decode_instance_size(reported_dp: Option<usize>, configured_dp: usize) -> usize {
    // An explicit registration wins even when it is smaller than the router
    // configuration; the configured value is only a fallback for engines that
    // did not report a DP size.
    reported_dp.unwrap_or(configured_dp).max(1)
}

pub(super) fn decode_targets(
    workers: &WorkerRegistry,
    services: &ServiceRegistry,
    discovery: bool,
    dp_size: usize,
) -> Vec<ProgramTarget> {
    let mut targets: Vec<_> = if discovery {
        discovered_decode_instances(services, dp_size)
            .iter()
            .map(|(url, _)| discovered_target(url))
            .collect()
    } else {
        workers
            .get_decode_workers()
            .iter()
            .filter(|w| w.is_available())
            .map(worker_target)
            .collect()
    };
    // IGW and service discovery can bypass static registration checks.
    // Exclude the entire conflicting endpoint until the ambiguity is gone.
    let conflicts = crate::core::worker_registry::overlapping_ranks(
        targets.iter().map(|t| (t.base_url.as_str(), t.dp_rank)),
    );
    if !conflicts.is_empty() {
        targets.retain(|t| {
            !conflicts.contains(&crate::core::worker_registry::pd_base_url(&t.base_url))
        });
    }
    targets
}

fn prefill_base_urls(
    workers: &WorkerRegistry,
    services: &ServiceRegistry,
    discovery: bool,
) -> BTreeSet<String> {
    if discovery {
        services
            .get_prefill_instances()
            .into_iter()
            .map(|(url, _)| discovered_target(&url).base_url)
            .collect()
    } else {
        workers
            .get_prefill_workers()
            .into_iter()
            .filter(|worker| worker.is_available())
            .map(|worker| worker_target(&worker).base_url)
            .collect()
    }
}

fn all_worker_bases(
    workers: &WorkerRegistry,
    services: &ServiceRegistry,
    discovery: bool,
) -> BTreeSet<String> {
    if discovery {
        services
            .get_prefill_instances()
            .into_iter()
            .chain(services.get_decode_instances())
            .map(|(url, _)| discovered_target(&url).base_url)
            .collect()
    } else {
        workers
            .get_prefill_workers()
            .into_iter()
            .chain(workers.get_decode_workers())
            .filter(|w| w.is_available())
            .map(|w| worker_target(&w).base_url)
            .collect()
    }
}

pub(super) fn error_response(error: ScheduleError) -> Response {
    let status = match error {
        ScheduleError::InvalidIdentity(_) => StatusCode::BAD_REQUEST,
        ScheduleError::NoTargets => StatusCode::SERVICE_UNAVAILABLE,
        ScheduleError::QueueTimeout => StatusCode::TOO_MANY_REQUESTS,
    };
    (status, error.to_string()).into_response()
}

/// Transparently pass every byte; completion follows the entire D body, not P
/// completion, headers, or the first output. Dropping it settles failure once.
/// `route` picks the stream's terminal event: `[DONE]`, or `message_stop` for
/// `/v1/messages`.
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(super) fn track_response(
    response: Response,
    completion: ProgramCompletion,
    streaming: bool,
    route: &str,
) -> Response {
    track_response_inner(response, completion, streaming, route, None)
}

pub(super) fn track_response_inner(
    response: Response,
    completion: ProgramCompletion,
    streaming: bool,
    route: &str,
    warm_remote: Option<Box<PdResponseContext>>,
) -> Response {
    let stream_end = if streaming {
        StreamEnd::for_http_route(route)
    } else {
        StreamEnd::Eof
    };
    let success_status = response.status().is_success();
    let buffer_limit = warm_remote
        .as_ref()
        .map_or(PdTrackedBody::MAX_BUFFER, |context| {
            context.response_buffer_limit()
        });
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::from_stream(PdTrackedBody {
            inner: Box::pin(body.into_data_stream()),
            warm_remote,
            completion,
            streaming,
            stream_end,
            success_status,
            terminal: false,
            failed: false,
            buffer_overflow: false,
            skipping_oversized_line: false,
            buffer: Vec::new(),
            buffer_limit,
        }),
    )
}

struct PdTrackedBody {
    warm_remote: Option<Box<PdResponseContext>>,
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, axum::Error>> + Send>>,
    completion: ProgramCompletion,
    streaming: bool,
    /// Terminal event the completion requires: `message_stop` for an
    /// Anthropic stream, `[DONE]` for OpenAI routes.
    stream_end: StreamEnd,
    success_status: bool,
    terminal: bool,
    failed: bool,
    buffer_overflow: bool,
    skipping_oversized_line: bool,
    buffer: Vec<u8>,
    /// Body-buffer bound: the configured response bound for warm_remote turns,
    /// the conservative fixed bound otherwise.
    buffer_limit: usize,
}

impl PdTrackedBody {
    const MAX_BUFFER: usize = 1024 * 1024;
    fn observe(&mut self, bytes: &[u8]) {
        if self.streaming {
            self.completion.observe_sse_chunk(bytes);
            for segment in bytes.split_inclusive(|b| *b == b'\n') {
                if self.skipping_oversized_line {
                    if segment.last() == Some(&b'\n') {
                        self.skipping_oversized_line = false;
                    }
                    continue;
                }
                if self.buffer.len().saturating_add(segment.len()) > self.buffer_limit {
                    self.buffer.clear();
                    self.skipping_oversized_line = segment.last() != Some(&b'\n');
                    continue;
                }
                self.buffer.extend_from_slice(segment);
                if segment.last() == Some(&b'\n') {
                    let line = std::mem::take(&mut self.buffer);
                    self.observe_line(&line);
                }
            }
        } else if !self.buffer_overflow {
            if self.buffer.len().saturating_add(bytes.len()) > self.buffer_limit {
                self.buffer_overflow = true;
                self.buffer.clear();
            } else {
                self.buffer.extend_from_slice(bytes);
            }
        }
    }
    fn observe_line(&mut self, line: &[u8]) {
        if let Ok(line) = std::str::from_utf8(line) {
            if let Some(data) = line.trim().strip_prefix("data:") {
                let data = data.trim();
                if data == "[DONE]" {
                    self.terminal = true;
                }
                if data
                    .as_bytes()
                    .windows(b"\"error\"".len())
                    .any(|window| window == b"\"error\"")
                    && serde_json::from_str::<Value>(data)
                        .ok()
                        .is_some_and(|v| v.get("error").is_some())
                {
                    self.failed = true;
                }
                if self.warm_remote.is_some() {
                    if let Ok(value) = serde_json::from_str::<Value>(data) {
                        if let Some(warm_remote) = &mut self.warm_remote {
                            warm_remote.observe(&value);
                        }
                    }
                }
            }
        }
    }
}

impl Drop for PdTrackedBody {
    fn drop(&mut self) {
        self.completion.finish(false);
    }
}

impl Stream for PdTrackedBody {
    type Item = Result<Bytes, axum::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                self.observe(&bytes);
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.failed = true;
                self.completion.finish(false);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                if self.streaming {
                    let tail = std::mem::take(&mut self.buffer);
                    self.observe_line(&tail);
                } else {
                    self.completion.observe_json(&self.buffer);
                    if let Ok(value) = serde_json::from_slice::<Value>(&self.buffer) {
                        if value.get("error").is_some() {
                            self.failed = true;
                        }
                        if let Some(warm_remote) = &mut self.warm_remote {
                            warm_remote.observe(&value);
                        }
                    }
                }
                // An Anthropic stream has no `[DONE]`. Its `message_stop` is
                // checked by the completion's SSE observer below, which frames
                // events as a client does (blank line, CR/LF/CRLF endings).
                let terminal =
                    self.terminal || matches!(self.stream_end, StreamEnd::AnthropicMessageStop);
                let success = self.success_status && !self.failed && (!self.streaming || terminal);
                let completion = self.completion.clone();
                if let Some(mut warm_remote) = self.warm_remote.take() {
                    warm_remote.finish(success, &completion);
                }
                // The completion's own SSE observer checks the terminal event
                // with full SSE framing (a `message_stop` needs its blank line).
                let stream_end = self.stream_end;
                self.completion.finish_http_stream(success, stream_end);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::ProgramSchedulerConfig;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn overlapping_decode_registrations_do_not_create_independent_targets() {
        let workers = WorkerRegistry::new();
        let services = ServiceRegistry::new();
        for url in ["http://d", "http://d@0", "http://ok@0", "http://ok@1"] {
            workers.register(Arc::new(BasicWorker::new(url.into(), WorkerType::Decode)));
            services.register_test_instance(
                url.into(),
                "zmq".into(),
                ServiceType::Decode,
                1,
                Some(if url.starts_with("http://ok") { 2 } else { 1 }),
            );
        }
        for discovery in [false, true] {
            let mut ids: Vec<_> = decode_targets(&workers, &services, discovery, 1)
                .into_iter()
                .map(|t| t.id)
                .collect();
            ids.sort();
            assert_eq!(ids, ["http://ok@0", "http://ok@1"]);
        }
    }

    #[test]
    fn decode_target_is_resolved_from_live_discovery_after_admission() {
        let services = ServiceRegistry::new();
        services.register_test_instance(
            "old-d:8000".into(),
            "old-zmq".into(),
            ServiceType::Decode,
            1,
            Some(1),
        );
        let before_admission = discovered_decode_instances(&services, 1);
        services.register_test_instance(
            "new-d:8000".into(),
            "new-zmq".into(),
            ServiceType::Decode,
            1,
            Some(1),
        );
        let selected_id = discovered_target("new-d:8000").id;
        assert!(!before_admission
            .iter()
            .any(|(url, _)| discovered_target(url).id == selected_id));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let worker = discovered_decode_worker(&services, 1, &selected_id).unwrap();
        assert_eq!(worker.url(), selected_id);
        worker.increment_load();
        assert!(handle
            .render()
            .lines()
            .any(|line| line == r#"vllm_router_worker_load{worker="http://new-d:8000"} 1"#));
    }

    #[tokio::test]
    async fn kv_observer_retries_soft_skipped_discovery() {
        use axum::{routing::get, Json, Router};

        let attempts = Arc::new(AtomicUsize::new(0));
        let count = attempts.clone();
        let app = Router::new()
            .route(
                "/get_server_info",
                get(|| async { Json(json!({"model_id":"test","kv_block_size":16})) }),
            )
            .route(
                "/kv_event_sources",
                get(move || {
                    let count = count.clone();
                    async move {
                        count.fetch_add(1, Ordering::SeqCst);
                        StatusCode::NOT_FOUND
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let (supervisor, _signals) = KvIndexSupervisor::new_observer(reqwest::Client::new());
        let urls = BTreeSet::from([format!("http://{address}")]);
        let mut previous = BTreeSet::new();
        let mut subscribed = BTreeSet::new();

        refresh_kv_workers(&supervisor, &mut previous, &mut subscribed, urls.clone()).await;
        refresh_kv_workers(&supervisor, &mut previous, &mut subscribed, urls.clone()).await;
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(subscribed.is_empty());
        assert_eq!(previous, urls);

        refresh_kv_workers(&supervisor, &mut previous, &mut subscribed, BTreeSet::new()).await;
        assert!(previous.is_empty());
        server.abort();
    }

    #[test]
    fn token_id_prompts_count_tokens_without_json_digit_overhead() {
        assert_eq!(
            explicit_completion_tokens(&json!({"prompt":[1,100000,248319]}), "/v1/completions"),
            Some(3)
        );
        assert_eq!(
            explicit_completion_tokens(&json!({"prompt":[[1,100000],[2,3,4]]}), "/v1/completions"),
            Some(5)
        );
        for prompt in [
            json!("text"),
            json!([]),
            json!([1, -2]),
            json!([1, 1.5]),
            json!([4294967296u64]),
            json!([[1, 2], [-3]]),
            json!([[1, 2], [3.5]]),
        ] {
            assert_eq!(
                explicit_completion_tokens(&json!({"prompt":prompt}), "/v1/completions"),
                None
            );
        }
        assert_eq!(
            explicit_completion_tokens(&json!({"prompt":[1,2]}), "/v1/chat/completions"),
            None
        );
    }

    fn output_budget(body: &Value, path: &str, grpc: bool) -> Option<usize> {
        let mut identity = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{"program_id":"budget","expected_resume":true}}})),
            Some("model"),
        ).unwrap().unwrap();
        reserve_output_budget(&mut identity, body, path, 100, grpc);
        identity.request_hints().expected_output_tokens
    }

    #[test]
    fn grpc_default_wire_limit_has_one_reservation() {
        use crate::backend::convert::{chat_to_generate_request, prepare_grpc_completion};
        for limit in [None, Some(0), Some(12)] {
            let body = json!({"prompt":[1,2], "max_tokens":limit});
            let prepared =
                prepare_grpc_completion(&serde_json::from_value(body.clone()).unwrap()).unwrap();
            let wire = chat_to_generate_request(&prepared.chat, prepared.token_ids, "id".into())
                .unwrap()
                .stopping
                .unwrap()
                .max_new_tokens;
            let budget = output_budget(&body, "/v1/completions", true);
            assert_eq!(budget, (wire > 0).then_some(wire as usize));
            assert_eq!(output_budget(&body, "/v1/completions", false), limit);
        }
    }

    #[test]
    fn generated_choices_are_included_in_pd_output_reservation() {
        let chat = "/v1/chat/completions";
        let completions = "/v1/completions";
        for (path, body, expected) in [
            (chat, json!({"max_tokens":256,"n":4}), Some(1024)),
            (chat, json!({"max_completion_tokens":128,"n":2}), Some(256)),
            (
                completions,
                json!({"max_tokens":256,"n":2,"best_of":4}),
                Some(1024),
            ),
            (
                completions,
                json!({"prompt":[[1,2],[3,4,5]],"max_tokens":32,"n":2,"best_of":3}),
                Some(192),
            ),
            (
                completions,
                json!({"prompt":["first","second","third"]}),
                Some(300),
            ),
            (chat, json!({"max_tokens":256,"n":2,"best_of":4}), Some(512)),
            (chat, json!({"n":4}), Some(400)),
            (chat, json!({"n":1}), None),
            (chat, json!({"max_tokens":256,"n":0}), Some(256)),
        ] {
            assert_eq!(output_budget(&body, path, false), expected, "{path} {body}");
        }
    }

    #[test]
    fn explicit_dp_size_wins_over_configured_fallback() {
        assert_eq!(decode_instance_size(Some(2), 4), 2);
        assert_eq!(decode_instance_size(Some(1), 4), 1);
        assert_eq!(decode_instance_size(None, 4), 4);
        assert_eq!(decode_instance_size(None, 0), 1);
    }

    fn execution(scheduler: Arc<ProgramScheduler>, gate: Arc<Semaphore>) -> PdProgramExecution {
        PdProgramExecution {
            observations: PdObservations(scheduler),
            warm_remote: None,
            worker_registry: Arc::new(WorkerRegistry::new()),
            discovery: false,
            prefill_gates: Arc::new(Mutex::new(HashMap::from([("P".into(), gate.clone())]))),
            guarded_local_prefill: false,
            needs_decode_priority_cost: false,
            worker_check_interval: Duration::from_millis(10),
            reserve_prefill_work: false,
            prefill_recompute_weight: 1,
            decode_gates: RequestGates::new(1, 1),
            decode_priority_chunk_tokens: 0,
            prefill_limit: 1,
            queue_timeout: Duration::from_secs(100),
        }
    }

    #[tokio::test]
    async fn decode_priority_includes_admission_wait_before_permit_queue() {
        let (scheduler, turn) = completion().await;
        let runtime = execution(scheduler, Arc::new(Semaphore::new(1)));
        let fresh = turn.dispatch();
        let old = ProgramDispatch::new(
            fresh.attempt_id(),
            fresh.program().clone(),
            fresh.target_id.clone(),
            fresh.placement_epoch(),
            fresh.request_arrived_at() - Duration::from_secs(2),
            fresh.dispatched_at(),
            fresh.context_facts(),
            true,
            None,
            fresh.request_hints().clone(),
        );
        let work = |n| ProgramWork {
            missing_tokens: Some(n),
            context_tokens: Some(n),
        };
        let held = runtime
            .reserve_decode(fresh, work(1))
            .await
            .unwrap()
            .unwrap();
        let mut short = Box::pin(runtime.reserve_decode(fresh, work(1)));
        let mut long = Box::pin(runtime.reserve_decode(&old, work(10_000)));
        assert!(futures::poll!(&mut short).is_pending());
        assert!(futures::poll!(&mut long).is_pending());
        drop(held);
        assert!(futures::poll!(&mut short).is_pending());
        assert!(matches!(
            futures::poll!(&mut long),
            Poll::Ready(Ok(Some(_)))
        ));
        drop(short.await.unwrap());
        turn.finish(false);
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_inherits_time_spent_waiting_for_decode_and_rejects_a_late_permit() {
        let (scheduler, turn) = completion().await;
        let gate = Arc::new(Semaphore::new(1));
        let runtime = execution(scheduler, gate.clone());
        let work = ProgramWork {
            missing_tokens: Some(5),
            context_tokens: Some(10),
        };
        let acquire_decode = || runtime.reserve_decode(turn.dispatch(), work);
        let first_decode = acquire_decode().await.unwrap().unwrap();
        let held_prefill = gate.clone().acquire_owned().await.unwrap();
        let mut waiting_decode = Box::pin(acquire_decode());
        assert!(futures::poll!(&mut waiting_decode).is_pending());
        tokio::time::advance(Duration::from_secs(60)).await;
        drop(first_decode);
        let waiting_decode = waiting_decode.await.unwrap().unwrap();

        let mut pending = Box::pin(runtime.reserve_prefill("P", turn.dispatch()));
        assert!(futures::poll!(&mut pending).is_pending());
        // Prefill has 40 seconds left from the original arrival, including
        // the wait before Decode granted its permit.
        tokio::time::advance(Duration::from_secs(41)).await;
        drop(held_prefill);
        assert!(matches!(pending.await, Err(ScheduleError::QueueTimeout)));
        // A retry with the original registration gets no new time, even at an idle P.
        assert!(matches!(
            runtime.reserve_prefill("P", turn.dispatch()).await,
            Err(ScheduleError::QueueTimeout)
        ));
        assert_eq!(gate.available_permits(), 1);
        drop(waiting_decode);
        turn.finish(false);
    }

    async fn completion() -> (Arc<ProgramScheduler>, ProgramCompletion) {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        let request = json!({"vllm_xargs":{"agentic_context":{
            "program_id":"body-test","expected_resume":true,"kv_retention_ttl_seconds":2.0}}});
        let identity = ProgramIdentity::from_request(None, Some(&request), Some("test"))
            .unwrap()
            .unwrap();
        let target = ProgramTarget {
            id: "d@1".into(),
            base_url: "http://d".into(),
            dp_rank: Some(1),
        };
        let dispatch = scheduler
            .acquire(identity, 100, &[target], None)
            .await
            .unwrap();
        let estimator = Arc::new(MomentumTokenEstimator::default());
        let (_, calibration) =
            estimator.estimate(TokenEstimateScope::new("test", "/chat"), "hello");
        let completion =
            ProgramCompletion::new(scheduler.clone(), dispatch, estimator, calibration);
        (scheduler, completion)
    }

    #[test]
    fn program_prefix_tracks_the_http_route_or_prepared_grpc_sequence() {
        use crate::protocols::spec::cache_routing;
        let completion = "/v1/completions";
        let chat = "/v1/chat/completions";
        let body =
            json!({"model":"m","prompt":[1,2,3], "messages":[{"role":"user","content":"hello"}]});
        let key = program_prefix(&body, completion, None);
        assert_eq!(key, cache_routing::token_ids(&[1, 2, 3]));
        assert_eq!(
            key,
            program_prefix(&json!({"prompt":[1,2,3],"max_tokens":77}), completion, None)
        );
        let chat_key = program_prefix(&body, chat, None);
        assert!(!chat_key.is_empty());
        assert_ne!(chat_key, key);
        assert_eq!(
            program_prefix(&body, completion, Some(&[vec![2, 3]])),
            cache_routing::token_ids(&[2, 3])
        );
        assert!(program_prefix(&body, completion, Some(&[])).is_empty());
    }

    #[test]
    fn model_and_credentials_isolate_identical_program_ids() {
        let mut a = HeaderMap::new();
        a.insert("authorization", "Bearer tenant-a".parse().unwrap());
        let mut b = HeaderMap::new();
        b.insert("authorization", "Bearer tenant-b".parse().unwrap());
        assert_ne!(
            model_pool(Some(&a), &json!({"model":"m"}), false),
            model_pool(Some(&b), &json!({"model":"m"}), false)
        );
        assert_ne!(
            model_pool(Some(&a), &json!({"model":"m"}), false),
            model_pool(Some(&a), &json!({"model":"m2"}), false)
        );
        assert!(!model_pool(Some(&a), &json!({"model":"m"}), false).contains("tenant-a"));
        assert_ne!(
            model_pool(None, &json!({}), true),
            model_pool(None, &json!({"model":"default"}), true)
        );
    }

    #[tokio::test]
    async fn sse_bytes_headers_and_usage_survive_fragmented_terminal() {
        let (scheduler, completion) = completion().await;
        let chunks = [
            "data: {\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":7}}\n\n",
            "data: [DO",
            "NE]\n\n",
        ];
        let input = chunks.concat();
        let response = Response::builder()
            .header("x-backend", "preserved")
            .body(Body::from_stream(futures_util::stream::iter(
                chunks
                    .into_iter()
                    .map(|s| Ok::<_, std::io::Error>(Bytes::from(s))),
            )))
            .unwrap();
        let response = track_response(response, completion, true, "/v1/chat/completions");
        assert_eq!(
            scheduler.diagnostics().ranks[0].programs[0].in_flight_requests,
            1
        );
        assert_eq!(response.headers()["x-backend"], "preserved");
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), input.as_bytes());
        let program = &scheduler.diagnostics().ranks[0].programs[0];
        assert_eq!(program.in_flight_requests, 0);
        assert_eq!(program.context_tokens, 120);
        assert_eq!(program.state, "active");
    }

    #[tokio::test]
    async fn oversized_sse_line_does_not_fail_completed_stream_or_hide_later_error() {
        let large_line = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            "x".repeat(PdTrackedBody::MAX_BUFFER)
        );
        let (first, remainder) = large_line.split_at(PdTrackedBody::MAX_BUFFER / 2);
        let (overflowing, rest) = remainder.split_at(PdTrackedBody::MAX_BUFFER + 1 - first.len());
        for (terminal, expected_state) in [
            ("data: [DONE]\n\n", "active"),
            (
                "data: {\"error\":\"backend failed\"}\n\ndata: [DONE]\n\n",
                "paused",
            ),
        ] {
            let (scheduler, completion) = completion().await;
            let chunks = [
                Bytes::copy_from_slice(first.as_bytes()),
                Bytes::copy_from_slice(overflowing.as_bytes()),
                Bytes::copy_from_slice(rest.as_bytes()),
                Bytes::copy_from_slice(terminal.as_bytes()),
            ];
            let response = track_response(
                Response::new(Body::from_stream(futures_util::stream::iter(
                    chunks.clone().into_iter().map(Ok::<_, std::io::Error>),
                ))),
                completion,
                true,
                "/v1/chat/completions",
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(
                bytes.as_ref(),
                [first, overflowing, rest, terminal].concat().as_bytes()
            );
            let program = &scheduler.diagnostics().ranks[0].programs[0];
            assert_eq!(program.state, expected_state);
            assert_eq!(program.in_flight_requests, 0);
        }
    }

    #[tokio::test]
    async fn anthropic_stream_settles_on_message_stop() {
        let start = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n";
        let stop = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        for (body, route, expected_state) in [
            // `/v1/messages` never sends `[DONE]`: `message_stop` ends it.
            (format!("{start}{stop}"), "/v1/messages", "active"),
            // A bare CR is a line ending too.
            (
                format!("{start}{stop}").replace('\n', "\r"),
                "/v1/messages",
                "active",
            ),
            // Truncated before `message_stop`.
            (start.to_string(), "/v1/messages", "paused"),
            // `[DONE]` is not Anthropic's terminal event.
            (format!("{start}data: [DONE]\n\n"), "/v1/messages", "paused"),
            // Other routes still need `[DONE]`.
            (format!("{start}{stop}"), "/v1/chat/completions", "paused"),
        ] {
            let (scheduler, completion) = completion().await;
            let response = track_response(Response::new(Body::from(body)), completion, true, route);
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let program = &scheduler.diagnostics().ranks[0].programs[0];
            assert_eq!(program.state, expected_state, "{route}");
            assert_eq!(program.in_flight_requests, 0);
        }
    }

    #[tokio::test]
    async fn partial_sse_eof_and_error_events_are_failures() {
        for data in [
            "data: {\"choices\":[]}\n\n",
            "data: {\"error\":\"backend failed\"}\n\ndata: [DONE]\n\n",
        ] {
            let (scheduler, completion) = completion().await;
            let response = track_response(
                Response::new(Body::from(data)),
                completion,
                true,
                "/v1/chat/completions",
            );
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(scheduler.diagnostics().ranks[0].programs[0].state, "paused");
            assert_eq!(
                scheduler.diagnostics().ranks[0].programs[0].in_flight_requests,
                0
            );
        }
    }

    #[tokio::test]
    async fn body_drop_settles_once_and_late_finish_cannot_reverse_failure() {
        let (scheduler, completion) = completion().await;
        let late = completion.clone();
        let response = track_response(
            Response::new(Body::from("data: [DONE]\n\n")),
            completion,
            true,
            "/v1/chat/completions",
        );
        drop(response);
        // The final completion owner is a clone held here: release it to trigger Drop.
        late.finish(false);
        late.finish(true);
        assert_eq!(scheduler.diagnostics().ranks[0].programs[0].state, "paused");
        assert_eq!(
            scheduler.diagnostics().ranks[0].programs[0].in_flight_requests,
            0
        );
    }

    #[tokio::test]
    async fn json_body_success_and_error_status_settle_after_eof() {
        for status in [StatusCode::OK, StatusCode::BAD_GATEWAY] {
            let (scheduler, completion) = completion().await;
            let response = track_response(
                Response::builder()
                    .status(status)
                    .body(Body::from(
                        r#"{"usage":{"prompt_tokens":110,"completion_tokens":8}}"#,
                    ))
                    .unwrap(),
                completion,
                false,
                "/v1/chat/completions",
            );
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let snapshot = scheduler.diagnostics();
            assert_eq!(snapshot.ranks[0].programs[0].in_flight_requests, 0);
            assert_eq!(
                snapshot.ranks[0].programs[0].state,
                if status.is_success() {
                    "active"
                } else {
                    "paused"
                }
            );
        }
    }
}
