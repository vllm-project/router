// PD (Prefill-Decode) Router Implementation
// This module handles routing for disaggregated prefill-decode systems
use super::dp_utils;
use super::pd_kv_state::PdKvState;
use super::pd_types::{
    Loads, ObservedPdSelection, PDRouterError, PdAttempt, PdLoadManager, PdPrefillInput,
    PdRequestContext,
};
use crate::backend::preprocess::{prepare_http_token_inputs, router_token_inputs, HttpTokenInput};
use crate::config::ProgramSchedulingConfig;
use crate::core::worker::{fetch_worker_load, flush_worker_cache};
use crate::core::{
    BasicWorker, CircuitBreakerConfig, DPAwareWorker, HealthConfig, Worker, WorkerRegistry,
    WorkerType,
};
use crate::policies::pd::{decode_policy_can_defer, select_pair};
use crate::policies::WorkerTokenInputs;
use crate::policies::{cache_aware_policy, kv_aware_ops, LoadBalancingPolicy, PolicyRegistry};
use crate::routers::header_utils;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// Administrative probes may send the shared key only to configured transports.
/// Registry membership and dynamic registration do not extend that trust set.
#[derive(Clone, Default)]
struct PdAdminAuth {
    api_key: Option<Arc<str>>,
    configured_urls: Arc<HashSet<String>>,
}

impl std::fmt::Debug for PdAdminAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdAdminAuth").finish_non_exhaustive()
    }
}

impl PdAdminAuth {
    fn new<'a>(api_key: Option<&str>, urls: impl Iterator<Item = &'a str>) -> Self {
        Self {
            api_key: api_key.map(Arc::from),
            configured_urls: Arc::new(
                urls.map(|url| {
                    crate::backend::strip_dp_suffix(url)
                        .trim_end_matches('/')
                        .to_owned()
                })
                .collect(),
            ),
        }
    }

    fn key_for(&self, url: &str) -> Option<&str> {
        self.api_key.as_deref().filter(|_| {
            self.configured_urls
                .contains(crate::backend::strip_dp_suffix(url).trim_end_matches('/'))
        })
    }
}

#[derive(Debug, Clone)]
pub struct PdRouterBase {
    pub(super) worker_auth: crate::backend::WorkerAuth,
    /// Checks workers added later against the EPD pool.
    epd: Option<crate::config::EpdConfig>,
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
    admin_auth: PdAdminAuth,
    program_scheduling: Option<Arc<ProgramSchedulingConfig>>,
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
    api_key: Option<Arc<str>>,
    metadata: PdWorkerMetadata,
    circuit_breaker_config: &CircuitBreakerConfig,
    health_config: Option<&HealthConfig>,
) -> Result<Vec<Arc<dyn Worker>>, String> {
    let PdWorkerMetadata { labels, running } = metadata;
    let (base_url, _) = dp_utils::parse_worker_url(url);

    // DPAwareWorker strips the @rank suffix in endpoint_url(), preventing
    // IPv6+DP URL corruption where HTTP clients read @N as userinfo (RFC 3986).
    let dp_worker = |rank: usize| -> Arc<dyn Worker> {
        let worker = DPAwareWorker::new(base_url.clone(), rank, dp_size, worker_type.clone())
            .with_labels(labels.clone())
            .with_selected_worker_api_key(api_key.clone())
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
                    .with_labels(labels.clone())
                    .with_selected_worker_api_key(api_key.clone())
                    .with_dp_size(dp_size)
                    .with_circuit_breaker_config(circuit_breaker_config.clone());
                let worker = match health_config {
                    Some(config) => worker.with_health_config(config.clone()),
                    None => worker,
                };
                Arc::new(worker) as Arc<dyn Worker>
            }
        })
        .inspect(|worker| {
            if let (Some(load), Some(window)) = (worker.load_state(), running) {
                let _ = load.prefill_window.set(window);
            }
        })
        .collect())
}

#[derive(Default)]
struct PdWorkerMetadata {
    labels: HashMap<String, String>,
    running: Option<usize>,
}

fn grpc_prefill_rank_known(
    url: &str,
    dp_size: usize,
    dp: &crate::backend::pb::ParallelismInfo,
) -> bool {
    let first = dp.data_parallel_rank;
    let local = dp
        .data_parallel_size_local
        .max(u32::from(dp.data_parallel_size == 1));
    if local == 0 || local > dp.data_parallel_size.saturating_sub(first) {
        return false;
    }
    // gRPC routes global engine IDs. Router expands an unpinned URL from
    // zero, which need not be the first engine served by this frontend.
    match crate::backend::parse_dp_rank(url) {
        Some(rank) => rank >= first && rank - first < local,
        None if dp_size > 1 => first == 0 && dp_size <= local as usize,
        None => local == 1,
    }
}

async fn probe_pd_worker(
    url: &str,
    api_key: Option<&str>,
    role: &WorkerType,
    program: Option<&ProgramSchedulingConfig>,
    dp_size: usize,
) -> Result<PdWorkerMetadata, String> {
    if !crate::backend::is_grpc_url(url) {
        return Ok(PdWorkerMetadata::default());
    }
    let (labels, server) = if let Some(program) = program {
        let result =
            crate::backend::control::validate_grpc_program_worker(url, api_key, dp_size).await?;
        program.validate_pd_metrics_url(url, matches!(role, WorkerType::Prefill { .. }))?;
        result
    } else {
        let Some(server) = crate::backend::control::grpc_pd_worker_info(url, api_key).await else {
            return Ok(PdWorkerMetadata::default());
        };
        (HashMap::new(), server)
    };
    let per_rank = server
        .parallelism
        .as_ref()
        .is_some_and(|dp| grpc_prefill_rank_known(url, dp_size, dp));
    let running = usize::try_from(server.max_running_requests)
        .ok()
        .filter(|&n| n > 0 && per_rank && matches!(role, WorkerType::Prefill { .. }));
    Ok(PdWorkerMetadata { labels, running })
}

impl PdRouterBase {
    /// Worker API key configured on the router, if any.
    pub(super) fn worker_api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    pub(super) fn probe_key(&self, url: &str) -> Option<&str> {
        if crate::backend::is_grpc_url(url) {
            self.worker_auth.grpc_key_for(url)
        } else {
            self.admin_auth.key_for(url)
        }
    }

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
                    Some(&self.worker_registry),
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
    ) -> Option<(ObservedPdSelection, PdAttempt)> {
        self.select_and_admit_with(prefill_workers, decode_workers, context, false)
    }

    /// Admission with a deferred decode commitment.
    ///
    /// `defer_decode` says the deployment can defer (see
    /// `PdRuntime::decode_commit_can_defer`); the policy then decides whether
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
    ) -> Option<(ObservedPdSelection, PdAttempt)> {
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
                let selection = select_pair(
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
            if !context.probe && kv_aware_ops(prefill_policy.as_ref()).is_some() {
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
                    attempt.attach_prefill_worker(prefill_worker.clone(), context.probe);
                } else if let Some(decode_worker) =
                    decode_workers.get(selection.decode.worker_index)
                {
                    debug_assert!(!context.probe, "probe admission leaves Decode unbound");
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
    async fn wait_for_server_health(
        &self,
        url: &str,
        api_key: Option<&str>,
    ) -> Result<(), PDRouterError> {
        crate::routers::http::router::Router::wait_for_healthy_workers(
            &[url.to_string()],
            self.worker_startup_timeout_secs,
            self.worker_startup_check_interval_secs,
            api_key,
        )
        .await
        .map_err(|_| PDRouterError::HealthCheckFailed {
            url: url.to_string(),
        })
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
    pub async fn start_profiling(&self, worker_url: &str) -> bool {
        // Extract base URL if worker_url is in DP-aware format (e.g., http://127.0.0.1:8081@2)
        let (base_url, _) = super::dp_utils::parse_worker_url(worker_url);

        let url = format!("{}/start_profile", base_url);
        match crate::otel_http::send_request(self.client.post(&url)).await {
            Ok(res) if res.status().is_success() => {
                info!("Started profiling on {}", base_url);
                return true;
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
        false
    }

    /// Stop profiling on a backend server
    pub async fn stop_profiling(&self, worker_url: &str) {
        // Extract base URL if worker_url is in DP-aware format (e.g., http://127.0.0.1:8081@2)
        let (base_url, _) = super::dp_utils::parse_worker_url(worker_url);

        let url = format!("{}/stop_profile", base_url);
        match crate::otel_http::send_request(self.client.post(&url)).await {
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

        match crate::otel_http::send_request(request_builder).await {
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
        self.add_server(url, WorkerType::Prefill { bootstrap_port })
            .await
    }

    pub async fn add_decode_server(&self, url: String) -> Result<String, PDRouterError> {
        self.add_server(url, WorkerType::Decode).await
    }

    async fn add_server(
        &self,
        url: String,
        worker_type: WorkerType,
    ) -> Result<String, PDRouterError> {
        let role = if worker_type == WorkerType::Decode {
            "decode"
        } else {
            "prefill"
        };
        if let Some(reason) = self
            .epd
            .as_ref()
            .and_then(|epd| epd.worker_error(&url, worker_type != WorkerType::Decode, self.dp_size))
        {
            return Err(PDRouterError::InvalidConfiguration { reason });
        }
        // Wait for the new server to be healthy
        let api_key = self.worker_auth.key_for(&url);
        self.wait_for_server_health(&url, api_key.as_deref())
            .await?;
        if self
            .epd
            .as_ref()
            .is_some_and(crate::config::EpdConfig::is_grpc)
        {
            crate::backend::control::refuse_grpc_epd_without_prompt_media(
                [url.as_str()],
                &self.worker_auth,
            )
            .await
            .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;
        }

        let metadata = probe_pd_worker(
            &url,
            self.probe_key(&url),
            &worker_type,
            self.program_scheduling.as_deref(),
            self.dp_size,
        )
        .await
        .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;
        let dp_size = dp_utils::discover_dp_size(&self.client, &url, self.dp_size).await;
        let embeds = worker_type != WorkerType::Decode;
        let workers = build_dp_workers(
            &url,
            dp_size,
            worker_type,
            api_key,
            metadata,
            &self.circuit_breaker_config,
            None,
        )
        .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;
        if embeds {
            if let Some(reason) = self.epd.as_ref().and_then(|epd| {
                workers
                    .iter()
                    .find_map(|worker| epd.worker_error(worker.url(), true, 1))
            }) {
                return Err(PDRouterError::InvalidConfiguration { reason });
            }
        }

        if workers
            .iter()
            .any(|worker| self.worker_registry.get_by_url(worker.url()).is_some())
        {
            return Err(PDRouterError::WorkerAlreadyExists { url });
        }
        self.worker_registry
            .register_pd_batch(&workers, self.program_scheduling.is_some())
            .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;

        info!(
            "Added {} server {} as {} worker(s)",
            role,
            url,
            workers.len()
        );
        for worker in workers {
            self.notify_registered(worker);
        }

        Ok(format!("Successfully added {} server: {}", role, url))
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn register_and_notify(&self, worker_arc: Arc<dyn Worker>) {
        self.worker_registry.register(worker_arc.clone());
        self.notify_registered(worker_arc);
    }

    fn notify_registered(&self, worker_arc: Arc<dyn Worker>) {
        let model_id = worker_arc.model_id();
        let policy = self.policy_registry.on_worker_added(model_id, None);
        if let Some(cache_aware) = cache_aware_policy(policy.as_ref()) {
            let model_workers = self.worker_registry.get_by_model_fast(model_id);
            cache_aware.init_workers(&model_workers);
        }

        // An add/remove interleave can briefly re-register a just-removed
        // worker; the stale tenant self-heals on the next miss when
        // choose_from_affinity prunes tenants it cannot place.
        match worker_arc.worker_type() {
            WorkerType::Prefill { .. } => self.add_prefill_role_tenant(worker_arc.as_ref()),
            WorkerType::Decode => self.add_decode_role_tenant(worker_arc.as_ref()),
            // Only Prefill and Decode track role-specific policy trees;
            // Regular workers register through the general per-model
            // policy refreshed above.
            _ => {}
        }
    }

    /// Registers exactly this worker as a root tenant in the prefill role
    /// policy, without re-walking the pool.
    fn add_prefill_role_tenant(&self, worker: &dyn Worker) {
        self.add_role_policy_tenant(self.policy_registry.get_prefill_policy().as_ref(), worker);
    }

    /// Same as [`Self::add_prefill_role_tenant`] for the decode role
    /// policy instance.
    fn add_decode_role_tenant(&self, worker: &dyn Worker) {
        self.add_role_policy_tenant(self.policy_registry.get_decode_policy().as_ref(), worker);
    }

    fn add_role_policy_tenant(&self, policy: &dyn LoadBalancingPolicy, worker: &dyn Worker) {
        if let Some(cache_aware) = cache_aware_policy(policy) {
            cache_aware.add_worker(worker);
        }
    }

    /// Evicts a removed prefill server's tenants from the prefill role policy.
    fn evict_prefill_role_tenants(&self, url: &str) {
        self.evict_role_policy_tenants(self.policy_registry.get_prefill_policy().as_ref(), url);
    }

    /// Evicts a removed decode server's tenants from the decode role policy.
    fn evict_decode_role_tenants(&self, url: &str) {
        self.evict_role_policy_tenants(self.policy_registry.get_decode_policy().as_ref(), url);
    }

    /// Role-tree eviction for a removed worker. The role tree is keyed by the
    /// request's model (`CacheAwarePolicy::prepare_selection`), which the
    /// removed worker's own label never predicts: P/D-native workers carry
    /// the default label while their requests seed trees under every model
    /// the requests name. The tenant's identity is the URL, and once the
    /// worker is gone every entry under that URL is stale, so this sweeps
    /// every model tree — mirroring the general-policy eviction above.
    fn evict_role_policy_tenants(&self, policy: &dyn LoadBalancingPolicy, url: &str) {
        if let Some(cache_aware) = cache_aware_policy(policy) {
            cache_aware.remove_worker_by_url(url);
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

        // Exact URL match (with @rank or dp_size==1). The registry takes
        // its locks per call, so on the multithreaded runtime a concurrent
        // same-URL registration on another worker thread can replace the
        // worker between registry calls — the KV unregistration, the model
        // bookkeeping and the role eviction below therefore derive from
        // the worker remove_by_url returns, mirroring the DP-family path.
        if let Some(removed) = self.worker_registry.remove_by_url(url) {
            let model_id = removed.model_id().to_string();
            let decode = matches!(removed.worker_type(), WorkerType::Decode);
            self.unregister_kv_worker(url, decode).await;
            self.policy_registry.on_worker_removed(&model_id);
            if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                if let Some(cache_aware) = cache_aware_policy(policy.as_ref()) {
                    cache_aware.remove_worker_by_url(url);
                }
            }
            let removed_role = if decode { "decode" } else { "prefill" };
            info!("Removed {} server: {}", removed_role, url);
            match removed.worker_type() {
                WorkerType::Prefill { .. } => self.evict_prefill_role_tenants(url),
                WorkerType::Decode => self.evict_decode_role_tenants(url),
                _ => {}
            }
            Ok(format!(
                "Successfully removed {} server: {}",
                removed_role, url
            ))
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

        // Same binding as remove_prefill_server above.
        if let Some(removed) = self.worker_registry.remove_by_url(url) {
            let model_id = removed.model_id().to_string();
            let decode = matches!(removed.worker_type(), WorkerType::Decode);
            self.unregister_kv_worker(url, decode).await;
            self.policy_registry.on_worker_removed(&model_id);
            if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                if let Some(cache_aware) = cache_aware_policy(policy.as_ref()) {
                    cache_aware.remove_worker_by_url(url);
                }
            }
            let removed_role = if decode { "decode" } else { "prefill" };
            info!("Removed {} server: {}", removed_role, url);
            match removed.worker_type() {
                WorkerType::Prefill { .. } => self.evict_prefill_role_tenants(url),
                WorkerType::Decode => self.evict_decode_role_tenants(url),
                _ => {}
            }
            Ok(format!(
                "Successfully removed {} server: {}",
                removed_role, url
            ))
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
                if let Some(removed) = self.worker_registry.remove_by_url(w.url()) {
                    // A snapshot URL can be re-registered under a different
                    // role or model mid-sweep, so all cleanup below follows
                    // the worker remove_by_url returns (same returned-worker
                    // invariant as the exact-URL paths).
                    let model_id = removed.model_id().to_string();
                    let decode = matches!(removed.worker_type(), WorkerType::Decode);
                    self.unregister_kv_worker(removed.url(), decode).await;
                    self.policy_registry.on_worker_removed(&model_id);
                    if let Some(policy) = self.policy_registry.get_policy(&model_id) {
                        if let Some(cache_aware) = cache_aware_policy(policy.as_ref()) {
                            cache_aware.remove_worker_by_url(removed.url());
                        }
                    }
                    match removed.worker_type() {
                        WorkerType::Prefill { .. } => {
                            self.evict_prefill_role_tenants(removed.url());
                        }
                        WorkerType::Decode => {
                            self.evict_decode_role_tenants(removed.url());
                        }
                        _ => {}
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
        Self::new_with_kv_probe_auth(prefill_urls, decode_urls, ctx, true).await
    }

    pub(super) async fn new_with_kv_probe_auth(
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        ctx: &Arc<crate::server::AppContext>,
        authenticate_kv_probes: bool,
    ) -> Result<Self, String> {
        let admin_auth = PdAdminAuth::new(
            ctx.router_config.api_key.as_deref(),
            prefill_urls
                .iter()
                .map(|(url, _)| url.as_str())
                .chain(decode_urls.iter().map(String::as_str)),
        );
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
        let encoder_urls = ctx
            .router_config
            .epd
            .as_ref()
            .map(|epd| epd.encoder_urls.as_slice())
            .unwrap_or(&[]);
        let worker_auth = crate::backend::WorkerAuth::new(
            ctx.router_config.api_key.as_deref(),
            prefill_base_urls
                .iter()
                .chain(decode_urls.iter())
                .map(String::as_str)
                .chain(encoder_urls.iter().map(String::as_str)),
            ctx.router_config.allow_plaintext_grpc_worker_auth,
        )?;
        for urls in [&prefill_base_urls, &decode_urls] {
            if !urls.is_empty() {
                crate::routers::http::router::Router::wait_for_healthy_workers_with_auth(
                    urls,
                    ctx.router_config.worker_startup_timeout_secs,
                    ctx.router_config.worker_startup_check_interval_secs,
                    |url| worker_auth.key_for(url),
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
        // Honor the startup grace period and validate the entire pool before
        // publishing any rank. Dynamic registration uses the same probe.
        let program_scheduling = ctx.router_config.program_scheduling.as_ref();
        let probes = prefill_workers
            .chain(decode_workers)
            .map(|(url, worker_type)| {
                let key = worker_auth.key_for(url);
                async move {
                    let metadata = probe_pd_worker(
                        url,
                        key.as_deref(),
                        &worker_type,
                        program_scheduling,
                        fallback_dp_size,
                    )
                    .await?;
                    Ok::<_, String>((url, worker_type, key, metadata))
                }
            });
        let mut workers = Vec::new();
        for (url, worker_type, key, metadata) in futures_util::future::try_join_all(probes).await? {
            let dp_size = dp_utils::discover_dp_size(&ctx.client, url, fallback_dp_size).await;
            workers.extend(build_dp_workers(
                url,
                dp_size,
                worker_type,
                key,
                metadata,
                &core_cb_config,
                Some(&health_config),
            )?);
        }
        ctx.worker_registry
            .register_pd_batch(&workers, program_scheduling.is_some())?;

        if let Some(config) = &ctx.router_config.epd {
            super::epd::EncoderStage::validate_consumers(
                config,
                ctx.worker_registry
                    .get_prefill_workers()
                    .iter()
                    .map(|worker| worker.url()),
            )?;
            let consumer_urls: Vec<String> = ctx
                .worker_registry
                .get_prefill_workers()
                .iter()
                .chain(ctx.worker_registry.get_decode_workers().iter())
                .map(|worker| worker.url().to_string())
                .collect();
            super::epd::EncoderStage::refuse_without_prompt_media(
                config,
                &consumer_urls,
                ctx.router_config.worker_startup_timeout_secs,
                ctx.router_config.worker_startup_check_interval_secs,
                &worker_auth,
            )
            .await?;
        }

        // Get all workers from registry for load monitoring
        let all_workers = ctx.worker_registry.get_all();
        let all_urls: Vec<String> = all_workers
            .iter()
            .map(|worker| worker.url().to_string())
            .collect();

        // Initialize cache-aware policies with workers from registry
        // Note: We need to get workers by type and convert to Box<dyn Worker> for CacheAwarePolicy
        // This is a temporary workaround until CacheAwarePolicy is updated to work with Arc<dyn Worker>
        // TODO: Update CacheAwarePolicy to accept Arc<dyn Worker> instead of Box<dyn Worker>

        // Set up background load monitoring for power-of-two selection
        let (tx, rx) = tokio::sync::watch::channel(HashMap::new());
        let worker_loads = Arc::new(rx);

        // Get policies from registry to check if we need load monitoring
        let prefill_policy = ctx.policy_registry.get_prefill_policy();
        let decode_policy = ctx.policy_registry.get_decode_policy();

        let load_monitor_handle =
            if prefill_policy.name() == "power_of_two" || decode_policy.name() == "power_of_two" {
                // grpc:// workers serve no HTTP /load. A failed probe would
                // cache load 0 and hide their local in-flight count.
                let monitor_urls: Vec<String> = all_urls
                    .iter()
                    .filter(|url| !crate::backend::is_grpc_url(url))
                    .cloned()
                    .collect();
                let monitor_interval = ctx.router_config.worker_startup_check_interval_secs;
                let monitor_client = ctx.client.clone();
                let monitor_auth = admin_auth.clone();
                let prefill_policy_clone = Arc::clone(&prefill_policy);
                let decode_policy_clone = Arc::clone(&decode_policy);

                let monitor_workers = ctx.worker_registry.clone();
                Some(Arc::new(tokio::spawn(async move {
                    Self::monitor_worker_loads_with_client(
                        monitor_urls,
                        tx,
                        monitor_interval,
                        monitor_client,
                        monitor_auth,
                        prefill_policy_clone,
                        decode_policy_clone,
                        monitor_workers,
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
                    if authenticate_kv_probes {
                        worker_auth.clone()
                    } else {
                        Default::default()
                    },
                    ctx.router_config.prefix_preparation_timeout(),
                    ctx.router_config.pd_kv_event_sources.clone(),
                    ctx.router_config.mooncake_store_events.clone(),
                    ctx.router_config.kv_connector,
                    ctx.router_config.pd_worker_pairs.clone(),
                    Arc::clone(&ctx.worker_registry),
                    kv_aware_ops(prefill_policy.as_ref())
                        .is_some()
                        .then(|| prefill_policy.clone()),
                    kv_aware_ops(decode_policy.as_ref())
                        .is_some()
                        .then(|| decode_policy.clone()),
                    &ctx.router_config,
                )
                .await,
            )
        } else {
            None
        };
        Ok(PdRouterBase {
            worker_auth,
            epd: ctx.router_config.epd.clone(),
            kv_state,
            pd_load: Arc::new(PdLoadManager::default()),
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
            admin_auth,
            program_scheduling: program_scheduling.cloned().map(Arc::new),
            prefix_preparation_timeout: ctx.router_config.prefix_preparation_timeout(),
            circuit_breaker_config: core_cb_config,
            dp_size: fallback_dp_size,
        })
    }

    // Background task to monitor worker loads with shared client
    #[allow(clippy::too_many_arguments)]
    async fn monitor_worker_loads_with_client(
        worker_urls: Vec<String>,
        tx: tokio::sync::watch::Sender<HashMap<String, isize>>,
        interval_secs: u64,
        client: Client,
        admin_auth: PdAdminAuth,
        prefill_policy: Arc<dyn LoadBalancingPolicy>,
        decode_policy: Arc<dyn LoadBalancingPolicy>,
        workers: Arc<WorkerRegistry>,
    ) {
        loop {
            let mut loads = HashMap::new();

            let futures: Vec<_> = worker_urls
                .iter()
                .map(|url| {
                    let client = client.clone();
                    let api_key = admin_auth.key_for(url);
                    let url = url.clone();
                    async move {
                        let load = get_worker_load(&client, &url, api_key).await;
                        (url, load)
                    }
                })
                .collect();

            let results = futures_util::future::join_all(futures).await;

            for (url, load) in results {
                super::worker_load::insert_probe(&mut loads, url, load);
            }

            debug!("Worker loads updated: {:?}", loads);

            // An all-zero poll is tracking disabled, not a real sample.
            // Publish an empty map so watchers do not keep a tracking-off
            // ranking. Selection already uses local as a floor for a cached 0.
            let loads = super::worker_load::loads_for_policy(loads);
            let locals = super::worker_load::local_loads(&workers);
            prefill_policy.on_sampled_loads(&loads, &locals);
            decode_policy.on_sampled_loads(&loads, &locals);

            // Check if receiver is still active
            if tx.send(loads).is_err() {
                info!("Load monitor receiver dropped, shutting down monitor task");
                break;
            }

            tokio::time::sleep(Duration::from_secs(interval_secs)).await;
        }
    }
}

// Helper functions

async fn get_worker_load(
    client: &Client,
    worker_url: &str,
    api_key: Option<&str>,
) -> Option<isize> {
    let (base_url, _) = super::dp_utils::parse_worker_url(worker_url);
    fetch_worker_load(client, &base_url, api_key).await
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
            session: None,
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
        let decode_url = format!("{}/health_generate", decode_base_url);
        let (prefill_result, decode_result) = tokio::join!(
            crate::otel_http::send_request(self.client.get(&prefill_url)),
            crate::otel_http::send_request(self.client.get(&decode_url))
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
            return match crate::backend::control::get_grpc_server_info_with_auth(
                &worker_url,
                self.worker_auth.key_for(&worker_url).as_deref(),
                Duration::from_secs(2),
            )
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
            match crate::backend::control::get_grpc_model_info_with_auth(
                &worker_url,
                self.worker_auth.key_for(&worker_url).as_deref(),
                Duration::from_secs(2),
            )
            .await
            {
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
        let pools = [
            ("Prefill", self.worker_registry.get_prefill_workers()),
            ("Decode", self.worker_registry.get_decode_workers()),
        ];
        let mut results = Vec::new();
        let mut errors = Vec::new();
        let mut outcomes = HashMap::new();

        // A cache flush applies to the whole HTTP endpoint. Report its outcome for each rank.
        for (role, workers) in &pools {
            for worker in workers {
                let url = worker.url();
                let base_url = dp_utils::extract_dp_rank(url)
                    .map_or(worker.base_url(), |(base, _)| base)
                    .trim_end_matches('/');
                let outcome = match outcomes.entry(base_url) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(
                        flush_worker_cache(&self.client, base_url, self.admin_auth.key_for(url))
                            .await,
                    ),
                };
                match outcome {
                    Ok(()) => results.push(format!("{role} {url}: OK")),
                    Err(reason) => errors.push(format!("{role} {url} {reason}")),
                }
            }
        }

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
            match get_worker_load(
                &self.client,
                &worker_url,
                self.admin_auth.key_for(&worker_url),
            )
            .await
            {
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
            match get_worker_load(
                &self.client,
                &worker_url,
                self.admin_auth.key_for(&worker_url),
            )
            .await
            {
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
    use crate::policies::{KvAwareOps, KvRequestTokens};
    use crate::routers::test_support::{
        start_admin_auth_mock_server, start_pd_admin_auth_mock_server,
    };

    #[tokio::test]
    async fn pd_load_monitor_omits_a_failed_probe_beside_a_positive_load() {
        use crate::policies::PowerOfTwoPolicy;
        use axum::{routing::get, Router as AxumRouter};

        async fn serve(status: StatusCode, json: &'static str) -> String {
            let app = AxumRouter::new().route("/load", get(move || async move { (status, json) }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            url
        }

        let up = serve(StatusCode::OK, r#"{"server_load":4}"#).await;
        let down = serve(StatusCode::NOT_FOUND, "").await;
        let client = Client::new();
        assert!(client
            .get(format!("{up}/load"))
            .send()
            .await
            .unwrap()
            .status()
            .is_success());
        assert_eq!(
            client
                .get(format!("{down}/load"))
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::NOT_FOUND
        );

        let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
        let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            vec![up.clone(), down.clone()],
            tx,
            60,
            client,
            PdAdminAuth::new(None, [up.as_str(), down.as_str()].into_iter()),
            policy.clone(),
            policy.clone(),
            Arc::new(WorkerRegistry::new()),
        ));

        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .unwrap()
            .unwrap();
        let published = rx.borrow_and_update().clone();
        assert_eq!(published.get(&up), Some(&4));
        assert!(!published.contains_key(&down));

        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(up, WorkerType::Regular)),
            Arc::new(BasicWorker::new(
                "http://other:9".to_string(),
                WorkerType::Regular,
            )),
        ];
        assert_eq!(policy.select_worker(&workers, None), Some(1));
        monitor.abort();
    }

    #[tokio::test]
    async fn pd_load_monitor_strips_dp_rank_from_the_load_url() {
        use crate::policies::PowerOfTwoPolicy;
        use axum::{extract::OriginalUri, routing::get, Router as AxumRouter};
        use std::sync::Mutex;

        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let app = {
            let seen = seen.clone();
            AxumRouter::new().route(
                "/load",
                get(move |uri: OriginalUri| {
                    let seen = seen.clone();
                    async move {
                        seen.lock().unwrap().push(uri.0.path().to_string());
                        r#"{"server_load":4}"#
                    }
                }),
            )
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let ranked0 = format!("{url}@0");
        let ranked1 = format!("{url}@1");
        let client = Client::new();
        let (tx, mut rx) = tokio::sync::watch::channel(HashMap::new());
        let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            vec![ranked0.clone(), ranked1.clone()],
            tx,
            60,
            client,
            PdAdminAuth::new(None, [ranked0.as_str(), ranked1.as_str()].into_iter()),
            policy.clone(),
            policy,
            Arc::new(WorkerRegistry::new()),
        ));

        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .unwrap()
            .unwrap();
        let published = rx.borrow_and_update().clone();
        assert_eq!(published.get(&ranked0), Some(&4));
        assert_eq!(published.get(&ranked1), Some(&4));
        let paths = seen.lock().unwrap().clone();
        assert!(
            paths.iter().all(|path| path == "/load"),
            "ranked URLs must not be dialed: {paths:?}"
        );
        assert_eq!(paths.len(), 2);
        monitor.abort();
    }

    fn create_test_pd_router() -> PdRouterBase {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        PdRouterBase {
            worker_auth: Default::default(),
            epd: None,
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
            admin_auth: PdAdminAuth::default(),
            program_scheduling: None,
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
            worker_auth: Default::default(),
            epd: None,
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
            admin_auth: PdAdminAuth::default(),
            program_scheduling: None,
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

    #[tokio::test]
    async fn mixed_program_transport_is_a_configuration_error() {
        let (url, server, _) = start_admin_auth_mock_server(None).await;
        let mut router = create_test_pd_router();
        router.program_scheduling = Some(Arc::default());
        router.worker_registry.register(Arc::new(BasicWorker::new(
            "grpc://d:50051".into(),
            WorkerType::Decode,
        )));
        let error = router.add_prefill_server(url, None).await.unwrap_err();
        server.abort();
        assert!(
            error.to_string().contains("mixed worker schemes"),
            "{error}"
        );
        assert!(router.worker_registry.get_prefill_workers().is_empty());
    }

    #[tokio::test]
    async fn static_kv_probe_keeps_key_with_discovery_in_shared_config() {
        let (url, server, requests) = start_admin_auth_mock_server(Some("worker-key")).await;
        let config = crate::config::RouterConfig {
            mode: crate::config::RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: Some("127.0.0.1:0".into()),
            },
            api_key: Some("worker-key".into()),
            policy: serde_json::from_value(json!({"type": "kv_aware"})).unwrap(),
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let _router = PdRouterBase::new(vec![], vec![url], &ctx).await.unwrap();
        let log = requests.borrow();
        let probe = log.iter().find(|(path, _)| path == "/kv_event_sources");
        assert_eq!(probe.map(|(_, status)| *status), Some(StatusCode::OK));
        server.abort();
    }

    #[tokio::test]
    async fn test_pd_flush_cache_and_get_load_send_api_key() {
        let (prefill_url, prefill_server, prefill_requests) =
            start_pd_admin_auth_mock_server(Some("worker-key"), Some("worker-key")).await;
        let (decode_url, decode_server, decode_requests) =
            start_pd_admin_auth_mock_server(Some("worker-key"), Some("worker-key")).await;
        let (discovered_url, discovered_server, discovered_requests) =
            start_pd_admin_auth_mock_server(None, Some("worker-key")).await;
        let ctx = Arc::new(
            crate::server::AppContext::new(
                crate::config::RouterConfig {
                    api_key: Some("worker-key".into()),
                    policy: crate::config::PolicyConfig::PowerOfTwo {
                        load_check_interval_secs: 60,
                    },
                    intra_node_data_parallel_size: 2,
                    worker_startup_timeout_secs: 5,
                    worker_startup_check_interval_secs: 1,
                    ..Default::default()
                },
                Client::new(),
                10,
                None,
                vec![],
            )
            .unwrap(),
        );
        // Registry membership alone must not authorize the shared credential,
        // including for the constructor's background load-monitor snapshot.
        ctx.worker_registry.register(Arc::new(DPAwareWorker::new(
            discovered_url.clone(),
            0,
            2,
            WorkerType::Decode,
        )));
        let router = PdRouterBase::new(
            vec![(prefill_url.clone(), Some(9000))],
            vec![decode_url.clone()],
            &ctx,
        )
        .await
        .unwrap();
        router
            .remove_prefill_server(&format!("{prefill_url}@1"))
            .await
            .unwrap();
        router
            .add_prefill_server(format!("{prefill_url}@1"), Some(9000))
            .await
            .unwrap();
        router
            .add_decode_server(format!("{discovered_url}@1"))
            .await
            .unwrap();

        let flush = router.flush_cache().await;
        assert_eq!(flush.status(), StatusCode::OK, "flush_cache");
        for requests in [&prefill_requests, &decode_requests, &discovered_requests] {
            let flushes: Vec<_> = requests
                .borrow()
                .iter()
                .filter(|(path, _)| path == "/flush_cache")
                .cloned()
                .collect();
            assert_eq!(flushes, [("/flush_cache".into(), StatusCode::OK)]);
        }

        let loads = router.get_worker_loads().await;
        assert_eq!(loads.status(), StatusCode::OK, "get_loads");
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        for (role, url) in [
            ("prefill", &prefill_url),
            ("decode", &decode_url),
            ("decode", &discovered_url),
        ] {
            for rank in 0..2 {
                assert_eq!(
                    payload["loads"][format!("{role}_{url}@{rank}")],
                    7,
                    "{payload}"
                );
            }
        }
        assert!(
            payload["errors"].as_array().unwrap().is_empty(),
            "{payload}"
        );

        let mut monitored = router.worker_loads.as_ref().clone();
        let batch = tokio::time::timeout(
            Duration::from_secs(2),
            monitored.wait_for(|loads| loads.len() == 5),
        )
        .await
        .unwrap()
        .unwrap()
        .clone();
        assert!(
            batch.values().all(|load| *load == 7),
            "background load probes must use the same credential scope: {batch:?}"
        );
        router.load_monitor_handle.as_ref().unwrap().abort();

        prefill_server.abort();
        decode_server.abort();
        discovered_server.abort();
    }

    #[tokio::test]
    async fn test_pd_load_queries_normalize_trailing_slash() {
        let (prefill_url, prefill_server, prefill_requests) =
            start_pd_admin_auth_mock_server(Some("worker-key"), Some("worker-key")).await;
        let (decode_url, decode_server, decode_requests) =
            start_pd_admin_auth_mock_server(Some("worker-key"), Some("worker-key")).await;
        let (prefill_url, decode_url) = (format!("{prefill_url}/"), format!("{decode_url}/"));
        let router = PdRouterBase {
            api_key: Some("worker-key".into()),
            admin_auth: PdAdminAuth::new(
                Some("worker-key"),
                [prefill_url.as_str(), decode_url.as_str()].into_iter(),
            ),
            ..create_test_pd_router()
        };
        router.worker_registry.register(Arc::new(BasicWorker::new(
            prefill_url.clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )));
        router.worker_registry.register(Arc::new(BasicWorker::new(
            decode_url.clone(),
            WorkerType::Decode,
        )));
        let requests = [&prefill_requests, &decode_requests];
        let load_probes = |requests: &tokio::sync::watch::Receiver<Vec<(String, StatusCode)>>| {
            requests
                .borrow()
                .iter()
                .filter(|(path, _)| path == "/load")
                .cloned()
                .collect::<Vec<_>>()
        };
        // The mock answers only an authorized `/load`; `//load` is a 404.
        let assert_one_probe_each = |expected: usize| {
            for requests in requests {
                assert_eq!(
                    load_probes(requests),
                    vec![("/load".to_string(), StatusCode::OK); expected]
                );
            }
        };

        // Explicit /get_loads.
        let loads = router.get_worker_loads().await;
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            payload["loads"],
            serde_json::json!({
                format!("prefill_{prefill_url}"): 7,
                format!("decode_{decode_url}"): 7,
            }),
            "{payload}"
        );
        assert_one_probe_each(1);

        // Background power-of-two poll.
        let (tx, mut monitored) = tokio::sync::watch::channel(HashMap::new());
        let policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::RoundRobinPolicy::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            vec![prefill_url.clone(), decode_url.clone()],
            tx,
            60,
            Client::new(),
            router.admin_auth.clone(),
            Arc::clone(&policy),
            policy,
            Arc::new(WorkerRegistry::new()),
        ));
        let batch = tokio::time::timeout(Duration::from_secs(2), monitored.changed())
            .await
            .unwrap()
            .map(|()| monitored.borrow().clone())
            .unwrap();
        monitor.abort();
        assert_eq!(
            batch,
            HashMap::from([(prefill_url.clone(), 7), (decode_url.clone(), 7)])
        );
        assert_one_probe_each(2);

        prefill_server.abort();
        decode_server.abort();
    }

    #[tokio::test]
    async fn test_pd_flush_cache_and_get_load_fail_without_matching_api_key() {
        let (url, server, requests) = start_admin_auth_mock_server(Some("worker-key")).await;
        let router = PdRouterBase {
            api_key: Some("other-key".into()),
            admin_auth: PdAdminAuth::new(Some("other-key"), [url.as_str()].into_iter()),
            ..create_test_pd_router()
        };
        let roles = [
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            WorkerType::Decode,
        ];
        for (rank, role) in roles.into_iter().enumerate() {
            router.worker_registry.register(Arc::new(DPAwareWorker::new(
                url.clone(),
                rank,
                2,
                role,
            )));
        }

        let flush = router.flush_cache().await;
        assert_eq!(flush.status(), StatusCode::PARTIAL_CONTENT, "flush_cache");
        assert_eq!(
            *requests.borrow(),
            [("/flush_cache".into(), StatusCode::UNAUTHORIZED)]
        );
        let body = axum::body::to_bytes(flush.into_body(), usize::MAX)
            .await
            .unwrap();
        let report = std::str::from_utf8(&body).unwrap();
        assert!(
            report.contains(&format!("Prefill {url}@0 returned status: 401")),
            "{report}"
        );
        assert!(
            report.contains(&format!("Decode {url}@1 returned status: 401")),
            "{report}"
        );
        let loads = router.get_worker_loads().await;
        let body = axum::body::to_bytes(loads.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            payload["loads"].as_object().unwrap().is_empty(),
            "{payload}"
        );
        assert_eq!(payload["errors"].as_array().unwrap().len(), 2, "{payload}");

        // A failed poll must clear its stale report. The policy now combines
        // reported and local load, so a positive stale report changes the choice.
        let (healthy_url, healthy_server, healthy_requests) =
            start_admin_auth_mock_server(Some("other-key")).await;
        let failed_url = format!("{url}@0");
        let workers: Vec<Arc<dyn Worker>> = vec![
            router.worker_registry.get_by_url(&failed_url).unwrap(),
            Arc::new(BasicWorker::new(healthy_url.clone(), WorkerType::Decode)),
        ];
        for _ in 0..3 {
            workers[0].increment_load();
        }
        let prefill_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::PowerOfTwoPolicy::new());
        let decode_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(crate::policies::PowerOfTwoPolicy::new());
        for policy in [&prefill_policy, &decode_policy] {
            policy.update_loads(&HashMap::from([
                (failed_url.clone(), 9),
                (healthy_url.clone(), 7),
            ]));
            assert_eq!(policy.select_worker(&workers, None), Some(1));
        }
        let (tx, mut monitored) = tokio::sync::watch::channel(HashMap::new());
        let monitor = tokio::spawn(PdRouterBase::monitor_worker_loads_with_client(
            vec![failed_url, healthy_url.clone()],
            tx,
            60,
            Client::new(),
            PdAdminAuth::new(
                Some("other-key"),
                [url.as_str(), healthy_url.as_str()].into_iter(),
            ),
            prefill_policy.clone(),
            decode_policy.clone(),
            Arc::new(WorkerRegistry::new()),
        ));
        let batch = tokio::time::timeout(Duration::from_secs(2), monitored.changed())
            .await
            .unwrap()
            .map(|()| monitored.borrow().clone())
            .unwrap();
        monitor.abort();
        assert_eq!(batch, HashMap::from([(healthy_url, 7)]));
        assert_eq!(
            requests.borrow().last(),
            Some(&("/load".into(), StatusCode::UNAUTHORIZED))
        );
        assert_eq!(
            *healthy_requests.borrow(),
            [("/load".into(), StatusCode::OK)]
        );
        for policy in [prefill_policy, decode_policy] {
            assert_eq!(policy.select_worker(&workers, None), Some(0));
        }

        server.abort();
        healthy_server.abort();
    }

    // ============= Worker Management Tests =============

    #[tokio::test]
    async fn pd_router_forwards_mooncake_endpoint() {
        use crate::config::{PolicyConfig, RouterConfig, RoutingMode};

        let config = RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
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
            mooncake_store_events: Some("tcp://127.0.0.1:5556".into()),
            ..Default::default()
        };
        let ctx = Arc::new(
            crate::server::AppContext::new(config, Client::new(), 10, None, vec![]).unwrap(),
        );
        let router = PdRouterBase::new(vec![], vec![], &ctx).await.unwrap();
        let kv = router.kv_state.as_ref().unwrap();
        assert_eq!(kv.mooncake_endpoint(), Some("tcp://127.0.0.1:5556"));
    }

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
        let router = create_test_pd_router_with_kv_aware_roles();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);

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
            session: None,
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

        let decode = &decode_workers[selection.decode.worker_index];
        assert_eq!(prefill.url(), "http://healthy");
        assert!(prefill.is_healthy());
        // Probe traffic holds Prefill occupancy, but processes no user turn.
        assert_eq!((prefill.load(), decode.load()), (1, 0));
        assert_eq!(
            (prefill.processed_requests(), decode.processed_requests()),
            (0, 0)
        );
        let probe_metrics = handle.render();
        for metric in [
            "vllm_router_pd_prefill_decisions_total",
            "vllm_router_pd_new_prefill_tokens",
            "vllm_router_pd_credited_prefix_tokens_total",
            "vllm_router_prefix_routing_decisions_total",
        ] {
            assert!(!probe_metrics.contains(metric), "probe emitted {metric}");
        }
        drop(attempt);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
        assert!(router.pd_load.snapshot().is_empty());

        let request = PdRequestContext {
            probe: false,
            route: "/v1/completions",
            ..context
        };
        let (_, attempt) = router
            .select_and_admit(&prefill_workers, &decode_workers, &request)
            .unwrap();
        assert_eq!((prefill.load(), decode.load()), (1, 1));
        drop(attempt);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
        assert_eq!(
            (prefill.processed_requests(), decode.processed_requests()),
            (1, 1)
        );
        assert!(handle.render().lines().any(|line| {
            line.starts_with("vllm_router_pd_prefill_decisions_total{") && line.ends_with(" 1")
        }));
    }

    #[tokio::test]
    async fn cache_aware_health_probe_skips_routing_decision_metric() {
        let router = create_test_pd_router_with_cache_aware_roles();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://healthy".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode".to_string(),
                WorkerType::Decode,
                true,
            )));
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            session: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/health_generate",
            probe: true,
        };
        let (_, attempt) = router
            .select_and_admit(
                &router.worker_registry.get_prefill_workers(),
                &router.worker_registry.get_decode_workers(),
                &context,
            )
            .unwrap();
        assert!(!handle
            .render()
            .contains("vllm_router_prefix_routing_decisions_total"));
        drop(attempt);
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
            session: None,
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

    fn create_test_pd_router_with_cache_aware_roles() -> PdRouterBase {
        let router = create_test_pd_router();
        // CacheAwarePolicy::new() spawns a background eviction thread that
        // never stops (Drop only drops the handle), so pin
        // eviction_interval_secs: 0 like the in-crate cache_aware fixtures
        // and do not leak a thread per test.
        let prefill_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(
            crate::policies::CacheAwarePolicy::with_config(crate::policies::CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            }),
        );
        let decode_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(
            crate::policies::CacheAwarePolicy::with_config(crate::policies::CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            }),
        );
        router.policy_registry.set_prefill_policy(prefill_policy);
        router.policy_registry.set_decode_policy(decode_policy);
        router
    }

    fn prefill_test_worker(name: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            format!("http://{}:8000", name),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))
    }

    fn decode_test_worker(name: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            format!("http://{}:8000", name),
            WorkerType::Decode,
        ))
    }

    /// Affinity credit `tenant` holds for `text` in a role policy's trees,
    /// via CacheAwarePolicy's test-only read API.
    fn role_policy_credit(
        policy: &Arc<dyn LoadBalancingPolicy>,
        text: &str,
        tenant: &str,
    ) -> usize {
        policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
            .expect("these fixtures inject CacheAwarePolicy role policies")
            .tenant_prefix_credit(text, tenant)
    }

    fn create_test_pd_router_with_kv_aware_roles() -> PdRouterBase {
        let router = create_test_pd_router();
        let prefill_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(
            crate::policies::KvAwarePolicy::new(crate::policies::CostParams::default()),
        );
        let decode_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(
            crate::policies::KvAwarePolicy::new(crate::policies::CostParams::default()),
        );
        router.policy_registry.set_prefill_policy(prefill_policy);
        router.policy_registry.set_decode_policy(decode_policy);
        router
    }

    /// The KvAwarePolicy injected into a role policy slot.
    fn kv_role_policy(policy: &Arc<dyn LoadBalancingPolicy>) -> &crate::policies::KvAwarePolicy {
        policy
            .as_any()
            .downcast_ref::<crate::policies::KvAwarePolicy>()
            .expect("these fixtures inject KvAwarePolicy role policies")
    }

    #[test]
    fn test_registration_initializes_role_policy_trees() {
        let router = create_test_pd_router_with_cache_aware_roles();
        let workers: Vec<Arc<dyn Worker>> = vec![
            prefill_test_worker("prefill-a"),
            prefill_test_worker("prefill-b"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // register_and_notify used to only refresh the GENERAL per-model
        // policy. The prefill ROLE policy tree stayed empty, so identical
        // prompts matched no affinity and every selection fell into the
        // no-tree random arm. With the role tree initialized, the first
        // distinct prompt takes the deterministic cold path (least_loaded)
        // and every following identical selection must pin to the same
        // worker instead of flipping at random.
        let policy = router.policy_registry.get_prefill_policy();
        let text = "shared prompt prefix for role policy affinity";
        let first = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("prefill role policy must select a worker");
        for _ in 0..9 {
            let again = policy
                .select_worker_with_headers(&workers, Some(text), None)
                .expect("prefill role policy must select a worker again");
            assert_eq!(
                again, first,
                "identical prompts must stick to the same prefill worker"
            );
        }
    }

    /// Which role's policy, worker shape, and remove endpoint the shared
    /// eviction core drives.
    #[derive(Clone, Copy)]
    enum RemoveRole {
        Prefill,
        Decode,
    }

    impl RemoveRole {
        fn policy(self, router: &PdRouterBase) -> Arc<dyn LoadBalancingPolicy> {
            match self {
                Self::Prefill => router.policy_registry.get_prefill_policy(),
                Self::Decode => router.policy_registry.get_decode_policy(),
            }
        }

        fn test_worker(self, name: &str) -> Arc<dyn Worker> {
            match self {
                Self::Prefill => prefill_test_worker(name),
                Self::Decode => decode_test_worker(name),
            }
        }

        async fn remove(&self, router: &PdRouterBase, url: &str) -> Result<String, PDRouterError> {
            match self {
                Self::Prefill => router.remove_prefill_server(url).await,
                Self::Decode => router.remove_decode_server(url).await,
            }
        }
    }

    /// Shared discriminative core for the prefill/decode eviction tests:
    /// pin a prompt on one role worker, sanity-check its full-text credit,
    /// remove the pinned worker through the role's remove endpoint, and
    /// verify the role tree already carries no stale tenant before the next
    /// selection — then that cold routing recovers over the survivors via
    /// least_loaded.
    async fn assert_removal_evicts_role_tenants(role: RemoveRole) {
        let router = create_test_pd_router_with_cache_aware_roles();
        let workers: Vec<Arc<dyn Worker>> = ["a", "b", "c"]
            .iter()
            .map(|name| role.test_worker(name))
            .collect();
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // The full-text insert pins the shared prompt to some worker (the
        // cold path is least_loaded over all-zero loads), and a repeated
        // identical selection must stay pinned.
        let policy = role.policy(&router);
        let text = "shared prompt prefix for role policy affinity";
        let pinned = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("pin selection");
        let pinned_url = workers[pinned].url().to_string();
        let repeated = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("second identical selection");
        assert_eq!(repeated, pinned, "identical prompt must stay pinned");

        // Sanity-check the credit probe before removing anything: the
        // pinned URL must hold full-text affinity credit right now.
        assert_eq!(
            role_policy_credit(&policy, text, &pinned_url),
            text.chars().count(),
            "pinned role worker must hold full-text credit before removal"
        );

        role.remove(&router, &pinned_url)
            .await
            .expect("remove the pinned role server");

        // Inspect the role tree before any reselection: eviction must
        // already have zeroed the retired URL's credit. This structural
        // assertion is the real discriminant — a behavioral selection can
        // no longer tell stale from cold on its own (both fall back to
        // least_loaded and the stale branch self-heals mid-selection).
        assert_eq!(
            role_policy_credit(&policy, text, &pinned_url),
            0,
            "retired URL must hold no affinity credit after removal"
        );

        // Behavioral tail: with the tree cleaned the prompt has no tenant
        // again and the cold path picks the idle survivor (index 1) via
        // least_loaded(), after unbalancing the two remaining workers
        // deterministically so the assertion below does not lean on
        // least_loaded()'s tie-break placement.
        let remaining: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| w.url() != pinned_url.as_str())
            .cloned()
            .collect();
        for _ in 0..5 {
            remaining[0].increment_load();
        }
        remaining[1].increment_load();
        let selected = policy
            .select_worker_with_headers(&remaining, Some(text), None)
            .expect("post-removal selection");
        assert_eq!(
            selected, 1,
            "post-removal routing must serve the prompt from an idle survivor"
        );
    }

    #[tokio::test]
    async fn test_remove_prefill_server_evicts_role_policy_tenants() {
        assert_removal_evicts_role_tenants(RemoveRole::Prefill).await;
    }

    #[tokio::test]
    async fn test_role_eviction_covers_the_request_model_tree() {
        let router = create_test_pd_router_with_cache_aware_roles();
        let workers: Vec<Arc<dyn Worker>> = vec![
            prefill_test_worker("prefill-a"),
            prefill_test_worker("prefill-b"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // The request path keys the role tree from the request's model
        // (prepare_selection), never from the worker's label: unlabelled
        // P/D workers carry the default label while their requests seed
        // trees under every model the requests name. Eviction scoped to
        // the removed worker's model therefore cannot reach the credits
        // real traffic leaves behind. Drive the pin through the request
        // entry, with the request naming a model.
        let policy = router.policy_registry.get_prefill_policy();
        let cache_aware = policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
            .expect("fixture injects a CacheAwarePolicy role policy");
        let model = "serving-model";
        let pinned_prompt = [11, 12, 13, 14, 15, 16];
        let pinned_text = crate::protocols::spec::cache_routing::token_ids(&pinned_prompt);
        let pinned = cache_aware
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::Shared(Some(&pinned_prompt)),
                Some(model),
                None,
                None,
                "prefill",
            )
            .expect("pin selection");
        let repeated = cache_aware
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::Shared(Some(&pinned_prompt)),
                Some(model),
                None,
                None,
                "prefill",
            )
            .expect("second identical selection");
        assert_eq!(repeated, pinned, "identical prompts must stay pinned");
        let pinned_url = workers[pinned].url().to_string();
        let survivor = 1 - pinned;

        // Sanity-check the credit probe before removing anything: the
        // pinned URL must hold full-prompt credit in the request model's
        // tree right now.
        assert_eq!(
            role_policy_credit(&policy, &pinned_text, &pinned_url),
            pinned_text.chars().count(),
            "pinned worker must hold request-model credit before removal"
        );

        // A live sibling's own tenant under the same model catches an
        // eviction that overreaches: loading the pinned worker steers the
        // sibling's distinct prompt onto the survivor via least_loaded.
        let pinned_worker = &workers[pinned];
        pinned_worker.increment_load();
        let sibling_prompt = [21, 22, 23, 24, 25, 26];
        let sibling_text = crate::protocols::spec::cache_routing::token_ids(&sibling_prompt);
        let sibling = cache_aware
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::Shared(Some(&sibling_prompt)),
                Some(model),
                None,
                None,
                "prefill",
            )
            .expect("sibling pin selection");
        assert_eq!(
            sibling, survivor,
            "the loaded pinned worker must not take the sibling's cold pin"
        );
        let repeated_sibling = cache_aware
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::Shared(Some(&sibling_prompt)),
                Some(model),
                None,
                None,
                "prefill",
            )
            .expect("second identical sibling selection");
        assert_eq!(
            repeated_sibling, sibling,
            "the sibling's identical prompt must stay pinned to the survivor"
        );
        assert_eq!(
            role_policy_credit(&policy, &sibling_text, workers[survivor].url()),
            sibling_text.chars().count(),
            "the survivor must hold its own credit before the removal"
        );

        router
            .remove_prefill_server(&pinned_url)
            .await
            .expect("remove prefill server");

        // The eviction must sweep every model tree for the retired URL —
        // the request model's tree included — while the live sibling's
        // tenant in the same tree keeps its full credit.
        assert_eq!(
            role_policy_credit(&policy, &pinned_text, &pinned_url),
            0,
            "eviction must reach the request model's tree, not just the retired worker's label tree"
        );
        assert_eq!(
            role_policy_credit(&policy, &sibling_text, workers[survivor].url()),
            sibling_text.chars().count(),
            "a live sibling's tenant must keep its credit"
        );
    }

    #[tokio::test]
    async fn test_remove_decode_server_evicts_role_policy_tenants() {
        assert_removal_evicts_role_tenants(RemoveRole::Decode).await;
    }

    #[tokio::test]
    async fn test_kv_unregistration_follows_the_removed_workers_type() {
        let router = create_test_pd_router_with_kv_aware_roles();
        let prefill_slot = router.policy_registry.get_prefill_policy();
        let decode_slot = router.policy_registry.get_decode_policy();
        let prefill_kv = kv_role_policy(&prefill_slot);
        let decode_kv = kv_role_policy(&decode_slot);

        // A decode worker removed through the prefill endpoint: the exact
        // path must unregister the KV target from the DECODE role policy
        // (the removed worker's type), not from the entry point's role.
        let decode_worker = decode_test_worker("kv-decode-a");
        router.register_and_notify(decode_worker.clone());
        decode_kv.register_worker(decode_worker.as_ref(), None, None);
        assert!(
            decode_kv.target_registered(decode_worker.url()),
            "the decode worker's KV target must register in the decode role policy"
        );
        router
            .remove_prefill_server(decode_worker.url())
            .await
            .expect("remove the decode worker through the prefill endpoint");
        assert!(
            !decode_kv.target_registered(decode_worker.url()),
            "the removed decode worker's KV target must leave the decode role policy"
        );

        // The mirrored mismatch pins the second exact path: a prefill
        // worker removed through the decode endpoint.
        let prefill_worker = prefill_test_worker("kv-prefill-a");
        router.register_and_notify(prefill_worker.clone());
        prefill_kv.register_worker(prefill_worker.as_ref(), None, None);
        assert!(
            prefill_kv.target_registered(prefill_worker.url()),
            "the prefill worker's KV target must register in the prefill role policy"
        );
        router
            .remove_decode_server(prefill_worker.url())
            .await
            .expect("remove the prefill worker through the decode endpoint");
        assert!(
            !prefill_kv.target_registered(prefill_worker.url()),
            "the removed prefill worker's KV target must leave the prefill role policy"
        );

        // A mixed-role bare-URL family pins the DP sweep: each rank's KV
        // target must leave its own role's policy, keyed by the returned
        // worker's type — not by the prefix sweep's entry role.
        let family_prefill = Arc::new(BasicWorker::new(
            "http://kv-family:8000@0".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let family_decode = Arc::new(BasicWorker::new(
            "http://kv-family:8000@1".to_string(),
            WorkerType::Decode,
        ));
        router.register_and_notify(family_prefill.clone());
        router.register_and_notify(family_decode.clone());
        prefill_kv.register_worker(family_prefill.as_ref(), None, None);
        decode_kv.register_worker(family_decode.as_ref(), None, None);
        assert!(prefill_kv.target_registered(family_prefill.url()));
        assert!(decode_kv.target_registered(family_decode.url()));
        router
            .remove_prefill_server("http://kv-family:8000")
            .await
            .expect("remove the mixed-role DP family through the bare URL");
        assert!(
            !prefill_kv.target_registered(family_prefill.url()),
            "the family's prefill rank must leave the prefill role policy"
        );
        assert!(
            !decode_kv.target_registered(family_decode.url()),
            "the family's decode rank must leave the decode role policy"
        );
    }

    #[tokio::test]
    async fn test_remove_dp_expanded_decode_evicts_role_policy_tenants() {
        let router = create_test_pd_router_with_cache_aware_roles();
        // A DP-expanded family (bare "http://decode-a:8000" registered per
        // rank as "...@0"/"...@1", the same URL band DPAwareWorker builds)
        // plus two standalone decode workers for the post-removal
        // least_loaded check.
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://decode-a:8000@0".to_string(),
                WorkerType::Decode,
            )),
            Arc::new(BasicWorker::new(
                "http://decode-a:8000@1".to_string(),
                WorkerType::Decode,
            )),
            decode_test_worker("decode-b"),
            decode_test_worker("decode-c"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // Steer the cold pin selection into the DP-expanded family:
        // least_loaded must never reach the standalone workers, otherwise
        // which worker wins the zero-load tie is random.
        for standalone in &workers[2..] {
            for _ in 0..5 {
                standalone.increment_load();
            }
        }

        // Pin the shared prompt to a rank of the expanded family.
        let policy = router.policy_registry.get_decode_policy();
        let text = "shared prompt prefix for role policy affinity";
        let pinned = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("pin selection");
        assert!(
            workers[pinned].url().starts_with("http://decode-a:8000@"),
            "fixture expects the pin inside the DP-expanded family"
        );
        let pinned_url = workers[pinned].url().to_string();
        assert_eq!(
            role_policy_credit(&policy, text, &pinned_url),
            text.chars().count(),
            "pinned rank must hold full-text credit before removal"
        );
        let repeated = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("second identical selection");
        assert_eq!(repeated, pinned, "identical prompt must stay pinned");

        // The bare family URL is not registered as-is, so removing it
        // routes to remove_dp_expanded_workers(url, "decode"); every
        // expanded rank's tenant must leave the decode role tree,
        // whichever rank the prompt was pinned to.
        router
            .remove_decode_server("http://decode-a:8000")
            .await
            .expect("remove DP-expanded decode servers");

        // Inspect the decode role tree before any reselection: EVERY
        // expanded rank of the family must have lost its credit, not just
        // the one the prompt happened to be pinned to.
        for rank in &workers[..2] {
            assert_eq!(
                role_policy_credit(&policy, text, rank.url()),
                0,
                "every expanded rank must be evicted from the decode role tree"
            );
        }
        let remaining: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| !w.url().starts_with("http://decode-a:8000@"))
            .cloned()
            .collect();
        assert_eq!(
            remaining.len(),
            2,
            "family removal must leave the two standalone workers"
        );
    }

    #[test]
    fn test_affinity_survives_subsequent_registration() {
        let router = create_test_pd_router_with_cache_aware_roles();
        let workers: Vec<Arc<dyn Worker>> = vec![
            prefill_test_worker("prefill-a"),
            prefill_test_worker("prefill-b"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // Pin the prompt, then load the pinned worker so a re-init that
        // dropped existing bindings would visibly change the selection.
        let policy = router.policy_registry.get_prefill_policy();
        let text = "shared prompt prefix for role policy affinity";
        let pinned = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("pin selection");
        let pinned_url = workers[pinned].url().to_string();
        for _ in 0..5 {
            workers[pinned].increment_load();
        }

        // Registering a third, idle worker must ADD tenants without
        // disturbing existing bindings: init_workers keeps trees via
        // entry().or_insert_with, so the pinned prompt stays with the
        // originally pinned worker even though the new one is idle.
        let late = prefill_test_worker("prefill-c");
        router.register_and_notify(late.clone());
        let mut all = workers.clone();
        all.push(late);

        let selected = policy
            .select_worker_with_headers(&all, Some(text), None)
            .expect("post-registration selection");
        assert_eq!(
            all[selected].url(),
            pinned_url,
            "affinity must survive a later registration: init_workers must not drop existing prefix bindings"
        );
    }
    #[tokio::test]
    async fn test_remove_bare_url_family_evicts_decode_ranks_from_decode_tree() {
        let router = create_test_pd_router_with_cache_aware_roles();
        // A bare-URL family carrying BOTH roles (shared-port rig): rank @0
        // is prefill, @1 decode, plus two standalone decode workers for
        // the post-removal least_loaded check. Deletion in
        // remove_dp_expanded_workers matches purely by URL prefix, so
        // removing the family through the prefill entry point still
        // deletes the decode rank — its tenants must be evicted from the
        // decode role tree too, not only the caller's role.
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://shared:8000@0".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )),
            Arc::new(BasicWorker::new(
                "http://shared:8000@1".to_string(),
                WorkerType::Decode,
            )),
            decode_test_worker("decode-b"),
            decode_test_worker("decode-c"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        // Steer the cold path onto the decode rank @1, then pin there via
        // the decode role policy: every other worker is loaded so
        // least_loaded deterministically picks @1 instead of leaving the
        // pin to a random zero-load tie.
        for worker in &workers {
            if worker.url() != "http://shared:8000@1" {
                for _ in 0..5 {
                    worker.increment_load();
                }
            }
        }
        let policy = router.policy_registry.get_decode_policy();
        let text = "shared prompt prefix for role policy affinity";
        let pinned = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("pin selection");
        assert!(
            matches!(workers[pinned].worker_type(), WorkerType::Decode),
            "fixture expects the pin on the decode rank"
        );
        let repeated = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("second identical selection");
        assert_eq!(repeated, pinned, "identical prompt must stay pinned");

        // Sanity-check the credit probe before removing anything. The pin
        // lives on the decode rank's entry in the decode role tree.
        assert_eq!(
            role_policy_credit(&policy, text, workers[pinned].url()),
            text.chars().count(),
            "pinned decode rank must hold full-text credit before removal"
        );

        // Warm the prefill role tree as well by pinning the same prompt on
        // the prefill rank @0: without credit on the prefill side, the
        // post-removal zero-credit assertion below would pass vacuously
        // even if the prefill eviction arm were skipped. @0 is the only
        // prefill worker, so a single-element slice pins it
        // deterministically.
        let prefill_policy = router.policy_registry.get_prefill_policy();
        let prefill_candidates: Vec<Arc<dyn Worker>> = vec![workers[0].clone()];
        let prefill_pin = prefill_policy
            .select_worker_with_headers(&prefill_candidates, Some(text), None)
            .expect("prefill pin selection");
        assert_eq!(
            prefill_pin, 0,
            "fixture expects the pin on the prefill rank"
        );
        assert_eq!(
            role_policy_credit(&prefill_policy, text, "http://shared:8000@0"),
            text.chars().count(),
            "prefill rank must hold full-text credit before removal"
        );

        // The bare family URL is not registered as-is, so the prefill
        // entry point routes to remove_dp_expanded_workers(url, "prefill").
        router
            .remove_prefill_server("http://shared:8000")
            .await
            .expect("remove shared-family servers");

        // Inspect BOTH role trees before any reselection: the worker_type
        // dispatch must clean each rank from the tree of its own role —
        // the decode rank from the decode tree and the prefill rank from
        // the prefill tree.
        assert_eq!(
            role_policy_credit(&policy, text, "http://shared:8000@1"),
            0,
            "decode rank must be evicted from the decode role tree"
        );
        assert_eq!(
            role_policy_credit(&prefill_policy, text, "http://shared:8000@0"),
            0,
            "prefill rank must be evicted from the prefill role tree"
        );
        let remaining: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| !w.url().starts_with("http://shared:8000@"))
            .cloned()
            .collect();
        assert_eq!(
            remaining.len(),
            2,
            "family removal must leave the standalone decode workers"
        );
    }
    #[tokio::test]
    async fn test_exact_url_removal_evicts_role_tenants_by_worker_type() {
        let router = create_test_pd_router_with_cache_aware_roles();
        // Exact-URL removal must evict the role tree that actually owns
        // the removed worker, not the role named by the entry point: the
        // registry removes whatever worker the URL points at, so if a
        // decode worker's exact URL reaches remove_prefill_server, its
        // tenants must still leave the DECODE role tree.
        let workers: Vec<Arc<dyn Worker>> = vec![
            decode_test_worker("decode-a"),
            decode_test_worker("decode-b"),
            decode_test_worker("decode-c"),
        ];
        for worker in &workers {
            router.register_and_notify(worker.clone());
        }

        let policy = router.policy_registry.get_decode_policy();
        let text = "shared prompt prefix for role policy affinity";
        let pinned = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("pin selection");
        let pinned_url = workers[pinned].url().to_string();
        let repeated = policy
            .select_worker_with_headers(&workers, Some(text), None)
            .expect("second identical selection");
        assert_eq!(repeated, pinned, "identical prompt must stay pinned");

        // Sanity-check the credit probe before removing anything.
        assert_eq!(
            role_policy_credit(&policy, text, &pinned_url),
            text.chars().count(),
            "pinned decode worker must hold full-text credit before removal"
        );

        // The pinned URL is registered as-is, so this takes the exact-URL
        // branch of remove_prefill_server; the removed worker is a decode
        // worker spelled through the prefill entry point.
        router
            .remove_prefill_server(&pinned_url)
            .await
            .expect("exact-URL removal through the prefill entry point");

        // Inspect the decode role tree before any reselection: only the
        // tree owning the removed worker (decode here, not the role named
        // by the entry point) must have had the credit zeroed.
        assert_eq!(
            role_policy_credit(&policy, text, &pinned_url),
            0,
            "exact-URL removal must evict the credit from the tree owning the worker"
        );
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
    use super::super::pd_types::{PdEndpoint, PdLoadSample, Stage, StagePricing};
    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker};
    use crate::kv_decision::{KvDecisionOutcome, KvDecisionStage};
    use crate::policies::pd::select_decode;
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
            if i == 1 && stored_tokens != 0 {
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
    fn incomplete_pool_estimates_do_not_inherit_another_candidates_identity_reason() {
        for reason in ["unverified_model", "unsupported_cache_identity"] {
            let p = pool("pool-observation", 2);
            let d = pool("decode-observation", 1);
            let tokens: Vec<_> = (0..33).collect();
            let policy = resident_prefix_policy(&p, &tokens);
            let (mut inputs, _) = token_inputs(&p, &tokens, &policy);
            let first = inputs.get_mut(p[0].base_url()).unwrap();
            first.allow_credit = false;
            first.fallback_reason = Some(reason);
            let missing = inputs.get_mut(p[1].base_url()).unwrap();
            missing.prompts = None;
            missing.fallback_reason = Some(reason);
            let prompts = inputs[p[0].base_url()].prompts.as_ref().unwrap();
            let prices = kv_aware_ops(&policy)
                .unwrap()
                .prepare_prefill_prices(
                    &[(p[0].as_ref(), prompts.as_ref(), false)],
                    &mut crate::policies::PromptHashes::new(),
                )
                .unwrap();
            let validated = prices.validate(&p);
            let mut request_context = context();
            request_context.prefill_inputs = Some(&inputs);
            request_context.prefill_pricing = Some(StagePricing::Validated(&validated));
            let selected = select_pair(
                &Loads::new(),
                &p,
                &d,
                &policy,
                &policy,
                &request_context,
                true,
            )
            .unwrap();
            assert_eq!(selected.prefill.worker_index, 0, "occupancy is unchanged");
            assert_eq!(selected.prefill.fallback_reason, Some(reason));
            let receipt = selected.prefill_trace.unwrap().receipt;
            assert_eq!(receipt.outcome, KvDecisionOutcome::PoolEstimateUnavailable);
            assert_eq!(receipt.credited_tokens, None);
            assert_eq!(receipt.new_prefill_tokens, Some(33));
        }
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_receipt_distinguishes_lookup_availability_from_verified_identity() {
        use crate::kv_index::source::test_support::{event_batch, full_binding, full_store};
        use crate::kv_index::{CacheKey, KVEvent};
        use crate::policies::{CostParams, TransferCredits};

        let p = pool("single-observation", 1);
        let d = pool("decode-observation", 1);
        let tokens: Vec<_> = (0..33).collect();
        let policy = KvAwarePolicy::new(CostParams {
            transfer_credits: TransferCredits {
                host_pinned: 0.0,
                ..Default::default()
            },
            ..Default::default()
        });
        let target = policy.target_for_worker(p[0].as_ref());
        let key = CacheKey {
            model: "model".into(),
            block_size: 16,
        };
        let source = Arc::new(full_binding(target.clone(), 16));
        source.begin_empty(0);
        policy.register_target_with_cache_identity(
            p[0].url(),
            target.clone(),
            key.clone(),
            source.clone(),
        );
        let observe = || {
            let (inputs, prices) = token_inputs(&p, &tokens, &policy);
            let validated = prices.validate(&p);
            let mut request_context = context();
            request_context.prefill_inputs = Some(&inputs);
            request_context.prefill_pricing = Some(StagePricing::Validated(&validated));
            select_pair(
                &Loads::new(),
                &p,
                &d,
                &policy,
                &policy,
                &request_context,
                true,
            )
            .unwrap()
            .prefill_trace
            .unwrap()
            .receipt
        };
        let known = observe();
        assert_eq!(known.credited_tokens, Some(0));
        assert_eq!(known.outcome, KvDecisionOutcome::NoReusablePrefix);

        let mut store = full_store(&tokens[..32], 16, None);
        store.medium = Some("CPU".into());
        source
            .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
            .unwrap();
        let hit = observe();
        assert_eq!(hit.credited_tokens, Some(0));
        assert_eq!(hit.new_prefill_tokens, Some(33));
        assert_eq!(hit.outcome, KvDecisionOutcome::PrefixCost);

        struct UnknownProvider;
        impl crate::policies::TieredMatchProvider for UnknownProvider {}
        policy.register_target_with_cache_identity(
            p[0].url(),
            target,
            key,
            Arc::new(UnknownProvider),
        );
        let unknown = observe();
        assert_eq!(unknown.credited_tokens, None);
        assert_eq!(unknown.new_prefill_tokens, Some(33));
        assert_eq!(unknown.outcome, KvDecisionOutcome::PlacementUnavailable);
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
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
        let selection = select_pair(&loads, &p, &d, &policy, &policy, &context, true).unwrap();
        assert_eq!(selection.prefill.worker_index, 0); // Token backlog outweighs warm residency.
        assert_eq!(selection.prefill.new_prefill_tokens, Some(33));
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn grpc_prefill_diversion_requires_served_ranks() {
        let mut dp = crate::backend::pb::ParallelismInfo {
            data_parallel_size: 3,
            data_parallel_rank: 1,
            data_parallel_size_local: 2,
            ..Default::default()
        };
        // Engines 1 and 2 cannot serve the @0 peer of a hot @1.
        assert!(!grpc_prefill_rank_known("grpc://p", 2, &dp));
        assert!(!grpc_prefill_rank_known("grpc://p@0", 2, &dp));
        assert!(grpc_prefill_rank_known("grpc://p@1", 2, &dp));
        assert!(grpc_prefill_rank_known("grpc://p@2", 3, &dp));
        dp.data_parallel_size_local = 1;
        assert!(!grpc_prefill_rank_known("grpc://p@2", 3, &dp));
        assert!(grpc_prefill_rank_known("grpc://p", 1, &dp));
        dp.data_parallel_rank = 0;
        assert!(!grpc_prefill_rank_known("grpc://p", 2, &dp));
        dp.data_parallel_size_local = 2;
        assert!(grpc_prefill_rank_known("grpc://p", 2, &dp));
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_prefill_shares_a_hot_prefix_while_a_compatible_rank_has_room() {
        let p = build_dp_workers(
            "grpc://prefill",
            2,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            None,
            PdWorkerMetadata {
                running: Some(4),
                ..Default::default()
            },
            &CircuitBreakerConfig::default(),
            None,
        )
        .unwrap();
        let d = pool("d", 1);
        let manager = PdLoadManager::default();
        let tokens: Vec<u32> = (0..33).collect();
        let policy = resident_prefix_policy(&p, &tokens);
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut ctx = context();
        ctx.prefill_inputs = Some(&inputs);
        ctx.prefill_pricing = Some(StagePricing::Validated(&validated));
        let admit = |ctx: &PdRequestContext<'_>| {
            manager
                .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, ctx, true))
                .unwrap()
        };
        let warm: Vec<_> = (0..4)
            .map(|_| {
                let (pair, attempt) = admit(&ctx);
                assert_eq!(pair.prefill.endpoint.dp_rank, Some(1));
                attempt
            })
            .collect();
        let mut probe = ctx.clone();
        probe.probe = true;
        assert_eq!(admit(&probe).0.prefill.worker_index, 1);
        let pairs = HashSet::from([(
            PdEndpoint::for_worker(&*p[1]),
            PdEndpoint::for_worker(&*d[0]),
        )]);
        let mut restricted = ctx.clone();
        restricted.worker_pairs = Some(&pairs);
        assert_eq!(admit(&restricted).0.prefill.worker_index, 1);

        let mut peers: Vec<_> = (0..4)
            .map(|_| {
                let (cold, lease) = admit(&ctx);
                assert_eq!(cold.prefill.endpoint.dp_rank, Some(0));
                assert_eq!(cold.prefill.new_prefill_tokens, Some(33));
                assert_eq!(cold.prefill.credited_prefix_tokens, Some(0));
                lease
            })
            .collect();
        // Both ranks now have a full batch. Do not cap or queue the next hit.
        let (hot, next) = admit(&ctx);
        assert_eq!(hot.prefill.endpoint.dp_rank, Some(1));
        assert_eq!(hot.prefill.credited_prefix_tokens, Some(32));
        // The peer still has a shorter queue even though both ranks are busy.
        let (spill, extra) = admit(&ctx);
        assert_eq!(spill.prefill.endpoint.dp_rank, Some(0));
        assert_eq!(admit(&ctx).0.prefill.worker_index, 1);
        drop(extra);
        peers.pop().unwrap().finish_prefill();
        assert_eq!(admit(&ctx).0.prefill.worker_index, 0);
        drop((warm, next, peers));
        assert!(manager.snapshot().is_empty());
        assert_eq!(admit(&ctx).0.prefill.worker_index, 1);
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_hot_prefix_compares_only_eligible_peers() {
        let d = pool("d", 1);
        let tokens: Vec<u32> = (0..33).collect();
        // P1 has the prefix. P2 is the cheapest cold peer but has no free
        // slots. Among P0 and P3, token work favors P3 even for tied queues.
        for (counts, last_width, expected) in [
            ([1, 4, 4, 2], Some(4), 3),
            ([4, 6, 5, 4], Some(4), 3),
            ([4, 6, 5, 4], Some(3), 1),
            ([4, 6, 5, 4], None, 1),
        ] {
            let p = pool("p", 4);
            let policy = resident_prefix_policy(&p, &tokens);
            let (inputs, prices) = token_inputs(&p, &tokens, &policy);
            let validated = prices.validate(&p);
            let mut ctx = context();
            ctx.prefill_inputs = Some(&inputs);
            ctx.prefill_pricing = Some(StagePricing::Validated(&validated));
            let mut loads = Loads::new();
            let widths = [Some(4), Some(4), Some(4), last_width];
            for (i, worker) in p.iter().enumerate() {
                if let Some(width) = widths[i] {
                    worker
                        .load_state()
                        .unwrap()
                        .prefill_window
                        .set(width)
                        .unwrap();
                }
                loads.insert(
                    (Stage::Prefill, PdEndpoint::for_worker(worker.as_ref())),
                    PdLoadSample {
                        prefill_requests: counts[i],
                        active_prefill_tokens: [90, 6, 5, 40][i],
                        ..Default::default()
                    },
                );
            }
            let pair = select_pair(&loads, &p, &d, &policy, &policy, &ctx, true).unwrap();
            assert_eq!(pair.prefill.worker_index, expected);
            let credit = if expected == 1 { 32 } else { 0 };
            assert_eq!(pair.prefill.credited_prefix_tokens, Some(credit));
        }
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
            select_decode(&loads, &workers, &policy, &decode_context)
                .unwrap()
                .0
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
                        assert_eq!(work.lookup_available, expected_tokens[0] == 1);
                        assert_eq!(
                            context
                                .prefill_prediction(workers[0].url())
                                .as_ref()
                                .and_then(|prediction| prediction.cached_tokens()),
                            (expected_tokens[0] == 1).then_some(32),
                        );
                        select_pair(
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
            let receipt = selection.prefill_trace.as_ref().unwrap().receipt;
            assert_eq!(receipt.new_prefill_tokens, Some(expected));
            assert_eq!(receipt.target_index, expected_worker);
            assert_eq!(receipt.credited_tokens, Some(33 - expected));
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
            .unwrap();
        assert_eq!(first.prefill.worker_index, 1);
        let (second, b) = manager
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context(), true))
            .unwrap();
        let (inputs, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut context = context();
        context.prefill_inputs = Some(&inputs);
        context.prefill_pricing = Some(StagePricing::Validated(&validated));
        let (selection, known) = manager
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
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
            session: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        }
    }

    fn token_least_load() -> crate::policies::LeastLoadPolicy {
        crate::policies::LeastLoadPolicy::with_prefill_signal(
            crate::config::LeastLoadSignal::Tokens,
        )
    }

    fn set_prefill_load(
        loads: &mut Loads,
        worker: &Arc<dyn Worker>,
        requests: usize,
        tokens: u64,
        unknown: usize,
    ) {
        let sample = loads
            .entry((Stage::Prefill, PdEndpoint::for_worker(worker.as_ref())))
            .or_default();
        sample.prefill_requests = requests;
        sample.active_prefill_tokens = tokens;
        sample.unknown_prefill_requests = unknown;
    }

    /// `n` 1 KiB blocks of one character: `n * 256` estimated tokens.
    fn blocks(chars: &str) -> String {
        chars.chars().map(|c| c.to_string().repeat(1024)).collect()
    }

    #[test]
    fn token_prefill_ranks_by_inflight_prompt_tokens() {
        let p = pool("tp", 3);
        let d = pool("td", 1);
        let mut loads = Loads::new();
        set_prefill_load(&mut loads, &p[0], 1, 10_000, 0);
        set_prefill_load(&mut loads, &p[1], 3, 100, 0);
        set_prefill_load(&mut loads, &p[2], 2, 9_000, 0);
        let decode = crate::policies::LeastLoadPolicy::new();
        let body = "x".repeat(400);
        let request = PdRequestContext {
            legacy_policy_input: Some(&body),
            ..context()
        };
        // 10000 + 512, 100 + 3 * 512, 9000 + 2 * 512 prompt tokens.
        let picked = select_pair(
            &loads,
            &p,
            &d,
            &token_least_load(),
            &decode,
            &request,
            false,
        )
        .unwrap()
        .prefill;
        assert_eq!(picked.worker_index, 1);
        assert_eq!(picked.new_prefill_tokens, Some(100));
        assert_eq!(picked.credited_prefix_tokens, Some(0));
        // A health probe ranks the same way.
        let probe = PdRequestContext {
            probe: true,
            legacy_policy_input: Some(&body),
            ..context()
        };
        let probed = select_pair(&loads, &p, &d, &token_least_load(), &decode, &probe, false);
        assert_eq!(probed.unwrap().prefill.worker_index, 1);

        // The request signal keeps ranking by requests and sizes nothing.
        let picked = select_pair(&loads, &p, &d, &decode, &decode, &request, false)
            .unwrap()
            .prefill;
        assert_eq!(picked.worker_index, 0);
        assert_eq!(picked.new_prefill_tokens, None);
    }

    #[test]
    fn token_prefill_compares_request_counts_while_a_size_is_unknown() {
        let p = pool("tu", 2);
        let d = pool("tud", 1);
        let mut loads = Loads::new();
        set_prefill_load(&mut loads, &p[0], 1, 10_000, 0);
        set_prefill_load(&mut loads, &p[1], 3, 100, 1);
        let decode = crate::policies::LeastLoadPolicy::new();
        let body = "x".repeat(400);
        let request = PdRequestContext {
            legacy_policy_input: Some(&body),
            ..context()
        };
        let picked = select_pair(
            &loads,
            &p,
            &d,
            &token_least_load(),
            &decode,
            &request,
            false,
        )
        .unwrap()
        .prefill;
        // One request against three, and the pick is still sized.
        assert_eq!(picked.worker_index, 0);
        assert_eq!(picked.new_prefill_tokens, Some(100));
    }

    #[test]
    fn token_prefill_soft_pin_holds_under_the_token_fair_share() {
        use crate::session_affinity::{SessionAffinity, StagePins, StageSession};
        let p = pool("tsoft", 2);
        let d = pool("tsoftd", 1);
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::soft(7200)),
            decode: Arc::new(SessionAffinity::off()),
        };
        let decode = crate::policies::LeastLoadPolicy::new();
        let policy = token_least_load();
        let mut loads = Loads::new();
        set_prefill_load(&mut loads, &p[0], 0, 5_000, 0);
        let select = |loads: &Loads, body: &str| {
            let context = PdRequestContext {
                legacy_policy_input: Some(body),
                session: Some(StageSession {
                    key: "s1",
                    pins: &pins,
                    parent: None,
                    hold: None,
                }),
                ..context()
            };
            select_pair(loads, &p, &d, &policy, &decode, &context, false)
                .unwrap()
                .prefill
        };
        let charged = |pick: &crate::policies::pd::StageDecision| {
            (pick.new_prefill_tokens, pick.credited_prefix_tokens)
        };
        assert_eq!(select(&loads, &blocks("ab")).worker_index, 1);

        // Below the fair share of the token loads, the pin holds and the turn
        // is charged its growth.
        set_prefill_load(&mut loads, &p[1], 0, 2_000, 0);
        let hit = select(&loads, &blocks("abc"));
        assert_eq!(hit.worker_index, 1);
        assert_eq!(hit.affinity_outcome, Some("sticky_hit"));
        assert_eq!(charged(&hit), (Some(256), Some(512)));

        // At or above it, the policy places again by tokens and the session
        // moves, charged its whole prompt.
        set_prefill_load(&mut loads, &p[1], 0, 50_000, 0);
        let moved = select(&loads, &blocks("abcd"));
        assert_eq!(moved.worker_index, 0);
        assert_eq!(moved.affinity_outcome, None);
        assert_eq!(charged(&moved), (Some(1024), Some(0)));
    }

    #[test]
    fn token_prefill_pins_sessions_and_charges_a_sticky_hit_its_growth() {
        use crate::session_affinity::{SessionAffinity, StagePins, StageSession};
        let p = pool("ts", 2);
        let d = pool("tsd", 1);
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::hard(7200)),
            decode: Arc::new(SessionAffinity::off()),
        };
        let decode = crate::policies::LeastLoadPolicy::new();
        let policy = token_least_load();
        let mut loads = Loads::new();
        set_prefill_load(&mut loads, &p[0], 0, 5_000, 0);
        let select_full = |loads: &Loads, key: &str, body: &str| {
            let context = PdRequestContext {
                legacy_policy_input: Some(body),
                session: Some(StageSession {
                    key,
                    pins: &pins,
                    parent: None,
                    hold: None,
                }),
                ..context()
            };
            select_pair(loads, &p, &d, &policy, &decode, &context, false).unwrap()
        };
        let select = |loads: &Loads, key: &str, body: &str| select_full(loads, key, body).prefill;
        let charged = |pick: &crate::policies::pd::StageDecision| {
            (pick.new_prefill_tokens, pick.credited_prefix_tokens)
        };

        // A new session goes to the fewest prompt tokens, charged whole.
        let first = select(&loads, "s1", &blocks("ab"));
        assert_eq!(first.worker_index, 1);
        assert_eq!(charged(&first), (Some(512), Some(0)));

        // Its worker gets busier; the pin keeps the session there, and the
        // turn is charged only what it added.
        set_prefill_load(&mut loads, &p[1], 0, 50_000, 0);
        let hit = select_full(&loads, "s1", &blocks("abc"));
        // The pick records the turn on the pin and stays on the busier worker:
        // only a kv_aware Prefill pick is diverted from a hotspot.
        assert!(hit.prefill_prompt.is_some() && hit.diverted_from.is_none());
        let hit = hit.prefill;
        assert_eq!(hit.worker_index, 1);
        assert_eq!(hit.affinity_outcome, Some("sticky_hit"));
        assert_eq!(charged(&hit), (Some(256), Some(512)));

        // A rewritten history is credited only up to the change.
        let rewritten = select(&loads, "s1", &blocks("axcd"));
        assert_eq!(charged(&rewritten), (Some(768), Some(256)));

        // A new session is placed by tokens, not by session counts: the
        // busier worker holds a session but the other one has more tokens.
        set_prefill_load(&mut loads, &p[0], 0, 90_000, 0);
        let second = select(&loads, "s2", &blocks("z"));
        assert_eq!(second.worker_index, 1);
        assert_eq!(charged(&second), (Some(256), Some(0)));

        // A turn that skips the prefix cache is charged its whole prompt.
        let skip = format!(
            r#"{{"skip_reading_prefix_cache":true,"prompt":"{}"}}"#,
            blocks("abcd")
        );
        let skipped = select(&loads, "s1", &skip);
        assert_eq!(skipped.affinity_outcome, Some("sticky_hit"));
        assert_eq!(skipped.credited_prefix_tokens, Some(0));
        assert_eq!(
            skipped.new_prefill_tokens,
            Some((skip.len() as u64).div_ceil(4))
        );
    }

    #[test]
    fn a_child_session_inherits_its_parents_prefill_worker() {
        use crate::session_affinity::{SessionAffinity, StagePins, StageSession};
        let p = pool("inh", 2);
        let d = pool("inhd", 1);
        let parent_header = http::HeaderName::from_static("x-parent-session-id");
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::hard(7200).with_parent_header(Some(parent_header))),
            decode: Arc::new(SessionAffinity::off()),
        };
        let decode = crate::policies::LeastLoadPolicy::new();
        let policy = token_least_load();
        let mut loads = Loads::new();
        let select = |loads: &Loads, key: &str, parent: Option<&str>, body: &str| {
            let context = PdRequestContext {
                legacy_policy_input: Some(body),
                session: Some(StageSession {
                    key,
                    pins: &pins,
                    parent,
                    hold: None,
                }),
                ..context()
            };
            select_pair(loads, &p, &d, &policy, &decode, &context, false)
                .unwrap()
                .prefill
        };
        let charged = |pick: &crate::policies::pd::StageDecision| {
            (pick.new_prefill_tokens, pick.credited_prefix_tokens)
        };

        set_prefill_load(&mut loads, &p[0], 0, 5_000, 0);
        let parent = select(&loads, "parent", None, &blocks("ab"));
        assert_eq!(parent.worker_index, 1);

        // The parent's worker now holds more prompt tokens, but a child that
        // names the parent goes there, as a new session charged whole.
        set_prefill_load(&mut loads, &p[1], 0, 50_000, 0);
        let child = select(&loads, "child", Some("parent"), &blocks("abc"));
        assert_eq!(child.worker_index, 1);
        assert_eq!(child.affinity_outcome, None);
        assert_eq!(charged(&child), (Some(768), Some(0)));

        // A session without a parent is placed by prompt tokens.
        assert_eq!(select(&loads, "other", None, &blocks("z")).worker_index, 0);

        // The child's next turn is a sticky hit sized against its own prompt.
        let hit = select(&loads, "child", None, &blocks("abcd"));
        assert_eq!(hit.worker_index, 1);
        assert_eq!(hit.affinity_outcome, Some("sticky_hit"));
        assert_eq!(charged(&hit), (Some(256), Some(768)));
    }

    /// A request that goes to Decode without prefill, as a prefill bypass
    /// sends it (or a Decode-only completion with several prompts), releases
    /// P with `skip_prefill`. The session pin keeps the body P last computed,
    /// so the next sticky hit is credited only what it shares with that one.
    #[test]
    fn token_prefill_skipped_prefill_keeps_the_session_prompt() {
        use crate::session_affinity::{SessionAffinity, StagePins, StageSession};
        let manager = Arc::new(PdLoadManager::default());
        let p = pool("tk", 1);
        let d = pool("tkd", 1);
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::hard(7200)),
            decode: Arc::new(SessionAffinity::off()),
        };
        let decode = crate::policies::LeastLoadPolicy::new();
        let policy = token_least_load();
        let admit = |body: &str| {
            let context = PdRequestContext {
                legacy_policy_input: Some(body),
                session: Some(StageSession {
                    key: "s1",
                    pins: &pins,
                    parent: None,
                    hold: None,
                }),
                ..context()
            };
            manager
                .admit(|loads| select_pair(loads, &p, &d, &policy, &decode, &context, true))
                .unwrap()
        };

        // P computes "ab".
        drop(admit(&blocks("ab")));
        // "abcd" goes to Decode alone, in the order the bypass releases P.
        let (_, skipped) = admit(&blocks("abcd"));
        skipped.skip_prefill();
        skipped.begin_decode();
        drop(skipped);
        // The next turn is credited only "ab", not "abcd".
        let (next, _) = admit(&blocks("abcde"));
        assert_eq!(next.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(next.prefill.credited_prefix_tokens, Some(512));
        // P ran "abcde", so the turn after it is credited all of it.
        let (after, _) = admit(&blocks("abcdef"));
        assert_eq!(after.prefill.credited_prefix_tokens, Some(1280));
    }

    /// P's pick records the body on the session pin before Decode is chosen.
    /// A pair that then finds no Decode is never admitted, so the pin gets
    /// its previous body back.
    #[test]
    fn token_prefill_a_pair_without_decode_keeps_the_session_prompt() {
        use crate::session_affinity::{SessionAffinity, StagePins, StageSession};

        #[derive(Debug)]
        struct NoDecode;
        impl crate::policies::LoadBalancingPolicy for NoDecode {
            fn select_worker_with_headers(
                &self,
                _workers: &[Arc<dyn Worker>],
                _request_text: Option<&str>,
                _headers: Option<&RequestHeaders>,
            ) -> Option<usize> {
                None
            }
            fn name(&self) -> &'static str {
                "no_decode"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let manager = Arc::new(PdLoadManager::default());
        let p = pool("tk", 1);
        let d = pool("tkd", 1);
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::hard(7200)),
            decode: Arc::new(SessionAffinity::off()),
        };
        let policy = token_least_load();
        let admit = |body: &str, decode: &dyn crate::policies::LoadBalancingPolicy| {
            let context = PdRequestContext {
                legacy_policy_input: Some(body),
                session: Some(StageSession {
                    key: "s1",
                    pins: &pins,
                    parent: None,
                    hold: None,
                }),
                ..context()
            };
            manager.admit(|loads| select_pair(loads, &p, &d, &policy, decode, &context, true))
        };
        let decode = crate::policies::LeastLoadPolicy::new();

        // P computes "ab".
        drop(admit(&blocks("ab"), &decode).unwrap());
        // "abcd" picks P (a sticky hit) but no Decode.
        assert!(admit(&blocks("abcd"), &NoDecode).is_none());
        // The next turn is credited only "ab", not "abcd".
        let (next, _) = admit(&blocks("abcde"), &decode).unwrap();
        assert_eq!(next.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(next.prefill.credited_prefix_tokens, Some(512));
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn health_probes_skip_kv_decision_spans() {
        let p = pool("probe-p", 1);
        let d = pool("probe-d", 1);
        let policy = crate::policies::KvAwarePolicy::default();
        let probe = PdRequestContext {
            probe: true,
            ..context()
        };
        let selected = select_pair(&Loads::new(), &p, &d, &policy, &policy, &probe, false).unwrap();
        assert!(selected.prefill_trace.is_none());
        assert!(selected.decode_trace.is_none());
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn pd_decisions_count_selected_stages_and_skip_provisional_decode() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let p = pool("prefill", 1);
        let d = pool("decode", 1);
        let registry = WorkerRegistry::new();
        registry.register(p[0].clone());
        registry.register(d[0].clone());

        let policy = KvAwarePolicy::default();
        let loads = Loads::new();
        let stage_samples = || {
            let mut lines: Vec<String> = handle
                .render()
                .lines()
                .filter(|line| line.starts_with("vllm_router_policy_decisions_total{"))
                .map(str::to_owned)
                .collect();
            lines.sort_unstable();
            lines
        };
        let mut probe = context();
        probe.probe = true;
        let rr = crate::policies::RoundRobinPolicy::new();
        let power = crate::policies::PowerOfTwoPolicy::new();
        for stage_policy in [&policy as &dyn LoadBalancingPolicy, &rr, &power] {
            select_pair(&loads, &p, &d, stage_policy, stage_policy, &probe, true).unwrap();
        }
        assert!(stage_samples().is_empty());
        assert!(!handle
            .render()
            .contains("vllm_router_processed_requests_total"));
        let prefill = r#"vllm_router_policy_decisions_total{policy="kv_aware",worker="0"} 1"#;
        let decode = r#"vllm_router_policy_decisions_total{policy="kv_aware",worker="1"} 1"#;
        select_pair(&loads, &p, &d, &policy, &policy, &context(), false).unwrap();
        assert_eq!(stage_samples(), [prefill]);
        select_decode(&loads, &d, &policy, &context()).unwrap();
        assert_eq!(stage_samples(), [prefill, decode]);

        // A priced prefill takes the early-return path. Mixing it with a
        // non-KV policy also exercises slot forwarding on a projected worker.
        let tokens = vec![42; 33];
        let priced_policy = prefix_policy_with_blocks(&p, &tokens, 1);
        let (inputs, prices) = token_inputs(&p, &tokens, &priced_policy);
        let validated = prices.validate(&p);
        let mut ctx = context();
        ctx.prefill_inputs = Some(&inputs);
        ctx.prefill_pricing = Some(StagePricing::Validated(&validated));
        let selected = select_pair(&loads, &p, &d, &priced_policy, &rr, &ctx, true).unwrap();
        assert!(selected.prefill.new_prefill_tokens.is_some());
        assert_eq!(
            stage_samples(),
            [
                r#"vllm_router_policy_decisions_total{policy="kv_aware",worker="0"} 2"#,
                decode,
                r#"vllm_router_policy_decisions_total{policy="round_robin",worker="1"} 1"#,
            ]
        );
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn decode_stage_forwards_pool_credit_for_equal_prices() {
        use crate::policies::{KvAwareOps, PromptHashes};

        let workers = pool("d", 2);
        let prompts = [vec![42; 33]];
        let policy = prefix_policy_with_blocks(&workers, &prompts[0], 0);
        let inputs = workers
            .iter()
            .map(|worker| (worker.as_ref(), prompts.as_slice(), true))
            .collect::<Vec<_>>();
        let prices = policy
            .prepare_decode_prices(&inputs, &mut PromptHashes::new(), false)
            .unwrap();
        let mut validated = prices.validate(&workers);
        assert_eq!(
            validated.tokens()[workers[0].url()],
            validated.tokens()[workers[1].url()]
        );
        validated.set_decode_pool_credit_for_test(workers[1].as_ref(), 8);
        let ctx = PdRequestContext {
            decode_pricing: Some(StagePricing::Validated(&validated)),
            ..context()
        };
        let (selection, _) = select_decode(&Loads::new(), &workers, &policy, &ctx).unwrap();
        assert_eq!(selection.worker_index, 1);
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn queued_prefill_preserves_native_least_load() {
        use crate::policies::pd::ProgramPick;
        let manager = PdLoadManager::default();
        let p = pool("p", 2);
        let d = pool("d", 1);
        let policy = crate::policies::LeastLoadPolicy::new();
        let _active = [0, 1, 1].map(|i| manager.admit_bound(p[i].clone(), d[0].clone()));
        let native_pick = || {
            manager
                .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context(), true))
                .unwrap()
                .0
                .prefill
                .worker_index
        };
        assert_eq!(manager.prefill_loads(&p), [1, 2]);
        assert_eq!(native_pick(), 0);
        let registry = Arc::new(crate::core::WorkerRegistry::new());
        for worker in &p {
            registry.register(worker.clone());
        }
        let waiting = [0, 1].map(|prior| {
            manager
                .reserve_prefill(&p, &registry, |loads| {
                    use crate::policies::pd::PdReadLoad;
                    assert_eq!(
                        loads
                            .sample(Stage::Prefill, &PdEndpoint::for_worker(p[0].as_ref()))
                            .requests,
                        1 + prior
                    );
                    Some(ProgramPick {
                        index: 0,
                        missing_tokens: Some(32),
                        context_tokens: Some(32),
                    })
                })
                .unwrap()
                .1
        });
        assert_eq!(native_pick(), 0);
        assert_eq!(manager.prefill_loads(&p), [1, 2]);
        drop(waiting);
        assert_eq!(manager.prefill_loads(&p), [1, 2]);
        assert_eq!(native_pick(), 0);
    }

    #[cfg(all(feature = "cpu", feature = "ready"))]
    #[test]
    fn queued_prefill_prices_verified_work_then_degrades_the_whole_pool() {
        use crate::policies::pd::ProgramPrefillInput;
        use std::hash::{DefaultHasher, Hash, Hasher};
        let p = pool("p", 2);
        let tokens = vec![42; 33];
        let policy = resident_prefix_policy(&p, &tokens);
        let (_, prices) = token_inputs(&p, &tokens, &policy);
        let validated = prices.validate(&p);
        let mut input = ProgramPrefillInput {
            workers: &p,
            key: Some(("model", "program")),
            prompt_tokens: 33,
            recompute_weight: 8,
        };
        let mut loads = Loads::new();
        let key = (Stage::Prefill, PdEndpoint::for_worker(p[1].as_ref()));
        loads.insert(
            key.clone(),
            PdLoadSample {
                prefill_requests: 1,
                active_prefill_tokens: 40,
                ..Default::default()
            },
        );
        let pick = input.select(&policy, &loads, Some(&validated)).unwrap();
        assert_eq!(pick.index, 1);
        assert_eq!(pick.missing_tokens, Some(1));
        // Equalize the 32-token prefix advantage. Occupancy still wins.
        loads.get_mut(&key).unwrap().active_prefill_tokens = 32 * 8;
        assert_eq!(
            input
                .select(&policy, &loads, Some(&validated))
                .unwrap()
                .index,
            0
        );
        let other = (Stage::Prefill, PdEndpoint::for_worker(p[0].as_ref()));
        loads.entry(other.clone()).or_default().prefill_requests = 1;
        for id in ["a", "b", "c", "d"] {
            let program = ("model", id);
            input.key = Some(program);
            let expected = (0..p.len())
                .max_by_key(|&i| {
                    let mut hash = DefaultHasher::new();
                    (program, PdEndpoint::for_worker(p[i].as_ref())).hash(&mut hash);
                    hash.finish()
                })
                .unwrap();
            assert_eq!(
                input
                    .select(&policy, &loads, Some(&validated))
                    .unwrap()
                    .index,
                expected
            );
        }
        loads.remove(&other);
        loads.get_mut(&key).unwrap().active_prefill_tokens = 40;
        loads.get_mut(&key).unwrap().unknown_prefill_requests = 1;
        assert_eq!(
            input
                .select(&policy, &loads, Some(&validated))
                .unwrap()
                .index,
            0
        );
    }

    #[test]
    fn pair_selection_and_deferred_decode_only_read_the_input_snapshot() {
        let p = pool("prefill", 3);
        let d = pool("decode", 2);
        p[0].set_healthy(false);
        let mut loads = Loads::new();
        loads.insert(
            (Stage::Prefill, PdEndpoint::for_worker(p[1].as_ref())),
            PdLoadSample {
                prefill_requests: 3,
                ..Default::default()
            },
        );
        loads.insert(
            (Stage::Decode, PdEndpoint::for_worker(d[1].as_ref())),
            PdLoadSample {
                pending_decode_requests: 1,
                ..Default::default()
            },
        );
        let before = loads.clone();
        let policy = crate::policies::LeastLoadPolicy::new();
        let decision = select_pair(&loads, &p, &d, &policy, &policy, &context(), false).unwrap();
        assert_eq!(decision.prefill.worker_index, 2);
        assert_eq!(decision.decode.worker_index, 0);
        let refreshed = [d[1].clone(), d[0].clone()];
        let (committed, _) = select_decode(&loads, &refreshed, &policy, &context()).unwrap();
        assert_eq!(committed.worker_index, 1);
        assert_eq!(committed.endpoint, decision.decode.endpoint);
        assert_eq!(loads, before);
        assert!(p.iter().chain(&d).all(|worker| worker.load() == 0));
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
            select_pair(&Loads::new(), &p, &d, &policy, &policy, &context, true).unwrap();
        assert_eq!(selected.prefill.worker_index, 1);
        assert_eq!(selected.decode.worker_index, 0);
        let empty = HashSet::new();
        context.worker_pairs = Some(&empty);
        assert!(select_pair(&Loads::new(), &p, &d, &policy, &policy, &context, true).is_none());
    }

    fn admit(
        manager: &Arc<PdLoadManager>,
        p: &[Arc<dyn Worker>],
        d: &[Arc<dyn Worker>],
    ) -> (ObservedPdSelection, PdAttempt) {
        let policy = KvAwarePolicy::default();
        manager
            .admit(|loads| select_pair(loads, p, d, &policy, &policy, &context(), true))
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
            session: None,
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
    ) -> (ObservedPdSelection, PdAttempt) {
        manager
            .admit(|loads| select_pair(loads, p, d, policy, policy, context, true))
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
        let (selection, attempt) = manager
            .admit_deferred(|loads| select_pair(loads, &p, &d, &policy, &policy, &context(), false))
            .unwrap();

        // Nothing is charged for the provisional decode pick.
        assert!(attempt.decode_pending_commit());
        assert!(attempt.decode_endpoint().is_none());
        assert_eq!(selection.decode.worker_index, 0);
        assert!(
            selection.decode_trace.is_none(),
            "the provisional pick has no receipt"
        );
        assert!(manager
            .snapshot()
            .keys()
            .all(|(stage, _)| *stage == Stage::Prefill));

        // The commitment sees the live snapshot and charges exactly once.
        d[0].set_healthy(false);
        let decision = manager
            .commit_decode(&attempt, |loads| {
                let (decision, receipt) = select_decode(loads, &d, &policy, &context())?;
                let receipt = receipt.unwrap();
                assert_eq!(receipt.stage, KvDecisionStage::Decode);
                assert_eq!(receipt.target_index, decision.worker_index);
                Some((decision, Some(receipt)))
            })
            .unwrap();
        assert!(!attempt.decode_pending_commit());
        assert_eq!(
            decision.worker_index, 1,
            "the provisional worker left before commit"
        );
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
                select_decode(loads, &d, &policy, &context())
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
                            select_pair(loads, &p, &d, &policy, &policy, &context, false)?;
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
                    select_decode(loads, &d, &policy, &context)
                })
                .unwrap();
            let pending = sample(&manager, Stage::Decode, &decision.endpoint);
            assert_eq!(pending.pending_decode_requests, 1);
            assert_eq!(pending.decode_tokens(), Some(33));
            assert_eq!(pending.unknown_decode_requests, 0);
            assert!(manager
                .commit_decode(&attempt, |loads| {
                    select_decode(loads, &d, &policy, &context)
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
            .admit_deferred(|loads| select_pair(loads, &p, &d, &policy, &policy, &context(), false))
            .unwrap();
        attempt.finish_prefill();
        // A cancelled request closes the unbound state before dispatch.
        attempt.finish_decode();
        assert!(manager
            .commit_decode(&attempt, |loads| {
                select_decode(loads, &d, &policy, &context())
            })
            .is_none());
        assert!(manager.snapshot().is_empty());

        // A refused commit keeps the attempt open, so a retry can still land.
        let (_, retry) = manager
            .admit_deferred(|loads| select_pair(loads, &p, &d, &policy, &policy, &context(), false))
            .unwrap();
        assert!(manager.commit_decode(&retry, |_| None).is_none());
        assert!(retry.decode_pending_commit());
        assert!(manager
            .commit_decode(&retry, |loads| {
                select_decode(loads, &d, &policy, &context())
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
                        select_pair(loads, &p, &d, &policy, &policy, &context(), false)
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
                        select_pair(loads, &p, &d, &policy, &policy, &context(), false)
                    })
                    .unwrap();
                manager
                    .commit_decode(&attempt, |loads| {
                        select_decode(loads, &d, &policy, &context())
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
        let next = select_pair(&loads, &p, &d, &policy, &unbound_decode, &ctx, true).unwrap();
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

    #[tokio::test]
    async fn releasing_response_does_not_release_either_pending_abort() {
        let manager = Arc::new(PdLoadManager::default());
        let (selection, attempt) = admit(&manager, &pool("p", 1), &pool("d", 1));
        attempt.begin_decode();
        let (p, prefill_done) = tokio::sync::oneshot::channel::<()>();
        let (d, decode_done) = tokio::sync::oneshot::channel::<()>();
        attempt.drain_leg(Stage::Prefill, prefill_done);
        attempt.drain_leg(Stage::Decode, decode_done);
        attempt.release();
        let prefill =
            || sample(&manager, Stage::Prefill, &selection.prefill.endpoint).prefill_requests;
        let decode =
            || sample(&manager, Stage::Decode, &selection.decode.endpoint).active_decode_requests;
        assert_eq!((prefill(), decode()), (1, 1));
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            drop(p);
            while prefill() != 0 {
                tokio::task::yield_now().await;
            }
            assert_eq!(decode(), 1);
            drop(d);
            while decode() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &RejectDecode, &context(), true))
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
            .admit(|loads| select_pair(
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
    fn prefill_progress_replaces_only_the_reporting_attempts_charge() {
        let manager = PdLoadManager::default();
        let p = pool("p", 1);
        let d = pool("d", 1);
        let policy = KvAwarePolicy::default();
        let admit = |tokens| {
            manager
                .admit_deferred(|loads| {
                    let mut pair = select_pair(loads, &p, &d, &policy, &policy, &context(), false)?;
                    pair.prefill.new_prefill_tokens = tokens;
                    Some(pair)
                })
                .unwrap()
        };
        let (pair, peer) = admit(Some(7));
        let load = || {
            let s = sample(&manager, Stage::Prefill, &pair.prefill.endpoint);
            (
                s.prefill_requests,
                s.unknown_prefill_requests,
                s.active_prefill_tokens,
            )
        };
        for initial in [None, Some(10)] {
            let (_, attempt) = admit(initial);
            attempt.apply_prefill_progress(3);
            assert_eq!(load(), (2, 0, 10));
            attempt.apply_prefill_progress(u64::MAX);
            assert_eq!(load(), (2, 0, 10));
            attempt.apply_prefill_progress(9);
            assert_eq!(load(), (2, 0, 16));
            attempt.finish_prefill();
            attempt.apply_prefill_progress(5);
            assert_eq!(load(), (1, 0, 7));
        }

        // An earlier report must not overflow the next admission either.
        peer.apply_prefill_progress(u64::MAX);
        let (_, next) = admit(Some(1));
        assert_eq!(load(), (2, 1, u64::MAX));
        drop(peer);
        assert_eq!(load(), (1, 1, 0));
        drop(next);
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
                        select_pair(loads, &p, &d, &policy, &policy, &context(), true)?;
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
    fn decode_rechecks_availability_after_prefill_scoring() {
        // Deterministically open D0 between the initial pair filter and D selection.
        #[derive(Debug)]
        struct OpenDecode(Arc<dyn Worker>);
        impl LoadBalancingPolicy for OpenDecode {
            fn select_worker_with_headers(
                &self,
                _: &[Arc<dyn Worker>],
                _: Option<&str>,
                _: Option<&RequestHeaders>,
            ) -> Option<usize> {
                self.0.circuit_breaker().force_open();
                Some(0)
            }
            fn name(&self) -> &'static str {
                "open-decode"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let p = pool("p", 1);
        for bind_decode in [false, true] {
            let d = pool("d", 2);
            let prefill = OpenDecode(d[0].clone());
            let decode = crate::policies::RoundRobinPolicy::new();
            let result = select_pair(
                &Loads::new(),
                &p,
                &d,
                &prefill,
                &decode,
                &context(),
                bind_decode,
            )
            .unwrap();
            assert_eq!(result.decode.worker_index, 1);
            assert_eq!(
                result.decode.endpoint,
                PdEndpoint::for_worker(d[1].as_ref())
            );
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &context, true))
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
                        select_pair(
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
            .admit(|loads| select_pair(loads, &p, &d, &rr, &kv, &context(), true))
            .unwrap();
        let (second, b) = manager
            .admit(|loads| select_pair(loads, &p, &d, &rr, &kv, &context(), true))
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
                session: None,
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
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &ctx("model-b"), true))
            .unwrap();
        assert_eq!(selection.prefill.endpoint.http_url, "http://p1");
        drop(attempt);

        // Request for model-c: only the unlabeled worker keeps it routable.
        let (selection, attempt) = manager
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &ctx("model-c"), true))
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
                select_pair(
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
        let aliased = |url: &str, role| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorker::new(url.into(), role).with_labels(HashMap::from([
                    ("model_id".into(), "model-a".into()),
                    ("served_model_aliases".into(), "alias-a".into()),
                ])),
            )
        };
        let p = [aliased(
            "grpc://p:50051",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )];
        let d = [aliased("grpc://d:50051", WorkerType::Decode)];
        assert!(manager
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &ctx("alias-a"), true))
            .is_none());
        let (_, attempt) = manager
            .admit(|loads| select_pair(loads, &p, &d, &policy, &policy, &ctx("model-a"), true))
            .unwrap();
        drop(attempt);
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

    fn stage_pins(prefill: bool, decode: bool) -> crate::session_affinity::StagePins {
        use crate::session_affinity::{SessionAffinity, StagePins};
        let pin = |on: bool| {
            Arc::new(if on {
                SessionAffinity::hard(7200)
            } else {
                SessionAffinity::off()
            })
        };
        StagePins {
            prefill: pin(prefill),
            decode: pin(decode),
        }
    }

    fn pinned_context<'a>(
        key: &'a str,
        pins: &'a crate::session_affinity::StagePins,
    ) -> PdRequestContext<'a> {
        let mut context = context();
        context.session = Some(crate::session_affinity::StageSession {
            key,
            pins,
            parent: None,
            hold: None,
        });
        context
    }

    /// Sticky turns skip the policy, so the pin has to count them, under the
    /// same worker label the policy would use.
    #[test]
    fn sticky_stage_turns_count_like_policy_picks() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy};
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let (p, d) = (pool("p", 2), pool("d", 2));
        for worker in p.iter().chain(&d) {
            registry.register(worker.clone());
        }
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let pins = stage_pins(true, true);
        let context = pinned_context("body|s|", &pins);
        let turn = || {
            select_pair(
                &Loads::new(),
                &p,
                &d,
                &prefill_policy,
                &decode_policy,
                &context,
                true,
            )
            .unwrap()
        };
        let first = turn();
        turn();
        let slots = registry.list_with_load_slots().1;
        let prefill = slots[p[first.prefill.worker_index].url()];
        let decode = slots[d[first.decode.worker_index].url()];
        let scrape = handle.render();
        for line in [
            format!(
                r#"vllm_router_policy_decisions_total{{policy="round_robin",worker="{prefill}"}} 2"#
            ),
            format!(
                r#"vllm_router_policy_decisions_total{{policy="cache_aware",worker="{decode}"}} 2"#
            ),
            r#"vllm_router_prefix_routing_decisions_total{policy="cache_aware",stage="decode",outcome="sticky_hit"} 1"#
                .to_string(),
        ] {
            assert!(
                scrape.lines().any(|sample| sample == line),
                "{line}\n{scrape}"
            );
        }
    }

    #[test]
    fn stages_pin_independently() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = stage_pins(true, true);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let second = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(first.prefill.worker_index, second.prefill.worker_index);
        assert_eq!(first.decode.worker_index, second.decode.worker_index);
        assert_eq!(second.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(second.decode.affinity_outcome, Some("sticky_hit"));

        assert_eq!(pins.prefill.finish_session("s"), 1);
        let third = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(third.prefill.worker_index, first.prefill.worker_index);
        assert_eq!(third.decode.worker_index, first.decode.worker_index);
    }

    #[test]
    fn pinned_prefill_keeps_the_prompt_length() {
        let p = pool("p", 2);
        let d = pool("d", 1);
        let prompts: Arc<[Vec<u32>]> = Arc::from([vec![1, 2, 3, 4]]);
        let inputs: HashMap<String, PdPrefillInput> = p
            .iter()
            .map(|worker| {
                (
                    worker.base_url().to_owned(),
                    PdPrefillInput {
                        prompts: Some(Arc::clone(&prompts)),
                        image: None,
                        allow_credit: true,
                        fallback_reason: None,
                    },
                )
            })
            .collect();
        let pins = stage_pins(true, false);
        let policy = RoundRobinPolicy::new();
        let mut keyed = pinned_context("body|s|", &pins);
        keyed.prefill_inputs = Some(&inputs);
        let first = select_pair(&Loads::new(), &p, &d, &policy, &policy, &keyed, true).unwrap();
        assert_eq!(first.prefill.new_prefill_tokens, Some(4));
        assert_eq!(first.prefill.credited_prefix_tokens, Some(0));
        let second = select_pair(&Loads::new(), &p, &d, &policy, &policy, &keyed, true).unwrap();
        assert_eq!(second.prefill.worker_index, first.prefill.worker_index);
        assert_eq!(second.prefill.new_prefill_tokens, Some(4));
        assert_eq!(second.prefill.credited_prefix_tokens, Some(0));

        let mut unkeyed = context();
        unkeyed.prefill_inputs = Some(&inputs);
        let open = select_pair(&Loads::new(), &p, &d, &policy, &policy, &unkeyed, true).unwrap();
        assert_eq!(open.prefill.new_prefill_tokens, Some(4));
        assert_eq!(open.prefill.credited_prefix_tokens, Some(0));
    }

    /// A DP rank's URL is `base@rank`, and each stage prepares its own tokens
    /// keyed by the rank URL. The sticky turn has to record that stage's
    /// prompt on the rank, so a later unpinned request still finds the prefix
    /// there.
    #[test]
    fn pinned_dp_turn_records_the_stage_prefix() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, KvRequestTokens};

        let cache = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let prefill = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://prefill".to_string(),
                    rank,
                    2,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                )) as Arc<dyn Worker>
            })
            .collect::<Vec<_>>();
        let decode = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://decode".to_string(),
                    rank,
                    2,
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect::<Vec<_>>();
        let round_robin = RoundRobinPolicy::new();
        let pins = stage_pins(true, true);
        let long: Arc<[Vec<u32>]> = Arc::from([vec![1, 2, 3, 4, 5, 6, 7, 8]]);
        let mut prefill_inputs = HashMap::new();
        prefill_inputs.insert(
            prefill[0].base_url().to_owned(),
            PdPrefillInput {
                prompts: Some(Arc::clone(&long)),
                image: None,
                allow_credit: true,
                fallback_reason: None,
            },
        );
        let prefill_tokens: WorkerTokenInputs =
            [(prefill[0].base_url().to_string(), Arc::clone(&long))]
                .into_iter()
                .collect();

        let mut bind = pinned_context("body|s|", &pins);
        bind.model_id = Some("m");
        bind.prefill_inputs = Some(&prefill_inputs);
        let first = select_pair(
            &Loads::new(),
            &prefill,
            &decode,
            &cache,
            &round_robin,
            &bind,
            true,
        )
        .unwrap();
        let pinned_prefill = first.prefill.worker_index;

        let prepared = cache
            .prepare_selection(
                &prefill,
                KvRequestTokens::PerWorker(&prefill_tokens),
                Some("m"),
                None,
                None,
            )
            .expect("prefill tokens");
        let mut sticky = bind.clone();
        sticky.prefill_cache = Some(&prepared);
        let second = select_pair(
            &Loads::new(),
            &prefill,
            &decode,
            &cache,
            &round_robin,
            &sticky,
            true,
        )
        .unwrap();
        assert_eq!(second.prefill.worker_index, pinned_prefill);
        assert_eq!(second.prefill.affinity_outcome, Some("sticky_hit"));

        let seen = cache
            .prepare_selection(
                &prefill,
                KvRequestTokens::PerWorker(&prefill_tokens),
                Some("m"),
                None,
                None,
            )
            .expect("prefill prefix");
        let mut open = context();
        open.model_id = Some("m");
        open.prefill_inputs = Some(&prefill_inputs);
        open.prefill_cache = Some(&seen);
        let mut loads = Loads::new();
        loads.insert(
            (
                Stage::Prefill,
                PdEndpoint::for_worker(prefill[pinned_prefill].as_ref()),
            ),
            PdLoadSample {
                prefill_requests: 1,
                ..Default::default()
            },
        );
        let unpinned =
            select_pair(&loads, &prefill, &decode, &cache, &round_robin, &open, true).unwrap();
        assert_eq!(unpinned.prefill.worker_index, pinned_prefill);

        // Decode prepares its own prompt. The sticky turn records that prompt
        // on the rank; the busier rank still wins the next unpinned request.
        let decode_prompt: Arc<[Vec<u32>]> = Arc::from([(1..=16).collect::<Vec<_>>()]);
        let decode_tokens: WorkerTokenInputs =
            [(decode[0].base_url().to_string(), Arc::clone(&decode_prompt))]
                .into_iter()
                .collect();
        let decode_only = stage_pins(false, true);
        let mut decode_bind = pinned_context("body|d|", &decode_only);
        decode_bind.model_id = Some("m");
        decode_bind.prefill_inputs = Some(&prefill_inputs);
        let decode_first = select_pair(
            &Loads::new(),
            &prefill,
            &decode,
            &round_robin,
            &cache,
            &decode_bind,
            true,
        )
        .unwrap();
        let pinned_decode = decode_first.decode.worker_index;
        let decode_prepared = cache
            .prepare_selection(
                &decode,
                KvRequestTokens::PerWorker(&decode_tokens),
                Some("m"),
                None,
                None,
            )
            .expect("decode tokens");
        let mut decode_sticky = decode_bind.clone();
        decode_sticky.decode_cache = Some(&decode_prepared);
        let decode_second = select_pair(
            &Loads::new(),
            &prefill,
            &decode,
            &round_robin,
            &cache,
            &decode_sticky,
            true,
        )
        .unwrap();
        assert_eq!(decode_second.decode.worker_index, pinned_decode);
        assert_eq!(decode_second.decode.affinity_outcome, Some("sticky_hit"));

        let mut decode_loads = Loads::new();
        decode_loads.insert(
            (
                Stage::Decode,
                PdEndpoint::for_worker(decode[pinned_decode].as_ref()),
            ),
            PdLoadSample {
                active_decode_requests: 1,
                ..Default::default()
            },
        );
        let mut decode_open = context();
        decode_open.model_id = Some("m");
        decode_open.prefill_inputs = Some(&prefill_inputs);
        let seen = cache
            .prepare_selection(
                &decode,
                KvRequestTokens::PerWorker(&decode_tokens),
                Some("m"),
                None,
                None,
            )
            .expect("decode prefix");
        decode_open.decode_cache = Some(&seen);
        let decode_unpinned = select_pair(
            &decode_loads,
            &prefill,
            &decode,
            &round_robin,
            &cache,
            &decode_open,
            true,
        )
        .unwrap();
        assert_eq!(decode_unpinned.decode.worker_index, pinned_decode);
    }

    #[test]
    fn prefill_can_pin_while_decode_stays_off() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = stage_pins(true, false);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let second = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(first.prefill.worker_index, second.prefill.worker_index);
        assert_ne!(first.decode.worker_index, second.decode.worker_index);
        assert_eq!(pins.decode.active_sessions(d[0].as_ref()), 0);
    }

    #[test]
    fn decode_can_pin_while_prefill_stays_off() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = stage_pins(false, true);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let second = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(first.prefill.worker_index, second.prefill.worker_index);
        assert_eq!(first.decode.worker_index, second.decode.worker_index);
        assert_eq!(pins.prefill.active_sessions(p[0].as_ref()), 0);
    }

    /// `--pd-pair` limits decode to the peers of the chosen prefill. Its prefill
    /// policy keeps its own placement, so a decode pin follows prefill.
    #[test]
    fn decode_pin_follows_prefill_to_another_pair() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let pairs = [0, 1].map(|index| {
            (
                PdEndpoint::for_worker(p[index].as_ref()),
                PdEndpoint::for_worker(d[index].as_ref()),
            )
        });
        let policy = RoundRobinPolicy::new();
        let pins = stage_pins(false, true);
        let turn = |prefill: usize| {
            let allowed = HashSet::from([pairs[prefill].clone()]);
            let mut context = pinned_context("body|s|", &pins);
            context.worker_pairs = Some(&allowed);
            select_pair(&Loads::new(), &p, &d, &policy, &policy, &context, true)
                .unwrap()
                .decode
        };
        for (prefill, outcome) in [
            (0, None),
            (0, Some("sticky_hit")),
            (1, None),
            (1, Some("sticky_hit")),
        ] {
            let decode = turn(prefill);
            assert_eq!(decode.worker_index, prefill);
            assert_eq!(decode.affinity_outcome, outcome);
        }
    }

    #[test]
    fn both_stages_least_load_follow_session_counts_when_pinned() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = crate::policies::LeastLoadPolicy::new();
        let decode_policy = crate::policies::LeastLoadPolicy::new();
        let pins = stage_pins(true, true);
        let mut loads = Loads::new();
        loads.insert(
            (Stage::Prefill, PdEndpoint::for_worker(p[0].as_ref())),
            PdLoadSample {
                prefill_requests: 5,
                ..Default::default()
            },
        );
        loads.insert(
            (Stage::Decode, PdEndpoint::for_worker(d[0].as_ref())),
            PdLoadSample {
                active_decode_requests: 5,
                ..Default::default()
            },
        );
        let first_key = pinned_context("body|a|", &pins);
        let first = select_pair(
            &loads,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &first_key,
            true,
        )
        .unwrap();
        let second_key = pinned_context("body|b|", &pins);
        let second = select_pair(
            &loads,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &second_key,
            true,
        )
        .unwrap();
        assert_ne!(first.prefill.worker_index, second.prefill.worker_index);
        assert_ne!(first.decode.worker_index, second.decode.worker_index);
        let again = select_pair(
            &loads,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &first_key,
            true,
        )
        .unwrap();
        assert_eq!(again.prefill.worker_index, first.prefill.worker_index);
        assert_eq!(again.decode.worker_index, first.decode.worker_index);
    }

    #[test]
    fn least_load_without_a_pin_still_uses_stage_occupancy() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let policy = crate::policies::LeastLoadPolicy::new();
        let mut loads = Loads::new();
        loads.insert(
            (Stage::Prefill, PdEndpoint::for_worker(p[0].as_ref())),
            PdLoadSample {
                prefill_requests: 5,
                ..Default::default()
            },
        );
        loads.insert(
            (Stage::Decode, PdEndpoint::for_worker(d[0].as_ref())),
            PdLoadSample {
                active_decode_requests: 5,
                ..Default::default()
            },
        );
        let selection = select_pair(&loads, &p, &d, &policy, &policy, &context(), true).unwrap();
        assert_eq!(selection.prefill.worker_index, 1);
        assert_eq!(selection.decode.worker_index, 1);
    }

    fn occupancy_loads(
        p: &[Arc<dyn Worker>],
        d: &[Arc<dyn Worker>],
        prefill: &[usize],
        decode: &[usize],
    ) -> Loads {
        let mut loads = Loads::new();
        for (index, worker) in p.iter().enumerate() {
            loads.insert(
                (Stage::Prefill, PdEndpoint::for_worker(worker.as_ref())),
                PdLoadSample {
                    prefill_requests: prefill[index],
                    ..Default::default()
                },
            );
        }
        for (index, worker) in d.iter().enumerate() {
            loads.insert(
                (Stage::Decode, PdEndpoint::for_worker(worker.as_ref())),
                PdLoadSample {
                    active_decode_requests: decode[index],
                    ..Default::default()
                },
            );
        }
        loads
    }

    fn soft_stage_pins(prefill: bool, decode: bool) -> crate::session_affinity::StagePins {
        use crate::session_affinity::{SessionAffinity, StagePins};
        let pin = |on: bool| {
            Arc::new(if on {
                SessionAffinity::soft(7200)
            } else {
                SessionAffinity::off()
            })
        };
        StagePins {
            prefill: pin(prefill),
            decode: pin(decode),
        }
    }

    #[test]
    fn soft_prefill_stays_under_fair_share() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = crate::policies::LeastLoadPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(true, false);
        let context = pinned_context("body|s|", &pins);
        let idle = occupancy_loads(&p, &d, &[0, 0], &[0, 0]);
        let first = select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let second = select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(first.prefill.worker_index, second.prefill.worker_index);
        assert_eq!(second.prefill.affinity_outcome, Some("sticky_hit"));
    }

    #[test]
    fn soft_prefill_reads_stage_occupancy() {
        let p = pool("p", 2);
        let d = pool("d", 1);
        let prefill_policy = crate::policies::LeastLoadPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(true, false);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let pinned = first.prefill.worker_index;
        let mut busy = [0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &busy, &[0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(moved.prefill.worker_index, pinned);
        assert_ne!(moved.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(pins.prefill.active_sessions(p[pinned].as_ref()), 0);
    }

    #[test]
    fn soft_decode_reads_stage_occupancy() {
        let p = pool("p", 1);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = crate::policies::LeastLoadPolicy::new();
        let pins = soft_stage_pins(false, true);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let pinned = first.decode.worker_index;
        let stay = select_pair(
            &occupancy_loads(&p, &d, &[0], &[0, 0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(stay.decode.worker_index, pinned);
        assert_eq!(stay.decode.affinity_outcome, Some("sticky_hit"));
        let mut busy = [0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &[0], &busy),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(moved.decode.worker_index, pinned);
        assert_ne!(moved.decode.affinity_outcome, Some("sticky_hit"));
    }

    /// Three workers so the next round-robin tick lands on the pin. Two
    /// workers would move even if the over-share exclusion were dropped.
    #[test]
    fn soft_prefill_round_robin_skips_the_over_share_pin() {
        let p = pool("p", 3);
        let d = pool("d", 1);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(true, false);
        let idle = occupancy_loads(&p, &d, &[0, 0, 0], &[0]);
        let first = select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|a|", &pins),
            true,
        )
        .unwrap();
        let pinned = first.prefill.worker_index;
        select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|b|", &pins),
            true,
        )
        .unwrap();
        select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|c|", &pins),
            true,
        )
        .unwrap();
        let mut busy = [0, 0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &busy, &[0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|a|", &pins),
            true,
        )
        .unwrap();
        assert_ne!(moved.prefill.worker_index, pinned);
        assert_ne!(moved.prefill.affinity_outcome, Some("sticky_hit"));
        assert_eq!(pins.prefill.active_sessions(p[pinned].as_ref()), 0);
    }

    #[test]
    fn soft_decode_round_robin_skips_the_over_share_pin() {
        let p = pool("p", 1);
        let d = pool("d", 3);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(false, true);
        let idle = occupancy_loads(&p, &d, &[0], &[0, 0, 0]);
        let first = select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|a|", &pins),
            true,
        )
        .unwrap();
        let pinned = first.decode.worker_index;
        select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|b|", &pins),
            true,
        )
        .unwrap();
        select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|c|", &pins),
            true,
        )
        .unwrap();
        let mut busy = [0, 0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &[0], &busy),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|a|", &pins),
            true,
        )
        .unwrap();
        assert_ne!(moved.decode.worker_index, pinned);
        assert_ne!(moved.decode.affinity_outcome, Some("sticky_hit"));
        assert_eq!(pins.decode.active_sessions(d[pinned].as_ref()), 0);
    }

    #[test]
    fn soft_decode_commit_round_robin_skips_the_over_share_pin() {
        use crate::policies::pd::select_decode;
        let p = pool("p", 1);
        let d = pool("d", 3);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(false, true);
        let idle = occupancy_loads(&p, &d, &[0], &[0, 0, 0]);
        select_pair(
            &idle,
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &pinned_context("body|a|", &pins),
            false,
        )
        .unwrap();
        let (first, _) =
            select_decode(&idle, &d, &decode_policy, &pinned_context("body|a|", &pins)).unwrap();
        let pinned = first.worker_index;
        select_decode(&idle, &d, &decode_policy, &pinned_context("body|b|", &pins)).unwrap();
        select_decode(&idle, &d, &decode_policy, &pinned_context("body|c|", &pins)).unwrap();
        let mut busy = [0, 0, 0];
        busy[pinned] = 1;
        let (moved, _) = select_decode(
            &occupancy_loads(&p, &d, &[0], &busy),
            &d,
            &decode_policy,
            &pinned_context("body|a|", &pins),
        )
        .unwrap();
        assert_ne!(moved.worker_index, pinned);
        assert_ne!(moved.affinity_outcome, Some("sticky_hit"));
        assert_eq!(pins.decode.active_sessions(d[pinned].as_ref()), 0);
    }

    #[test]
    fn soft_prefill_random_skips_the_over_share_pin() {
        let p = pool("p", 2);
        let d = pool("d", 1);
        let decode_policy = RoundRobinPolicy::new();
        for trial in 0..24 {
            let prefill_policy = crate::policies::RandomPolicy::new();
            let pins = soft_stage_pins(true, false);
            let key = format!("body|r{trial}|");
            let context = pinned_context(&key, &pins);
            let first = select_pair(
                &Loads::new(),
                &p,
                &d,
                &prefill_policy,
                &decode_policy,
                &context,
                true,
            )
            .unwrap();
            let pinned = first.prefill.worker_index;
            let mut busy = [0, 0];
            busy[pinned] = 1;
            let moved = select_pair(
                &occupancy_loads(&p, &d, &busy, &[0]),
                &p,
                &d,
                &prefill_policy,
                &decode_policy,
                &context,
                true,
            )
            .unwrap();
            assert_ne!(moved.prefill.worker_index, pinned, "trial {trial}");
        }
    }

    #[test]
    fn soft_prefill_cache_aware_skips_the_over_share_pin() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, KvRequestTokens};
        let p = pool("p", 2);
        let d = pool("d", 1);
        let prefill_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let decode_policy = RoundRobinPolicy::new();
        let pins = soft_stage_pins(true, false);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let prepared = prefill_policy
            .prepare_selection(&p, KvRequestTokens::Shared(Some(&tokens)), None, None, None)
            .unwrap();
        let mut context = pinned_context("body|s|", &pins);
        context.prefill_cache = Some(&prepared);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let pinned = first.prefill.worker_index;
        let stay = select_pair(
            &occupancy_loads(&p, &d, &[0, 0], &[0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(stay.prefill.worker_index, pinned);
        assert_eq!(stay.prefill.affinity_outcome, Some("sticky_hit"));
        // Match rates are snapshotted at prepare time. Rebuild after the pin
        // recorded the prompt, or the over-share pick falls back to least load
        // and would move even if the exclusion list were ignored.
        let ranked = prefill_policy
            .prepare_selection(&p, KvRequestTokens::Shared(Some(&tokens)), None, None, None)
            .unwrap();
        context.prefill_cache = Some(&ranked);
        let mut busy = [0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &busy, &[0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(moved.prefill.worker_index, pinned);
        assert_ne!(moved.prefill.affinity_outcome, Some("sticky_hit"));
    }

    #[test]
    fn soft_decode_cache_aware_skips_the_over_share_pin() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, KvRequestTokens};
        let p = pool("p", 1);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let pins = soft_stage_pins(false, true);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let prepared = decode_policy
            .prepare_selection(&d, KvRequestTokens::Shared(Some(&tokens)), None, None, None)
            .unwrap();
        let mut context = pinned_context("body|s|", &pins);
        context.decode_cache = Some(&prepared);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let pinned = first.decode.worker_index;
        let stay = select_pair(
            &occupancy_loads(&p, &d, &[0], &[0, 0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(stay.decode.worker_index, pinned);
        assert_eq!(stay.decode.affinity_outcome, Some("sticky_hit"));
        let ranked = decode_policy
            .prepare_selection(&d, KvRequestTokens::Shared(Some(&tokens)), None, None, None)
            .unwrap();
        context.decode_cache = Some(&ranked);
        let mut busy = [0, 0];
        busy[pinned] = 1;
        let moved = select_pair(
            &occupancy_loads(&p, &d, &[0], &busy),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(moved.decode.worker_index, pinned);
        assert_ne!(moved.decode.affinity_outcome, Some("sticky_hit"));
    }

    #[test]
    fn hard_prefill_ignores_stage_occupancy() {
        let p = pool("p", 2);
        let d = pool("d", 1);
        let prefill_policy = crate::policies::LeastLoadPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = stage_pins(true, false);
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let pinned = first.prefill.worker_index;
        let mut busy = [0, 0];
        busy[pinned] = 5;
        let again = select_pair(
            &occupancy_loads(&p, &d, &busy, &[0]),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(again.prefill.worker_index, pinned);
        assert_eq!(again.prefill.affinity_outcome, Some("sticky_hit"));
    }

    #[test]
    fn pin_off_does_not_stick_a_returning_session() {
        let p = pool("p", 2);
        let d = pool("d", 2);
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = RoundRobinPolicy::new();
        let pins = crate::session_affinity::StagePins::off();
        let context = pinned_context("body|s|", &pins);
        let first = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let second = select_pair(
            &Loads::new(),
            &p,
            &d,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_ne!(first.prefill.affinity_outcome, Some("sticky_hit"));
        assert_ne!(second.decode.affinity_outcome, Some("sticky_hit"));
        assert_ne!(first.decode.worker_index, second.decode.worker_index);
    }
}
