//! Router Manager for coordinating multiple routers and workers
//!
//! Provides centralized management based on enable_igw flag:
//! - Single Router Mode (enable_igw=false): Router owns workers directly
//! - Multi-Router Mode (enable_igw=true): RouterManager coordinates everything

use crate::config::RouterConfig;
use crate::core::{BasicWorker, DPAwareWorker, Worker, WorkerRegistry, WorkerType};
use crate::kv_index::discovery::{probe_program_models, worker_serves_base_model};
use crate::policies::kv_aware_ops;
use crate::protocols::anthropic::MessagesRequest;
use crate::protocols::spec::{
    ChatCompletionRequest, CompletionRequest, EmbeddingRequest, GenerateRequest,
    InferenceGenerateRequest, RerankRequest, ResponsesRequest,
};
use crate::protocols::worker_spec::{
    WorkerApiResponse, WorkerConfigRequest, WorkerErrorResponse, WorkerInfo, WorkerListResponse,
    WorkerStats, WorkerTypeStats,
};
use crate::routers::http::completion_route::{is_full_report, reject_full_report};
use crate::routers::http::dp_utils;
use crate::routers::{RouterTrait, WorkerManagement};
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use dashmap::DashMap;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// Router identifier
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct RouterId(String);

impl RouterId {
    pub fn new(id: String) -> Self {
        Self(id)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Router Manager - Central coordinator for routers and workers
pub struct RouterManager {
    /// Worker registry (single source of truth in multi-router mode)
    worker_registry: Arc<WorkerRegistry>,

    /// Policy registry for managing model-to-policy mappings
    policy_registry: Arc<crate::policies::PolicyRegistry>,

    /// All routers managed by this manager
    /// RouterId examples: "http-regular", "http-pd"
    routers: Arc<DashMap<RouterId, Arc<dyn RouterTrait>>>,

    /// Default router for requests without specific routing
    default_router: Arc<std::sync::RwLock<Option<RouterId>>>,

    /// HTTP client for querying worker info
    client: reqwest::Client,

    /// Configuration
    config: RouterConfig,
}

impl RouterManager {
    /// Create a new router manager with shared registries
    pub fn new(
        config: RouterConfig,
        client: reqwest::Client,
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<crate::policies::PolicyRegistry>,
    ) -> Self {
        Self {
            worker_registry,
            policy_registry,
            routers: Arc::new(DashMap::new()),
            default_router: Arc::new(std::sync::RwLock::new(None)),
            client,
            config,
        }
    }

    /// Register a router with the manager
    pub fn register_router(&self, id: RouterId, router: Arc<dyn RouterTrait>) {
        // Store router
        self.routers.insert(id.clone(), router);

        // Set as default if first router
        let mut default_router = self.default_router.write().unwrap();
        if default_router.is_none() {
            *default_router = Some(id.clone());
            info!("Set default router to {}", id.as_str());
        }
    }

    // A publisher may be shared by routers with different policies. Treat
    // unknown membership conservatively and compare registered worker bases.
    fn monitors_shared_publishers(&self, selected: &dyn RouterTrait) -> bool {
        if selected.monitors_kv_events() {
            return true;
        }
        let selected = selected.get_worker_urls();
        self.routers
            .iter()
            .filter(|router| router.monitors_kv_events())
            .any(|router| {
                let monitored = router.get_worker_urls();
                selected.is_empty()
                    || monitored.is_empty()
                    || selected.iter().any(|url| {
                        let base = crate::backend::strip_dp_suffix(url);
                        monitored.iter().any(|other| {
                            let other = crate::backend::strip_dp_suffix(other);
                            base == other
                                || match (url::Url::parse(base), url::Url::parse(other)) {
                                    (Ok(base), Ok(other)) => base == other,
                                    _ => false,
                                }
                        })
                    })
            })
    }

    fn reject_shared_full_report(
        &self,
        router: &dyn RouterTrait,
        vllm_xargs: Option<&serde_json::Value>,
    ) -> Option<Response> {
        if !is_full_report(vllm_xargs) {
            return None;
        }
        reject_full_report(self.monitors_shared_publishers(router), vllm_xargs)
    }

    /// Set the default router
    pub fn set_default_router(&self, id: RouterId) {
        let mut default_router = self.default_router.write().unwrap();
        *default_router = Some(id);
    }

    /// Get the number of registered routers
    pub fn router_count(&self) -> usize {
        self.routers.len()
    }

    /// Get router for a specific model based on worker types
    pub fn get_router_for_model(&self, model_id: &str) -> Option<Arc<dyn RouterTrait>> {
        let workers = self.worker_registry.get_by_model(model_id);
        // An indexed primary takes precedence over a Program P/D alias.
        let pd = workers
            .iter()
            .any(|w| w.worker_type() != WorkerType::Regular)
            || (workers.is_empty()
                && self.config.program_scheduling.is_some()
                && self.worker_registry.any_worker(|w| {
                    matches!(w.worker_type(), WorkerType::Prefill { .. })
                        && worker_serves_base_model(w, model_id)
                })
                && self.worker_registry.any_worker(|w| {
                    w.worker_type() == WorkerType::Decode && worker_serves_base_model(w, model_id)
                }));
        if pd || !workers.is_empty() {
            let id = if pd { "http-pd" } else { "http-regular" };
            if let Some(router) = self.routers.get(&RouterId::new(id.into())) {
                return Some(router.clone());
            }
        }
        let default = self.default_router.read().unwrap();
        self.routers.get(default.as_ref()?).map(|r| r.clone())
    }

    /// Get workers for routing decision
    pub fn get_workers_for_request(&self, model_id: Option<&str>) -> Vec<Arc<dyn Worker>> {
        if let Some(model) = model_id {
            self.worker_registry.get_by_model(model)
        } else {
            self.worker_registry.get_all()
        }
    }

    /// Add a worker to the registry
    pub async fn add_worker(
        &self,
        config: WorkerConfigRequest,
    ) -> Result<WorkerApiResponse, WorkerErrorResponse> {
        let role = match config.worker_type.as_deref() {
            Some("prefill") => WorkerType::Prefill {
                bootstrap_port: config.bootstrap_port,
            },
            Some("decode") => WorkerType::Decode,
            _ => WorkerType::Regular,
        };
        let pd = role != WorkerType::Regular;
        if !pd {
            crate::routers::router::validate_http_rank(&config.url, 1).map_err(|error| {
                WorkerErrorResponse {
                    error,
                    code: "INVALID_WORKER_URL".into(),
                }
            })?;
        }
        let mut labels = config.labels;
        let program = self.config.program_scheduling.as_ref().filter(|_| pd);
        let invalid = |error| WorkerErrorResponse {
            error,
            code: "INVALID_PD_WORKER".into(),
        };
        if let Some(program) = program {
            program.validate_pd_admission().map_err(invalid)?;
            program
                .validate_pd_metrics_url(&config.url, matches!(role, WorkerType::Prefill { .. }))
                .map_err(invalid)?;
        }

        let verified = program.is_some() && crate::backend::is_grpc_url(&config.url);
        // IGW registers a single worker. Keep a pinned HTTP rank consistent
        // across model discovery, control metadata and inference.
        let (base, rank) = if program.is_some() && !verified {
            let (base, rank) = dp_utils::parse_worker_url(&config.url);
            if base != crate::backend::strip_dp_suffix(&config.url) {
                return Err(invalid(
                    "Ambiguous rank suffix on HTTP Program worker URL".into(),
                ));
            }
            (base, rank)
        } else {
            (config.url.clone(), None)
        };
        // Preserve explicitly configured HTTP pools. For discovered names use
        // only aliases from the same probe as the primary.
        if verified || (program.is_some() && config.model_id.is_none()) {
            labels.remove("served_model_aliases");
        }
        let mut require_alias = false;
        let model_id = if verified {
            // IGW endpoints are dynamic. Never send a configured worker key.
            let reported = crate::backend::control::validate_grpc_program_worker(
                &config.url,
                None,
                config.model_id.as_deref(),
                1,
            )
            .await
            .map_err(invalid)?;
            labels.extend(reported);
            labels["model_id"].clone()
        } else if let Some(model_id) = config.model_id {
            model_id
        } else if program.is_some() {
            // Never send a configured worker key to a caller-supplied endpoint.
            match probe_program_models(&self.client, &base, None, rank, true)
                .await
                .map_err(invalid)?
            {
                None => crate::core::worker::UNLABELED_WORKER_MODEL_ID.to_owned(),
                Some(names) => {
                    let mut names = names.into_iter();
                    let primary = names.next().unwrap_or_else(|| {
                        require_alias = true;
                        crate::core::worker::UNLABELED_WORKER_MODEL_ID.to_owned()
                    });
                    // Only the alias label is comma-separated.
                    let aliases: Vec<_> = names.filter(|name| !name.contains(',')).collect();
                    if !aliases.is_empty() {
                        labels.insert("served_model_aliases".into(), aliases.join(","));
                    }
                    primary
                }
            }
        } else {
            match self.query_model_id(&config.url).await {
                Ok(model_id) => model_id,
                Err(e) => {
                    warn!("Failed to discover model from {}: {}", config.url, e);
                    "unknown".to_string()
                }
            }
        };

        // Add configuration to labels
        labels.insert("model_id".to_string(), model_id.clone());

        // vLLM selects adapters through the request's `model`, so record which
        // other names are base-model aliases: the remaining names are adapters,
        // whose blocks the engine caches under a separate identity.
        let default_policy = self.policy_registry.get_default_policy();
        let model_policy = self.policy_registry.get_policy(&model_id);
        let uses_kv = kv_aware_ops(default_policy.as_ref()).is_some()
            || model_policy
                .as_ref()
                .is_some_and(|policy| kv_aware_ops(policy.as_ref()).is_some())
            || labels.get("policy").is_some_and(|hint| hint == "kv_aware");
        if (uses_kv || require_alias) && !verified && !labels.contains_key("served_model_aliases") {
            labels.extend(
                crate::kv_index::discovery::served_model_labels(
                    &self.client,
                    &base,
                    None,
                    rank,
                    Some(Default::default()),
                )
                .await,
            );
        }

        if require_alias && !labels.contains_key("served_model_aliases") {
            return Err(invalid(format!(
                "No usable Program models for {}",
                config.url
            )));
        }
        if let Some(priority) = config.priority {
            labels.insert("priority".to_string(), priority.to_string());
        }

        if let Some(cost) = config.cost {
            labels.insert("cost".to_string(), cost.to_string());
        }

        let configured_dp = self.config.intra_node_data_parallel_size;
        let worker_arc: Arc<dyn Worker> = if let Some(rank) = rank {
            let size = dp_utils::discover_dp_size(&self.client, &base, configured_dp).await;
            dp_utils::expand_dp_ranks(&config.url, size).map_err(invalid)?;
            Arc::new(DPAwareWorker::new(base, rank, size, role).with_labels(labels))
        } else {
            let mut worker = BasicWorker::new(base, role).with_labels(labels);
            // Canaries skip unpinned multi-rank workers.
            if !pd && configured_dp > 1 {
                worker = worker.with_dp_size(configured_dp);
            }
            Arc::new(worker)
        };
        let policy_hint = worker_arc
            .metadata()
            .labels
            .get("policy")
            .map(String::as_str);
        let regular = if !pd {
            self.routers
                .get(&RouterId::new("http-regular".into()))
                .map(|router| router.clone())
        } else {
            None
        };
        let (worker_id, policy) = if let Some(router) = regular.as_ref().and_then(|router| {
            router
                .as_any()
                .downcast_ref::<crate::routers::router::Router>()
        }) {
            router
                .register_managed_worker(&worker_arc, policy_hint)
                .await
        } else {
            let worker_id = if program.is_some() {
                self.worker_registry
                    .register_igw_pd(worker_arc.clone())
                    .map_err(invalid)?
            } else {
                self.worker_registry.register(worker_arc.clone())
            };
            let policy = self.policy_registry.on_worker_added(&model_id, policy_hint);
            if !pd {
                if let Some(kv) = kv_aware_ops(policy.as_ref()) {
                    kv.register_worker(worker_arc.as_ref(), None, None);
                }
                let default = self.policy_registry.get_default_policy();
                if !Arc::ptr_eq(&policy, &default) {
                    if let Some(kv) = kv_aware_ops(default.as_ref()) {
                        kv.register_worker(worker_arc.as_ref(), None, None);
                    }
                }
            }
            (worker_id, policy)
        };

        // Stateful policies (cache_aware) need init_workers() to build the
        // model's tree; without it every request takes the random fallback.
        if policy.requires_initialization() {
            policy.init_workers(&self.worker_registry.get_by_model_fast(&model_id));
        }

        info!(
            router = if pd { "http-pd" } else { "http-regular" },
            "Added worker {} with URL {} for model {} using policy {}",
            worker_id.as_str(),
            config.url,
            model_id,
            policy.name()
        );

        // Return worker info
        let worker_info = self.worker_to_info(worker_id.as_str(), &worker_arc);

        Ok(WorkerApiResponse {
            success: true,
            message: format!("Worker {} added successfully", worker_id.as_str()),
            worker: Some(worker_info),
        })
    }

    /// Remove a worker from the registry
    pub fn remove_worker_from_registry(
        &self,
        url: &str,
    ) -> Result<WorkerApiResponse, WorkerErrorResponse> {
        let regular = self
            .routers
            .get(&RouterId::new("http-regular".into()))
            .map(|router| router.clone());
        let removed = if let Some(router) = regular.as_ref().and_then(|router| {
            router
                .as_any()
                .downcast_ref::<crate::routers::router::Router>()
        }) {
            router.remove_registered_worker(url)
        } else {
            self.worker_registry.remove_by_url(url).inspect(|worker| {
                if worker.worker_type() == WorkerType::Regular {
                    crate::routers::router::Router::unregister_kv_target(
                        &self.policy_registry,
                        worker.as_ref(),
                    );
                }
                self.policy_registry.on_worker_removed(worker.model_id());
            })
        };
        if let Some(worker) = removed {
            info!(
                "Removed worker with URL {} for model {}",
                url,
                worker.model_id()
            );

            Ok(WorkerApiResponse {
                success: true,
                message: format!("Worker {} removed successfully", url),
                worker: None,
            })
        } else {
            Err(WorkerErrorResponse {
                error: format!("Worker with URL {} not found", url),
                code: "WORKER_NOT_FOUND".to_string(),
            })
        }
    }

    /// List all workers
    pub fn list_workers(&self) -> WorkerListResponse {
        let workers = self.worker_registry.get_all_with_ids();
        let worker_infos: Vec<WorkerInfo> = workers
            .iter()
            .map(|(id, w)| self.worker_to_info(id.as_str(), w))
            .collect();

        let total = worker_infos.len();

        // Get stats from the worker registry
        let registry_stats = self.worker_registry.stats();

        // Convert WorkerRegistryStats to WorkerStats
        let stats = WorkerStats {
            total_workers: registry_stats.total_workers,
            healthy_workers: registry_stats.healthy_workers,
            total_models: registry_stats.total_models,
            total_load: registry_stats.total_load,
            by_type: WorkerTypeStats {
                regular: registry_stats.regular_workers,
                prefill: registry_stats.prefill_workers,
                decode: registry_stats.decode_workers,
            },
        };

        WorkerListResponse {
            workers: worker_infos,
            total,
            stats,
        }
    }

    /// Get worker by URL
    pub fn get_worker(&self, url: &str) -> Option<WorkerInfo> {
        self.worker_registry
            .get_by_url(url)
            .map(|w| self.worker_to_info("unknown", &w))
    }

    /// Query model identity through OpenAI `/v1/models` or the gRPC control API.
    async fn query_model_id(&self, url: &str) -> Result<String, String> {
        if crate::backend::is_grpc_url(url) {
            // IGW registration accepts caller-supplied URLs. Keep the shared worker key private.
            let info = crate::backend::get_grpc_model_info(url, Duration::from_secs(10)).await?;
            let model_id = if info.served_model_name.is_empty() {
                info.model_id
            } else {
                info.served_model_name
            };
            return (!model_id.trim().is_empty())
                .then_some(model_id)
                .ok_or_else(|| format!("gRPC GetModelInfo returned no model id for {url}"));
        }

        let models_url = format!("{}/v1/models", url.trim_end_matches('/'));
        let response = crate::otel_http::send_request(self.client.get(&models_url))
            .await
            .map_err(|error| format!("request to {models_url} failed: {error}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "{models_url} returned status {}",
                response.status()
            ));
        }
        let models: serde_json::Value = response
            .json()
            .await
            .map_err(|error| format!("invalid model list from {models_url}: {error}"))?;
        models["data"][0]["id"]
            .as_str()
            .filter(|model_id| !model_id.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| format!("{models_url} returned no model id"))
    }

    /// Convert Worker to WorkerInfo
    fn worker_to_info(&self, id: &str, worker: &Arc<dyn Worker>) -> WorkerInfo {
        let metadata = worker.metadata();

        WorkerInfo {
            id: id.to_string(),
            url: worker.url().to_string(),
            model_id: worker.model_id().to_string(),
            priority: worker.priority(),
            cost: worker.cost(),
            worker_type: match worker.worker_type() {
                WorkerType::Regular => "regular".to_string(),
                WorkerType::Prefill { .. } => "prefill".to_string(),
                WorkerType::Decode => "decode".to_string(),
            },
            is_healthy: worker.is_healthy(),
            load: worker.load(),
            connection_mode: format!("{:?}", worker.connection_mode()),
            metadata: metadata.labels.clone(),
        }
    }

    /// Get the appropriate router for a request based on headers and request content
    pub fn select_router_for_request(
        &self,
        headers: Option<&HeaderMap>,
        model_id: Option<&str>,
    ) -> Option<Arc<dyn RouterTrait>> {
        // Extract priority and cost preferences from headers if available
        let _priority_threshold = headers.and_then(|h| {
            h.get("x-worker-priority")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u32>().ok())
        });

        let _max_cost = headers.and_then(|h| {
            h.get("x-max-cost")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<f32>().ok())
        });

        // Check if PD (prefill-decode) mode is preferred from headers
        let prefer_pd = headers
            .and_then(|h| {
                h.get("x-prefer-pd")
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s == "true" || s == "1")
            })
            .unwrap_or(false);

        // If model specified, use get_router_for_model
        let candidate_routers = if let Some(model) = model_id {
            if let Some(router) = self.get_router_for_model(model) {
                vec![router]
            } else {
                Vec::new()
            }
        } else {
            // No model specified, consider all routers
            self.routers
                .iter()
                .map(|entry| entry.value().clone())
                .collect::<Vec<_>>()
        };

        if candidate_routers.is_empty() {
            // No routers found for the specified model
            return None;
        }

        // Score routers based on worker attributes and request preferences
        let mut best_router = None;
        let mut best_score = 0.0;

        for router in candidate_routers {
            let mut score = 1.0;

            // Check if this is a PD router
            let is_pd = router.is_pd_mode();
            if prefer_pd && is_pd {
                score += 2.0; // Bonus for matching PD preference
            } else if !prefer_pd && !is_pd {
                score += 1.0; // Bonus for matching regular preference
            }

            // Get workers for this router and evaluate based on priority/cost
            // Note: This would require routers to expose their workers or stats
            // For now, we'll use a simple selection based on router type

            // TODO: Once routers expose worker stats, we can evaluate:
            // - Average worker priority vs priority_threshold
            // - Average worker cost vs max_cost
            // - Current load and health status

            if score > best_score {
                best_score = score;
                best_router = Some(router);
            }
        }

        best_router
    }
}

/// RouterManager implements RouterTrait to act as a meta-router
/// that delegates requests to the appropriate underlying router
#[async_trait]
impl WorkerManagement for RouterManager {
    /// Add a worker - in multi-router mode, this adds to the registry
    async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        // Create a basic worker config request
        let config = WorkerConfigRequest {
            url: worker_url.to_string(),
            model_id: None,
            worker_type: None,
            priority: None,
            cost: None,
            labels: std::collections::HashMap::new(),
            bootstrap_port: None,
        };

        match self.add_worker(config).await {
            Ok(response) => Ok(response.message),
            Err(e) => Err(e.error),
        }
    }

    /// Remove a worker from the registry
    fn remove_worker(&self, worker_url: &str) {
        let _ = self.remove_worker_from_registry(worker_url);
    }

    /// Get all worker URLs from the registry
    fn get_worker_urls(&self) -> Vec<String> {
        self.worker_registry.get_all_urls()
    }

    fn list_workers_with_slots(&self) -> (Vec<String>, std::collections::HashMap<String, usize>) {
        self.worker_registry.list_with_load_slots()
    }
}

#[async_trait]
impl RouterTrait for RouterManager {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Health check - return 503 if no routers available
    async fn health(&self, _req: Request<Body>) -> Response {
        // Health check should succeed if RouterManager exists, even without routers
        // Individual router health can be checked via specific endpoints
        (StatusCode::OK, "RouterManager is healthy").into_response()
    }

    /// Health generate - check if any router can handle generate requests
    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // Return 503 since we have no routers with workers
        // TODO: Should check if any router has healthy workers
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "No routers with healthy workers available",
        )
            .into_response()
    }

    /// Get server information - aggregate from all routers
    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        // TODO: Aggregate info from all routers with healthy workers
        // For now, return basic info about the RouterManager
        (
            StatusCode::OK,
            serde_json::json!({
                "router_manager": true,
                "routers_count": self.routers.len(),
                "workers_count": self.worker_registry.get_all().len()
            })
            .to_string(),
        )
            .into_response()
    }

    /// Get available models - query from worker registry
    async fn get_models(&self, _req: Request<Body>) -> Response {
        let models = self.worker_registry.get_models();

        let data: Vec<serde_json::Value> = models
            .into_iter()
            .map(|model_id| {
                serde_json::json!({
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                })
            })
            .collect();

        let body = serde_json::json!({
            "object": "list",
            "data": data,
        });

        (StatusCode::OK, Json(body)).into_response()
    }

    /// Get model information
    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        // TODO: Extract model from request and route to appropriate router
        // For now, return not implemented
        (
            StatusCode::NOT_IMPLEMENTED,
            "Model info endpoint not yet implemented in RouterManager",
        )
            .into_response()
    }

    /// Route a generate request
    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Select router based on headers
        // GenerateRequest doesn't have a model field
        let router = self.select_router_for_request(headers, None);

        if let Some(router) = router {
            // In multi-model mode, pass None since GenerateRequest doesn't have model field
            router.route_generate(headers, body, None).await
        } else {
            // Return 404 when no router is available for the request
            (
                StatusCode::NOT_FOUND,
                "No router available for this request",
            )
                .into_response()
        }
    }

    async fn route_inference_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &InferenceGenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let router = self.select_router_for_request(headers, None);

        if let Some(router) = router {
            if let Some(response) =
                self.reject_shared_full_report(router.as_ref(), body.other.get("vllm_xargs"))
            {
                return response;
            }
            router.route_inference_generate(headers, body, None).await
        } else {
            (
                StatusCode::NOT_FOUND,
                "No router available for this request",
            )
                .into_response()
        }
    }

    /// Route a chat completion request
    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Select router based on headers and model.
        // When model is None, select_router_for_request considers all registered
        // routers (including PD routers), so a single-model deployment will still
        // route correctly even without the model field.
        let model_id = body.model.as_deref();
        let router = self.select_router_for_request(headers, model_id);

        if let Some(router) = router {
            if let Some(response) =
                self.reject_shared_full_report(router.as_ref(), body.other.get("vllm_xargs"))
            {
                return response;
            }
            router.route_chat(headers, body, model_id).await
        } else {
            let msg = match model_id {
                Some(m) => format!("Model '{}' not found or no router available", m),
                None => "No routers registered to handle this request".to_string(),
            };
            (StatusCode::NOT_FOUND, msg).into_response()
        }
    }

    /// Route a completion request
    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Select router based on headers and model.
        // When model is None, select_router_for_request considers all registered
        // routers (including PD routers), so a single-model deployment will still
        // route correctly even without the model field.
        let model_id = body.model.as_deref();
        let router = self.select_router_for_request(headers, model_id);

        if let Some(router) = router {
            if let Some(response) =
                self.reject_shared_full_report(router.as_ref(), body.other.get("vllm_xargs"))
            {
                return response;
            }
            router.route_completion(headers, body, model_id).await
        } else {
            let msg = match model_id {
                Some(m) => format!("Model '{}' not found or no router available", m),
                None => "No routers registered to handle this request".to_string(),
            };
            (StatusCode::NOT_FOUND, msg).into_response()
        }
    }

    async fn route_completion_raw(
        &self,
        headers: Option<&HeaderMap>,
        body: Arc<CompletionRequest>,
        raw: axum::body::Bytes,
        _model_id: Option<&str>,
    ) -> Response {
        // A library caller can provide raw bytes different from its typed
        // request, so check the bytes that the selected router may forward.
        let model_id = body.model.clone();
        if let Some(router) = self.select_router_for_request(headers, model_id.as_deref()) {
            if self
                .routers
                .iter()
                .any(|router| router.monitors_kv_events())
            {
                let actual = serde_json::from_slice::<serde_json::Value>(&raw).ok();
                if let Some(response) = self.reject_shared_full_report(
                    router.as_ref(),
                    actual.as_ref().and_then(|body| body.get("vllm_xargs")),
                ) {
                    return response;
                }
            }
            router
                .route_completion_raw(headers, body, raw, model_id.as_deref())
                .await
        } else {
            let message = model_id.as_deref().map_or_else(
                || "No routers registered to handle this request".to_string(),
                |model| format!("Model '{model}' not found or no router available"),
            );
            (StatusCode::NOT_FOUND, message).into_response()
        }
    }

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "responses api not yet implemented in inference gateway mode",
        )
            .into_response()
    }

    async fn delete_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "responses api not yet implemented in inference gateway mode",
        )
            .into_response()
    }

    async fn list_response_input_items(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "responses api not yet implemented in inference gateway mode",
        )
            .into_response()
    }

    async fn get_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        let router = self.select_router_for_request(headers, None);
        if let Some(router) = router {
            router.get_response(headers, response_id).await
        } else {
            (
                StatusCode::NOT_FOUND,
                format!("No router available to get response '{}'", response_id),
            )
                .into_response()
        }
    }

    async fn cancel_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        let router = self.select_router_for_request(headers, None);
        if let Some(router) = router {
            router.cancel_response(headers, response_id).await
        } else {
            (
                StatusCode::NOT_FOUND,
                format!("No router available to cancel response '{}'", response_id),
            )
                .into_response()
        }
    }

    /// Route embeddings request
    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &EmbeddingRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Select router based on headers and model.
        // When model is None, select_router_for_request considers all registered
        // routers, so a single-model deployment will still route correctly.
        let model_id = body.model.as_deref();
        let router = self.select_router_for_request(headers, model_id);

        if let Some(router) = router {
            router.route_embeddings(headers, body, model_id).await
        } else {
            let msg = match model_id {
                Some(m) => format!("Model '{}' not found or no router available", m),
                None => "No routers registered to handle this request".to_string(),
            };
            (StatusCode::NOT_FOUND, msg).into_response()
        }
    }

    /// Route anthropic messages request
    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        body: &MessagesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        let model_id = body.model.as_str();
        let router = self.select_router_for_request(headers, Some(model_id));

        if let Some(router) = router {
            router.route_messages(headers, body, Some(model_id)).await
        } else {
            (
                StatusCode::NOT_FOUND,
                format!("Model '{}' not found or no router available", model_id),
            )
                .into_response()
        }
    }

    /// Route rerank request
    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &RerankRequest,
        model_id: Option<&str>,
    ) -> Response {
        // Try to select a router based on headers
        let router = self.select_router_for_request(headers, None);

        if let Some(router) = router {
            router.route_rerank(headers, body, model_id).await
        } else {
            (
                StatusCode::NOT_FOUND,
                "No router available for rerank request",
            )
                .into_response()
        }
    }

    /// Flush cache on all routers and workers
    async fn flush_cache(&self) -> Response {
        // TODO: Call flush_cache on all routers that have workers
        // For now, return success if we have any routers
        if self.routers.is_empty() {
            (StatusCode::SERVICE_UNAVAILABLE, "No routers configured").into_response()
        } else {
            // TODO: Actually flush cache on all routers
            (StatusCode::OK, "Cache flush requested").into_response()
        }
    }

    /// Get worker loads from all routers
    async fn get_worker_loads(&self) -> Response {
        // Return worker loads from the registry
        let workers = self.worker_registry.get_all();
        let loads: Vec<serde_json::Value> = workers
            .iter()
            .map(|w| {
                serde_json::json!({
                    "url": w.url(),
                    "model": w.model_id(),
                    "load": w.load(),
                    "is_healthy": w.is_healthy()
                })
            })
            .collect();

        (
            StatusCode::OK,
            serde_json::json!({
                "workers": loads
            })
            .to_string(),
        )
            .into_response()
    }

    /// Get router type name
    fn router_type(&self) -> &'static str {
        "manager"
    }

    /// Server readiness check - check if any router is ready
    fn readiness(&self) -> Response {
        if self.routers.is_empty() {
            (StatusCode::SERVICE_UNAVAILABLE, "No routers configured").into_response()
        } else {
            // TODO: Check readiness of all routers
            (StatusCode::OK, "Ready").into_response()
        }
    }

    /// Route a transparent proxy request through the appropriate router
    async fn route_transparent(
        &self,
        headers: Option<&HeaderMap>,
        path: &str,
        method: &Method,
        body: serde_json::Value,
    ) -> Response {
        // Select router based on headers (no model info available for transparent proxy)
        let router = self.select_router_for_request(headers, None);

        if let Some(router) = router {
            if let Some(response) =
                self.reject_shared_full_report(router.as_ref(), body.get("vllm_xargs"))
            {
                return response;
            }
            router.route_transparent(headers, path, method, body).await
        } else {
            // Return 404 when no router is available
            (
                StatusCode::NOT_FOUND,
                "No router available for this request",
            )
                .into_response()
        }
    }
}

// Note: get_first_available_router removed - we now properly handle
// router selection based on model and worker availability

impl std::fmt::Debug for RouterManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouterManager")
            .field("routers_count", &self.routers.len())
            .field("workers_count", &self.worker_registry.get_all().len())
            .field("default_router", &*self.default_router.read().unwrap())
            .finish()
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use crate::config::PolicyConfig;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn igw_program_uses_all_base_models_for_both_roles() {
        use serde_json::{from_value, json};
        let app = axum::Router::new().route("/{role}/v1/models", axum::routing::get(
            |axum::extract::Path(role): axum::extract::Path<String>| async move {
                Json(json!({"data":[
                    {"id":role}, {"id":"shared"}, {"id":"regular"}, {"id":"adapter","parent":"shared"}
                ]}))
            },
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut manager = manager_with_models(&["regular"]);
        manager.config.program_scheduling = Some(
            from_value(json!({
                "token_capacity_per_dp_rank":1000,"enable_batch_gain_admission":false
            }))
            .unwrap(),
        );
        let add =
            |role: &str, model: Option<&str>| {
                manager.add_worker(from_value(json!({
                "url":format!("http://{address}/{role}"), "worker_type":role, "model_id": model,
                "labels":{"served_model_aliases":"manual"}
            })).unwrap())
            };
        let regular: Arc<dyn RouterTrait> = Arc::new(manager_with_models(&[]));
        let pd: Arc<dyn RouterTrait> = Arc::new(manager_with_models(&[]));
        manager.register_router(RouterId::new("http-regular".into()), regular.clone());
        manager.register_router(RouterId::new("http-pd".into()), pd.clone());
        for role in ["prefill", "decode"] {
            let worker = add(role, None).await.unwrap().worker.unwrap();
            assert_eq!(worker.model_id, role);
            if role == "prefill" {
                assert!(Arc::ptr_eq(
                    &manager.get_router_for_model("shared").unwrap(),
                    &regular
                ));
            }
            assert_eq!(worker.metadata["served_model_aliases"], "shared,regular");
        }
        server.abort();
        for (model, expected) in [
            ("shared", &pd),
            ("adapter", &regular),
            ("regular", &regular),
            ("manual", &regular),
        ] {
            assert!(
                Arc::ptr_eq(&manager.get_router_for_model(model).unwrap(), expected),
                "{model}"
            );
        }
        let worker = add("decode", Some("declared"))
            .await
            .unwrap()
            .worker
            .unwrap();
        assert_eq!(worker.metadata["served_model_aliases"], "manual");
    }

    #[tokio::test]
    async fn igw_program_http_rank_survives_model_discovery_and_dispatch() {
        use axum::{extract::Path, routing::get};
        use serde_json::{from_value, json};
        let app = axum::Router::new()
            .route(
                "/{role}/v1/models",
                get(|Path(role): Path<String>, headers: HeaderMap| async move {
                    assert_eq!(headers["x-data-parallel-rank"], "1");
                    match role.as_str() {
                        "prefill" => Json(json!({"data":[{"id":"shared"}]})),
                        _ => Json(json!({"data":[]})),
                    }
                }),
            )
            .route(
                "/decode/get_server_info",
                get(|| async {
                    Json(json!({"kv_block_size":16, "served_model_aliases":["shared"]}))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut manager = manager_with_models(&[]);
        manager.config.intra_node_data_parallel_size = 2;
        manager.config.program_scheduling = Some(
            from_value(json!({
                "token_capacity_per_dp_rank":1000,"enable_batch_gain_admission":false
            }))
            .unwrap(),
        );
        for role in ["prefill", "decode"] {
            let base = format!("http://{address}/{role}");
            let url = format!("{base}@1");
            manager
                .add_worker(from_value(json!({"url":url,"worker_type":role})).unwrap())
                .await
                .unwrap();
            let worker = manager.worker_registry.get_by_url(&url).unwrap();
            assert_eq!(
                worker.endpoint_url("/v1/completions"),
                format!("{base}/v1/completions")
            );
            assert_eq!(worker.dp_rank(), Some(1));
            assert_eq!(worker.dp_size(), Some(2));
            assert!(worker_serves_base_model(worker.as_ref(), "shared"));
        }
        server.abort();
    }

    #[tokio::test]
    async fn igw_program_retries_model_discovery_before_publishing_either_role() {
        use serde_json::{from_value, json};
        let attempts = Arc::new(AtomicUsize::new(0));
        let calls = attempts.clone();
        let app = axum::Router::new().route(
            "/{case}/v1/models",
            axum::routing::get(
                move |axum::extract::Path(case): axum::extract::Path<String>| {
                    let n = calls.fetch_add(1, Ordering::Relaxed);
                    async move {
                        match case.as_str() {
                            "transient" if n > 0 => {
                                Ok(Json(json!({"data":[{"id":"m,1"},{"id":"bad,alias"}]})))
                            }
                            "legacy" => Err(StatusCode::NOT_FOUND),
                            "denied" => Err(StatusCode::FORBIDDEN),
                            "invalid" | "metadata" => Ok(Json(json!({"data":[]}))),
                            _ => Err(StatusCode::SERVICE_UNAVAILABLE),
                        }
                    }
                },
            ),
        );
        let app = app.route(
            "/metadata/get_server_info",
            axum::routing::get(|| async {
                Json(json!({"kv_block_size":16, "served_model_aliases":["shared"]}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        for role in ["prefill", "decode"] {
            let mut manager = manager_with_models(&[]);
            manager.config.program_scheduling = Some(
                from_value(json!({
                    "token_capacity_per_dp_rank":1000,"enable_batch_gain_admission":false
                }))
                .unwrap(),
            );
            for (case, expected, count) in [
                ("persistent", None, 2),
                ("invalid", None, 2),
                ("metadata", Some("unknown"), 2),
                ("denied", None, 1),
                ("legacy", Some("unknown"), 1),
                ("transient", Some("m,1"), 2),
            ] {
                attempts.store(0, Ordering::Relaxed);
                let url = format!("http://{address}/{case}");
                let result = manager
                    .add_worker(from_value(json!({"url":url,"worker_type":role})).unwrap())
                    .await;
                assert_eq!(result.is_ok(), expected.is_some(), "{case} {role}");
                let worker = manager.worker_registry.get_by_url(&url);
                assert_eq!(
                    worker.as_ref().map(|w| w.model_id()),
                    expected,
                    "{case} {role}"
                );
                if let Some(worker) = worker {
                    assert_eq!(
                        worker
                            .metadata()
                            .labels
                            .get("served_model_aliases")
                            .map(String::as_str),
                        (case == "metadata").then_some("shared")
                    );
                }
                assert_eq!(attempts.load(Ordering::Relaxed), count);
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn alias_probe_only_runs_when_kv_policy_can_use_it() {
        let requests = Arc::new(AtomicUsize::new(0));
        let captured = requests.clone();
        let app = axum::Router::new().fallback(axum::routing::get(move || {
            let captured = captured.clone();
            async move {
                captured.fetch_add(1, Ordering::Relaxed);
                axum::Json(serde_json::json!({
                    "kv_block_size": 16, "served_model_aliases": ["base-alias"]
                }))
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        for (existing_kv, hint, expected_probe) in [
            (false, None, false),
            (false, Some("kv_aware"), true),
            (true, None, true),
        ] {
            requests.store(0, Ordering::Relaxed);
            let registry = Arc::new(WorkerRegistry::new());
            let policies = Arc::new(crate::policies::PolicyRegistry::new(
                PolicyConfig::RoundRobin,
            ));
            if existing_kv {
                policies.on_worker_added("model", Some("kv_aware"));
            }
            let manager = RouterManager::new(
                RouterConfig::default(),
                reqwest::Client::new(),
                registry.clone(),
                policies,
            );
            let pinned = format!("{url}@0");
            assert!(WorkerManagement::add_worker(&manager, &pinned)
                .await
                .unwrap_err()
                .contains("without @rank"));
            assert!(registry.get_by_url(&pinned).is_none());
            let labels = hint.map_or_else(Default::default, |value| {
                [("policy".to_string(), value.to_string())]
                    .into_iter()
                    .collect()
            });
            manager
                .add_worker(WorkerConfigRequest {
                    url: url.clone(),
                    model_id: Some("model".into()),
                    priority: None,
                    cost: None,
                    worker_type: None,
                    bootstrap_port: None,
                    labels,
                })
                .await
                .unwrap();
            let worker = registry.get_by_url(&url).unwrap();
            assert_eq!(requests.load(Ordering::Relaxed) > 0, expected_probe);
            assert_eq!(
                crate::kv_index::discovery::worker_serves_base_model(worker.as_ref(), "base-alias"),
                expected_probe
            );
        }
        server.abort();
    }

    fn manager_with_models(models: &[&str]) -> RouterManager {
        let registry = Arc::new(WorkerRegistry::new());
        for model in models {
            registry.register(Arc::new(
                BasicWorker::new(format!("http://{model}:8000"), WorkerType::Regular)
                    .with_labels(HashMap::from([("model_id".to_string(), model.to_string())])),
            ));
        }
        RouterManager::new(
            RouterConfig::default(),
            reqwest::Client::new(),
            registry,
            Arc::new(crate::policies::PolicyRegistry::new(
                PolicyConfig::RoundRobin,
            )),
        )
    }

    async fn get_models_json(manager: &RouterManager) -> serde_json::Value {
        let response = manager.get_models(Request::new(Body::empty())).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/json");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn get_models_returns_openai_model_list() {
        let manager = manager_with_models(&["model-a", "model-b"]);
        let mut body = get_models_json(&manager).await;
        body["data"]
            .as_array_mut()
            .unwrap()
            .sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        assert_eq!(
            body,
            serde_json::json!({
                "object": "list",
                "data": [
                    {"id": "model-a", "object": "model", "created": 0, "owned_by": "vllm"},
                    {"id": "model-b", "object": "model", "created": 0, "owned_by": "vllm"},
                ],
            })
        );
    }

    #[tokio::test]
    async fn get_models_returns_empty_list_without_workers() {
        let manager = manager_with_models(&[]);
        assert_eq!(
            get_models_json(&manager).await,
            serde_json::json!({"object": "list", "data": []})
        );
    }
}
