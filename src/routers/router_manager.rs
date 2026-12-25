//! Router Manager for coordinating multiple routers and workers
//!
//! Provides centralized management based on enable_igw flag:
//! - Single Router Mode (enable_igw=false): Router owns workers directly
//! - Multi-Router Mode (enable_igw=true): RouterManager coordinates everything

use crate::config::RouterConfig;
use crate::core::{
    BasicWorker, CircuitBreakerConfig, DPAwareWorker, Worker, WorkerFactory, WorkerRegistry,
    WorkerType,
};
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

    /// Keep management API topology changes and policy notifications in order.
    /// Never held during backend discovery or across an await.
    worker_mutation: parking_lot::Mutex<()>,

    /// One-shot scheduling point after registry publication, before invalidation.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    pub(crate) after_worker_registration: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,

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
            worker_mutation: parking_lot::Mutex::new(()),
            #[cfg(all(test, feature = "cpu", feature = "ready"))]
            after_worker_registration: parking_lot::Mutex::new(None),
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
        // Query workers for this model from registry
        let workers = self.worker_registry.get_by_model(model_id);

        if !workers.is_empty() {
            // Determine router based on worker types
            let has_pd_workers = workers.iter().any(|w| {
                matches!(
                    w.worker_type(),
                    WorkerType::Prefill { .. } | WorkerType::Decode
                )
            });

            let router_id = if has_pd_workers {
                RouterId::new("http-pd".to_string())
            } else {
                RouterId::new("http-regular".to_string())
            };

            // Return the router if it exists
            if let Some(router) = self.routers.get(&router_id) {
                return Some(router.clone());
            }
        }

        // Fall back to default router
        let default_router = self.default_router.read().unwrap();
        if let Some(ref default_id) = *default_router {
            self.routers.get(default_id).map(|r| r.clone())
        } else {
            None
        }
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
        // A pinned P/D URL identifies one registration, not a separate backend.
        let (endpoint, rank) = if role != WorkerType::Regular && config.url.contains('@') {
            dp_utils::extract_dp_rank(&config.url)
                .map(|(base, rank)| (base, Some(rank)))
                .map_err(|error| WorkerErrorResponse {
                    error,
                    code: "INVALID_DP_RANK".into(),
                })?
        } else {
            (config.url.as_str(), None)
        };

        // Regular registration builds BasicWorker, which never expands HTTP ranks.
        if role == WorkerType::Regular {
            crate::routers::router::validate_http_rank(&config.url, 1).map_err(|error| {
                WorkerErrorResponse {
                    error,
                    code: "INVALID_WORKER_URL".into(),
                }
            })?;
        }

        // Build labels from configuration
        let mut labels = config.labels.clone();

        // Discover the model through the backend's standard model API if the
        // caller did not provide it.
        let model_id = if let Some(model_id) = config.model_id {
            model_id
        } else {
            match self.query_model_id(endpoint).await {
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
        if uses_kv && !labels.contains_key("served_model_aliases") {
            labels.extend(
                crate::kv_index::discovery::served_model_labels(
                    &self.client,
                    endpoint,
                    None,
                    None,
                    Some(Default::default()),
                )
                .await,
            );
        }

        if let Some(priority) = config.priority {
            labels.insert("priority".to_string(), priority.to_string());
        }

        if let Some(cost) = config.cost {
            labels.insert("cost".to_string(), cost.to_string());
        }

        let worker_arc: Arc<dyn Worker> = if let Some(rank) = rank {
            let size = dp_utils::discover_dp_size(
                &self.client,
                endpoint,
                self.config.intra_node_data_parallel_size,
            )
            .await;
            if rank >= size || config.url != format!("{endpoint}@{rank}") {
                return Err(WorkerErrorResponse {
                    error: format!("Invalid pinned worker {} for DP size {size}", config.url),
                    code: "INVALID_DP_RANK".into(),
                });
            }
            Arc::new(
                DPAwareWorker::new(endpoint.to_owned(), rank, size, role)
                    .with_labels(labels.clone()),
            )
        } else if role == WorkerType::Regular {
            Arc::from(WorkerFactory::create_regular_with_labels_and_dp_size(
                config.url.clone(),
                labels.clone(),
                CircuitBreakerConfig::default(),
                self.config.intra_node_data_parallel_size,
            ))
        } else {
            Arc::new(BasicWorker::new(config.url.clone(), role).with_labels(labels.clone()))
        };

        let regular = self
            .routers
            .get(&RouterId::new("http-regular".into()))
            .map(|router| router.clone());
        let regular = regular.as_ref().and_then(|router| {
            router
                .as_any()
                .downcast_ref::<crate::routers::router::Router>()
        });
        // Serialize the registry update and its policy notification. Discovery
        // below can await, so release the mutation guard before it runs.
        let (worker_id, policy) = {
            let _mutation = self.worker_mutation.lock();
            let policy_hint = labels.get("policy").map(String::as_str);
            let (registration, policy) = self.worker_registry.register_with_notification(
                worker_arc.clone(),
                |worker, previous| {
                    if let Some(previous) = previous {
                        if previous.worker_type() == WorkerType::Regular {
                            if let Some(router) = regular {
                                router.begin_kv_replacement(previous, &worker_arc);
                            }
                            crate::routers::router::Router::unregister_kv_target(
                                &self.policy_registry,
                                previous,
                            );
                        }
                    }
                    let policy = self.policy_registry.notify_consumer_registered(
                        worker,
                        previous,
                        policy_hint,
                    );
                    if worker.worker_type() == WorkerType::Regular {
                        // Publish a load-only binding with this registration.
                        // This is also the final binding without a Regular Router.
                        crate::routers::router::Router::attach_kv_provider(
                            &self.policy_registry,
                            worker,
                            None,
                            None,
                        );
                    }
                    policy
                },
            );

            #[cfg(all(test, feature = "cpu", feature = "ready"))]
            {
                let callback = self.after_worker_registration.lock().take();
                if let Some(callback) = callback {
                    callback();
                }
            }

            if let Some(previous) = registration.previous.as_ref() {
                self.invalidate_child_worker_state(previous.as_ref());
            }
            (registration.worker_id, policy)
        };

        if worker_arc.worker_type() == WorkerType::Regular {
            if let Some(router) = regular {
                router.complete_kv_registration(&worker_arc).await;
            }
        }

        // Stateful policies (cache_aware) need init_workers() to build the
        // model's tree; without it every request takes the random fallback.
        if policy.requires_initialization() {
            policy.init_workers(&self.worker_registry.get_by_model_fast(&model_id));
        }

        // Log which type of router would handle this worker (for debugging)
        let expected_router = match config.worker_type.as_deref() {
            Some("prefill") | Some("decode") => "http-pd",
            _ => "http-regular",
        };

        info!(
            "Worker for model '{}' would be handled by '{}' router based on type",
            model_id, expected_router
        );

        info!(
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

    fn invalidate_child_worker_state(&self, worker: &dyn Worker) {
        for router in self.routers.iter() {
            router.value().invalidate_worker_state(worker);
        }
    }

    fn retire_regular_source(&self, worker: &Arc<dyn Worker>) {
        if worker.worker_type() != WorkerType::Regular {
            return;
        }
        let regular = self
            .routers
            .get(&RouterId::new("http-regular".into()))
            .map(|router| router.clone());
        if let Some(router) = regular.as_ref().and_then(|router| {
            router
                .as_any()
                .downcast_ref::<crate::routers::router::Router>()
        }) {
            router.retire_kv_source(std::slice::from_ref(worker));
        }
    }

    /// Remove an exact registration or the P/D ranks of a bare worker URL.
    pub fn remove_worker_from_registry(
        &self,
        url: &str,
    ) -> Result<WorkerApiResponse, WorkerErrorResponse> {
        let removed = {
            let _mutation = self.worker_mutation.lock();
            let removed =
                self.worker_registry
                    .remove_worker_group_with_notification(url, |worker| {
                        if worker.worker_type() == WorkerType::Regular {
                            crate::routers::router::Router::unregister_kv_target(
                                &self.policy_registry,
                                worker,
                            );
                        }
                        self.policy_registry.notify_consumer_removed(worker);
                    });
            if !removed.is_empty() {
                for router in self.routers.iter() {
                    router.value().invalidate_worker_removal(url, &removed);
                }
            }
            for worker in &removed {
                self.retire_regular_source(worker);
            }
            removed
        };

        if removed.is_empty() {
            return Err(WorkerErrorResponse {
                error: format!("Worker with URL {} not found", url),
                code: "WORKER_NOT_FOUND".to_string(),
            });
        }

        // Never hold the manager mutation lock or a DashMap guard across KV cleanup.
        let pd = self
            .routers
            .get(&RouterId::new("http-pd".into()))
            .map(|router| router.clone());
        for worker in &removed {
            if matches!(
                worker.worker_type(),
                WorkerType::Prefill { .. } | WorkerType::Decode
            ) {
                if let Some(router) = &pd {
                    router.retire_pd_worker(worker);
                }
            }
            info!(
                "Removed worker with URL {} for model {}",
                worker.url(),
                worker.model_id()
            );
        }
        Ok(WorkerApiResponse {
            success: true,
            message: format!("Worker {} removed successfully", url),
            worker: None,
        })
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
        models["data"]
            .as_array()
            .and_then(|data| data.first())
            .and_then(|model| model["id"].as_str())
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

    fn remove_worker_checked(&self, worker_url: &str) -> bool {
        self.remove_worker_from_registry(worker_url).is_ok()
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
    use crate::core::BasicWorker;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn same_model_replacement_reseeds_cache_aware_model_and_role_trees() {
        use crate::policies::{
            CacheAwareCandidate, CacheAwarePolicy, PolicyFactory, PolicyRegistry,
        };

        let config = PolicyConfig::CacheAware {
            cache_threshold: 0.3,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 0,
            max_tree_size: 1024,
        };
        let workers = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(config.clone()));
        let role_policy = PolicyFactory::create_from_config(&config, None);
        policies.set_prefill_policy(role_policy.clone());
        let manager = RouterManager::new(
            RouterConfig::default(),
            reqwest::Client::new(),
            workers.clone(),
            policies.clone(),
        );
        let url = "http://worker:8000";
        let request = || WorkerConfigRequest {
            url: url.into(),
            model_id: Some("model".into()),
            worker_type: Some("prefill".into()),
            bootstrap_port: None,
            priority: None,
            cost: None,
            labels: HashMap::from([("policy".into(), "cache_aware".into())]),
        };
        manager.add_worker(request()).await.unwrap();
        let previous = workers.get_by_url(url).unwrap();
        let model_policy = policies.get_policy("model").unwrap();
        assert!(!Arc::ptr_eq(&model_policy, &role_policy));
        let caches = [&model_policy, &role_policy]
            .map(|policy| policy.as_any().downcast_ref::<CacheAwarePolicy>().unwrap());
        // A request may have used an adapter name rather than the advertised model.
        for cache in caches {
            cache.add_worker(previous.as_ref());
            cache.commit_placement("adapter", "old prefix", url);
        }

        manager.add_worker(request()).await.unwrap();
        let replacement = workers.get_by_url(url).unwrap();
        assert!(!Arc::ptr_eq(&previous, &replacement));
        assert!(Arc::ptr_eq(
            &model_policy,
            &policies.get_policy("model").unwrap()
        ));
        assert_eq!(policies.get_worker_counts().get("model"), Some(&1));
        for cache in caches {
            assert!(cache.has_worker(replacement.as_ref()));
            assert_eq!(
                cache
                    .evaluate_initial_placement(
                        "adapter",
                        "old prefix",
                        &[CacheAwareCandidate {
                            target_id: url,
                            kv_pressure: 0.0
                        }],
                    )
                    .unwrap()
                    .match_rate,
                0.0,
                "the replacement must not inherit the retired backend's cache history",
            );
        }
    }

    #[tokio::test]
    async fn manager_fallback_replaces_the_kv_binding_before_publication_returns() {
        use crate::policies::{kv_aware_policy, PolicyRegistry};

        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
        }));
        let manager = RouterManager::new(
            RouterConfig::default(),
            reqwest::Client::new(),
            registry.clone(),
            policies.clone(),
        );
        let url = "http://worker:8000";
        let request = || {
            serde_json::from_value::<WorkerConfigRequest>(serde_json::json!({
                "url": url, "model_id": "model", "labels": {"served_model_aliases": ""},
            }))
            .unwrap()
        };
        manager.add_worker(request()).await.unwrap();
        let previous = registry.get_by_url(url).unwrap();
        let default = policies.get_default_policy();
        kv_aware_ops(default.as_ref()).unwrap().register_worker(
            previous.as_ref(),
            Some(&crate::kv_index::WorkerKvInfo {
                instance_id: "retired".into(),
                ..Default::default()
            }),
            None,
        );
        *manager.after_worker_registration.lock() = Some(Box::new(move || {
            let current = registry.get_by_url(url).unwrap();
            assert!(!Arc::ptr_eq(&current, &previous));
            let policy = kv_aware_policy(default.as_ref()).unwrap();
            assert_eq!(
                policy
                    .target_for_worker(current.as_ref())
                    .instance_id
                    .as_ref(),
                url
            );
        }));
        manager.add_worker(request()).await.unwrap();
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

    #[tokio::test]
    async fn manager_readiness_preserves_registered_router_contract() {
        let config = RouterConfig {
            enable_igw: true,
            ..Default::default()
        };
        let context = Arc::new(
            crate::server::AppContext::new(
                config.clone(),
                reqwest::Client::new(),
                64,
                None,
                vec![],
            )
            .unwrap(),
        );
        let manager = RouterManager::new(
            config,
            context.client.clone(),
            context.worker_registry.clone(),
            context.policy_registry.clone(),
        );
        assert_eq!(
            manager.readiness().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        let router = crate::routers::RouterFactory::create_regular_router(&[], &context)
            .await
            .unwrap();
        assert_eq!(router.readiness().status(), StatusCode::SERVICE_UNAVAILABLE);
        manager.register_router(RouterId::new("http-regular".into()), Arc::from(router));
        // Keep IGW's existing registration-based readiness; Phase 1 does not
        // introduce child-health readiness semantics for non-EPD deployments.
        assert_eq!(manager.readiness().status(), StatusCode::OK);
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
