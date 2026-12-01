// lmdeploy PD (Prefill-Decode) Router Implementation
// Extends PdRouterBase to handle lmdeploy-specific two-stage processing.
//
// lmdeploy PD protocol differs from vLLM PD:
// - Prefill request sets pd_prefill=true, preserve_cache=true and preserves all sampling parameters
// - Prefill response carries an opaque version 3 handoff containing the first token and MTP drafts
// - P2P RDMA connection established via /distserve/p2p_initialize + /distserve/p2p_connect
// - Decode request carries migration_request field (not kv_transfer_params)
use super::dp_utils;
use super::load_tracking::{RunningLoadGuard, TrackedBodyStream};
use super::pd_router::PdRouterBase;
use super::pd_types::{error_chain, PDRouterError};
use crate::config::{LMDeployMigrationProtocol, LMDeployRdmaConfig, LMDeployRdmaLinkType};
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::PolicyRegistry;
use crate::routers::{header_utils, RouterTrait, WorkerManagement};
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
};
use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::OnceCell;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

/// lmdeploy PD Router that extends PdRouterBase with lmdeploy-specific request handling
#[derive(Debug)]
pub struct LMDeployPDRouter {
    /// Underlying PD router for worker management, health, models
    pd_router: PdRouterBase,
    /// HTTP client for P2P setup calls (/distserve/*)
    http_client: reqwest::Client,
    /// Policy registry for load balancing
    policy_registry: Arc<PolicyRegistry>,
    /// KV migration protocol (rdma/nvlink)
    migration_protocol: LMDeployMigrationProtocol,
    /// Optional RDMA configuration
    rdma_config: Option<LMDeployRdmaConfig>,
    /// Whether to use dummy prefill
    dummy_prefill: bool,
    /// Keep scrapes on the first configured prefill, independent of hash-map iteration and load.
    metrics_prefill_url: Option<String>,
    /// Per-pair, single-flight P2P connection initialization.
    p2p_pool: Arc<DashMap<ConnectionKey, Arc<OnceCell<Instant>>>>,
    /// Single-flight cold discovery; hot reads never wait for a background refresh.
    engine_info: Arc<DashMap<String, Arc<OnceCell<Value>>>>,
    info_refresh_task: tokio::task::JoinHandle<()>,
}

impl Drop for LMDeployPDRouter {
    fn drop(&mut self) {
        self.info_refresh_task.abort();
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ConnectionKey {
    prefill: String,
    decode: String,
    prefill_epoch: String,
    decode_epoch: String,
}

/// Revoke any surviving export when the HTTP request ends. Receiver release is
/// authoritative; revoking an already released export is an idempotent no-op.
/// An SSE body chunk alone does not prove that migration completed.
#[derive(Debug)]
struct PrefillCacheGuard {
    client: reqwest::Client,
    prefill_base_url: String,
    session_id: i64,
    handoff: Option<Value>,
}

impl PrefillCacheGuard {
    fn new(
        client: reqwest::Client,
        prefill_base_url: String,
        session_id: i64,
        handoff: Option<Value>,
    ) -> Self {
        Self {
            client,
            prefill_base_url,
            session_id,
            handoff,
        }
    }
}

impl Drop for PrefillCacheGuard {
    fn drop(&mut self) {
        let client = self.client.clone();
        let prefill_base_url = self.prefill_base_url.clone();
        let session_id = self.session_id;
        let handoff = self.handoff.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let (path, body) = if let Some(handoff) = handoff {
                    (
                        "pd_control",
                        json!({
                            "action": "revoke",
                            "transfer_id": handoff["transfer_id"],
                            "engine_epoch": handoff["engine_epoch"],
                        }),
                    )
                } else {
                    (
                        "free_cache",
                        json!({
                            "remote_engine_id": prefill_base_url,
                            "remote_session_id": session_id,
                        }),
                    )
                };
                let url = format!("{}/distserve/{}", prefill_base_url, path);
                let result = client.post(&url).json(&body).send().await;
                match result {
                    Ok(response) if response.status().is_success() => {
                        debug!("Released preserved prefill session {}", session_id);
                    }
                    Ok(response) => {
                        warn!(
                            "Failed to release prefill session {}: status {}",
                            session_id,
                            response.status()
                        );
                    }
                    Err(error) => {
                        warn!(
                            "Failed to release prefill session {} at {}: {}",
                            session_id, url, error
                        );
                    }
                }
            });
        }
    }
}

impl LMDeployPDRouter {
    /// Create a new LMDeployPDRouter with static prefill/decode URLs
    pub async fn new(
        prefill_urls: Vec<String>,
        decode_urls: Vec<String>,
        migration_protocol: LMDeployMigrationProtocol,
        rdma_config: Option<LMDeployRdmaConfig>,
        dummy_prefill: bool,
        ctx: &Arc<crate::server::AppContext>,
    ) -> Result<Self, String> {
        info!(
            "LMDeployPDRouter::new with {} prefill, {} decode, protocol={:?}, dummy_prefill={}",
            prefill_urls.len(),
            decode_urls.len(),
            migration_protocol,
            dummy_prefill
        );

        // PdRouterBase expects Vec<(String, Option<u16>)> for prefill (bootstrap_port).
        // lmdeploy does not use bootstrap ports, so map to None.
        let prefill_urls_with_ports: Vec<(String, Option<u16>)> =
            prefill_urls.iter().map(|u| (u.clone(), None)).collect();

        let pd_router = PdRouterBase::new(prefill_urls_with_ports, decode_urls, ctx).await?;

        // Initialize policies with workers from registry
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

        let rdma_config = match migration_protocol {
            LMDeployMigrationProtocol::Rdma => Some(rdma_config.unwrap_or_default()),
            LMDeployMigrationProtocol::Nvlink => None,
        };

        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| format!("Failed to build LMDeploy control-plane client: {e}"))?;
        let engine_info = Arc::new(DashMap::<String, Arc<OnceCell<Value>>>::new());
        let p2p_pool = Arc::new(DashMap::<ConnectionKey, Arc<OnceCell<Instant>>>::new());
        let info_refresh_task = {
            let (client, cache, connections) =
                (http_client.clone(), engine_info.clone(), p2p_pool.clone());
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    let peers: Vec<_> = cache
                        .iter()
                        .filter(|entry| entry.value().get().is_some())
                        .map(|entry| (entry.key().clone(), entry.value().clone()))
                        .collect();
                    futures_util::future::join_all(peers.into_iter().map(|(url, cell)| {
                        Self::refresh_engine_info(
                            client.clone(),
                            cache.clone(),
                            connections.clone(),
                            url,
                            cell,
                        )
                    }))
                    .await;
                }
            })
        };
        Ok(Self {
            pd_router,
            http_client,
            policy_registry: ctx.policy_registry.clone(),
            migration_protocol,
            rdma_config,
            dummy_prefill,
            metrics_prefill_url: prefill_urls.first().cloned(),
            p2p_pool,
            engine_info,
            info_refresh_task,
        })
    }

    /// LMDeploy uses `enum.Enum` with `enum.auto()`. Pydantic's JSON mode
    /// therefore serializes the wire values as integers, not enum names.
    fn protocol_wire_value(&self) -> u8 {
        match self.migration_protocol {
            LMDeployMigrationProtocol::Rdma => 2,
            LMDeployMigrationProtocol::Nvlink => 3,
        }
    }

    fn rdma_config_json(&self) -> Value {
        match &self.rdma_config {
            Some(cfg) => json!({
                "with_gdr": cfg.with_gdr,
                "link_type": match cfg.link_type {
                    LMDeployRdmaLinkType::Ib => 1,
                    LMDeployRdmaLinkType::Roce => 2,
                },
            }),
            None => Value::Null,
        }
    }

    /// Prepare prefill request: preserve sampling semantics, force stream=false,
    /// with_cache=true, preserve_cache=true (lmdeploy PD-specific fields).
    fn prepare_prefill_request(mut request: Value, path: &str) -> Value {
        if Self::can_reuse_prompt_tokens(&request, path) {
            request["return_token_ids"] = json!(true);
        }
        // Force non-streaming for prefill to get JSON response with cache metadata
        request["stream"] = json!(false);
        if let Some(obj) = request.as_object_mut() {
            obj.remove("stream_options");
            // Never forward client-supplied control-plane state to prefill.
            obj.remove("migration_request");
        }
        // lmdeploy PD-specific cache fields
        request["with_cache"] = json!(true);
        request["preserve_cache"] = json!(true);
        request["pd_prefill"] = json!(true);
        request
    }

    fn can_reuse_prompt_tokens(request: &Value, path: &str) -> bool {
        path == "/v1/chat/completions" && request["messages"].is_array()
    }

    /// Retain original media for deferred recomputation; Decode initially reuses P's processed prompt.
    fn prepare_decode_request(mut request: Value, migration: Value) -> Value {
        let object = request.as_object_mut().unwrap();
        for key in [
            "with_cache",
            "preserve_cache",
            "pd_prefill",
            "migration_request",
        ] {
            object.remove(key);
        }
        object.insert("migration_request".to_string(), migration);
        request
    }

    /// Build and strictly validate migration_request from a prefill response.
    fn build_migration_request(
        &self,
        prefill_base_url: &str,
        prefill_response: &Value,
    ) -> Result<Value, String> {
        Self::build_migration_request_static(
            prefill_base_url,
            prefill_response,
            self.protocol_wire_value(),
            self.dummy_prefill,
        )
    }

    /// Static helper to build migration_request from prefill response.
    /// Extracted for unit testing without requiring a full LMDeployPDRouter instance.
    fn build_migration_request_static(
        prefill_base_url: &str,
        prefill_response: &Value,
        protocol: u8,
        dummy_prefill: bool,
    ) -> Result<Value, String> {
        if dummy_prefill {
            return Ok(json!({
                "protocol": protocol,
                "remote_engine_id": "dummy:dummy",
                "remote_session_id": 0,
                "remote_token_id": 0,
                "remote_block_ids": [],
                "is_dummy_prefill": true,
            }));
        }

        if let Some(handoff) = prefill_response
            .get("pd_handoff")
            .filter(|value| !value.is_null())
        {
            if handoff.get("version").and_then(Value::as_u64) != Some(4)
                || handoff.get("transfer_id").and_then(Value::as_str).is_none()
                || handoff
                    .get("engine_epoch")
                    .and_then(Value::as_str)
                    .is_none()
            {
                return Err("Prefill returned an incompatible PD handoff".to_string());
            }
            return Ok(json!({
                "protocol": protocol,
                "remote_engine_id": prefill_base_url,
                "remote_session_id": handoff["session_id"],
                "handoff": handoff,
            }));
        }

        Err("Prefill response is missing its version 4 PD handoff".to_string())
    }

    fn extract_session_id(prefill_response: &Value) -> Option<i64> {
        prefill_response.get("id").and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
        })
    }

    /// Ensure P2P RDMA connection between prefill and decode is established.
    /// Cached per (prefill_base_url, decode_base_url) pair.
    async fn ensure_p2p_connection(
        &self,
        prefill_base_url: &str,
        decode_base_url: &str,
    ) -> Result<ConnectionKey, String> {
        let (prefill_info, decode_info) = tokio::try_join!(
            self.cached_engine_info(prefill_base_url),
            self.cached_engine_info(decode_base_url),
        )?;
        let key = ConnectionKey {
            prefill: prefill_base_url.to_string(),
            decode: decode_base_url.to_string(),
            prefill_epoch: Self::engine_epoch(&prefill_info)?.to_owned(),
            decode_epoch: Self::engine_epoch(&decode_info)?.to_owned(),
        };
        self.p2p_pool.retain(|existing, _| {
            existing.prefill != key.prefill || existing.decode != key.decode || existing == &key
        });
        let cell = self
            .p2p_pool
            .entry(key.clone())
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();

        let result = cell
            .get_or_try_init(|| async {
                self.establish_p2p_connection(
                    prefill_base_url,
                    decode_base_url,
                    prefill_info,
                    decode_info,
                )
                .await?;
                Ok::<_, String>(Instant::now())
            })
            .await
            .map(|_| ());

        if result.is_err() {
            self.engine_info.remove(prefill_base_url);
            self.engine_info.remove(decode_base_url);
            // Remove only the cell that failed. Another request may already have
            // replaced it with a new initialization attempt.
            if let Entry::Occupied(entry) = self.p2p_pool.entry(key.clone()) {
                if Arc::ptr_eq(entry.get(), &cell) {
                    entry.remove();
                }
            }
        }
        result.map(|()| key)
    }

    async fn establish_p2p_connection(
        &self,
        prefill_base_url: &str,
        decode_base_url: &str,
        prefill_engine_info: Value,
        decode_engine_info: Value,
    ) -> Result<(), String> {
        info!(
            "Establishing P2P connection: prefill={}, decode={}, protocol={:?}",
            prefill_base_url, decode_base_url, self.migration_protocol
        );

        let key = ConnectionKey {
            prefill: prefill_base_url.to_owned(),
            decode: decode_base_url.to_owned(),
            prefill_epoch: Self::engine_epoch(&prefill_engine_info)?.to_owned(),
            decode_epoch: Self::engine_epoch(&decode_engine_info)?.to_owned(),
        };
        let result = async {
            let prefill_tp_size = Self::engine_tp_size(&prefill_engine_info, prefill_base_url)?;
            let decode_tp_size = Self::engine_tp_size(&decode_engine_info, decode_base_url)?;
            if prefill_tp_size != decode_tp_size {
                return Err(format!(
                    "LMDeploy PD peers must use the same tp_size: prefill={}, decode={}",
                    prefill_tp_size, decode_tp_size
                ));
            }

            let prefill_endpoints = self
                .p2p_initialize(
                    prefill_base_url,
                    prefill_engine_info.clone(),
                    decode_base_url,
                    decode_engine_info.clone(),
                )
                .await?;

            let decode_endpoints = self
                .p2p_initialize(
                    decode_base_url,
                    decode_engine_info,
                    prefill_base_url,
                    prefill_engine_info,
                )
                .await?;

            self.p2p_connect(decode_base_url, prefill_base_url, &prefill_endpoints)
                .await?;
            self.p2p_connect(prefill_base_url, decode_base_url, &decode_endpoints)
                .await?;
            Ok(())
        }
        .await;

        if result.is_err() {
            self.drop_p2p_connection(&key).await;
        } else {
            info!(
                "P2P connection established successfully: prefill={}, decode={}",
                prefill_base_url, decode_base_url
            );
        }
        result
    }

    fn engine_epoch(info: &Value) -> Result<&str, String> {
        if info.get("protocol_version").and_then(Value::as_u64) != Some(2) {
            return Err("LMDeploy PD requires protocol version 2".to_string());
        }
        info.get("engine_epoch")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "LMDeploy engine_info is missing its incarnation".to_string())
    }

    async fn cached_engine_info(&self, url: &str) -> Result<Value, String> {
        let cell = self
            .engine_info
            .entry(url.to_owned())
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        cell.get_or_try_init(|| Self::fetch_engine_info(&self.http_client, url))
            .await
            .cloned()
    }

    async fn refresh_engine_info(
        client: reqwest::Client,
        cache: Arc<DashMap<String, Arc<OnceCell<Value>>>>,
        connections: Arc<DashMap<ConnectionKey, Arc<OnceCell<Instant>>>>,
        url: String,
        previous: Arc<OnceCell<Value>>,
    ) {
        let queried_at = Instant::now();
        match Self::fetch_engine_info(&client, &url).await {
            Ok(value) => {
                // Removal or a newer refresh wins over this in-flight query.
                if let Entry::Occupied(mut entry) = cache.entry(url.clone()) {
                    if Arc::ptr_eq(entry.get(), &previous) {
                        let epoch = value["engine_epoch"].as_str().unwrap();
                        let peers = value.get("control_peers").and_then(Value::as_object);
                        connections.retain(|key, connected| {
                            let (local_epoch, remote, remote_epoch) = if key.prefill == url {
                                (&key.prefill_epoch, &key.decode, &key.decode_epoch)
                            } else if key.decode == url {
                                (&key.decode_epoch, &key.prefill, &key.prefill_epoch)
                            } else {
                                return true;
                            };
                            if local_epoch != epoch {
                                return false;
                            }
                            // A query started before this handshake cannot disprove it.
                            if connected.get().is_some_and(|at| *at <= queried_at) {
                                if let Some(peers) = peers {
                                    return peers.get(remote).and_then(Value::as_str)
                                        == Some(remote_epoch.as_str());
                                }
                            }
                            true
                        });
                        entry.insert(Arc::new(OnceCell::new_with(Some(value))));
                    }
                }
            }
            Err(error) => warn!("LMDeploy engine_info refresh failed for {}: {}", url, error),
        }
    }

    /// GET {base_url}/distserve/engine_info, only for discovery/refresh.
    async fn fetch_engine_info(client: &reqwest::Client, base_url: &str) -> Result<Value, String> {
        let url = format!("{}/distserve/engine_info", base_url);
        let resp = client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("GET {} failed: {}", url, e))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("GET {} returned status {}: {}", url, status, body));
        }
        let value = resp
            .json::<Value>()
            .await
            .map_err(|e| format!("Failed to parse engine_info from {}: {}", url, e))?;
        let value = Self::parse_engine_info_value(value)?;
        Self::engine_epoch(&value)?;
        Self::engine_tp_size(&value, base_url)?;
        Ok(value)
    }

    fn parse_engine_info_value(value: Value) -> Result<Value, String> {
        let value = match value {
            Value::String(encoded) => serde_json::from_str(&encoded)
                .map_err(|e| format!("engine_info contained invalid nested JSON: {e}"))?,
            value => value,
        };
        if !value.is_object() {
            return Err("engine_info must decode to a JSON object".to_string());
        }
        Ok(value)
    }

    fn engine_tp_size(engine_info: &Value, base_url: &str) -> Result<u64, String> {
        engine_info
            .get("tp_size")
            .and_then(Value::as_u64)
            .filter(|size| *size > 0)
            .ok_or_else(|| format!("engine_info from {base_url} has no positive integer tp_size"))
    }

    /// POST {local_url}/distserve/p2p_initialize with DistServeInitRequest
    async fn p2p_initialize(
        &self,
        local_url: &str,
        local_engine_config: Value,
        remote_url: &str,
        remote_engine_config: Value,
    ) -> Result<Value, String> {
        let url = format!("{}/distserve/p2p_initialize", local_url);
        let body = json!({
            "local_engine_id": local_url,
            "local_engine_config": local_engine_config,
            "remote_engine_id": remote_url,
            "remote_engine_config": remote_engine_config,
            "protocol": self.protocol_wire_value(),
            "rdma_config": self.rdma_config_json(),
            "nvlink_config": if self.migration_protocol == LMDeployMigrationProtocol::Nvlink {
                json!({})
            } else {
                Value::Null
            },
        });
        let resp = self
            .http_client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("POST {} failed: {}", url, e))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("POST {} returned status {}: {}", url, status, body));
        }
        let value = resp.json::<Value>().await.map_err(|e| {
            format!(
                "Failed to parse p2p_initialize response from {}: {}",
                url, e
            )
        })?;
        Self::validate_connection_response(&value, true)?;
        Ok(value)
    }

    /// POST {local_url}/distserve/p2p_connect with DistServeConnectionRequest
    async fn p2p_connect(
        &self,
        local_url: &str,
        remote_url: &str,
        remote_endpoints: &Value,
    ) -> Result<(), String> {
        let url = format!("{}/distserve/p2p_connect", local_url);
        let remote_engine_endpoint_info = remote_endpoints
            .get("engine_endpoint_info")
            .cloned()
            .ok_or_else(|| "p2p_initialize response is missing engine_endpoint_info".to_string())?;
        let remote_kvtransfer_endpoint_info = remote_endpoints
            .get("kvtransfer_endpoint_info")
            .cloned()
            .filter(Value::is_array)
            .ok_or_else(|| {
                "p2p_initialize response is missing kvtransfer_endpoint_info".to_string()
            })?;
        let body = json!({
            "protocol": self.protocol_wire_value(),
            "remote_engine_id": remote_url,
            "remote_engine_endpoint_info": remote_engine_endpoint_info,
            "remote_kvtransfer_endpoint_info": remote_kvtransfer_endpoint_info,
        });
        let resp = self
            .http_client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("POST {} failed: {}", url, e))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("POST {} returned status {}: {}", url, status, body));
        }
        let value = resp
            .json::<Value>()
            .await
            .map_err(|e| format!("Failed to parse p2p_connect response from {}: {}", url, e))?;
        Self::validate_connection_response(&value, false)?;
        Ok(())
    }

    fn validate_connection_response(value: &Value, require_endpoints: bool) -> Result<(), String> {
        if value.get("status").and_then(Value::as_u64) != Some(1) {
            return Err(format!("LMDeploy connection operation failed: {value}"));
        }
        if require_endpoints
            && (value.get("engine_endpoint_info").is_none()
                || !value
                    .get("kvtransfer_endpoint_info")
                    .is_some_and(Value::is_array))
        {
            return Err(format!(
                "LMDeploy initialization response is missing endpoint information: {value}"
            ));
        }
        Ok(())
    }

    async fn drop_p2p_connection(&self, key: &ConnectionKey) {
        for (local, remote, epoch, remote_epoch) in [
            (
                &key.prefill,
                &key.decode,
                &key.prefill_epoch,
                &key.decode_epoch,
            ),
            (
                &key.decode,
                &key.prefill,
                &key.decode_epoch,
                &key.prefill_epoch,
            ),
        ] {
            let url = format!("{}/distserve/p2p_drop_connect", local);
            if let Err(error) = self
                .http_client
                .post(&url)
                .json(&json!({
                    "engine_id": local, "remote_engine_id": remote,
                    "engine_epoch": epoch, "remote_engine_epoch": remote_epoch,
                }))
                .send()
                .await
            {
                debug!("Best-effort P2P drop failed for {}: {}", url, error);
            }
        }
    }

    fn invalidate_worker_connections(&self, worker_url: &str) {
        self.engine_info.remove(worker_url);
        self.p2p_pool
            .retain(|key, _| key.prefill != worker_url && key.decode != worker_url);
    }

    async fn invalidate_worker_connections_and_drop(&self, worker_url: &str) {
        let keys: Vec<_> = self
            .p2p_pool
            .iter()
            .filter(|entry| entry.key().prefill == worker_url || entry.key().decode == worker_url)
            .map(|entry| entry.key().clone())
            .collect();
        self.invalidate_worker_connections(worker_url);
        for key in keys {
            self.drop_p2p_connection(&key).await;
        }
    }

    /// Process lmdeploy two-stage request: prefill -> decode
    async fn process_lmd_two_stage_request(
        &self,
        original_request: Value,
        prefill_load: Option<RunningLoadGuard>,
        decode_load: RunningLoadGuard,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Result<Response, PDRouterError> {
        let start_time = Instant::now();
        let request_id = format!("lmd-{}", Uuid::new_v4());
        let profile_phases = std::env::var("LMDEPLOY_PROFILE_PHASES").as_deref() == Ok("1");
        let decode_worker = &decode_load.worker;
        let decode_base_url = decode_worker.base_url().to_string();
        let decode_dp_rank = decode_worker.dp_rank();
        let decode_url = decode_worker.endpoint_url(path);
        if decode_dp_rank.is_some()
            || prefill_load
                .as_ref()
                .is_some_and(|load| load.worker.dp_rank().is_some())
        {
            return Err(PDRouterError::NetworkError {
                message: "Register each LMDeploy DP process by its actual HTTP port; @rank URLs are unsupported".into(),
            });
        }

        debug!(
            "LMD prefill={}, decode={}, path={}, dummy_prefill={}",
            prefill_load
                .as_ref()
                .map(|load| load.worker.url())
                .unwrap_or("dummy:dummy"),
            decode_worker.url(),
            path,
            self.dummy_prefill
        );

        let (prefill_base_url, migration_request, mut cache_guard) = if self.dummy_prefill {
            let migration_request = self
                .build_migration_request("dummy:dummy", &json!({}))
                .map_err(|message| PDRouterError::NetworkError { message })?;
            ("dummy:dummy".to_string(), migration_request, None)
        } else {
            let prefill_load = prefill_load.ok_or_else(|| PDRouterError::NetworkError {
                message: "LMDeploy PD request has no prefill worker".to_string(),
            })?;
            let prefill_worker = &prefill_load.worker;
            let prefill_base_url = prefill_worker.base_url().to_string();

            // Establish the transport before preserving a prefill cache. This avoids
            // retaining KV blocks when the control-plane handshake itself fails.
            let connection = self
                .ensure_p2p_connection(&prefill_base_url, &decode_base_url)
                .await
                .map_err(|message| {
                    RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                    PDRouterError::NetworkError {
                        message: format!(
                            "P2P connection setup failed for ({}, {}): {}",
                            prefill_base_url, decode_base_url, message
                        ),
                    }
                })?;

            if profile_phases {
                info!(target: "vllm_router_rs::lmdeploy_pd_profile", %request_id, phase = "connect",
                    elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0,
                    prefill = %prefill_base_url, decode = %decode_base_url);
            }
            let prefill_start = Instant::now();

            // Stage 1: Prefill
            let prefill_request = Self::prepare_prefill_request(original_request.clone(), path);
            let prefill_dp_rank = prefill_worker.dp_rank();
            let prefill_url = prefill_worker.endpoint_url(path);

            debug!("LMD Stage 1 - Prefill: {}", prefill_url);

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
            prefill_request_builder =
                dp_utils::add_dp_rank_header(prefill_request_builder, prefill_dp_rank);

            let prefill_response = match otel_http::send_client_request(
                prefill_request_builder.json(&prefill_request),
                headers,
                ClientRequestOptions {
                    method: "POST",
                    url: &prefill_url,
                    route: Some(path),
                    request_phase: Some("prefill"),
                },
            )
            .await
            {
                Ok(response) => response,
                Err(error) => {
                    if error.is_connect() {
                        self.engine_info.remove(&prefill_base_url);
                    }
                    RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                    return Err(PDRouterError::NetworkError {
                        message: format!(
                            "Prefill request failed to {}: {}",
                            prefill_url,
                            error_chain(&error)
                        ),
                    });
                }
            };

            let prefill_status = prefill_response.status();
            let prefill_bytes = match prefill_response.bytes().await {
                Ok(bytes) => bytes,
                Err(error) => {
                    RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                    return Err(PDRouterError::NetworkError {
                        message: format!(
                            "Failed to read prefill response from {}: {}",
                            prefill_url,
                            error_chain(&error)
                        ),
                    });
                }
            };
            drop(prefill_load);
            if profile_phases {
                info!(target: "vllm_router_rs::lmdeploy_pd_profile", %request_id, phase = "prefill_http",
                    elapsed_ms = prefill_start.elapsed().as_secs_f64() * 1000.0,
                    response_bytes = prefill_bytes.len());
            }

            if !prefill_status.is_success() {
                if prefill_status == StatusCode::CONFLICT || prefill_status.is_server_error() {
                    self.engine_info.remove(&prefill_base_url);
                }
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                return Err(PDRouterError::NetworkError {
                    message: format!(
                        "Prefill server {} returned {}: {}",
                        prefill_url,
                        prefill_status,
                        String::from_utf8_lossy(&prefill_bytes)
                    ),
                });
            }

            let prefill_response_json: Value =
                serde_json::from_slice(&prefill_bytes).map_err(|e| {
                    RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                    PDRouterError::NetworkError {
                        message: format!("Failed to parse prefill response as JSON: {e}"),
                    }
                })?;

            let handoff = prefill_response_json
                .get("pd_handoff")
                .filter(|value| !value.is_null())
                .cloned();
            let session_id = handoff
                .as_ref()
                .and_then(|value| value["session_id"].as_i64())
                .or_else(|| Self::extract_session_id(&prefill_response_json))
                .ok_or_else(|| PDRouterError::NetworkError {
                    message: "Prefill response has no session identity".to_string(),
                })?;
            let cache_guard = PrefillCacheGuard::new(
                self.http_client.clone(),
                prefill_base_url.clone(),
                session_id,
                handoff,
            );
            if let Some(handoff) = cache_guard.handoff.as_ref() {
                if handoff["engine_epoch"].as_str() != Some(connection.prefill_epoch.as_str()) {
                    self.engine_info.remove(&prefill_base_url);
                    let refreshed = self
                        .ensure_p2p_connection(&prefill_base_url, &decode_base_url)
                        .await
                        .map_err(|message| PDRouterError::NetworkError { message })?;
                    if handoff["engine_epoch"].as_str() != Some(refreshed.prefill_epoch.as_str()) {
                        return Err(PDRouterError::NetworkError {
                            message: "Prefill incarnation changed after publishing this handoff"
                                .into(),
                        });
                    }
                }
            }
            let mut migration_request = self
                .build_migration_request(&prefill_base_url, &prefill_response_json)
                .map_err(|message| {
                    RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                    PDRouterError::NetworkError { message }
                })?;
            if Self::can_reuse_prompt_tokens(&original_request, path) {
                let ids = prefill_response_json
                    .get("prompt_token_ids")
                    .filter(|v| v.as_array().is_some_and(|ids| !ids.is_empty()))
                    .ok_or_else(|| PDRouterError::NetworkError {
                        message: "Prefill response is missing its expanded prompt_token_ids"
                            .to_string(),
                    })?;
                migration_request["prompt_token_ids"] = ids.clone();
                if let Some(prompt) = prefill_response_json.get("prompt_text") {
                    migration_request["prompt_text"] = prompt.clone();
                }
            }

            (prefill_base_url, migration_request, Some(cache_guard))
        };

        // Stage 2: Decode
        let decode_start = Instant::now();
        let decode_request =
            Self::prepare_decode_request(original_request.clone(), migration_request);

        debug!("LMD Stage 2 - Decode: {}", decode_url);

        let mut decode_request_builder = self
            .pd_router
            .client
            .post(&decode_url)
            .header("Content-Type", "application/json")
            .header(
                "Authorization",
                format!(
                    "Bearer {}",
                    std::env::var("OPENAI_API_KEY").unwrap_or_default()
                ),
            )
            .header("X-Request-Id", &request_id);
        decode_request_builder =
            dp_utils::add_dp_rank_header(decode_request_builder, decode_dp_rank);

        let decode_response = match otel_http::send_client_request(
            decode_request_builder.json(&decode_request),
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &decode_url,
                route: Some(path),
                request_phase: Some("decode"),
            },
        )
        .await
        {
            Ok(resp) => resp,
            Err(e) => {
                if e.is_connect() {
                    // An HTTP connection failure warrants rediscovery, not tearing
                    // down the ZMQ channel used by unrelated transfers.
                    self.engine_info.remove(&decode_base_url);
                }
                let full_error = error_chain(&e);
                let duration = start_time.elapsed();
                RouterMetrics::record_pd_decode_error(&decode_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, duration);
                RouterMetrics::record_pd_prefill_request(&prefill_base_url);
                return Err(PDRouterError::NetworkError {
                    message: format!("Decode request failed to {}: {}", decode_url, full_error),
                });
            }
        };

        let status = decode_response.status();
        if profile_phases {
            // Streaming headers can precede the first output token. The backend's
            // http_first_token record supplies that separate completion boundary.
            info!(target: "vllm_router_rs::lmdeploy_pd_profile", %request_id, phase = "decode_headers",
                elapsed_ms = decode_start.elapsed().as_secs_f64() * 1000.0,
                total_ms = start_time.elapsed().as_secs_f64() * 1000.0, %status);
        }

        if status == StatusCode::CONFLICT || status.is_server_error() {
            // Rediscover on the next request. Only an epoch change rebuilds P2P.
            self.engine_info.remove(&decode_base_url);
        }

        let duration = start_time.elapsed();
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, duration);
        RouterMetrics::record_pd_prefill_request(&prefill_base_url);
        RouterMetrics::record_pd_decode_request(&decode_base_url);

        if !status.is_success() {
            RouterMetrics::record_pd_decode_error(&decode_base_url);
            cache_guard.take();
        }

        // Determine streaming vs full body (no logprobs merge for lmdeploy v1)
        let is_streaming = original_request
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if is_streaming {
            let mut response_builder = axum::http::Response::builder().status(status);
            let mut decode_headers =
                header_utils::preserve_response_headers(decode_response.headers());
            decode_headers.remove(axum::http::header::CONTENT_LENGTH);
            for (name, value) in decode_headers.iter() {
                response_builder = response_builder.header(name, value);
            }
            let body = Body::from_stream(TrackedBodyStream {
                inner: Box::pin(decode_response.bytes_stream()),
                guard: Some((decode_load, cache_guard)),
            });
            response_builder
                .body(body)
                .map_err(|e| PDRouterError::NetworkError {
                    message: format!("Failed to build streaming response: {}", e),
                })
        } else {
            let decode_headers = decode_response.headers().clone();
            let body = decode_response
                .bytes()
                .await
                .map_err(|e| PDRouterError::NetworkError {
                    message: format!("Failed to read decode response: {}", e),
                })?;
            drop(cache_guard);
            let mut response_builder = axum::http::Response::builder().status(status);
            for (name, value) in decode_headers.iter() {
                response_builder = response_builder.header(name, value);
            }
            response_builder
                .body(axum::body::Body::from(body))
                .map_err(|e| PDRouterError::NetworkError {
                    message: format!("Failed to build response: {}", e),
                })
        }
    }

    /// Process lmdeploy request: select PD pair via policy, then run two-stage
    async fn process_lmd_request(
        &self,
        headers: Option<&HeaderMap>,
        request_json: Value,
        path: &str,
        _model_id: Option<&str>,
    ) -> Response {
        let prefill_workers = self.pd_router.worker_registry.get_prefill_workers();
        let decode_workers = self.pd_router.worker_registry.get_decode_workers();

        if (!self.dummy_prefill && prefill_workers.is_empty()) || decode_workers.is_empty() {
            RouterMetrics::record_pd_error("server_selection");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "No workers available: {} prefill, {} decode",
                    prefill_workers.len(),
                    decode_workers.len()
                ),
            )
                .into_response();
        }

        let request_text = serde_json::to_string(&request_json).ok();
        let request_str = request_text.as_deref();
        let request_headers: Option<HashMap<String, String>> = headers.map(|h| {
            h.iter()
                .filter_map(|(name, value)| {
                    value
                        .to_str()
                        .ok()
                        .map(|v| (name.as_str().to_lowercase(), v.to_string()))
                })
                .collect()
        });

        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();

        let prefill_load = if self.dummy_prefill {
            None
        } else {
            let prefill_idx = match prefill_policy.select_worker_with_headers(
                &prefill_workers,
                request_str,
                request_headers.as_ref(),
            ) {
                Some(idx) => idx,
                None => {
                    RouterMetrics::record_pd_error("server_selection");
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "Prefill policy failed to select a worker".to_string(),
                    )
                        .into_response();
                }
            };
            Some(RunningLoadGuard::new(
                prefill_workers[prefill_idx].clone(),
                prefill_policy.starts_running_load(),
            ))
        };

        let decode_idx = match decode_policy.select_worker_with_headers(
            &decode_workers,
            request_str,
            request_headers.as_ref(),
        ) {
            Some(idx) => idx,
            None => {
                RouterMetrics::record_pd_error("server_selection");
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Decode policy failed to select a worker".to_string(),
                )
                    .into_response();
            }
        };

        // Reserve D before P starts so concurrent arrivals see its future work.
        let decode_load = RunningLoadGuard::new(
            decode_workers[decode_idx].clone(),
            decode_policy.starts_running_load(),
        );

        if let Some(load) = prefill_load.as_ref() {
            info!(
                "LMD routing: prefill={} [policy:{}], decode={} [policy:{}]",
                load.worker.url(),
                prefill_policy.name(),
                decode_load.worker.url(),
                decode_policy.name()
            );
        } else {
            info!(
                "LMD routing: dummy prefill, decode={} [policy:{}]",
                decode_load.worker.url(),
                decode_policy.name()
            );
        }

        match self
            .process_lmd_two_stage_request(
                request_json,
                prefill_load,
                decode_load,
                path,
                headers,
            )
            .await
        {
            Ok(response) => response,
            Err(e) => {
                error!("LMD two-stage processing failed: {}", e);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Request processing failed: {}", e),
                )
                    .into_response()
            }
        }
    }

    pub async fn add_prefill_server(&self, url: String) -> Result<String, PDRouterError> {
        self.pd_router.add_prefill_server(url, None).await
    }

    pub async fn add_decode_server(&self, url: String) -> Result<String, PDRouterError> {
        self.pd_router.add_decode_server(url).await
    }

    pub fn register_prefill_server_unchecked(&self, url: String) -> Result<String, PDRouterError> {
        self.pd_router.register_prefill_server_unchecked(url, None)
    }

    pub fn register_decode_server_unchecked(&self, url: String) -> Result<String, PDRouterError> {
        self.pd_router.register_decode_server_unchecked(url)
    }

    pub async fn remove_prefill_server(&self, url: &str) -> Result<String, PDRouterError> {
        self.invalidate_worker_connections_and_drop(url).await;
        self.pd_router.remove_prefill_server(url).await
    }

    pub async fn remove_decode_server(&self, url: &str) -> Result<String, PDRouterError> {
        self.invalidate_worker_connections_and_drop(url).await;
        self.pd_router.remove_decode_server(url).await
    }
}

#[async_trait]
impl RouterTrait for LMDeployPDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health(&self, req: Request<Body>) -> Response {
        self.pd_router.health(req).await
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // lmdeploy has no /health_generate endpoint
        (
            StatusCode::NOT_IMPLEMENTED,
            "health_generate not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        // lmdeploy has no /get_server_info endpoint
        (
            StatusCode::NOT_IMPLEMENTED,
            "get_server_info not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        self.pd_router.get_models(req).await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.pd_router.get_model_info(req).await
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "LMDeploy /generate does not expose the cache migration fields required for PD",
        )
            .into_response()
    }

    async fn route_inference_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::InferenceGenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // lmdeploy has no /inference/v1/generate endpoint
        (
            StatusCode::NOT_IMPLEMENTED,
            "inference/v1/generate not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Serialization error: {}", e),
                )
                    .into_response()
            }
        };
        self.process_lmd_request(headers, request_json, "/v1/chat/completions", model_id)
            .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::spec::CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let request_json = match serde_json::to_value(body) {
            Ok(json) => json,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Serialization error: {}", e),
                )
                    .into_response()
            }
        };
        self.process_lmd_request(headers, request_json, "/v1/completions", model_id)
            .await
    }

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "LMDeploy /v1/responses does not expose the cache migration fields required for PD",
        )
            .into_response()
    }

    async fn get_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses retrieve not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn cancel_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses cancel not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::EmbeddingRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Embeddings not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn route_rerank(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::RerankRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Rerank not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn flush_cache(&self) -> Response {
        // lmdeploy has POST /terminate but requires --allow-terminate-by-client
        (
            StatusCode::NOT_IMPLEMENTED,
            "flush_cache not supported for lmdeploy PD router",
        )
            .into_response()
    }

    async fn get_worker_loads(&self) -> Response {
        self.pd_router.get_worker_loads().await
    }

    fn router_type(&self) -> &'static str {
        "lmdeploy-pd"
    }

    fn is_pd_mode(&self) -> bool {
        true
    }

    fn readiness(&self) -> Response {
        self.pd_router.readiness()
    }

    async fn route_transparent(
        &self,
        headers: Option<&HeaderMap>,
        path: &str,
        method: &Method,
        body: serde_json::Value,
    ) -> Response {
        if *method == Method::GET && path == "/metrics" {
            let worker_url = self.metrics_prefill_url.clone().or_else(|| {
                // Discovery-only deployments have no configured order; choose a stable URL.
                self.pd_router
                    .worker_registry
                    .get_prefill_workers()
                    .iter()
                    .map(|worker| worker.url().to_string())
                    .min()
            });
            let Some(worker_url) = worker_url else {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "No prefill servers available",
                )
                    .into_response();
            };
            let headers = headers.map(|headers| {
                ["authorization", "accept"]
                    .iter()
                    .filter_map(|name| {
                        headers
                            .get(*name)?
                            .to_str()
                            .ok()
                            .map(|value| (name.to_string(), value.to_string()))
                    })
                    .collect()
            });
            return self
                .pd_router
                .proxy_to_worker(worker_url, "metrics", headers)
                .await;
        }
        if *method != Method::POST {
            return (
                StatusCode::METHOD_NOT_ALLOWED,
                "Only POST requests are supported for transparent proxy",
            )
                .into_response();
        }
        if !matches!(path, "/v1/chat/completions" | "/v1/completions") {
            return (
                StatusCode::NOT_IMPLEMENTED,
                format!("Endpoint {path} is not supported by the LMDeploy PD protocol"),
            )
                .into_response();
        }
        self.process_lmd_request(headers, body, path, None).await
    }
}

#[async_trait]
impl WorkerManagement for LMDeployPDRouter {
    async fn add_worker(&self, worker_url: &str) -> Result<String, String> {
        self.pd_router.add_worker(worker_url).await
    }

    fn remove_worker(&self, worker_url: &str) {
        self.invalidate_worker_connections(worker_url);
        self.pd_router.remove_worker(worker_url);
    }

    fn get_worker_urls(&self) -> Vec<String> {
        self.pd_router.get_worker_urls()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct PeerState {
        epoch: std::sync::RwLock<String>,
        controls: std::sync::RwLock<HashMap<String, String>>,
        infos: std::sync::atomic::AtomicUsize,
        initializes: std::sync::atomic::AtomicUsize,
        connects: std::sync::atomic::AtomicUsize,
        drops: std::sync::atomic::AtomicUsize,
        revokes: std::sync::atomic::AtomicUsize,
        decode_status: std::sync::atomic::AtomicU16,
        block_info: std::sync::atomic::AtomicBool,
        info_started: tokio::sync::Notify,
        info_resume: tokio::sync::Notify,
        block_request: std::sync::atomic::AtomicBool,
        request_started: tokio::sync::Notify,
        request_resume: tokio::sync::Notify,
    }

    async fn peer_server() -> (String, Arc<PeerState>, tokio::task::JoinHandle<()>) {
        use axum::{
            extract::State,
            routing::{get, post},
            Json, Router,
        };
        use std::sync::atomic::Ordering::SeqCst;
        let state = Arc::new(PeerState::default());
        *state.epoch.write().unwrap() = Uuid::new_v4().to_string();
        state.decode_status.store(200, SeqCst);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/distserve/engine_info", get(|State(s): State<Arc<PeerState>>| async move {
                s.infos.fetch_add(1, SeqCst);
                if s.block_info.load(SeqCst) {
                    s.info_started.notify_one();
                    s.info_resume.notified().await;
                }
                Json(json!({"tp_size":1,"protocol_version":2,"engine_epoch":*s.epoch.read().unwrap(), "control_peers":*s.controls.read().unwrap()}))
            }))
            .route("/distserve/p2p_initialize", post(|State(s): State<Arc<PeerState>>, Json(body): Json<Value>| async move {
                s.initializes.fetch_add(1, SeqCst);
                s.controls.write().unwrap().insert(body["remote_engine_id"].as_str().unwrap().into(),
                    body["remote_engine_config"]["engine_epoch"].as_str().unwrap().into());
                Json(json!({"status":1,"engine_endpoint_info":{"zmq_address":"tcp://peer:1"},
                            "kvtransfer_endpoint_info":[]}))
            }))
            .route("/distserve/p2p_connect", post(|State(s): State<Arc<PeerState>>| async move {
                s.connects.fetch_add(1, SeqCst);
                Json(json!({"status":1}))
            }))
            .route("/distserve/p2p_drop_connect", post(|State(s): State<Arc<PeerState>>, Json(body): Json<Value>| async move {
                assert!(body["engine_epoch"].is_string() && body["remote_engine_epoch"].is_string());
                s.drops.fetch_add(1, SeqCst);
                Json(json!({"success":true}))
            }))
            .route("/distserve/pd_control", post(|State(s): State<Arc<PeerState>>| async move {
                s.revokes.fetch_add(1, SeqCst);
                Json(json!({"status":"SUCCESS"}))
            }))
            .route("/v1/chat/completions", post(|State(s): State<Arc<PeerState>>, Json(body): Json<Value>| async move {
                if s.block_request.load(SeqCst) {
                    s.request_started.notify_one();
                    s.request_resume.notified().await;
                }
                if body["pd_prefill"] == true {
                    Json(json!({"prompt_token_ids":[1,2],"pd_handoff":{
                        "version":4,"transfer_id":Uuid::new_v4().to_string(),"session_id":1,
                        "engine_epoch":*s.epoch.read().unwrap()}})).into_response()
                } else {
                    (StatusCode::from_u16(s.decode_status.load(SeqCst)).unwrap(), Json(json!({"result":"ok"}))).into_response()
                }
            })).with_state(state.clone());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, state, task)
    }

    #[tokio::test]
    async fn sticky_pd_reservations_follow_both_phases_and_all_exit_paths() {
        use crate::{config::RouterConfig, policies::StickyLeastLoadedPolicy, server::AppContext};
        use axum::body::to_bytes;
        use std::sync::atomic::Ordering::SeqCst;

        let (p, ps, pt) = peer_server().await;
        let (d, ds, dt) = peer_server().await;
        let ctx = Arc::new(
            AppContext::new(
                RouterConfig::default(),
                reqwest::Client::new(),
                10,
                None,
                vec![],
            )
            .unwrap(),
        );
        ctx.policy_registry
            .set_prefill_policy(Arc::new(StickyLeastLoadedPolicy::new()));
        ctx.policy_registry
            .set_decode_policy(Arc::new(StickyLeastLoadedPolicy::new()));
        let router = Arc::new(
            LMDeployPDRouter::new(
                vec![p],
                vec![d],
                LMDeployMigrationProtocol::Rdma,
                None,
                false,
                &ctx,
            )
            .await
            .unwrap(),
        );
        let pw = ctx.worker_registry.get_prefill_workers()[0].clone();
        let dw = ctx.worker_registry.get_decode_workers()[0].clone();
        let request = json!({"messages":[{"role":"user","content":"hi"}], "stream":true,
                             "session_id":"conversation"});

        // Both pools are reserved while P is running. Cancelling before handoff releases both.
        ps.block_request.store(true, SeqCst);
        let task = tokio::spawn({
            let router = router.clone();
            let request = request.clone();
            async move {
                router
                    .process_lmd_request(None, request, "/v1/chat/completions", None)
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), ps.request_started.notified())
            .await
            .unwrap();
        assert_eq!((pw.load(), dw.load()), (1, 1));
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!((pw.load(), dw.load()), (0, 0));
        ps.block_request.store(false, SeqCst);
        ps.request_resume.notify_one();

        // Successful streams, error bodies, early disconnects, and full JSON responses.
        for (stream, status, consume) in [
            (true, 200, true),
            (true, 200, false),
            (true, 500, true),
            (false, 200, true),
        ] {
            ds.decode_status.store(status, SeqCst);
            let mut request = request.clone();
            request["stream"] = json!(stream);
            let response = router
                .process_lmd_request(None, request, "/v1/chat/completions", None)
                .await;
            assert_eq!(response.status().as_u16(), status);
            assert_eq!((pw.load(), dw.load()), (0, usize::from(stream)));
            if consume {
                to_bytes(response.into_body(), 1024).await.unwrap();
            } else {
                drop(response);
            }
            assert_eq!((pw.load(), dw.load()), (0, 0));
        }

        // A failed D selection must roll back the already-reserved P.
        dw.set_healthy(false);
        let response = router
            .process_lmd_request(None, request, "/v1/chat/completions", None)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!((pw.load(), dw.load()), (0, 0));
        for policy in [
            ctx.policy_registry.get_prefill_policy(),
            ctx.policy_registry.get_decode_policy(),
        ] {
            assert_eq!(
                policy
                    .as_any()
                    .downcast_ref::<StickyLeastLoadedPolicy>()
                    .unwrap()
                    .session_count(),
                1
            );
        }
        pt.abort();
        dt.abort();
    }

    #[tokio::test]
    async fn hot_connections_skip_discovery_and_refresh_rebuilds_only_new_epochs() {
        use crate::{config::RouterConfig, server::AppContext};
        use std::sync::atomic::Ordering::SeqCst;
        let (p, ps, pt) = peer_server().await;
        let (d, ds, dt) = peer_server().await;
        let ctx = Arc::new(
            AppContext::new(
                RouterConfig::default(),
                reqwest::Client::new(),
                10,
                None,
                vec![],
            )
            .unwrap(),
        );
        let router = LMDeployPDRouter::new(
            vec![p.clone()],
            vec![d.clone()],
            LMDeployMigrationProtocol::Rdma,
            None,
            false,
            &ctx,
        )
        .await
        .unwrap();
        let results =
            futures_util::future::join_all((0..20).map(|_| router.ensure_p2p_connection(&p, &d)))
                .await;
        assert!(results.iter().all(Result::is_ok));
        for peer in [&ps, &ds] {
            assert_eq!(peer.infos.load(SeqCst), 1);
            assert_eq!(peer.initializes.load(SeqCst), 1);
            assert_eq!(peer.connects.load(SeqCst), 1);
        }
        // A slow periodic query cannot put a hot request back on the HTTP critical path.
        ds.block_info.store(true, SeqCst);
        let cell = router.engine_info.get(&d).unwrap().clone();
        let refresh = tokio::spawn(LMDeployPDRouter::refresh_engine_info(
            router.http_client.clone(),
            router.engine_info.clone(),
            router.p2p_pool.clone(),
            d.clone(),
            cell,
        ));
        ds.info_started.notified().await;
        tokio::time::timeout(Duration::from_secs(1), router.ensure_p2p_connection(&p, &d))
            .await
            .unwrap()
            .unwrap();
        *ds.epoch.write().unwrap() = "restarted".into();
        ds.block_info.store(false, SeqCst);
        ds.info_resume.notify_one();
        refresh.await.unwrap();
        assert!(router.p2p_pool.is_empty());
        let key = router.ensure_p2p_connection(&p, &d).await.unwrap();
        assert_eq!(key.decode_epoch, "restarted");
        assert_eq!(ps.infos.load(SeqCst), 1);
        assert_eq!(ds.infos.load(SeqCst), 2);
        assert_eq!(ps.initializes.load(SeqCst), 2);
        assert_eq!(ds.initializes.load(SeqCst), 2);
        assert_eq!(ps.drops.load(SeqCst) + ds.drops.load(SeqCst), 0);
        ds.controls.write().unwrap().remove(&p);
        let cell = router.engine_info.get(&d).unwrap().clone();
        LMDeployPDRouter::refresh_engine_info(
            router.http_client.clone(),
            router.engine_info.clone(),
            router.p2p_pool.clone(),
            d.clone(),
            cell,
        )
        .await;
        assert!(router.p2p_pool.is_empty());
        router.ensure_p2p_connection(&p, &d).await.unwrap();
        assert_eq!(ds.initializes.load(SeqCst), 3);
        pt.abort();
        dt.abort();
    }

    #[tokio::test]
    async fn request_errors_preserve_shared_connection_and_handoff_detects_restart() {
        use crate::{config::RouterConfig, server::AppContext};
        use std::sync::atomic::Ordering::SeqCst;
        let (p, ps, pt) = peer_server().await;
        let (d, ds, dt) = peer_server().await;
        let ctx = Arc::new(
            AppContext::new(
                RouterConfig::default(),
                reqwest::Client::new(),
                10,
                None,
                vec![],
            )
            .unwrap(),
        );
        let router = LMDeployPDRouter::new(
            vec![p.clone()],
            vec![d.clone()],
            LMDeployMigrationProtocol::Rdma,
            None,
            false,
            &ctx,
        )
        .await
        .unwrap();
        let pw = ctx.worker_registry.get_prefill_workers()[0].clone();
        let dw = ctx.worker_registry.get_decode_workers()[0].clone();
        for status in [200, 400, 429, 500, 200] {
            ds.decode_status.store(status, SeqCst);
            let response = router
                .process_lmd_two_stage_request(
                    json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":2}),
                    Some(RunningLoadGuard::new(pw.clone(), false)),
                    RunningLoadGuard::new(dw.clone(), false),
                    "/v1/chat/completions",
                    None,
                )
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), status);
        }
        for peer in [&ps, &ds] {
            assert_eq!(peer.initializes.load(SeqCst), 1);
            assert_eq!(peer.drops.load(SeqCst), 0);
        }
        // A P restart between metadata checks is also visible in the actual handoff.
        *ps.epoch.write().unwrap() = "new-prefill".into();
        router
            .process_lmd_two_stage_request(
                json!({"messages":[{"role":"user","content":"hi"}]}),
                Some(RunningLoadGuard::new(pw, false)),
                RunningLoadGuard::new(dw, false),
                "/v1/chat/completions",
                None,
            )
            .await
            .unwrap();
        assert_eq!(ps.initializes.load(SeqCst), 2);
        assert_eq!(ds.initializes.load(SeqCst), 2);
        tokio::time::timeout(Duration::from_secs(1), async {
            while ps.revokes.load(SeqCst) < 6 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(ps.drops.load(SeqCst) + ds.drops.load(SeqCst), 0);
        pt.abort();
        dt.abort();
    }

    #[tokio::test]
    async fn metrics_stays_on_first_configured_prefill() {
        use crate::{config::RouterConfig, server::AppContext};
        use axum::{body::to_bytes, routing::get, Router};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/metrics",
                get(|headers: HeaderMap| async move {
                    assert_eq!(headers["authorization"], "Bearer test");
                    (
                        [("content-type", "text/plain; version=0.0.4")],
                        "pd_hits 17\n",
                    )
                }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = RouterConfig::default();
        let ctx =
            Arc::new(AppContext::new(config, reqwest::Client::new(), 10, None, vec![]).unwrap());
        let router = LMDeployPDRouter::new(
            vec![url.clone()],
            vec![],
            LMDeployMigrationProtocol::Rdma,
            None,
            false,
            &ctx,
        )
        .await
        .unwrap();
        // Register more peers after construction: registry ordering must not choose the target.
        for (peer, kind) in [
            (
                "http://127.0.0.1:1",
                crate::core::WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ),
            ("http://127.0.0.1:2", crate::core::WorkerType::Decode),
        ] {
            ctx.worker_registry
                .register(Arc::new(crate::core::BasicWorker::new(peer.into(), kind)));
        }
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test".parse().unwrap());
        for _ in 0..3 {
            let response = router
                .route_transparent(Some(&headers), "/metrics", &Method::GET, Value::Null)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()["content-type"],
                "text/plain; version=0.0.4"
            );
            assert_eq!(
                to_bytes(response.into_body(), 1024).await.unwrap(),
                "pd_hits 17\n"
            );
        }
        assert_eq!(
            router
                .route_transparent(None, "/v1/chat/completions", &Method::GET, Value::Null)
                .await
                .status(),
            StatusCode::METHOD_NOT_ALLOWED
        );
        server.abort();
    }

    #[test]
    fn test_prepare_prefill_request_preserves_max_tokens() {
        let request = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 512,
            "stream": true
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["max_tokens"], 512);
        assert_eq!(result["stream"], false);
        assert_eq!(result["with_cache"], true);
        assert_eq!(result["preserve_cache"], true);
        assert_eq!(result["pd_prefill"], true);
        assert_eq!(result["return_token_ids"], true);
    }

    #[test]
    fn prompt_token_reuse_accepts_processed_multimodal_prompts() {
        for request in [
            json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
            json!({"messages": [], "image_data": "image"}),
            json!({"messages": [], "input_ids": [1, 2]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "return_prompt_text": true}),
            json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"return_prompt_text": true}}),
        ] {
            let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
            assert_eq!(result["return_token_ids"], true);
        }
        let request =
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]});
        assert!(LMDeployPDRouter::can_reuse_prompt_tokens(
            &request,
            "/v1/chat/completions"
        ));
        assert!(!LMDeployPDRouter::can_reuse_prompt_tokens(
            &request,
            "/generate"
        ));
    }

    #[test]
    fn decode_retains_original_media_for_deferred_recompute() {
        let request = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "color?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,pixels"}}]},
                {"role": "assistant", "content": "red"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "blue.png"}}]}
            ],
            "input_ids": [1], "image_data": "pixels", "mm_processor_kwargs": {"image": {}},
            "tools": [{"type": "function"}], "temperature": 0.7, "seed": 42,
            "stream": true, "return_token_ids": false, "return_prompt_text": true,
            "migration_request": {"untrusted": true},
            "extra_body": {"image_data": "pixels", "return_token_ids": false}
        });
        let migration = json!({"prompt_token_ids": [1, 2, 2, 3], "prompt_text": "rendered",
                              "handoff": {"version": 4, "multimodal_spans": [[1, 3, "image", "hash"]]}});
        let result = LMDeployPDRouter::prepare_decode_request(request.clone(), migration.clone());
        assert_eq!(result["migration_request"], migration);
        assert_eq!(result["messages"], request["messages"]);
        for key in ["input_ids", "image_data", "mm_processor_kwargs"] {
            assert_eq!(result[key], request[key]);
        }
        assert_eq!(result["extra_body"], request["extra_body"]);
        for key in [
            "tools",
            "temperature",
            "seed",
            "stream",
            "return_token_ids",
            "return_prompt_text",
        ] {
            assert_eq!(result[key], request[key]);
        }
        let dummy = LMDeployPDRouter::prepare_decode_request(
            request.clone(),
            json!({"is_dummy_prefill": true}),
        );
        assert_eq!(dummy["messages"], request["messages"]);
    }

    #[test]
    fn test_prepare_prefill_request_preserves_max_completion_tokens() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "max_completion_tokens": 256
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["max_tokens"], 512);
        assert_eq!(result["max_completion_tokens"], 256);
    }

    #[test]
    fn test_prepare_prefill_request_preserves_min_new_tokens() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "min_new_tokens": 100
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["min_new_tokens"], 100);
    }

    #[test]
    fn test_prepare_prefill_request_removes_stream_options() {
        let request = json!({
            "model": "test",
            "max_tokens": 512,
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["stream"], false);
        assert!(result.get("stream_options").is_none());
    }

    #[test]
    fn test_protocol_config_serialization() {
        assert_eq!(
            serde_json::to_value(LMDeployMigrationProtocol::Rdma).unwrap(),
            serde_json::json!("rdma")
        );
        assert_eq!(
            serde_json::to_value(LMDeployMigrationProtocol::Nvlink).unwrap(),
            serde_json::json!("nvlink")
        );
    }

    #[test]
    fn test_migration_protocol_default_is_rdma() {
        assert_eq!(
            LMDeployMigrationProtocol::default(),
            LMDeployMigrationProtocol::Rdma
        );
    }

    #[test]
    fn test_full_prefill_handoff_is_forwarded_unchanged() {
        let handoff = json!({
            "version": 4, "engine_epoch": "p-incarnation", "transfer_id": "export",
            "session_id": 42, "block_ids": [], "state_ids": [7, 8],
            "valid_token_count": 64, "auxiliary_id": 9,
            "first_token_id": 123, "draft_token_ids": [456, 789],
            "random_seed": 42, "random_offset": 65
        });
        let response = json!({"id": "chatcmpl-request", "pd_handoff": handoff});
        let request =
            LMDeployPDRouter::build_migration_request_static("http://p:8000", &response, 2, false)
                .unwrap();
        assert_eq!(request["handoff"], handoff);
        assert_eq!(request["remote_session_id"], 42);
        assert!(request.get("remote_token_id").is_none());
        for response in [
            json!({"id": 42, "cache_block_ids": [1], "remote_token_ids": [10]}),
            json!({"pd_handoff": {"version": 1}}),
        ] {
            assert!(LMDeployPDRouter::build_migration_request_static(
                "http://p:8000",
                &response,
                2,
                false
            )
            .is_err());
        }
    }

    #[test]
    fn test_connection_identity_changes_on_worker_restart() {
        let old = ConnectionKey {
            prefill: "p".into(),
            decode: "d".into(),
            prefill_epoch: "p1".into(),
            decode_epoch: "d1".into(),
        };
        let restarted = ConnectionKey {
            decode_epoch: "d2".into(),
            ..old.clone()
        };
        assert_ne!(old, restarted);
    }

    #[test]
    fn test_build_dummy_migration_request_skips_prefill_metadata() {
        let request =
            LMDeployPDRouter::build_migration_request_static("unused", &json!({}), 2, true)
                .unwrap();
        assert_eq!(request["protocol"], 2);
        assert_eq!(request["remote_engine_id"], "dummy:dummy");
        assert_eq!(request["remote_session_id"], 0);
        assert_eq!(request["remote_block_ids"], json!([]));
        assert_eq!(request["is_dummy_prefill"], true);
    }

    #[test]
    fn test_engine_info_nested_json_is_decoded() {
        let value = Value::String(r#"{"tp_size":8,"dp_size":1}"#.to_string());
        let decoded = LMDeployPDRouter::parse_engine_info_value(value).unwrap();
        assert_eq!(decoded["tp_size"], 8);
        assert_eq!(decoded["dp_size"], 1);
    }

    #[test]
    fn test_connection_response_requires_success_and_endpoints() {
        let response = json!({
            "status": 1,
            "engine_endpoint_info": {"zmq_address": "tcp://host:1234"},
            "kvtransfer_endpoint_info": [],
        });
        assert!(LMDeployPDRouter::validate_connection_response(&response, true).is_ok());
        assert!(
            LMDeployPDRouter::validate_connection_response(&json!({"status": 2}), false).is_err()
        );
    }

    #[test]
    fn test_prepare_prefill_request_sets_with_cache_and_preserve_cache() {
        let request = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 512,
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["with_cache"], true);
        assert_eq!(result["preserve_cache"], true);
        assert_eq!(result["pd_prefill"], true);
        assert_eq!(result["max_tokens"], 512);
        assert_eq!(result["stream"], false);
    }

    #[test]
    fn test_prepare_prefill_request_preserves_token_io_fields() {
        let request = json!({
            "model": "test-model",
            "messages": [],
            "input_ids": [151644, 8948, 198],
            "return_token_ids": true,
            "do_preprocess": false,
            "max_tokens": 32,
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/v1/chat/completions");
        assert_eq!(result["input_ids"], json!([151644, 8948, 198]));
        assert_eq!(result["return_token_ids"], true);
        assert_eq!(result["do_preprocess"], false);
        assert_eq!(result["max_tokens"], 32);
    }

    #[test]
    fn test_prepare_prefill_request_handles_generate_path() {
        let request = json!({
            "model": "test-model",
            "prompt": "hello",
            "max_tokens": 256,
            "stream": true,
        });
        let result = LMDeployPDRouter::prepare_prefill_request(request, "/generate");
        assert_eq!(result["max_tokens"], 256);
        assert_eq!(result["stream"], false);
        assert_eq!(result["with_cache"], true);
        assert_eq!(result["preserve_cache"], true);
        assert_eq!(result["pd_prefill"], true);
    }
}
