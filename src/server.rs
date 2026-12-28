use crate::{
    config::{HistoryBackend, RouterConfig, TraceConfig},
    core::{Worker, WorkerRegistry, WorkerType},
    data_connector::{MemoryResponseStorage, NoOpResponseStorage, SharedResponseStorage},
    logging::{self, LoggingConfig},
    metrics::{self, PrometheusConfig},
    middleware::{self, QueuedRequest, TokenBucket},
    policies::{CacheAwarePolicy, LoadBalancingPolicy, PolicyRegistry, RequestHeaders, WorkerTokenInputs},
    protocols::{
        anthropic::{anthropic_error_body, MessagesRequest},
        spec::{
            ChatCompletionRequest, CompletionRequest, EmbeddingRequest, GenerateRequest,
            InferenceGenerateRequest, RerankRequest, V1RerankReqInput,
        },
        worker_spec::{WorkerApiResponse, WorkerConfigRequest, WorkerErrorResponse},
    },
    routers::{
        http::dp_utils,
        router_manager::{RouterId, RouterManager},
        RouterFactory, RouterTrait, WorkerResponse,
    },
    service_discovery::{start_service_discovery, ServiceDiscoveryConfig},
};
use axum::{
    extract::{DefaultBodyLimit, FromRequest, Path, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    serve,
    serve::{Listener, ListenerExt},
    Json, Router,
};
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::atomic::{AtomicBool, Ordering},
    sync::Arc,
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpSocket, TcpStream},
    signal, spawn,
    sync::RwLock,
};
use tracing::{error, info, warn, Level};

#[derive(Clone)]
pub struct AppContext {
    pub client: Client,
    pub router_config: RouterConfig,
    pub rate_limiter: Arc<TokenBucket>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub router_manager: Option<Arc<RouterManager>>,
    pub response_storage: SharedResponseStorage,
    pub api_key_cache: Arc<RwLock<HashMap<String, bool>>>,
    pub api_key_validation_urls: Arc<Vec<String>>,
}

impl AppContext {
    pub fn new(
        router_config: RouterConfig,
        client: Client,
        max_concurrent_requests: usize,
        rate_limit_tokens_per_second: Option<usize>,
        api_key_validation_urls: Vec<String>,
    ) -> Result<Self, String> {
        if let crate::config::PolicyConfig::KvAware {
            static_kv_event_sources,
            ..
        } = &router_config.policy
        {
            for (worker, source) in static_kv_event_sources.iter() {
                source.validate(worker).map_err(|error| error.to_string())?;
            }
        }
        if router_config.kv_aware_completion_history {
            if let Err(reason) = router_config.regular_history_support() {
                warn!(reason, "Completion history disabled");
            }
        }
        let rate_limit_tokens = rate_limit_tokens_per_second.unwrap_or(max_concurrent_requests);
        let rate_limiter = Arc::new(TokenBucket::new(max_concurrent_requests, rate_limit_tokens));

        let worker_registry = Arc::new(WorkerRegistry::with_metric_label(
            router_config
                .metrics
                .as_ref()
                .map(|m| m.worker_metric_label)
                .unwrap_or_default(),
        ));
        let policy_registry = PolicyRegistry::new_with_affinity_ttl(
            router_config.policy.clone(),
            router_config
                .kv_aware_session_affinity_ttl_secs
                .map(std::time::Duration::from_secs),
        );
        let policy_registry = Arc::new(match router_config.session_affinity {
            crate::config::SessionAffinityMode::Hard if router_config.mode.is_pd_mode() => {
                warn!("session affinity is not used by the P/D router yet");
                policy_registry
            }
            crate::config::SessionAffinityMode::Hard
                if matches!(
                    router_config.mode,
                    crate::config::RoutingMode::OpenAI { .. }
                ) =>
            {
                warn!("session affinity is not used by the OpenAI router");
                policy_registry
            }
            crate::config::SessionAffinityMode::Hard => policy_registry.with_session_affinity(
                Arc::new(crate::session_affinity::SessionAffinity::hard(
                    router_config.session_affinity_ttl_secs,
                )),
            ),
            crate::config::SessionAffinityMode::Off => policy_registry,
        });

        let router_manager = None;

        // Initialize response storage based on configuration
        let response_storage: SharedResponseStorage = match router_config.history_backend {
            HistoryBackend::Memory => Arc::new(MemoryResponseStorage::new()),
            HistoryBackend::None => Arc::new(NoOpResponseStorage::new()),
        };

        Ok(Self {
            client,
            router_config,
            rate_limiter,
            worker_registry,
            policy_registry,
            router_manager,
            response_storage,
            api_key_cache: Arc::new(RwLock::new(HashMap::new())),
            api_key_validation_urls: Arc::new(api_key_validation_urls),
        })
    }
}

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<dyn RouterTrait>,
    pub context: Arc<AppContext>,
    pub concurrency_queue_tx: Option<tokio::sync::mpsc::Sender<QueuedRequest>>,
    pub router_manager: Option<Arc<RouterManager>>,
}

// Fallback handler for unmatched routes
async fn sink_handler() -> Response {
    StatusCode::NOT_FOUND.into_response()
}

// ===== UCM KV prefetch passthrough =====
// 预取流量与推理流量共享同一份 policy 实例与 worker 集合:
//   - cache_aware: 请求体可带 `token_ids`(优先)或 `prompt`,两者都会作为
//     选路输入;`token_ids` 与推理侧使用同一套 token-id 编码,能命中同一棵
//     前缀树,从而保证"预取落点 == 推理落点"。只给 `prompt` 时退化为文本
//     前缀匹配(仅近似)。
//   - 其他策略(consistent_hash 等): 仍按 x-session-id header 选路。
// 选中 worker 后,转发到该 DP rank 的全部 TP rank 预取端口
// (base_port + R*tp_size + tp),聚合返回。
async fn kv_prefetch(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let block_ids = match body.get("block_ids").and_then(|v| v.as_array()) {
        Some(ids) if !ids.is_empty() => ids.clone(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "missing or empty 'block_ids'",
            )
                .into_response()
        }
    };

    // 可选选路输入:token_ids 与推理侧完全一致;prompt 仅作文本近似。
    let token_ids: Option<Vec<u32>> = match body.get("token_ids") {
        Some(value) => match value.as_array() {
            Some(items) => {
                let parsed: Option<Vec<u32>> = items
                    .iter()
                    .map(|item| {
                        item.as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                    })
                    .collect();
                match parsed {
                    Some(ids) if !ids.is_empty() => Some(ids),
                    _ => {
                        return (
                            StatusCode::BAD_REQUEST,
                            "'token_ids' must be a non-empty array of u32",
                        )
                            .into_response()
                    }
                }
            }
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    "'token_ids' must be an array",
                )
                    .into_response()
            }
        },
        None => None,
    };
    let prompt_text: Option<&str> = match body.get("prompt") {
        Some(value) => match value.as_str() {
            Some(text) => Some(text),
            None => {
                return (StatusCode::BAD_REQUEST, "'prompt' must be a string")
                    .into_response()
            }
        },
        None => None,
    };
    let model: Option<&str> = body.get("model").and_then(|value| value.as_str());

    // 与推理一致的 header 键提取(小写化)
    let request_headers: RequestHeaders = headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_lowercase(), v.to_string()))
        })
        .collect();

    // 没有 token_ids 时,选路只能依赖 header(consistent_hash)或文本前缀;
    // 没有 token_ids/prompt/messages 时,选路只能依赖 header;此时仍要求
    // session 头,避免空哈希键恒落同一副本的静默退化。
    let has_route_input =
        token_ids.is_some() || prompt_text.is_some() || body.get("messages").is_some();
    if !has_route_input && !request_headers.contains_key("x-session-id") {
        return (
            StatusCode::BAD_REQUEST,
            "'x-session-id' header is required for KV prefetch routing (or pass 'token_ids'/'prompt'/'messages')",
        )
            .into_response();
    }

    // PD 分离模式下预取只能落 prefill 节点:UCM 预取服务部署在 P 上,
    // 选中 D 会向未部署 UCM 的主机发请求(连接失败/404)。
    // 与推理的 prefill 阶段保持同一 worker 集合与 policy。
    let is_pd = state.context.router_config.mode.is_pd_mode();
    let workers: Vec<Arc<dyn Worker>> = if is_pd {
        state.context.worker_registry.get_prefill_workers()
    } else {
        state.context.worker_registry.get_all()
    }
    .into_iter()
    .filter(|w| w.is_available())
    .collect();
    if workers.is_empty() {
        return (StatusCode::SERVICE_UNAVAILABLE, "No available workers").into_response();
    }
    let policy = if is_pd {
        state.context.policy_registry.get_prefill_policy()
    } else {
        state.context.policy_registry.get_default_policy()
    };

    // 选路输入:显式 token_ids 直接构造;prompt/messages 走与推理相同的
    // /render 路径(chat template / tokenize)取 token ids,保证前缀树 key 一致。
    let token_inputs: Option<WorkerTokenInputs> = if let Some(ids) = token_ids.as_deref() {
        let prompts: Arc<[Vec<u32>]> = Arc::from(vec![ids.to_vec()]);
        let mut inputs = WorkerTokenInputs::new();
        for worker in &workers {
            inputs.insert(worker.base_url().to_string(), prompts.clone());
        }
        Some(inputs)
    } else if prompt_text.is_some() || body.get("messages").is_some() {
        let route = if body.get("messages").is_some() {
            "/v1/chat/completions"
        } else {
            "/v1/completions"
        };
        let urls: Vec<String> = workers
            .iter()
            .map(|worker| worker.base_url().to_string())
            .collect();
        let results = crate::backend::preprocess::prepare_http_token_inputs(
            &state.context.client,
            urls,
            &body,
            route,
            Some(&headers),
            state.context.router_config.api_key.as_deref(),
            Duration::from_secs(1),
            false,
        )
        .await;
        let inputs: WorkerTokenInputs = results
            .into_iter()
            .filter_map(|(base, result)| result.ok().map(|input| (base, input.prompts)))
            .collect();
        (!inputs.is_empty()).then_some(inputs)
    } else {
        None
    };

    let idx = match select_prefetch_worker(
        policy.as_ref(),
        &workers,
        token_inputs.as_ref(),
        prompt_text,
        model,
        &request_headers,
    ) {
        Some(i) => i,
        None => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                "Policy selected no worker",
            )
                .into_response()
        }
    };
    let worker_url = workers[idx].url().to_string();

    // 提取 DP 虚拟后端的 rank(即推理请求将落到的 dp_rank)。
    // DP=1 时 worker URL 没有 "@rank" 后缀(单实例),推理全部落 dp_rank 0;
    // 此时预取也必须扇出到 dp_rank 0 的 TP 端口段
    // (base_port .. base_port + tp_size - 1),而不是直接 501。
    let (base_url, dp_rank) = match dp_utils::extract_dp_rank(&worker_url) {
        Ok((b, r)) => (b.to_string(), r),
        Err(_) => (worker_url.clone(), 0usize),
    };

    // 预取端口与 vllm 同机:从 base_url 提取 host
    let host = extract_host_from_base_url(&base_url);

    // 端口参数与 UCM 侧 yaml 的 prefetch_http.base_port / tp_size 对齐,可用环境变量覆盖
    let default_base_port: u32 = std::env::var("UCM_PREFETCH_BASE_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6997);
    // 同机多实例时每个实例的 prefetch_http.base_port 不同,按选中的 worker 查表
    let base_port = resolve_prefetch_base_port(&base_url, default_base_port);
    let tp_size: u32 = std::env::var("UCM_PREFETCH_TP_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);

    // 并发转发到该 DP rank 的全部 TP rank 预取端口
    let payload = json!({"block_ids": block_ids});
    let mut tasks = Vec::new();
    for tp_rank in 0..tp_size {
        let port = base_port + dp_rank as u32 * tp_size + tp_rank;
        let url = format!("http://{}:{}/kv/prefetch", host, port);
        let client = state.context.client.clone();
        let body = payload.clone();
        tasks.push(spawn(async move {
            let resp = client.post(&url).json(&body).send().await;
            (url, tp_rank, resp)
        }));
    }

    let mut rank_results = Vec::new();
    let mut ok_any = false;
    let mut prefetch_count = 0u64;
    for t in tasks {
        let (url, tp_rank, resp) = match t.await {
            Ok(r) => r,
            Err(e) => {
                rank_results.push(json!({
                    "tp_rank": -1, "url": "?", "ok": false, "count": 0,
                    "error": e.to_string(),
                }));
                continue;
            }
        };
        let entry = match resp {
            Ok(r) => {
                let status = r.status();
                match r.json::<serde_json::Value>().await {
                    Ok(v) => {
                        let ok = status.is_success()
                            && v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                        let count = v.get("count").and_then(|x| x.as_u64()).unwrap_or(0);
                        if ok {
                            ok_any = true;
                            prefetch_count += count;
                        }
                        json!({"tp_rank": tp_rank, "url": url, "ok": ok, "count": count})
                    }
                    Err(e) => {
                        json!({"tp_rank": tp_rank, "url": url, "ok": false, "count": 0,
                               "error": e.to_string()})
                    }
                }
            }
            Err(e) => {
                json!({"tp_rank": tp_rank, "url": url, "ok": false, "count": 0,
                       "error": e.to_string()})
            }
        };
        rank_results.push(entry);
    }

    let count = block_ids.len() as u64;
    let resp = json!({
        "ok": ok_any,
        "count": count,
        "mode": "router",
        "dp_rank": dp_rank,
        "worker_url": worker_url,
        "prefetch_count": prefetch_count,
        "rank_results": rank_results,
    });
    let status = if ok_any {
        StatusCode::OK
    } else {
        StatusCode::BAD_GATEWAY
    };
    (status, Json(resp)).into_response()
}

/// Select a worker for `/kv/prefetch`.
///
/// `token_inputs` is the exact selection input used by PD inference: cache-aware
/// scores the same token-id prefix tree, so a prefetch with the same tokens
/// lands on the worker that will serve the request. `prompt` is a text-only
/// approximation for callers that cannot provide tokens. Everything else
/// (consistent_hash, load-based policies) falls back to headers.
fn select_prefetch_worker(
    policy: &dyn LoadBalancingPolicy,
    workers: &[Arc<dyn Worker>],
    token_inputs: Option<&WorkerTokenInputs>,
    prompt: Option<&str>,
    model: Option<&str>,
    headers: &RequestHeaders,
) -> Option<usize> {
    if let (Some(inputs), Some(cache)) = (
        token_inputs,
        policy.as_any().downcast_ref::<CacheAwarePolicy>(),
    ) {
        let prepared = policy.prepare_cache_selection(workers, inputs, model, None, None);
        if let Some(idx) = cache.select_prepared(workers, prepared.as_ref(), "prefill") {
            return Some(idx);
        }
    }
    policy.select_worker_with_headers(workers, prompt, Some(headers))
}

/// Extract host from a base worker URL like "http://127.0.0.1:8000"
/// (handles plain and [ipv6] hosts; prefetch ports live on the same machine as vllm)
fn extract_host_from_base_url(base_url: &str) -> String {
    let no_scheme = base_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    if let Some(rest) = no_scheme.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            return format!("[{}]", &rest[..end]);
        }
    }
    no_scheme
        .rsplit_once(':')
        .map(|(h, _)| h.to_string())
        .unwrap_or_else(|| no_scheme.to_string())
}

/// Resolve the UCM prefetch base port for the selected prefill worker.
///
/// Several vLLM instances can share one node, so a single global
/// `UCM_PREFETCH_BASE_PORT` cannot address them. `UCM_PREFETCH_BASE_PORT_MAP`
/// maps a worker address (`host:port`, bare `port`, or the full base URL) to
/// that instance's `prefetch_http.base_port`, e.g.:
/// `UCM_PREFETCH_BASE_PORT_MAP=7101=6997,7102=7001,7103=7005,7104=7009`
fn resolve_prefetch_base_port(worker_base_url: &str, default_port: u32) -> u32 {
    let map = match std::env::var("UCM_PREFETCH_BASE_PORT_MAP") {
        Ok(value) if !value.trim().is_empty() => value,
        _ => return default_port,
    };
    let no_scheme = worker_base_url
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let port = no_scheme.rsplit_once(':').map(|(_, p)| p).unwrap_or("");
    for entry in map.split([',', ';']) {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((key, value)) = entry.split_once('=') else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        let Ok(base) = value.parse::<u32>() else {
            continue;
        };
        if key == no_scheme || key == format!("http://{no_scheme}") || key == port {
            return base;
        }
    }
    default_port
}

/// Transparent proxy handler for unmatched routes
/// Routes requests through the router's route_transparent method
async fn transparent_proxy_handler(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();

    // Check authorization
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Extract path and method
    let path = req.uri().path().to_string();
    let method = req.method().clone();

    // Read body
    let body_bytes = match axum::body::Bytes::from_request(req, &()).await {
        Ok(bytes) => bytes,
        Err(rejection) => return rejection.into_response(),
    };

    // Parse body as JSON
    let body_json: serde_json::Value = if body_bytes.is_empty() {
        serde_json::Value::Null
    } else {
        match serde_json::from_slice(&body_bytes) {
            Ok(json) => json,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, format!("Invalid JSON body: {}", e))
                    .into_response()
            }
        }
    };

    // Route through transparent proxy
    state
        .router
        .route_transparent(Some(&headers), &path, &method, body_json)
        .await
}

// Health check endpoints
async fn liveness(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.liveness()
}

async fn readiness(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.readiness()
}

async fn health(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.health(req).await
}

async fn health_generate(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.health_generate(req).await
}

async fn get_server_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_server_info(req).await
}

async fn v1_models(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_models(req).await
}

async fn get_model_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_model_info(req).await
}

// Generation endpoints
// The RouterTrait now accepts optional headers and typed body directly
async fn generate(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<GenerateRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_generate(Some(&headers), &body, None)
        .await
}

async fn inference_generate(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<InferenceGenerateRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_inference_generate(Some(&headers), &body, None)
        .await
}

async fn v1_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<ChatCompletionRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.route_chat(Some(&headers), &body, None).await
}

async fn epd_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }
    state
        .router
        .route_transparent(
            Some(&headers),
            "/v1/chat/completions",
            &http::Method::POST,
            body,
        )
        .await
}

async fn v1_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    JsonWithRaw { value: body, raw }: JsonWithRaw<CompletionRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_completion_raw(Some(&headers), Arc::new(body), raw, None)
        .await
}

struct JsonWithRaw<T> {
    value: T,
    raw: axum::body::Bytes,
}

impl<T, S> FromRequest<S> for JsonWithRaw<T>
where
    T: serde::de::DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        // Axum's MIME predicate is private. Keep this compatibility check at
        // the same boundary and compare it against the locked Json extractor.
        let json_content_type = request
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<mime::Mime>().ok())
            .is_some_and(|value| {
                value.type_() == "application"
                    && (value.subtype() == "json"
                        || value.suffix().is_some_and(|suffix| suffix == "json"))
            });
        if !json_content_type {
            return Err(axum::extract::rejection::MissingJsonContentType::default().into_response());
        }
        let raw = axum::body::Bytes::from_request(request, state)
            .await
            .map_err(IntoResponse::into_response)?;
        let Json(value) = Json::<T>::from_bytes(&raw).map_err(IntoResponse::into_response)?;
        Ok(Self { value, raw })
    }
}

async fn rerank(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<RerankRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.route_rerank(Some(&headers), &body, None).await
}

async fn v1_rerank(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<V1RerankReqInput>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_rerank(Some(&headers), &body.into(), None)
        .await
}

async fn v1_responses(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_transparent(Some(&headers), "/v1/responses", &http::Method::POST, body)
        .await
}

async fn v1_embeddings(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<EmbeddingRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_embeddings(Some(&headers), &body, None)
        .await
}

/// Max size of a router generated error body rewritten for `/v1/messages`.
/// Router errors are short; worker responses never reach the rewrite.
const MESSAGES_ERROR_BODY_LIMIT: usize = 64 * 1024;

/// Message text of a router generated error body. Some router errors are
/// already json (`{"error": {"message": ...}}` or `{"message": ...}`); use
/// their message instead of nesting the json text. Plain text is used as is.
fn router_error_message(bytes: &[u8]) -> String {
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) {
        let message = value
            .pointer("/error/message")
            .or_else(|| value.get("message"))
            .or_else(|| value.get("error"))
            .and_then(serde_json::Value::as_str);
        if let Some(message) = message {
            return message.to_string();
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// Rewrite router generated errors on `/v1/messages` into the anthropic
/// error shape. Worker responses carry [`WorkerResponse`] and pass through
/// unchanged whatever their content type, as do successful responses.
async fn anthropic_error_response(response: Response) -> Response {
    let status = response.status();
    if status.is_success() || response.extensions().get::<WorkerResponse>().is_some() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let message = match axum::body::to_bytes(body, MESSAGES_ERROR_BODY_LIMIT).await {
        Ok(bytes) if !bytes.is_empty() => router_error_message(&bytes),
        _ => status
            .canonical_reason()
            .unwrap_or("request failed")
            .to_string(),
    };
    parts.headers.remove(http::header::CONTENT_LENGTH);
    let mut out = Json(anthropic_error_body(status.as_u16(), &message)).into_response();
    *out.status_mut() = status;
    for (name, value) in parts.headers.iter() {
        if name != http::header::CONTENT_TYPE {
            out.headers_mut().insert(name.clone(), value.clone());
        }
    }
    out
}

async fn v1_messages(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    body: Result<Json<MessagesRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }
    let body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => {
            // Size limits keep their own status; every other body problem
            // is an invalid request. `anthropic_error_middleware` shapes it.
            let status = if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
                StatusCode::PAYLOAD_TOO_LARGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return (status, rejection.body_text()).into_response();
        }
    };
    state
        .router
        .route_messages(Some(&headers), &body, None)
        .await
}

/// Sits outside the body limit layer: rewrites router generated errors on
/// `/v1/messages` (including invalid bodies, body limit, concurrency limit
/// and wasm rejects) into the Anthropic error shape. A trailing slash counts
/// as the same path. Other routes pass through untouched.
async fn anthropic_error_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let is_messages = req.uri().path().trim_end_matches('/') == "/v1/messages";
    let response = next.run(req).await;
    if is_messages {
        anthropic_error_response(response).await
    } else {
        response
    }
}

async fn v1_responses_get(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .get_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_cancel(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .cancel_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_delete(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Python server does not support this yet
    state
        .router
        .delete_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_list_input_items(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Python server does not support this yet
    state
        .router
        .list_response_input_items(Some(&headers), &response_id)
        .await
}

const AUTH_FAILURE_MESSAGE: &str =
    "You must provide a valid API key. Obtain one from http://helmholtz.cloud";

// ---------- Worker management endpoints (Legacy) ----------

#[derive(Deserialize)]
struct UrlQuery {
    url: String,
}

#[allow(clippy::result_large_err)]
async fn authorize_request(
    state: &Arc<AppState>,
    headers: &http::HeaderMap,
) -> Result<(), Response> {
    let validation_urls = state.context.api_key_validation_urls.as_ref();
    if validation_urls.is_empty() {
        return Ok(());
    }

    let auth_header = headers
        .get(http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();

    let token = auth_header
        .strip_prefix("Bearer ")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| (StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response())?;

    if let Some(valid) = state.context.api_key_cache.read().await.get(token).copied() {
        if valid {
            return Ok(());
        }
        return Err((StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response());
    }

    let mut validated = false;
    for url in validation_urls {
        let request = state
            .context
            .client
            .get(url)
            .header(http::header::AUTHORIZATION, format!("Bearer {token}"));
        match crate::otel_http::send_request(request).await {
            Ok(response) if response.status() == StatusCode::OK => {
                validated = true;
                break;
            }
            Ok(_) => {
                continue;
            }
            Err(err) => {
                warn!("Failed to validate API key against {url}: {err}");
            }
        }
    }

    state
        .context
        .api_key_cache
        .write()
        .await
        .insert(token.to_string(), validated);

    if validated {
        Ok(())
    } else {
        Err((StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response())
    }
}

async fn add_worker(
    State(state): State<Arc<AppState>>,
    Query(UrlQuery { url }): Query<UrlQuery>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    match state.router.add_worker(&url).await {
        Ok(message) => (StatusCode::OK, message).into_response(),
        Err(error) => (StatusCode::BAD_REQUEST, error).into_response(),
    }
}

async fn list_workers(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    let (urls, worker_load_slots) = state.router.list_workers_with_slots();
    Json(serde_json::json!({ "urls": urls, "worker_load_slots": worker_load_slots }))
        .into_response()
}

async fn remove_worker(
    State(state): State<Arc<AppState>>,
    Query(UrlQuery { url }): Query<UrlQuery>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.remove_worker(&url);
    (
        StatusCode::OK,
        format!("Successfully removed worker: {url}"),
    )
        .into_response()
}

async fn flush_cache(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.flush_cache().await
}

async fn get_loads(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_worker_loads().await
}

async fn scheduling_diagnostics(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }
    match state.router.scheduling_diagnostics() {
        Some(diagnostics) => Json(diagnostics).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "enabled": false,
                "error": "This Router does not own Program scheduling"
            })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct FinishSessionQuery {
    session_id: String,
}

/// POST /finish_session?session_id=<id>
///
/// Marks a session (e.g. an RL trajectory) as finished so that session-aware
/// routing policies (e.g. `sticky_least_loaded`) can release the
/// replica capacity held by the session. For policies that don't track
/// sessions, this is a no-op. Unknown session ids are ignored.
async fn finish_session(
    State(state): State<Arc<AppState>>,
    Query(FinishSessionQuery { session_id }): Query<FinishSessionQuery>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.context.policy_registry.finish_session(&session_id);

    Json(json!({ "status": "ok", "session_id": session_id })).into_response()
}

// ---------- Worker management endpoints (RESTful) ----------

/// POST /workers - Add a new worker with full configuration
async fn create_worker(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(config): Json<WorkerConfigRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Check if we have a RouterManager (enable_igw=true)
    if let Some(router_manager) = &state.router_manager {
        // Call RouterManager's add_worker method directly with the full config
        match router_manager.add_worker(config).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(error) => (StatusCode::BAD_REQUEST, Json(error)).into_response(),
        }
    } else {
        // In single router mode, use the router's add_worker with basic config
        match state.router.add_worker(&config.url).await {
            Ok(message) => {
                let response = WorkerApiResponse {
                    success: true,
                    message,
                    worker: None,
                };
                (StatusCode::OK, Json(response)).into_response()
            }
            Err(error) => {
                let error_response = WorkerErrorResponse {
                    error,
                    code: "ADD_WORKER_FAILED".to_string(),
                };
                (StatusCode::BAD_REQUEST, Json(error_response)).into_response()
            }
        }
    }
}

async fn list_workers_rest(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        let response = router_manager.list_workers();
        Json(response).into_response()
    } else {
        // In single router mode, get detailed worker info from registry
        let workers = state.context.worker_registry.get_all();
        let response = serde_json::json!({
            "workers": workers.iter().map(|worker| {
                let mut worker_info = serde_json::json!({
                    "url": worker.url(),
                    "model_id": worker.model_id(),
                    "worker_type": match worker.worker_type() {
                        WorkerType::Regular => "regular",
                        WorkerType::Prefill { .. } => "prefill",
                        WorkerType::Decode => "decode",
                    },
                    "is_healthy": worker.is_healthy(),
                    "load": worker.load(),
                    "connection_mode": format!("{:?}", worker.connection_mode()),
                    "priority": worker.priority(),
                    "cost": worker.cost(),
                });

                // Add bootstrap_port for Prefill workers
                if let WorkerType::Prefill { bootstrap_port } = worker.worker_type() {
                    worker_info["bootstrap_port"] = serde_json::json!(bootstrap_port);
                }

                worker_info
            }).collect::<Vec<_>>(),
            "total": workers.len(),
            "stats": {
                "prefill_count": state.context.worker_registry.get_prefill_workers().len(),
                "decode_count": state.context.worker_registry.get_decode_workers().len(),
                "regular_count": state.context.worker_registry.get_by_type(&WorkerType::Regular).len(),
            }
        });
        Json(response).into_response()
    }
}

/// GET /workers/{url} - Get specific worker info
async fn get_worker(
    State(state): State<Arc<AppState>>,
    Path(url): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        if let Some(worker) = router_manager.get_worker(&url) {
            Json(worker).into_response()
        } else {
            let error = WorkerErrorResponse {
                error: format!("Worker {url} not found"),
                code: "WORKER_NOT_FOUND".to_string(),
            };
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    } else {
        let workers = state.router.get_worker_urls();
        if workers.contains(&url) {
            Json(json!({
                "url": url,
                "model_id": "unknown",
                "is_healthy": true
            }))
            .into_response()
        } else {
            let error = WorkerErrorResponse {
                error: format!("Worker {url} not found"),
                code: "WORKER_NOT_FOUND".to_string(),
            };
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    }
}

/// DELETE /workers/{url} - Remove a worker
async fn delete_worker(
    State(state): State<Arc<AppState>>,
    Path(url): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        match router_manager.remove_worker_from_registry(&url) {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(error) => (StatusCode::BAD_REQUEST, Json(error)).into_response(),
        }
    } else {
        // In single router mode, use router's remove_worker
        state.router.remove_worker(&url);
        let response = WorkerApiResponse {
            success: true,
            message: format!("Worker {url} removed successfully"),
            worker: None,
        };
        (StatusCode::OK, Json(response)).into_response()
    }
}

/// Default idle timeout for pooled backend connections, in seconds.
/// Kept below vLLM's server-side keep-alive timeout
/// (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`, 5s by default) so the router retires a
/// pooled connection before the backend closes it; reusing a connection the
/// backend already closed races and surfaces as sporadic transport-error 502s.
pub const DEFAULT_POOL_IDLE_TIMEOUT_SECS: u64 = 2;

/// Default `listen(2)` backlog of the client-facing listener. The kernel caps it
/// at `net.core.somaxconn`.
pub const DEFAULT_LISTEN_BACKLOG: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum PdPrefillBypassPolicy {
    ShortSuffix,
    BusyPrefill,
    ShortSuffixOrBusyPrefill,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdPrefillBypassConfig {
    pub max_tokens: usize,
    pub max_ratio: f64,
    pub policy: Option<PdPrefillBypassPolicy>,
    pub p_busy_token_ratio: Option<f64>,
}

impl Default for PdPrefillBypassConfig {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            max_ratio: 0.7,
            policy: None,
            p_busy_token_ratio: None,
        }
    }
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub router_config: RouterConfig,
    pub max_payload_size: usize,
    pub wasm_middleware: Option<String>,
    pub wasm_middleware_sha256: Option<String>,
    pub wasm_middleware_routes: Vec<String>,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub service_discovery_config: Option<ServiceDiscoveryConfig>,
    pub prometheus_config: Option<PrometheusConfig>,
    pub request_timeout_secs: u64,
    /// Idle timeout in seconds for pooled backend connections. A value of 0
    /// disables connection reuse entirely.
    pub pool_idle_timeout_secs: u64,
    /// `listen(2)` backlog of the client-facing listener: how many completed
    /// connections may wait to be accepted. The kernel caps it at
    /// `net.core.somaxconn`.
    pub listen_backlog: u32,
    pub request_id_headers: Option<Vec<String>>,
    pub trace_config: Option<TraceConfig>,
}

/// Build the Axum application with all routes and middleware using the
/// current runtime OpenTelemetry state.
pub fn build_app(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
) -> Router {
    build_app_with_wasm_middleware(
        app_state,
        max_payload_size,
        request_id_headers,
        cors_allowed_origins,
        enable_transparent_proxy,
        crate::otel_trace::is_otel_enabled(),
        None,
    )
}

/// Build the Axum application with an explicit request-tracing toggle.
pub fn build_app_with_request_tracing(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
    enable_request_tracing: bool,
) -> Router {
    build_app_with_wasm_middleware(
        app_state,
        max_payload_size,
        request_id_headers,
        cors_allowed_origins,
        enable_transparent_proxy,
        enable_request_tracing,
        None,
    )
}

/// Build the Axum application with optional WASM OnRequest middleware.
pub fn build_app_with_wasm_middleware(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
    enable_request_tracing: bool,
    wasm_runtime: Option<Arc<crate::wasm_middleware::WasmMiddlewareRuntime>>,
) -> Router {
    // Layer order on the request path (outer → inner):
    //   concurrency_limit → optional WASM OnRequest → handler
    let mut protected_routes = Router::new()
        .route("/generate", post(generate))
        .route("/inference/v1/generate", post(inference_generate))
        .route(
            "/v1/chat/completions",
            if app_state.context.router_config.epd.is_some() {
                post(epd_chat_completions)
            } else {
                post(v1_chat_completions)
            },
        )
        .route("/v1/completions", post(v1_completions))
        .route("/rerank", post(rerank))
        .route("/v1/rerank", post(v1_rerank))
        .route("/v1/responses", post(v1_responses))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/messages", post(v1_messages))
        .route("/v1/responses/{response_id}", get(v1_responses_get))
        .route(
            "/v1/responses/{response_id}/cancel",
            post(v1_responses_cancel),
        )
        .route("/v1/responses/{response_id}", delete(v1_responses_delete))
        .route(
            "/v1/responses/{response_id}/input",
            get(v1_responses_list_input_items),
        );

    if let Some(runtime) = wasm_runtime {
        protected_routes = protected_routes.route_layer(axum::middleware::from_fn_with_state(
            crate::wasm_middleware::WasmRouteMiddlewareState {
                runtime,
                max_payload_size,
            },
            crate::wasm_middleware::wasm_on_request_middleware,
        ));
    }

    let protected_routes = protected_routes.route_layer(axum::middleware::from_fn_with_state(
        app_state.clone(),
        middleware::concurrency_limit_middleware,
    ));

    let public_routes = Router::new()
        .route("/liveness", get(liveness))
        .route("/readiness", get(readiness))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/v1/models", get(v1_models))
        .route("/get_model_info", get(get_model_info))
        .route("/get_server_info", get(get_server_info))
        // UCM KV prefetch passthrough: 与推理共享 policy 选路(旁路,不占推理并发额度)
        .route("/kv/prefetch", post(kv_prefetch));

    let admin_routes = Router::new()
        .route("/add_worker", post(add_worker))
        .route("/remove_worker", post(remove_worker))
        .route("/list_workers", get(list_workers))
        .route("/flush_cache", post(flush_cache))
        .route("/get_loads", get(get_loads))
        .route("/scheduling/diagnostics", get(scheduling_diagnostics))
        .route("/finish_session", post(finish_session));

    // Worker management routes
    let worker_routes = Router::new()
        .route("/workers", post(create_worker))
        .route("/workers", get(list_workers_rest))
        .route("/workers/{url}", get(get_worker))
        .route("/workers/{url}", delete(delete_worker));

    // Build base app with all routes
    let base_app = Router::new()
        .merge(protected_routes)
        .merge(public_routes)
        .merge(admin_routes)
        .merge(worker_routes);

    // Choose fallback based on transparent proxy mode
    let base_app = if enable_transparent_proxy {
        base_app.fallback(transparent_proxy_handler)
    } else {
        base_app.fallback(sink_handler)
    };

    let base_app = base_app
        .layer(DefaultBodyLimit::max(max_payload_size))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            max_payload_size,
        ))
        // Wraps the body limit so oversized `/v1/messages` requests still get
        // the Anthropic error shape. Other paths pass through untouched.
        .layer(axum::middleware::from_fn(anthropic_error_middleware));

    let base_app = if enable_request_tracing {
        base_app.layer(middleware::create_logging_layer())
    } else {
        base_app
    };

    base_app
        .layer(middleware::RequestIdLayer::new(request_id_headers))
        .layer(create_cors_layer(cors_allowed_origins))
        .with_state(app_state)
}

/// Start the server with worker generation canaries disabled.
pub async fn startup(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    startup_with_worker_canary(config, Duration::ZERO).await
}

/// Start the server with idle worker probes at the given interval. Zero disables probes.
pub async fn startup_with_worker_canary(
    config: ServerConfig,
    canary_interval: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    startup_with_prefill_bypass(config, canary_interval, Default::default()).await
}

/// Start the server with an explicit P/D prefill bypass configuration.
pub async fn startup_with_prefill_bypass(
    config: ServerConfig,
    canary_interval: Duration,
    bypass: PdPrefillBypassConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    // Fail before starting services. WorkerCanary::start also checks direct callers.
    crate::core::worker_canary::WorkerCanary::validate_interval(canary_interval)?;

    println!("DEBUG: Server startup function called");

    // Only initialize logging if not already done (for Python bindings support)
    static LOGGING_INITIALIZED: AtomicBool = AtomicBool::new(false);

    println!("DEBUG: Initializing logging");
    let _log_guard = if !LOGGING_INITIALIZED.swap(true, Ordering::SeqCst) {
        Some(logging::init_logging(
            LoggingConfig {
                level: config
                    .log_level
                    .as_deref()
                    .and_then(|s| match s.to_uppercase().parse::<Level>() {
                        Ok(l) => Some(l),
                        Err(_) => {
                            warn!("Invalid log level string: '{s}'. Defaulting to INFO.");
                            None
                        }
                    })
                    .unwrap_or(Level::INFO),
                json_format: false,
                log_dir: config.log_dir.clone(),
                colorize: true,
                log_file_name: "vllm-router".to_string(),
                log_targets: None,
            },
            config.trace_config.clone(),
        ))
    } else {
        if config.trace_config.is_some() && !crate::otel_trace::is_otel_enabled() {
            warn!(
                "Tracing was requested after logging was already initialized; \
                 the existing subscriber will continue without enabling OpenTelemetry"
            );
        }
        None
    };
    println!("DEBUG: Logging initialized");
    let prefill_bypass = bypass.prepare(&config.router_config)?;

    // Initialize prometheus metrics exporter
    println!("DEBUG: Initializing Prometheus metrics");
    if let Some(prometheus_config) = config.prometheus_config {
        metrics::start_prometheus(prometheus_config);
    }
    println!("DEBUG: Prometheus metrics initialized");

    info!(
        "Starting router on {}:{} | mode: {:?} | policy: {:?} | kv_connector: {:?} | max_payload: {}MB",
        config.host,
        config.port,
        config.router_config.mode,
        config.router_config.policy,
        config.router_config.kv_connector,
        config.max_payload_size / (1024 * 1024)
    );

    println!("DEBUG: Creating HTTP client");
    let mut client_builder = Client::builder()
        .pool_max_idle_per_host(500)
        .timeout(Duration::from_secs(config.request_timeout_secs))
        .connect_timeout(Duration::from_secs(10))
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(30)));
    if config.pool_idle_timeout_secs == 0 {
        client_builder = client_builder.pool_max_idle_per_host(0);
    } else {
        client_builder = client_builder
            .pool_idle_timeout(Some(Duration::from_secs(config.pool_idle_timeout_secs)));
    }
    let client = client_builder
        .build()
        .expect("Failed to create HTTP client");
    println!("DEBUG: HTTP client created");

    // Create the application context with all dependencies
    println!("DEBUG: Creating AppContext");
    let app_context = AppContext::new(
        config.router_config.clone(),
        client.clone(),
        config.router_config.max_concurrent_requests,
        config.router_config.rate_limit_tokens_per_second,
        config.router_config.api_key_validation_urls.clone(),
    )?;
    println!("DEBUG: AppContext created");

    let app_context = Arc::new(app_context);

    // Create the appropriate router based on enable_igw flag
    let (router, router_manager): (Arc<dyn RouterTrait>, Option<Arc<RouterManager>>) =
        if config.router_config.enable_igw {
            info!("Multi-router mode enabled (enable_igw=true)");

            // Create RouterManager with shared registries from AppContext
            let router_manager = Arc::new(RouterManager::new(
                config.router_config.clone(),
                client.clone(),
                app_context.worker_registry.clone(),
                app_context.policy_registry.clone(),
            ));

            // 1. HTTP Regular Router
            match RouterFactory::create_regular_router(
                &[], // Empty worker list - workers added later
                &app_context,
            )
            .await
            {
                Ok(http_regular) => {
                    info!("Created HTTP Regular router");
                    router_manager.register_router(
                        RouterId::new("http-regular".to_string()),
                        Arc::from(http_regular),
                    );
                }
                Err(e) => {
                    warn!("Failed to create HTTP Regular router: {e}");
                }
            }

            // 2. HTTP vLLM PD Router
            match RouterFactory::create_igw_pd_router(&app_context).await {
                Ok(http_pd) => {
                    info!("Created HTTP vLLM PD router");
                    router_manager
                        .register_router(RouterId::new("http-pd".to_string()), Arc::from(http_pd));
                }
                Err(e) => {
                    warn!("Failed to create HTTP vLLM PD router: {e}");
                }
            }

            info!(
                "RouterManager initialized with {} routers",
                router_manager.router_count()
            );
            (
                router_manager.clone() as Arc<dyn RouterTrait>,
                Some(router_manager),
            )
        } else {
            info!("Single router mode (enable_igw=false)");
            // Create single router with the context
            (
                Arc::from(RouterFactory::create_router(&app_context).await?),
                None,
            )
        };
    if let Some(feature) = prefill_bypass {
        feature.install(router.as_ref())?;
    }

    // Start health checker for all workers in the registry
    let _health_checker = app_context
        .worker_registry
        .start_health_checker(config.router_config.health_check.check_interval_secs);
    info!(
        "Started health checker for workers with {}s interval",
        config.router_config.health_check.check_interval_secs
    );

    let worker_canary = if matches!(
        config.router_config.mode,
        crate::config::RoutingMode::Regular { .. }
    ) && config.router_config.epd.is_none()
    {
        crate::core::worker_canary::WorkerCanary::start(
            app_context.worker_registry.clone(),
            canary_interval,
            &config.router_config.health_check,
        )?
    } else {
        None
    };

    // Set up concurrency limiter with queue if configured
    let (limiter, processor) = middleware::ConcurrencyLimiter::new(
        app_context.rate_limiter.clone(),
        config.router_config.queue_size,
        Duration::from_secs(config.router_config.queue_timeout_secs),
    );

    // Start queue processor if enabled
    if let Some(processor) = processor {
        tokio::spawn(processor.run());
        info!(
            "Started request queue with size: {}, timeout: {}s",
            config.router_config.queue_size, config.router_config.queue_timeout_secs
        );
    }

    // Create app state with router and context
    let app_state = Arc::new(AppState {
        router,
        context: app_context.clone(),
        concurrency_queue_tx: limiter.queue_tx.clone(),
        router_manager,
    });
    let router_arc = Arc::clone(&app_state.router);

    // Start the service discovery if enabled
    if let Some(service_discovery_config) = config.service_discovery_config {
        if service_discovery_config.enabled {
            match start_service_discovery(service_discovery_config, router_arc).await {
                Ok(handle) => {
                    info!("Service discovery started");
                    // Spawn a task to handle the service discovery thread
                    spawn(async move {
                        if let Err(e) = handle.await {
                            error!("Service discovery task failed: {:?}", e);
                        }
                    });
                }
                Err(e) => {
                    error!("Failed to start service discovery: {e}");
                    warn!("Continuing without service discovery");
                }
            }
        }
    }

    info!(
        "Router ready | workers: {:?}",
        app_state.router.get_worker_urls()
    );

    let request_id_headers = config.request_id_headers.clone().unwrap_or_else(|| {
        vec![
            "x-request-id".to_string(),
            "x-correlation-id".to_string(),
            "x-trace-id".to_string(),
            "request-id".to_string(),
        ]
    });

    // Build the application
    // Enable transparent proxy for all routing modes
    let enable_transparent_proxy = true;

    let wasm_runtime = if let Some(path) = config
        .wasm_middleware
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        let mut wasm_config = crate::wasm_middleware::WasmMiddlewareConfig::from_path(path);
        wasm_config.max_input_bytes = wasm_config.max_input_bytes.min(config.max_payload_size);
        if let Some(digest) = config
            .wasm_middleware_sha256
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
        {
            wasm_config = wasm_config.with_sha256_hex(digest);
        }
        if !config.wasm_middleware_routes.is_empty() {
            wasm_config = wasm_config.with_routes(config.wasm_middleware_routes.clone());
        }
        info!(
            "Loading WASM OnRequest middleware from {} for routes {:?}",
            wasm_config.component_path.display(),
            wasm_config.routes
        );
        Some(Arc::new(
            crate::wasm_middleware::WasmMiddlewareRuntime::load(wasm_config).map_err(|err| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("failed to load --wasm-middleware: {err}"),
                )
            })?,
        ))
    } else {
        if config
            .wasm_middleware_sha256
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .is_some()
        {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--wasm-middleware-sha256 requires --wasm-middleware <path>",
            )));
        }
        None
    };

    let app = build_app_with_wasm_middleware(
        app_state,
        config.max_payload_size,
        request_id_headers,
        config.router_config.cors_allowed_origins.clone(),
        enable_transparent_proxy,
        crate::otel_trace::is_otel_enabled(),
        wasm_runtime,
    );

    let addr = format!("{}:{}", config.host, config.port);
    let listener = bind_listener(&addr, config.listen_backlog).await?;
    info!("Starting server on {}", addr);
    let result = serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    if let Some(canary) = worker_canary {
        canary.shutdown().await;
    }
    result.map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
}

/// Bind the client-facing listener with `TCP_NODELAY` on every accepted connection.
///
/// Without it, Nagle's algorithm holds small streamed chunks until the client's
/// delayed ACK arrives (about 40 ms on Linux), which delays TTFT on keep-alive
/// connections.
async fn bind_listener(
    addr: &str,
    backlog: u32,
) -> std::io::Result<impl Listener<Io = TcpStream, Addr = SocketAddr>> {
    let listener = bind_tcp_listener(addr, backlog).await?;
    Ok(listener.tap_io(|tcp| {
        if let Err(err) = tcp.set_nodelay(true) {
            warn!("Failed to set TCP_NODELAY on incoming connection: {err}");
        }
    }))
}

/// Create, bind and listen on one address. Every step is a per-address failure,
/// so the caller can fall through to the next resolved address.
fn bind_socket(sock_addr: SocketAddr, backlog: u32) -> std::io::Result<TcpListener> {
    let socket = if sock_addr.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    #[cfg(not(windows))]
    socket.set_reuseaddr(true)?;
    socket.bind(sock_addr)?;
    socket.listen(backlog)
}

/// Like `TcpListener::bind`, but with an explicit `listen(2)` backlog.
///
/// A client that opens many connections at once (for example a benchmark
/// phase that starts every session together) can overflow a small accept
/// queue while the router is busy; the kernel then drops or resets the
/// excess connections. Each resolved address is tried in turn, as
/// `TcpListener::bind` does.
async fn bind_tcp_listener(addr: &str, backlog: u32) -> std::io::Result<TcpListener> {
    let mut last_err = None;
    for sock_addr in tokio::net::lookup_host(addr).await? {
        match bind_socket(sock_addr, backlog) {
            Ok(listener) => return Ok(listener),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "could not resolve to any socket address",
        )
    }))
}

// Graceful shutdown handler
async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, starting graceful shutdown");
        },
        _ = terminate => {
            info!("Received terminate signal, starting graceful shutdown");
        },
    }
}

// CORS Layer Creation
fn create_cors_layer(allowed_origins: Vec<String>) -> tower_http::cors::CorsLayer {
    use tower_http::cors::Any;

    let cors = if allowed_origins.is_empty() {
        // Allow all origins if none specified
        tower_http::cors::CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
            .expose_headers(Any)
    } else {
        // Restrict to specific origins
        let origins: Vec<http::HeaderValue> = allowed_origins
            .into_iter()
            .filter_map(|origin| origin.parse().ok())
            .collect();

        tower_http::cors::CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([http::Method::GET, http::Method::POST, http::Method::OPTIONS])
            .allow_headers([http::header::CONTENT_TYPE, http::header::AUTHORIZATION])
            .expose_headers([http::header::HeaderName::from_static("x-request-id")])
    };

    cors.max_age(Duration::from_secs(3600))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn completion_extractor_matches_locked_axum_json() {
        use axum::body::{to_bytes, Body, Bytes};

        async fn assert_parity(content_type: Option<http::HeaderValue>, raw: &'static str) {
            let request = || {
                let mut request = Request::new(Body::from(raw));
                if let Some(value) = &content_type {
                    request
                        .headers_mut()
                        .insert(http::header::CONTENT_TYPE, value.clone());
                }
                request
            };
            match (
                JsonWithRaw::<CompletionRequest>::from_request(request(), &()).await,
                Json::<CompletionRequest>::from_request(request(), &()).await,
            ) {
                (Ok(actual), Ok(Json(expected))) => {
                    assert_eq!(
                        serde_json::to_value(actual.value).unwrap(),
                        serde_json::to_value(expected).unwrap()
                    );
                    assert_eq!(actual.raw, Bytes::copy_from_slice(raw.as_bytes()));
                }
                (Err(actual), Err(expected)) => {
                    let expected = expected.into_response();
                    assert_eq!(
                        actual.status(),
                        expected.status(),
                        "{content_type:?}: {raw}"
                    );
                    assert_eq!(actual.headers(), expected.headers());
                    assert_eq!(
                        to_bytes(actual.into_body(), 4096).await.unwrap(),
                        to_bytes(expected.into_body(), 4096).await.unwrap()
                    );
                }
                _ => panic!("extractors disagreed for {content_type:?}: {raw}"),
            }
        }

        for content_type in [
            None,
            Some(http::HeaderValue::from_static("application/json")),
            Some(http::HeaderValue::from_static(
                "application/json; charset=utf-8",
            )),
            Some(http::HeaderValue::from_static(
                "application/problem+json; charset=utf-8",
            )),
            Some(http::HeaderValue::from_static("text/json")),
            Some(http::HeaderValue::from_static("application/json; broken")),
            Some(http::HeaderValue::from_bytes(b"\xff").unwrap()),
        ] {
            assert_parity(
                content_type,
                r#" { "max_tokens":1, "prompt":"\u4f60好\n\"" } "#,
            )
            .await;
        }
        for raw in [
            r#"{"prompt":[1,2]}"#,
            r#"{"prompt":[1],"prompt":[2]}"#,
            r#"{"prompt":{}}"#,
            r#"{"prompt":"#,
            "",
        ] {
            assert_parity(
                Some(http::HeaderValue::from_static("application/json")),
                raw,
            )
            .await;
        }
        // Invalid MIME takes precedence even when the body is also malformed.
        assert_parity(
            Some(http::HeaderValue::from_static("text/json")),
            r#"{"prompt":"#,
        )
        .await;

        let failed_body = || {
            Request::builder()
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from_stream(futures_util::stream::once(async {
                    Err::<Bytes, _>(std::io::Error::other("injected body read failure"))
                })))
                .unwrap()
        };
        let actual = JsonWithRaw::<CompletionRequest>::from_request(failed_body(), &())
            .await
            .err()
            .unwrap();
        let expected = Json::<CompletionRequest>::from_request(failed_body(), &())
            .await
            .unwrap_err()
            .into_response();
        assert_eq!(actual.status(), StatusCode::BAD_REQUEST);
        assert_eq!(actual.status(), expected.status());
        assert_eq!(actual.headers(), expected.headers());
        assert_eq!(
            to_bytes(actual.into_body(), 4096).await.unwrap(),
            to_bytes(expected.into_body(), 4096).await.unwrap()
        );
    }

    #[tokio::test]
    async fn completion_handler_preserves_extraction_auth_limits_and_raw_body() {
        use axum::body::{to_bytes, Body, Bytes};
        use std::sync::atomic::AtomicUsize;
        use tower::ServiceExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker_url = format!("http://{}", listener.local_addr().unwrap());
        let backend = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new().route("/v1/completions", post(|raw: Bytes| async { raw })),
            )
            .await
            .unwrap();
        });
        let config = RouterConfig {
            policy: crate::config::PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.3,
                kv_penalty_external: 0.05,
                kv_penalty_disk: 0.01,
                static_kv_event_sources: Default::default(),
            },
            ..Default::default()
        };
        let context = Arc::new(
            AppContext::new(
                config,
                Client::new(),
                32,
                None,
                vec!["http://unused.invalid".into()],
            )
            .unwrap(),
        );
        context
            .api_key_cache
            .write()
            .await
            .insert("valid".into(), true);
        let router = crate::routers::http::router::Router::new(Vec::new(), &context)
            .await
            .unwrap();
        context
            .worker_registry
            .register(Arc::new(crate::core::BasicWorker::new(
                worker_url,
                WorkerType::Regular,
            )));
        let app = build_app_with_request_tracing(
            Arc::new(AppState {
                router: Arc::new(router),
                context,
                concurrency_queue_tx: None,
                router_manager: None,
            }),
            128,
            Vec::new(),
            Vec::new(),
            false,
            false,
        );
        let raw = r#" { "max_tokens":1, "prompt":"\u4f60好\n\"" } "#;
        for (body, status, authorized) in [
            (raw, StatusCode::OK, true),
            (raw, StatusCode::UNAUTHORIZED, false),
            (r#"{"prompt":"#, StatusCode::BAD_REQUEST, false),
            (
                r#"{"prompt":[1],"prompt":[2]}"#,
                StatusCode::UNPROCESSABLE_ENTITY,
                false,
            ),
        ] {
            let mut request = Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(http::header::CONTENT_TYPE, "application/json");
            if authorized {
                request = request.header(http::header::AUTHORIZATION, "Bearer valid");
            }
            let response = app
                .clone()
                .oneshot(request.body(Body::from(body)).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), status);
            if status == StatusCode::OK {
                assert_eq!(
                    to_bytes(response.into_body(), 4096).await.unwrap(),
                    raw.as_bytes()
                );
            }
        }
        // MIME boundaries live in the extractor parity table; keep one real
        // handler request proving rejection does not poll an unfinished body.
        let polls = Arc::new(AtomicUsize::new(0));
        let observed = polls.clone();
        let body = Body::from_stream(futures_util::stream::poll_fn(move |_| {
            observed.fetch_add(1, Ordering::Relaxed);
            std::task::Poll::Pending::<Option<Result<Bytes, std::io::Error>>>
        }));
        let request = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header(http::header::CONTENT_TYPE, "text/plain")
            .body(body)
            .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(1), app.clone().oneshot(request))
            .await
            .expect("invalid header must not wait for an unfinished body")
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(polls.load(Ordering::Relaxed), 0);
        for (body, status) in [
            (Body::from(" ".repeat(129)), StatusCode::PAYLOAD_TOO_LARGE),
            (
                Body::from_stream(futures_util::stream::once(async {
                    Err::<Bytes, _>(std::io::Error::other("injected body read failure"))
                })),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/completions")
                        .header(http::header::CONTENT_TYPE, "application/json")
                        .body(body)
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), status);
        }
        backend.abort();
        let _ = backend.await;
    }

    #[tokio::test]
    async fn test_bind_listener_sets_tcp_nodelay_on_accepted_connections() {
        let mut listener = bind_listener("127.0.0.1:0", DEFAULT_LISTEN_BACKLOG)
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();

        let _client = TcpStream::connect(addr).await.unwrap();
        let (accepted, _) = listener.accept().await;

        assert!(accepted.nodelay().unwrap());
    }

    /// Number of connections out of `attempts` that complete the handshake while
    /// nobody calls `accept`.
    async fn connections_queued(backlog: u32, attempts: usize) -> usize {
        let listener = bind_tcp_listener("127.0.0.1:0", backlog).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let tasks: Vec<_> = (0..attempts)
            .map(|_| {
                spawn(async move {
                    tokio::time::timeout(Duration::from_millis(400), TcpStream::connect(addr))
                        .await
                        .ok()
                        .and_then(Result::ok)
                })
            })
            .collect();
        let mut queued = 0;
        let mut keep = Vec::new();
        for task in tasks {
            if let Some(stream) = task.await.unwrap() {
                queued += 1;
                keep.push(stream);
            }
        }
        drop(listener);
        queued
    }

    #[tokio::test]
    async fn test_listen_backlog_bounds_unaccepted_connections() {
        // The kernel counts one extra connection beyond the backlog, and the
        // first SYN retransmit comes after 1 s, so an overflowing client stays
        // short of `attempts` within the 400 ms window.
        #[cfg(target_os = "linux")]
        if std::fs::read_to_string("/proc/sys/net/core/somaxconn")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .is_some_and(|max| max < 256)
        {
            eprintln!("skipping: net.core.somaxconn is below 256");
            return;
        }
        let small = connections_queued(8, 64).await;
        assert!(
            (8..64).contains(&small),
            "backlog 8 queued {small} of 64 connections"
        );
        let large = connections_queued(256, 64).await;
        assert_eq!(large, 64, "backlog 256 queued {large} of 64 connections");
    }
}
