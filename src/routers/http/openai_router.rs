//! OpenAI router implementation (reqwest-based)

use crate::config::{CircuitBreakerConfig, DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS};
use crate::core::{
    CircuitAdmission, CircuitBreaker, CircuitBreakerConfig as CoreCircuitBreakerConfig,
    CircuitState, ProbeChunk, ProbeLimit,
};
use crate::otel_http::{self, ClientRequestOptions};
use crate::protocols::spec::{
    ChatCompletionRequest, CompletionRequest, GenerateRequest, InferenceGenerateRequest,
    RerankRequest,
};
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use std::{
    any::Any,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const CLIENT_TIMEOUT: Duration = Duration::from_secs(300);

/// Router for OpenAI backend
#[derive(Debug)]
pub struct OpenAIRouter {
    /// HTTP client for upstream OpenAI-compatible API
    client: reqwest::Client,
    sse_forward_stall_timeout: Duration,
    /// Base URL for identification (no trailing slash)
    base_url: String,
    /// Circuit breaker
    circuit_breaker: CircuitBreaker,
    /// Health status
    healthy: AtomicBool,
}

impl OpenAIRouter {
    /// Create a new OpenAI router
    pub async fn new(
        base_url: String,
        circuit_breaker_config: Option<CircuitBreakerConfig>,
    ) -> Result<Self, String> {
        Self::with_stall_timeout(
            base_url,
            circuit_breaker_config,
            Duration::from_secs(DEFAULT_SSE_FORWARD_STALL_TIMEOUT_SECS),
        )
        .await
    }

    pub(crate) async fn with_stall_timeout(
        base_url: String,
        circuit_breaker_config: Option<CircuitBreakerConfig>,
        stall_timeout: Duration,
    ) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(CLIENT_TIMEOUT)
            .build()
            .map_err(|e| format!("Failed to create HTTP client: {}", e))?;

        let base_url = base_url.trim_end_matches('/').to_string();

        // Convert circuit breaker config
        let core_cb_config = circuit_breaker_config
            .map(|cb| CoreCircuitBreakerConfig {
                failure_threshold: cb.failure_threshold,
                success_threshold: cb.success_threshold,
                timeout_duration: std::time::Duration::from_secs(cb.timeout_duration_secs),
                window_duration: std::time::Duration::from_secs(cb.window_duration_secs),
            })
            .unwrap_or_default();

        let circuit_breaker = CircuitBreaker::with_config(core_cb_config);

        Ok(Self {
            client,
            sse_forward_stall_timeout: stall_timeout,
            base_url,
            circuit_breaker,
            healthy: AtomicBool::new(true),
        })
    }
}

#[async_trait]
impl super::super::WorkerManagement for OpenAIRouter {
    async fn add_worker(&self, _worker_url: &str) -> Result<String, String> {
        Err("Cannot add workers to OpenAI router".to_string())
    }

    fn remove_worker(&self, _worker_url: &str) {
        // No-op for OpenAI router
    }

    fn get_worker_urls(&self) -> Vec<String> {
        vec![self.base_url.clone()]
    }
}

#[async_trait]
impl super::super::RouterTrait for OpenAIRouter {
    fn as_any(&self) -> &dyn Any {
        self
    }

    async fn health(&self, _req: Request<Body>) -> Response {
        // Simple upstream probe: GET {base}/v1/models without auth
        let url = format!("{}/v1/models", self.base_url);
        let request = self.client.get(&url).timeout(Duration::from_secs(2));
        match otel_http::send_request(request).await {
            Ok(resp) => {
                let code = resp.status();
                // Treat success and auth-required as healthy (endpoint reachable)
                if code.is_success() || code.as_u16() == 401 || code.as_u16() == 403 {
                    (StatusCode::OK, "OK").into_response()
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        format!("Upstream status: {}", code),
                    )
                        .into_response()
                }
            }
            Err(e) => (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Upstream error: {}", e),
            )
                .into_response(),
        }
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // For OpenAI, health_generate is the same as health
        self.health(_req).await
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        let info = serde_json::json!({
            "router_type": "openai",
            "workers": 1,
            "base_url": &self.base_url
        });
        (StatusCode::OK, info.to_string()).into_response()
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        // Proxy to upstream /v1/models; forward Authorization header if provided
        let headers = req.headers();

        let url = format!("{}/v1/models", self.base_url);
        let mut upstream = self.client.get(&url);

        if let Some(auth) = headers
            .get("authorization")
            .or_else(|| headers.get("Authorization"))
        {
            upstream = upstream.header("Authorization", auth);
        }

        match otel_http::send_client_request(
            upstream,
            Some(headers),
            ClientRequestOptions {
                method: "GET",
                url: &url,
                route: Some("/v1/models"),
                request_phase: None,
            },
        )
        .await
        {
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                let content_type = res.headers().get(CONTENT_TYPE).cloned();
                match res.bytes().await {
                    Ok(body) => {
                        let mut response = Response::new(axum::body::Body::from(body));
                        *response.status_mut() = status;
                        if let Some(ct) = content_type {
                            response.headers_mut().insert(CONTENT_TYPE, ct);
                        }
                        response
                    }
                    Err(e) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Failed to read upstream response: {}", e),
                    )
                        .into_response(),
                }
            }
            Err(e) => (
                StatusCode::BAD_GATEWAY,
                format!("Failed to contact upstream: {}", e),
            )
                .into_response(),
        }
    }

    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        // Not directly supported without model param; return 501
        (
            StatusCode::NOT_IMPLEMENTED,
            "get_model_info not implemented for OpenAI router",
        )
            .into_response()
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Generate endpoint is VLLM-specific, not supported for OpenAI backend
        (
            StatusCode::NOT_IMPLEMENTED,
            "Generate endpoint not supported for OpenAI backend",
        )
            .into_response()
    }

    async fn route_inference_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &InferenceGenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Generate endpoint not supported for OpenAI backend",
        )
            .into_response()
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Held until the outcome is recorded: for a streaming 2xx, when the
        // stream ends, so a half-open circuit admits one probe at a time and
        // closes only on a stream that finished. Any early return frees it.
        let admission = match self.circuit_breaker.try_admit() {
            Ok(admission) => admission,
            Err(state) => {
                let reason = if state == CircuitState::HalfOpen {
                    "Circuit breaker half-open with a probe in flight"
                } else {
                    "Circuit breaker open"
                };
                return (StatusCode::SERVICE_UNAVAILABLE, reason).into_response();
            }
        };

        // Serialize request body, removing VLLM-only fields
        let mut payload = match serde_json::to_value(body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("Failed to serialize request: {}", e),
                )
                    .into_response();
            }
        };
        if let Some(obj) = payload.as_object_mut() {
            for key in [
                "top_k",
                "min_p",
                "min_tokens",
                "regex",
                "ebnf",
                "stop_token_ids",
                "no_stop_trim",
                "ignore_eos",
                "continue_final_message",
                "skip_special_tokens",
                "lora_path",
                "session_params",
                "separate_reasoning",
                "stream_reasoning",
                "chat_template_kwargs",
                "return_hidden_states",
                "repetition_penalty",
            ] {
                obj.remove(key);
            }
            if let Some(options) = obj
                .get_mut("stream_options")
                .and_then(serde_json::Value::as_object_mut)
            {
                options.remove("continuous_usage_stats");
            }
        }

        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut req = self.client.post(&url).json(&payload);

        // Forward Authorization header if provided
        if let Some(h) = headers {
            if let Some(auth) = h.get("authorization").or_else(|| h.get("Authorization")) {
                req = req.header("Authorization", auth);
            }
        }

        // Accept SSE when stream=true
        if body.stream {
            req = req.header("Accept", "text/event-stream");
        }

        let request = otel_http::send_client_request(
            req,
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &url,
                route: Some("/v1/chat/completions"),
                request_phase: Some("inference"),
            },
        );
        let mut admission = Some(admission);
        let record = |admission: Option<CircuitAdmission>, success| {
            if let Some(admission) = admission {
                self.circuit_breaker
                    .record_admitted_outcome(admission, success);
            }
        };
        let sent = if body.stream {
            self.circuit_breaker
                .await_stream_start(&mut admission, request, |admission| {
                    record(Some(admission), false)
                })
                .await
        } else {
            request.await
        };
        let resp = match sent {
            Ok(r) => r,
            Err(e) => {
                record(admission, false);
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Failed to contact upstream: {}", e),
                )
                    .into_response();
            }
        };

        let status = StatusCode::from_u16(resp.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        // As in the regular router: 2xx and 4xx count as success, 5xx as an
        // upstream failure.
        let upstream_ok = status.is_success() || status.is_client_error();

        if !body.stream {
            // Capture Content-Type before consuming response body
            let content_type = resp.headers().get(CONTENT_TYPE).cloned();
            match resp.bytes().await {
                Ok(body) => {
                    record(admission, upstream_ok);
                    let mut response = Response::new(axum::body::Body::from(body));
                    *response.status_mut() = status;
                    if let Some(ct) = content_type {
                        response.headers_mut().insert(CONTENT_TYPE, ct);
                    }
                    response
                }
                Err(e) => {
                    record(admission, false);
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Failed to read response: {}", e),
                    )
                        .into_response()
                }
            }
        } else {
            // A 2xx stream is judged when it ends, not by its status: a
            // stream that hangs or breaks must not close a half-open circuit.
            // Any other status is the outcome. A probe that outlives its limit
            // is settled then: a success if chunks still arrive, a failure if
            // none has for that long.
            let mut pending = admission;
            if !status.is_success() {
                record(pending.take(), upstream_ok);
            }
            let mut limit = pending
                .as_ref()
                .and_then(|admission| self.circuit_breaker.probe_limit(admission));
            let breaker = self.circuit_breaker.clone();
            // Stream SSE bytes to client, bounded by the same Router-owned queue
            // the rest of the HTTP path uses: an unbounded hand-off lets this task
            // pull from the worker faster than the client reads.
            let stream = resp.bytes_stream();
            // Bound each wait for downstream capacity, independently of stream age.
            let (forward, body_stream) = crate::backend::sse::sse_forward_channel(
                self.sse_forward_stall_timeout,
                &self.base_url,
                "/v1/chat/completions",
            );
            tokio::spawn(async move {
                let mut s = stream;
                // Some(ok) is the stream's outcome. None means the client left
                // or stopped reading first: that says nothing about upstream,
                // so the admission is dropped without an outcome, which frees
                // a half-open probe slot for the next probe.
                let outcome = loop {
                    let chunk = tokio::select! {
                        biased;
                        chunk = s.next() => chunk,
                        _ = forward.closed() => break None,
                        _ = std::future::poll_fn(|cx| match limit.as_mut() {
                            Some(limit) => limit.poll_silent(cx),
                            None => std::task::Poll::Pending,
                        }) => {
                            limit = None;
                            if let Some(admission) = pending.take() {
                                breaker.record_admitted_outcome(admission, false);
                            }
                            continue;
                        }
                    };
                    match chunk {
                        None => break Some(true),
                        Some(Ok(bytes)) => {
                            match limit.as_mut().map(ProbeLimit::on_chunk) {
                                None | Some(ProbeChunk::Undecided) => {}
                                Some(settled) => {
                                    limit = None;
                                    let admission = pending.take();
                                    if let (Some(admission), ProbeChunk::Passed) =
                                        (admission, settled)
                                    {
                                        breaker.record_admitted_outcome(admission, true);
                                    }
                                }
                            }
                            if forward.send(bytes).await != crate::backend::sse::HandOff::Sent {
                                break None;
                            }
                        }
                        Some(Err(e)) => {
                            forward.fail(format!("Stream error: {}", e));
                            break Some(false);
                        }
                    }
                };
                if let (Some(admission), Some(ok)) = (pending, outcome) {
                    breaker.record_admitted_outcome(admission, ok);
                }
            });
            let mut response = Response::new(Body::from_stream(body_stream));
            *response.status_mut() = status;
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            response
        }
    }

    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Completion endpoint not implemented for OpenAI backend
        (
            StatusCode::NOT_IMPLEMENTED,
            "Completion endpoint not implemented for OpenAI backend",
        )
            .into_response()
    }

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses endpoint not implemented for OpenAI router",
        )
            .into_response()
    }

    async fn get_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses retrieve endpoint not implemented for OpenAI router",
        )
            .into_response()
    }

    async fn cancel_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses cancel endpoint not implemented for OpenAI router",
        )
            .into_response()
    }

    async fn flush_cache(&self) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "flush_cache not supported for OpenAI router",
        )
            .into_response()
    }

    async fn get_worker_loads(&self) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "get_worker_loads not supported for OpenAI router",
        )
            .into_response()
    }

    fn router_type(&self) -> &'static str {
        "openai"
    }

    fn readiness(&self) -> Response {
        if self.healthy.load(Ordering::Acquire) && self.circuit_breaker.can_execute() {
            (StatusCode::OK, "Ready").into_response()
        } else {
            (StatusCode::SERVICE_UNAVAILABLE, "Not ready").into_response()
        }
    }

    async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &crate::protocols::spec::EmbeddingRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Embeddings endpoint not implemented for OpenAI backend",
        )
            .into_response()
    }

    async fn route_rerank(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &RerankRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Rerank endpoint not implemented for OpenAI backend",
        )
            .into_response()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::routers::{http::pd_profiling::test_support::spawn_server, RouterTrait};
    use axum::{
        body::{to_bytes, Bytes},
        http::header::{ACCEPT, AUTHORIZATION},
        routing::{get, post},
        Json, Router,
    };
    use serde_json::{json, Value};

    async fn router_for(app: Router) -> OpenAIRouter {
        let url = spawn_server(app).await;
        let mut router = OpenAIRouter::new(format!("{url}/"), None).await.unwrap();
        router.client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        router
    }

    fn authorized_request() -> Request<Body> {
        Request::builder()
            .header(AUTHORIZATION, "Bearer test")
            .body(Body::empty())
            .unwrap()
    }

    async fn read_body(response: Response) -> Bytes {
        tokio::time::timeout(Duration::from_secs(5), to_bytes(response.into_body(), 4096))
            .await
            .expect("response did not reach EOF")
            .unwrap()
    }

    #[tokio::test]
    async fn health_omits_credentials_but_models_proxies_the_upstream_error() {
        const ERROR: &str = r#"{"error":"quota exceeded"}"#;
        let app = Router::new().route(
            "/v1/models",
            get(|headers: HeaderMap| async move {
                match headers.get(AUTHORIZATION) {
                    None => StatusCode::FORBIDDEN.into_response(),
                    Some(auth) if auth == "Bearer test" => (
                        StatusCode::TOO_MANY_REQUESTS,
                        [(CONTENT_TYPE, "application/problem+json")],
                        ERROR,
                    )
                        .into_response(),
                    _ => StatusCode::BAD_REQUEST.into_response(),
                }
            }),
        );
        let router = router_for(app).await;
        let health = router.health(authorized_request()).await;
        assert_eq!(health.status(), StatusCode::OK);

        let models = router.get_models(authorized_request()).await;
        assert_eq!(models.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(models.headers()[CONTENT_TYPE], "application/problem+json");
        assert_eq!(read_body(models).await, ERROR);
    }

    #[tokio::test]
    async fn health_generate_reports_an_unavailable_upstream() {
        let app = Router::new().route("/v1/models", get(|| async { StatusCode::BAD_GATEWAY }));
        let router = router_for(app).await;
        let response = router.health_generate(Request::new(Body::empty())).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = read_body(response).await;
        assert!(std::str::from_utf8(&body).unwrap().contains("502"));
    }

    #[tokio::test]
    async fn chat_forwards_auth_and_openai_fields_without_local_options() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|headers: HeaderMap, body: Json<Value>| async move {
                if headers.get(AUTHORIZATION) == Some(&HeaderValue::from_static("Bearer test")) {
                    body.into_response()
                } else {
                    StatusCode::UNAUTHORIZED.into_response()
                }
            }),
        );
        let router = router_for(app).await;
        let input = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 32,
            "top_k": 5,
            "stop_token_ids": [7],
            "lora_path": "local-adapter",
            "session_params": {"id": "local-session"},
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let request = serde_json::from_value(input.clone()).unwrap();
        let response = router
            .route_chat(Some(authorized_request().headers()), &request, None)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
        let forwarded: Value = serde_json::from_slice(&read_body(response).await).unwrap();
        for key in ["model", "messages", "max_completion_tokens"] {
            assert_eq!(forwarded[key], input[key], "{key}");
        }
        for key in [
            "top_k",
            "stop_token_ids",
            "lora_path",
            "session_params",
            "chat_template_kwargs",
        ] {
            assert!(forwarded.get(key).is_none(), "forwarded {key}");
        }
    }

    #[tokio::test]
    async fn streaming_chat_requests_sse_and_preserves_frame_bytes() {
        const EVENTS: &str = "data: {\"text\":\"你好\"}\r\n\r\ndata: [DONE]\n\n";
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                if headers.get(ACCEPT) == Some(&HeaderValue::from_static("text/event-stream"))
                    && body["stream"] == true
                {
                    EVENTS.into_response()
                } else {
                    StatusCode::NOT_ACCEPTABLE.into_response()
                }
            }),
        );
        let router = router_for(app).await;
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }))
        .unwrap();
        let response = router.route_chat(None, &request, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
        assert_eq!(read_body(response).await, EVENTS);
    }

    #[tokio::test]
    async fn failed_chat_requests_open_the_breaker_at_the_configured_threshold() {
        // Fail request construction deterministically without a DNS or connect attempt.
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        };
        let router = OpenAIRouter::new("http://[".into(), Some(config))
            .await
            .unwrap();
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        for _ in 0..2 {
            assert_eq!(router.readiness().status(), StatusCode::OK);
            let response = router.route_chat(None, &request, None).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
        assert_eq!(router.readiness().status(), StatusCode::SERVICE_UNAVAILABLE);
        let response = router.route_chat(None, &request, None).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(read_body(response).await, "Circuit breaker open");
    }
}
