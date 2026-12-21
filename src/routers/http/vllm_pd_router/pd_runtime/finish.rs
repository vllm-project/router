//! Finish P on body consumption and hand D occupancy to the outgoing body.
use super::*;

impl PdRuntime {
    /// Consume every prefill response with the same bound and stage cleanup.
    pub(in crate::routers::http::vllm_pd_router) async fn finish_prefill_response(
        &self,
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        prefill_profile: Option<tokio::task::Id>,
        attempt: &PdAttempt,
    ) -> Result<(StatusCode, Option<http::HeaderValue>, Bytes), PDRouterError> {
        let result = Self::consume_prefill_response(response, base, attempt).await;
        self.stop_profiling(base, prefill_profile).await;
        result
    }

    pub(super) async fn consume_prefill_response(
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        attempt: &PdAttempt,
    ) -> Result<(StatusCode, Option<http::HeaderValue>, Bytes), PDRouterError> {
        let result = async {
            let response = response.map_err(|error| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(
                        observation,
                        StatusCode::BAD_GATEWAY,
                        UnavailableReason::RequestError,
                    );
                }
                PDRouterError::NetworkError {
                    message: format!("Prefill request to {base} failed: {}", error_chain(&error)),
                }
            })?;
            let status = response.status();
            if !status.is_success() {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::BackendError);
                }
            }
            let content_type = response.headers().get(http::header::CONTENT_TYPE).cloned();
            let bytes = read_prefill_body(response, base).await.inspect_err(|_| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::ResponseError);
                }
            })?;
            Ok((status, content_type, bytes))
        }
        .await;
        attempt.finish_prefill();
        result
    }

    /// Handle the decode response shared by both sequential and concurrent dispatch paths.
    /// Stops decode profiling, records metrics, then routes to streaming, logprobs-merge,
    /// or plain full-body response depending on the original request.
    pub(in crate::routers::http::vllm_pd_router) async fn handle_decode_response(
        &self,
        decode_response: reqwest::Response,
        prefill_response_json: Option<&Value>,
        context: DecodeResponseContext<'_>,
        attempt: &PdAttempt,
    ) -> Result<Response, String> {
        let DecodeResponseContext {
            path,
            prefill_http,
            decode_http,
            decode_base_url,
            start_time,
            request,
        } = context;
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        RouterMetrics::record_pd_prefill_request(prefill_http);
        RouterMetrics::record_pd_decode_request(decode_http);
        if !decode_response.status().is_success() {
            RouterMetrics::record_pd_decode_error(decode_http);
        }
        let is_streaming = request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let needs_logprobs = request.get("logprobs").is_some()
            || request
                .get("echo")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        if is_streaming {
            finalize_decode_stream(
                decode_response,
                prefill_response_json,
                path,
                attempt.kv_observation(),
            )
        } else {
            let status = decode_response.status();
            let headers = decode_response.headers().clone();
            match read_response_body(decode_response, PD_BUFFERED_BODY_LIMIT_BYTES)
                .await
                .map_err(|error| {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::ResponseError);
                    }
                    format!("Failed to read response body from {decode_base_url}: {error}")
                })? {
                ResponseBody::Buffered(bytes) => {
                    attempt.finish_decode();
                    finalize_decode_body(
                        status,
                        headers,
                        bytes,
                        prefill_response_json,
                        path,
                        needs_logprobs,
                        attempt.kv_observation(),
                    )
                }
                ResponseBody::Passthrough(body) => {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::OversizedJson);
                    }
                    let mut headers = header_utils::preserve_response_headers(&headers);
                    headers.remove(http::header::CONTENT_LENGTH);
                    response_with_body(status, &headers, body)
                }
            }
        }
    }
}

/// Consume the only completion owned by this execution. An unpolled or
/// partially consumed response still settles through PdTrackedBody::drop.
pub(super) fn program_response(
    response: Response,
    completion: ProgramCompletion,
    streaming: bool,
    context: Option<Box<crate::routers::http::pd_warm_remote::PdResponseContext>>,
) -> Response {
    pd_program_adapter::track_response_inner(response, completion, streaming, context)
}
