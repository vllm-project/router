//! Finish P on body consumption and hand D occupancy to the outgoing body.
use super::*;
use crate::routers::http::generation_evidence;

impl PdRuntime {
    /// Leave HTTP errors unread so the caller can record the failure at headers
    /// and stop profiling concurrently with bounded body capture.
    pub(in crate::routers::http::vllm_pd_router) async fn finish_prefill_response(
        &self,
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        attempt: &PdAttempt,
        profiling: &mut Option<Uuid>,
        permit: Option<OwnedSemaphorePermit>,
    ) -> Result<Bytes, PdDispatchError> {
        let result = Self::consume_prefill_response(response, base, attempt, permit).await;
        if result.is_ok() {
            self.profiler.stop_detached(base, profiling.take());
        }
        result
    }

    pub(super) async fn consume_prefill_response(
        response: Result<reqwest::Response, reqwest::Error>,
        base: &str,
        attempt: &PdAttempt,
        permit: Option<OwnedSemaphorePermit>,
    ) -> Result<Bytes, PdDispatchError> {
        let mut result = async {
            let response = response.map_err(|error| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(
                        observation,
                        StatusCode::BAD_GATEWAY,
                        UnavailableReason::RequestError,
                    );
                }
                PdRequestError::from_reqwest(PdPhase::Prefill, error)
            })?;
            let status = response.status();
            debug!("📥 Prefill response status: {}", response.status());
            if !response.status().is_success() {
                debug!(
                    header_count = response.headers().len(),
                    "📥 Prefill response headers omitted for non-success response"
                );
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::BackendError);
                }
                return Err(PdDispatchError::http(PdPhase::Prefill, response));
            }
            debug!(
                header_count = response.headers().len(),
                headers = ?debug_headers(response.headers()),
                "📥 Prefill response headers"
            );
            let bytes = read_prefill_body(response, base).await.inspect_err(|_| {
                if let Some(observation) = attempt.kv_observation() {
                    observe_unavailable(observation, status, UnavailableReason::ResponseError);
                }
            })?;
            debug!("📥 Prefill response body size: {} bytes", bytes.len());
            Ok(bytes)
        }
        .await;
        // Only Program HTTP failures still have a P body to capture under a permit.
        // Native errors retain their header-time release.
        if let (Err(PdDispatchError::Http { prefill, .. }), Some(permit)) = (&mut result, permit) {
            *prefill = Some(attempt.hold_prefill_body(permit));
        } else {
            attempt.finish_prefill();
        }
        result
    }

    /// Record Decode headers separately from success-body processing and error capture.
    pub(in crate::routers::http::vllm_pd_router) async fn handle_decode_response(
        &self,
        decode_response: reqwest::Response,
        prefill_response_json: Option<&Value>,
        context: DecodeResponseContext<'_>,
        attempt: &PdAttempt,
        request_metrics: &mut RequestMetrics<'_>,
    ) -> Result<Response, PdDispatchError> {
        let DecodeResponseContext {
            path,
            prefill_http,
            decode_http,
            decode_worker,
            profiling,
            request,
        } = context;
        request_metrics.record();
        RouterMetrics::record_pd_prefill_request(prefill_http);
        RouterMetrics::record_pd_decode_request(decode_http);
        debug!("📥 Decode response status: {}", decode_response.status());
        if !decode_response.status().is_success() {
            debug!(
                header_count = decode_response.headers().len(),
                "📥 Decode response headers omitted for non-success response"
            );
            RouterMetrics::record_pd_decode_error(decode_http);
            attempt.finish_decode();
            return Err(PdDispatchError::http(PdPhase::Decode, decode_response));
        }
        debug!(
            header_count = decode_response.headers().len(),
            headers = ?debug_headers(decode_response.headers()),
            "📥 Decode response headers"
        );
        // Detached so the upstream timeout cannot expire while the body waits
        // for this worker's profiling lock.
        self.profiler
            .stop_detached(decode_worker.base_url(), profiling.take());
        // Credit the worker that actually served Decode, even if the registry
        // has since replaced it at the same URL.
        let evidence = generation_evidence::for_response(
            &self.pd_router.worker_registry,
            &decode_worker,
            path,
            request.get("echo").and_then(Value::as_bool) == Some(true),
            &decode_response,
        );
        let is_streaming = request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let needs_logprobs = needs_logprobs_merge(request);
        if is_streaming {
            finalize_decode_stream(
                decode_response,
                prefill_response_json,
                path,
                attempt.kv_observation(),
                evidence,
            )
            .map_err(Into::into)
        } else {
            let status = decode_response.status();
            let headers = decode_response.headers().clone();
            match read_response_body(decode_response, PD_BUFFERED_BODY_LIMIT_BYTES)
                .await
                .map_err(|error| {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::ResponseError);
                    }
                    PdRequestError::from_reqwest(PdPhase::Decode, error)
                })? {
                ResponseBody::Buffered(bytes) => {
                    attempt.finish_decode();
                    generation_evidence::observe_body(evidence, &bytes);
                    finalize_decode_body(
                        status,
                        headers,
                        bytes,
                        prefill_response_json,
                        path,
                        needs_logprobs,
                        attempt.kv_observation(),
                    )
                    .map_err(Into::into)
                }
                ResponseBody::Passthrough(body) => {
                    if let Some(observation) = attempt.kv_observation() {
                        observe_unavailable(observation, status, UnavailableReason::OversizedJson);
                    }
                    let mut headers = header_utils::preserve_response_headers(&headers);
                    headers.remove(http::header::CONTENT_LENGTH);
                    response_with_body(status, &headers, body).map_err(Into::into)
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
    path: &str,
    context: Option<Box<crate::routers::http::pd_warm_remote::PdResponseContext>>,
) -> Response {
    pd_program_adapter::track_response_inner(response, completion, streaming, path, context)
}
