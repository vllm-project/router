//! HTTP serial and concurrent dispatch, including transfer cancellation.
use super::*;
use std::future::Future;

async fn prepare_before_dispatch<T>(
    deadline: Option<tokio::time::Instant>,
    prepare: impl Future<Output = T>,
) -> Result<T, PdRequestError> {
    let Some(deadline) = deadline else {
        return Ok(prepare.await);
    };
    pd_program_adapter::within_queue_deadline(deadline, prepare)
        .await
        .map_err(|_| PdRequestError::ProgramQueueTimeout)
}

// A 2xx Prefill only succeeds once its required handoff has been validated.
fn record_prefill<T>(outcome: Option<WorkerOutcome>, result: &Result<T, PdDispatchError>) {
    if let Some(outcome) = outcome {
        match result {
            Ok(_) => outcome.record(true),
            Err(PdDispatchError::Http { response, .. }) => {
                outcome.record(response.status().is_client_error())
            }
            Err(PdDispatchError::Classified(
                PdRequestError::Internal(_) | PdRequestError::ProgramQueueTimeout,
            )) => {}
            Err(_) => outcome.record(false),
        }
    }
}

impl PdRuntime {
    /// Two-stage request processing for vLLM disaggregated mode
    ///
    /// Admission already reserved P and pending D. Dispatch drives independent
    /// Stage transitions; D occupancy follows response-body ownership. The
    /// Program path additionally holds its P admission permit for the call.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn process_vllm_two_stage_request(
        &self,
        request: Value,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        program_prefill: Option<ProgramPrefill>,
        commit: Option<&DecodeCommitInput>,
    ) -> Result<Response, PdRequestError> {
        if program_prefill.is_none() {
            let bypass_request = (&request, path, headers);
            let workers = (&prefill_worker, &decode_worker);
            let bypass = self.try_prefill_bypass(bypass_request, workers, &attempt, commit, None);
            if let Some(response) = bypass.await {
                return Ok(response);
            }
        }
        let mut metrics = RequestMetrics::new(path);
        let mut profiling = RequestProfiling::default();
        let result = self
            .dispatch_http_pair(
                request,
                prefill_worker.clone(),
                decode_worker.clone(),
                path,
                headers,
                attempt.clone(),
                program_prefill,
                commit,
                &mut metrics,
                &mut profiling,
            )
            .await;
        if let Some(observer) = attempt.kv_observation() {
            match &result {
                Err(PdDispatchError::Classified(PdRequestError::ProgramQueueTimeout)) => {}
                Err(PdDispatchError::Http { response, .. }) => observe_unavailable(
                    observer,
                    response.status(),
                    UnavailableReason::BackendError,
                ),
                Err(_) => observe_unavailable(
                    observer,
                    StatusCode::BAD_GATEWAY,
                    UnavailableReason::RequestError,
                ),
                Ok(response) if !response.status().is_success() => observe_unavailable(
                    observer,
                    response.status(),
                    UnavailableReason::BackendError,
                ),
                _ => {}
            }
        }
        match result {
            Ok(response) => Ok(response),
            Err(error) => {
                // Sequential routing may commit to a different Decode after P.
                let decode_base = attempt
                    .decode_endpoint()
                    .map(|endpoint| endpoint.http_url)
                    .unwrap_or_else(|| decode_worker.base_url().to_owned());
                attempt.release();
                metrics.record_failure(&error, prefill_worker.base_url(), &decode_base);
                // Keep worker identity in local logs, separate from the public error
                // envelope and the OpenTelemetry targets.
                debug!(
                    prefill_worker = prefill_worker.base_url(),
                    decode_worker = decode_base.as_str(),
                    details = ?error,
                    "P/D dispatch failed"
                );
                // Capture the body while both stops run under their own deadlines.
                // A draining Mooncake peer owns its profile separately.
                let (resolved, _, _) = tokio::join!(
                    error.resolve(),
                    self.profiler
                        .stop(prefill_worker.base_url(), profiling.prefill),
                    self.profiler.stop(&decode_base, profiling.decode),
                );
                Err(resolved)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn dispatch_http_pair(
        &self,
        original_request: Value,
        prefill_worker: Arc<dyn Worker>,
        mut decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        program_prefill: Option<ProgramPrefill>,
        commit: Option<&DecodeCommitInput>,
        request_metrics: &mut RequestMetrics<'_>,
        profiling: &mut RequestProfiling,
    ) -> Result<Response, PdDispatchError> {
        debug!("ENTERED process_vllm_two_stage_request method");
        if crate::backend::is_grpc_url(prefill_worker.url()) {
            return Ok((
                StatusCode::BAD_REQUEST,
                format!(
                    "gRPC P/D workers support /v1/chat/completions and /v1/completions, not {path}"
                ),
            )
                .into_response());
        }
        if !original_request.is_object() {
            return Ok((
                StatusCode::BAD_REQUEST,
                "Request body must be a JSON object",
            )
                .into_response());
        }
        let deadline = program_prefill.as_ref().map(|program| program.deadline);
        // One kv_transfer_params describes one engine request's KV; vLLM answers
        // with the first prompt's and applies it to every prompt in Decode.
        if self.skip_copied_completion_prefill(path, &original_request, prefill_worker.as_ref()) {
            // Prefill never runs: drop any Program Prefill permit and keep the
            // queue deadline.
            drop(program_prefill);
            return self
                .dispatch_decode_only(
                    original_request,
                    decode_worker,
                    path,
                    headers,
                    &attempt,
                    commit,
                    deadline,
                    request_metrics,
                    profiling,
                )
                .await;
        }

        // The encoder rewrites the body before dispatch, but a deferred
        // commitment scores the request the client sent: `prepare_decode_inputs`
        // tokenizes from it, and the rewritten body carries `*_embeds` parts and
        // `ec_transfer_params` instead of media. Only a deferred EPD request
        // pays for the copy.
        let client_request =
            (path == "/v1/chat/completions" && self.epd.is_some() && commit.is_some())
                .then(|| original_request.clone());
        // The encoder stage must run before the NIXL concurrent fast path:
        // once a push identity is cached, try_build_concurrent_requests
        // returns early, and multimodal requests reaching P/D without
        // published embeddings break encoder-disaggregated workers.
        let (original_request, mut ec_transfers) = if path == "/v1/chat/completions" {
            if let Some(epd) = &self.epd {
                let api_key = self.worker_api_key();
                let preparing = epd.prepare(
                    &self.http_client,
                    original_request,
                    prefill_worker.url(),
                    headers,
                    api_key.as_deref(),
                );
                match prepare_before_dispatch(deadline, preparing).await {
                    Ok(Ok(prepared)) => prepared,
                    Ok(Err(error)) => return Ok(error.into_response()),
                    Err(error) => return Err(error.into()),
                }
            } else {
                (original_request, None)
            }
        } else {
            (original_request, None)
        };

        // A deferred commitment owns the decode target, so it must stay on the
        // sequential path: the concurrent plan is built from the provisional
        // handle before any commit, and would dispatch an uncharged decode.
        if commit.is_none() {
            if let Some((prefill_request, decode_request, request_id)) = self
                .try_build_concurrent_requests(
                    &original_request,
                    &prefill_worker,
                    &decode_worker,
                    path,
                )
                .await
            {
                return self
                    .process_concurrent_two_stage(
                        ConcurrentDispatch {
                            prefill_request,
                            decode_request,
                            prefill_worker,
                            decode_worker,
                            request_id,
                        },
                        path,
                        headers,
                        ec_transfers,
                        attempt,
                        program_prefill,
                        request_metrics,
                        profiling,
                    )
                    .await;
            }
        }

        debug!(
            "Prefill worker: {}, Decode worker: {}, Path: {}",
            prefill_worker.url(),
            decode_worker.url(),
            path
        );

        let prefill_zmq_addr = self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill);
        let decode_zmq_addr = self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode);
        let request_id = Self::generate_vllm_request_id(&prefill_zmq_addr, &decode_zmq_addr);

        debug!("Generated vLLM request ID: {}", request_id);
        debug!("🔍 vLLM Proxy Comparison:");
        debug!("  📋 vLLM Proxy Request ID format: ___prefill_addr_{{zmq_addr}}___decode_addr_{{zmq_addr}}_{{uuid}}");
        debug!("  📋 Our Request ID format: ___prefill_addr_{{http_addr}}___decode_addr_{{http_addr}}_{{uuid}}");
        debug!("  📋 vLLM Proxy headers: Authorization: Bearer $OPENAI_API_KEY, X-Request-Id: {{request_id}}");
        debug!(
            "  📋 Our headers: Authorization: Bearer $OPENAI_API_KEY, X-Request-Id: {{request_id}}"
        );

        // Stage 1: Prepare prefill request with max_tokens=1 and kv_transfer_params
        let mut prefill_request = Self::prepare_prefill_request(original_request.clone(), path);

        // Generate a connector-specific transfer_id
        let transfer_id = self.generate_transfer_id();

        // Add kv_transfer_params for KV connector support at top level
        let decode_base_url = decode_worker.base_url().to_string();
        prefill_request["kv_transfer_params"] = self
            .build_prefill_kv_transfer_params(
                transfer_id.as_deref(),
                Some(&decode_base_url),
                decode_worker.dp_size(),
                decode_worker.dp_rank(),
            )
            .map_err(|_| {
                PdRequestError::Internal(InternalErrorReason::MoriIoTransferModeMissing)
            })?;

        debug!(
            "Added kv_transfer_params to prefill request for {:?} connector",
            self.kv_connector
        );

        // Use endpoint_url() to get the base URL without @rank suffix,
        // avoiding IPv6+DP URL corruption (same fix as Router and PdRouterBase)
        let prefill_base_url = prefill_worker.base_url().to_string();
        let prefill_dp_rank = prefill_worker.dp_rank();
        let prefill_url = prefill_worker.endpoint_url(path);

        debug!(
            "🚀 vLLM Stage 1 - Prefill: {} with request_id: {}",
            prefill_url, request_id
        );
        if let Some(rank) = prefill_dp_rank {
            debug!("📤 Prefill request headers: Authorization=Bearer [REDACTED], X-Request-Id={}, X-data-parallel-rank={}", request_id, rank);
        } else {
            debug!(
                "📤 Prefill request headers: Authorization=Bearer [REDACTED], X-Request-Id={}",
                request_id
            );
        }
        debug!(
            "📤 Prefill request payload: {}",
            serde_json::to_string_pretty(&prefill_request).unwrap_or_default()
        );

        let dispatch = attempt.dispatch_span(KvDecisionStage::Prefill);
        let prepared = prepare_before_dispatch(deadline, async {
            profiling.prefill = self.profiler.start(&prefill_base_url).await;
            let worker_api_key = self.worker_api_key();
            let builder = self
                .pd_router
                .client
                .post(&prefill_url)
                .header("Content-Type", "application/json")
                .header("X-Request-Id", &request_id)
                .json(&prefill_request);
            let builder = header_utils::apply_forwarded_request_headers(
                builder,
                headers,
                header_utils::ForwardedRequestHeaders {
                    api_key: worker_api_key.as_deref(),
                    dp_rank: prefill_dp_rank,
                    identity_encoding: true,
                    body_reencoded: true,
                    router_owned: &["x-request-id"],
                },
            );
            dispatch.in_scope(|| {
                otel_http::prepare_client_request(
                    builder,
                    headers,
                    ClientRequestOptions {
                        method: "POST",
                        url: &prefill_url,
                        route: Some(path),
                        request_phase: Some("prefill"),
                    },
                )
                .with_error_description(pd_error_description)
            })
        })
        .await;
        let prefill_outcome = self.stage_outcome(prefill_worker.clone());
        let prefill_response = match prepared {
            Ok(prepared) => prepared.send().instrument(dispatch).await,
            Err(error) => {
                self.profiler
                    .stop_detached(&prefill_base_url, profiling.prefill.take());
                return Err(error.into());
            }
        };
        let prefill_result = self
            .finish_prefill_response(
                prefill_response,
                &prefill_base_url,
                &attempt,
                &mut profiling.prefill,
                program_prefill.and_then(|program| program.permit),
            )
            .await
            .and_then(|bytes| {
                let json: Value = serde_json::from_slice(&bytes)
                    .map_err(|_| PdRequestError::protocol(PdPhase::Prefill))?;
                if self.missing_mooncake_v2_handoff(&json) {
                    return Err(PdRequestError::InvalidMooncakeHandoff.into());
                }
                if self.epd.is_some()
                    && !matches!(self.kv_connector, KvConnector::Mooncake)
                    && !matches!(self.moriio_transfer_mode(), Some(MoriIOTransferMode::Write))
                    && !json.get("kv_transfer_params").is_some_and(Value::is_object)
                {
                    return Err(PdRequestError::protocol(PdPhase::Prefill).into());
                }
                Ok(json)
            });
        record_prefill(prefill_outcome, &prefill_result);
        if matches!(
            prefill_result,
            Err(PdDispatchError::Classified(
                PdRequestError::InvalidMooncakeHandoff
            ))
        ) {
            // Keep the existing backend-error observation and skip Decode.
            request_metrics.record();
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            return Ok(PdRequestError::InvalidMooncakeHandoff.into_response());
        }
        let prefill_response_json = prefill_result?;

        // The Prefill response is the first point where a deferred decode
        // target can be chosen against live state without delaying dispatch:
        // the decode request body is built from this same response.
        if let Some(commit) = commit {
            let pinned = self.prefill_pinned_to_provisional(
                prefill_worker.as_ref(),
                Some(&prefill_response_json),
            );
            // Score the refresh against the client body, not the encoder
            // output; without EPD the two are the same value.
            let request = commit_scoring_body(client_request.as_ref(), &original_request);
            match self
                .select_and_commit_decode(&attempt, commit, request, headers, pinned)
                .await
            {
                Ok(worker) => decode_worker = worker,
                Err((status, message)) => {
                    RouterMetrics::record_pd_error("server_selection");
                    request_metrics.record();
                    return Ok((status, message).into_response());
                }
            }
        }

        // Prefill succeeded and consumed the embeddings; the pending EC
        // transfers are now owned by the decode phase, so disarm the
        // cancel-on-abandon guard.
        if let Some(transfers) = ec_transfers.as_mut() {
            transfers.disarm();
        }

        // Stop profiling on prefill server after its work is done

        // P work is complete. D remains pending until its HTTP dispatch.

        debug!("✅ vLLM Stage 1 completed, starting Stage 2 - Decode");

        // Stage 2: Prepare decode request with kv_transfer_params
        let mut decode_request = original_request.clone();
        if self.epd.is_some() {
            // D receives the prompt layout and KV, not P's EC reservations.
            if let Some(obj) = decode_request.as_object_mut() {
                obj.remove("ec_transfer_params");
            }
        }
        if let Some(params) = self.build_decode_kv_transfer_params(
            prefill_worker.as_ref(),
            Some(&prefill_response_json),
            transfer_id.as_deref(),
            Some(&request_id),
        ) {
            decode_request["kv_transfer_params"] = params;
        } else {
            warn!(
                "No kv_transfer_params for prefill {}, decode will proceed without them",
                prefill_base_url
            );
        }

        // Use endpoint_url() to get the base URL without @rank suffix,
        // avoiding IPv6+DP URL corruption (same fix as Router and PdRouterBase)
        let decode_base_url = decode_worker.base_url().to_string();
        let decode_dp_rank = decode_worker.dp_rank();
        let decode_url = decode_worker.endpoint_url(path);

        debug!(
            "🚀 vLLM Stage 2 - Decode: {} with request_id: {}",
            decode_url, request_id
        );
        if let Some(rank) = decode_dp_rank {
            debug!("📤 Decode request headers: Authorization=Bearer [REDACTED], X-Request-Id={}, X-data-parallel-rank={}", request_id, rank);
        } else {
            debug!(
                "📤 Decode request headers: Authorization=Bearer [REDACTED], X-Request-Id={}",
                request_id
            );
        }
        debug!(
            "📤 Decode request payload: {}",
            serde_json::to_string_pretty(&decode_request).unwrap_or_default()
        );

        // Start profiling on decode server
        profiling.decode = self.profiler.start(&decode_base_url).await;

        attempt.begin_decode();
        let target = (decode_worker, decode_url.as_str());
        let sent = self.send_http_decode(target, &request_id, (&decode_request, path, headers));
        let decode_response = match sent
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
            .await
        {
            Ok(resp) => resp,
            Err(e) => {
                attempt.finish_decode();
                RouterMetrics::record_pd_prefill_request(&prefill_base_url);
                return Err(PdRequestError::from_reqwest(PdPhase::Decode, e).into());
            }
        };

        self.handle_decode_response(
            decode_response,
            Some(&prefill_response_json),
            DecodeResponseContext {
                path,
                prefill_http: &prefill_base_url,
                decode_http: &decode_base_url,
                decode_base_url: &decode_base_url,
                profiling: &mut profiling.decode,
                request: &original_request,
            },
            &attempt,
            request_metrics,
        )
        .await
    }

    /// Decode copies the Prefill response's kv_transfer_params, which vLLM fills
    /// from the first prompt. NIXL push pairs each prompt by transfer_id from a
    /// cached identity. Mooncake and MoRI-IO WRITE do that pairing on vLLM 0.36.0
    /// and later (`_set_prompt_transfer_id`); older engines share the router's
    /// one transfer_id, so those batches stay Decode-only until a version check.
    pub(in crate::routers::http::vllm_pd_router) fn decode_copies_prefill_handoff(
        &self,
        prefill_worker: &dyn Worker,
    ) -> bool {
        match self.kv_connector {
            KvConnector::Nixl => self
                .get_nixl_push_identity(prefill_worker.base_url(), prefill_worker.dp_rank())
                .is_none(),
            KvConnector::MoriIO | KvConnector::MooncakeV2 | KvConnector::Mooncake => true,
        }
    }

    /// Completions with more than one engine request skip Prefill when Decode
    /// would copy one handoff. Program uses this before `reserve_prefill`.
    pub(super) fn skip_copied_completion_prefill(
        &self,
        path: &str,
        request: &Value,
        prefill_worker: &dyn Worker,
    ) -> bool {
        path == "/v1/completions"
            && pd_program_adapter::completion_prompt_count(request) > 1
            && self.decode_copies_prefill_handoff(prefill_worker)
    }

    /// Release P and send the request to Decode without a KV handoff, as the
    /// prefill bypass does. Decode computed every prompt, so its usage stands.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_decode_only(
        &self,
        mut request: Value,
        mut decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: &PdAttempt,
        commit: Option<&DecodeCommitInput>,
        deadline: Option<tokio::time::Instant>,
        request_metrics: &mut RequestMetrics<'_>,
        profiling: &mut RequestProfiling,
    ) -> Result<Response, PdDispatchError> {
        debug!("vLLM P/D: several completion prompts cannot share one KV handoff; Decode only");
        attempt.finish_prefill();
        if let Some(observation) = attempt.kv_observation() {
            observation.record_once(Err(UnavailableReason::PdUsageNotComparable));
        }
        if let Some(object) = request.as_object_mut() {
            object.remove("kv_transfer_params");
        }
        // Decode is this request's first dispatch, so the Program queue
        // deadline covers its preparation as it covers Prefill's on P/D.
        let prepared = prepare_before_dispatch(deadline, async {
            if let Some(commit) = commit {
                decode_worker = self
                    .select_and_commit_decode(attempt, commit, &request, headers, false)
                    .await?;
            }
            profiling.decode = self.profiler.start(decode_worker.base_url()).await;
            Ok::<_, (StatusCode, String)>(())
        })
        .await;
        match prepared {
            Ok(Ok(())) => {}
            Ok(Err((status, message))) => {
                RouterMetrics::record_pd_error("server_selection");
                request_metrics.record();
                return Ok((status, message).into_response());
            }
            Err(error) => {
                self.profiler
                    .stop_detached(decode_worker.base_url(), profiling.decode.take());
                return Err(error.into());
            }
        }
        let base = decode_worker.base_url().to_owned();
        let url = decode_worker.endpoint_url(path);
        attempt.begin_decode();
        let id = Uuid::new_v4().to_string();
        let target = (decode_worker, url.as_str());
        let response = self
            .send_http_decode(target, &id, (&request, path, headers))
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
            .await
            .map_err(|error| {
                attempt.finish_decode();
                PdRequestError::from_reqwest(PdPhase::Decode, error)
            })?;
        request_metrics.record();
        RouterMetrics::record_pd_decode_request(&base);
        let status = response.status();
        if !status.is_success() {
            RouterMetrics::record_pd_decode_error(&base);
            attempt.finish_decode();
            return Err(PdDispatchError::http(PdPhase::Decode, response));
        }
        self.profiler.stop_detached(&base, profiling.decode.take());
        let mut response_headers = header_utils::preserve_response_headers(response.headers());
        response_headers.remove(http::header::CONTENT_LENGTH);
        let body = if request["stream"] == true {
            Body::from_stream(decode_stream(WorkerOutcome::decode_body(response)))
        } else {
            match read_response_body(response, PD_BUFFERED_BODY_LIMIT_BYTES)
                .await
                .map_err(|error| PdRequestError::from_reqwest(PdPhase::Decode, error))?
            {
                ResponseBody::Buffered(bytes) => {
                    attempt.finish_decode();
                    Body::from(bytes)
                }
                ResponseBody::Passthrough(body) => body,
            }
        };
        response_with_body(status, &response_headers, body).map_err(Into::into)
    }

    /// Static Mooncake can fail either leg first. Transfer the unfinished
    /// leg and its profile to the drain so the error path releases only its own load.
    async fn overlap_mooncake<F>(
        &self,
        (prefill, prefill_base, prefill_permit): (F, &str, Option<OwnedSemaphorePermit>),
        prefill_outcome: Option<WorkerOutcome>,
        (decode, decode_base): (F, &str),
        merge_logprobs: bool,
        attempt: &PdAttempt,
        profiling: &mut RequestProfiling,
    ) -> Result<(Option<Value>, reqwest::Response), PdDispatchError>
    where
        F: std::future::Future<Output = reqwest::Result<reqwest::Response>> + Send + 'static,
    {
        let base = prefill_base.to_owned();
        let pending = attempt.clone();
        let mut p = Box::pin(async move {
            Self::consume_prefill_response(prefill.await, &base, &pending, prefill_permit).await
        });
        let mut d = Box::pin(decode);
        let (prefill_result, early_decode) = tokio::select! {
            result = &mut p => (result, None),
            result = &mut d => {
                if !result.as_ref().is_ok_and(|response| response.status().is_success()) {
                    let profiler = self.profiler.clone();
                    let generation = profiling.prefill.take();
                    let url = prefill_base.to_owned();
                    attempt.drain_leg(Stage::Prefill, async move {
                        drop(p.await);
                        profiler.stop(&url, generation).await;
                    });
                    return result.map(|response| (None, response))
                        .map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e).into());
                }
                (p.await, Some(result))
            }
        };
        let validated = prefill_result.and_then(|bytes| {
            self.profiler
                .stop_detached(prefill_base, profiling.prefill.take());
            mooncake_prefill_fields(&bytes, merge_logprobs)
                .map_err(|_| PdRequestError::protocol(PdPhase::Prefill).into())
        });
        record_prefill(prefill_outcome, &validated);
        let decode_result = async move {
            match early_decode {
                Some(response) => response,
                None => d.await,
            }
        };
        match validated {
            Ok(json) => {
                let response = decode_result
                    .await
                    .map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?;
                Ok((Some(json), response))
            }
            Err(error) => {
                let profiler = self.profiler.clone();
                let generation = profiling.decode.take();
                let url = decode_base.to_owned();
                let pending = attempt.clone();
                attempt.drain_leg(Stage::Decode, async move {
                    if let Ok(mut response) = decode_result.await {
                        while let Ok(Some(_)) = response.chunk().await {}
                    }
                    pending.finish_decode();
                    profiler.stop(&url, generation).await;
                });
                Err(error)
            }
        }
    }

    /// Concurrent dispatch owns the P admission permit until the P body ends.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn process_concurrent_two_stage(
        &self,
        dispatch: ConcurrentDispatch,
        path: &str,
        headers: Option<&HeaderMap>,
        mut ec_transfers: Option<crate::routers::http::epd::EcTransferGuard>,
        attempt: PdAttempt,
        program_prefill: Option<ProgramPrefill>,
        request_metrics: &mut RequestMetrics<'_>,
        profiling: &mut RequestProfiling,
    ) -> Result<Response, PdDispatchError> {
        let ConcurrentDispatch {
            prefill_request,
            decode_request,
            prefill_worker,
            decode_worker,
            request_id,
        } = dispatch;
        let prefill_base_url = prefill_worker.base_url().to_string();
        let prefill_dp_rank = prefill_worker.dp_rank();
        let decode_base_url = decode_worker.base_url().to_string();
        let decode_dp_rank = decode_worker.dp_rank();
        let prefill_url = prefill_worker.endpoint_url(path);
        let decode_url = decode_worker.endpoint_url(path);
        let worker_api_key = self.worker_api_key();
        let prepare_stage =
            |stage: KvDecisionStage, url: &str, rank: Option<usize>, request: &Value| {
                let builder = self
                    .pd_router
                    .client
                    .post(url)
                    .header("Content-Type", "application/json")
                    .header("X-Request-Id", request_id.as_str())
                    .json(request);
                let builder = header_utils::apply_forwarded_request_headers(
                    builder,
                    headers,
                    header_utils::ForwardedRequestHeaders {
                        api_key: worker_api_key.as_deref(),
                        dp_rank: rank,
                        identity_encoding: true,
                        body_reencoded: true,
                        router_owned: &["x-request-id"],
                    },
                );
                let dispatch = attempt.dispatch_span(stage);
                let prepared = dispatch.in_scope(|| {
                    otel_http::prepare_client_request(
                        builder,
                        headers,
                        ClientRequestOptions {
                            method: "POST",
                            url,
                            route: Some(path),
                            request_phase: Some(stage.as_str()),
                        },
                    )
                    .with_error_description(pd_error_description)
                });
                prepared.send().instrument(dispatch)
            };

        let deadline = program_prefill.as_ref().map(|program| program.deadline);
        let prepared = prepare_before_dispatch(deadline, async {
            profiling.prefill = self.profiler.start(&prefill_base_url).await;
            profiling.decode = self.profiler.start(&decode_base_url).await;
            let prefill = prepare_stage(
                KvDecisionStage::Prefill,
                &prefill_url,
                prefill_dp_rank,
                &prefill_request,
            );
            let decode = prepare_stage(
                KvDecisionStage::Decode,
                &decode_url,
                decode_dp_rank,
                &decode_request,
            );
            (prefill, decode)
        })
        .await;
        let (prefill, decode) = match prepared {
            Ok(legs) => legs,
            Err(error) => {
                self.profiler
                    .stop_detached(&prefill_base_url, profiling.prefill.take());
                self.profiler
                    .stop_detached(&decode_base_url, profiling.decode.take());
                return Err(error.into());
            }
        };
        let prefill_outcome = self.stage_outcome(prefill_worker);
        let decode_outcome = self.stage_outcome(decode_worker);
        attempt.begin_decode();
        let prefill_permit = program_prefill.and_then(|program| program.permit);
        let mut result = if self.kv_connector == KvConnector::Mooncake {
            self.overlap_mooncake(
                (prefill, &prefill_base_url, prefill_permit),
                prefill_outcome,
                (decode, &decode_base_url),
                decode_request.get("stream").and_then(Value::as_bool) != Some(true)
                    && needs_logprobs_merge(&decode_request),
                &attempt,
                profiling,
            )
            .await
        } else {
            let prefill_fut = async {
                let result = self
                    .finish_prefill_response(
                        prefill.await,
                        &prefill_base_url,
                        &attempt,
                        &mut profiling.prefill,
                        prefill_permit,
                    )
                    .await;
                record_prefill(prefill_outcome, &result);
                result
            };
            // Only expand the optional JSON once both legs have completed.
            prefill_first(prefill_fut, decode)
                .await
                .map(|(bytes, response)| (serde_json::from_slice::<Value>(&bytes).ok(), response))
        };
        // E/P/D always gates Decode errors on Prefill. Mooncake overlap is static only.
        let decode_failed = matches!(&result, Err(PdDispatchError::Classified(e)) if matches!(e.phase(), Some(PdPhase::Decode)));
        // A failed Prefill can itself break a pending Decode. Ignore the
        // discarded peer rather than opening both circuits for one failure.
        if let Some(outcome) = decode_outcome {
            match &mut result {
                Ok((_, response)) => outcome.decode_response(response),
                Err(PdDispatchError::Classified(PdRequestError::Transport(_))) if decode_failed => {
                    outcome.record(false)
                }
                _ => {}
            }
        }
        // Disarm only after the join: a client that leaves while Decode has
        // not answered still cancels the EC transfers.
        if result.is_ok() || decode_failed {
            if let Some(transfers) = ec_transfers.as_mut() {
                transfers.disarm();
            }
        }
        if decode_failed {
            // The race has dropped local sends/responses. The wrapper owns
            // load release, profiling cleanup, and deferred body capture.
            RouterMetrics::record_pd_prefill_request(&prefill_base_url);
        }
        let (prefill_response_json, decode_response) = result?;
        if let Some(json) = prefill_response_json.as_ref() {
            self.maybe_cache_nixl_push_identity(&prefill_base_url, prefill_dp_rank, json);
        }

        // Mooncake previously used the sequential path's full URL labels.
        let (prefill_http, decode_http) = if self.kv_connector == KvConnector::Mooncake {
            (prefill_base_url.as_str(), decode_base_url.as_str())
        } else {
            (
                prefill_base_url
                    .strip_prefix("http://")
                    .unwrap_or(&prefill_base_url),
                decode_base_url
                    .strip_prefix("http://")
                    .unwrap_or(&decode_base_url),
            )
        };

        self.handle_decode_response(
            decode_response,
            prefill_response_json.as_ref(),
            DecodeResponseContext {
                path,
                prefill_http,
                decode_http,
                decode_base_url: &decode_base_url,
                profiling: &mut profiling.decode,
                request: &decode_request,
            },
            &attempt,
            request_metrics,
        )
        .await
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn completion_prompt_count_follows_the_vllm_renderer() {
    for (request, count) in [
        (json!({"prompt": "a"}), 1),
        (json!({"prompt": ["a"]}), 1),
        (json!({"prompt": [1, 2]}), 1),
        (json!({"prompt": [[1, 2]]}), 1),
        (json!({"prompt": ["a", "b"]}), 2),
        (json!({"prompt": [[1], [2], [3]]}), 3),
        (json!({"prompt": "a", "prompt_embeds": null}), 1),
        (json!({"prompt": "a", "prompt_embeds": "AAAA"}), 2),
        (json!({"prompt": "a", "prompt_embeds": ["AAAA", "BBBB"]}), 3),
    ] {
        assert_eq!(
            pd_program_adapter::completion_prompt_count(&request),
            count,
            "{request}"
        );
    }
}
