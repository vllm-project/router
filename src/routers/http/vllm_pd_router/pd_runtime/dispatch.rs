//! HTTP serial and concurrent dispatch, including transfer cancellation.
use super::*;
use crate::program_scheduling::ScheduleError;
use std::future::Future;

async fn prepare_before_dispatch<T>(
    program: Option<&ProgramPrefill>,
    prepare: impl Future<Output = T>,
) -> Result<T, ScheduleError> {
    let Some(program) = program else {
        return Ok(prepare.await);
    };
    let deadline = program.deadline;
    pd_program_adapter::check_queue_deadline(deadline)?;
    let prepared = tokio::time::timeout_at(deadline, prepare)
        .await
        .map_err(|_| ScheduleError::QueueTimeout)?;
    // Tokio can return ready work when the deadline is also ready.
    pd_program_adapter::check_queue_deadline(deadline)?;
    Ok(prepared)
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
                let api_key = std::env::var("OPENAI_API_KEY").ok();
                let preparing = epd.prepare(
                    &self.http_client,
                    original_request,
                    prefill_worker.url(),
                    headers,
                    api_key.as_deref(),
                );
                match prepare_before_dispatch(program_prefill.as_ref(), preparing).await {
                    Ok(Ok(prepared)) => prepared,
                    Ok(Err(error)) => return Ok(error.into_response()),
                    Err(error) => return Ok(pd_program_adapter::error_response(error)),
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
        if self.kv_connector == KvConnector::MooncakeV2 && path == "/v1/responses" {
            // vLLM Responses exposes stop controls but no min_tokens.
            prefill_request["ignore_eos"] = json!(true);
            prefill_request["stop"] = json!([]);
            prefill_request["stop_token_ids"] = json!([]);
        }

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
        let prepared = prepare_before_dispatch(program_prefill.as_ref(), async {
            profiling.prefill = self.profiler.start(&prefill_base_url).await;
            let builder = self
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
            let builder = dp_utils::add_dp_rank_header(builder, prefill_dp_rank);
            dispatch.in_scope(|| {
                otel_http::prepare_client_request(
                    builder.json(&prefill_request),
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
        let prefill_response = match prepared {
            Ok(prepared) => prepared.send().instrument(dispatch).await,
            Err(error) => {
                self.profiler
                    .stop_detached(&prefill_base_url, profiling.prefill.take());
                return Ok(pd_program_adapter::error_response(error));
            }
        };
        let finished_prefill = self
            .finish_prefill_response(
                prefill_response,
                &prefill_base_url,
                &attempt,
                &mut profiling.prefill,
            )
            .await;
        // Program permits cover successful Prefill body consumption, not Decode.
        drop(program_prefill);
        let prefill_bytes = finished_prefill?;
        let prefill_response_json: Value = serde_json::from_slice(&prefill_bytes)
            .map_err(|_| PdRequestError::protocol(PdPhase::Prefill))?;
        if self.missing_mooncake_v2_handoff(&prefill_response_json) {
            // Keep the existing backend-error observation and skip Decode.
            request_metrics.record();
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            return Ok(PdRequestError::InvalidMooncakeHandoff.into_response());
        }

        if self.epd.is_some()
            && !matches!(self.kv_connector, KvConnector::Mooncake)
            && !matches!(self.moriio_transfer_mode(), Some(MoriIOTransferMode::Write))
            && !prefill_response_json
                .get("kv_transfer_params")
                .is_some_and(Value::is_object)
        {
            return Err(PdRequestError::protocol(PdPhase::Prefill).into());
        }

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
        let target = (decode_url.as_str(), decode_dp_rank);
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

    /// Static Mooncake can fail either leg first. Transfer the unfinished
    /// leg and its profile to the drain so the error path releases only its own load.
    async fn overlap_mooncake<F>(
        &self,
        (prefill, prefill_base, prefill_permit): (F, &str, Option<OwnedSemaphorePermit>),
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
            let _permit = prefill_permit;
            Self::consume_prefill_response(prefill.await, &base, &pending).await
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

    /// Either leg of a cold Program push can fail while its peer is blocked.
    /// Keep the P permit through a bounded error read, after cancelling D.
    async fn program_push<F>(
        &self,
        prefill: F,
        decode: F,
        base: &str,
        permit: OwnedSemaphorePermit,
        attempt: &PdAttempt,
        profiling: &mut RequestProfiling,
    ) -> Result<(Option<Value>, reqwest::Response), PdDispatchError>
    where
        F: std::future::Future<Output = reqwest::Result<reqwest::Response>>,
    {
        let mut p = Box::pin(async {
            let response = match prefill.await {
                Ok(response) if !response.status().is_success() => {
                    return Err(PdDispatchError::http(PdPhase::Prefill, response));
                }
                other => other,
            };
            self.finish_prefill_response(response, base, attempt, &mut profiling.prefill)
                .await
        });
        let mut d = Box::pin(decode);
        let (result, early_decode) = tokio::select! {
            biased;
            result = &mut p => (result, None),
            response = &mut d => {
                let response = response.map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?;
                if !response.status().is_success() {
                    return Ok((None, response));
                }
                (p.await, Some(response))
            }
        };
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(early_decode);
                drop(d);
                attempt.finish_decode();
                return Err(error.resolve().await.into());
            }
        };
        drop(permit);
        let response = match early_decode {
            Some(response) => response,
            None => d
                .await
                .map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?,
        };
        Ok((serde_json::from_slice(&bytes).ok(), response))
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
        let auth = format!(
            "Bearer {}",
            std::env::var("OPENAI_API_KEY").unwrap_or_default()
        );
        let prepare_stage =
            |stage: KvDecisionStage, url: &str, rank: Option<usize>, request: &Value| {
                let builder = dp_utils::add_dp_rank_header(
                    self.pd_router
                        .client
                        .post(url)
                        .header("Content-Type", "application/json")
                        .header("Authorization", auth.as_str())
                        .header("X-Request-Id", request_id.as_str()),
                    rank,
                );
                let dispatch = attempt.dispatch_span(stage);
                let prepared = dispatch.in_scope(|| {
                    otel_http::prepare_client_request(
                        builder.json(request),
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

        let prepared = prepare_before_dispatch(program_prefill.as_ref(), async {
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
                return Ok(pd_program_adapter::error_response(error));
            }
        };
        attempt.begin_decode();
        let mut prefill_permit = program_prefill.map(|program| program.permit);
        let result = if self.kv_connector == KvConnector::Mooncake {
            self.overlap_mooncake(
                (prefill, &prefill_base_url, prefill_permit),
                (decode, &decode_base_url),
                decode_request.get("stream").and_then(Value::as_bool) != Some(true)
                    && needs_logprobs_merge(&decode_request),
                &attempt,
                profiling,
            )
            .await
        } else if let Some(permit) = prefill_permit.take_if(|_| ec_transfers.is_none()) {
            self.program_push(
                prefill,
                decode,
                &prefill_base_url,
                permit,
                &attempt,
                profiling,
            )
            .await
        } else {
            let prefill_fut = async {
                let _permit = prefill_permit;
                self.finish_prefill_response(
                    prefill.await,
                    &prefill_base_url,
                    &attempt,
                    &mut profiling.prefill,
                )
                .await
            };
            // Only expand the optional JSON once both legs have completed.
            prefill_first(prefill_fut, decode)
                .await
                .map(|(bytes, response)| (serde_json::from_slice::<Value>(&bytes).ok(), response))
        };
        // E/P/D always gates Decode errors on Prefill. Mooncake overlap is static only.
        let decode_failed = matches!(&result, Err(PdDispatchError::Classified(e)) if matches!(e.phase(), Some(PdPhase::Decode)));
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
