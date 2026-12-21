//! HTTP serial and concurrent dispatch, including transfer cancellation.
use super::*;

impl PdRuntime {
    /// Two-stage request processing for vLLM disaggregated mode
    ///
    /// Admission already reserved P and pending D. Dispatch drives independent
    /// Stage transitions; D occupancy follows response-body ownership. The
    /// Program path additionally holds its P admission permit for the call.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn process_vllm_two_stage_request(
        &self,
        original_request: Value,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        headers: Option<&HeaderMap>,
        attempt: PdAttempt,
        prefill_permit: Option<OwnedSemaphorePermit>,
        commit: Option<&DecodeCommitInput>,
    ) -> Result<Response, PDRouterError> {
        if prefill_permit.is_none() {
            let request = (&original_request, path, headers);
            let workers = (&prefill_worker, &decode_worker);
            let bypass = self.try_prefill_bypass(request, workers, &attempt, commit, None);
            if let Some(response) = bypass.await {
                return Ok(response);
            }
        }
        let observation = attempt.kv_observation().cloned();
        let result = self
            .dispatch_http_pair(
                original_request,
                prefill_worker,
                decode_worker,
                path,
                headers,
                attempt,
                prefill_permit,
                commit,
            )
            .await;
        if let Some(observer) = observation {
            match &result {
                Ok(response) if !response.status().is_success() => observe_unavailable(
                    &observer,
                    response.status(),
                    UnavailableReason::BackendError,
                ),
                Err(_) => observe_unavailable(
                    &observer,
                    StatusCode::BAD_GATEWAY,
                    UnavailableReason::RequestError,
                ),
                _ => {}
            }
        }
        result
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
        prefill_permit: Option<OwnedSemaphorePermit>,
        commit: Option<&DecodeCommitInput>,
    ) -> Result<Response, PDRouterError> {
        debug!("ENTERED process_vllm_two_stage_request method");
        let start_time = Instant::now();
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
                match epd
                    .prepare(
                        &self.http_client,
                        original_request,
                        prefill_worker.url(),
                        headers,
                        std::env::var("OPENAI_API_KEY").ok().as_deref(),
                    )
                    .await
                {
                    Ok(prepared) => prepared,
                    Err(error) => return Ok(error.into_response()),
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
                        start_time,
                        ec_transfers,
                        attempt,
                        prefill_permit,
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
            .map_err(|reason| PDRouterError::InvalidConfiguration { reason })?;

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

        // Start profiling on prefill server
        let prefill_profile = self.start_profiling(&prefill_base_url).await;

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

        // Add X-data-parallel-rank header using shared utilities
        prefill_request_builder =
            dp_utils::add_dp_rank_header(prefill_request_builder, prefill_dp_rank);

        let prefill_response = otel_http::send_client_request(
            prefill_request_builder.json(&prefill_request),
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &prefill_url,
                route: Some(path),
                request_phase: Some("prefill"),
            },
        )
        .await;
        let finished_prefill = self
            .finish_prefill_response(
                prefill_response,
                &prefill_base_url,
                prefill_profile,
                &attempt,
            )
            .await
            .inspect_err(|_| {
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
            });
        // The whole P body has been consumed (or never started): do not hold P
        // admission capacity while D generates the response.
        drop(prefill_permit);
        let (status, content_type, prefill_bytes) = finished_prefill?;
        if !status.is_success() {
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
            if status.is_client_error() {
                let mut response = (status, prefill_bytes).into_response();
                if let Some(content_type) = content_type {
                    response
                        .headers_mut()
                        .insert(http::header::CONTENT_TYPE, content_type);
                }
                return Ok(response);
            }
            return Err(PDRouterError::NetworkError {
                message: format!(
                    "Prefill server {prefill_url} returned {status}: {}",
                    String::from_utf8_lossy(&prefill_bytes)
                ),
            });
        }

        // Parse prefill response to extract kv_transfer_params
        let prefill_response_json: Value = match serde_json::from_slice(&prefill_bytes) {
            Ok(json) => json,
            Err(e) => {
                let duration = start_time.elapsed();
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, duration);
                return Err(PDRouterError::NetworkError {
                    message: format!("Failed to parse prefill response as JSON: {}", e),
                });
            }
        };

        if self.missing_mooncake_v2_handoff(&prefill_response_json) {
            return Ok(Self::invalid_mooncake_v2_handoff(
                &prefill_base_url,
                path,
                start_time,
            ));
        }

        if self.epd.is_some()
            && !matches!(self.kv_connector, KvConnector::Mooncake)
            && !matches!(self.moriio_transfer_mode(), Some(MoriIOTransferMode::Write))
            && !prefill_response_json
                .get("kv_transfer_params")
                .is_some_and(Value::is_object)
        {
            let duration = start_time.elapsed();
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, duration);
            return Err(PDRouterError::NetworkError {
                message:
                    "Prefill returned no KV transfer parameters; refusing metadata-only decode"
                        .into(),
            });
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
                    RouterMetrics::record_pd_request(path);
                    RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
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
        let decode_profile = self.start_profiling(&decode_base_url).await;

        attempt.begin_decode();
        let target = (decode_url.as_str(), decode_dp_rank);
        let sent = self.send_http_decode(target, &request_id, (&decode_request, path, headers));
        let decode_response = match sent.await {
            Ok(resp) => resp,
            Err(e) => {
                attempt.finish_decode();
                self.stop_profiling(&decode_base_url, decode_profile).await;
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

        self.stop_profiling(&decode_base_url, decode_profile).await;
        self.handle_decode_response(
            decode_response,
            Some(&prefill_response_json),
            DecodeResponseContext {
                path,
                prefill_http: &prefill_base_url,
                decode_http: &decode_base_url,
                decode_base_url: &decode_base_url,
                start_time,
                request: &original_request,
            },
            &attempt,
        )
        .await
        .map_err(|message| PDRouterError::NetworkError { message })
    }

    /// Concurrent dispatch owns the P admission permit until the P body ends.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn process_concurrent_two_stage(
        &self,
        dispatch: ConcurrentDispatch,
        path: &str,
        headers: Option<&HeaderMap>,
        start_time: Instant,
        mut ec_transfers: Option<crate::routers::http::epd::EcTransferGuard>,
        attempt: PdAttempt,
        prefill_permit: Option<OwnedSemaphorePermit>,
    ) -> Result<Response, PDRouterError> {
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
        let stage_builder = |url: &str, rank: Option<usize>| {
            dp_utils::add_dp_rank_header(
                self.pd_router
                    .client
                    .post(url)
                    .header("Content-Type", "application/json")
                    .header("Authorization", auth.as_str())
                    .header("X-Request-Id", request_id.as_str()),
                rank,
            )
        };

        let prefill_profile = self.start_profiling(&prefill_base_url).await;
        let decode_profile = self.start_profiling(&decode_base_url).await;

        let prefill = otel_http::prepare_client_request(
            stage_builder(&prefill_url, prefill_dp_rank).json(&prefill_request),
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &prefill_url,
                route: Some(path),
                request_phase: Some("prefill"),
            },
        );
        attempt.begin_decode();
        let decode_fut = otel_http::prepare_client_request(
            stage_builder(&decode_url, decode_dp_rank).json(&decode_request),
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &decode_url,
                route: Some(path),
                request_phase: Some("decode"),
            },
        )
        .send();
        // A failed Mooncake leg leaves its peer draining. A cold Program
        // can cancel the peer. Other native and EPD paths still join both.
        let drain_peer = self.kv_connector == KvConnector::Mooncake;
        let cancel_peer = prefill_permit.is_some() && ec_transfers.is_none();
        let base = prefill_base_url.clone();
        let prefill_attempt = attempt.clone();
        let stop = self.stop_profiling(&base, prefill_profile);
        let prefill_fut = async move {
            use futures_util::future::Either;
            let response = prefill.send().await;
            let cancel_now = cancel_peer
                && !drain_peer
                && !response.as_ref().is_ok_and(|r| r.status().is_success());
            let read_body = async move {
                let result =
                    Self::consume_prefill_response(response, &base, &prefill_attempt).await;
                drop(prefill_permit);
                stop.await;
                result
            };
            // Return the pending error body to the caller so it can cancel
            // Decode first. The P permit stays with the bounded body read.
            if cancel_now {
                return Err(Either::Left(read_body));
            }
            match read_body.await {
                Ok((status, _, bytes)) if status.is_success() => Ok(bytes),
                failure => Err(Either::Right(std::future::ready(failure))),
            }
        };

        let mut decode_fut = Box::pin(decode_fut);
        let (prefill_result, early_decode) = if drain_peer || cancel_peer {
            let mut prefill_fut = Box::pin(prefill_fut);
            tokio::select! {
                biased;
                result = &mut prefill_fut => (Some(result), None),
                result = &mut decode_fut => {
                    let prefill = if result.as_ref().is_ok_and(|r| r.status().is_success()) {
                        Some(prefill_fut.await)
                    } else {
                        if drain_peer {
                            attempt.drain_leg(Stage::Prefill, prefill_fut);
                        } else {
                            drop(prefill_fut);
                            attempt.finish_prefill();
                            self.stop_profiling(&prefill_base_url, prefill_profile).await;
                        }
                        None
                    };
                    (prefill, Some(result))
                }
            }
        } else {
            let (prefill, decode) = tokio::join!(prefill_fut, &mut decode_fut);
            (Some(prefill), Some(decode))
        };

        let decode_result = async move {
            match early_decode {
                Some(result) => result,
                None => decode_fut.await,
            }
        };
        let cancel_or_drain_decode = async |decode| {
            if drain_peer {
                // Headers do not end a streaming Decode. Drain without buffering
                // under the HTTP client's existing whole-request timeout.
                let stop = self.stop_profiling(&decode_base_url, decode_profile);
                let draining = attempt.clone();
                attempt.drain_leg(Stage::Decode, async move {
                    let result: reqwest::Result<reqwest::Response> = decode.await;
                    if let Ok(mut response) = result {
                        while let Ok(Some(_)) = response.chunk().await {}
                    }
                    draining.finish_decode();
                    stop.await;
                });
            } else {
                // Cancel a pending Decode before releasing its charge.
                drop(decode);
                attempt.finish_decode();
                self.stop_profiling(&decode_base_url, decode_profile).await;
            }
        };
        let record_prefill_failure = || {
            RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        };
        let prefill_response_json = match prefill_result.transpose() {
            Ok(None) => None,
            Ok(Some(bytes)) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(json) => Some(json),
                Err(e) if self.kv_connector == KvConnector::Mooncake => {
                    cancel_or_drain_decode(decode_result).await;
                    record_prefill_failure();
                    return Err(PDRouterError::NetworkError {
                        message: format!("Failed to parse prefill response as JSON: {e}"),
                    });
                }
                Err(_) => None,
            },
            Err(failure) => {
                cancel_or_drain_decode(decode_result).await;
                let result = failure.await;
                record_prefill_failure();
                return match result {
                    Ok((status, content_type, bytes)) if status.is_client_error() => {
                        let mut response = (status, bytes).into_response();
                        if let Some(content_type) = content_type {
                            response
                                .headers_mut()
                                .insert(http::header::CONTENT_TYPE, content_type);
                        }
                        Ok(response)
                    }
                    Ok((status, _, _)) => Err(PDRouterError::NetworkError {
                        message: format!(
                            "Prefill request failed to {} with status {}",
                            prefill_url, status
                        ),
                    }),
                    Err(e) => Err(PDRouterError::NetworkError {
                        message: format!(
                            "Prefill request failed to {}: {}",
                            prefill_url,
                            error_chain(&e)
                        ),
                    }),
                };
            }
        };
        if let Some(prefill_json) = prefill_response_json.as_ref() {
            self.maybe_cache_nixl_push_identity(&prefill_base_url, prefill_dp_rank, prefill_json);
        }
        // Prefill succeeded and consumed the embeddings; the pending EC
        // transfers are now owned by the decode phase, so disarm the
        // cancel-on-abandon guard.
        if let Some(transfers) = ec_transfers.as_mut() {
            transfers.disarm();
        }

        let decode_response = match decode_result.await {
            Ok(resp) => resp,
            Err(e) => {
                attempt.finish_decode();
                self.stop_profiling(&decode_base_url, decode_profile).await;
                RouterMetrics::record_pd_decode_error(&decode_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                RouterMetrics::record_pd_prefill_request(&prefill_base_url);
                return Err(PDRouterError::NetworkError {
                    message: format!(
                        "Decode request failed to {}: {}",
                        decode_url,
                        error_chain(&e)
                    ),
                });
            }
        };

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

        self.stop_profiling(&decode_base_url, decode_profile).await;
        self.handle_decode_response(
            decode_response,
            prefill_response_json.as_ref(),
            DecodeResponseContext {
                path,
                prefill_http,
                decode_http,
                decode_base_url: &decode_base_url,
                start_time,
                request: &decode_request,
            },
            &attempt,
        )
        .await
        .map_err(|message| PDRouterError::NetworkError { message })
    }
}
