//! gRPC transport owns both legs of the same transfer.
use super::*;
use crate::routers::http::epd::EpdHandoff;

impl PdRuntime {
    /// Prompts the deferred Decode commit scores. After the encoder stage this
    /// is the expanded prompt when the stage published one.
    pub(in crate::routers::http::vllm_pd_router) fn grpc_pd_decode_commit_prompts(
        prepared: &crate::backend::PreparedRequest,
    ) -> Arc<[Vec<u32>]> {
        Arc::from([prepared.routing_token_ids().to_vec()])
    }

    /// After P answers a raw fallback, the deferred Decode commit must score
    /// P's expanded prompt rather than the marker snapshot taken at admission.
    pub(in crate::routers::http::vllm_pd_router) async fn refresh_grpc_decode_commit_from_prepared(
        &self,
        input: &mut DecodeCommitInput,
        prepared: &crate::backend::PreparedRequest,
        request: &Value,
        headers: Option<&HeaderMap>,
    ) {
        let prompts = Self::grpc_pd_decode_commit_prompts(prepared);
        if input.router_prompts.as_ref() == Some(&prompts) {
            return;
        }
        input.router_prompts = Some(prompts.clone());
        if input.decode_tokens.is_some() {
            let candidates = self.live_decode_candidates(input.pool);
            input.decode_tokens = self
                .pd_router
                .prepare_decode_inputs(&candidates, request, &input.route, headers, Some(&prompts))
                .await
                .or_else(|| input.decode_tokens.clone());
        }
    }

    /// Shared gRPC P/D admission and dispatch for an already prepared request.
    pub(super) async fn native_grpc(
        &self,
        headers: Option<&HeaderMap>,
        request_json: Value,
        path: &str,
        mut prepared: crate::backend::PreparedRequest,
        workers: GrpcPdWorkers,
    ) -> Response {
        let GrpcPdWorkers {
            prefill: prefill_workers,
            decode: decode_workers,
        } = workers;
        // Experimental gRPC E→P→D: encode before admission, so the pair is
        // scored on P's expanded prompt. Mooncake pushes to P's address, so
        // it encodes once the pair is chosen and routes on the marker prompt.
        if let Some(epd) = self
            .epd
            .as_ref()
            .filter(|epd| !epd.encodes_after_selection())
        {
            if let Err(error) = epd
                .prepare_grpc(&self.grpc_frontend, &mut prepared, "", headers)
                .await
            {
                RouterMetrics::record_request_error(path, "encoder_error");
                return error.into_response();
            }
        }
        let router_prompts: Arc<[Vec<u32>]> = Arc::from([prepared.routing_token_ids().to_vec()]);
        let Some(Admission {
            selection,
            attempt,
            decode_tokens,
            affinity_key,
        }) = self
            .admit_pair_with_tokens(
                &prefill_workers,
                &decode_workers,
                &request_json,
                path,
                headers,
                true,
                Some(&router_prompts),
                self.decode_commit_can_defer(&prefill_workers),
            )
            .await
        else {
            RouterMetrics::record_pd_error("server_selection");
            return (StatusCode::SERVICE_UNAVAILABLE, "No eligible P/D pair").into_response();
        };
        let prefill_worker = prefill_workers[selection.prefill.worker_index].clone();
        let decode_worker = decode_workers[selection.decode.worker_index].clone();
        info!(
            "P/D: selected prefill={} [policy:{}], decode={} [policy:{}]",
            prefill_worker.url(),
            self.policy_registry.get_prefill_policy().name(),
            decode_worker.url(),
            self.policy_registry.get_decode_policy().name()
        );
        let mut handoff = EpdHandoff::default();
        if let Some(epd) = &self.epd {
            match epd
                .prepare_grpc(
                    &self.grpc_frontend,
                    &mut prepared,
                    prefill_worker.url(),
                    headers,
                )
                .await
            {
                Ok(guard) => handoff = EpdHandoff::new(guard),
                Err(error) => {
                    RouterMetrics::record_request_error(path, "encoder_error");
                    let mut response = error.into_response();
                    response
                        .extensions_mut()
                        .insert(crate::routers::http::epd::EncoderStageFailure);
                    return attempt.track_response(response);
                }
            }
        }
        // Admission may have scored the marker prompt: Mooncake encodes only
        // after the pair is chosen. The deferred Decode commit runs after that
        // encode, so it prices the prompt PD will actually see.
        let commit_prompts = Self::grpc_pd_decode_commit_prompts(&prepared);
        let commit_decode_tokens = if attempt.decode_pending_commit()
            && commit_prompts.as_ref() != router_prompts.as_ref()
        {
            self.pd_router
                .prepare_decode_inputs(
                    &decode_workers,
                    &request_json,
                    path,
                    headers,
                    Some(&commit_prompts),
                )
                .await
                .or(decode_tokens)
        } else {
            decode_tokens
        };
        // The gRPC handshake carries the same connector JSON as HTTP, so a
        // connector that tolerates a late decode choice gets one here too.
        let mut commit = attempt.decode_pending_commit().then(|| {
            DecodeCommitInput::for_request(
                DecodePoolSource::Registry,
                selection.decode.endpoint.clone(),
                commit_decode_tokens,
                affinity_key,
                &request_json,
                path,
                Some(commit_prompts),
            )
        });
        let request = (&request_json, path, headers);
        let workers = (&prefill_worker, &decode_worker);
        let grpc = Some((&prepared, &router_prompts));
        let bypass = self.try_prefill_bypass(request, workers, &attempt, commit.as_ref(), grpc);
        if let Some(response) = bypass.await {
            return attempt.track_response(response);
        }
        let response = self
            .process_grpc_two_stage(
                prepared,
                prefill_worker,
                decode_worker,
                path,
                handoff,
                &attempt,
                commit.as_mut(),
                &request_json,
                headers,
            )
            .await;
        attempt.track_response(response)
    }

    /// P/D dispatch on `grpc://` pools for chat and token-id completions. The connector JSON is the same as on the
    /// HTTP path; it travels in `GenerateRequest.kv.kv_transfer_params` and
    /// comes back in `FinishInfo.kv_transfer_params`. P finishes before D
    /// starts, except in NIXL push mode once P's push identity is cached.
    /// Admission already reserved both legs in `attempt`; a deferred
    /// commitment replaces the decode target once Prefill returns.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn process_grpc_two_stage(
        &self,
        mut prepared: crate::backend::PreparedRequest,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        mut handoff: EpdHandoff,
        attempt: &PdAttempt,
        mut commit: Option<&mut DecodeCommitInput>,
        request: &Value,
        headers: Option<&HeaderMap>,
    ) -> Response {
        let start_time = Instant::now();
        let prefill_base_url = prefill_worker.base_url().to_string();
        let prefill_dp_rank = prefill_worker.dp_rank();
        let decode_base_url = decode_worker.base_url().to_string();
        let request_id = Self::generate_vllm_request_id(
            &self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill),
            &self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode),
        );
        let transfer_id = self.generate_transfer_id();
        let prefill_params = match self.build_prefill_kv_transfer_params(
            transfer_id.as_deref(),
            Some(&decode_base_url),
            decode_worker.dp_size(),
            decode_worker.dp_rank(),
        ) {
            Ok(params) => params,
            Err(reason) => {
                attempt.release();
                return (StatusCode::INTERNAL_SERVER_ERROR, reason).into_response();
            }
        };

        // D cannot start beside P when it needs the features P will return.
        if commit.is_none() && EpdHandoff::allows_concurrent_decode(&prepared) {
            let concurrent_params = match self.kv_connector {
                KvConnector::Nixl => self
                    .get_nixl_push_identity(&prefill_base_url, prefill_dp_rank)
                    .map(|identity| {
                        Self::build_nixl_push_decode_params(
                            &identity,
                            &request_id,
                            transfer_id.as_deref().unwrap_or(""),
                        )
                    }),
                KvConnector::Mooncake if self.mooncake_can_overlap(path) => self
                    .build_decode_kv_transfer_params(
                        prefill_worker.as_ref(),
                        None,
                        transfer_id.as_deref(),
                        Some(&request_id),
                    ),
                _ => None,
            };
            if let Some(decode_params) = concurrent_params {
                return self
                    .process_grpc_concurrent(
                        prepared,
                        prefill_worker,
                        decode_worker,
                        path,
                        request_id,
                        prefill_params,
                        decode_params,
                        start_time,
                        handoff,
                        attempt,
                    )
                    .await;
            }
        }

        let prefill_result = self
            .grpc_frontend
            .prefill_streaming(
                prefill_worker.url(),
                &prepared,
                request_id.clone(),
                &prefill_params,
                |remaining| attempt.apply_prefill_progress(remaining),
            )
            .instrument(attempt.dispatch_span(KvDecisionStage::Prefill))
            .await;
        attempt.finish_prefill();
        let prefill_reply = match prefill_result {
            Ok(reply) => reply,
            Err(response) => {
                attempt.release();
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                return response;
            }
        };
        handoff.after_prefill(prefill_reply.media, &mut prepared);
        // Raw fallback learns the expanded prompt only from P. The deferred
        // Decode commit was built from the marker snapshot, so refresh it
        // before live candidates are priced or cache-ranked.
        if let Some(input) = commit.as_deref_mut() {
            self.refresh_grpc_decode_commit_from_prepared(input, &prepared, request, headers)
                .await;
        }
        // Same shape as an HTTP prefill body, so the connector helpers apply.
        let prefill_response_json = match prefill_reply.kv_transfer_params {
            Some(kv) => json!({ "kv_transfer_params": kv }),
            None => json!({}),
        };
        if self.missing_mooncake_v2_handoff(&prefill_response_json) {
            attempt.release();
            return Self::invalid_grpc_mooncake_v2_handoff(&prefill_base_url, path, start_time);
        }

        // Prefill is done, so the decode pool can be read live. The committed
        // worker replaces the admission-time pick for dispatch and metrics;
        // the request id keeps the provisional decode address it was built
        // with, exactly as on the HTTP path.
        let decode_worker = match commit {
            Some(input) => {
                let pinned = self.prefill_pinned_to_provisional(
                    prefill_worker.as_ref(),
                    Some(&prefill_response_json),
                );
                match self
                    .select_and_commit_decode(attempt, &*input, request, headers, pinned)
                    .await
                {
                    Ok(worker) => worker,
                    Err((status, message)) => {
                        attempt.release();
                        RouterMetrics::record_pd_error("server_selection");
                        RouterMetrics::record_pd_request(path);
                        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                        return (status, message).into_response();
                    }
                }
            }
            None => decode_worker,
        };
        let decode_base_url = decode_worker.base_url().to_string();

        let decode_params = self.build_decode_kv_transfer_params(
            prefill_worker.as_ref(),
            Some(&prefill_response_json),
            transfer_id.as_deref(),
            Some(&request_id),
        );
        if decode_params.is_none() {
            warn!(
                "No kv_transfer_params for prefill {}, decode will proceed without them",
                prefill_base_url
            );
        }

        attempt.begin_decode();
        let response = self
            .grpc_frontend
            .dispatch_decode(
                decode_worker.url(),
                EpdHandoff::decode_request(prepared),
                request_id,
                decode_params,
            )
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
            .await;
        let decode_outcome = grpc_decode_outcome(&response);
        let response = own_grpc_decode(response, attempt);

        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        RouterMetrics::record_pd_prefill_request(&prefill_base_url);
        RouterMetrics::record_pd_decode_request(&decode_base_url);
        if response.status().is_success() {
            record_grpc_decode_stream_failure(decode_outcome, &decode_base_url);
        } else {
            RouterMetrics::record_pd_decode_error(&decode_base_url);
        }
        response
    }

    /// NIXL push over gRPC: P and D start together, and P writes KV into the
    /// blocks D allocates for `request_id`. A failed leg cancels the other,
    /// so neither worker waits for a transfer that never comes.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn process_grpc_concurrent(
        &self,
        prepared: crate::backend::PreparedRequest,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        path: &str,
        request_id: String,
        prefill_params: Value,
        decode_params: Value,
        start_time: Instant,
        mut handoff: EpdHandoff,
        attempt: &PdAttempt,
    ) -> Response {
        let prefill_base_url = prefill_worker.base_url().to_string();
        let decode_base_url = decode_worker.base_url().to_string();
        attempt.begin_decode();
        // Count each dispatched leg on first poll, including non-success
        // responses and cancellation, independently of completion order.
        let prefill_span = attempt.dispatch_span(KvDecisionStage::Prefill);
        let prefill_id = request_id.clone();
        let prefill = async {
            RouterMetrics::record_pd_prefill_request(&prefill_base_url);
            self.grpc_frontend
                .prefill_streaming(
                    prefill_worker.url(),
                    &prepared,
                    prefill_id,
                    &prefill_params,
                    |remaining| attempt.apply_prefill_progress(remaining),
                )
                .instrument(prefill_span)
                .await
        };
        // Dropping a held response, e.g. when P fails after D's stream opened,
        // aborts D's stream.
        let decode = async {
            RouterMetrics::record_pd_decode_request(&decode_base_url);
            let response = self
                .grpc_frontend
                .dispatch_decode(
                    decode_worker.url(),
                    EpdHandoff::decode_request(prepared.clone()),
                    request_id,
                    Some(decode_params),
                )
                .instrument(attempt.dispatch_span(KvDecisionStage::Decode))
                .await;
            let decode_failed = response
                .extensions()
                .get::<crate::backend::grpc::GrpcStreamTask>()
                .map(crate::backend::grpc::GrpcStreamTask::failure);
            let decode_outcome = grpc_decode_outcome(&response);
            (
                if response.status().is_success() {
                    own_grpc_decode(response, attempt)
                } else {
                    response
                },
                decode_failed,
                decode_outcome,
            )
        };
        let (prefill, prefill_done) = crate::backend::grpc::track_leg(prefill);
        let (decode, decode_done) = crate::backend::grpc::track_leg(decode);
        let mut cleanup = PendingGrpcLegs {
            attempt,
            pending: (self.kv_connector == KvConnector::Mooncake)
                .then_some([prefill_done, decode_done]),
        };
        let fail = |response: Response, prefill_failed: bool| {
            if cleanup.pending.is_none() {
                attempt.release();
            }
            if prefill_failed {
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
            } else {
                RouterMetrics::record_pd_decode_error(&decode_base_url);
            }
            RouterMetrics::record_pd_request(path);
            RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
            response
        };

        tokio::pin!(prefill, decode);

        let (prefill_reply, response, decode_outcome) = tokio::select! {
            prefill_result = &mut prefill => {
                match prefill_result {
                    Ok(reply) => {
                        attempt.finish_prefill();
                        let (response, _, decode_outcome) = decode.await;
                        if !response.status().is_success() {
                            return fail(response, false);
                        }
                        (reply, response, decode_outcome)
                    }
                    Err(response) => return fail(response, true),
                }
            }
            (response, decode_failed, decode_outcome) = &mut decode => {
                if !response.status().is_success() {
                    return fail(response, false);
                }
                // D's stream can fail after it opened, while P is still
                // running. Its error frame is already queued in `response`.
                let decode_failed = async {
                    match decode_failed {
                        Some(failed) => failed.await,
                        None => std::future::pending().await,
                    }
                };
                let prefill_result = tokio::select! {
                    prefill_result = &mut prefill => prefill_result,
                    () = decode_failed => return fail(response, false),
                };
                match prefill_result {
                    Ok(reply) => { attempt.finish_prefill(); (reply, response, decode_outcome) },
                    Err(prefill_response) => return fail(prefill_response, true),
                }
            }
        };
        handoff.prefill_done();
        // Prefill is finished. Normal response ownership now covers Decode.
        cleanup.pending = None;
        if let Some(kv) = prefill_reply.kv_transfer_params {
            self.maybe_cache_nixl_push_identity(
                &prefill_base_url,
                prefill_worker.dp_rank(),
                &json!({ "kv_transfer_params": kv }),
            );
        }
        RouterMetrics::record_pd_request(path);
        RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
        record_grpc_decode_stream_failure(decode_outcome, &decode_base_url);
        response
    }
}
