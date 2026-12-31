//! gRPC transport owns both legs of the same transfer.
use super::*;
use crate::program_core::{ProgramDispatch, ScheduleError};
use crate::routers::http::epd::EpdHandoff;
use crate::routers::http::program_adapter::settle_grpc_response;

// Decode has not been dispatched yet. Only Prefill needs an engine Abort.
struct PendingProgramPrefill<'a> {
    attempt: &'a PdAttempt,
    pending: Option<(tokio::sync::oneshot::Receiver<()>, OwnedSemaphorePermit)>,
}

impl Drop for PendingProgramPrefill<'_> {
    fn drop(&mut self) {
        if let Some((done, permit)) = self.pending.take() {
            self.attempt.finish_decode();
            self.attempt.drain_leg(Stage::Prefill, async move {
                let _ = done.await;
                drop(permit);
            });
        }
    }
}

pub(super) struct GrpcProgram<'a> {
    completion: &'a ProgramCompletion,
    observations: &'a pd_program_adapter::PdObservations,
    dispatch: &'a ProgramDispatch,
    prefill: OwnedSemaphorePermit,
    deadline: tokio::time::Instant,
}

/// While Prefill owns the response, drain enough of the bounded parsed SSE
/// queue to observe a trailing Decode failure. The caller replays the prefix
/// when either leg resolves. A full buffer starts the stall timer. EOF and
/// unparsed responses leave the ordinary Prefill deadline in control.
async fn stage_parsed_decode(
    stream: Option<&mut futures_util::stream::Fuse<axum::body::BodyDataStream>>,
    prefix: &mut Vec<Result<Bytes, axum::Error>>,
    stall_timeout: std::time::Duration,
) {
    let Some(stream) = stream else {
        return std::future::pending().await;
    };
    // Bound staging by bytes plus at most one indivisible frame.
    let mut remaining = 256 * 1024usize;
    while remaining > 0 {
        let Some(frame) = stream.next().await else {
            return std::future::pending().await;
        };
        remaining = remaining.saturating_sub(frame.as_ref().map_or(0, |b| b.len()));
        prefix.push(frame);
    }
    tokio::time::sleep(stall_timeout).await;
}

impl PdRuntime {
    /// Prompts the deferred Decode commit scores. After the encoder stage this
    /// is the expanded prompt when the stage published one.
    pub(in crate::routers::http::vllm_pd_router) fn grpc_pd_decode_commit_prompts(
        prepared: &crate::backend::PreparedRequest,
    ) -> Arc<[Vec<u32>]> {
        Arc::from([prepared.routing_token_ids().to_vec()])
    }

    /// `cache_aware` Decode tags media spans with their identity so two items
    /// that expand to the same pads do not share prefix credit. Other policies
    /// still score the expanded pads.
    fn grpc_pd_prompts(&self, prepared: &crate::backend::PreparedRequest) -> Arc<[Vec<u32>]> {
        if self
            .policy_registry
            .get_decode_policy()
            .needs_cache_routing_key()
        {
            Arc::from([prepared.cache_routing_token_ids()])
        } else {
            Self::grpc_pd_decode_commit_prompts(prepared)
        }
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
        let prompts = self.grpc_pd_prompts(prepared);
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
        let router_prompts = self.grpc_pd_prompts(&prepared);
        let Some(Admission {
            selection,
            attempt,
            decode_tokens,
            affinity_key,
            session_key,
            session_hold,
        }) = self
            .admit_pair_with_tokens(
                &prefill_workers,
                &decode_workers,
                &request_json,
                path,
                headers,
                true,
                Some(&router_prompts),
                // Bind the actual Decode worker before either Generate RPC.
                // A late schema rejection would strand KV on Prefill.
                !prepared.requires_chat_preflight()
                    && self.decode_commit_can_defer(&prefill_workers),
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
                    return attempt.track_response(error.into_response());
                }
            }
        }
        // Admission may have scored the marker prompt: Mooncake encodes only
        // after the pair is chosen. The deferred Decode commit runs after that
        // encode, so it prices the prompt PD will actually see.
        let commit_prompts = self.grpc_pd_prompts(&prepared);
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
        let mut commit = attempt.decode_pending_commit().then(|| {
            DecodeCommitInput::for_request(
                DecodePoolSource::Registry,
                selection.decode.endpoint.clone(),
                commit_decode_tokens,
                affinity_key,
                session_key,
                session_hold,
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
                None,
            )
            .await;
        attempt.track_response(response)
    }

    pub(in crate::routers::http::vllm_pd_router) async fn program_grpc(
        &self,
        headers: Option<&HeaderMap>,
        request: Value,
        path: &str,
        prepared: crate::backend::PreparedRequest,
        prompts: Arc<[Vec<u32>]>,
        turn: AuthorizedTurn<'_>,
    ) -> Result<Response, ScheduleError> {
        let AuthorizedTurn {
            runtime,
            completion,
            streaming,
            ..
        } = turn;
        let dispatch = completion.dispatch();
        let target = dispatch.target_id.as_str();
        let unavailable = |reason| Ok(program_unavailable(&completion, reason));
        let eligibility = super::program_decode::ProgramEligibility::new(self, &request);
        let Some(decode) = self
            .program_decode_worker(target)
            .filter(|worker| eligibility.allows_decode(worker.as_ref()))
        else {
            return unavailable("Program decode target unavailable");
        };
        let deadline = runtime.queue_deadline(dispatch);
        let registry = &self.pd_router.worker_registry;
        let live = |worker: &Arc<dyn Worker>| worker.is_available() && registry.is_current(worker);
        let choose_prefill = || async {
            let mut refreshed = false;
            loop {
                let candidates = registry
                    .get_prefill_workers()
                    .into_iter()
                    .filter(|worker| eligibility.allows_prefill(worker.as_ref(), decode.as_ref()))
                    .map(|worker| (pd_program_adapter::worker_target(&worker).id, worker))
                    .collect::<Vec<_>>();
                let plan = pd_program_adapter::within_queue_deadline(
                    deadline,
                    self.plan_program_prefill(
                        &candidates,
                        (&request, path, headers),
                        &prompts,
                        runtime,
                        dispatch.program(),
                    ),
                )
                .await?;
                if let Some(plan) = plan {
                    return Ok(plan);
                }
                // A scored registration may disappear before the ledger
                // publishes its queued work. Only topology loss merits a retry.
                if refreshed || candidates.iter().all(|(_, worker)| live(worker)) {
                    return Err(ScheduleError::NoTargets);
                }
                refreshed = true;
            }
        };
        let mut plan = choose_prefill().await?;
        let decode_permit = runtime.reserve_decode(dispatch, plan.work).await?;
        let mut replacement = None;
        if let Some(mut response) = self
            .try_program_local_prefill(
                (&request, path),
                &mut plan,
                &decode,
                &prepared,
                &prompts,
                &completion,
                runtime,
                decode_permit.clone(),
            )
            .await
        {
            let retry = response
                .extensions_mut()
                .remove::<crate::backend::grpc::LocalPrefillRefused>()
                .and_then(|_| completion.restart_pd_attempt());
            let Some(retry) = retry else {
                return Ok(settle_grpc_response(response, streaming, completion));
            };
            drop(response);
            replacement = Some(retry);
            plan = choose_prefill().await?;
        }
        let dispatch = replacement.as_ref().unwrap_or(dispatch);
        let decode_current = || runtime.observations.dispatch_is_current(dispatch) && live(&decode);
        let mut replanned = false;
        let (prefill, permit, attempt) = loop {
            if !decode_current() {
                return unavailable("Program Decode changed while queued");
            }
            if live(&plan.worker) {
                // A Prefill permit can stay occupied after the selected worker
                // leaves. Drop that wait and its lease before repricing the pool.
                let registration_changed = async {
                    let mut checks = tokio::time::interval(runtime.worker_check_interval);
                    loop {
                        checks.tick().await;
                        if !decode_current() || !live(&plan.worker) {
                            return;
                        }
                    }
                };
                let permit = tokio::select! {
                    permit = runtime.reserve_prefill(&plan.id, dispatch) => Some(permit?),
                    () = registration_changed => None,
                };
                if let Some(permit) = permit.filter(|_| decode_current()) {
                    let prices = self.pd_router.kv_state.as_ref().and_then(|state| {
                        state.reprice_grpc_prefill(Stage::Prefill, &plan.worker, &request, &prompts)
                    });
                    pd_program_adapter::check_queue_deadline(deadline)?;
                    if let Some((prefill, current_decode)) =
                        self.live_program_targets(&plan.id, target, &plan.worker, &decode)
                    {
                        if let Some(attempt) = self.pd_router.pd_load.admit_program_if(
                            prefill.clone(),
                            current_decode,
                            false,
                            None,
                            plan.reservation.take(),
                            plan.work,
                            |_, missing| {
                                if !decode_current() {
                                    return None;
                                }
                                Some(prices.as_ref().map(|prices| {
                                    let pinned = prices.validate(std::slice::from_ref(&prefill));
                                    *missing = pinned.verified_prefill_tokens(prefill.url());
                                    pinned
                                }))
                            },
                        ) {
                            break (prefill, permit, attempt);
                        }
                    }
                }
            }
            if replanned || !decode_current() {
                return unavailable("Program P/D registration changed while queued");
            }
            replanned = true;
            drop(plan.reservation.take());
            plan = choose_prefill().await?;
        };
        attempt.hold_program_decode_permit(decode_permit);
        let result = self
            .process_grpc_two_stage(
                prepared,
                prefill,
                decode,
                path,
                EpdHandoff::default(),
                &attempt,
                None,
                &request,
                headers,
                Some(GrpcProgram {
                    completion: &completion,
                    observations: &runtime.observations,
                    dispatch,
                    prefill: permit,
                    deadline,
                }),
            )
            .await;
        Ok(settle_grpc_response(result, streaming, completion))
    }

    /// Capability probes are preparation. Bound them by the Program queue
    /// deadline without imposing it on Generate or the response stream.
    pub(in crate::routers::http::vllm_pd_router) async fn preflight_grpc(
        &self,
        prepared: &mut crate::backend::PreparedRequest,
        prefill: Option<&str>,
        decode: &str,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<(), Response> {
        let check = self.grpc_frontend.preflight_chat(prepared, prefill, decode);
        match deadline {
            Some(deadline) => pd_program_adapter::within_queue_deadline(deadline, check)
                .await
                .map_err(pd_program_adapter::error_response)?,
            None => check.await,
        }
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
        program: Option<GrpcProgram<'_>>,
    ) -> Response {
        let start_time = Instant::now();
        if let Err(response) = self
            .preflight_grpc(
                &mut prepared,
                Some(prefill_worker.url()),
                decode_worker.url(),
                program.as_ref().map(|turn| turn.deadline),
            )
            .await
        {
            attempt.release();
            return response;
        }
        if prepared.requires_chat_preflight() {
            // Registrations can change while the control RPCs are in flight.
            // The checked channels belong to the originally selected pair.
            let registry = &self.pd_router.worker_registry;
            if !registry.is_current(&prefill_worker)
                || !registry.is_current(&decode_worker)
                || program
                    .as_ref()
                    .is_some_and(|turn| !turn.observations.dispatch_is_current(turn.dispatch))
            {
                attempt.release();
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "P/D target changed during preflight",
                )
                    .into_response();
            }
        }
        let prefill_base_url = prefill_worker.base_url().to_string();
        let decode_base_url = decode_worker.base_url().to_string();
        let request_id = Self::generate_vllm_request_id(
            &self.get_zmq_address(prefill_worker.as_ref(), ServiceType::Prefill),
            &self.get_zmq_address(decode_worker.as_ref(), ServiceType::Decode),
        );
        let transfer_id = self.generate_transfer_id();
        // Capture the Mooncake handoff before Prefill is dispatched so the
        // Decode leg cannot pair this transfer with a replacement registered
        // at the same address while the request is in flight.
        let mooncake_handoff = self.capture_mooncake_handoff(prefill_worker.as_ref());
        let prefill_params = match self.build_prefill_kv_transfer_params(
            transfer_id.as_deref(),
            Some(&decode_base_url),
            decode_worker.dp_size(),
            decode_worker.dp_rank(),
            mooncake_handoff.as_ref(),
        ) {
            Ok(params) => params,
            Err(reason) => {
                attempt.release();
                return (StatusCode::INTERNAL_SERVER_ERROR, reason).into_response();
            }
        };

        // D cannot start beside P when it needs the features P will return.
        // Program turns keep the two-stage path.
        if program.is_none() && commit.is_none() && EpdHandoff::allows_concurrent_decode(&prepared)
        {
            let concurrent_params = match self.kv_connector {
                KvConnector::Nixl => self
                    .get_nixl_push_identity(&prefill_base_url, prefill_worker.dp_rank())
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
                        mooncake_handoff.as_ref(),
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

        let (program_dispatch, permit) = program
            .map(|turn| {
                (
                    (turn.completion, turn.observations, turn.dispatch),
                    turn.prefill,
                )
            })
            .unzip();
        let prefill = self
            .grpc_frontend
            .prefill_streaming(
                prefill_worker.url(),
                &prepared,
                request_id.clone(),
                &prefill_params,
                |remaining| attempt.apply_prefill_progress(remaining),
            )
            .instrument(attempt.dispatch_span(KvDecisionStage::Prefill));
        let prefill_result = if let Some(permit) = permit {
            let (prefill, done) = crate::backend::grpc::track_leg(prefill);
            let mut cleanup = PendingProgramPrefill {
                attempt,
                pending: Some((done, permit)),
            };
            let result = prefill.await;
            if result.is_ok() {
                attempt.finish_prefill();
                cleanup.pending = None;
            }
            result
        } else {
            let result = prefill.await;
            attempt.finish_prefill();
            result
        };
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
        let observer = if let Some((completion, observations, dispatch)) = program_dispatch {
            let registry = &self.pd_router.worker_registry;
            if !observations.dispatch_is_current(dispatch)
                || !decode_worker.is_available()
                || !registry.is_current(&decode_worker)
                || !registry.is_current(&prefill_worker)
            {
                attempt.release();
                return program_unavailable(completion, "Program PD target changed during Prefill");
            }
            Some(completion.engine_observer())
        } else {
            None
        };
        // Same shape as an HTTP prefill body, so the connector helpers apply.
        let prefill_response_json = match prefill_reply.kv_transfer_params {
            Some(kv) => json!({ "kv_transfer_params": kv }),
            None => json!({}),
        };
        // Program turns require a pull handoff. Never let Decode silently
        // recompute a rejected local prefill, or seed the native push cache.
        if (observer.is_some() || self.kv_connector == KvConnector::MooncakeV2)
            && !self.valid_pull_handoff(&prefill_response_json["kv_transfer_params"])
        {
            attempt.release();
            return self.invalid_grpc_handoff(&prefill_base_url, path, start_time);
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
            mooncake_handoff.as_ref(),
        );
        if decode_params.is_none() {
            if prepared.metadata_only_media() {
                attempt.release();
                warn!(
                    "No kv_transfer_params for prefill {}; refusing metadata-only Decode",
                    prefill_base_url
                );
                RouterMetrics::record_pd_prefill_error(&prefill_base_url);
                RouterMetrics::record_pd_request(path);
                RouterMetrics::record_pd_request_duration(path, start_time.elapsed());
                return (
                    StatusCode::BAD_GATEWAY,
                    "Prefill returned no KV transfer params for metadata-only media",
                )
                    .into_response();
            }
            warn!(
                "No kv_transfer_params for prefill {}, decode will proceed without them",
                prefill_base_url
            );
        }

        attempt.begin_decode();
        let program = observer.is_some();
        let rpc = self
            .grpc_frontend
            .dispatch_decode_observed(
                decode_worker.url(),
                EpdHandoff::decode_request(prepared),
                request_id,
                decode_params,
                observer,
            )
            .instrument(attempt.dispatch_span(KvDecisionStage::Decode));
        let response = if program {
            attempt.program_decode(rpc).await
        } else {
            rpc.await
        };
        let decode_outcome = grpc_decode_outcome(&response);
        let response = if program {
            crate::routers::http::producer_stream::own_grpc_producer(response)
        } else {
            own_grpc_decode(response, attempt)
        };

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
            (mut response, decode_failed, decode_outcome) = &mut decode => {
                if !response.status().is_success() {
                    return fail(response, false);
                }
                // D's stream can fail after it opened, while P is still
                // running. The failure signal can precede the error frame
                // when the response queue is full.
                let decode_failed = async {
                    match decode_failed {
                        Some(failed) => failed.await,
                        None => std::future::pending().await,
                    }
                };
                let mut stream = prepared.parsed_sse().then(|| {
                    let arm = crate::backend::grpc::GrpcSseHandoff::defer(&mut response);
                    let stream = std::mem::take(response.body_mut()).into_data_stream().fuse();
                    (stream, arm)
                });
                let mut prefix = Vec::new();
                let result = tokio::select! {
                    prefill_result = &mut prefill => Some(prefill_result),
                    () = decode_failed => None,
                    () = stage_parsed_decode(
                        stream.as_mut().map(|(stream, _)| stream), &mut prefix, self.sse_forward_stall_timeout,
                    ) => return fail((
                        StatusCode::GATEWAY_TIMEOUT, "gRPC Decode stalled waiting for Prefill",
                    ).into_response(), false),
                };
                if let Some((rest, arm)) = stream {
                    // A staged frame may be the only frame the client ever polls.
                    let replay = futures_util::stream::once(async move {
                        if let Some(arm) = arm { arm.arm(); }
                        futures_util::stream::iter(prefix).chain(rest)
                    });
                    *response.body_mut() = Body::from_stream(replay.flatten());
                }
                let Some(prefill_result) = result else {
                    return fail(response, false);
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
