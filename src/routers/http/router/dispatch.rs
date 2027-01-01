//! Dispatch executes one selected worker. Transport, response transformation,
//! stream forwarding and settlement never consult the placement policy.
use super::{
    emit_http_first_sse, hold_request_load_until_body_done, http_stages_json, insert_router_stages,
    runtime::{
        dispatch_span, hold_forwarded_stream, hold_request_load_with_output_frame, OutcomeStream,
        RequestLoadGuard, WorkerAttempt,
    },
    sse_forward_channel, HandOff, Router, TypedDispatch, DP_RANK_HEADER,
};
use crate::backend::stream_output::output_frame_tracking;
use crate::core::worker_canary::UserTraffic;
use crate::kv_index::observation::UnavailableReason;
use crate::metrics::RouterMetrics;
use crate::otel_http::{self, ClientRequestOptions};
use crate::policies::{PeerEndpoint, PeerFetchRequestOutcome};
use crate::routers::header_utils;
use crate::routers::http::{
    completion_route::CompletionRoute,
    dp_utils,
    peer_fetch::{apply_peer_fetch, PeerFetchApply},
    program_adapter::{settle_grpc_response, ProgramCompletion, SseUsageStripper, StreamEnd},
    response_usage::{observe_json_response, observe_json_stream, observe_unavailable},
    usage_stream,
};
use axum::{
    body::Body,
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        HeaderMap, HeaderValue, Method, StatusCode,
    },
    response::{IntoResponse, Response},
};
use bytes::BytesMut;
use futures_util::TryStreamExt;
use std::time::Instant;
use tracing::{debug, error, info, warn, Instrument};

pub(super) struct TransparentDispatch<'a> {
    pub headers: Option<&'a HeaderMap>,
    pub path: &'a str,
    pub method: &'a Method,
    pub body: serde_json::Value,
    pub is_stream: bool,
    pub start: Instant,
}

impl Router {
    /// Count an active-mode outcome; anything but `Applied` means the request
    /// goes out without a fetch, so its source slot is freed right away.
    fn record_peer_fetch(outcome: PeerFetchApply, load: &RequestLoadGuard) {
        PeerFetchRequestOutcome::from(outcome).record();
        if outcome != PeerFetchApply::Applied {
            load.release_peer_fetch();
        }
    }

    /// The body to send to the destination with peer fetch params added, built
    /// from the client's original body for this attempt only. `None` when the
    /// params were not added; the caller then sends the original body.
    fn peer_fetch_body<T: serde::Serialize>(
        typed_req: &T,
        completion: Option<&CompletionRoute>,
        source: &PeerEndpoint,
        load: &RequestLoadGuard,
    ) -> Option<serde_json::Value> {
        // A raw Completion body is what the client sent byte for byte; parse
        // that rather than the typed copy so nothing else about it changes.
        let body = match completion.and_then(|completion| completion.raw_body.as_ref()) {
            Some(raw) => serde_json::from_slice::<serde_json::Value>(raw).ok(),
            None => serde_json::to_value(typed_req).ok(),
        };
        let Some(mut body) = body else {
            Self::record_peer_fetch(PeerFetchApply::InvalidBody, load);
            return None;
        };
        let outcome = apply_peer_fetch(&mut body, source);
        Self::record_peer_fetch(outcome, load);
        (outcome == PeerFetchApply::Applied).then_some(body)
    }

    pub(super) async fn send_typed_request<T: serde::Serialize>(
        &self,
        typed_req: &T,
        dispatch: TypedDispatch<'_>,
        program_completion: Option<ProgramCompletion>,
    ) -> Response {
        let TypedDispatch {
            headers,
            route,
            worker_url,
            is_stream,
            worker_key_overrides_auth,
            completion,
            load,
            prepared,
            history,
            request_body,
            traffic,
            peer_fetch,
            outcome,
        } = dispatch;
        if crate::backend::is_grpc_url(worker_url) {
            // gRPC workers currently support only the chat and completions
            // endpoints. Treat all other routes as client errors so they do not
            // count against healthy workers in circuit-breaker accounting.
            if !matches!(route, "/v1/chat/completions" | "/v1/completions") {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("gRPC backend currently supports /v1/chat/completions and /v1/completions, not {route}"),
                )
                    .into_response();
            }
            let Some(prepared) = prepared else {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "gRPC chat requires Frontend.prepare before dispatch",
                )
                    .into_response();
            };
            let mut prepared = prepared;
            let mut transfers = None;
            if let Some(epd) = &self.epd {
                match epd
                    .prepare_grpc(&self.frontend, &mut prepared, worker_url, headers)
                    .await
                {
                    Ok(guard) => transfers = guard,
                    Err(error) => {
                        RouterMetrics::record_request_error(route, "encoder_error");
                        if let Some(completion) = &program_completion {
                            completion.finish(false);
                        }
                        let mut response = error.into_response();
                        response
                            .extensions_mut()
                            .insert(super::super::epd::EncoderStageFailure);
                        return response;
                    }
                }
            }
            // Streams change phase at the output frame. Dropping the callback
            // must not release the outer request load guard.
            let slot = load.kv_slot();
            let decode_slot = slot.filter(|_| !is_stream).cloned();
            // PD's first output proves it consumed the EC pushes; response
            // headers do not. The callback owns the guard, so a request that
            // ends before that output drops it and cancels them.
            let on_first_output =
                (decode_slot.is_some() || history.is_some() || transfers.is_some()).then(|| {
                    Box::new(move || {
                        if let Some(slot) = decode_slot {
                            slot.begin_decode();
                        }
                        if let Some(attempt) = history {
                            attempt.commit();
                        }
                        if let Some(mut transfers) = transfers {
                            transfers.disarm();
                        }
                    }) as crate::backend::grpc::FirstOutputCallback
                });
            let on_progress = slot.cloned().map(|slot| {
                Box::new(move |remaining| slot.apply_prefill_progress(remaining))
                    as crate::backend::grpc::PrefillProgressCallback
            });
            let engine_observer = program_completion
                .as_ref()
                .map(|completion| completion.engine_observer());
            let mut response = self
                .frontend
                .dispatch_with_callbacks(
                    worker_url,
                    prepared,
                    on_first_output,
                    on_progress,
                    engine_observer,
                )
                .await;
            if let Some(completion) = program_completion {
                // Settlement follows the true terminal state, including usage
                // and cancellation, instead of the response header.
                response = settle_grpc_response(response, is_stream, completion);
            }
            if is_stream && response.status().is_success() {
                response = hold_request_load_until_body_done(response, load);
            }
            return response;
        }

        let kv_attempt = load.kv_attempt();
        let strip_usage = request_body.is_some();
        debug_assert!(history.is_none() || !strip_usage);
        let stream_end = StreamEnd::for_http_route(route);
        let (mut request_builder, extracted_dp_rank, request_url) =
            if self.intra_node_data_parallel_size > 1 {
                let (worker_url_prefix, dp_rank) = match dp_utils::extract_dp_rank(worker_url) {
                    Ok(tup) => tup,
                    Err(e) => {
                        error!("Failed to extract dp_rank: {}", e);
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to extract dp_rank: {}", e),
                        )
                            .into_response();
                    }
                };

                // Parse the request body (or reuse the usage-injected body).
                let mut json_val = match request_body
                    .clone()
                    .map(Ok)
                    .unwrap_or_else(|| serde_json::to_value(typed_req))
                {
                    Ok(j) => j,
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            format!("Convert into serde_json::Value failed: {}", e),
                        )
                            .into_response();
                    }
                };

                if let Some(source) = &peer_fetch {
                    Self::record_peer_fetch(apply_peer_fetch(&mut json_val, source), &load);
                }

                let request_url = format!("{}{}", worker_url_prefix, route);
                (
                    self.client.post(&request_url).json(&json_val),
                    Some(dp_rank),
                    request_url,
                )
            } else {
                let request_url = format!("{}{}", worker_url, route);
                // A usage-injected body replaces `typed_req`, so the fetch params
                // go on top of it; if they cannot be applied it is still sent.
                let peer_body = peer_fetch
                    .as_ref()
                    .and_then(|source| match request_body.clone() {
                        Some(mut body) => {
                            let outcome = apply_peer_fetch(&mut body, source);
                            Self::record_peer_fetch(outcome, &load);
                            (outcome == PeerFetchApply::Applied).then_some(body)
                        }
                        None => Self::peer_fetch_body(typed_req, completion, source, &load),
                    });
                (
                    if let Some(body) = peer_body.as_ref().or(request_body.as_ref()) {
                        self.client.post(&request_url).json(body)
                    } else if let Some(completion) = completion {
                        completion.forward_request(&self.client, &request_url, headers, typed_req)
                    } else {
                        self.client.post(&request_url).json(typed_req)
                    },
                    None,
                    request_url,
                )
            };

        // Copy all headers from original request if provided, skipping
        // Content-Type/Content-Length (.json() sets them) and trace headers
        // (propagate_trace_headers below injects fresh context).
        // sanitize_request_headers drops host and hop-by-hop headers. With
        // worker_key_overrides_auth a configured worker api_key also wins
        // over the client's Authorization, matching route_transparent.
        let worker_key = if worker_key_overrides_auth {
            self.api_key.as_deref()
        } else {
            None
        };
        if let Some(headers) = headers {
            let forwarded = header_utils::sanitize_request_headers(headers);
            for (name, value) in &forwarded {
                if *name != CONTENT_TYPE
                    && *name != CONTENT_LENGTH
                    && !(strip_usage && *name == http::header::ACCEPT_ENCODING)
                    && !header_utils::TRACE_HEADER_NAMES
                        .iter()
                        .any(|&th| name.as_str().eq_ignore_ascii_case(th))
                    && !(worker_key.is_some() && *name == http::header::AUTHORIZATION)
                    // The router owns X-data-parallel-rank when it picked a
                    // rank: reqwest appends and vLLM reads the first value,
                    // so a client copy would override our choice.
                    && !(extracted_dp_rank.is_some() && name.as_str() == DP_RANK_HEADER)
                {
                    request_builder = request_builder.header(name, value);
                }
            }
        }
        if let Some(key) = worker_key {
            request_builder = request_builder.header("Authorization", format!("Bearer {}", key));
        }

        // Add X-data-parallel-rank header for DP-aware routing
        if let Some(dp_rank) = extracted_dp_rank {
            request_builder = request_builder.header("X-data-parallel-rank", dp_rank.to_string());
        }

        if strip_usage {
            // The usage filter consumes SSE text. Negotiate an identity body
            // even when the original client accepts compressed responses.
            request_builder = request_builder.header(http::header::ACCEPT_ENCODING, "identity");
        }

        // Opt-in: VLLM_ROUTER_STAGES=1. HTTP remains a transparent proxy; the
        // stage split reports worker header wait and first SSE byte only.
        let stages_on = crate::backend::stages_enabled();

        let t_send = Instant::now();
        let res = match otel_http::send_client_request(
            request_builder,
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &request_url,
                route: Some(route),
                request_phase: Some("inference"),
            },
        )
        .await
        {
            Ok(res) => res,
            Err(e) => {
                if let Some(attempt) = &kv_attempt {
                    observe_unavailable(
                        attempt,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        UnavailableReason::RequestError,
                    );
                }
                error!(
                    "Failed to send typed request worker_url={} route={} error={}",
                    worker_url, route, e
                );

                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Request failed: {}", e),
                )
                    .into_response();
            }
        };

        let status = StatusCode::from_u16(res.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut history = history.and_then(|attempt| {
            attempt.for_http_response(
                route,
                is_stream,
                status,
                res.headers(),
                completion.is_some_and(|input| !input.echo),
            )
        });
        let kv_attempt = load.response_observation(
            status,
            worker_url,
            program_completion
                .as_ref()
                .map(|c| c.dispatch().target_id.as_str()),
        );
        let http_ttfb_ms = t_send.elapsed().as_secs_f64() * 1000.0;

        if strip_usage
            && res
                .headers()
                .get_all(http::header::CONTENT_ENCODING)
                .iter()
                .any(|value| !value.as_bytes().eq_ignore_ascii_case(b"identity"))
        {
            RouterMetrics::record_agent_aware_usage_filter_error();
            if let Some(attempt) = &kv_attempt {
                observe_unavailable(attempt, status, UnavailableReason::ResponseError);
            }
            if let Some(completion) = &program_completion {
                completion.finish(false);
            }
            return (
                StatusCode::BAD_GATEWAY,
                "upstream ignored Accept-Encoding: identity for an observed SSE stream",
            )
                .into_response();
        }

        // A worker can reject a streaming `/v1/messages` request with a plain
        // json error before any sse is sent; pass that through with its own
        // status, body and content type instead of proxying it as an event
        // stream. Other routes keep streaming errors so completion load
        // accounting holds until the body is done.
        if !is_stream || (route == "/v1/messages" && !status.is_success()) {
            // For non-streaming requests, preserve headers
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            let first_ms = t_send.elapsed().as_secs_f64() * 1000.0;
            if stages_on {
                let http_stages = http_stages_json(http_ttfb_ms, first_ms);
                insert_router_stages(&mut response_headers, &http_stages);
                info!(stages = %http_stages, "http proxy stages");
            }

            let response = match res.bytes().await {
                Ok(body) => {
                    if let Some(outcome) = outcome.as_mut() {
                        outcome.observe_tool_chat_json(status, &body);
                    }
                    if let Some(attempt) = &kv_attempt {
                        observe_json_response(attempt, status, &body);
                    }
                    if let Some(completion) = &program_completion {
                        completion.observe_json(&body);
                    }
                    if let Some(mut attempt) = history.filter(|attempt| attempt.observe_body(&body))
                    {
                        attempt.commit();
                    }
                    let mut response = Response::new(axum::body::Body::from(body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                        .extensions_mut()
                        .insert(crate::routers::WorkerResponse);
                    response
                }
                Err(e) => {
                    if let Some(attempt) = &kv_attempt {
                        observe_unavailable(attempt, status, UnavailableReason::ResponseError);
                    }
                    let error_msg = format!("Failed to get response body: {}", e);
                    (StatusCode::INTERNAL_SERVER_ERROR, error_msg).into_response()
                }
            };

            if let Some(completion) = &program_completion {
                completion.finish(response.status().is_success());
            }

            response
        } else {
            // All policies use the same bounded hand-off. Only tracked
            // completions inspect output frames to move prefill to decode.
            // The history observer also classifies Completion load. Keep the
            // same frame tracking regardless of which observer reads the bytes.
            let tracked_completion = completion.filter(|_| load.tracks_worker());
            let mut completion_output = tracked_completion
                .filter(|_| history.is_none())
                .map(|input| input.output_observer(status));
            let track_first_frame = load.tracks_worker() && completion.is_none();
            // The forwarding task and response body share one cleanup receipt.
            let completion = if status.is_success() {
                program_completion
            } else {
                None
            };

            // Preserve headers for streaming response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            let mut peer_output = load.peer_output_observer(status, &response_headers);
            if strip_usage {
                // Filtering the injected usage changes the body length. Let
                // the HTTP server frame the stream instead of forwarding the
                // upstream length for a body we no longer send verbatim.
                response_headers.remove(CONTENT_LENGTH);
            }
            // Ensure we set the correct content-type for SSE
            response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            if stages_on {
                let header_stages = http_stages_json(http_ttfb_ms, http_ttfb_ms);
                insert_router_stages(&mut response_headers, &header_stages);
            }

            let outcome = outcome.take_if(|_| status.is_success());
            let stream = usage_stream::observe_sse_stream(
                OutcomeStream::new(res.bytes_stream(), outcome),
                kv_attempt,
                status,
            );
            let (forward, body_stream) =
                sse_forward_channel(self.sse_forward_stall_timeout, worker_url, route);
            let (mut producer_output_frame, output_frame) = if tracked_completion.is_some() {
                let (producer, consumer) = output_frame_tracking();
                (Some(producer), Some(consumer))
            } else {
                (None, None)
            };

            // Spawn task to forward stream and detect completion
            let producer_load = load.clone();
            let producer = tokio::spawn(async move {
                let mut stream = stream;
                let mut usage_stripper = strip_usage.then(SseUsageStripper::default);
                let mut first_sse = true;
                let mut stream_succeeded = true;
                while let Some(chunk) = forward
                    .next_chunk(&mut stream, traffic.as_ref(), &mut stream_succeeded)
                    .await
                {
                    match chunk {
                        Ok(bytes) => {
                            if peer_output
                                .as_mut()
                                .is_some_and(|observer| observer.observe(&bytes))
                            {
                                peer_output = None;
                                producer_load.release_peer_fetch();
                            }
                            if track_first_frame {
                                producer_load.begin_decode();
                            }
                            if first_sse {
                                first_sse = false;
                                let first_ms = t_send.elapsed().as_secs_f64() * 1000.0;
                                if stages_on {
                                    let stages = http_stages_json(http_ttfb_ms, first_ms);
                                    if emit_http_first_sse(
                                        &forward,
                                        &stages,
                                        producer_output_frame.as_mut(),
                                    )
                                    .await
                                        != HandOff::Sent
                                    {
                                        stream_succeeded = false;
                                        break;
                                    }
                                }
                            }
                            if let Some(completion) = &completion {
                                completion.observe_sse_chunk(&bytes);
                            }
                            // Check for stream end marker
                            if track_first_frame
                                && bytes
                                    .as_ref()
                                    .windows(12)
                                    .any(|window| window == b"data: [DONE]")
                            {
                                producer_load.release();
                            }
                            // History and Program stripping are mutually exclusive,
                            // so history sees exactly the bytes we send.
                            let (has_output, history_ready) = match history.as_mut() {
                                Some(attempt) => attempt.observe(Some(&bytes)),
                                None => (
                                    completion_output
                                        .as_mut()
                                        .is_some_and(|observer| observer.observe(Some(&bytes))),
                                    false,
                                ),
                            };
                            let outgoing = match usage_stripper.as_mut() {
                                Some(stripper) => match stripper.push(&bytes) {
                                    Ok(Some(bytes)) => bytes,
                                    Ok(None) => {
                                        if has_output {
                                            producer_load.begin_decode();
                                        }
                                        continue;
                                    }
                                    Err(error) => {
                                        RouterMetrics::record_agent_aware_usage_filter_error();
                                        warn!(event = "token_fact_usage_filter_failed", error);
                                        stream_succeeded = false;
                                        forward.fail(error.to_string());
                                        break;
                                    }
                                },
                                None => bytes,
                            };
                            let sent = forward
                                .send_with_output(
                                    outgoing,
                                    producer_output_frame.as_mut(),
                                    has_output,
                                )
                                .await;
                            if sent != HandOff::Sent {
                                stream_succeeded = false;
                                break;
                            }
                            if let Some(attempt) = history.as_mut().filter(|_| history_ready) {
                                attempt.commit();
                            }
                            if has_output {
                                producer_load.begin_decode();
                            }
                        }
                        Err(e) => {
                            stream_succeeded = false;
                            forward.fail(format!("Stream error: {}", e));
                            break;
                        }
                    }
                }
                if let Some(tail) = usage_stripper
                    .as_mut()
                    .filter(|_| stream_succeeded)
                    .and_then(SseUsageStripper::finish)
                {
                    stream_succeeded = forward.send(tail).await == HandOff::Sent;
                }
                // A clean EOF resolves a pending CR at the observation limit.
                // The delimiter itself was already handed to the client queue.
                if stream_succeeded && !forward.is_closed() {
                    let output = if let Some(attempt) = &mut history {
                        let (output, ready) = attempt.observe(None);
                        if ready {
                            attempt.commit();
                        }
                        output
                    } else {
                        completion_output
                            .as_mut()
                            .is_some_and(|observer| observer.observe(None))
                    };
                    if output {
                        producer_load.begin_decode();
                    }
                }
                if let Some(completion) = &completion {
                    completion.finish_http_stream(stream_succeeded, stream_end);
                }
            });

            let body = Body::from_stream(body_stream);

            let mut response = Response::new(body);
            *response.status_mut() = status;
            *response.headers_mut() = response_headers;
            // For every policy, dropping the body before EOF aborts the producer,
            // including when a retry discards this response. EOF disarms the handle.
            hold_forwarded_stream(response, load, Some(producer.abort_handle()), output_frame)
        }
    }

    pub(super) async fn send_transparent_request(
        &self,
        dispatch: TransparentDispatch<'_>,
        attempt: WorkerAttempt,
        program_completion: Option<ProgramCompletion>,
    ) -> Response {
        let TransparentDispatch {
            headers,
            path,
            method,
            body,
            is_stream,
            start,
        } = dispatch;
        let WorkerAttempt {
            worker,
            load,
            decision_trace,
            history: _,
            peer_fetch,
        } = attempt;
        let url = worker.endpoint_url(path);
        let kv_attempt = load.kv_attempt();

        let (body, mut transfers) = if let Some(epd) = &self.epd {
            if *method == Method::POST && path == "/v1/chat/completions" {
                match epd
                    .prepare(
                        &self.client,
                        body,
                        worker.url(),
                        headers,
                        self.api_key.as_deref(),
                    )
                    .await
                {
                    Ok(value) => value,
                    Err(error) => {
                        RouterMetrics::record_request_error(path, "encoder_error");
                        return error.into_response();
                    }
                }
            } else {
                (body, None)
            }
        } else {
            (body, None)
        };

        // Active mode: only POST bodies on the generation routes carry
        // `kv_transfer_params`. The source slot lives in `load`, freed at the
        // first output event or when the response body ends.
        let mut body = body;
        if let Some(source) = &peer_fetch {
            if *method == Method::POST {
                Self::record_peer_fetch(apply_peer_fetch(&mut body, source), &load);
            } else {
                debug_assert!(false, "peer fetch planned for a non-POST request");
                load.release_peer_fetch();
            }
        }

        debug!("Transparent proxy: forwarding to {}", url);

        // Build the request
        let mut request_builder = match *method {
            Method::GET => self.client.get(&url),
            Method::POST => self.client.post(&url),
            Method::PUT => self.client.put(&url),
            Method::DELETE => self.client.delete(&url),
            Method::PATCH => self.client.patch(&url),
            Method::HEAD => self.client.head(&url),
            _ => {
                RouterMetrics::record_request_error(path, "unsupported_method");
                return (
                    StatusCode::METHOD_NOT_ALLOWED,
                    format!("Method {} not supported", method),
                )
                    .into_response();
            }
        };

        let observe_usage = program_completion.is_some() || kv_attempt.is_some();
        let has_body = !body.is_null();
        if has_body {
            request_builder = request_builder.json(&body);
        }

        // Transparent dispatch never relays the original bytes: a non-null
        // Value is re-serialized and a null Value is dropped. Body metadata
        // from the client is stale in both cases.
        request_builder = header_utils::apply_forwarded_request_headers(
            request_builder,
            headers,
            header_utils::ForwardedRequestHeaders {
                api_key: self.api_key.as_deref(),
                dp_rank: worker.dp_rank(),
                identity_encoding: observe_usage,
                body_reencoded: true,
                router_owned: &[],
            },
        );

        // Send request
        let traffic = UserTraffic::begin(worker.as_ref());
        let outcome = self.worker_outcome(worker.clone());
        let mut streaming_producer = None;
        let response = match otel_http::send_client_request(
            request_builder,
            headers,
            ClientRequestOptions {
                method: method.as_str(),
                url: &url,
                route: Some(path),
                request_phase: Some("inference"),
            },
        )
        .instrument(dispatch_span(decision_trace.as_ref()))
        .await
        {
            Ok(response) => {
                let status = response.status();
                let kv_attempt = load.response_observation(
                    status,
                    worker.url(),
                    program_completion
                        .as_ref()
                        .map(|c| c.dispatch().target_id.as_str()),
                );
                if status.is_success()
                    && observe_usage
                    && header_utils::has_non_identity_content_encoding(response.headers())
                {
                    if let Some(attempt) = &kv_attempt {
                        observe_unavailable(attempt, status, UnavailableReason::ResponseError);
                    }
                    if let Some(completion) = &program_completion {
                        completion.finish(false);
                    }
                    outcome.record(false);
                    RouterMetrics::record_request_error(path, "backend_error");
                    return (
                        StatusCode::BAD_GATEWAY,
                        "Backend ignored Accept-Encoding: identity for an observed response",
                    )
                        .into_response();
                }
                // OutcomeStream settles 2xx when the body ends. Conditional
                // requests can return 304 without a worker failure.
                let outcome = if status.is_success() {
                    Some(outcome)
                } else {
                    outcome.record(status == StatusCode::NOT_MODIFIED || status.is_client_error());
                    None
                };
                if status.is_success() {
                    if let Some(transfers) = transfers.as_mut() {
                        transfers.disarm();
                    }
                }
                let headers = header_utils::preserve_response_headers(response.headers());
                let mut response_builder = Response::builder().status(status.as_u16());

                for (name, value) in headers.iter() {
                    if name != "transfer-encoding" && name != "content-length" {
                        response_builder = response_builder.header(name, value);
                    }
                }

                if !status.is_success() {
                    if let Some(completion) = &program_completion {
                        completion.finish(false);
                    }
                }

                // A stream that holds a peer fetch slot is read by a task, which
                // frees the slot at the first output whatever the client's pace.
                let mut peer_output = load
                    .peer_output_observer(status, response.headers())
                    .filter(|_| is_stream);

                // Only Program completion needs a full JSON buffer. Ordinary KV
                // observation stays on the forwarding stream with a bounded copy.
                if program_completion.is_none() && peer_output.is_none() {
                    let stream = OutcomeStream::new(response.bytes_stream(), outcome);
                    let body = match kv_attempt {
                        Some(attempt) if is_stream => Body::from_stream(
                            usage_stream::observe_sse_stream(stream, Some(attempt), status),
                        ),
                        Some(attempt) => {
                            Body::from_stream(observe_json_stream(stream, Some(attempt), status))
                        }
                        None => Body::from_stream(stream),
                    };
                    let body = if traffic.is_some() {
                        Body::from_stream(UserTraffic::track(traffic, body.into_data_stream()))
                    } else {
                        body
                    };
                    response_builder.body(body).unwrap_or_else(|error| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to build response: {error}"),
                        )
                            .into_response()
                    })
                } else if !is_stream {
                    // Read through `OutcomeStream`, which also records an
                    // outcome if this request is cancelled partway.
                    let body = OutcomeStream::new(response.bytes_stream(), outcome)
                        .try_fold(BytesMut::new(), |mut body, chunk| async move {
                            body.extend_from_slice(&chunk);
                            Ok(body)
                        })
                        .await;
                    match body {
                        Ok(body) => {
                            let bytes = body.freeze();
                            if let Some(attempt) = &kv_attempt {
                                observe_json_response(attempt, status, &bytes);
                            }
                            if status.is_success() {
                                if let Some(completion) = &program_completion {
                                    completion.observe_json(&bytes);
                                    completion.finish(true);
                                }
                            }
                            response_builder
                                .body(Body::from(bytes))
                                .unwrap_or_else(|error| {
                                    (
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        format!("Failed to build response: {error}"),
                                    )
                                        .into_response()
                                })
                        }
                        Err(error) => {
                            if let Some(attempt) = &kv_attempt {
                                observe_unavailable(
                                    attempt,
                                    status,
                                    UnavailableReason::ResponseError,
                                );
                            }
                            if status.is_success() {
                                if let Some(completion) = &program_completion {
                                    completion.finish(false);
                                }
                            }
                            (
                                StatusCode::BAD_GATEWAY,
                                format!("Failed to read backend response: {error}"),
                            )
                                .into_response()
                        }
                    }
                } else {
                    let stream = usage_stream::observe_sse_stream(
                        OutcomeStream::new(response.bytes_stream(), outcome),
                        kv_attempt,
                        status,
                    );
                    let (forward, body_stream) =
                        sse_forward_channel(self.sse_forward_stall_timeout, worker.url(), path);
                    let completion = status.is_success().then_some(program_completion).flatten();
                    let stream_end = StreamEnd::for_http_route(path);
                    let producer_load = load.clone();
                    streaming_producer = Some(tokio::spawn(async move {
                        let mut stream = stream;
                        let mut stream_ok = true;
                        while let Some(chunk) = forward
                            .next_chunk(&mut stream, traffic.as_ref(), &mut stream_ok)
                            .await
                        {
                            match chunk {
                                Ok(bytes) => {
                                    if peer_output
                                        .as_mut()
                                        .is_some_and(|observer| observer.observe(&bytes))
                                    {
                                        peer_output = None;
                                        producer_load.release_peer_fetch();
                                    }
                                    if let Some(completion) = &completion {
                                        completion.observe_sse_chunk(&bytes);
                                    }
                                    if forward.send(bytes).await != HandOff::Sent {
                                        stream_ok = false;
                                        break;
                                    }
                                }
                                Err(error) => {
                                    stream_ok = false;
                                    forward.fail(format!("Stream error: {error}"));
                                    break;
                                }
                            }
                        }
                        if let Some(completion) = completion {
                            completion.finish_http_stream(stream_ok, stream_end);
                        }
                    }));
                    response_builder
                        .body(Body::from_stream(body_stream))
                        .unwrap_or_else(|error| {
                            (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("Failed to build response: {error}"),
                            )
                                .into_response()
                        })
                }
            }
            Err(error) => {
                // The 502 response below still flows through
                if let Some(attempt) = &kv_attempt {
                    observe_unavailable(
                        attempt,
                        StatusCode::BAD_GATEWAY,
                        UnavailableReason::RequestError,
                    );
                }
                // hold_load_until_body_done, which releases the load once
                // its body finishes or is dropped — do not decrement here.
                if let Some(completion) = &program_completion {
                    completion.finish(false);
                }
                // Transport failure: the worker never produced a response.
                outcome.record(false);
                (
                    StatusCode::BAD_GATEWAY,
                    format!("Backend request failed: {error}"),
                )
                    .into_response()
            }
        };
        if response.status().is_success() {
            RouterMetrics::record_request(path);
            RouterMetrics::record_generate_duration(start.elapsed());
        } else if response.status() == StatusCode::NOT_MODIFIED {
            RouterMetrics::record_request(path);
        } else {
            RouterMetrics::record_request_error(path, "backend_error");
        }
        if load.tracks_worker() {
            hold_request_load_with_output_frame(response, load, streaming_producer, None)
        } else {
            response
        }
    }
}
