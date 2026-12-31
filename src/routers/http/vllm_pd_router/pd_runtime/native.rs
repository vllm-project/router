//! Select and book native pairs atomically against live occupancy.
use super::*;

impl PdRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn admit_pair(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        forward_policy_headers: bool,
        defer_decode: bool,
    ) -> Option<Admission> {
        self.admit_pair_with_tokens(
            prefill_workers,
            decode_workers,
            request,
            path,
            headers,
            forward_policy_headers,
            None,
            defer_decode,
        )
        .await
    }

    /// `router_prompts` replaces backend rendering with the router's own
    /// token ids, which is what `grpc://` workers receive.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) async fn admit_pair_with_tokens(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
        forward_policy_headers: bool,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
        defer_decode: bool,
    ) -> Option<Admission> {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        let text = [prefill_policy.as_ref(), decode_policy.as_ref()]
            .iter()
            .any(|policy| !policy.needs_cache_routing_key() && policy.needs_request_text())
            .then(|| serde_json::to_string(request).ok())
            .flatten();
        let needs_headers = forward_policy_headers
            && (prefill_policy.needs_headers() || decode_policy.needs_headers());
        let policy_headers = header_utils::to_policy_headers(headers.filter(|_| needs_headers));
        // Price only candidates that selection could actually pick. A healthy worker
        // serving another model must not deny credit to the rest of the pool; the load- and
        // rank-dependent parts of eligibility are rechecked under the selection lock.
        let priceable_decode: Vec<Arc<dyn Worker>> = decode_workers
            .iter()
            .filter(|worker| {
                worker.is_available()
                    && pd::model_eligible(
                        worker.as_ref(),
                        request.get("model").and_then(Value::as_str),
                    )
            })
            .cloned()
            .collect();
        // One hash cache for the request and one credit decision for both stages. The two
        // renders run concurrently - they are the only network work here - and only the
        // local estimation walks the prompts in sequence.
        let (prefill_inputs, decode_inputs, prices) = match &self.pd_router.kv_state {
            Some(state) => {
                // Capture before rendering. A bypass can skip P after admission,
                // so keep its choices and counters independent of history.
                let history = if !state.history_enabled {
                    None
                } else if self.prefill_bypass.get().is_some() {
                    RouterMetrics::record_history_decision(
                        "prefill_history_input",
                        "bypass_enabled",
                    );
                    None
                } else {
                    let capture =
                        (defer_decode && path == "/v1/completions" && router_prompts.is_none())
                            .then(|| {
                                crate::policies::kv_aware_policy(prefill_policy.as_ref())?
                                    .capture_prefill_history(
                                        prefill_workers,
                                        prefill_history_model(request)?,
                                    )
                            })
                            .flatten();
                    if capture.is_none() {
                        RouterMetrics::record_history_decision(
                            "prefill_history_input",
                            "unsupported_input",
                        );
                    }
                    capture
                };
                let (stages, decode_inputs) = tokio::join!(
                    state.prepare_stages(
                        prefill_workers,
                        &prefill_policy,
                        &priceable_decode,
                        &decode_policy,
                        request,
                        path,
                        headers,
                        router_prompts,
                        defer_decode,
                        history,
                    ),
                    self.pd_router.prepare_decode_inputs(
                        decode_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                );
                let (prefill_inputs, prefill_prices, decode_prices) = stages;
                (
                    Some(prefill_inputs),
                    decode_inputs,
                    (prefill_prices, decode_prices),
                )
            }
            None => {
                let (prefill_inputs, decode_inputs) = tokio::join!(
                    self.pd_router.prepare_prefill_inputs(
                        prefill_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                    self.pd_router.prepare_decode_inputs(
                        decode_workers,
                        request,
                        path,
                        headers,
                        router_prompts,
                    ),
                );
                (prefill_inputs, decode_inputs, (None, None))
            }
        };
        let (prefill_prices, decode_prices) = prices;
        let model_id = request.get("model").and_then(Value::as_str);
        let cache_salt = request
            .get("cache_salt")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty());
        let prefill_tokens = cache_aware_prefill_tokens(
            prefill_inputs
                .as_ref()
                .filter(|_| prefill_policy.name() == "cache_aware"),
        );
        let decode_tokens = decode_inputs.unwrap_or_default();
        let [prefill_cache, decode_cache] = [
            (prefill_policy.as_ref(), prefill_workers, &prefill_tokens),
            (decode_policy.as_ref(), decode_workers, &decode_tokens),
        ]
        .map(|(policy, workers, inputs)| {
            policy.prepare_cache_selection(workers, inputs, model_id, None, cache_salt)
        });
        let kv_affinity =
            kv_aware_ops(decode_policy.as_ref()).is_some_and(|kv| kv.session_affinity_enabled());
        let pins = self.policy_registry.stage_pins();
        let stage_pin = pins
            .prefill
            .for_policy(prefill_policy.name())
            .or_else(|| pins.decode.for_policy(decode_policy.name()))
            .is_some();
        // One identity for the kv_aware decode binding and the stage pin.
        let identity = (kv_affinity || stage_pin)
            .then(|| {
                crate::request_identity::resolve_affinity_identity(
                    headers,
                    crate::request_identity::IdentityFields::from_body(request),
                )
                .ok()
                .flatten()
            })
            .flatten();
        let affinity_key = identity.clone().and_then(|identity| {
            PdRuntime::affinity_key_from_identity(decode_policy.as_ref(), identity, request)
        });
        let session_key = identity
            .filter(|_| stage_pin)
            .map(|identity| crate::session_affinity::pin_key_from_identity(&identity, model_id));
        // The prepared selection gates deferral; token inputs are retained so
        // cache matches can be recomputed against the tree at dispatch.
        let decode_cache = decode_cache.map(Arc::new);
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: prefill_inputs.as_ref(),
            model_id,
            legacy_policy_input: text.as_deref(),
            prefill_cache: prefill_cache.as_ref(),
            decode_cache: decode_cache.as_deref(),
            headers: policy_headers.as_ref(),
            affinity_key: affinity_key.clone(),
            session: self.stage_session(session_key.as_deref()),
            lora_name: request.get(NAMED_LORA_FIELD).and_then(Value::as_str),
            cache_salt,
            prefill_pricing: prefill_prices.as_ref().map(StagePricing::Prepared),
            decode_pricing: decode_prices.as_ref().map(StagePricing::Prepared),
            route: path,
            probe: false,
        };
        // Existing deployments configure a common connector. Discovery parses
        // registrations with that connector; no new pair compatibility is
        // inferred from KV overlap or DP rank equality.
        let (selection, attempt) = self.pd_router.select_and_admit_with(
            prefill_workers,
            decode_workers,
            &context,
            defer_decode,
        )?;
        let session_hold = attempt
            .decode_pending_commit()
            .then(|| {
                self.policy_registry
                    .stage_pins()
                    .decode
                    .hold(session_key.as_deref())
            })
            .flatten();
        let prefill_observation = prefill_prices
            .as_ref()
            .filter(|prices| prices.prefill_history)
            .and_then(|prices| {
                let worker = prefill_workers.get(selection.prefill.worker_index)?;
                let [ids] = prefill_inputs
                    .as_ref()?
                    .get(worker.base_url())?
                    .prompts
                    .as_deref()?
                else {
                    return None;
                };
                let (ticket, min_blocks) = prices.prefill_observation(worker.as_ref(), ids)?;
                Some(PrefillObservation {
                    input_tokens: ids.len(),
                    ticket,
                    min_blocks,
                })
            });
        Some(Admission {
            selection,
            prefill_observation,
            attempt,
            decode_tokens: decode_cache.map(|_| decode_tokens),
            affinity_key,
            session_key,
            session_hold,
        })
    }

    /// Select a P/D pair among the discovered instances. Request headers reach
    /// the policies, so session-aware policies behave as in direct-URL mode.
    pub(in crate::routers::http::vllm_pd_router) async fn admit_discovered_pair(
        &self,
        request: &Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Result<AdmittedPair, String> {
        let prefill_workers = self.native_discovery_candidates(ServiceType::Prefill)?;
        let decode_workers = self.native_discovery_candidates(ServiceType::Decode)?;
        let admission = self
            .admit_pair(
                &prefill_workers,
                &decode_workers,
                request,
                path,
                headers,
                true,
                self.decode_commit_can_defer(&prefill_workers),
            )
            .await
            .ok_or_else(|| "No eligible P/D pair".to_string())?;
        let selection = &admission.selection;
        Ok(AdmittedPair {
            prefill: prefill_workers[selection.prefill.worker_index].clone(),
            decode: decode_workers[selection.decode.worker_index].clone(),
            admission,
        })
    }

    /// Discovery supplies candidates; admission and dispatch are shared with static pools.
    pub(super) async fn process_vllm_request(
        &self,
        request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Response {
        let (
            prefill_worker,
            decode_worker,
            Admission {
                attempt,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
                ..
            },
        ) = match self.admit_discovered_pair(&request, path, headers).await {
            Ok(AdmittedPair {
                prefill,
                decode,
                admission,
            }) => (prefill, decode, admission),
            Err(error) => {
                RouterMetrics::record_pd_error("server_selection");
                return (StatusCode::SERVICE_UNAVAILABLE, error).into_response();
            }
        };
        // The admission-time decode pick is provisional when the commitment is
        // deferred: it seeds the request id and the Prefill parameters only.
        let commit = attempt.decode_pending_commit().then(|| {
            DecodeCommitInput::for_request(
                DecodePoolSource::Discovery,
                PdEndpoint::for_worker(decode_worker.as_ref()),
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
                &request,
                path,
                None,
            )
        });
        match self
            .process_vllm_two_stage_request(
                request,
                prefill_worker,
                decode_worker,
                path,
                headers,
                attempt.clone(),
                None,
                commit.as_ref(),
                None,
            )
            .await
        {
            Ok(response) => attempt.track_response(response),
            Err(error) => error.into_response(),
        }
    }

    pub(super) async fn native_http(
        &self,
        body: Value,
        path: &str,
        headers: Option<&HeaderMap>,
    ) -> Response {
        // Body is already a serde_json::Value, use it directly
        let request_json = body;

        if self.use_discovery {
            // Discovery mode - use vLLM-specific two-stage processing
            self.process_vllm_request(request_json, path, headers).await
        } else {
            // Direct URL mode - use worker registry, filtered by availability
            if let Some(state) = &self.pd_router.kv_state {
                state.start_prefill_observer();
            }
            let all_prefill = self.pd_router.worker_registry.get_prefill_workers();
            let prefill_workers: Vec<Arc<dyn Worker>> = all_prefill
                .iter()
                .filter(|w| w.is_available())
                .cloned()
                .collect();
            let all_decode = self.pd_router.worker_registry.get_decode_workers();
            let decode_workers: Vec<Arc<dyn Worker>> = all_decode
                .iter()
                .filter(|w| w.is_available())
                .cloned()
                .collect();

            if prefill_workers.is_empty() || decode_workers.is_empty() {
                RouterMetrics::record_pd_error("server_selection");
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "No available workers: {} prefill, {} decode",
                        prefill_workers.len(),
                        decode_workers.len()
                    ),
                )
                    .into_response();
            }

            let Admission {
                selection,
                prefill_observation,
                attempt,
                decode_tokens,
                affinity_key,
                session_key,
                session_hold,
            } = match self
                .admit_pair(
                    &prefill_workers,
                    &decode_workers,
                    &request_json,
                    path,
                    headers,
                    true,
                    self.decode_commit_can_defer(&prefill_workers),
                )
                .await
            {
                Some(admitted) => admitted,
                None => {
                    RouterMetrics::record_pd_error("server_selection");
                    return (StatusCode::SERVICE_UNAVAILABLE, "No eligible P/D pair")
                        .into_response();
                }
            };
            let prefill_idx = selection.prefill.worker_index;
            let decode_idx = selection.decode.worker_index;

            let prefill_worker = &prefill_workers[prefill_idx];
            let decode_worker = &decode_workers[decode_idx];

            // Mirrors the discovery path: a deferred commitment re-selects the
            // decode target once the Prefill response is in.
            let commit = attempt.decode_pending_commit().then(|| {
                DecodeCommitInput::for_request(
                    DecodePoolSource::Registry,
                    selection.decode.endpoint.clone(),
                    decode_tokens,
                    affinity_key,
                    session_key,
                    session_hold,
                    &request_json,
                    path,
                    None,
                )
            });

            debug!(
                "Transparent proxy: prefill={}, decode={}, deferred={}",
                prefill_worker.url(),
                decode_worker.url(),
                commit.is_some()
            );

            // Execute two-stage processing
            match self
                .process_vllm_two_stage_request(
                    request_json,
                    prefill_worker.clone(),
                    decode_worker.clone(),
                    path,
                    headers,
                    attempt.clone(),
                    None,
                    commit.as_ref(),
                    prefill_observation,
                )
                .await
            {
                Ok(response) => attempt.track_response(response),
                Err(error) => error.into_response(),
            }
        }
    }
}
