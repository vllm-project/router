//! A verified P/D pair is valid for one turn. Choose a route once, reuse
//! the existing D registration on fallback, and hand all remote results to
//! the same decode path.
use super::*;
use crate::routers::http::pd_program_adapter::within_queue_deadline;
use crate::routers::http::pd_types::{PdAttempt, PdLoadManager};

/// Borrowed request and already selected workers. Only the caller owns
/// completion, the execution permit and publication of the final response.
pub(in crate::routers::http) struct WarmRequest<'a> {
    pub client: &'a reqwest::Client,
    pub request: &'a Value,
    pub path: &'a str,
    pub headers: Option<&'a HeaderMap>,
    pub prefill_worker: &'a Arc<dyn Worker>,
    pub decode_worker: &'a Arc<dyn Worker>,
    pub targets: &'a [ProgramTarget],
    pub prefill_trace: Option<&'a KvDecisionTrace>,
}

struct VerifiedPair<'a> {
    input: &'a WarmRequest<'a>,
    runtime: &'a PdProgramExecution,
    remote: &'a PdWarmRemoteRuntime,
    p: ProgramTarget,
    d: &'a ProgramTarget,
    pe: EngineIdentity,
    de: EngineIdentity,
    revision: u64,
    handoff_metric: Handoff,
}

#[derive(Debug)]
enum TurnError {
    Message(String),
    QueueTimeout,
}

impl From<String> for TurnError {
    fn from(error: String) -> Self {
        Self::Message(error)
    }
}

struct Plan {
    route: PdPath,
    candidate: Option<Candidate>,
    predicted: Option<f64>,
    local_permit: Option<OwnedSemaphorePermit>,
    local_running_limit: usize,
}

impl Plan {
    fn cold(&mut self) {
        self.route = PdPath::ColdRemote;
        self.predicted = None;
        self.local_permit.take();
    }

    fn remote_params(&mut self, remote: &PdWarmRemoteRuntime) -> Option<&Value> {
        if self.route != PdPath::WarmRemote {
            return None;
        }
        // A P queue wait can consume the candidate's remaining lease.
        if !self.candidate.as_ref().is_some_and(|candidate| {
            let margin = remote
                .config
                .lease_margin_seconds
                .max(candidate.engine.read_margin_millis as f64 / 1000.0);
            candidate.expires > Instant::now() + Duration::from_secs_f64(margin)
        }) {
            self.cold();
            remote.count("expired_before_read");
            return None;
        }
        self.candidate.as_ref().map(|candidate| &candidate.params)
    }
}

impl VerifiedPair<'_> {
    async fn choose(
        &self,
        dispatch: &ProgramDispatch,
        prompt: &[u32],
        identity: [u8; 32],
    ) -> Result<Plan, ScheduleError> {
        let remote = self.remote;
        let cfg = &remote.config;
        let obs = &self.runtime.observations;
        let p = &self.p;
        let d = self.d;
        let deadline = self.runtime.queue_deadline(dispatch);
        self.runtime.check_queue_budget(dispatch)?;
        let mut candidate = if cfg.warm_remote || cfg.local_append {
            remote.claim(dispatch, prompt, identity)
        } else {
            None
        };
        if let Some(c) = candidate.as_ref() {
            // A restarted source can reuse the exact same address.
            let worker_api_key = self.remote.engine_api_key();
            let source = within_queue_deadline(
                deadline,
                identify_uncached(
                    self.input.client,
                    &c.source,
                    self.input.headers,
                    worker_api_key.as_deref(),
                    cfg,
                ),
            )
            .await?;
            if c.topology_revision != self.revision
                || source.as_ref().ok() != Some(&c.engine)
                || c.engine.profile != self.de.profile
                || !c.engine.bidirectional
            {
                candidate = None;
                remote.count("source_epoch_rejected");
            }
        }
        let local_coverage = if cfg.local_append
            && self.de.local_miss_guard
            && self.de.local_prefix_probe
            && candidate
                .as_ref()
                .is_some_and(|c| c.source == *d && c.engine == self.de)
        {
            let worker_api_key = self.remote.engine_api_key();
            within_queue_deadline(
                deadline,
                local_prefix(
                    self.input.client,
                    d,
                    self.input.request,
                    self.input.headers,
                    worker_api_key.as_deref(),
                    &self.de,
                    cfg.max_metadata_bytes,
                ),
            )
            .await?
            .filter(|n| *n <= prompt.len())
        } else {
            None
        };
        let pressure_ok = obs
            .pd_prefill_kv_usage(&p.base_url)
            .is_none_or(|load| load >= cfg.warm_min_p_kv_usage)
            && obs
                .pd_prefill_load(&p.base_url)
                .is_none_or(|load| load <= cfg.warm_max_p_running);
        let route = if cfg.warm_remote
            && self.pe.bidirectional
            && self.pe.fail_on_load_error
            && candidate.is_some()
            && pressure_ok
        {
            PdPath::WarmRemote
        } else {
            if cfg.warm_remote && candidate.is_some() && !pressure_ok {
                remote.count("warm_skipped_pressure");
            }
            PdPath::ColdRemote
        };
        let mut plan = Plan {
            route,
            candidate,
            predicted: None,
            local_permit: None,
            local_running_limit: 0,
        };
        if let Some(running) = obs.pd_rank_load(&d.id) {
            self.compare_costs(&mut plan, prompt.len(), running, local_coverage);
        }
        self.runtime.check_queue_budget(dispatch)?;
        Ok(plan)
    }

    /// A lease is evidence of availability. Only comparable measurements
    /// for this engine profile can justify the local execution shortcut.
    fn compare_costs(
        &self,
        plan: &mut Plan,
        context: usize,
        running: usize,
        local_coverage: Option<usize>,
    ) {
        let cfg = &self.remote.config;
        let Some(table) = cfg
            .calibration
            .as_ref()
            .filter(|t| t.profile == self.de.profile)
        else {
            return;
        };
        let estimate = |path, miss| {
            table.estimate(
                path,
                context,
                miss,
                running,
                self.remote.correction(path, &self.d.id),
            )
        };
        let coverage = plan
            .candidate
            .as_ref()
            .filter(|_| plan.route == PdPath::WarmRemote)
            .map_or(0, |c| c.prefix.len());
        plan.predicted = estimate(plan.route, context.saturating_sub(coverage));
        if plan.route == PdPath::WarmRemote {
            if let (Some(warm), Some(cold)) =
                (plan.predicted, estimate(PdPath::ColdRemote, context))
            {
                if warm + table.min_route_gain_seconds >= cold {
                    plan.route = PdPath::ColdRemote;
                    plan.predicted = Some(cold);
                    self.remote.count("calibrated_cold_preferred");
                }
            }
        }
        let Some(miss) = local_coverage
            .map(|n| context.saturating_sub(n))
            .filter(|m| *m <= cfg.local_execution_budget_tokens)
        else {
            return;
        };
        let (Some(remote), Some(local)) = (plan.predicted, estimate(PdPath::LocalAppend, miss))
        else {
            return;
        };
        if local + table.min_route_gain_seconds >= remote {
            return;
        }
        let Some(permit) = self.remote.local_permit(&self.d.id) else {
            return;
        };
        plan.local_permit = Some(permit);
        plan.route = PdPath::LocalAppend;
        plan.predicted = Some(local);
        plan.local_running_limit = table
            .cells
            .iter()
            .find(|c| {
                c.path == PdPath::LocalAppend
                    && (c.context_min..=c.context_max).contains(&context)
                    && (c.miss_min..=c.miss_max).contains(&miss)
                    && (c.running_min..=c.running_max).contains(&running)
            })
            .map_or(0, |c| c.running_max);
    }

    fn registrations_live(&self, local: bool) -> bool {
        let registry = &self.runtime.worker_registry;
        registry.revision() == self.revision
            && current_warm_worker(registry, self.input.decode_worker)
            && (local || current_warm_worker(registry, self.input.prefill_worker))
    }

    /// Verify before the first charge and before either kind of retry.
    /// An existing P permit grants no right to send to a removed worker.
    async fn check_start(
        &self,
        dispatch: &ProgramDispatch,
        local: bool,
    ) -> Result<(), ScheduleError> {
        self.runtime.check_queue_budget(dispatch)?;
        if !self.registrations_live(local) {
            return Err(ScheduleError::NoTargets);
        }
        let (first, expected) = if local {
            (self.d, &self.de)
        } else {
            (&self.p, &self.pe)
        };
        let identity = within_queue_deadline(
            self.runtime.queue_deadline(dispatch),
            self.remote
                .identify(self.input.client, first, self.input.headers, self.revision),
        )
        .await?;
        if identity.as_ref().ok() != Some(expected) || !self.registrations_live(local) {
            self.remote
                .invalidate_target(&first.base_url, first.dp_rank);
            return Err(ScheduleError::NoTargets);
        }
        if !self.runtime.observations.dispatch_is_current(dispatch) {
            return Err(ScheduleError::NoTargets);
        }
        self.runtime.check_queue_budget(dispatch)
    }

    /// The wait keeps the Program's D seat, so never start it for a P that is
    /// already gone. P can still change meanwhile: `check_start` runs after it.
    async fn reserve_prefill(
        &self,
        dispatch: &ProgramDispatch,
    ) -> Result<OwnedSemaphorePermit, ScheduleError> {
        if !self.registrations_live(false) {
            return Err(ScheduleError::NoTargets);
        }
        self.runtime.reserve_prefill(&self.p.id, dispatch).await
    }

    /// Local execution already owns D. Only a remote retry needs P.
    async fn activate_fallback(
        &self,
        dispatch: &ProgramDispatch,
        attempt: &PdAttempt,
    ) -> Result<OwnedSemaphorePermit, ScheduleError> {
        let permit = self.reserve_prefill(dispatch).await?;
        self.check_start(dispatch, false).await?;
        let activated = attempt.activate_local_fallback();
        if !activated {
            return Err(ScheduleError::NoTargets);
        }
        Ok(permit)
    }

    #[allow(clippy::result_large_err)]
    async fn read(
        &mut self,
        dispatch: &ProgramDispatch,
        params: Option<&Value>,
    ) -> Result<Value, PrefillError> {
        let worker_api_key = self.remote.engine_api_key();
        prefill(
            self.input.client,
            &self.p,
            self.input.request,
            self.input.headers,
            worker_api_key.as_deref(),
            params,
            &self.remote.config,
            self.runtime.queue_deadline(dispatch),
            &mut self.handoff_metric,
        )
        .await
    }

    /// Initial remote work and local fallback have exactly the same P→D contract.
    async fn handoff(
        &mut self,
        attempt: &PdAttempt,
        dispatch: &ProgramDispatch,
        route: PdPath,
        response: Result<Value, PrefillError>,
        permit: Option<OwnedSemaphorePermit>,
    ) -> Result<TurnResult, TurnError> {
        let value = match response {
            Ok(value) => value,
            Err(PrefillError::QueueTimeout) => return Err(TurnError::QueueTimeout),
            Err(PrefillError::Upstream(response)) => {
                RouterMetrics::record_pd_prefill_error(&self.p.base_url);
                let pending = permit.map(|slot| attempt.hold_prefill_body(slot));
                return Ok(TurnResult::Forward(forward_backend_response(
                    response, pending,
                )));
            }
            Err(PrefillError::Failed(error)) => {
                RouterMetrics::record_pd_prefill_error(&self.p.base_url);
                return Err(error.into());
            }
        };
        attempt.finish_prefill();
        drop(permit);
        if value
            .pointer("/kv_transfer_params/pd_instance_epoch")
            .and_then(Value::as_str)
            != Some(self.pe.instance_epoch.as_str())
        {
            self.remote
                .invalidate_target(&self.p.base_url, self.p.dp_rank);
            return Err("P response instance epoch mismatch".to_string().into());
        }
        if route == PdPath::WarmRemote {
            if let Some(feedback) = value.pointer("/kv_transfer_params/pd_feedback") {
                let external = feedback
                    .get("external_cached_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if external > 0 {
                    self.remote.count("warm_external_read");
                    self.remote.read_outcome_in_profile(true, &self.de.profile);
                } else {
                    self.remote.count("warm_local_cache_hit");
                }
            }
        }
        let mut params = value["kv_transfer_params"].clone();
        params["do_remote_prefill"] = json!(true);
        params["do_remote_decode"] = json!(false);
        self.decode(attempt, dispatch, route, params).await
    }

    async fn decode(
        &mut self,
        attempt: &PdAttempt,
        dispatch: &ProgramDispatch,
        route: PdPath,
        params: Value,
    ) -> Result<TurnResult, TurnError> {
        let input = self.input;
        let d = self.d;
        let registry = &self.runtime.worker_registry;
        // Local work checked D immediately before activation. Remote work
        // must check it again after the asynchronous P phase.
        if (route != PdPath::LocalAppend
            && self
                .remote
                .identify(input.client, d, input.headers, self.revision)
                .await?
                != self.de)
            || registry.revision() != self.revision
            || !current_warm_worker(registry, input.decode_worker)
        {
            self.remote.invalidate_target(&d.base_url, d.dp_rank);
            return Err("D epoch changed before dispatch".to_string().into());
        }
        if !self.runtime.observations.dispatch_is_current(dispatch) {
            return Err("Program expired before decode".to_string().into());
        }
        let mut dr = input.request.clone();
        dr["kv_transfer_params"] = params;
        let worker_api_key = self.remote.engine_api_key();
        let request = builder(
            input.client,
            d,
            input.path,
            input.headers,
            worker_api_key.as_deref(),
        )
        .json(&dr);
        // Local Decode starts the attempt. Remote Decode continues the Prefill attempt.
        if route == PdPath::LocalAppend {
            self.runtime
                .check_queue_budget(dispatch)
                .map_err(|_| TurnError::QueueTimeout)?;
        }
        let started = Instant::now();
        let metric = d.base_url.strip_prefix("http://").unwrap_or(&d.base_url);
        RouterMetrics::record_pd_decode_request(metric);
        attempt.begin_decode();
        let response = crate::otel_http::send_request(request)
            .await
            .inspect(|response| {
                self.handoff_metric
                    .finish(HandoffOutcome::status(response.status()))
            })
            .inspect_err(|error| self.handoff_metric.finish(HandoffOutcome::transport(error)))
            .map_err(|_| TurnError::Message("PD decode transport failure".into()))?;
        match gate_response(
            response,
            input.request.get("stream") == Some(&Value::Bool(true)),
            self.remote.config.max_metadata_bytes,
            self.remote.config.max_response_bytes,
        )
        .await?
        {
            GateOutcome::Ready(response) => Ok(TurnResult::Dispatch(response, started)),
            GateOutcome::Forward(response) => {
                RouterMetrics::record_pd_decode_error(metric);
                Ok(TurnResult::Forward(response))
            }
        }
    }
}

impl WarmRequest<'_> {
    pub(in crate::routers::http) async fn execute(
        self,
        runtime: &PdProgramExecution,
        warm_remote: Arc<PdWarmRemoteRuntime>,
        turn: &mut RunningTurn<'_>,
        pd_load: &Arc<PdLoadManager>,
    ) -> WarmOutcome {
        if runtime.discovery {
            warm_remote.count("unverified_discovery_fallback");
            return WarmOutcome::Declined;
        }
        let registry = &runtime.worker_registry;
        let topology_revision = registry.revision();
        if !can_plan_warm_turn(registry, self.prefill_worker, self.decode_worker) {
            return WarmOutcome::Handled(Err(
                "PD registration changed before warm execution".into()
            ));
        }
        let Some(prompt) = exact_request(
            self.request,
            self.path,
            warm_remote.config.max_prefix_tokens,
        ) else {
            warm_remote.count("request_shape_unsupported");
            return WarmOutcome::Declined;
        };
        let mut dispatch = turn.dispatch().clone();
        let Some(d) = self.targets.iter().find(|d| d.id == dispatch.target_id) else {
            return WarmOutcome::Declined;
        };
        let p = crate::routers::http::pd_program_adapter::worker_target(self.prefill_worker);
        let deadline = runtime.queue_deadline(&dispatch);
        let identities = within_queue_deadline(deadline, async {
            tokio::join!(
                warm_remote.identify(self.client, d, self.headers, topology_revision),
                warm_remote.identify(self.client, &p, self.headers, topology_revision)
            )
        })
        .await;
        let (de, pe) = match identities {
            Ok((Ok(d), Ok(p))) if d.profile == p.profile => (d, p),
            Err(error) => return WarmOutcome::Rejected(error),
            Ok(_) => {
                warm_remote.count("capability_cold_fallback");
                warm_remote.invalidate_target(&d.base_url, d.dp_rank);
                return WarmOutcome::Declined;
            }
        };
        let mut pair = VerifiedPair {
            handoff_metric: Handoff::default(),
            runtime,
            remote: &warm_remote,
            input: &self,
            p,
            d,
            pe,
            de,
            revision: topology_revision,
        };
        let identity = request_identity(self.request);
        let mut plan = match pair.choose(&dispatch, &prompt, identity).await {
            Ok(plan) => plan,
            Err(error) => return WarmOutcome::Rejected(error),
        };
        let event_revision = warm_remote.revision_for(d);
        let started = Instant::now();
        let local = plan.route == PdPath::LocalAppend;
        let mut permit = if local {
            None
        } else {
            match pair.reserve_prefill(&dispatch).await {
                Ok(slot) => Some(slot),
                Err(error) => return WarmOutcome::Rejected(error),
            }
        };
        if let Err(error) = pair.check_start(&dispatch, local).await {
            return WarmOutcome::Rejected(error);
        }
        let attempt = pd_load.admit_program(
            self.prefill_worker.clone(),
            self.decode_worker.clone(),
            local,
            None,
        );
        let original_attempt = dispatch.attempt_id();
        let trace_attempt = |current: &ProgramDispatch| {
            self.prefill_trace
                .filter(|_| crate::otel_trace::is_otel_enabled())
                .map_or_else(tracing::Span::none, |trace| {
                    trace.program_attempt_span(current.attempt_id() != original_attempt)
                })
        };
        let mut attempt_span = trace_attempt(&dispatch);

        // A local rejection and a warm-read failure are mutually exclusive.
        // The former still owns D and needs a new P charge. The latter keeps
        // its existing P permit. Neither borrows another turn's generation.
        let local_result = if local {
            let params = json!({
                "do_remote_decode":false,
                "do_remote_prefill":false,
                "pd_local_max_miss_tokens":warm_remote.config.local_execution_budget_tokens,
                "pd_local_max_running_requests":plan.local_running_limit,
                "pd_local_max_local_prefills":warm_remote.config.max_local_requests_per_target
            });
            match pair.decode(&attempt, &dispatch, plan.route, params).await {
                Ok(response) => Some(response),
                Err(TurnError::QueueTimeout) => {
                    return WarmOutcome::Rejected(ScheduleError::QueueTimeout);
                }
                Err(TurnError::Message(_)) => {
                    plan.cold();
                    if let Err(error) = runtime.check_queue_budget(&dispatch) {
                        return WarmOutcome::Rejected(error);
                    }
                    if !pair.registrations_live(false) {
                        return WarmOutcome::Rejected(ScheduleError::NoTargets);
                    }
                    let Some(next) = turn.restart() else {
                        return WarmOutcome::Handled(Err(
                            "Cold retry resource recheck failed".into()
                        ));
                    };
                    dispatch = next;
                    attempt_span = trace_attempt(&dispatch);
                    warm_remote.count("local_guard_cold_retry");
                    permit = match pair.activate_fallback(&dispatch, &attempt).await {
                        Ok(slot) => Some(slot),
                        Err(error) => return WarmOutcome::Rejected(error),
                    };
                    None
                }
            }
        } else {
            None
        };

        let result = if let Some(response) = local_result {
            Ok(response)
        } else {
            let params = plan.remote_params(&warm_remote);
            let reading_warm = params.is_some();
            let url = &pair.p.base_url;
            RouterMetrics::record_pd_prefill_request(url.strip_prefix("http://").unwrap_or(url));
            let mut response = pair
                .read(&dispatch, params)
                .instrument(KvDecisionTrace::prefill_dispatch_span(&attempt_span))
                .await;
            let retry = reading_warm
                && match &response {
                    Err(PrefillError::Upstream(response)) => response.status().is_server_error(),
                    Err(PrefillError::Failed(_)) => true,
                    Ok(_) | Err(PrefillError::QueueTimeout) => false,
                };
            if retry {
                pair.handoff_metric.finish(HandoffOutcome::Failed);
                drop(response);
                if let Err(error) = pair.check_start(&dispatch, false).await {
                    return WarmOutcome::Rejected(error);
                }
                let Some(next) = turn.restart() else {
                    return WarmOutcome::Handled(Err("Cold retry resource recheck failed".into()));
                };
                dispatch = next;
                attempt_span = trace_attempt(&dispatch);
                warm_remote.count("warm_read_cold_retry");
                warm_remote.read_outcome_in_profile(false, &pair.de.profile);
                plan.cold();
                response = pair
                    .read(&dispatch, None)
                    .instrument(KvDecisionTrace::prefill_dispatch_span(&attempt_span))
                    .await;
            }
            pair.handoff(&attempt, &dispatch, plan.route, response, permit)
                .await
        };
        // Metadata or epoch validation can stop a handoff before Decode.
        pair.handoff_metric.finish(HandoffOutcome::Failed);
        // Local prefill is over at the first generated output. D load and
        // the independent execution permit follow the response body.
        drop(plan.local_permit.take());
        match result {
            Ok(TurnResult::Dispatch(response, d_started)) => {
                let response = attempt.track_response(response);
                WarmOutcome::Handled(Ok((
                    response,
                    Some(Box::new(PdResponseContext {
                        runtime: warm_remote.clone(),
                        observations: runtime.observations.clone(),
                        worker_registry: runtime.worker_registry.clone(),
                        topology_revision,
                        dispatch,
                        source: d.clone(),
                        engine: pair.de,
                        prompt,
                        identity,
                        path: plan.route,
                        predicted: plan.predicted,
                        started,
                        d_started,
                        output: Vec::new(),
                        observed_prompt: None,
                        observed_output_count: None,
                        params: None,
                        invalid: false,
                        first_output: None,
                        event_revision,
                    })),
                )))
            }
            Ok(TurnResult::Forward(response)) => {
                attempt.finish_decode();
                // The upstream error is forwarded unchanged; the body tracker
                // settles the Program turn as failed without publishing candidates.
                WarmOutcome::Handled(Ok((response, None)))
            }
            Err(TurnError::QueueTimeout) => WarmOutcome::Rejected(ScheduleError::QueueTimeout),
            Err(TurnError::Message(error)) => WarmOutcome::Handled(Err(error)),
        }
    }
}
