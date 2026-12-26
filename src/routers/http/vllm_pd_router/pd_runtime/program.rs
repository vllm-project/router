//! One bound decode per turn, one prefill choice shared by warm and cold dispatch.
use super::*;
use crate::routers::http::pd_warm_remote::{self, RunningTurn, WarmOutcome};

impl PdRuntime {
    pub(super) async fn program(
        &self,
        mut request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
        turn: AuthorizedTurn<'_>,
    ) -> Response {
        let AuthorizedTurn {
            runtime,
            mut completion,
            decode_targets,
            streaming,
        } = turn;
        // Transfer addresses and block IDs can only come from registered engines.
        if let Some(object) = request.as_object_mut() {
            object.remove("kv_transfer_params");
        }
        let target_id = completion.dispatch().target_id.clone();
        let discovered = self
            .use_discovery
            .then(|| self.discovery_program_guard(&target_id));
        // Admission waits, so resolve the committed D against the live pool
        // instead of the candidate list used to propose targets before the wait.
        let eligibility = super::program_decode::ProgramEligibility::new(self, &request, false);
        let Some(decode_worker) = self
            .program_decode_worker(&target_id)
            .filter(|worker| eligibility.allows_decode(worker.as_ref()))
        else {
            return program_unavailable(&completion, "Program decode target left the pool");
        };
        // Snapshot once per turn: upstream returns a Result now, and the
        // cold fallback below reuses the selection made from this snapshot.
        let mut prefill_candidates = match self.program_prefill_candidates() {
            Ok(candidates) => candidates,
            Err(error) => {
                RouterMetrics::record_pd_error("server_selection");
                return program_unavailable(&completion, &error);
            }
        };
        // Pricing can send the prompt to every candidate's render endpoint.
        // Restrict the pool before preparing inputs, including for warm fallback.
        prefill_candidates.retain(|(_, worker)| {
            eligibility.allows_prefill(worker.as_ref(), decode_worker.as_ref())
        });
        let workers: Vec<_> = prefill_candidates
            .iter()
            .map(|(_, worker)| worker.clone())
            .collect();
        let Some((index, prefill_trace)) =
            self.select_program_prefill_index(&workers, &request, path, headers)
        else {
            RouterMetrics::record_pd_error("server_selection");
            return program_unavailable(&completion, "No feasible registered P/D pair");
        };
        let (prefill_id, prefill_worker) = prefill_candidates.swap_remove(index);
        if let Some(warm_remote) = &runtime.warm_remote {
            if !self.use_discovery && matches!(self.kv_connector, KvConnector::Nixl) {
                if !eligibility.allows_decode(decode_worker.as_ref()) {
                    return program_unavailable(&completion, "Program decode eligibility changed");
                }
                let mut metrics = RequestMetrics::new(path);
                let outcome = pd_warm_remote::WarmRequest {
                    client: &self.pd_router.client,
                    request: &request,
                    path,
                    headers,
                    prefill_worker: &prefill_worker,
                    decode_worker: &decode_worker,
                    targets: &decode_targets,
                    prefill_trace: prefill_trace.as_ref(),
                }
                .execute(
                    runtime,
                    warm_remote.clone(),
                    &mut RunningTurn(&mut completion),
                    &self.pd_router.pd_load,
                )
                .await;
                let result =
                    match outcome {
                        WarmOutcome::Declined => None,
                        WarmOutcome::Rejected(error) => {
                            Some(Err(pd_program_adapter::error_response(error)))
                        }
                        WarmOutcome::Handled(result) => Some(result.map_err(|error| {
                            (StatusCode::SERVICE_UNAVAILABLE, error).into_response()
                        })),
                    };
                if let Some(result) = result {
                    metrics.record();
                    return match result {
                        Ok((response, context)) => {
                            finish::program_response(response, completion, streaming, path, context)
                        }
                        Err(response) => {
                            RouterMetrics::record_pd_error("program_warm_remote");
                            completion.finish(false);
                            response
                        }
                    };
                }
            }
        }
        let permit = match runtime
            .reserve_prefill(&prefill_id, completion.dispatch())
            .await
        {
            Ok(permit) => permit,
            Err(error) => {
                completion.finish(false);
                return pd_program_adapter::error_response(error);
            }
        };
        let current = || {
            eligibility.allows_decode(decode_worker.as_ref())
                && eligibility.allows_prefill(prefill_worker.as_ref(), decode_worker.as_ref())
                && runtime
                    .observations
                    .dispatch_is_current(completion.dispatch())
                && match &discovered {
                    Some(check) => check(&prefill_id),
                    None => {
                        self.pd_router.worker_registry.is_current(&prefill_worker)
                            && self.pd_router.worker_registry.is_current(&decode_worker)
                    }
                }
        };
        if !current() {
            return program_unavailable(
                &completion,
                "PD target changed while waiting for prefill capacity",
            );
        }
        // Program turns bypass native selection, so charge their P and D
        // occupancy explicitly; otherwise they would be invisible to native
        // admission and to `/metrics`.
        let attempt = self.pd_router.pd_load.admit_program(
            prefill_worker.clone(),
            decode_worker.clone(),
            false,
            prefill_trace,
        );
        let result = self
            .process_vllm_two_stage_request(
                request,
                prefill_worker.clone(),
                decode_worker.clone(),
                path,
                headers,
                attempt.clone(),
                Some(ProgramPrefill {
                    permit,
                    current: &current,
                    deadline: runtime.queue_deadline(completion.dispatch()),
                }),
                None,
            )
            .await;
        match result {
            Ok(response) => finish::program_response(
                attempt.track_response(response),
                completion,
                streaming,
                path,
                None,
            ),
            Err(error) => {
                completion.finish(false);
                error.into_response()
            }
        }
    }
}
