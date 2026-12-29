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
            mut routing_stage,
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
        // Admission waits, so resolve the committed D against the live pool
        // instead of the candidate list used to propose targets before the wait.
        let Some(decode_worker) = self.program_decode_worker(&target_id) else {
            return program_unavailable(&completion, "Program decode target left the pool");
        };
        // Snapshot once per turn: upstream returns a Result now, and the
        // cold fallback below reuses the selection made from this snapshot.
        let prefill_candidates = match self.program_prefill_candidates() {
            Ok(candidates) => candidates,
            Err(error) => {
                RouterMetrics::record_pd_error("server_selection");
                return program_unavailable(&completion, &error);
            }
        };
        // One selection per turn. The warm-remote attempt consumes this turn's
        // selection, and a cold fallback dispatches the P it already chose
        // instead of asking the policy a second time. The selection also takes
        // the same request inputs as the cold path (prompt text or cache routing
        // key, plus headers), so hash and cache-aware policies keep their
        // affinity on the warm path too.
        let mut selected = None;
        if let Some(warm_remote) = &runtime.warm_remote {
            // The warm-remote protocol has no discovery incarnation fence, and
            // execute() rejects discovery; keep discovery on the native PD path.
            if !self.use_discovery && matches!(self.kv_connector, KvConnector::Nixl) {
                // Only the warm attempt consumes the bare worker list; the cold
                // path derives its own from `prefill_candidates`.
                let prefill_workers = prefill_candidates
                    .iter()
                    .map(|(_, worker)| worker.clone())
                    .collect::<Vec<_>>();
                if let Some((index, prefill_trace)) =
                    self.select_program_prefill_index(&prefill_workers, &request, path, headers)
                {
                    let mut metrics = RequestMetrics::new(path);
                    let outcome = pd_warm_remote::WarmRequest {
                        client: &self.pd_router.client,
                        request: &request,
                        path,
                        headers,
                        prefill_worker: &prefill_candidates[index].1,
                        decode_worker: &decode_worker,
                        targets: &decode_targets,
                        prefill_trace: prefill_trace.as_ref(),
                    }
                    .execute(
                        runtime,
                        warm_remote.clone(),
                        &mut RunningTurn(&mut completion),
                        &self.pd_router.pd_load,
                        &mut routing_stage,
                    )
                    .await;
                    // Only a declined turn is counted by the cold path. A rejection
                    // can happen even after a warm read has reached Prefill.
                    let result = match outcome {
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
                            Ok((response, context)) => finish::program_response(
                                response, completion, streaming, path, context,
                            ),
                            Err(response) => {
                                RouterMetrics::record_pd_error("program_warm_remote");
                                completion.finish(false);
                                response
                            }
                        };
                    }
                    // execute() declined the warm/local protocol for this turn
                    // (request shape, engine capability): the cold path reuses
                    // the P selected above rather than consuming a second one.
                    let (id, worker) = prefill_candidates[index].clone();
                    selected = Some((id, worker, prefill_trace));
                }
            }
        }
        let Some((prefill_id, prefill_worker, prefill_trace)) = selected
            .or_else(|| self.select_program_prefill(&prefill_candidates, &request, path, headers))
        else {
            RouterMetrics::record_pd_error("server_selection");
            return program_unavailable(&completion, "No feasible registered P/D pair");
        };
        // Decide Decode-only after the Prefill worker is known, before taking
        // its semaphore: a batch that never runs Prefill must not queue on it.
        let skip_prefill_gate =
            self.skip_copied_completion_prefill(path, &request, prefill_worker.as_ref());
        drop(routing_stage);
        let permit = if skip_prefill_gate {
            if let Err(error) = runtime.check_queue_budget(completion.dispatch()) {
                completion.finish(false);
                return pd_program_adapter::error_response(error);
            }
            None
        } else {
            match runtime
                .reserve_prefill(&prefill_id, completion.dispatch())
                .await
            {
                Ok(permit) => Some(permit),
                Err(error) => {
                    completion.finish(false);
                    return pd_program_adapter::error_response(error);
                }
            }
        };
        if !runtime
            .observations
            .dispatch_is_current(completion.dispatch())
        {
            return program_unavailable(
                &completion,
                "PD target changed while waiting for prefill capacity",
            );
        }
        let Some((prefill_worker, decode_worker)) =
            self.live_program_targets(&prefill_id, &target_id, &prefill_worker, &decode_worker)
        else {
            return program_unavailable(
                &completion,
                "PD target changed while waiting for prefill capacity",
            );
        };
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
                prefill_worker,
                decode_worker,
                path,
                headers,
                attempt.clone(),
                Some(ProgramPrefill {
                    permit,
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
