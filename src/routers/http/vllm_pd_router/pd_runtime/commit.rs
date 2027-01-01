//! Revalidate handoff constraints before charging a deferred decode.
use super::*;

impl PdRuntime {
    /// Charge the decode stage chosen against live occupancy.
    ///
    /// Runs after the Prefill response has been parsed and before the decode
    /// request is built, so the decision sees the state that will serve it.
    /// A missing candidate is reported before any decode dispatch, and the
    /// attempt then releases only the Prefill charge.
    ///
    /// `pin_to_provisional` keeps the admission pick when the Prefill leg
    /// already addressed it (push-addressed Nixl); moving it would strand the
    /// KV the Prefill just produced.
    ///
    /// The body and headers are borrowed from the caller instead of being
    /// carried in the input: only the cache refresh below reads them.
    pub(in crate::routers::http::vllm_pd_router) async fn select_and_commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        headers: Option<&HeaderMap>,
        pin_to_provisional: bool,
        lease_deadline: Option<tokio::time::Instant>,
    ) -> Result<Arc<dyn Worker>, DecodeCommitError> {
        let mut refresh = DecodeCommitRefresh {
            tokens: input.decode_tokens.clone(),
            deadline: lease_deadline,
        };
        // A replacement worker can require token preparation even on the first attempt.
        let initial = self.try_commit_decode(
            attempt,
            input,
            request,
            headers,
            pin_to_provisional,
            &mut refresh,
        );
        let result = match lease_deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, initial)
                .await
                .unwrap_or(Err(DecodeCommitError::NoEligibleWorker)),
            None => initial.await,
        };
        match result {
            Err(DecodeCommitError::NoEligibleWorker) => {}
            result => return result,
        }
        let now = tokio::time::Instant::now();
        let wait = lease_deadline.map_or(self.pd_decode_commit_wait, |deadline| {
            self.pd_decode_commit_wait
                .min(deadline.saturating_duration_since(now))
        });
        if !wait.is_zero() {
            let _wait = HeldKvWait(Instant::now());
            let deadline = now
                .checked_add(wait)
                .ok_or(DecodeCommitError::InvalidDeadline)?;
            refresh.deadline = Some(deadline);
            let mut retry_delay = Duration::from_millis(10).min(wait / 2);
            let timer_resolution = Duration::from_millis(1);
            loop {
                if retry_delay < timer_resolution {
                    // A sub-millisecond timer can wake at the deadline. Yield once first.
                    tokio::task::yield_now().await;
                    retry_delay = timer_resolution;
                } else {
                    tokio::time::sleep_until(
                        (tokio::time::Instant::now() + retry_delay).min(deadline),
                    )
                    .await;
                }
                if tokio::time::Instant::now() >= deadline {
                    break;
                }
                let result = tokio::time::timeout_at(
                    deadline,
                    self.try_commit_decode(
                        attempt,
                        input,
                        request,
                        headers,
                        pin_to_provisional,
                        &mut refresh,
                    ),
                )
                .await;
                match result {
                    Ok(Err(DecodeCommitError::NoEligibleWorker)) => {}
                    Ok(result) => return result,
                    Err(_) => break,
                }
            }
        }
        RouterMetrics::record_pd_decode_commit("empty");
        Err(DecodeCommitError::NoEligibleWorker)
    }

    async fn try_commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        headers: Option<&HeaderMap>,
        pin_to_provisional: bool,
        refresh: &mut DecodeCommitRefresh,
    ) -> Result<Arc<dyn Worker>, DecodeCommitError> {
        if !attempt.decode_pending_commit() {
            return Err(DecodeCommitError::AttemptClosed);
        }
        let decode_policy = self.policy_registry.get_decode_policy();
        // Rebuild the candidates: a worker removed while Prefill ran still
        // reports its last availability on the admission-time handle, and a
        // replacement registered in the meantime is invisible from it.
        let mut candidates = self.live_decode_candidates(input.pool, refresh.tokens.as_mut());
        let pin = pin_to_provisional.then_some(&input.provisional_endpoint);
        // Price only what could actually be selected: an unavailable member of the live
        // pool made the whole pool refuse credit, because pricing requires every candidate
        // to succeed.
        pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        // Tokenize only new, eligible endpoints; refresh prefix hits for every
        // live candidate immediately before selecting against the current
        // loads. An unavailable or model-mismatched worker must not consume the
        // preparation budget while a healthy Decode is ready.
        if let Some(prepared) = refresh.tokens.as_mut() {
            let missing: Vec<_> = candidates
                .iter()
                .filter(|worker| !prepared.tokens.contains_key(worker.base_url()))
                .cloned()
                .collect();
            if !missing.is_empty() {
                if let Some(new_tokens) = self
                    .pd_router
                    .prepare_decode_inputs(
                        &missing,
                        request,
                        &input.route,
                        headers,
                        input.router_prompts.as_ref(),
                    )
                    .await
                {
                    prepared.tokens.merge(new_tokens);
                }
                // The pool can change while that await runs: re-read it and
                // reapply the same health/model/pin filters used above.
                candidates = self.live_decode_candidates(input.pool, refresh.tokens.as_mut());
                pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
            }
        }
        // Price the marginal Decode context here, not at admission: #500 defers
        // Decode selection until Prefill completes, and the cheap placeholder
        // figure taken then is stale by the time a candidate is actually picked.
        // Prepare the estimate before locking the ledger. The commit only
        // pins and revalidates the captured source evidence before selection.
        let decode_prices = match self.pd_router.kv_state.as_ref() {
            Some(state) => {
                state
                    .prepare_decode_prices(
                        &candidates,
                        &decode_policy,
                        request,
                        &input.route,
                        headers,
                        input.router_prompts.as_ref(),
                    )
                    .await
            }
            None => None,
        };
        // Pricing can wait on a slow backend. Re-read the pool so a removed
        // worker cannot be committed and a new one has no stale price.
        candidates = self.live_decode_candidates(input.pool, refresh.tokens.as_mut());
        pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        // A same-URL replacement during either await must not inherit a
        // prefix score calculated for the previous registration.
        let decode_cache = refresh.tokens.as_ref().and_then(|prepared| {
            decode_policy.prepare_cache_selection(
                &candidates,
                &prepared.tokens,
                input.model_id.as_deref(),
                None,
                input.cache_salt.as_deref(),
            )
        });
        let pricing = (&decode_policy, decode_cache, decode_prices);
        self.commit_decode(
            attempt,
            input,
            request,
            &candidates,
            pricing,
            refresh.deadline,
            |_, _| true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::routers::http::vllm_pd_router) fn commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        candidates: &[Arc<dyn Worker>],
        pricing: (
            &Arc<dyn LoadBalancingPolicy>,
            Option<crate::policies::PreparedCacheSelection>,
            Option<crate::policies::PdWorkPrices>,
        ),
        deadline: Option<tokio::time::Instant>,
        allow: impl FnOnce(&crate::routers::http::pd_types::Loads, &PdRequestContext<'_>) -> bool,
    ) -> Result<Arc<dyn Worker>, DecodeCommitError> {
        let (decode_policy, decode_cache, decode_prices) = pricing;
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: input.model_id.as_deref(),
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: decode_cache.as_ref(),
            headers: None,
            affinity_key: input.affinity_key.clone(),
            session: self
                .stage_session_held(input.session_key.as_deref(), input.session_hold.as_ref()),
            lora_name: request.get(NAMED_LORA_FIELD).and_then(Value::as_str),
            cache_salt: input.cache_salt.as_deref(),
            prefill_pricing: None,
            decode_pricing: decode_prices.as_ref().map(StagePricing::Prepared),
            route: &input.route,
            probe: false,
        };
        let committed = {
            // Keep the source guards until the deferred Decode commit finishes.
            let mut validated = None;
            self.pd_router.pd_load.commit_decode(attempt, |loads| {
                let deadline_reached =
                    || deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline);
                if deadline_reached() || !allow(loads, &context) {
                    return None;
                }
                let context = PdRequestContext {
                    decode_pricing: context
                        .decode_pricing
                        .map(|prices| prices.validate(candidates, &mut validated)),
                    ..context
                };
                pd::select_decode_if(loads, candidates, decode_policy.as_ref(), &context, || {
                    !deadline_reached()
                })
            })
        };
        let Some(decision) = committed else {
            return Err(if attempt.decode_pending_commit() {
                DecodeCommitError::NoEligibleWorker
            } else {
                DecodeCommitError::AttemptClosed
            });
        };
        let outcome = if decision.endpoint == input.provisional_endpoint {
            "same"
        } else {
            "changed"
        };
        if let Some(affinity) = decision.affinity_outcome {
            RouterMetrics::record_pd_affinity_decision("decode", affinity);
        }
        let worker = candidates
            .get(decision.worker_index)
            .cloned()
            .ok_or(DecodeCommitError::InvalidSelection)?;
        attempt.attach_decode_worker(worker.clone());
        RouterMetrics::record_pd_decode_commit(outcome);
        debug!(
            version = 1,
            decode = %worker.url(),
            outcome,
            provisional = ?input.provisional_endpoint,
            committed = ?decision.endpoint,
            "P/D decode committed at dispatch"
        );
        Ok(worker)
    }
}
