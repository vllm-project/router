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
    pub(super) async fn select_and_commit_decode(
        &self,
        attempt: &PdAttempt,
        input: &DecodeCommitInput,
        request: &Value,
        headers: Option<&HeaderMap>,
        pin_to_provisional: bool,
    ) -> Result<Arc<dyn Worker>, (StatusCode, String)> {
        let decode_policy = self.policy_registry.get_decode_policy();
        // Rebuild the candidates: a worker removed while Prefill ran still
        // reports its last availability on the admission-time handle, and a
        // replacement registered in the meantime is invisible from it.
        let mut candidates = self.live_decode_candidates(input.pool);
        let pin = pin_to_provisional.then_some(&input.provisional_endpoint);
        // Price only what could actually be selected: an unavailable member of the live
        // pool made the whole pool refuse credit, because pricing requires every candidate
        // to succeed.
        pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        // Tokenize only new, eligible endpoints; refresh prefix hits for every
        // live candidate immediately before selecting against the current
        // loads. An unavailable or model-mismatched worker must not consume the
        // preparation budget while a healthy Decode is ready.
        let mut merged_tokens = None;
        if let Some(existing) = input.decode_tokens.as_ref() {
            let missing: Vec<_> = candidates
                .iter()
                .filter(|worker| !existing.contains_key(worker.base_url()))
                .cloned()
                .collect();
            if !missing.is_empty() {
                // Only pay for a token map copy when new candidates were
                // added after admission.
                let mut tokens = existing.clone();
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
                    tokens.merge(new_tokens);
                }
                // The pool can change while that await runs: re-read it and
                // reapply the same health/model/pin filters used above.
                candidates = self.live_decode_candidates(input.pool);
                pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
                merged_tokens = Some(tokens);
            }
        }
        let tokens = merged_tokens.as_ref().or(input.decode_tokens.as_ref());
        let decode_cache = tokens.and_then(|tokens| {
            decode_policy.prepare_cache_selection(
                &candidates,
                tokens,
                input.model_id.as_deref(),
                None,
                input.cache_salt.as_deref(),
            )
        });
        // Price the marginal Decode context here, not at admission: #500 defers
        // Decode selection until Prefill completes, and the cheap placeholder
        // figure taken then is stale by the time a candidate is actually picked.
        // Prepare the estimate before locking the ledger. The commit only
        // pins and revalidates the captured source evidence before selection.
        let prices_can_wait = self.pd_router.kv_state.is_some();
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
        // worker cannot be committed and a new one has no stale price. The
        // token merge above already refreshed after its own await.
        if prices_can_wait {
            candidates = self.live_decode_candidates(input.pool);
            pd::retain_commit_candidates(&mut candidates, input.model_id.as_deref(), pin);
        }
        let pricing = (&decode_policy, decode_cache, decode_prices);
        self.commit_decode(attempt, input, request, &candidates, pricing, |_, _| true)
            .inspect_err(|_| RouterMetrics::record_pd_decode_commit("empty"))
    }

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
        allow: impl FnOnce(&crate::routers::http::pd_types::Loads, &PdRequestContext<'_>) -> bool,
    ) -> Result<Arc<dyn Worker>, (StatusCode, String)> {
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
                if !allow(loads, &context) {
                    return None;
                }
                let context = PdRequestContext {
                    decode_pricing: context
                        .decode_pricing
                        .map(|prices| prices.validate(candidates, &mut validated)),
                    ..context
                };
                pd::select_decode(loads, candidates, decode_policy.as_ref(), &context)
            })
        };
        let Some(decision) = committed else {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "No eligible decode worker at dispatch".to_owned(),
            ));
        };
        let outcome = if decision.endpoint == input.provisional_endpoint {
            "same"
        } else {
            "changed"
        };
        RouterMetrics::record_pd_decode_commit(outcome);
        if let Some(affinity) = decision.affinity_outcome {
            RouterMetrics::record_pd_affinity_decision("decode", affinity);
        }
        let Some(worker) = candidates.get(decision.worker_index).cloned() else {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "Committed decode worker left the pool".to_owned(),
            ));
        };
        attempt.attach_decode_worker(worker.clone());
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
