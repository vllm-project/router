//! Prepare Program P selection once. Scoring and the optional reservation are
//! synchronous; no rendering, registry discovery or permit waits under lock.
use super::{cache_aware_prefill_tokens, pd_program_adapter, PdRuntime, ProgramPrefillCandidate};
use crate::core::Worker;
use crate::kv_decision::{KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage, KvDecisionTrace};
use crate::policies::{kv_aware_ops, pd};
use crate::program_core::ProgramRef;
use crate::routers::http::pd_types::{Loads, ProgramWork, QueuedPrefill};
use axum::http::HeaderMap;
use serde_json::Value;
use std::sync::Arc;

pub(super) struct ProgramPrefillPlan {
    pub id: String,
    pub worker: Arc<dyn Worker>,
    pub work: ProgramWork,
    pub reservation: Option<QueuedPrefill>,
    pub trace: Option<KvDecisionTrace>,
}

impl PdRuntime {
    pub(in crate::routers::http) async fn plan_program_prefill(
        &self,
        candidates: &[ProgramPrefillCandidate],
        (request, path, headers): (&Value, &str, Option<&HeaderMap>),
        prompts: Option<&Arc<[Vec<u32>]>>,
        runtime: &pd_program_adapter::PdProgramExecution,
        program: &ProgramRef,
    ) -> Option<ProgramPrefillPlan> {
        if candidates.is_empty() {
            return None;
        }
        let workers: Vec<_> = candidates
            .iter()
            .map(|(_, worker)| worker.clone())
            .collect();
        let policy = self.policy_registry.get_prefill_policy();
        let count = |batch: &Arc<[Vec<u32>]>| batch.iter().map(|ids| ids.len() as u64).sum();
        let direct = prompts.map(count).or_else(|| {
            pd_program_adapter::explicit_completion_tokens(request, path).map(|n| n as u64)
        });
        let kv_aware = kv_aware_ops(policy.as_ref()).is_some();
        let needs_work = runtime.reserve_prefill_work
            || prompts.is_some()
            || runtime.needs_decode_priority_cost
            || (runtime.prefill_recompute_weight != 1 && kv_aware);
        let unpriced = || {
            // Legacy HTTP: sample once, then run the policy outside the lock.
            let (index, trace) =
                self.select_program_prefill_index(&workers, request, path, headers)?;
            Some((
                pd::ProgramPick {
                    index,
                    missing_tokens: direct,
                    context_tokens: direct,
                },
                None,
                trace,
            ))
        };
        let (pick, reservation, trace) = if self.use_discovery || (!needs_work && !kv_aware) {
            unpriced()?
        } else {
            let (inputs, prices) =
                if let Some(state) = self.pd_router.kv_state.as_ref().filter(|_| kv_aware) {
                    let (inputs, prices, _) = state
                        .prepare_stages(
                            &workers,
                            &policy,
                            &[],
                            &policy,
                            request,
                            path,
                            headers,
                            prompts,
                            true,
                        )
                        .await;
                    (Some(inputs), prices)
                } else if prompts.is_some() && policy.name() == "cache_aware" {
                    (
                        self.pd_router
                            .prepare_prefill_inputs(&workers, request, path, headers, prompts)
                            .await,
                        None,
                    )
                } else {
                    (None, None)
                };
            let cache = inputs.as_ref().and_then(|inputs| {
                policy.prepare_cache_selection(
                    &workers,
                    &cache_aware_prefill_tokens(Some(inputs)),
                    request.get("model").and_then(Value::as_str),
                    None,
                    request
                        .get("cache_salt")
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty()),
                )
            });
            let lengths: Vec<_> = workers
                .iter()
                .map(|worker| {
                    inputs
                        .as_ref()
                        .and_then(|prepared| prepared.get(worker.base_url()))
                        .and_then(|input| input.prompts.as_ref())
                        .map(count)
                        .or(direct)
                })
                .collect();
            let (text, policy_headers) =
                Self::program_policy_inputs(policy.as_ref(), request, path, headers);
            let input = pd::ProgramPrefillInput {
                workers: &workers,
                key: (runtime.reserve_prefill_work && runtime.warm_remote.is_none())
                    .then_some((program.model_pool(), program.program_id())),
                request_text: text.as_deref(),
                headers: policy_headers.as_ref(),
                cache: cache.as_ref(),
                prompt_lengths: &lengths,
                recompute_weight: runtime.prefill_recompute_weight,
                priced_only: !needs_work,
            };
            let mut validated = None;
            let select = |loads: &Loads| {
                validated = prices.as_ref().map(|prices| prices.validate(&workers));
                input.select(policy.as_ref(), loads, validated.as_ref())
            };
            let ledger = &self.pd_router.pd_load;
            if runtime.reserve_prefill_work {
                let (pick, lease) =
                    ledger.reserve_prefill(&workers, &self.pd_router.worker_registry, select)?;
                (pick, Some(lease), None)
            } else if !input.priced_only {
                (ledger.read_loads(select)?, None, None)
            } else {
                let started = std::time::Instant::now();
                if let Some(pick) = ledger.read_loads(select) {
                    let credit = pick
                        .context_tokens
                        .zip(pick.missing_tokens)
                        .map(|(total, missing)| total.saturating_sub(missing));
                    let trace = KvDecisionTrace::new(KvDecisionReceipt::new(
                        KvDecisionStage::Prefill,
                        KvDecisionOutcome::PrefixCost.with_prefix_match(credit.unwrap_or(0) > 0),
                        pick.index,
                        credit,
                        pick.missing_tokens,
                        started,
                    ));
                    (pick, None, Some(trace))
                } else {
                    drop(validated);
                    unpriced()?
                }
            }
        };
        let (id, worker) = candidates.get(pick.index)?;
        Some(ProgramPrefillPlan {
            id: id.clone(),
            worker: worker.clone(),
            work: ProgramWork {
                missing_tokens: pick.missing_tokens,
                context_tokens: pick.context_tokens,
            },
            reservation,
            trace,
        })
    }
}
