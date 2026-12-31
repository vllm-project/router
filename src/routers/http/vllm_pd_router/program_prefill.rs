//! Prepare Program P selection once. Scoring and the optional reservation are
//! synchronous; no rendering, registry discovery or permit waits under lock.
use super::{pd_program_adapter, PdRuntime, ProgramPrefillCandidate};
use crate::core::Worker;
use crate::policies::pd;
use crate::program_core::ProgramRef;
use crate::routers::http::pd_types::{ProgramLoads, ProgramWork, QueuedPrefill};
use axum::http::HeaderMap;
use serde_json::Value;
use std::sync::Arc;

pub(super) struct ProgramPrefillPlan {
    pub id: String,
    pub worker: Arc<dyn Worker>,
    pub work: ProgramWork,
    pub reservation: Option<QueuedPrefill>,
}

impl PdRuntime {
    pub(in crate::routers::http) async fn plan_program_prefill(
        &self,
        candidates: &[ProgramPrefillCandidate],
        (request, path, headers): (&Value, &str, Option<&HeaderMap>),
        prompts: &Arc<[Vec<u32>]>,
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
        let (_, prices, _) = self
            .pd_router
            .kv_state
            .as_ref()?
            .prepare_stages(
                &workers,
                &policy,
                &[],
                &policy,
                request,
                path,
                headers,
                Some(prompts),
                true,
                None,
            )
            .await;
        let input = pd::ProgramPrefillInput {
            workers: &workers,
            key: runtime
                .reserve_prefill_work
                .then_some((program.model_pool(), program.program_id())),
            prompt_tokens: prompts.iter().map(|ids| ids.len() as u64).sum(),
            recompute_weight: runtime.prefill_recompute_weight,
        };
        let mut validated = None;
        let select = |loads: &ProgramLoads| {
            validated = prices.as_ref().map(|prices| prices.validate(&workers));
            input.select(policy.as_ref(), loads, validated.as_ref())
        };
        let ledger = &self.pd_router.pd_load;
        let (pick, reservation) = if runtime.reserve_prefill_work {
            let (pick, lease) =
                ledger.reserve_prefill(&workers, &self.pd_router.worker_registry, select)?;
            (pick, Some(lease))
        } else {
            (ledger.read_program_loads(select)?, None)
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
        })
    }
}
