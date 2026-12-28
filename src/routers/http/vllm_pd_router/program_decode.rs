//! Bridge the scheduler's capacity-filtered targets to Decode pricing.
//! Preparation can await worker evidence, so it runs outside admission.
use super::*;
use crate::backend::control::PD_PROGRAM_MODEL_LABEL;
use crate::core::WorkerRegistry;
use crate::kv_index::discovery::worker_base_model_names;
use crate::program_core::binding::ProgramTargetEligibility;
use crate::program_core::binding::Recommendation;
use crate::program_scheduling::{ProgramBindingCandidate, ScheduleError, SessionRankScorer};
use crate::routers::http::pd_kv_state::PdKvState;

/// Model and pair eligibility belongs to the Program, not to the shared
/// Decode topology that the metrics observer updates.
#[derive(Debug)]
pub(super) struct ProgramEligibility {
    registry: Arc<WorkerRegistry>,
    kv_state: Option<Arc<PdKvState>>,
    model: Option<String>,
}

fn program_model_names(worker: &dyn Worker) -> impl Iterator<Item = &str> {
    worker
        .metadata()
        .labels
        .get(PD_PROGRAM_MODEL_LABEL)
        .map(String::as_str)
        .into_iter()
        .chain(worker_base_model_names(worker))
}

impl ProgramEligibility {
    pub(super) fn new(runtime: &PdRuntime, request: &Value) -> Self {
        Self {
            registry: runtime.pd_router.worker_registry.clone(),
            kv_state: runtime.pd_router.kv_state.clone(),
            model: request
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
        }
    }

    fn compatible(&self, worker: &dyn Worker, decode: Option<&dyn Worker>) -> bool {
        if !worker.is_available() || !crate::backend::is_grpc_url(worker.url()) {
            return false;
        }
        let mut names = program_model_names(worker);
        match self.model.as_deref() {
            Some(model) => names.any(|name| name == model),
            None => decode.is_none_or(|d| {
                names.any(|name| program_model_names(d).any(|decode_name| decode_name == name))
            }),
        }
    }

    pub(super) fn allows_decode(&self, decode: &dyn Worker) -> bool {
        decode.worker_type() == WorkerType::Decode && self.compatible(decode, None)
    }

    pub(super) fn allows_prefill(&self, prefill: &dyn Worker, decode: &dyn Worker) -> bool {
        self.compatible(prefill, Some(decode))
            && self
                .kv_state
                .as_ref()
                .is_none_or(|state| state.allows_pair(prefill, decode))
    }
}

impl ProgramTargetEligibility for ProgramEligibility {
    fn allows(&self, target: &str) -> bool {
        self.registry.get_by_url(target).is_some_and(|decode| {
            self.allows_decode(decode.as_ref())
                && self.registry.any_worker(|prefill| {
                    matches!(prefill.worker_type(), WorkerType::Prefill { .. })
                        && self.allows_prefill(prefill, decode.as_ref())
                })
        })
    }
}

pub(super) struct ProgramDecode<'a> {
    pub runtime: &'a PdRuntime,
    pub headers: Option<&'a HeaderMap>,
    pub request: &'a Value,
    pub path: &'a str,
    pub prompts: Option<&'a Arc<[Vec<u32>]>>,
}

#[async_trait]
impl SessionRankScorer for ProgramDecode<'_> {
    async fn recommend(
        &self,
        candidates: &[ProgramBindingCandidate],
    ) -> Result<Option<Recommendation>, ScheduleError> {
        let eligibility = ProgramEligibility::new(self.runtime, self.request);
        let eligible: Vec<_> = candidates
            .iter()
            .filter_map(|rank| {
                let worker = self.runtime.program_decode_worker(&rank.target_id)?;
                eligibility
                    .allows_decode(worker.as_ref())
                    .then_some((rank, worker))
            })
            .collect();
        let policy = self.runtime.policy_registry.get_decode_policy();
        kv_aware_ops(policy.as_ref()).ok_or(ScheduleError::NoTargets)?;
        if eligible.is_empty() {
            return Err(ScheduleError::NoTargets);
        }
        let workers: Vec<_> = eligible.iter().map(|(_, w)| w.clone()).collect();
        let prepared = match &self.runtime.pd_router.kv_state {
            _ if workers.len() == 1 => None,
            Some(state) => {
                state
                    .prepare_decode_prices(
                        &workers,
                        &policy,
                        self.request,
                        self.path,
                        self.headers,
                        self.prompts,
                    )
                    .await
            }
            None => None,
        };
        let proposal = {
            let prices = prepared.as_ref().map(|prices| prices.validate(&workers));
            pd::recommend_program_decode(&eligible, prices.as_ref().map(|p| p.tokens()))
        };
        let registry = self.runtime.pd_router.worker_registry.clone();
        // Recheck every candidate after async pricing and the winner at commit.
        if workers
            .iter()
            .any(|w| !w.is_available() || !registry.is_current(w))
        {
            return Ok(None);
        }
        Ok(Recommendation::decode(
            proposal,
            workers.len() > 1,
            move |target| {
                workers.iter().any(|worker| {
                    worker.url() == target && worker.is_available() && registry.is_current(worker)
                })
            },
        ))
    }
}
