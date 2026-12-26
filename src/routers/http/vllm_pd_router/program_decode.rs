//! Bridge the scheduler's capacity-filtered targets to Decode pricing.
//! Preparation can await worker evidence, so it runs outside admission.
use super::*;
use crate::core::WorkerRegistry;
use crate::kv_index::discovery::{worker_base_model_names, worker_serves_base_model};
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
    grpc: bool,
    discovery: bool,
    unlabeled: parking_lot::Mutex<Option<(u64, bool)>>,
}

impl ProgramEligibility {
    pub(super) fn new(runtime: &PdRuntime, request: &Value, grpc: bool) -> Self {
        Self {
            registry: runtime.pd_router.worker_registry.clone(),
            kv_state: runtime.pd_router.kv_state.clone(),
            model: request
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
            grpc,
            discovery: runtime.use_discovery,
            unlabeled: Default::default(),
        }
    }

    // One scan per registry revision, even when admission revisits every D.
    fn unlabeled_pool(&self) -> bool {
        let mut cached = self.unlabeled.lock();
        let revision = self.registry.revision();
        if let Some((_, result)) = cached.filter(|(rev, _)| *rev == revision) {
            return result;
        }
        let result = !self.registry.any_worker(|w| {
            matches!(
                w.worker_type(),
                WorkerType::Prefill { .. } | WorkerType::Decode
            ) && worker_base_model_names(w).next().is_some()
        });
        *cached = Some((revision, result));
        result
    }

    fn compatible(&self, worker: &dyn Worker, decode: Option<&dyn Worker>) -> bool {
        if !worker.is_available() || crate::backend::is_grpc_url(worker.url()) != self.grpc {
            return false;
        }
        let mut names = worker_base_model_names(worker).peekable();
        if names.peek().is_none() {
            // Legacy HTTP may lack /v1/models. Recheck the live pool on D
            // after waits. P is visited inside any_worker, so use the checked D.
            return !self.grpc
                && (self.discovery
                    || match decode {
                        Some(d) => worker_base_model_names(d).next().is_none(),
                        None => self.unlabeled_pool(),
                    });
        }
        match self.model.as_deref() {
            Some(model) => names.any(|name| name == model),
            None => decode.is_none_or(|d| names.any(|name| worker_serves_base_model(d, name))),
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
        let eligibility =
            ProgramEligibility::new(self.runtime, self.request, self.prompts.is_some());
        let discovered = self.runtime.use_discovery.then(|| {
            pd_program_adapter::decode_registration_owners(
                &self.runtime.service_registry,
                self.runtime.intra_node_data_parallel_size,
            )
        });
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
            Some(state)
                if discovered
                    .as_ref()
                    .is_some_and(|owners| !state.matches_discovered_decodes(&workers, owners)) =>
            {
                None
            }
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
        let prices = prepared.as_ref().map(|prices| prices.validate(&workers));
        let proposal =
            pd::recommend_program_decode(&eligible, prices.as_ref().map(|p| p.tokens()), || {
                self.runtime
                    .pd_router
                    .pd_load
                    .request_counts(Stage::Decode, &workers)
            });
        let registry = self.runtime.pd_router.worker_registry.clone();
        // Discovery holds the only strong reference until replacement. Check
        // the whole comparison now and the winning registration again at commit.
        let current = eligible.iter().all(|(rank, worker)| match &discovered {
            Some(owners) => owners
                .get(&rank.target_id)
                .is_some_and(|owner| owner.strong_count() > 0),
            None => worker.is_available() && registry.is_current(worker),
        });
        if !current {
            return Ok(None);
        }
        Ok(Recommendation::decode(
            proposal,
            workers.len() > 1,
            move |target| match &discovered {
                Some(owners) => owners
                    .get(target)
                    .is_some_and(|owner| owner.strong_count() > 0),
                None => workers.iter().any(|worker| {
                    worker.url() == target && worker.is_available() && registry.is_current(worker)
                }),
            },
        ))
    }
}
