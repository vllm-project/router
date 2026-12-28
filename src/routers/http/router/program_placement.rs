//! Bridge the caller's prepared inputs to a read-only placement decision.
//! Only admission can commit the recommendation. In particular, a failed
//! recommendation must not take a worker slot or update session affinity.
use super::*;
use crate::policies::{kv_aware_policy, QualifiedKvInput};
use crate::program_core::binding::Recommendation;
use crate::program_scheduling::{ProgramBindingCandidate, SessionRankScorer};

pub(super) struct ProgramPlacement<'a> {
    pub router: &'a Router,
    pub model_pool: &'a ResolvedProgramModelPool,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    pub ids: &'a [u32],
}

#[async_trait::async_trait]
impl SessionRankScorer for ProgramPlacement<'_> {
    async fn recommend(
        &self,
        candidates: &[ProgramBindingCandidate],
    ) -> Result<Option<Recommendation>, ScheduleError> {
        let registry_model = self.model_pool.registry_model();
        let mut workers: Vec<_> = candidates
            .iter()
            .filter_map(|rank| self.router.program_worker(&rank.target_id, registry_model))
            .collect();
        // A new Program would be refused by a worker whose half-open probe is
        // in flight, so prefer another candidate if one can take it now.
        if workers.iter().any(|worker| worker.can_accept_new_request()) {
            workers.retain(|worker| worker.can_accept_new_request());
        }
        if workers.is_empty() {
            return Err(ScheduleError::NoTargets);
        }
        let input = QualifiedKvInput {
            tokens: KvRequestTokens::Shared(Some(self.ids)),
            eligibility: None,
            cache_read_fallback: None,
        };
        let policy = self
            .router
            .kv_program_policy(self.model_pool.routing_model());
        let kv = kv_aware_policy(policy.as_ref()).ok_or(ScheduleError::NoTargets)?;
        let running = self
            .router
            .program_scheduler
            .as_ref()
            .ok_or(ScheduleError::NoTargets)?
            .running_requests(workers.iter().map(|worker| worker.url()));
        let index =
            kv.recommend_program(&workers, input, self.lora_name, self.cache_salt, &running);
        if workers
            .iter()
            .any(|worker| !worker.is_available() || !self.router.worker_registry.is_current(worker))
        {
            return Ok(None);
        }
        let worker = workers[index.ok_or(ScheduleError::NoTargets)?].clone();
        let registry = self.router.worker_registry.clone();
        Ok(Some(Recommendation::external(
            worker.url().to_owned(),
            move || registry.is_current(&worker),
        )))
    }
}
