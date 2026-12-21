//! Placement for colocated workers. Input preparation and reservation
//! lifetimes stay with the caller, including across retries.
use super::{
    cache_aware_policy, get_healthy_worker_indices, kv_aware_ops, select_with_kv_observation,
    AffinityKey, KvRequestTokens, LoadBalancingPolicy, ObservedKvSelection, QualifiedKvInput,
    RequestHeaders,
};
use crate::core::Worker;
use crate::session_affinity::{AffinityOutcome, SessionAffinity, SessionCounts};
use std::borrow::Cow;
use std::sync::Arc;

pub(crate) struct SelectedWorker {
    pub worker: Arc<dyn Worker>,
    pub kv_receipt: Option<ObservedKvSelection>,
}

pub(crate) struct RegularRequest<'a> {
    pub policy: &'a dyn LoadBalancingPolicy,
    pub model_id: Option<&'a str>,
    pub tokens: KvRequestTokens<'a>,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    pub affinity_key: Option<&'a AffinityKey>,
}

impl RegularRequest<'_> {
    fn observe(
        &self,
        workers: &[Arc<dyn Worker>],
        eligibility: Option<&[bool]>,
        excluded: &[String],
    ) -> Option<ObservedKvSelection> {
        select_with_kv_observation(
            self.policy,
            workers,
            QualifiedKvInput {
                tokens: self.tokens,
                eligibility,
            },
            self.lora_name,
            self.cache_salt,
            self.affinity_key,
            excluded,
        )
    }

    /// Program admission already chose the target. A missing KV receipt is
    /// not a reason to consult a pin or route to a different worker.
    pub fn bound(&self, worker: Arc<dyn Worker>, eligibility: Option<&[bool]>) -> SelectedWorker {
        let kv_receipt = kv_aware_ops(self.policy)
            .and_then(|_| self.observe(std::slice::from_ref(&worker), eligibility, &[]));
        SelectedWorker { worker, kv_receipt }
    }

    pub fn select<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        eligibility: Option<&[bool]>,
        excluded: &[String],
        affinity: &SessionAffinity,
        session_key: Option<&str>,
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<SelectedWorker> {
        if available.is_empty() {
            return None;
        }

        let index = if affinity.is_enabled() && SessionAffinity::applies(self.policy.name()) {
            let (index, outcome) = affinity.route(
                session_key,
                available,
                excluded,
                self.policy.ranks_by_load(),
                |counts| self.first_pick(available, excluded, counts, legacy_input),
            )?;
            if outcome == AffinityOutcome::StickyHit {
                let worker = available.get(index)?;
                // A sticky hit skips policy selection. Record the prompt
                // on the pinned worker and account for that decision once.
                if let Some(cache) = cache_aware_policy(self.policy) {
                    cache.record_prompt(
                        worker,
                        self.tokens,
                        self.model_id,
                        self.lora_name,
                        self.cache_salt,
                    );
                }
                worker.record_processed_policy_decision(self.policy.name());
            }
            index
        } else if kv_aware_ops(self.policy).is_some() {
            // A retry exclusion must not rewrite a still-valid binding.
            let receipt = self.observe(available, eligibility, excluded)?;
            return Some(SelectedWorker {
                worker: available.get(receipt.0.worker_index)?.clone(),
                kv_receipt: Some(receipt),
            });
        } else {
            self.pick(available, legacy_input)?
        };
        Some(SelectedWorker {
            worker: available.get(index)?.clone(),
            kv_receipt: None,
        })
    }

    fn pick<'a>(
        &self,
        workers: &[Arc<dyn Worker>],
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<usize> {
        if let Some(cache) = cache_aware_policy(self.policy) {
            cache.select_worker_with_inputs(
                workers,
                self.tokens,
                self.model_id,
                self.lora_name,
                self.cache_salt,
                "regular",
            )
        } else {
            let (text, headers) = legacy_input();
            self.policy
                .select_worker_with_headers(workers, text.as_deref(), headers.as_ref())
        }
    }

    fn first_pick<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        excluded: &[String],
        counts: Option<&SessionCounts>,
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<usize> {
        // Once every healthy worker has failed this request, retry them all.
        let healthy = get_healthy_worker_indices(available);
        let every_healthy_failed = healthy
            .iter()
            .all(|&idx| excluded.iter().any(|item| item == available[idx].url()));
        let excluded = if every_healthy_failed { &[] } else { excluded };
        let allowed = |url: &str| !excluded.iter().any(|item| item == url);
        if let Some(counts) = counts.filter(|_| self.policy.ranks_by_load()) {
            let loads: Vec<_> = healthy
                .into_iter()
                .filter(|&idx| allowed(available[idx].url()))
                .map(|idx| (idx, counts.get(available[idx].as_ref())))
                .collect();
            return self.policy.select_by_loads(available, &loads);
        }
        if excluded.is_empty() {
            return self.pick(available, legacy_input);
        }
        let candidates: Vec<_> = available
            .iter()
            .enumerate()
            .filter(|(_, worker)| allowed(worker.url()))
            .map(|(idx, _)| idx)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let subset: Vec<_> = candidates
            .iter()
            .map(|&idx| Arc::clone(&available[idx]))
            .collect();
        let chosen = self.pick(&subset, legacy_input)?;
        candidates.get(chosen).copied()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::RoundRobinPolicy;

    #[test]
    fn bound_worker_and_retry_leave_the_session_pin_intact() {
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let affinity = SessionAffinity::hard(60);
        let policy = RoundRobinPolicy::new();
        let request = RegularRequest {
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
        };
        let pick = |excluded: &[String]| {
            request
                .select(&workers, None, excluded, &affinity, Some("turn"), || {
                    (None, None)
                })
                .unwrap()
                .worker
        };

        let first = pick(&[]);
        assert_eq!(first.url(), workers[0].url());
        let bound = request.bound(workers[1].clone(), None);
        assert_eq!(bound.worker.url(), workers[1].url());
        assert!(bound.kv_receipt.is_none());
        assert_eq!(pick(&[first.url().to_owned()]).url(), workers[1].url());
        assert_eq!(pick(&[]).url(), first.url());
        assert_eq!(affinity.active_sessions(&*workers[0]), 1);
        assert_eq!(affinity.active_sessions(&*workers[1]), 0);
        assert_eq!(policy.select_worker(&workers, None), Some(0));
    }
}
