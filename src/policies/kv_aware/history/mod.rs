//! Advisory prefix history for regular KV-aware selection.

use super::{
    kv_aware_policy, CandidateView, CostComponents, KvAwarePolicy, KvRequestTokens,
    LoadBalancingPolicy, PlacementEvidence, QualifiedKvInput, RegisteredBinding, SelectionPlan,
    SourceReadGuard, TieredMatchProvider,
};
use crate::core::Worker;
use crate::kv_index::{RankOwner, WorkerKvInfo};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

mod store;
pub(super) use store::CompletionHistory;
pub(crate) use store::HistoryObservation;
use store::{HistoryHit, PREFIX_TOKENS};

/// Registrations captured before input preparation. A retry must not attach
/// their tokens to another Worker object or a replacement at the same address.
pub(crate) struct CompletionHistoryRequest {
    // The weak reference keeps the allocation address unique across retries,
    // without keeping the Worker alive. The ID also fences re-registration.
    registrations: HashMap<usize, (u64, Weak<dyn Worker>)>,
    pub(crate) direct_ids: bool,
}

impl CompletionHistoryRequest {
    pub(crate) fn capture(
        policy: &dyn LoadBalancingPolicy,
        workers: impl FnOnce() -> Vec<Arc<dyn Worker>>,
        model: &str,
    ) -> Option<Self> {
        Some(kv_aware_policy(policy)?.capture_history_registrations(&workers(), model))
    }

    pub(super) fn registration_id(
        &self,
        worker: &dyn Worker,
        binding: &RegisteredBinding,
    ) -> Option<u64> {
        let history = binding.history.as_ref()?;
        let (id, _) = self.registrations.get(&history.worker.as_ptr().addr())?;
        (*id == history.id && binding.is_history_worker(worker)).then_some(history.id)
    }

    // A retry can reuse a URL-keyed render after both the Worker and its
    // registration changed. That render cannot prove zero for another hint.
    // Re-registering the same Worker does not change who prepared the input.
    pub(super) fn owns_input(
        &self,
        binding: &RegisteredBinding,
        tokens: KvRequestTokens<'_>,
    ) -> bool {
        self.direct_ids
            || matches!(tokens, KvRequestTokens::Shared(_))
            || binding.history.as_ref().is_some_and(|current| {
                self.registrations
                    .contains_key(&current.worker.as_ptr().addr())
            })
    }
}

impl HistoryObservation {
    pub(crate) fn commit(self, policy: &dyn LoadBalancingPolicy, worker: &dyn Worker) {
        if let Some(policy) = kv_aware_policy(policy) {
            policy.observe_completion_milestone(worker, self);
        }
    }
}

pub(super) struct HistoryRegistration {
    pub(super) id: u64,
    // Keep this allocation's address from being recycled.
    worker: Weak<dyn Worker>,
    current: Arc<dyn RankOwner>,
}

impl HistoryRegistration {
    fn new(worker: &Arc<dyn Worker>, current: Arc<dyn RankOwner>) -> Self {
        // Process-wide and never reused, including on re-registration of the same Worker.
        static NEXT_REGISTRATION: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_REGISTRATION
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("registration identity exhausted"),
            worker: Arc::downgrade(worker),
            current,
        }
    }
}

impl RegisteredBinding {
    pub(super) fn is_history_worker(&self, worker: &dyn Worker) -> bool {
        self.history.as_ref().is_some_and(|history| {
            std::ptr::addr_eq(history.worker.as_ptr(), worker)
                && self.history_registration_current()
        })
    }

    pub(super) fn history_registration_current(&self) -> bool {
        self.history
            .as_ref()
            .is_some_and(|history| history.current.current(self.index_target.dp_rank))
    }
}

type HistoryCandidate<'a> = (u64, &'a [u32], Option<HistoryHit>);

impl KvAwarePolicy {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn observed_completion_prefix(&self, worker: &dyn Worker, ids: &[u32]) -> usize {
        let now = Instant::now();
        let Some(store) = self.completion_history.get() else {
            return 0;
        };
        let Some((registration_id, block_size)) = self
            .targets
            .get(worker.url())
            .filter(|b| b.is_history_worker(worker))
            .and_then(|b| Some((b.history.as_ref()?.id, b.block_size)))
        else {
            return 0;
        };
        store
            .match_prefix(registration_id, ids, block_size, now)
            .map_or(0, |hit| hit.len_at(now))
    }

    /// Register the actual Worker and its owner atomically with its generation.
    pub(crate) fn register_history_worker(
        &self,
        worker: &Arc<dyn Worker>,
        info: Option<&WorkerKvInfo>,
        matches: Option<Arc<dyn TieredMatchProvider>>,
        current: Option<Arc<dyn RankOwner>>,
    ) {
        let history = current.and_then(|owner| {
            let [rank] = info?.ranks.as_slice() else {
                return None;
            };
            Some((*rank, HistoryRegistration::new(worker, owner)))
        });
        self.register_worker_slot(worker.as_ref(), info, matches, history);
    }

    pub(crate) fn capture_history_registrations(
        &self,
        workers: &[Arc<dyn Worker>],
        requested_model: &str,
    ) -> CompletionHistoryRequest {
        let registrations = workers
            .iter()
            .filter_map(|worker| {
                let b = self.targets.get(worker.url())?;
                let history = b.history.as_ref()?;
                (worker.worker_type() == crate::core::WorkerType::Regular
                    && worker.dp_rank().is_none()
                    && b.target.dp_rank == 0
                    && b.is_history_worker(worker.as_ref())
                    && requested_model != worker.base_url()
                    && requested_model != worker.url()
                    && b.cache_key.as_ref()?.model.as_ref() == requested_model)
                    .then(|| {
                        (
                            history.worker.as_ptr().addr(),
                            (history.id, history.worker.clone()),
                        )
                    })
            })
            .collect();
        self.completion_history.get_or_init(Default::default);
        CompletionHistoryRequest {
            registrations,
            direct_ids: false,
        }
    }

    pub(crate) fn observe_completion_milestone(
        &self,
        worker: &dyn Worker,
        observation: HistoryObservation,
    ) {
        // Keep this read guard through publication so replacement either
        // removes this insertion or makes its old registration fail the check.
        let Some(binding) = self.targets.get(worker.url()) else {
            return;
        };
        let Some(store) = self.completion_history.get() else {
            return;
        };
        if binding.history.as_ref().map(|history| history.id) == Some(observation.registration_id)
            && binding.is_history_worker(worker)
        {
            store.insert(observation, binding.block_size, Instant::now());
        }
    }

    pub(super) fn remove_target_history(&self, binding: &RegisteredBinding) {
        if let (Some(registration), Some(store)) = (&binding.history, self.completion_history.get())
        {
            store.remove_registration(registration.id);
        }
    }

    pub(super) fn history_candidates<'a>(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'a>,
        plan: &SelectionPlan,
        request: &CompletionHistoryRequest,
    ) -> Vec<Option<HistoryCandidate<'a>>> {
        // Keep positions aligned with the plan. Only a single qualified,
        // backend-rendered prompt can establish history.
        plan.healthy
            .iter()
            .zip(&plan.bindings)
            .map(|(&index, binding)| {
                if !input.allows_credit(index, workers.len()) {
                    return None;
                }
                let worker = workers[index].as_ref();
                if input.tokens.image_for(worker).is_some() {
                    return None;
                }
                let ids = input.tokens.prompts_for(worker).single()?;
                let block = binding.block_size as usize;
                let len = ids.len().min(PREFIX_TOKENS).checked_div(block)? * block;
                if len == 0 {
                    return None;
                }
                let ids = &ids[..len];
                let registration_id = request.registration_id(worker, binding.registered()?)?;
                let hit = self.completion_history.get().and_then(|store| {
                    store.match_prefix(registration_id, ids, binding.block_size, Instant::now())
                });
                Some((registration_id, ids, hit))
            })
            .collect()
    }
}

type Refinement<'a> = (
    usize,
    &'static str,
    Option<smallvec::SmallVec<[SourceReadGuard<'a>; 1]>>,
);

/// Refine the ordinary unbound pick. The caller keeps the guards through
/// reservation, including those for feasible workers outside the tie.
pub(super) fn refine<'a>(
    base: usize,
    eligible: Option<&[usize]>,
    (costs, components): (&[f64], &[CostComponents]),
    candidates: &[CandidateView<'_>],
    plan: &'a SelectionPlan,
    inputs: &[Option<HistoryCandidate<'_>>],
    current: impl Fn(usize) -> bool,
) -> Refinement<'a> {
    let feasible = (0..eligible.map_or(costs.len(), <[usize]>::len))
        .map(|i| eligible.map_or(i, |indices| indices[i]));
    let minimum = feasible
        .clone()
        .map(|i| costs[i])
        .fold(f64::INFINITY, f64::min);
    let now = Instant::now();
    let credit = feasible.clone().map(|i| {
        // A source can retire without replacing the policy snapshot.
        plan.history_credit
            .get(i)
            .copied()
            .flatten()
            .filter(|_| current(i) && !plan.placement_for(i).any(PlacementEvidence::is_revoked))
    });
    let tied = feasible.clone().filter(|&i| {
        costs[base] == minimum
            && costs[i] == costs[base]
            && components[i] == components[base]
            && candidates[i].load.active_prefill_tokens
                <= candidates[base].load.active_prefill_tokens
    });
    let (position, reason) = prefer(
        base,
        credit,
        tied.map(|i| {
            let length = inputs[i]
                .as_ref()
                .and_then(|(_, _, hit)| hit.as_ref())
                .map_or(0, |hit| hit.len_at(now));
            (i, length)
        }),
    );
    if position == base {
        return (base, reason, None);
    }
    match PlacementEvidence::try_pin_require_layout(feasible.flat_map(|i| plan.placement_for(i))) {
        Ok(pins) => (position, reason, Some(pins)),
        Err(_) => (base, "missing_evidence", None),
    }
}

/// Refine only the scorer's exact tie. Credit is from the same placement
/// estimate used for charging; missing evidence never becomes a measured zero.
fn prefer(
    ordinary: usize,
    credit: impl Iterator<Item = Option<bool>>,
    candidates: impl Iterator<Item = (usize, usize)>,
) -> (usize, &'static str) {
    let mut unknown = false;
    for credited in credit {
        match credited {
            Some(true) => return (ordinary, "positive_credit"),
            None => unknown = true,
            Some(false) => {}
        }
    }
    if unknown {
        return (ordinary, "missing_evidence");
    }
    let mut longest = 0;
    let mut tied = Vec::new();
    let mut count = 0;
    for (index, length) in candidates {
        count += 1;
        if length > longest {
            longest = length;
            tied.clear();
        }
        if length > 0 && length == longest {
            tied.push(index);
        }
    }
    if count < 2 {
        return (ordinary, "no_tie");
    }
    if tied.contains(&ordinary) {
        return (ordinary, "eligible_ordinary");
    }
    match super::pick_tied(&tied) {
        Some(index) => (index, "override"),
        None => (ordinary, "no_overlap"),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn completion_history_keeps_ordinary_with_equal_positive_overlap() {
        for (name, ordinary, candidates, expected) in [
            (
                "equal_first",
                0,
                vec![(0, 32), (1, 32)],
                (0, "eligible_ordinary"),
            ),
            (
                "equal_second",
                1,
                vec![(0, 32), (1, 32)],
                (1, "eligible_ordinary"),
            ),
            (
                "longest",
                1,
                vec![(0, 16), (1, 32), (2, 0)],
                (1, "eligible_ordinary"),
            ),
            (
                "strictly_better",
                0,
                vec![(0, 16), (1, 32)],
                (1, "override"),
            ),
        ] {
            let actual = prefer(
                ordinary,
                candidates.iter().map(|_| Some(false)),
                candidates.iter().copied(),
            );
            assert_eq!(actual, expected, "{name}");
        }
    }

    #[test]
    fn completion_history_preference_never_treats_unknown_as_zero() {
        for (name, credits, candidates, expected) in [
            (
                "zero",
                vec![Some(false), Some(false)],
                vec![(0, 0), (1, 32)],
                (1, "override"),
            ),
            (
                "unknown",
                vec![Some(false), None],
                vec![(0, 0), (1, 32)],
                (0, "missing_evidence"),
            ),
            (
                "positive_outside_tie",
                vec![Some(false), Some(false), Some(true)],
                vec![(0, 0), (1, 32)],
                (0, "positive_credit"),
            ),
            ("singleton", vec![Some(false)], vec![(1, 32)], (0, "no_tie")),
            (
                "no_overlap",
                vec![Some(false), Some(false)],
                vec![(0, 0), (1, 0)],
                (0, "no_overlap"),
            ),
        ] {
            assert_eq!(
                prefer(0, credits.into_iter(), candidates.into_iter()),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn completion_history_requires_named_identity_and_one_reported_rank() {
        use crate::core::{BasicWorker, Worker, WorkerType};
        use crate::kv_index::source::test_support::{current_registration, full_binding};
        use crate::kv_index::{CacheKey, RoutableTarget, WorkerKvInfo};
        use crate::policies::KvAwarePolicy;
        let kv = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://w".into(), WorkerType::Regular));
        let provider = Arc::new(full_binding(
            RoutableTarget {
                instance_id: worker.base_url().into(),
                dp_rank: 0,
            },
            16,
        ));
        provider.begin_empty(0);
        for (case, model, ranks, current, expected) in [
            (
                "eligible",
                "model",
                vec![0],
                Some(current_registration()),
                true,
            ),
            (
                "url_identity",
                "http://w",
                vec![0],
                Some(current_registration()),
                false,
            ),
            (
                "multiple_ranks",
                "model",
                vec![0, 1],
                Some(current_registration()),
                false,
            ),
            (
                "unknown_ranks",
                "model",
                vec![],
                Some(current_registration()),
                false,
            ),
            ("no_owner", "model", vec![0], None, false),
        ] {
            kv.register_history_worker(
                &worker,
                Some(&WorkerKvInfo {
                    ranks,
                    cache_key: Some(CacheKey {
                        model: Arc::from(model),
                        block_size: 16,
                    }),
                    ..Default::default()
                }),
                Some(provider.clone()),
                current,
            );
            let captured = kv.capture_history_registrations(std::slice::from_ref(&worker), model);
            assert_eq!(
                captured
                    .registration_id(
                        worker.as_ref(),
                        kv.binding_for_worker(worker.as_ref()).registered().unwrap()
                    )
                    .is_some(),
                expected,
                "{case}"
            );
        }
    }
}
