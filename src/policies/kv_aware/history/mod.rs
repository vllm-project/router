//! Advisory prefix history for Regular and Prefill KV-aware selection.

use super::{
    kv_aware_policy, CandidateView, CostComponents, CostParams, KvAwarePolicy, KvRequestTokens,
    LoadBalancingPolicy, LookupCoverage, PlacementEvidence, PrefixEstimate, QualifiedKvInput,
    RegisteredBinding, SelectionIdentity, SelectionPlan, SourceReadGuard, WorkerBinding,
};
use crate::core::Worker;
use crate::kv_index::{discovery::WorkerRegistration, RankOwner, WorkerKvInfo};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

mod prefill;
mod store;
pub(super) use prefill::PrefillHint;
pub(super) type Store = std::sync::OnceLock<Arc<store::CompletionHistory>>;
pub(crate) use store::HistoryObservation;
use store::{HistoryHit, PREFIX_TOKENS};

/// Installed only for opted-in routers. Registration and request
/// capture require the same hook. The bounded store stays lazy per policy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HistoryPlugin;

impl HistoryPlugin {
    pub(super) fn registration(
        self,
        worker: &Arc<dyn Worker>,
        registration: Option<&WorkerRegistration>,
    ) -> Option<HistoryRegistration> {
        let registration = registration?;
        HistoryRegistration::new(
            worker,
            registration.info.as_ref()?,
            registration.current.clone()?,
        )
    }

    pub(crate) fn capture_request(
        self,
        policy: &dyn LoadBalancingPolicy,
        workers: impl FnOnce() -> Vec<Arc<dyn Worker>>,
        model: &str,
    ) -> Option<CompletionHistoryRequest> {
        Some(kv_aware_policy(policy)?.capture_history_registrations(&workers(), model))
    }
}

/// Registrations captured before input preparation. A retry must not attach
/// their tokens to another Worker object or a replacement at the same address.
pub(crate) struct CompletionHistoryRequest {
    // The weak reference keeps the allocation address unique across retries,
    // without keeping the Worker alive. The ID also fences re-registration.
    registrations: HashMap<usize, (u64, Weak<dyn Worker>)>,
    pub(crate) direct_ids: bool,
}

impl CompletionHistoryRequest {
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
    fn owns_input(&self, binding: &RegisteredBinding, tokens: KvRequestTokens<'_>) -> bool {
        self.direct_ids
            || matches!(tokens, KvRequestTokens::Shared(_))
            || binding.history.as_ref().is_some_and(|current| {
                self.registrations
                    .contains_key(&current.worker.as_ptr().addr())
            })
    }
}

impl HistoryObservation {
    pub(crate) fn commit(self, policy: &dyn LoadBalancingPolicy, worker: &dyn Worker) -> bool {
        kv_aware_policy(policy)
            .is_some_and(|policy| policy.observe_completion_milestone(worker, self))
    }
}

pub(super) struct HistoryRegistration {
    pub(super) id: u64,
    rank: u32,
    // Keep this allocation's address from being recycled.
    worker: Weak<dyn Worker>,
    current: Arc<dyn RankOwner>,
}

impl HistoryRegistration {
    fn new(
        worker: &Arc<dyn Worker>,
        info: &WorkerKvInfo,
        current: Arc<dyn RankOwner>,
    ) -> Option<Self> {
        let [rank] = info.ranks.as_slice() else {
            return None;
        };
        // Process-wide and never reused, including on re-registration of the same Worker.
        static NEXT_REGISTRATION: AtomicU64 = AtomicU64::new(1);
        Some(Self {
            id: NEXT_REGISTRATION
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("registration identity exhausted"),
            rank: *rank,
            worker: Arc::downgrade(worker),
            current,
        })
    }

    /// A local slot can map to another publisher rank.
    pub(super) fn for_rank(self, rank: u32) -> Option<Self> {
        (self.rank == rank).then_some(self)
    }
}

impl RegisteredBinding {
    fn is_history_worker(&self, worker: &dyn Worker) -> bool {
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

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn register_history_worker(
        &self,
        worker: &Arc<dyn Worker>,
        info: Option<&WorkerKvInfo>,
        matches: Option<Arc<dyn super::TieredMatchProvider>>,
        current: Option<Arc<dyn RankOwner>>,
    ) {
        let registration = current.and_then(|owner| HistoryRegistration::new(worker, info?, owner));
        self.register_worker_slot(worker.as_ref(), info, matches, registration);
    }

    pub(crate) fn capture_history_registrations(
        &self,
        workers: &[Arc<dyn Worker>],
        requested_model: &str,
    ) -> CompletionHistoryRequest {
        self.capture_registrations(workers, requested_model, |worker| {
            worker.worker_type() == crate::core::WorkerType::Regular
        })
    }

    fn capture_registrations(
        &self,
        workers: &[Arc<dyn Worker>],
        requested_model: &str,
        eligible: impl Fn(&dyn Worker) -> bool,
    ) -> CompletionHistoryRequest {
        let registrations = workers
            .iter()
            .filter_map(|worker| {
                let b = self.targets.get(worker.url())?;
                let history = b.history.as_ref()?;
                (eligible(worker.as_ref())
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
    ) -> bool {
        // Keep this read guard through publication so replacement either
        // removes this insertion or makes its old registration fail the check.
        let Some(binding) = self.targets.get(worker.url()) else {
            return false;
        };
        let Some(store) = self.completion_history.get() else {
            return false;
        };
        if binding.history.as_ref().map(|history| history.id) == Some(observation.registration_id)
            && binding.is_history_worker(worker)
        {
            store.insert(observation, binding.block_size, Instant::now());
            true
        } else {
            false
        }
    }

    pub(super) fn remove_target_history(&self, binding: &RegisteredBinding) {
        if let (Some(registration), Some(store)) = (&binding.history, self.completion_history.get())
        {
            store.remove_registration(registration.id);
        }
    }

    fn history_candidates<'a>(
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

pub(super) fn eligible(params: &CostParams, identity: &SelectionIdentity<'_>) -> bool {
    params.router_temperature == 0.0
        && identity.lora_name.is_none()
        && identity.cache_salt.is_none()
}

/// Per-lookup evidence for the optional tie-break. An empty vector disables
/// collection, including layout tracking and extra single-prompt estimates.
#[derive(Default)]
pub(super) struct Evidence {
    credits: Vec<Option<bool>>,
}

impl Evidence {
    pub(super) fn new(enabled: bool, workers: usize) -> Self {
        Self {
            credits: if enabled {
                vec![None; workers]
            } else {
                Vec::new()
            },
        }
    }

    pub(super) fn lookup(
        &mut self,
        position: usize,
        track_single: bool,
        tokens: KvRequestTokens<'_>,
        worker: &dyn Worker,
    ) -> Option<Credit<'_>> {
        let slot = self.credits.get_mut(position)?;
        (track_single && tokens.image_for(worker).is_none()).then_some(Credit(slot))
    }

    pub(super) fn invalidate(&mut self, position: usize) {
        if let Some(slot) = self.credits.get_mut(position) {
            *slot = None;
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn credits(&self) -> &[Option<bool>] {
        &self.credits
    }
}

pub(super) struct Credit<'a>(&'a mut Option<bool>);

impl Credit<'_> {
    pub(super) fn record(&mut self, prefix: &PrefixEstimate, coverage: &LookupCoverage) {
        // The integer charge can hide fractional transfer credit. Only
        // complete coverage, including a local observation, proves zero.
        let positive = prefix.credited_tokens > 0.0;
        *self.0 = (positive || (coverage.available && coverage.local)).then_some(positive);
    }
}

/// Prepared outside the selection lock. Each retry gets its own candidates
/// and rechecks ownership against the original input capture.
pub(super) struct Attempt<'a> {
    request: &'a CompletionHistoryRequest,
    workers: &'a [Arc<dyn Worker>],
    tokens: KvRequestTokens<'a>,
    inputs: Vec<Option<HistoryCandidate<'a>>>,
    reason: &'static str,
}

type Pins<'a> = smallvec::SmallVec<[SourceReadGuard<'a>; 1]>;

impl<'a> Attempt<'a> {
    pub(super) fn prepare(
        request: &'a CompletionHistoryRequest,
        policy: &KvAwarePolicy,
        workers: &'a [Arc<dyn Worker>],
        input: QualifiedKvInput<'a>,
        plan: &SelectionPlan,
    ) -> Self {
        Self {
            request,
            workers,
            tokens: input.tokens,
            inputs: policy.history_candidates(workers, input, plan, request),
            // Only an unbound pick calls refine.
            reason: "session_binding",
        }
    }

    /// Refine the ordinary unbound pick. An override pins every feasible
    /// worker through reservation, including workers outside the exact tie.
    pub(super) fn refine<'plan>(
        &mut self,
        base: usize,
        eligible: Option<&[usize]>,
        costs: &[f64],
        components: &[CostComponents],
        candidates: &[CandidateView<'_>],
        plan: &'plan SelectionPlan,
    ) -> (usize, Option<Pins<'plan>>) {
        if self.inputs.iter().all(Option::is_none) {
            self.reason = "missing_evidence";
            return (base, None);
        }
        let feasible = (0..eligible.map_or(costs.len(), <[usize]>::len))
            .map(|i| eligible.map_or(i, |indices| indices[i]));
        let minimum = feasible
            .clone()
            .map(|i| costs[i])
            .fold(f64::INFINITY, f64::min);
        let now = Instant::now();
        let credit = feasible.clone().map(|i| {
            // A source can retire without replacing the policy snapshot.
            plan.history.credits.get(i).copied().flatten().filter(|_| {
                plan.bindings[i].registered().is_some_and(|binding| {
                    binding.is_history_worker(self.workers[plan.healthy[i]].as_ref())
                        && self.request.owns_input(binding, self.tokens)
                }) && !plan.placement_for(i).any(PlacementEvidence::is_revoked)
            })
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
                let length = self.inputs[i]
                    .as_ref()
                    .and_then(|(_, _, hit)| hit.as_ref())
                    .map_or(0, |hit| hit.len_at(now));
                (i, length)
            }),
        );
        self.reason = reason;
        if position == base {
            return (base, None);
        }
        match PlacementEvidence::try_pin_require_layout(
            feasible.flat_map(|i| plan.placement_for(i)),
        ) {
            Ok(pins) => (position, Some(pins)),
            Err(_) => {
                self.reason = "missing_evidence";
                (base, None)
            }
        }
    }

    /// Recheck ownership after releasing source pins, while the selection
    /// lock still protects the chosen registration.
    pub(super) fn selected(&self, position: usize, binding: &WorkerBinding) -> Decision<'a> {
        let input = self.inputs[position]
            .as_ref()
            .filter(|_| {
                binding
                    .registered()
                    .is_some_and(RegisteredBinding::history_registration_current)
            })
            .map(|(registration_id, ids, _)| (*registration_id, *ids));
        Decision {
            input,
            reason: self.reason,
        }
    }
}

pub(super) struct Decision<'a> {
    input: Option<(u64, &'a [u32])>,
    reason: &'static str,
}

impl Decision<'_> {
    /// Metrics and prefix allocation happen only for a committed selection,
    /// outside the reservation lock.
    pub(super) fn observation(self) -> Option<HistoryObservation> {
        crate::metrics::RouterMetrics::record_history_decision("regular_history", self.reason);
        self.input.map(|(id, ids)| HistoryObservation::new(id, ids))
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

    #[track_caller]
    fn check(
        ordinary: usize,
        credit: &[Option<bool>],
        lengths: &[(usize, usize)],
        expected: (usize, &str),
    ) {
        assert_eq!(
            prefer(ordinary, credit.iter().copied(), lengths.iter().copied()),
            expected
        );
    }

    #[test]
    fn completion_history_keeps_ordinary_with_equal_positive_overlap() {
        let zero = Some(false);
        for ordinary in [0, 1] {
            check(
                ordinary,
                &[zero; 2],
                &[(0, 32), (1, 32)],
                (ordinary, "eligible_ordinary"),
            );
        }
        check(
            1,
            &[zero; 3],
            &[(0, 16), (1, 32), (2, 0)],
            (1, "eligible_ordinary"),
        );
        check(0, &[zero; 2], &[(0, 16), (1, 32)], (1, "override"));
    }

    #[test]
    fn completion_history_preference_never_treats_unknown_as_zero() {
        let zero = Some(false);
        let tie = &[(0, 0), (1, 32)];
        check(0, &[zero; 2], tie, (1, "override"));
        check(0, &[zero, None], tie, (0, "missing_evidence"));
        check(0, &[zero, zero, Some(true)], tie, (0, "positive_credit"));
        check(0, &[zero], &[(1, 32)], (0, "no_tie"));
        check(0, &[zero; 2], &[(0, 0), (1, 0)], (0, "no_overlap"));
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
            ("eligible", "model", vec![0], true, true),
            ("url_identity", "http://w", vec![0], true, false),
            ("multiple_ranks", "model", vec![0, 1], true, false),
            ("unknown_ranks", "model", vec![], true, false),
            ("no_owner", "model", vec![0], false, false),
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
                current.then(current_registration),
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
