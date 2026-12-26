//! Router-owned Program coordination. Admission and placement are siblings.
//! Only this layer decides when to ask for a recommendation, publish topology
//! changes or teach the policy about an actual dispatch.

mod api;

use crate::admission::{Admission, BindingTask, ProgramRequestHandle, WaitingTurn};
use crate::program_core::binding::{BindingSelector, ProgramTargetEligibility, Recommendation};
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::program_core::ProgramBindingPolicy;
use crate::program_core::{
    ContextTokens, ProgramBindingCandidate, ProgramBindingStrategy, ProgramDispatch,
    ProgramIdentity, ProgramSchedulerConfig, ProgramTarget, ScheduleError, SessionRankScorer,
};
use std::sync::Arc;

/// Protocol-independent Program entry point shared by regular and PD routers.
#[derive(Debug)]
pub struct ProgramScheduler {
    admission: Admission,
    strategy: ProgramBindingStrategy,
    selector: BindingSelector,
}

impl ProgramScheduler {
    /// Construct an opt-in scheduler without changing native Router policy.
    pub fn new(config: ProgramSchedulerConfig) -> Self {
        let selector = crate::program_core::binding::initial_policy(
            config.binding_strategy,
            config.hash_virtual_nodes,
        );
        Self {
            strategy: config.binding_strategy,
            admission: Admission::new(config),
            selector: BindingSelector::new(selector),
        }
    }

    /// Whether initial Program binding needs the request text for prefix affinity.
    pub fn uses_cache_aware_binding(&self) -> bool {
        self.strategy == ProgramBindingStrategy::CacheAware
    }

    pub(crate) fn capacity_first(&self) -> bool {
        self.admission.capacity_first()
    }

    pub fn uses_kv_aware_binding(&self) -> bool {
        self.capacity_first() && self.strategy == ProgramBindingStrategy::KvAware
    }

    /// Synchronize one model pool's concrete backend and internal-DP targets.
    pub fn sync_targets(&self, model_pool: &str, targets: &[ProgramTarget]) {
        self.sync_target_snapshot(model_pool, Arc::from(targets));
    }

    /// Synchronize a cached immutable target snapshot.
    pub fn sync_target_snapshot(&self, model_pool: &str, targets: Arc<[ProgramTarget]>) {
        self.sync_target_snapshots([(model_pool.to_string(), targets)]);
    }

    /// Atomically synchronize cached target snapshots for multiple model pools.
    pub fn sync_target_snapshots(
        &self,
        snapshots: impl IntoIterator<Item = (String, Arc<[ProgramTarget]>)>,
    ) {
        let mut tx = self.admission.transaction();
        for (pool, targets) in snapshots {
            let Some(change) = tx.update_targets(&pool, targets) else {
                continue;
            };
            for target in &change.removed {
                self.selector.remove_target(&pool, target);
            }
            for item in change.affected {
                tx.detach(&item, &change.removed);
                let replacement = if self.admission.capacity_first() {
                    None
                } else {
                    self.select_legacy(&item.identity, &tx.legacy_candidates(&item.identity), None)
                };
                tx.requeue(item, replacement);
            }
        }
    }

    /// Retain one Program request until rank-local admission permits dispatch.
    pub async fn acquire(
        &self,
        identity: ProgramIdentity,
        context: impl Into<ContextTokens>,
        targets: &[ProgramTarget],
        routing_text: Option<String>,
    ) -> Result<ProgramDispatch, ScheduleError> {
        self.sync_targets(identity.model_pool(), targets);
        self.acquire_with_scorer(identity, context.into(), targets, routing_text, None, None)
            .await
    }

    /// Retain a request using a Router-cached immutable target snapshot.
    pub async fn acquire_from_snapshot(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        targets: Arc<[ProgramTarget]>,
        routing_text: Option<String>,
    ) -> Result<ProgramDispatch, ScheduleError> {
        self.sync_target_snapshot(identity.model_pool(), targets.clone());
        self.acquire_with_scorer(
            identity,
            context,
            targets.as_ref(),
            routing_text,
            None,
            None,
        )
        .await
    }

    /// The calling router has already synchronized its target snapshot.
    pub(crate) async fn acquire_with_scorer(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        targets: &[ProgramTarget],
        routing_text: Option<String>,
        scorer: Option<&dyn SessionRankScorer>,
        target_eligibility: Option<Arc<dyn ProgramTargetEligibility>>,
    ) -> Result<ProgramDispatch, ScheduleError> {
        if targets.is_empty() {
            return Err(ScheduleError::NoTargets);
        }
        let turn = self.register(identity, context, routing_text, target_eligibility)?;
        self.wait_dispatch(turn, scorer).await
    }

    pub(crate) fn register(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        routing_text: Option<String>,
        target_eligibility: Option<Arc<dyn ProgramTargetEligibility>>,
    ) -> Result<WaitingTurn<'_>, ScheduleError> {
        let arrival = self
            .admission
            .arrive(identity, context, routing_text)
            .with_target_eligibility(target_eligibility);
        let home = arrival
            .initial_placement()
            .and_then(|(identity, candidates, text)| {
                self.select_legacy(identity, &candidates, text)
            });
        arrival.register(home)
    }

    pub(crate) fn select_legacy(
        &self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        text: Option<&str>,
    ) -> Option<String> {
        self.selector.select_legacy(identity, candidates, text)
    }

    pub(crate) async fn recommend(
        &self,
        task: &BindingTask,
        text: Option<&str>,
        scorer: Option<&dyn SessionRankScorer>,
    ) -> Result<Option<Recommendation>, ScheduleError> {
        if let Some(scorer) = scorer.filter(|_| self.uses_kv_aware_binding()) {
            return tokio::time::timeout_at(
                task.deadline().into(),
                scorer.recommend(task.candidates()),
            )
            .await
            .map_err(|_| ScheduleError::QueueTimeout)?;
        }
        Ok(self
            .selector
            .recommend(task.identity(), task.candidates(), text))
    }

    pub(crate) fn commit_binding(&self, task: &BindingTask, proposal: Recommendation) -> bool {
        // Synchronous operations always take the same order. Neither guard
        // can survive a wait for KV input, capacity or an execution permit.
        let mut tx = self.admission.transaction();
        self.selector
            .commit_if(task.identity().model_pool(), proposal, |target| {
                tx.commit_binding(task, target)
            })
    }

    pub(crate) fn claim_dispatch(&self, handle: &ProgramRequestHandle) -> Option<ProgramDispatch> {
        let mut tx = self.admission.transaction();
        let dispatch = tx.claim_dispatch(handle)?;
        if let Some(text) = dispatch.routing_text() {
            self.selector
                .dispatched(dispatch.program().model_pool(), text, &dispatch.target_id);
        }
        Some(dispatch)
    }

    pub(crate) async fn wait_dispatch(
        &self,
        turn: WaitingTurn<'_>,
        scorer: Option<&dyn SessionRankScorer>,
    ) -> Result<ProgramDispatch, ScheduleError> {
        let capacity_first = self.admission.capacity_first();
        let mut refreshed = false;
        loop {
            turn.check_deadline()?;
            if let Some(dispatch) = self.claim_dispatch(turn.handle()) {
                return Ok(turn.finish(dispatch));
            }
            if capacity_first {
                if let Some(task) = turn.binding_task()? {
                    let proposal = self.recommend(&task, turn.text(), scorer).await?;
                    // A stale comparison can be detected by the external scorer
                    // before it returns a proposal, or later at commit.
                    let retryable =
                        proposal.is_some() || (scorer.is_some() && self.uses_kv_aware_binding());
                    if proposal.is_some_and(|proposal| self.commit_binding(&task, proposal)) {
                        if let Some(dispatch) = self.claim_dispatch(turn.handle()) {
                            return Ok(turn.finish(dispatch));
                        }
                    } else if retryable && !refreshed {
                        // At most one immediate retry per wakeup.
                        refreshed = true;
                        continue;
                    }
                }
            // Prefill can recover without changing Decode topology, so a
            // detached legacy head needs to retry under its original deadline.
            } else if turn.has_target_eligibility()
                && self
                    .admission
                    .transaction()
                    .restore_legacy_binding(turn.handle(), |identity, candidates| {
                        self.select_legacy(identity, candidates, None)
                    })
            {
                continue;
            }
            refreshed = false;
            turn.wait_for_change().await?;
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
impl ProgramScheduler {
    pub(crate) fn test_ledger(&self) -> &Admission {
        &self.admission
    }
    pub(crate) fn test_ledger_mut(&mut self) -> &mut Admission {
        &mut self.admission
    }

    pub(crate) fn install_test_policy(&self, policy: Box<dyn ProgramBindingPolicy>) {
        self.selector.install_test_policy(policy);
    }
    pub(crate) fn cursor(&self, pool: &str) -> usize {
        self.selector.cursor(pool)
    }
    pub(crate) fn use_test_strategy(&mut self, strategy: ProgramBindingStrategy) {
        self.strategy = strategy;
    }
}
