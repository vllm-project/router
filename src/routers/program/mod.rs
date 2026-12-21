//! Router-owned Program coordination. Admission and placement are siblings.
//! Only this layer decides when to ask for a recommendation, publish topology
//! changes or teach the policy about an actual dispatch.

mod api;

use crate::admission::{Admission, WaitingTurn};
use crate::program_scheduling::binding::{initial_policy, BindingSelector};

#[cfg(all(test, feature = "cpu", feature = "ready"))]
use crate::program_scheduling::ProgramBindingPolicy;
use crate::program_scheduling::{
    ContextTokens, ProgramBindingCandidate, ProgramBindingStrategy, ProgramDispatch,
    ProgramIdentity, ProgramRequestHandle, ProgramSchedulerConfig, ProgramTarget, ScheduleError,
};
use std::sync::Arc;

/// Protocol-independent Program entry point shared by regular and PD routers.
#[derive(Debug)]
pub struct ProgramScheduler {
    admission: Admission,
    strategy: ProgramBindingStrategy,
    selector: BindingSelector,
    // Retained for the public accessor. Admission only consumes observations.
    metrics_base_urls: std::collections::BTreeMap<String, String>,
}

impl ProgramScheduler {
    /// Construct an opt-in scheduler without changing native Router policy.
    pub fn new(mut config: ProgramSchedulerConfig) -> Self {
        let selector = initial_policy(config.binding_strategy, config.hash_virtual_nodes);
        Self {
            strategy: config.binding_strategy,
            metrics_base_urls: std::mem::take(&mut config.metrics_base_urls),
            admission: Admission::new(config),
            selector: BindingSelector::new(selector),
        }
    }

    /// Whether initial Program binding needs the request text for prefix affinity.
    pub fn uses_cache_aware_binding(&self) -> bool {
        self.strategy == ProgramBindingStrategy::CacheAware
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
                let replacement =
                    self.select_legacy(&item.identity, &tx.legacy_candidates(&item.identity), None);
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
        self.acquire_synced(identity, context.into(), targets, routing_text)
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
        self.acquire_synced(identity, context, targets.as_ref(), routing_text)
            .await
    }

    /// The calling router has already synchronized its target snapshot.
    pub(crate) async fn acquire_synced(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        targets: &[ProgramTarget],
        routing_text: Option<String>,
    ) -> Result<ProgramDispatch, ScheduleError> {
        if targets.is_empty() {
            return Err(ScheduleError::NoTargets);
        }
        let turn = self.register(identity, context, routing_text)?;
        self.wait_dispatch(turn).await
    }

    pub(crate) fn register(
        &self,
        identity: ProgramIdentity,
        context: ContextTokens,
        routing_text: Option<String>,
    ) -> Result<WaitingTurn<'_>, ScheduleError> {
        let arrival = self.admission.arrive(identity, context, routing_text);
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
    ) -> Result<ProgramDispatch, ScheduleError> {
        loop {
            turn.check_deadline()?;
            if let Some(dispatch) = self.claim_dispatch(turn.handle()) {
                return Ok(turn.finish(dispatch));
            }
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
}
