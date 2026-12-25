//! Target discovery and recovery of invalidated generations.
//! One topology update may invalidate homes in multiple model pools.
use super::{
    scheduler_state::RankObservationState, transaction::AdmissionTransaction, Admission,
    ProgramIdentity, ProgramRef, ProgramTarget,
};
use crate::metrics::RouterMetrics;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct TopologyChange {
    pub(crate) removed: Vec<String>,
    pub(crate) affected: Vec<Rebinding>,
}

pub(crate) struct Rebinding {
    program: ProgramRef,
    pub(crate) identity: ProgramIdentity,
    waiting_requests: usize,
    target_disappeared: bool,
}

impl Rebinding {
    pub(crate) fn has_waiting_requests(&self) -> bool {
        self.waiting_requests > 0
    }
}

impl AdmissionTransaction<'_> {
    pub(crate) fn update_targets(
        &mut self,
        model_pool: &str,
        targets: Arc<[ProgramTarget]>,
    ) -> Option<TopologyChange> {
        let state = &mut *self.state;
        if state
            .model_target_snapshots
            .get(model_pool)
            .is_some_and(|current| Arc::ptr_eq(current, &targets))
        {
            return None;
        }
        let incoming = targets
            .iter()
            .cloned()
            .map(|target| (target.id.clone(), target))
            .collect::<BTreeMap<_, _>>();
        let current_ids = incoming.keys().cloned().collect::<BTreeSet<_>>();
        let unchanged = state
            .model_targets
            .get(model_pool)
            .is_some_and(|ids| ids == &current_ids)
            && incoming
                .iter()
                .all(|(target_id, target)| state.targets.get(target_id) == Some(target));
        if unchanged {
            state
                .model_target_snapshots
                .insert(model_pool.to_string(), targets);
            return None;
        }
        state.target_snapshot_revision = state
            .target_snapshot_revision
            .checked_add(1)
            .expect("Program target snapshot revision exhausted");
        state
            .model_target_snapshots
            .insert(model_pool.to_string(), targets);
        let previous_ids = state
            .model_targets
            .insert(model_pool.to_string(), current_ids.clone())
            .unwrap_or_default();
        state.targets.extend(incoming);
        state
            .global_queues
            .entry(model_pool.to_string())
            .or_default();
        for target_id in &current_ids {
            state.rank_queues.entry(target_id.clone()).or_default();
            state.rank_factors.entry(target_id.clone()).or_default();
            state.observations.entry(target_id.clone()).or_default();
        }

        let removed = previous_ids
            .difference(&current_ids)
            .cloned()
            .collect::<Vec<_>>();
        for target_id in &removed {
            state.bindings.remove_from_pool(model_pool, target_id);
            // Preserve the shared rank's queue and factors, but reset its
            // capacity sample and ledger baseline. Aggregate native occupancy
            // cannot identify a removed model's Program reservations.
            if state
                .model_targets
                .values()
                .any(|pool| pool.contains(target_id))
            {
                state
                    .observations
                    .insert(target_id.clone(), RankObservationState::default());
                continue;
            }
            state.rank_queues.remove(target_id);
            state.rank_factors.remove(target_id);
            state.observations.remove(target_id);
        }
        let affected = state
            .runtime
            .iter_views()
            .filter(|program| program.reference.model_pool() == model_pool)
            .filter_map(|program| {
                let decision = state.decisions.get(program.reference)?;
                let needs_rebinding = decision
                    .last_target
                    .as_ref()
                    .is_none_or(|target| !current_ids.contains(target));
                needs_rebinding.then(|| Rebinding {
                    program: program.reference.clone(),
                    identity: ProgramIdentity::for_rebinding(
                        program.reference,
                        decision.placement_hash_key.clone(),
                        decision.placement_key.clone(),
                        program.expected_resume,
                    ),
                    waiting_requests: program.waiting_requests,
                    target_disappeared: decision
                        .last_target
                        .as_ref()
                        .is_some_and(|target| removed.contains(target)),
                })
            })
            .collect::<Vec<_>>();
        let referenced = state
            .model_targets
            .values()
            .flatten()
            .cloned()
            .collect::<BTreeSet<_>>();
        state.targets.retain(|id, _| referenced.contains(id));
        Some(TopologyChange { removed, affected })
    }

    pub(crate) fn detach(&mut self, item: &Rebinding, removed: &[String]) {
        let state = &mut *self.state;
        let program = &item.program;
        let placement_invalidated = state.runtime.invalidate_placement(program, removed);
        if item.target_disappeared {
            if let Some(target) = state
                .decisions
                .get(program)
                .and_then(|decision| decision.last_target.as_deref())
            {
                RouterMetrics::record_agent_aware_transition(target, "health_failover");
            }
        }
        state.bindings.release_program(program);
        for queue in state.rank_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }
        for queue in state.global_queues.values_mut() {
            queue.retain(|queued| queued != program);
        }

        if placement_invalidated || item.target_disappeared {
            if let Some(decision) = state.decisions.get_mut(program) {
                let now = Instant::now();
                decision.paused_at = Some(now);
                decision.pause_when_idle = false;
                decision.ttl_deadline = None;
                decision.segment_started_at = None;
                Admission::restart_shared_prefix_freshness(decision, now);
            }
        }
    }

    pub(crate) fn requeue(&mut self, item: Rebinding, replacement: Option<String>) {
        let state = &mut *self.state;
        let program = item.program;
        if let Some(target) = replacement.as_deref() {
            state.bindings.commit(&item.identity, target);
        }
        if let Some(decision) = state.decisions.get_mut(&program) {
            decision.home_target = replacement.clone();
            decision.last_target = replacement.clone();
        }
        if item.waiting_requests > 0 {
            if self.ledger.config.global_queue {
                state
                    .global_queues
                    .entry(program.model_pool().to_string())
                    .or_default()
                    .push_back(program.clone());
            } else if let Some(target) = replacement.as_ref() {
                state
                    .rank_queues
                    .entry(target.clone())
                    .or_default()
                    .push_back(program.clone());
            }
            if let Some(target) = replacement.as_deref() {
                let needs_deadline = state
                    .runtime
                    .view(&program)
                    .is_some_and(|view| view.placement.is_none())
                    && state
                        .decisions
                        .get(&program)
                        .is_some_and(|decision| decision.force_resume_deadline.is_none());
                if needs_deadline {
                    let now = Instant::now();
                    let promoted_arrived_at =
                        state.runtime.front_arrived_at(&program).unwrap_or(now);
                    if let Some(decision) = state.decisions.get_mut(&program) {
                        decision.queued_at.get_or_insert(promoted_arrived_at);
                    }
                    self.ledger.set_force_resume_deadline_at(
                        state,
                        target,
                        &program,
                        promoted_arrived_at,
                        now,
                    );
                }
            }
            state.runtime.notify_front(&program);
        }
    }

    pub(crate) fn schedule_waiting(&mut self) {
        if !self.ledger.config.binding_only {
            self.ledger
                .schedule_waiting(&mut self.state, Instant::now());
        }
    }
}
