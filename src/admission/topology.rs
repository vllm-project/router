//! Target discovery and recovery of invalidated generations.
//! One topology update may invalidate homes in multiple model pools.
use super::{
    scheduler_state::{ProgramDecisionState, ProgramPauseReason, RankObservationState},
    transaction::AdmissionTransaction,
    Admission, ProgramIdentity, ProgramRef, ProgramTarget,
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
    fn idle(
        program: &ProgramRef,
        decision: &ProgramDecisionState,
        waiting_requests: usize,
    ) -> Self {
        Self {
            program: program.clone(),
            identity: ProgramIdentity::for_rebinding(
                program,
                decision.placement_hash_key.clone(),
                decision.placement_key.clone(),
                decision.expected_resume,
            ),
            waiting_requests,
            target_disappeared: false,
        }
    }
}

impl AdmissionTransaction<'_> {
    /// A live Decode can lose its only compatible Prefill without a topology
    /// change. Move only this idle FIFO head, never another Program on the rank.
    pub(super) fn detach_ineligible_head(&mut self, program: &ProgramRef) {
        let state = &mut *self.state;
        let decision = &state.decisions[program];
        let Some(target) = decision.last_target.as_ref() else {
            return;
        };
        let Some(view) = state.runtime.view(program) else {
            return;
        };
        if view.in_flight_requests != 0 {
            return;
        }
        let now = Instant::now();
        if !state
            .model_targets
            .get(program.model_pool())
            .into_iter()
            .flatten()
            .any(|other| other != target && decision.target_is_eligible(other))
        {
            // Keep the binding until Prefill recovers, but free the shared Decode seat.
            if self
                .ledger
                .pause_idle(state, program, ProgramPauseReason::CapacityRepair, now)
            {
                self.ledger.queue_head(state, program, now);
                self.ledger.reschedule_waiters(state, now);
            }
            return;
        }
        let item = Rebinding::idle(program, decision, view.waiting_requests);
        let target = target.clone();
        // Unlike removal, this rank keeps its observation and ledger.
        if view.placement.is_some() {
            let tokens =
                decision.private_tokens(self.ledger.config.progress_ttl.decode_buffer_tokens);
            Admission::adjust_usage(state, &target, -tokens);
        }
        self.detach(&item, &[target]);
        self.requeue(item, None);
        self.ledger.reschedule_waiters(&mut self.state, now);
    }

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
            .target_pool_revisions
            .insert(model_pool.to_string(), state.target_snapshot_revision);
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
        // Detaching a target can free its last slot for a different pool
        // before these heads can reacquire the lock.
        for program in &state.capacity_waiters {
            state.runtime.notify_front(program);
        }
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
        state.dequeue_bound(program);

        if placement_invalidated || item.target_disappeared {
            if let Some(decision) = state.decisions.get_mut(program) {
                // Invalidated attempts will never settle their output budget.
                if self.ledger.capacity_first() {
                    decision.output_token_reservation = state
                        .runtime
                        .front_request_hints(program)
                        .and_then(|hints| hints.expected_output_tokens);
                }
                let now = Instant::now();
                decision.paused_at = Some(now);
                decision.pause_when_idle = false;
                decision.ttl_deadline = None;
                decision.segment_started_at = None;
                Admission::restart_shared_prefix_freshness(decision, now);
            }
        }
    }

    pub(crate) fn requeue(
        &mut self,
        item: Rebinding,
        replacement: Option<String>,
    ) -> Option<ProgramRef> {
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
            if self.ledger.capacity_first() {
                self.ledger.queue_head(state, &program, Instant::now());
            } else {
                self.ledger.enqueue(state, &program, replacement.as_deref());
                let promoted_arrived_at = state
                    .runtime
                    .front_arrived_at(&program)
                    .unwrap_or_else(Instant::now);
                if let Some(decision) = state.decisions.get_mut(&program) {
                    decision.queued_at.get_or_insert(promoted_arrived_at);
                }
            }
            state.runtime.notify_front(&program);
            return Some(program);
        }
        None
    }

    pub(crate) fn refresh_recovery_deadlines(&mut self, programs: &[ProgramRef]) {
        if self.ledger.capacity_first() {
            return;
        }
        let state = &mut *self.state;
        let now = Instant::now();
        let mut ordered = programs.to_vec();
        ordered.sort_by(|left, right| {
            let left_at = state
                .decisions
                .get(left)
                .and_then(|decision| decision.queued_at);
            let right_at = state
                .decisions
                .get(right)
                .and_then(|decision| decision.queued_at);
            left_at.cmp(&right_at).then_with(|| {
                (left.model_pool(), left.program_id())
                    .cmp(&(right.model_pool(), right.program_id()))
            })
        });
        for program in ordered {
            let target = state
                .decisions
                .get(&program)
                .and_then(|decision| decision.last_target.clone());
            let Some(target) = target else {
                continue;
            };
            let needs_deadline = state
                .runtime
                .view(&program)
                .is_some_and(|view| view.placement.is_none() && view.waiting_requests > 0)
                && state
                    .decisions
                    .get(&program)
                    .is_some_and(|decision| decision.force_resume_deadline.is_none());
            if needs_deadline {
                let promoted_arrived_at = state.runtime.front_arrived_at(&program).unwrap_or(now);
                if let Some(decision) = state.decisions.get_mut(&program) {
                    decision.queued_at.get_or_insert(promoted_arrived_at);
                }
                self.ledger.set_force_resume_deadline_at(
                    state,
                    &target,
                    &program,
                    promoted_arrived_at,
                    now,
                );
            }
        }
    }

    pub(crate) fn schedule_waiting(&mut self) {
        if !self.ledger.config.binding_only {
            self.ledger
                .schedule_waiting(&mut self.state, Instant::now());
        }
    }
}
