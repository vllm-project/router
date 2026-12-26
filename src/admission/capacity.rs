//! Two-phase initial placement. A task holds a FIFO identity and a read-only
//! snapshot, never a reservation. Only commit can acquire logical capacity.

use super::transaction::AdmissionTransaction;
use super::{
    runtime::RuntimeProgramViewRef, scheduler::CandidateScope, ProgramState, ProgramStatus,
};
use super::{
    scheduler_admission::{CapacityDemand, RankAdmissionPlan},
    scheduler_state::{ProgramDecisionState, ProgramSchedulerState},
    Admission, ProgramBindingCandidate, ProgramIdentity, ProgramRef, ProgramRequestHandle,
    ScheduleError,
};
use std::{
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};

pub(crate) struct BindingTask {
    handle: ProgramRequestHandle,
    topology: u64,
    deadline: Instant,
    identity: ProgramIdentity,
    candidates: Vec<ProgramBindingCandidate>,
}

impl BindingTask {
    pub(crate) fn identity(&self) -> &ProgramIdentity {
        &self.identity
    }
    pub(crate) fn candidates(&self) -> &[ProgramBindingCandidate] {
        &self.candidates
    }
    pub(crate) fn deadline(&self) -> Instant {
        self.deadline
    }
}

impl ProgramSchedulerState {
    /// Every registered head observes each new capacity opportunity, even
    /// when arbitrarily many oversized requests precede a request that fits.
    pub(super) fn wake_capacity_waiters(&self) {
        for program in &self.capacity_waiters {
            self.runtime.notify_front(program);
        }
    }
}

#[derive(Default)]
struct CapacityChoices<'a> {
    bindings: HashMap<&'a ProgramRef, Vec<&'a str>>,
    ranks: HashMap<&'a str, ProjectedRank<'a>>,
    resumes: Vec<(&'a ProgramRef, &'a str)>,
}

#[derive(Default)]
struct ProjectedRank<'a> {
    active: Vec<RuntimeProgramViewRef<'a>>,
    resume_queue: Vec<RuntimeProgramViewRef<'a>>,
    logical_tokens: f64,
    released_tokens: f64,
    pending_tokens: f64,
}

/// Cold Programs can share a physical rank across model pools. Include the
/// connected pools so their alternative targets still participate in choices.
fn competing_ranks<'a>(state: &'a ProgramSchedulerState, model: &str) -> HashSet<&'a str> {
    let mut ranks: HashSet<_> = state
        .model_targets
        .get(model)
        .into_iter()
        .flatten()
        .map(String::as_str)
        .collect();
    let mut pools: HashSet<_> = state
        .capacity_waiters
        .iter()
        .map(ProgramRef::model_pool)
        .collect();
    pools.remove(model);
    loop {
        let size = ranks.len();
        pools.retain(|pool| {
            let Some(targets) = state.model_targets.get(*pool) else {
                return false;
            };
            if targets.iter().any(|target| ranks.contains(target.as_str())) {
                ranks.extend(targets.iter().map(String::as_str));
                false
            } else {
                true
            }
        });
        if size == ranks.len() {
            return ranks;
        }
    }
}

impl Admission {
    /// Only an outstanding score may yield to ready peers. A rejected score
    /// must not demote the next attempt before it can get any candidates.
    pub(crate) fn finish_scoring(&self, task: &BindingTask) {
        let mut state = self.state.lock();
        if state.runtime.is_front(&task.handle) {
            state.binding_started.remove(task.handle.program());
        }
    }

    /// Merge cold heads into the feasible local resume queues. Preserve each
    /// rank's configured resume order and protect one feasible rank per cold
    /// head while still exposing its alternatives to the async scorer.
    fn capacity_choices<'a>(
        &self,
        state: &'a ProgramSchedulerState,
        now: Instant,
        pool: Option<&str>,
        yielding: Option<&ProgramRef>,
    ) -> CapacityChoices<'a> {
        let scope = pool.map(|pool| competing_ranks(state, pool));
        let in_scope = |target: &str| scope.as_ref().is_none_or(|ranks| ranks.contains(target));
        let eligible = |decision: &ProgramDecisionState, target: &str| {
            in_scope(target)
                && decision.target_is_eligible(target)
                && self.rank_observations_allow(state, target, now)
        };
        let mut choices = CapacityChoices::default();
        let mut cold = Vec::new();
        for view in state.runtime.iter_views() {
            let program = view.reference;
            if view.state == ProgramState::Active {
                if let Some(target) = view.placement.filter(|target| in_scope(target)) {
                    let rank = choices.ranks.entry(target).or_default();
                    let tokens = state.decisions.get(program).map_or(0.0, |decision| {
                        decision.private_tokens(self.config.progress_ttl.decode_buffer_tokens)
                    });
                    if yielding == Some(program) {
                        rank.released_tokens = tokens;
                    } else {
                        rank.active.push(view);
                        rank.logical_tokens += tokens;
                    }
                }
            } else if view.state == ProgramState::Paused
                && view.status == ProgramStatus::Reasoning
                && view.waiting_requests > 0
                && self.head_within_timeout(state, program, now)
            {
                let Some(targets) = state.model_targets.get(program.model_pool()) else {
                    continue;
                };
                if state.capacity_waiters.contains(program) {
                    if targets.iter().any(|target| in_scope(target)) {
                        cold.push(view);
                    }
                    continue;
                }
                let decision = &state.decisions[program];
                if let Some(target) = decision
                    .last_target
                    .as_deref()
                    .filter(|&target| targets.contains(target) && eligible(decision, target))
                {
                    let rank = choices.ranks.entry(target).or_default();
                    rank.resume_queue.push(view);
                }
            }
        }
        for rank in choices.ranks.values_mut() {
            rank.resume_queue.sort_by(|left, right| {
                self.local_resume_cmp(state, left.reference, right.reference, now)
            });
        }

        // Scoring may involve a remote tokenizer. Give ready peers a turn
        // when that call runs long while keeping the original queue deadline.
        let hold = self
            .config
            .metrics_interval
            .max(Duration::from_millis(250))
            .min(self.config.queue_timeout / 2);
        let slow = |program: &ProgramRef| {
            state
                .binding_started
                .get(program)
                .is_some_and(|start| now.saturating_duration_since(*start) >= hold)
        };
        cold.sort_by(|left, right| {
            slow(left.reference)
                .cmp(&slow(right.reference))
                .then_with(|| self.capacity_wait_cmp(state, left.reference, right.reference, now))
        });
        for view in cold {
            let program = view.reference;
            let decision = &state.decisions[program];
            let demand = self.capacity_demand(state, program, decision, None, now);
            let cutoff = (!slow(program)).then_some(program);
            let mut feasible = Vec::new();
            for target in &state.model_targets[program.model_pool()] {
                if !eligible(decision, target) {
                    continue;
                }
                let rank = choices.ranks.entry(target).or_default();
                self.project_resumes(state, target, rank, now, cutoff, &mut choices.resumes);
                if let Some(plan) = self.projected_plan(state, target, &demand, rank, now) {
                    // Leave alternate ranks available to subsequent heads.
                    if feasible.is_empty() {
                        rank.active.push(view);
                        rank.pending_tokens += plan.required_tokens;
                    }
                    feasible.push(target.as_str());
                }
            }
            if !feasible.is_empty() {
                choices.bindings.insert(program, feasible);
            }
        }
        for (&target, rank) in &mut choices.ranks {
            self.project_resumes(state, target, rank, now, None, &mut choices.resumes);
        }
        choices
    }

    fn project_resumes<'a>(
        &self,
        state: &ProgramSchedulerState,
        target: &'a str,
        rank: &mut ProjectedRank<'a>,
        now: Instant,
        cutoff: Option<&ProgramRef>,
        resumes: &mut Vec<(&'a ProgramRef, &'a str)>,
    ) {
        while let Some((index, tokens)) =
            rank.resume_queue
                .iter()
                .enumerate()
                .find_map(|(index, view)| {
                    let program = view.reference;
                    let decision = &state.decisions[program];
                    let demand = self.capacity_demand(state, program, decision, None, now);
                    let plan = self.projected_plan(state, target, &demand, rank, now)?;
                    Some((index, plan.required_tokens))
                })
        {
            let program = rank.resume_queue[index].reference;
            if cutoff.is_some_and(|cold| !self.capacity_wait_cmp(state, program, cold, now).is_lt())
            {
                break;
            }
            let view = rank.resume_queue.remove(index);
            rank.active.push(view);
            rank.pending_tokens += tokens;
            resumes.push((program, target));
        }
    }

    fn projected_plan(
        &self,
        state: &ProgramSchedulerState,
        target: &str,
        demand: &CapacityDemand,
        rank: &ProjectedRank<'_>,
        now: Instant,
    ) -> Option<RankAdmissionPlan> {
        let projected = rank.logical_tokens + rank.pending_tokens;
        let used = self
            .observed_usage_with(state, target, now, || projected)
            .map(|usage| {
                if self.config.pd_mode {
                    usage
                } else {
                    (usage - rank.released_tokens).max(0.0) + rank.pending_tokens
                }
            })
            .unwrap_or(projected);
        self.plan_for_rank(state, target, demand, &rank.active, used)
    }

    /// A cold head creates local pressure only if it lacks a feasible rank
    /// and could use this one after the completed segment gives up its slot.
    pub(super) fn cold_waiter_after_yield(
        &self,
        state: &ProgramSchedulerState,
        owner: &ProgramRef,
        target: &str,
        now: Instant,
    ) -> Option<f64> {
        if state.capacity_waiters.is_empty() || !self.rank_observations_allow(state, target, now) {
            return None;
        }
        let pool = Some(owner.model_pool());
        let before = self.capacity_choices(state, now, pool, None).bindings;
        if before.len() == state.capacity_waiters.len() {
            return None;
        }
        // Re-run the same order without the owner. A small low-priority
        // head that fits now must not prevent a larger forced head from
        // using the released slot.
        self.capacity_choices(state, now, pool, Some(owner))
            .bindings
            .into_iter()
            .filter(|(program, targets)| {
                !before.contains_key(*program) && targets.contains(&target)
            })
            .map(|(program, _)| program)
            .min_by(|a, b| self.capacity_wait_cmp(state, a, b, now))
            .map(|program| {
                state.decisions[program]
                    .private_tokens(self.config.progress_ttl.decode_buffer_tokens)
            })
    }

    pub(super) fn schedule_capacity_resumes(
        &self,
        state: &mut ProgramSchedulerState,
        now: Instant,
    ) -> bool {
        let queues = if self.config.global_queue {
            &state.global_queues
        } else {
            &state.rank_queues
        };
        if queues.values().all(|queue| queue.is_empty()) {
            return false;
        }
        let mut changed = false;
        loop {
            let choices = self.capacity_choices(state, now, None, None);
            // A resume may unlock batch gain for a previously skipped cold
            // head. Recheck before committing another resume on that rank.
            let recheck = !self.config.pd_mode
                && self.config.progress_ttl.enable_batch_gain_admission
                && choices.bindings.len() < state.capacity_waiters.len();
            let resumes = choices
                .resumes
                .into_iter()
                .map(|(program, target)| (program.clone(), target.to_owned()))
                .collect::<Vec<_>>();
            let mut revised = HashSet::new();
            let mut deferred = false;
            for (program, target) in resumes {
                if revised.contains(&target) {
                    deferred = true;
                    continue;
                }
                if let Some(plan) = self.rank_admission_plan(state, &program, &target, now) {
                    let has_reserve = plan.reserve_tokens > 0.0;
                    if self.commit_admission(state, &program, &target, plan, now) {
                        changed = true;
                        if recheck && has_reserve {
                            revised.insert(target);
                        }
                    }
                }
            }
            if !deferred {
                return changed;
            }
        }
    }

    pub(super) fn waiting_resume_plan(
        &self,
        state: &ProgramSchedulerState,
        program: &ProgramRef,
        target: &str,
        now: Instant,
    ) -> Option<RankAdmissionPlan> {
        let plan = self.rank_admission_plan(state, program, target, now)?;
        if self.capacity_first() && !state.capacity_waiters.is_empty() {
            let choices = self.capacity_choices(state, now, Some(program.model_pool()), None);
            if let Some(rank) = choices.ranks.get(target) {
                let demand =
                    self.capacity_demand(state, program, &state.decisions[program], None, now);
                self.projected_plan(state, target, &demand, rank, now)?;
            }
        }
        Some(plan)
    }

    pub(crate) fn binding_task(
        &self,
        handle: &ProgramRequestHandle,
        expected_resume: bool,
        deadline: Instant,
    ) -> Result<Option<BindingTask>, ScheduleError> {
        let mut state = self.state.lock();
        let program = handle.program();
        if !state.capacity_waiters.contains(program) || !state.runtime.is_front(handle) {
            return Ok(None);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(ScheduleError::QueueTimeout);
        }
        // Keep the original placement keys even after a cancelled head or
        // lost target. Later turns carry their own demand and prediction keys.
        let decision = &state.decisions[program];
        let identity = ProgramIdentity::for_rebinding(
            program,
            decision.placement_hash_key.clone(),
            decision.placement_key.clone(),
            expected_resume,
        );
        if state
            .model_targets
            .get(program.model_pool())
            .is_none_or(|targets| targets.is_empty())
        {
            return Err(ScheduleError::NoTargets);
        }
        let demand = self.capacity_demand(&state, program, decision, None, now);
        let mut candidates =
            self.binding_candidates_for(&state, &identity, now, CandidateScope::Eligible(&demand));
        if candidates.is_empty() {
            return Ok(None);
        }
        let choices = self.capacity_choices(&state, now, Some(program.model_pool()), None);
        let Some(eligible) = choices.bindings.get(program) else {
            return Ok(None);
        };
        candidates.retain(|candidate| eligible.contains(&candidate.target_id.as_str()));
        if candidates.is_empty() {
            return Ok(None);
        }
        let topology = state.target_pool_revisions[program.model_pool()];
        state.binding_started.entry(program.clone()).or_insert(now);
        Ok(Some(BindingTask {
            handle: handle.clone(),
            topology,
            deadline,
            identity,
            candidates,
        }))
    }
}

impl AdmissionTransaction<'_> {
    pub(crate) fn commit_binding(&mut self, task: &BindingTask, target: &str) -> bool {
        let state = &mut self.state;
        let program = task.handle.program();
        let now = Instant::now();
        if now >= task.deadline
            || state.target_pool_revisions.get(program.model_pool()) != Some(&task.topology)
            || !state.capacity_waiters.contains(program)
            || !state.runtime.is_front(&task.handle)
            || !task.candidates.iter().any(|c| c.target_id == target)
            // Rebuild from the live model pool, including current rank eligibility.
            || !self
                .ledger
                .capacity_choices(state, now, Some(program.model_pool()), None)
                .bindings
                .get(program)
                .is_some_and(|eligible| eligible.contains(&target))
            || state
                .decisions
                .get(program)
                .is_none_or(|d| d.last_target.is_some())
        {
            return false;
        }

        let Some(plan) = self.ledger.capacity_plan(state, program, target, now, None) else {
            return false;
        };
        if !self
            .ledger
            .commit_admission(state, program, target, plan, now)
        {
            return false;
        }
        state.bindings.commit(&task.identity, target);
        state
            .decisions
            .get_mut(program)
            .expect("checked above")
            .home_target = Some(target.to_owned());
        state.capacity_waiters.remove(program);
        state.binding_started.remove(program);
        self.ledger.reschedule_waiters(state, now);
        true
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scan_tests;
