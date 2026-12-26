//! Read-only diagnostic snapshots for Program scheduling operators.
//!
//! Snapshot construction is intentionally on demand and never runs on the
//! request-admission or periodic scheduling hot paths.

use super::scheduler::Admission;
use super::scheduler_state::ProgramSchedulerState;
use super::{ProgramState, ProgramStatus};
use crate::config::types::PredictionMode;
use crate::metrics::RouterMetrics;
use serde::Serialize;
use std::time::Instant;

/// One live Program generation and the facts used by scheduling decisions.
#[derive(Debug, Clone, Serialize)]
pub struct ProgramDiagnostic {
    pub program: String,
    pub generation: u64,
    pub state: &'static str,
    pub status: &'static str,
    pub expected_resume: bool,
    pub task_id: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_program_id: Option<String>,
    pub root_program_id: String,
    pub blocks_parent: bool,
    pub agent_role: Option<String>,
    pub spawn_reason: Option<String>,
    pub workflow_profile_id: Option<String>,
    pub profile_version: Option<String>,
    pub step_id: u64,
    pub request_id: Option<String>,
    pub request_priority: i64,
    pub request_deadline_seconds: Option<f64>,
    pub expected_output_tokens: Option<usize>,
    pub kv_retention_ttl_seconds: Option<f64>,
    pub home_target: Option<String>,
    pub last_target: Option<String>,
    pub placement: Option<String>,
    /// Input-token demand currently reserved in the rank ledger.
    pub context_tokens: usize,
    /// Deprecated compatibility alias for `context_tokens`.
    ///
    /// Kept in the serialized snapshot so existing diagnostics consumers keep
    /// working after the field was renamed; new code should use
    /// `context_tokens`. Despite the legacy name this may carry an exact
    /// prepared count, not only an estimate.
    #[serde(rename = "estimated_context_tokens")]
    pub legacy_estimated_context_tokens: usize,
    /// Provenance of `context_tokens`.
    pub context_token_source: &'static str,
    /// Pending prepared fact: a shadow counterfactual or exact-mode probation
    /// witness. The serialized name is kept for compatibility.
    pub shadow_context_tokens: Option<usize>,
    /// Fingerprint of the prepared count behind `context_tokens`, if any.
    pub context_token_fingerprint: Option<String>,
    pub shared_prefix_tokens: usize,
    pub shared_prefix_freshness_remaining_seconds: Option<f64>,
    pub logical_tokens: usize,
    pub private_tokens: usize,
    pub in_flight_requests: usize,
    pub waiting_requests: usize,
    pub segment_served_rounds: usize,
    pub rounds_since_activation: usize,
    pub rounds_since_ttl_pause: usize,
    pub pause_when_idle: bool,
    pub pause_reason: Option<&'static str>,
    pub acting_seconds: Option<f64>,
    pub queued_seconds: Option<f64>,
    pub ttl_remaining_seconds: Option<f64>,
    pub force_resume_remaining_seconds: Option<f64>,
    pub force_resume_timeout_seconds: Option<f64>,
    pub force_resume_active_remaining_rounds: f64,
    pub force_resume_pool_remaining_rounds: f64,
    pub force_resume_request_throughput_per_second: f64,
    pub predicted_return_probability: Option<f64>,
    pub predicted_ttl_seconds: Option<f64>,
    pub return_prediction_support: Option<usize>,
    pub return_prediction_online_support: Option<usize>,
    pub return_prediction_backoff_level: Option<usize>,
    pub return_prediction_source: Option<&'static str>,
    pub last_return_actual_seconds: Option<f64>,
    pub predicted_output_tokens: Option<usize>,
    pub predicted_output_p50: Option<usize>,
    pub predicted_output_p95: Option<usize>,
    pub predicted_output_p99: Option<usize>,
    pub output_prediction_support: Option<usize>,
    pub output_prediction_online_support: Option<usize>,
    pub output_prediction_backoff_level: Option<usize>,
    pub output_prediction_source: Option<&'static str>,
    pub output_prediction_mature: Option<bool>,
    pub last_output_actual_tokens: Option<usize>,
}

/// Bounded rank-local workload measurements used by Progress-TTL.
#[derive(Debug, Clone, Serialize)]
pub struct RankRollingDiagnostic {
    pub request_samples: usize,
    pub continuity_samples: usize,
    pub ttl_pause_samples: usize,
    pub request_window_complete: bool,
    pub continuity_window_complete: bool,
    pub avg_prompt_tokens: f64,
    pub avg_completion_tokens: f64,
    pub avg_cached_prompt_tokens: f64,
    pub avg_cached_prompt_ratio: f64,
    pub avg_context_growth_tokens: f64,
    pub avg_e2e_seconds: f64,
    pub avg_decode_seconds: Option<f64>,
    pub avg_router_queue_seconds: f64,
    pub avg_rounds_since_ttl_pause: f64,
    pub request_throughput_per_second: f64,
    pub fitted_acting_ttl_seconds: f64,
}

/// One concrete backend or internal-DP rank and its scheduling view.
#[derive(Debug, Clone, Serialize)]
pub struct RankDiagnostic {
    pub target_id: String,
    pub base_url: String,
    pub dp_rank: Option<usize>,
    pub configured_token_capacity: Option<usize>,
    pub router_estimated_used_tokens: usize,
    pub router_estimated_headroom_tokens: Option<usize>,
    pub vllm_usage_scaled_tokens: Option<usize>,
    pub observed_active_reasoning_tokens: Option<usize>,
    pub observed_active_program_tokens: Option<usize>,
    pub tracked_active_reasoning_requests: usize,
    pub observed_router_active_reasoning_programs: Option<usize>,
    pub observed_router_active_reasoning_requests: Option<usize>,
    pub active_program_token_delta_since_observation: Option<f64>,
    pub future_pause_relief_tokens: usize,
    pub active_acting_private_tokens: usize,
    pub router_minus_vllm_used_tokens: Option<i64>,
    pub router_active_programs: usize,
    pub router_active_reasoning_programs: usize,
    pub router_active_acting_programs: usize,
    pub router_paused_reasoning_programs: usize,
    pub router_paused_acting_programs: usize,
    pub router_in_flight_requests: usize,
    pub router_queued_programs: usize,
    pub router_queued_requests: usize,
    pub vllm_kv_cache_usage: Option<f64>,
    pub vllm_running_requests: Option<usize>,
    pub vllm_waiting_requests: Option<usize>,
    pub observation_age_seconds: Option<f64>,
    pub observation_fresh: bool,
    pub capacity_accounting_source: &'static str,
    pub rolling: RankRollingDiagnostic,
    pub programs: Vec<ProgramDiagnostic>,
}

/// Complete read-only diagnostic view returned by an adapter endpoint.
#[derive(Debug, Clone, Serialize)]
pub struct ProgramSchedulerDiagnostic {
    pub enabled: bool,
    pub binding_only: bool,
    pub global_queue: bool,
    pub resume_order: super::ProgramResumeOrder,
    pub cross_rank_headroom_ratio: f64,
    pub retained_requests: usize,
    pub prediction_mode: PredictionMode,
    pub return_time_profile_keys: usize,
    pub output_length_profile_keys: usize,
    /// Input-token fact mode currently active.
    pub token_count_mode: &'static str,
    /// Matching settlements required before a fingerprint is applied exactly.
    pub token_count_verification_settlements: usize,
    pub token_count_model_pools: Vec<String>,
    pub exact_text_endpoints: Vec<String>,
    /// Fingerprints currently in the bounded revoked map.
    pub revoked_token_fingerprints: usize,
    /// Fingerprints that completed their probation window.
    pub verified_token_fingerprints: usize,
    /// Model pools whose exact facts are saturated off.
    pub saturated_model_pools: Vec<String>,
    /// Pools disabled after repeated successful settlements without usage.
    pub usage_unavailable_model_pools: Vec<String>,
    /// Whether usage-observation tracking reached its bounded pool limit.
    pub usage_tracking_saturated: bool,
    pub ranks: Vec<RankDiagnostic>,
}

impl Admission {
    /// Refresh bounded-cardinality gauges only from the periodic tick path.
    pub(super) fn publish_metrics(&self, state: &ProgramSchedulerState) {
        let now = Instant::now();
        RouterMetrics::set_workflow_prediction_profile_keys(
            state.prediction_profiles.return_key_count(),
            state.prediction_profiles.output_key_count(),
        );
        let mut rank_counts = state
            .targets
            .keys()
            .map(|target_id| (target_id.as_str(), (0_usize, 0_usize)))
            .collect::<std::collections::HashMap<_, _>>();
        for program in state.runtime.iter_views() {
            if program.state == ProgramState::Active {
                if let Some(counts) = program
                    .placement
                    .and_then(|target_id| rank_counts.get_mut(target_id))
                {
                    counts.1 += 1;
                }
            } else if program.waiting_requests > 0 {
                if let Some(counts) = state
                    .decisions
                    .get(program.reference)
                    .and_then(|decision| decision.last_target.as_deref())
                    .and_then(|target_id| rank_counts.get_mut(target_id))
                {
                    counts.0 += 1;
                }
            }
        }
        for target_id in state.targets.keys() {
            let (queued, active) = rank_counts[target_id.as_str()];
            let factors = state.rank_factors.get(target_id);
            let average_impact = factors.map_or(0.0, |value| {
                super::ProgressTtlFactors::average(
                    value
                        .continuity_samples()
                        .map(|sample| sample.cache_miss_impact_seconds),
                )
            });
            RouterMetrics::set_agent_aware_rank_state(target_id, queued, active);
            RouterMetrics::set_agent_aware_capacity_observation_fresh(
                target_id,
                state
                    .observations
                    .get(target_id)
                    .is_some_and(|observation| self.observation_is_fresh(observation, now)),
            );
            RouterMetrics::set_agent_aware_adaptive_state(
                target_id,
                factors.map_or(std::time::Duration::ZERO, |value| {
                    self.policy.fitted_acting_ttl(value, average_impact)
                }),
                factors.map_or(0.0, |value| value.average_context_growth_tokens()),
                factors.map_or(0, |value| value.request_sample_count()),
                factors.map_or(0, |value| value.continuity_sample_count()),
                average_impact,
            );
        }
    }

    /// Build a stable operator snapshot without affecting scheduling state.
    pub fn diagnostics(&self) -> ProgramSchedulerDiagnostic {
        let now = Instant::now();
        let state = self.state.lock();
        let sample_limit = self.config.progress_ttl.stats_window_size;
        let mut programs_by_target =
            std::collections::HashMap::<&str, Vec<ProgramDiagnostic>>::new();
        for runtime in state.runtime.iter_views() {
            let Some(decision) = state.decisions.get(runtime.reference) else {
                continue;
            };
            let Some(target_id) = decision.last_target.as_deref() else {
                continue;
            };
            if !state.targets.contains_key(target_id) {
                continue;
            }
            let request_hints = state.runtime.front_request_hints(runtime.reference);
            programs_by_target
                .entry(target_id)
                .or_default()
                .push(ProgramDiagnostic {
                    program: runtime.reference.redacted_id(),
                    generation: runtime.reference.generation(),
                    state: match runtime.state {
                        ProgramState::Active => "active",
                        ProgramState::Paused => "paused",
                    },
                    status: match runtime.status {
                        ProgramStatus::Reasoning => "reasoning",
                        ProgramStatus::Acting => "acting",
                    },
                    expected_resume: runtime.expected_resume,
                    task_id: decision.task_id.clone(),
                    session_id: decision.session_id.clone(),
                    agent_id: decision.agent_id.clone(),
                    parent_program_id: decision.parent_program_id.clone(),
                    root_program_id: state.lineage.root_readonly(
                        runtime.reference.model_pool(),
                        runtime.reference.program_id(),
                    ),
                    blocks_parent: decision.blocks_parent,
                    agent_role: decision.agent_role.clone(),
                    spawn_reason: decision.spawn_reason.clone(),
                    workflow_profile_id: decision.workflow_profile_id.clone(),
                    profile_version: decision.profile_version.clone(),
                    step_id: decision.step_id,
                    request_id: request_hints.and_then(|hints| hints.request_id.clone()),
                    request_priority: request_hints.map_or(0, |hints| hints.priority),
                    request_deadline_seconds: request_hints
                        .and_then(|hints| hints.deadline)
                        .map(|deadline| deadline.as_secs_f64()),
                    expected_output_tokens: request_hints
                        .and_then(|hints| hints.expected_output_tokens)
                        .or(decision.output_token_reservation),
                    kv_retention_ttl_seconds: request_hints
                        .and_then(|hints| hints.kv_retention_ttl)
                        .map(|ttl| ttl.as_secs_f64()),
                    home_target: decision.home_target.clone(),
                    last_target: decision.last_target.clone(),
                    placement: runtime.placement.map(str::to_string),
                    context_tokens: decision.context.tokens(),
                    legacy_estimated_context_tokens: decision.context.tokens(),
                    context_token_source: decision.context.source().as_str(),
                    shadow_context_tokens: decision.context.shadow_tokens(),
                    context_token_fingerprint: decision
                        .context
                        .fingerprint()
                        .map(|fingerprint| fingerprint.as_hex()),
                    shared_prefix_tokens: decision.shared_prefix_tokens,
                    shared_prefix_freshness_remaining_seconds: decision
                        .shared_prefix_fresh_until
                        .map(|deadline| deadline.saturating_duration_since(now).as_secs_f64()),
                    logical_tokens: decision
                        .context
                        .tokens()
                        .saturating_add(self.config.progress_ttl.decode_buffer_tokens),
                    private_tokens: decision
                        .private_tokens(self.config.progress_ttl.decode_buffer_tokens)
                        .round() as usize,
                    in_flight_requests: runtime.in_flight_requests,
                    waiting_requests: runtime.waiting_requests,
                    segment_served_rounds: decision.segment_served_rounds,
                    rounds_since_activation: decision.rounds_since_activation,
                    rounds_since_ttl_pause: decision.rounds_since_ttl_pause,
                    pause_when_idle: decision.pause_when_idle,
                    pause_reason: decision.last_pause_reason.map(|reason| reason.as_str()),
                    acting_seconds: decision
                        .acting_since
                        .map(|started| now.saturating_duration_since(started).as_secs_f64()),
                    queued_seconds: decision
                        .queued_at
                        .map(|queued| now.saturating_duration_since(queued).as_secs_f64()),
                    ttl_remaining_seconds: decision
                        .ttl_deadline
                        .map(|deadline| deadline.saturating_duration_since(now).as_secs_f64()),
                    force_resume_remaining_seconds: decision
                        .force_resume_deadline
                        .map(|deadline| deadline.saturating_duration_since(now).as_secs_f64()),
                    force_resume_timeout_seconds: decision
                        .force_resume_timeout
                        .map(|timeout| timeout.as_secs_f64()),
                    force_resume_active_remaining_rounds: decision
                        .force_resume_active_remaining_rounds,
                    force_resume_pool_remaining_rounds: decision.force_resume_pool_remaining_rounds,
                    force_resume_request_throughput_per_second: decision
                        .force_resume_request_throughput_per_second,
                    predicted_return_probability: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.probability),
                    predicted_ttl_seconds: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.suggested_ttl_seconds),
                    return_prediction_support: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.support),
                    return_prediction_online_support: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.online_support),
                    return_prediction_backoff_level: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.backoff_level),
                    return_prediction_source: decision
                        .pending_return_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.source.as_str()),
                    last_return_actual_seconds: decision.last_return_actual_seconds,
                    predicted_output_tokens: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.tokens),
                    predicted_output_p50: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.p50),
                    predicted_output_p95: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.p95),
                    predicted_output_p99: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.p99),
                    output_prediction_support: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.support),
                    output_prediction_online_support: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.online_support),
                    output_prediction_backoff_level: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.backoff_level),
                    output_prediction_source: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.source.as_str()),
                    output_prediction_mature: decision
                        .latest_output_prediction
                        .as_ref()
                        .and_then(|pending| pending.prediction.as_ref())
                        .map(|prediction| prediction.mature),
                    last_output_actual_tokens: decision.last_output_actual_tokens,
                });
        }
        let mut ranks = Vec::with_capacity(state.targets.len());
        for (target_id, target) in &state.targets {
            let observation = state.observations.get(target_id);
            let capacity_accounting_source = self.capacity_accounting_source(observation, now);
            let mut programs = programs_by_target
                .remove(target_id.as_str())
                .unwrap_or_default();
            programs.sort_by(|left, right| left.program.cmp(&right.program));
            let counts = |state_value, status_value| {
                programs
                    .iter()
                    .filter(|program| {
                        program.state == state_value && program.status == status_value
                    })
                    .count()
            };
            let used = self.target_usage(&state, target_id, now).round().max(0.0) as usize;
            let capacity = self.config.progress_ttl.token_capacity;
            let vllm_usage_scaled_tokens = observation
                .and_then(|value| value.kv_cache_usage)
                .zip(capacity)
                .map(|(ratio, tokens)| (ratio * tokens as f64).round() as usize);
            let observed_active_reasoning_tokens = observation
                .and_then(|value| value.estimated_active_reasoning_tokens)
                .map(|tokens| tokens.round().max(0.0) as usize);
            let observed_active_program_tokens = observation
                .and_then(|value| value.estimated_active_program_tokens)
                .map(|tokens| tokens.round().max(0.0) as usize);
            let active_acting_private_tokens = programs
                .iter()
                .filter(|program| program.state == "active" && program.status == "acting")
                .map(|program| program.private_tokens)
                .sum::<usize>();
            let future_pause_relief_tokens = programs
                .iter()
                .filter(|program| {
                    program.state == "active"
                        && program.status == "reasoning"
                        && program.pause_when_idle
                })
                .map(|program| program.private_tokens)
                .sum::<usize>();
            let router_queued_programs = programs
                .iter()
                .filter(|program| program.state == "paused" && program.waiting_requests > 0)
                .count();
            let factors = state.rank_factors.get(target_id);
            let average_impact = factors.map_or(0.0, |value| {
                super::ProgressTtlFactors::average(
                    value
                        .continuity_samples()
                        .map(|sample| sample.cache_miss_impact_seconds),
                )
            });
            let rolling = RankRollingDiagnostic {
                request_samples: factors.map_or(0, |value| value.request_sample_count()),
                continuity_samples: factors.map_or(0, |value| value.continuity_sample_count()),
                ttl_pause_samples: factors.map_or(0, |value| value.ttl_pause_sample_count()),
                request_window_complete: factors
                    .is_some_and(|value| value.request_window_complete(sample_limit)),
                continuity_window_complete: factors
                    .is_some_and(|value| value.continuity_window_complete(sample_limit)),
                avg_prompt_tokens: factors.map_or(0.0, |value| value.average_prompt_tokens()),
                avg_completion_tokens: factors
                    .map_or(0.0, |value| value.average_completion_tokens()),
                avg_cached_prompt_tokens: factors
                    .map_or(0.0, |value| value.average_cached_prompt_tokens()),
                avg_cached_prompt_ratio: factors
                    .map_or(0.0, |value| value.average_cached_prompt_ratio()),
                avg_context_growth_tokens: factors
                    .map_or(0.0, |value| value.average_context_growth_tokens()),
                avg_e2e_seconds: factors.map_or(0.0, |value| value.average_e2e_seconds()),
                avg_decode_seconds: factors.and_then(|value| value.average_decode_seconds()),
                avg_router_queue_seconds: factors
                    .map_or(0.0, |value| value.average_queue_seconds()),
                avg_rounds_since_ttl_pause: factors
                    .map_or(0.0, |value| value.average_rounds_since_ttl_pause()),
                request_throughput_per_second: factors
                    .map_or(0.0, |value| value.request_throughput_per_second()),
                fitted_acting_ttl_seconds: factors.map_or(0.0, |value| {
                    self.policy
                        .fitted_acting_ttl(value, average_impact)
                        .as_secs_f64()
                }),
            };
            ranks.push(RankDiagnostic {
                target_id: target_id.clone(),
                base_url: target.base_url.clone(),
                dp_rank: target.dp_rank,
                configured_token_capacity: capacity,
                router_estimated_used_tokens: used,
                router_estimated_headroom_tokens: capacity
                    .map(|capacity| capacity.saturating_sub(used)),
                vllm_usage_scaled_tokens,
                observed_active_reasoning_tokens,
                observed_active_program_tokens,
                tracked_active_reasoning_requests: programs
                    .iter()
                    .filter(|program| program.state == "active" && program.status == "reasoning")
                    .map(|program| program.in_flight_requests)
                    .sum(),
                observed_router_active_reasoning_programs: observation
                    .map(|value| value.router_active_reasoning_programs),
                observed_router_active_reasoning_requests: observation
                    .map(|value| value.router_active_reasoning_requests),
                active_program_token_delta_since_observation: observation
                    .map(|value| value.active_program_token_delta),
                future_pause_relief_tokens,
                active_acting_private_tokens,
                router_minus_vllm_used_tokens: vllm_usage_scaled_tokens.map(|native| {
                    i64::try_from(used)
                        .unwrap_or(i64::MAX)
                        .saturating_sub(i64::try_from(native).unwrap_or(i64::MAX))
                }),
                router_active_programs: programs
                    .iter()
                    .filter(|program| program.state == "active")
                    .count(),
                router_active_reasoning_programs: counts("active", "reasoning"),
                router_active_acting_programs: counts("active", "acting"),
                router_paused_reasoning_programs: counts("paused", "reasoning"),
                router_paused_acting_programs: counts("paused", "acting"),
                router_in_flight_requests: programs
                    .iter()
                    .map(|program| program.in_flight_requests)
                    .sum(),
                router_queued_programs,
                router_queued_requests: programs
                    .iter()
                    .map(|program| program.waiting_requests)
                    .sum(),
                vllm_kv_cache_usage: observation.and_then(|value| value.kv_cache_usage),
                vllm_running_requests: observation.and_then(|value| value.running_requests),
                vllm_waiting_requests: observation.and_then(|value| value.waiting_requests),
                observation_age_seconds: observation.and_then(|value| {
                    value
                        .observed_at
                        .map(|at| now.saturating_duration_since(at).as_secs_f64())
                }),
                observation_fresh: observation
                    .is_some_and(|value| self.observation_is_fresh(value, now)),
                capacity_accounting_source: capacity_accounting_source.as_str(),
                rolling,
                programs,
            });
        }
        ProgramSchedulerDiagnostic {
            enabled: true,
            binding_only: self.config.binding_only,
            global_queue: self.config.global_queue,
            resume_order: self.config.resume_order,
            cross_rank_headroom_ratio: self.config.cross_rank_headroom_ratio,
            retained_requests: state.runtime.retained_request_count(),
            prediction_mode: self.config.prediction_profile.mode,
            return_time_profile_keys: state.prediction_profiles.return_key_count(),
            output_length_profile_keys: state.prediction_profiles.output_key_count(),
            token_count_mode: self.config.token_count_mode.as_str(),
            token_count_verification_settlements: self.config.token_count_verification_settlements,
            token_count_model_pools: self.config.token_count_model_pools.clone(),
            exact_text_endpoints: self.config.exact_text_endpoints.clone(),
            revoked_token_fingerprints: state.revoked_token_fingerprints.len(),
            verified_token_fingerprints: state
                .verified_token_fingerprints
                .values()
                .filter(|(count, _)| *count >= self.config.token_count_verification_settlements)
                .count(),
            saturated_model_pools: state
                .token_fingerprint_saturated_pools
                .iter()
                .cloned()
                .collect(),
            usage_unavailable_model_pools: state
                .token_usage_misses
                .iter()
                .filter(|(_, misses)| **misses >= super::scheduler_tokens::MAX_TOKEN_USAGE_MISSES)
                .map(|(pool, _)| pool.clone())
                .collect(),
            usage_tracking_saturated: state.token_usage_tracking_saturated,
            ranks,
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::{
        ProgramIdentity, ProgramSchedulerConfig, ProgramTarget, ProgressTtlConfig,
    };
    use crate::routers::program::ProgramScheduler;
    use serde_json::json;

    #[tokio::test]
    async fn snapshot_exposes_program_and_rank_decision_facts() {
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs":{"agentic_context":{
                "program_id":"program","task_id":null,"expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let _dispatch = scheduler
            .acquire(
                identity,
                crate::program_core::ContextTokens::estimated(123),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();

        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks.len(), 1);
        assert_eq!(snapshot.ranks[0].target_id, "rank-0");
        assert_eq!(snapshot.ranks[0].router_active_reasoning_programs, 1);
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 123);
        assert_eq!(
            snapshot.ranks[0].programs[0].legacy_estimated_context_tokens,
            123
        );
        // The serialized snapshot keeps the legacy key for compatibility.
        let serialized = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(serialized["ranks"][0]["programs"][0]["context_tokens"], 123);
        assert_eq!(
            serialized["ranks"][0]["programs"][0]["estimated_context_tokens"],
            123
        );
        assert_eq!(
            snapshot.ranks[0].programs[0].context_token_source,
            "estimated"
        );
        assert!(snapshot.ranks[0].programs[0].expected_resume);
        assert!(!snapshot.ranks[0].observation_fresh);
        assert_eq!(
            snapshot.ranks[0].capacity_accounting_source,
            "router_ledger_missing_observation"
        );
    }

    #[test]
    fn snapshot_identifies_fresh_backend_capacity_accounting() {
        let mut config = ProgramSchedulerConfig::default();
        config.progress_ttl.token_capacity = Some(1_000);
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        let epoch = scheduler.begin_observation(std::slice::from_ref(&target));
        scheduler.apply_observations(
            epoch,
            [super::super::BackendObservation {
                target_id: target.id.clone(),
                base_url: target.base_url.clone(),
                dp_rank: target.dp_rank,
                kv_cache_usage: Some(0.25),
                running_requests: Some(1),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );

        let snapshot = scheduler.diagnostics();
        assert!(snapshot.ranks[0].observation_fresh);
        assert_eq!(
            snapshot.ranks[0].capacity_accounting_source,
            "backend_observation"
        );
    }

    #[test]
    fn snapshot_identifies_stale_backend_capacity_fallback() {
        let config = ProgramSchedulerConfig {
            metrics_interval: std::time::Duration::from_secs(1),
            progress_ttl: ProgressTtlConfig {
                token_capacity: Some(1_000),
                ..ProgressTtlConfig::default()
            },
            ..ProgramSchedulerConfig::default()
        };
        let scheduler = ProgramScheduler::new(config);
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: Some(0),
        };
        scheduler.sync_targets("model", std::slice::from_ref(&target));
        {
            let mut state = scheduler.test_ledger().state.lock();
            let observation = state.observations.get_mut(&target.id).unwrap();
            observation.observed_at = Some(Instant::now() - std::time::Duration::from_secs(4));
            observation.estimated_active_program_tokens = Some(250.0);
        }

        let snapshot = scheduler.diagnostics();
        assert!(!snapshot.ranks[0].observation_fresh);
        assert_eq!(
            snapshot.ranks[0].capacity_accounting_source,
            "router_ledger_stale_observation"
        );
    }

    fn probe_identity(program: &str, ttl_seconds: Option<f64>) -> ProgramIdentity {
        let mut context = json!({
            "program_id": program,
            "task_id": null,
            "expected_resume": true
        });
        if let Some(ttl_seconds) = ttl_seconds {
            context["kv_retention_ttl_seconds"] = json!(ttl_seconds);
        }
        ProgramIdentity::from_request(
            None,
            Some(&json!({"vllm_xargs": {"agentic_context": context}})),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn probe_rank() -> ProgramTarget {
        ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://rank-0".into(),
            dp_rank: Some(0),
        }
    }

    fn probe_usage(
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prompt_tokens: usize,
    ) -> crate::program_core::ProgramUsageObservation {
        crate::program_core::ProgramUsageObservation {
            prompt_tokens: Some(prompt_tokens),
            completion_tokens: Some(completion_tokens),
            cached_prompt_tokens: Some(cached_prompt_tokens),
        }
    }

    fn admission_queue_seconds(dispatch: &crate::program_core::ProgramDispatch) -> f64 {
        dispatch
            .dispatched_at()
            .saturating_duration_since(dispatch.request_arrived_at())
            .as_secs_f64()
    }

    fn probe_programs(snapshot: &ProgramSchedulerDiagnostic) -> Vec<&ProgramDiagnostic> {
        snapshot
            .ranks
            .iter()
            .flat_map(|rank| rank.programs.iter())
            .collect()
    }

    async fn wait_for_waiting(scheduler: &ProgramScheduler, waiting: usize) {
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while scheduler
                .test_ledger()
                .state
                .lock()
                .runtime
                .iter_views()
                .map(|program| program.waiting_requests)
                .sum::<usize>()
                != waiting
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed out waiting for RequestPool depth");
    }

    /// Scheduler-only multi-turn probe for the program-scheduling snapshot gap.
    ///
    /// Durations are router admission delays plus injected sleeps. They are not
    /// GPU job times, and the cached-token figure is usage supplied by this
    /// test rather than an engine KV event.
    #[tokio::test]
    async fn multi_turn_tool_wait_drops_queue_cause_from_snapshot() {
        use std::sync::Arc;
        use std::time::Duration;

        const TTL_SECONDS: f64 = 0.12;
        const PAST_TTL: Duration = Duration::from_millis(150);
        const WORKER_HOLD: Duration = Duration::from_millis(80);
        const RECEIPT_FIELDS: &[&str] = &[
            "candidates",
            "rejection_reasons",
            "route_receipt",
            "critical_path",
            "tool_wait_seconds",
            "migration_count",
        ];

        for binding_only in [true, false] {
            let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig {
                binding_only,
                max_active_programs_per_target: 1,
                global_queue: false,
                metrics_interval: Duration::from_millis(20),
                queue_timeout: Duration::from_secs(2),
                ..ProgramSchedulerConfig::default()
            }));
            let target = probe_rank();
            let job_started = Instant::now();
            let mut decision_seconds = 0.0;

            let started = Instant::now();
            let turn1 = scheduler
                .acquire(
                    probe_identity("agent", Some(TTL_SECONDS)),
                    100,
                    std::slice::from_ref(&target),
                    None,
                )
                .await
                .unwrap();
            decision_seconds += started.elapsed().as_secs_f64();

            let competitor_scheduler = Arc::clone(&scheduler);
            let competitor_target = target.clone();
            let mut competitor_task = Some(tokio::spawn(async move {
                let started = Instant::now();
                let dispatch = competitor_scheduler
                    .acquire(
                        probe_identity("other", None),
                        80,
                        &[competitor_target],
                        None,
                    )
                    .await
                    .unwrap();
                (dispatch, started.elapsed().as_secs_f64())
            }));
            // Binding-only admits the other program during the in-flight turn.
            // Admission keeps that program queued until the acting TTL expires.
            let admitted_during_llm = if binding_only {
                Some(
                    tokio::time::timeout(Duration::from_secs(2), competitor_task.take().unwrap())
                        .await
                        .unwrap()
                        .unwrap(),
                )
            } else {
                wait_for_waiting(&scheduler, 1).await;
                None
            };

            let during_llm = scheduler.diagnostics();
            let started = Instant::now();
            scheduler.complete(&turn1, true, false, probe_usage(100, 8, 40), Some(0.01));
            decision_seconds += started.elapsed().as_secs_f64();
            let during_tool_wait = scheduler.diagnostics();

            if !binding_only {
                tokio::time::sleep(PAST_TTL).await;
                scheduler.tick();
            }
            let (competitor, competitor_acquire_seconds) =
                if let Some(admitted) = admitted_during_llm {
                    admitted
                } else {
                    tokio::time::timeout(Duration::from_secs(2), competitor_task.take().unwrap())
                        .await
                        .unwrap()
                        .unwrap()
                };
            let after_admit = scheduler.diagnostics();

            let turn2_scheduler = Arc::clone(&scheduler);
            let turn2_target = target.clone();
            let turn2_job_started = job_started;
            let turn2_task = tokio::spawn(async move {
                let started = Instant::now();
                let dispatch = turn2_scheduler
                    .acquire(probe_identity("agent", None), 140, &[turn2_target], None)
                    .await
                    .unwrap();
                (
                    dispatch,
                    started.elapsed().as_secs_f64(),
                    turn2_job_started.elapsed().as_secs_f64(),
                )
            });
            if !binding_only {
                wait_for_waiting(&scheduler, 1).await;
            }
            let during_turn2 = scheduler.diagnostics();
            tokio::time::sleep(WORKER_HOLD).await;
            let started = Instant::now();
            scheduler.complete(&competitor, true, true, probe_usage(80, 4, 0), Some(0.01));
            decision_seconds += started.elapsed().as_secs_f64();
            let (turn2, turn2_acquire_seconds, agent_span_seconds) =
                tokio::time::timeout(Duration::from_secs(2), turn2_task)
                    .await
                    .unwrap()
                    .unwrap();
            let after_turn2_dispatch = scheduler.diagnostics();
            let started = Instant::now();
            scheduler.complete(&turn2, true, true, probe_usage(140, 8, 40), Some(0.01));
            decision_seconds += started.elapsed().as_secs_f64();
            let finished = scheduler.diagnostics();

            let competitor_queue_seconds = admission_queue_seconds(&competitor);
            let turn2_queue_seconds = admission_queue_seconds(&turn2);
            let turn2_id = turn2.redacted_program_id();
            let agent_id = probe_programs(&during_llm)
                .iter()
                .find(|program| program.context_tokens == 100)
                .map(|program| program.program.clone())
                .expect("agent diagnostic");
            let queued_during_tool_wait = probe_programs(&during_tool_wait)
                .iter()
                .find(|program| program.program != agent_id && program.waiting_requests > 0)
                .map(|program| program.queued_seconds);
            let queued_after_admit = probe_programs(&after_admit)
                .iter()
                .find(|program| program.program != agent_id)
                .map(|program| program.queued_seconds);
            let non_home_placement_samples = [
                &during_llm,
                &during_tool_wait,
                &after_admit,
                &during_turn2,
                &after_turn2_dispatch,
                &finished,
            ]
            .into_iter()
            .flat_map(probe_programs)
            .filter(|program| {
                program.placement.is_some()
                    && program.home_target.is_some()
                    && program.placement != program.home_target
            })
            .count();
            let tool_wait_json = serde_json::to_value(&during_tool_wait).unwrap();
            let absent_receipt_fields: Vec<_> = RECEIPT_FIELDS
                .iter()
                .copied()
                .filter(|field| {
                    tool_wait_json.get(field).is_none()
                        && tool_wait_json["ranks"][0].get(field).is_none()
                        && tool_wait_json["ranks"][0]["programs"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .all(|program| program.get(field).is_none())
                })
                .collect();

            let tool_wait_programs = probe_programs(&during_tool_wait);
            let agent_after_turn1 = tool_wait_programs
                .iter()
                .find(|program| program.program == agent_id)
                .unwrap();
            assert_eq!(agent_after_turn1.shared_prefix_tokens, 40);
            assert_eq!(agent_after_turn1.context_token_source, "estimated");
            assert!(!during_tool_wait.ranks[0].observation_fresh);
            assert_eq!(
                during_tool_wait.ranks[0].capacity_accounting_source,
                "router_ledger_missing_observation"
            );
            assert!(during_tool_wait.ranks[0].vllm_kv_cache_usage.is_none());
            assert!(tool_wait_json["ranks"][0]["vllm_kv_cache_usage"].is_null());
            assert_eq!(non_home_placement_samples, 0);
            assert_eq!(during_tool_wait.ranks[0].target_id, "rank-0");
            let dispatched_turn2 = probe_programs(&after_turn2_dispatch)
                .into_iter()
                .find(|program| program.program == turn2_id)
                .expect("turn 2 row before completion");
            assert_eq!(dispatched_turn2.status, "reasoning");
            assert!(dispatched_turn2.queued_seconds.is_none());

            if binding_only {
                assert!(queued_during_tool_wait.is_none());
            } else {
                assert_eq!(agent_after_turn1.state, "active");
                assert_eq!(agent_after_turn1.status, "acting");
                assert!(agent_after_turn1.ttl_remaining_seconds.is_some());
                assert!(queued_during_tool_wait.unwrap().is_some());
                assert!(queued_after_admit.unwrap().is_none());
                let turn2_programs = probe_programs(&during_turn2);
                let turn2_agent = turn2_programs
                    .iter()
                    .find(|program| program.program == agent_id)
                    .unwrap();
                assert!(turn2_agent.waiting_requests > 0);
                assert!(turn2_agent.queued_seconds.is_some());
            }

            let report = format!(
                "agent-serving-probe mode={} agent_span_s={:.4} competitor_queue_s={:.4} competitor_acquire_s={:.4} turn2_queue_s={:.4} turn2_acquire_s={:.4} decision_s={:.4} injected_tool_ttl_s={TTL_SECONDS:.2} injected_past_ttl_s={:.3} injected_worker_hold_s={:.3} shared_prefix_tokens=40 kv_cache_usage=none observation_fresh=false accounting=router_ledger_missing_observation non_home_placement_samples={non_home_placement_samples} absent_receipt_fields={} queued_seconds_during_tool_wait={queued_during_tool_wait:?} queued_seconds_after_admit={queued_after_admit:?} avg_router_queue_s={:.4}",
                if binding_only {
                    "binding_only"
                } else {
                    "program_admission"
                },
                agent_span_seconds,
                competitor_queue_seconds,
                competitor_acquire_seconds,
                turn2_queue_seconds,
                turn2_acquire_seconds,
                decision_seconds,
                PAST_TTL.as_secs_f64(),
                WORKER_HOLD.as_secs_f64(),
                absent_receipt_fields.join(","),
                finished.ranks[0].rolling.avg_router_queue_seconds,
            );
            eprintln!("{report}");
        }
    }
}
