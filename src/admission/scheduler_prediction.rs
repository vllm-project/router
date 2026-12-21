//! Observe the previous turn before updating arrival metadata, then freeze
//! prediction keys for the new request. Neither step changes placement.
use super::prediction_profile::ReturnTimeKey;
use super::scheduler::Admission;
use super::scheduler_state::ProgramSchedulerState;
use super::{output_length, ContinuitySample, ProgramIdentity, ProgramRef};
use crate::config::types::PredictionMode;
use crate::metrics::RouterMetrics;
use std::time::Instant;
use tracing::debug;

impl Admission {
    pub(super) fn observe_return(
        &self,
        state: &mut ProgramSchedulerState,
        reference: &ProgramRef,
        arrived_at: Instant,
    ) {
        let Some(decision) = state.runtime.decision_mut(reference) else {
            return;
        };
        let Some(finished_at) = decision.last_request_finished_at else {
            return;
        };
        let sample = ContinuitySample {
            interval_seconds: arrived_at
                .saturating_duration_since(finished_at)
                .as_secs_f64(),
            cache_miss_impact_seconds: decision.last_cache_miss_impact_seconds,
        };
        let target_id = decision.last_target.as_deref();
        let pending_prediction = decision.pending_return_prediction.take();
        decision.last_return_actual_seconds = Some(sample.interval_seconds);
        if let Some(target_id) = target_id {
            let factors = state.rank_factors.entry(target_id.to_string()).or_default();
            debug!(
                event = "continuity_sample",
                program = %reference.redacted_id(),
                target = %target_id,
                interval_seconds = sample.interval_seconds,
                previous_cache_miss_impact_seconds = sample.cache_miss_impact_seconds,
                window_samples_before = factors.continuity_sample_count(),
                window_complete_before = factors.continuity_window_complete(
                    self.config.progress_ttl.stats_window_size
                ),
                "Program scheduling diagnostic"
            );
            RouterMetrics::record_agent_aware_request_interval(target_id, sample.interval_seconds);
            factors.push_continuity(sample, self.config.progress_ttl.stats_window_size);
        }
        if self.config.prediction_profile.mode != PredictionMode::Off {
            if let Some(pending) = pending_prediction {
                if let Some(target_id) = target_id {
                    RouterMetrics::record_workflow_return_observation(
                        target_id,
                        sample.interval_seconds,
                        pending
                            .prediction
                            .as_ref()
                            .map(|prediction| prediction.probability),
                        self.config.prediction_profile.return_time_horizon_seconds,
                    );
                }
                state
                    .prediction_profiles
                    .observe_return(&pending.keys, sample.interval_seconds);
                debug!(
                    event = "return_time_observed",
                    program = %reference.redacted_id(),
                    actual_seconds = sample.interval_seconds,
                    predicted_probability = pending
                        .prediction
                        .as_ref()
                        .map(|prediction| prediction.probability),
                    predicted_ttl_seconds = pending
                        .prediction
                        .as_ref()
                        .map(|prediction| prediction.suggested_ttl_seconds),
                    "Workflow prediction shadow observation"
                );
            }
        }
    }

    pub(super) fn predict_turn(
        &self,
        state: &mut ProgramSchedulerState,
        identity: &ProgramIdentity,
        reference: &ProgramRef,
    ) -> (
        Option<output_length::PendingOutputPrediction>,
        Vec<ReturnTimeKey>,
    ) {
        let profile = &self.config.prediction_profile;
        if profile.mode == PredictionMode::Off {
            return (None, Vec::new());
        }
        let return_keys = super::return_time::keys_for_turn(
            &state.runtime.scheduled(reference).latest,
            identity.model_pool(),
            profile,
        );
        let keys = output_length::keys_for_request(identity);
        let prediction = state.prediction_profiles.predict_output(
            &keys,
            profile.output_length_quantile,
            profile.output_length_min_support,
            profile.output_length_tail_samples,
            profile.prior_weight,
            profile.stability_window_size,
            profile.stability_tolerance,
        );
        debug!(
            event = "output_length_prediction",
            program = %reference.redacted_id(),
            predicted_tokens = prediction.as_ref().map(|value| value.tokens),
            support = prediction.as_ref().map(|value| value.support),
            mature = prediction.as_ref().is_some_and(|value| value.mature),
            backoff_level = prediction.as_ref().map(|value| value.backoff_level),
            source = prediction
                .as_ref()
                .map(|value| value.source.as_str())
                .unwrap_or("none"),
            "Workflow prediction shadow result"
        );
        if let (Some(target_id), Some(prediction)) = (
            state
                .runtime
                .decision(reference)
                .and_then(|decision| decision.last_target.as_deref()),
            prediction.as_ref(),
        ) {
            RouterMetrics::record_workflow_output_prediction(
                target_id,
                prediction.source.as_str(),
                prediction.tokens,
                prediction.support,
                prediction.mature,
                prediction.backoff_level,
            );
        }
        let pending = output_length::PendingOutputPrediction { keys, prediction };
        if let Some(decision) = state.runtime.decision_mut(reference) {
            decision.latest_output_prediction = Some(pending.clone());
        }

        (Some(pending), return_keys)
    }
}
