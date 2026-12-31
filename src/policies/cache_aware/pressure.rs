//! Capacity observations used when evaluating a cache-aware placement.
use crate::config::{PressureMode, PressureStage, StagePressureConfig};
use crate::core::Worker;
use crate::engine_pressure::{InvalidReason, StageSnapshot};
use std::sync::Arc;
use std::time::Instant;
use tracing::debug;

/// Read-only view of engine observations. Selection never performs network I/O.
pub(crate) trait PressureReader: Send + Sync {
    fn config(&self, stage: PressureStage) -> &StagePressureConfig;
    fn snapshot(
        &self,
        stage: PressureStage,
        workers: &[Arc<dyn Worker>],
        eligible: &[usize],
        now: Instant,
    ) -> Result<StageSnapshot, InvalidReason>;
}

pub(crate) struct PressureObservation {
    pub(crate) stage: &'static str,
    pub(crate) mode: PressureMode,
    pub(crate) reason: &'static str,
    pub(crate) baseline_worker: String,
    pub(crate) proposed_worker: Option<String>,
}

impl PressureObservation {
    pub(crate) fn publish(self) {
        if tracing::enabled!(target: "pd_queue_probe", tracing::Level::DEBUG) {
            let selected = if self.reason == "override" {
                self.proposed_worker
                    .as_deref()
                    .unwrap_or(&self.baseline_worker)
            } else {
                &self.baseline_worker
            };
            debug!(target: "pd_queue_probe",
                stage = self.stage, mode = self.mode.as_str(), reason = self.reason,
                baseline = self.baseline_worker, proposed = self.proposed_worker.as_deref(),
                selected, "committed placement");
        }
        metrics::counter!(
            "vllm_router_pd_pressure_decisions_total",
            "stage" => self.stage,
            "mode" => self.mode.as_str(),
            "reason" => self.reason,
        )
        .increment(1);
        if self.mode == PressureMode::On && self.reason == "override" {
            metrics::counter!("vllm_router_pd_pressure_overrides_total", "stage" => self.stage)
                .increment(1);
        }
        debug!(
            stage = self.stage,
            mode = self.mode.as_str(),
            reason = self.reason,
            baseline = self.baseline_worker,
            proposed = self.proposed_worker,
            "P/D pressure decision committed"
        );
    }
}

// snapshot() returns one sample per projected worker, in the original supplied
// order. 'eligible' contains indices in that projection, including for DP ranks.
#[derive(Clone, Copy)]
pub(crate) struct DecodeFitRequest {
    pub(crate) prompt_tokens: Option<usize>,
    pub(crate) single_sequence: bool,
}

pub(crate) fn pressure_candidates(
    config: &StagePressureConfig,
    snapshot: &StageSnapshot,
    picked: usize,
    eligible: &[usize],
    request: DecodeFitRequest,
    local_state: impl Fn(usize) -> Option<(usize, Option<Instant>)>,
) -> Result<Vec<usize>, &'static str> {
    let baseline = snapshot.samples.get(picked).ok_or("missing_sample")?;
    if !config.queue_routing {
        if baseline.usage < config.high {
            return Err("baseline_below_high");
        }
        let low: Vec<_> = eligible
            .iter()
            .copied()
            .filter(|&i| {
                snapshot
                    .samples
                    .get(i)
                    .is_some_and(|s| s.usage <= config.low)
            })
            .collect();
        return if low.is_empty() {
            Err("no_low_pressure_candidate")
        } else {
            Ok(low)
        };
    }
    if let Some(layout) = &config.decode_fit {
        if !request.single_sequence {
            return Err("unsupported_sequence_count");
        }
        // Use the full prompt plus one Decode token, without guessing prefix hits.
        let need = layout
            .required_blocks(request.prompt_tokens)
            .ok_or("unknown_prompt_size")?;
        let original = baseline.queue.map_err(|e| e.as_str())?;
        let (local_original, original_dispatch) =
            local_state(picked).ok_or("missing_local_load")?;
        let local_original = u64::try_from(local_original).map_err(|_| "invalid_local_load")?;
        let original_sample_is_fresh =
            original_dispatch.is_none_or(|dispatched| baseline.scrape_started_at > dispatched);
        if original_sample_is_fresh
            && original.capacity_waiting == 0
            && layout.can_fit(need, baseline.usage, original.running.max(local_original))
        {
            return Err("original_fits");
        }
        let mut peers = Vec::new();
        for &i in eligible {
            let sample = snapshot.samples.get(i).ok_or("missing_sample")?;
            let q = sample.queue.map_err(|e| e.as_str())?;
            let Some((local, dispatch)) = local_state(i) else {
                continue;
            };
            // Require a clear queue, a current local count, and an observation
            // that started after the endpoint's latest local Decode dispatch.
            if i != picked
                && dispatch.is_none_or(|dispatched| sample.scrape_started_at > dispatched)
                && layout.peer_can_admit(need, sample.usage, q.running, q.waiting, Some(local))
            {
                peers.push(i);
            }
        }
        return if peers.is_empty() {
            Err("no_fitting_peer")
        } else {
            Ok(peers)
        };
    }
    if baseline.queue.map_err(|e| e.as_str())?.capacity_waiting == 0 {
        return Err("no_capacity_wait");
    }
    let mut idle = Vec::new();
    for &i in eligible {
        let sample = snapshot.samples.get(i).ok_or("missing_sample")?;
        let peer = sample.queue.map_err(|e| e.as_str())?;
        if i != picked
            && peer.running == 0
            && peer.waiting == 0
            && local_state(i).is_some_and(|(load, dispatch)| {
                load == 0 && dispatch.is_none_or(|at| sample.scrape_started_at > at)
            })
        {
            idle.push(i);
        }
    }
    if idle.is_empty() {
        Err("no_idle_peer")
    } else {
        Ok(idle)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
