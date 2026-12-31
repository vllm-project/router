//! P/D uses the same history store as Regular but owns its prices, load
//! snapshot and admission. A hint can refine the pick, never the charge.
use super::{
    kv_aware_policy, prefer, CompletionHistoryRequest, HistoryHit, HistoryObservation,
    KvAwarePolicy, LoadBalancingPolicy, PREFIX_TOKENS,
};
use crate::core::{ConnectionMode, Worker, WorkerType};
use crate::policies::pd::{PdPrefillInput, StageLoad};
use crate::policies::{PdWorkPrices, ValidatedWorkPrices};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

pub(in crate::policies::kv_aware) struct PrefillHint {
    registration_id: u64,
    prefix_len: usize,
    min_blocks: usize,
    hit: Option<HistoryHit>,
}

impl KvAwarePolicy {
    pub(crate) fn capture_prefill_history(
        &self,
        workers: &[Arc<dyn Worker>],
        model: &str,
    ) -> Option<CompletionHistoryRequest> {
        (self.params.router_temperature == 0.0).then(|| {
            self.capture_registrations(workers, model, |worker| {
                matches!(worker.worker_type(), WorkerType::Prefill { .. })
                    && worker.connection_mode() == ConnectionMode::Http
                    && worker.dp_size().is_none_or(|size| size == 1)
            })
        })
    }
}

impl PdWorkPrices {
    /// Run once before admission. Capture and pricing must see the same P
    /// registration, including when a worker was replaced during rendering.
    pub(crate) fn attach_prefill_history(
        &mut self,
        policy: &dyn LoadBalancingPolicy,
        capture: &CompletionHistoryRequest,
        workers: &[Arc<dyn Worker>],
        prepared: &HashMap<String, PdPrefillInput>,
    ) {
        let Some(policy) = kv_aware_policy(policy) else {
            return;
        };
        self.prefill_history = true;
        let now = Instant::now();
        for worker in workers {
            let Some(price) = self.workers.get_mut(worker.url()) else {
                continue;
            };
            let Some(input) = prepared.get(worker.base_url()) else {
                continue;
            };
            let Some([ids]) = input.prompts.as_deref() else {
                continue;
            };
            if !price.identity_verified || input.image.is_some() || ids.is_empty() {
                continue;
            }
            let Some(binding) = policy.targets.get(worker.url()) else {
                continue;
            };
            let Some(registration_id) = capture.registration_id(worker.as_ref(), &binding) else {
                continue;
            };
            let block = binding.block_size as usize;
            if block == 0 {
                continue;
            }
            let prefix_len = ids.len().min(PREFIX_TOKENS) / block * block;
            let hit = policy.completion_history.get().and_then(|store| {
                store.match_prefix(registration_id, &ids[..prefix_len], binding.block_size, now)
            });
            price.history = Some(Box::new(PrefillHint {
                registration_id,
                prefix_len,
                min_blocks: ids.len().div_ceil(block),
                hit,
            }));
        }
    }

    /// Allocate only for the selected P, outside admission.
    pub(crate) fn prefill_observation(
        &self,
        worker: &dyn Worker,
        ids: &[u32],
    ) -> Option<(HistoryObservation, usize)> {
        let price = self.workers.get(worker.url())?;
        let hint = price.history.as_ref()?;
        (hint.prefix_len > 0 && price.input_tokens == ids.len() as u64).then(|| {
            (
                HistoryObservation::new(hint.registration_id, &ids[..hint.prefix_len]),
                hint.min_blocks,
            )
        })
    }
}

impl ValidatedWorkPrices<'_> {
    /// Validate all eligible workers, not only those tied with the ordinary
    /// pick. The pricing guards remain held until the ledger commit.
    pub(crate) fn refine_prefill_tie<'w>(
        &self,
        policy: &dyn LoadBalancingPolicy,
        ordinary: usize,
        candidates: impl Iterator<Item = &'w dyn Worker> + Clone,
        costs: &[f64],
        occupancy: &[usize],
        loads: &[StageLoad],
    ) -> (usize, &'static str) {
        let policy = kv_aware_policy(policy);
        let credit = candidates.clone().map(|worker| {
            let candidate = self.candidates.get(worker.url())?;
            if candidate.price.positive_credit {
                return Some(true);
            }
            let hint = candidate.price.history.as_ref()?;
            let binding = policy?.targets.try_get(worker.url()).try_unwrap()?;
            (candidate.history_ready
                && binding.history.as_ref()?.id == hint.registration_id
                && binding.is_history_worker(worker))
            .then_some(false)
        });
        let now = Instant::now();
        let ties = candidates.enumerate().filter_map(|(i, worker)| {
            // Use the ordinary picker's exact sample. Do not query a worker or
            // derive the effective cost from the prompt a second time.
            if costs[i] != costs[ordinary]
                || occupancy[i] != occupancy[ordinary]
                || loads[i].tokens? > loads[ordinary].tokens?
            {
                return None;
            }
            let hint = self.candidates.get(worker.url())?.price.history.as_ref()?;
            Some((i, hint.hit.as_ref().map_or(0, |hit| hit.len_at(now))))
        });
        prefer(ordinary, credit, ties)
    }
}
