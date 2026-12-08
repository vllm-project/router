use super::{Eligibility, Loads, PdRequestContext, Stage, StageDecision};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use std::cmp::Reverse;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

struct Candidate {
    index: usize,
    requests: usize,
    backlog: u64,
    missing: u64,
    affinity: u64,
}

fn choose(candidates: &[Candidate], unpriced_slack: Option<usize>, recompute_weight: u32) -> Option<&Candidate> {
    let Some(slack) = unpriced_slack else {
        // Recomputing a miss consumes P service and adds the same work to the
        // next requests' backlog. Never mix missing-token and request units.
        return candidates.iter().min_by_key(|c| {
            let work = c.backlog.saturating_add(c.missing.saturating_mul(u64::from(recompute_weight)));
            (work, c.requests, Reverse(c.affinity))
        });
    };
    let least = candidates.iter().map(|c| c.requests).min()?;
    candidates.iter()
        .filter(|c| c.requests <= least.saturating_add(slack))
        .max_by_key(|c| c.affinity)
}

pub(crate) fn select_local_program_prefill(
    loads: &Loads,
    workers: &[Arc<dyn Worker>],
    context: &PdRequestContext<'_>,
    key: (&str, &str),
    unpriced_slack: Option<usize>,
    recompute_weight: u32,
) -> Option<StageDecision> {
    let priced = unpriced_slack.is_none();
    let (endpoints, indices) = Eligibility::new(loads, context).pool(Stage::Prefill, workers);
    let mut candidates = Vec::with_capacity(indices.len());
    for i in indices {
        let load = loads.get(&(Stage::Prefill, endpoints[i].clone())).copied().unwrap_or_default();
        let missing = if priced {
            // A partially observed pool keeps the regular KV policy's fallback.
            let work = context.prefill_work(workers[i].url())?;
            if !work.placement_verified || load.unknown_prefill_requests > 0 || load.unknown_queued_prefills > 0 {
                return None;
            }
            work.device_miss_tokens
        } else {
            0
        };
        let mut hash = DefaultHasher::new();
        (key, &endpoints[i]).hash(&mut hash);
        candidates.push(Candidate {
            index: i,
            requests: load.occupancy(Stage::Prefill),
            backlog: load.active_prefill_tokens.saturating_add(load.queued_prefill_tokens),
            missing,
            affinity: hash.finish(),
        });
    }
    let c = choose(&candidates, unpriced_slack, recompute_weight)?;
    RouterMetrics::record_prefix_routing_decision("program", "prefill_locality",
        if priced { "verified_work" } else { "bounded_affinity" });
    Some(StageDecision {
        worker_index: c.index, endpoint: endpoints[c.index].clone(),
        new_prefill_tokens: priced.then_some(c.missing), credited_prefix_tokens: None, score: None,
        fallback_reason: None, affinity_outcome: None, affinity: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_locality_spills_busy_home_and_prices_recomputation() {
        let mut ranks = [
            Candidate { index: 0, requests: 4, backlog: 1000, missing: 0, affinity: 9 },
            Candidate { index: 1, requests: 0, backlog: 0, missing: 750, affinity: 1 },
        ];
        assert_eq!(choose(&ranks, Some(4), 2).unwrap().index, 0);
        ranks[0].requests = 5;
        assert_eq!(choose(&ranks, Some(4), 2).unwrap().index, 1);
        assert_eq!(choose(&ranks, Some(16), 2).unwrap().index, 0);
        ranks[0].requests = 17;
        assert_eq!(choose(&ranks, Some(16), 2).unwrap().index, 1);
        assert_eq!(choose(&ranks, None, 2).unwrap().index, 0);
        ranks[0].backlog = 2000;
        assert_eq!(choose(&ranks, None, 2).unwrap().index, 1);
        assert_eq!(choose(&ranks, None, 4).unwrap().index, 0);
        ranks[0].backlog = 4_000;
        assert_eq!(choose(&ranks, None, 4).unwrap().index, 1);
    }
}
