//! First-turn D placement and independent per-turn P pricing.
//! One unknown cost or backlog makes the whole KV pool compare requests.
use super::{select_prefill, with_sampled_load, PdEndpoint, PdReadLoad, Stage, StageLoad};
use crate::core::Worker;
use crate::policies::{
    cache_aware_policy, kv_aware_ops, LoadBalancingPolicy, PreparedCacheSelection, RequestHeaders,
    ValidatedWorkPrices,
};
use crate::program_scheduling::ProgramBindingCandidate;
use std::sync::Arc;

/// A recommendation is speculative. It cannot advance the native Decode
/// cursor or book execution load. An unpriced rank makes the entire pool
/// compare request counts instead of mixing counts and token quantities.
pub(crate) fn recommend_program_decode(
    eligible: &[(&ProgramBindingCandidate, Arc<dyn Worker>)],
    prices: Option<&std::collections::HashMap<String, u64>>,
    requests: impl FnOnce() -> Vec<usize>,
) -> Option<String> {
    if let [(rank, _)] = eligible {
        return Some(rank.target_id.clone());
    }
    let complete = prices.filter(|prices| {
        eligible
            .iter()
            .all(|(_, worker)| prices.contains_key(worker.url()))
    });
    let (rank, _) = if let Some(prices) = complete {
        eligible.iter().min_by_key(|(rank, worker)| {
            let marginal = prices[worker.url()];
            (
                (rank.accounted_tokens as u64).saturating_add(marginal),
                marginal,
            )
        })?
    } else {
        eligible
            .iter()
            .zip(requests())
            .min_by_key(|((rank, _), n)| rank.accounted_programs.max(*n))?
            .0
    };
    Some(rank.target_id.clone())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgramPick {
    pub index: usize,
    pub missing_tokens: Option<u64>,
    pub context_tokens: Option<u64>,
}

/// All values are prepared outside the ledger lock. The borrowed prices are
/// validated at the commit point, with the source guards still held.
pub(crate) struct ProgramPrefillInput<'a> {
    pub workers: &'a [Arc<dyn Worker>],
    pub request_text: Option<&'a str>,
    pub headers: Option<&'a RequestHeaders>,
    pub cache: Option<&'a PreparedCacheSelection>,
    pub prompt_lengths: &'a [Option<u64>],
    pub recompute_weight: u32,
}

impl ProgramPrefillInput<'_> {
    pub(crate) fn select(
        &self,
        policy: &dyn LoadBalancingPolicy,
        loads: &impl PdReadLoad,
        prices: Option<&ValidatedWorkPrices<'_>>,
    ) -> Option<ProgramPick> {
        if self.workers.is_empty() || self.workers.len() != self.prompt_lengths.len() {
            return None;
        }
        let samples: Vec<_> = self
            .workers
            .iter()
            .map(|worker| loads.sample(Stage::Prefill, &PdEndpoint::for_worker(worker.as_ref())))
            .collect();
        let requests: Vec<_> = samples.iter().map(|sample| sample.requests).collect();
        if let Some(kv) = kv_aware_ops(policy) {
            let work: Vec<_> = self
                .workers
                .iter()
                .map(|worker| prices?.verified_prefill_tokens(worker.url()))
                .collect();
            let costs = token_costs(&samples, &work, self.recompute_weight);
            // KV placement for a bound Program never consults Decode affinity.
            let priced = costs
                .as_ref()
                .and_then(|scores| kv.pick_prefill(scores, &requests));
            let index = priced.or_else(|| {
                let loads: Vec<_> = requests.iter().copied().enumerate().collect();
                crate::policies::least_by_load(&loads)
            })?;
            crate::metrics::RouterMetrics::record_prefix_routing_decision(
                "kv_aware",
                "prefill",
                if priced.is_some() {
                    "prefix_cost"
                } else {
                    "load_fallback"
                },
            );
            return Some(ProgramPick {
                index,
                missing_tokens: work[index],
                context_tokens: self.prompt_lengths[index],
            });
        }
        let index = if let (Some(cache), Some(prepared)) = (cache_aware_policy(policy), self.cache)
        {
            let projected: Vec<_> = self
                .workers
                .iter()
                .zip(&requests)
                .map(|(worker, &load)| with_sampled_load(worker.clone(), load, false))
                .collect();
            cache.select_prepared(&projected, Some(prepared), "prefill", false)?
        } else {
            select_prefill(
                policy,
                self.workers,
                &requests,
                self.request_text,
                self.headers,
            )?
            .0
        };
        let context_tokens = *self.prompt_lengths.get(index)?;
        Some(ProgramPick {
            index,
            missing_tokens: context_tokens,
            context_tokens,
        })
    }
}

fn token_costs(samples: &[StageLoad], missing: &[Option<u64>], weight: u32) -> Option<Vec<f64>> {
    samples
        .iter()
        .zip(missing)
        .map(|(load, &work)| {
            let weighted = work?.saturating_mul(u64::from(weight));
            Some(load.tokens?.saturating_add(weighted) as f64)
        })
        .collect()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn missing_decode_price_switches_the_whole_program_pool_to_counts() {
        use crate::core::{BasicWorker, WorkerType};
        let rank = |name: &str, count| ProgramBindingCandidate {
            target_id: name.to_owned(),
            accounted_programs: count,
            accounted_tokens: 100.0,
            capacity_tokens: None,
            kv_pressure: 0.0,
            immediately_admissible: true,
        };
        let warm = rank("grpc://warm", 3);
        let idle = rank("grpc://idle", 1);
        let pool = [&warm, &idle].map(|r| {
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(r.target_id.clone(), WorkerType::Decode));
            (r, worker)
        });
        let mut prices = std::collections::HashMap::from([
            (warm.target_id.clone(), 0),
            (idle.target_id.clone(), 64),
        ]);
        assert_eq!(
            recommend_program_decode(&pool, Some(&prices), || unreachable!()),
            Some(warm.target_id.clone())
        );
        prices.remove(&idle.target_id);
        assert_eq!(
            recommend_program_decode(&pool, Some(&prices), || vec![0, 0]),
            Some(idle.target_id)
        );
    }

    #[test]
    fn recomputation_weight_only_changes_ranking_and_unknown_work_degrades_the_pool() {
        let mut samples = [
            StageLoad {
                requests: 1,
                tokens: Some(32),
            },
            StageLoad {
                requests: 2,
                tokens: Some(0),
            },
        ];
        let work = [Some(4), Some(16)];
        assert_eq!(token_costs(&samples, &work, 1), Some(vec![36., 16.]));
        assert_eq!(token_costs(&samples, &work, 8), Some(vec![64., 128.]));
        assert_eq!(token_costs(&samples, &[Some(4), None], 8), None);
        assert_eq!(work, [Some(4), Some(16)]);
        samples[0].tokens = None;
        assert_eq!(token_costs(&samples, &work, 1), None);
    }
}
