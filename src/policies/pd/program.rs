//! First-turn D placement.
//! One unknown cost or backlog makes the whole KV pool compare requests.
use crate::core::Worker;
use crate::program_scheduling::ProgramBindingCandidate;
use std::sync::Arc;

/// A recommendation is speculative. It cannot advance the native Decode
/// cursor or book execution load. An unpriced rank makes the entire pool
/// compare request counts instead of mixing counts and token quantities.
pub(crate) fn recommend_program_decode(
    eligible: &[(&ProgramBindingCandidate, Arc<dyn Worker>)],
    prices: Option<&std::collections::HashMap<String, u64>>,
    requests: impl FnOnce() -> Vec<usize>,
) -> Vec<String> {
    if let [(rank, _)] = eligible {
        return vec![rank.target_id.clone()];
    }
    let complete = prices.filter(|prices| {
        eligible
            .iter()
            .all(|(_, worker)| prices.contains_key(worker.url()))
    });
    let scores: Vec<_> = if let Some(prices) = complete {
        eligible
            .iter()
            .map(|(rank, worker)| {
                let marginal = prices[worker.url()];
                (
                    (rank.accounted_tokens as u64).saturating_add(marginal),
                    marginal,
                )
            })
            .collect()
    } else {
        eligible
            .iter()
            .zip(requests())
            .map(|((rank, _), n)| (rank.accounted_programs.max(n) as u64, 0))
            .collect()
    };
    // Preserve candidate order. Concurrent recommendations rotate only when
    // admission confirms a new binding, never during asynchronous scoring.
    let Some(best) = scores.iter().min() else {
        return Vec::new();
    };
    eligible
        .iter()
        .zip(&scores)
        .filter(|(_, score)| *score == best)
        .map(|((rank, _), _)| rank.target_id.clone())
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
            ["grpc://warm"]
        );
        prices.insert(idle.target_id.clone(), 0);
        assert_eq!(
            recommend_program_decode(&pool, Some(&prices), || unreachable!()),
            ["grpc://warm", "grpc://idle"]
        );
        prices.remove(&idle.target_id);
        assert_eq!(
            recommend_program_decode(&pool, Some(&prices), || vec![0, 0]),
            [idle.target_id]
        );
    }
}
