//! P/D placement over borrowed candidate and load snapshots.
//!
//! Callers prepare protocol-specific inputs and own validation, reservation,
//! dispatch and rollback. Scoring may advance policy state and emit policy
//! metrics even for a stage pick that admission later discards. Run each
//! actual decision once.
mod program;
mod stage;
mod types;
mod worker;

pub(crate) use program::{recommend_program_decode, ProgramPick, ProgramPrefillInput};
pub(crate) use types::{
    ObservedPdSelection, ObservedStageDecision, PdReadLoad, Stage, StageLoad, StagePricing,
};
pub use types::{PdEndpoint, PdPrefillInput, PdRequestContext, PdSelection, StageDecision};

use self::stage::{select_stage, select_stage_recording};
use self::worker::with_sampled_load;
use crate::core::Worker;
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::policies::{kv_aware_ops, LoadBalancingPolicy, RequestHeaders};
use std::collections::HashSet;
use std::sync::Arc;

/// Test view of a registration whose [`Worker::load`] is the stage sample.
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) fn with_sampled_load_for_test(inner: Arc<dyn Worker>, load: usize) -> Arc<dyn Worker> {
    with_sampled_load(inner, load, false)
}

/// Whether a decode policy can be re-run at dispatch and still produce a
/// meaningful answer.
///
/// The policy owns the answer — kv_aware reads live occupancy, KV events and
/// affinity; cache_aware re-runs from the prepared prefix selection the caller
/// carries into the commitment — so this helper only forwards the
/// one input the policy cannot see.
pub(crate) fn decode_policy_can_defer(
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> bool {
    context.worker_pairs.is_none()
        && policy.can_redecide_at_dispatch(context.decode_cache.is_some())
}

/// Stage eligibility shared by admission and the deferred commitment.
///
/// Admission must not switch an endpoint between aggregate and per-rank
/// accounting while requests are live, so existing granularities are indexed
/// once instead of rescanning every load key for every candidate. Both entry
/// points filter through this type, so the two cannot drift apart.
struct Eligibility<'a, 'b> {
    active_granularities: HashSet<(Stage, &'a str, bool)>,
    context: &'a PdRequestContext<'b>,
}

impl<'a, 'b> Eligibility<'a, 'b> {
    fn new(loads: &'a impl PdReadLoad, context: &'a PdRequestContext<'b>) -> Self {
        let active_granularities = loads
            .active_endpoints()
            .map(|(stage, endpoint)| {
                (
                    stage,
                    endpoint.http_url.as_str(),
                    endpoint.dp_rank.is_some(),
                )
            })
            .collect();
        Self {
            active_granularities,
            context,
        }
    }

    fn is_eligible(&self, stage: Stage, worker: &dyn Worker, endpoint: &PdEndpoint) -> bool {
        let granularity_matches = !self.active_granularities.contains(&(
            stage,
            endpoint.http_url.as_str(),
            endpoint.dp_rank.is_none(),
        ));
        worker.is_available()
            && granularity_matches
            && model_eligible(worker, self.context.model_id)
    }

    /// Eligible worker indices for `stage`, with their endpoints in pool order.
    fn pool(&self, stage: Stage, workers: &[Arc<dyn Worker>]) -> (Vec<PdEndpoint>, Vec<usize>) {
        let endpoints: Vec<_> = workers
            .iter()
            .map(|worker| PdEndpoint::for_worker(worker.as_ref()))
            .collect();
        let indices = workers
            .iter()
            .zip(&endpoints)
            .enumerate()
            .filter(|(_, (worker, endpoint))| self.is_eligible(stage, worker.as_ref(), endpoint))
            .map(|(index, _)| index)
            .collect();
        (endpoints, indices)
    }
}

/// Admission decision over the supplied load snapshot. Legacy policies
/// retain their own selection semantics and text/header inputs.
pub(crate) fn select_pair(
    loads: &impl PdReadLoad,
    prefill_workers: &[Arc<dyn Worker>],
    decode_workers: &[Arc<dyn Worker>],
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
    bind_decode: bool,
) -> Option<ObservedPdSelection> {
    let eligibility = Eligibility::new(loads, context);
    let (prefill_endpoints, mut prefill_indices) =
        eligibility.pool(Stage::Prefill, prefill_workers);
    let (decode_endpoints, mut decode_indices) = eligibility.pool(Stage::Decode, decode_workers);
    if let Some(pairs) = context.worker_pairs {
        prefill_indices.retain(|&p| {
            decode_indices.iter().any(|&d| {
                pairs.contains(&(prefill_endpoints[p].clone(), decode_endpoints[d].clone()))
            })
        });
    }
    if prefill_indices.is_empty() || decode_indices.is_empty() {
        return None;
    }
    let ((prefill, prefill_receipt, diverted_from), prefill_prompt) = select_stage_recording(
        loads,
        Stage::Prefill,
        prefill_workers,
        &prefill_endpoints,
        &prefill_indices,
        prefill_policy,
        context,
    )?;
    // P's pick may have recorded this body on its session pin. A pair that
    // fails from here is never admitted, so the pin gets its previous body back.
    let unpick = || {
        if let Some(recorded) = &prefill_prompt {
            recorded.withdraw();
        }
    };
    // Prefill scoring runs after the pair filter and can race a Decode
    // breaker opening. Keep the same pool order, including for provisional D.
    decode_indices.retain(|&index| decode_workers[index].is_available());
    if let Some(pairs) = context.worker_pairs {
        decode_indices
            .retain(|&d| pairs.contains(&(prefill.endpoint.clone(), decode_endpoints[d].clone())));
    }
    if decode_indices.is_empty() {
        unpick();
        return None;
    }
    let (decode, decode_receipt, _) = if bind_decode {
        let Some(decision) = select_stage(
            loads,
            Stage::Decode,
            decode_workers,
            &decode_endpoints,
            &decode_indices,
            decode_policy,
            context,
        ) else {
            unpick();
            return None;
        };
        decision
    } else {
        // The deferred pickup is provisional: it only seeds the request identity
        // and the Prefill KV parameters. Scoring it through the policy would
        // consume the decode tie cursor, so the commitment - which advances the
        // cursor itself - would start one tick late and break the tie rotation.
        let Some(decode) = provisional_decode(loads, &decode_endpoints, &decode_indices) else {
            unpick();
            return None;
        };
        (decode, None, None)
    };

    Some(ObservedPdSelection {
        prefill,
        diverted_from: diverted_from.map(|i| Arc::downgrade(&prefill_workers[i])),
        decode,
        prefill_trace: prefill_receipt.map(KvDecisionTrace::new),
        decode_trace: decode_receipt.map(KvDecisionTrace::new),
        prefill_prompt,
    })
}

/// Deterministic stand-in for a decode decision that will be taken later.
///
/// Uses the lowest projected occupancy, first index on a tie, and consults no
/// policy state, so a pick that may be discarded cannot bias later decisions.
fn provisional_decode(
    loads: &impl PdReadLoad,
    endpoints: &[PdEndpoint],
    indices: &[usize],
) -> Option<StageDecision> {
    let (worker_index, endpoint) = indices
        .iter()
        .map(|&index| (index, endpoints[index].clone()))
        .min_by_key(|(_, endpoint)| loads.sample(Stage::Decode, endpoint).requests)?;
    Some(StageDecision {
        fallback_reason: None,
        credited_prefix_tokens: None,
        worker_index,
        endpoint,
        score: None,
        new_prefill_tokens: None,
        affinity_outcome: None,
        affinity: None,
    })
}

/// Re-select the decode stage against a live load snapshot.
///
/// Used by the deferred commitment: the request has already been admitted for
/// Prefill, and the decode target is chosen when the decode request is about to
/// be sent.
pub(crate) fn select_decode(
    loads: &impl PdReadLoad,
    decode_workers: &[Arc<dyn Worker>],
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<ObservedStageDecision> {
    let (endpoints, indices) = Eligibility::new(loads, context).pool(Stage::Decode, decode_workers);
    if indices.is_empty() {
        return None;
    }
    let (decision, receipt, _) = select_stage(
        loads,
        Stage::Decode,
        decode_workers,
        &endpoints,
        &indices,
        decode_policy,
        context,
    )?;
    Some((decision, receipt))
}

/// Whether a worker can serve this request model: the part of candidate eligibility that
/// does not depend on live load. Selection and pricing both use it, so a worker that cannot
/// be chosen cannot deny credit to the ones that can.
pub(crate) fn model_eligible(worker: &dyn Worker, model_id: Option<&str>) -> bool {
    model_id.is_none_or(|model| {
        worker.model_id() == crate::core::worker::UNLABELED_WORKER_MODEL_ID
            || worker.model_id() == model
    })
}

/// Keep only workers the commitment may dispatch to: live, available,
/// serving the request model, and the push-pinned Decode when one exists.
pub(crate) fn retain_commit_candidates(
    candidates: &mut Vec<Arc<dyn Worker>>,
    model_id: Option<&str>,
    pin: Option<&PdEndpoint>,
) {
    candidates.retain(|worker| worker.is_available() && model_eligible(worker.as_ref(), model_id));
    if let Some(pin) = pin {
        candidates.retain(|worker| &PdEndpoint::for_worker(worker.as_ref()) == pin);
    }
}

/// Select P for a Program with an already bound D. Do not apply the Native
/// pair selector's pricing or affinity rules to this path. The index refers
/// to the original candidate slice, including discovery registration IDs.
pub(crate) fn select_prefill(
    policy: &dyn LoadBalancingPolicy,
    workers: &[Arc<dyn Worker>],
    loads: &[usize],
    request_text: Option<&str>,
    headers: Option<&RequestHeaders>,
) -> Option<(usize, Option<KvDecisionTrace>)> {
    if workers.is_empty() || workers.len() != loads.len() {
        return None;
    }
    let projected: Vec<_> = workers
        .iter()
        .zip(loads)
        .map(|(worker, &load)| with_sampled_load(worker.clone(), load, false))
        .collect();
    // Decorators can expose their inner KV-aware policy for observation.
    let kv = kv_aware_ops(policy);
    let started = kv.map(|_| std::time::Instant::now());
    let index = policy
        .select_worker_with_headers(&projected, request_text, headers)
        .filter(|&index| {
            projected
                .get(index)
                .is_some_and(|worker| worker.is_available())
        })?;
    let trace = kv.zip(started).and_then(|(kv, started)| {
        kv.observe_pure_selection(index, KvDecisionStage::Prefill, started)
    });
    Some((index, trace))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::LeastLoadPolicy;

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular))
    }

    #[test]
    fn program_uses_the_whole_sample_or_declines() {
        let workers = [worker("http://p0"), worker("http://p1")];
        let policy = LeastLoadPolicy::new();
        assert_eq!(
            select_prefill(&policy, &workers, &[2, 1], None, None).map(|pick| pick.0),
            Some(1)
        );
        assert!(select_prefill(&policy, &workers, &[1], None, None).is_none());
        assert!(select_prefill(&policy, &[], &[], None, None).is_none());
        assert!(workers.iter().all(|worker| worker.load() == 0));
    }

    #[test]
    fn program_prefill_skips_healthy_workers_with_an_open_breaker() {
        let workers = [worker("http://p0"), worker("http://p1")];
        let policy = LeastLoadPolicy::new();
        workers[0].circuit_breaker().force_open();
        assert!(workers[0].is_healthy());
        assert!(!workers[0].is_available());
        assert_eq!(
            select_prefill(&policy, &workers, &[0, 5], None, None).map(|pick| pick.0),
            Some(1)
        );
        assert!(select_prefill(&policy, &workers[..1], &[0], None, None).is_none());
        assert!(!workers[0].is_available());
    }

    #[test]
    fn a_missing_push_receiver_cannot_be_replaced_by_an_idle_decode() {
        let d0 = worker("http://d0");
        let d1 = worker("http://d1");
        let pin = PdEndpoint::for_worker(d0.as_ref());
        let mut live = vec![d1.clone(), d0.clone()];
        retain_commit_candidates(&mut live, None, Some(&pin));
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].url(), d0.url());

        d0.set_healthy(false);
        live.push(d1);
        retain_commit_candidates(&mut live, None, Some(&pin));
        assert!(live.is_empty());
    }
}
