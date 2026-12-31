use super::types::{PdEndpoint, PdReadLoad, PdRequestContext, Stage, StageDecision};
use super::worker::with_sampled_load;
use crate::core::worker::PrefillActivity;
use crate::core::Worker;
use crate::kv_decision::{KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage};
use crate::policies::{cache_aware_policy, kv_aware_ops, LoadBalancingPolicy};
use crate::session_affinity::{PinRequest, RouteResult};
use smallvec::SmallVec;
use std::sync::Arc;
use tracing::debug;

fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::Prefill => "prefill",
        Stage::Decode => "decode",
    }
}

fn stateless_stage_pick(
    stage: Stage,
    projected: &[Arc<dyn Worker>],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<usize> {
    match cache_aware_policy(policy) {
        Some(cache) => cache.select_prepared(
            projected,
            context.stage_cache(stage),
            stage_label(stage),
            context.probe,
        ),
        None => policy.select_worker_with_headers(
            projected,
            context.legacy_policy_input,
            context.headers,
        ),
    }
}

/// Rank the stage pool after dropping URLs the pin asked to skip.
/// Soft over-share appends the pinned worker to that list. The returned
/// index is into `projected`, not into the filtered subset.
fn stage_pick_excluding(
    stage: Stage,
    projected: &[Arc<dyn Worker>],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
    skip: &[String],
) -> Option<usize> {
    if skip.is_empty() {
        return stateless_stage_pick(stage, projected, policy, context);
    }
    let allowed: Vec<usize> = projected
        .iter()
        .enumerate()
        .filter(|(_, worker)| !skip.iter().any(|url| url == worker.url()))
        .map(|(idx, _)| idx)
        .collect();
    if allowed.is_empty() {
        return None;
    }
    let subset: Vec<_> = allowed
        .iter()
        .map(|&idx| Arc::clone(&projected[idx]))
        .collect();
    let chosen = stateless_stage_pick(stage, &subset, policy, context)?;
    allowed.get(chosen).copied()
}

/// The optional index identifies the preferred Prefill before hotspot diversion.
pub(super) fn select_stage(
    loads: &impl PdReadLoad,
    stage: Stage,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    indices: &[usize],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<(StageDecision, Option<KvDecisionReceipt>, Option<usize>)> {
    let kv_aware = kv_aware_ops(policy).is_some();
    let decision_started = (kv_aware && !context.probe).then(std::time::Instant::now);
    // Keep the caller slice order. Static pools pass registry registration
    // order, which is the --prefill / --decode order. Sorting by endpoint URL
    // made round-robin follow port text instead of that order.
    let samples: Vec<_> = indices
        .iter()
        .map(|&index| loads.sample(stage, &endpoints[index]))
        .collect();
    // The pool must compare like units, even if only one candidate has
    // unknown work. Sample once for both the fallback and token paths.
    let unknown_work = samples.iter().any(|sample| sample.tokens.is_none());
    let decode_tokens_known = stage == Stage::Decode && kv_aware && !unknown_work;
    let projected: Vec<_> = indices
        .iter()
        .zip(&samples)
        .map(|(&index, sample)| {
            let load = if decode_tokens_known {
                sample.tokens.unwrap_or_default() as usize
            } else {
                sample.requests
            };
            with_sampled_load(workers[index].clone(), load, context.probe)
        })
        .collect();
    let unknown_backlog = stage == Stage::Prefill && unknown_work;
    let mut prefill_fallback = "pool_estimate_unavailable";
    if let (Stage::Prefill, Some(kv), false) = (stage, kv_aware_ops(policy), unknown_backlog) {
        let inputs: Option<Vec<_>> = projected
            .iter()
            .map(|worker| {
                let input = context.prefill_inputs?.get(worker.base_url())?;
                Some((
                    input,
                    input.prompts.as_deref()?,
                    context.prefill_work(worker.url())?,
                ))
            })
            .collect();
        // Token costs and request counts have different units. If any
        // eligible P has unknown work, compare the whole pool by occupancy.
        if let Some(inputs) = inputs {
            let work: Vec<_> = inputs.iter().map(|(_, _, work)| work).collect();
            let costs: Vec<_> = samples
                .iter()
                .zip(&work)
                .map(|(sample, work)| {
                    sample
                        .tokens
                        .unwrap_or_default()
                        .saturating_add(work.new_prefill_tokens) as f64
                })
                .collect();
            let occupancy: Vec<_> = projected.iter().map(|worker| worker.load()).collect();
            debug!(version = 1, stage = "prefill", endpoints = ?indices.iter()
                .map(|&index| &endpoints[index]).collect::<Vec<_>>(), ?costs, ?occupancy,
                remaining_work = ?work, "P/D token-cost candidates");
            if let Some(mut picked) = kv.pick_prefill(&costs, &occupancy) {
                let preferred = picked;
                let credit = |i: usize| {
                    inputs[i]
                        .1
                        .iter()
                        .map(|ids| ids.len() as u64)
                        .sum::<u64>()
                        .saturating_sub(work[i].new_prefill_tokens)
                };
                // Only reconsider a busy prefix winner. Equal-width ranks can
                // also share backlog once all execution slots are in use.
                if !context.probe
                    && indices.len() > 1
                    && work[picked].has_prefix
                    && credit(picked) > 0
                {
                    use PrefillActivity::{Available, Hot};

                    let now = std::time::Instant::now();
                    let activity = |i: usize| {
                        workers[indices[i]]
                            .load_state()
                            .map(|load| load.prefill_activity(occupancy[i], now))
                    };
                    if activity(picked) == Some(Hot) {
                        let mut peers: SmallVec<[_; 8]> = (0..indices.len())
                            .filter(|&i| i != picked && activity(i) == Some(Available))
                            .collect();
                        if peers.is_empty() {
                            let width = |i: usize| {
                                workers[indices[i]]
                                    .load_state()?
                                    .prefill_window
                                    .get()
                                    .copied()
                            };
                            let limit = width(picked);
                            let least = occupancy.iter().copied().min().unwrap_or_default();
                            if least < occupancy[picked]
                                && limit.is_some()
                                && (0..indices.len()).all(|i| width(i) == limit)
                            {
                                peers.extend((0..indices.len()).filter(|&i| occupancy[i] == least));
                            }
                        }
                        picked = match peers.as_slice() {
                            [] => picked,
                            [only] => *only,
                            _ => {
                                let scores: SmallVec<[_; 8]> =
                                    peers.iter().map(|&i| costs[i]).collect();
                                let requests: SmallVec<[_; 8]> =
                                    peers.iter().map(|&i| occupancy[i]).collect();
                                kv.pick_prefill(&scores, &requests)
                                    .map_or(picked, |i| peers[i])
                            }
                        };
                    }
                }
                let (input, _, _) = &inputs[picked];
                let estimate = work[picked];
                let new_tokens = estimate.new_prefill_tokens;
                let credited_tokens = credit(picked);
                let outcome = if !estimate.placement_verified {
                    "unverified_identity"
                } else {
                    "prefix_cost"
                };
                if !context.probe {
                    crate::metrics::RouterMetrics::record_prefix_routing_decision(
                        "kv_aware", "prefill", outcome,
                    );
                }
                projected[picked].record_policy_decision(policy.name());
                return Some((
                    StageDecision {
                        worker_index: indices[picked],
                        endpoint: endpoints[indices[picked]].clone(),
                        score: Some(costs[picked]),
                        new_prefill_tokens: Some(new_tokens),
                        credited_prefix_tokens: Some(credited_tokens),
                        fallback_reason: input
                            .fallback_reason
                            .or((!estimate.placement_verified).then_some("unverified_placement")),
                        affinity_outcome: None,
                        affinity: None,
                    },
                    decision_started.map(|started| {
                        KvDecisionReceipt::new(
                            KvDecisionStage::Prefill,
                            KvDecisionOutcome::from_reason(input.fallback_reason.unwrap_or(
                                if estimate.placement_verified && !estimate.lookup_available {
                                    "placement_unavailable"
                                } else {
                                    outcome
                                },
                            ))
                            .with_prefix_match(estimate.has_prefix),
                            indices[picked],
                            (estimate.placement_verified && estimate.lookup_available)
                                .then_some(credited_tokens),
                            Some(new_tokens),
                            started,
                        )
                    }),
                    (picked != preferred).then(|| indices[preferred]),
                ));
            }
            // pick_prefill refused the candidates (non-finite or misaligned
            // costs): degrade to policy selection, never fail the request.
            debug!(
                stage = "prefill",
                "pick_prefill refused candidates; using policy selection"
            );
            prefill_fallback = "invalid_prefill_costs";
        }
    }
    let mut decode_prices_used = false;
    let pinned = context.session.and_then(|session| {
        if stage == Stage::Decode && session.hold.is_some_and(|hold| hold.aborted()) {
            return None;
        }
        Some((
            session.key,
            session.pin(stage == Stage::Prefill, policy.name())?,
            session.hold.filter(|_| stage == Stage::Decode),
        ))
    });
    let (picked, affinity_outcome, affinity_binding) = if let Some((key, pin, hold)) = pinned {
        let registered: Vec<_> = indices
            .iter()
            .map(|&index| workers[index].clone())
            .collect();
        let retry: &[String] = &[];
        let (picked, outcome) = pin.select_pin(
            policy,
            PinRequest {
                key: Some(key),
                registered: &registered,
                candidates: &projected,
                excluded: retry,
                stage: stage_label(stage),
                hold,
            },
            |skip| {
                stage_pick_excluding(stage, &projected, policy, context, skip).or_else(|| {
                    // Soft avoidance can empty the healthy set after a worker
                    // leaves. Rank again without that skip so the pin can stay.
                    (!skip.is_empty())
                        .then(|| stage_pick_excluding(stage, &projected, policy, context, retry))
                        .flatten()
                })
            },
            |_| context.stage_cache(stage),
        )?;
        (
            picked,
            (outcome == RouteResult::StickyHit).then_some("sticky_hit"),
            None,
        )
    } else if stage == Stage::Decode && kv_aware {
        // Decode never queries placement or applies the P temperature:
        // deterministic minimum occupancy with rotating equal-load ties, and
        // the optional decode session binding on top.
        let kv = kv_aware_ops(policy)?;
        // `select_decode` itself discards a table that misses any eligible
        // candidate; this mirror exists so `decode_prices_used` reports what the
        // selector actually acted on.
        //
        // The table is keyed by `Worker::url()`, not `base_url()`: DP ranks of
        // one engine have independent KV caches, so rank `@0` must not consume
        // rank `@1`'s price.
        let decode_prices = if !decode_tokens_known {
            None
        } else {
            context.validated_decode_prices().filter(|prices| {
                projected
                    .iter()
                    .all(|worker| prices.tokens().contains_key(worker.url()))
            })
        };
        decode_prices_used = decode_prices.is_some();
        let pick = kv.select_decode_with_pool(
            &projected,
            context.affinity_key.as_ref(),
            context.lora_name,
            context.cache_salt,
            decode_prices.map(|prices| prices.tokens()),
            decode_prices.and_then(|prices| prices.decode_pool_credits()),
        )?;
        (
            pick.index,
            context.affinity_key.is_some().then_some(pick.outcome),
            pick.binding,
        )
    } else if stage == Stage::Prefill && kv_aware {
        // Unknown token work or refused costs use projected occupancy,
        // without session binding or a request-count affinity limit on P.
        // PD admission owns the candidate lifecycle and load snapshot here;
        // the colocated selector's registration filter can otherwise discard
        // fresh discovery workers before their background KV binding exists.
        let picked = projected
            .iter()
            .enumerate()
            .min_by_key(|(_, worker)| worker.load())
            .map(|(index, _)| index)?;
        (picked, None, None)
    } else if let Some(cache) = cache_aware_policy(policy) {
        use crate::config::{PressureMode, PressureStage};
        use crate::policies::cache_pressure::{
            pressure_candidates, DecodeFitRequest, PressureObservation,
        };
        let prepared = context.stage_cache(stage);
        let view = cache.projected_selection_view(&projected, prepared);
        let mut decision = cache.evaluate_prepared(&view, view.indices());
        let mut picked = decision.worker_index()?;
        let pressure_stage = match stage {
            Stage::Prefill => PressureStage::Prefill,
            Stage::Decode => PressureStage::Decode,
        };
        if let Some(reader) = context
            .pressure
            .filter(|reader| reader.config(pressure_stage).enabled())
        {
            let config = reader.config(pressure_stage);
            let mut observation = PressureObservation {
                mode: config.mode,
                stage: stage_label(stage),
                reason: "missing_tokens",
                baseline_worker: projected[picked].url().to_owned(),
                proposed_worker: None,
            };
            if decision.has_complete_token_inputs() {
                match reader.snapshot(pressure_stage, workers, indices, std::time::Instant::now()) {
                    Err(reason) => observation.reason = reason.as_str(),
                    Ok(snapshot) => match pressure_candidates(
                        config,
                        &snapshot,
                        picked,
                        view.indices(),
                        DecodeFitRequest {
                            prompt_tokens: prepared.and_then(|p| p.prompt_tokens),
                            single_sequence: context.decode_fit_single_sequence,
                        },
                        |i| {
                            Some((
                                projected.get(i)?.load(),
                                loads.last_decode_dispatch_at(&endpoints[indices[i]]),
                            ))
                        },
                    ) {
                        Err(reason) => observation.reason = reason,
                        Ok(candidates) => {
                            let alternative = cache.evaluate_prepared(&view, &candidates);
                            if let Some(proposed) = alternative.worker_index() {
                                observation.reason = "would_override";
                                observation.proposed_worker =
                                    Some(projected[proposed].url().to_owned());
                                if config.mode == PressureMode::On {
                                    picked = proposed;
                                    decision = alternative;
                                    observation.reason = "override";
                                }
                            } else {
                                observation.reason = "no_eligible_alternative";
                            }
                        }
                    },
                }
            }
            if !context.probe {
                observation.publish();
            }
        }
        if !context.probe {
            cache.commit_prepared(decision, stage_label(stage))?;
        }
        (picked, None, None)
    } else {
        (
            stateless_stage_pick(stage, &projected, policy, context)?,
            None,
            None,
        )
    };
    let decision_outcome = if affinity_outcome == Some("sticky_hit") {
        "sticky_hit"
    } else if stage == Stage::Prefill {
        "load_fallback"
    } else {
        match (decode_tokens_known, decode_prices_used) {
            (true, true) => "context_tokens_marginal",
            (true, false) => "context_tokens",
            (false, _) => "occupancy_unknown_tokens",
        }
    };
    if kv_aware {
        let phase = if stage == Stage::Prefill {
            "prefill"
        } else {
            "decode"
        };
        // Recorded once, here, for every KV-aware decision: what a Decode
        // decision ranked by is part of the answer, not a debugging detail.
        // Health probes exercise selection without counting as user traffic.
        if !context.probe {
            crate::metrics::RouterMetrics::record_prefix_routing_decision(
                "kv_aware",
                phase,
                decision_outcome,
            );
        }
    }
    // A held binding reference must never leak on a late selection failure:
    // release it before any bail-out below.
    let Some((&worker_index, worker)) = indices.get(picked).zip(projected.get(picked)) else {
        if let Some(record) = &affinity_binding {
            record.release_ref();
        }
        return None;
    };
    if kv_aware {
        worker.record_policy_decision(policy.name());
    }
    let selected_input = if stage == Stage::Prefill {
        context
            .prefill_inputs
            .and_then(|inputs| inputs.get(worker.base_url()))
    } else {
        None
    };
    let selected_tokens = selected_input
        .and_then(|input| input.prompts.as_ref())
        .map(|prompts| prompts.iter().map(|ids| ids.len() as u64).sum());
    // Preserve the existing StageDecision/metric fallback vocabulary. Receipts
    // separately describe why a complete pool estimate could not be used.
    let fallback_reason = if stage == Stage::Prefill && kv_aware {
        Some(if unknown_backlog {
            "unknown_prefill_backlog"
        } else {
            projected
                .iter()
                .find_map(|worker| {
                    context
                        .prefill_inputs
                        .and_then(|inputs| inputs.get(worker.base_url()))
                        .and_then(|input| input.fallback_reason)
                })
                .unwrap_or("unverified_effective_tokens")
        })
    } else {
        None
    };
    let receipt_fallback = if stage == Stage::Prefill && kv_aware {
        Some(if unknown_backlog {
            "unknown_prefill_backlog"
        } else {
            prefill_fallback
        })
    } else {
        None
    };
    Some((
        StageDecision {
            fallback_reason,
            credited_prefix_tokens: selected_tokens.map(|_| 0),
            worker_index,
            endpoint: endpoints[worker_index].clone(),
            // Unknown P token work falls back to occupancy; Decode records the
            // occupancy plus the same marginal context the selector compared.
            score: kv_aware.then_some(match stage {
                Stage::Prefill => worker.load() as f64,
                Stage::Decode => {
                    let additional = if decode_prices_used {
                        context
                            .validated_decode_prices()
                            .and_then(|prices| prices.tokens().get(worker.url()))
                            .copied()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    (worker.load() as u64).saturating_add(additional) as f64
                }
            }),
            new_prefill_tokens: selected_tokens,
            affinity_outcome,
            affinity: affinity_binding,
        },
        decision_started.map(|started| {
            KvDecisionReceipt::new(
                if stage == Stage::Prefill {
                    KvDecisionStage::Prefill
                } else {
                    KvDecisionStage::Decode
                },
                KvDecisionOutcome::from_reason(receipt_fallback.unwrap_or(decision_outcome)),
                worker_index,
                None,
                selected_tokens,
                started,
            )
        }),
        None,
    ))
}
