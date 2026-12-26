//! Initial Program placement. Each policy owns only its algorithm state.
//! Binding storage, capacity and lifecycle stay with the caller.

use crate::policies::{CacheAwareCandidate, CacheAwarePolicy};
use crate::program_core::{
    ProgramBindingCandidate, ProgramBindingPolicy, ProgramBindingStrategy, ProgramIdentity,
};
use crate::routing_key::fbi_hash;
use std::collections::{BTreeMap, HashMap};

pub(crate) fn initial_policy(
    strategy: ProgramBindingStrategy,
    hash_virtual_nodes: u32,
) -> Box<dyn ProgramBindingPolicy> {
    match strategy {
        // With no prepared KV input use the stable, model-scoped fallback.
        ProgramBindingStrategy::ConsistentHash | ProgramBindingStrategy::KvAware => {
            Box::new(ConsistentHashBinding::new(hash_virtual_nodes))
        }
        ProgramBindingStrategy::ProgramRoundRobin => Box::new(RoundRobinBinding::default()),
        ProgramBindingStrategy::LeastProgramCount => Box::new(LeastProgramCountBinding),
        ProgramBindingStrategy::ReasoningTokenBalance => Box::new(ReasoningTokenBalanceBinding),
        ProgramBindingStrategy::CacheAware => Box::new(CacheAwareBinding::default()),
    }
}

#[derive(Debug)]
struct ConsistentHashBinding {
    virtual_nodes: u32,
    rings: HashMap<String, (Vec<String>, BTreeMap<u64, String>)>,
}

impl ConsistentHashBinding {
    fn new(virtual_nodes: u32) -> Self {
        Self {
            virtual_nodes,
            rings: HashMap::new(),
        }
    }

    fn ring<'a>(&'a mut self, model_pool: &str, targets: &[String]) -> &'a BTreeMap<u64, String> {
        let rebuild = self
            .rings
            .get(model_pool)
            .is_none_or(|(current, _)| current != targets);
        if rebuild {
            let mut ring = BTreeMap::new();
            for target_id in targets {
                for virtual_node in 0..self.virtual_nodes {
                    let virtual_key = format!("{target_id}:{virtual_node}");
                    ring.insert(fbi_hash(&virtual_key), target_id.clone());
                }
            }
            self.rings
                .insert(model_pool.to_string(), (targets.to_vec(), ring));
        }
        &self
            .rings
            .get(model_pool)
            .expect("ring was inserted above")
            .1
    }
}

impl ProgramBindingPolicy for ConsistentHashBinding {
    fn select(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        _routing_text: Option<&str>,
    ) -> Option<String> {
        let targets: Vec<String> = candidates
            .iter()
            .map(|candidate| candidate.target_id.clone())
            .collect();
        let ring = self.ring(identity.model_pool(), &targets);
        if ring.is_empty() {
            return None;
        }
        let hash = fbi_hash(identity.placement_hash_key());
        ring.range(hash..)
            .next()
            .or_else(|| ring.iter().next())
            .map(|(_, target_id)| target_id.clone())
    }
}

#[derive(Debug, Default)]
pub(super) struct RoundRobinBinding {
    next_by_model: HashMap<String, usize>,
}

impl ProgramBindingPolicy for RoundRobinBinding {
    fn select(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        _routing_text: Option<&str>,
    ) -> Option<String> {
        let target = self.recommend(identity, candidates, None)?;
        self.confirm(identity.model_pool());
        Some(target)
    }

    fn recommend(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        _routing_text: Option<&str>,
    ) -> Option<String> {
        let index = self
            .cursor(identity.model_pool())
            .checked_rem(candidates.len())?;
        Some(candidates[index].target_id.clone())
    }

    fn cursor(&self, model_pool: &str) -> usize {
        self.next_by_model
            .get(model_pool)
            .copied()
            .unwrap_or_default()
    }

    fn confirm(&mut self, model_pool: &str) {
        let next = self.next_by_model.entry(model_pool.to_owned()).or_default();
        *next = next.wrapping_add(1);
    }
}

#[derive(Debug)]
struct LeastProgramCountBinding;

impl ProgramBindingPolicy for LeastProgramCountBinding {
    fn select(
        &mut self,
        _identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        _routing_text: Option<&str>,
    ) -> Option<String> {
        candidates
            .iter()
            .min_by_key(|candidate| (candidate.accounted_programs, candidate.target_id.as_str()))
            .map(|candidate| candidate.target_id.clone())
    }
}

#[derive(Debug)]
struct ReasoningTokenBalanceBinding;

impl ProgramBindingPolicy for ReasoningTokenBalanceBinding {
    fn select(
        &mut self,
        _identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        _routing_text: Option<&str>,
    ) -> Option<String> {
        candidates
            .iter()
            .map(|candidate| {
                let capacity = candidate
                    .capacity_tokens
                    .expect("reasoning-token balance requires explicit capacity")
                    as f64;
                (candidate, capacity - candidate.accounted_tokens)
            })
            .max_by(|(left, left_remaining), (right, right_remaining)| {
                left_remaining
                    .total_cmp(right_remaining)
                    .then_with(|| right.target_id.cmp(&left.target_id))
            })
            .map(|(candidate, _)| candidate.target_id.clone())
    }
}

#[derive(Debug, Default)]
struct CacheAwareBinding {
    affinity: CacheAwarePolicy,
}

impl ProgramBindingPolicy for CacheAwareBinding {
    fn select(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        routing_text: Option<&str>,
    ) -> Option<String> {
        let eligible = candidates
            .iter()
            .filter(|candidate| candidate.immediately_admissible)
            .collect::<Vec<_>>();
        let candidates = if eligible.is_empty() {
            candidates.iter().collect::<Vec<_>>()
        } else {
            eligible
        }
        .into_iter()
        .map(|candidate| CacheAwareCandidate {
            target_id: &candidate.target_id,
            kv_pressure: candidate.kv_pressure,
        })
        .collect::<Vec<_>>();
        self.affinity
            .evaluate_initial_placement(
                identity.model_pool(),
                routing_text.unwrap_or_default(),
                &candidates,
            )
            .map(|placement| placement.target_id)
    }

    fn commit_placement(&self, model_pool: &str, text: &str, target_id: &str) {
        self.affinity.commit_placement(model_pool, text, target_id);
    }

    fn remove_target(&self, model_pool: &str, target_id: &str) {
        self.affinity.remove_placement_target(model_pool, target_id);
    }
}
