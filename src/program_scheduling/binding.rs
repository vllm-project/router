//! Program-specific placement policy and its read-only candidate contract.

mod policy;
mod selector;
mod table;
pub(crate) use policy::initial_policy;
pub(crate) use selector::{BindingSelector, Recommendation};
pub(crate) use table::BindingTable;

use crate::program_core::ProgramIdentity;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;

/// Initial binding algorithm selected for Program generations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramBindingStrategy {
    /// Preserve stable session/task affinity with a consistent hash ring.
    #[default]
    ConsistentHash,
    /// Assign each new Program generation to the next backend in target order.
    ProgramRoundRobin,
    /// Select the backend with the fewest accounted Programs.
    LeastProgramCount,
    /// Select the backend with the greatest unaccounted token capacity.
    ReasoningTokenBalance,
    /// Combine request-text prefix affinity with current KV headroom.
    CacheAware,
    /// Prefer KV residency using prepared request inputs when available.
    KvAware,
}

/// Live, synchronous transport constraints for a Program's target.
pub(crate) trait ProgramTargetEligibility: Debug + Send + Sync {
    fn allows(&self, target: &str) -> bool;
}

/// Program-level load snapshot used only for initial binding.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramBindingCandidate {
    /// Stable backend or DP-rank identifier.
    pub target_id: String,
    /// Active Programs plus paused reasoning Programs bound to the target.
    pub accounted_programs: usize,
    /// Private tokens of active Programs plus paused reasoning Programs.
    pub accounted_tokens: f64,
    /// Explicit per-target token capacity required by token balance.
    pub capacity_tokens: Option<usize>,
    /// Current target KV pressure normalized to [0, 1].
    pub kv_pressure: f64,
    /// Whether the new Program fits the Cache-aware immediate-admission gate.
    pub immediately_admissible: bool,
}

/// One initial Program binding algorithm.
///
/// Implementations receive a target list sorted by `target_id`. They must not
/// apply admission capacity, resume ordering, or cross-rank migration rules.
pub trait ProgramBindingPolicy: Send + Sync + Debug {
    /// Select the home backend for one previously unbound Program generation.
    fn select(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        routing_text: Option<&str>,
    ) -> Option<String>;

    /// Propose without advancing a cursor. Stateful implementations override
    /// this method and advance only on confirm. Legacy select stays unchanged.
    fn recommend(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        routing_text: Option<&str>,
    ) -> Option<String> {
        self.select(identity, candidates, routing_text)
    }

    fn cursor(&self, _model_pool: &str) -> usize {
        0
    }
    fn confirm(&mut self, _model_pool: &str) {}

    fn commit_placement(&self, _model_pool: &str, _text: &str, _target_id: &str) {}

    fn remove_target(&self, _model_pool: &str, _target_id: &str) {}
}

/// Asynchronous ranking of an immutable candidate set, with no execution charge.
#[async_trait::async_trait]
pub(crate) trait SessionRankScorer: Sync {
    /// `Ok(None)` means the comparison is no longer valid. The scheduler may
    /// refresh once under the original deadline before waiting for a wakeup.
    async fn recommend(
        &self,
        candidates: &[ProgramBindingCandidate],
    ) -> Result<Option<Recommendation>, super::ScheduleError>;
}
