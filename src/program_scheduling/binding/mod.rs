//! Compatibility interface for standalone binding users.

mod contract;
mod policy;
mod table;

use super::{ProgramIdentity, ProgramRef};
pub use contract::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramBindingStrategy};
use table::BindingTable;

/// Stable Program binding table plus one selected initial-binding policy.
///
/// ProgramScheduler serializes calls to this object with its state lock. The
/// table records home affinity only; it does not record runtime placement.
#[derive(Debug)]
pub struct ProgramBindings {
    policy: Box<dyn ProgramBindingPolicy>,
    table: BindingTable,
}

impl ProgramBindings {
    /// Construct a binding table using one of the behavior-compatible policies.
    pub fn new(strategy: ProgramBindingStrategy, hash_virtual_nodes: u32) -> Self {
        Self {
            policy: policy::initial_policy(strategy, hash_virtual_nodes),
            table: BindingTable::default(),
        }
    }

    /// Return an existing binding, or establish one for a new generation.
    pub fn bind(
        &mut self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        routing_text: Option<&str>,
    ) -> Option<String> {
        self.table
            .bind(self.policy.as_mut(), identity, candidates, routing_text)
    }

    /// Look up the home backend without making a new policy decision.
    pub fn binding(&self, identity: &ProgramIdentity) -> Option<&str> {
        self.table.binding(identity)
    }

    /// Release the binding for one Program generation.
    pub fn release(&mut self, identity: &ProgramIdentity) -> Option<String> {
        self.table.release(identity)
    }

    pub(crate) fn release_program(&mut self, program: &ProgramRef) -> Option<String> {
        self.table.release_program(program)
    }

    /// Invalidate bindings whose backend disappeared from discovery.
    pub fn remove_target(&mut self, target_id: &str) -> usize {
        self.table.remove_target(target_id)
    }

    pub(crate) fn commit_placement(&self, program: &ProgramRef, text: &str, target_id: &str) {
        self.policy
            .commit_placement(program.model_pool(), text, target_id);
    }

    pub(crate) fn remove_affinity_target(&self, model_pool: &str, target_id: &str) {
        self.policy.remove_target(model_pool, target_id);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;

    fn identity(program_id: &str) -> ProgramIdentity {
        ProgramIdentity::from_request(
            None,
            Some(&json!({
                "vllm_xargs": {"agentic_context": {
                    "program_id": program_id,
                    "task_id": null,
                    "expected_resume": true
                }}
            })),
            Some("model"),
        )
        .unwrap()
        .unwrap()
    }

    fn candidate(id: &str, programs: usize, used: f64, capacity: usize) -> ProgramBindingCandidate {
        ProgramBindingCandidate {
            target_id: id.to_string(),
            accounted_programs: programs,
            accounted_tokens: used,
            capacity_tokens: Some(capacity),
            kv_pressure: used / capacity as f64,
            immediately_admissible: true,
        }
    }

    #[test]
    fn binding_is_stable_until_release_or_target_removal() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::ProgramRoundRobin, 160);
        let program = identity("program-a");
        let candidates = vec![
            candidate("rank-1", 0, 0.0, 100),
            candidate("rank-0", 0, 0.0, 100),
        ];
        assert_eq!(
            bindings.bind(&program, &candidates, None).as_deref(),
            Some("rank-0")
        );
        assert_eq!(
            bindings.bind(&program, &candidates, None).as_deref(),
            Some("rank-0")
        );
        assert_eq!(bindings.binding(&program), Some("rank-0"));
        assert_eq!(bindings.remove_target("rank-0"), 1);
        assert_eq!(
            bindings.bind(&program, &candidates, None).as_deref(),
            Some("rank-1")
        );
        assert_eq!(bindings.release(&program).as_deref(), Some("rank-1"));
        assert_eq!(bindings.binding(&program), None);
    }

    #[test]
    fn round_robin_uses_sorted_targets_per_program_generation() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::ProgramRoundRobin, 160);
        let candidates = vec![
            candidate("rank-1", 0, 0.0, 100),
            candidate("rank-0", 0, 0.0, 100),
        ];
        assert_eq!(
            bindings
                .bind(&identity("program-a"), &candidates, None)
                .as_deref(),
            Some("rank-0")
        );
        assert_eq!(
            bindings
                .bind(&identity("program-b"), &candidates, None)
                .as_deref(),
            Some("rank-1")
        );
    }

    #[test]
    fn least_program_count_matches_current_tie_break() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::LeastProgramCount, 160);
        let candidates = vec![
            candidate("rank-2", 1, 30.0, 100),
            candidate("rank-1", 1, 90.0, 100),
            candidate("rank-0", 2, 10.0, 100),
        ];
        assert_eq!(
            bindings
                .bind(&identity("program-a"), &candidates, None)
                .as_deref(),
            Some("rank-1")
        );
    }

    #[test]
    fn token_balance_chooses_most_remaining_capacity() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::ReasoningTokenBalance, 160);
        let candidates = vec![
            candidate("rank-0", 1, 80.0, 100),
            candidate("rank-1", 4, 20.0, 100),
        ];
        assert_eq!(
            bindings
                .bind(&identity("program-a"), &candidates, None)
                .as_deref(),
            Some("rank-1")
        );
    }

    #[test]
    fn consistent_hash_is_independent_of_candidate_input_order() {
        let program = identity("program-a");
        let first = vec![
            candidate("rank-1", 0, 0.0, 100),
            candidate("rank-0", 0, 0.0, 100),
        ];
        let second = vec![
            candidate("rank-0", 0, 0.0, 100),
            candidate("rank-1", 0, 0.0, 100),
        ];
        let mut left = ProgramBindings::new(ProgramBindingStrategy::ConsistentHash, 160);
        let mut right = ProgramBindings::new(ProgramBindingStrategy::ConsistentHash, 160);
        assert_eq!(
            left.bind(&program, &first, None),
            right.bind(&program, &second, None)
        );
    }

    #[test]
    fn cache_aware_binding_learns_only_after_committed_dispatch() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::CacheAware, 160);
        let candidates = vec![
            candidate("rank-0", 0, 10.0, 100),
            candidate("rank-1", 0, 10.0, 100),
        ];
        let first = identity("program-a");
        let first_target = bindings
            .bind(&first, &candidates, Some("shared first"))
            .unwrap();
        let first_ref = ProgramRef::new("model".into(), "program-a".into(), 1);
        bindings.commit_placement(&first_ref, "shared first", &first_target);
        assert_eq!(
            bindings
                .bind(&identity("program-b"), &candidates, Some("shared second"))
                .as_deref(),
            Some(first_target.as_str())
        );
    }

    #[test]
    fn cache_aware_prefers_immediately_admissible_candidates() {
        let mut bindings = ProgramBindings::new(ProgramBindingStrategy::CacheAware, 160);
        let mut full = candidate("rank-a", 1, 90.0, 100);
        full.immediately_admissible = false;
        let available = candidate("rank-b", 0, 0.0, 100);
        bindings.commit_placement(
            &ProgramRef::new("model".into(), "owner".into(), 1),
            "shared-prefix/first",
            "rank-a",
        );
        assert_eq!(
            bindings
                .bind(
                    &identity("program-b"),
                    &[full, available],
                    Some("shared-prefix/second")
                )
                .as_deref(),
            Some("rank-b")
        );
    }
}
