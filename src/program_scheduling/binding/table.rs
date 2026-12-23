//! Long-lived home bindings. Never stores a runtime placement or policy state.

use super::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramIdentity, ProgramRef};
use std::collections::HashMap;

#[derive(Debug, Default)]
pub(crate) struct BindingTable {
    bindings: HashMap<ProgramBindingKey, String>,
}

impl BindingTable {
    /// Return an existing binding, or establish one for a new generation.
    pub fn bind(
        &mut self,
        policy: &mut dyn ProgramBindingPolicy,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        routing_text: Option<&str>,
    ) -> Option<String> {
        let key = ProgramBindingKey::from(identity);
        if let Some(target_id) = self.bindings.get(&key) {
            if candidates
                .iter()
                .any(|candidate| candidate.target_id == *target_id)
            {
                return Some(target_id.clone());
            }
        }
        let mut ordered = candidates.to_vec();
        ordered.sort_by(|left, right| left.target_id.cmp(&right.target_id));
        let target_id = policy.select(identity, &ordered, routing_text)?;
        self.bindings.insert(key, target_id.clone());
        Some(target_id)
    }

    /// Look up the home backend without making a new policy decision.
    pub fn binding(&self, identity: &ProgramIdentity) -> Option<&str> {
        self.bindings
            .get(&ProgramBindingKey::from(identity))
            .map(String::as_str)
    }

    /// Release the binding for one Program generation.
    pub fn release(&mut self, identity: &ProgramIdentity) -> Option<String> {
        self.bindings.remove(&ProgramBindingKey::from(identity))
    }

    /// Release by exact runtime reference after lifecycle termination.
    pub(crate) fn release_program(&mut self, program: &ProgramRef) -> Option<String> {
        self.bindings.remove(&ProgramBindingKey {
            model_pool: program.model_pool().to_string(),
            program_id: program.program_id().to_string(),
        })
    }

    /// Invalidate bindings whose backend disappeared from discovery.
    ///
    /// The scheduler may rebind the returned Programs using its normal target
    /// synchronization path. This method never chooses a resume placement.
    pub fn remove_target(&mut self, target_id: &str) -> usize {
        let previous_len = self.bindings.len();
        self.bindings.retain(|_, bound| bound != target_id);
        previous_len - self.bindings.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProgramBindingKey {
    model_pool: String,
    program_id: String,
}

impl From<&ProgramIdentity> for ProgramBindingKey {
    fn from(identity: &ProgramIdentity) -> Self {
        Self {
            model_pool: identity.model_pool().to_string(),
            program_id: identity.program_id().to_string(),
        }
    }
}
