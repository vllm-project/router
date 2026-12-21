//! Long-lived home bindings. Never stores a runtime placement or policy state.

use crate::program_scheduling::ProgramIdentity;
use std::collections::HashMap;

#[derive(Debug, Default)]
pub(super) struct BindingTable {
    bindings: HashMap<ProgramBindingKey, String>,
}

impl BindingTable {
    pub(super) fn commit(&mut self, identity: &ProgramIdentity, target: &str) {
        self.bindings
            .insert(ProgramBindingKey::from(identity), target.to_owned());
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
