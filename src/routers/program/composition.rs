//! The router combines an admission ledger and a separate initial placement policy.

use super::ProgramScheduler;
use crate::program_scheduling::binding::initial_policy;
use crate::program_scheduling::{ProgramBindingStrategy, ProgramBindings, ProgramSchedulerConfig};

impl ProgramBindings {
    /// Construct a standalone binding table with the requested initial policy.
    pub fn new(strategy: ProgramBindingStrategy, hash_virtual_nodes: u32) -> Self {
        Self::with_policy(initial_policy(strategy, hash_virtual_nodes))
    }
}

impl ProgramScheduler {
    /// Construct an opt-in scheduler without changing native Router policy.
    pub fn new(config: ProgramSchedulerConfig) -> Self {
        let selector = initial_policy(config.binding_strategy, config.hash_virtual_nodes);
        Self::with_policy(config, selector)
    }
}
