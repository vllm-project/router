//! Policy-local state for one scheduler. The policy mutex never crosses the interface.

use crate::program_scheduling::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramIdentity};
use parking_lot::Mutex;

#[derive(Debug)]
pub(crate) struct BindingSelector(Mutex<Box<dyn ProgramBindingPolicy>>);

impl BindingSelector {
    pub(crate) fn new(policy: Box<dyn ProgramBindingPolicy>) -> Self {
        Self(Mutex::new(policy))
    }

    pub(crate) fn select_legacy(
        &self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        text: Option<&str>,
    ) -> Option<String> {
        self.0
            .lock()
            .select(identity, candidates, text)
            .filter(|target| candidates.iter().any(|c| &c.target_id == target))
    }

    pub(crate) fn dispatched(&self, model: &str, text: &str, target: &str) {
        self.0.lock().commit_placement(model, text, target);
    }

    pub(crate) fn remove_target(&self, model: &str, target: &str) {
        self.0.lock().remove_target(model, target);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
impl BindingSelector {
    pub(crate) fn install_test_policy(&self, policy: Box<dyn ProgramBindingPolicy>) {
        *self.0.lock() = policy;
    }
}
