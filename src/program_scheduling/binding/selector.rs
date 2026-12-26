//! Policy-local state for one scheduler. Neither the cursor nor the policy
//! mutex crosses the interface. A confirmed proposal advances exactly once.

use crate::program_core::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramIdentity};
use parking_lot::Mutex;

#[derive(Debug)]
pub(crate) struct BindingSelector(Mutex<Box<dyn ProgramBindingPolicy>>);

pub(crate) struct Recommendation {
    target: String,
    cursor: Option<usize>,
}

impl Recommendation {
    /// An external KV ranking did not consume a built-in policy decision.
    pub(crate) fn external(target: String) -> Self {
        Self {
            target,
            cursor: None,
        }
    }
}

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

    pub(crate) fn recommend(
        &self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        text: Option<&str>,
    ) -> Option<Recommendation> {
        let mut policy = self.0.lock();
        let cursor = Some(policy.cursor(identity.model_pool()));
        policy
            .recommend(identity, candidates, text)
            .map(|target| Recommendation { target, cursor })
    }

    /// Revalidate and advance a built-in cursor only on successful admission.
    pub(crate) fn commit_if(
        &self,
        model: &str,
        proposal: Recommendation,
        commit: impl FnOnce(&str) -> bool,
    ) -> bool {
        let Some(cursor) = proposal.cursor else {
            return commit(&proposal.target);
        };
        let mut policy = self.0.lock();
        if policy.cursor(model) != cursor || !commit(&proposal.target) {
            return false;
        }
        policy.confirm(model);
        true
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
    pub(crate) fn cursor(&self, pool: &str) -> usize {
        self.0.lock().cursor(pool)
    }

    pub(crate) fn install_test_policy(&self, policy: Box<dyn ProgramBindingPolicy>) {
        *self.0.lock() = policy;
    }
}
