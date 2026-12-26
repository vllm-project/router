//! Policy-local state for one scheduler. Neither the cursor nor the policy
//! mutex crosses the interface. A confirmed proposal advances exactly once.

use super::policy::RoundRobinBinding;
use crate::program_core::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramIdentity};
use parking_lot::Mutex;

#[derive(Debug)]
pub(crate) struct BindingSelector {
    policy: Mutex<Box<dyn ProgramBindingPolicy>>,
    decode: Mutex<RoundRobinBinding>,
}

pub(crate) struct Recommendation {
    pub(crate) target: String,
    check: Check,
}

enum Check {
    Cursor(usize),
    Registration {
        current: Box<dyn FnOnce(&str) -> bool + Send>,
        rotation: Option<Vec<String>>,
    },
}

impl Recommendation {
    /// Recheck the scored registration under the admission lock, without rerunning KV lookup.
    pub(crate) fn external(
        target: String,
        current: impl FnOnce() -> bool + Send + 'static,
    ) -> Self {
        Self {
            target,
            check: Check::Registration {
                current: Box::new(move |_| current()),
                rotation: None,
            },
        }
    }

    /// A multi-rank Decode comparison consumes one turn on successful binding,
    /// even when it yields a unique minimum. A sole eligible rank skips rotation.
    pub(crate) fn decode(
        mut best: Vec<String>,
        multiple_ranks: bool,
        current: impl FnOnce(&str) -> bool + Send + 'static,
    ) -> Option<Self> {
        Some(Self {
            target: best.pop()?,
            check: Check::Registration {
                current: Box::new(current),
                rotation: multiple_ranks.then_some(best),
            },
        })
    }
}

impl BindingSelector {
    pub(crate) fn new(policy: Box<dyn ProgramBindingPolicy>) -> Self {
        Self {
            policy: Mutex::new(policy),
            decode: Mutex::default(),
        }
    }

    pub(crate) fn select_legacy(
        &self,
        identity: &ProgramIdentity,
        candidates: &[ProgramBindingCandidate],
        text: Option<&str>,
    ) -> Option<String> {
        self.policy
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
        let mut policy = self.policy.lock();
        let check = Check::Cursor(policy.cursor(identity.model_pool()));
        policy
            .recommend(identity, candidates, text)
            .map(|target| Recommendation { target, check })
    }

    /// Revalidate and advance a built-in cursor only on successful admission.
    pub(crate) fn commit_if(
        &self,
        model: &str,
        proposal: Recommendation,
        commit: impl FnOnce(&str) -> bool,
    ) -> bool {
        let cursor = match proposal.check {
            Check::Registration { current, rotation } => {
                let Some(tied) = rotation else {
                    return current(&proposal.target) && commit(&proposal.target);
                };
                // Choose under the same lock as commit so independent scorers
                // need no extra retry just because another binding finished.
                let mut decode = self.decode.lock();
                let index = decode.cursor(model) % (tied.len() + 1);
                let target = tied.get(index).unwrap_or(&proposal.target);
                if !current(target) || !commit(target) {
                    return false;
                }
                decode.confirm(model);
                return true;
            }
            Check::Cursor(cursor) => cursor,
        };
        let mut policy = self.policy.lock();
        if policy.cursor(model) != cursor || !commit(&proposal.target) {
            return false;
        }
        policy.confirm(model);
        true
    }

    pub(crate) fn dispatched(&self, model: &str, text: &str, target: &str) {
        self.policy.lock().commit_placement(model, text, target);
    }

    pub(crate) fn remove_target(&self, model: &str, target: &str) {
        self.policy.lock().remove_target(model, target);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
impl BindingSelector {
    pub(crate) fn cursor(&self, pool: &str) -> usize {
        self.policy.lock().cursor(pool)
    }

    pub(crate) fn install_test_policy(&self, policy: Box<dyn ProgramBindingPolicy>) {
        *self.policy.lock() = policy;
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn decode_ties_rotate_per_model_only_after_binding() {
    let selector = BindingSelector::new(Box::<RoundRobinBinding>::default());
    let tied = |valid| {
        Recommendation::decode(vec!["d0".into(), "d1".into()], true, move |_| valid).unwrap()
    };
    let first = tied(true);
    let concurrent = tied(true);
    assert!(!selector.commit_if("m", tied(false), |_| unreachable!()));
    assert!(!selector.commit_if("m", tied(true), |_| false));
    let sole = Recommendation::decode(vec!["d1".into()], false, |_| true).unwrap();
    assert!(selector.commit_if("m", sole, |target| target == "d1"));
    assert!(selector.commit_if("m", first, |target| target == "d0"));
    assert!(selector.commit_if("other", tied(true), |target| target == "d0"));
    assert!(selector.commit_if("m", concurrent, |target| target == "d1"));
    let unique = Recommendation::decode(vec!["d0".into()], true, |_| true).unwrap();
    assert!(selector.commit_if("m", unique, |_| true));
    assert!(selector.commit_if("m", tied(true), |target| target == "d1"));
    assert_eq!(selector.cursor("m"), 0);
}
