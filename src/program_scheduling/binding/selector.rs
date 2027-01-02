//! Legacy policies select at arrival. Only Decode ties rotate at commit.
use crate::program_core::{ProgramBindingCandidate, ProgramBindingPolicy, ProgramIdentity};
use parking_lot::Mutex;
use std::collections::HashMap;

#[derive(Debug)]
pub(crate) struct BindingSelector {
    policy: Mutex<Box<dyn ProgramBindingPolicy>>,
    decode: Mutex<HashMap<String, usize>>,
}

pub(crate) struct Recommendation {
    pub(crate) target: String,
    current: Box<dyn FnOnce(&str) -> bool + Send>,
    rotation: Option<Vec<String>>,
}

impl Recommendation {
    /// Recheck the scored registration under the admission lock, without rerunning KV lookup.
    pub(crate) fn external(
        target: String,
        current: impl FnOnce() -> bool + Send + 'static,
    ) -> Self {
        Self {
            target,
            current: Box::new(move |_| current()),
            rotation: None,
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
            current: Box::new(current),
            rotation: multiple_ranks.then_some(best),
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

    pub(crate) fn commit_if(
        &self,
        model: &str,
        proposal: Recommendation,
        commit: impl FnOnce(&str) -> bool,
    ) -> bool {
        let Some(tied) = proposal.rotation else {
            return (proposal.current)(&proposal.target) && commit(&proposal.target);
        };
        // Concurrent scorers can finish in either order. Only committed
        // multi-rank comparisons advance this model's rotation.
        let mut decode = self.decode.lock();
        let next = decode.get(model).copied().unwrap_or_default();
        let target = tied
            .get(next % (tied.len() + 1))
            .unwrap_or(&proposal.target);
        if !(proposal.current)(target) || !commit(target) {
            return false;
        }
        decode.insert(model.to_owned(), next.wrapping_add(1));
        true
    }

    pub(crate) fn dispatched(&self, model: &str, text: &str, target: &str) {
        self.policy.lock().commit_placement(model, text, target);
    }

    pub(crate) fn remove_target(&self, model: &str, target: &str) {
        self.policy.lock().remove_target(model, target);
    }

    pub(crate) fn estimated_cached_tokens(
        &self,
        pool: &str,
        text: &str,
        target: &str,
        total: usize,
    ) -> usize {
        let ratio = self.policy.lock().prefix_match_rate(pool, text, target);
        if ratio.is_finite() {
            ((total as f64 * ratio.clamp(0.0, 1.0)).floor() as usize).min(total)
        } else {
            0
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
impl BindingSelector {
    pub(crate) fn install_test_policy(&self, policy: Box<dyn ProgramBindingPolicy>) {
        *self.policy.lock() = policy;
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
#[test]
fn decode_ties_rotate_per_model_only_after_binding() {
    let selector = BindingSelector::new(super::initial_policy(
        super::ProgramBindingStrategy::KvAware,
        160,
    ));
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
}
