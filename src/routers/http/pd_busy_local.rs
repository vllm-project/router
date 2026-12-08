//! At most one guarded local prefill may enter a non-idle D rank before its first output.
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[derive(Debug)]
pub(super) struct BusyLocalPrefill {
    max_requests: usize,
    max_tokens: usize,
    ranks: Mutex<HashMap<String, Weak<Semaphore>>>,
}

impl BusyLocalPrefill {
    pub(super) fn new(max_requests: usize, max_tokens: usize) -> Self {
        Self { max_requests, max_tokens, ranks: Mutex::new(HashMap::new()) }
    }

    pub(super) fn try_reserve(&self, target: &str, other_requests: usize, missing_tokens: usize)
        -> Option<(OwnedSemaphorePermit, usize)> {
        if self.max_tokens == 0 || other_requests >= self.max_requests || missing_tokens > self.max_tokens {
            return None;
        }
        let mut ranks = self.ranks.lock();
        ranks.retain(|_, rank| rank.strong_count() > 0);
        let entry = ranks.entry(target.to_owned()).or_default();
        let rank = entry.upgrade().unwrap_or_else(|| {
            let rank = Arc::new(Semaphore::new(1));
            *entry = Arc::downgrade(&rank);
            rank
        });
        rank.try_acquire_owned().ok().map(|permit| (permit, self.max_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::BusyLocalPrefill;

    #[test]
    fn restricts_actual_token_cap_and_one_local_prefill_per_rank() {
        let gate = BusyLocalPrefill::new(28, 512);
        let a = gate.try_reserve("D0", 27, 512).unwrap();
        assert_eq!(a.1, 512);
        assert!(gate.try_reserve("D0", 3, 16).is_none());
        assert!(gate.try_reserve("D1", 3, 16).is_some());
        drop(a);
        assert!(gate.try_reserve("D0", 27, 512).is_some());
        assert!(gate.try_reserve("D0", 28, 16).is_none());
        assert!(gate.try_reserve("D0", 3, 513).is_none());
        assert!(BusyLocalPrefill::new(0,0).try_reserve("D0", 0, 0).is_none());
    }
}
