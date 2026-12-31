//! Queued and active charges share one lock. A lease is tied to its
//! registration and cannot withdraw work from a replacement at the same URL.
use super::{Loads, PdEndpoint, PdLoadManager, PdReadLoad, Stage, StageLoad};
use crate::core::{Worker, WorkerRegistry};
use crate::policies::pd::ProgramPick;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, Weak};

#[derive(Debug)]
struct Waiting {
    registry: Weak<WorkerRegistry>,
    worker: Weak<dyn Worker>,
    generation: Arc<()>,
    requests: usize,
    unknown: usize,
    tokens: u64,
}

impl Waiting {
    fn live(&self) -> bool {
        self.registry
            .upgrade()
            .zip(self.worker.upgrade())
            .is_some_and(|(registry, worker)| registry.is_current(&worker))
    }
}

#[derive(Default, Debug)]
pub(in crate::routers::http) struct ProgramLoads {
    pub(super) active: Loads,
    queued: HashMap<PdEndpoint, Waiting>,
}

impl PdReadLoad for ProgramLoads {
    fn last_decode_dispatch_at(&self, endpoint: &PdEndpoint) -> Option<std::time::Instant> {
        self.active.last_decode_dispatch_at(endpoint)
    }

    fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
        self.active.active_endpoints().chain(
            self.queued
                .iter()
                .filter(|(_, q)| q.live())
                .map(|(endpoint, _)| (Stage::Prefill, endpoint)),
        )
    }

    fn sample(&self, stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
        let active = self.active.sample(stage, endpoint);
        if stage != Stage::Prefill {
            return active;
        }
        let Some(waiting) = self.queued.get(endpoint).filter(|q| q.live()) else {
            return active;
        };
        StageLoad {
            requests: active.requests + waiting.requests,
            tokens: active
                .tokens
                .filter(|_| waiting.unknown == 0)
                .map(|tokens| tokens.saturating_add(waiting.tokens)),
        }
    }
}

/// Dropping an unconsumed lease rolls back just this charge.
#[derive(Debug)]
pub(in crate::routers::http) struct QueuedPrefill {
    ledger: Arc<Mutex<ProgramLoads>>,
    worker: Weak<dyn Worker>,
    endpoint: PdEndpoint,
    generation: Option<Arc<()>>,
    tokens: Option<u64>,
}

impl QueuedPrefill {
    fn withdraw(&mut self, loads: &mut ProgramLoads) -> Option<()> {
        let generation = self.generation.take()?;
        let queue = loads.queued.get_mut(&self.endpoint)?;
        if !Arc::ptr_eq(&queue.generation, &generation) {
            return None;
        }
        let live = queue.live();
        queue.requests -= 1;
        if let Some(tokens) = self.tokens {
            queue.tokens -= tokens;
        } else {
            queue.unknown -= 1;
        }
        if queue.requests == 0 || !live {
            loads.queued.remove(&self.endpoint);
        }
        live.then_some(())
    }

    pub(super) fn activate(
        &mut self,
        ledger: &Arc<Mutex<ProgramLoads>>,
        loads: &mut ProgramLoads,
        worker: &Arc<dyn Worker>,
    ) -> Option<()> {
        if !Arc::ptr_eq(&self.ledger, ledger)
            || !self.worker.ptr_eq(&Arc::downgrade(worker))
            || !worker.is_available()
        {
            return None;
        }
        self.withdraw(loads)
    }
}

impl Drop for QueuedPrefill {
    fn drop(&mut self) {
        if self.generation.is_some() {
            let ledger = self.ledger.clone();
            self.withdraw(&mut ledger.lock());
        }
    }
}

impl PdLoadManager {
    /// Price against live load and publish the reservation in one critical
    /// section. Validation guards held by the caller outlive the closure.
    pub(in crate::routers::http) fn reserve_prefill(
        &self,
        workers: &[Arc<dyn Worker>],
        registry: &Arc<WorkerRegistry>,
        select: impl FnOnce(&ProgramLoads) -> Option<ProgramPick>,
    ) -> Option<(ProgramPick, QueuedPrefill)> {
        let mut loads = self.loads.lock();
        if !workers
            .iter()
            .all(|worker| worker.is_available() && registry.is_current(worker))
        {
            return None;
        }
        let pick = select(&loads)?;
        let worker = workers.get(pick.index)?;
        // Selection can outlive a registration even while the load ledger is locked.
        if !registry.is_current(worker) || !worker.is_available() {
            return None;
        }
        let endpoint = PdEndpoint::for_worker(worker.as_ref());
        if loads.queued.get(&endpoint).is_some_and(|q| !q.live()) {
            loads.queued.remove(&endpoint);
        }
        let queue = loads
            .queued
            .entry(endpoint.clone())
            .or_insert_with(|| Waiting {
                registry: Arc::downgrade(registry),
                worker: Arc::downgrade(worker),
                generation: Arc::new(()),
                requests: 0,
                unknown: 0,
                tokens: 0,
            });
        if let Some(tokens) = pick.missing_tokens {
            queue.tokens = queue.tokens.checked_add(tokens)?;
        } else {
            queue.unknown += 1;
        }
        queue.requests += 1;
        let lease = QueuedPrefill {
            ledger: self.loads.clone(),
            worker: Arc::downgrade(worker),
            generation: Some(queue.generation.clone()),
            endpoint,
            tokens: pick.missing_tokens,
        };
        Some((pick, lease))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::super::ProgramWork;
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            url.into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))
    }

    fn reserve(
        manager: &PdLoadManager,
        worker: &Arc<dyn Worker>,
        registry: &Arc<WorkerRegistry>,
        tokens: Option<u64>,
    ) -> QueuedPrefill {
        manager
            .reserve_prefill(std::slice::from_ref(worker), registry, |_| {
                Some(ProgramPick {
                    index: 0,
                    missing_tokens: tokens,
                    context_tokens: Some(32),
                })
            })
            .unwrap()
            .1
    }

    #[test]
    fn unreserved_prefill_charges_known_work_and_tracks_progress() {
        let manager = PdLoadManager::default();
        let p = worker("http://p");
        let endpoint = PdEndpoint::for_worker(p.as_ref());
        let sample = || manager.loads.lock().sample(Stage::Prefill, &endpoint);
        let work = ProgramWork {
            missing_tokens: Some(11),
            context_tokens: Some(32),
        };
        let attempt = manager
            .admit_program_if(p, worker("http://d"), false, None, None, work, |_, _| {
                Some(())
            })
            .unwrap();
        assert_eq!(sample().tokens, Some(11));
        attempt.apply_prefill_progress(4);
        assert_eq!(sample().tokens, Some(4));
        attempt.finish_prefill();
        assert_eq!(sample().requests, 0);
        assert_eq!(sample().tokens, Some(0));
    }

    #[test]
    fn queued_prefill_activation_is_a_transfer_and_drop_preserves_the_other_request() {
        let manager = PdLoadManager::default();
        let p = worker("http://p");
        let d = worker("http://d");
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(p.clone());
        let endpoint = PdEndpoint::for_worker(p.as_ref());
        let sample = || {
            let StageLoad { requests, tokens } =
                manager.loads.lock().sample(Stage::Prefill, &endpoint);
            (requests, tokens)
        };
        let first = reserve(&manager, &p, &registry, Some(16));
        let second = reserve(&manager, &p, &registry, Some(4));
        assert_eq!(p.load(), 0);
        assert_eq!(sample(), (2, Some(20)));
        let attempt = manager
            .admit_program_if(
                p.clone(),
                d.clone(),
                false,
                None,
                Some(first),
                ProgramWork {
                    context_tokens: Some(32),
                    missing_tokens: Some(7),
                },
                |_, _| Some(()),
            )
            .unwrap();
        assert_eq!(sample(), (2, Some(4 + 7)));
        assert_eq!((p.load(), d.load()), (1, 1));
        let unpriced = reserve(&manager, &p, &registry, None);
        assert_eq!(sample(), (3, None));
        drop(unpriced);
        attempt.finish_prefill();
        attempt.finish_prefill();
        assert_eq!(sample(), (1, Some(4)));
        assert_eq!((p.load(), d.load()), (0, 1));
        drop(second);
        drop(attempt);
        assert_eq!(sample(), (0, Some(0)));
        assert!(manager.snapshot().is_empty());
        assert!(manager.loads.lock().queued.is_empty());
    }

    #[test]
    fn queued_prefill_rejects_replacement_without_debiting_the_new_worker() {
        let manager = PdLoadManager::default();
        let registry = Arc::new(WorkerRegistry::new());
        let old = worker("http://p");
        let new = worker("http://p");
        registry.register(old.clone());
        let stale = reserve(&manager, &old, &registry, Some(4));
        registry.register(new.clone());
        assert_eq!(
            manager
                .loads
                .lock()
                .sample(Stage::Prefill, &PdEndpoint::for_worker(new.as_ref()))
                .requests,
            0
        );
        let current = reserve(&manager, &new, &registry, Some(12));
        assert!(manager
            .admit_program_if(
                old,
                worker("http://d"),
                false,
                None,
                Some(stale),
                Default::default(),
                |_, _| Some(())
            )
            .is_none());
        assert!(manager.snapshot().is_empty());
        assert_eq!(
            manager
                .loads
                .lock()
                .sample(Stage::Prefill, &PdEndpoint::for_worker(new.as_ref()))
                .requests,
            1
        );
        drop(current);
        assert!(manager.loads.lock().queued.is_empty());
    }
}
