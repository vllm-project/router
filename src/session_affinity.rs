//! Hard session pin in front of a stateless policy.
//!
//! The module stores the worker for a session key. It calls the policy only
//! when that pin is missing, expired, or the worker is gone. `kv_aware`,
//! `sticky_least_loaded`, and the key-owner policies do not use it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::core::Worker;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffinityOutcome {
    NoSession,
    StickyHit,
    Bind,
    Rebind,
    RetryBypass,
}

#[derive(Debug, Clone, Copy)]
pub struct SessionCounts<'a> {
    counts: &'a HashMap<String, usize>,
}

impl<'a> SessionCounts<'a> {
    pub fn get(self, url: &str) -> usize {
        self.counts.get(url).copied().unwrap_or(0)
    }
}

#[derive(Debug)]
struct Pin {
    url: String,
    last_access: Instant,
}

/// Per-key lock. `finish_session` sets `aborted` and takes the binder out of
/// the map: a pick that is already running does not store its pin, and the
/// next request for that key gets a new binder instead of waiting on it.
#[derive(Debug)]
struct Binder {
    lock: Mutex<()>,
    aborted: AtomicBool,
}

/// Ordinary-session table for this module: pins, per-worker counts,
/// per-key binders, the deadline index, and the finish index.
#[derive(Debug, Default)]
struct SessionStore {
    pins: HashMap<String, Pin>,
    counts: HashMap<String, usize>,
    /// One lock per key so two first requests for that key cannot both bind.
    binders: HashMap<String, Arc<Binder>>,
    /// Soonest deadline first. A sticky hit moves one entry; it does not scan pins.
    expiry: BTreeMap<(Instant, String), ()>,
    /// Identity to every key that has a pin or a binder. Ordered, so
    /// `finish_session` reads `id` and the `id:*` range instead of every pin.
    by_identity: BTreeMap<String, HashSet<String>>,
}

impl SessionStore {
    fn binder(&mut self, key: &str) -> Arc<Binder> {
        if let Some(binder) = self.binders.get(key) {
            return Arc::clone(binder);
        }
        let binder = Arc::new(Binder {
            lock: Mutex::new(()),
            aborted: AtomicBool::new(false),
        });
        self.binders.insert(key.to_string(), Arc::clone(&binder));
        self.reindex(key);
        binder
    }

    /// Drop the map's binder when no request holds it and no pin needs it.
    fn release_idle_binder(&mut self, key: &str) {
        if !self.pins.contains_key(key)
            && self
                .binders
                .get(key)
                .is_some_and(|binder| Arc::strong_count(binder) == 1)
        {
            self.binders.remove(key);
        }
        self.reindex(key);
    }

    /// Keep `by_identity` equal to the keys of `pins` and `binders`.
    fn reindex(&mut self, key: &str) {
        let identity = identity_of(key);
        if self.pins.contains_key(key) || self.binders.contains_key(key) {
            self.by_identity
                .entry(identity)
                .or_default()
                .insert(key.to_string());
        } else if let Some(keys) = self.by_identity.get_mut(&identity) {
            keys.remove(key);
            if keys.is_empty() {
                self.by_identity.remove(&identity);
            }
        }
    }

    /// Keys for `session_id` and every `session_id:*` agent. `task-10` sorts
    /// between them and is outside both lookups.
    fn keys_of_session(&self, session_id: &str) -> Vec<String> {
        let agents = format!("{session_id}:")..format!("{session_id};");
        self.by_identity
            .get(session_id)
            .into_iter()
            .chain(self.by_identity.range(agents).map(|(_, keys)| keys))
            .flatten()
            .cloned()
            .collect()
    }
}

/// Pin key that keeps the identity source and the model pool.
///
/// `agent_hint` and a body `session_id` with the same text do not share a
/// worker. A turn for another model does not replace this pool's pin, because
/// that pool's worker is absent from the other candidate set.
pub fn pin_key(source: &str, program_id: &str, model: &str) -> String {
    format!(
        "{}|{}|{}",
        escape_segment(source),
        escape_segment(program_id),
        escape_segment(model)
    )
}

/// `%` and `|` are escaped so a session id can contain the separator.
fn escape_segment(segment: &str) -> String {
    segment.replace('%', "%25").replace('|', "%7C")
}

fn unescape_segment(segment: &str) -> String {
    segment.replace("%7C", "|").replace("%25", "%")
}

#[derive(Debug)]
pub struct SessionAffinity {
    enabled: bool,
    ttl: Duration,
    store: Mutex<SessionStore>,
}

impl SessionAffinity {
    pub fn off() -> Self {
        Self {
            enabled: false,
            ttl: Duration::from_secs(7200),
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn hard(ttl_secs: u64) -> Self {
        Self {
            enabled: true,
            ttl: Duration::from_secs(ttl_secs),
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Policies that already pin, or that own the key, stay outside this module.
    pub fn applies(policy_name: &str) -> bool {
        !matches!(
            policy_name,
            "kv_aware" | "consistent_hash" | "rendezvous_hash" | "sticky_least_loaded"
        )
    }

    pub fn active_sessions(&self, url: &str) -> usize {
        self.store
            .lock()
            .unwrap()
            .counts
            .get(url)
            .copied()
            .unwrap_or(0)
    }

    /// Release `session_id` and every `session_id:*` pin. `task-10` is kept.
    pub fn finish_session(&self, session_id: &str) -> usize {
        if !self.enabled {
            return 0;
        }
        let mut store = self.store.lock().unwrap();
        let mut released = 0;
        for key in store.keys_of_session(session_id) {
            if let Some(binder) = store.binders.remove(&key) {
                binder.aborted.store(true, Ordering::Release);
            }
            if let Some(pin) = store.pins.remove(&key) {
                store
                    .expiry
                    .remove(&(deadline(pin.last_access, self.ttl), key.clone()));
                decrement(&mut store.counts, &pin.url);
                released += 1;
            }
            store.reindex(&key);
        }
        released
    }

    pub fn route<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        rank_by_sessions: bool,
        first_pick: F,
    ) -> Option<(usize, AffinityOutcome)>
    where
        F: FnOnce(SessionCounts<'_>) -> Option<usize>,
    {
        if !self.enabled {
            let idx = first_pick(SessionCounts {
                counts: &HashMap::new(),
            })?;
            return Some((idx, AffinityOutcome::NoSession));
        }
        let Some(key) = key.filter(|key| !key.is_empty()) else {
            {
                let mut store = self.store.lock().unwrap();
                evict_expired(&mut store, self.ttl, Instant::now());
            }
            // An unkeyed request never takes a pin. Only least_load reads a
            // load here, and that load is the worker's in-flight count.
            let loads = if rank_by_sessions {
                worker_loads(workers)
            } else {
                HashMap::new()
            };
            let idx = first_pick(SessionCounts { counts: &loads })?;
            return Some((idx, AffinityOutcome::NoSession));
        };

        let binder = {
            let mut store = self.store.lock().unwrap();
            evict_expired(&mut store, self.ttl, Instant::now());
            store.binder(key)
        };
        let _bind = binder.lock.lock().unwrap();

        let now = Instant::now();
        {
            let mut store = self.store.lock().unwrap();
            evict_expired(&mut store, self.ttl, now);
            if let Some(url) = live_url(&store, key, workers) {
                if excluded.iter().any(|item| item == &url) {
                    let counts = if rank_by_sessions {
                        store.counts.clone()
                    } else {
                        HashMap::new()
                    };
                    drop(store);
                    let idx = first_pick(SessionCounts { counts: &counts })?;
                    return Some((idx, AffinityOutcome::RetryBypass));
                }
                if let Some(idx) = workers.iter().position(|worker| worker.url() == url) {
                    touch(&mut store, key, self.ttl, now);
                    return Some((idx, AffinityOutcome::StickyHit));
                }
            }
        }

        let (counts, had_pin) = {
            let store = self.store.lock().unwrap();
            let counts = if rank_by_sessions {
                store.counts.clone()
            } else {
                HashMap::new()
            };
            (counts, store.pins.contains_key(key))
        };
        let Some(idx) = first_pick(SessionCounts { counts: &counts }) else {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return None;
        };
        let Some(url) = workers.get(idx).map(|worker| worker.url().to_string()) else {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return None;
        };
        // The abort flag and the insert share this lock. finish_session can
        // return while first_pick is still running; the request keeps this
        // worker, and the pin is not put back for the rest of the TTL.
        if !self.store(&binder, key, &url, Instant::now()) {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return Some((idx, AffinityOutcome::NoSession));
        }
        Some((
            idx,
            if had_pin {
                AffinityOutcome::Rebind
            } else {
                AffinityOutcome::Bind
            },
        ))
    }

    /// Returns false when `finish_session` already aborted this binder.
    fn store(&self, binder: &Binder, key: &str, url: &str, now: Instant) -> bool {
        let mut store = self.store.lock().unwrap();
        if binder.aborted.load(Ordering::Acquire) {
            return false;
        }
        if let Some(previous) = store.pins.get(key).map(|pin| pin.last_access) {
            store
                .expiry
                .remove(&(deadline(previous, self.ttl), key.to_string()));
        }
        if let Some(previous) = store.pins.insert(
            key.to_string(),
            Pin {
                url: url.to_string(),
                last_access: now,
            },
        ) {
            if previous.url != url {
                decrement(&mut store.counts, &previous.url);
                *store.counts.entry(url.to_string()).or_insert(0) += 1;
            }
        } else {
            *store.counts.entry(url.to_string()).or_insert(0) += 1;
        }
        store
            .expiry
            .insert((deadline(now, self.ttl), key.to_string()), ());
        store.reindex(key);
        true
    }

    /// A failed first pick must not leave a binder behind: expiry only walks
    /// pins, so nothing else would ever drop it.
    fn drop_unused_binder(&self, key: &str, binder: Arc<Binder>) {
        drop(binder);
        self.store.lock().unwrap().release_idle_binder(key);
    }
}

fn worker_loads(workers: &[Arc<dyn Worker>]) -> HashMap<String, usize> {
    workers
        .iter()
        .map(|worker| (worker.url().to_string(), worker.load()))
        .collect()
}

fn live_url(store: &SessionStore, key: &str, workers: &[Arc<dyn Worker>]) -> Option<String> {
    let pin = store.pins.get(key)?;
    let live = workers
        .iter()
        .any(|worker| worker.url() == pin.url && worker.is_healthy() && worker.is_available());
    live.then(|| pin.url.clone())
}

fn deadline(last_access: Instant, ttl: Duration) -> Instant {
    last_access.checked_add(ttl).unwrap_or(last_access)
}

fn touch(store: &mut SessionStore, key: &str, ttl: Duration, now: Instant) {
    let Some(previous) = store.pins.get(key).map(|pin| pin.last_access) else {
        return;
    };
    store
        .expiry
        .remove(&(deadline(previous, ttl), key.to_string()));
    let pin = store.pins.get_mut(key).expect("pin present");
    pin.last_access = now;
    store
        .expiry
        .insert((deadline(now, ttl), key.to_string()), ());
}

fn evict_expired(store: &mut SessionStore, ttl: Duration, now: Instant) {
    while let Some((&(when, _), _)) = store.expiry.first_key_value() {
        if when > now {
            break;
        }
        let ((when, key), _) = store.expiry.pop_first().expect("expiry entry");
        let Some(previous) = store.pins.get(&key).map(|pin| pin.last_access) else {
            continue;
        };
        if deadline(previous, ttl) != when {
            continue;
        }
        let pin = store.pins.remove(&key).expect("pin present");
        decrement(&mut store.counts, &pin.url);
        store.release_idle_binder(&key);
    }
}

/// Identity is the middle segment of `source|identity|model`. A key written
/// before the model segment still uses everything after the source.
fn identity_of(pin: &str) -> String {
    let rest = pin.split_once('|').map(|(_, rest)| rest).unwrap_or(pin);
    let id = rest.split_once('|').map(|(id, _)| id).unwrap_or(rest);
    unescape_segment(id)
}

fn decrement(counts: &mut HashMap<String, usize>, url: &str) {
    if let Some(count) = counts.get_mut(url) {
        *count = count.saturating_sub(1);
        if *count == 0 {
            counts.remove(url);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn pool(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).to_string(), WorkerType::Regular))
                    as Arc<dyn Worker>
            })
            .collect()
    }

    fn assert_index_matches(affinity: &SessionAffinity) {
        let store = affinity.store.lock().unwrap();
        let indexed: HashSet<&String> = store.by_identity.values().flatten().collect();
        let held: HashSet<&String> = store.pins.keys().chain(store.binders.keys()).collect();
        assert_eq!(indexed, held);
        for (identity, keys) in &store.by_identity {
            assert!(!keys.is_empty());
            assert!(keys.iter().all(|key| &identity_of(key) == identity));
        }
    }

    #[test]
    fn hard_pin_calls_the_policy_once_per_key() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let calls = AtomicUsize::new(0);
        let pick = |_: SessionCounts<'_>| {
            calls.fetch_add(1, Ordering::SeqCst);
            Some(1)
        };
        let (first, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, pick)
            .unwrap();
        assert_eq!((first, outcome), (1, AffinityOutcome::Bind));
        let (second, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| {
                panic!("policy called again")
            })
            .unwrap();
        assert_eq!((second, outcome), (1, AffinityOutcome::StickyHit));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(affinity.active_sessions("http://w1:8000"), 1);
    }

    #[test]
    fn round_robin_first_pick_sticks_for_the_same_session() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let cursor = AtomicUsize::new(0);
        let pick = || {
            affinity.route(Some("chat"), &workers, &[], false, |_| {
                Some(cursor.fetch_add(1, Ordering::SeqCst) % 2)
            })
        };
        assert_eq!(pick().unwrap().0, 0);
        assert_eq!(pick().unwrap().0, 0);
        assert_eq!(cursor.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn least_load_first_pick_sees_active_session_counts() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("a"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, _) = affinity
            .route(Some("b"), &workers, &[], true, |counts| {
                let loads = vec![
                    (0, counts.get("http://w0:8000")),
                    (1, counts.get("http://w1:8000")),
                ];
                crate::policies::least_by_load(&loads)
            })
            .unwrap();
        assert_eq!(idx, 1);
    }

    #[test]
    fn retry_exclusion_does_not_move_the_pin() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(
                Some("task-1"),
                &workers,
                &["http://w0:8000".to_string()],
                false,
                |_| Some(1),
            )
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::RetryBypass));
        let (again, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| panic!("moved"))
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
    }

    #[test]
    fn finish_session_releases_the_key_and_its_agents() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        for key in ["task-1", "task-1:lead", "task-10"] {
            affinity
                .route(Some(key), &workers, &[], false, |_| Some(0))
                .unwrap();
        }
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 1);
        let (_idx, outcome) = affinity
            .route(Some("task-10"), &workers, &[], false, |_| {
                panic!("task-10 was released")
            })
            .unwrap();
        assert_eq!(outcome, AffinityOutcome::StickyHit);
    }

    #[test]
    fn disabled_module_does_not_store() {
        let affinity = SessionAffinity::off();
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
        assert_eq!(affinity.finish_session("task-1"), 0);
    }

    #[test]
    fn kv_aware_and_key_owners_do_not_apply() {
        assert!(!SessionAffinity::applies("kv_aware"));
        assert!(!SessionAffinity::applies("consistent_hash"));
        assert!(!SessionAffinity::applies("rendezvous_hash"));
        assert!(!SessionAffinity::applies("sticky_least_loaded"));
        assert!(SessionAffinity::applies("round_robin"));
        assert!(SessionAffinity::applies("random"));
        assert!(SessionAffinity::applies("least_load"));
        assert!(SessionAffinity::applies("power_of_two"));
        assert!(SessionAffinity::applies("cache_aware"));
    }

    #[test]
    fn expired_pins_do_not_inflate_least_load_counts() {
        let affinity = SessionAffinity::hard(0);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("a"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, _) = affinity
            .route(Some("b"), &workers, &[], true, |counts| {
                assert_eq!(counts.get("http://w0:8000"), 0);
                Some(1)
            })
            .unwrap();
        assert_eq!(idx, 1);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
        let store = affinity.store.lock().unwrap();
        assert!(!store.binders.contains_key("a"));
        assert!(store.binders.contains_key("b"));
        assert!(store.pins.contains_key("b"));
    }

    #[test]
    fn distinct_identity_sources_do_not_share_a_pin() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let body = pin_key("body_session", "task-1", "model-a");
        let hint = pin_key("agent_hint", "task-1", "model-a");
        affinity
            .route(Some(&body), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(Some(&hint), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
    }

    #[test]
    fn unkeyed_request_uses_worker_load_not_pin_count() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        for _ in 0..4 {
            workers[1].increment_load();
        }
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(None, &workers, &[], true, |counts| {
                let loads = vec![
                    (0, counts.get("http://w0:8000")),
                    (1, counts.get("http://w1:8000")),
                ];
                assert_eq!(loads[0].1, 0);
                assert_eq!(loads[1].1, 4);
                crate::policies::least_by_load(&loads)
            })
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
        assert_eq!(affinity.active_sessions("http://w0:8000"), 1);
        assert_eq!(affinity.active_sessions("http://w1:8000"), 0);
    }

    #[test]
    fn finish_during_first_pick_does_not_restore_the_pin() {
        let affinity = Arc::new(SessionAffinity::hard(7200));
        let (entered, entered_rx) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let running = Arc::clone(&affinity);
        let placed = std::thread::spawn(move || {
            let workers = pool(&["http://w0:8000"]);
            running.route(Some("task-1"), &workers, &[], false, |_| {
                entered.send(()).unwrap();
                release_rx.recv().unwrap();
                Some(0)
            })
        });
        entered_rx.recv().unwrap();
        assert_eq!(affinity.finish_session("task-1"), 0);
        release.send(()).unwrap();
        let (idx, outcome) = placed.join().unwrap().unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
        {
            let store = affinity.store.lock().unwrap();
            assert!(store.pins.is_empty());
            assert!(store.binders.is_empty());
        }
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
    }

    #[test]
    fn failed_first_picks_do_not_keep_binders() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        for i in 0..32 {
            assert!(affinity
                .route(Some(&format!("miss-{i}")), &workers, &[], false, |_| None)
                .is_none());
        }
        let store = affinity.store.lock().unwrap();
        assert!(store.binders.is_empty());
        assert!(store.pins.is_empty());
    }

    #[test]
    fn sticky_hit_does_not_drop_other_sessions() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        for i in 0..200 {
            affinity
                .route(Some(&format!("s{i}")), &workers, &[], false, |_| {
                    Some(i % 2)
                })
                .unwrap();
        }
        let (idx, outcome) = affinity
            .route(Some("s0"), &workers, &[], false, |_| {
                panic!("policy called again")
            })
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::StickyHit));
        assert_eq!(
            affinity.active_sessions("http://w0:8000") + affinity.active_sessions("http://w1:8000"),
            200
        );
        assert_eq!(affinity.store.lock().unwrap().expiry.len(), 200);
    }

    #[test]
    fn another_model_does_not_replace_the_pin() {
        let affinity = SessionAffinity::hard(7200);
        let both = pool(&["http://w0:8000", "http://w1:8000"]);
        let only_b = pool(&["http://w1:8000"]);
        let model_a = pin_key("body_session", "task-1", "model-a");
        let model_b = pin_key("body_session", "task-1", "model-b");
        let other = pin_key("body_session", "task-10", "model-a");
        affinity
            .route(Some(&model_a), &both, &[], false, |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(Some(&model_b), &only_b, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::Bind));
        let (idx, outcome) = affinity
            .route(Some(&model_a), &both, &[], false, |_| {
                panic!("model a moved")
            })
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::StickyHit));
        affinity
            .route(Some(&other), &both, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.active_sessions("http://w1:8000"), 1);
        assert_eq!(affinity.finish_session("task-10"), 1);
    }

    #[test]
    fn sticky_hit_moves_the_deadline() {
        let affinity = SessionAffinity::hard(10);
        let workers = pool(&["http://w0:8000"]);
        affinity
            .route(Some("s0"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let before = {
            let store = affinity.store.lock().unwrap();
            let pin = &store.pins["s0"];
            (pin.last_access, store.expiry.keys().next().unwrap().0)
        };
        std::thread::sleep(Duration::from_millis(30));
        affinity
            .route(Some("s0"), &workers, &[], false, |_| {
                panic!("policy called again")
            })
            .unwrap();
        let store = affinity.store.lock().unwrap();
        let pin = &store.pins["s0"];
        assert!(pin.last_access > before.0);
        assert_eq!(store.expiry.len(), 1);
        let deadline_at = store.expiry.keys().next().unwrap().0;
        assert!(deadline_at > before.1);
        assert_eq!(deadline_at, deadline(pin.last_access, affinity.ttl));
    }

    #[test]
    fn pipe_in_a_session_id_is_its_own_identity() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        let escaped = pin_key("body_session", "ses|sion", "model-b");
        let other = pin_key("body_session", "ses", "sion|model-b");
        assert_ne!(escaped, other);
        affinity
            .route(Some(&escaped), &workers, &[], false, |_| Some(0))
            .unwrap();
        let percent = pin_key("body_session", "100%", "m");
        affinity
            .route(Some(&percent), &workers, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!(affinity.finish_session("ses"), 0);
        assert_eq!(affinity.finish_session("ses|sion"), 1);
        assert_eq!(affinity.finish_session("100%"), 1);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
    }

    #[test]
    fn picks_that_ignore_counts_do_not_allocate_them() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        for _ in 0..4 {
            workers[1].increment_load();
        }
        affinity
            .route(Some("a"), &workers, &[], false, |_| Some(0))
            .unwrap();
        affinity
            .route(Some("b"), &workers, &[], false, |counts| {
                assert_eq!(counts.get("http://w0:8000"), 0);
                Some(1)
            })
            .unwrap();
        let (idx, outcome) = affinity
            .route(None, &workers, &[], false, |counts| {
                assert_eq!(counts.get("http://w1:8000"), 0);
                Some(0)
            })
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
    }

    #[test]
    fn finish_session_reads_only_that_session_and_its_agents() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        let ids = [
            "task-1",
            "task-1:lead",
            "task-1:lead:tool",
            "task-10",
            "task-1;x",
            "task-1-a",
            "task-",
        ];
        for id in ids {
            for model in ["model-a", "model-b"] {
                let key = pin_key("body_session", id, model);
                affinity
                    .route(Some(&key), &workers, &[], false, |_| Some(0))
                    .unwrap();
            }
        }
        for i in 0..1000 {
            let key = pin_key("x_session_id", &format!("other-{i}"), "model-a");
            affinity
                .route(Some(&key), &workers, &[], false, |_| Some(0))
                .unwrap();
        }
        assert_index_matches(&affinity);
        assert_eq!(affinity.finish_session("task-1:lead"), 4);
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.finish_session("task-1"), 0);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 1008);
        assert_index_matches(&affinity);
        let store = affinity.store.lock().unwrap();
        for id in ["task-10", "task-1;x", "task-1-a", "task-"] {
            assert_eq!(store.by_identity[id].len(), 2, "{id}");
        }
        assert!(!store.by_identity.contains_key("task-1"));
        assert!(!store.by_identity.contains_key("task-1:lead:tool"));
    }

    #[test]
    fn expiry_and_failed_picks_leave_the_index_in_step() {
        let affinity = SessionAffinity::hard(1);
        let workers = pool(&["http://w0:8000"]);
        for i in 0..8 {
            affinity
                .route(Some(&format!("s{i}")), &workers, &[], false, |_| Some(0))
                .unwrap();
            assert!(affinity
                .route(Some(&format!("miss{i}")), &workers, &[], false, |_| None)
                .is_none());
        }
        assert_index_matches(&affinity);
        assert_eq!(affinity.store.lock().unwrap().by_identity.len(), 8);
        std::thread::sleep(Duration::from_millis(1100));
        affinity
            .route(None, &workers, &[], false, |_| Some(0))
            .unwrap();
        assert_index_matches(&affinity);
        assert!(affinity.store.lock().unwrap().by_identity.is_empty());
    }

    #[test]
    fn a_request_after_finish_does_not_wait_for_the_finished_pick() {
        let affinity = Arc::new(SessionAffinity::hard(7200));
        let (entered, entered_rx) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let running = Arc::clone(&affinity);
        let finished = std::thread::spawn(move || {
            let workers = pool(&["http://w0:8000", "http://w1:8000"]);
            running.route(Some("task-1"), &workers, &[], false, |_| {
                entered.send(()).unwrap();
                release_rx.recv().unwrap();
                Some(0)
            })
        });
        entered_rx.recv().unwrap();
        affinity.finish_session("task-1");
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
        release.send(()).unwrap();
        let (idx, outcome) = finished.join().unwrap().unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
        assert_eq!(affinity.active_sessions("http://w1:8000"), 1);
        assert_index_matches(&affinity);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| {
                panic!("the new pin was lost")
            })
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::StickyHit));
    }
}
