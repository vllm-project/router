//! Session pin in front of a stateless policy.
//!
//! The module stores the worker for a session key. It calls the policy only
//! when that pin is missing, expired, the worker is gone, or soft mode finds
//! the pin at or above the pool's rounded-up mean. `kv_aware`,
//! `sticky_least_loaded`, and the key-owner policies do not use it.
//!
//! A pin belongs to one worker registration. A worker removed and added again
//! at the same URL is a new instance: its old pins neither match nor count.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::core::Worker;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffinityOutcome {
    NoSession,
    /// The pin was used and the policy was not called.
    StickyHit,
    Bind,
    Rebind,
    RetryBypass,
    /// Soft mode called the policy and it selected the current pin. The pin
    /// stays. The policy already recorded this request.
    Kept,
}

/// Live pins per worker registration, copied for one first pick.
#[derive(Debug, Default)]
pub struct SessionCounts {
    counts: HashMap<usize, usize>,
}

/// Arguments for one policy call. `avoid` is set when soft mode rejected the
/// current pin and another worker is still in the pool: the pick must skip it.
pub struct FirstPick<'a> {
    pub counts: Option<&'a SessionCounts>,
    pub avoid: Option<usize>,
}

impl SessionCounts {
    pub fn get(&self, worker: &dyn Worker) -> usize {
        self.counts.get(&instance(worker)).copied().unwrap_or(0)
    }
}

/// Address of one registered worker instance. Every pin holds a `Weak` to its
/// worker, so a counted address is not reused by another worker.
fn instance(worker: &dyn Worker) -> usize {
    worker as *const dyn Worker as *const () as usize
}

#[derive(Debug)]
struct Pin {
    worker: Weak<dyn Worker>,
    last_access: Instant,
}

impl Pin {
    fn instance(&self) -> usize {
        Weak::as_ptr(&self.worker) as *const () as usize
    }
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
    /// Worker instance to its number of pins.
    counts: HashMap<usize, usize>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Hard,
    Soft,
}

#[derive(Debug)]
pub struct SessionAffinity {
    mode: Mode,
    ttl: Duration,
    store: Mutex<SessionStore>,
}

impl SessionAffinity {
    pub fn off() -> Self {
        Self {
            mode: Mode::Off,
            ttl: Duration::from_secs(7200),
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn hard(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Hard,
            ttl: Duration::from_secs(ttl_secs),
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn soft(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Soft,
            ttl: Duration::from_secs(ttl_secs),
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.mode != Mode::Off
    }

    /// Soft mode compares in-flight load. A policy that does not count
    /// requests still has to, or the fair share stays at one and the pin
    /// never moves.
    pub fn needs_request_load(&self, policy_name: &str) -> bool {
        self.mode == Mode::Soft && Self::applies(policy_name)
    }

    /// Policies that already pin, or that own the key, stay outside this module.
    pub fn applies(policy_name: &str) -> bool {
        !matches!(
            policy_name,
            "kv_aware" | "consistent_hash" | "rendezvous_hash" | "sticky_least_loaded"
        )
    }

    pub fn active_sessions(&self, worker: &dyn Worker) -> usize {
        self.store
            .lock()
            .unwrap()
            .counts
            .get(&instance(worker))
            .copied()
            .unwrap_or(0)
    }

    /// Release `session_id` and every `session_id:*` pin. `task-10` is kept.
    pub fn finish_session(&self, session_id: &str) -> usize {
        if self.mode == Mode::Off {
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
                decrement(&mut store.counts, pin.instance());
                released += 1;
            }
            store.reindex(&key);
        }
        released
    }

    /// Route one request with the hard-pin callback.
    ///
    /// The argument is live pin counts, the same `Option<&SessionCounts>` the
    /// hard pin published. Soft mode can also reject the current pin. That
    /// index is [`FirstPick::avoid`], and only [`Self::route_first_pick`]
    /// passes it. `pick.counts` on that entry is this callback's argument.
    pub fn route<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        wants_session_counts: bool,
        first_pick: F,
    ) -> Option<(usize, AffinityOutcome)>
    where
        F: FnOnce(Option<&SessionCounts>) -> Option<usize>,
    {
        self.route_first_pick(key, workers, excluded, wants_session_counts, |pick| {
            first_pick(pick.counts)
        })
    }

    /// Route one request. `first_pick` is the policy; it runs only when there
    /// is no usable pin, outside the store lock. It gets live pin counts only
    /// on a keyed request and only when `wants_session_counts`; otherwise it
    /// ranks by its own signal. Soft mode sets [`FirstPick::avoid`] when the
    /// pin is over its fair share and another worker is still available.
    pub fn route_first_pick<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        wants_session_counts: bool,
        first_pick: F,
    ) -> Option<(usize, AffinityOutcome)>
    where
        F: FnOnce(FirstPick<'_>) -> Option<usize>,
    {
        self.route_with_load(
            key,
            workers,
            excluded,
            wants_session_counts,
            None,
            first_pick,
        )
    }

    /// Same as [`Self::route_first_pick`], with an optional load sample.
    ///
    /// Regular routing leaves `stage_load` unset and reads `Worker::load()`.
    /// A P/D stage passes that stage's occupancy, one value per worker, so
    /// the fair share uses the same sample `select_stage` already built.
    /// The pin still matches the registered worker, not the occupancy view.
    pub fn route_with_load<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        wants_session_counts: bool,
        stage_load: Option<&[usize]>,
        first_pick: F,
    ) -> Option<(usize, AffinityOutcome)>
    where
        F: FnOnce(FirstPick<'_>) -> Option<usize>,
    {
        if self.mode == Mode::Off {
            let idx = first_pick(FirstPick {
                counts: None,
                avoid: None,
            })?;
            return Some((idx, AffinityOutcome::NoSession));
        }
        let Some(key) = key.filter(|key| !key.is_empty()) else {
            {
                let mut store = self.store.lock().unwrap();
                evict_expired(&mut store, self.ttl, Instant::now());
            }
            let idx = first_pick(FirstPick {
                counts: None,
                avoid: None,
            })?;
            return Some((idx, AffinityOutcome::NoSession));
        };

        let binder = {
            let mut store = self.store.lock().unwrap();
            evict_expired(&mut store, self.ttl, Instant::now());
            store.binder(key)
        };
        let _bind = binder.lock.lock().unwrap();

        let now = Instant::now();
        let (counts, had_pin, rejected) = {
            let mut store = self.store.lock().unwrap();
            evict_expired(&mut store, self.ttl, now);
            // finish_session ended this key while the request waited for the
            // binder. A later request may already hold a new pin for it.
            if binder.aborted.load(Ordering::Acquire) {
                drop(store);
                drop(_bind);
                self.drop_unused_binder(key, binder);
                let idx = first_pick(FirstPick {
                    counts: None,
                    avoid: None,
                })?;
                return Some((idx, AffinityOutcome::NoSession));
            }
            let snapshot = |store: &SessionStore| {
                wants_session_counts.then(|| SessionCounts {
                    counts: store.counts.clone(),
                })
            };
            if let Some(idx) = live_pin(&store, key, workers) {
                if excluded.iter().any(|item| item == workers[idx].url()) {
                    let counts = snapshot(&store);
                    drop(store);
                    let idx = first_pick(FirstPick {
                        counts: counts.as_ref(),
                        avoid: None,
                    })?;
                    return Some((idx, AffinityOutcome::RetryBypass));
                }
                if self.mode != Mode::Soft {
                    touch(&mut store, key, self.ttl, now);
                    return Some((idx, AffinityOutcome::StickyHit));
                }
                // Fair share reads every worker. Do that outside the map
                // lock, then touch only if this pin is still the one we saw.
                drop(store);
                let holds = holds_under_fair_share(workers, idx, stage_load);
                let mut store = self.store.lock().unwrap();
                // finish_session can retire this binder during the scan. A new
                // binder on the same worker must not be touched by the old request.
                let same_binder = store
                    .binders
                    .get(key)
                    .is_some_and(|current| Arc::ptr_eq(current, &binder));
                if holds && same_binder && live_pin(&store, key, workers) == Some(idx) {
                    touch(&mut store, key, self.ttl, Instant::now());
                    return Some((idx, AffinityOutcome::StickyHit));
                }
                (snapshot(&store), store.pins.contains_key(key), Some(idx))
            } else {
                (snapshot(&store), store.pins.contains_key(key), None)
            }
        };

        // Over fair share, skip the rejected pin when another worker is still
        // in the pool. If the pick stays on it, that is not a rebind.
        let avoid = rejected.filter(|&idx| has_alternative(workers, idx, excluded));
        let picked = first_pick(FirstPick {
            counts: counts.as_ref(),
            avoid,
        });
        let Some((idx, worker)) = picked.and_then(|idx| workers.get(idx).map(|w| (idx, w))) else {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return None;
        };
        // The abort flag and the insert share this lock. finish_session can
        // return while first_pick is still running; the request keeps this
        // worker, and the pin is not put back for the rest of the TTL.
        if !self.insert_pin(&binder, key, worker, Instant::now()) {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return Some((idx, AffinityOutcome::NoSession));
        }
        // The policy already ran. Staying on the rejected pin is not a sticky
        // hit: that label means the policy was skipped, and the router would
        // record the request a second time.
        let outcome = if !had_pin {
            AffinityOutcome::Bind
        } else if rejected == Some(idx) {
            AffinityOutcome::Kept
        } else {
            AffinityOutcome::Rebind
        };
        Some((idx, outcome))
    }

    /// Returns false when `finish_session` already aborted this binder.
    fn insert_pin(
        &self,
        binder: &Binder,
        key: &str,
        worker: &Arc<dyn Worker>,
        now: Instant,
    ) -> bool {
        let mut store = self.store.lock().unwrap();
        if binder.aborted.load(Ordering::Acquire) {
            return false;
        }
        if let Some(previous) = store.pins.get(key).map(|pin| pin.last_access) {
            store
                .expiry
                .remove(&(deadline(previous, self.ttl), key.to_string()));
        }
        let current = instance(worker.as_ref());
        let previous = store.pins.insert(
            key.to_string(),
            Pin {
                worker: Arc::downgrade(worker),
                last_access: now,
            },
        );
        if previous.as_ref().map(Pin::instance) != Some(current) {
            if let Some(previous) = &previous {
                decrement(&mut store.counts, previous.instance());
            }
            *store.counts.entry(current).or_insert(0) += 1;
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

/// Same fair share as kv_aware decode: `ceil((sum(load) + 1) / n)`.
/// The pin stays only while its load is strictly below that share.
/// Another worker is still a candidate, so soft mode can leave the pin.
/// A healthy worker outside the pin and outside the retry list. An unhealthy
/// worker is not a place to move, so it does not make soft mode leave the pin.
fn has_alternative(workers: &[Arc<dyn Worker>], pinned: usize, excluded: &[String]) -> bool {
    crate::policies::get_healthy_worker_indices(workers)
        .into_iter()
        .any(|index| index != pinned && !excluded.iter().any(|item| item == workers[index].url()))
}

fn sampled_load(workers: &[Arc<dyn Worker>], index: usize, stage_load: Option<&[usize]>) -> usize {
    stage_load
        .and_then(|loads| loads.get(index).copied())
        .unwrap_or_else(|| workers[index].load())
}

fn holds_under_fair_share(
    workers: &[Arc<dyn Worker>],
    pinned: usize,
    stage_load: Option<&[usize]>,
) -> bool {
    let width = workers.len() as u128;
    if width == 0 {
        return false;
    }
    let sum = (0..workers.len())
        .map(|index| sampled_load(workers, index, stage_load) as u128)
        .sum::<u128>();
    let fair_share = (sum + 1).div_ceil(width);
    (sampled_load(workers, pinned, stage_load) as u128) < fair_share
}

/// Index of the pinned registration among the candidates, if it is usable.
fn live_pin(store: &SessionStore, key: &str, workers: &[Arc<dyn Worker>]) -> Option<usize> {
    let pin = store.pins.get(key)?;
    workers.iter().position(|worker| {
        instance(worker.as_ref()) == pin.instance() && worker.is_healthy() && worker.is_available()
    })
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
        decrement(&mut store.counts, pin.instance());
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

fn decrement(counts: &mut HashMap<usize, usize>, worker: usize) {
    if let Some(count) = counts.get_mut(&worker) {
        *count = count.saturating_sub(1);
        if *count == 0 {
            counts.remove(&worker);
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
        let pick = |_: Option<&SessionCounts>| {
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
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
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

    fn with_loads(loads: &[usize]) -> Vec<Arc<dyn Worker>> {
        loads
            .iter()
            .enumerate()
            .map(|(index, load)| {
                let worker = Arc::new(BasicWorker::new(
                    format!("http://w{index}:8000"),
                    WorkerType::Regular,
                ));
                for _ in 0..*load {
                    worker.increment_load();
                }
                worker as Arc<dyn Worker>
            })
            .collect()
    }

    #[test]
    fn soft_follows_the_kv_aware_fair_share() {
        // ceil((sum + 1) / n). At the share the pin moves; below it the pin stays.
        let cases = [
            ([1, 1, 1], 0, true),
            ([2, 2, 1], 0, false),
            ([2, 2, 1], 1, false),
            ([0, 3, 3], 0, true),
            ([5, 1, 0], 0, false),
        ];
        for (loads, pin, stays) in cases {
            let affinity = SessionAffinity::soft(7200);
            let workers = with_loads(&loads);
            let (bound, outcome) = affinity
                .route(Some("chat"), &workers, &[], false, |_| Some(pin))
                .unwrap();
            assert_eq!((bound, outcome), (pin, AffinityOutcome::Bind));
            if stays {
                let (again, outcome) = affinity
                    .route(Some("chat"), &workers, &[], false, |_| {
                        panic!("soft pin moved")
                    })
                    .unwrap();
                assert_eq!((again, outcome), (pin, AffinityOutcome::StickyHit));
            } else {
                let lightest = loads
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, load)| *load)
                    .map(|(index, _)| index)
                    .unwrap();
                let (again, outcome) = affinity
                    .route(Some("chat"), &workers, &[], false, |_| Some(lightest))
                    .unwrap();
                assert_eq!((again, outcome), (lightest, AffinityOutcome::Rebind));
                assert_ne!(again, pin);
            }
        }

        let hard = SessionAffinity::hard(7200);
        let workers = with_loads(&[5, 1, 0]);
        hard.route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (again, outcome) = hard
            .route(Some("chat"), &workers, &[], false, |_| {
                panic!("hard pin moved")
            })
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
    }

    #[test]
    fn soft_over_share_skips_the_pin_when_another_worker_exists() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (again, outcome) = affinity
            .route_first_pick(Some("chat"), &workers, &[], false, |pick| {
                assert_eq!(pick.avoid, Some(0));
                Some(1)
            })
            .unwrap();
        assert_eq!((again, outcome), (1, AffinityOutcome::Rebind));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
    }

    #[test]
    fn soft_over_share_stays_when_the_pick_does_not_move() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (again, outcome) = affinity
            .route_first_pick(
                Some("chat"),
                &workers,
                &["http://w1:8000".to_string()],
                false,
                |pick| {
                    assert_eq!(pick.avoid, None);
                    Some(0)
                },
            )
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::Kept));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }

    #[test]
    fn soft_over_share_keeps_the_pin_when_the_other_worker_is_unhealthy() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        workers[1].set_healthy(false);
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (again, outcome) = affinity
            .route_first_pick(Some("chat"), &workers, &[], false, |pick| {
                assert_eq!(pick.avoid, None);
                Some(0)
            })
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::Kept));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }

    #[test]
    fn soft_stage_load_overrides_in_flight_load() {
        // Occupancy, not Worker::load(), decides the P/D fair share. These
        // workers stay at in-flight 0, so a pin that read Worker::load()
        // would stay. Occupancy [1, 0] is at the share and must move.
        let affinity = SessionAffinity::soft(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route_with_load(Some("chat"), &workers, &[], false, Some(&[0, 0]), |_| {
                Some(0)
            })
            .unwrap();
        let (stayed, outcome) = affinity
            .route_with_load(Some("chat"), &workers, &[], false, Some(&[0, 0]), |_| {
                panic!("soft pin moved under fair share")
            })
            .unwrap();
        assert_eq!((stayed, outcome), (0, AffinityOutcome::StickyHit));
        let (moved, outcome) = affinity
            .route_with_load(Some("chat"), &workers, &[], false, Some(&[1, 0]), |pick| {
                assert_eq!(pick.avoid, Some(0));
                Some(1)
            })
            .unwrap();
        assert_eq!((moved, outcome), (1, AffinityOutcome::Rebind));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
    }

    #[test]
    fn soft_round_robin_needs_request_load() {
        let soft = SessionAffinity::soft(60);
        assert!(soft.needs_request_load("round_robin"));
        assert!(soft.needs_request_load("random"));
        assert!(!soft.needs_request_load("kv_aware"));
        assert!(!SessionAffinity::hard(60).needs_request_load("round_robin"));
        assert!(!SessionAffinity::off().needs_request_load("round_robin"));
    }

    #[test]
    fn random_and_power_of_two_stick_for_the_same_session() {
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        for policy in [
            Arc::new(crate::policies::RandomPolicy::new())
                as Arc<dyn crate::policies::LoadBalancingPolicy>,
            Arc::new(crate::policies::PowerOfTwoPolicy::new()),
        ] {
            let affinity = SessionAffinity::hard(7200);
            let (first, outcome) = affinity
                .route(Some("chat"), &workers, &[], false, |_| {
                    policy.select_worker_with_headers(&workers, Some("hello"), None)
                })
                .unwrap();
            assert_eq!(outcome, AffinityOutcome::Bind);
            let (second, outcome) = affinity
                .route(Some("chat"), &workers, &[], false, |_| {
                    panic!("policy called again")
                })
                .unwrap();
            assert_eq!((second, outcome), (first, AffinityOutcome::StickyHit));
        }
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
                let counts = counts.expect("a keyed miss sees pin counts");
                let loads = vec![
                    (0, counts.get(workers[0].as_ref())),
                    (1, counts.get(workers[1].as_ref())),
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
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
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
                assert_eq!(counts.unwrap().get(workers[0].as_ref()), 0);
                Some(1)
            })
            .unwrap();
        assert_eq!(idx, 1);
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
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
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
    }

    #[test]
    fn unkeyed_request_ranks_by_the_policy_signal() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(None, &workers, &[], true, |counts| {
                assert!(counts.is_none());
                Some(1)
            })
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::NoSession));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 0);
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
        {
            let store = affinity.store.lock().unwrap();
            assert!(store.counts.is_empty());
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
            affinity.active_sessions(workers[0].as_ref())
                + affinity.active_sessions(workers[1].as_ref()),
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
        assert_eq!(affinity.active_sessions(both[1].as_ref()), 1);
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
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
    }

    #[test]
    fn picks_that_ignore_counts_do_not_get_them() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("a"), &workers, &[], false, |_| Some(0))
            .unwrap();
        affinity
            .route(Some("b"), &workers, &[], false, |counts| {
                assert!(counts.is_none());
                Some(1)
            })
            .unwrap();
        let (idx, outcome) = affinity
            .route(None, &workers, &[], false, |counts| {
                assert!(counts.is_none());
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
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1008);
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
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
        assert_eq!(affinity.store.lock().unwrap().counts.len(), 1);
        assert_index_matches(&affinity);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| {
                panic!("the new pin was lost")
            })
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::StickyHit));
    }

    #[test]
    fn a_worker_replaced_at_the_same_url_does_not_inherit_its_pins() {
        let affinity = SessionAffinity::hard(7200);
        let old = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("a"), &old, &[], false, |_| Some(0))
            .unwrap();
        affinity
            .route(Some("b"), &old, &[], false, |_| Some(0))
            .unwrap();
        let replaced = vec![pool(&["http://w0:8000"]).remove(0), Arc::clone(&old[1])];
        assert_eq!(affinity.active_sessions(replaced[0].as_ref()), 0);
        let (idx, outcome) = affinity
            .route(Some("c"), &replaced, &[], true, |counts| {
                assert_eq!(counts.unwrap().get(replaced[0].as_ref()), 0);
                Some(1)
            })
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
        let (idx, outcome) = affinity
            .route(Some("a"), &replaced, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::Rebind));
        assert_eq!(affinity.active_sessions(replaced[0].as_ref()), 1);
        assert_eq!(affinity.active_sessions(old[0].as_ref()), 1);
        assert_eq!(affinity.finish_session("b"), 1);
        assert_eq!(affinity.active_sessions(old[0].as_ref()), 0);
        assert_index_matches(&affinity);
    }

    #[test]
    fn a_request_waiting_through_finish_does_not_touch_the_next_pin() {
        let affinity = Arc::new(SessionAffinity::hard(7200));
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let (entered, entered_rx) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let (running, pool_a) = (Arc::clone(&affinity), workers.clone());
        let picking = std::thread::spawn(move || {
            running.route(Some("task-1"), &pool_a, &[], false, |_| {
                entered.send(()).unwrap();
                release_rx.recv().unwrap();
                Some(0)
            })
        });
        entered_rx.recv().unwrap();
        let (waiting, pool_b) = (Arc::clone(&affinity), workers.clone());
        let waiter = std::thread::spawn(move || {
            waiting.route(Some("task-1"), &pool_b, &[], false, |_| Some(0))
        });
        // The map, the running pick, and the waiter each hold this binder.
        while Arc::strong_count(&affinity.store.lock().unwrap().binders["task-1"]) < 3 {
            std::thread::sleep(Duration::from_millis(1));
        }
        affinity.finish_session("task-1");
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
        let bound_at = affinity.store.lock().unwrap().pins["task-1"].last_access;
        std::thread::sleep(Duration::from_millis(20));
        release.send(()).unwrap();
        assert_eq!(
            picking.join().unwrap().unwrap(),
            (0, AffinityOutcome::NoSession)
        );
        assert_eq!(
            waiter.join().unwrap().unwrap(),
            (0, AffinityOutcome::NoSession)
        );
        assert_eq!(
            affinity.store.lock().unwrap().pins["task-1"].last_access,
            bound_at
        );
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
        assert_index_matches(&affinity);
    }
}
