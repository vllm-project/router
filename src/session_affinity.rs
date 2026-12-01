//! Session pin in front of a stateless policy.
//!
//! The module stores the worker for a session key. It calls the policy only
//! when that pin is missing, expired, the worker is gone, or soft mode finds
//! the pin at or above the pool's rounded-up mean. `kv_aware`,
//! `sticky_least_loaded`, and the key-owner policies do not use it.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Hard,
    Soft,
}

use std::collections::{BTreeMap, HashMap};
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

/// Per-key lock. `aborted` is set by `finish_session` so a pick that is already
/// running does not store the pin after finish has returned.
#[derive(Debug)]
struct Binder {
    lock: Mutex<()>,
    aborted: AtomicBool,
}

#[derive(Debug, Default)]
struct State {
    pins: HashMap<String, Pin>,
    counts: HashMap<String, usize>,
    /// One lock per key so two first requests for that key cannot both bind.
    binders: HashMap<String, Arc<Binder>>,
    /// Soonest deadline first. A sticky hit moves one entry; it does not scan pins.
    expiry: BTreeMap<(Instant, String), ()>,
}

/// Pin key that keeps the identity source and the model pool.
///
/// `agent_hint` and a body `session_id` with the same text do not share a
/// worker. A turn for another model does not replace this pool's pin, because
/// that pool's worker is absent from the other candidate set.
pub fn pin_key(source: &str, program_id: &str, model: &str) -> String {
    format!("{source}|{program_id}|{model}")
}

#[derive(Debug)]
pub struct SessionAffinity {
    mode: Mode,
    ttl: Duration,
    state: Mutex<State>,
}

impl SessionAffinity {
    pub fn off() -> Self {
        Self {
            mode: Mode::Off,
            ttl: Duration::from_secs(7200),
            state: Mutex::new(State::default()),
        }
    }

    pub fn hard(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Hard,
            ttl: Duration::from_secs(ttl_secs),
            state: Mutex::new(State::default()),
        }
    }

    pub fn soft(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Soft,
            ttl: Duration::from_secs(ttl_secs),
            state: Mutex::new(State::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.mode != Mode::Off
    }

    /// Policies that already pin, or that own the key, stay outside this module.
    pub fn applies(policy_name: &str) -> bool {
        !matches!(
            policy_name,
            "kv_aware" | "consistent_hash" | "rendezvous_hash" | "sticky_least_loaded"
        )
    }

    pub fn active_sessions(&self, url: &str) -> usize {
        self.state
            .lock()
            .unwrap()
            .counts
            .get(url)
            .copied()
            .unwrap_or(0)
    }

    /// Release `session_id` and every `session_id:*` pin. `task-10` is kept.
    pub fn finish_session(&self, session_id: &str) -> usize {
        if self.mode == Mode::Off {
            return 0;
        }
        let mut state = self.state.lock().unwrap();
        let binder_keys: Vec<String> = state
            .binders
            .keys()
            .filter(|key| key_matches(key, session_id))
            .cloned()
            .collect();
        for key in &binder_keys {
            if let Some(binder) = state.binders.get(key) {
                binder.aborted.store(true, Ordering::Release);
            }
        }
        let keys: Vec<String> = state
            .pins
            .keys()
            .filter(|key| key_matches(key, session_id))
            .cloned()
            .collect();
        for key in &keys {
            if let Some(pin) = state.pins.remove(key) {
                state
                    .expiry
                    .remove(&(deadline(pin.last_access, self.ttl), key.clone()));
                decrement(&mut state.counts, &pin.url);
            }
            if state
                .binders
                .get(key)
                .is_some_and(|binder| Arc::strong_count(binder) == 1)
            {
                state.binders.remove(key);
            }
        }
        keys.len()
    }

    pub fn route<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        first_pick: F,
    ) -> Option<(usize, AffinityOutcome)>
    where
        F: FnOnce(SessionCounts<'_>) -> Option<usize>,
    {
        if self.mode == Mode::Off {
            let idx = first_pick(SessionCounts {
                counts: &HashMap::new(),
            })?;
            return Some((idx, AffinityOutcome::NoSession));
        }
        let Some(key) = key.filter(|key| !key.is_empty()) else {
            {
                let mut state = self.state.lock().unwrap();
                evict_expired(&mut state, self.ttl, Instant::now());
            }
            // An unkeyed request never takes a pin, so the pin map stays at
            // zero on a worker that is busy only with this traffic. Rank it
            // by the load the caller put on the worker.
            let loads = worker_loads(workers);
            let idx = first_pick(SessionCounts { counts: &loads })?;
            return Some((idx, AffinityOutcome::NoSession));
        };

        let binder = {
            let mut state = self.state.lock().unwrap();
            evict_expired(&mut state, self.ttl, Instant::now());
            Arc::clone(state.binders.entry(key.to_string()).or_insert_with(|| {
                Arc::new(Binder {
                    lock: Mutex::new(()),
                    aborted: AtomicBool::new(false),
                })
            }))
        };
        let _bind = binder.lock.lock().unwrap();

        let now = Instant::now();
        {
            let mut state = self.state.lock().unwrap();
            evict_expired(&mut state, self.ttl, now);
            if let Some(url) = live_url(&state, key, workers) {
                if excluded.iter().any(|item| item == &url) {
                    let counts = state.counts.clone();
                    drop(state);
                    let idx = first_pick(SessionCounts { counts: &counts })?;
                    return Some((idx, AffinityOutcome::RetryBypass));
                }
                if let Some(idx) = workers.iter().position(|worker| worker.url() == url) {
                    if self.mode != Mode::Soft {
                        touch(&mut state, key, self.ttl, now);
                        return Some((idx, AffinityOutcome::StickyHit));
                    }
                    // Fair share reads every worker. Do that outside the map
                    // lock, then touch only if this pin is still the one we saw.
                    drop(state);
                    if holds_under_fair_share(workers, &url) {
                        let mut state = self.state.lock().unwrap();
                        if live_url(&state, key, workers).as_deref() == Some(url.as_str()) {
                            touch(&mut state, key, self.ttl, Instant::now());
                            return Some((idx, AffinityOutcome::StickyHit));
                        }
                    }
                }
            }
        }

        let counts = self.state.lock().unwrap().counts.clone();
        let had_pin = self.state.lock().unwrap().pins.contains_key(key);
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
        // finish_session only sees pins. It can return while first_pick is
        // still running, and storing afterwards would recreate the session
        // for the whole TTL. The request still uses this worker.
        if binder.aborted.load(Ordering::Acquire) {
            drop(_bind);
            self.drop_unused_binder(key, binder);
            return Some((idx, AffinityOutcome::NoSession));
        }
        self.store(key, &url, Instant::now());
        Some((
            idx,
            if had_pin {
                AffinityOutcome::Rebind
            } else {
                AffinityOutcome::Bind
            },
        ))
    }

    fn store(&self, key: &str, url: &str, now: Instant) {
        let mut state = self.state.lock().unwrap();
        if let Some(previous) = state.pins.get(key).map(|pin| pin.last_access) {
            state
                .expiry
                .remove(&(deadline(previous, self.ttl), key.to_string()));
        }
        if let Some(previous) = state.pins.insert(
            key.to_string(),
            Pin {
                url: url.to_string(),
                last_access: now,
            },
        ) {
            if previous.url != url {
                decrement(&mut state.counts, &previous.url);
                *state.counts.entry(url.to_string()).or_insert(0) += 1;
            }
        } else {
            *state.counts.entry(url.to_string()).or_insert(0) += 1;
        }
        state
            .expiry
            .insert((deadline(now, self.ttl), key.to_string()), ());
    }

    /// A failed first pick must not leave a binder that expiry and
    /// `finish_session` can never see, because both discover keys from pins.
    fn drop_unused_binder(&self, key: &str, binder: Arc<Binder>) {
        drop(binder);
        let mut state = self.state.lock().unwrap();
        if state.pins.contains_key(key) {
            return;
        }
        if state
            .binders
            .get(key)
            .is_some_and(|held| Arc::strong_count(held) == 1)
        {
            state.binders.remove(key);
        }
    }
}

fn worker_loads(workers: &[Arc<dyn Worker>]) -> HashMap<String, usize> {
    workers
        .iter()
        .map(|worker| (worker.url().to_string(), worker.load()))
        .collect()
}

/// Same fair share as kv_aware decode: `ceil((sum(load) + 1) / n)`.
/// The pin stays only while its load is strictly below that share.
fn holds_under_fair_share(workers: &[Arc<dyn Worker>], pinned_url: &str) -> bool {
    let width = workers.len() as u128;
    if width == 0 {
        return false;
    }
    let sum = workers
        .iter()
        .map(|worker| worker.load() as u128)
        .sum::<u128>();
    let fair_share = (sum + 1).div_ceil(width);
    workers
        .iter()
        .find(|worker| worker.url() == pinned_url)
        .is_some_and(|worker| (worker.load() as u128) < fair_share)
}

fn live_url(state: &State, key: &str, workers: &[Arc<dyn Worker>]) -> Option<String> {
    let pin = state.pins.get(key)?;
    let live = workers
        .iter()
        .any(|worker| worker.url() == pin.url && worker.is_healthy() && worker.is_available());
    live.then(|| pin.url.clone())
}

fn deadline(last_access: Instant, ttl: Duration) -> Instant {
    last_access.checked_add(ttl).unwrap_or(last_access)
}

fn touch(state: &mut State, key: &str, ttl: Duration, now: Instant) {
    let Some(previous) = state.pins.get(key).map(|pin| pin.last_access) else {
        return;
    };
    state
        .expiry
        .remove(&(deadline(previous, ttl), key.to_string()));
    let pin = state.pins.get_mut(key).expect("pin present");
    pin.last_access = now;
    state
        .expiry
        .insert((deadline(now, ttl), key.to_string()), ());
}

fn evict_expired(state: &mut State, ttl: Duration, now: Instant) {
    while let Some((&(when, _), _)) = state.expiry.first_key_value() {
        if when > now {
            break;
        }
        let ((when, key), _) = state.expiry.pop_first().expect("expiry entry");
        let Some(previous) = state.pins.get(&key).map(|pin| pin.last_access) else {
            continue;
        };
        if deadline(previous, ttl) != when {
            continue;
        }
        let pin = state.pins.remove(&key).expect("pin present");
        decrement(&mut state.counts, &pin.url);
        if state
            .binders
            .get(&key)
            .is_some_and(|binder| Arc::strong_count(binder) == 1)
        {
            state.binders.remove(&key);
        }
    }
}

/// Identity is the middle segment of `source|identity|model`. A key written
/// before the model segment still uses everything after the source.
fn identity_of(pin: &str) -> &str {
    let rest = pin.split_once('|').map(|(_, rest)| rest).unwrap_or(pin);
    rest.split_once('|').map(|(id, _)| id).unwrap_or(rest)
}

fn key_matches(pin: &str, session_id: &str) -> bool {
    let id = identity_of(pin);
    id == session_id
        || id
            .strip_prefix(session_id)
            .is_some_and(|rest| rest.starts_with(':'))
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

    #[test]
    fn hard_pin_calls_the_policy_once_per_key() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let calls = AtomicUsize::new(0);
        let pick = |_: SessionCounts<'_>| {
            calls.fetch_add(1, Ordering::SeqCst);
            Some(1)
        };
        let (first, outcome) = affinity.route(Some("task-1"), &workers, &[], pick).unwrap();
        assert_eq!((first, outcome), (1, AffinityOutcome::Bind));
        let (second, outcome) = affinity
            .route(Some("task-1"), &workers, &[], |_| {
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
            affinity.route(Some("chat"), &workers, &[], |_| {
                Some(cursor.fetch_add(1, Ordering::SeqCst) % 2)
            })
        };
        assert_eq!(pick().unwrap().0, 0);
        assert_eq!(pick().unwrap().0, 0);
        assert_eq!(cursor.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn random_and_power_of_two_stick_for_the_same_session() {
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        for policy in [
            Arc::new(crate::policies::RandomPolicy::new())
                as Arc<dyn crate::policies::LoadBalancingPolicy>,
            Arc::new(crate::policies::PowerOfTwoPolicy::new())
                as Arc<dyn crate::policies::LoadBalancingPolicy>,
        ] {
            let affinity = SessionAffinity::hard(7200);
            let (first, outcome) = affinity
                .route(Some("chat"), &workers, &[], |_| {
                    policy.select_worker_with_headers(&workers, Some("hello"), None)
                })
                .unwrap();
            assert_eq!(outcome, AffinityOutcome::Bind);
            let (second, outcome) = affinity
                .route(Some("chat"), &workers, &[], |_| {
                    panic!("policy called again")
                })
                .unwrap();
            assert_eq!((second, outcome), (first, AffinityOutcome::StickyHit));
        }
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
                .route(Some("chat"), &workers, &[], |_| Some(pin))
                .unwrap();
            assert_eq!((bound, outcome), (pin, AffinityOutcome::Bind));
            if stays {
                let (again, outcome) = affinity
                    .route(Some("chat"), &workers, &[], |_| panic!("soft pin moved"))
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
                    .route(Some("chat"), &workers, &[], |_| Some(lightest))
                    .unwrap();
                assert_eq!((again, outcome), (lightest, AffinityOutcome::Rebind));
                assert_ne!(again, pin);
            }
        }

        let hard = SessionAffinity::hard(7200);
        let workers = with_loads(&[5, 1, 0]);
        hard.route(Some("chat"), &workers, &[], |_| Some(0))
            .unwrap();
        let (again, outcome) = hard
            .route(Some("chat"), &workers, &[], |_| panic!("hard pin moved"))
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
    }

    #[test]
    fn least_load_first_pick_sees_active_session_counts() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("a"), &workers, &[], |_| Some(0))
            .unwrap();
        let (idx, _) = affinity
            .route(Some("b"), &workers, &[], |counts| {
                let loads = vec![
                    (
                        0,
                        counts.get("http://w0:8000"),
                        "http://w0:8000".to_string(),
                    ),
                    (
                        1,
                        counts.get("http://w1:8000"),
                        "http://w1:8000".to_string(),
                    ),
                ];
                crate::policies::least_by_load(&loads, "b")
            })
            .unwrap();
        assert_eq!(idx, 1);
    }

    #[test]
    fn retry_exclusion_does_not_move_the_pin() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("task-1"), &workers, &[], |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(
                Some("task-1"),
                &workers,
                &["http://w0:8000".to_string()],
                |_| Some(1),
            )
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::RetryBypass));
        let (again, outcome) = affinity
            .route(Some("task-1"), &workers, &[], |_| panic!("moved"))
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
    }

    #[test]
    fn finish_session_releases_the_key_and_its_agents() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        for key in ["task-1", "task-1:lead", "task-10"] {
            affinity
                .route(Some(key), &workers, &[], |_| Some(0))
                .unwrap();
        }
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 1);
        let (_idx, outcome) = affinity
            .route(Some("task-10"), &workers, &[], |_| {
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
            .route(Some("task-1"), &workers, &[], |_| Some(0))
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
            .route(Some("a"), &workers, &[], |_| Some(0))
            .unwrap();
        let (idx, _) = affinity
            .route(Some("b"), &workers, &[], |counts| {
                assert_eq!(counts.get("http://w0:8000"), 0);
                Some(1)
            })
            .unwrap();
        assert_eq!(idx, 1);
        assert_eq!(affinity.active_sessions("http://w0:8000"), 0);
    }

    #[test]
    fn distinct_identity_sources_do_not_share_a_pin() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let body = pin_key("body_session", "task-1", "model-a");
        let hint = pin_key("agent_hint", "task-1", "model-a");
        affinity
            .route(Some(&body), &workers, &[], |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(Some(&hint), &workers, &[], |_| Some(1))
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
            .route(Some("chat"), &workers, &[], |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(None, &workers, &[], |counts| {
                let loads = vec![
                    (
                        0,
                        counts.get("http://w0:8000"),
                        "http://w0:8000".to_string(),
                    ),
                    (
                        1,
                        counts.get("http://w1:8000"),
                        "http://w1:8000".to_string(),
                    ),
                ];
                assert_eq!(loads[0].1, 0);
                assert_eq!(loads[1].1, 4);
                crate::policies::least_by_load(&loads, "plain")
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
            running.route(Some("task-1"), &workers, &[], |_| {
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
            let state = affinity.state.lock().unwrap();
            assert!(state.pins.is_empty());
            assert!(state.binders.is_empty());
        }
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let (idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Bind));
    }

    #[test]
    fn failed_first_picks_do_not_keep_binders() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000"]);
        for i in 0..32 {
            assert!(affinity
                .route(Some(&format!("miss-{i}")), &workers, &[], |_| None)
                .is_none());
        }
        let state = affinity.state.lock().unwrap();
        assert!(state.binders.is_empty());
        assert!(state.pins.is_empty());
    }

    #[test]
    fn sticky_hit_does_not_drop_other_sessions() {
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        for i in 0..200 {
            affinity
                .route(Some(&format!("s{i}")), &workers, &[], |_| Some(i % 2))
                .unwrap();
        }
        let (idx, outcome) = affinity
            .route(Some("s0"), &workers, &[], |_| panic!("policy called again"))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::StickyHit));
        assert_eq!(
            affinity.active_sessions("http://w0:8000") + affinity.active_sessions("http://w1:8000"),
            200
        );
        assert_eq!(affinity.state.lock().unwrap().expiry.len(), 200);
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
            .route(Some(&model_a), &both, &[], |_| Some(0))
            .unwrap();
        let (idx, outcome) = affinity
            .route(Some(&model_b), &only_b, &[], |_| Some(0))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::Bind));
        let (idx, outcome) = affinity
            .route(Some(&model_a), &both, &[], |_| panic!("model a moved"))
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::StickyHit));
        affinity
            .route(Some(&other), &both, &[], |_| Some(1))
            .unwrap();
        assert_eq!(affinity.finish_session("task-1"), 2);
        assert_eq!(affinity.active_sessions("http://w1:8000"), 1);
        assert_eq!(affinity.finish_session("task-10"), 1);
    }
}
