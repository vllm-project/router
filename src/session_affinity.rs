//! Session pin in front of a stateless policy.
//!
//! The module stores the worker for a session key. It calls the policy only
//! when that pin is missing, expired, the worker is gone, or soft mode finds
//! the pin at or above the pool's rounded-up mean.
//!
//! Routers use it in two steps. [`SessionAffinity::for_policy`] is the one gate:
//! it answers whether a pin sits in front of a policy. [`SessionAffinity::select`]
//! then routes one request, for the regular router and for each P/D stage.
//!
//! A pin belongs to one worker registration. A worker removed and added again
//! at the same URL is a new instance: its old pins neither match nor count.
//!
//! With a parent header ([`SessionAffinity::with_parent_header`]), a new
//! session whose request names a live parent session binds to the parent's
//! worker instead of running the policy, within a fan-out bound.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use http::{HeaderMap, HeaderName};

use crate::core::Worker;
use crate::policies::prefill_charge::SizedPrompt;
use crate::policies::{get_healthy_worker_indices, LoadBalancingPolicy, PreparedCacheSelection};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffinityOutcome {
    NoSession,
    StickyHit,
    Bind,
    Rebind,
    RetryBypass,
    /// A new session bound to its parent session's worker.
    Inherit,
}

/// Internal routing result. `Kept` stays inside this module: the policy ran
/// and selected the current pin, so the request is not recorded again.
/// Public callers see `StickyHit`, the outcome #658 already returns when the
/// pin stays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteResult {
    NoSession,
    StickyHit,
    Bind,
    Rebind,
    RetryBypass,
    Kept,
    Inherit,
}

impl RouteResult {
    fn published(self) -> AffinityOutcome {
        match self {
            Self::NoSession => AffinityOutcome::NoSession,
            Self::StickyHit | Self::Kept => AffinityOutcome::StickyHit,
            Self::Bind => AffinityOutcome::Bind,
            Self::Rebind => AffinityOutcome::Rebind,
            Self::RetryBypass => AffinityOutcome::RetryBypass,
            Self::Inherit => AffinityOutcome::Inherit,
        }
    }
}

/// Live pins per worker registration, copied for one first pick.
#[derive(Debug, Default)]
pub struct SessionCounts {
    counts: HashMap<usize, usize>,
}

impl SessionCounts {
    pub fn get(&self, worker: &dyn Worker) -> usize {
        self.counts.get(&instance(worker)).copied().unwrap_or(0)
    }
}

/// One request in front of a pin. `registered` and `candidates` name the same
/// workers in the same order.
pub struct PinRequest<'a> {
    pub key: Option<&'a str>,
    /// Registered workers. The pin holds one of these allocations.
    pub registered: &'a [Arc<dyn Worker>],
    /// The workers as the policy ranks them. A P/D stage passes views that
    /// report the stage's sampled load.
    pub candidates: &'a [Arc<dyn Worker>],
    /// URLs that already failed this request.
    pub excluded: &'a [String],
    /// `stage` label of the prefix routing metric.
    pub stage: &'static str,
    /// Parent session id the request names, from
    /// [`SessionAffinity::parent_session`]. Only a new session inherits.
    pub parent: Option<&'a str>,
    /// Place a new session by the candidates' own loads (the policy's signal)
    /// instead of live pin counts. A P/D prefill stage that ranks by prompt
    /// tokens sets it, so the tokens are not replaced by session counts.
    pub rank_by_candidate_load: bool,
    /// Decode commit reuses the admission binder so `finish_session` cannot
    /// rebind this request through a new map entry.
    pub(crate) hold: Option<&'a SessionHold>,
}

/// One keyed request in front of the P/D stage pins.
#[derive(Clone, Copy)]
pub struct StageSession<'a> {
    pub key: &'a str,
    pub pins: &'a StagePins,
    /// Parent session id, from [`StagePins::parent_session`].
    pub parent: Option<&'a str>,
    pub(crate) hold: Option<&'a SessionHold>,
}

impl<'a> StageSession<'a> {
    /// The pin in front of `policy_name` on this stage, if there is one.
    pub fn pin(&self, prefill: bool, policy_name: &str) -> Option<&'a SessionAffinity> {
        if prefill {
            &self.pins.prefill
        } else {
            &self.pins.decode
        }
        .for_policy(policy_name)
    }
}

/// The prompt a token-ranked prefill pick recorded on its session pin
/// ([`SessionAffinity::exchange_prompt`]), with the one it replaced. A request
/// that then never runs prefill withdraws it, so the session's next sticky hit
/// is not credited a prefix the prefill worker never computed.
#[derive(Debug)]
pub(crate) struct RecordedPrompt {
    pin: Arc<SessionAffinity>,
    key: String,
    recorded: SizedPrompt,
    previous: Option<SizedPrompt>,
}

impl RecordedPrompt {
    pub(crate) fn new(
        pin: Arc<SessionAffinity>,
        key: &str,
        recorded: SizedPrompt,
        previous: Option<SizedPrompt>,
    ) -> Self {
        Self {
            pin,
            key: key.to_string(),
            recorded,
            previous,
        }
    }

    /// Put the session's previous prompt back, unless a later request has
    /// recorded its own since.
    pub(crate) fn withdraw(&self) {
        self.pin
            .restore_prompt(&self.key, &self.recorded, self.previous.clone());
    }
}

/// The pin of each P/D stage. The maps are separate, so a prefill URL cannot
/// move a decode count.
#[derive(Debug, Clone)]
pub struct StagePins {
    pub prefill: Arc<SessionAffinity>,
    pub decode: Arc<SessionAffinity>,
}

impl StagePins {
    pub fn off() -> Self {
        Self {
            prefill: Arc::new(SessionAffinity::off()),
            decode: Arc::new(SessionAffinity::off()),
        }
    }

    /// The parent session id a request names, when either stage pin is on
    /// with a parent header.
    pub fn parent_session<'h>(&self, headers: Option<&'h HeaderMap>) -> Option<&'h str> {
        self.prefill
            .parent_session(headers)
            .or_else(|| self.decode.parent_session(headers))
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
    /// The session's last P/D prefill prompt on this worker, kept by a stage
    /// that ranks by prompt tokens to size its next sticky hit. A new pin, or
    /// one bound to another worker, starts without one.
    prompt: Option<SizedPrompt>,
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

/// Pin key for an identity the caller already resolved.
pub(crate) fn pin_key_from_identity(
    identity: &crate::request_identity::StableIdentity,
    model: Option<&str>,
) -> String {
    pin_key(
        identity.source.as_str(),
        &identity.program_id,
        model.unwrap_or(""),
    )
}

/// Resolve identity and build the pin key. Production callers that already
/// hold the identity use [`pin_key_from_identity`].
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) fn pin_key_of(
    headers: Option<&http::HeaderMap>,
    fields: crate::request_identity::IdentityFields<'_>,
    model: Option<&str>,
) -> Option<String> {
    let identity = crate::request_identity::resolve_affinity_identity(headers, fields)
        .ok()
        .flatten()?;
    Some(pin_key_from_identity(&identity, model))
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
    /// Header naming a new session's parent session id. `None`: no session
    /// inherits.
    parent_header: Option<HeaderName>,
    store: Mutex<SessionStore>,
}

impl SessionAffinity {
    pub fn off() -> Self {
        Self {
            mode: Mode::Off,
            ttl: Duration::from_secs(7200),
            parent_header: None,
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn hard(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Hard,
            ttl: Duration::from_secs(ttl_secs),
            parent_header: None,
            store: Mutex::new(SessionStore::default()),
        }
    }

    pub fn soft(ttl_secs: u64) -> Self {
        Self {
            mode: Mode::Soft,
            ttl: Duration::from_secs(ttl_secs),
            parent_header: None,
            store: Mutex::new(SessionStore::default()),
        }
    }

    /// Let a new session inherit its parent session's worker. `header` names
    /// the request header that carries the parent's session id; `None` turns
    /// inheritance off.
    pub fn with_parent_header(mut self, header: Option<HeaderName>) -> Self {
        self.parent_header = header;
        self
    }

    /// The parent session id a request names, when this pin is on and has a
    /// parent header. An empty value names no parent.
    pub fn parent_session<'h>(&self, headers: Option<&'h HeaderMap>) -> Option<&'h str> {
        let name = self.parent_header.as_ref().filter(|_| self.is_enabled())?;
        let value = headers?.get(name)?.to_str().ok()?.trim();
        (!value.is_empty()).then_some(value)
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

    /// The one gate. Returns this pin when it is on and sits in front of
    /// `policy_name`. Policies that already pin, or that own the key, keep
    /// their own placement and get `None`.
    pub fn for_policy(&self, policy_name: &str) -> Option<&Self> {
        (self.is_enabled() && Self::applies(policy_name)).then_some(self)
    }

    /// Whether a pin may sit in front of `policy_name`. Policies that already
    /// pin, or that own the key, stay outside this module.
    pub fn applies(policy_name: &str) -> bool {
        !matches!(
            policy_name,
            "kv_aware" | "consistent_hash" | "rendezvous_hash" | "sticky_least_loaded"
        )
    }

    /// Keep a binder for `key` until the deferred decode commits. Admission
    /// has not bound the decode pin yet, so `finish_session` would otherwise
    /// miss this request and the commit would install a pin for a session
    /// that already ended.
    ///
    /// The hold also keeps the request's `parent`, so the commit can inherit.
    pub(crate) fn hold(
        self: &Arc<Self>,
        key: Option<&str>,
        parent: Option<&str>,
    ) -> Option<SessionHold> {
        if !self.is_enabled() {
            return None;
        }
        let key = key.filter(|key| !key.is_empty())?;
        let binder = {
            let mut store = self.store.lock().unwrap();
            evict_expired(&mut store, self.ttl, Instant::now());
            store.binder(key)
        };
        Some(SessionHold {
            affinity: Arc::clone(self),
            key: key.to_string(),
            parent: parent.map(str::to_string),
            binder: Some(binder),
        })
    }

    /// Route one request through the pin, with `policy` behind it.
    ///
    /// A new session that names a live parent goes to the parent's worker
    /// when the fan-out bound allows. Otherwise a policy that ranks by load
    /// places a new session by live pin counts, and any other placement runs
    /// `first_pick`, which gets the URLs to skip. A sticky hit or an inherited
    /// placement does not run the policy, so the policy records it, with the
    /// `prompt` prepared for that worker, as a sticky hit.
    pub fn select<'p>(
        &self,
        policy: &dyn LoadBalancingPolicy,
        request: PinRequest<'_>,
        first_pick: impl FnOnce(&[String]) -> Option<usize>,
        prompt: impl FnOnce(&Arc<dyn Worker>) -> Option<&'p PreparedCacheSelection>,
    ) -> Option<(usize, AffinityOutcome)> {
        self.select_pin(policy, request, first_pick, prompt)
            .map(|(idx, outcome)| (idx, outcome.published()))
    }

    pub(crate) fn select_pin<'p>(
        &self,
        policy: &dyn LoadBalancingPolicy,
        request: PinRequest<'_>,
        first_pick: impl FnOnce(&[String]) -> Option<usize>,
        prompt: impl FnOnce(&Arc<dyn Worker>) -> Option<&'p PreparedCacheSelection>,
    ) -> Option<(usize, RouteResult)> {
        // P/D candidates report the stage sample. Regular candidates report
        // in-flight load. Fair share reads that same sample, and only in soft
        // mode: hard hits and unkeyed requests do not scan the pool.
        let loads: Vec<usize> = if self.mode == Mode::Soft {
            request
                .candidates
                .iter()
                .map(|worker| worker.load())
                .collect()
        } else {
            Vec::new()
        };
        let load_view = (self.mode == Mode::Soft).then_some(loads.as_slice());
        let parent = request
            .parent
            .or_else(|| request.hold.and_then(SessionHold::parent));
        let (idx, outcome) = self.route_with(
            request.key,
            request.registered,
            request.excluded,
            policy.ranks_by_load() && !request.rank_by_candidate_load,
            RouteHold {
                held: request.hold,
                loads: load_view,
                parent,
            },
            |counts, avoid| {
                let base = retry_exclusions(request.candidates, request.excluded);
                let owned;
                let excluded = if let Some(pin) = avoid {
                    let mut list = base.to_vec();
                    list.push(request.candidates[pin].url().to_string());
                    owned = list;
                    owned.as_slice()
                } else {
                    base
                };
                match counts {
                    Some(counts) => pick_by_session_counts(policy, &request, excluded, counts)
                        .or_else(|| {
                            // The alternative that justified skipping the pin
                            // can leave the pool before this rank. Retry
                            // failures stay excluded; the pin can still serve.
                            avoid.and_then(|_| {
                                pick_by_session_counts(policy, &request, base, counts)
                            })
                        }),
                    None => first_pick(excluded),
                }
            },
        )?;
        if matches!(outcome, RouteResult::StickyHit | RouteResult::Inherit) {
            let prompt = prompt(&request.registered[idx]);
            policy.record_sticky_hit(request.candidates[idx].as_ref(), prompt, request.stage);
        }
        Some((idx, outcome))
    }

    /// Record `prompt` as the session's latest prefill prompt on its pin and
    /// return the one it replaces. Records nothing without a pin for `key`:
    /// the module is off, or `finish_session` ended the session.
    pub(crate) fn exchange_prompt(&self, key: &str, prompt: SizedPrompt) -> Option<SizedPrompt> {
        if !self.is_enabled() {
            return None;
        }
        let mut store = self.store.lock().unwrap();
        store.pins.get_mut(key)?.prompt.replace(prompt)
    }

    /// Put `previous` back as the session's prompt while its pin still holds
    /// `recorded`. A newer request's prompt, or a pin bound again since, is
    /// left alone.
    fn restore_prompt(&self, key: &str, recorded: &SizedPrompt, previous: Option<SizedPrompt>) {
        if !self.is_enabled() {
            return;
        }
        let mut store = self.store.lock().unwrap();
        if let Some(pin) = store.pins.get_mut(key) {
            if pin.prompt.as_ref() == Some(recorded) {
                pin.prompt = previous;
            }
        }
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

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn binder_count(&self) -> usize {
        self.store.lock().unwrap().binders.len()
    }

    /// Release `session_id` and every `session_id:*` pin. `task-10` is kept.
    pub fn finish_session(&self, session_id: &str) -> usize {
        if !self.is_enabled() {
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

    /// Route one request. `first_pick` is the policy; it runs only when there
    /// is no usable pin, outside the store lock. It gets live pin counts only
    /// on a keyed request and only when `wants_session_counts`; otherwise it
    /// ranks by its own signal.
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
        self.route_with(
            key,
            workers,
            excluded,
            wants_session_counts,
            RouteHold {
                held: None,
                loads: None,
                parent: None,
            },
            |counts, _avoid| first_pick(counts),
        )
        .map(|(idx, outcome)| (idx, outcome.published()))
    }

    fn route_with<F>(
        &self,
        key: Option<&str>,
        workers: &[Arc<dyn Worker>],
        excluded: &[String],
        wants_session_counts: bool,
        route: RouteHold<'_>,
        first_pick: F,
    ) -> Option<(usize, RouteResult)>
    where
        F: FnOnce(Option<&SessionCounts>, Option<usize>) -> Option<usize>,
    {
        let held = route.held;
        // Soft fair share must see one load sample per worker. Public `route`
        // does not pass a snapshot, so take one here instead of reading
        // `Worker::load` again inside the share check.
        let owned_loads = (self.mode == Mode::Soft && route.loads.is_none()).then(|| {
            workers
                .iter()
                .map(|worker| worker.load())
                .collect::<Vec<_>>()
        });
        let parent = route.parent;
        let loads = if self.mode == Mode::Soft {
            route.loads.or(owned_loads.as_deref())
        } else {
            None
        };
        if !self.is_enabled() {
            let idx = first_pick(None, None)?;
            return Some((idx, RouteResult::NoSession));
        }
        let Some(key) = key.filter(|key| !key.is_empty()) else {
            {
                let mut store = self.store.lock().unwrap();
                evict_expired(&mut store, self.ttl, Instant::now());
            }
            let idx = first_pick(None, None)?;
            return Some((idx, RouteResult::NoSession));
        };
        // A deferred commit carries the admission binder. If finish_session
        // already aborted it, place without looking up the key — a new binder
        // would rebind a session that just ended.
        if held.is_some_and(SessionHold::aborted) {
            let idx = first_pick(None, None)?;
            return Some((idx, RouteResult::NoSession));
        }

        let binder = match held.and_then(SessionHold::binder) {
            Some(binder) => binder,
            None => {
                let mut store = self.store.lock().unwrap();
                evict_expired(&mut store, self.ttl, Instant::now());
                store.binder(key)
            }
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
                let idx = first_pick(None, None)?;
                return Some((idx, RouteResult::NoSession));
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
                    let idx = first_pick(counts.as_ref(), None)?;
                    return Some((idx, RouteResult::RetryBypass));
                }
                // A retry keeps the pin that is current now. A concurrent turn
                // may already have moved it off the worker this attempt failed
                // on; soft fair share must not overwrite that newer pin.
                if self.mode != Mode::Soft || !excluded.is_empty() {
                    touch(&mut store, key, self.ttl, now);
                    return Some((idx, RouteResult::StickyHit));
                }
                // Fair share reads the healthy workers this request can still
                // use. Do that outside the map lock, then touch only if this
                // pin is still the one we saw.
                drop(store);
                let holds = holds_under_fair_share(workers, idx, loads, excluded);
                let mut store = self.store.lock().unwrap();
                // finish_session can retire this binder during the scan. A new
                // binder on the same worker must not be touched by the old request.
                let same_binder = store
                    .binders
                    .get(key)
                    .is_some_and(|current| Arc::ptr_eq(current, &binder));
                if holds && same_binder && live_pin(&store, key, workers) == Some(idx) {
                    touch(&mut store, key, self.ttl, Instant::now());
                    return Some((idx, RouteResult::StickyHit));
                }
                (snapshot(&store), store.pins.contains_key(key), Some(idx))
            } else {
                // Only a new session inherits: a pin that is no longer usable
                // is placed again as usual. An expired pin was evicted above.
                // The bound check and the insert share this lock, so
                // concurrent siblings each see the pins the others took. A
                // soft pin also needs the parent's worker below fair share,
                // as a sticky hit does; only a child's first turn scans here.
                let had_pin = store.pins.contains_key(key);
                if let Some(idx) = parent
                    .filter(|_| !had_pin)
                    .and_then(|parent| parent_worker(&store, key, parent, workers, excluded))
                    .filter(|&idx| {
                        self.mode != Mode::Soft
                            || holds_under_fair_share(workers, idx, loads, excluded)
                    })
                {
                    self.store_pin(&mut store, key, &workers[idx], now);
                    tracing::debug!(
                        session = key,
                        parent,
                        worker = workers[idx].url(),
                        "new session inherits its parent session's worker"
                    );
                    return Some((idx, RouteResult::Inherit));
                }
                (snapshot(&store), had_pin, None)
            }
        };

        // Over fair share, skip the rejected pin when another worker is still
        // in the pool. Soft avoidance stays out of the retry-failure list, so
        // an unhealthy untried worker cannot reopen a failed pin.
        let avoid = rejected.filter(|&idx| has_alternative(workers, idx, excluded));
        let picked = first_pick(counts.as_ref(), avoid);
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
            return Some((idx, RouteResult::NoSession));
        }
        // The policy already ran. Staying on the rejected pin is not a sticky
        // hit: that label means the policy was skipped, and the router would
        // record the request a second time. Callers see StickyHit, the same
        // public outcome #658 already returns when the pin stays.
        let outcome = if !had_pin {
            RouteResult::Bind
        } else if rejected == Some(idx) {
            RouteResult::Kept
        } else {
            RouteResult::Rebind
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
        self.store_pin(&mut store, key, worker, now);
        true
    }

    /// Point `key` at `worker`, with the caller holding the store lock.
    fn store_pin(
        &self,
        store: &mut SessionStore,
        key: &str,
        worker: &Arc<dyn Worker>,
        now: Instant,
    ) {
        if let Some(previous) = store.pins.get(key).map(|pin| pin.last_access) {
            store
                .expiry
                .remove(&(deadline(previous, self.ttl), key.to_string()));
        }
        let current = instance(worker.as_ref());
        // A soft pin the policy picked again keeps its worker's prompt.
        let prompt = store
            .pins
            .get_mut(key)
            .filter(|pin| pin.instance() == current)
            .and_then(|pin| pin.prompt.take());
        let previous = store.pins.insert(
            key.to_string(),
            Pin {
                worker: Arc::downgrade(worker),
                last_access: now,
                prompt,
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
    }

    /// A failed first pick must not leave a binder behind: expiry only walks
    /// pins, so nothing else would ever drop it.
    fn drop_unused_binder(&self, key: &str, binder: Arc<Binder>) {
        drop(binder);
        self.store.lock().unwrap().release_idle_binder(key);
    }
}

/// Optional decode hold, the load sample used by soft fair share, and the
/// parent session a new key may inherit from.
struct RouteHold<'a> {
    held: Option<&'a SessionHold>,
    loads: Option<&'a [usize]>,
    parent: Option<&'a str>,
}

/// Binder held from deferred admission until the decode commit finishes.
#[derive(Debug)]
pub(crate) struct SessionHold {
    affinity: Arc<SessionAffinity>,
    key: String,
    /// Parent session id the admitted request named.
    parent: Option<String>,
    binder: Option<Arc<Binder>>,
}

impl SessionHold {
    pub(crate) fn aborted(&self) -> bool {
        self.binder
            .as_ref()
            .is_some_and(|binder| binder.aborted.load(Ordering::Acquire))
    }

    fn binder(&self) -> Option<Arc<Binder>> {
        self.binder.clone()
    }

    fn parent(&self) -> Option<&str> {
        self.parent.as_deref()
    }
}

impl Drop for SessionHold {
    fn drop(&mut self) {
        if let Some(binder) = self.binder.take() {
            self.affinity.drop_unused_binder(&self.key, binder);
        }
    }
}

/// Same fair share as kv_aware decode: `ceil((sum(load) + 1) / n)`.
/// The pin stays only while its load is strictly below that share.
/// `n` and the sum cover healthy workers this request can still use.
fn sampled_load(workers: &[Arc<dyn Worker>], index: usize, loads: Option<&[usize]>) -> usize {
    loads
        .and_then(|loads| loads.get(index).copied())
        .unwrap_or_else(|| workers[index].load())
}

fn eligible_for_share(worker: &dyn Worker, excluded: &[String]) -> bool {
    worker.is_healthy() && worker.is_available() && !excluded.iter().any(|url| url == worker.url())
}

fn holds_under_fair_share(
    workers: &[Arc<dyn Worker>],
    pinned: usize,
    loads: Option<&[usize]>,
    excluded: &[String],
) -> bool {
    let eligible: Vec<usize> = (0..workers.len())
        .filter(|&index| eligible_for_share(workers[index].as_ref(), excluded))
        .collect();
    let width = eligible.len() as u128;
    if width == 0 || !eligible.contains(&pinned) {
        return false;
    }
    let sum = eligible
        .iter()
        .map(|&index| sampled_load(workers, index, loads) as u128)
        .sum::<u128>();
    let fair_share = (sum + 1).div_ceil(width);
    (sampled_load(workers, pinned, loads) as u128) < fair_share
}

/// A healthy worker outside the pin and outside the retry list. An unhealthy
/// worker is not a place to move, so it does not make soft mode leave the pin.
fn has_alternative(workers: &[Arc<dyn Worker>], pinned: usize, excluded: &[String]) -> bool {
    get_healthy_worker_indices(workers)
        .into_iter()
        .any(|index| index != pinned && !excluded.iter().any(|item| item == workers[index].url()))
}

/// Same rule as `kv_aware`: once every healthy worker has failed this request,
/// retry them all instead of returning no worker.
fn retry_exclusions<'a>(workers: &[Arc<dyn Worker>], excluded: &'a [String]) -> &'a [String] {
    let every_healthy_failed = get_healthy_worker_indices(workers)
        .iter()
        .all(|&idx| excluded.iter().any(|url| url == workers[idx].url()));
    if every_healthy_failed {
        &[]
    } else {
        excluded
    }
}

fn pick_by_session_counts(
    policy: &dyn LoadBalancingPolicy,
    request: &PinRequest<'_>,
    excluded: &[String],
    counts: &SessionCounts,
) -> Option<usize> {
    let loads: Vec<(usize, usize)> = get_healthy_worker_indices(request.candidates)
        .into_iter()
        .filter(|&idx| {
            !excluded
                .iter()
                .any(|url| url == request.candidates[idx].url())
        })
        .map(|idx| (idx, counts.get(request.registered[idx].as_ref())))
        .collect();
    policy.select_by_loads(request.candidates, &loads)
}

/// Worker that a new session `key` inherits from session `parent`.
///
/// The parent is the session `finish_session(parent)` would end: its own pin
/// and its `parent:*` agents, with the same identity source and model as
/// `key`. The most recently used of those pins wins when it is live on a
/// usable worker that holds at most the fewest pins of any usable worker plus
/// `max(1, 10%` of their mean`)`, so a large fan-out cannot pile onto one
/// worker. A fixed slack of one would refuse all but the first child or two
/// once workers hold hundreds of sessions each.
fn parent_worker(
    store: &SessionStore,
    key: &str,
    parent: &str,
    workers: &[Arc<dyn Worker>],
    excluded: &[String],
) -> Option<usize> {
    let usable = |worker: &Arc<dyn Worker>| {
        worker.is_healthy()
            && worker.is_available()
            && !excluded.iter().any(|url| url == worker.url())
    };
    let scope = scope_of(key);
    let (idx, _) = store
        .keys_of_session(parent)
        .iter()
        .filter(|other| other.as_str() != key && scope_of(other) == scope)
        .filter_map(|other| {
            let idx = live_pin(store, other, workers)?;
            Some((idx, store.pins.get(other)?.last_access))
        })
        .filter(|&(idx, _)| usable(&workers[idx]))
        .max_by_key(|&(_, last_access)| last_access)?;
    let pins = |worker: &Arc<dyn Worker>| {
        store
            .counts
            .get(&instance(worker.as_ref()))
            .copied()
            .unwrap_or(0)
    };
    let loads: Vec<usize> = workers.iter().filter(|w| usable(w)).map(pins).collect();
    let fewest = *loads.iter().min()?;
    let mean = loads.iter().sum::<usize>() as f64 / loads.len() as f64;
    (pins(&workers[idx]) as f64 <= fewest as f64 + (0.1 * mean).max(1.0)).then_some(idx)
}

/// Identity source and model segments of a `source|identity|model` key.
fn scope_of(key: &str) -> Option<(&str, &str)> {
    let (source, rest) = key.split_once('|')?;
    Some((source, rest.rsplit_once('|').map_or("", |(_, model)| model)))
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
    use crate::core::worker::WorkerMetadata;
    use crate::core::{BasicWorker, CircuitBreaker, WorkerResult, WorkerType};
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

    fn pin_request<'a>(
        key: &'a str,
        workers: &'a [Arc<dyn Worker>],
        excluded: &'a [String],
    ) -> PinRequest<'a> {
        PinRequest {
            key: Some(key),
            registered: workers,
            candidates: workers,
            excluded,
            stage: "regular",
            rank_by_candidate_load: false,
            parent: None,
            hold: None,
        }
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
        let policy = crate::policies::RoundRobinPolicy::new();
        for (loads, pin, stays) in cases {
            let affinity = SessionAffinity::soft(7200);
            let workers = with_loads(&loads);
            let (bound, outcome) = affinity
                .select(
                    &policy,
                    pin_request("chat", &workers, &[]),
                    |_| Some(pin),
                    |_| None,
                )
                .unwrap();
            assert_eq!((bound, outcome), (pin, AffinityOutcome::Bind));
            if stays {
                let (again, outcome) = affinity
                    .select(
                        &policy,
                        pin_request("chat", &workers, &[]),
                        |_| panic!("soft pin moved"),
                        |_| None,
                    )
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
                    .select(
                        &policy,
                        pin_request("chat", &workers, &[]),
                        |_| Some(lightest),
                        |_| None,
                    )
                    .unwrap();
                assert_eq!((again, outcome), (lightest, AffinityOutcome::Rebind));
                assert_ne!(again, pin);
            }
        }

        let hard = SessionAffinity::hard(7200);
        let workers = with_loads(&[5, 1, 0]);
        hard.select(
            &policy,
            pin_request("chat", &workers, &[]),
            |_| Some(0),
            |_| None,
        )
        .unwrap();
        let (again, outcome) = hard
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| panic!("hard pin moved"),
                |_| None,
            )
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
    }

    #[test]
    fn soft_fair_share_ignores_unhealthy_and_retry_excluded_workers() {
        let policy = crate::policies::RoundRobinPolicy::new();
        for exclude_busy in [false, true] {
            let affinity = SessionAffinity::soft(7200);
            let workers = with_loads(&[2, 0, 9]);
            let excluded = if exclude_busy {
                vec![workers[2].url().to_string()]
            } else {
                workers[2].set_healthy(false);
                Vec::new()
            };
            affinity
                .select(
                    &policy,
                    pin_request("chat", &workers, &[]),
                    |_| Some(0),
                    |_| None,
                )
                .unwrap();
            if exclude_busy {
                // A retry keeps the current pin even when another worker
                // is excluded from this attempt.
                let (again, outcome) = affinity
                    .select(
                        &policy,
                        pin_request("chat", &workers, &excluded),
                        |_| panic!("retry rebound the pin"),
                        |_| None,
                    )
                    .unwrap();
                assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
            } else {
                let (again, outcome) = affinity
                    .select(
                        &policy,
                        pin_request("chat", &workers, &excluded),
                        |skip| {
                            assert!(skip.iter().any(|url| url == workers[0].url()));
                            Some(1)
                        },
                        |_| None,
                    )
                    .unwrap();
                assert_eq!((again, outcome), (1, AffinityOutcome::Rebind));
            }
        }
    }

    #[test]
    fn soft_over_share_skips_the_pin_when_another_worker_exists() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        let policy = crate::policies::RoundRobinPolicy::new();
        affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        let (again, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |excluded| {
                    assert!(excluded.iter().any(|url| url == workers[0].url()));
                    Some(1)
                },
                |_| None,
            )
            .unwrap();
        assert_eq!((again, outcome), (1, AffinityOutcome::Rebind));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
    }

    #[test]
    fn soft_over_share_stays_when_the_pick_does_not_move() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        let policy = crate::policies::RoundRobinPolicy::new();
        let excluded = ["http://w1:8000".to_string()];
        affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        let (again, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &excluded),
                |_| panic!("retry exclusion left only the pin eligible"),
                |_| None,
            )
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }

    #[test]
    fn soft_over_share_keeps_the_pin_when_the_other_worker_is_unhealthy() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0]);
        workers[1].set_healthy(false);
        let policy = crate::policies::RoundRobinPolicy::new();
        affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        let (again, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| panic!("the only healthy worker is the pin"),
                |_| None,
            )
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }

    #[test]
    fn soft_count_pick_keeps_the_pin_when_avoidance_empties_the_pool() {
        let affinity = SessionAffinity::soft(7200);
        let pinned = BasicWorker::new("http://w0:8000".into(), WorkerType::Regular);
        for _ in 0..5 {
            pinned.increment_load();
        }
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(pinned),
            Arc::new(DropAfterAvailable::new(
                BasicWorker::new("http://w1:8000".into(), WorkerType::Regular),
                2,
            )),
        ];
        let round_robin = crate::policies::RoundRobinPolicy::new();
        affinity
            .select(
                &round_robin,
                pin_request("chat", &workers[..1], &[]),
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        let (again, outcome) = affinity
            .select(
                &crate::policies::LeastLoadPolicy::new(),
                pin_request("chat", &workers, &[]),
                |_| panic!("least_load ranks by session counts, not this callback"),
                |_| None,
            )
            .unwrap();
        assert_eq!((again, outcome), (0, AffinityOutcome::StickyHit));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }

    #[derive(Debug)]
    struct DropAfterAvailable {
        inner: BasicWorker,
        remaining: AtomicUsize,
    }

    #[cfg_attr(coverage_nightly, coverage(off))]
    impl DropAfterAvailable {
        fn new(inner: BasicWorker, remaining: usize) -> Self {
            Self {
                inner,
                remaining: AtomicUsize::new(remaining),
            }
        }
    }

    #[async_trait::async_trait]
    #[cfg_attr(coverage_nightly, coverage(off))]
    impl Worker for DropAfterAvailable {
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn worker_type(&self) -> WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> crate::core::ConnectionMode {
            self.inner.connection_mode()
        }
        fn is_healthy(&self) -> bool {
            self.inner.is_healthy()
        }
        fn set_healthy(&self, healthy: bool) {
            self.inner.set_healthy(healthy)
        }
        fn is_available(&self) -> bool {
            self.remaining
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                    Some(n.saturating_sub(1))
                })
                .map(|n| n > 0)
                .unwrap_or(false)
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load()
        }
        fn decrement_load(&self) {
            self.inner.decrement_load()
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed()
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker(&self) -> &CircuitBreaker {
            self.inner.circuit_breaker()
        }
    }

    #[test]
    fn soft_stage_load_overrides_in_flight_load() {
        // Occupancy, not Worker::load() on the registration, decides the P/D
        // fair share. These registrations stay at in-flight 0, so a pin that
        // read the registered load would stay. Occupancy [1, 0] is at the
        // share and must move.
        let affinity = SessionAffinity::soft(7200);
        let registered = pool(&["http://w0:8000", "http://w1:8000"]);
        let idle = with_sampled(&registered, &[0, 0]);
        let busy = with_sampled(&registered, &[1, 0]);
        let policy = crate::policies::RoundRobinPolicy::new();
        affinity
            .select(
                &policy,
                PinRequest {
                    key: Some("chat"),
                    registered: &registered,
                    candidates: &idle,
                    excluded: &[],
                    stage: "prefill",
                    rank_by_candidate_load: false,
                    parent: None,
                    hold: None,
                },
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        let (stayed, outcome) = affinity
            .select(
                &policy,
                PinRequest {
                    key: Some("chat"),
                    registered: &registered,
                    candidates: &idle,
                    excluded: &[],
                    stage: "prefill",
                    rank_by_candidate_load: false,
                    parent: None,
                    hold: None,
                },
                |_| panic!("soft pin moved under fair share"),
                |_| None,
            )
            .unwrap();
        assert_eq!((stayed, outcome), (0, AffinityOutcome::StickyHit));
        let (moved, outcome) = affinity
            .select(
                &policy,
                PinRequest {
                    key: Some("chat"),
                    registered: &registered,
                    candidates: &busy,
                    excluded: &[],
                    stage: "prefill",
                    rank_by_candidate_load: false,
                    parent: None,
                    hold: None,
                },
                |skip| {
                    assert!(skip.iter().any(|url| url == registered[0].url()));
                    Some(1)
                },
                |_| None,
            )
            .unwrap();
        assert_eq!((moved, outcome), (1, AffinityOutcome::Rebind));
        assert_eq!(affinity.active_sessions(registered[0].as_ref()), 0);
        assert_eq!(affinity.active_sessions(registered[1].as_ref()), 1);
    }

    fn with_sampled(registered: &[Arc<dyn Worker>], loads: &[usize]) -> Vec<Arc<dyn Worker>> {
        registered
            .iter()
            .zip(loads)
            .map(|(worker, load)| {
                crate::policies::pd::with_sampled_load_for_test(worker.clone(), *load)
            })
            .collect()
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
    fn soft_same_worker_records_one_policy_decision() {
        let affinity = SessionAffinity::soft(7200);
        let workers = with_loads(&[5, 0, 0]);
        let policy = crate::policies::RoundRobinPolicy::new();
        let calls = AtomicUsize::new(0);
        affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Some(0)
                },
                |_| None,
            )
            .unwrap();
        let (_, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Some(0)
                },
                |_| None,
            )
            .unwrap();
        assert_eq!(outcome, AffinityOutcome::StickyHit);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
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
    fn soft_retry_keeps_a_pin_moved_by_a_concurrent_turn() {
        // A later turn can move the pin while an earlier attempt is retrying.
        // The retry excludes only the worker that failed, so RetryBypass does
        // not run. Soft fair share must not overwrite the newer pin.
        let affinity = SessionAffinity::soft(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let policy = crate::policies::RoundRobinPolicy::new();
        affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        workers[0].increment_load();
        workers[0].increment_load();
        let (moved, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &[]),
                |_| Some(2),
                |_| None,
            )
            .unwrap();
        assert_eq!((moved, outcome), (2, AffinityOutcome::Rebind));
        workers[2].increment_load();
        workers[2].increment_load();
        let excluded = [workers[0].url().to_string()];
        let (retry, outcome) = affinity
            .select(
                &policy,
                pin_request("chat", &workers, &excluded),
                |_| Some(1),
                |_| None,
            )
            .unwrap();
        assert_eq!((retry, outcome), (2, AffinityOutcome::StickyHit));
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 0);
        assert_eq!(affinity.active_sessions(workers[2].as_ref()), 1);
    }

    #[derive(Debug)]
    struct RacingLoad {
        inner: BasicWorker,
        reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    #[cfg_attr(coverage_nightly, coverage(off))]
    impl Worker for RacingLoad {
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn worker_type(&self) -> WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> crate::core::ConnectionMode {
            self.inner.connection_mode()
        }
        fn is_healthy(&self) -> bool {
            self.inner.is_healthy()
        }
        fn set_healthy(&self, healthy: bool) {
            self.inner.set_healthy(healthy)
        }
        fn is_available(&self) -> bool {
            self.inner.is_available()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        fn load(&self) -> usize {
            // The first sample is over share. A later live read of the same
            // worker looks idle, which is the public `route()` double-read.
            if self.reads.fetch_add(1, Ordering::SeqCst) == 0 {
                2
            } else {
                1
            }
        }
        fn increment_load(&self) {
            self.inner.increment_load()
        }
        fn decrement_load(&self) {
            self.inner.decrement_load()
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed()
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker(&self) -> &CircuitBreaker {
            self.inner.circuit_breaker()
        }
    }

    #[test]
    fn soft_fair_share_reuses_one_load_sample() {
        let affinity = SessionAffinity::soft(7200);
        let racing = Arc::new(RacingLoad {
            inner: BasicWorker::new("http://w0:8000".into(), WorkerType::Regular),
            reads: AtomicUsize::new(0),
        });
        let workers: Vec<Arc<dyn Worker>> = vec![
            racing.clone(),
            Arc::new(BasicWorker::new(
                "http://w1:8000".into(),
                WorkerType::Regular,
            )),
        ];
        affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(0))
            .unwrap();
        // Public `route` takes the fair-share snapshot once per call.
        assert_eq!(racing.reads.load(Ordering::SeqCst), 1);
        let (again, outcome) = affinity
            .route(Some("chat"), &workers, &[], false, |_| Some(1))
            .unwrap();
        // The bind already consumed the over-share sample. This call must
        // snapshot once more; a second live read of 1 would keep the pin.
        assert_eq!((again, outcome), (1, AffinityOutcome::Rebind));
        assert_eq!(racing.reads.load(Ordering::SeqCst), 2);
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
    fn the_gate_opens_only_for_an_enabled_pin_on_a_stateless_policy() {
        let (hard, off) = (SessionAffinity::hard(7200), SessionAffinity::off());
        for policy in [
            "kv_aware",
            "consistent_hash",
            "rendezvous_hash",
            "sticky_least_loaded",
        ] {
            assert!(!SessionAffinity::applies(policy), "{policy}");
            assert!(hard.for_policy(policy).is_none(), "{policy}");
        }
        for policy in [
            "round_robin",
            "random",
            "least_load",
            "power_of_two",
            "cache_aware",
        ] {
            assert!(SessionAffinity::applies(policy), "{policy}");
            assert!(hard.for_policy(policy).is_some(), "{policy}");
            assert!(off.for_policy(policy).is_none(), "{policy}");
        }
    }

    #[test]
    fn select_ranks_new_sessions_by_the_counts_of_registered_workers() {
        let affinity = SessionAffinity::hard(7200);
        let registered = pool(&["http://w0:8000", "http://w1:8000"]);
        // Same URLs, other allocations: how a P/D stage ranks its workers.
        let candidates = pool(&["http://w0:8000", "http://w1:8000"]);
        candidates[1].increment_load();
        let policy = crate::policies::LeastLoadPolicy::new();
        let place = |key, excluded: &[String]| {
            affinity
                .select(
                    &policy,
                    PinRequest {
                        key: Some(key),
                        registered: &registered,
                        candidates: &candidates,
                        excluded,
                        stage: "regular",
                        rank_by_candidate_load: false,
                        parent: None,
                        hold: None,
                    },
                    |_| panic!("a counted policy ranks by session counts"),
                    |_| None,
                )
                .unwrap()
        };
        let (first, _) = place("a", &[]);
        let (second, _) = place("b", &[]);
        assert_ne!(first, second);
        assert_eq!(affinity.active_sessions(registered[0].as_ref()), 1);
        assert_eq!(affinity.active_sessions(registered[1].as_ref()), 1);

        // A failed worker is skipped until every healthy worker has failed.
        let w0 = "http://w0:8000".to_string();
        assert_eq!(place("c", std::slice::from_ref(&w0)).0, 1);
        let all = [w0, "http://w1:8000".to_string()];
        assert_eq!(place("d", &all).0, 0);
    }

    #[test]
    fn select_ranks_new_sessions_by_candidate_load_when_asked() {
        let affinity = SessionAffinity::hard(7200);
        let registered = pool(&["http://w0:8000", "http://w1:8000"]);
        let policy = crate::policies::LeastLoadPolicy::new();
        // w1 already holds a pin; session counts alone would pick w0.
        affinity
            .route(Some("held"), &registered, &[], false, |_| Some(1))
            .unwrap();
        let place = |key| {
            affinity
                .select(
                    &policy,
                    PinRequest {
                        key: Some(key),
                        registered: &registered,
                        candidates: &registered,
                        excluded: &[],
                        stage: "prefill",
                        rank_by_candidate_load: true,
                        parent: None,
                        hold: None,
                    },
                    |excluded| {
                        assert!(excluded.is_empty());
                        Some(1)
                    },
                    |_| None,
                )
                .unwrap()
        };
        assert_eq!(place("new"), (1, AffinityOutcome::Bind));
        assert_eq!(place("new"), (1, AffinityOutcome::StickyHit));
        assert_eq!(affinity.active_sessions(registered[1].as_ref()), 2);
    }

    #[test]
    fn a_soft_pin_the_policy_picks_again_keeps_its_prompt() {
        let affinity = SessionAffinity::soft(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let route = |loads: &[usize], pick: usize| {
            affinity
                .route_with(
                    Some("s"),
                    &workers,
                    &[],
                    false,
                    RouteHold {
                        held: None,
                        loads: Some(loads),
                        parent: None,
                    },
                    |_, _| Some(pick),
                )
                .unwrap()
        };
        assert_eq!(route(&[0, 0], 0), (0, RouteResult::Bind));
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("ab"))
            .is_none());
        // Over the fair share the policy runs, and picks the pinned worker.
        assert_eq!(route(&[5, 0], 0), (0, RouteResult::Kept));
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("abc"))
            .is_some());
        // Bound to another worker, the pin starts without a prompt.
        assert_eq!(route(&[5, 0], 1), (1, RouteResult::Rebind));
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("abcd"))
            .is_none());
    }

    #[test]
    fn a_pin_keeps_the_last_prompt_until_it_is_rebound_or_finished() {
        use crate::policies::prefill_charge::SizedPrompt;
        let affinity = SessionAffinity::hard(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        // No pin yet: nothing is recorded.
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("a"))
            .is_none());
        affinity
            .route(Some("s"), &workers, &[], false, |_| Some(0))
            .unwrap();
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("a"))
            .is_none());
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("b"))
            .is_some());
        // A sticky hit keeps the prompt.
        let (_, outcome) = affinity
            .route(Some("s"), &workers, &[], false, |_| panic!("pinned"))
            .unwrap();
        assert_eq!(outcome, AffinityOutcome::StickyHit);
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("c"))
            .is_some());
        // Re-bound to another worker, the pin starts without one.
        workers[0].set_healthy(false);
        let (idx, outcome) = affinity
            .route(Some("s"), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::Rebind));
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("d"))
            .is_none());
        // Finishing the session drops the pin and its prompt.
        affinity.finish_session("s");
        assert!(affinity
            .exchange_prompt("s", SizedPrompt::of("e"))
            .is_none());
        // A module that is off records nothing.
        let off = SessionAffinity::off();
        assert!(off.exchange_prompt("s", SizedPrompt::of("a")).is_none());
    }

    #[test]
    fn a_withdrawn_prompt_puts_back_the_previous_one_unless_a_newer_one_came() {
        use crate::policies::prefill_charge::SizedPrompt;
        let affinity = Arc::new(SessionAffinity::hard(7200));
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        affinity
            .route(Some("s"), &workers, &[], false, |_| Some(0))
            .unwrap();
        affinity.exchange_prompt("s", SizedPrompt::of("a"));
        // A request that records "b" and then never runs prefill puts "a" back.
        let record = |prompt: &str| {
            let prompt = SizedPrompt::of(prompt);
            let previous = affinity.exchange_prompt("s", prompt.clone());
            RecordedPrompt::new(affinity.clone(), "s", prompt, previous)
        };
        record("b").withdraw();
        assert_eq!(
            affinity.exchange_prompt("s", SizedPrompt::of("a")),
            Some(SizedPrompt::of("a"))
        );
        // A later request recorded its own prompt: the withdrawal keeps it.
        let skipped = record("c");
        affinity.exchange_prompt("s", SizedPrompt::of("d"));
        skipped.withdraw();
        assert_eq!(
            affinity.exchange_prompt("s", SizedPrompt::of("e")),
            Some(SizedPrompt::of("d"))
        );
        // Bound again since, the pin starts without a prompt and stays so.
        let skipped = record("f");
        workers[0].set_healthy(false);
        affinity
            .route(Some("s"), &workers, &[], false, |_| Some(1))
            .unwrap();
        skipped.withdraw();
        assert_eq!(affinity.exchange_prompt("s", SizedPrompt::of("g")), None);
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
    fn dropping_holds_without_a_pin_releases_the_binder() {
        let affinity = Arc::new(SessionAffinity::hard(7200));
        {
            let holds: Vec<_> = (0..8)
                .map(|i| affinity.hold(Some(&format!("k{i}")), None))
                .collect();
            assert_eq!(affinity.binder_count(), 8);
            drop(holds);
        }
        assert_eq!(affinity.binder_count(), 0);
        assert_index_matches(&affinity);
    }

    #[test]
    fn a_held_binder_does_not_rebind_after_finish_session() {
        let affinity = Arc::new(SessionAffinity::hard(7200));
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let hold = affinity.hold(Some("task-1"), None).unwrap();
        assert_eq!(affinity.finish_session("task-1"), 0);
        assert!(hold.aborted());
        let policy = crate::policies::RoundRobinPolicy::new();
        let (idx, outcome) = affinity
            .select(
                &policy,
                PinRequest {
                    key: Some("task-1"),
                    registered: &workers,
                    candidates: &workers,
                    excluded: &[],
                    stage: "decode",
                    rank_by_candidate_load: false,
                    parent: None,
                    hold: Some(&hold),
                },
                |_| Some(0),
                |_| None,
            )
            .unwrap();
        assert_eq!((idx, outcome), (0, AffinityOutcome::NoSession));
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 0);
        drop(hold);
        let (_idx, outcome) = affinity
            .route(Some("task-1"), &workers, &[], false, |_| Some(1))
            .unwrap();
        assert_eq!(outcome, AffinityOutcome::Bind);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 1);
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

    const PARENT: &str = "x-parent-session-id";

    fn inheriting(ttl_secs: u64) -> SessionAffinity {
        SessionAffinity::hard(ttl_secs).with_parent_header(Some(HeaderName::from_static(PARENT)))
    }

    /// Route `key`, which names session `parent`. A placement that does not
    /// inherit goes to `pick`.
    fn route_child(
        affinity: &SessionAffinity,
        key: &str,
        parent: &str,
        workers: &[Arc<dyn Worker>],
        pick: usize,
    ) -> (usize, AffinityOutcome) {
        affinity
            .route_with(
                Some(key),
                workers,
                &[],
                false,
                RouteHold {
                    held: None,
                    loads: None,
                    parent: Some(parent),
                },
                |_, _| Some(pick),
            )
            .map(|(idx, outcome)| (idx, outcome.published()))
            .unwrap()
    }

    fn bind(affinity: &SessionAffinity, key: &str, workers: &[Arc<dyn Worker>], idx: usize) {
        let (picked, _) = affinity
            .route(Some(key), workers, &[], false, |_| Some(idx))
            .unwrap();
        assert_eq!(picked, idx);
    }

    #[test]
    fn parent_session_reads_the_configured_header_of_an_enabled_pin() {
        let mut headers = HeaderMap::new();
        headers.insert("X-Parent-Session-ID", " p1 ".parse().unwrap());
        let mut blank = HeaderMap::new();
        blank.insert(PARENT, " ".parse().unwrap());

        let affinity = inheriting(7200);
        assert_eq!(affinity.parent_session(Some(&headers)), Some("p1"));
        assert_eq!(affinity.parent_session(Some(&blank)), None);
        assert_eq!(affinity.parent_session(Some(&HeaderMap::new())), None);
        assert_eq!(affinity.parent_session(None), None);

        // No header configured, or the pin is off: no parent.
        assert_eq!(
            SessionAffinity::hard(7200).parent_session(Some(&headers)),
            None
        );
        let off = SessionAffinity::off().with_parent_header(Some(HeaderName::from_static(PARENT)));
        assert_eq!(off.parent_session(Some(&headers)), None);

        // Either P/D stage pin reads it.
        let pins = StagePins {
            prefill: Arc::new(SessionAffinity::off()),
            decode: Arc::new(inheriting(7200)),
        };
        assert_eq!(pins.parent_session(Some(&headers)), Some("p1"));
        assert_eq!(StagePins::off().parent_session(Some(&headers)), None);
    }

    #[test]
    fn a_new_session_inherits_its_parents_worker() {
        let affinity = inheriting(7200);
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        bind(&affinity, "p", &workers, 1);
        bind(&affinity, "s", &workers, 0);
        let parent_access = affinity.store.lock().unwrap().pins["p"].last_access;

        // The policy would pick the idle w2.
        assert_eq!(
            route_child(&affinity, "c", "p", &workers, 2),
            (1, AffinityOutcome::Inherit)
        );
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 2);
        // The child does not refresh the parent's pin.
        assert_eq!(
            affinity.store.lock().unwrap().pins["p"].last_access,
            parent_access
        );

        // The child is a session of its own: it stays when the parent ends.
        assert_eq!(affinity.finish_session("p"), 1);
        let (idx, outcome) = affinity
            .route(Some("c"), &workers, &[], false, |_| {
                panic!("the child holds its own pin")
            })
            .unwrap();
        assert_eq!((idx, outcome), (1, AffinityOutcome::StickyHit));
        assert_index_matches(&affinity);
    }

    #[test]
    fn inheritance_is_bounded_by_pin_counts() {
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);

        // Fewest 0 and a small mean: the slack is one pin. The first child
        // fits (1 <= 0 + 1), the second does not (2 > 0 + 1).
        let affinity = inheriting(7200);
        bind(&affinity, "p", &workers, 0);
        assert_eq!(
            route_child(&affinity, "c1", "p", &workers, 1),
            (0, AffinityOutcome::Inherit)
        );
        assert_eq!(
            route_child(&affinity, "c2", "p", &workers, 1),
            (1, AffinityOutcome::Bind)
        );

        // With more sessions the slack is 10% of the mean pin count.
        let affinity = inheriting(7200);
        for i in 0..40 {
            bind(&affinity, &format!("s{i}"), &workers, i % 2);
        }
        bind(&affinity, "p", &workers, 0);
        let inherited = (0..10)
            .filter(|i| {
                route_child(&affinity, &format!("c{i}"), "p", &workers, 1).1
                    == AffinityOutcome::Inherit
            })
            .count();
        // From 21 against 20 pins, a child inherits while the parent's worker
        // holds at most the fewest plus about 2; the others go to w1, which
        // lets later children inherit again.
        assert_eq!(inherited, 6);
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 27);
        assert_eq!(affinity.active_sessions(workers[1].as_ref()), 24);
    }

    #[test]
    fn a_child_without_a_usable_parent_is_placed_as_usual() {
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let affinity = inheriting(7200);
        bind(&affinity, "p", &workers, 0);

        // An unknown parent, or the session naming itself.
        assert_eq!(
            route_child(&affinity, "orphan", "nobody", &workers, 1),
            (1, AffinityOutcome::Bind)
        );
        assert_eq!(
            route_child(&affinity, "self", "self", &workers, 2),
            (2, AffinityOutcome::Bind)
        );

        // The parent's worker is unhealthy, or already failed this request.
        workers[0].set_healthy(false);
        assert_eq!(
            route_child(&affinity, "c1", "p", &workers, 1),
            (1, AffinityOutcome::Bind)
        );
        workers[0].set_healthy(true);
        let failed = [workers[0].url().to_string()];
        let (idx, outcome) = affinity
            .route_with(
                Some("c2"),
                &workers,
                &failed,
                false,
                RouteHold {
                    held: None,
                    loads: None,
                    parent: Some("p"),
                },
                |_, _| Some(2),
            )
            .unwrap();
        assert_eq!((idx, outcome), (2, RouteResult::Bind));

        // An expired parent.
        let expiring = inheriting(0);
        bind(&expiring, "p", &workers, 0);
        assert_eq!(
            route_child(&expiring, "c", "p", &workers, 1),
            (1, AffinityOutcome::Bind)
        );
        assert_index_matches(&affinity);
    }

    #[test]
    fn a_parent_is_a_session_of_the_same_source_and_model() {
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let affinity = inheriting(7200);
        // A framework header session is pinned under its `:lead` agent.
        bind(
            &affinity,
            &pin_key("framework_header", "p:lead", "m"),
            &workers,
            0,
        );
        for (key, expected) in [
            (pin_key("framework_header", "c:lead", "other"), 1),
            (pin_key("body_session", "c", "m"), 1),
            (pin_key("framework_header", "c:lead", "m"), 0),
        ] {
            assert_eq!(
                route_child(&affinity, &key, "p", &workers, 1).0,
                expected,
                "{key}"
            );
        }
    }

    #[test]
    fn only_a_new_session_inherits() {
        let workers = pool(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let affinity = inheriting(7200);
        bind(&affinity, "p", &workers, 0);
        bind(&affinity, "c", &workers, 1);

        // A pinned session that names a parent stays where it is.
        assert_eq!(
            route_child(&affinity, "c", "p", &workers, 2),
            (1, AffinityOutcome::StickyHit)
        );
        // Its worker goes away: the policy places it again, although the
        // parent's worker is within the bound.
        workers[1].set_healthy(false);
        assert_eq!(
            route_child(&affinity, "c", "p", &workers, 2),
            (2, AffinityOutcome::Rebind)
        );
    }

    #[test]
    fn a_soft_child_inherits_only_below_the_fair_share() {
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let affinity =
            SessionAffinity::soft(7200).with_parent_header(Some(HeaderName::from_static(PARENT)));
        bind(&affinity, "p", &workers, 0);
        let child = |key: &str, loads: &[usize]| {
            affinity
                .route_with(
                    Some(key),
                    &workers,
                    &[],
                    false,
                    RouteHold {
                        held: None,
                        loads: Some(loads),
                        parent: Some("p"),
                    },
                    |_, _| Some(1),
                )
                .unwrap()
        };
        // Fair share ceil((0 + 1) / 2) = 1: the parent's idle worker is below it.
        assert_eq!(child("c1", &[0, 0]), (0, RouteResult::Inherit));
        // Fair share ceil((5 + 1) / 2) = 3: a parent's worker at 5 is not.
        assert_eq!(child("c2", &[5, 0]), (1, RouteResult::Bind));
    }

    #[test]
    fn a_soft_child_reads_one_load_sample() {
        // A child's first turn checks the parent's worker against the fair
        // share on the same one-read snapshot as a sticky hit. RacingLoad
        // reports 2 on its first read and 1 after, so a second live read
        // would put the parent's worker below the share.
        let racing = Arc::new(RacingLoad {
            inner: BasicWorker::new("http://w0:8000".into(), WorkerType::Regular),
            reads: AtomicUsize::new(0),
        });
        let workers: Vec<Arc<dyn Worker>> = vec![
            racing.clone(),
            Arc::new(BasicWorker::new(
                "http://w1:8000".into(),
                WorkerType::Regular,
            )),
        ];
        let affinity =
            SessionAffinity::soft(7200).with_parent_header(Some(HeaderName::from_static(PARENT)));
        bind(&affinity, "p", &workers, 0);
        racing.reads.store(0, Ordering::SeqCst);
        let routed = affinity
            .route_with(
                Some("c"),
                &workers,
                &[],
                false,
                RouteHold {
                    held: None,
                    loads: None,
                    parent: Some("p"),
                },
                |_, _| Some(1),
            )
            .unwrap();
        // Snapshot [2, 0]: fair share ceil((2 + 0 + 1) / 2) = 2; 2 is not below it.
        assert_eq!(routed, (1, RouteResult::Bind));
        assert_eq!(racing.reads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_children_see_each_others_pins() {
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let affinity = inheriting(7200);
        bind(&affinity, "p", &workers, 0);
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for i in 0..8 {
                let (affinity, workers, start) = (&affinity, &workers, &start);
                scope.spawn(move || {
                    start.wait();
                    route_child(affinity, &format!("c{i}"), "p", workers, 1);
                });
            }
        });
        // Each child that inherits was checked against the pins the others
        // already took, so the parent's worker ends at most two pins ahead.
        let (w0, w1) = (
            affinity.active_sessions(workers[0].as_ref()),
            affinity.active_sessions(workers[1].as_ref()),
        );
        assert_eq!(w0 + w1, 9);
        assert!(w0 <= w1 + 2, "w0 {w0}, w1 {w1}");
        assert_index_matches(&affinity);
    }

    #[test]
    fn select_inherits_from_the_request_or_its_hold() {
        let affinity = Arc::new(inheriting(7200));
        let workers = pool(&["http://w0:8000", "http://w1:8000"]);
        let policy = crate::policies::RoundRobinPolicy::new();
        bind(&affinity, "s", &workers, 0);
        bind(&affinity, "p", &workers, 1);
        let place = |key: &str, parent, hold| {
            affinity
                .select(
                    &policy,
                    PinRequest {
                        key: Some(key),
                        registered: &workers,
                        candidates: &workers,
                        excluded: &[],
                        stage: "regular",
                        rank_by_candidate_load: false,
                        parent,
                        hold,
                    },
                    |_| Some(0),
                    |_| None,
                )
                .unwrap()
        };
        assert_eq!(place("c1", Some("p"), None), (1, AffinityOutcome::Inherit));
        // A deferred decode commit names no parent; its hold keeps the one the
        // admitted request named.
        let hold = affinity.hold(Some("c2"), Some("p")).unwrap();
        assert_eq!(
            place("c2", None, Some(&hold)),
            (1, AffinityOutcome::Inherit)
        );
        assert_eq!(place("c3", None, None), (0, AffinityOutcome::Bind));
    }
}
