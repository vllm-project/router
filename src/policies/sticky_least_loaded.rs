//! Sticky least-loaded session routing policy
//!
//! This policy combines session stickiness (so all requests for a given
//! trajectory/session reuse the same vLLM replica and maximize KV cache reuse)
//! with load balancing across replicas (so *new* sessions are assigned to the
//! replica with the fewest active sessions).
//!
//! Behavior:
//! - The router bookkeeps the set of active sessions per replica.
//! - For an existing session: requests with the same session id are routed to
//!   the replica that session was originally assigned to.
//! - For a new session: the session is assigned to the healthy replica with the
//!   least number of active sessions. Ties are broken deterministically using
//!   consistent hashing (rendezvous / highest-random-weight) so that, given the
//!   same set of least-loaded replicas, a session is always assigned to the same
//!   replica.
//! - Sessions expire after a configurable TTL (default 2 hours, overridable via
//!   the `VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S` environment variable). This
//!   protects against leaked sessions when a `finish_session` call is never
//!   received (e.g. a cancelled trajectory).
//! - Sessions can be released explicitly via [`finish_session`].
//!
//! Requests without any session identifier are still load-balanced to the
//! least-loaded replica, but are *not* recorded as active sessions.
//!
//! P/D prefill token mode (`VLLM_ROUTER_SLL_PREFILL_LOAD=tokens`, off by
//! default): on a P/D prefill stage, a new session goes to the replica with
//! the least in-flight prefill work the stage reports, then the fewest active
//! sessions. The policy sizes each prefill request from its body (4 bytes a
//! token): a placement is charged its whole prompt, and a sticky hit only what
//! the prompt grew by since the session's previous request, which the
//! replica's prefix cache does not hold yet. P/D admission keeps these charges
//! until the prefill leg ends. Sessions differ hugely in size, so the number
//! of sessions a prefill replica holds says little about the prefill queued
//! on it. Other stages and the regular router keep the session-count rule.
//!
//! Staying on the same replica does not make the previous prompt a prefix-cache
//! hit: a session may replace its context, for example when it compacts it.
//! A sticky hit is therefore charged only its growth when its body verifiably
//! keeps the previous body: the session records block hashes of the previous
//! body taken from its start and from its end, and the new body must match
//! them up to a single insertion point (new turns are added inside the message
//! list, before the fields that follow it). Up to two partial blocks around
//! that point go unchecked. Any other change is charged the whole prompt.
//!
//! The size estimate is the whole request body, so inline images or audio,
//! tool schemas and sampling fields count as prompt. A session's recorded
//! prompt advances when it is placed, so a turn that is sent again after a
//! failed or cancelled prefill counts as a hit with no growth.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tracing::{debug, info, warn};

use super::get_healthy_worker_indices;
use super::LoadBalancingPolicy;
use super::PrefillCharge;
use super::RequestHeaders;
use crate::core::Worker;
use crate::routing_key;

/// Default session expiration (2 hours), per the design spec.
pub const DEFAULT_SESSION_EXPIRATION_SECS: u64 = 7200;

/// Environment variable to override the session expiration (in seconds).
pub const SESSION_EXPIRATION_ENV: &str = "VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S";

/// Environment variable selecting what a P/D prefill stage places new
/// sessions by: `sessions` (default) or `tokens`.
pub const PREFILL_LOAD_ENV: &str = "VLLM_ROUTER_SLL_PREFILL_LOAD";

/// Request body bytes per estimated prompt token, the router's default
/// tokens-per-byte ratio (0.25) when it does not tokenize.
const BYTES_PER_TOKEN: u64 = 4;

/// Minimum interval between full expiration sweeps to bound per-request cost.
const SWEEP_INTERVAL_SECS: u64 = 60;

/// Block size of a session's body fingerprint.
const FINGERPRINT_BLOCK_BYTES: usize = 1024;

/// What a P/D prefill stage places new sessions by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrefillLoad {
    /// Fewest active sessions, as on every other stage.
    #[default]
    Sessions,
    /// Least load the stage reports, then fewest active sessions; the policy
    /// sizes each prefill request (see the module docs).
    Tokens,
}

/// Bookkeeping for a single active session.
#[derive(Debug)]
struct SessionEntry {
    worker_url: String,
    last_access: Instant,
    /// The session's last prefill request, in prefill token mode.
    prompt: Option<SizedPrompt>,
}

/// A healthy replica a request may go to. `load` is set only when the
/// placement ranks by load.
#[derive(Debug)]
struct Candidate {
    index: usize,
    url: String,
    load: Option<usize>,
}

/// Estimated prompt tokens of a request body.
fn estimate_prompt_tokens(request_text: &str) -> u64 {
    (request_text.len() as u64).div_ceil(BYTES_PER_TOKEN)
}

/// Block hashes of a request body, taken from its start and from its end, to
/// tell whether a later body keeps it (see the module docs). They cost 16 bytes
/// per KiB of body.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BodyFingerprint {
    len: usize,
    /// `head[i]` hashes the first `i + 1` whole blocks.
    head: Vec<u64>,
    /// `tail[i]` hashes the last `i + 1` whole blocks.
    tail: Vec<u64>,
}

impl BodyFingerprint {
    fn of(text: &str) -> Self {
        let bytes = text.as_bytes();
        let chain = |blocks: &mut dyn Iterator<Item = &[u8]>| {
            let mut hasher = DefaultHasher::new();
            blocks
                .map(|block| {
                    hasher.write(block);
                    hasher.finish()
                })
                .collect()
        };
        Self {
            len: bytes.len(),
            head: chain(&mut bytes.chunks_exact(FINGERPRINT_BLOCK_BYTES)),
            tail: chain(&mut bytes.rchunks_exact(FINGERPRINT_BLOCK_BYTES)),
        }
    }

    /// Whether `next` keeps this body around a single insertion point: every
    /// whole block but at most two partial ones matches from the start or
    /// from the end.
    fn continued_by(&self, next: &Self) -> bool {
        if next.len < self.len {
            return false;
        }
        let matching = |ours: &[u64], theirs: &[u64]| {
            ours.iter()
                .zip(theirs)
                .take_while(|(ours, theirs)| ours == theirs)
                .count()
        };
        let verified = (matching(&self.head, &next.head) + matching(&self.tail, &next.tail))
            * FINGERPRINT_BLOCK_BYTES;
        verified + 2 * FINGERPRINT_BLOCK_BYTES > self.len
    }
}

/// A prefill request body as the policy sizes it.
#[derive(Debug, Clone)]
struct SizedPrompt {
    tokens: u64,
    fingerprint: BodyFingerprint,
}

impl SizedPrompt {
    fn of(request_text: &str) -> Self {
        Self {
            tokens: estimate_prompt_tokens(request_text),
            fingerprint: BodyFingerprint::of(request_text),
        }
    }
}

/// Work of a sticky hit: what the prompt grew by since the session's previous
/// request when the new body keeps the previous one. Otherwise, or for a
/// session without a recorded prompt, the prompt is charged whole: the
/// replica's cache may not hold it.
fn hit_charge(prompt: &SizedPrompt, previous: Option<&SizedPrompt>) -> PrefillCharge {
    match previous {
        Some(previous) if previous.fingerprint.continued_by(&prompt.fingerprint) => PrefillCharge {
            new_tokens: prompt.tokens.saturating_sub(previous.tokens),
            cached_tokens: previous.tokens,
        },
        _ => PrefillCharge::whole(prompt.tokens),
    }
}

/// Internal mutable state guarded by a single mutex so that "find least-loaded
/// replica + record session" is atomic across concurrent new-session requests.
#[derive(Debug)]
struct SllState {
    /// session id -> assigned replica
    sessions: HashMap<String, SessionEntry>,
    /// replica url -> number of active sessions
    active_counts: HashMap<String, usize>,
    /// Timestamp of the last expiration sweep.
    last_sweep: Instant,
}

/// Sticky least-loaded routing policy.
#[derive(Debug)]
pub struct StickyLeastLoadedPolicy {
    state: Mutex<SllState>,
    session_expiration: Duration,
    prefill_load: PrefillLoad,
}

impl StickyLeastLoadedPolicy {
    /// Create a new policy, reading the session expiration from the environment
    /// (falling back to [`DEFAULT_SESSION_EXPIRATION_SECS`]) and the P/D
    /// prefill placement from `VLLM_ROUTER_SLL_PREFILL_LOAD`.
    pub fn new() -> Self {
        Self::with_expiration_secs(Self::expiration_secs_from_env())
            .with_prefill_load(Self::prefill_load_from_env())
    }

    /// Create a new policy with an explicit session expiration (in seconds).
    pub fn with_expiration_secs(secs: u64) -> Self {
        Self {
            state: Mutex::new(SllState {
                sessions: HashMap::new(),
                active_counts: HashMap::new(),
                last_sweep: Instant::now(),
            }),
            session_expiration: Duration::from_secs(secs),
            prefill_load: PrefillLoad::default(),
        }
    }

    /// Set what a P/D prefill stage places new sessions by.
    pub fn with_prefill_load(mut self, prefill_load: PrefillLoad) -> Self {
        self.prefill_load = prefill_load;
        self
    }

    fn prefill_load_from_env() -> PrefillLoad {
        Self::parse_prefill_load(std::env::var(PREFILL_LOAD_ENV).ok().as_deref())
    }

    fn parse_prefill_load(value: Option<&str>) -> PrefillLoad {
        match value
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("sessions") => PrefillLoad::Sessions,
            Some("tokens") => PrefillLoad::Tokens,
            Some(other) => {
                warn!(
                    "Invalid {} value '{}', using 'sessions' (valid: sessions, tokens)",
                    PREFILL_LOAD_ENV, other
                );
                PrefillLoad::Sessions
            }
        }
    }

    fn expiration_secs_from_env() -> u64 {
        match std::env::var(SESSION_EXPIRATION_ENV) {
            Ok(val) => match val.trim().parse::<u64>() {
                Ok(secs) => secs,
                Err(_) => {
                    warn!(
                        "Invalid {} value '{}', using default {}s",
                        SESSION_EXPIRATION_ENV, val, DEFAULT_SESSION_EXPIRATION_SECS
                    );
                    DEFAULT_SESSION_EXPIRATION_SECS
                }
            },
            Err(_) => DEFAULT_SESSION_EXPIRATION_SECS,
        }
    }

    /// Decrement the active-session count for a replica, removing the entry when
    /// it reaches zero.
    fn decrement_count(counts: &mut HashMap<String, usize>, worker_url: &str) {
        if let Some(count) = counts.get_mut(worker_url) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(worker_url);
            }
        }
    }

    /// Remove sessions that have not been accessed within the expiration window.
    /// Runs at most once per [`SWEEP_INTERVAL_SECS`] to bound cost.
    fn sweep_expired(state: &mut SllState, expiration: Duration, now: Instant) {
        if now.duration_since(state.last_sweep) < Duration::from_secs(SWEEP_INTERVAL_SECS) {
            return;
        }

        let expired: Vec<String> = state
            .sessions
            .iter()
            .filter(|(_, entry)| now.duration_since(entry.last_access) >= expiration)
            .map(|(key, _)| key.clone())
            .collect();

        for key in expired {
            if let Some(entry) = state.sessions.remove(&key) {
                Self::decrement_count(&mut state.active_counts, &entry.worker_url);
                debug!("SLL: expired session '{}' on '{}'", key, entry.worker_url);
            }
        }

        state.last_sweep = now;
    }

    /// Pick the least-loaded replica among `candidates`, breaking ties with
    /// consistent (rendezvous) hashing of `tie_break_key`.
    ///
    /// `candidates` are the healthy replicas. A replica is ranked by its load
    /// when the candidate carries one, then by its active sessions. Returns the
    /// chosen worker index.
    fn select_least_loaded(
        counts: &HashMap<String, usize>,
        candidates: &[Candidate],
        tie_break_key: &str,
    ) -> usize {
        let rank = |candidate: &Candidate| {
            (
                candidate.load.unwrap_or(0),
                counts.get(&candidate.url).copied().unwrap_or(0),
            )
        };
        let min_rank = candidates.iter().map(rank).min().unwrap_or_default();

        // Among replicas at the minimum load, deterministically pick one using
        // rendezvous hashing (highest hash wins).
        let mut best: Option<(usize, u64)> = None;
        for candidate in candidates {
            if rank(candidate) != min_rank {
                continue;
            }
            let weight = routing_key::fbi_hash(&format!("{}:{}", tie_break_key, candidate.url));
            match best {
                Some((_, best_weight)) if best_weight >= weight => {}
                _ => best = Some((candidate.index, weight)),
            }
        }

        // `candidates` is non-empty (callers ensure healthy workers exist), so
        // `best` is always populated.
        best.map(|(idx, _)| idx).unwrap_or(candidates[0].index)
    }

    fn record_selection(&self, worker: &Arc<dyn Worker>) {
        worker.increment_processed();
        worker.record_processed_policy_decision(self.name());
    }

    /// Number of currently active (tracked) sessions. Exposed for tests/metrics.
    pub fn active_session_count(&self) -> usize {
        self.state.lock().unwrap().sessions.len()
    }

    /// Number of active sessions assigned to a specific replica. For tests.
    pub fn active_count_for(&self, worker_url: &str) -> usize {
        self.state
            .lock()
            .unwrap()
            .active_counts
            .get(worker_url)
            .copied()
            .unwrap_or(0)
    }
}

impl StickyLeastLoadedPolicy {
    /// Route one request. With `size_prefill` (a P/D prefill stage in token
    /// mode) a new session is placed by the load the stage reports before
    /// session counts, and the pick comes with the prompt work it adds: a
    /// placement its whole estimated prompt, a sticky hit its growth.
    fn route(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
        size_prefill: bool,
    ) -> Option<(usize, Option<PrefillCharge>)> {
        let healthy_indices = get_healthy_worker_indices(workers);
        if healthy_indices.is_empty() {
            return None;
        }

        let candidates: Vec<Candidate> = healthy_indices
            .iter()
            .map(|&idx| Candidate {
                index: idx,
                url: workers[idx].url().to_string(),
                load: size_prefill.then(|| workers[idx].load()),
            })
            .collect();
        let prompt = request_text.filter(|_| size_prefill).map(SizedPrompt::of);

        let session_id = routing_key::extract_session_id(request_text, headers);
        let now = Instant::now();

        let mut state = self.state.lock().unwrap();
        Self::sweep_expired(&mut state, self.session_expiration, now);

        // Requests without a session id: load-balance but don't record state.
        let session_id = match session_id {
            Some(id) => id,
            None => {
                let tie_break = request_text.unwrap_or("");
                let idx = Self::select_least_loaded(&state.active_counts, &candidates, tie_break);
                drop(state);
                self.record_selection(&workers[idx]);
                debug!("SLL: stateless request routed to '{}'", workers[idx].url());
                return Some((
                    idx,
                    prompt.map(|prompt| PrefillCharge::whole(prompt.tokens)),
                ));
            }
        };

        // Existing session: route to the same replica if it's still healthy and
        // the session hasn't expired. The sweep runs at most once per
        // SWEEP_INTERVAL_SECS, so check the expiration here too.
        if let Some((worker_url, expired)) = state.sessions.get(&session_id).map(|e| {
            (
                e.worker_url.clone(),
                now.duration_since(e.last_access) >= self.session_expiration,
            )
        }) {
            let assigned = if expired {
                None
            } else {
                candidates
                    .iter()
                    .find(|candidate| candidate.url == worker_url)
            };
            if let Some(idx) = assigned.map(|candidate| candidate.index) {
                let mut charge = None;
                if let Some(entry) = state.sessions.get_mut(&session_id) {
                    entry.last_access = now;
                    if let Some(prompt) = prompt {
                        charge = Some(hit_charge(&prompt, entry.prompt.as_ref()));
                        entry.prompt = Some(prompt);
                    }
                }
                drop(state);
                self.record_selection(&workers[idx]);
                debug!(
                    "SLL: session '{}' -> existing replica '{}'",
                    session_id, worker_url
                );
                return Some((idx, charge));
            }

            // Session expired, or its replica is gone/unhealthy: drop the stale
            // mapping and reassign below.
            state.sessions.remove(&session_id);
            Self::decrement_count(&mut state.active_counts, &worker_url);
            debug!(
                "SLL: session '{}' on replica '{}' {}, reassigning",
                session_id,
                worker_url,
                if expired { "expired" } else { "unavailable" }
            );
        }

        // New session: assign to least-loaded replica (tie-broken by hashing).
        let idx = Self::select_least_loaded(&state.active_counts, &candidates, &session_id);
        let worker_url = workers[idx].url().to_string();
        let charge = prompt
            .as_ref()
            .map(|prompt| PrefillCharge::whole(prompt.tokens));
        state.sessions.insert(
            session_id.clone(),
            SessionEntry {
                worker_url: worker_url.clone(),
                last_access: now,
                prompt,
            },
        );
        *state.active_counts.entry(worker_url.clone()).or_insert(0) += 1;
        let new_count = state.active_counts[&worker_url];
        drop(state);

        self.record_selection(&workers[idx]);
        info!(
            "SLL: new session '{}' -> replica '{}' (active sessions on replica: {})",
            session_id, worker_url, new_count
        );
        Some((idx, charge))
    }
}

impl LoadBalancingPolicy for StickyLeastLoadedPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        self.route(workers, request_text, headers, false)
            .map(|(idx, _)| idx)
    }

    fn ranks_prefill_by_tokens(&self) -> bool {
        self.prefill_load == PrefillLoad::Tokens
    }

    fn select_prefill(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, Option<PrefillCharge>)> {
        self.route(
            workers,
            request_text,
            headers,
            self.prefill_load == PrefillLoad::Tokens,
        )
    }

    fn finish_session(&self, session_id: &str) {
        let mut state = self.state.lock().unwrap();
        if let Some(entry) = state.sessions.remove(session_id) {
            Self::decrement_count(&mut state.active_counts, &entry.worker_url);
            info!(
                "SLL: finished session '{}' on replica '{}'",
                session_id, entry.worker_url
            );
        } else {
            debug!("SLL: finish_session for unknown session '{}'", session_id);
        }
    }

    fn name(&self) -> &'static str {
        "sticky_least_loaded"
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn needs_headers(&self) -> bool {
        true
    }

    fn reset(&self) {
        let mut state = self.state.lock().unwrap();
        state.sessions.clear();
        state.active_counts.clear();
        state.last_sweep = Instant::now();
        info!("SLL: policy reset - all sessions cleared");
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Default for StickyLeastLoadedPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use std::collections::HashMap as StdHashMap;

    fn make_workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .map(|url| {
                Arc::new(BasicWorker::new(url.to_string(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect()
    }

    fn header_with_session(session_id: &str) -> RequestHeaders {
        let mut headers: RequestHeaders = StdHashMap::new();
        headers.insert("x-session-id".to_string(), session_id.to_string());
        headers
    }

    #[test]
    fn test_same_session_sticky() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
        let headers = header_with_session("sess-1");

        let idx1 = policy.select_worker_with_headers(&workers, None, Some(&headers));
        let idx2 = policy.select_worker_with_headers(&workers, None, Some(&headers));
        let idx3 = policy.select_worker_with_headers(&workers, None, Some(&headers));

        assert!(idx1.is_some());
        assert_eq!(idx1, idx2);
        assert_eq!(idx2, idx3);

        // Only one active session should be tracked across repeated requests.
        assert_eq!(policy.active_session_count(), 1);
    }

    #[test]
    fn test_new_sessions_balance_across_replicas() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        // Assign three distinct sessions; each should land on a distinct replica
        // because new sessions go to the least-loaded replica.
        for i in 0..3 {
            let headers = header_with_session(&format!("sess-{}", i));
            policy
                .select_worker_with_headers(&workers, None, Some(&headers))
                .unwrap();
        }

        assert_eq!(policy.active_session_count(), 3);
        for w in &workers {
            assert_eq!(
                policy.active_count_for(w.url()),
                1,
                "expected each replica to hold exactly one session"
            );
        }
    }

    #[test]
    fn test_finish_session_releases_capacity() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = header_with_session("sess-x");
        let idx = policy
            .select_worker_with_headers(&workers, None, Some(&headers))
            .unwrap();
        let assigned_url = workers[idx].url().to_string();
        assert_eq!(policy.active_count_for(&assigned_url), 1);

        policy.finish_session("sess-x");
        assert_eq!(policy.active_session_count(), 0);
        assert_eq!(policy.active_count_for(&assigned_url), 0);
    }

    #[test]
    fn test_finish_unknown_session_is_noop() {
        let policy = StickyLeastLoadedPolicy::new();
        // Should not panic and should leave state empty.
        policy.finish_session("does-not-exist");
        assert_eq!(policy.active_session_count(), 0);
    }

    #[test]
    fn test_session_id_from_body() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let body = r#"{"session_id": "body-sess", "prompt": "hi"}"#;

        let idx1 = policy.select_worker_with_headers(&workers, Some(body), None);
        let idx2 = policy.select_worker_with_headers(&workers, Some(body), None);
        assert_eq!(idx1, idx2);
        assert_eq!(policy.active_session_count(), 1);

        policy.finish_session("body-sess");
        assert_eq!(policy.active_session_count(), 0);
    }

    #[test]
    fn test_finish_session_releases_escaped_body_id() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let body = serde_json::json!({"user": "a\"b", "prompt": "hi"}).to_string();

        policy
            .select_worker_with_headers(&workers, Some(&body), None)
            .unwrap();
        assert_eq!(policy.active_session_count(), 1);

        // The client finishes the session with the id it sent, not its JSON
        // encoding.
        policy.finish_session("a\"b");
        assert_eq!(policy.active_session_count(), 0);
    }

    #[test]
    fn test_stateless_requests_not_tracked() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let body = r#"{"prompt": "no session here"}"#;

        let idx = policy.select_worker_with_headers(&workers, Some(body), None);
        assert!(idx.is_some());
        // No session identifier -> nothing tracked.
        assert_eq!(policy.active_session_count(), 0);
    }

    #[test]
    fn test_reassign_when_replica_unhealthy() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let headers = header_with_session("sess-move");

        let idx = policy
            .select_worker_with_headers(&workers, None, Some(&headers))
            .unwrap();
        let original_url = workers[idx].url().to_string();

        // Mark the assigned replica unhealthy; the session must be reassigned to
        // the remaining healthy replica.
        workers[idx].set_healthy(false);
        let new_idx = policy
            .select_worker_with_headers(&workers, None, Some(&headers))
            .unwrap();
        assert_ne!(workers[new_idx].url(), original_url);
        assert!(workers[new_idx].is_healthy());

        // Old replica should no longer hold the session.
        assert_eq!(policy.active_count_for(&original_url), 0);
        assert_eq!(policy.active_count_for(workers[new_idx].url()), 1);
    }

    #[test]
    fn test_expired_session_is_swept() {
        // Zero expiration => any session is immediately eligible for expiry, but
        // the sweep only runs every SWEEP_INTERVAL_SECS. Force the sweep by
        // back-dating last_sweep.
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(0);
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let headers = header_with_session("sess-ttl");

        policy
            .select_worker_with_headers(&workers, None, Some(&headers))
            .unwrap();
        assert_eq!(policy.active_session_count(), 1);

        {
            let mut state = policy.state.lock().unwrap();
            state.last_sweep = Instant::now() - Duration::from_secs(SWEEP_INTERVAL_SECS + 1);
        }

        // A subsequent request triggers the sweep, removing the expired session
        // and creating a fresh one.
        let other = header_with_session("sess-other");
        policy
            .select_worker_with_headers(&workers, None, Some(&other))
            .unwrap();
        // The expired session was swept; only the freshly created one remains.
        assert_eq!(policy.active_session_count(), 1);
        assert_eq!(
            policy.active_count_for("http://w1:8000") + policy.active_count_for("http://w2:8000"),
            1
        );
    }

    #[test]
    fn test_expired_session_reassigned_before_sweep() {
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(10);
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let sessions: Vec<String> = (0..4).map(|i| format!("sess-{}", i)).collect();
        for session in &sessions {
            policy
                .select_worker_with_headers(&workers, None, Some(&header_with_session(session)))
                .unwrap();
        }

        // Keep sess-0 and one other session on sess-0's replica; finish the
        // sessions on the other replica, so it becomes the least loaded.
        let url_of = |s: &str| policy.state.lock().unwrap().sessions[s].worker_url.clone();
        let original = url_of("sess-0");
        let other = workers
            .iter()
            .map(|w| w.url().to_string())
            .find(|url| *url != original)
            .unwrap();
        for session in &sessions {
            if url_of(session) == other {
                policy.finish_session(session);
            }
        }
        assert_eq!(policy.active_count_for(&original), 2);
        assert_eq!(policy.active_count_for(&other), 0);

        // sess-0 has been idle longer than the TTL, but the sweep hasn't run:
        // last_sweep is recent.
        policy
            .state
            .lock()
            .unwrap()
            .sessions
            .get_mut("sess-0")
            .unwrap()
            .last_access = Instant::now() - Duration::from_secs(20);

        // The next request treats sess-0 as a new session and assigns it to the
        // least-loaded replica instead of reviving the expired mapping.
        let idx = policy
            .select_worker_with_headers(&workers, None, Some(&header_with_session("sess-0")))
            .unwrap();
        assert_eq!(workers[idx].url(), other);
        assert_eq!(policy.active_count_for(&original), 1);
        assert_eq!(policy.active_count_for(&other), 1);
        assert_eq!(policy.active_session_count(), 2);
    }

    fn token_policy() -> StickyLeastLoadedPolicy {
        StickyLeastLoadedPolicy::with_expiration_secs(DEFAULT_SESSION_EXPIRATION_SECS)
            .with_prefill_load(PrefillLoad::Tokens)
    }

    /// A request body of `tokens` estimated prompt tokens.
    fn body_of(tokens: usize) -> String {
        "x".repeat(tokens * BYTES_PER_TOKEN as usize)
    }

    #[test]
    fn test_prefill_load_parsing() {
        for (value, expected) in [
            (None, PrefillLoad::Sessions),
            (Some(""), PrefillLoad::Sessions),
            (Some("sessions"), PrefillLoad::Sessions),
            (Some(" tokens "), PrefillLoad::Tokens),
            (Some("Tokens"), PrefillLoad::Tokens),
            (Some("bogus"), PrefillLoad::Sessions),
        ] {
            assert_eq!(
                StickyLeastLoadedPolicy::parse_prefill_load(value),
                expected,
                "{value:?}"
            );
        }
        assert!(!StickyLeastLoadedPolicy::with_expiration_secs(1).ranks_prefill_by_tokens());
        assert!(token_policy().ranks_prefill_by_tokens());
    }

    #[test]
    fn test_token_mode_places_new_prefill_sessions_by_load_then_sessions() {
        let policy = token_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let body = body_of(10);

        // Equal loads: the session counts decide, so the first two sessions
        // spread over both replicas.
        let first = policy
            .select_prefill(&workers, Some(&body), Some(&header_with_session("s0")))
            .unwrap()
            .0;
        let second = policy
            .select_prefill(&workers, Some(&body), Some(&header_with_session("s1")))
            .unwrap()
            .0;
        assert_ne!(first, second);

        // New sessions follow the load even when that piles sessions up on
        // one replica: the session-count rule would alternate.
        workers[second].increment_load();
        workers[second].increment_load();
        for i in 2..6 {
            let (idx, _) = policy
                .select_prefill(
                    &workers,
                    Some(&body),
                    Some(&header_with_session(&format!("s{i}"))),
                )
                .unwrap();
            assert_eq!(idx, first, "s{i} must go to the less loaded replica");
        }
        assert_eq!(policy.active_count_for(workers[first].url()), 5);
        assert_eq!(policy.active_count_for(workers[second].url()), 1);

        // Sticky hits stay put whatever the load.
        let (idx, _) = policy
            .select_prefill(&workers, Some(&body), Some(&header_with_session("s1")))
            .unwrap();
        assert_eq!(idx, second);
    }

    #[test]
    fn test_token_mode_charges_whole_prompt_then_growth() {
        let policy = token_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let headers = header_with_session("sess");
        let charge = |tokens: usize| {
            policy
                .select_prefill(&workers, Some(&body_of(tokens)), Some(&headers))
                .unwrap()
                .1
        };

        assert_eq!(charge(100), Some(PrefillCharge::whole(100)));
        // A later turn is charged only what its prompt grew by.
        assert_eq!(
            charge(130),
            Some(PrefillCharge {
                new_tokens: 30,
                cached_tokens: 100
            })
        );
        assert_eq!(
            charge(130),
            Some(PrefillCharge {
                new_tokens: 0,
                cached_tokens: 130
            })
        );
        // A prompt that shrank may not be cached: charged whole.
        assert_eq!(charge(40), Some(PrefillCharge::whole(40)));

        // A session that moves is placed again and charged whole.
        let (idx, _) = policy
            .select_prefill(&workers, Some(&body_of(40)), Some(&headers))
            .unwrap();
        workers[idx].set_healthy(false);
        let (moved, charge) = policy
            .select_prefill(&workers, Some(&body_of(50)), Some(&headers))
            .unwrap();
        assert_ne!(moved, idx);
        assert_eq!(charge, Some(PrefillCharge::whole(50)));

        // Without a session the request is charged whole and not recorded.
        let (_, charge) = policy
            .select_prefill(&workers, Some(&body_of(7)), None)
            .unwrap();
        assert_eq!(charge, Some(PrefillCharge::whole(7)));
        assert_eq!(policy.active_session_count(), 1);
    }

    /// A chat request body with fields after the message list, as clients
    /// commonly send it (the router keeps the request's key order).
    fn chat_body(system: &str, turns: &[String]) -> String {
        let messages: Vec<String> =
            std::iter::once(format!(r#"{{"content":"{system}","role":"system"}}"#))
                .chain(
                    turns
                        .iter()
                        .map(|turn| format!(r#"{{"content":"{turn}","role":"user"}}"#)),
                )
                .collect();
        format!(
            r#"{{"max_tokens":512,"messages":[{}],"model":"m","tools":[{{"name":"{}"}}]}}"#,
            messages.join(","),
            "t".repeat(3000)
        )
    }

    fn turn(fill: char, bytes: usize) -> String {
        fill.to_string().repeat(bytes)
    }

    #[test]
    fn test_token_mode_charges_growth_only_when_the_body_continues() {
        let policy = token_policy();
        let workers = make_workers(&["http://w1:8000"]);
        let headers = header_with_session("sess");
        let charge = |body: &str| {
            policy
                .select_prefill(&workers, Some(body), Some(&headers))
                .unwrap()
                .1
                .unwrap()
        };
        let tokens = estimate_prompt_tokens;
        let growth = |from: &str, to: &str| PrefillCharge {
            new_tokens: tokens(to) - tokens(from),
            cached_tokens: tokens(from),
        };
        let system = "s".repeat(3000);

        let first = chat_body(&system, &[turn('a', 8000)]);
        assert_eq!(charge(&first), PrefillCharge::whole(tokens(&first)));

        // A turn added to the message list keeps the previous body: only the
        // growth is charged.
        let second = chat_body(&system, &[turn('a', 8000), turn('b', 2000)]);
        assert_eq!(charge(&second), growth(&first, &second));

        // Compaction: the same system prompt and tools around a summary that
        // replaces the conversation, at the same byte length. The replica
        // may recompute the whole context, so the whole prompt is charged.
        let summary = second.len() - chat_body(&system, &[String::new()]).len();
        let compacted = chat_body(&system, &[turn('c', summary)]);
        assert_eq!(compacted.len(), second.len());
        assert_eq!(charge(&compacted), PrefillCharge::whole(tokens(&compacted)));

        // A longer body that replaces the context is charged whole too.
        let replaced = chat_body(&system, &[turn('d', 14000)]);
        assert!(replaced.len() > compacted.len());
        assert_eq!(charge(&replaced), PrefillCharge::whole(tokens(&replaced)));

        // The session's record follows its latest body: the next turn on top
        // of the replaced context is charged its growth again.
        let next = chat_body(&system, &[turn('d', 14000), turn('e', 500)]);
        assert_eq!(charge(&next), growth(&replaced, &next));
        // Sent again, as after a failed prefill: nothing new.
        assert_eq!(charge(&next), growth(&next, &next));
    }

    #[test]
    fn test_body_fingerprint_needs_the_previous_body_kept() {
        let body = |middle: &str| format!("{}{middle}{}", "h".repeat(5000), "t".repeat(5000));
        let previous = BodyFingerprint::of(&body("m"));
        // An insertion anywhere keeps the body.
        assert!(previous.continued_by(&BodyFingerprint::of(&body("m plus a new turn"))));
        assert!(previous.continued_by(&BodyFingerprint::of(&format!("x{}", body("m")))));
        assert!(previous.continued_by(&BodyFingerprint::of(&format!("{}x", body("m")))));
        // A change beyond two blocks around one point does not, whatever the
        // length.
        let changed_head = format!("{}m{}", "H".repeat(5000), "t".repeat(5000));
        assert!(!previous.continued_by(&BodyFingerprint::of(&changed_head)));
        let changed_tail = format!("{}m{}", "h".repeat(5000), "T".repeat(6000));
        assert!(!previous.continued_by(&BodyFingerprint::of(&changed_tail)));
        // A shorter body never does.
        assert!(!previous.continued_by(&BodyFingerprint::of(&body(""))));
    }

    #[test]
    fn test_token_mode_leaves_other_selections_unchanged() {
        // Regular and decode selection keep the session-count rule and size
        // nothing; so does the default mode on the prefill stage.
        let token = token_policy();
        let default =
            StickyLeastLoadedPolicy::with_expiration_secs(DEFAULT_SESSION_EXPIRATION_SECS);
        let body = body_of(10);
        for (policy, prefill) in [(&token, false), (&default, true)] {
            let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
            let pick = |session: &str| {
                let headers = header_with_session(session);
                if prefill {
                    let (idx, charge) = policy
                        .select_prefill(&workers, Some(&body), Some(&headers))
                        .unwrap();
                    assert_eq!(charge, None);
                    idx
                } else {
                    policy
                        .select_worker_with_headers(&workers, Some(&body), Some(&headers))
                        .unwrap()
                }
            };
            let first = pick("a");
            // Load on the other replica does not matter: the fewest sessions do.
            workers[1 - first].increment_load();
            assert_eq!(pick("b"), 1 - first);
        }
    }
}
