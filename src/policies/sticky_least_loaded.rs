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
//! The size estimate is the whole request body, so inline images or audio,
//! tool schemas and sampling fields count as prompt. A session's recorded
//! prompt advances when it is placed, so a turn that is sent again after a
//! failed or cancelled prefill counts as a hit with no growth.
//!
//! Parent sessions (off by default): with
//! `VLLM_ROUTER_SLL_PARENT_SESSION_HEADER` naming a request header (for
//! example `x-dynamo-parent-session-id`), a new session whose header names a
//! live session goes to that parent's replica, so an agent's sub-agents reuse
//! the prefix the parent left in that replica's cache. The header's value must
//! be the parent's session id as this policy reads it (the first of
//! `x-session-id`, `x-user-id`, `x-tenant-id`, `x-correlation-id`, ... that
//! the parent's requests carried). The child gets its own session entry and
//! expiry, and never refreshes the parent's. A child is placed as usual
//! instead when the parent's replica holds more sessions than the fewest any
//! healthy replica holds plus `max(1, 10% of their mean)`, so a large fan-out
//! cannot pile onto one replica. A fixed slack of one session would refuse all
//! but the first child or two once replicas hold hundreds of sessions each.
//! Inheritance applies wherever the policy places sessions: regular routing
//! and either P/D stage.
//!
//! On a P/D prefill stage, use inheritance with prefill token mode. Under the
//! session-count rule, the small sessions of sub-agents raise their parent
//! replica's session count, so later large sessions are steered away from it
//! and prefill work becomes uneven; in token mode the placement follows the
//! work instead. An inherited placement is charged its whole prompt.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tracing::{debug, info, warn};

use super::get_healthy_worker_indices;
use super::hash_key;
use super::ConsistentHashPolicy;
use super::LoadBalancingPolicy;
use super::PrefillCharge;
use super::RequestHeaders;
use crate::core::Worker;
use crate::metrics::RouterMetrics;

/// Default session expiration (2 hours), per the design spec.
pub const DEFAULT_SESSION_EXPIRATION_SECS: u64 = 7200;

/// Environment variable to override the session expiration (in seconds).
pub const SESSION_EXPIRATION_ENV: &str = "VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S";

/// Environment variable selecting what a P/D prefill stage places new
/// sessions by: `sessions` (default) or `tokens`.
pub const PREFILL_LOAD_ENV: &str = "VLLM_ROUTER_SLL_PREFILL_LOAD";

/// Environment variable naming the request header that carries a new
/// session's parent session id. Unset or empty: sessions do not inherit.
pub const PARENT_SESSION_HEADER_ENV: &str = "VLLM_ROUTER_SLL_PARENT_SESSION_HEADER";

/// Request body bytes per estimated prompt token, the router's default
/// tokens-per-byte ratio (0.25) when it does not tokenize.
const BYTES_PER_TOKEN: u64 = 4;

/// Minimum interval between full expiration sweeps to bound per-request cost.
const SWEEP_INTERVAL_SECS: u64 = 60;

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
    /// Estimated prompt tokens of the session's last prefill request, in
    /// prefill token mode.
    prompt_tokens: Option<u64>,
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

/// Work of a sticky hit: what the prompt grew by since the session's previous
/// request. A prompt that shrank, or a session without a recorded prompt, is
/// charged whole: the replica's cache may not hold it.
fn hit_charge(prompt: u64, previous: Option<u64>) -> PrefillCharge {
    match previous {
        Some(previous) if prompt >= previous => PrefillCharge {
            new_tokens: prompt - previous,
            cached_tokens: previous,
        },
        _ => PrefillCharge::whole(prompt),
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
    /// Lowercase name of the header carrying a new session's parent session
    /// id; `None` turns inheritance off.
    parent_session_header: Option<String>,
}

impl StickyLeastLoadedPolicy {
    /// Create a new policy, reading the session expiration from the environment
    /// (falling back to [`DEFAULT_SESSION_EXPIRATION_SECS`]), the P/D
    /// prefill placement from `VLLM_ROUTER_SLL_PREFILL_LOAD` and the parent
    /// session header from `VLLM_ROUTER_SLL_PARENT_SESSION_HEADER`.
    pub fn new() -> Self {
        Self::with_expiration_secs(Self::expiration_secs_from_env())
            .with_prefill_load(Self::prefill_load_from_env())
            .with_parent_session_header(std::env::var(PARENT_SESSION_HEADER_ENV).ok().as_deref())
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
            parent_session_header: None,
        }
    }

    /// Let a new session inherit the replica of the parent session named in
    /// `header`. `None` or an empty name turns inheritance off.
    pub fn with_parent_session_header(mut self, header: Option<&str>) -> Self {
        self.parent_session_header = header
            .map(|name| name.trim().to_ascii_lowercase())
            .filter(|name| !name.is_empty());
        if let Some(name) = &self.parent_session_header {
            info!(
                "SLL: a new session inherits the replica of the parent session named in '{}'",
                name
            );
        }
        self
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
            let weight =
                ConsistentHashPolicy::fbi_hash(&format!("{}:{}", tie_break_key, candidate.url));
            match best {
                Some((_, best_weight)) if best_weight >= weight => {}
                _ => best = Some((candidate.index, weight)),
            }
        }

        // `candidates` is non-empty (callers ensure healthy workers exist), so
        // `best` is always populated.
        best.map(|(idx, _)| idx).unwrap_or(candidates[0].index)
    }

    /// The replica of `parent`, when that session is live on one of the
    /// healthy `candidates` and the replica holds at most the fewest sessions
    /// of any candidate plus `max(1, 10% of their mean)`.
    fn parent_replica(
        &self,
        state: &SllState,
        parent: &str,
        candidates: &[Candidate],
        now: Instant,
    ) -> Option<usize> {
        let entry = state.sessions.get(parent)?;
        if now.duration_since(entry.last_access) >= self.session_expiration {
            return None;
        }
        let candidate = candidates
            .iter()
            .find(|candidate| candidate.url == entry.worker_url)?;
        let count = |url: &str| state.active_counts.get(url).copied().unwrap_or(0);
        let fewest = candidates.iter().map(|c| count(&c.url)).min()?;
        let mean = candidates.iter().map(|c| count(&c.url)).sum::<usize>() as f64
            / candidates.len() as f64;
        (count(&candidate.url) as f64 <= fewest as f64 + (0.1 * mean).max(1.0))
            .then_some(candidate.index)
    }

    fn record_selection(&self, worker: &Arc<dyn Worker>) {
        worker.increment_processed();
        RouterMetrics::record_processed_request(worker.url());
        RouterMetrics::record_policy_decision(self.name(), worker.url());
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
        let prompt = request_text
            .filter(|_| size_prefill)
            .map(estimate_prompt_tokens);

        let session_id = hash_key::extract_session_id(request_text, headers);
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
                return Some((idx, prompt.map(PrefillCharge::whole)));
            }
        };

        // A session that is live (tracked and not expired) never inherits: if
        // its replica went away it is placed again as usual. An expired session
        // counts as new whether or not the periodic sweep has removed it yet,
        // so the TTL alone decides, not sweep timing.
        let known = state
            .sessions
            .get(&session_id)
            .is_some_and(|entry| now.duration_since(entry.last_access) < self.session_expiration);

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
                        charge = Some(hit_charge(prompt, entry.prompt_tokens));
                        entry.prompt_tokens = Some(prompt);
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

        // New session: its parent's replica when it names a live parent within
        // the bound, else the least-loaded replica (tie-broken by hashing).
        let parent = self
            .parent_session_header
            .as_deref()
            .filter(|_| !known)
            .and_then(|name| headers?.get(name))
            .filter(|parent| !parent.is_empty());
        let inherited =
            parent.and_then(|parent| self.parent_replica(&state, parent, &candidates, now));
        let idx = inherited.unwrap_or_else(|| {
            Self::select_least_loaded(&state.active_counts, &candidates, &session_id)
        });
        let worker_url = workers[idx].url().to_string();
        state.sessions.insert(
            session_id.clone(),
            SessionEntry {
                worker_url: worker_url.clone(),
                last_access: now,
                prompt_tokens: prompt,
            },
        );
        *state.active_counts.entry(worker_url.clone()).or_insert(0) += 1;
        let new_count = state.active_counts[&worker_url];
        drop(state);

        self.record_selection(&workers[idx]);
        info!(
            "SLL: new session '{}' -> replica '{}'{} (active sessions on replica: {})",
            session_id,
            worker_url,
            parent
                .filter(|_| inherited.is_some())
                .map(|parent| format!(" of parent '{parent}'"))
                .unwrap_or_default(),
            new_count
        );
        Some((idx, prompt.map(PrefillCharge::whole)))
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

    const PARENT_HEADER: &str = "x-dynamo-parent-session-id";

    fn inheriting_policy() -> StickyLeastLoadedPolicy {
        StickyLeastLoadedPolicy::with_expiration_secs(DEFAULT_SESSION_EXPIRATION_SECS)
            .with_parent_session_header(Some("X-Dynamo-Parent-Session-ID"))
    }

    fn child_headers(session_id: &str, parent: &str) -> RequestHeaders {
        let mut headers = header_with_session(session_id);
        headers.insert(PARENT_HEADER.to_string(), parent.to_string());
        headers
    }

    fn route(
        policy: &StickyLeastLoadedPolicy,
        workers: &[Arc<dyn Worker>],
        headers: &RequestHeaders,
    ) -> usize {
        policy
            .select_worker_with_headers(workers, None, Some(headers))
            .unwrap()
    }

    #[test]
    fn test_parent_session_header_is_opt_in() {
        for header in [None, Some(""), Some("  ")] {
            let policy =
                StickyLeastLoadedPolicy::with_expiration_secs(1).with_parent_session_header(header);
            assert_eq!(policy.parent_session_header, None, "{header:?}");
        }

        // Off: a child that names its parent is placed by session counts.
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(DEFAULT_SESSION_EXPIRATION_SECS);
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));
        assert_eq!(
            route(&policy, &workers, &child_headers("child", "parent")),
            1 - parent
        );
    }

    #[test]
    fn test_child_session_inherits_parent_replica() {
        let policy = inheriting_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));

        // Session counts would send the child to the other replica.
        assert_eq!(
            route(&policy, &workers, &child_headers("child", "parent")),
            parent
        );
        assert_eq!(policy.active_count_for(workers[parent].url()), 2);
        assert_eq!(policy.active_session_count(), 2);

        // The child is a session of its own: it stays when the parent ends.
        policy.finish_session("parent");
        assert_eq!(
            route(&policy, &workers, &header_with_session("child")),
            parent
        );
        assert_eq!(policy.active_count_for(workers[parent].url()), 1);
    }

    #[test]
    fn test_child_inheritance_is_bounded_by_session_counts() {
        let policy = inheriting_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));

        // Fewest 0 and mean below 10: the slack is one session. The first
        // child fits (the parent's replica holds 1 <= 0 + 1), the second does
        // not (2 > 0 + 1).
        assert_eq!(
            route(&policy, &workers, &child_headers("c1", "parent")),
            parent
        );
        assert_eq!(
            route(&policy, &workers, &child_headers("c2", "parent")),
            1 - parent
        );

        // With more sessions the slack is 10% of the mean.
        let policy = inheriting_policy();
        for i in 0..40 {
            route(&policy, &workers, &header_with_session(&format!("s{i}")));
        }
        let parent = route(&policy, &workers, &header_with_session("parent"));
        let mut inherited = 0;
        for i in 0..10 {
            if route(
                &policy,
                &workers,
                &child_headers(&format!("c{i}"), "parent"),
            ) == parent
            {
                inherited += 1;
            }
        }
        // From 21 vs 20 sessions, a child inherits while the parent's replica
        // holds at most the fewest plus 10% of the mean (about 2): the others
        // go to the other replica, which lets later children inherit again.
        assert_eq!(inherited, 6);
        assert_eq!(policy.active_count_for(workers[parent].url()), 27);
        assert_eq!(policy.active_count_for(workers[1 - parent].url()), 24);
    }

    #[test]
    fn test_child_without_a_usable_parent_is_placed_as_usual() {
        let policy = inheriting_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));

        // Unknown parent and self-reference: session counts decide.
        assert_eq!(
            route(&policy, &workers, &child_headers("orphan", "nobody")),
            1 - parent
        );
        let policy = inheriting_policy();
        let parent = route(&policy, &workers, &header_with_session("parent"));
        assert_eq!(
            route(&policy, &workers, &child_headers("self", "self")),
            1 - parent
        );

        // Parent on an unhealthy replica.
        let policy = inheriting_policy();
        let parent = route(&policy, &workers, &header_with_session("parent"));
        workers[parent].set_healthy(false);
        assert_eq!(
            route(&policy, &workers, &child_headers("child", "parent")),
            1 - parent
        );
        workers[parent].set_healthy(true);

        // Expired parent, before the sweep removes it.
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(10)
            .with_parent_session_header(Some(PARENT_HEADER));
        let parent = route(&policy, &workers, &header_with_session("parent"));
        policy
            .state
            .lock()
            .unwrap()
            .sessions
            .get_mut("parent")
            .unwrap()
            .last_access = Instant::now() - Duration::from_secs(20);
        assert_eq!(
            route(&policy, &workers, &child_headers("child", "parent")),
            1 - parent
        );
    }

    #[test]
    fn test_known_session_placed_again_does_not_inherit() {
        let policy = inheriting_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));
        let child = route(&policy, &workers, &header_with_session("child"));
        assert_ne!(child, parent);

        // The session's worker goes away. It is placed again by the usual
        // rule, on the idle worker, although it now names a live parent whose
        // worker is within the bound.
        workers[child].set_healthy(false);
        let moved = route(&policy, &workers, &child_headers("child", "parent"));
        assert!(moved != parent && moved != child);
        workers[child].set_healthy(true);
    }

    /// An expired session is new on both sides of the periodic sweep: it may
    /// inherit its live parent's replica whether or not the sweep has removed
    /// its stale entry yet.
    #[test]
    fn test_expired_session_inherits_before_and_after_the_sweep() {
        for swept in [false, true] {
            let policy = StickyLeastLoadedPolicy::with_expiration_secs(10)
                .with_parent_session_header(Some(PARENT_HEADER));
            let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
            let parent = route(&policy, &workers, &header_with_session("parent"));
            let child = route(&policy, &workers, &header_with_session("child"));
            assert_ne!(child, parent);

            {
                let mut state = policy.state.lock().unwrap();
                state.sessions.get_mut("child").unwrap().last_access =
                    Instant::now() - Duration::from_secs(20);
                if swept {
                    // The next request runs the sweep, which removes the entry.
                    state.last_sweep =
                        Instant::now() - Duration::from_secs(SWEEP_INTERVAL_SECS + 1);
                }
            }

            assert_eq!(
                route(&policy, &workers, &child_headers("child", "parent")),
                parent,
                "swept: {swept}"
            );
            assert_eq!(policy.active_count_for(workers[parent].url()), 2);
            assert_eq!(policy.active_count_for(workers[child].url()), 0);
        }
    }

    #[test]
    fn test_child_does_not_refresh_parent_or_move_existing_sessions() {
        let policy = inheriting_policy();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let parent = route(&policy, &workers, &header_with_session("parent"));
        let before = policy.state.lock().unwrap().sessions["parent"].last_access;
        route(&policy, &workers, &child_headers("child", "parent"));
        assert_eq!(
            policy.state.lock().unwrap().sessions["parent"].last_access,
            before
        );

        // A session already placed keeps its replica whatever parent it names.
        let other = route(&policy, &workers, &header_with_session("other"));
        assert_eq!(other, 1 - parent);
        assert_eq!(
            route(&policy, &workers, &child_headers("other", "parent")),
            other
        );
    }
}
