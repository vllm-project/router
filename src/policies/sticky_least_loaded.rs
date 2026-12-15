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
//! - A new child may inherit a live parent's placement within the session
//!   skew limit. The child gets its own binding, accounting and expiry.
//! - Otherwise a new session goes to the healthy replica with the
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

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tracing::{debug, info, warn};

use super::get_healthy_worker_indices;
use super::hash_key;
use super::ConsistentHashPolicy;
use super::LoadBalancingPolicy;
use super::RequestHeaders;
use crate::core::Worker;
use crate::metrics::RouterMetrics;

/// Default session expiration (2 hours), per the design spec.
pub const DEFAULT_SESSION_EXPIRATION_SECS: u64 = 7200;

/// Environment variable to override the session expiration (in seconds).
pub const SESSION_EXPIRATION_ENV: &str = "VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S";

/// Minimum interval between full expiration sweeps to bound per-request cost.
const SWEEP_INTERVAL_SECS: u64 = 60;

/// Bookkeeping for a single active session.
#[derive(Debug)]
struct SessionEntry {
    worker_url: String,
    last_access: Instant,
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
}

impl StickyLeastLoadedPolicy {
    /// Create a new policy, reading the session expiration from the environment
    /// (falling back to [`DEFAULT_SESSION_EXPIRATION_SECS`]).
    pub fn new() -> Self {
        Self::with_expiration_secs(Self::expiration_secs_from_env())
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

    /// Prefer an eligible parent within one session of the minimum. Otherwise
    /// pick the least-loaded replica among `candidates`, breaking ties with
    /// consistent (rendezvous) hashing of `tie_break_key`.
    ///
    /// `candidates` is a slice of `(worker_index, worker_url)` for healthy
    /// replicas. Returns the chosen `worker_index`.
    fn select_least_loaded(
        counts: &HashMap<String, usize>,
        candidates: &[(usize, String)],
        tie_break_key: &str,
        parent_url: Option<&str>,
    ) -> usize {
        let min_count = candidates
            .iter()
            .map(|(_, url)| counts.get(url).copied().unwrap_or(0))
            .min()
            .unwrap_or(0);

        // Among replicas at the minimum load, deterministically pick one using
        // rendezvous hashing (highest hash wins).
        let mut best: Option<(usize, u64)> = None;
        for (idx, url) in candidates {
            let count = counts.get(url).copied().unwrap_or(0);
            // Allow the first child to follow an otherwise idle parent (1 vs 0)
            // without pinning a whole fan-out to the same replica.
            if parent_url == Some(url.as_str()) && count <= min_count.saturating_add(1) {
                return *idx;
            }
            if count != min_count {
                continue;
            }
            let weight = ConsistentHashPolicy::fbi_hash(&format!("{}:{}", tie_break_key, url));
            match best {
                Some((_, best_weight)) if best_weight >= weight => {}
                _ => best = Some((*idx, weight)),
            }
        }

        // `candidates` is non-empty (callers ensure healthy workers exist), so
        // `best` is always populated.
        best.map(|(idx, _)| idx).unwrap_or(candidates[0].0)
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

impl LoadBalancingPolicy for StickyLeastLoadedPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let healthy_indices = get_healthy_worker_indices(workers);
        if healthy_indices.is_empty() {
            return None;
        }

        let candidates: Vec<(usize, String)> = healthy_indices
            .iter()
            .map(|&idx| (idx, workers[idx].url().to_string()))
            .collect();

        let session_id = hash_key::extract_session_id(request_text, headers);
        let now = Instant::now();

        let mut state = self.state.lock().unwrap();
        Self::sweep_expired(&mut state, self.session_expiration, now);

        // Requests without a session id: load-balance but don't record state.
        let session_id = match session_id {
            Some(id) => id,
            None => {
                let tie_break = request_text.unwrap_or("");
                let idx =
                    Self::select_least_loaded(&state.active_counts, &candidates, tie_break, None);
                drop(state);
                self.record_selection(&workers[idx]);
                debug!("SLL: stateless request routed to '{}'", workers[idx].url());
                return Some(idx);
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
                candidates.iter().find(|(_, url)| *url == worker_url)
            };
            if let Some(&(idx, _)) = assigned {
                if let Some(entry) = state.sessions.get_mut(&session_id) {
                    entry.last_access = now;
                }
                drop(state);
                self.record_selection(&workers[idx]);
                debug!(
                    "SLL: session '{}' -> existing replica '{}'",
                    session_id, worker_url
                );
                return Some(idx);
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

        // Only explicit child sessions opt in. Do not bind a user/tenant
        // fallback to a parent or refresh the parent's idle timer.
        let parent_url = headers
            .filter(|h| h.get("x-session-id") == Some(&session_id))
            .and_then(|h| h.get("x-dynamo-parent-session-id"))
            .filter(|id| !id.is_empty())
            .and_then(|id| state.sessions.get(id))
            .filter(|entry| now.duration_since(entry.last_access) < self.session_expiration)
            .map(|entry| entry.worker_url.as_str());
        let idx =
            Self::select_least_loaded(&state.active_counts, &candidates, &session_id, parent_url);
        let worker_url = workers[idx].url().to_string();
        state.sessions.insert(
            session_id.clone(),
            SessionEntry {
                worker_url: worker_url.clone(),
                last_access: now,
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
        Some(idx)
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

    fn child_headers(id: &str) -> RequestHeaders {
        let mut h = header_with_session(id);
        h.insert("x-dynamo-parent-session-id".into(), "root".into());
        h
    }

    #[test]
    fn inheritance_preserves_separate_lifetimes_and_limits_skew() {
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(60);
        let workers = make_workers(&["http://a", "http://b"]);
        let pick = |h: &RequestHeaders| {
            policy
                .select_worker_with_headers(&workers, None, Some(h))
                .unwrap()
        };
        let parent = pick(&header_with_session("root"));
        let last = policy.state.lock().unwrap().sessions["root"].last_access;
        assert_eq!(pick(&child_headers("child")), parent);
        assert_eq!(policy.active_count_for(workers[parent].url()), 2);
        assert_eq!(
            policy.state.lock().unwrap().sessions["root"].last_access,
            last
        );
        // A third binding here would make the placement 3:0.
        assert_ne!(pick(&child_headers("sibling")), parent);
        policy.finish_session("root");
        assert_eq!(policy.active_session_count(), 2);
        let mut next = child_headers("child");
        next.insert("x-dynamo-parent-session-id".into(), "sibling".into());
        assert_eq!(pick(&next), parent);
        policy.finish_session("child");
        assert_eq!(policy.active_count_for(workers[parent].url()), 0);
    }

    #[test]
    fn expired_or_unavailable_parent_cannot_attract_a_child() {
        let workers = make_workers(&["http://a", "http://b"]);
        for expired in [true, false] {
            let policy = StickyLeastLoadedPolicy::with_expiration_secs(30);
            let parent = policy
                .select_worker_with_headers(&workers, None, Some(&header_with_session("root")))
                .unwrap();
            if expired {
                // Exercise expiry between sweeps.
                policy
                    .state
                    .lock()
                    .unwrap()
                    .sessions
                    .get_mut("root")
                    .unwrap()
                    .last_access -= Duration::from_secs(31);
            } else {
                workers[parent].set_healthy(false);
            }
            let picked =
                policy.select_worker_with_headers(&workers, None, Some(&child_headers("child")));
            assert_eq!(picked, Some(1 - parent));
        }
    }

    #[test]
    fn parent_header_alone_does_not_create_a_session() {
        let policy = StickyLeastLoadedPolicy::new();
        let workers = make_workers(&["http://a", "http://b"]);
        let parent = policy
            .select_worker_with_headers(&workers, None, Some(&header_with_session("root")))
            .unwrap();
        let mut headers = child_headers("unused");
        headers.remove("x-session-id");
        assert_eq!(
            policy.select_worker_with_headers(&workers, None, Some(&headers)),
            Some(1 - parent)
        );
        assert_eq!(policy.active_session_count(), 1);
        headers.insert("x-user-id".into(), "user".into());
        assert_eq!(
            policy.select_worker_with_headers(&workers, None, Some(&headers)),
            Some(1 - parent)
        );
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
}
