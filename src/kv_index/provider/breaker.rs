//! Circuit breaker for a network-backed placement provider.
//!
//! A dead index must not add its timeout to every request. After
//! `max_failures` consecutive health failures the breaker stops calling the
//! backend for `cooldown`, then admits `half_open_max` probes; one success
//! closes it again.
//!
//! Failure classification matters: a transport failure or a 5xx means the
//! backend is unwell and counts, while a 4xx means it answered and rejected
//! *this* request — the backend is alive, so a malformed query must not open the
//! circuit for everybody. A saturated local mailbox is also not backend
//! ill-health.

use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{PlacementProvider, PlacementQuery};
use crate::kv_index::TierMatch;

/// Why a call failed, as far as the breaker is concerned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// Timeout, connection error, 5xx: a health signal.
    Unavailable,
    /// 4xx, a payload the provider rejected, or a locally saturated transport:
    /// deterministic for this request, not a health signal.
    Rejected,
}

/// The one callable a breaker guards.
pub trait BreakerTarget: Send + Sync + std::fmt::Debug {
    fn call(&self, query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure>;
}

#[derive(Debug, Clone, Copy)]
pub struct BreakerConfig {
    pub max_failures: u32,
    pub cooldown: Duration,
    pub half_open_max: u32,
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            max_failures: 3,
            cooldown: Duration::from_millis(5000),
            half_open_max: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreakerState {
    #[default]
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Default)]
struct State {
    failures: u32,
    opened_at: Option<Instant>,
    half_open_seen: u32,
}

/// A [`PlacementProvider`] that bounds calls to `T` and opens on health
/// failures. While open it answers "no hits" without calling the backend,
/// which is exactly a miss for the policy.
pub struct Breaker<T> {
    inner: Arc<T>,
    config: BreakerConfig,
    state: Mutex<State>,
    name: &'static str,
    ttl: Duration,
    on_state_change: Option<Arc<dyn Fn(BreakerState) + Send + Sync>>,
}

impl<T> std::fmt::Debug for Breaker<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Breaker")
            .field("name", &self.name)
            .field("ttl", &self.ttl)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

/// A probe ticket. Dropping it without recording a result releases the
/// half-open slot, so a cancelled request cannot wedge the breaker open.
struct ProbeGuard<'a> {
    state: &'a Mutex<State>,
    is_probe: bool,
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        if self.is_probe {
            let mut state = self.state.lock();
            state.half_open_seen = state.half_open_seen.saturating_sub(1);
        }
    }
}

impl<T: BreakerTarget> Breaker<T> {
    pub fn new(
        inner: Arc<T>,
        mut config: BreakerConfig,
        name: &'static str,
        ttl: Duration,
    ) -> Self {
        // A zero budget would either trip on the first request or never close
        // again; clamp rather than trust the caller.
        config.max_failures = config.max_failures.max(1);
        config.half_open_max = config.half_open_max.max(1);
        Self {
            inner,
            config,
            state: Mutex::new(State::default()),
            name,
            ttl,
            on_state_change: None,
        }
    }

    /// Report state transitions to the owner that exports them (for example a
    /// backend-specific gauge), so this generic breaker writes no metric itself.
    pub fn with_on_state_change(
        mut self,
        callback: Arc<dyn Fn(BreakerState) + Send + Sync>,
    ) -> Self {
        self.on_state_change = Some(callback);
        self
    }

    pub fn state(&self) -> BreakerState {
        self.mode(&self.state.lock())
    }

    fn query(&self, query: &PlacementQuery<'_>) -> Vec<TierMatch> {
        let Some(_guard) = self.admit() else {
            return Vec::new();
        };
        let result = self.inner.call(query);
        self.record(&result);
        result.unwrap_or_default()
    }

    fn mode(&self, state: &State) -> BreakerState {
        match state.opened_at {
            Some(at) if at.elapsed() >= self.config.cooldown => BreakerState::HalfOpen,
            Some(_) => BreakerState::Open,
            None => BreakerState::Closed,
        }
    }

    fn admit(&self) -> Option<ProbeGuard<'_>> {
        let mut state = self.state.lock();
        match self.mode(&state) {
            BreakerState::Open => None,
            BreakerState::Closed => Some(ProbeGuard {
                state: &self.state,
                is_probe: false,
            }),
            BreakerState::HalfOpen if state.half_open_seen >= self.config.half_open_max => None,
            BreakerState::HalfOpen => {
                state.half_open_seen += 1;
                Some(ProbeGuard {
                    state: &self.state,
                    is_probe: true,
                })
            }
        }
    }

    fn record(&self, result: &Result<Vec<TierMatch>, Failure>) {
        let mut state = self.state.lock();
        let before = self.mode(&state);
        let failure = matches!(result, Err(Failure::Unavailable));
        match before {
            // Closed or a half-open probe: a success clears the failure budget.
            BreakerState::Closed | BreakerState::HalfOpen if !failure => {
                *state = State::default();
            }
            BreakerState::Closed => {
                state.failures += 1;
                if state.failures >= self.config.max_failures {
                    *state = State {
                        failures: 0,
                        opened_at: Some(Instant::now()),
                        half_open_seen: 0,
                    };
                }
            }
            BreakerState::HalfOpen => {
                *state = State {
                    failures: 0,
                    opened_at: Some(Instant::now()),
                    half_open_seen: 0,
                };
            }
            // `admit` never lets a call through while open; another thread may
            // have opened the breaker between admission and this result, in
            // which case the outcome is already decided.
            BreakerState::Open => {}
        }
        let after = self.mode(&state);
        if before != after {
            if let Some(callback) = &self.on_state_change {
                callback(after);
            }
        }
    }
}

impl<T: BreakerTarget> PlacementProvider for Breaker<T> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn evidence_ttl(&self) -> Duration {
        self.ttl
    }

    fn query(&self, query: &PlacementQuery<'_>) -> Vec<TierMatch> {
        Breaker::query(self, query)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::{RoutableTarget, StorageTier};
    use std::sync::atomic::{AtomicU32, Ordering};

    fn query<'a>(tokens: &'a [u32]) -> PlacementQuery<'a> {
        PlacementQuery {
            tokens,
            block_size: 16,
            lora_name: None,
        }
    }

    fn breaker(inner: Arc<Scripted>, cooldown: Duration) -> Breaker<Scripted> {
        Breaker::new(
            inner,
            BreakerConfig {
                max_failures: 3,
                cooldown,
                half_open_max: 1,
            },
            "test",
            Duration::from_millis(50),
        )
    }

    #[derive(Debug)]
    struct Scripted {
        calls: AtomicU32,
        fail: Mutex<bool>,
    }

    impl Scripted {
        fn new(fail: bool) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicU32::new(0),
                fail: Mutex::new(fail),
            })
        }
    }

    impl BreakerTarget for Scripted {
        fn call(&self, _query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if *self.fail.lock() {
                Err(Failure::Unavailable)
            } else {
                Ok(vec![TierMatch {
                    target: RoutableTarget {
                        instance_id: std::sync::Arc::from("inst"),
                        dp_rank: 0,
                    },
                    tier: StorageTier::Device,
                    segments: vec![(0, 1)],
                }])
            }
        }
    }

    /// consecutive health failures open the circuit, which then stops
    /// calling the backend entirely.
    #[test]
    fn consecutive_failures_open_the_circuit_and_stop_calls() {
        let inner = Scripted::new(true);
        let breaker = breaker(inner.clone(), Duration::from_secs(3600));
        let tokens = [1_u32];
        for _ in 0..3 {
            assert!(breaker.query(&query(&tokens)).is_empty());
        }
        assert_eq!(breaker.state(), BreakerState::Open);
        assert_eq!(inner.calls.load(Ordering::Relaxed), 3);

        for _ in 0..5 {
            assert!(breaker.query(&query(&tokens)).is_empty());
        }
        assert_eq!(
            inner.calls.load(Ordering::Relaxed),
            3,
            "an open circuit must not reach the backend"
        );
    }

    /// a rejection means the backend is alive, so it must not open the
    /// circuit on everybody else's behalf.
    #[test]
    fn rejections_do_not_open_the_circuit() {
        #[derive(Debug)]
        struct Rejecting;
        impl BreakerTarget for Rejecting {
            fn call(&self, _query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure> {
                Err(Failure::Rejected)
            }
        }
        let breaker = Breaker::new(
            Arc::new(Rejecting),
            BreakerConfig {
                max_failures: 1,
                cooldown: Duration::from_millis(20),
                half_open_max: 1,
            },
            "test",
            Duration::from_millis(50),
        );
        let tokens = [1_u32];
        for _ in 0..5 {
            assert!(breaker.query(&query(&tokens)).is_empty());
        }
        assert_eq!(breaker.state(), BreakerState::Closed);
    }

    /// A zero cooldown admits the probe immediately, so the transition is
    /// deterministic without sleeping.
    #[test]
    fn a_successful_probe_closes_the_circuit() {
        let inner = Scripted::new(true);
        // A zero cooldown makes the half-open probe immediately admissible, so
        // the transition is deterministic without sleeping.
        let breaker = breaker(inner.clone(), Duration::ZERO);
        let tokens = [1_u32];
        for _ in 0..3 {
            breaker.query(&query(&tokens));
        }
        *inner.fail.lock() = false;
        assert!(!breaker.query(&query(&tokens)).is_empty());
        assert_eq!(breaker.state(), BreakerState::Closed);
    }
}
