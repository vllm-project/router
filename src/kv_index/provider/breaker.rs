//! Circuit breaker for a network-backed placement provider.
//!
//! This is a thin wrapper over [`crate::core::circuit_breaker::CircuitBreaker`].
//! It keeps the placement-specific failure classification: only
//! [`Failure::Unavailable`] is a health signal, while [`Failure::Rejected`] is
//! deterministic for the caller and must not open the circuit for everyone.
//!
//! The core breaker admits every request in its half-open state and reopens on
//! the first failure; with `success_threshold = 1` that window is one request.
//! The previous custom breaker had a `half_open_max` cap; this wrapper trades
//! that cap for reusing the repository's breaker implementation.

use std::sync::Arc;
use std::time::Duration;

use crate::core::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
pub use crate::core::circuit_breaker::CircuitState;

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
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            max_failures: 3,
            cooldown: Duration::from_millis(5000),
        }
    }
}

/// A [`PlacementProvider`] that bounds calls to `T` and opens on health
/// failures. While open it answers "no hits" without calling the backend,
/// which is exactly a miss for the policy.
pub struct Breaker<T> {
    inner: Arc<T>,
    breaker: CircuitBreaker,
    name: &'static str,
    ttl: Duration,
    on_state_change: Option<Arc<dyn Fn(CircuitState) + Send + Sync>>,
}

impl<T> std::fmt::Debug for Breaker<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Breaker")
            .field("name", &self.name)
            .field("ttl", &self.ttl)
            .field("state", &self.breaker.state())
            .finish_non_exhaustive()
    }
}

impl<T: BreakerTarget> Breaker<T> {
    pub fn new(inner: Arc<T>, mut config: BreakerConfig, name: &'static str, ttl: Duration) -> Self {
        // A zero budget would trip on the first request; clamp rather than
        // trust the caller.
        config.max_failures = config.max_failures.max(1);
        let breaker = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: config.max_failures,
            success_threshold: 1,
            timeout_duration: config.cooldown,
            window_duration: config.cooldown,
        });
        Self {
            inner,
            breaker,
            name,
            ttl,
            on_state_change: None,
        }
    }

    /// Report state transitions to the owner that exports them (for example a
    /// backend-specific gauge), so this generic wrapper writes no metric itself.
    pub fn with_on_state_change(
        mut self,
        callback: Arc<dyn Fn(CircuitState) + Send + Sync>,
    ) -> Self {
        self.on_state_change = Some(callback);
        self
    }

    pub fn state(&self) -> CircuitState {
        self.breaker.state()
    }

    fn query(&self, query: &PlacementQuery<'_>) -> Vec<TierMatch> {
        if !self.breaker.can_execute() {
            return Vec::new();
        }
        let before = self.breaker.state();
        let result = self.inner.call(query);
        match &result {
            Ok(_) => self.breaker.record_outcome(true),
            Err(Failure::Unavailable) => self.breaker.record_outcome(false),
            // A rejection says the backend is alive; do not count it as health.
            Err(Failure::Rejected) => {}
        }
        let after = self.breaker.state();
        if before != after {
            if let Some(callback) = &self.on_state_change {
                callback(after);
            }
        }
        result.unwrap_or_default()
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
            },
            "test",
            Duration::from_millis(50),
        )
    }

    #[derive(Debug)]
    struct Scripted {
        calls: AtomicU32,
        fail: std::sync::Mutex<bool>,
    }

    impl Scripted {
        fn new(fail: bool) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicU32::new(0),
                fail: std::sync::Mutex::new(fail),
            })
        }
    }

    impl BreakerTarget for Scripted {
        fn call(&self, _query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if *self.fail.lock().unwrap() {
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

    /// Consecutive health failures open the circuit, which then stops calling
    /// the backend entirely.
    #[test]
    fn consecutive_failures_open_the_circuit_and_stop_calls() {
        let inner = Scripted::new(true);
        let breaker = breaker(inner.clone(), Duration::from_secs(3600));
        let tokens = [1_u32];
        for _ in 0..3 {
            assert!(breaker.query(&query(&tokens)).is_empty());
        }
        assert_eq!(breaker.state(), CircuitState::Open);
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

    /// A rejection means the backend is alive, so it must not open the circuit
    /// on everybody else's behalf.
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
            },
            "test",
            Duration::from_millis(50),
        );
        let tokens = [1_u32];
        for _ in 0..5 {
            assert!(breaker.query(&query(&tokens)).is_empty());
        }
        assert_eq!(breaker.state(), CircuitState::Closed);
    }

    /// A zero cooldown makes the half-open probe immediately admissible, so the
    /// transition is deterministic without sleeping.
    #[test]
    fn a_successful_probe_closes_the_circuit() {
        let inner = Scripted::new(true);
        let breaker = breaker(inner.clone(), Duration::ZERO);
        let tokens = [1_u32];
        for _ in 0..3 {
            breaker.query(&query(&tokens));
        }
        *inner.fail.lock().unwrap() = false;
        assert!(!breaker.query(&query(&tokens)).is_empty());
        assert_eq!(breaker.state(), CircuitState::Closed);
    }
}
