use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tracing::info;

/// Circuit breaker configuration
#[derive(Debug, Clone)]
pub struct CircuitBreakerConfig {
    /// Number of consecutive failures to open the circuit
    pub failure_threshold: u32,
    /// Success threshold to close circuit from half-open
    pub success_threshold: u32,
    /// Duration to wait before attempting half-open
    pub timeout_duration: Duration,
    /// Time window for failure counting
    pub window_duration: Duration,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            success_threshold: 2,
            timeout_duration: Duration::from_secs(30),
            window_duration: Duration::from_secs(60),
        }
    }
}

/// Circuit breaker state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    /// Normal operation - requests are allowed
    Closed,
    /// Circuit is open - requests are rejected
    Open,
    /// Testing if service has recovered - limited requests allowed
    HalfOpen,
}

impl std::fmt::Display for CircuitState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CircuitState::Closed => write!(f, "Closed"),
            CircuitState::Open => write!(f, "Open"),
            CircuitState::HalfOpen => write!(f, "HalfOpen"),
        }
    }
}

impl CircuitState {
    pub(super) fn metric_label(self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Open => "open",
            Self::HalfOpen => "half_open",
        }
    }

    pub(super) fn metric_code(self) -> u8 {
        match self {
            Self::Closed => 0,
            Self::Open => 1,
            Self::HalfOpen => 2,
        }
    }
}

/// Admission of one request, taken before it is sent. It records the breaker
/// epoch (bumped on every state transition) and, in half-open, the probe slot
/// this request holds. Pass it to [`CircuitBreaker::record_admitted_outcome`]
/// so only an outcome from the current epoch, or from the current probe, can
/// move the breaker. Dropping it without an outcome, on cancellation or any
/// error path, frees the slot, so the breaker cannot stay half-open with a
/// probe nobody will finish.
#[must_use = "dropping the admission immediately frees the half-open probe slot"]
#[derive(Debug)]
pub struct CircuitAdmission {
    epoch: u64,
    probe: Option<(Arc<AtomicU64>, u64)>,
}

impl CircuitAdmission {
    /// Whether this admission holds the half-open probe slot.
    pub fn is_probe(&self) -> bool {
        self.probe.is_some()
    }
}

impl Drop for CircuitAdmission {
    fn drop(&mut self) {
        if let Some((slot, token)) = self.probe.take() {
            // Only free the slot this admission took: a later half-open period
            // may already have handed it to a new probe.
            let _ = slot.compare_exchange(token, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }
}

/// Circuit breaker implementation
#[derive(Debug)]
pub struct CircuitBreaker {
    state: Arc<RwLock<CircuitState>>,
    /// Bumped, under the state write lock, on every transition. An outcome
    /// admitted in an earlier epoch is counted in the totals only.
    epoch: Arc<AtomicU64>,
    /// Token of the request holding the half-open probe slot; 0 when free.
    probe_slot: Arc<AtomicU64>,
    next_probe_token: Arc<AtomicU64>,
    consecutive_failures: Arc<AtomicU32>,
    consecutive_successes: Arc<AtomicU32>,
    total_failures: Arc<AtomicU64>,
    total_successes: Arc<AtomicU64>,
    last_failure_time: Arc<RwLock<Option<Instant>>>,
    last_state_change: Arc<RwLock<Instant>>,
    config: CircuitBreakerConfig,
}

impl CircuitBreaker {
    /// Create a new circuit breaker with default configuration
    pub fn new() -> Self {
        Self::with_config(CircuitBreakerConfig::default())
    }

    /// Create a new circuit breaker with custom configuration
    pub fn with_config(config: CircuitBreakerConfig) -> Self {
        Self {
            state: Arc::new(RwLock::new(CircuitState::Closed)),
            epoch: Arc::new(AtomicU64::new(0)),
            probe_slot: Arc::new(AtomicU64::new(0)),
            next_probe_token: Arc::new(AtomicU64::new(1)),
            consecutive_failures: Arc::new(AtomicU32::new(0)),
            consecutive_successes: Arc::new(AtomicU32::new(0)),
            total_failures: Arc::new(AtomicU64::new(0)),
            total_successes: Arc::new(AtomicU64::new(0)),
            last_failure_time: Arc::new(RwLock::new(None)),
            last_state_change: Arc::new(RwLock::new(Instant::now())),
            config,
        }
    }

    pub(super) fn shares_state_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    /// Check if the circuit lets requests through at all (closed or
    /// half-open). This is the worker's status: session pins and KV bindings
    /// stay with a worker while this is true, even while a half-open probe is
    /// in flight. To choose a worker for new traffic, use
    /// [`CircuitBreaker::can_admit`].
    pub fn can_execute(&self) -> bool {
        // First check if we need to transition from Open to HalfOpen
        self.check_and_update_state();

        let state = *self.state.read().unwrap();
        match state {
            CircuitState::Closed | CircuitState::HalfOpen => true,
            CircuitState::Open => false,
        }
    }

    /// Check if a new request would be admitted now: like
    /// [`CircuitBreaker::can_execute`], but false while a half-open probe is
    /// in flight. This does not reserve anything, so it is safe to call while
    /// filtering candidate workers; call [`CircuitBreaker::try_admit`] for the
    /// worker a request is sent to.
    pub fn can_admit(&self) -> bool {
        self.check_and_update_state();

        let state = *self.state.read().unwrap();
        match state {
            CircuitState::Closed => true,
            CircuitState::Open => false,
            // Half-open admits one probe at a time.
            CircuitState::HalfOpen => self.probe_slot.load(Ordering::Acquire) == 0,
        }
    }

    /// Admit a request that is about to be sent. When the circuit is closed
    /// every request is admitted. When it is half-open only one request at a
    /// time is: it holds the probe slot until the returned admission is
    /// dropped. Returns `None` when the circuit is open or the probe slot is
    /// taken.
    pub fn try_admit(&self) -> Option<CircuitAdmission> {
        self.check_and_update_state();

        // Hold the read lock across the slot claim: transitions take the write
        // lock and clear the slot, so a claim cannot land in a state it no
        // longer matches.
        let state = self.state.read().unwrap();
        let epoch = self.epoch.load(Ordering::Acquire);
        match *state {
            CircuitState::Closed => Some(CircuitAdmission { epoch, probe: None }),
            CircuitState::Open => None,
            CircuitState::HalfOpen => {
                let token = self.next_probe_token.fetch_add(1, Ordering::Relaxed);
                self.probe_slot
                    .compare_exchange(0, token, Ordering::AcqRel, Ordering::Acquire)
                    .ok()
                    .map(|_| CircuitAdmission {
                        epoch,
                        probe: Some((Arc::clone(&self.probe_slot), token)),
                    })
            }
        }
    }

    /// Record the outcome of an admitted request, then free its admission.
    /// The outcome always counts in the totals. It drives the breaker only if
    /// it is current: admitted in this epoch while closed, or the probe that
    /// holds the slot while half-open. A request admitted before the last
    /// transition (for example while closed, finishing during a later
    /// half-open probe) cannot close or reopen the circuit. Returns whether the
    /// outcome was current.
    pub fn record_admitted_outcome(&self, admission: CircuitAdmission, success: bool) -> bool {
        debug_assert!(admission
            .probe
            .as_ref()
            .is_none_or(|(slot, _)| Arc::ptr_eq(slot, &self.probe_slot)));
        if success {
            self.total_successes.fetch_add(1, Ordering::Relaxed);
        } else {
            self.total_failures.fetch_add(1, Ordering::Relaxed);
            *self.last_failure_time.write().unwrap() = Some(Instant::now());
        }

        let mut state = self.state.write().unwrap();
        let current = admission.epoch == self.epoch.load(Ordering::Acquire)
            && match *state {
                CircuitState::Closed => true,
                CircuitState::Open => false,
                CircuitState::HalfOpen => admission
                    .probe
                    .as_ref()
                    .is_some_and(|(slot, token)| slot.load(Ordering::Acquire) == *token),
            };
        if current {
            if success {
                self.consecutive_failures.store(0, Ordering::Release);
                let successes = self.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1;
                if *state == CircuitState::HalfOpen && successes >= self.config.success_threshold {
                    self.transition_locked(&mut state, CircuitState::Closed);
                }
            } else {
                self.consecutive_successes.store(0, Ordering::Release);
                let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
                let reopen =
                    *state == CircuitState::HalfOpen || failures >= self.config.failure_threshold;
                if reopen {
                    self.transition_locked(&mut state, CircuitState::Open);
                }
            }
        }
        drop(state);
        // A transition already cleared the slot; otherwise this frees it.
        drop(admission);
        current
    }

    /// Test helper: put the breaker in the half-open state directly.
    #[cfg(test)]
    pub(crate) fn force_half_open_for_test(&self) {
        self.transition_to(CircuitState::HalfOpen);
    }

    /// Get the current state
    pub fn state(&self) -> CircuitState {
        self.check_and_update_state();
        self.observed_state()
    }

    /// Registration publishes the initial gauge without advancing the breaker.
    pub(super) fn observed_state(&self) -> CircuitState {
        *self.state.read().unwrap()
    }

    /// Record the outcome of a request
    pub fn record_outcome(&self, success: bool) {
        if success {
            self.record_success();
        } else {
            self.record_failure();
        }
    }

    /// Record a successful request
    pub fn record_success(&self) {
        self.total_successes.fetch_add(1, Ordering::Relaxed);
        self.consecutive_failures.store(0, Ordering::Release);
        let successes = self.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1;
        // Outcome-level metrics are recorded at the worker level where the worker label is known

        let current_state = *self.state.read().unwrap();

        match current_state {
            CircuitState::HalfOpen => {
                // Check if we've reached the success threshold to close the circuit
                if successes >= self.config.success_threshold {
                    self.transition_to(CircuitState::Closed);
                }
            }
            CircuitState::Closed => {
                // Already closed, nothing to do
            }
            CircuitState::Open => {
                // Shouldn't happen, but if it does, stay open
                tracing::warn!("Success recorded while circuit is open");
            }
        }
    }

    /// Record a failed request
    pub fn record_failure(&self) {
        self.total_failures.fetch_add(1, Ordering::Relaxed);
        self.consecutive_successes.store(0, Ordering::Release);
        let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        // Outcome-level metrics are recorded at the worker level where the worker label is known

        // Update last failure time
        {
            let mut last_failure = self.last_failure_time.write().unwrap();
            *last_failure = Some(Instant::now());
        }

        let current_state = *self.state.read().unwrap();

        match current_state {
            CircuitState::Closed => {
                // Check if we've reached the failure threshold to open the circuit
                if failures >= self.config.failure_threshold {
                    self.transition_to(CircuitState::Open);
                }
            }
            CircuitState::HalfOpen => {
                // Single failure in half-open state reopens the circuit
                self.transition_to(CircuitState::Open);
            }
            CircuitState::Open => {
                // Already open, nothing to do
            }
        }
    }

    /// Check and update state based on timeout
    fn check_and_update_state(&self) {
        if *self.state.read().unwrap() != CircuitState::Open {
            return;
        }
        // Recheck under the write lock: a probe may have failed and reopened
        // the circuit since the read, and that new open period needs its own
        // full timeout.
        let mut state = self.state.write().unwrap();
        let elapsed = self.last_state_change.read().unwrap().elapsed();
        if *state == CircuitState::Open && elapsed >= self.config.timeout_duration {
            self.transition_locked(&mut state, CircuitState::HalfOpen);
        }
    }

    /// Transition to a new state
    fn transition_to(&self, new_state: CircuitState) {
        let mut state = self.state.write().unwrap();
        self.transition_locked(&mut state, new_state);
    }

    fn transition_locked(&self, state: &mut CircuitState, new_state: CircuitState) {
        let old_state = *state;

        if old_state != new_state {
            *state = new_state;
            // Outcomes of requests admitted before this point are stale.
            self.epoch.fetch_add(1, Ordering::AcqRel);

            // Update last state change time
            let mut last_change = self.last_state_change.write().unwrap();
            *last_change = Instant::now();

            // Every transition starts without a probe in flight. A request
            // admitted under an earlier state keeps a stale token and cannot
            // free the slot of a newer probe.
            self.probe_slot.store(0, Ordering::Release);

            // Reset counters based on transition
            match new_state {
                CircuitState::Closed => {
                    self.consecutive_failures.store(0, Ordering::Release);
                    self.consecutive_successes.store(0, Ordering::Release);
                }
                CircuitState::Open => {
                    self.consecutive_successes.store(0, Ordering::Release);
                }
                CircuitState::HalfOpen => {
                    self.consecutive_failures.store(0, Ordering::Release);
                    self.consecutive_successes.store(0, Ordering::Release);
                }
            }

            info!(
                "Circuit breaker state transition: {} -> {}",
                old_state.metric_label(),
                new_state.metric_label()
            );
            // Transition metrics are recorded at the worker level where the worker label is known
        }
    }

    /// Get the number of consecutive failures
    pub fn failure_count(&self) -> u32 {
        self.consecutive_failures.load(Ordering::Acquire)
    }

    /// Get the number of consecutive successes
    pub fn success_count(&self) -> u32 {
        self.consecutive_successes.load(Ordering::Acquire)
    }

    /// Get total failures
    pub fn total_failures(&self) -> u64 {
        self.total_failures.load(Ordering::Relaxed)
    }

    /// Get total successes
    pub fn total_successes(&self) -> u64 {
        self.total_successes.load(Ordering::Relaxed)
    }

    /// Get time since last failure
    pub fn time_since_last_failure(&self) -> Option<Duration> {
        self.last_failure_time.read().unwrap().map(|t| t.elapsed())
    }

    /// Get time since last state change
    pub fn time_since_last_state_change(&self) -> Duration {
        self.last_state_change.read().unwrap().elapsed()
    }

    /// Check if the circuit is in a half-open state
    pub fn is_half_open(&self) -> bool {
        self.state() == CircuitState::HalfOpen
    }

    /// Record a test success (for health check probing)
    pub fn record_test_success(&self) {
        if self.is_half_open() {
            self.record_success();
        }
    }

    /// Record a test failure (for health check probing)
    pub fn record_test_failure(&self) {
        if self.is_half_open() {
            self.record_failure();
        }
    }

    /// Reset the circuit breaker to closed state
    pub fn reset(&self) {
        self.transition_to(CircuitState::Closed);
        self.consecutive_failures.store(0, Ordering::Release);
        self.consecutive_successes.store(0, Ordering::Release);
    }

    /// Force the circuit to open (for manual intervention)
    pub fn force_open(&self) {
        self.transition_to(CircuitState::Open);
    }

    /// Get circuit breaker statistics
    pub fn stats(&self) -> CircuitBreakerStats {
        CircuitBreakerStats {
            state: self.state(),
            consecutive_failures: self.failure_count(),
            consecutive_successes: self.success_count(),
            total_failures: self.total_failures(),
            total_successes: self.total_successes(),
            time_since_last_failure: self.time_since_last_failure(),
            time_since_last_state_change: self.time_since_last_state_change(),
        }
    }
}

impl Clone for CircuitBreaker {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            epoch: Arc::clone(&self.epoch),
            probe_slot: Arc::clone(&self.probe_slot),
            next_probe_token: Arc::clone(&self.next_probe_token),
            consecutive_failures: Arc::clone(&self.consecutive_failures),
            consecutive_successes: Arc::clone(&self.consecutive_successes),
            total_failures: Arc::clone(&self.total_failures),
            total_successes: Arc::clone(&self.total_successes),
            last_failure_time: Arc::clone(&self.last_failure_time),
            last_state_change: Arc::clone(&self.last_state_change),
            config: self.config.clone(),
        }
    }
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new()
    }
}

/// Circuit breaker statistics
#[derive(Debug, Clone)]
pub struct CircuitBreakerStats {
    pub state: CircuitState,
    pub consecutive_failures: u32,
    pub consecutive_successes: u32,
    pub total_failures: u64,
    pub total_successes: u64,
    pub time_since_last_failure: Option<Duration>,
    pub time_since_last_state_change: Duration,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_circuit_breaker_initial_state() {
        let cb = CircuitBreaker::new();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.can_execute());
        assert_eq!(cb.failure_count(), 0);
        assert_eq!(cb.success_count(), 0);
    }

    #[test]
    fn test_circuit_opens_on_threshold() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Record failures up to threshold
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();

        // Circuit should now be open
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());
        assert_eq!(cb.failure_count(), 3);
    }

    #[test]
    fn test_circuit_half_open_after_timeout() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(100),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Open the circuit
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Wait for timeout
        thread::sleep(Duration::from_millis(150));

        // Circuit should be half-open
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.can_execute());
    }

    #[test]
    fn test_circuit_closes_on_success_threshold() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 2,
            timeout_duration: Duration::from_millis(50),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Open the circuit
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Wait for timeout
        thread::sleep(Duration::from_millis(100));
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        // Record successes
        cb.record_success();
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        cb.record_success();

        // Circuit should now be closed
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.can_execute());
    }

    #[test]
    fn test_circuit_reopens_on_half_open_failure() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(50),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Open the circuit
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Wait for timeout
        thread::sleep(Duration::from_millis(100));
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        // Record a failure in half-open state
        cb.record_failure();

        // Circuit should reopen immediately
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());
    }

    /// A half-open breaker that will not leave half-open on its own: the
    /// timeout is long, so the tests do not depend on scheduling.
    fn half_open_breaker(success_threshold: u32) -> CircuitBreaker {
        let cb = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        });
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        cb.transition_to(CircuitState::HalfOpen);
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        cb
    }

    #[test]
    fn test_half_open_admits_one_probe_at_a_time() {
        let cb = half_open_breaker(2);

        let probe = cb.try_admit().expect("first probe is admitted");
        assert!(probe.is_probe());
        // While the probe is in flight, nothing else is admitted, and the
        // worker is filtered out of selection for new traffic, but its status
        // stays available so pins and bindings are kept.
        assert!(cb.try_admit().is_none());
        assert!(cb.try_admit().is_none());
        assert!(!cb.can_admit());
        assert!(cb.can_execute());

        // The probe succeeds; one success is below the threshold of two.
        cb.record_success();
        drop(probe);
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        // The next probe is admitted only after the first finished.
        let second = cb.try_admit().expect("second probe is admitted");
        assert!(cb.try_admit().is_none());
        cb.record_success();
        drop(second);
        assert_eq!(cb.state(), CircuitState::Closed);

        // Closed admits everything again.
        let a = cb.try_admit().expect("closed admits");
        let b = cb.try_admit().expect("closed admits");
        assert!(!a.is_probe() && !b.is_probe());
    }

    #[test]
    fn test_half_open_probe_failure_reopens() {
        let cb = half_open_breaker(2);

        let probe = cb.try_admit().expect("probe is admitted");
        cb.record_failure();
        drop(probe);

        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());
        assert!(!cb.can_admit());
        assert!(cb.try_admit().is_none());
    }

    #[test]
    fn test_half_open_probe_slot_released_when_dropped_without_outcome() {
        let cb = half_open_breaker(1);

        // The probe request is cancelled before any outcome is recorded.
        let probe = cb.try_admit().expect("probe is admitted");
        assert!(!cb.can_admit());
        drop(probe);

        // The breaker is not stuck: another probe is admitted.
        assert!(cb.can_admit());
        let retry = cb
            .try_admit()
            .expect("a new probe is admitted after cancellation");
        cb.record_success();
        drop(retry);
        assert_eq!(cb.state(), CircuitState::Closed);
    }

    #[test]
    fn test_stale_probe_does_not_free_a_newer_probe_slot() {
        let cb = half_open_breaker(2);

        // A probe fails and reopens the circuit, but its request is still
        // being torn down when the next half-open period starts.
        let stale = cb.try_admit().expect("probe is admitted");
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        cb.transition_to(CircuitState::HalfOpen);

        let current = cb.try_admit().expect("new period admits a probe");
        drop(stale);
        // Dropping the stale admission must not free the current probe slot.
        assert!(cb.try_admit().is_none());
        drop(current);
        assert!(cb.try_admit().is_some());
    }

    #[test]
    fn test_stale_closed_era_success_does_not_close_half_open() {
        let cb = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        });
        // Admitted while closed; still running when another request fails.
        let old = cb.try_admit().expect("closed admits");
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        cb.transition_to(CircuitState::HalfOpen);
        let probe = cb.try_admit().expect("half-open admits the probe");

        // The old success is counted but does not close the circuit or free
        // the probe slot.
        assert!(!cb.record_admitted_outcome(old, true));
        assert_eq!(cb.total_successes(), 1);
        assert_eq!(cb.success_count(), 0);
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.try_admit().is_none());

        // Only the probe's own outcome closes it.
        assert!(cb.record_admitted_outcome(probe, true));
        assert_eq!(cb.state(), CircuitState::Closed);
    }

    #[test]
    fn test_stale_outcomes_do_not_reopen_or_close() {
        let cb = half_open_breaker(1);
        // A probe from an earlier half-open period, then a closed-era request
        // from before that.
        let stale_probe = cb.try_admit().expect("probe");
        cb.force_open();
        cb.transition_to(CircuitState::HalfOpen);
        let probe = cb.try_admit().expect("new probe");

        assert!(!cb.record_admitted_outcome(stale_probe, false));
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.try_admit().is_none(), "stale outcome kept the slot");
        assert_eq!(cb.total_failures(), 2);

        assert!(cb.record_admitted_outcome(probe, false));
        assert_eq!(cb.state(), CircuitState::Open);

        // A closed-era failure cannot reopen a circuit that recovered since.
        cb.reset();
        let before_cycle = cb.try_admit().expect("closed admits");
        cb.force_open();
        cb.reset();
        assert!(!cb.record_admitted_outcome(before_cycle, false));
        assert_eq!(cb.failure_count(), 0);
        assert_eq!(cb.state(), CircuitState::Closed);
    }

    #[test]
    fn test_current_closed_outcomes_still_open_the_circuit() {
        let cb = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        });
        let a = cb.try_admit().expect("closed admits");
        let b = cb.try_admit().expect("closed admits");
        assert!(cb.record_admitted_outcome(a, false));
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.record_admitted_outcome(b, false));
        assert_eq!(cb.state(), CircuitState::Open);
    }

    #[test]
    fn test_half_open_concurrent_admission_is_single() {
        use std::sync::Barrier;

        let cb = Arc::new(half_open_breaker(2));
        let barrier = Arc::new(Barrier::new(16));
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let cb = Arc::clone(&cb);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    cb.try_admit()
                })
            })
            .collect();
        let admitted: Vec<_> = handles
            .into_iter()
            .filter_map(|h| h.join().unwrap())
            .collect();
        assert_eq!(admitted.len(), 1);
    }

    #[test]
    fn test_success_resets_failure_count() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Record some failures
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.failure_count(), 2);

        // Success should reset failure count
        cb.record_success();
        assert_eq!(cb.failure_count(), 0);
        assert_eq!(cb.success_count(), 1);

        // Can now record more failures without opening
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
    }

    #[test]
    fn test_manual_reset() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        // Open the circuit
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Manual reset
        cb.reset();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert_eq!(cb.failure_count(), 0);
        assert_eq!(cb.success_count(), 0);
    }

    #[test]
    fn test_force_open() {
        let cb = CircuitBreaker::new();
        assert_eq!(cb.state(), CircuitState::Closed);

        cb.force_open();
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());
    }

    #[test]
    fn test_stats() {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config(config);

        cb.record_success();
        cb.record_failure();
        cb.record_failure();

        let stats = cb.stats();
        assert_eq!(stats.state, CircuitState::Open);
        assert_eq!(stats.consecutive_failures, 2);
        assert_eq!(stats.consecutive_successes, 0);
        assert_eq!(stats.total_failures, 2);
        assert_eq!(stats.total_successes, 1);
    }

    #[test]
    fn test_clone() {
        let cb1 = CircuitBreaker::new();
        cb1.record_failure();

        let cb2 = cb1.clone();
        assert_eq!(cb2.failure_count(), 1);

        // Changes to cb1 affect cb2 (shared state)
        cb1.record_failure();
        assert_eq!(cb2.failure_count(), 2);
    }

    #[test]
    fn test_thread_safety() {
        use std::sync::Arc;

        let cb = Arc::new(CircuitBreaker::new());
        let mut handles = vec![];

        // Spawn threads that record failures
        for _ in 0..10 {
            let cb_clone = Arc::clone(&cb);
            let handle = thread::spawn(move || {
                for _ in 0..100 {
                    cb_clone.record_failure();
                }
            });
            handles.push(handle);
        }

        // Wait for all threads
        for handle in handles {
            handle.join().unwrap();
        }

        // Should have recorded 1000 failures
        assert_eq!(cb.total_failures(), 1000);
    }
}
