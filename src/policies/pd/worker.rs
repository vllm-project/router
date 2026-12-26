use crate::core::worker::WorkerMetadata;
use crate::core::{CircuitBreaker, ConnectionMode, Worker, WorkerResult, WorkerType};
use async_trait::async_trait;
use std::sync::{Arc, OnceLock};

/// Worker whose [`Worker::load`] reports a sampled occupancy instead of the
/// object-local counter. Program prefill uses this because discovery rebuilds
/// the worker on every turn.
pub(super) fn with_sampled_load(
    inner: Arc<dyn Worker>,
    load: usize,
    probe: bool,
) -> Arc<dyn Worker> {
    Arc::new(PolicyWorker {
        processed: inner.processed_requests(),
        inner,
        load,
        probe,
        local_breaker: OnceLock::new(),
    })
}

/// Selection-only view: load is an immutable sample from the load ledger.
/// Worker identity, availability, metadata and policy inputs are preserved.
#[derive(Debug)]
struct PolicyWorker {
    inner: Arc<dyn Worker>,
    load: usize,
    probe: bool,
    processed: usize,
    // The legacy Worker trait requires a mutable breaker handle. Lazily
    // isolate it so no selector can change the registration through a clone.
    local_breaker: OnceLock<CircuitBreaker>,
}

#[async_trait]
impl Worker for PolicyWorker {
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn worker_type(&self) -> WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> ConnectionMode {
        self.inner.connection_mode()
    }
    fn is_healthy(&self) -> bool {
        self.inner.is_healthy()
    }
    fn is_available(&self) -> bool {
        self.inner.is_available()
    }
    // The local breaker is isolated, so the single-probe slot must be read
    // from the registration or a probing worker would look admitting.
    fn can_accept_new_request(&self) -> bool {
        self.inner.can_accept_new_request()
    }
    // The selection adapter has no authority to change health, charge work
    // or run probes. PdAttempt attaches and accounts for the chosen workers.
    fn set_healthy(&self, _: bool) {}
    fn record_outcome(&self, _: bool) {}
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.check_health()
    }
    fn check_health(&self) -> WorkerResult<()> {
        if self.is_healthy() {
            Ok(())
        } else {
            Err(crate::core::WorkerError::HealthCheckFailed {
                url: self.url().to_owned(),
                reason: "worker is unhealthy".to_owned(),
            })
        }
    }
    fn load(&self) -> usize {
        self.load
    }
    fn increment_load(&self) {}
    fn decrement_load(&self) {}
    fn processed_requests(&self) -> usize {
        self.processed
    }
    fn increment_processed(&self) {}
    // Decisions belong to the live worker's metric slot. Forward just the
    // counters, keeping the mutable worker load inaccessible to selectors.
    fn record_policy_decision(&self, policy: &'static str) {
        if !self.probe {
            self.inner.record_policy_decision(policy);
        }
    }
    fn record_processed_policy_decision(&self, policy: &'static str) {
        if !self.probe {
            self.inner.record_processed_policy_decision(policy);
        }
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn circuit_breaker(&self) -> &CircuitBreaker {
        self.local_breaker.get_or_init(CircuitBreaker::new)
    }
    fn base_url(&self) -> &str {
        self.inner.base_url()
    }
    fn dp_rank(&self) -> Option<usize> {
        self.inner.dp_rank()
    }
    fn dp_size(&self) -> Option<usize> {
        self.inner.dp_size()
    }
    fn is_dp_aware(&self) -> bool {
        self.inner.is_dp_aware()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::BasicWorker;

    #[test]
    fn scoring_cannot_charge_or_disable_a_registered_worker() {
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://p".into(), WorkerType::Regular));
        let sample = with_sampled_load(worker.clone(), 17, false);
        sample.increment_load();
        sample.increment_processed();
        sample.set_healthy(false);
        sample.record_outcome(false);
        sample.circuit_breaker().record_failure();
        assert_eq!(sample.load(), 17);
        assert_eq!(worker.load(), 0);
        assert_eq!(worker.processed_requests(), 0);
        assert!(worker.is_healthy());
        assert_eq!(worker.circuit_breaker().total_failures(), 0);
        worker.increment_load();
        sample.decrement_load();
        assert_eq!(worker.load(), 1);
        worker.decrement_load();
        worker.set_healthy(false);
        assert!(!sample.is_healthy());
        assert!(!sample.is_available());
        worker.set_healthy(true);
        worker.circuit_breaker().force_open();
        assert!(sample.is_healthy());
        assert!(!sample.is_available());
    }

    #[test]
    fn projection_sees_the_registration_half_open_probe_slot() {
        use crate::core::{CircuitBreakerConfig, CircuitState};
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new("http://p".into(), WorkerType::Regular).with_circuit_breaker_config(
                CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: std::time::Duration::ZERO,
                    window_duration: std::time::Duration::from_secs(60),
                },
            ),
        );
        worker.record_outcome(false);
        assert_eq!(worker.circuit_breaker().state(), CircuitState::HalfOpen);
        let sample = with_sampled_load(worker.clone(), 0, false);
        let probe = worker.circuit_breaker().try_admit().expect("probe");
        assert!(sample.is_available());
        assert!(!sample.can_accept_new_request());
        drop(probe);
        assert!(sample.can_accept_new_request());
    }
}
