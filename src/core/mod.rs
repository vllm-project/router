//! Core abstractions for the VLLM router
//!
//! This module contains the fundamental types and traits used throughout the router:
//! - Worker trait and implementations
//! - Error types
//! - Circuit breaker for reliability
//! - Common utilities

pub mod circuit_breaker;
pub mod dp_headers;
pub mod error;
pub mod generation_evidence;
pub mod inference_probe;
pub mod retry;
pub mod token_bucket;
pub mod worker;
pub(crate) mod worker_canary;
pub mod worker_registry;

// Re-export commonly used types at the module level
pub use circuit_breaker::{
    CircuitBreaker, CircuitBreakerConfig, CircuitBreakerStats, CircuitState,
};
pub use error::{WorkerError, WorkerResult};
pub use generation_evidence::body_shows_generated_tokens;
pub use inference_probe::{InferenceProbeHandle, InferenceProbeOutcome};
pub use retry::{is_retryable_status, BackoffCalculator, RetryError, RetryExecutor};
pub use worker::{
    start_health_checker, BasicWorker, ConnectionMode, DPAwareWorker, HealthChecker, HealthConfig,
    Worker, WorkerCollection, WorkerFactory, WorkerLoadGuard, WorkerType,
};
pub use worker_registry::{WorkerId, WorkerRegistry, WorkerRegistryStats};
