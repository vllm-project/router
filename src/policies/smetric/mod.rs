//! Standalone tree-based SMetric routing policy.
//!
//! Session-centric, TTFT-SLO-aware routing with a prefill-work cost model,
//! rolling P90 throughput estimation, deferred prefix-tree commits, and
//! request-scoped lifecycle tracking.

mod config;
mod observe;
mod prompt;
mod request;
mod state;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

pub use config::SMetricConfig;

use std::sync::Arc;

use crate::core::Worker;
use crate::policies::{
    LoadBalancingPolicy, PolicyRequestGuard, PolicyRequestInput, RequestHeaders,
};
use state::SMetricState;

/// Standalone tree-based SMetric load balancing policy.
#[derive(Debug)]
pub struct SMetricPolicy {
    state: SMetricState,
}

impl SMetricPolicy {
    pub fn new(config: SMetricConfig) -> Self {
        Self {
            state: SMetricState::new(config),
        }
    }

    pub fn config(&self) -> &SMetricConfig {
        self.state.config()
    }
}

impl Default for SMetricPolicy {
    fn default() -> Self {
        Self::new(SMetricConfig::default())
    }
}

impl LoadBalancingPolicy for SMetricPolicy {
    fn on_worker_removed(&self, worker: &Arc<dyn Worker>) {
        self.state.on_worker_removed(worker);
    }

    fn on_cache_flushed(&self) {
        self.state.on_cache_flushed();
    }

    fn uses_request_lifecycle(&self) -> bool {
        true
    }

    fn wants_lifecycle_body(&self, route: &str, typed_req: &dyn std::any::Any) -> bool {
        prompt::may_have_text_prefix(route, typed_req)
    }

    fn select_worker_with_lifecycle(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
        input: &PolicyRequestInput<'_>,
    ) -> Option<(usize, Option<Arc<dyn PolicyRequestGuard>>)> {
        if workers.is_empty() {
            return None;
        }
        if let Some(routing_prompt) = prompt::extract_prompt(input) {
            self.state
                .select_prefill(
                    workers,
                    &routing_prompt,
                    input.loads,
                    input.colocated,
                    input.is_streaming,
                )
                .map(|(idx, guard)| (idx, Some(Arc::new(guard) as Arc<dyn PolicyRequestGuard>)))
        } else {
            self.state
                .balance_least_inflight(workers, input.route, input.loads)
                .map(|idx| (idx, None))
        }
    }

    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        self.state.balance_least_inflight(workers, "", None)
    }

    fn name(&self) -> &'static str {
        "smetric"
    }

    fn tracks_request_load(&self) -> bool {
        true
    }

    fn reset(&self) {
        self.state.reset();
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
