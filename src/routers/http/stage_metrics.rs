//! Time HTTP processing after admission, with separate timers for parallel P/D legs.
use crate::{config::types::RoutingMode, core::ConnectionMode, server::AppContext};
use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use metrics::{gauge, histogram, Gauge};
use std::{
    cell::RefCell,
    future::{poll_fn, Future},
    sync::Arc,
    time::{Duration, Instant},
};

struct RequestState {
    enabled: bool,
    preprocess: Option<StageTimer>,
}

tokio::task_local! {
    static REQUEST: RefCell<RequestState>;
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Preprocess,
    Route,
    PrefillDispatch,
    DecodeDispatch,
}

impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Preprocess => "preprocess",
            Self::Route => "route",
            Self::PrefillDispatch => "prefill_dispatch",
            Self::DecodeDispatch => "decode_dispatch",
        }
    }
}

pub(super) struct StageTimer {
    stage: Stage,
    gauge: Gauge,
    started: Option<Instant>,
    elapsed: Duration,
    discarded: bool,
}

impl StageTimer {
    fn new(stage: Stage) -> Self {
        let gauge = gauge!("vllm_router_stage_requests", "stage" => stage.label());
        gauge.increment(1);
        Self {
            stage,
            gauge,
            started: Some(Instant::now()),
            elapsed: Duration::ZERO,
            discarded: false,
        }
    }

    fn pause(&mut self) {
        if let Some(started) = self.started.take() {
            self.elapsed += started.elapsed();
            self.gauge.decrement(1);
        }
    }

    fn resume(&mut self) {
        if self.started.is_none() {
            self.gauge.increment(1);
            self.started = Some(Instant::now());
        }
    }

    /// Release the in-flight stage gauge without recording a duration sample
    /// (used when a mixed-pool request is handed off to gRPC or falls back before selection).
    pub(super) fn discard(mut self) {
        self.discarded = true;
    }
}

impl Drop for StageTimer {
    fn drop(&mut self) {
        self.pause();
        if !self.discarded {
            histogram!("vllm_router_stage_duration_seconds", "stage" => self.stage.label())
                .record(self.elapsed.as_secs_f64());
        }
    }
}

fn active() -> bool {
    REQUEST
        .try_with(|request| request.borrow().enabled)
        .unwrap_or(false)
}

pub(super) fn stage(stage: Stage) -> Option<StageTimer> {
    active().then(|| StageTimer::new(stage))
}

/// Observe an admission future whose only suspension is waiting for capacity.
/// A permit granted on the first poll does not enter the queued phase.
pub(super) async fn admission_wait<T>(
    future: impl Future<Output = T>,
    routing: Option<&mut StageTimer>,
) -> T {
    let Some(routing) = routing else {
        return future.await;
    };
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| {
        // A wakeup may run scheduling decisions before waiting again.
        routing.resume();
        let result = future.as_mut().poll(cx);
        if result.is_pending() {
            routing.pause();
        }
        result
    })
    .await
}

/// Run inside the concurrency limit so admission time is excluded.
pub(crate) async fn admitted(
    State(context): State<Arc<AppContext>>,
    request: Request,
    next: Next,
) -> Response {
    let config = &context.router_config;
    if request.method() != http::Method::POST
        || !is_measured_route(request.uri().path())
        || config.epd.is_some()
        || matches!(config.mode, RoutingMode::OpenAI { .. })
    {
        return next.run(request).await;
    }

    let registry = &context.worker_registry;
    let http = registry.any_worker(|w| w.connection_mode() == ConnectionMode::Http)
        || !registry.any_worker(|_| true);
    let state = RequestState {
        enabled: true,
        preprocess: http.then(|| StageTimer::new(Stage::Preprocess)),
    };
    REQUEST.scope(RefCell::new(state), next.run(request)).await
}

fn is_measured_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/messages"
            | "/v1/responses"
            | "/generate"
            | "/inference/v1/generate"
    )
}

/// Stop the clock while a mixed pool selects a worker. If selection
/// chooses gRPC, disable() can still discard the pending HTTP sample.
pub(super) fn pause_preprocess() {
    let _ = REQUEST.try_with(|request| {
        if let Some(timer) = request.borrow_mut().preprocess.as_mut() {
            timer.pause();
        }
    });
}

pub(super) fn end_preprocess() {
    let _ = REQUEST.try_with(|request| request.borrow_mut().preprocess.take());
}

pub(super) fn disable() {
    let _ = REQUEST.try_with(|request| {
        let mut state = request.borrow_mut();
        state.enabled = false;
        if let Some(timer) = state.preprocess.take() {
            timer.discard();
        }
    });
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    fn local_recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder()
    }

    #[test]
    fn stage_timer_pause_and_resume_keep_gauge_balanced() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let mut timer = StageTimer::new(Stage::Route);
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 1"));
            timer.pause();
            timer.pause(); // idempotent
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 0"));
            timer.resume();
            timer.resume();
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 1"));
            drop(timer);
            let scrape = handle.render();
            assert!(scrape
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 0"));
            assert!(scrape
                .lines()
                .any(|line| line == "vllm_router_stage_duration_seconds_count{stage=\"route\"} 1"));
        });
    }

    #[tokio::test]
    async fn only_capacity_waits_pause_routing() {
        let recorder = local_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let mut route = StageTimer::new(Stage::Route);
        let handle = recorder.handle();
        let busy = || {
            handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 1")
        };
        {
            let admission = admission_wait(
                async {
                    for _ in 0..2 {
                        assert!(busy());
                        tokio::task::yield_now().await;
                    }
                    assert!(busy());
                },
                Some(&mut route),
            );
            let mut admission = std::pin::pin!(admission);
            for _ in 0..2 {
                assert!(futures_util::poll!(&mut admission).is_pending());
                assert!(!busy());
            }
            admission.await;
        }
        assert!(busy());
        drop(route);
        assert!(!busy());
    }

    #[tokio::test]
    async fn grpc_selection_discards_preprocessing() {
        let recorder = local_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let state = RequestState {
            enabled: true,
            preprocess: Some(StageTimer::new(Stage::Preprocess)),
        };
        REQUEST
            .scope(RefCell::new(state), async {
                pause_preprocess();
                disable();
                end_preprocess();
                assert!(stage(Stage::Route).is_none());
            })
            .await;
        let scrape = recorder.handle().render();
        assert!(scrape.contains("vllm_router_stage_requests{stage=\"preprocess\"} 0"));
        assert!(!scrape.contains("vllm_router_stage_duration_seconds_count"));
    }
}
