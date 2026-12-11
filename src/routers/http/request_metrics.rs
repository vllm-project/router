//! Request metrics scoped to one HTTP inference request, outside retry attempts.

use std::{
    future::{poll_fn, Future},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use metrics::{counter, gauge, histogram, Gauge};
use parking_lot::Mutex;

use crate::{config::types::RoutingMode, core::Worker, server::AppState};

use super::response_metrics::{Observer, Usage};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Queued,
    Routing,
    Decode,
    Streaming,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Routing => "routing",
            Self::Decode => "decode",
            Self::Streaming => "streaming",
        }
    }
}

struct RequestState {
    phase: Phase,
    model: Option<(String, Gauge)>,
    upstream_completed: bool,
    stream: bool,
    echo: bool,
    preprocess: Option<StageTimer>,
}

impl RequestState {
    fn mark_upstream_completed(&mut self) {
        self.upstream_completed = true;
    }

    fn finish_on_drop(&mut self) {
        if let Some((_, gauge)) = self.model.take() {
            gauge.decrement(1);
            if !self.upstream_completed {
                counter!("vllm_router_requests_cancelled_total", "stage" => self.phase.label())
                    .increment(1);
            }
        }
    }
}

tokio::task_local! {
    static REQUEST: Arc<Mutex<RequestState>>;
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Preprocess,
    Route,
}

impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Preprocess => "preprocess",
            Self::Route => "route",
        }
    }
}

enum TimerState {
    Running(Instant),
    Paused,
}

pub(super) struct StageTimer {
    stage: Stage,
    gauge: Gauge,
    state: TimerState,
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
            state: TimerState::Running(Instant::now()),
            elapsed: Duration::ZERO,
            discarded: false,
        }
    }

    fn pause(&mut self) {
        if let TimerState::Running(started) = std::mem::replace(&mut self.state, TimerState::Paused)
        {
            self.elapsed += started.elapsed();
            self.gauge.decrement(1);
        }
    }

    fn resume(&mut self) {
        debug_assert!(
            matches!(self.state, TimerState::Paused),
            "StageTimer::resume called while already running"
        );
        if matches!(self.state, TimerState::Paused) {
            self.gauge.increment(1);
            self.state = TimerState::Running(Instant::now());
        }
    }

    /// Release the in-flight stage gauge without recording a duration sample
    /// (used when a mixed-pool request is handed off to gRPC or falls back before selection).
    pub(super) fn discard(mut self) {
        self.discarded = true;
        self.pause();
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

pub(super) fn active() -> bool {
    REQUEST
        .try_with(|request| request.lock().model.is_some())
        .unwrap_or(false)
}

pub(super) fn stage(stage: Stage) -> Option<StageTimer> {
    active().then(|| StageTimer::new(stage))
}

/// Observe an admission future whose only suspension is waiting for capacity.
/// A permit granted on the first poll does not enter the queued phase.
pub(super) async fn admission_wait<T>(
    future: impl Future<Output = T>,
    mut routing: Option<&mut StageTimer>,
) -> T {
    if routing.is_none() && !active() {
        return future.await;
    }
    let mut future = std::pin::pin!(future);
    let mut queued = false;
    let mut previous_phase = Phase::Routing;
    poll_fn(|cx| {
        let result = future.as_mut().poll(cx);
        match &result {
            Poll::Pending if !queued => {
                queued = true;
                if let Some(routing) = routing.as_deref_mut() {
                    routing.pause();
                }
                previous_phase = REQUEST
                    .try_with(|request| std::mem::replace(&mut request.lock().phase, Phase::Queued))
                    .unwrap_or(Phase::Routing);
            }
            Poll::Ready(_) if queued => {
                phase(previous_phase);
                if let Some(routing) = routing.as_deref_mut() {
                    routing.resume();
                }
            }
            _ => {}
        }
        result
    })
    .await
}

/// Transition an admitted HTTP inference request from admission queueing into
/// request preprocessing, decoupling `concurrency_limit_middleware` from metrics.
pub(crate) async fn admitted(request: Request, next: Next) -> Response {
    let _ = REQUEST.try_with(|state| {
        let mut state = state.lock();
        if state.model.is_some() {
            state.phase = Phase::Routing;
            state.preprocess = Some(StageTimer::new(Stage::Preprocess));
        }
    });
    next.run(request).await
}

pub(super) fn end_preprocess() {
    let _ = REQUEST.try_with(|request| request.lock().preprocess.take());
}

pub(super) fn phase(phase: Phase) {
    let _ = REQUEST.try_with(|request| request.lock().phase = phase);
}

/// Record that upstream has already produced a terminal outcome so dropping
/// the request guard will not attribute the request to client cancellation.
pub(super) fn mark_upstream_completed() {
    let _ = REQUEST.try_with(|request| request.lock().mark_upstream_completed());
}

pub(super) fn retrying() {
    let _ = REQUEST.try_with(|request| {
        let mut state = request.lock();
        state.phase = Phase::Routing;
        state.upstream_completed = false;
    });
}

pub(super) fn stream(stream: bool) {
    let _ = REQUEST.try_with(|request| request.lock().stream = stream);
}

pub(super) fn echo(echo: bool) {
    let _ = REQUEST.try_with(|request| request.lock().echo = echo);
}

/// Per-response status for HTTP forwarding loops that run outside the body
/// poll. If a retry discards a response, this evidence is discarded with it.
#[derive(Clone, Default)]
pub(super) struct ProducerEvidence(Arc<ProducerState>);

/// An inner observer needs the terminal poll to settle a successful turn.
#[derive(Clone, Copy)]
pub(super) struct RequiresBodyEof;

#[derive(Default)]
struct ProducerState {
    failed: AtomicBool,
    usage: Mutex<Option<Usage>>,
}

impl ProducerEvidence {
    pub(super) fn current() -> Option<Self> {
        active().then(Self::default)
    }

    pub(super) fn fail(evidence: Option<&Self>) {
        if let Some(evidence) = evidence {
            evidence.0.failed.store(true, Ordering::Release);
        }
    }

    pub(super) fn hidden_usage(&self, usage: Usage) {
        *self.0.usage.lock() = Some(usage);
    }

    fn failed(&self) -> bool {
        self.0.failed.load(Ordering::Acquire)
    }
}

pub(super) fn worker(worker: &dyn Worker) {
    let _ = REQUEST.try_with(|request| {
        let mut state = request.lock();
        let Some((model, old)) = state.model.as_ref() else {
            return;
        };
        let name = worker.model_id();
        if model != name {
            let next = gauge!("vllm_router_active_requests", "model" => name.to_owned());
            old.decrement(1);
            next.increment(1);
            state.model = Some((name.to_owned(), next));
        }
    });
}

// Dynamic pools can start empty and later become gRPC. Keep the HTTP
// middleware independent of changes to gRPC dispatch or response semantics.
pub(super) fn disable() {
    let _ = REQUEST.try_with(|request| {
        let mut state = request.lock();
        if let Some((_, gauge)) = state.model.take() {
            gauge.decrement(1);
        }
        if let Some(preprocess) = state.preprocess.take() {
            preprocess.discard();
        }
    });
}

pub(crate) async fn middleware(
    State(app_state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    if enabled(&app_state, &request) {
        measure(request, next).await
    } else {
        next.run(request).await
    }
}

fn enabled(app: &AppState, request: &Request) -> bool {
    if request.method() != http::Method::POST || route_label(request.uri().path()).is_none() {
        return false;
    }

    let config = &app.context.router_config;
    if config.epd.is_some() {
        return false;
    }
    if config.mode.worker_count() == 0 {
        use crate::core::ConnectionMode;
        let registry = &app.context.worker_registry;
        // Skip an entirely gRPC pool before admission. A dynamic mixed
        // registry (for example IGW) still serves HTTP requests. The dispatch
        // paths already disable observation when the chosen transport is gRPC.
        if registry.get_by_connection(&ConnectionMode::Http).is_empty()
            && !registry.get_by_connection(&ConnectionMode::Grpc).is_empty()
        {
            return false;
        }
    }
    let grpc = crate::backend::is_grpc_url;
    match &config.mode {
        RoutingMode::Regular { worker_urls } => !worker_urls.iter().any(|url| grpc(url)),
        RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        } => {
            !prefill_urls.iter().any(|(url, _)| grpc(url))
                && !decode_urls.iter().any(|url| grpc(url))
        }
        RoutingMode::OpenAI { .. } => false,
    }
}

fn route_label(path: &str) -> Option<&'static str> {
    match path {
        "/v1/chat/completions" => Some("/v1/chat/completions"),
        "/v1/completions" => Some("/v1/completions"),
        "/v1/responses" => Some("/v1/responses"),
        "/generate" => Some("/generate"),
        "/inference/v1/generate" => Some("/inference/v1/generate"),
        _ => None,
    }
}

async fn measure(request: Request, next: Next) -> Response {
    let started = Instant::now();
    let route = route_label(request.uri().path()).expect("measured route has a static label");
    const UNRESOLVED: &str = "unresolved";
    let gauge = gauge!("vllm_router_active_requests", "model" => UNRESOLVED);
    gauge.increment(1);
    let state = Arc::new(Mutex::new(RequestState {
        phase: Phase::Queued,
        model: Some((UNRESOLVED.into(), gauge)),
        upstream_completed: false,
        stream: false,
        echo: false,
        preprocess: None,
    }));
    let guard = RequestGuard(state.clone());
    let response = REQUEST.scope(state.clone(), next.run(request)).await;
    let (mut parts, body) = response.into_parts();
    let (is_stream, echo, enabled) = {
        let mut state = state.lock();
        state.preprocess.take();
        (state.stream, state.echo, state.model.is_some())
    };
    if !enabled || body.is_end_stream() {
        guard.complete();
        return Response::from_parts(parts, body);
    }

    // Error headers rule out client cancellation, but a passthrough error
    // body can still be in flight. Keep the guard until the body terminates.
    if !parts.status.is_success() {
        guard.mark_upstream_completed();
    } else if is_stream {
        state.lock().phase = Phase::Streaming;
    } else if body.size_hint().exact().is_some() {
        // This non-streaming body already completed upstream.
        guard.mark_upstream_completed();
    }
    let content_type = parts
        .headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<mime::Mime>().ok());
    let identity = parts
        .headers
        .get_all(http::header::CONTENT_ENCODING)
        .iter()
        .all(|value| value.as_bytes().eq_ignore_ascii_case(b"identity"));
    let sse = is_stream
        && content_type
            .as_ref()
            .is_some_and(|ty| ty.essence_str() == "text/event-stream");
    let json = !is_stream
        && content_type.is_some_and(|ty| {
            ty.subtype() == "json" || ty.suffix().is_some_and(|suffix| suffix == "json")
        });
    let observer = (parts.status.is_success() && identity && (sse || json))
        .then(|| Observer::new(route, sse, echo))
        .flatten();
    let requires_eof = parts.extensions.remove::<RequiresBodyEof>().is_some() || observer.is_some();
    // Hyper may stop polling at Content-Length. Only observers that need EOF
    // require reframing lazy bodies. Preserve the upstream length otherwise.
    let remaining_bytes = if body.size_hint().exact().is_none() {
        if requires_eof {
            parts.headers.remove(http::header::CONTENT_LENGTH);
            None
        } else {
            parts
                .headers
                .get(http::header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok()?.parse::<u64>().ok())
        }
    } else {
        None
    };
    if remaining_bytes == Some(0) {
        guard.mark_upstream_completed();
    }
    let evidence = parts.extensions.remove::<ProducerEvidence>();
    Response::from_parts(
        parts,
        Body::new(MeasuredBody {
            body,
            guard: Some(guard),
            observer,
            started,
            route,
            evidence,
            remaining_bytes,
        }),
    )
}

struct RequestGuard(Arc<Mutex<RequestState>>);

impl RequestGuard {
    fn complete(self) {
        self.mark_upstream_completed();
    }

    fn mark_upstream_completed(&self) {
        self.0.lock().mark_upstream_completed();
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.lock().finish_on_drop();
    }
}

struct MeasuredBody {
    body: Body,
    guard: Option<RequestGuard>,
    observer: Option<Observer>,
    started: Instant,
    route: &'static str,
    evidence: Option<ProducerEvidence>,
    remaining_bytes: Option<u64>,
}

impl HttpBody for MeasuredBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let result = Pin::new(&mut this.body).poll_frame(cx);
        if let Poll::Ready(frame) = &result {
            if let Some(bytes) = frame.as_ref().and_then(|f| f.as_ref().ok()?.data_ref()) {
                this.remaining_bytes = this
                    .remaining_bytes
                    .and_then(|remaining| remaining.checked_sub(bytes.len() as u64));
                if let Some(observer) = &mut this.observer {
                    observer.observe(bytes, this.started, Instant::now());
                    if observer.terminal() {
                        if let Some(guard) = &this.guard {
                            guard.mark_upstream_completed();
                        }
                    }
                }
            }
            let failed = frame.as_ref().is_some_and(Result::is_err)
                || this.evidence.as_ref().is_some_and(ProducerEvidence::failed);
            if failed {
                if let Some(guard) = &this.guard {
                    guard.mark_upstream_completed();
                }
            }
            if frame.as_ref().is_none_or(Result::is_err)
                || this.body.is_end_stream()
                || this.remaining_bytes == Some(0)
            {
                if let Some(observer) = this.observer.take().filter(|_| !failed) {
                    let usage = this
                        .evidence
                        .as_ref()
                        .and_then(|evidence| *evidence.0.usage.lock());
                    let _ = observer.finish(this.route, usage);
                }
                if let Some(guard) = this.guard.take() {
                    guard.complete();
                }
            }
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

impl Drop for MeasuredBody {
    fn drop(&mut self) {
        if self.body.is_end_stream() || self.evidence.as_ref().is_some_and(ProducerEvidence::failed)
        {
            if let Some(guard) = self.guard.take() {
                guard.complete();
            }
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use axum::{
        http::{header, StatusCode},
        response::IntoResponse,
        routing::post,
        Router,
    };
    use tokio::sync::oneshot;
    use tower::ServiceExt;

    fn local_recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder()
    }

    #[test]
    fn fixed_length_lazy_error_counts_active_until_drained_or_dropped() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                for drain in [true, false] {
                    let (send, recv) = oneshot::channel::<bytes::Bytes>();
                    let pending = Arc::new(Mutex::new(Some(recv)));
                    let app = Router::new()
                        .route(
                            "/v1/completions",
                            post(move || async move {
                                let recv = pending.lock().take().unwrap();
                                (
                                    StatusCode::TOO_MANY_REQUESTS,
                                    [(header::CONTENT_LENGTH, "3")],
                                    Body::from_stream(futures_util::stream::once(recv)),
                                )
                                    .into_response()
                            }),
                        )
                        .layer(axum::middleware::from_fn(measure));
                    let response = app
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/completions")
                                .body(Body::empty())
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.headers()[header::CONTENT_LENGTH], "3");
                    let active = |count| {
                        format!("vllm_router_active_requests{{model=\"unresolved\"}} {count}")
                    };
                    assert!(handle.render().lines().any(|line| line == active(1)));
                    if drain {
                        send.send(bytes::Bytes::from_static(b"err")).unwrap();
                        assert_eq!(
                            axum::body::to_bytes(response.into_body(), 3).await.unwrap(),
                            "err"
                        );
                    } else {
                        drop(response);
                    }
                    let scrape = handle.render();
                    assert!(scrape.lines().any(|line| line == active(0)));
                    assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
                }
            })
        });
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

    #[test]
    fn admitted_layer_transitions_queued_to_routing_and_preprocess() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                // Dropping before `admitted` runs attributes cancellation to `queued`.
                let (entered_tx, entered_rx) = oneshot::channel();
                let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
                let blocking_limiter = move |req: Request, next: Next| {
                    let entered_tx = entered_tx.clone();
                    async move {
                        let _ = entered_tx.lock().take().unwrap().send(());
                        std::future::pending::<()>().await;
                        next.run(req).await
                    }
                };
                let app = Router::new()
                    .route("/v1/completions", post(|| async { StatusCode::OK }))
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(blocking_limiter))
                    .route_layer(axum::middleware::from_fn(measure));
                let task = tokio::spawn(
                    app.oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    ),
                );
                entered_rx.await.unwrap();
                assert!(!handle.render().contains("stage=\"preprocess\""));
                task.abort();
                let _ = task.await;
                let scrape = handle.render();
                assert!(
                    scrape
                        .lines()
                        .any(|line| line
                            == "vllm_router_requests_cancelled_total{stage=\"queued\"} 1")
                );

                // Passing `admitted` starts `preprocess` and shifts cancellation to `routing`.
                let (ready_tx, ready_rx) = oneshot::channel();
                let ready_tx = Arc::new(Mutex::new(Some(ready_tx)));
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(move || {
                            let ready_tx = ready_tx.clone();
                            async move {
                                let _ = ready_tx.lock().take().unwrap().send(());
                                std::future::pending::<StatusCode>().await
                            }
                        }),
                    )
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(measure));
                let task = tokio::spawn(
                    app.oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    ),
                );
                ready_rx.await.unwrap();
                assert!(handle
                    .render()
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 1"));
                task.abort();
                let _ = task.await;
                let scrape = handle.render();
                assert!(scrape.lines().any(
                    |line| line == "vllm_router_requests_cancelled_total{stage=\"routing\"} 1"
                ));
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 0"));
            })
        });
    }

    #[test]
    fn disable_discards_preprocess_without_recording_stage_duration() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(|| async {
                            disable();
                            StatusCode::OK
                        }),
                    )
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(measure));
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let scrape = handle.render();
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_active_requests{model=\"unresolved\"} 0"));
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 0"));
                assert!(!scrape.contains("vllm_router_stage_duration_seconds"));
                assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
            })
        });
    }

    #[test]
    fn hidden_usage_from_producer_evidence_records_token_histograms() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(|| async {
                            stream(true);
                            let evidence = ProducerEvidence::current().unwrap();
                            evidence.hidden_usage((Some(11), Some(3)));
                            let mut response = (
                                [(header::CONTENT_TYPE, "text/event-stream")],
                                "data: {\"choices\":[{\"text\":\"hi\"}]}\n\ndata: [DONE]\n\n",
                            )
                                .into_response();
                            response.extensions_mut().insert(evidence);
                            response
                        }),
                    )
                    .layer(axum::middleware::from_fn(measure));
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let _ = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                let scrape = handle.render();
                assert!(scrape
                    .lines()
                    .any(|line| line
                        == "vllm_router_input_tokens_count{route=\"/v1/completions\"} 1"));
                assert!(scrape
                    .lines()
                    .any(|line| line
                        == "vllm_router_output_tokens_count{route=\"/v1/completions\"} 1"));
            })
        });
    }
}
