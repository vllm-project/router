//! Request metrics scoped to one HTTP inference request, outside retry and P/D attempts.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use metrics::{gauge, Gauge};
use parking_lot::Mutex;

use crate::{
    config::types::RoutingMode,
    core::{ConnectionMode, Worker},
    server::AppContext,
};

fn start_gauge(model: &str) -> (String, Gauge) {
    let gauge = gauge!("vllm_router_active_requests", "model" => model.to_owned());
    gauge.increment(1);
    (model.to_owned(), gauge)
}

struct RequestState {
    model: Option<(String, Gauge)>,
}

impl RequestState {
    fn active(&self) -> bool {
        self.model.is_some()
    }

    fn release(&mut self) {
        if let Some((_, gauge)) = self.model.take() {
            gauge.decrement(1);
        }
    }
}

tokio::task_local! {
    static REQUEST: Arc<Mutex<RequestState>>;
}

fn with_request(f: impl FnOnce(&mut RequestState)) {
    let _ = REQUEST.try_with(|request| f(&mut request.lock()));
}

pub(super) fn worker(worker: &dyn Worker) {
    if worker.connection_mode() == ConnectionMode::Grpc {
        return disable();
    }
    with_request(|state| {
        let name = worker.model_id();
        if state.model.as_ref().is_some_and(|(model, _)| model == name) {
            return;
        }
        state.release();
        state.model = Some(start_gauge(name));
    });
}

pub(super) fn disable() {
    with_request(RequestState::release);
}

pub(crate) async fn middleware(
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

    // The pool can change while admission is pending. Keep the request scope
    // for gRPC-only pools, but wait for HTTP selection to start the gauge.
    let registry = &context.worker_registry;
    let count_on_entry = registry.get_by_connection(&ConnectionMode::Grpc).is_empty()
        || !registry.get_by_connection(&ConnectionMode::Http).is_empty();
    track_request(request, next, count_on_entry).await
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

async fn track_request(request: Request, next: Next, count_on_entry: bool) -> Response {
    let model = count_on_entry.then(|| start_gauge("unresolved"));
    let state = Arc::new(Mutex::new(RequestState { model }));
    let guard = RequestGuard(state.clone());
    let response = REQUEST.scope(state.clone(), next.run(request)).await;
    if !state.lock().active() || response.body().is_end_stream() {
        return response;
    }
    response.map(|body| {
        Body::new(MeasuredBody {
            body,
            guard: Some(guard),
        })
    })
}

struct RequestGuard(Arc<Mutex<RequestState>>);

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.lock().release();
    }
}

struct MeasuredBody {
    body: Body,
    guard: Option<RequestGuard>,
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
            if frame.as_ref().is_none_or(Result::is_err) || this.body.is_end_stream() {
                this.guard.take();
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

    async fn measure(request: Request, next: Next) -> Response {
        track_request(request, next, true).await
    }

    fn local_recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder()
    }

    #[tokio::test]
    async fn http_retry_reactivates_after_grpc_selection() {
        use crate::core::{BasicWorker, WorkerType};

        let recorder = local_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let app = Router::new()
            .route(
                "/v1/completions",
                post(|| async {
                    let grpc = BasicWorker::new("grpc://first".into(), WorkerType::Regular);
                    let http = BasicWorker::new("http://retry".into(), WorkerType::Regular);
                    worker(&grpc);
                    REQUEST.with(|state| assert!(!state.lock().active()));
                    worker(&http);
                    REQUEST.with(|state| assert!(state.lock().active()));
                    StatusCode::OK
                }),
            )
            .layer(axum::middleware::from_fn(measure));
        let request = Request::post("/v1/completions")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.oneshot(request).await.unwrap().status(), StatusCode::OK);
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
                }
            })
        });
    }
}
