//! Observe an abandoned HTTP request once, across retries and both P/D legs.
use crate::{config::types::RoutingMode, core::ConnectionMode, middleware, server::AppState};
use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use std::{
    cell::Cell,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Queued,
    Routing,
    Prefill,
    Decode,
    Streaming,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Routing => "routing",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Streaming => "streaming",
        }
    }
}

struct RequestGuard {
    phase: Cell<Option<Phase>>,
    producer_error: Cell<Option<Arc<AtomicBool>>>,
}

tokio::task_local! {
    static ACTIVE: RequestGuard;
}

pub(super) fn phase(next: Phase) {
    let _ = ACTIVE.try_with(|state| state.phase.set(Some(next)));
}

pub(super) fn retrying() {
    // A producer for the previous response can still fail during backoff.
    let _ = ACTIVE.try_with(|state| {
        state.producer_error.take();
        state.phase.set(Some(Phase::Routing));
    });
}

pub(super) fn complete() {
    let _ = ACTIVE.try_with(|state| state.phase.set(None));
}

pub(crate) async fn queue<T>(wait: impl Future<Output = T>) -> T {
    let Ok(Some(previous)) = ACTIVE.try_with(|state| state.phase.get()) else {
        return wait.await;
    };
    phase(Phase::Queued);
    let result = wait.await;
    phase(previous);
    result
}

// The HTTP producer can see an upstream error before the downstream body
// has finished draining its channel. Keep this signal local to that stream.
pub(super) fn producer_error() -> Option<Arc<AtomicBool>> {
    ACTIVE
        .try_with(|state| {
            let failed = Arc::new(AtomicBool::new(false));
            state.producer_error.set(Some(failed.clone()));
            failed
        })
        .ok()
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        if self
            .producer_error
            .take()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return;
        }
        if let Some(stage) = self.phase.take() {
            metrics::counter!("vllm_router_requests_cancelled_total", "stage" => stage.label())
                .increment(1);
        }
    }
}

pub(crate) async fn limit(state: State<Arc<AppState>>, request: Request, next: Next) -> Response {
    let context = &state.0.context;
    let config = &context.router_config;
    let registry = &context.worker_registry;
    let eligible = request.method() == http::Method::POST
        && matches!(
            request.uri().path(),
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/messages"
                | "/v1/responses"
                | "/generate"
                | "/inference/v1/generate"
        )
        && (!matches!(config.mode, RoutingMode::OpenAI { .. })
            || request.uri().path() == "/v1/chat/completions");
    if !eligible {
        return middleware::concurrency_limit_middleware(state, request, next).await;
    }
    // Workers can change during admission. A gRPC-only pool starts untracked
    // but HTTP dispatch can still set the phase when a worker is selected.
    let http = registry.get_by_connection(&ConnectionMode::Grpc).is_empty()
        || !registry.get_by_connection(&ConnectionMode::Http).is_empty();
    let response = middleware::concurrency_limit_middleware(state, request, next);
    track(http.then_some(Phase::Routing), response).await
}

async fn track(initial: Option<Phase>, run: impl Future<Output = Response>) -> Response {
    let guard = RequestGuard {
        phase: Cell::new(initial),
        producer_error: Cell::new(None),
    };
    ACTIVE
        .scope(guard, async move {
            let response = run.await;
            let tracking = ACTIVE.with(|state| {
                let last = state.phase.take()?;
                if !response.status().is_success() || response.body().is_end_stream() {
                    return None;
                }
                let headers = response.headers();
                let streaming = headers
                    .get(http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.split(';').next())
                    .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"));
                let phase = if streaming { Phase::Streaming } else { last };
                let remaining = if headers.contains_key(http::header::TRANSFER_ENCODING) {
                    None
                } else {
                    headers
                        .get(http::header::CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok()?.parse().ok())
                };
                Some((
                    RequestGuard {
                        phase: Cell::new(Some(phase)),
                        producer_error: Cell::new(state.producer_error.take()),
                    },
                    remaining,
                ))
            });
            match tracking {
                Some((guard, remaining)) => response.map(|body| {
                    Body::new(TrackedBody {
                        body,
                        guard,
                        remaining,
                    })
                }),
                None => response,
            }
        })
        .await
}

struct TrackedBody {
    body: Body,
    guard: RequestGuard,
    remaining: Option<u64>,
}

impl HttpBody for TrackedBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        match &frame {
            Poll::Ready(Some(Ok(f))) => {
                if let (Some(n), Some(data)) = (self.remaining, f.data_ref()) {
                    self.remaining = n.checked_sub(data.len() as u64);
                }
            }
            Poll::Ready(None | Some(Err(_))) => self.guard.phase.set(None),
            Poll::Pending => {}
        }
        frame
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

impl Drop for TrackedBody {
    fn drop(&mut self) {
        // Hyper may finish a fixed-length response without polling for EOF.
        if self.body.is_end_stream() || self.remaining == Some(0) {
            self.guard.phase.set(None);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use futures_util::{stream, FutureExt, StreamExt};
    use http_body_util::BodyExt;
    use std::future::pending;

    #[tokio::test]
    async fn failed_producer_from_a_previous_attempt_does_not_hide_a_disconnect() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let request = track(Some(Phase::Routing), async {
            complete();
            let old = producer_error().unwrap();
            retrying();
            old.store(true, Ordering::Release);
            pending().await
        });
        assert!(request.now_or_never().is_none());
        assert!(recorder
            .handle()
            .render()
            .contains("vllm_router_requests_cancelled_total{stage=\"routing\"} 1"));
    }

    #[tokio::test]
    async fn cancelled_futures_are_counted_once_in_the_last_stage() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        for stage in [Phase::Queued, Phase::Routing, Phase::Prefill, Phase::Decode] {
            let f = track(Some(Phase::Routing), async move {
                phase(Phase::Routing);
                phase(stage);
                pending().await
            });
            assert!(f.now_or_never().is_none());
            let expected = format!(
                "vllm_router_requests_cancelled_total{{stage=\"{}\"}} 1",
                stage.label()
            );
            assert!(recorder
                .handle()
                .render()
                .lines()
                .any(|line| line == expected));
        }
        let response = track(Some(Phase::Routing), async {
            Response::builder()
                .header("content-type", "text/event-stream; charset=utf-8")
                .body(Body::from_stream(stream::pending::<
                    Result<bytes::Bytes, std::io::Error>,
                >()))
                .unwrap()
        })
        .await;
        drop(response);
        assert!(recorder
            .handle()
            .render()
            .contains("stage=\"streaming\"} 1"));
    }

    #[tokio::test]
    async fn completion_or_upstream_failure_disarms_the_guard() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let stream = || {
            Body::from_stream(
                stream::once(async { Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"data")) })
                    .chain(stream::pending()),
            )
        };
        let mut body = track(Some(Phase::Routing), async {
            Response::builder()
                .header("content-length", 4)
                .body(stream())
                .unwrap()
        })
        .await
        .into_body();
        assert_eq!(
            body.frame()
                .await
                .unwrap()
                .unwrap()
                .data_ref()
                .unwrap()
                .len(),
            4
        );
        drop(body);
        drop(
            track(Some(Phase::Routing), async {
                Response::builder().status(400).body(stream()).unwrap()
            })
            .await,
        );
        drop(
            track(Some(Phase::Routing), async {
                let (forward, body) = crate::backend::sse::sse_forward_channel(
                    std::time::Duration::from_secs(5),
                    "worker",
                    "/v1/completions",
                    producer_error(),
                );
                forward.fail("upstream stream failed".into());
                Response::new(Body::from_stream(body))
            })
            .await,
        );
        let f = track(Some(Phase::Routing), async {
            phase(Phase::Decode);
            complete();
            pending().await
        });
        assert!(f.now_or_never().is_none());
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_requests_cancelled_total"));
    }
}
