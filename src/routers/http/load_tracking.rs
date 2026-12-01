//! Own a worker reservation until its response completes or is dropped.

use crate::core::Worker;
use crate::metrics::RouterMetrics;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

pub(super) struct RunningLoadGuard {
    pub worker: Arc<dyn Worker>,
}

impl RunningLoadGuard {
    /// Adopt a policy's reservation, or reserve here for a stateless policy.
    pub fn new(worker: Arc<dyn Worker>, already_reserved: bool) -> Self {
        if !already_reserved {
            worker.increment_load();
            RouterMetrics::set_running_requests(worker.url(), worker.load());
        }
        Self { worker }
    }
}

impl Drop for RunningLoadGuard {
    fn drop(&mut self) {
        self.worker.decrement_load();
        RouterMetrics::set_running_requests(self.worker.url(), self.worker.load());
    }
}

/// Release response-owned resources on EOF, read failure, or client disconnect.
pub(super) struct TrackedBodyStream<S, G> {
    pub inner: S,
    pub guard: Option<G>,
}

impl<S, G> Stream for TrackedBodyStream<S, G>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
    G: Unpin,
{
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.poll_next_unpin(cx) {
            Poll::Ready(Some(chunk)) => {
                if chunk.is_err() {
                    self.guard.take();
                }
                Poll::Ready(Some(chunk))
            }
            Poll::Ready(None) => {
                self.guard.take();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[tokio::test]
    async fn read_failure_releases_load_before_the_stream_is_dropped() {
        let worker = Arc::new(BasicWorker::new("http://worker".into(), WorkerType::Decode));
        let error = reqwest::Client::new()
            .get("invalid URL")
            .build()
            .unwrap_err();
        let mut stream = TrackedBodyStream {
            inner: futures_util::stream::iter([Err(error)]),
            guard: Some(RunningLoadGuard::new(worker.clone(), false)),
        };
        assert!(stream.next().await.unwrap().is_err());
        assert_eq!(worker.load(), 0);
        worker.increment_load();
        drop(stream);
        assert_eq!(worker.load(), 1); // Dropping the failed stream must not release twice.
    }
}
