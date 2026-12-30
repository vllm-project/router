//! The response body owns cancellation. Occupancy remains with the regular
//! worker attempt or the P/D attempt that started the producer.

use axum::{
    body::{Body, BodyDataStream},
    response::Response,
};
use futures_util::Stream;
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use tokio::task::AbortHandle;

pub(super) struct ProducerStream {
    // Drop the reader before aborting so SSE can observe a client disconnect.
    inner: BodyDataStream,
    producer: AbortOnDrop,
}

struct AbortOnDrop(Option<AbortHandle>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

impl ProducerStream {
    pub(super) fn new(body: Body, abort: Option<AbortHandle>) -> Self {
        Self {
            inner: body.into_data_stream(),
            producer: AbortOnDrop(abort),
        }
    }
}

impl Stream for ProducerStream {
    type Item = Result<bytes::Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(item, Poll::Ready(None)) {
            self.producer.0.take();
        }
        item
    }
}

pub(super) fn own_grpc_producer(mut response: Response) -> Response {
    let Some(producer) = response
        .extensions_mut()
        .remove::<crate::backend::grpc::GrpcStreamTask>()
        .and_then(|task| task.take())
    else {
        return response;
    };
    let (parts, body) = response.into_parts();
    let stream = ProducerStream::new(body, Some(producer.abort_handle()));
    Response::from_parts(parts, Body::from_stream(stream))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::backend::grpc::GrpcStreamTask;
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn unread_body_cancels_a_silent_producer_without_a_worker_load() {
        let (tx, mut rx) = oneshot::channel::<()>();
        let producer = tokio::spawn(async move {
            std::future::pending::<()>().await;
            let _ = tx.send(());
        });
        let mut response = Response::new(Body::from("buffered"));
        response
            .extensions_mut()
            .insert(GrpcStreamTask::new(producer));
        let response = own_grpc_producer(response);
        assert!(response.extensions().get::<GrpcStreamTask>().is_none());
        assert!(matches!(
            rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        drop(response);
        assert!(tokio::time::timeout(std::time::Duration::from_secs(1), rx)
            .await
            .unwrap()
            .is_err());
    }

    #[tokio::test]
    async fn reading_to_eof_allows_producer_cleanup_to_finish() {
        let (tx, rx) = oneshot::channel();
        let producer = tokio::spawn(async move { rx.await.unwrap() });
        let stream = ProducerStream::new(Body::empty(), Some(producer.abort_handle()));
        axum::body::to_bytes(Body::from_stream(stream), 8)
            .await
            .unwrap();
        tx.send(42).unwrap();
        assert_eq!(producer.await.unwrap(), 42);
    }
}
