//! Bounded SSE hand-off for HTTP proxy responses.
use super::stream_output::OutputFrameProducer;
use crate::metrics::{RouterMetrics, UsageSample};
use futures_util::Stream;
use parking_lot::Mutex;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

/// Number of upstream body chunks the Router is willing to hold on behalf of a
/// client that is not reading.
///
/// The forwarding task hands bytes over one chunk at a time, so this queue is
/// the only Router-owned buffer on a streaming response. When it is unbounded
/// the task pulls from the worker as fast as the worker produces, no matter how
/// fast the client reads, and a stalled reader turns into unbounded memory.
///
/// This bounds the number of held chunks, not bytes: Router-owned memory on a
/// stalled stream is up to `SSE_FORWARD_QUEUE_CHUNKS * max_chunk_size` plus the
/// socket buffers, and nothing here caps how large a single upstream chunk can
/// be. Size it as a queue depth, not as an RSS ceiling.
pub(crate) const SSE_FORWARD_QUEUE_CHUNKS: usize = 8;

/// The forwarding outcome, shared by the producer and the response body.
///
/// The forwarder can be parked on a full queue when the worker's stream fails,
/// and it must not wait for a slot: the request is over, so its accounting has
/// to finish. Recording the failure in a slot that never blocks lets the
/// forwarder end immediately while the body still reports a truncated stream
/// rather than a clean end of body. The body reads the slot only once the queue
/// is drained, so the frames already handed over still reach the client first.
/// `fail()` must be followed by dropping `SseForward`: closing its sender wakes
/// the body, which does not have a separate waker for this slot.
struct SseForwardState {
    terminal: Mutex<Option<Result<UsageSample, String>>>,
    route: String,
    stop_recorded: AtomicBool,
}

impl SseForwardState {
    fn set_error(&self, message: String) {
        let mut slot = self.terminal.lock();
        if slot.is_none() {
            *slot = Some(Err(message));
        }
    }

    fn record_stop(&self, reason: &'static str) {
        if !self.stop_recorded.swap(true, Ordering::Relaxed) {
            RouterMetrics::record_sse_forward_stop(&self.route, reason);
        }
    }
}

/// Result of handing a frame to the downstream response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HandOff {
    Sent,
    ClientGone,
    StallTimeout,
}

/// Hand-off from a forwarding task to the body of a streaming response: data
/// goes through the bounded queue, the terminal error goes around it.
pub(crate) struct SseForward {
    tx: tokio::sync::mpsc::Sender<bytes::Bytes>,
    state: Arc<SseForwardState>,
    /// Maximum wait for capacity on each hand-off, independent of stream age.
    /// This does not replace the HTTP client's upstream request timeout.
    stall_timeout: Duration,
    worker: String,
    bytes_enqueued: AtomicU64,
}

impl SseForward {
    pub(crate) fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    pub(crate) async fn closed(&self) {
        self.tx.closed().await;
    }

    /// Waits for capacity for at most `stall_timeout`. Stop forwarding on either
    /// `ClientGone` or `StallTimeout`; only the latter produces a terminal error.
    pub(crate) async fn send(&self, chunk: bytes::Bytes) -> HandOff {
        let len = chunk.len();
        self.wait_for_capacity(async { self.tx.send(chunk).await.is_ok() }, len)
            .await
    }

    pub(crate) async fn send_with_output(
        &self,
        chunk: bytes::Bytes,
        output_frame: Option<&mut OutputFrameProducer>,
        has_output: bool,
    ) -> HandOff {
        match output_frame {
            Some(frame) => {
                let len = chunk.len();
                // Cancelling mid-reservation leaves the output marker unpublished.
                self.wait_for_capacity(frame.send_bounded(&self.tx, chunk, has_output), len)
                    .await
            }
            None => self.send(chunk).await,
        }
    }

    async fn wait_for_capacity(&self, send: impl Future<Output = bool>, len: usize) -> HandOff {
        tokio::select! {
            // Prefer a ready send (or receiver closure) when the timer and the
            // channel both become ready before the task is polled again.
            biased;
            sent = send => self.record_send(sent, len),
            _ = tokio::time::sleep(self.stall_timeout) => self.expire(),
        }
    }

    fn record_send(&self, sent: bool, len: usize) -> HandOff {
        if sent {
            self.bytes_enqueued.fetch_add(len as u64, Ordering::Relaxed);
            HandOff::Sent
        } else {
            self.state.record_stop("client_gone");
            HandOff::ClientGone
        }
    }

    /// Records the error without waiting for capacity. The caller must then
    /// return and drop this forwarder so the body wakes to read the error.
    pub(crate) fn fail(&self, message: String) {
        self.state.set_error(message);
    }

    /// Publish usage only when the response body drains the last queued frame.
    pub(crate) fn finish_with_usage(&self, usage: UsageSample) {
        self.state.terminal.lock().get_or_insert(Ok(usage));
    }

    fn expire(&self) -> HandOff {
        self.state.record_stop("stall_timeout");
        warn!(
            worker = %self.worker,
            route = %self.state.route,
            bytes_enqueued = self.bytes_enqueued.load(Ordering::Relaxed),
            stall_timeout_secs = self.stall_timeout.as_secs_f64(),
            "SSE forwarding stopped while waiting for downstream capacity",
        );
        self.fail("Stream error: downstream queue stalled past the hand-off timeout".to_string());
        HandOff::StallTimeout
    }
}

/// Body of a forwarded streaming response: every frame the worker produced,
/// then the error that ended it, if there was one.
pub(crate) struct SseForwardBody {
    rx: ReceiverStream<bytes::Bytes>,
    state: Arc<SseForwardState>,
    read_terminal: bool,
}

impl Stream for SseForwardBody {
    type Item = Result<bytes::Bytes, String>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.rx).poll_next(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(chunk))),
            // The queue is drained, which is the first moment the client can be
            // told the stream failed without losing frames it is owed.
            Poll::Ready(None) if !this.read_terminal => {
                this.read_terminal = true;
                let terminal = this.state.terminal.lock().take();
                match terminal {
                    Some(Err(error)) => Poll::Ready(Some(Err(error))),
                    Some(Ok(usage)) => {
                        usage.record();
                        Poll::Ready(None)
                    }
                    None => Poll::Ready(None),
                }
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for SseForwardBody {
    fn drop(&mut self) {
        let rx = self.rx.as_ref();
        // The HTTP server may drop a fully delivered body without polling EOF.
        if !self.read_terminal && (!rx.is_closed() || !rx.is_empty()) {
            self.state.record_stop("client_gone");
        }
    }
}

pub(crate) fn sse_forward_channel(
    stall_timeout: Duration,
    worker: &str,
    route: &str,
) -> (SseForward, SseForwardBody) {
    let (tx, rx) = tokio::sync::mpsc::channel(SSE_FORWARD_QUEUE_CHUNKS);
    let state = Arc::new(SseForwardState {
        terminal: Mutex::new(None),
        route: route.to_owned(),
        stop_recorded: AtomicBool::new(false),
    });
    (
        SseForward {
            tx,
            state: state.clone(),
            stall_timeout,
            worker: worker.to_owned(),
            bytes_enqueued: AtomicU64::new(0),
        },
        SseForwardBody {
            rx: ReceiverStream::new(rx),
            state,
            read_terminal: false,
        },
    )
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::backend::stream_output::output_frame_tracking;
    use axum::{body::Body, response::Response};
    use futures_util::StreamExt;

    /// A delayed upstream and a continuously reading client may outlive the
    /// per-hand-off budget. Only an individual wait for capacity may expire.
    #[tokio::test]
    async fn sse_forward_slow_reader_outlives_the_stall_budget() {
        let budget = Duration::from_millis(500);
        let (forward, mut body) = sse_forward_channel(budget, "worker", "/slow");
        let start = tokio::time::Instant::now();
        tokio::time::sleep(budget + Duration::from_millis(100)).await;
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"a")).await,
                HandOff::Sent
            );
        }
        let producer = async move {
            for _ in 0..24 {
                assert_eq!(
                    forward.send(bytes::Bytes::from_static(b"b")).await,
                    HandOff::Sent
                );
            }
        };
        let consumer = async move {
            let mut received = Vec::new();
            while let Some(chunk) = body.next().await {
                received.extend_from_slice(&chunk.expect("a reading client was timed out"));
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            received
        };
        let (_, received) = tokio::join!(producer, consumer);
        assert!(start.elapsed() > budget * 2);
        assert_eq!(
            received,
            [vec![b'a'; SSE_FORWARD_QUEUE_CHUNKS], vec![b'b'; 24]].concat()
        );
    }

    #[tokio::test]
    async fn sse_forward_distinguishes_disconnect_from_stall() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (forward, body) = sse_forward_channel(Duration::from_millis(50), "worker", "/stall");
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"a")).await,
                HandOff::Sent
            );
        }
        assert_eq!(
            forward.send(bytes::Bytes::from_static(b"b")).await,
            HandOff::StallTimeout
        );
        drop(forward);
        let frames: Vec<_> = body.collect().await;
        assert_eq!(frames.len(), SSE_FORWARD_QUEUE_CHUNKS + 1);
        assert!(frames[..SSE_FORWARD_QUEUE_CHUNKS].iter().all(Result::is_ok));
        assert!(frames
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .contains("hand-off timeout"));

        let (forward, body) = sse_forward_channel(Duration::from_secs(5), "worker", "/gone");
        drop(body);
        assert_eq!(
            forward.send(bytes::Bytes::from_static(b"a")).await,
            HandOff::ClientGone
        );
        assert!(forward.state.terminal.lock().is_none());
        let rendered = handle.render();
        assert!(rendered.contains(
            "vllm_router_sse_forward_stops_total{route=\"other\",reason=\"client_gone\"} 1\n"
        ));
        assert!(rendered.contains(
            "vllm_router_sse_forward_stops_total{route=\"other\",reason=\"stall_timeout\"} 1\n"
        ));
    }

    #[tokio::test]
    async fn sse_forward_timeout_does_not_publish_output_marker() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (forward, body) = sse_forward_channel(Duration::from_millis(50), "worker", "/output");
        for _ in 0..SSE_FORWARD_QUEUE_CHUNKS {
            assert_eq!(
                forward.send(bytes::Bytes::from_static(b"metadata")).await,
                HandOff::Sent
            );
        }
        let (mut producer, _consumer) = output_frame_tracking();
        assert_eq!(
            forward
                .send_with_output(
                    bytes::Bytes::from_static(b"output"),
                    Some(&mut producer),
                    true
                )
                .await,
            HandOff::StallTimeout
        );
        assert_eq!(producer.first_output_frame_index(), 0);
        // The queue is still full when the response is dropped after a stall.
        drop(Response::new(Body::from_stream(body)).into_body());
        let rendered = handle.render();
        assert!(rendered.contains("reason=\"stall_timeout\"} 1\n"));
        assert!(!rendered.contains("reason=\"client_gone\""));
    }
}
