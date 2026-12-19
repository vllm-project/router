//! Bounded relay from the task that reads an engine's streamed response to the
//! client's response body.
//!
//! The task reads the engine so it can see the stream's first output (and free
//! a peer-fetch slot) whatever the client's pace. An unbounded queue would let
//! it read a whole long response into router memory for a client that stopped
//! reading. The relay counts the bytes it holds; the task waits for room before
//! it reads the next chunk, so a stalled client stalls the engine's stream
//! again, as TCP would on a direct proxy.
//!
//! A client that stays connected but takes nothing would hold that wait, and
//! with it the request's worker load and peer-fetch slot, for as long as it
//! likes: the task does not poll the engine, so the engine's own timeout or
//! end of stream cannot release them. The wait for room therefore has a
//! deadline (`RELAY_STALL_TIMEOUT`); a client that takes nothing within it is
//! dropped, as a direct proxy's write timeout would.

use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::Notify;

use crate::backend::stream_output::FrameSink;

/// Bytes the relay holds for a client before the task stops reading.
pub(super) const RELAY_QUEUE_BYTES: usize = 64 * 1024;
/// Bytes the task may read ahead while it still waits for the first output
/// that frees a peer-fetch slot. Lifecycle events and heartbeats before the
/// first output are small; the cap bounds a stream that never shows one.
pub(super) const RELAY_LOOKAHEAD_BYTES: usize = 1024 * 1024;
/// How long the task waits for a full relay to make room before it gives up
/// on the client. Any chunk the client takes ends the wait, so a slow client
/// that keeps reading is never cut off.
pub(super) const RELAY_STALL_TIMEOUT: Duration = Duration::from_secs(60);

pub(super) type RelayItem = Result<Bytes, String>;

/// What the task got when it asked for the engine's next chunk.
pub(super) enum EngineRead<T> {
    Chunk(T),
    /// The engine's stream ended.
    End,
    /// The client's body is gone; the task stops without reading further.
    ClientGone,
    /// The client is connected but took nothing for `RELAY_STALL_TIMEOUT`
    /// while the relay was full; the task stops like it does for a gone client.
    Stalled,
}

struct Shared {
    /// Bytes sent and not yet taken by the body.
    queued: AtomicUsize,
    /// Signalled when the body takes a chunk or goes away.
    room: Notify,
}

pub(super) struct RelaySender {
    tx: UnboundedSender<RelayItem>,
    shared: Arc<Shared>,
}

pub(super) struct RelayBody {
    rx: UnboundedReceiver<RelayItem>,
    shared: Arc<Shared>,
}

pub(super) fn relay() -> (RelaySender, RelayBody) {
    let (tx, rx) = unbounded_channel();
    let shared = Arc::new(Shared {
        queued: AtomicUsize::new(0),
        room: Notify::new(),
    });
    (
        RelaySender {
            tx,
            shared: shared.clone(),
        },
        RelayBody { rx, shared },
    )
}

fn item_bytes(item: &RelayItem) -> usize {
    item.as_ref().map_or(0, Bytes::len)
}

impl RelaySender {
    /// Enqueue a chunk for the client. Never waits: the bound is applied by
    /// `wait_for_room` before the next engine read. False once the body is gone.
    pub(super) fn send(&self, item: RelayItem) -> bool {
        let size = item_bytes(&item);
        self.shared.queued.fetch_add(size, Ordering::AcqRel);
        if self.tx.send(item).is_err() {
            self.shared.queued.fetch_sub(size, Ordering::AcqRel);
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(super) fn queued_bytes(&self) -> usize {
        self.shared.queued.load(Ordering::Acquire)
    }

    /// Wait until the relay holds fewer than `limit` bytes, or the body is gone
    /// (the next `send` then fails and the task stops).
    pub(super) async fn wait_for_room(&self, limit: usize) {
        loop {
            // Register before checking, so a take between the check and the
            // await still wakes us.
            let notified = self.shared.room.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.shared.queued.load(Ordering::Acquire) < limit || self.tx.is_closed() {
                return;
            }
            notified.await;
        }
    }

    /// Wait for room under `limit`, then read the engine's next chunk. A client
    /// that goes away ends this at once, while the task waits for room or for
    /// the engine, so the task drops the engine's stream (closing its
    /// connection) as a direct proxy would, instead of after one more chunk.
    ///
    /// Only the wait for room has a deadline, `RELAY_STALL_TIMEOUT`: a slow
    /// engine is the engine's own timeout's business.
    pub(super) async fn read_next<S>(&self, stream: &mut S, limit: usize) -> EngineRead<S::Item>
    where
        S: futures_util::Stream + Unpin,
    {
        self.read_next_within(stream, limit, RELAY_STALL_TIMEOUT)
            .await
    }

    async fn read_next_within<S>(
        &self,
        stream: &mut S,
        limit: usize,
        stall: Duration,
    ) -> EngineRead<S::Item>
    where
        S: futures_util::Stream + Unpin,
    {
        use futures_util::StreamExt;

        tokio::select! {
            biased;
            _ = self.tx.closed() => EngineRead::ClientGone,
            item = async {
                if tokio::time::timeout(stall, self.wait_for_room(limit)).await.is_err() {
                    return None;
                }
                Some(stream.next().await)
            } => match item {
                Some(Some(item)) => EngineRead::Chunk(item),
                Some(None) => EngineRead::End,
                None => {
                    tracing::warn!(
                        queued_bytes = self.shared.queued.load(Ordering::Acquire),
                        stall_secs = stall.as_secs_f32(),
                        "client took no data while the relay was full; dropping the stream"
                    );
                    EngineRead::Stalled
                }
            },
        }
    }
}

impl FrameSink<Bytes, String> for RelaySender {
    fn push(&self, item: RelayItem) -> bool {
        self.send(item)
    }
}

impl futures_util::Stream for RelayBody {
    type Item = RelayItem;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<RelayItem>> {
        let polled = self.rx.poll_recv(cx);
        if let Poll::Ready(Some(item)) = &polled {
            self.shared
                .queued
                .fetch_sub(item_bytes(item), Ordering::AcqRel);
            self.shared.room.notify_waiters();
        }
        polled
    }
}

impl Drop for RelayBody {
    fn drop(&mut self) {
        // Close first, so a woken task sees the body gone rather than waiting
        // again for room that never comes.
        self.rx.close();
        self.shared.room.notify_waiters();
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use std::time::Duration;

    const CHUNK: usize = 1024;

    /// Read a fake engine stream of `total` chunks the way the relay tasks do,
    /// waiting for room under `limit` before each read.
    fn spawn_reader(
        tx: RelaySender,
        total: usize,
        limit: usize,
    ) -> (tokio::task::JoinHandle<()>, Arc<AtomicUsize>) {
        let read = Arc::new(AtomicUsize::new(0));
        let counter = read.clone();
        let task = tokio::spawn(async move {
            for _ in 0..total {
                tx.wait_for_room(limit).await;
                counter.fetch_add(1, Ordering::AcqRel);
                if !tx.send(Ok(Bytes::from(vec![b'x'; CHUNK]))) {
                    return;
                }
            }
        });
        (task, read)
    }

    async fn settle() {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    #[tokio::test]
    async fn a_stalled_client_stops_the_engine_read_at_the_queue_bound() {
        let (tx, body) = relay();
        let (task, read) = spawn_reader(tx, 1000, RELAY_QUEUE_BYTES);
        settle().await;
        // The client never reads: the task stops once 64 KiB are queued,
        // not after the whole 1000-chunk response.
        assert_eq!(read.load(Ordering::Acquire), RELAY_QUEUE_BYTES / CHUNK);
        assert!(!task.is_finished());
        drop(body);
        task.await.unwrap();
    }

    #[tokio::test]
    async fn lookahead_reads_past_the_queue_bound_up_to_its_cap() {
        let (tx, body) = relay();
        let (task, read) = spawn_reader(tx, 2000, RELAY_LOOKAHEAD_BYTES);
        settle().await;
        assert_eq!(read.load(Ordering::Acquire), RELAY_LOOKAHEAD_BYTES / CHUNK);
        drop(body);
        task.await.unwrap();
    }

    #[tokio::test]
    async fn the_client_taking_chunks_makes_room() {
        let (tx, mut body) = relay();
        let (task, read) = spawn_reader(tx, 1000, RELAY_QUEUE_BYTES);
        settle().await;
        let stalled_at = read.load(Ordering::Acquire);
        for _ in 0..8 {
            body.next().await.unwrap().unwrap();
        }
        settle().await;
        assert_eq!(read.load(Ordering::Acquire), stalled_at + 8);
        // A client that keeps reading gets the whole response.
        let mut taken = 8;
        while body.next().await.is_some() {
            taken += 1;
        }
        assert_eq!(taken, 1000);
        task.await.unwrap();
    }

    #[tokio::test]
    async fn a_dropped_body_releases_a_waiting_task() {
        let (tx, body) = relay();
        assert!(tx.send(Ok(Bytes::from(vec![b'x'; RELAY_QUEUE_BYTES]))));
        let waiter = tokio::spawn(async move {
            tx.wait_for_room(RELAY_QUEUE_BYTES).await;
            tx.send(Ok(Bytes::from_static(b"late")))
        });
        settle().await;
        assert!(!waiter.is_finished());
        drop(body);
        assert!(!waiter.await.unwrap());
    }

    #[tokio::test]
    async fn a_dropped_body_ends_a_read_waiting_on_the_engine() {
        let (tx, body) = relay();
        // The engine sends nothing (a long prefill): the task waits on it.
        let reader = tokio::spawn(async move {
            let mut engine = futures_util::stream::pending::<RelayItem>();
            tx.read_next(&mut engine, RELAY_QUEUE_BYTES).await
        });
        settle().await;
        assert!(!reader.is_finished());
        drop(body);
        let read = tokio::time::timeout(Duration::from_secs(1), reader)
            .await
            .expect("the read ends when the client goes away")
            .unwrap();
        assert!(matches!(read, EngineRead::ClientGone));
    }

    #[tokio::test]
    async fn a_dropped_body_ends_a_read_waiting_for_room() {
        let (tx, body) = relay();
        assert!(tx.send(Ok(Bytes::from(vec![b'x'; RELAY_QUEUE_BYTES]))));
        let reader = tokio::spawn(async move {
            let mut engine =
                futures_util::stream::iter([RelayItem::Ok(Bytes::from_static(b"next"))]);
            tx.read_next(&mut engine, RELAY_QUEUE_BYTES).await
        });
        settle().await;
        assert!(!reader.is_finished());
        drop(body);
        // The chunk the engine had ready is not read for a client that left.
        assert!(matches!(reader.await.unwrap(), EngineRead::ClientGone));
    }

    #[tokio::test]
    async fn read_next_passes_chunks_and_the_end_through() {
        let (tx, _body) = relay();
        let mut engine = futures_util::stream::iter([RelayItem::Ok(Bytes::from_static(b"a"))]);
        assert!(matches!(
            tx.read_next(&mut engine, RELAY_QUEUE_BYTES).await,
            EngineRead::Chunk(Ok(bytes)) if bytes == "a"
        ));
        assert!(matches!(
            tx.read_next(&mut engine, RELAY_QUEUE_BYTES).await,
            EngineRead::End
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_client_that_takes_nothing_ends_the_read_at_the_deadline() {
        let (tx, _body) = relay();
        assert!(tx.send(Ok(Bytes::from(vec![b'x'; RELAY_QUEUE_BYTES]))));
        // The engine has a chunk ready, but the relay is full and the client
        // stays connected without reading.
        let mut engine = futures_util::stream::iter([RelayItem::Ok(Bytes::from_static(b"next"))]);
        let stall = Duration::from_secs(30);
        {
            let read = tx.read_next_within(&mut engine, RELAY_QUEUE_BYTES, stall);
            tokio::pin!(read);
            tokio::time::sleep(stall - Duration::from_secs(1)).await;
            assert!(futures_util::poll!(read.as_mut()).is_pending());
            tokio::time::sleep(Duration::from_secs(2)).await;
            assert!(matches!(read.as_mut().await, EngineRead::Stalled));
        }
        // The chunk the engine had ready was not read.
        assert!(engine.next().await.is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_client_that_keeps_taking_chunks_is_not_cut_off() {
        let (tx, mut body) = relay();
        assert!(tx.send(Ok(Bytes::from(vec![b'x'; RELAY_QUEUE_BYTES]))));
        let stall = Duration::from_secs(30);
        let reader = tokio::spawn(async move {
            let mut engine =
                futures_util::stream::iter([RelayItem::Ok(Bytes::from_static(b"next"))]);
            tx.read_next_within(&mut engine, RELAY_QUEUE_BYTES, stall)
                .await
        });
        // Takes a chunk just inside the deadline: the wait ends with room.
        tokio::time::sleep(stall - Duration::from_secs(1)).await;
        assert!(body.next().await.is_some());
        assert!(matches!(reader.await.unwrap(), EngineRead::Chunk(Ok(_))));
    }

    #[tokio::test(start_paused = true)]
    async fn the_deadline_does_not_bound_a_slow_engine() {
        let (tx, _body) = relay();
        let mut engine = futures_util::stream::pending::<RelayItem>();
        let stall = Duration::from_secs(30);
        let read = tx.read_next_within(&mut engine, RELAY_QUEUE_BYTES, stall);
        tokio::pin!(read);
        // The relay has room, so the wait is over at once and only the engine
        // is slow: no deadline applies to it.
        tokio::time::sleep(stall * 10).await;
        assert!(futures_util::poll!(read.as_mut()).is_pending());
    }

    #[test]
    fn errors_count_no_bytes() {
        let (tx, _body) = relay();
        assert!(tx.send(Err("stream error".into())));
        assert_eq!(tx.queued_bytes(), 0);
    }
}
