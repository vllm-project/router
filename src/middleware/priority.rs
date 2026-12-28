//! Opt-in ordering of callers waiting for the HTTP admission token bucket.
//! Requests keep ownership of their bodies and tickets, including on cancellation.

use super::{too_many_requests, EmbeddingWait, TokenBucket};
use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use parking_lot::Mutex;
use std::{collections::BTreeMap, num::NonZeroU8, sync::Arc, time::Duration};
use tokio::{sync::Notify, time::Instant};

const HEADER: &str = "x-router-priority";
type Key = (u8, u64);

#[derive(Default)]
struct Waiting {
    sequence: u64,
    tickets: BTreeMap<Key, Arc<Notify>>,
}

pub(crate) struct PriorityQueue {
    levels: NonZeroU8,
    capacity: usize,
    timeout: Duration,
    bucket: Arc<TokenBucket>,
    waiting: Mutex<Waiting>,
}

impl Waiting {
    fn is_head(&self, key: Key) -> bool {
        self.tickets
            .first_key_value()
            .is_some_and(|(k, _)| *k == key)
    }
}

struct Ticket<'a> {
    queue: &'a PriorityQueue,
    key: Key,
    ready: Arc<Notify>,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut waiting = self.queue.waiting.lock();
        let was_head = waiting.is_head(self.key);
        waiting.tickets.remove(&self.key);
        if was_head {
            if let Some((_, next)) = waiting.tickets.first_key_value() {
                next.notify_one();
            }
        }
    }
}

// The permit is held through the downstream handler, like the original limiter.
// A dropped handler must also return it.
struct Permit<'a>(&'a TokenBucket);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.return_now(1.0);
    }
}

impl PriorityQueue {
    pub(crate) fn new(
        levels: NonZeroU8,
        capacity: usize,
        timeout: Duration,
        bucket: Arc<TokenBucket>,
    ) -> Self {
        Self {
            levels,
            capacity,
            timeout,
            bucket,
            waiting: Mutex::default(),
        }
    }

    fn take_class(&self, headers: &mut HeaderMap) -> Option<u8> {
        if headers.get_all(HEADER).iter().nth(1).is_some() {
            return None;
        }
        let Some(value) = headers.remove(HEADER) else {
            return Some(self.levels.get() - 1);
        };
        // Only canonical P0, P1, ... are valid. In particular, do not interpret
        // a typo, a signed number or a joined list as the most urgent class.
        let digits = value.to_str().ok()?.strip_prefix('P')?;
        if digits.starts_with('0') && digits.len() > 1
            || !digits.as_bytes().first()?.is_ascii_digit()
        {
            return None;
        }
        digits
            .parse::<u8>()
            .ok()
            .filter(|&level| level < self.levels.get())
    }

    async fn acquire(&self, class: u8, embedding: bool) -> Result<Permit<'_>, StatusCode> {
        let start = Instant::now();
        let ticket = {
            let mut waiting = self.waiting.lock();
            // No bypass: even a fresh token belongs to the first eligible waiter.
            if waiting.tickets.is_empty() && self.bucket.try_acquire_now(1.0).is_ok() {
                return Ok(Permit(&self.bucket));
            }
            if waiting.tickets.len() >= self.capacity {
                return Err(StatusCode::TOO_MANY_REQUESTS);
            }
            let key = (class, waiting.sequence);
            waiting.sequence += 1;
            let ready = Arc::new(Notify::new());
            waiting.tickets.insert(key, ready.clone());
            Ticket {
                queue: self,
                key,
                ready,
            }
        };
        let _embedding = embedding.then(EmbeddingWait::new);
        loop {
            let at_head = {
                let waiting = self.waiting.lock();
                if start.elapsed() >= self.timeout {
                    return Err(StatusCode::REQUEST_TIMEOUT);
                }
                let first = waiting.is_head(ticket.key);
                if first && self.bucket.try_acquire_now(1.0).is_ok() {
                    return Ok(Permit(&self.bucket));
                }
                first
            };
            // Only the head watches token refills. Dropping a ticket wakes its
            // successor even on HTTP disconnect. Notify retains an early wake.
            tokio::select! {
                _ = ticket.ready.notified() => {},
                _ = self.bucket.wait_for_refill(), if at_head => {},
                _ = tokio::time::sleep(self.timeout.saturating_sub(start.elapsed())) =>
                    return Err(StatusCode::REQUEST_TIMEOUT),
            }
        }
    }
}

pub(crate) async fn limit(
    State(queue): State<Arc<PriorityQueue>>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(class) = queue.take_class(request.headers_mut()) else {
        return (StatusCode::BAD_REQUEST, "Invalid X-Router-Priority").into_response();
    };
    let embedding = request.uri().path().contains("/v1/embeddings");
    let _permit = match queue.acquire(class, embedding).await {
        Ok(permit) => permit,
        Err(StatusCode::TOO_MANY_REQUESTS) => return too_many_requests(&queue.bucket).await,
        Err(status) => return status.into_response(),
    };
    next.run(request).await
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use axum::{body::Body, middleware::from_fn_with_state, routing::post, Router};
    use futures::poll;
    use tower::ServiceExt;

    fn queue(capacity: usize) -> Arc<PriorityQueue> {
        Arc::new(PriorityQueue::new(
            NonZeroU8::new(5).unwrap(),
            capacity,
            Duration::from_secs(2),
            Arc::new(TokenBucket::new(1, 1)),
        ))
    }

    #[test]
    fn only_missing_headers_get_the_default_class() {
        let q = queue(1);
        let mut h = HeaderMap::new();
        assert_eq!(q.take_class(&mut h), Some(4));
        for value in [
            "", "0", "P", "p0", "P-1", "P+0", "P00", "P5", "P256", "P0,P2",
        ] {
            h.insert(HEADER, value.parse().unwrap());
            assert_eq!(q.take_class(&mut h), None, "{value}");
        }
        h.insert(HEADER, "P4".parse().unwrap());
        assert_eq!(q.take_class(&mut h), Some(4));
        assert!(!h.contains_key(HEADER));
        h.append(HEADER, "P1".parse().unwrap());
        h.append(HEADER, "P0".parse().unwrap());
        assert_eq!(q.take_class(&mut h), None);
    }

    #[tokio::test]
    async fn ordered_admission_preserves_fifo_and_does_not_bypass_waiters() {
        let q = queue(4);
        let busy = q.acquire(0, false).await.unwrap();
        let mut low = Box::pin(q.acquire(4, false));
        let mut first = Box::pin(q.acquire(1, false));
        let mut second = Box::pin(q.acquire(1, false));
        assert!(poll!(&mut low).is_pending());
        assert!(poll!(&mut first).is_pending());
        assert!(poll!(&mut second).is_pending());
        drop(busy);
        // Poll in the opposite order, including an arrival while a token is free.
        let mut last = Box::pin(q.acquire(1, false));
        assert!(poll!(&mut last).is_pending());
        assert!(poll!(&mut low).is_pending());
        assert!(poll!(&mut second).is_pending());
        for mut request in [first, second, last, low] {
            assert!(matches!(poll!(&mut request), std::task::Poll::Ready(Ok(_))));
        }
        assert!(q.waiting.lock().tickets.is_empty());
        assert_eq!(q.bucket.available_tokens().await, 1.0);
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_head_wakes_successor_and_waits_have_individual_deadlines() {
        let q = queue(2);
        let busy = q.acquire(0, false).await.unwrap();
        let mut head = Box::pin(q.acquire(0, false));
        let mut next = Box::pin(q.acquire(1, false));
        assert!(poll!(&mut head).is_pending());
        assert!(poll!(&mut next).is_pending());
        drop(head);
        drop(busy);
        let permit = tokio::time::timeout(Duration::from_millis(50), next)
            .await
            .unwrap()
            .unwrap();
        let mut background = Box::pin(q.acquire(4, true));
        assert!(poll!(&mut background).is_pending());
        tokio::time::advance(Duration::from_secs(1)).await;
        let mut later = Box::pin(q.acquire(2, false));
        assert!(poll!(&mut later).is_pending());
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(matches!(background.await, Err(StatusCode::REQUEST_TIMEOUT)));
        assert_eq!(q.waiting.lock().tickets.len(), 1);
        drop(permit);
        drop(later.await.unwrap());
        assert!(q.waiting.lock().tickets.is_empty());
    }

    #[tokio::test]
    async fn http_admission_consumes_the_header_bounds_waiters_and_releases_on_disconnect() {
        let q = queue(1);
        let app = Router::new()
            .route(
                "/v1/completions",
                post(|headers: HeaderMap| async move {
                    assert!(!headers.contains_key(HEADER));
                    if headers.contains_key("hold") {
                        std::future::pending::<()>().await;
                    }
                    StatusCode::OK
                }),
            )
            .layer(from_fn_with_state(q.clone(), limit));
        let call = |class: &str, hold: bool| {
            let mut req = Request::post("/v1/completions").header(HEADER, class);
            if hold {
                req = req.header("hold", "1");
            }
            Box::pin(app.clone().oneshot(req.body(Body::empty()).unwrap()))
        };
        let mut busy = call("P4", true);
        assert!(poll!(&mut busy).is_pending());
        let mut waiting = call("P2", false);
        assert!(poll!(&mut waiting).is_pending());
        assert_eq!(
            call("P5", false).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
        let full = call("P0", false).await.unwrap();
        assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(full.headers().contains_key("retry-after"));
        drop(waiting);
        let mut admitted = call("P0", false);
        assert!(poll!(&mut admitted).is_pending());
        drop(busy);
        assert_eq!(admitted.await.unwrap().status(), StatusCode::OK);
        assert_eq!(q.bucket.available_tokens().await, 1.0);
    }
}
