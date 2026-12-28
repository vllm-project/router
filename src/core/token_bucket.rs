use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tracing::{debug, trace};

/// Token bucket for rate limiting
///
/// This implementation provides:
/// - Smooth rate limiting with configurable refill rate
/// - Burst capacity handling
/// - Fair queuing for waiting requests
#[derive(Clone)]
pub struct TokenBucket {
    inner: Arc<Mutex<TokenBucketInner>>,
    notify: Arc<Notify>,
    capacity: f64,
    refill_rate: f64, // tokens per second
}

struct TokenBucketInner {
    tokens: f64,
    last_refill: Instant,
}

impl TokenBucket {
    /// Create a new token bucket
    ///
    /// # Arguments
    /// * `capacity` - Maximum number of tokens (burst capacity)
    /// * `refill_rate` - Tokens added per second
    pub fn new(capacity: usize, refill_rate: usize) -> Self {
        let capacity = capacity as f64;
        let refill_rate = refill_rate as f64;

        // Ensure refill_rate is not zero to prevent division by zero
        let refill_rate = if refill_rate > 0.0 {
            refill_rate
        } else {
            1.0 // Default to 1 token per second if zero
        };

        Self {
            inner: Arc::new(Mutex::new(TokenBucketInner {
                tokens: capacity, // Start full
                last_refill: Instant::now(),
            })),
            notify: Arc::new(Notify::new()),
            capacity,
            refill_rate,
        }
    }

    /// Try to acquire tokens immediately
    #[allow(clippy::result_unit_err)]
    pub async fn try_acquire(&self, tokens: f64) -> Result<(), ()> {
        self.try_acquire_now(tokens)
    }

    // Queue selection and token acquisition must be atomic with respect to new arrivals.
    pub(crate) fn try_acquire_now(&self, tokens: f64) -> Result<(), ()> {
        let mut inner = self.inner.lock();

        // Refill tokens based on elapsed time
        let now = Instant::now();
        let elapsed = now.duration_since(inner.last_refill).as_secs_f64();
        let refill_amount = elapsed * self.refill_rate;

        inner.tokens = (inner.tokens + refill_amount).min(self.capacity);
        inner.last_refill = now;

        trace!(
            "Token bucket: {} tokens available, requesting {}",
            inner.tokens,
            tokens
        );

        if inner.tokens >= tokens {
            inner.tokens -= tokens;
            debug!(
                "Token bucket: acquired {} tokens, {} remaining",
                tokens, inner.tokens
            );
            Ok(())
        } else {
            Err(())
        }
    }

    /// Acquire tokens, waiting if necessary
    pub async fn acquire(&self, tokens: f64) -> Result<(), tokio::time::error::Elapsed> {
        // First try to acquire immediately
        if self.try_acquire(tokens).await.is_ok() {
            return Ok(());
        }

        // Calculate wait time
        let wait_time = {
            let inner = self.inner.lock();
            let tokens_needed = (tokens - inner.tokens).max(0.0);
            let wait_secs = (tokens_needed / self.refill_rate).max(0.0);
            Duration::from_secs_f64(wait_secs)
        };

        debug!(
            "Token bucket: waiting {:?} for {} tokens",
            wait_time, tokens
        );

        // Wait for tokens to be available
        tokio::time::timeout(wait_time, self.wait_for_tokens(tokens)).await?;

        Ok(())
    }

    /// Acquire tokens with custom timeout
    ///
    /// Waiting under contention uses the caller's budget, rather than an
    /// estimate of the time until the next refill.
    pub async fn acquire_timeout(
        &self,
        tokens: f64,
        timeout: Duration,
    ) -> Result<(), tokio::time::error::Elapsed> {
        tokio::time::timeout(timeout, self.wait_for_tokens(tokens)).await
    }

    async fn wait_for_tokens(&self, tokens: f64) {
        loop {
            if self.try_acquire(tokens).await.is_ok() {
                return;
            }

            self.wait_for_refill().await;
        }
    }

    pub(crate) async fn wait_for_refill(&self) {
        tokio::select! {
            _ = self.notify.notified() => {},
            _ = tokio::time::sleep(Duration::from_millis(10)) => {},
        }
    }

    /// Return tokens to the bucket (for cancelled requests)
    pub async fn return_tokens(&self, tokens: f64) {
        self.return_now(tokens);
    }

    pub(crate) fn return_now(&self, tokens: f64) {
        let mut inner = self.inner.lock();
        inner.tokens = (inner.tokens + tokens).min(self.capacity);
        self.notify.notify_waiters();
        debug!(
            "Token bucket: returned {} tokens, {} available",
            tokens, inner.tokens
        );
    }

    /// Seconds until `tokens` are expected to be available again.
    ///
    /// Derived from the current level and the refill rate, so it is a lower bound:
    /// a slot freed by a finishing request can make them available sooner. Returns
    /// 0.0 when they are available now.
    pub async fn seconds_until_available(&self, tokens: f64) -> f64 {
        let available = self.available_tokens().await;
        let deficit = (tokens - available).max(0.0);
        deficit / self.refill_rate
    }

    /// Get current available tokens (for monitoring)
    pub async fn available_tokens(&self) -> f64 {
        let mut inner = self.inner.lock();

        // Refill before checking
        let now = Instant::now();
        let elapsed = now.duration_since(inner.last_refill).as_secs_f64();
        let refill_amount = elapsed * self.refill_rate;

        inner.tokens = (inner.tokens + refill_amount).min(self.capacity);
        inner.last_refill = now;

        inner.tokens
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_token_bucket_basic() {
        let bucket = TokenBucket::new(10, 5); // 10 capacity, 5 per second

        // Should succeed - bucket starts full
        assert!(bucket.try_acquire(5.0).await.is_ok());
        assert!(bucket.try_acquire(5.0).await.is_ok());

        // Should fail - no tokens left
        assert!(bucket.try_acquire(1.0).await.is_err());

        // Wait for refill
        tokio::time::sleep(Duration::from_millis(300)).await;

        // Should have ~1.5 tokens now
        assert!(bucket.try_acquire(1.0).await.is_ok());
    }

    #[tokio::test]
    async fn test_token_bucket_refill() {
        let bucket = TokenBucket::new(10, 10); // 10 capacity, 10 per second

        // Use all tokens
        assert!(bucket.try_acquire(10.0).await.is_ok());

        // Wait for partial refill
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Should have ~5 tokens
        let available = bucket.available_tokens().await;
        assert!((4.0..=6.0).contains(&available));
    }

    #[tokio::test]
    async fn concurrent_waiters_can_use_the_full_explicit_budget() {
        let bucket = TokenBucket::new(1, 1);
        bucket.try_acquire(1.0).await.unwrap();
        let started = Instant::now();
        let budget = Duration::from_secs(4);
        let (first, second) = tokio::join!(
            bucket.acquire_timeout(1.0, budget),
            bucket.acquire_timeout(1.0, budget),
        );
        eprintln!(
            "elapsed={:?}; first={first:?}; second={second:?}",
            started.elapsed()
        );
        assert!(
            first.is_ok() && second.is_ok(),
            "both tokens refill within the four-second budget"
        );
    }

    #[tokio::test]
    async fn unavailable_tokens_still_obey_short_timeout() {
        let bucket = TokenBucket::new(1, 1);
        bucket.try_acquire(1.0).await.unwrap();
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            bucket.acquire_timeout(1.0, Duration::from_millis(30)),
        )
        .await
        .expect("the explicit timeout must finish without waiting for a refill");
        assert!(result.is_err());
        assert!(bucket.try_acquire(1.0).await.is_err());
    }

    #[tokio::test]
    async fn returned_tokens_wake_waiting_acquisition() {
        let bucket = TokenBucket::new(1, 1);
        bucket.try_acquire(1.0).await.unwrap();
        let (result, ()) = tokio::join!(
            bucket.acquire_timeout(1.0, Duration::from_millis(500)),
            async {
                tokio::time::sleep(Duration::from_millis(30)).await;
                bucket.return_tokens(1.0).await;
            },
        );
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn dropping_waiter_does_not_consume_future_tokens() {
        let bucket = TokenBucket::new(1, 1);
        bucket.try_acquire(1.0).await.unwrap();
        {
            let waiter = bucket.acquire_timeout(1.0, Duration::from_secs(4));
            tokio::pin!(waiter);
            tokio::select! {
                result = &mut waiter => panic!("acquisition finished before cancellation: {result:?}"),
                _ = tokio::time::sleep(Duration::from_millis(30)) => {},
            }
        }
        bucket.return_tokens(1.0).await;
        assert!(bucket.try_acquire(1.0).await.is_ok());
    }
}
