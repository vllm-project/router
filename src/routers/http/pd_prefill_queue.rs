//! A bounded number of outstanding P dispatches, with optional aged shortest-work ordering.
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};

/// The last field preserves shortest-work order when both earlier fields tie.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WorkPriority {
    prefill: u64,
    context: u64,
    missing: u64,
}

impl WorkPriority {
    pub(super) fn new(missing: Option<u64>, context: Option<usize>, chunk: u32) -> Self {
        if chunk == 0 {
            let missing = missing.unwrap_or(u64::MAX);
            return Self { prefill: missing, context: 0, missing };
        }
        let Some(missing) = missing else {
            return Self { prefill: u64::MAX, context: u64::MAX, missing: u64::MAX };
        };
        Self {
            prefill: missing.div_ceil(u64::from(chunk)),
            context: context.map_or(u64::MAX, |n| n as u64),
            missing,
        }
    }
}

#[derive(Debug)]
struct Waiting {
    arrived: Instant,
    priority: WorkPriority,
    answer: oneshot::Sender<OwnedSemaphorePermit>,
}

#[derive(Debug, Default)]
struct Queue {
    waiting: Vec<Waiting>,
    serving: bool,
}

#[derive(Debug)]
pub(super) struct PrefillGate {
    pub(super) seats: Arc<Semaphore>,
    queue: Mutex<Queue>,
    dispatch_metric: &'static str,
}

impl PrefillGate {
    pub(super) fn new(capacity: usize) -> Self {
        Self::with_counter(capacity, "vllm_router_pd_prefill_queue_dispatch_total")
    }

    pub(super) fn for_decode(capacity: usize) -> Self {
        Self::with_counter(capacity, "vllm_router_pd_decode_queue_dispatch_total")
    }

    fn with_counter(capacity: usize, dispatch_metric: &'static str) -> Self {
        Self {
            dispatch_metric,
            seats: Arc::new(Semaphore::new(capacity)),
            queue: Mutex::new(Queue::default()),
        }
    }

    pub(super) async fn acquire(
        self: Arc<Self>,
        new_tokens: Option<u64>,
        max_wait: Duration,
        origin: Option<Instant>,
    ) -> Result<OwnedSemaphorePermit, oneshot::error::RecvError> {
        self.acquire_priority(WorkPriority::new(new_tokens, None, 0), max_wait, origin).await
    }

    pub(super) async fn acquire_priority(
        self: Arc<Self>,
        priority: WorkPriority,
        max_wait: Duration,
        origin: Option<Instant>,
    ) -> Result<OwnedSemaphorePermit, oneshot::error::RecvError> {
        let receiver = {
            let mut queue = self.queue.lock();
            if !queue.serving {
                if let Ok(permit) = self.seats.clone().try_acquire_owned() {
                    return Ok(permit);
                }
            }
            let (answer, receiver) = oneshot::channel();
            queue.waiting.retain(|w| !w.answer.is_closed());
            queue.waiting.push(Waiting { arrived: origin.unwrap_or_else(Instant::now), priority, answer });
            if !queue.serving {
                queue.serving = true;
                tokio::spawn(self.clone().serve(max_wait));
            }
            receiver
        };
        receiver.await
    }

    async fn serve(self: Arc<Self>, max_wait: Duration) {
        loop {
            let permit = match self.seats.clone().acquire_owned().await {
                Ok(permit) => permit,
                Err(_) => {
                    let mut queue = self.queue.lock();
                    queue.waiting.clear();
                    queue.serving = false;
                    return;
                }
            };
            let mut queue = self.queue.lock();
            queue.waiting.retain(|w| !w.answer.is_closed());
            // Previous D admission can change the order in which requests reach P.
            // Pick the oldest actual arrival; insertion order still breaks ties.
            if let Some((oldest, first)) = queue.waiting.iter().enumerate().min_by_key(|(_, w)| w.arrived) {
                let aged = first.arrived.elapsed() >= max_wait;
                let index = if aged {
                    oldest
                } else {
                    queue.waiting.iter().enumerate()
                        .min_by_key(|(_, w)| w.priority)
                        .map(|(index, _)| index).unwrap_or(0)
                };
                let selected = queue.waiting.remove(index);
                if selected.answer.send(permit).is_ok() {
                    metrics::counter!(self.dispatch_metric,
                        "policy" => if aged { "oldest" } else { "shortest" }).increment(1);
                }
            }
            if queue.waiting.is_empty() {
                queue.serving = false;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn pending(gate: &Arc<PrefillGate>, size: u64, age: Duration, origin: Option<Instant>) ->
        tokio::task::JoinHandle<Result<OwnedSemaphorePermit, oneshot::error::RecvError>> {
        let expected = gate.queue.lock().waiting.len() + 1;
        let task = tokio::spawn(gate.clone().acquire(Some(size), age, origin));
        tokio::time::timeout(Duration::from_secs(2), async {
            while gate.queue.lock().waiting.len() < expected {
                tokio::task::yield_now().await;
            }
        }).await.unwrap();
        task
    }

    #[tokio::test]
    async fn short_turn_can_pass_long_turn_and_cancelled_waiter() {
        let gate = Arc::new(PrefillGate::new(1));
        let age = Duration::from_secs(60);
        let held = gate.clone().acquire(None, age, None).await.unwrap();
        let long = pending(&gate, 50000, age, None).await;
        let short = pending(&gate, 16, age, None).await;
        let cancelled = pending(&gate, 1, age, None).await;
        cancelled.abort();
        let _ = cancelled.await;
        drop(held);
        let first = tokio::time::timeout(Duration::from_secs(2), short).await.unwrap().unwrap().unwrap();
        assert!(!long.is_finished());
        drop(first);
        drop(long.await.unwrap().unwrap());
        assert_eq!(gate.seats.available_permits(), 1);
    }

    #[tokio::test]
    async fn past_d_wait_counts_when_a_long_turn_reaches_p_after_a_short_turn() {
        let gate = Arc::new(PrefillGate::new(1));
        let age = Duration::from_secs(30);
        let held = gate.clone().acquire(None, age, None).await.unwrap();
        let young = pending(&gate, 1, age, None).await;
        let old = pending(&gate, 50_000, age, Some(Instant::now()-age)).await;
        drop(held);
        let first = tokio::time::timeout(Duration::from_secs(2), old).await.unwrap().unwrap().unwrap();
        assert!(!young.is_finished());
        drop(first);
        drop(young.await.unwrap().unwrap());
    }

    #[test]
    fn decode_context_breaks_ties_only_in_the_same_prefill_band() {
        let rank = |missing, context| WorkPriority::new(Some(missing), Some(context), 8192);
        assert!(rank(4000, 16000) < rank(1, 512000));
        assert!(rank(8192, 512000) < rank(8193, 16000));
        assert!(rank(0, 512000) < rank(1, 100));
        assert!(rank(10, 8000) < rank(20, 8000));
        assert!(rank(1, 20) < WorkPriority::new(Some(1), None, 8192));
        assert!(rank(u64::MAX, 100) < WorkPriority::new(None, Some(0), 8192));
        assert!(WorkPriority::new(Some(1), Some(512000), 0)
            < WorkPriority::new(Some(2), Some(1), 0));
        assert_eq!(WorkPriority::new(None, None, 0), WorkPriority::new(Some(u64::MAX), None, 0));
    }

    #[tokio::test]
    async fn oldest_expired_turn_goes_first() {
        let gate = Arc::new(PrefillGate::new(1));
        let age = Duration::from_secs(30);
        let held = gate.clone().acquire(None, age, None).await.unwrap();
        let long = pending(&gate, 50000, age, None).await;
        gate.queue.lock().waiting[0].arrived = Instant::now() - age;
        let short = pending(&gate, 1, age, None).await;
        drop(held);
        let first = tokio::time::timeout(Duration::from_secs(2), long).await.unwrap().unwrap().unwrap();
        assert!(!short.is_finished());
        drop(first);
        drop(short.await.unwrap().unwrap());
    }
}
