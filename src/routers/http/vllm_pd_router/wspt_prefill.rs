//! A single native gRPC P/D prefill queue. Placement happens when an eligible
//! rank has capacity. The selected rank keeps its original charge until P ends.
use super::PdEndpoint;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::watch;

#[derive(Debug)]
pub(super) struct WsptPrefill {
    pool: Arc<Pool>,
}

#[derive(Debug)]
struct Pool {
    threshold: u64,
    max_wait: Duration,
    state: Mutex<State>,
    changed: watch::Sender<()>,
}

#[derive(Debug, Default)]
struct State {
    active: HashMap<PdEndpoint, u128>,
    waiting: Vec<Entry>,
    next_id: u64,
}

#[derive(Debug)]
struct Entry {
    id: u64,
    arrived: Instant,
    cost_per_weight: f64,
    eligible: Vec<PdEndpoint>,
}

impl WsptPrefill {
    fn new(threshold: u64, max_wait: Duration) -> Self {
        Self {
            pool: Arc::new(Pool {
                threshold,
                max_wait,
                state: Mutex::default(),
                changed: watch::channel(()).0,
            }),
        }
    }

    pub(super) fn from_env() -> Result<Option<Self>, String> {
        const OPTION: &str = "VLLM_ROUTER_PD_WSPT_PREFILL_TOKENS";
        let threshold = match std::env::var(OPTION) {
            Err(std::env::VarError::NotPresent) => 0,
            Err(err) => return Err(format!("{OPTION}: {err}")),
            Ok(value) => value
                .parse::<u64>()
                .map_err(|err| format!("{OPTION}: {err}"))?,
        };
        if threshold == 0 {
            return Ok(None);
        }
        const AGE: &str = "VLLM_ROUTER_PD_WSPT_MAX_WAIT_SECONDS";
        let max_wait = match std::env::var(AGE) {
            Err(std::env::VarError::NotPresent) => 0,
            Err(err) => return Err(format!("{AGE}: {err}")),
            Ok(value) => value
                .parse::<u64>()
                .map_err(|err| format!("{AGE}: {err}"))?,
        };
        Ok(Some(Self::new(threshold, Duration::from_secs(max_wait))))
    }

    pub(super) async fn dispatch<T>(
        &self,
        eligible: Vec<PdEndpoint>,
        cost: u64,
        weight: f64,
        origin: Option<Instant>,
        select: impl FnOnce() -> Option<(T, PdEndpoint, u64)>,
    ) -> Option<(T, Lease)> {
        if eligible.is_empty() {
            return None;
        }
        let mut changes = self.pool.changed.subscribe();
        let mut ticket = {
            let mut state = self.pool.state.lock();
            let id = state.next_id;
            state.next_id += 1;
            state.waiting.push(Entry {
                id,
                arrived: origin.unwrap_or_else(Instant::now),
                cost_per_weight: cost.max(1) as f64 / weight,
                eligible,
            });
            Ticket {
                pool: self.pool.clone(),
                id,
                waiting: true,
            }
        };
        let started = Instant::now();
        let mut select = Some(select);
        let mut queued = false;
        let mut aged_dispatch = false;
        loop {
            let dispatch = {
                let mut state = self.pool.state.lock();
                let now = Instant::now();
                let aged = |entry: &Entry| {
                    !self.pool.max_wait.is_zero()
                        && now.duration_since(entry.arrived) >= self.pool.max_wait
                };
                let winner = state
                    .waiting
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.eligible.iter().any(|rank| {
                            state.active.get(rank).copied().unwrap_or(0)
                                <= u128::from(self.pool.threshold)
                        })
                    })
                    .min_by(|(_, a), (_, b)| match (aged(a), aged(b)) {
                        (true, true) => a.arrived.cmp(&b.arrived).then(a.id.cmp(&b.id)),
                        (true, false) => std::cmp::Ordering::Less,
                        (false, true) => std::cmp::Ordering::Greater,
                        (false, false) => a
                            .cost_per_weight
                            .total_cmp(&b.cost_per_weight)
                            .then(a.id.cmp(&b.id)),
                    });
                let own_index = winner.and_then(|(index, e)| (e.id == ticket.id).then_some(index));
                own_index.map(|index| {
                    aged_dispatch = aged(&state.waiting[index]);
                    state.waiting.swap_remove(index);
                    ticket.waiting = false;
                    // No await between the readiness check, native pair selection and booking.
                    // The native selector still enforces model, pair and health eligibility.
                    select.take().expect("single dispatch")().map(|(value, rank, tokens)| {
                        if tokens != 0 {
                            *state.active.entry(rank.clone()).or_default() += u128::from(tokens);
                        }
                        (
                            value,
                            Lease {
                                pool: self.pool.clone(),
                                rank,
                                tokens,
                            },
                        )
                    })
                })
            };
            if let Some(result) = dispatch {
                self.pool.changed.send_replace(());
                metrics::histogram!("vllm_router_pd_wspt_prefill_wait_seconds")
                    .record(started.elapsed().as_secs_f64());
                metrics::counter!("vllm_router_pd_wspt_prefill_dispatch_total",
                    "policy" => if !queued { "direct" } else if aged_dispatch { "oldest" } else { "wspt" }).increment(1);
                return result;
            }
            queued = true;
            changes.changed().await.expect("queue owns sender");
        }
    }
}

struct Ticket {
    pool: Arc<Pool>,
    id: u64,
    waiting: bool,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.waiting {
            self.pool.state.lock().waiting.retain(|e| e.id != self.id);
            self.pool.changed.send_replace(());
        }
    }
}

#[derive(Debug)]
pub(super) struct Lease {
    pool: Arc<Pool>,
    rank: PdEndpoint,
    tokens: u64,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock();
        if self.tokens != 0 {
            let balance = state
                .active
                .get_mut(&self.rank)
                .expect("booked prefill rank");
            *balance -= u128::from(self.tokens);
            if *balance == 0 {
                state.active.remove(&self.rank);
            }
        }
        drop(state);
        self.pool.changed.send_replace(());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::task::JoinHandle;
    use tokio::time::{timeout, Duration};

    fn rank(i: usize) -> PdEndpoint {
        PdEndpoint {
            http_url: "grpc://test".into(),
            dp_rank: Some(i),
        }
    }

    async fn held(pool: &WsptPrefill, rank: PdEndpoint) -> Lease {
        pool.dispatch(vec![rank.clone()], 20, 1., None, || Some(((), rank, 20)))
            .await
            .unwrap()
            .1
    }

    async fn enqueue(
        pool: &Arc<WsptPrefill>,
        eligible: Vec<PdEndpoint>,
        cost: u64,
        weight: f64,
        selected: PdEndpoint,
        origin: Option<Instant>,
        calls: &Arc<AtomicUsize>,
    ) -> JoinHandle<Lease> {
        let copied = pool.clone();
        let calls = calls.clone();
        let count = pool.pool.state.lock().waiting.len();
        let task = tokio::spawn(async move {
            copied
                .dispatch(eligible, cost, weight, origin, || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Some(((), selected, 20))
                })
                .await
                .unwrap()
                .1
        });
        timeout(Duration::from_secs(2), async {
            while pool.pool.state.lock().waiting.len() == count {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        task
    }

    #[tokio::test]
    async fn pool_selects_only_at_dispatch_and_releases_cancelled_waiters() {
        let pool = Arc::new(WsptPrefill::new(16, Duration::ZERO));
        let (a, b) = (rank(0), rank(1));
        let hold_a = held(&pool, a.clone()).await;
        let hold_b = held(&pool, b.clone()).await;
        let calls = Arc::new(AtomicUsize::new(0));
        let only_a = enqueue(&pool, vec![a.clone()], 1, 1., a.clone(), None, &calls).await;
        let ordinary = enqueue(
            &pool,
            vec![a.clone(), b.clone()],
            9,
            1.,
            b.clone(),
            None,
            &calls,
        )
        .await;
        let favored = enqueue(
            &pool,
            vec![a.clone(), b.clone()],
            14,
            2.,
            b.clone(),
            None,
            &calls,
        )
        .await;
        let cancelled = enqueue(&pool, vec![b.clone()], 1, 1., b.clone(), None, &calls).await;
        cancelled.abort();
        assert!(cancelled.await.unwrap_err().is_cancelled());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        drop(hold_b);
        let first = timeout(Duration::from_secs(2), favored)
            .await
            .unwrap()
            .unwrap();
        assert!(!ordinary.is_finished() && !only_a.is_finished());
        drop(first);
        drop(
            timeout(Duration::from_secs(2), ordinary)
                .await
                .unwrap()
                .unwrap(),
        );
        drop(hold_a);
        drop(
            timeout(Duration::from_secs(2), only_a)
                .await
                .unwrap()
                .unwrap(),
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(pool.pool.state.lock().active.is_empty());
    }

    #[tokio::test]
    async fn aged_eligible_long_request_gets_next_pool_slot() {
        let pool = Arc::new(WsptPrefill::new(16, Duration::from_secs(30)));
        let a = rank(0);
        let hold = held(&pool, a.clone()).await;
        let calls = Arc::new(AtomicUsize::new(0));
        let long = enqueue(&pool, vec![a.clone()], 10000, 1., a.clone(), None, &calls).await;
        pool.pool.state.lock().waiting[0].arrived = Instant::now() - Duration::from_secs(31);
        let short = enqueue(&pool, vec![a.clone()], 1, 1., a, None, &calls).await;
        drop(hold);
        let dispatched = timeout(Duration::from_secs(2), long)
            .await
            .unwrap()
            .unwrap();
        assert!(!short.is_finished());
        drop(dispatched);
        drop(
            timeout(Duration::from_secs(2), short)
                .await
                .unwrap()
                .unwrap(),
        );
    }

    #[tokio::test]
    async fn aged_pool_waiters_keep_request_arrival_order_after_decode() {
        let age = Duration::from_secs(30);
        let pool = Arc::new(WsptPrefill::new(16, age));
        let a = rank(0);
        let hold = held(&pool, a.clone()).await;
        let calls = Arc::new(AtomicUsize::new(0));
        let younger = Instant::now() - age;
        let short = enqueue(
            &pool,
            vec![a.clone()],
            1,
            1.,
            a.clone(),
            Some(younger),
            &calls,
        )
        .await;
        let old = enqueue(
            &pool,
            vec![a.clone()],
            50_000,
            1.,
            a,
            Some(younger - age),
            &calls,
        )
        .await;
        drop(hold);
        let first = timeout(Duration::from_secs(2), old).await.unwrap().unwrap();
        assert!(!short.is_finished());
        drop(first);
        drop(
            timeout(Duration::from_secs(2), short)
                .await
                .unwrap()
                .unwrap(),
        );
    }

    #[tokio::test]
    async fn failed_selection_and_zero_work_leave_pool_usable() {
        let pool = WsptPrefill::new(16, Duration::ZERO);
        let a = rank(0);
        assert!(pool
            .dispatch::<()>(vec![a.clone()], 1, 1., None, || None)
            .await
            .is_none());
        let free = pool
            .dispatch(vec![a.clone()], 0, 1., None, || Some(((), a.clone(), 0)))
            .await
            .unwrap()
            .1;
        let busy = held(&pool, a.clone()).await;
        drop(free);
        drop(busy);
        assert!(pool.pool.state.lock().active.is_empty());
    }
}
