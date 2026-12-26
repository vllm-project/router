//! Per-rank execution permits. A waiter owns its cancellation ticket. Dropping
//! the ticket after a handoff but before polling it returns the permit too.
use crate::program_core::ScheduleError;
use parking_lot::Mutex;
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Cost(u64, u64, u64);

impl Cost {
    pub(super) fn new(missing: Option<u64>, context: Option<u64>, chunk: u32) -> Self {
        let Some(tokens) = missing else {
            return Self(u64::MAX, u64::MAX, u64::MAX);
        };
        if chunk == 0 {
            Self(tokens, 0, tokens)
        } else {
            Self(
                tokens.div_ceil(chunk.into()),
                context.unwrap_or(u64::MAX),
                tokens,
            )
        }
    }
}

#[derive(Debug)]
struct Waiting {
    ticket: u64,
    cost: Cost,
    since: Instant,
    ready: oneshot::Sender<()>,
}

#[derive(Debug, Default)]
struct State {
    used: usize,
    next: u64,
    waiting: Vec<Waiting>,
}

impl State {
    fn next_index(&self, age: Duration, now: Instant) -> Option<(usize, &'static str)> {
        if age.is_zero() {
            return (!self.waiting.is_empty()).then_some((0, "fifo"));
        }
        self.waiting
            .iter()
            .enumerate()
            .map(|(i, waiter)| {
                // Aged requests sort before all priced work, oldest first.
                let cost =
                    (now.saturating_duration_since(waiter.since) < age).then_some(waiter.cost);
                (cost, waiter.since, i)
            })
            .min()
            .map(|(cost, _, i)| (i, if cost.is_some() { "cost" } else { "age" }))
    }
}

#[derive(Debug)]
struct Gate {
    age: Duration,
    state: Mutex<State>,
}

#[derive(Debug)]
pub(super) struct Permit {
    gate: Arc<Gate>,
    ticket: Option<u64>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock();
        if let Some(ticket) = self.ticket {
            if let Some(index) = state.waiting.iter().position(|w| w.ticket == ticket) {
                state.waiting.remove(index);
                return;
            }
        }
        // If the receiver has already closed, its guard will take this same
        // lock and relay the grant. Never grant two slots for one release.
        if let Some((i, order)) = state.next_index(self.gate.age, Instant::now()) {
            let waiter = state.waiting.remove(i);
            drop(state);
            if waiter.ready.send(()).is_ok() {
                metrics::counter!("vllm_router_pd_decode_gate_grants_total", "order" => order)
                    .increment(1);
            }
        } else {
            state.used -= 1;
        }
    }
}

/// A bare endpoint and its explicit rank zero share live permits across re-registration.
pub(super) fn gate_key(target: &str) -> String {
    let (base, rank) = super::dp_utils::extract_dp_rank(target).unwrap_or((target, 0));
    let base = crate::core::worker_registry::pd_base_url(base);
    if rank == 0 {
        base
    } else {
        format!("{base}@{rank}")
    }
}

#[derive(Debug)]
pub(super) struct RequestGates {
    limit: usize,
    age: Duration,
    targets: Mutex<HashMap<String, Weak<Gate>>>,
}

impl RequestGates {
    pub(super) fn new(limit: usize, max_wait_seconds: u32) -> Self {
        Self {
            limit,
            age: Duration::from_secs(max_wait_seconds.into()),
            targets: Mutex::default(),
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.limit != 0
    }
    pub(super) async fn acquire(
        &self,
        target: &str,
        cost: Cost,
        origin: Option<Instant>,
        remaining: Duration,
    ) -> Result<Permit, ScheduleError> {
        if remaining.is_zero() {
            return Err(ScheduleError::QueueTimeout);
        }
        let started = tokio::time::Instant::now();
        let target = gate_key(target);
        let gate = {
            let mut targets = self.targets.lock();
            if let Some(gate) = targets.get(&target).and_then(Weak::upgrade) {
                gate
            } else {
                targets.retain(|_, gate| gate.strong_count() != 0);
                let gate = Arc::new(Gate {
                    age: self.age,
                    state: Mutex::default(),
                });
                targets.insert(target, Arc::downgrade(&gate));
                gate
            }
        };
        let (ticket, receiver) = {
            let mut state = gate.state.lock();
            if state.used < self.limit {
                state.used += 1;
                drop(state);
                return Ok(Permit { gate, ticket: None });
            }
            let ticket = state.next;
            state.next = state.next.wrapping_add(1);
            let (ready, receiver) = oneshot::channel();
            state.waiting.push(Waiting {
                ticket,
                cost,
                since: origin.unwrap_or_else(Instant::now),
                ready,
            });
            (ticket, receiver)
        };
        let mut permit = Permit {
            gate,
            ticket: Some(ticket),
        };
        tokio::time::timeout(remaining, receiver)
            .await
            .map_err(|_| ScheduleError::QueueTimeout)?
            .map_err(|_| ScheduleError::NoTargets)?;
        // A grant and a timer can be ready on the same poll. A late grant
        // must be relayed by the ticket, never dispatched after the deadline.
        if started.elapsed() >= remaining {
            return Err(ScheduleError::QueueTimeout);
        }
        permit.ticket = None;
        Ok(permit)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use futures_util::poll;
    const WAIT: Duration = Duration::from_secs(5);
    fn cost(missing: u64, context: u64) -> Cost {
        Cost::new(Some(missing), Some(context), 8192)
    }
    #[tokio::test]
    async fn replacing_a_bare_endpoint_keeps_its_live_rank_zero_permit() {
        let gates = RequestGates::new(1, 0);
        let acquire = |target| gates.acquire(target, cost(1, 1), None, WAIT);
        let held = acquire("http://decode:80/").await.unwrap();
        let mut replacement = Box::pin(acquire("http://decode@0"));
        assert!(poll!(&mut replacement).is_pending());
        let _other_rank = acquire("http://decode@1").await.unwrap();
        drop(held);
        replacement.await.unwrap();
    }

    #[tokio::test]
    async fn rank_limits_cancel_before_and_after_handoff() {
        let gates = RequestGates::new(1, 0);
        let acquire = |target| gates.acquire(target, cost(1, 1), None, WAIT);
        let first = acquire("D0").await.unwrap();
        let mut cancelled = Box::pin(acquire("D0"));
        let mut granted = Box::pin(acquire("D0"));
        let mut next = Box::pin(acquire("D0"));
        for w in [&mut cancelled, &mut granted, &mut next] {
            assert!(poll!(w).is_pending())
        }
        let other = acquire("D1").await.unwrap();
        drop(cancelled);
        drop(first);
        assert!(poll!(&mut next).is_pending());
        drop(granted);
        let last = next.await.unwrap();
        assert!(poll!(Box::pin(acquire("D0"))).is_pending());
        assert!(poll!(Box::pin(acquire("D1"))).is_pending());
        drop((last, other));
        drop(acquire("D0").await.unwrap());
    }

    #[tokio::test]
    async fn fifo_priority_and_long_wait_protection_are_distinct() {
        for (age, old, second_wins) in [(0, false, false), (30, false, true), (30, true, false)] {
            let gates = RequestGates::new(1, age);
            let first = gates.acquire("D", cost(1, 1), None, WAIT).await.unwrap();
            let since = old.then(|| Instant::now() - Duration::from_secs(31));
            let mut a = Box::pin(gates.acquire("D", cost(8193, 9000), since, WAIT));
            let mut b = Box::pin(gates.acquire("D", cost(8192, 100_000), None, WAIT));
            assert!(poll!(&mut a).is_pending());
            assert!(poll!(&mut b).is_pending());
            drop(first);
            let (winner, loser) = if second_wins { (b, a) } else { (a, b) };
            assert!(poll!(winner).is_ready());
            drop(loser.await.unwrap());
        }
        assert!(cost(8000, 9000) < cost(1, 10_000));
        assert!(cost(1, 100) < cost(2, 100));
        assert!(cost(8192, 100_000) < cost(8193, 9000));
    }

    #[test]
    fn decode_order_matches_agentx_replay_at_chunk_and_age_boundaries() {
        let start = Instant::now();
        let age = Duration::from_secs(45);
        let examples = [
            (1000, 120_000),
            (6000, 12_000),
            (8192, 12_000),
            (8193, 9000),
        ];
        for a in examples {
            for b in examples {
                let mut queue = State::default();
                for (ticket, (missing, context)) in [(0, a), (1, b)] {
                    queue.waiting.push(Waiting {
                        ticket,
                        cost: cost(missing, context),
                        since: start + Duration::from_secs(ticket),
                        ready: oneshot::channel().0,
                    });
                }
                // build-24670 compares context within a band, then actual work.
                let key =
                    |(missing, context): (u64, u64)| (missing.div_ceil(8192), context, missing);
                let early = start + age - Duration::from_millis(1);
                assert_eq!(
                    queue.next_index(age, early),
                    Some((usize::from(key(b) < key(a)), "cost"))
                );
                assert_eq!(queue.next_index(age, start + age), Some((0, "age")));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn expired_grant_is_relayed_even_if_both_futures_are_ready() {
        let gates = RequestGates::new(1, 0);
        let acquire = || gates.acquire("D", cost(1, 1), None, WAIT);
        let first = acquire().await.unwrap();
        let mut late = Box::pin(acquire());
        assert!(poll!(&mut late).is_pending());
        tokio::time::advance(WAIT).await;
        let mut next = Box::pin(acquire());
        assert!(poll!(&mut next).is_pending());
        drop(first);
        assert!(matches!(late.await, Err(ScheduleError::QueueTimeout)));
        drop(next.await.unwrap());
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_removes_waiter_without_granting_an_extra_slot() {
        let gates = RequestGates::new(1, 10);
        let acquire = || gates.acquire("D", cost(1, 1), None, WAIT);
        let first = acquire().await.unwrap();
        assert!(matches!(acquire().await, Err(ScheduleError::QueueTimeout)));
        assert!(poll!(Box::pin(acquire())).is_pending());
        drop(first);
        drop(acquire().await.unwrap());
    }
}
