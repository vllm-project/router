//! Execution starts with one selected worker. A receipt and response share
//! one release fence, including producer completion, cancellation and EOF.
//! This module never selects a fallback worker or creates a Program binding.
use super::Router;
use crate::backend::stream_output::OutputFrameConsumer;
use crate::core::{Worker, WorkerRegistry, WorkerType};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::policies::{
    regular::SelectedWorker, HistoryObservation, KvRequestSlot, LoadBalancingPolicy,
};
use crate::routers::http::producer_stream::ProducerStream;
use crate::routers::http::response_usage::observe_unavailable;
use axum::{body::Body, http::StatusCode, response::Response};
use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

pub(super) struct WorkerAttempt {
    pub worker: Arc<dyn Worker>,
    pub load: RequestLoadGuard,
    pub decision_trace: Option<KvDecisionTrace>,
    pub history: Option<HistoryObservation>,
}

pub(super) fn dispatch_span(trace: Option<&KvDecisionTrace>) -> tracing::Span {
    trace.map_or_else(tracing::Span::none, |trace| {
        trace.dispatch_span(KvDecisionStage::Regular)
    })
}

impl WorkerAttempt {
    pub(super) fn start(
        selection: SelectedWorker,
        policy: &dyn LoadBalancingPolicy,
        program: bool,
    ) -> Self {
        let SelectedWorker {
            worker,
            kv_receipt,
            history,
        } = selection;
        let (kv_receipt, decision_trace) = kv_receipt
            .map(|(receipt, prediction, trace)| ((receipt, prediction), trace))
            .unzip();
        let load = RequestLoadGuard::from_selection(
            worker.clone(),
            kv_receipt,
            program || policy.tracks_request_load(),
        );
        Self {
            worker,
            load,
            decision_trace,
            history,
        }
    }
}

impl Router {
    pub(super) fn worker_outcome(&self, worker: Arc<dyn Worker>) -> WorkerOutcome {
        WorkerOutcome {
            times_opened: worker.circuit_breaker().times_opened(),
            worker,
            registry: self.worker_registry.clone(),
        }
    }
}

/// Reports one attempt to the worker's circuit breaker. Consumed on use, so an
/// attempt is counted once.
pub(super) struct WorkerOutcome {
    worker: Arc<dyn Worker>,
    registry: Arc<WorkerRegistry>,
    /// How often the circuit had opened when the attempt was sent.
    times_opened: u64,
}

impl WorkerOutcome {
    /// A client error leaves a healthy worker available.
    pub(super) fn record_status(self, status: StatusCode) {
        self.record(status.is_success() || status.is_client_error());
    }

    /// Only transitions invalidate the cached membership used for Program
    /// admission.
    pub(super) fn record(self, success: bool) {
        let was_available = self.worker.is_available();
        self.worker.record_outcome_from(self.times_opened, success);
        if was_available != self.worker.is_available() {
            self.registry.notify_worker_state_change();
        }
    }
}

/// Reports the outcome of a 2xx response when its body ends. A success resets
/// the breaker's failure count, so recording one at the headers would hide a
/// worker that breaks every body. This wraps the bytes read from the worker, so
/// the only error a client can cause is the request timeout, which keeps running
/// while a slow client holds up the reads.
pub(super) struct OutcomeStream<S> {
    body: S,
    outcome: Option<WorkerOutcome>,
    /// Time spent waiting for the worker to send more.
    worker_wait: Duration,
    /// Time spent waiting to be asked for the first or next chunk.
    client_wait: Duration,
    last_poll: Instant,
    waiting_for_client: bool,
}

impl<S> OutcomeStream<S> {
    pub(super) fn new(body: S, outcome: Option<WorkerOutcome>) -> Self {
        Self {
            body,
            outcome,
            worker_wait: Duration::ZERO,
            client_wait: Duration::ZERO,
            last_poll: Instant::now(),
            waiting_for_client: true,
        }
    }
}

impl<S, T> futures_util::Stream for OutcomeStream<S>
where
    S: futures_util::Stream<Item = reqwest::Result<T>> + Unpin,
{
    type Item = reqwest::Result<T>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let waited = self.last_poll.elapsed();
        if self.waiting_for_client {
            self.client_wait += waited;
        } else {
            self.worker_wait += waited;
        }
        let item = Pin::new(&mut self.body).poll_next(cx);
        self.last_poll = Instant::now();
        self.waiting_for_client = item.is_ready();
        let success = match &item {
            Poll::Ready(None) => true,
            // A timeout is the worker's fault only if it used up more of the time.
            Poll::Ready(Some(Err(error))) => {
                error.is_timeout() && self.client_wait >= self.worker_wait
            }
            _ => return item,
        };
        if let Some(outcome) = self.outcome.take() {
            outcome.record(success);
        }
        item
    }
}

impl<S> Drop for OutcomeStream<S> {
    /// The body was dropped before it ended: the client left or stalled. That is
    /// not a worker failure, and clients may close right after `[DONE]`.
    fn drop(&mut self) {
        if let Some(outcome) = self.outcome.take() {
            outcome.record(true);
        }
    }
}

struct LoadTrackedBody {
    inner: ProducerStream,
    load: RequestLoadGuard,
    /// gRPC and Completion streams report the frame containing model output.
    /// Other HTTP streams retain their first-frame behavior.
    output_frame: Option<OutputFrameConsumer>,
}

struct RequestLoadState {
    worker: Option<Arc<dyn Worker>>,
    kv_slot: Option<KvRequestSlot>,
    kv_attempt: Option<Arc<KvRouteAttempt>>,
    released: AtomicBool,
}

/// Owns an admitted attempt across dispatch and response consumption. Any
/// cancellation or completion releases the shared counters exactly once.
#[derive(Clone)]
pub(super) struct RequestLoadGuard {
    state: Option<Arc<RequestLoadState>>,
}

impl RequestLoadGuard {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn new(worker: Option<Arc<dyn Worker>>, kv_slot: Option<KvRequestSlot>) -> Self {
        Self::with_attempt(worker, kv_slot, None)
    }

    fn with_attempt(
        worker: Option<Arc<dyn Worker>>,
        kv_slot: Option<KvRequestSlot>,
        kv_attempt: Option<Arc<KvRouteAttempt>>,
    ) -> Self {
        if let Some(load) = worker.as_ref().and_then(|w| w.load_state()) {
            load.track_running_requests();
        }
        Self {
            state: Some(Arc::new(RequestLoadState {
                worker,
                kv_slot,
                kv_attempt,
                released: AtomicBool::new(false),
            })),
        }
    }

    pub(super) fn from_selection(
        worker: Arc<dyn Worker>,
        receipt: Option<(
            crate::policies::KvSelectionReceipt,
            Option<crate::kv_index::KvRoutePrediction>,
        )>,
        tracked: bool,
    ) -> Self {
        if !tracked && receipt.is_none() {
            return Self { state: None };
        }
        // KV selection already acquired a worker load and possibly a token
        // slot. Adopt both before the next await, never charge them twice.
        if receipt.is_none() {
            worker.increment_load();
        }
        let (kv_slot, kv_attempt) = match receipt {
            Some((receipt, prediction)) => {
                let attempt = KvRouteAttempt::for_http(prediction, worker.url());
                (receipt.slot, attempt)
            }
            None => (None, None),
        };
        Self::with_attempt(Some(worker), kv_slot, kv_attempt)
    }

    pub(super) fn tracks_worker(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.worker.is_some())
    }

    pub(super) fn kv_attempt(&self) -> Option<Arc<KvRouteAttempt>> {
        self.state.as_ref()?.kv_attempt.clone()
    }

    pub(super) fn response_observation(
        &self,
        status: StatusCode,
        sent_to: &str,
        program_target: Option<&str>,
    ) -> Option<Arc<KvRouteAttempt>> {
        let state = self.state.as_ref()?;
        let attempt = state.kv_attempt.clone()?;
        let unattributed = program_target.is_some_and(|bound| {
            bound != sent_to
                || !state.worker.as_ref().is_some_and(|worker| {
                    worker.url() == sent_to && worker.worker_type() == WorkerType::Regular
                })
        });
        if unattributed {
            observe_unavailable(&attempt, status, UnavailableReason::PdUsageNotComparable);
            None
        } else {
            Some(attempt)
        }
    }

    pub(super) fn kv_slot(&self) -> Option<&KvRequestSlot> {
        self.state.as_ref()?.kv_slot.as_ref()
    }

    pub(super) fn begin_decode(&self) {
        if let Some(slot) = self.kv_slot() {
            slot.begin_decode();
        }
    }

    pub(super) fn release(&self) {
        let Some(state) = &self.state else { return };
        if state.released.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(slot) = &state.kv_slot {
            slot.release();
        }
        if let Some(worker) = &state.worker {
            worker.decrement_load();
        }
    }
}

impl Drop for RequestLoadGuard {
    fn drop(&mut self) {
        self.release();
    }
}

impl futures_util::Stream for LoadTrackedBody {
    type Item = Result<bytes::Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(&item, Poll::Ready(Some(Ok(_)))) {
            let output_started = self
                .output_frame
                .as_mut()
                .is_none_or(OutputFrameConsumer::on_frame);
            if output_started {
                self.load.begin_decode();
            }
        }
        if matches!(item, Poll::Ready(None)) {
            self.load.release();
        }
        item
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(super) fn hold_load_until_body_done(
    response: Response,
    worker: Arc<dyn Worker>,
    kv_slot: Option<KvRequestSlot>,
) -> Response {
    hold_request_load_until_body_done(response, RequestLoadGuard::new(Some(worker), kv_slot))
}

/// Keeps `load` until the body ends or is dropped. A dropped body also aborts
/// the gRPC producer, which cancels the RPC instead of waiting for its next output.
pub(super) fn hold_request_load_until_body_done(
    mut response: Response,
    load: RequestLoadGuard,
) -> Response {
    let task = response
        .extensions_mut()
        .remove::<crate::backend::grpc::GrpcStreamTask>();
    let output_frame = task.as_ref().and_then(|task| task.output_frame());
    let producer = task.and_then(|task| task.take());
    hold_request_load_with_output_frame(response, load, producer, output_frame)
}

pub(super) fn hold_request_load_with_output_frame(
    response: Response,
    load: RequestLoadGuard,
    producer: Option<tokio::task::JoinHandle<()>>,
    output_frame: Option<OutputFrameConsumer>,
) -> Response {
    let producer_abort = producer.as_ref().map(tokio::task::JoinHandle::abort_handle);
    if let Some(producer) = producer {
        let producer_load = load.clone();
        tokio::spawn(async move {
            let _ = producer.await;
            producer_load.release();
        });
    }
    hold_forwarded_stream(response, load, producer_abort, output_frame)
}

/// Install the cancellation fence without spawning a second task when
/// the forwarding producer already owns a shared load guard.
pub(super) fn hold_forwarded_stream(
    response: Response,
    load: RequestLoadGuard,
    producer_abort: Option<tokio::task::AbortHandle>,
    output_frame: Option<OutputFrameConsumer>,
) -> Response {
    let (parts, body) = response.into_parts();
    let stream = LoadTrackedBody {
        inner: ProducerStream::new(body, producer_abort),
        load,
        output_frame,
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::BasicWorker;
    use crate::policies::{
        regular::RegularRequest, KvAwarePolicy, KvRequestTokens, RoundRobinPolicy,
    };

    type TestBody =
        OutcomeStream<futures_util::stream::Iter<std::vec::IntoIter<reqwest::Result<()>>>>;

    /// A worker whose open circuit becomes half-open at once.
    fn worker_with_breaker(failure_threshold: u32) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorker::new("http://w".to_owned(), WorkerType::Regular)
                .with_circuit_breaker_config(crate::core::CircuitBreakerConfig {
                    failure_threshold,
                    success_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..Default::default()
                }),
        )
    }

    fn start_body(worker: &Arc<dyn Worker>, broken: bool) -> TestBody {
        let outcome = WorkerOutcome {
            times_opened: worker.circuit_breaker().times_opened(),
            worker: worker.clone(),
            registry: Arc::new(WorkerRegistry::new()),
        };
        let error = || reqwest::Client::new().get("http://").build().unwrap_err();
        let items = if broken { vec![Err(error())] } else { vec![] };
        OutcomeStream::new(futures_util::stream::iter(items), Some(outcome))
    }

    fn finish_body(body: TestBody) {
        futures::executor::block_on(futures_util::StreamExt::count(body));
    }

    /// Streams that started before the circuit opened must not decide whether the
    /// worker has recovered.
    #[test]
    fn late_stream_outcomes_do_not_drive_recovery() {
        use crate::core::CircuitState;
        let worker = worker_with_breaker(1);
        let breaker = worker.circuit_breaker();

        let complete = start_body(&worker, false);
        let abandoned = start_body(&worker, false);
        let broken = start_body(&worker, true);
        worker.record_outcome(false);
        assert_eq!(breaker.state(), CircuitState::HalfOpen);

        finish_body(complete);
        drop(abandoned);
        finish_body(broken);
        assert_eq!(breaker.state(), CircuitState::HalfOpen);
        assert_eq!(
            breaker.times_opened(),
            1,
            "a late failure reopened the circuit"
        );
        assert_eq!(
            (breaker.total_successes(), breaker.total_failures()),
            (2, 2)
        );

        finish_body(start_body(&worker, false));
        assert_eq!(breaker.state(), CircuitState::Closed);
    }

    /// Several recovery probes can be in flight. One that fails after another
    /// closed the circuit must still count towards opening it again.
    #[test]
    fn failed_recovery_probes_count_after_another_probe_closes_the_circuit() {
        use crate::core::CircuitState;
        let worker = worker_with_breaker(2);
        let breaker = worker.circuit_breaker();
        worker.record_outcome(false);
        worker.record_outcome(false);
        assert_eq!(breaker.state(), CircuitState::HalfOpen);

        let good = start_body(&worker, false);
        let bad = [start_body(&worker, true), start_body(&worker, true)];
        finish_body(good);
        assert_eq!(breaker.state(), CircuitState::Closed);
        bad.into_iter().for_each(finish_body);
        assert_eq!(breaker.times_opened(), 2);
    }

    #[test]
    fn program_adopts_kv_receipt_and_cancellation_frees_only_its_slot() {
        let policy = KvAwarePolicy::default();
        let slots = policy.slot_manager().unwrap();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://bound".to_owned(),
            WorkerType::Regular,
        ));
        // An independent request must survive both releases.
        worker.increment_load();
        let request = RegularRequest {
            history: None,
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(Some(&[1, 2, 3])),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let selection = request.bound(worker.clone(), None);
        let target = selection
            .kv_receipt
            .as_ref()
            .unwrap()
            .0
            .decision
            .target
            .clone();
        slots.begin_prefill(&target, 9);
        assert_eq!(worker.load(), 2);
        let attempt = WorkerAttempt::start(selection, &policy, true);
        assert_eq!(worker.load(), 2);
        let occupied = slots.sample(&target);
        assert_eq!(occupied.active_requests, 2);
        assert!(occupied.active_prefill_tokens > 9);

        let producer = attempt.load.clone();
        drop(attempt);
        assert_eq!(worker.load(), 1);
        assert_eq!(slots.sample(&target).active_requests, 1);
        assert_eq!(slots.sample(&target).active_prefill_tokens, 9);
        producer.begin_decode();
        drop(producer);
        assert_eq!(worker.load(), 1);
        assert_eq!(slots.sample(&target).active_requests, 1);
        assert_eq!(slots.sample(&target).active_prefill_tokens, 9);
    }

    #[test]
    fn program_tracks_load_even_when_native_policy_does_not() {
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://w".to_owned(), WorkerType::Regular));
        for program in [false, true] {
            let selection = SelectedWorker {
                worker: worker.clone(),
                kv_receipt: None,
                history: None,
            };
            let attempt = WorkerAttempt::start(selection, &RoundRobinPolicy::new(), program);
            assert_eq!(attempt.load.tracks_worker(), program);
            assert_eq!(worker.load(), if program { 1 } else { 0 });
            drop(attempt);
            assert_eq!(worker.load(), 0);
        }
    }
}
