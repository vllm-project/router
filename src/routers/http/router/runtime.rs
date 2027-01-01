//! Execution starts with one selected worker. A receipt and response share
//! one release fence, including producer completion, cancellation and EOF.
//! This module never selects a fallback worker or creates a Program binding.
use super::Router;
use crate::backend::stream_output::OutputFrameConsumer;
use crate::core::{Worker, WorkerRegistry, WorkerType};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::policies::{
    regular::SelectedWorker, HistoryObservation, KvRequestSlot, LoadBalancingPolicy, PeerEndpoint,
    PeerFetchPermit, ToolChatPrefix,
};
use crate::routers::http::completion_output::{
    is_failed_completion, OpenAiSseOutcome, PeerFetchOutput, PeerFetchOutputObserver,
};
use crate::routers::http::producer_stream::ProducerStream;
use crate::routers::http::response_usage::observe_unavailable;
use axum::{
    body::{Body, Bytes},
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::Response,
};
use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
};

pub(super) struct WorkerAttempt {
    pub worker: Arc<dyn Worker>,
    pub load: RequestLoadGuard,
    pub decision_trace: Option<KvDecisionTrace>,
    pub history: Option<HistoryObservation>,
    /// Active mode: the source this attempt's destination should fetch from.
    /// Its in-flight slot rides in `load`.
    pub peer_fetch: Option<PeerEndpoint>,
}

pub(super) fn dispatch_span(trace: Option<&KvDecisionTrace>) -> tracing::Span {
    trace.map_or_else(tracing::Span::none, |trace| {
        trace.dispatch_span(KvDecisionStage::Regular)
    })
}

impl WorkerAttempt {
    /// `route` is the request's path; it picks how a peer fetch slot is freed.
    pub(super) fn start(
        selection: SelectedWorker,
        policy: &dyn LoadBalancingPolicy,
        program: bool,
        soft_load: bool,
        route: &str,
    ) -> Self {
        let SelectedWorker {
            worker,
            kv_receipt,
            history,
        } = selection;
        let mut grant = None;
        let (kv_receipt, decision_trace) = kv_receipt
            .map(|(selection, prediction, trace)| {
                grant = selection.peer_fetch;
                ((selection.receipt, prediction), trace)
            })
            .unzip();
        let (peer_fetch, permit) = grant.map(|grant| (grant.endpoint, grant.permit)).unzip();
        let load = RequestLoadGuard::from_selection(
            worker.clone(),
            kv_receipt,
            program || policy.tracks_request_load() || soft_load,
            permit.map(|permit| (permit, route)),
        );
        Self {
            worker,
            load,
            decision_trace,
            history,
            peer_fetch,
        }
    }
}

impl Router {
    pub(super) fn worker_outcome(&self, worker: Arc<dyn Worker>) -> WorkerOutcome {
        WorkerOutcome {
            times_opened: worker.circuit_breaker().times_opened(),
            worker,
            registry: self.worker_registry.clone(),
            tool_chat_prefix: None,
        }
    }
}

/// Reports one attempt to the worker's circuit breaker and records any tool-chat
/// prefix from a successful response. Consumed on use, so an attempt is counted once.
pub(super) struct WorkerOutcome {
    worker: Arc<dyn Worker>,
    registry: Arc<WorkerRegistry>,
    tool_chat_prefix: Option<ToolChatPrefix>,
    /// How often the circuit had opened when the attempt was sent.
    times_opened: u64,
}

impl WorkerOutcome {
    pub(super) fn with_tool_chat_prefix(mut self, prefix: Option<ToolChatPrefix>) -> Self {
        self.tool_chat_prefix = prefix;
        self
    }

    pub(super) fn observe_tool_chat_json(&mut self, status: StatusCode, body: &[u8]) {
        if status.is_success() && self.tool_chat_prefix.is_some() {
            let succeeded =
                serde_json::from_slice(body).is_ok_and(|value| !is_failed_completion(&value));
            if !succeeded {
                self.tool_chat_prefix = None;
            }
        }
    }

    /// A client error leaves a healthy worker available.
    pub(super) fn record_status(self, status: StatusCode) {
        if status.is_success() {
            self.record_successful_response();
        } else {
            self.record(status.is_client_error());
        }
    }

    fn record_successful_response(mut self) {
        if let Some(prefix) = self
            .tool_chat_prefix
            .take()
            .filter(|_| self.registry.is_current(&self.worker))
        {
            prefix.record(self.worker.url());
        }
        self.record(true);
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
    tool_chat_sse: Option<OpenAiSseOutcome>,
    /// The last poll had to wait, so everything the worker sent has been read.
    /// A slow client can't hold up the next poll: readers stop only after a chunk
    /// they can't pass on yet.
    waiting_for_worker: bool,
}

impl<S> OutcomeStream<S> {
    pub(super) fn new(body: S, outcome: Option<WorkerOutcome>) -> Self {
        let tool_chat_sse = outcome
            .as_ref()
            .filter(|attempt| attempt.tool_chat_prefix.is_some())
            .map(|_| OpenAiSseOutcome::new());
        Self {
            body,
            outcome,
            tool_chat_sse,
            waiting_for_worker: false,
        }
    }
}

impl<S> futures_util::Stream for OutcomeStream<S>
where
    S: futures_util::Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    type Item = reqwest::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.body).poll_next(cx);
        let was_waiting_for_worker =
            std::mem::replace(&mut self.waiting_for_worker, item.is_pending());
        let success = match &item {
            Poll::Ready(None) => true,
            // The timeout is the worker's fault if it expired while waiting for the
            // worker. Otherwise it expired while a slow client held up the reads.
            Poll::Ready(Some(Err(error))) => error.is_timeout() && !was_waiting_for_worker,
            Poll::Ready(Some(Ok(bytes))) => {
                if let Some(observer) = &mut self.tool_chat_sse {
                    observer.observe_chunk(bytes);
                }
                return item;
            }
            Poll::Pending => return item,
        };
        if let Some(outcome) = self.outcome.take() {
            if matches!(&item, Poll::Ready(None))
                && self
                    .tool_chat_sse
                    .take()
                    .is_some_and(OpenAiSseOutcome::finish)
            {
                outcome.record_successful_response();
            } else {
                outcome.record(success);
            }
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

fn is_sse(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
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
    /// Active-mode peer fetch slot against the source. Freed at the route's
    /// first output event, seen by the task that reads the engine's stream (the
    /// fetch ends during prefill), or, for any other response, with the load.
    /// Transport chunks alone, such as SSE heartbeats, do not free it, and a
    /// client that reads slowly does not hold it.
    peer_permit: Option<PeerFetchPermit>,
    /// How the request's route shows engine output; `None` holds the permit
    /// until the response ends.
    peer_output: Option<PeerFetchOutput>,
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
        Self::with_attempt(worker, kv_slot, None, None, None)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn with_peer_permit(
        peer_permit: PeerFetchPermit,
        peer_output: Option<PeerFetchOutput>,
    ) -> Self {
        Self::with_attempt(None, None, Some(peer_permit), peer_output, None)
    }

    fn with_attempt(
        worker: Option<Arc<dyn Worker>>,
        kv_slot: Option<KvRequestSlot>,
        peer_permit: Option<PeerFetchPermit>,
        peer_output: Option<PeerFetchOutput>,
        kv_attempt: Option<Arc<KvRouteAttempt>>,
    ) -> Self {
        if let Some(load) = worker.as_ref().and_then(|w| w.load_state()) {
            load.track_running_requests();
        }
        Self {
            state: Some(Arc::new(RequestLoadState {
                worker,
                kv_slot,
                peer_permit,
                peer_output,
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
        peer: Option<(PeerFetchPermit, &str)>,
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
        let (peer_permit, peer_output) = match peer {
            Some((permit, route)) => (Some(permit), PeerFetchOutput::for_route(route)),
            None => (None, None),
        };
        Self::with_attempt(Some(worker), kv_slot, peer_permit, peer_output, kv_attempt)
    }

    /// Free the peer fetch slot before the request ends (prefill is over, or
    /// the fetch was not requested after all). Idempotent; `release` frees it
    /// too.
    pub(super) fn release_peer_fetch(&self) {
        if let Some(permit) = self.state.as_ref().and_then(|s| s.peer_permit.as_ref()) {
            permit.release();
        }
    }

    /// Watches the engine's stream for the route's first output event, which
    /// frees this request's peer fetch slot (call `release_peer_fetch` when
    /// `observe` returns true). Run it where the engine's stream is read, not in
    /// the client's body, so a slow client cannot hold the slot. `None` when the
    /// request holds no slot, its route has no such event, or the response is
    /// not a successful SSE stream: the slot is then freed with the load.
    pub(super) fn peer_output_observer(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
    ) -> Option<PeerFetchOutputObserver> {
        let state = self.state.as_ref()?;
        state
            .peer_permit
            .as_ref()
            .and(state.peer_output)
            .filter(|_| status.is_success() && is_sse(headers))
            .map(PeerFetchOutputObserver::new)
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

    /// Move the KV slot to decode. The peer fetch slot is not freed here: some
    /// callers see only transport chunks, so the engine stream's reader frees
    /// it on the first engine output instead (`peer_output_observer`).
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
        self.release_peer_fetch();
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
        regular::RegularRequest, CacheAwareConfig, CacheAwarePolicy, KvAwarePolicy,
        KvRequestTokens, RoundRobinPolicy,
    };

    type TestBody =
        OutcomeStream<futures_util::stream::Iter<std::vec::IntoIter<reqwest::Result<Bytes>>>>;

    /// A worker whose open circuit becomes half-open at once.
    fn worker_with_breaker(failure_threshold: u32) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorker::new("http://w".to_owned(), WorkerType::Regular)
                .with_circuit_breaker_config(crate::core::CircuitBreakerConfig {
                    failure_threshold,
                    success_threshold: 1,
                    timeout_duration: std::time::Duration::ZERO,
                    ..Default::default()
                }),
        )
    }

    fn start_body(worker: &Arc<dyn Worker>, broken: bool) -> TestBody {
        let outcome = WorkerOutcome {
            times_opened: worker.circuit_breaker().times_opened(),
            worker: worker.clone(),
            registry: Arc::new(WorkerRegistry::new()),
            tool_chat_prefix: None,
        };
        let error = || reqwest::Client::new().get("https://").build().unwrap_err();
        let items = if broken { vec![Err(error())] } else { vec![] };
        OutcomeStream::new(futures_util::stream::iter(items), Some(outcome))
    }

    fn finish_body(body: TestBody) {
        futures::executor::block_on(futures_util::StreamExt::count(body));
    }

    #[test]
    fn tool_chat_prefix_requires_a_successful_attempt() {
        let worker = worker_with_breaker(3);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(worker.clone());
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let outcome = |key: &str| WorkerOutcome {
            times_opened: worker.circuit_breaker().times_opened(),
            worker: worker.clone(),
            registry: registry.clone(),
            tool_chat_prefix: policy.tool_chat_prefix(
                std::slice::from_ref(&worker),
                Arc::from(key),
                None,
            ),
        };
        let stream = |key, items: Vec<reqwest::Result<Bytes>>| {
            OutcomeStream::new(futures_util::stream::iter(items), Some(outcome(key)))
        };
        let error = reqwest::Client::new().get("https://").build().unwrap_err();

        outcome("rejected").record_status(StatusCode::TOO_MANY_REQUESTS);
        drop(stream(
            "abandoned",
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\n"))],
        ));
        finish_body(stream("broken", vec![Err(error)]));
        finish_body(stream(
            "completed",
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\n"))],
        ));

        for key in ["rejected", "abandoned", "broken"] {
            assert_eq!(policy.tenant_prefix_credit(key, worker.url()), 0, "{key}");
        }
        assert_eq!(policy.tenant_prefix_credit("completed", worker.url()), 9);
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
            allow_transfer_plan: true,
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
        let attempt = WorkerAttempt::start(selection, &policy, true, false, "/v1/completions");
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
            let attempt = WorkerAttempt::start(
                selection,
                &RoundRobinPolicy::new(),
                program,
                false,
                "/v1/completions",
            );
            assert_eq!(attempt.load.tracks_worker(), program);
            assert_eq!(worker.load(), if program { 1 } else { 0 });
            drop(attempt);
            assert_eq!(worker.load(), 0);
        }
    }
}
