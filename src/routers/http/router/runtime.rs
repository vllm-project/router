//! Execution starts with one selected worker. A receipt and response share
//! one release fence, including producer completion, cancellation and EOF.
//! This module never selects a fallback worker or creates a Program binding.
use super::Router;
use crate::backend::stream_output::OutputFrameConsumer;
use crate::core::{
    CircuitAdmission, CircuitState, ProbeChunk, ProbeLimit, Worker, WorkerRegistry, WorkerType,
};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::metrics::RouterMetrics;
use crate::policies::{
    regular::SelectedWorker, HistoryObservation, KvRequestSlot, LoadBalancingPolicy, ToolChatPrefix,
};
use crate::routers::http::completion_output::{is_failed_completion, OpenAiSseOutcome};
use crate::routers::http::producer_stream::ProducerStream;
use crate::routers::http::response_usage::observe_unavailable;
use axum::{
    body::{Body, Bytes},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use std::{
    future::Future,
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
        soft_load: bool,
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
            program || policy.tracks_request_load() || soft_load,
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
    pub(super) fn worker_outcome(
        &self,
        worker: Arc<dyn Worker>,
        admission: CircuitAdmission,
    ) -> WorkerOutcome {
        WorkerOutcome {
            worker,
            registry: self.worker_registry.clone(),
            tool_chat_prefix: None,
            admission,
        }
    }

    /// Wait for the response to a streaming request, for a half-open probe no
    /// longer than its limit before it counts as a failure; see
    /// [`CircuitBreaker::await_stream_start`](crate::core::CircuitBreaker::await_stream_start).
    pub(super) async fn await_stream_start<F: Future>(
        &self,
        outcome: &mut Option<WorkerOutcome>,
        response: F,
    ) -> F::Output {
        let Some(WorkerOutcome {
            worker,
            registry,
            tool_chat_prefix,
            admission,
        }) = outcome.take()
        else {
            return response.await;
        };
        let mut admission = Some(admission);
        let response = worker
            .circuit_breaker()
            .await_stream_start(&mut admission, response, |admission| {
                record_admitted_outcome(worker.as_ref(), &registry, admission, false);
            })
            .await;
        *outcome = admission.map(|admission| WorkerOutcome {
            worker,
            registry,
            tool_chat_prefix,
            admission,
        });
        response
    }

    /// Admit a request to the worker it was routed to, after `load` (the
    /// request's load guard) is built. A half-open worker admits one probe at
    /// a time; when the slot is taken, `load` is dropped here, which releases
    /// any worker load or KV slot that selection reserved, and the caller gets
    /// the retryable 503 to return. The worker's status (`is_available`) does
    /// not change while the probe runs, so pins and KV bindings stay; the typed
    /// path's retry excludes the worker without rebinding. A circuit that
    /// opened since selection is reported as unavailable, not as a probe.
    pub(super) fn admit_dispatch<L>(
        &self,
        worker: &Arc<dyn Worker>,
        route: &str,
        load: L,
    ) -> Result<(CircuitAdmission, L), Box<Response>> {
        let state = match worker.circuit_breaker().try_admit() {
            Ok(admission) => return Ok((admission, load)),
            Err(state) => state,
        };
        drop(load);
        if state == CircuitState::Open {
            RouterMetrics::record_request_error(route, "no_available_workers");
            let message = "Worker circuit opened before the request was sent";
            return Err(Box::new(
                (StatusCode::SERVICE_UNAVAILABLE, message).into_response(),
            ));
        }
        RouterMetrics::record_request_error(route, "circuit_probe_in_flight");
        Err(Box::new(Self::circuit_probe_in_flight_response()))
    }

    /// Called when selection found no worker: whether the request is held
    /// back only by a half-open probe. A Program target must be available
    /// and probing; native candidates must all refuse, at least one probing.
    pub(super) fn refused_only_by_probe(
        &self,
        workers: &[Arc<dyn Worker>],
        program_target: Option<&str>,
    ) -> bool {
        if let Some(target) = program_target {
            return self
                .worker_registry
                .get_by_url(target)
                .is_some_and(|worker| worker.is_available() && !worker.can_accept_new_request());
        }
        !workers.iter().any(|worker| worker.can_accept_new_request())
            && workers
                .iter()
                .any(|worker| worker.is_available() && !worker.can_accept_new_request())
    }

    pub(super) fn circuit_probe_in_flight_response() -> Response {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "Worker circuit is half-open with a probe in flight",
        )
            .into_response()
    }
}

/// Only circuit transitions invalidate the cached membership used for Program
/// admission.
fn record_admitted_outcome(
    worker: &dyn Worker,
    registry: &WorkerRegistry,
    admission: CircuitAdmission,
    success: bool,
) {
    let before = worker.circuit_breaker().state();
    worker.record_admitted_outcome(admission, success);
    if before != worker.circuit_breaker().state() {
        registry.notify_worker_state_change();
    }
}

/// Reports one attempt to the worker's circuit breaker and records any tool-chat
/// prefix from a successful response. Consumed on use, so an attempt is counted
/// once. Dropping it reports nothing and frees the probe slot it may hold.
pub(super) struct WorkerOutcome {
    worker: Arc<dyn Worker>,
    registry: Arc<WorkerRegistry>,
    tool_chat_prefix: Option<ToolChatPrefix>,
    admission: CircuitAdmission,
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

    pub(super) fn record(self, success: bool) {
        record_admitted_outcome(
            self.worker.as_ref(),
            &self.registry,
            self.admission,
            success,
        );
    }

    /// Start the limit for a half-open probe whose body has begun. `None` for any
    /// other attempt.
    fn probe_limit(&self) -> Option<ProbeLimit> {
        self.worker.circuit_breaker().probe_limit(&self.admission)
    }
}

/// How a half-open probe's body settles it.
enum ProbeVerdict {
    Undecided,
    Outcome(bool),
    /// The body says nothing about the worker: free the slot with no outcome.
    Unknown,
}

/// Apply the [`ProbeLimit`] to a poll that did not end the body: a success if
/// chunks still arrive after it, a failure if none has for that long and the worker
/// reported no output either.
fn poll_probe_limit<T>(
    limit: &mut ProbeLimit,
    item: &Poll<T>,
    cx: &mut Context<'_>,
) -> ProbeVerdict {
    if item.is_pending() {
        return match limit.poll_silent(cx) {
            Poll::Ready(()) => ProbeVerdict::Outcome(false),
            Poll::Pending => ProbeVerdict::Undecided,
        };
    }
    match limit.on_chunk() {
        ProbeChunk::Undecided => ProbeVerdict::Undecided,
        ProbeChunk::Passed => ProbeVerdict::Outcome(true),
        ProbeChunk::Unknown => ProbeVerdict::Unknown,
    }
}

/// Reports the outcome of a 2xx response when its body ends. A success resets
/// the breaker's failure count, so recording one at the headers would hide a
/// worker that breaks every body. This wraps the bytes read from the worker, so
/// the only error a client can cause is the request timeout, which keeps running
/// while a slow client holds up the reads.
///
/// A half-open probe needs evidence that the worker recovered, so a body that
/// the client left or held up frees its slot with no outcome, and a body that
/// outlives the [`ProbeLimit`] is settled early. The client's response goes on
/// either way.
pub(super) struct OutcomeStream<S> {
    body: S,
    outcome: Option<WorkerOutcome>,
    /// Set for a half-open probe.
    limit: Option<ProbeLimit>,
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
            limit: outcome.as_ref().and_then(WorkerOutcome::probe_limit),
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
        if self.outcome.is_none() {
            return item;
        }
        if let (Poll::Ready(Some(Ok(bytes))), Some(observer)) = (&item, &mut self.tool_chat_sse) {
            observer.observe_chunk(bytes);
        }
        let verdict = match (&item, self.limit.as_mut()) {
            (Poll::Ready(None), _) => ProbeVerdict::Outcome(true),
            // The timeout is the worker's fault if it expired while waiting for the
            // worker. Otherwise it expired while a slow client held up the reads.
            (Poll::Ready(Some(Err(error))), limit) => {
                match (error.is_timeout() && !was_waiting_for_worker, limit) {
                    (true, Some(_)) => ProbeVerdict::Unknown,
                    (slow_client, _) => ProbeVerdict::Outcome(slow_client),
                }
            }
            (item, Some(limit)) => poll_probe_limit(limit, item, cx),
            (_, None) => ProbeVerdict::Undecided,
        };
        match verdict {
            ProbeVerdict::Undecided => {}
            ProbeVerdict::Outcome(success) => {
                // Only a body that ended says whether the tool chat completed.
                let completed = matches!(&item, Poll::Ready(None))
                    && self
                        .tool_chat_sse
                        .take()
                        .is_some_and(OpenAiSseOutcome::finish);
                if let Some(outcome) = self.outcome.take() {
                    if completed {
                        outcome.record_successful_response();
                    } else {
                        outcome.record(success);
                    }
                }
            }
            ProbeVerdict::Unknown => self.outcome = None,
        }
        item
    }
}

impl<S> Drop for OutcomeStream<S> {
    /// The body was dropped before it ended: the client left or stalled. That is
    /// not a worker failure, and clients may close right after `[DONE]`. It does
    /// not show that a worker recovered either, so a probe only frees its slot.
    fn drop(&mut self) {
        if let Some(outcome) = self.outcome.take() {
            if self.limit.is_none() {
                outcome.record(true);
            }
        }
    }
}

/// gRPC worker stream that settles a half-open probe as [`OutcomeStream`] does
/// for HTTP. A read error or a failed producer is a failure, unless the producer
/// stopped because the client did not read. That, or dropping the stream first,
/// frees the probe slot with no outcome.
struct GrpcProbeStream<S> {
    inner: S,
    probe: Option<(WorkerOutcome, ProbeLimit)>,
    /// gRPC errors reach the body as an ordinary SSE frame.
    grpc_task: Option<crate::backend::grpc::GrpcStreamTask>,
}

/// Take over the outcome of a half-open probe whose gRPC stream started, so that
/// it is judged by how the stream ends. Leaves any other outcome in place, to be
/// recorded by status.
pub(super) fn settle_probe_at_grpc_stream_end(
    response: Response,
    outcome: &mut Option<WorkerOutcome>,
) -> Response {
    let probe = outcome
        .take_if(|outcome| response.status().is_success() && outcome.admission.is_probe())
        .and_then(|outcome| outcome.probe_limit().map(|limit| (outcome, limit)));
    if probe.is_none() {
        return response;
    }
    let grpc_task = response.extensions().get().cloned();
    let (parts, body) = response.into_parts();
    let stream = GrpcProbeStream {
        inner: body.into_data_stream(),
        probe,
        grpc_task,
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

impl<S, T, E> futures_util::Stream for GrpcProbeStream<S>
where
    S: futures_util::Stream<Item = Result<T, E>> + Unpin,
{
    type Item = Result<T, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Self {
            inner,
            probe,
            grpc_task,
        } = &mut *self;
        let item = Pin::new(inner).poll_next(cx);
        let Some((_, limit)) = probe.as_mut() else {
            return item;
        };
        let task = grpc_task.as_ref();
        let verdict = match &item {
            Poll::Ready(None) => ProbeVerdict::Outcome(true),
            Poll::Ready(Some(Err(_))) => ProbeVerdict::Outcome(false),
            // The worker can be generating with nothing to send the client.
            Poll::Pending
                if task
                    .and_then(|task| task.last_output())
                    .is_some_and(|at| limit.on_unsent_output(at)) =>
            {
                ProbeVerdict::Outcome(true)
            }
            item => poll_probe_limit(limit, item, cx),
        };
        if matches!(verdict, ProbeVerdict::Undecided) {
            return item;
        }
        let failed = task.is_some_and(|task| task.has_failed());
        let client_ended = task.is_some_and(|task| task.client_ended());
        if let Some((outcome, _)) = probe.take() {
            match verdict {
                _ if client_ended => {}
                _ if failed => outcome.record(false),
                ProbeVerdict::Outcome(success) => outcome.record(success),
                _ => {}
            }
        }
        item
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
            worker: worker.clone(),
            registry: Arc::new(WorkerRegistry::new()),
            tool_chat_prefix: None,
            admission: worker.circuit_breaker().try_admit().expect("admitted"),
        };
        let error = || reqwest::Client::new().get("https://").build().unwrap_err();
        let items = if broken { vec![Err(error())] } else { vec![] };
        OutcomeStream::new(futures_util::stream::iter(items), Some(outcome))
    }

    async fn finish_body(body: TestBody) {
        futures_util::StreamExt::count(body).await;
    }

    #[tokio::test]
    async fn tool_chat_prefix_requires_a_successful_attempt() {
        let worker = worker_with_breaker(3);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(worker.clone());
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..CacheAwareConfig::default()
        });
        let outcome = |key: &str| WorkerOutcome {
            admission: worker.circuit_breaker().try_admit().expect("admitted"),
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
        finish_body(stream("broken", vec![Err(error)])).await;
        finish_body(stream(
            "completed",
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\n"))],
        ))
        .await;

        for key in ["rejected", "abandoned", "broken"] {
            assert_eq!(policy.tenant_prefix_credit(key, worker.url()), 0, "{key}");
        }
        assert_eq!(policy.tenant_prefix_credit("completed", worker.url()), 9);
    }

    /// Streams that started before the circuit opened must not decide whether the
    /// worker has recovered.
    #[tokio::test]
    async fn late_stream_outcomes_do_not_drive_recovery() {
        use crate::core::CircuitState;
        let worker = worker_with_breaker(1);
        let breaker = worker.circuit_breaker();

        let complete = start_body(&worker, false);
        let abandoned = start_body(&worker, false);
        let broken = start_body(&worker, true);
        worker.record_outcome(false);
        assert_eq!(breaker.state(), CircuitState::HalfOpen);
        // A late failure that reopened the circuit would make this probe stale.
        let probe = start_body(&worker, false);

        finish_body(complete).await;
        drop(abandoned);
        finish_body(broken).await;
        assert_eq!(breaker.state(), CircuitState::HalfOpen);
        assert_eq!(
            (breaker.total_successes(), breaker.total_failures()),
            (2, 2)
        );

        finish_body(probe).await;
        assert_eq!(breaker.state(), CircuitState::Closed);
    }

    /// Only one recovery probe runs at a time, so failures after it closed the
    /// circuit come from new requests and must count towards opening it again.
    #[tokio::test]
    async fn failures_after_a_probe_closes_the_circuit_open_it_again() {
        use crate::core::CircuitState;
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorker::new("http://w".to_owned(), WorkerType::Regular)
                .with_circuit_breaker_config(crate::core::CircuitBreakerConfig {
                    failure_threshold: 2,
                    success_threshold: 1,
                    ..Default::default()
                }),
        );
        let breaker = worker.circuit_breaker();
        breaker.force_half_open_for_test();

        let probe = start_body(&worker, false);
        assert_eq!(breaker.try_admit().err(), Some(CircuitState::HalfOpen));
        finish_body(probe).await;
        assert_eq!(breaker.state(), CircuitState::Closed);

        finish_body(start_body(&worker, true)).await;
        assert_eq!(breaker.state(), CircuitState::Closed);
        finish_body(start_body(&worker, true)).await;
        assert_eq!(breaker.state(), CircuitState::Open);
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
        let attempt = WorkerAttempt::start(selection, &policy, true, false);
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
            let attempt = WorkerAttempt::start(selection, &RoundRobinPolicy::new(), program, false);
            assert_eq!(attempt.load.tracks_worker(), program);
            assert_eq!(worker.load(), if program { 1 } else { 0 });
            drop(attempt);
            assert_eq!(worker.load(), 0);
        }
    }
}
