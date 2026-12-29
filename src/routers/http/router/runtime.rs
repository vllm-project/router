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
    regular::SelectedWorker, HistoryObservation, KvRequestSlot, LoadBalancingPolicy,
};
use crate::routers::http::producer_stream::ProducerStream;
use crate::routers::http::response_usage::observe_unavailable;
use axum::{
    body::Body,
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
    /// A client error leaves a healthy worker available. Records the outcome
    /// on the worker's circuit breaker against the attempt's admission, which
    /// it then frees: an attempt admitted before the breaker's last transition
    /// is counted but cannot close or reopen it. Does nothing when a
    /// [`ProbeStream`] took the admission and records the outcome itself.
    pub(super) fn record_worker_outcome(
        &self,
        worker: &dyn Worker,
        status: StatusCode,
        admission: Option<CircuitAdmission>,
    ) {
        if let Some(admission) = admission {
            let success = status.is_success() || status.is_client_error();
            record_admitted_outcome(worker, &self.worker_registry, admission, success);
        }
    }

    /// Take over the outcome of a half-open probe whose stream started, so
    /// that a [`ProbeStream`] judges it by how the stream ends. Leaves any
    /// other admission in place, to be recorded by status.
    pub(super) fn take_stream_probe(
        &self,
        worker: &Arc<dyn Worker>,
        status: StatusCode,
        admission: &mut Option<CircuitAdmission>,
    ) -> Option<StreamProbe> {
        let admission =
            admission.take_if(|admission| status.is_success() && admission.is_probe())?;
        let limit = worker.circuit_breaker().probe_limit(&admission)?;
        Some(StreamProbe {
            admission,
            limit,
            worker: worker.clone(),
            registry: self.worker_registry.clone(),
        })
    }

    /// Wait for the response to a streaming request, for a half-open probe no
    /// longer than its limit before it counts as a failure; see
    /// [`CircuitBreaker::await_stream_start`](crate::core::CircuitBreaker::await_stream_start).
    pub(super) async fn await_stream_start<F: Future>(
        &self,
        worker: &Arc<dyn Worker>,
        admission: &mut Option<CircuitAdmission>,
        response: F,
    ) -> F::Output {
        let fail = |admission| {
            record_admitted_outcome(worker.as_ref(), &self.worker_registry, admission, false);
        };
        worker
            .circuit_breaker()
            .await_stream_start(admission, response, fail)
            .await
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

pub(super) struct StreamProbe {
    admission: CircuitAdmission,
    limit: ProbeLimit,
    worker: Arc<dyn Worker>,
    registry: Arc<WorkerRegistry>,
}

/// Worker stream that settles a half-open probe. A clean end is a success; a
/// read error or a failed gRPC producer is a failure. A stream that outlives
/// the [`ProbeLimit`] is settled early: a success if chunks still arrive, a
/// failure if none has for that long. The client's stream goes on either way.
/// A client that stops reading for that long leaves the probe undecided.
/// Dropping it first (the client left or stopped reading) says nothing about
/// the worker, so it frees the probe slot with no outcome.
pub(super) struct ProbeStream<S> {
    inner: S,
    probe: Option<StreamProbe>,
    /// Set for gRPC, whose errors reach the body as an ordinary SSE frame.
    grpc_task: Option<crate::backend::grpc::GrpcStreamTask>,
}

impl<S> ProbeStream<S> {
    pub(super) fn new(inner: S, probe: Option<StreamProbe>) -> Self {
        Self {
            inner,
            probe,
            grpc_task: None,
        }
    }
}

pub(super) fn settle_probe_at_grpc_stream_end(
    response: Response,
    probe: Option<StreamProbe>,
) -> Response {
    if probe.is_none() {
        return response;
    }
    let grpc_task = response.extensions().get().cloned();
    let (parts, body) = response.into_parts();
    let stream = ProbeStream {
        inner: body.into_data_stream(),
        probe,
        grpc_task,
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

impl<S, T, E> futures_util::Stream for ProbeStream<S>
where
    S: futures_util::Stream<Item = Result<T, E>> + Unpin,
{
    type Item = Result<T, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.inner).poll_next(cx);
        let Some(probe) = self.probe.as_mut() else {
            return item;
        };
        // `None`: the stream says nothing about the worker.
        let success = match &item {
            Poll::Ready(None) => Some(true),
            Poll::Ready(Some(Err(_))) => Some(false),
            Poll::Ready(Some(Ok(_))) => match probe.limit.on_chunk() {
                ProbeChunk::Undecided => return item,
                ProbeChunk::Passed => Some(true),
                ProbeChunk::Unknown => None,
            },
            Poll::Pending if probe.limit.poll_silent(cx).is_ready() => Some(false),
            _ => return item,
        };
        if let Some(probe) = self.probe.take() {
            let grpc_failed = self
                .grpc_task
                .as_ref()
                .is_some_and(|task| task.has_failed());
            let success = if grpc_failed { Some(false) } else { success };
            if let Some(success) = success {
                record_admitted_outcome(
                    probe.worker.as_ref(),
                    &probe.registry,
                    probe.admission,
                    success,
                );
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
        regular::RegularRequest, KvAwarePolicy, KvRequestTokens, RoundRobinPolicy,
    };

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
