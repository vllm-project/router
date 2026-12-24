//! Execution starts with one selected worker. A receipt and response share
//! one release fence, including producer completion, cancellation and EOF.
//! This module never selects a fallback worker or creates a Program binding.
use super::Router;
use crate::backend::stream_output::OutputFrameConsumer;
use crate::core::{Worker, WorkerType};
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::{KvRouteAttempt, UnavailableReason};
use crate::policies::{regular::SelectedWorker, KvRequestSlot, LoadBalancingPolicy};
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
};

pub(super) struct WorkerAttempt {
    pub worker: Arc<dyn Worker>,
    pub load: RequestLoadGuard,
    pub decision_trace: Option<KvDecisionTrace>,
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
            reservation,
        } = selection;
        let (kv_receipt, decision_trace) = kv_receipt
            .map(|(receipt, prediction, trace)| ((receipt, prediction), trace))
            .unzip();
        let load = match reservation {
            Some(reserved) => {
                RequestLoadGuard::with_attempt(Some(reserved.into_worker()), None, None)
            }
            None => RequestLoadGuard::from_selection(
                worker.clone(),
                kv_receipt,
                program || policy.tracks_request_load(),
            ),
        };
        Self {
            worker,
            load,
            decision_trace,
        }
    }
}

impl Router {
    /// A client error leaves a healthy worker available. Only transitions
    /// invalidate the cached membership used for Program admission.
    pub(super) fn record_worker_outcome(&self, worker: &dyn Worker, status: StatusCode) {
        let was_available = worker.is_available();
        worker.record_outcome(status.is_success() || status.is_client_error());
        if was_available != worker.is_available() {
            self.worker_registry.notify_worker_state_change();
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

    #[test]
    fn regular_cache_reserves_before_dispatch_and_releases_once() {
        let policy =
            crate::policies::CacheAwarePolicy::with_config(crate::policies::CacheAwareConfig {
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                cache_threshold: 0.3,
                eviction_interval_secs: 0,
                ..Default::default()
            });
        let workers: Vec<Arc<dyn Worker>> = (0..3)
            .map(|index| {
                Arc::new(BasicWorker::new(
                    format!("http://w{index}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let request = RegularRequest {
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(Some(&[1, 2, 3])),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let select = || {
            request
                .select(&workers, None, &[], None, None, |_| unreachable!())
                .unwrap()
        };
        let first = select();
        let hot = first.worker.clone();
        assert_eq!(hot.load(), 1);
        let attempt = WorkerAttempt::start(first, &policy, false);
        assert_eq!(hot.load(), 1);
        let pending = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| (0..12).map(|_| select()).collect::<Vec<_>>()))
                .collect();
            threads
                .into_iter()
                .flat_map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(
            workers.iter().map(|worker| worker.load()).sum::<usize>(),
            97
        );
        let minimum = workers.iter().map(|worker| worker.load()).min().unwrap();
        assert!(hot.load() >= 65);
        assert!(workers.iter().all(|worker| worker.load() <= minimum + 65));
        drop(pending);
        assert_eq!(hot.load(), 1);
        let stream = attempt.load.clone();
        drop(attempt);
        drop(stream);
        assert!(workers.iter().all(|worker| worker.load() == 0));
    }

    #[test]
    fn missing_tokens_retry_preserves_unrelated_load() {
        let policy =
            crate::policies::CacheAwarePolicy::with_config(crate::policies::CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            });
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://retry".to_owned(),
            WorkerType::Regular,
        ));
        worker.increment_load();
        let request = RegularRequest {
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let select = || {
            request
                .select(
                    std::slice::from_ref(&worker),
                    None,
                    &[],
                    None,
                    None,
                    |_| unreachable!(),
                )
                .unwrap()
        };
        let cancelled = select();
        assert_eq!(worker.load(), 2);
        drop(cancelled);
        assert_eq!(worker.load(), 1);
        let failed = WorkerAttempt::start(select(), &policy, false);
        failed.load.release();
        assert_eq!(worker.load(), 1);
        let retry = WorkerAttempt::start(select(), &policy, false);
        drop(failed);
        assert_eq!(worker.load(), 2);
        drop(retry);
        assert_eq!(worker.load(), 1);
        worker.decrement_load();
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
                reservation: None,
            };
            let attempt = WorkerAttempt::start(selection, &RoundRobinPolicy::new(), program);
            assert_eq!(attempt.load.tracks_worker(), program);
            assert_eq!(worker.load(), if program { 1 } else { 0 });
            drop(attempt);
            assert_eq!(worker.load(), 0);
        }
    }
}
