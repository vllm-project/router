use crate::config::PdHeldKvMode;
use crate::core::Worker;
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::KvRouteAttempt;
use crate::kv_index::KvRoutePrediction;
use crate::metrics::RouterMetrics;
pub(super) use crate::policies::pd::{
    ObservedPdSelection, ObservedStageDecision, Stage, StagePricing,
};
pub use crate::policies::pd::{
    PdEndpoint, PdPrefillInput, PdRequestContext, PdSelection, StageDecision,
};
use crate::policies::pd::{PdReadLoad, StageLoad};
use crate::policies::AffinityRecord;
use crate::routers::header_utils;
use axum::body::Body;
use futures_util::StreamExt;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

// Custom error type for PD router operations
#[derive(Debug, thiserror::Error)]
pub enum PDRouterError {
    #[error("Worker already exists: {url}")]
    WorkerAlreadyExists { url: String },

    #[error("Worker not found: {url}")]
    WorkerNotFound { url: String },

    #[error("Lock acquisition failed: {operation}")]
    LockError { operation: String },

    #[error("Health check failed for worker: {url}")]
    HealthCheckFailed { url: String },

    #[error("Invalid worker configuration: {reason}")]
    InvalidConfiguration { reason: String },

    #[error("Network error: {message}")]
    NetworkError { message: String },

    #[error("Timeout waiting for worker: {url}")]
    Timeout { url: String },
}

/// Format a full error chain for debugging (walks source() recursively).
/// Produces output like: "outer error caused by: middle error caused by: root cause"
pub fn error_chain(err: &dyn std::error::Error) -> String {
    let mut chain = vec![err.to_string()];
    let mut source = err.source();
    while let Some(s) = source {
        chain.push(s.to_string());
        source = s.source();
    }
    chain.join(" caused by: ")
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PdLoadSample {
    pub prefill_requests: usize,
    pub active_prefill_tokens: u64,
    pub unknown_prefill_requests: usize,
    pub pending_decode_requests: usize,
    pub active_decode_requests: usize,
    /// Logical context tokens of Decode requests admitted but not yet
    /// dispatched. Their KV is not on the engine yet, so they are waiting work.
    pub pending_decode_tokens: u64,
    /// Logical context tokens of Decode requests already dispatched. Each
    /// sequence contributes its full prompt length; shared physical prefix
    /// blocks still count once per request: sequences share one copy.
    pub active_decode_tokens: u64,
    /// Admitted Decode requests whose prompt length the Router does not know.
    /// Any candidate holding one is compared by request counts.
    pub unknown_decode_requests: usize,
}

impl PdLoadSample {
    /// Each request contributes either tokens or one unknown request. If a
    /// prior report filled the counter, admit new work as unknown.
    fn charge_prefill(&mut self, tokens: Option<u64>) -> Option<u64> {
        self.prefill_requests += 1;
        if let Some(total) = tokens.and_then(|n| self.active_prefill_tokens.checked_add(n)) {
            self.active_prefill_tokens = total;
            tokens
        } else {
            self.unknown_prefill_requests += 1;
            None
        }
    }

    fn release_prefill(&mut self, tokens: Option<u64>) {
        self.prefill_requests -= 1;
        if let Some(tokens) = tokens {
            self.active_prefill_tokens -= tokens;
        } else {
            self.unknown_prefill_requests -= 1;
        }
    }

    fn restate_prefill(&mut self, from: Option<u64>, to: u64) -> bool {
        // Ignore an overflowing report without losing the previous charge.
        let mut next = *self;
        next.release_prefill(from);
        if next.charge_prefill(Some(to)).is_none() {
            return false;
        }
        *self = next;
        true
    }

    fn publish(self, stage: Stage, endpoint: &PdEndpoint) {
        let rank = endpoint
            .dp_rank
            .map_or_else(|| "aggregate".to_owned(), |rank| rank.to_string());
        let record = |name: &'static str, value: f64| {
            metrics::gauge!(name, "worker" => endpoint.http_url.clone(), "rank" => rank.clone())
                .set(value);
        };
        match stage {
            Stage::Prefill => {
                record(
                    "vllm_router_pd_prefill_occupancy",
                    self.prefill_requests as f64,
                );
                record(
                    "vllm_router_pd_active_prefill_tokens",
                    self.active_prefill_tokens as f64,
                );
                record(
                    "vllm_router_pd_unknown_prefill_requests",
                    self.unknown_prefill_requests as f64,
                );
            }
            Stage::Decode => {
                record(
                    "vllm_router_pd_pending_decode_requests",
                    self.pending_decode_requests as f64,
                );
                record(
                    "vllm_router_pd_active_decode_requests",
                    self.active_decode_requests as f64,
                );
                record(
                    "vllm_router_pd_pending_decode_tokens",
                    self.pending_decode_tokens as f64,
                );
                record(
                    "vllm_router_pd_active_decode_tokens",
                    self.active_decode_tokens as f64,
                );
                record(
                    "vllm_router_pd_unknown_decode_requests",
                    self.unknown_decode_requests as f64,
                );
            }
        }
    }

    pub(super) fn occupancy(self, stage: Stage) -> usize {
        match stage {
            Stage::Prefill => self.prefill_requests,
            Stage::Decode => self.pending_decode_requests + self.active_decode_requests,
        }
    }

    /// The unit Decode ranks by, when it can be known.
    ///
    /// `None` as soon as one admitted request on this endpoint has an unknown
    /// prompt length: mixing a known token figure with an unknown one would
    /// compare different units across the pool, and request counts are the
    /// documented fallback.
    pub(super) fn decode_tokens(self) -> Option<u64> {
        (self.unknown_decode_requests == 0).then(|| {
            self.pending_decode_tokens
                .saturating_add(self.active_decode_tokens)
        })
    }

    fn idle(self) -> bool {
        self.prefill_requests == 0
            && self.active_prefill_tokens == 0
            && self.unknown_prefill_requests == 0
            && self.pending_decode_requests == 0
            && self.active_decode_requests == 0
    }
}

mod queue;
pub(super) use queue::{ProgramLoads, QueuedPrefill};
pub(super) type Loads = HashMap<(Stage, PdEndpoint), PdLoadSample>;

impl PdReadLoad for Loads {
    fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
        self.keys().map(|(stage, endpoint)| (*stage, endpoint))
    }

    fn sample(&self, stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
        let sample = self
            .get(&(stage, endpoint.clone()))
            .copied()
            .unwrap_or_default();
        StageLoad {
            requests: sample.occupancy(stage),
            tokens: match stage {
                Stage::Prefill => {
                    (sample.unknown_prefill_requests == 0).then_some(sample.active_prefill_tokens)
                }
                Stage::Decode => sample.decode_tokens(),
            },
        }
    }
}

/// Prompt tokens a Prefill decision established, including credited prefix.
fn prompt_tokens(prefill: &StageDecision) -> Option<u64> {
    prefill
        .new_prefill_tokens
        .map(|new| new.saturating_add(prefill.credited_prefix_tokens.unwrap_or(0)))
}

/// Unweighted execution estimates, independent of whether queueing is charged.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ProgramWork {
    pub missing_tokens: Option<u64>,
    pub context_tokens: Option<u64>,
}

#[derive(Debug, Default)]
pub struct PdLoadManager {
    loads: Arc<Mutex<ProgramLoads>>,
}

impl PdLoadManager {
    pub(super) fn read_program_loads<T>(&self, read: impl FnOnce(&ProgramLoads) -> T) -> T {
        read(&self.loads.lock())
    }

    pub(super) fn read_loads<T>(&self, read: impl FnOnce(&Loads) -> T) -> T {
        read(&self.loads.lock().active)
    }

    pub(super) fn prefill_loads(&self, workers: &[Arc<dyn Worker>]) -> Vec<usize> {
        let loads = self.loads.lock();
        workers
            .iter()
            .map(|worker| {
                loads
                    .active
                    .sample(Stage::Prefill, &PdEndpoint::for_worker(worker.as_ref()))
                    .requests
            })
            .collect()
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn snapshot(&self) -> Loads {
        self.loads.lock().active.clone()
    }

    /// The router supplies selection; this manager owns only admission and
    /// lifecycle state. No policy, worker registry, or connector lives here.
    ///
    /// Both stages are charged here. Callers that dispatch Decode only after
    /// Prefill completes use [`Self::admit_deferred`] instead.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn admit(
        &self,
        select: impl FnOnce(&Loads) -> Option<ObservedPdSelection>,
    ) -> Option<(ObservedPdSelection, PdAttempt)> {
        self.admit_with(
            |loads| select(loads).map(|selection| (selection, None)),
            true,
        )
    }

    /// Admission with Decode occupancy charged now or left to the deferred
    /// commit. A probe reserves nothing (`reserve_decode = false`): it takes a
    /// pair but starts no sequence, so booking Decode for it would flip the
    /// whole pool to request counts for the length of every probe.
    pub(super) fn admit_with(
        &self,
        select: impl FnOnce(&Loads) -> Option<(ObservedPdSelection, Option<KvRoutePrediction>)>,
        reserve_decode: bool,
    ) -> Option<(ObservedPdSelection, PdAttempt)> {
        let mut loads = self.loads.lock();
        let (selection, prediction) = select(&loads.active)?;
        let prefill = &selection.prefill;
        let decode = &selection.decode;
        let prompt = prompt_tokens(prefill);
        // Neither stage is charged until both selections have succeeded.
        let p = loads
            .active
            .entry((Stage::Prefill, prefill.endpoint.clone()))
            .or_default();
        let prefill_tokens = p.charge_prefill(prefill.new_prefill_tokens);
        p.publish(Stage::Prefill, &prefill.endpoint);
        let now = std::time::Instant::now();
        let (decode_endpoint, affinity, decode_state, pending_since) = if reserve_decode {
            let d = loads
                .active
                .entry((Stage::Decode, decode.endpoint.clone()))
                .or_default();
            d.pending_decode_requests += 1;
            match prompt {
                Some(tokens) => d.pending_decode_tokens += tokens,
                None => d.unknown_decode_requests += 1,
            }
            d.publish(Stage::Decode, &decode.endpoint);
            (
                Some(decode.endpoint.clone()),
                decode.affinity.clone(),
                DecodeState::Pending,
                Some(now),
            )
        } else {
            (None, None, DecodeState::Unbound, None)
        };
        let attempt = PdAttempt(Arc::new(AttemptInner {
            admitted_at: now,
            loads: self.loads.clone(),
            prefill: selection.prefill.endpoint.clone(),
            prefill_trace: selection.prefill_trace.clone(),
            observation: KvRouteAttempt::for_http(prediction, &prefill.endpoint.http_url),
            decode_prompt_tokens: prompt,
            state: Mutex::new(AttemptState {
                program_decode_permit: None,
                draining_prefill: false,
                draining_decode: false,
                prefill_worker: None,
                decode_worker: None,
                prefill: true,
                prefill_tokens,
                decode: decode_state,
                decode_endpoint,
                affinity,
                pending_since,
                held_kv: HeldKvState::default(),
                decode_trace: selection.decode_trace.clone(),
            }),
        }));
        Some((selection, attempt))
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn admit_deferred(
        &self,
        select: impl FnOnce(&Loads) -> Option<ObservedPdSelection>,
    ) -> Option<(ObservedPdSelection, PdAttempt)> {
        self.admit_with(
            |loads| select(loads).map(|selection| (selection, None)),
            false,
        )
    }

    /// Charge and bind the Decode stage chosen at dispatch time.
    ///
    /// The attempt state lock serializes this against the release paths: a
    /// concurrent drop either finishes first, so this finds a non-`Unbound`
    /// state and charges nothing, or it waits and then releases what was
    /// charged. Returns `None` when the attempt already left `Unbound` or the
    /// selector refused every candidate.
    pub(super) fn commit_decode(
        &self,
        attempt: &PdAttempt,
        select: impl FnOnce(&Loads) -> Option<ObservedStageDecision>,
    ) -> Option<StageDecision> {
        let inner = &attempt.0;
        let mut state = inner.state.lock();
        if state.decode != DecodeState::Unbound {
            return None;
        }
        let mut loads = self.loads.lock();
        let (decision, receipt) = select(&loads.active)?;
        let d = loads
            .active
            .entry((Stage::Decode, decision.endpoint.clone()))
            .or_default();
        d.pending_decode_requests += 1;
        // The request's logical context is the prompt it carries: shared prefix blocks are
        // counted once per request, never once per block and never once per sequence -
        // sequences share that copy, which is what makes this a physical KV approximation.
        match inner.decode_prompt_tokens {
            Some(tokens) => d.pending_decode_tokens += tokens,
            None => d.unknown_decode_requests += 1,
        }
        d.publish(Stage::Decode, &decision.endpoint);
        state.decode_endpoint = Some(decision.endpoint.clone());
        state.decode_trace = receipt.map(KvDecisionTrace::new);
        state.affinity = decision.affinity.clone();
        state.pending_since = Some(std::time::Instant::now());
        state.decode = DecodeState::Pending;
        metrics::histogram!("vllm_router_pd_decode_selection_gap_seconds")
            .record(inner.admitted_at.elapsed().as_secs_f64());
        Some(decision)
    }

    /// Admit a bound pair without an observation in CPU lifecycle tests.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn admit_bound(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
    ) -> PdAttempt {
        self.admit_program(prefill_worker, decode_worker, false, None)
    }

    /// Charge a P/D pair the caller already bound.
    ///
    /// Program scheduling picks the decode engine by affinity before dispatch,
    /// so it cannot go through policy selection, but its occupancy must stay
    /// visible to native admission and to `/metrics`. Transfer queued work to
    /// the active charge under the same lock.
    ///
    /// A local append uses D alone. Keep the selected P as a fallback without
    /// reporting execution, even transiently, until a remote retry owns P.
    pub(super) fn admit_program(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        local_append: bool,
        prefill_trace: Option<KvDecisionTrace>,
    ) -> PdAttempt {
        self.admit_program_if(
            prefill_worker,
            decode_worker,
            local_append,
            prefill_trace,
            None,
            ProgramWork::default(),
            |_, _| Some(()),
        )
        .expect("unreserved admission")
    }

    /// Hold the validator's evidence through the ledger commit. Release it
    /// before returning to the caller so no read pin crosses worker I/O.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit_program_if<G>(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        local_append: bool,
        prefill_trace: Option<KvDecisionTrace>,
        mut reservation: Option<QueuedPrefill>,
        mut work: ProgramWork,
        validate: impl FnOnce(&Loads, &mut Option<u64>) -> Option<G>,
    ) -> Option<PdAttempt> {
        let decode_prompt_tokens = work.context_tokens;
        let prefill = PdEndpoint::for_worker(prefill_worker.as_ref());
        let decode = PdEndpoint::for_worker(decode_worker.as_ref());
        if local_append {
            drop(reservation.take());
        }
        let guard;
        let prefill_tokens = {
            let mut loads = self.loads.lock();
            guard = validate(&loads.active, &mut work.missing_tokens)?;
            let prefill_tokens = if local_append {
                None
            } else {
                // Withdraw the original estimate, then charge the current one.
                if let Some(lease) = reservation.as_mut() {
                    lease.activate(&self.loads, &mut loads, &prefill_worker)?;
                }
                let p = loads
                    .active
                    .entry((Stage::Prefill, prefill.clone()))
                    .or_default();
                let charged = p.charge_prefill(work.missing_tokens);
                p.publish(Stage::Prefill, &prefill);
                charged
            };
            let d = loads
                .active
                .entry((Stage::Decode, decode.clone()))
                .or_default();
            d.pending_decode_requests += 1;
            match decode_prompt_tokens {
                Some(tokens) => d.pending_decode_tokens += tokens,
                None => d.unknown_decode_requests += 1,
            }
            d.publish(Stage::Decode, &decode);
            prefill_tokens
        };
        drop(guard);
        let attempt = PdAttempt(Arc::new(AttemptInner {
            admitted_at: std::time::Instant::now(),
            loads: self.loads.clone(),
            prefill,
            prefill_trace,
            observation: None,
            decode_prompt_tokens,
            state: Mutex::new(AttemptState {
                program_decode_permit: None,
                draining_prefill: false,
                draining_decode: false,
                prefill_worker: local_append.then(|| prefill_worker.clone()),
                decode_worker: None,
                prefill: !local_append,
                prefill_tokens,
                decode: DecodeState::Pending,
                decode_endpoint: Some(decode),
                affinity: None,
                pending_since: Some(std::time::Instant::now()),
                decode_trace: None,
                held_kv: HeldKvState::default(),
            }),
        }));
        attempt.attach_workers(prefill_worker, decode_worker);
        Some(attempt)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeState {
    /// Admitted without a decode commitment; nothing charged.
    Unbound,
    Pending,
    Active,
    Finished,
}

#[derive(Debug)]
struct AttemptState {
    program_decode_permit: Option<Arc<super::pd_request_gate::Permit>>,
    decode_trace: Option<KvDecisionTrace>,
    draining_prefill: bool,
    draining_decode: bool,
    // Attach and finish use the same lock, so delayed or duplicate attachment
    // cannot leave a charge that the attempt has already finished releasing.
    prefill_worker: Option<Arc<dyn Worker>>,
    decode_worker: Option<Arc<dyn Worker>>,
    prefill: bool,
    /// Current charge, initially the admission estimate and then the latest report.
    prefill_tokens: Option<u64>,
    decode: DecodeState,
    /// Committed decode endpoint; `None` while the commitment is deferred.
    decode_endpoint: Option<PdEndpoint>,
    /// Decode binding held alive until this attempt finishes.
    affinity: Option<Arc<AffinityRecord>>,
    /// When the decode slot was charged, for the pending histogram.
    pending_since: Option<std::time::Instant>,
    held_kv: HeldKvState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeOutcome {
    Success,
    Failure,
    Unobservable,
}

impl DecodeOutcome {
    pub(super) fn from_success(success: bool) -> Self {
        if success {
            Self::Success
        } else {
            Self::Failure
        }
    }
}

/// Independent of load accounting: releasing a charge says nothing about engine blocks.
#[derive(Debug, Default)]
struct HeldKvState {
    mode: Option<PdHeldKvMode>,
    decode_outcome: Option<DecodeOutcome>,
    recorded: bool,
    external_decode_outcome: bool,
    producer_succeeded: bool,
    body_eof: bool,
    unobservable_at_eof: bool,
}

impl HeldKvState {
    fn record_outcome(&mut self, outcome: DecodeOutcome) {
        self.decode_outcome.get_or_insert(outcome);
        self.report_outcome();
    }

    fn report_outcome(&mut self) {
        if self.recorded {
            return;
        }
        let Some(mode) = self.mode else { return };
        let result = match self.decode_outcome {
            None | Some(DecodeOutcome::Success) => return,
            Some(DecodeOutcome::Unobservable) => "unobservable",
            Some(DecodeOutcome::Failure) if mode == PdHeldKvMode::Transferred => "not_held",
            Some(DecodeOutcome::Failure) => "unsupported",
        };
        self.recorded = true;
        RouterMetrics::record_pd_held_kv(result);
        tracing::debug!(?mode, result, "Held KV outcome after completed Prefill");
    }
}

struct AttemptInner {
    observation: Option<Arc<KvRouteAttempt>>,
    admitted_at: std::time::Instant,
    loads: Arc<Mutex<ProgramLoads>>,
    prefill: PdEndpoint,
    prefill_trace: Option<KvDecisionTrace>,
    /// Prompt length this attempt will hold on a Decode engine, counted once per request:
    /// the request's sequences share one copy of those blocks. `None` when the prompt was
    /// never measured.
    decode_prompt_tokens: Option<u64>,

    /// Guards every stage transition and the decode fields below, so a commit
    /// and a release cannot interleave halfway through.
    // Acquire state before loads when an operation needs both. Admission holds
    // only loads and runs selection before constructing the attempt.
    state: Mutex<AttemptState>,
}

impl AttemptInner {
    fn record_decode_outcome(&self, outcome: DecodeOutcome) {
        let mut state = self.state.lock();
        if outcome == DecodeOutcome::Success && state.held_kv.external_decode_outcome {
            state.held_kv.producer_succeeded = true;
            if !state.held_kv.body_eof {
                return;
            }
        }
        state.held_kv.record_outcome(outcome);
    }

    fn decode_body_eof(&self, sse: &SseTracking) {
        let mut state = self.state.lock();
        let held = &mut state.held_kv;
        held.body_eof = true;
        if held.external_decode_outcome && !held.producer_succeeded {
            return;
        }
        // Only a clean EOF is ambiguous. A body error or early drop is a failure.
        held.record_outcome(match sse {
            _ if held.unobservable_at_eof => DecodeOutcome::Unobservable,
            SseTracking::Encoded => DecodeOutcome::Unobservable,
            SseTracking::Observe(observer) if observer.saw_oversized_frame() => {
                DecodeOutcome::Unobservable
            }
            _ => DecodeOutcome::Success,
        });
    }

    /// Tokens this attempt charged to a Decode engine, derived from the prompt length it
    /// recorded at admission. Deriving instead of mirroring removes two fields that had to
    /// stay in step with an immutable one.
    fn decode_charge(&self) -> u64 {
        self.decode_prompt_tokens.unwrap_or(0)
    }

    /// Whether this attempt charged as an unknown-length Decode request, which the release
    /// must undo exactly once.
    fn decode_unknown(&self) -> bool {
        self.decode_prompt_tokens.is_none()
    }
}

impl AttemptInner {
    fn finish_prefill(&self) {
        let mut state = self.state.lock();
        if !state.prefill {
            return;
        }
        let mut loads = self.loads.lock();
        let key = (Stage::Prefill, self.prefill.clone());
        if let Some(load) = loads.active.get_mut(&key) {
            load.release_prefill(state.prefill_tokens);
            load.publish(Stage::Prefill, &self.prefill);
            if load.idle() {
                loads.active.remove(&key);
            }
        }
        if let Some(worker) = state.prefill_worker.as_ref() {
            worker.decrement_load();
        }
        state.prefill = false;
    }

    fn begin_decode(&self) {
        let mut state = self.state.lock();
        if state.decode != DecodeState::Pending {
            return;
        }
        let Some(endpoint) = state.decode_endpoint.clone() else {
            return;
        };
        let mut loads = self.loads.lock();
        let load = loads
            .active
            .get_mut(&(Stage::Decode, endpoint.clone()))
            .expect("admitted decode");
        load.pending_decode_requests -= 1;
        load.active_decode_requests += 1;
        let tokens = self.decode_charge();
        load.pending_decode_tokens = load.pending_decode_tokens.saturating_sub(tokens);
        load.active_decode_tokens += tokens;
        load.publish(Stage::Decode, &endpoint);
        if let Some(since) = state.pending_since {
            metrics::histogram!("vllm_router_pd_decode_pending_seconds")
                .record(since.elapsed().as_secs_f64());
        }
        state.decode = DecodeState::Active;
    }

    fn finish_decode(&self) {
        let mut state = self.state.lock();
        match state.decode {
            DecodeState::Finished => return,
            // Nothing was charged, and closing the state here is what makes a
            // later commit fail instead of leaking a charge.
            DecodeState::Unbound => {
                state.decode = DecodeState::Finished;
                return;
            }
            DecodeState::Pending | DecodeState::Active => {}
        }
        let Some(endpoint) = state.decode_endpoint.clone() else {
            state.decode = DecodeState::Finished;
            return;
        };
        let mut loads = self.loads.lock();
        let key = (Stage::Decode, endpoint.clone());
        if let Some(load) = loads.active.get_mut(&key) {
            match state.decode {
                DecodeState::Pending => {
                    load.pending_decode_requests -= 1;
                    let tokens = self.decode_charge();
                    load.pending_decode_tokens = load.pending_decode_tokens.saturating_sub(tokens);
                }
                DecodeState::Active => {
                    load.active_decode_requests -= 1;
                    let tokens = self.decode_charge();
                    load.active_decode_tokens = load.active_decode_tokens.saturating_sub(tokens);
                }
                DecodeState::Unbound | DecodeState::Finished => unreachable!(),
            }
            // Undo the unknown-length charge too, or this attempt keeps the pool on
            // request counts after it has already finished.
            if self.decode_unknown() {
                load.unknown_decode_requests = load.unknown_decode_requests.saturating_sub(1);
            }
            load.publish(Stage::Decode, &endpoint);
            if load.idle() {
                loads.active.remove(&key);
            }
        }
        if let Some(worker) = state.decode_worker.as_ref() {
            worker.decrement_load();
        }
        state.pending_since = None;
        state.decode = DecodeState::Finished;
        let permit = state.program_decode_permit.take();
        drop(loads);
        drop(state);
        drop(permit);
    }
}

impl Drop for AttemptInner {
    fn drop(&mut self) {
        self.record_decode_outcome(DecodeOutcome::Failure);
        self.finish_prefill();
        self.finish_decode();
        // Restart the binding's idle clock after this attempt finishes.
        if let Some(record) = self.state.lock().affinity.take() {
            record.release_ref();
        }
    }
}

#[derive(Clone)]
pub struct PdAttempt(Arc<AttemptInner>);

/// A Program error body still owns P while the request releases its other leg.
/// Cancellation drops the body, its load and its single admission permit together.
pub(super) struct PendingPrefill {
    attempt: PdAttempt,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Drop for PendingPrefill {
    fn drop(&mut self) {
        self.attempt.finish_prefill();
    }
}

impl std::fmt::Debug for AttemptInner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AttemptInner")
            .field("prefill", &self.prefill)
            .field("state", &self.state)
            .finish()
    }
}

impl std::fmt::Debug for PdAttempt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, formatter)
    }
}

enum SseTracking {
    Disabled,
    Observe(super::sse::ErrorObserver),
    Encoded,
}

/// Body ownership releases D even when a producer still holds another clone
/// of the attempt handle. The last attempt clone separately cleans up P.
struct DecodeBodyGuard {
    attempt: PdAttempt,
    eof: bool,
    sse: SseTracking,
    cleanup: Option<(tokio::runtime::Handle, tokio::sync::oneshot::Receiver<()>)>,
}

impl Drop for DecodeBodyGuard {
    fn drop(&mut self) {
        if !self.eof {
            self.attempt.record_decode_outcome(DecodeOutcome::Failure);
        }
        if let Some((runtime, mut done)) = self.cleanup.take() {
            if matches!(
                done.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            ) {
                // The client may drop its response on a non-runtime thread.
                let _context = runtime.enter();
                self.attempt.drain_leg(Stage::Decode, done);
                return;
            }
        }
        self.attempt.finish_decode();
    }
}

impl PdAttempt {
    pub(super) fn hold_program_decode_permit(
        &self,
        permit: Option<Arc<super::pd_request_gate::Permit>>,
    ) {
        let mut state = self.0.state.lock();
        debug_assert!(state.program_decode_permit.is_none());
        state.program_decode_permit = permit;
    }

    pub(super) fn dispatch_span(&self, stage: KvDecisionStage) -> tracing::Span {
        if !crate::otel_trace::is_otel_enabled() {
            return tracing::Span::none();
        }
        let trace = match stage {
            KvDecisionStage::Regular => None,
            KvDecisionStage::Prefill => self.0.prefill_trace.clone(),
            KvDecisionStage::Decode => self.0.state.lock().decode_trace.clone(),
        };
        trace
            .as_ref()
            .map_or_else(tracing::Span::none, |trace| trace.dispatch_span(stage))
    }

    pub(super) fn prefill_token_charge(&self) -> Option<u64> {
        self.0.state.lock().prefill_tokens
    }

    pub(super) fn apply_prefill_progress(&self, remaining: u64) {
        let mut state = self.0.state.lock();
        if !state.prefill || state.prefill_tokens == Some(remaining) {
            return;
        }
        let mut loads = self.0.loads.lock();
        let Some(load) = loads
            .active
            .get_mut(&(Stage::Prefill, self.0.prefill.clone()))
        else {
            return;
        };
        if load.restate_prefill(state.prefill_tokens, remaining) {
            state.prefill_tokens = Some(remaining);
            load.publish(Stage::Prefill, &self.0.prefill);
        }
    }

    /// An internal cold retry abandons the preceding backend Prefill hold.
    pub(super) fn restart_prefill_hold(&self) {
        let mut state = self.0.state.lock();
        state.held_kv.record_outcome(DecodeOutcome::Failure);
        state.held_kv = HeldKvState::default();
    }

    /// Called only after a successful Prefill response was fully consumed.
    pub(super) fn prefill_completed(&self, mode: PdHeldKvMode) {
        let mut state = self.0.state.lock();
        state.held_kv.mode = Some(mode);
        state.held_kv.report_outcome();
    }

    pub(super) fn has_unreclaimable_hold(&self) -> bool {
        let state = self.0.state.lock();
        state
            .held_kv
            .mode
            .is_some_and(|mode| mode != PdHeldKvMode::Transferred)
            && state.held_kv.decode_outcome != Some(DecodeOutcome::Success)
    }

    pub(super) fn record_decode_outcome(&self, outcome: DecodeOutcome) {
        self.0.record_decode_outcome(outcome);
    }

    pub(super) fn mark_decode_unobservable_at_eof(&self) {
        self.0.state.lock().held_kv.unobservable_at_eof = true;
    }

    /// gRPC producer status, rather than transport EOF, decides success.
    pub(super) fn expect_decode_outcome(&self) {
        self.0.state.lock().held_kv.external_decode_outcome = true;
    }

    pub(super) fn kv_observation(&self) -> Option<&Arc<KvRouteAttempt>> {
        self.0.observation.as_ref()
    }
    pub(super) fn attach_workers(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
    ) {
        self.attach_prefill_worker(prefill_worker, false);
        self.attach_decode_worker(decode_worker);
    }

    pub(super) fn attach_prefill_worker(&self, prefill_worker: Arc<dyn Worker>, probe: bool) {
        let mut state = self.0.state.lock();
        if state.prefill && state.prefill_worker.is_none() {
            prefill_worker.increment_load();
            if !probe {
                prefill_worker.increment_processed();
            }
            state.prefill_worker = Some(prefill_worker);
        }
    }

    /// Register the decode worker once it is known. Deferred commitments learn
    /// it at dispatch time instead of at admission.
    pub(super) fn attach_decode_worker(&self, decode_worker: Arc<dyn Worker>) {
        let mut state = self.0.state.lock();
        if matches!(state.decode, DecodeState::Pending | DecodeState::Active)
            && state.decode_worker.is_none()
        {
            decode_worker.increment_load();
            decode_worker.increment_processed();
            state.decode_worker = Some(decode_worker);
        }
    }

    /// True until the decode stage is charged, i.e. for a deferred commitment.
    pub(super) fn decode_pending_commit(&self) -> bool {
        self.0.state.lock().decode == DecodeState::Unbound
    }

    /// Committed decode endpoint, or `None` while the commitment is deferred.
    pub(super) fn decode_endpoint(&self) -> Option<PdEndpoint> {
        self.0.state.lock().decode_endpoint.clone()
    }

    /// Inspect both stage loads with the expected pending Decode, or before a deferred commit.
    pub(super) fn check_decode_reservation(
        &self,
        reserved: Option<&PdEndpoint>,
        check: impl FnOnce(&Loads) -> bool,
    ) -> bool {
        let state = self.0.state.lock();
        state.prefill
            && matches!(state.decode, DecodeState::Pending | DecodeState::Unbound)
            && state.decode_endpoint.as_ref() == reserved
            && check(&self.0.loads.lock().active)
    }

    pub(super) fn activate_local_fallback(&self) -> bool {
        let mut state = self.0.state.lock();
        if state.prefill || !matches!(state.decode, DecodeState::Pending | DecodeState::Active) {
            return false;
        }
        let Some(worker) = state.prefill_worker.as_ref() else {
            return false;
        };
        let mut loads = self.0.loads.lock();
        let key = &self.0.prefill;
        let load = loads
            .active
            .entry((Stage::Prefill, key.clone()))
            .or_default();
        load.charge_prefill(None);
        load.publish(Stage::Prefill, key);
        worker.increment_load();
        worker.increment_processed();
        state.prefill = true;
        true
    }

    pub fn finish_prefill(&self) {
        self.0.finish_prefill();
    }
    pub(super) fn hold_prefill_body(
        &self,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> PendingPrefill {
        self.0.state.lock().draining_prefill = true;
        PendingPrefill {
            attempt: self.clone(),
            _permit: permit,
        }
    }
    pub fn begin_decode(&self) {
        self.0.begin_decode();
    }
    pub fn finish_decode(&self) {
        self.0.finish_decode();
    }
    /// Keep each leg charged until its own cleanup finishes.
    pub(super) fn drain_leg(
        &self,
        stage: Stage,
        pending: impl std::future::Future + Send + 'static,
    ) {
        match stage {
            Stage::Prefill => self.0.state.lock().draining_prefill = true,
            Stage::Decode => self.0.state.lock().draining_decode = true,
        }
        let attempt = self.clone();
        tokio::spawn(async move {
            drop(pending.await);
            match stage {
                Stage::Prefill => attempt.finish_prefill(),
                Stage::Decode => attempt.finish_decode(),
            }
        });
    }

    pub fn release(&self) {
        self.record_decode_outcome(DecodeOutcome::Failure);
        let (prefill, decode) = {
            let state = self.0.state.lock();
            (state.draining_prefill, state.draining_decode)
        };
        if !prefill {
            self.finish_prefill();
        }
        if !decode {
            self.finish_decode();
        }
    }

    pub fn track_response(self, response: axum::response::Response) -> axum::response::Response {
        if !response.status().is_success() {
            self.record_decode_outcome(DecodeOutcome::Failure);
        }
        let (track_decode, track_http_outcome) = {
            let state = self.0.state.lock();
            (
                state.decode == DecodeState::Active && !state.draining_decode,
                state.held_kv.mode.is_some() && !state.held_kv.external_decode_outcome,
            )
        };
        if !track_decode {
            self.release();
            return response;
        }
        let (parts, body) = response.into_parts();
        let sse = if !track_http_outcome || !header_utils::response_is_sse(&parts.headers) {
            SseTracking::Disabled
        } else if header_utils::response_is_encoded(&parts.headers) {
            SseTracking::Encoded
        } else {
            SseTracking::Observe(Default::default())
        };
        axum::response::Response::from_parts(parts, self.track_body_inner(body, sse))
    }

    /// Own occupancy through EOF, stream failure, or early client body drop.
    /// Capturing the guard in unfold's state also covers an unpolled body.
    pub fn track_body(self, body: Body) -> Body {
        self.track_body_inner(body, SseTracking::Disabled)
    }

    fn track_body_inner(self, body: Body, sse: SseTracking) -> Body {
        DecodeBodyGuard {
            eof: false,
            sse,
            attempt: self,
            cleanup: None,
        }
        .track(body)
    }

    /// Own D before the first poll, then transfer ownership to the stream.
    /// A collected response still releases immediately on a clean finish.
    pub(super) async fn program_decode(
        &self,
        rpc: impl std::future::Future<Output = axum::response::Response>,
    ) -> axum::response::Response {
        let (rpc, done) = crate::backend::grpc::track_leg(rpc);
        let mut guard = DecodeBodyGuard {
            eof: false,
            sse: SseTracking::Disabled,
            attempt: self.clone(),
            cleanup: Some((tokio::runtime::Handle::current(), done)),
        };
        let response = rpc.await;
        if response
            .extensions()
            .get::<crate::backend::grpc::GrpcStreamTask>()
            .is_some()
        {
            self.expect_decode_outcome();
            response.map(|body| guard.track(body))
        } else {
            guard.eof = true;
            self.record_decode_outcome(DecodeOutcome::from_success(response.status().is_success()));
            response
        }
    }
}

impl DecodeBodyGuard {
    fn track(self, body: Body) -> Body {
        let stream = futures_util::stream::unfold(
            (body.into_data_stream(), Some(self)),
            |(mut stream, mut guard)| async move {
                let chunk = stream.next().await;
                if let Some(active) = guard.as_mut() {
                    match &chunk {
                        Some(Ok(bytes)) => {
                            if let SseTracking::Observe(observer) = &mut active.sse {
                                if observer.observe(bytes) {
                                    active.attempt.record_decode_outcome(DecodeOutcome::Failure);
                                    active.sse = SseTracking::Disabled;
                                }
                            }
                        }
                        Some(Err(_)) => {
                            guard.take();
                        }
                        None => {
                            active.attempt.0.decode_body_eof(&active.sse);
                            active.eof = true;
                        }
                    }
                }
                Some((chunk?, (stream, guard)))
            },
        );
        Body::from_stream(stream)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod held_kv_tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use axum::response::IntoResponse;
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn admit(manager: &PdLoadManager) -> PdAttempt {
        manager.admit_bound(
            Arc::new(BasicWorker::new(
                "http://p".into(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )),
            Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode)),
        )
    }

    fn count(handle: &PrometheusHandle, result: &str) -> usize {
        let prefix = format!("vllm_router_pd_held_kv_total{{result=\"{result}\"}} ");
        handle
            .render()
            .lines()
            .find_map(|line| {
                line.strip_prefix(&prefix)
                    .and_then(|value| value.parse().ok())
            })
            .unwrap_or(0)
    }

    #[test]
    fn held_kv_cleanup_is_once_and_never_fabricates_release() {
        for mode in [
            PdHeldKvMode::Unknown,
            PdHeldKvMode::Prefill,
            PdHeldKvMode::Transferred,
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _local = metrics::set_default_local_recorder(&recorder);
            let manager = PdLoadManager::default();
            let attempt = admit(&manager);
            let other = admit(&manager);
            attempt.prefill_completed(mode);
            attempt.finish_prefill();
            let clone = attempt.clone();
            attempt.release();
            clone.release();
            drop(attempt);
            drop(clone);
            let expected = if mode == PdHeldKvMode::Transferred {
                "not_held"
            } else {
                "unsupported"
            };
            assert_eq!(count(&handle, expected), 1);
            assert_eq!(count(&handle, "released"), 0);
            assert_eq!(count(&handle, "failed"), 0);
            assert_eq!(
                manager
                    .snapshot()
                    .values()
                    .map(|load| load.pending_decode_requests)
                    .sum::<usize>(),
                1
            );
            drop(other);
            assert!(manager.snapshot().is_empty());
        }
    }

    #[test]
    fn load_cleanup_does_not_imply_completed_prefill() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _local = metrics::set_default_local_recorder(&recorder);
        let manager = PdLoadManager::default();
        let attempt = admit(&manager);
        attempt.release();
        assert_eq!(count(&handle, "unsupported"), 0);
        // Concurrent P can complete after D has already failed.
        attempt.prefill_completed(PdHeldKvMode::Unknown);
        assert_eq!(count(&handle, "unsupported"), 1);
        drop(attempt);
        assert_eq!(count(&handle, "unsupported"), 1);
    }

    #[test]
    fn internal_prefill_retry_reports_the_abandoned_hold_once() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _local = metrics::set_default_local_recorder(&recorder);
        let manager = PdLoadManager::default();
        let attempt = admit(&manager);
        attempt.prefill_completed(PdHeldKvMode::Prefill);
        attempt.restart_prefill_hold();
        assert_eq!(count(&handle, "unsupported"), 1);
        attempt.prefill_completed(PdHeldKvMode::Prefill);
        attempt.release();
        attempt.release();
        drop(attempt);
        assert_eq!(count(&handle, "unsupported"), 2);
        assert!(manager.snapshot().is_empty());
    }

    #[tokio::test]
    async fn encoded_sse_eof_is_unobservable_and_preserves_the_response() {
        // gzip of "event: error\ndata: {}\n\n"
        const ENCODED: &[u8] = &[
            31, 139, 8, 0, 0, 0, 0, 0, 2, 3, 75, 45, 75, 205, 43, 177, 82, 72, 45, 42, 202, 47,
            226, 74, 73, 44, 73, 180, 82, 168, 174, 229, 226, 2, 0, 66, 11, 184, 156, 23, 0, 0, 0,
        ];
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _local = metrics::set_default_local_recorder(&recorder);
        let manager = PdLoadManager::default();
        let attempt = admit(&manager);
        attempt.prefill_completed(PdHeldKvMode::Prefill);
        attempt.finish_prefill();
        attempt.begin_decode();
        let response = axum::response::Response::builder()
            .header("content-type", "text/event-stream; charset=utf-8")
            .header("content-encoding", "gzip")
            .body(Body::from(ENCODED))
            .unwrap();
        let response = attempt.clone().track_response(response);
        assert_eq!(response.headers()["content-encoding"], "gzip");
        assert_eq!(count(&handle, "unobservable"), 0);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), ENCODED);
        assert!(manager.snapshot().is_empty());
        assert_eq!(
            attempt.0.state.lock().held_kv.decode_outcome,
            Some(DecodeOutcome::Unobservable)
        );
        drop(attempt);
        assert_eq!(count(&handle, "unobservable"), 1);
        assert_eq!(count(&handle, "unsupported"), 0);
    }

    #[tokio::test]
    async fn oversized_sse_is_unobservable_at_eof_unless_a_later_frame_fails() {
        for (suffix, expected) in [
            ("", DecodeOutcome::Unobservable),
            ("event: error\ndata: {}\n\n", DecodeOutcome::Failure),
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _local = metrics::set_default_local_recorder(&recorder);
            let manager = PdLoadManager::default();
            let attempt = admit(&manager);
            attempt.prefill_completed(PdHeldKvMode::Prefill);
            attempt.finish_prefill();
            attempt.begin_decode();

            let body = format!(
                "event: error\ndata: {}\n\n{suffix}",
                "x".repeat(1024 * 1024)
            );
            let response = ([("content-type", "text/event-stream")], body.clone()).into_response();
            let response = attempt.clone().track_response(response);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(bytes, body);
            assert!(manager.snapshot().is_empty());
            assert_eq!(
                attempt.0.state.lock().held_kv.decode_outcome,
                Some(expected)
            );
            drop(attempt);
            assert_eq!(
                count(&handle, "unobservable"),
                usize::from(expected == DecodeOutcome::Unobservable)
            );
            assert_eq!(
                count(&handle, "unsupported"),
                usize::from(expected == DecodeOutcome::Failure)
            );
        }
    }

    #[tokio::test]
    async fn held_kv_tracks_eof_failure_and_unpolled_body_drop() {
        for terminal in [
            "success",
            "drop",
            "error",
            "encoded_drop",
            "encoded_error",
            "http_error",
            "grpc_failure",
            "grpc_success",
            "grpc_drop",
            "sse_error",
            "sse_abort",
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _local = metrics::set_default_local_recorder(&recorder);
            let manager = PdLoadManager::default();
            let attempt = admit(&manager);
            attempt.prefill_completed(PdHeldKvMode::Prefill);
            attempt.finish_prefill();
            attempt.begin_decode();
            if terminal.starts_with("grpc_") {
                attempt.expect_decode_outcome();
                if terminal != "grpc_failure" {
                    attempt.record_decode_outcome(DecodeOutcome::Success);
                }
            }
            let mut response = match terminal {
                "sse_abort" => (
                    [
                        ("content-type", "text/event-stream"),
                        ("content-encoding", "identity"),
                    ],
                    "data: {\"choices\":[{\"finish_reason\":\"abort\"}]}\n\ndata: [DONE]\n\n",
                )
                    .into_response(),
                "sse_error" => (
                    [("content-type", "text/event-stream")],
                    Body::from_stream(futures_util::stream::iter(
                        b"data: {\"error\":{\"message\":\"decode failed\"}}\n\n"
                            .iter()
                            .map(|byte| {
                                Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(&[*byte]))
                            }),
                    )),
                )
                    .into_response(),
                "error" | "encoded_error" => {
                    Body::from_stream(futures_util::stream::iter([Err::<bytes::Bytes, _>(
                        std::io::Error::other("broken decode"),
                    )]))
                    .into_response()
                }
                "http_error" => (axum::http::StatusCode::BAD_GATEWAY, "failed").into_response(),
                _ => "done".into_response(),
            };
            if terminal.starts_with("encoded_") {
                let headers = response.headers_mut();
                headers.insert("content-type", "text/event-stream".parse().unwrap());
                headers.insert("content-encoding", "gzip".parse().unwrap());
            }
            let response = attempt.clone().track_response(response);
            if terminal.ends_with("drop") {
                drop(response);
            } else {
                let result = axum::body::to_bytes(response.into_body(), usize::MAX).await;
                assert_eq!(
                    result.is_err(),
                    matches!(terminal, "error" | "encoded_error")
                );
            }
            if terminal == "grpc_failure" {
                // Transport EOF cannot mask a producer-reported error.
                assert_eq!(count(&handle, "unsupported"), 0);
                attempt.record_decode_outcome(DecodeOutcome::Failure);
            }
            drop(attempt);
            assert_eq!(count(&handle, "unobservable"), 0, "{terminal}");
            assert_eq!(
                count(&handle, "unsupported"),
                usize::from(terminal != "success" && terminal != "grpc_success"),
                "{terminal}"
            );
            assert!(manager.snapshot().is_empty());
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use std::fmt;

    #[test]
    fn local_prefill_holds_validation_until_decode_is_charged() {
        struct PricePin<'a> {
            manager: &'a PdLoadManager,
            endpoint: PdEndpoint,
            released: &'a std::cell::Cell<bool>,
        }
        impl Drop for PricePin<'_> {
            fn drop(&mut self) {
                let loads = self
                    .manager
                    .loads
                    .try_lock()
                    .expect("pin dropped before commit");
                let sample = &loads.active[&(Stage::Decode, self.endpoint.clone())];
                assert_eq!(
                    (sample.pending_decode_requests, sample.pending_decode_tokens),
                    (1, 42)
                );
                self.released.set(true);
            }
        }

        let manager = PdLoadManager::default();
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://p".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode));
        let work = ProgramWork {
            context_tokens: Some(42),
            ..Default::default()
        };
        assert!(manager
            .admit_program_if(
                prefill.clone(),
                decode.clone(),
                true,
                None,
                None,
                work,
                |_, _| None::<()>,
            )
            .is_none());
        assert!(manager.snapshot().is_empty());
        let released = std::cell::Cell::new(false);
        let endpoint = PdEndpoint::for_worker(decode.as_ref());
        let attempt = manager
            .admit_program_if(prefill, decode, true, None, None, work, |_, _| {
                Some(PricePin {
                    manager: &manager,
                    endpoint,
                    released: &released,
                })
            })
            .unwrap();
        assert!(released.get(), "pin must not survive into worker I/O");
        drop(attempt);
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn bound_pair_without_trace_releases_only_its_own_load() {
        let manager = PdLoadManager::default();
        let prefill: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://prefill.invalid:8000".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let decode: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://decode.invalid:8000".into(),
            WorkerType::Decode,
        ));
        let first = manager.admit_bound(prefill.clone(), decode.clone());
        let second = manager.admit_bound(prefill.clone(), decode.clone());
        assert_eq!((prefill.load(), decode.load()), (2, 2));
        assert!(first.0.prefill_trace.is_none());
        assert!(first.0.state.lock().decode_trace.is_none());

        drop(first);
        assert_eq!((prefill.load(), decode.load()), (1, 1));
        let remaining = manager.snapshot();
        let prefill_load = remaining
            .get(&(Stage::Prefill, PdEndpoint::for_worker(prefill.as_ref())))
            .unwrap();
        assert_eq!(prefill_load.prefill_requests, 1);
        assert_eq!(prefill_load.unknown_prefill_requests, 1);
        let decode_load = remaining
            .get(&(Stage::Decode, PdEndpoint::for_worker(decode.as_ref())))
            .unwrap();
        assert_eq!(decode_load.pending_decode_requests, 1);
        assert_eq!(decode_load.unknown_decode_requests, 1);

        drop(second);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn each_stage_accounts_for_its_real_worker_once() {
        let p: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://p".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let d: Arc<dyn Worker> = Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode));
        let manager = PdLoadManager::default();
        let attempt = manager.admit_bound(p.clone(), d.clone());
        attempt.attach_workers(p.clone(), d.clone());
        assert_eq!((p.load(), d.load()), (1, 1));
        attempt.finish_prefill();
        assert_eq!((p.load(), d.load()), (0, 1));
        attempt.release();
        attempt.attach_workers(p.clone(), d.clone());
        assert_eq!((p.load(), d.load()), (0, 0));
        assert_eq!((p.processed_requests(), d.processed_requests()), (1, 1));
    }

    #[test]
    fn local_append_accounts_prefill_only_while_the_fallback_runs() {
        use crate::core::{BasicWorker, WorkerType};
        let p: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://p".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        let d: Arc<dyn Worker> = Arc::new(BasicWorker::new("http://d".into(), WorkerType::Decode));
        let manager = PdLoadManager::default();
        let attempt = manager.admit_program(p.clone(), d.clone(), true, None);
        attempt.begin_decode();
        assert_eq!((p.load(), p.processed_requests(), d.load()), (0, 0, 1));
        assert!(attempt.activate_local_fallback());
        assert!(!attempt.activate_local_fallback());
        assert_eq!((p.load(), p.processed_requests(), d.load()), (1, 1, 1));
        attempt.finish_prefill();
        assert_eq!((p.load(), d.load()), (0, 1));
        attempt.release();
        assert!(!attempt.activate_local_fallback());
        assert_eq!((p.load(), d.load()), (0, 0));
    }

    // Simple custom error for testing error chains
    #[derive(Debug)]
    struct TestError {
        msg: String,
        source: Option<Box<dyn std::error::Error>>,
    }

    impl fmt::Display for TestError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}", self.msg)
        }
    }

    impl std::error::Error for TestError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source.as_deref()
        }
    }

    #[test]
    fn test_error_chain_single_error() {
        let err = TestError {
            msg: "something broke".into(),
            source: None,
        };
        assert_eq!(error_chain(&err), "something broke");
    }

    #[test]
    fn test_error_chain_nested_errors() {
        let inner = TestError {
            msg: "root cause".into(),
            source: None,
        };
        let outer = TestError {
            msg: "outer error".into(),
            source: Some(Box::new(inner)),
        };
        assert_eq!(error_chain(&outer), "outer error caused by: root cause");
    }

    #[test]
    fn test_error_chain_triple_nested() {
        let root = TestError {
            msg: "connection reset".into(),
            source: None,
        };
        let middle = TestError {
            msg: "HTTP send failed".into(),
            source: Some(Box::new(root)),
        };
        let top = TestError {
            msg: "prefill request failed".into(),
            source: Some(Box::new(middle)),
        };
        assert_eq!(
            error_chain(&top),
            "prefill request failed caused by: HTTP send failed caused by: connection reset"
        );
    }
}
