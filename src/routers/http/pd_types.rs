use crate::core::Worker;
use crate::kv_decision::{KvDecisionReceipt, KvDecisionStage, KvDecisionTrace};
use crate::kv_index::observation::KvRouteAttempt;
use crate::kv_index::KvRoutePrediction;
use crate::policies::{
    AffinityKey, AffinityRecord, ObservedPrefillWork, PdWorkPrices, RequestHeaders,
    ValidatedWorkPrices,
};
use axum::body::Body;
use futures_util::StreamExt;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PdEndpoint {
    pub http_url: String,
    pub dp_rank: Option<usize>,
}

impl PdEndpoint {
    pub(super) fn for_worker(worker: &dyn Worker) -> Self {
        Self {
            http_url: worker.base_url().to_owned(),
            dp_rank: worker.dp_rank(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Stage {
    Prefill,
    Decode,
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

/// Admission state. Dispatch timestamps remain private to the ledger so the
/// public load sample can be constructed without knowledge of routing internals.
#[derive(Debug, Default, Clone)]
pub(super) struct Loads {
    samples: HashMap<(Stage, PdEndpoint), PdLoadSample>,
    decode_dispatches: HashMap<PdEndpoint, Instant>,
}

impl Loads {
    pub(super) fn last_decode_dispatch_at(&self, endpoint: &PdEndpoint) -> Option<Instant> {
        self.decode_dispatches.get(endpoint).copied()
    }
}

impl std::ops::Deref for Loads {
    type Target = HashMap<(Stage, PdEndpoint), PdLoadSample>;

    fn deref(&self) -> &Self::Target {
        &self.samples
    }
}

impl std::ops::DerefMut for Loads {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.samples
    }
}

impl IntoIterator for Loads {
    type Item = ((Stage, PdEndpoint), PdLoadSample);
    type IntoIter = std::collections::hash_map::IntoIter<(Stage, PdEndpoint), PdLoadSample>;

    fn into_iter(self) -> Self::IntoIter {
        self.samples.into_iter()
    }
}

impl FromIterator<((Stage, PdEndpoint), PdLoadSample)> for Loads {
    fn from_iter<T: IntoIterator<Item = ((Stage, PdEndpoint), PdLoadSample)>>(iter: T) -> Self {
        Self {
            samples: iter.into_iter().collect(),
            ..Self::default()
        }
    }
}

impl<const N: usize> From<[((Stage, PdEndpoint), PdLoadSample); N]> for Loads {
    fn from(samples: [((Stage, PdEndpoint), PdLoadSample); N]) -> Self {
        samples.into_iter().collect()
    }
}

/// Backend-effective tokens prepared outside the admission transaction.
#[derive(Debug, Clone)]
pub struct PdPrefillInput {
    pub prompts: Option<Arc<[Vec<u32>]>>,
    pub(crate) image: Option<crate::kv_index::request_hash::ImagePrefix>,
    pub allow_credit: bool,
    pub fallback_reason: Option<&'static str>,
}

#[derive(Clone, Copy)]
pub(super) enum StagePricing<'a> {
    Prepared(&'a PdWorkPrices),
    Validated(&'a ValidatedWorkPrices<'a>),
}

/// Token inputs are keyed by the P base URL: each backend renders its own
/// effective input, so different tokenizer/template configurations never mix.
#[derive(Clone)]
pub struct PdRequestContext<'a> {
    pub worker_pairs: Option<&'a HashSet<(PdEndpoint, PdEndpoint)>>,
    /// Optional stage-specific pressure observations; selection performs no I/O.
    pub(crate) pressure: Option<&'a dyn crate::policies::cache_pressure::PressureReader>,
    pub prefill_inputs: Option<&'a HashMap<String, PdPrefillInput>>,
    pub model_id: Option<&'a str>,
    pub legacy_policy_input: Option<&'a str>,
    pub(crate) prefill_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub(crate) decode_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub headers: Option<&'a RequestHeaders>,
    /// Stable session identity for the optional kv_aware decode binding.
    /// Resolved at request entry, only when the affinity switch is on;
    /// `None` selects per request on both stages.
    pub affinity_key: Option<AffinityKey>,
    /// Borrowed LoRA name from the request; used for Decode binding only with an eligible affinity key.
    pub lora_name: Option<&'a str>,
    /// Request cache salt scoping the binding digest.
    pub cache_salt: Option<&'a str>,
    /// Prefill work per candidate, validated before admission ranks the workers.
    pub(super) prefill_pricing: Option<StagePricing<'a>>,
    /// Marginal Decode context per candidate, validated at its own commit.
    pub(super) decode_pricing: Option<StagePricing<'a>>,
    pub route: &'a str,
    /// True when this admission is a health probe: it takes a pair but starts
    /// no sequence, so it must not reserve Decode occupancy.
    pub probe: bool,
    /// `DecodeFit` only estimates one sequence. Requests with `n` or `best_of`
    /// greater than one use the ordinary policy until aggregate admission is modeled.
    pub decode_fit_single_sequence: bool,
}

impl<'a> StagePricing<'a> {
    /// The caller keeps the guard slot outside the selection callback so it
    /// outlives both the callback and the ledger write.
    pub(super) fn validate<'b>(
        self,
        workers: &[Arc<dyn Worker>],
        validated: &'b mut Option<ValidatedWorkPrices<'a>>,
    ) -> StagePricing<'b>
    where
        'a: 'b,
    {
        if let Self::Prepared(prices) = self {
            StagePricing::Validated(validated.insert(prices.validate(workers)))
        } else {
            self
        }
    }
}

impl PdRequestContext<'_> {
    pub(super) fn prefill_work(&self, worker_url: &str) -> Option<ObservedPrefillWork> {
        match self.prefill_pricing {
            Some(StagePricing::Validated(prices)) => prices.prefill_work(worker_url),
            _ => None,
        }
    }

    pub(super) fn prefill_prediction(&self, worker_url: &str) -> Option<KvRoutePrediction> {
        match self.prefill_pricing {
            Some(StagePricing::Validated(prices)) => prices.prefill_prediction(worker_url),
            _ => None,
        }
    }

    pub(super) fn validated_decode_prices(&self) -> Option<&ValidatedWorkPrices<'_>> {
        match self.decode_pricing {
            Some(StagePricing::Validated(prices)) => Some(prices),
            _ => None,
        }
    }
}

/// Prompt tokens a Prefill decision established, including credited prefix.
fn prompt_tokens(prefill: &StageDecision) -> Option<u64> {
    prefill
        .new_prefill_tokens
        .map(|new| new.saturating_add(prefill.credited_prefix_tokens.unwrap_or(0)))
}

#[derive(Debug, Clone)]
pub struct StageDecision {
    pub fallback_reason: Option<&'static str>,
    pub credited_prefix_tokens: Option<u64>,
    pub worker_index: usize,
    pub endpoint: PdEndpoint,
    pub score: Option<f64>,
    /// Immutable token work charged to this attempt after KV credit.
    pub new_prefill_tokens: Option<u64>,
    /// How session affinity shaped this stage's choice: bind / sticky_hit /
    /// no_session / capacity_bypass, set only while the switch is on.
    pub affinity_outcome: Option<&'static str>,
    /// Held binding reference for this stage's decision; the admission
    /// attempt releases it on cleanup.
    pub affinity: Option<Arc<AffinityRecord>>,
}

#[derive(Debug, Clone)]
pub struct PdSelection {
    pub prefill: StageDecision,
    pub decode: StageDecision,
}

// Keep tracing internal so downstream code can still construct and
// destructure StageDecision and PdSelection without observation fields.
pub(super) type ObservedStageDecision = (StageDecision, Option<KvDecisionReceipt>);

#[derive(Debug, Clone)]
pub(super) struct ObservedPdSelection {
    pub prefill: StageDecision,
    pub decode: StageDecision,
    pub prefill_trace: Option<KvDecisionTrace>,
    pub decode_trace: Option<KvDecisionTrace>,
}

#[derive(Debug, Default)]
pub struct PdLoadManager {
    loads: Arc<Mutex<Loads>>,
    track_decode_dispatch: bool,
}

impl PdLoadManager {
    pub(super) fn new(track_decode_dispatch: bool) -> Self {
        Self {
            track_decode_dispatch,
            ..Self::default()
        }
    }

    /// Prefill request counts for these workers, copied under the admission lock.
    ///
    /// Program prefill calls this before policy selection. Discovery rebuilds
    /// the worker object every turn, so the object-local counter is not the
    /// in-flight signal.
    pub(super) fn prefill_loads(&self, workers: &[Arc<dyn Worker>]) -> Vec<usize> {
        let loads = self.loads.lock();
        workers
            .iter()
            .map(|worker| {
                loads
                    .get(&(Stage::Prefill, PdEndpoint::for_worker(worker.as_ref())))
                    .copied()
                    .unwrap_or_default()
                    .occupancy(Stage::Prefill)
            })
            .collect()
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn snapshot(&self) -> Loads {
        self.loads
            .lock()
            .iter()
            .filter(|(_, sample)| !sample.idle())
            .map(|(key, sample)| (key.clone(), *sample))
            .collect()
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn last_decode_dispatch_at(&self, endpoint: &PdEndpoint) -> Option<Instant> {
        self.loads.lock().last_decode_dispatch_at(endpoint)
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
        if self.track_decode_dispatch {
            prune_idle_decode_dispatches(&mut loads);
        }
        let (selection, prediction) = select(&loads)?;
        let prefill = &selection.prefill;
        let decode = &selection.decode;
        let prompt = prompt_tokens(prefill);
        // Neither stage is charged until both selections have succeeded.
        let p = loads
            .entry((Stage::Prefill, prefill.endpoint.clone()))
            .or_default();
        let prefill_tokens = p.charge_prefill(prefill.new_prefill_tokens);
        p.publish(Stage::Prefill, &prefill.endpoint);
        let now = std::time::Instant::now();
        let (decode_endpoint, affinity, decode_state, pending_since) = if reserve_decode {
            let d = loads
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
            track_decode_dispatch: self.track_decode_dispatch,
            prefill: selection.prefill.endpoint.clone(),
            prefill_trace: selection.prefill_trace.clone(),
            prefill_worker: Mutex::new(None),
            decode_worker: Mutex::new(None),
            observation: KvRouteAttempt::for_http(prediction, &prefill.endpoint.http_url),
            decode_prompt_tokens: prompt,
            state: Mutex::new(AttemptState {
                draining_prefill: false,
                draining_decode: false,
                prefill: true,
                prefill_tokens,
                decode: decode_state,
                decode_endpoint,
                affinity,
                pending_since,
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
        if self.track_decode_dispatch {
            prune_idle_decode_dispatches(&mut loads);
        }
        let (decision, receipt) = select(&loads)?;
        let d = loads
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
        self.admit_bound_with_trace(prefill_worker, decode_worker, None)
    }

    /// Charge a P/D pair the caller already bound.
    ///
    /// Program scheduling picks the decode engine by affinity before dispatch,
    /// so it cannot go through policy selection, but its occupancy must stay
    /// visible to native admission and to `/metrics`. The prefill token count is
    /// unknown here, so the attempt is charged as an unknown-size prefill.
    pub(super) fn admit_bound_with_trace(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
        prefill_trace: Option<KvDecisionTrace>,
    ) -> PdAttempt {
        let prefill = PdEndpoint::for_worker(prefill_worker.as_ref());
        let decode = PdEndpoint::for_worker(decode_worker.as_ref());
        {
            let mut loads = self.loads.lock();
            if self.track_decode_dispatch {
                prune_idle_decode_dispatches(&mut loads);
            }
            let p = loads.entry((Stage::Prefill, prefill.clone())).or_default();
            p.charge_prefill(None);
            p.publish(Stage::Prefill, &prefill);
            let d = loads.entry((Stage::Decode, decode.clone())).or_default();
            d.pending_decode_requests += 1;
            d.unknown_decode_requests += 1;
            d.publish(Stage::Decode, &decode);
        }
        let attempt = PdAttempt(Arc::new(AttemptInner {
            admitted_at: std::time::Instant::now(),
            loads: self.loads.clone(),
            track_decode_dispatch: self.track_decode_dispatch,
            prefill,
            prefill_trace,
            prefill_worker: Mutex::new(None),
            decode_worker: Mutex::new(None),
            observation: None,
            // The prompt length is unknown here, so the Decode charge is
            // unknown too and the pool stays on request counts for this
            // attempt.
            decode_prompt_tokens: None,
            state: Mutex::new(AttemptState {
                draining_prefill: false,
                draining_decode: false,
                prefill: true,
                prefill_tokens: None,
                decode: DecodeState::Pending,
                decode_endpoint: Some(decode),
                affinity: None,
                pending_since: Some(std::time::Instant::now()),
                decode_trace: None,
            }),
        }));
        attempt.attach_workers(prefill_worker, decode_worker);
        attempt
    }
}

fn prune_idle_decode_dispatches(loads: &mut Loads) {
    const DISPATCH_RETENTION: Duration = Duration::from_millis(2_000);
    loads.decode_dispatches.retain(|endpoint, at| {
        let active = loads
            .samples
            .get(&(Stage::Decode, endpoint.clone()))
            .is_some_and(|sample| !sample.idle());
        active || at.elapsed() <= DISPATCH_RETENTION
    });
    let dispatches = &loads.decode_dispatches;
    loads.samples.retain(|(stage, endpoint), sample| {
        !sample.idle() || (*stage == Stage::Decode && dispatches.contains_key(endpoint))
    });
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
    decode_trace: Option<KvDecisionTrace>,
    draining_prefill: bool,
    draining_decode: bool,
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
}

struct AttemptInner {
    track_decode_dispatch: bool,
    observation: Option<Arc<KvRouteAttempt>>,
    admitted_at: std::time::Instant,
    loads: Arc<Mutex<Loads>>,
    prefill: PdEndpoint,
    prefill_trace: Option<KvDecisionTrace>,
    prefill_worker: Mutex<Option<Arc<dyn Worker>>>,
    decode_worker: Mutex<Option<Arc<dyn Worker>>>,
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
        if let Some(load) = loads.get_mut(&key) {
            load.release_prefill(state.prefill_tokens);
            load.publish(Stage::Prefill, &self.prefill);
            if load.idle() {
                loads.remove(&key);
            }
        }
        if let Some(worker) = self.prefill_worker.lock().as_ref() {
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
        if self.track_decode_dispatch {
            loads
                .decode_dispatches
                .insert(endpoint.clone(), Instant::now());
        }
        let load = loads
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
        if let Some(load) = loads.get_mut(&key) {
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
            if load.idle() && !loads.decode_dispatches.contains_key(&endpoint) {
                loads.remove(&key);
            }
        }
        if let Some(worker) = self.decode_worker.lock().as_ref() {
            worker.decrement_load();
        }
        state.pending_since = None;
        state.decode = DecodeState::Finished;
    }
}

impl Drop for AttemptInner {
    fn drop(&mut self) {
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

/// Body ownership releases D even when a producer still holds another clone
/// of the attempt handle. The last attempt clone separately cleans up P.
struct DecodeBodyGuard(PdAttempt);

impl Drop for DecodeBodyGuard {
    fn drop(&mut self) {
        self.0.finish_decode();
    }
}

impl PdAttempt {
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
        let Some(load) = loads.get_mut(&(Stage::Prefill, self.0.prefill.clone())) else {
            return;
        };
        if load.restate_prefill(state.prefill_tokens, remaining) {
            state.prefill_tokens = Some(remaining);
            load.publish(Stage::Prefill, &self.0.prefill);
        }
    }

    pub(super) fn kv_observation(&self) -> Option<&Arc<KvRouteAttempt>> {
        self.0.observation.as_ref()
    }
    pub(super) fn attach_workers(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
    ) {
        self.attach_prefill_worker(prefill_worker);
        self.attach_decode_worker(decode_worker);
    }

    pub(super) fn attach_prefill_worker(&self, prefill_worker: Arc<dyn Worker>) {
        prefill_worker.increment_load();
        *self.0.prefill_worker.lock() = Some(prefill_worker);
    }

    /// Register the decode worker once it is known. Deferred commitments learn
    /// it at dispatch time instead of at admission.
    pub(super) fn attach_decode_worker(&self, decode_worker: Arc<dyn Worker>) {
        decode_worker.increment_load();
        *self.0.decode_worker.lock() = Some(decode_worker);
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
            && check(&self.0.loads.lock())
    }

    pub fn finish_prefill(&self) {
        self.0.finish_prefill();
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
        let track_decode = {
            let state = self.0.state.lock();
            state.decode == DecodeState::Active && !state.draining_decode
        };
        if !track_decode {
            self.release();
            return response;
        }
        let (parts, body) = response.into_parts();
        axum::response::Response::from_parts(parts, self.track_body(body))
    }

    /// Own occupancy through EOF, stream failure, or early client body drop.
    /// Capturing the guard in unfold's state also covers an unpolled body.
    pub fn track_body(self, body: Body) -> Body {
        let stream = futures_util::stream::unfold(
            (body.into_data_stream(), DecodeBodyGuard(self)),
            |(mut stream, attempt)| async move {
                match stream.next().await {
                    Some(Ok(bytes)) => Some((Ok(bytes), (stream, attempt))),
                    Some(Err(error)) => {
                        attempt.0.finish_decode();
                        Some((Err(error), (stream, attempt)))
                    }
                    None => {
                        attempt.0.finish_decode();
                        None
                    }
                }
            },
        );
        Body::from_stream(stream)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use std::fmt;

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
