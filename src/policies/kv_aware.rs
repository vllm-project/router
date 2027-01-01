//! Exact KV-placement and live-load aware worker selection.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use foldhash::{HashMap as WorkerMap, HashMapExt};
use lru::LruCache;
use parking_lot::Mutex;
use rand::Rng;
use sha2::{Digest as _, Sha256};

use super::kv_cost::{
    prefix_estimate, prefix_estimate_with_store, request_prefill_tokens, PrefixEstimate,
};
pub use super::kv_cost::{CandidateView, CostParams, LoadSample, TransferCredits};
use super::peer_directory::{PeerDirectory, PeerRegistration};
use super::peer_fetch::{
    PeerEndpoint, PeerFetchCostPath, PeerFetchGrant, PeerFetchLimiter, PeerFetchOutcome,
    PeerFetchPlan, PeerFetchPlanOutcome, PeerFetchPlanner, PeerFetchPlannerInput,
    PeerFetchRequestOutcome, PeerFetchSkip, PeerInput, TransferCapability,
};
use super::{get_healthy_worker_indices, pick_tied, LoadBalancingPolicy, RequestHeaders};
use crate::core::{ConnectionMode, Worker};
use crate::kv_decision::{KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage, KvDecisionTrace};
use crate::kv_index::request_hash::ImagePrefix;
use crate::kv_index::{
    CacheKey, KvRoutePrediction, MatchLookup, ObservedMatches, PeerLookupRecord, PlacementEvidence,
    PlacementPinError, PromptKey, RequestHashCache, RoutableTarget, SharedPrefixLookup,
    SourceReadGuard, TierMatch, WorkerKvInfo,
};
use crate::request_identity::StableIdentity;

pub use crate::kv_index::TieredMatchProvider;

mod history;
use history::HistoryRegistration;
pub(crate) use history::{CompletionHistoryRequest, HistoryObservation, HistoryPlugin};

/// Exact prompt sequences rendered by each HTTP backend. DP ranks share their
/// base URL's input; separate prompts in a batch never form one prefix chain.
#[derive(Debug, Clone, Default)]
pub struct WorkerTokenInputs {
    prompts: HashMap<String, Arc<[Vec<u32>]>>,
    images: HashMap<String, ImagePrefix>,
}

impl WorkerTokenInputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, worker: String, prompts: Arc<[Vec<u32>]>) {
        self.images.remove(&worker);
        self.prompts.insert(worker, prompts);
    }

    pub(crate) fn insert_image(
        &mut self,
        worker: String,
        prompts: Arc<[Vec<u32>]>,
        image: ImagePrefix,
    ) {
        self.prompts.insert(worker.clone(), prompts);
        self.images.insert(worker, image);
    }

    pub(crate) fn retain_origins(&mut self, keep: impl Fn(&str) -> bool) {
        self.prompts.retain(|origin, _| keep(origin));
        self.images.retain(|origin, _| keep(origin));
    }

    pub(crate) fn merge(&mut self, inputs: Self) {
        self.images
            .retain(|worker, _| !inputs.prompts.contains_key(worker));
        self.images.extend(inputs.images);
        self.prompts.extend(inputs.prompts);
    }
}

impl std::ops::Deref for WorkerTokenInputs {
    type Target = HashMap<String, Arc<[Vec<u32>]>>;

    fn deref(&self) -> &Self::Target {
        &self.prompts
    }
}

impl FromIterator<(String, Arc<[Vec<u32>]>)> for WorkerTokenInputs {
    fn from_iter<I: IntoIterator<Item = (String, Arc<[Vec<u32>]>)>>(iter: I) -> Self {
        Self {
            prompts: iter.into_iter().collect(),
            images: HashMap::new(),
        }
    }
}

impl<const N: usize> From<[(String, Arc<[Vec<u32>]>); N]> for WorkerTokenInputs {
    fn from(entries: [(String, Arc<[Vec<u32>]>); N]) -> Self {
        entries.into_iter().collect()
    }
}

#[derive(Clone, Copy)]
pub enum KvRequestTokens<'a> {
    Shared(Option<&'a [u32]>),
    PerWorker(&'a WorkerTokenInputs),
}

/// Request-local placement qualification; it restricts credit, not candidacy.
#[derive(Clone, Copy)]
pub struct QualifiedKvInput<'a> {
    pub tokens: KvRequestTokens<'a>,
    pub eligibility: Option<&'a [bool]>,
    /// Whether transfer planning may run after destination selection.
    /// `false` still picks the destination but plans no source to fetch
    /// from, so the request takes no source permit.
    pub allow_transfer_plan: bool,
    /// Preparation fact for observation only; eligibility still governs credit.
    pub cache_read_fallback: Option<&'static str>,
}

/// Cache and affinity scope of the actual request being selected.
#[derive(Default)]
pub(crate) struct SelectionIdentity<'a> {
    pub(crate) lora_name: Option<&'a str>,
    pub(crate) cache_salt: Option<&'a str>,
    pub(crate) affinity_key: Option<&'a AffinityKey>,
}

impl QualifiedKvInput<'_> {
    fn allows_credit(self, index: usize, worker_count: usize) -> bool {
        self.eligibility
            .is_none_or(|mask| mask.len() == worker_count && mask.get(index) == Some(&true))
    }
}

/// Prompts for one worker, borrowing the request's token storage.
pub(crate) enum WorkerPrompts<'a> {
    Single(&'a [u32]),
    Batch(&'a [Vec<u32>]),
}

impl<'a> WorkerPrompts<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Batch(prompts) => prompts.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = &'a [u32]> + '_ {
        (0..self.len()).map(|i| match self {
            Self::Single(tokens) => *tokens,
            Self::Batch(prompts) => prompts[i].as_slice(),
        })
    }

    fn single(&self) -> Option<&'a [u32]> {
        match self {
            Self::Single(tokens) => Some(tokens),
            Self::Batch([tokens]) => Some(tokens),
            Self::Batch(_) => None,
        }
    }

    // Equal text prompts already share a lookup. Price one copy and keep
    // the original batch length for prediction and reservation semantics.
    fn pricing_inputs(&self, can_repeat: bool) -> (usize, usize) {
        if let Self::Batch([first, rest @ ..]) = self {
            if can_repeat && !rest.is_empty() && rest.iter().all(|ids| ids == first) {
                return (1, self.len());
            }
        }
        (self.len(), 1)
    }

    fn input_tokens(&self) -> Option<usize> {
        (!self.is_empty()).then(|| self.iter().map(<[u32]>::len).fold(0, usize::saturating_add))
    }
}

impl<'a> KvRequestTokens<'a> {
    pub(crate) fn image_for(self, worker: &dyn Worker) -> Option<&'a ImagePrefix> {
        match self {
            Self::PerWorker(inputs) => inputs.images.get(worker.base_url()),
            Self::Shared(_) => None,
        }
    }

    pub(crate) fn prompts_for(self, worker: &dyn Worker) -> WorkerPrompts<'a> {
        match self {
            Self::Shared(Some(ids)) => WorkerPrompts::Single(ids),
            Self::Shared(None) => WorkerPrompts::Batch(&[]),
            Self::PerWorker(inputs) => {
                WorkerPrompts::Batch(inputs.get(worker.base_url()).map_or(&[], AsRef::as_ref))
            }
        }
    }
}

/// Immutable P work estimate from one placement snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWorkEstimate {
    pub new_prefill_tokens: u64,
    /// The candidate was eligible for KV credit at lookup. The commit check can
    /// fall back to full input while this remains true.
    pub placement_verified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObservedPrefillWork {
    pub new_prefill_tokens: u64,
    pub placement_verified: bool,
    /// Physical reuse can have zero transfer credit.
    pub has_prefix: bool,
    /// Whether every contributing query had a usable view and its credit
    /// survived the commit check. This does not describe recovery state.
    pub lookup_available: bool,
}

/// Marginal Decode context from one placement snapshot: what the request adds
/// to a candidate after its own cached blocks are reused.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeWorkEstimate {
    /// Logical context tokens the candidate must newly allocate: the prompt
    /// once per request - sequences share that copy - less the device blocks it already
    /// holds.
    /// `None` when its cache identity is unverified, so the caller falls back
    /// to plain occupancy instead of comparing a credited figure against a
    /// full-price one.
    pub additional_tokens: Option<u64>,
}

#[derive(Default)]
struct LookupCoverage {
    placement: Range<usize>,
    available: bool,
    local: bool,
}

struct PdWorkPrice {
    local_available: bool,
    has_prefix: bool,
    additional_tokens: u64,
    local_additional_tokens: Option<u64>,
    decode_pool_credit: u64,
    input_tokens: u64,
    target: RoutableTarget,
    identity_verified: bool,
    lookup_available: bool,
    predicted_cached_tokens: Option<u64>,
}

impl PdWorkPrice {
    fn prefill_estimate(&self, new_prefill_tokens: u64) -> ObservedPrefillWork {
        ObservedPrefillWork {
            new_prefill_tokens,
            placement_verified: self.identity_verified,
            lookup_available: self.lookup_available,
            has_prefix: self.has_prefix,
        }
    }
}

#[derive(Clone, Copy)]
enum WorkStage {
    Prefill,
    Decode { nixl_pull: bool },
}

#[doc(hidden)]
pub struct PdWorkPrices {
    workers: WorkerMap<String, PdWorkPrice>,
    evidence: WorkerMap<RoutableTarget, smallvec::SmallVec<[PlacementEvidence; 1]>>,
}

struct ValidatedCandidate<'a> {
    price: &'a PdWorkPrice,
    work: ObservedPrefillWork,
    prediction: Option<u64>,
}

pub(crate) struct ValidatedWorkPrices<'a> {
    candidates: WorkerMap<&'a str, ValidatedCandidate<'a>>,
    tokens: OnceLock<HashMap<String, u64>>,
    decode_pool_credits: HashMap<String, u64>,
    _pins: Vec<SourceReadGuard<'a>>,
}

impl ValidatedWorkPrices<'_> {
    pub(crate) fn tokens(&self) -> &HashMap<String, u64> {
        // Prefill consumes the validated candidates directly. Only Decode
        // needs an owned token map for the scheduler.
        self.tokens.get_or_init(|| {
            self.candidates
                .iter()
                .map(|(&url, candidate)| (url.to_owned(), candidate.work.new_prefill_tokens))
                .collect()
        })
    }

    pub(crate) fn decode_pool_credits(&self) -> Option<&HashMap<String, u64>> {
        (!self.decode_pool_credits.is_empty()).then_some(&self.decode_pool_credits)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn set_decode_pool_credit_for_test(&mut self, worker: &dyn Worker, credit: u64) {
        self.decode_pool_credits
            .insert(worker.url().to_owned(), credit);
    }

    pub(crate) fn prefill_work(&self, worker_url: &str) -> Option<ObservedPrefillWork> {
        Some(self.candidates.get(worker_url)?.work)
    }

    pub(crate) fn verified_prefill_tokens(&self, worker_url: &str) -> Option<u64> {
        let work = self.prefill_work(worker_url)?;
        work.placement_verified.then_some(work.new_prefill_tokens)
    }

    pub(crate) fn prefill_prediction(&self, worker_url: &str) -> Option<KvRoutePrediction> {
        let candidate = self.candidates.get(worker_url)?;
        Some(KvRoutePrediction::Single {
            target: candidate.price.target.clone(),
            cached_tokens: candidate.prediction?,
        })
    }
}

fn pin_credit<'a>(
    evidence: impl Iterator<Item = &'a PlacementEvidence> + Clone,
) -> Option<(smallvec::SmallVec<[SourceReadGuard<'a>; 1]>, bool)> {
    let outcome = match PlacementEvidence::try_pin_all(evidence.clone()) {
        Ok(guards) => return Some((guards, true)),
        Err(PlacementPinError::Busy) => "credit_pin_busy",
        Err(PlacementPinError::Revoked) => "credit_pin_revoked",
        Err(PlacementPinError::Missing) => "credit_pin_missing",
    };
    // A stale miss invalidates the observation, not independently priced hits.
    if evidence.clone().any(|proof| !proof.has_hit) {
        if let Ok(guards) = PlacementEvidence::try_pin_all(evidence.filter(|proof| proof.has_hit)) {
            return Some((guards, false));
        }
    }
    crate::metrics::RouterMetrics::record_kv_placement_lookup(outcome);
    None
}

impl PdWorkPrices {
    /// Pin credited sources without waiting under the P/D load lock.
    /// If a pool plan fails validation, try local credit before full input.
    /// Keep the returned guards until the ledger commit returns.
    pub(crate) fn validate(&self, workers: &[Arc<dyn Worker>]) -> ValidatedWorkPrices<'_> {
        let mut decode_pool_credits = HashMap::new();
        let mut candidates = WorkerMap::with_capacity(workers.len());
        let mut pins = Vec::with_capacity(workers.len().min(self.evidence.len()));
        for worker in workers {
            let Some((url, price)) = self.workers.get_key_value(worker.url()) else {
                continue;
            };
            let mut work = price.prefill_estimate(price.input_tokens);
            work.lookup_available = false;
            let mut prediction = None;
            let proofs = self.evidence.get(&price.target).into_iter().flatten();
            let pin = |include_pool| {
                pin_credit(
                    proofs
                        .clone()
                        .filter(|proof| include_pool || !proof.is_pool()),
                )
            };
            // A prediction also needs evidence from tiers with zero transfer credit.
            let has_prediction = price.predicted_cached_tokens.is_some();
            let has_decode_credit = price.decode_pool_credit != 0;
            if price.additional_tokens < price.input_tokens
                || has_prediction
                || has_decode_credit
                || price.lookup_available
            {
                let include_pool = price.lookup_available
                    || has_prediction
                    || has_decode_credit
                    || price.local_additional_tokens != Some(price.additional_tokens);
                if let Some((guards, complete)) = pin(include_pool) {
                    pins.extend(guards);
                    work = price.prefill_estimate(price.additional_tokens);
                    work.lookup_available &= complete;
                    prediction = price.predicted_cached_tokens.filter(|_| complete);
                    if has_decode_credit {
                        decode_pool_credits.insert(url.clone(), price.decode_pool_credit);
                    }
                } else if let Some(local) = price
                    .local_additional_tokens
                    .filter(|&local| include_pool && local < price.input_tokens)
                {
                    if let Some((guards, complete)) = pin(false) {
                        pins.extend(guards);
                        work.new_prefill_tokens = local;
                        work.lookup_available = price.local_available && complete;
                    }
                }
            }
            candidates.insert(
                url.as_str(),
                ValidatedCandidate {
                    price,
                    work,
                    prediction,
                },
            );
        }
        ValidatedWorkPrices {
            candidates,
            tokens: OnceLock::new(),
            decode_pool_credits,
            _pins: pins,
        }
    }
}

/// Optional operations used by adapters with tokenized requests and KV discovery.
pub trait KvAwareOps: Send + Sync {
    /// Observe an index already returned by the tokenless policy interface.
    /// Never select again, query placement, or reserve a request slot here.
    fn observe_pure_selection(
        &self,
        _index: usize,
        _stage: KvDecisionStage,
        _started: Instant,
    ) -> Option<KvDecisionTrace> {
        None
    }

    /// Estimate Prefill work from lookup-time placement. P/D admission uses
    /// the commit-validated prices from the preparation hook below.
    fn estimate_prefill_work<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
    ) -> Vec<PrefillWorkEstimate>;
    /// Marginal Decode context per candidate, from the same placement snapshot
    /// as [`Self::estimate_prefill_work`]. `inputs` pairs each candidate with
    /// the prompt stream it will hold and whether its cache identity is
    /// verified; the returned estimate is `None` for an unverified candidate.
    ///
    /// `hashes` is shared with the Prefill estimate so the same prompt is
    /// hashed once per request rather than once per stage. P/D selection uses
    /// the commit-validated prices from the preparation hook below.
    fn estimate_decode_work<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
    ) -> Vec<DecodeWorkEstimate>;
    #[doc(hidden)]
    fn estimate_decode_work_with_transfer<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
        _nixl_pull: bool,
    ) -> Vec<DecodeWorkEstimate> {
        self.estimate_decode_work(inputs, hashes)
    }
    /// P/D Prefill pricing entry point. Carries source evidence to admission.
    #[doc(hidden)]
    fn prepare_prefill_prices<'tokens>(
        &self,
        _inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        _hashes: &mut PromptHashes<'tokens>,
    ) -> Option<PdWorkPrices> {
        None
    }
    /// P/D Decode pricing entry point. Carries source evidence to Decode commit.
    #[doc(hidden)]
    fn prepare_decode_prices<'tokens>(
        &self,
        _inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        _hashes: &mut PromptHashes<'tokens>,
        _nixl_pull: bool,
    ) -> Option<PdWorkPrices> {
        None
    }
    fn pick_prefill(&self, costs: &[f64], occupancy: &[usize]) -> Option<usize>;
    /// Decode-side occupancy picker for P/D: deterministic argmin over the
    /// projected stage occupancies, rotating across equal-load targets so
    /// consecutive new sessions do not converge on one decoder.
    fn pick_decode(&self, loads: &[usize], additional: &[u64]) -> Option<usize>;
    /// Minimum-occupancy decode selection with optional soft session affinity.
    /// P/D admission serializes selection and reservation; the returned binding
    /// reference remains owned by the attempt until cleanup.
    ///
    /// `new_context` is, per candidate, the context the request must newly
    /// allocate there: its prompt length less the blocks that candidate already
    /// holds, so a Decode engine that can reuse a cached prefix is charged only
    /// for what it has to add. It is computed before admission (the KV index is
    /// never queried under the selection lock). A table that misses any present
    /// candidate is treated as `None`, so a partial list cannot compare
    /// candidates in different units: a missing entry read as zero would make a
    /// recovered worker look free.
    ///
    /// `new_context` is keyed by worker URL, so it survives the caller
    /// projecting each candidate onto a load-only handle.
    fn select_decode(
        &self,
        workers: &[Arc<dyn Worker>],
        session: Option<&AffinityKey>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        new_context: Option<&HashMap<String, u64>>,
    ) -> Option<StagePick>;
    #[doc(hidden)]
    fn select_decode_with_pool(
        &self,
        workers: &[Arc<dyn Worker>],
        session: Option<&AffinityKey>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        new_context: Option<&HashMap<String, u64>>,
        _pool_credits: Option<&HashMap<String, u64>>,
    ) -> Option<StagePick> {
        self.select_decode(workers, session, lora_name, cache_salt, new_context)
    }
    /// Whether the optional session binding is switched on for this policy.
    fn session_affinity_enabled(&self) -> bool;
    fn register_worker(
        &self,
        worker: &dyn Worker,
        info: Option<&WorkerKvInfo>,
        matches: Option<Arc<dyn TieredMatchProvider>>,
    );
    fn unregister_worker(&self, worker_url: &str);
    /// Preparation hint only; selection revalidates the binding before reserving.
    fn has_affinity(
        &self,
        workers: &[Arc<dyn Worker>],
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: &AffinityKey,
    ) -> bool;
    /// Select and reserve atomically: the returned receipt already carries the
    /// request slot and worker-load reservation made in the policy's short
    /// critical section, plus any affinity binding reference. Workers in
    /// `excluded_workers` already failed an attempt of this request and are
    /// pick constraints only: a still-valid binding to one is set aside, not
    /// invalidated.
    fn select_worker_with_receipt(
        &self,
        workers: &[Arc<dyn Worker>],
        token_ids: Option<&[u32]>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        self.select_worker_with_inputs(
            workers,
            KvRequestTokens::Shared(token_ids),
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }

    fn select_worker_with_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt>;
    /// Optional placement qualification aligned with the original `workers`
    /// slice, before health filtering. The built-in policy treats `None` as
    /// unrestricted. Implementers without this extension return `None` without
    /// querying or reserving, rather than silently ignoring a supplied mask.
    fn select_worker_with_qualified_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        if input.eligibility.is_some() {
            return None;
        }
        self.select_worker_with_inputs(
            workers,
            input.tokens,
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }
}

/// One stage's selection result: the picked candidate, how session affinity
/// shaped the choice (into `vllm_router_pd_affinity_decisions_total{stage,
/// outcome}`), and the held binding reference for the admission attempt.
#[derive(Debug, Clone)]
pub struct StagePick {
    pub index: usize,
    pub outcome: &'static str,
    pub binding: Option<Arc<AffinityRecord>>,
}

/// Resolve the optional capability at the policy boundary. Keep concrete policy
/// discovery here so adapters and LoadBalancingPolicy stay independent of it.
pub fn kv_aware_ops(policy: &dyn LoadBalancingPolicy) -> Option<&dyn KvAwareOps> {
    kv_aware_policy(policy).map(|policy| policy as &dyn KvAwareOps)
}

pub(crate) fn kv_aware_policy(policy: &dyn LoadBalancingPolicy) -> Option<&KvAwarePolicy> {
    policy.as_any().downcast_ref::<KvAwarePolicy>()
}

pub(crate) fn register_kv_target_for_policy(
    policy: &dyn LoadBalancingPolicy,
    worker: &Arc<dyn Worker>,
    registration: Option<&crate::kv_index::discovery::WorkerRegistration>,
    fallback_info: Option<&WorkerKvInfo>,
    history: Option<HistoryPlugin>,
) {
    let Some(kv_aware) = kv_aware_policy(policy) else {
        return;
    };
    // A pending retry can already have a lifecycle but no installed metadata.
    // The original probe can identify its load slot, never a provider.
    let registration = registration.filter(|r| r.info.is_some());
    let (info, provider) = match registration {
        Some(registration) => (registration.info.as_ref(), registration.provider.clone()),
        None => (fallback_info, None),
    };
    match history.and_then(|plugin| plugin.registration(worker, registration)) {
        Some(owner) => kv_aware.register_worker_slot(worker.as_ref(), info, provider, Some(owner)),
        None => kv_aware.register_worker(worker.as_ref(), info, provider),
    }
}

/// Shared request accounting handle. The adapter signals output and completion;
/// concurrent body/producer cleanup updates the counters only once.
#[derive(Clone)]
pub struct KvRequestSlot {
    manager: Arc<dyn SlotManager>,
    target: RoutableTarget,
    /// Affinity binding reference acquired with this reservation, if any.
    affinity: Option<Arc<AffinityRecord>>,
    state: Arc<Mutex<SlotState>>,
}

#[derive(Debug)]
enum SlotState {
    Prefill(u64),
    Decode(u64),
    Released,
}

impl KvRequestSlot {
    pub(crate) fn new(
        manager: Arc<dyn SlotManager>,
        target: RoutableTarget,
        prefill_tokens: u64,
        affinity: Option<Arc<AffinityRecord>>,
    ) -> Self {
        Self {
            manager,
            target,
            affinity,
            state: Arc::new(Mutex::new(SlotState::Prefill(prefill_tokens))),
        }
    }

    pub(crate) fn apply_prefill_progress(&self, remaining: u64) {
        // Serialize the ledger update with first output and final release.
        let mut state = self.state.lock();
        let charge = match &mut *state {
            SlotState::Prefill(tokens) | SlotState::Decode(tokens) => tokens,
            SlotState::Released => return,
        };
        if *charge != remaining
            && self
                .manager
                .update_prefill(&self.target, *charge, remaining)
        {
            *charge = remaining;
        }
    }

    pub fn begin_decode(&self) {
        let mut state = self.state.lock();
        if let SlotState::Prefill(tokens) = *state {
            self.manager
                .begin_decode(&self.target, &self.target, tokens);
            *state = SlotState::Decode(0);
        }
    }

    pub fn release(&self) {
        let prior = std::mem::replace(&mut *self.state.lock(), SlotState::Released);
        match prior {
            SlotState::Prefill(tokens) => {
                self.manager
                    .begin_decode(&self.target, &self.target, tokens)
            }
            SlotState::Decode(0) => {}
            SlotState::Decode(tokens) => {
                self.manager.update_prefill(&self.target, tokens, 0);
            }
            SlotState::Released => return,
        }
        self.manager.free(&self.target);
        if let Some(record) = &self.affinity {
            record.release_ref();
        }
    }
}

impl std::fmt::Debug for KvRequestSlot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvRequestSlot")
            .field("target", &self.target)
            .field("state", &*self.state.lock())
            .finish()
    }
}

pub trait LoadProvider: Send + Sync {
    fn sample(&self, target: &RoutableTarget) -> LoadSample;
}

pub trait SlotManager: LoadProvider {
    fn begin_prefill(&self, target: &RoutableTarget, prefill_tokens: u64);
    /// Replace one request's charge without changing occupancy. Return true
    /// when applied. Managers without progress support retain the original charge.
    fn update_prefill(&self, _target: &RoutableTarget, _previous: u64, _remaining: u64) -> bool {
        false
    }

    fn begin_decode(
        &self,
        prefill_target: &RoutableTarget,
        decode_target: &RoutableTarget,
        prefill_tokens: u64,
    );
    fn free(&self, target: &RoutableTarget);

    /// Drop idle state for a target that is no longer registered. Implementers
    /// may keep active state until its matching request cleanup arrives.
    fn unregister_target(&self, _target: &RoutableTarget) {}
}

#[derive(Debug, Default)]
struct SlotCounters {
    active_prefill_tokens: AtomicU64,
    active_requests: AtomicUsize,
}

/// Router-local, bracket-based load view keyed at the index's `(worker, rank)`
/// granularity. Saturating decrements make duplicate cleanup harmless.
#[derive(Debug, Default)]
pub struct InMemorySlotManager {
    slots: DashMap<RoutableTarget, Arc<SlotCounters>>,
}

impl InMemorySlotManager {
    pub fn new() -> Self {
        Self::default()
    }

    fn update_or_insert(&self, target: &RoutableTarget, update: impl FnOnce(&SlotCounters)) {
        let slot = self
            .slots
            .entry(target.clone())
            .or_insert_with(|| Arc::new(SlotCounters::default()));
        update(&slot);
    }

    fn prune_if_idle(&self, target: &RoutableTarget) {
        if let dashmap::mapref::entry::Entry::Occupied(entry) = self.slots.entry(target.clone()) {
            let slot = entry.get();
            if slot.active_requests.load(Ordering::Acquire) == 0
                && slot.active_prefill_tokens.load(Ordering::Acquire) == 0
            {
                // The occupied entry keeps the shard locked between checking
                // the counters and removal, so a concurrent begin cannot be
                // detached from the map.
                entry.remove();
            }
        }
    }
}

fn atomic_saturating_sub_u64(value: &AtomicU64, amount: u64) {
    let _ = value.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
        Some(current.saturating_sub(amount))
    });
}

fn atomic_saturating_sub_usize(value: &AtomicUsize, amount: usize) {
    let _ = value.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
        Some(current.saturating_sub(amount))
    });
}

impl LoadProvider for InMemorySlotManager {
    fn sample(&self, target: &RoutableTarget) -> LoadSample {
        let Some(slot) = self.slots.get(target) else {
            return LoadSample::default();
        };
        LoadSample {
            active_prefill_tokens: slot.active_prefill_tokens.load(Ordering::Acquire),
            active_requests: slot.active_requests.load(Ordering::Acquire),
        }
    }
}

impl SlotManager for InMemorySlotManager {
    fn update_prefill(&self, target: &RoutableTarget, previous: u64, remaining: u64) -> bool {
        let Some(slot) = self.slots.get(target) else {
            return false;
        };
        slot.active_prefill_tokens
            .try_update(Ordering::AcqRel, Ordering::Acquire, |total| {
                total.checked_sub(previous)?.checked_add(remaining)
            })
            .is_ok()
    }

    fn begin_prefill(&self, target: &RoutableTarget, prefill_tokens: u64) {
        self.update_or_insert(target, |slot| {
            slot.active_prefill_tokens
                .fetch_add(prefill_tokens, Ordering::AcqRel);
            slot.active_requests.fetch_add(1, Ordering::AcqRel);
        });
    }

    fn begin_decode(
        &self,
        prefill_target: &RoutableTarget,
        decode_target: &RoutableTarget,
        prefill_tokens: u64,
    ) {
        if prefill_target == decode_target {
            self.update_or_insert(prefill_target, |prefill| {
                atomic_saturating_sub_u64(&prefill.active_prefill_tokens, prefill_tokens);
            });
        } else {
            self.update_or_insert(prefill_target, |prefill| {
                atomic_saturating_sub_u64(&prefill.active_prefill_tokens, prefill_tokens);
                atomic_saturating_sub_usize(&prefill.active_requests, 1);
            });
            self.update_or_insert(decode_target, |decode| {
                decode.active_requests.fetch_add(1, Ordering::AcqRel);
            });
            self.prune_if_idle(prefill_target);
        }
    }

    fn free(&self, target: &RoutableTarget) {
        if let Some(slot) = self.slots.get(target) {
            atomic_saturating_sub_usize(&slot.active_requests, 1);
        }
        self.prune_if_idle(target);
    }

    fn unregister_target(&self, target: &RoutableTarget) {
        self.prune_if_idle(target);
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostComponents {
    pub ptoken: u64,
    /// Current active request count (max of the slot-manager sample and worker load).
    pub batchsize: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CostDecision {
    pub target: RoutableTarget,
    pub cost: f64,
    pub components: CostComponents,
}

/// Result of an admitted KV-aware selection. Worker load is already reserved;
/// the router owns its release together with the optional request slot.
#[derive(Debug)]
pub struct KvSelectionReceipt {
    pub worker_index: usize,
    pub new_prefill_tokens: u64,
    pub decision: CostDecision,
    pub slot: Option<KvRequestSlot>,
}

/// A receipt with the router's own peer fetch grant. The grant stays out of
/// `KvSelectionReceipt`, whose public fields external policies construct.
#[derive(Debug)]
pub(crate) struct KvSelection {
    pub receipt: KvSelectionReceipt,
    /// Active mode only: where the destination should fetch the transfer from,
    /// with the granted source's in-flight slot. `None` in shadow mode, when
    /// there is no plan, when the destination changed or a request-level check
    /// stopped the fetch, or when no planned source could be granted.
    pub peer_fetch: Option<PeerFetchGrant>,
}

impl std::ops::Deref for KvSelection {
    type Target = KvSelectionReceipt;

    fn deref(&self) -> &KvSelectionReceipt {
        &self.receipt
    }
}

type HistoryKvSelection = (
    KvSelection,
    Option<KvRoutePrediction>,
    Option<HistoryObservation>,
    KvDecisionTrace,
);

pub(crate) type ObservedKvSelection = (KvSelection, Option<KvRoutePrediction>, KvDecisionTrace);

enum SelectionObservation {
    None,
    TraceOnly,
    WithPrediction,
}

pub(crate) fn select_with_kv_observation(
    policy: &dyn LoadBalancingPolicy,
    workers: &[Arc<dyn Worker>],
    input: QualifiedKvInput<'_>,
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
    affinity_key: Option<&AffinityKey>,
    excluded_workers: &[String],
) -> Option<ObservedKvSelection> {
    kv_aware_policy(policy)?
        .select_worker_inner(
            workers,
            input,
            SelectionIdentity {
                lora_name,
                cache_salt,
                affinity_key,
            },
            excluded_workers,
            None,
            SelectionObservation::WithPrediction,
        )
        .map(|(receipt, prediction, _, trace)| (receipt, prediction, trace))
}

pub(crate) fn select_with_kv_observation_and_history(
    policy: &dyn LoadBalancingPolicy,
    workers: &[Arc<dyn Worker>],
    input: QualifiedKvInput<'_>,
    identity: SelectionIdentity<'_>,
    excluded_workers: &[String],
    history: Option<&CompletionHistoryRequest>,
) -> Option<HistoryKvSelection> {
    kv_aware_policy(policy)?.select_worker_inner(
        workers,
        input,
        identity,
        excluded_workers,
        history,
        SelectionObservation::WithPrediction,
    )
}

/// Fixed bound of the affinity table shared by every policy instance.
const KV_AFFINITY_MAX_RECORDS: usize = 10_000;

const AFFINITY_DIGEST_DOMAIN: &str = "kv_affinity.v1";

/// Stable identity extracted at request entry for KV session affinity.
///
/// Reuses the shared stable identity parsing (canonical context, agent_hint,
/// framework headers) with a generic body `session_id` fallback, without
/// Program scheduling hints or constraints. The digest scope keeps identity
/// kind, model, LoRA, and cache salt distinct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffinityKey {
    model_scope: String,
    source: &'static str,
    identity: String,
}

impl AffinityKey {
    pub fn from_identity(identity: StableIdentity, model_scope: &str) -> Self {
        Self {
            model_scope: model_scope.to_string(),
            source: identity.source.as_str(),
            identity: identity.program_id,
        }
    }

    pub fn scoped_digest(&self, lora_name: Option<&str>, cache_salt: Option<&str>) -> [u8; 32] {
        self.digest_fields(None, lora_name, cache_salt)
    }

    /// Stage-scoped digest for P/D binding: the same session identity never
    /// shares a binding across the prefill and decode stages.
    pub fn staged_digest(
        &self,
        stage: &str,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> [u8; 32] {
        self.digest_fields(Some(stage), lora_name, cache_salt)
    }

    fn digest_fields(
        &self,
        stage: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        for field in [
            AFFINITY_DIGEST_DOMAIN.as_bytes(),
            self.model_scope.as_bytes(),
            self.source.as_bytes(),
            self.identity.as_bytes(),
            stage.unwrap_or_default().as_bytes(),
            lora_name.unwrap_or_default().as_bytes(),
            cache_salt.unwrap_or_default().as_bytes(),
        ] {
            hasher.update((field.len() as u64).to_le_bytes());
            hasher.update(field);
        }
        hasher.finalize().into()
    }
}

/// One affinity binding. Guards hold direct `Arc` references so a record
/// replaced mid-flight still releases its own in-flight count.
#[derive(Debug)]
pub struct AffinityRecord {
    target: RoutableTarget,
    generation: u64,
    state: Mutex<AffinityState>,
    ttl: Option<Duration>,
}

#[derive(Debug)]
struct AffinityState {
    in_flight: usize,
    idle_deadline: Option<Instant>,
}

impl AffinityRecord {
    pub fn target(&self) -> &RoutableTarget {
        &self.target
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn in_flight(&self) -> usize {
        self.state.lock().in_flight
    }

    pub fn release_ref(&self) {
        let mut state = self.state.lock();
        state.in_flight -= 1;
        if state.in_flight == 0 {
            state.idle_deadline = self.ttl.map(|ttl| Instant::now() + ttl);
        }
    }

    fn is_expired(&self, now: Instant) -> bool {
        let state = self.state.lock();
        state.in_flight == 0 && state.idle_deadline.is_some_and(|deadline| deadline <= now)
    }
}

/// Bounded `digest -> target` affinity table shared by the router's KV-aware
/// policies. Idle records are reclaimed LRU at capacity; when all records are
/// in flight, new keys bypass binding and still route normally.
#[derive(Debug)]
pub struct KvAffinityTable {
    records: Mutex<LruCache<[u8; 32], Arc<AffinityRecord>>>,
    ttl: Option<Duration>,
}

impl KvAffinityTable {
    fn new() -> Self {
        Self::with_ttl(None)
    }

    pub(crate) fn with_ttl(ttl: Option<Duration>) -> Self {
        Self {
            records: Mutex::new(LruCache::new(
                NonZeroUsize::new(KV_AFFINITY_MAX_RECORDS).expect("capacity is positive"),
            )),
            ttl,
        }
    }

    fn get(&self, digest: &[u8; 32]) -> Option<Arc<AffinityRecord>> {
        self.records.lock().peek(digest).cloned()
    }

    /// Acquire a binding, incrementing its in-flight count.
    fn acquire(&self, digest: &[u8; 32]) -> Option<Arc<AffinityRecord>> {
        let mut records = self.records.lock();
        if records
            .peek(digest)
            .is_some_and(|record| record.is_expired(Instant::now()))
        {
            records.pop(digest);
            return None;
        }
        let record = records.get(digest)?.clone();
        record.state.lock().in_flight += 1;
        Some(record)
    }

    /// Establish (or replace) a binding with one in-flight reference held by
    /// the caller. `None` means all capacity is in use.
    fn bind(
        &self,
        digest: [u8; 32],
        target: RoutableTarget,
        generation: u64,
    ) -> Option<Arc<AffinityRecord>> {
        let mut records = self.records.lock();
        if !records.contains(&digest)
            && records.len() >= records.cap().get()
            && !self.evict_lru_idle(&mut records)
        {
            return None;
        }
        let record = Arc::new(AffinityRecord {
            target,
            generation,
            state: Mutex::new(AffinityState {
                in_flight: 1,
                idle_deadline: None,
            }),
            ttl: self.ttl,
        });
        records.put(digest, record.clone());
        Some(record)
    }

    fn remove_target(&self, target: &RoutableTarget) {
        let mut records = self.records.lock();
        let stale: Vec<[u8; 32]> = records
            .iter()
            .filter(|(_, record)| record.target == *target)
            .map(|(digest, _)| *digest)
            .collect();
        for digest in stale {
            records.pop(&digest);
        }
    }

    pub(crate) fn clear(&self) {
        self.records.lock().clear();
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn len(&self) -> usize {
        self.records.lock().len()
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn evict_lru_idle(&self, records: &mut LruCache<[u8; 32], Arc<AffinityRecord>>) -> bool {
        let lru_idle = records
            .iter()
            .filter(|(_, record)| record.state.lock().in_flight == 0)
            .map(|(digest, _)| *digest)
            .next_back();
        lru_idle.is_some_and(|digest| records.pop(&digest).is_some())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    InvalidParams,
    CostLengthMismatch,
    NonFiniteCost,
}

pub trait Scorer: Send + Sync + std::fmt::Debug {
    fn score(
        &self,
        candidates: &[CandidateView<'_>],
        params: &CostParams,
        costs: &mut [f64],
    ) -> Result<(), SelectionError>;
}

pub trait Picker: Send + Sync + std::fmt::Debug {
    fn pick(&self, costs: &[f64]) -> Option<usize>;
}

pub fn cost_components(candidate: &CandidateView<'_>, params: &CostParams) -> CostComponents {
    let new_prefill_tokens = request_prefill_tokens(candidate, params);
    CostComponents {
        ptoken: new_prefill_tokens.saturating_add(candidate.load.active_prefill_tokens),
        // Keep the observed count for tie-breaking. The scorer adds one to
        // account for the request being selected, which is not active yet.
        batchsize: candidate.load.active_requests,
    }
}

#[derive(Debug, Default)]
pub struct MultiplicativeScorer;

impl Scorer for MultiplicativeScorer {
    fn score(
        &self,
        candidates: &[CandidateView<'_>],
        params: &CostParams,
        costs: &mut [f64],
    ) -> Result<(), SelectionError> {
        if candidates.len() != costs.len() {
            return Err(SelectionError::CostLengthMismatch);
        }
        if params.block_size == 0
            || !params.router_temperature.is_finite()
            || params.router_temperature < 0.0
            || !params.transfer_credits.valid()
        {
            return Err(SelectionError::InvalidParams);
        }
        for (candidate, cost) in candidates.iter().zip(costs.iter_mut()) {
            let components = cost_components(candidate, params);
            let projected_batchsize = components.batchsize.saturating_add(1);
            // Token work and request count model separate costs: prefilling
            // the tokens and competing with other requests in the projected batch.
            let contribution = components.ptoken as f64 * projected_batchsize as f64;
            if !contribution.is_finite() {
                return Err(SelectionError::NonFiniteCost);
            }
            *cost += contribution;
            if !cost.is_finite() {
                return Err(SelectionError::NonFiniteCost);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TemperaturePicker {
    temperature: f64,
}

impl TemperaturePicker {
    pub fn new(temperature: f64) -> Self {
        Self { temperature }
    }
}

impl Picker for TemperaturePicker {
    fn pick(&self, costs: &[f64]) -> Option<usize> {
        if costs.is_empty() || costs.iter().any(|cost| !cost.is_finite()) {
            return None;
        }
        if self.temperature <= 0.0 || !self.temperature.is_finite() {
            return pick_minimum(costs);
        }

        let min = costs.iter().copied().reduce(f64::min)?;
        let weights: Vec<f64> = costs
            .iter()
            .map(|cost| (-(cost - min) / self.temperature).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return pick_minimum(costs);
        }
        let mut draw = rand::rng().random::<f64>() * total;
        for (index, weight) in weights.into_iter().enumerate() {
            if draw < weight {
                return Some(index);
            }
            draw -= weight;
        }
        Some(costs.len() - 1)
    }
}

/// Picks uniformly among the candidates that share the lowest cost.
///
/// The ranking still decides which candidates are eligible; chance only
/// resolves scores that are exactly equal.
fn pick_minimum(costs: &[f64]) -> Option<usize> {
    let min = *costs.iter().min_by(|left, right| left.total_cmp(right))?;
    let tied: Vec<usize> = costs
        .iter()
        .enumerate()
        .filter(|(_, cost)| **cost == min)
        .map(|(index, _)| index)
        .collect();
    pick_tied(&tied)
}

#[derive(Debug, Default)]
struct EmptyMatchProvider;

impl TieredMatchProvider for EmptyMatchProvider {}

struct TargetBinding {
    target: RoutableTarget,
    // Cache evidence follows the publisher. Load and affinity follow the local slot.
    index_target: RoutableTarget,
    // Policy-local lifecycle fence used by selection and affinity.
    generation: u64,
    cache_key: Option<CacheKey>,
    matches: Arc<dyn TieredMatchProvider>,
    block_size: u32,
}

impl TargetBinding {
    fn hash_contract_failed(&self) -> bool {
        self.matches.hash_contract_failed(self.index_target.dp_rank)
    }
}

// Shared registration data must not inflate every inline fallback in a plan.
struct RegisteredBinding {
    binding: TargetBinding,
    shared_prefix: Option<SharedPrefixLookup>,
    history: Option<HistoryRegistration>,
}

impl std::ops::Deref for RegisteredBinding {
    type Target = TargetBinding;
    fn deref(&self) -> &TargetBinding {
        &self.binding
    }
}

/// The prediction belongs to this lookup, never to the shared registration.
enum WorkerBinding {
    Registered(Arc<RegisteredBinding>, PredictionShape),
    Unregistered(TargetBinding, PredictionShape),
}

impl WorkerBinding {
    fn registered(&self) -> Option<&RegisteredBinding> {
        match self {
            Self::Registered(binding, _) => Some(binding),
            Self::Unregistered(..) => None,
        }
    }

    fn prediction(&self) -> &PredictionShape {
        match self {
            Self::Registered(_, shape) | Self::Unregistered(_, shape) => shape,
        }
    }

    fn set_prediction(&mut self, prediction: PredictionShape) {
        match self {
            Self::Registered(_, shape) | Self::Unregistered(_, shape) => *shape = prediction,
        }
    }
}

impl std::ops::Deref for WorkerBinding {
    type Target = TargetBinding;
    fn deref(&self) -> &TargetBinding {
        match self {
            Self::Registered(registered, _) => registered,
            Self::Unregistered(fallback, _) => fallback,
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
enum MatchScope {
    Registered(u64),
    Unregistered(RoutableTarget),
    Shared(ProviderIdentity, Option<CacheKey>),
}

// Own the allocation so a later registration cannot reuse its memo address.
struct ProviderIdentity(Arc<dyn TieredMatchProvider>);

impl PartialEq for ProviderIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ProviderIdentity {}

impl std::hash::Hash for ProviderIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(Arc::as_ptr(&self.0).cast::<()>(), state);
    }
}

type MemoizedLookup = (ObservedMatches, Option<std::ops::Range<usize>>);

/// Reuse prompt hashes across P/D and scored matches within one policy stage.
#[derive(Default)]
pub struct PromptHashes<'a> {
    // Registration with a verified local miss in this stage. Its proof
    // remains in placement and must still pass the commit check.
    miss_source: Option<(u64, std::ops::Range<usize>)>,
    // Receipt observations retain proof even when pure scoring keeps unverified hits.
    verify_hits: bool,
    // Each stage scores a single adapter identity for the entire request.
    matches: MatchMemo<'a>,
    hashes: RequestHashCache<'a>,
}

type MatchMemo<'a> =
    HashMap<(MatchScope, PromptKey<'a>, bool), MemoizedLookup, foldhash::fast::RandomState>;

impl<'a> PromptHashes<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn register_image(&mut self, tokens: &'a [u32], image: &'a ImagePrefix) {
        self.hashes.register_image(tokens, image);
    }

    fn set_stage_targets(
        &mut self,
        inputs: &[(&dyn Worker, &[Vec<u32>], bool)],
        count_replay_pages: bool,
    ) {
        // Events and target registrations can change between prefill and decode.
        self.matches.clear();
        self.miss_source = None;
        self.verify_hits = false;
        self.hashes.first_trust_check = None;
        self.hashes.stop_at_gap = true;
        self.hashes.count_replay_pages = count_replay_pages;
        self.hashes.track_misses = false;
        self.hashes.single_target = inputs
            .iter()
            .filter(|(_, prompts, credit)| *credit && !prompts.is_empty())
            .nth(1)
            .is_none();
    }
}

fn all_unique<T: Eq + std::hash::Hash>(mut ids: impl ExactSizeIterator<Item = T>) -> bool {
    if ids.len() < 2 {
        return true;
    }
    let mut seen =
        HashSet::with_capacity_and_hasher(ids.len(), foldhash::fast::RandomState::default());
    ids.all(|id| seen.insert(id))
}

/// One prepared selection snapshot: KV queries fill `grouped` outside every
/// lock; the policy's short critical section then samples load, scores, and
/// reserves against this plan.
struct SelectionPlan {
    healthy: Vec<usize>,
    bindings: Vec<WorkerBinding>,
    grouped: Vec<Vec<TierMatch>>,
    lookup_available: Vec<bool>,
    input_tokens: Vec<usize>,
    prefill_tokens: Vec<Option<u64>>,
    /// Unfiltered index hits (all targets) from each candidate's own prompt
    /// lookup, aligned by position. `Some` only when a transfer planner is set,
    /// the candidate has exactly one prompt, and its lookup was allowed to
    /// credit; `None` means the candidate's prompt residency is unknown.
    /// Empty when no planner is set, so read it with `get`.
    peer_hits: Vec<Option<Arc<[TierMatch]>>>,
    placement: Vec<PlacementEvidence>,
    history: history::Evidence,
    store: HashMap<usize, StoreSelection>,
    has_tokens: bool,
}

struct StoreSelection {
    // A local miss alone cannot prove a combined miss after Store revocation.
    local_credit_known: bool,
    local_hit_count: usize,
    local_prefill_tokens: Option<u64>,
    mixed_prefix: Option<PrefixEstimate>,
}

enum PredictionShape {
    Unavailable,
    Single(Range<usize>),
    MultiPrompt { has_prefix: bool },
}

impl SelectionPlan {
    fn placement_for(&self, position: usize) -> impl Iterator<Item = &PlacementEvidence> + Clone {
        let binding = &self.bindings[position];
        // Independent publishers may reuse the same instance/rank. A single
        // lookup owns only its range, including when served from the memo.
        let range = match binding.prediction() {
            PredictionShape::Single(range) => range.clone(),
            _ => 0..self.placement.len(),
        };
        let target = &binding.index_target;
        // Keep lookup ranges stable when one worker falls back to local hits.
        // Dropping its StoreSelection also detaches its Store proofs.
        let include_store = self.store.contains_key(&position);
        self.placement[range]
            .iter()
            .filter(move |proof| proof.target() == target && (include_store || !proof.is_pool()))
    }

    fn mixed_prefix(&self, position: usize) -> Option<&PrefixEstimate> {
        self.store.get(&position)?.mixed_prefix.as_ref()
    }

    fn prediction_at(
        &self,
        position: usize,
        prefix: Option<&PrefixEstimate>,
    ) -> Option<KvRoutePrediction> {
        let target = &self.bindings[position].index_target;
        match self.bindings[position].prediction() {
            PredictionShape::Unavailable => None,
            PredictionShape::Single(_) => {
                let cached_tokens = self
                    .mixed_prefix(position)
                    .or(prefix)?
                    .predicted_cached_tokens;
                // A Store hit can establish reuse on its own. A Store miss
                // cannot rule out a worker-local prefix.
                if cached_tokens == 0 && !self.lookup_available[position] {
                    return None;
                }
                self.placement_for(position)
                    .any(|proof| cached_tokens > 0 || !proof.is_pool())
                    .then(|| KvRoutePrediction::Single {
                        target: target.clone(),
                        cached_tokens,
                    })
            }
            PredictionShape::MultiPrompt { .. } => Some(KvRoutePrediction::MultiPrompt {
                target: target.clone(),
            }),
        }
    }

    fn discard_revoked_credit(&mut self) {
        let mut revoked = HashMap::new();
        for proof in self
            .placement
            .iter()
            .filter(|proof| proof.has_hit && proof.is_revoked())
        {
            *revoked.entry(proof.target().clone()).or_insert(true) &= proof.is_pool();
        }
        if revoked.is_empty() {
            return;
        }
        for position in 0..self.bindings.len() {
            let binding = &self.bindings[position];
            let Some(mut only_pool_revoked) = revoked.get(&binding.index_target).copied() else {
                continue;
            };
            if matches!(binding.prediction(), PredictionShape::Single(_)) {
                let mut stale = self
                    .placement_for(position)
                    .filter(|proof| proof.has_hit && proof.is_revoked());
                let Some(first) = stale.next() else { continue };
                only_pool_revoked = first.is_pool() && stale.all(PlacementEvidence::is_pool);
            }
            let binding = &mut self.bindings[position];
            self.history.invalidate(position);
            self.lookup_available[position] &= only_pool_revoked
                && self
                    .store
                    .get(&position)
                    .is_some_and(|store| store.local_credit_known);
            if self.grouped[position].is_empty()
                && self.prefill_tokens[position].is_none()
                && !matches!(binding.prediction(), PredictionShape::Single(_))
            {
                continue;
            }
            crate::metrics::RouterMetrics::record_kv_placement_lookup("credit_revoked");
            if let Some(store) = self.store.remove(&position).filter(|_| only_pool_revoked) {
                self.grouped[position].truncate(store.local_hit_count);
                self.prefill_tokens[position] = store.local_prefill_tokens;
            } else {
                self.grouped[position].clear();
                self.prefill_tokens[position] = None;
                if matches!(binding.prediction(), PredictionShape::Single(_)) {
                    binding.set_prediction(PredictionShape::Unavailable);
                }
            }
        }
    }
}

/// Registered `kv_aware` policy. Discovery binds each worker target to the
/// placement provider for its cache identity.
pub struct KvAwarePolicy {
    matches: Arc<dyn TieredMatchProvider>,
    load: Arc<dyn LoadProvider>,
    slot_manager: Option<Arc<dyn SlotManager>>,
    scorers: Vec<Arc<dyn Scorer>>,
    prefix_scoring: bool,
    picker: Arc<dyn Picker>,
    params: CostParams,
    targets: DashMap<String, Arc<RegisteredBinding>, foldhash::fast::RandomState>,
    /// Round-robin cursor across equal-load decoders, so a stable first-index
    /// tie-break cannot magnetize every unbound session onto one decoder.
    decode_tie_cursor: AtomicU64,
    /// Cross-request session bindings, shared across the router's policies.
    affinity: Arc<KvAffinityTable>,
    /// Serializes load sampling, selection, and reservation.
    selection_lock: Mutex<()>,
    /// Test-only: the plan of the latest successful selection.
    #[cfg(test)]
    last_transfer_plan: Mutex<Option<PeerFetchPlan>>,
    /// Advances under selection_lock on every insertion, replacement and removal.
    next_generation: AtomicU64,
    /// Opt-in transfer planner; `None` leaves selection untouched.
    transfer_planner: Option<Arc<dyn PeerFetchPlanner>>,
    /// Peer transfer registrations; mutated under `selection_lock`, except
    /// the lock-free `pin_trusted_host` (see `peer_directory`).
    peers: PeerDirectory,
    /// Source of `PeerFetchPlan::plan_id`; starts at 1 so 0 means unassigned.
    next_transfer_plan_id: AtomicU64,
    completion_history: history::Store,
    /// Active-mode peer fetch; `None` unless the policy was built active.
    peer_fetch: Option<PeerFetchState>,
}

/// The registrations a transfer plan was checked against. The grant
/// revalidates them so a fetch never targets a worker the planner did not see.
struct PlannedPeers<'a> {
    destination: PlannedPeer<'a>,
    /// Every qualifying source in rank order with the plan made for it; the
    /// grant uses the first one that passes its send-time checks. Never
    /// empty.
    sources: Vec<(PeerFetchPlan, PlannedPeer<'a>)>,
}

/// One worker as the planner saw it.
struct PlannedPeer<'a> {
    url: &'a str,
    /// The worker's `TargetBinding::generation` in the plan's snapshot.
    generation: u64,
    registration: Option<Arc<PeerRegistration>>,
}

/// What `plan_transfer_for_pick` plans from: the selection snapshot plus the
/// picked position.
struct PlanInputs<'a, 'w> {
    planner: &'a dyn PeerFetchPlanner,
    workers: &'w [Arc<dyn Worker>],
    plan: &'a SelectionPlan,
    candidates: &'a [CandidateView<'a>],
    /// Index of the picked candidate.
    position: usize,
    /// The pick came from a session binding, so no transfer is planned.
    used_binding: bool,
    /// Whether the candidate at an index is excluded as a source.
    excluded: &'a dyn Fn(usize) -> bool,
}

/// Active-mode state: the per-source cap and the runtime kill switch.
#[derive(Debug)]
struct PeerFetchState {
    limiter: Arc<PeerFetchLimiter>,
    /// Kill switch. Policies built by a `PolicyRegistry` share the
    /// registry's flag, so one store flips all of them.
    enabled: Arc<AtomicBool>,
}

impl std::fmt::Debug for KvAwarePolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvAwarePolicy")
            .field("scorers", &self.scorers.len())
            .field("params", &self.params)
            .field("registered_targets", &self.targets.len())
            .finish()
    }
}

impl KvAwarePolicy {
    fn stage_work<'work, 'tokens>(
        &'work self,
        inputs: &'work [(&'work dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &'work mut PromptHashes<'tokens>,
        stage: WorkStage,
    ) -> impl Iterator<Item = PdWorkPrice> + use<'work, 'tokens> {
        let nixl_pull = matches!(stage, WorkStage::Decode { nixl_pull: true });
        hashes.set_stage_targets(inputs, nixl_pull);
        let track_placement = hashes.hashes.placement.is_some();
        hashes.hashes.allow_pool = !nixl_pull && track_placement;
        hashes.hashes.track_misses = matches!(stage, WorkStage::Prefill) && track_placement;
        hashes.verify_hits = track_placement;
        let mut lookups = crate::metrics::PlacementLookups::default();
        let mut unique = hashes.hashes.single_target.then_some(true);
        inputs.iter().map(move |&(worker, prompts, credit)| {
            let binding = self.binding_for_worker(worker);
            let identity_verified = credit && binding.cache_key.is_some();
            let mut params = CostParams {
                block_size: binding.block_size,
                ..self.params
            };
            if matches!(stage, WorkStage::Decode { .. }) {
                // Only device-resident blocks reduce new Decode occupancy.
                // Host, external, and disk pages still need GPU blocks on arrival.
                // Prefill retains tiered credit because those pages avoid recompute.
                params.transfer_credits.host_pinned = 0.0;
                params.transfer_credits.external = 0.0;
                params.transfer_credits.disk = 0.0;
            }
            let mut input_tokens = 0u64;
            let mut additional_tokens = 0u64;
            let mut lookup_available =
                matches!(stage, WorkStage::Prefill) && identity_verified && !prompts.is_empty();
            let mut local_available = lookup_available;
            let mut local_additional_tokens = 0u64;
            let mut uses_pool = false;
            let mut decode_pool_credit = 0u64;
            let mut predicted_cached_tokens = None;
            let mut has_prefix = false;
            let (count, copies) = WorkerPrompts::Batch(prompts).pricing_inputs(
                identity_verified
                    && matches!(stage, WorkStage::Prefill)
                    && !hashes.hashes.has_images(),
            );
            for tokens in &prompts[..count] {
                let context = u64::try_from(tokens.len()).unwrap_or(u64::MAX);
                input_tokens = input_tokens.saturating_add(context);
                if !identity_verified {
                    continue;
                }
                let (matches, coverage) = Self::cached_matches(
                    hashes,
                    &mut lookups,
                    &binding,
                    tokens,
                    None,
                    None,
                    || {
                        count == 1
                            && *unique.get_or_insert_with(|| {
                                all_unique(inputs.iter().map(|(w, _, _)| w.url()))
                            })
                    },
                );
                lookup_available &= coverage.available;
                local_available &= coverage.local;
                let local_hits = matches.local_hits();
                let candidate = CandidateView {
                    target: &binding.index_target,
                    matches: match stage {
                        WorkStage::Prefill => &matches.hits,
                        WorkStage::Decode { .. } => local_hits.unwrap_or(&matches.hits),
                    },
                    load: LoadSample::default(),
                    input_tokens: tokens.len(),
                    prefill_tokens: None,
                };
                let additional = match stage {
                    WorkStage::Prefill if !matches.hits.is_empty() => {
                        let prefix = prefix_estimate_with_store(
                            &candidate,
                            &params,
                            &matches.store_disk_continuations,
                        );
                        has_prefix |= prefix.predicted_cached_tokens != 0;
                        if prompts.len() == 1 && (has_prefix || coverage.local) {
                            predicted_cached_tokens = Some(prefix.predicted_cached_tokens);
                        }
                        prefix.remaining_work(tokens.len())
                    }
                    WorkStage::Prefill => {
                        // A local miss can reuse a proof from an earlier lookup.
                        if prompts.len() == 1 && track_placement && coverage.local {
                            predicted_cached_tokens = Some(0);
                        }
                        context
                    }
                    WorkStage::Decode { .. } => {
                        let reused = prefix_estimate(&candidate, &params).credited_tokens as u64;
                        let reused = if nixl_pull {
                            binding.matches.nixl_decode_credit(
                                binding.index_target.dp_rank,
                                tokens.len(),
                                reused,
                            )
                        } else {
                            reused
                        };
                        // Each request holds one copy of the prompt across its sequences.
                        // Count its uncached remainder once so rankings use the same
                        // per-request units as the Decode ledger.
                        context.saturating_sub(reused)
                    }
                };
                uses_pool |= local_hits.is_some();
                let local = local_hits.map_or(additional, |hits| match stage {
                    WorkStage::Prefill => request_prefill_tokens(
                        &CandidateView {
                            matches: hits,
                            ..candidate
                        },
                        &params,
                    ),
                    WorkStage::Decode { .. } => {
                        // Shared Store reuse only breaks ties. Restored pages
                        // still take up the same number of new Decode GPU pages.
                        let transfer_params = CostParams {
                            block_size: params.block_size,
                            ..self.params
                        };
                        let local_work = request_prefill_tokens(&candidate, &transfer_params);
                        let pool_work = prefix_estimate_with_store(
                            &CandidateView {
                                matches: &matches.hits,
                                ..candidate
                            },
                            &transfer_params,
                            &matches.store_disk_continuations,
                        )
                        .remaining_work(tokens.len());
                        decode_pool_credit =
                            decode_pool_credit.saturating_add(local_work.saturating_sub(pool_work));
                        additional
                    }
                });
                local_additional_tokens = local_additional_tokens.saturating_add(local);
                additional_tokens = additional_tokens.saturating_add(additional);
            }
            if copies > 1 {
                input_tokens = input_tokens.saturating_mul(copies as u64);
                additional_tokens = additional_tokens.saturating_mul(copies as u64);
                local_additional_tokens = local_additional_tokens.saturating_mul(copies as u64);
            }
            PdWorkPrice {
                local_available,
                has_prefix,
                additional_tokens: if identity_verified {
                    additional_tokens
                } else {
                    input_tokens
                },
                local_additional_tokens: uses_pool.then_some(local_additional_tokens),
                decode_pool_credit,
                input_tokens,
                target: binding.index_target.clone(),
                identity_verified,
                lookup_available,
                predicted_cached_tokens,
            }
        })
    }

    fn prepare_pd_prices<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
        stage: WorkStage,
    ) -> Option<PdWorkPrices> {
        hashes.hashes.placement = Some(Vec::with_capacity(inputs.len()));
        let workers = inputs
            .iter()
            .zip(self.stage_work(inputs, hashes, stage))
            .try_fold(
                WorkerMap::with_capacity(inputs.len()),
                |mut workers, ((worker, _, _), price)| {
                    if !price.identity_verified && !matches!(stage, WorkStage::Prefill) {
                        return None;
                    }
                    workers.insert(worker.url().to_owned(), price);
                    Some(workers)
                },
            );
        let placement = hashes.hashes.placement.take().unwrap_or_default();
        let workers = workers?;
        let mut evidence: WorkerMap<_, smallvec::SmallVec<[_; 1]>> =
            WorkerMap::with_capacity(workers.len().min(placement.len()));
        for proof in placement {
            evidence
                .entry(proof.target().clone())
                .or_default()
                .push(proof);
        }
        Some(PdWorkPrices { workers, evidence })
    }

    pub fn new(params: CostParams) -> Self {
        let slots = Arc::new(InMemorySlotManager::new());
        let mut policy = Self::with_components(
            Arc::new(EmptyMatchProvider),
            slots.clone(),
            vec![Arc::new(MultiplicativeScorer)],
            Arc::new(TemperaturePicker::new(params.router_temperature)),
            params,
        );
        policy.slot_manager = Some(slots);
        policy.prefix_scoring = true;
        policy
    }

    /// Share one affinity table across per-model policy instances.
    pub(crate) fn with_shared_affinity(mut self, table: Arc<KvAffinityTable>) -> Self {
        self.affinity = table;
        self
    }

    pub fn with_components(
        matches: Arc<dyn TieredMatchProvider>,
        load: Arc<dyn LoadProvider>,
        scorers: Vec<Arc<dyn Scorer>>,
        picker: Arc<dyn Picker>,
        params: CostParams,
    ) -> Self {
        Self {
            matches,
            load,
            slot_manager: None,
            scorers,
            prefix_scoring: false,
            picker,
            params,
            targets: DashMap::default(),
            decode_tie_cursor: AtomicU64::new(0),
            affinity: Arc::new(KvAffinityTable::new()),
            selection_lock: Mutex::new(()),
            #[cfg(test)]
            last_transfer_plan: Mutex::new(None),
            next_generation: AtomicU64::new(1),
            completion_history: history::Store::default(),
            transfer_planner: None,
            peers: PeerDirectory::new(),
            next_transfer_plan_id: AtomicU64::new(1),
            peer_fetch: None,
        }
    }

    /// Build the policy in active mode: planned requests get a peer fetch
    /// grant, at most `max_inflight_per_source` at a time per source worker.
    /// `enabled` is the kill switch flag, owned by the caller: every policy
    /// built with the same flag is enabled and disabled together, and the
    /// flag's current value applies from the start.
    pub(crate) fn with_shared_peer_fetch(
        mut self,
        max_inflight_per_source: usize,
        enabled: Arc<AtomicBool>,
    ) -> Self {
        self.peer_fetch = Some(PeerFetchState {
            limiter: PeerFetchLimiter::new(max_inflight_per_source),
            enabled,
        });
        self
    }

    /// Whether the policy was built in active mode, whatever the current
    /// state of its kill switch.
    pub fn is_peer_fetch_active_mode(&self) -> bool {
        self.peer_fetch.is_some()
    }

    /// Whether planned requests are currently acted on (active mode) rather
    /// than only reported (shadow mode).
    pub fn peer_fetch_enabled(&self) -> bool {
        self.peer_fetch
            .as_ref()
            .is_some_and(|state| state.enabled.load(Ordering::Acquire))
    }

    /// Runtime kill switch: `false` drops back to shadow mode for requests
    /// selected from now on (in-flight fetches finish normally); `true`
    /// re-enables active mode. Returns the resulting state. The flag may be
    /// shared: a policy built by a `PolicyRegistry` stores to the registry's
    /// flag, which flips every active policy that registry built (see
    /// `PolicyRegistry::set_peer_fetch_enabled`). A policy that was not built
    /// active has no peer fetch state, so it stays as built and this returns
    /// `false`. Test-only: production uses
    /// `PolicyRegistry::set_peer_fetch_enabled_if_active`.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn set_peer_fetch_enabled(&self, enabled: bool) -> bool {
        match &self.peer_fetch {
            Some(state) => {
                super::store_peer_fetch_enabled(&state.enabled, enabled);
                enabled
            }
            None => false,
        }
    }

    /// In-flight peer fetches against a source worker (test and diagnostics).
    pub fn peer_fetch_inflight(&self, source_url: &str) -> usize {
        self.peer_fetch
            .as_ref()
            .map_or(0, |state| state.limiter.inflight(source_url))
    }

    /// Enable transfer planning. Plans are attached to receipts
    /// but never change routing.
    pub(crate) fn with_transfer_planner(mut self, planner: Arc<dyn PeerFetchPlanner>) -> Self {
        self.transfer_planner = Some(planner);
        self
    }

    /// Whether a shadow transfer planner is installed.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn has_transfer_planner(&self) -> bool {
        self.transfer_planner.is_some()
    }

    /// Declare what a worker can do for KV transfer. Replaced on re-register;
    /// the worker's reported endpoint is kept.
    /// Survives `unregister_target`: only engine-reported capabilities are
    /// dropped when a worker is removed.
    pub fn register_transfer_capability(
        &self,
        worker_url: impl Into<String>,
        capability: TransferCapability,
    ) {
        let worker_url = worker_url.into();
        let _guard = self.selection_lock.lock();
        self.peers
            .register_transfer_capability(&worker_url, capability);
    }

    /// Apply (or clear, with `None`) the engine's validated peer-lookup record
    /// for a registered worker. Runs under the selection lock that register
    /// and unregister use, and ignores a worker that is no longer registered,
    /// so a late discovery result cannot resurrect entries for a removed one.
    ///
    /// A static capability for the worker wins over the engine record (an
    /// operator override); the address is still stored. With `None`, only an
    /// engine-sourced capability is removed. Tests only: production applies
    /// records through `apply_peer_lookup_locked`.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn apply_peer_lookup(&self, worker_url: &str, record: Option<&PeerLookupRecord>) {
        let _guard = self.selection_lock.lock();
        self.apply_peer_lookup_locked(worker_url, record);
    }

    /// `apply_peer_lookup` for a caller that holds `selection_lock`.
    fn apply_peer_lookup_locked(&self, worker_url: &str, record: Option<&PeerLookupRecord>) {
        if !self.targets.contains_key(worker_url) {
            return;
        }
        self.peers.apply_lookup(worker_url, record);
    }

    /// Where `worker_url` accepts peer KV fetches, if its engine reported a
    /// valid record. A capability without an address can be planned but not
    /// fetched; active mode requires this on the source.
    pub fn peer_endpoint(&self, worker_url: &str) -> Option<PeerEndpoint> {
        self.peers.peer_endpoint(worker_url)
    }

    /// Register a pre-validated capability table (see
    /// `peer_fetch_capability::parse_static_capabilities`). Workers not in the
    /// table keep whatever they had.
    pub fn register_static_capabilities(
        &self,
        capabilities: impl IntoIterator<Item = (String, (TransferCapability, Option<Arc<str>>))>,
    ) {
        for (url, (capability, pin)) in capabilities {
            if let Some(pin) = pin {
                self.peers.pin_trusted_host(url.clone(), pin);
            }
            self.register_transfer_capability(url, capability);
        }
    }

    pub fn register_target(&self, worker_url: impl Into<String>, target: RoutableTarget) {
        let _guard = self.selection_lock.lock();
        self.register_target_locked(worker_url.into(), target);
    }

    /// `register_target` for a caller that holds `selection_lock`.
    fn register_target_locked(&self, worker_url: String, target: RoutableTarget) {
        self.register_binding_locked(
            worker_url,
            target.clone(),
            target,
            None,
            self.matches.clone(),
            None,
        );
    }

    pub fn register_target_with_cache_identity(
        &self,
        worker_url: impl Into<String>,
        target: RoutableTarget,
        cache_key: CacheKey,
        matches: Arc<dyn TieredMatchProvider>,
    ) {
        let _guard = self.selection_lock.lock();
        let publisher = target.instance_id.clone();
        self.register_cached_slot_locked(
            worker_url.into(),
            target,
            publisher,
            cache_key,
            matches,
            None,
        );
    }

    /// `register_target_with_cache_identity` for a caller that holds
    /// `selection_lock`. `publisher` is the engine instance that publishes the
    /// slot's KV events.
    fn register_cached_slot_locked(
        &self,
        worker_url: String,
        target: RoutableTarget,
        publisher: Arc<str>,
        cache_key: CacheKey,
        matches: Arc<dyn TieredMatchProvider>,
        history: Option<HistoryRegistration>,
    ) {
        let Some(dp_rank) = matches.index_rank(target.dp_rank) else {
            return self.register_target_locked(worker_url, target);
        };
        let index_target = RoutableTarget {
            instance_id: publisher,
            dp_rank,
        };
        let history = history.and_then(|registration| registration.for_rank(dp_rank));
        self.register_binding_locked(
            worker_url,
            target,
            index_target,
            Some(cache_key),
            matches,
            history,
        );
    }

    /// Insert a registration. The caller holds `selection_lock`.
    fn register_binding_locked(
        &self,
        worker_url: String,
        target: RoutableTarget,
        index_target: RoutableTarget,
        cache_key: Option<CacheKey>,
        matches: Arc<dyn TieredMatchProvider>,
        history: Option<HistoryRegistration>,
    ) {
        let block_size = cache_key
            .as_ref()
            .map_or(self.params.block_size, |key| key.block_size);
        let shared_prefix = cache_key
            .as_ref()
            .and_then(|_| matches.shared_prefix_lookup(index_target.dp_rank));
        let old = self.targets.insert(
            worker_url,
            Arc::new(RegisteredBinding {
                binding: TargetBinding {
                    index_target,
                    target,
                    generation: self.next_generation.fetch_add(1, Ordering::AcqRel),
                    cache_key,
                    matches,
                    block_size,
                },
                shared_prefix,
                history,
            }),
        );
        if let Some(old) = old {
            self.remove_target_history(&old);
        }
    }

    /// Register a worker with the history and peer records discovery reported.
    fn register_worker_slot(
        &self,
        worker: &dyn Worker,
        info: Option<&WorkerKvInfo>,
        matches: Option<Arc<dyn TieredMatchProvider>>,
        history: Option<HistoryRegistration>,
    ) {
        let local = worker.dp_rank().unwrap_or(0) as u32;
        let publisher: Arc<str> = Arc::from(
            info.map(|info| info.instance_id.as_str())
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| worker.base_url()),
        );
        // HTTP origins can share an engine instance ID but serve separate local ranks.
        // Keep the load key stable even while discovery is unavailable.
        let target = RoutableTarget {
            instance_id: if crate::backend::is_grpc_url(worker.base_url()) {
                publisher.clone()
            } else {
                Arc::from(worker.base_url())
            },
            dp_rank: local,
        };
        // One lock acquisition covers the target and its peer registration.
        let _guard = self.selection_lock.lock();
        match (info.and_then(|info| info.cache_key.clone()), matches) {
            (Some(cache_key), Some(matches)) => {
                self.register_cached_slot_locked(
                    worker.url().to_owned(),
                    target,
                    publisher,
                    cache_key,
                    matches,
                    history,
                );
            }
            _ => self.register_target_locked(worker.url().to_owned(), target),
        }
        // Each registered worker is one (URL, DP rank): attach the record whose
        // rank matches, rank 0 for a worker without a dp_rank.
        self.apply_peer_lookup_locked(
            worker.url(),
            info.and_then(|info| info.peer_lookup.get(&local)),
        );
    }

    pub fn unregister_target(&self, worker_url: &str) {
        let _guard = self.selection_lock.lock();
        // Static capabilities are operator config and outlive the worker; only
        // an engine-reported one is dropped with it.
        self.peers.drop_engine_owned(worker_url);
        if let Some((_, binding)) = self.targets.remove(worker_url) {
            self.next_generation.fetch_add(1, Ordering::AcqRel);
            self.remove_target_history(&binding);
            if let Some(slot_manager) = &self.slot_manager {
                slot_manager.unregister_target(&binding.target);
            }
            // Sessions bound to the removed target fail validation on their
            // next request and reselect by their stage's own score.
            self.affinity.remove_target(&binding.target);
        }
    }

    /// Test-only probe of registration state: whether `worker_url` still has
    /// a KV target registered. Pins the removal paths that must unregister by
    /// the removed worker's type.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn target_registered(&self, worker_url: &str) -> bool {
        self.targets.contains_key(worker_url)
    }

    pub fn slot_manager(&self) -> Option<Arc<dyn SlotManager>> {
        self.slot_manager.clone()
    }

    pub fn target_for_worker(&self, worker: &dyn Worker) -> RoutableTarget {
        self.targets
            .get(worker.url())
            .map(|entry| entry.target.clone())
            .unwrap_or_else(|| RoutableTarget {
                instance_id: Arc::from(worker.base_url()),
                dp_rank: worker.dp_rank().unwrap_or(0) as u32,
            })
    }

    /// A provisional pin must not replace a live binding to another Decode worker.
    pub(crate) fn allows_decode_pin(&self, workers: &[Arc<dyn Worker>], digest: &[u8; 32]) -> bool {
        self.affinity.get(digest).is_none_or(|record| {
            record.is_expired(Instant::now()) || self.binding_position(&record, workers).is_some()
        })
    }

    /// Position of a record's target among the candidates while its
    /// registration generation is still current and the target is available.
    fn binding_position(
        &self,
        record: &AffinityRecord,
        workers: &[Arc<dyn Worker>],
    ) -> Option<usize> {
        workers.iter().position(|worker| {
            worker.is_available()
                && self.targets.get(worker.url()).is_some_and(|binding| {
                    binding.target == *record.target()
                        && binding.generation != 0
                        && binding.generation == record.generation()
                })
        })
    }

    fn binding_for_worker(&self, worker: &dyn Worker) -> WorkerBinding {
        self.targets
            .get(worker.url())
            .map(|entry| {
                WorkerBinding::Registered(entry.value().clone(), PredictionShape::Unavailable)
            })
            .unwrap_or_else(|| {
                let target = RoutableTarget {
                    instance_id: Arc::from(worker.base_url()),
                    dp_rank: worker.dp_rank().unwrap_or(0) as u32,
                };
                WorkerBinding::Unregistered(
                    TargetBinding {
                        index_target: target.clone(),
                        target,
                        generation: 0,
                        cache_key: None,
                        matches: self.matches.clone(),
                        block_size: self.params.block_size,
                    },
                    PredictionShape::Unavailable,
                )
            })
    }

    /// A registered, target-scoped provider needs no memo when this stage has
    /// one distinct prompt and can visit the registration only once.
    fn cached_matches<'a, 'tokens>(
        cache: &'a mut PromptHashes<'tokens>,
        lookups: &mut crate::metrics::PlacementLookups,
        binding: &WorkerBinding,
        tokens: &'tokens [u32],
        lora_name: Option<&str>,
        fallback: Option<&'static str>,
        single_use: impl FnOnce() -> bool,
    ) -> (Cow<'a, MatchLookup>, LookupCoverage) {
        let registered = binding.registered();
        let binding: &TargetBinding = binding;
        let tokens = cache.hashes.canonical_prompt(tokens);
        let scoped = binding.matches.target_scoped();
        let verify_hits = cache.verify_hits;
        let mut lookup = |hashes: &mut RequestHashCache<'tokens>| {
            if let Some(reason) = fallback {
                lookups.record(reason);
                return (ObservedMatches::default(), None);
            }
            if tokens.is_empty() {
                return (ObservedMatches::default(), None);
            }
            // The memo deduplicates equal prompts. For distinct prompts reuse
            // only the source proof, never a previous prompt's page result.
            if let Some((generation, proof)) = &cache.miss_source {
                if *generation == binding.generation
                    && hashes.track_misses
                    && binding.matches.confirms_batch_miss(
                        tokens,
                        binding.index_target.dp_rank,
                        hashes,
                    )
                {
                    lookups.record("miss");
                    return (
                        ObservedMatches {
                            available: true,
                            ..Default::default()
                        },
                        Some(proof.clone()),
                    );
                }
            }
            let start = binding.cache_key.as_ref().map(|_| Instant::now());
            let evidence_start = hashes.placement.as_ref().map(Vec::len);
            let mut observed = binding.matches.observed_matches_with_cache(
                tokens,
                binding.block_size,
                lora_name,
                binding.index_target.dp_rank,
                hashes,
            );
            let matches = &mut observed.matches;
            let hit_count = matches.hits.len();
            if let Some(start) = evidence_start {
                let evidence = hashes.placement.as_deref().unwrap_or_default();
                let evidence = &evidence[start..];
                // Each lookup must prove its own hits before they enter the memo.
                matches.retain_hits(|hit, is_local| {
                    let verified = evidence.iter().any(|proof| {
                        proof.has_hit
                            && proof.target() == &hit.target
                            && proof.is_pool() != is_local
                    });
                    observed.available &= verified;
                    !verify_hits || verified
                });
                if !matches.store_disk_continuations.is_empty()
                    && !evidence.iter().any(|proof| {
                        proof.has_hit && proof.is_pool() && proof.target() == &binding.index_target
                    })
                {
                    observed.available = false;
                    matches.store_disk_continuations.clear();
                }
            }
            if let Some(start) = start {
                crate::metrics::RouterMetrics::record_kv_index_lookup(
                    !matches.hits.is_empty(),
                    start.elapsed(),
                );
                if matches.hits.is_empty() {
                    crate::metrics::RouterMetrics::record_kv_index_misses(
                        binding.hash_contract_failed(),
                        1,
                    );
                }
            }
            lookups.record(if hit_count != matches.hits.len() {
                "unevidenced"
            } else if binding.cache_key.is_none() {
                "index_unavailable"
            } else if matches.hits.is_empty() {
                "miss"
            } else {
                "hit"
            });
            if scoped {
                matches.retain_hits(|hit, _| hit.target == binding.index_target);
            } else {
                // Mooncake continuations are produced by the target-scoped provider.
                matches.store_disk_continuations.clear();
            }
            (
                observed,
                evidence_start.map(|start| start..hashes.placement.as_ref().unwrap().len()),
            )
        };
        // Dense memos are shared. Check this target against this query's proofs.
        let coverage = |observed: &ObservedMatches,
                        range: &Option<std::ops::Range<usize>>,
                        hashes: &RequestHashCache<'_>| {
            if !observed.available {
                return LookupCoverage {
                    placement: range.clone().unwrap_or_default(),
                    ..Default::default()
                };
            }
            // A Store proof can cover a prompt whose local stream is cold.
            // Preserve the distinction before summing work across prompts.
            let Some(range) = range else {
                return LookupCoverage {
                    available: true,
                    placement: 0..0,
                    local: observed.matches.local_hits().is_none(),
                };
            };
            let mut result = LookupCoverage {
                placement: range.clone(),
                ..Default::default()
            };
            for proof in &hashes.placement.as_ref().unwrap()[range.clone()] {
                if proof.target() == &binding.index_target {
                    result.available = true;
                    if !proof.is_pool() {
                        result.local = true;
                        break;
                    }
                }
            }
            result
        };
        if scoped && binding.generation != 0 && single_use() {
            let (observed, range) = lookup(&mut cache.hashes);
            let known = coverage(&observed, &range, &cache.hashes);
            return (Cow::Owned(observed.matches), known);
        }
        let scope = if !scoped {
            MatchScope::Shared(
                ProviderIdentity(binding.matches.clone()),
                binding.cache_key.clone(),
            )
        } else if binding.generation != 0 {
            MatchScope::Registered(binding.generation)
        } else {
            MatchScope::Unregistered(binding.index_target.clone())
        };
        let (observed, range) = cache
            .matches
            .entry((scope, PromptKey(tokens), cache.hashes.track_misses))
            .or_insert_with(|| lookup(&mut cache.hashes));
        let hits = &observed.matches;
        let available = coverage(observed, range, &cache.hashes);
        if available.local
            && hits.hits.is_empty()
            && registered.is_some_and(|b| b.shared_prefix.is_some())
            && binding.generation != 0
            && scoped
            && cache.hashes.track_misses
            && cache.hashes.stop_at_gap
            && !cache.hashes.single_target
            && lora_name.is_none()
            && !cache.hashes.has_images()
        {
            cache.miss_source = range.clone().map(|proof| (binding.generation, proof));
        }
        let result = if scoped || hits.hits.is_empty() {
            Cow::Borrowed(hits)
        } else {
            let for_target = |hit: &&TierMatch| hit.target == binding.index_target;
            Cow::Owned(MatchLookup {
                hits: hits.hits.iter().filter(for_target).cloned().collect(),
                local_hit_count: hits
                    .local_hits()
                    .map(|hits| hits.iter().filter(for_target).count()),
                ..MatchLookup::default()
            })
        };
        (result, available)
    }

    pub fn select_worker_with_token_ids(
        &self,
        workers: &[Arc<dyn Worker>],
        token_ids: Option<&[u32]>,
    ) -> Option<usize> {
        self.select_worker_pure(workers, token_ids, None, None)
            .map(|(worker_index, _)| worker_index)
    }

    /// The generic policy path returns a worker choice and accounts load by
    /// request count. The receipt path commits the Prefill token reservation.
    fn select_worker_pure(
        &self,
        workers: &[Arc<dyn Worker>],
        token_ids: Option<&[u32]>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Option<(usize, CostDecision)> {
        let plan = self.prepare_selection(
            workers,
            QualifiedKvInput {
                tokens: KvRequestTokens::Shared(token_ids),
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            &SelectionIdentity {
                lora_name,
                cache_salt,
                affinity_key: None,
            },
            false,
            false,
            false,
        )?;
        let candidates = self.candidate_views(workers, &plan);
        let (costs, components) = self.score_candidates(&plan, &candidates)?;
        let position = self.pick_position(plan.has_tokens, &costs, &components, None)?;
        let (worker_index, decision) =
            self.decision_for_position(&plan, &costs, &components, position);
        workers[worker_index].record_policy_decision(self.name());
        Some((worker_index, decision))
    }

    /// Select, reserve, and bind atomically. KV queries run outside every
    /// lock; the short critical section rechecks the affinity table, samples
    /// fresh load, picks (or reuses the bound target), and reserves slot and
    /// worker load. Ordinary load changes never migrate a valid binding, and
    /// a per-request retry exclusion never rewrites one.
    pub fn select_worker_with_receipt(
        &self,
        workers: &[Arc<dyn Worker>],
        token_ids: Option<&[u32]>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        self.select_worker_with_inputs(
            workers,
            KvRequestTokens::Shared(token_ids),
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }

    pub fn select_worker_with_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        self.select_worker_with_qualified_inputs(
            workers,
            QualifiedKvInput {
                tokens,
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }

    /// Score an immutable Program snapshot without taking execution load,
    /// learning affinity, or emitting an actual worker-selection metric.
    pub(crate) fn recommend_program(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        running: &[usize],
    ) -> Option<usize> {
        let identity = SelectionIdentity {
            lora_name,
            cache_salt,
            affinity_key: None,
        };
        let mut plan = self.prepare_selection(workers, input, &identity, true, false, false)?;
        plan.discard_revoked_credit();
        let mut views = self.candidate_views(workers, &plan);
        let mut pins = Vec::new();
        let mut has_credit = false;
        for (position, view) in views.iter_mut().enumerate() {
            // The prepared plan can exclude workers. Reports use original worker indices.
            view.load.active_requests = view
                .load
                .active_requests
                .max(*running.get(plan.healthy[position])?);
            let params = CostParams {
                block_size: plan.bindings[position].block_size,
                ..self.params
            };
            if request_prefill_tokens(view, &params) >= view.input_tokens as u64 {
                continue;
            }
            // Use the same lookup evidence as dispatch. HTTP load is keyed by
            // origin, but the publisher's instance ID and rank own the KV proof.
            if let Some((guards, _)) = pin_credit(plan.placement_for(position)) {
                pins.extend(guards);
                has_credit = true;
            } else {
                view.matches = &[];
                view.prefill_tokens = None;
            }
        }
        let position = if has_credit {
            let (costs, components) = self.score_candidates(&plan, &views)?;
            self.pick_among(plan.has_tokens, &costs, &components)?
        } else {
            // A cold Program may stay on this rank for many turns.
            (0..views.len()).min_by_key(|&i| {
                let load = views[i].load;
                (load.active_requests, load.active_prefill_tokens)
            })?
        };
        Some(plan.healthy[position])
    }

    /// Receipt only: any peer fetch grant is dropped, which frees its slot.
    /// The router selects through `select_with_kv_observation*` to keep it.
    pub(crate) fn select_worker_with_qualified_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        self.select_worker_inner(
            workers,
            input,
            SelectionIdentity {
                lora_name,
                cache_salt,
                affinity_key,
            },
            excluded_workers,
            None,
            if crate::otel_trace::is_otel_enabled() {
                SelectionObservation::TraceOnly
            } else {
                SelectionObservation::None
            },
        )
        .map(|(selection, _, _, _)| selection.receipt)
    }

    fn select_worker_inner(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        identity: SelectionIdentity<'_>,
        excluded_workers: &[String],
        history: Option<&CompletionHistoryRequest>,
        observation: SelectionObservation,
    ) -> Option<HistoryKvSelection> {
        let predict = matches!(observation, SelectionObservation::WithPrediction);
        let decision_started = Instant::now();
        let SelectionIdentity {
            lora_name,
            cache_salt,
            affinity_key,
        } = identity;
        let history = history.filter(|_| history::eligible(&self.params, &identity));
        let digest = affinity_key.map(|key| key.scoped_digest(lora_name, cache_salt));
        let reserve_prefill = self.slot_manager.is_some();
        // Custom policies without a slot still need evidence to revoke stale hits.
        let observe = !reserve_prefill || !matches!(observation, SelectionObservation::None);
        let mut pin_failed = false;
        // After three stale placement snapshots, score live load and full input
        // work without querying the index or granting KV credit.
        for attempt in 0..=3 {
            let generation = self.next_generation.load(Ordering::Acquire);
            let fallback_guard = (attempt == 3).then(|| self.selection_lock.lock());
            let mut plan = if fallback_guard.is_some() {
                let (healthy, bindings) = self.selection_targets(workers)?;
                let count = healthy.len();
                let input_tokens: Vec<_> = healthy
                    .iter()
                    .map(|&index| {
                        input
                            .tokens
                            .prompts_for(workers[index].as_ref())
                            .input_tokens()
                    })
                    .collect();
                let max_known_input = input_tokens.iter().flatten().copied().max().unwrap_or(0);
                SelectionPlan {
                    healthy,
                    bindings,
                    grouped: vec![Vec::new(); count],
                    lookup_available: vec![false; count],
                    input_tokens: input_tokens
                        .into_iter()
                        .map(|tokens| tokens.unwrap_or(max_known_input))
                        .collect(),
                    prefill_tokens: vec![None; count],
                    peer_hits: Vec::new(),
                    placement: Vec::new(),
                    history: history::Evidence::default(),
                    store: HashMap::new(),
                    has_tokens: max_known_input > 0,
                }
            } else {
                self.prepare_selection(
                    workers,
                    input,
                    &identity,
                    // Tracing alone must not change which hits count for scoring.
                    reserve_prefill || predict,
                    observe,
                    history.is_some(),
                )?
            };
            // Token comparisons happen outside the reservation lock.
            let mut hints = history
                .filter(|_| fallback_guard.is_none())
                .map(|request| history::Attempt::prepare(request, self, workers, input, &plan));
            let guard = fallback_guard.unwrap_or_else(|| self.selection_lock.lock());
            // A stable registry needs no second map lookup per candidate. If any
            // registration changed, retry only for changes to this snapshot.
            let changed = generation != self.next_generation.load(Ordering::Acquire);
            let stale = plan
                .healthy
                .iter()
                .zip(&plan.bindings)
                .any(|(&index, prepared)| {
                    let worker = &workers[index];
                    !worker.is_available()
                        || (changed
                            && self
                                .targets
                                .get(worker.url())
                                .map_or(0, |binding| binding.generation)
                                != prepared.generation)
                });
            if stale {
                drop(guard);
                continue;
            }
            plan.discard_revoked_credit();
            let excluded = |position: usize| {
                excluded_workers
                    .iter()
                    .any(|url| workers[plan.healthy[position]].url() == url.as_str())
            };
            let candidates = self.candidate_views(workers, &plan);
            let (costs, components) = self.score_candidates(&plan, &candidates)?;

            // Recheck the table inside the critical section. Affinity selects
            // a worker; cache credit still comes from that worker's evidence.
            let acquired = digest
                .as_ref()
                .and_then(|digest| self.affinity.acquire(digest));
            let affinity_position = acquired
                .as_ref()
                .and_then(|record| self.affinity_position(&plan, record));
            let bound_position = affinity_position.filter(|&position| !excluded(position));
            let used_binding = bound_position.is_some();
            let mut history_pins = None;
            let (position, mut record) = match bound_position {
                Some(position) => (position, acquired),
                None => {
                    if let Some(record) = acquired {
                        record.release_ref();
                    }
                    let eligible = Self::eligible_positions(workers, &plan, excluded_workers);
                    let mut position = self.pick_position(
                        plan.has_tokens,
                        &costs,
                        &components,
                        eligible.as_deref(),
                    )?;
                    if let Some(hints) = &mut hints {
                        (position, history_pins) = hints.refine(
                            position,
                            eligible.as_deref(),
                            &costs,
                            &components,
                            &candidates,
                            &plan,
                        );
                    }
                    (position, None)
                }
            };
            let binding = &plan.bindings[position];
            let target = binding.target.clone();
            let (worker_index, decision) =
                self.decision_for_position(&plan, &costs, &components, position);
            let candidate = &candidates[position];
            let params = CostParams {
                block_size: binding.block_size,
                ..self.params
            };
            let prefix = candidate
                .prefill_tokens
                .is_none()
                .then(|| prefix_estimate(candidate, &params));
            let new_prefill_tokens = candidate.prefill_tokens.unwrap_or_else(|| {
                prefix
                    .as_ref()
                    .expect("single prompt estimate")
                    .remaining_work(candidate.input_tokens)
            });
            let placement_pins = if reserve_prefill
                && history_pins.is_none()
                && (!plan.grouped[position].is_empty()
                    || new_prefill_tokens < plan.input_tokens[position] as u64)
            {
                let Some(pins) = pin_credit(plan.placement_for(position)) else {
                    pin_failed = true;
                    if let Some(record) = record {
                        record.release_ref();
                    }
                    continue;
                };
                Some(pins)
            } else {
                None
            };
            let complete = placement_pins
                .as_ref()
                .is_none_or(|(_, complete)| *complete);
            let mut lookup_available = observe && plan.lookup_available[position] && complete;
            let mut prediction = (predict && complete)
                .then(|| plan.prediction_at(position, prefix.as_ref()))
                .flatten();
            // A known miss is an observation too, including batch and public
            // receipt calls without a physical cache prediction or slot.
            let observation_pins = if placement_pins.is_none()
                && history_pins.is_none()
                && (lookup_available
                    || matches!(prediction, Some(KvRoutePrediction::Single { .. })))
            {
                match PlacementEvidence::try_pin_all(plan.placement_for(position)) {
                    Ok(pins) => Some(pins),
                    Err(_) => {
                        prediction = None;
                        lookup_available = false;
                        None
                    }
                }
            } else {
                None
            };
            // Retry exclusions preserve a valid binding. Bind a new target
            // only once the selected placement is ready to commit.
            if affinity_position.is_none() && binding.generation != 0 {
                record = digest.and_then(|digest| {
                    self.affinity
                        .bind(digest, target.clone(), binding.generation)
                });
            }
            let outcome = if used_binding {
                "sticky_hit"
            } else if attempt == 3 && pin_failed {
                "placement_pin_failed"
            } else if attempt == 3 {
                "registration_churn"
            } else if history_pins.is_some() {
                "history_hint"
            } else if !plan.has_tokens {
                "missing_tokens"
            } else if let Some(reason) = Self::credit_fallback(cache_salt, true) {
                reason
            } else if plan.bindings[position].cache_key.is_none() {
                "unverified_identity"
            } else {
                "prefix_cost"
            };
            // Reserve the actual target's slot and worker load before unlocking.
            // Peer fetch planning changes no routing state, so it runs after
            // the unlock below.
            let slot = self.slot_manager.as_ref().map(|manager| {
                manager.begin_prefill(&target, new_prefill_tokens);
                KvRequestSlot::new(manager.clone(), target, new_prefill_tokens, record.take())
            });
            // No slot guard will run; release the reference inline.
            if slot.is_none() {
                if let Some(record) = record {
                    record.release_ref();
                }
            }
            if let Some(worker) = workers.get(worker_index) {
                worker.increment_load();
            }
            // Lifecycle checks can take a mutex that precedes source locks.
            drop((placement_pins, observation_pins, history_pins));
            let history_decision = hints
                .as_ref()
                .map(|hints| hints.selected(position, binding));
            drop(guard);
            let observation = history_decision.and_then(history::Decision::observation);
            let known_input = input
                .tokens
                .prompts_for(workers[worker_index].as_ref())
                .input_tokens();
            let observation_outcome = if let Some(reason) = input.cache_read_fallback {
                reason
            } else if attempt == 3 {
                if pin_failed {
                    "placement_pin_failed"
                } else {
                    "registration_churn"
                }
            } else if known_input.is_none_or(|tokens| tokens == 0) {
                "missing_tokens"
            } else if let Some(reason) = Self::credit_fallback(cache_salt, true) {
                reason
            } else if !input.allows_credit(worker_index, workers.len())
                || plan.bindings[position].cache_key.is_none()
            {
                "unverified_identity"
            } else if !lookup_available {
                "placement_unavailable"
            } else {
                outcome
            };
            let credit_known = input.cache_read_fallback.is_none()
                && attempt != 3
                && known_input.is_some()
                && Self::credit_fallback(cache_salt, true).is_none()
                && input.allows_credit(worker_index, workers.len())
                && plan.bindings[position].cache_key.is_some()
                && lookup_available;
            let has_prefix = match plan.bindings[position].prediction() {
                PredictionShape::MultiPrompt { has_prefix } => *has_prefix,
                _ => plan
                    .mixed_prefix(position)
                    .or(prefix.as_ref())
                    .is_some_and(|prefix| prefix.predicted_cached_tokens != 0),
            };
            let trace = KvDecisionTrace::new(KvDecisionReceipt::new(
                KvDecisionStage::Regular,
                KvDecisionOutcome::from_reason(observation_outcome).with_prefix_match(has_prefix),
                worker_index,
                known_input
                    .filter(|_| credit_known)
                    .map(|tokens| (tokens as u64).saturating_sub(new_prefill_tokens)),
                known_input.map(|_| new_prefill_tokens),
                decision_started,
            ));
            crate::metrics::RouterMetrics::record_prefix_routing_decision(
                "kv_aware", "regular", outcome,
            );
            tracing::debug!(
                outcome,
                worker = workers[worker_index].url(),
                input_tokens = plan.input_tokens[position],
                new_prefill_tokens,
                credited_prefix_tokens =
                    (plan.input_tokens[position] as u64).saturating_sub(new_prefill_tokens),
                used_binding,
                "KV prefix decision"
            );
            if let Some(worker) = workers.get(worker_index) {
                worker.record_policy_decision(self.name());
            }
            // Planning and the grant read only the snapshot (`plan`,
            // `candidates`) plus self-synchronized state (`DashMap`s, the
            // limiter, an atomic id), so they run outside the lock. If a
            // source unregisters in between, the grant sees a changed
            // registration and falls back to the next planned source; if none
            // can be granted the request goes out unchanged.
            let transfer = self.transfer_planner.as_deref().and_then(|planner| {
                if !input.allow_transfer_plan {
                    PeerFetchPlanOutcome::Skipped(PeerFetchSkip::PromptLogprobs).record();
                    return None;
                }
                self.plan_transfer_for_pick(PlanInputs {
                    planner,
                    workers,
                    plan: &plan,
                    candidates: &candidates,
                    position,
                    used_binding,
                    excluded: &excluded,
                })
            });
            #[cfg(test)]
            {
                *self.last_transfer_plan.lock() =
                    transfer.as_ref().map(|(transfer, _)| transfer.clone());
            }
            let grpc_destination = workers
                .get(worker_index)
                .is_some_and(|w| w.connection_mode() == ConnectionMode::Grpc);
            let peer_fetch = transfer.as_ref().and_then(|(transfer, planned)| {
                self.peer_fetch_grant(transfer, planned, grpc_destination)
            });
            return Some((
                KvSelection {
                    receipt: KvSelectionReceipt {
                        worker_index,
                        new_prefill_tokens,
                        decision,
                        slot,
                    },
                    peer_fetch,
                },
                prediction,
                observation,
                trace,
            ));
        }
        None
    }

    /// Active mode: turn a plan into a fetch address and an in-flight slot.
    /// `None` (counted) when the destination registration changed since
    /// planning (`registration_changed`), or when no ranked source could be
    /// granted: each is tried in rank order and the first that passes its
    /// send-time checks wins. When none does, the top source's failure is
    /// counted (`registration_changed`, `no_peer_endpoint`,
    /// `untrusted_endpoint` or `inflight_cap`), so a policy with a single
    /// qualifying source reports what it always did. `None` (not counted) in
    /// shadow mode. The endpoint comes from the registration the planner
    /// checked, never a fresh lookup. Does not need `selection_lock`: it reads
    /// `peers`, `targets` and the limiter, which synchronize themselves.
    fn peer_fetch_grant(
        &self,
        transfer: &PeerFetchPlan,
        planned: &PlannedPeers<'_>,
        grpc_destination: bool,
    ) -> Option<PeerFetchGrant> {
        let state = self
            .peer_fetch
            .as_ref()
            .filter(|state| state.enabled.load(Ordering::Acquire))?;
        // The HTTP send path cannot add fetch params for a gRPC destination,
        // so a slot taken here would be held for nothing.
        if grpc_destination {
            PeerFetchRequestOutcome::GrpcDestination.record();
            return None;
        }
        // Discovery or unregistration may have replaced the destination's
        // record after the planner checked it. Skip rather than fetch into a
        // worker the plan did not cover. Checked before any source so no slot
        // is taken for a fetch that cannot happen.
        if !self.planned_peer_is_current(&planned.destination) {
            PeerFetchRequestOutcome::RegistrationChanged.record();
            tracing::debug!(
                plan_id = transfer.plan_id,
                changed = "destination",
                "KV transfer skipped: registration changed since planning"
            );
            return None;
        }
        let mut top_failure = None;
        for (rank, (_, source)) in planned.sources.iter().enumerate() {
            match self.grant_from_source(state, transfer.plan_id, source) {
                Ok(grant) => {
                    if rank > 0 {
                        tracing::debug!(
                            plan_id = transfer.plan_id,
                            rank,
                            source = source.url,
                            "KV transfer falling back to a lower-ranked source"
                        );
                    }
                    return Some(grant);
                }
                Err(failure) => {
                    top_failure.get_or_insert(failure);
                }
            }
        }
        top_failure?.record();
        None
    }

    /// The send-time checks for one source, in order: its registration is
    /// still the planned one, it reports an endpoint, the endpoint's host is
    /// trusted for it, and it has a free in-flight slot. Returns the first
    /// failure without recording it: the caller counts only the top source's
    /// failure, and only when no source can be granted. The untrusted-endpoint
    /// WARN is logged for every source tried, since a misreported host is
    /// worth an operator's attention even when another source covers for it.
    fn grant_from_source(
        &self,
        state: &PeerFetchState,
        plan_id: u64,
        source: &PlannedPeer<'_>,
    ) -> Result<PeerFetchGrant, PeerFetchRequestOutcome> {
        // Discovery or unregistration may have replaced the source's record
        // after the planner checked it. Skip rather than fetch from a worker
        // the plan did not cover.
        if !self.planned_peer_is_current(source) {
            tracing::debug!(
                plan_id,
                changed = "source",
                source = source.url,
                "KV transfer source skipped: registration changed since planning"
            );
            return Err(PeerFetchRequestOutcome::RegistrationChanged);
        }
        let Some(endpoint) = source
            .registration
            .as_ref()
            .and_then(|reg| reg.endpoint.clone())
        else {
            return Err(PeerFetchRequestOutcome::NoPeerEndpoint);
        };
        if !self.peers.endpoint_is_trusted(source.url, &endpoint) {
            tracing::warn!(
                plan_id,
                source = source.url,
                host = %endpoint.host,
                "peer fetch skipped: reported side-channel host is not trusted for this worker"
            );
            return Err(PeerFetchRequestOutcome::UntrustedEndpoint);
        }
        let Some(permit) = state.limiter.try_acquire(source.url) else {
            return Err(PeerFetchRequestOutcome::InflightCap);
        };
        Ok(PeerFetchGrant { endpoint, permit })
    }

    /// Whether the worker's registration epoch and target generation still
    /// match what the planner saw. Both absent counts as unchanged, and a
    /// never-registered worker (generation 0) must still be unregistered.
    fn planned_peer_is_current(&self, peer: &PlannedPeer<'_>) -> bool {
        let epoch_matches = match (self.peers.epoch_of(peer.url), &peer.registration) {
            (None, None) => true,
            (Some(current), Some(planned)) => current == planned.epoch,
            _ => false,
        };
        epoch_matches
            && self
                .targets
                .get(peer.url)
                .map_or(peer.generation == 0, |binding| {
                    binding.generation == peer.generation
                })
    }

    /// Ask the planner whether a peer fetch is worth it for the picked
    /// position. Pure computation over the selection snapshot (needs no
    /// `selection_lock`); records the outcome and never touches routing. In
    /// shadow mode the plan is only reported; in active mode the caller turns it
    /// into a fetch grant, revalidating the returned `PlannedPeers`.
    fn plan_transfer_for_pick<'w>(
        &self,
        inputs: PlanInputs<'_, 'w>,
    ) -> Option<(PeerFetchPlan, PlannedPeers<'w>)> {
        let PlanInputs {
            planner,
            workers,
            plan,
            candidates,
            position,
            used_binding,
            excluded,
        } = inputs;
        let mut registrations: Vec<Option<Arc<PeerRegistration>>> = Vec::new();
        let outcome = if used_binding {
            PeerFetchOutcome::skip(PeerFetchSkip::SessionBinding)
        } else if !plan.has_tokens {
            // Also covers the load-only fallback attempt.
            PeerFetchOutcome::skip(PeerFetchSkip::MissingTokens)
        } else {
            // Clone each registration's `Arc` so no map ref is held while
            // planning; writers replace whole records, so each peer's
            // capability is read from one consistent snapshot.
            registrations = plan
                .healthy
                .iter()
                .map(|&index| self.peers.registration(workers[index].url()))
                .collect();
            let peers: Vec<PeerInput<'_>> = candidates
                .iter()
                .enumerate()
                .map(|(i, candidate)| PeerInput {
                    candidate,
                    cache_key: plan.bindings[i].cache_key.as_ref(),
                    capability: registrations[i]
                        .as_deref()
                        .and_then(|reg| reg.capability.as_ref()),
                    excluded: excluded(i),
                })
                .collect();
            planner.plan(&PeerFetchPlannerInput {
                peers: &peers,
                picked: position,
                destination_hits: plan
                    .peer_hits
                    .get(position)
                    .and_then(|hits| hits.as_deref()),
                cost_params: &self.params,
            })
        };
        if let Some(estimate) = &outcome.estimate {
            PeerFetchCostPath::Fetch.record(estimate.fetch_ms);
            PeerFetchCostPath::Wait.record(estimate.wait_ms);
        }
        match outcome.result {
            Ok(mut plans) => {
                // One id per request: every candidate source shares it.
                let plan_id = self.next_transfer_plan_id.fetch_add(1, Ordering::Relaxed);
                for plan in &mut plans {
                    plan.plan_id = plan_id;
                }
                // Metrics and logs describe the top plan; the rest are only
                // fallbacks for the grant.
                debug_assert!(!plans.is_empty(), "planner returned no plans");
                let transfer = plans.first().cloned()?;
                PeerFetchPlanOutcome::Planned.record();
                crate::metrics::RouterMetrics::record_peer_fetch_estimated_saved_ms(
                    transfer.estimated_saved_prefill_ms,
                );
                tracing::debug!(
                    plan_id,
                    source = %transfer.source.instance_id,
                    destination = %transfer.destination.instance_id,
                    credited_tokens = transfer.credited_tokens,
                    candidate_sources = plans.len(),
                    "KV transfer plan"
                );
                // Record what the planner saw for each end, by position. A
                // source that cannot be resolved is dropped, so the grant
                // never tries a worker the plan did not cover. The planner names
                // each end by its index target (the engine that publishes its
                // KV events), which an HTTP worker's load target does not.
                let planned_peer = |target: &RoutableTarget| {
                    let position = plan
                        .bindings
                        .iter()
                        .position(|binding| &binding.index_target == target)?;
                    Some(PlannedPeer {
                        url: workers[*plan.healthy.get(position)?].url(),
                        generation: plan.bindings[position].generation,
                        registration: registrations.get(position)?.clone(),
                    })
                };
                let destination = planned_peer(&transfer.destination)?;
                let sources: Vec<_> = plans
                    .into_iter()
                    .filter_map(|source_plan| {
                        let source = planned_peer(&source_plan.source)?;
                        Some((source_plan, source))
                    })
                    .collect();
                (!sources.is_empty()).then_some((
                    transfer,
                    PlannedPeers {
                        destination,
                        sources,
                    },
                ))
            }
            Err(skip) => {
                PeerFetchPlanOutcome::Skipped(skip).record();
                tracing::debug!(skip = skip.label(), "KV transfer plan skipped");
                None
            }
        }
    }

    /// Position of a record's target among the plan's healthy bindings while
    /// its registration generation is still current.
    fn affinity_position(&self, plan: &SelectionPlan, record: &AffinityRecord) -> Option<usize> {
        let position = plan
            .bindings
            .iter()
            .position(|binding| binding.target == record.target)?;
        (record.generation != 0 && plan.bindings[position].generation == record.generation)
            .then_some(position)
    }

    // Caller holds selection_lock so registration cannot invalidate the snapshot.
    fn selection_targets(
        &self,
        workers: &[Arc<dyn Worker>],
    ) -> Option<(Vec<usize>, Vec<WorkerBinding>)> {
        let mut healthy = get_healthy_worker_indices(workers);
        let mut bindings = Vec::with_capacity(healthy.len());
        // Once lifecycle registration is in use, removed worker handles
        // must not reappear as never-registered load-only fallbacks.
        if self.next_generation.load(Ordering::Acquire) > 1 {
            healthy.retain(|&index| {
                let Some(binding) = self.targets.get(workers[index].url()) else {
                    return false;
                };
                bindings.push(WorkerBinding::Registered(
                    binding.value().clone(),
                    PredictionShape::Unavailable,
                ));
                true
            });
        } else {
            bindings.extend(
                healthy
                    .iter()
                    .map(|&index| self.binding_for_worker(workers[index].as_ref())),
            );
        }
        (!healthy.is_empty()).then_some((healthy, bindings))
    }

    /// Event identities do not include cache salts; unverified models receive no credit.
    pub(crate) fn credit_fallback(
        cache_salt: Option<&str>,
        model_verified: bool,
    ) -> Option<&'static str> {
        if cache_salt.is_some_and(|salt| !salt.is_empty()) {
            Some("cache_salt")
        } else if !model_verified {
            Some("unverified_model")
        } else {
            None
        }
    }

    /// Every candidate must be eligible for a shared Decode credit estimate.
    pub(crate) fn all_candidates_priceable(
        request_cacheable: bool,
        cache_salt: Option<&str>,
        model_verified: impl IntoIterator<Item = bool>,
    ) -> bool {
        let mut models = model_verified.into_iter().peekable();
        request_cacheable
            && models.peek().is_some()
            && models.all(|verified| Self::credit_fallback(cache_salt, verified).is_none())
    }

    /// Healthy workers, their target bindings, and per-candidate KV matches.
    /// All provider queries happen here, outside every lock.
    fn prepare_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        identity: &SelectionIdentity<'_>,
        verify_hits: bool,
        observe: bool,
        collect_history_credit: bool,
    ) -> Option<SelectionPlan> {
        let SelectionIdentity {
            lora_name,
            cache_salt,
            ..
        } = *identity;
        let (healthy, mut bindings) = {
            let _guard = self.selection_lock.lock();
            self.selection_targets(workers)?
        };

        // KV events carry lora_name but not cache_salt. Hash LoRA requests the
        // same way as ingestion; for salted requests, skip placement credit
        // instead of claiming an incompatible unsalted cache entry.
        let credit_fallback = Self::credit_fallback(cache_salt, true);
        let prompts: Vec<_> = healthy
            .iter()
            .map(|&index| input.tokens.prompts_for(workers[index].as_ref()))
            .collect();
        // Keep verified matches when another worker cannot render. Unknown
        // candidates receive no cache credit and the largest known input size.
        let known_input_tokens = prompts
            .iter()
            .filter_map(WorkerPrompts::input_tokens)
            .max()
            .unwrap_or(0);
        let has_tokens = known_input_tokens > 0;
        if !has_tokens {
            crate::metrics::RouterMetrics::record_kv_placement_lookup("missing_tokens");
        }
        let mut lookups = crate::metrics::PlacementLookups::default();
        let keep_peer_hits = self.transfer_planner.is_some() && input.allow_transfer_plan;
        let mut query_cache = PromptHashes {
            verify_hits,
            ..Default::default()
        };
        // Store restores require a reservation-capable selection.
        query_cache.hashes.allow_pool = verify_hits && self.slot_manager.is_some();
        query_cache.hashes.stop_at_gap = self.prefix_scoring;
        for (&index, prompt) in healthy.iter().zip(&prompts) {
            if let (Some(tokens), Some(image)) = (
                prompt.single(),
                input.tokens.image_for(workers[index].as_ref()),
            ) {
                query_cache.register_image(tokens, image);
            }
        }
        query_cache.hashes.single_target = healthy
            .iter()
            .zip(&prompts)
            .filter(|(index, ids)| !ids.is_empty() && input.allows_credit(**index, workers.len()))
            .nth(1)
            .is_none();
        // A shared miss suffices for ordinary full-cost scoring; prediction
        // and history require each rank's own snapshot.
        let shared_miss = if self.prefix_scoring
            && !observe
            && has_tokens
            && !query_cache.hashes.single_target
            && !query_cache.hashes.has_images()
            && lora_name.is_none()
            && credit_fallback.is_none()
        {
            prompts
                .first()
                .and_then(WorkerPrompts::single)
                .filter(|&tokens| {
                    let Some(shared) = bindings
                        .first()
                        .and_then(WorkerBinding::registered)
                        .and_then(|binding| binding.shared_prefix.as_ref())
                    else {
                        return false;
                    };
                    let start = Instant::now();
                    let confirmed = shared.confirms_miss(tokens, &mut query_cache.hashes)
                        && bindings.iter().zip(&prompts).all(|(binding, prompts)| {
                            binding
                                .registered()
                                .and_then(|b| b.shared_prefix.as_ref())
                                .is_some_and(|other| shared.same_contract(other))
                                && prompts
                                    .single()
                                    .is_some_and(|ids| std::ptr::eq(tokens, ids) || tokens == ids)
                        });
                    let elapsed = start.elapsed();
                    if confirmed {
                        crate::metrics::RouterMetrics::record_kv_index_lookup(false, elapsed);
                    } else {
                        crate::metrics::RouterMetrics::record_kv_index_duration(
                            "shared_prefix_probe_fallback",
                            elapsed,
                        );
                    }
                    confirmed
                })
        } else {
            None
        };
        if let Some(tokens) = shared_miss {
            let size = bindings.len();
            // One shared probe can cover ranks with different rejection histories.
            let mut count = 0;
            let mut hash_failed = 0;
            for (binding, &worker_index) in bindings.iter().zip(&healthy) {
                if input.allows_credit(worker_index, workers.len()) {
                    count += 1;
                    hash_failed += u64::from(binding.hash_contract_failed());
                }
            }
            crate::metrics::RouterMetrics::record_kv_index_misses(true, hash_failed);
            crate::metrics::RouterMetrics::record_kv_index_misses(false, count - hash_failed);
            lookups.record_count("miss", count);
            // Every eligible rank confirmed a miss, so residency is known and
            // empty: the planner sees no longer peer prefix rather than an
            // unknown destination.
            let peer_hits = if keep_peer_hits {
                healthy
                    .iter()
                    .map(|&i| input.allows_credit(i, workers.len()).then(|| Arc::from([])))
                    .collect()
            } else {
                Vec::new()
            };
            return Some(SelectionPlan {
                healthy,
                bindings,
                grouped: vec![Vec::new(); size],
                lookup_available: vec![false; size],
                input_tokens: vec![tokens.len(); size],
                prefill_tokens: vec![None; size],
                peer_hits,
                placement: Vec::new(),
                history: history::Evidence::default(),
                store: HashMap::new(),
                has_tokens,
            });
        }
        query_cache.hashes.placement =
            (verify_hits || observe).then(|| Vec::with_capacity(bindings.len()));
        let mut unique = query_cache.hashes.single_target.then_some(true);
        let mut grouped = Vec::with_capacity(bindings.len());
        let mut lookup_available = Vec::with_capacity(bindings.len());
        let mut input_tokens = Vec::with_capacity(bindings.len());
        let mut prefill_tokens = Vec::with_capacity(bindings.len());
        let mut history = history::Evidence::new(collect_history_credit, bindings.len());
        let mut store = HashMap::new();
        for (position, (prompts, &worker_index)) in prompts.iter().zip(&healthy).enumerate() {
            let binding = &bindings[position];
            let allows_credit = input.allows_credit(worker_index, workers.len());
            let can_verify = has_tokens
                && allows_credit
                && credit_fallback.is_none()
                && binding.cache_key.is_some();
            let single = prompts.len() == 1;
            // Reservation correctness cannot depend on tracing. Even without
            // prediction, an origin must pin only the hits from its own lookup.
            let track_single = (verify_hits || observe) && can_verify && single;
            let mut credit = history.lookup(
                position,
                track_single,
                input.tokens,
                workers[worker_index].as_ref(),
            );
            let mut total_input = 0usize;
            let mut total_prefill = 0u64;
            let mut local_prefill = 0u64;
            let mut has_pool = false;
            let mut has_prefix = false;
            let mut single_matches = Vec::new();
            let mut available = has_tokens && !prompts.is_empty();
            let mut local_available = available;
            let mut prediction_shape = PredictionShape::Unavailable;
            query_cache.hashes.require_layout_for_pinning = credit.is_some();
            query_cache.hashes.track_misses = observe && can_verify;
            if has_tokens {
                let (count, copies) =
                    prompts.pricing_inputs(can_verify && !query_cache.hashes.has_images());
                for ids in prompts.iter().take(count) {
                    if !allows_credit {
                        available = false;
                        total_input = total_input.saturating_add(ids.len());
                        total_prefill = total_prefill.saturating_add(ids.len() as u64);
                        local_prefill = local_prefill.saturating_add(ids.len() as u64);
                        continue;
                    }
                    let (matches, lookup_known) = Self::cached_matches(
                        &mut query_cache,
                        &mut lookups,
                        binding,
                        ids,
                        lora_name,
                        credit_fallback,
                        || {
                            count == 1
                                && *unique.get_or_insert_with(|| {
                                    all_unique(bindings.iter().map(|b| b.generation))
                                })
                        },
                    );
                    available &= lookup_known.available;
                    local_available &= lookup_known.local;
                    total_input = total_input.saturating_add(ids.len());
                    let params = CostParams {
                        block_size: binding.block_size,
                        ..self.params
                    };
                    let candidate = CandidateView {
                        target: &binding.index_target,
                        matches: &matches.hits,
                        load: LoadSample::default(),
                        input_tokens: ids.len(),
                        prefill_tokens: None,
                    };
                    let estimate = || {
                        prefix_estimate_with_store(
                            &candidate,
                            &params,
                            &matches.store_disk_continuations,
                        )
                    };
                    if single {
                        let mixed = !matches.store_disk_continuations.is_empty();
                        let prefix = (mixed || credit.is_some()).then(estimate);
                        if let (Some(slot), Some(prefix)) = (&mut credit, &prefix) {
                            slot.record(prefix, &lookup_known);
                        }
                        if track_single {
                            prediction_shape = PredictionShape::Single(lookup_known.placement);
                        }
                        let MatchLookup {
                            hits,
                            local_hit_count,
                            ..
                        } = matches.into_owned();
                        let mixed_prefix = prefix.filter(|_| mixed);
                        single_matches = hits;
                        if let Some(local_hit_count) = local_hit_count {
                            store.insert(
                                position,
                                StoreSelection {
                                    local_credit_known: local_available && local_hit_count > 0,
                                    local_hit_count,
                                    local_prefill_tokens: None,
                                    mixed_prefix,
                                },
                            );
                        }
                        continue;
                    }
                    let prefix = estimate();
                    has_prefix |= prefix.predicted_cached_tokens != 0;
                    let additional = prefix.remaining_work(ids.len());
                    let local_hits = matches.local_hits();
                    has_pool |= local_hits.is_some();
                    let local = local_hits.map_or(additional, |hits| {
                        request_prefill_tokens(
                            &CandidateView {
                                matches: hits,
                                ..candidate
                            },
                            &params,
                        )
                    });
                    local_prefill = local_prefill.saturating_add(local);
                    total_prefill = total_prefill.saturating_add(additional);
                }
                if copies > 1 {
                    total_input = total_input.saturating_mul(copies);
                    total_prefill = total_prefill.saturating_mul(copies as u64);
                    local_prefill = local_prefill.saturating_mul(copies as u64);
                }
            }
            if prompts.is_empty() {
                total_input = known_input_tokens;
            }
            bindings[position].set_prediction(if prompts.len() > 1 {
                PredictionShape::MultiPrompt { has_prefix }
            } else {
                prediction_shape
            });
            grouped.push(single_matches);
            lookup_available.push(available);
            input_tokens.push(total_input);
            prefill_tokens.push((has_tokens && prompts.len() > 1).then_some(total_prefill));
            if has_pool {
                store.insert(
                    position,
                    StoreSelection {
                        local_credit_known: local_available && local_prefill < total_input as u64,
                        local_hit_count: 0,
                        local_prefill_tokens: Some(local_prefill),
                        mixed_prefix: None,
                    },
                );
            }
        }
        let peer_hits = if keep_peer_hits && has_tokens && credit_fallback.is_none() {
            let hashes = &mut query_cache.hashes;
            // Peer lookups feed the transfer planner, not prediction
            // observation, so a miss is not an observed placement.
            hashes.track_misses = false;
            // The plan's evidence covers routing lookups only: a peer lookup's
            // proof must not be pinned or revoked as a candidate's credit.
            let placement = hashes.placement.take();
            let peer_hits = Self::destination_prompt_hits(
                &bindings,
                &healthy,
                &prompts,
                &grouped,
                |index| input.allows_credit(index, workers.len()),
                |binding, tokens| {
                    // A peer asked a different prompt: look the destination's
                    // prompt up against the peer, outside the placement
                    // metrics, which count only routing lookups.
                    let tokens = hashes.canonical_prompt(tokens);
                    let mut hits = binding.matches.matches_with_cache(
                        tokens,
                        binding.block_size,
                        lora_name,
                        binding.index_target.dp_rank,
                        hashes,
                    );
                    hits.retain(|hit| hit.target == binding.index_target);
                    hits
                },
            );
            hashes.placement = placement;
            peer_hits
        } else {
            Vec::new()
        };
        Some(SelectionPlan {
            healthy,
            bindings,
            grouped,
            lookup_available,
            input_tokens,
            prefill_tokens,
            peer_hits,
            placement: query_cache.hashes.placement.unwrap_or_default(),
            history,
            store,
            has_tokens,
        })
    }

    /// Each candidate's own prompt as seen across every worker that shares its
    /// cache identity, for the transfer planner. Lookups are target-scoped, so
    /// a candidate's lookup holds only its own hits. For a peer asked the same
    /// prompt, its per-target matches are reused; for a peer asked a different
    /// prompt, `lookup` reads the destination's prompt against that peer.
    /// Together that is what one unscoped lookup of the prompt returned before
    /// providers were target-scoped. Peers whose credit is not allowed are left
    /// out. `Some` only for a candidate with exactly one prompt whose lookup
    /// was allowed to credit; `None` means its prompt residency is unknown.
    fn destination_prompt_hits<'t>(
        bindings: &[WorkerBinding],
        healthy: &[usize],
        prompts: &[WorkerPrompts<'t>],
        grouped: &[Vec<TierMatch>],
        allows_credit: impl Fn(usize) -> bool,
        mut lookup: impl FnMut(&TargetBinding, &'t [u32]) -> Vec<TierMatch>,
    ) -> Vec<Option<Arc<[TierMatch]>>> {
        let known: Vec<Option<&'t [u32]>> = prompts
            .iter()
            .zip(healthy)
            .map(|(prompts, &index)| prompts.single().filter(|_| allows_credit(index)))
            .collect();
        let same_prompt = |a: &[u32], b: &[u32]| std::ptr::eq(a, b) || a == b;
        // Destinations with the same identity and prompt share one result.
        let mut results: Vec<(usize, Arc<[TierMatch]>)> = Vec::new();
        let mut out = Vec::with_capacity(known.len());
        for position in 0..known.len() {
            let Some(tokens) = known[position] else {
                out.push(None);
                continue;
            };
            let key = &bindings[position].cache_key;
            if let Some((_, hits)) = results.iter().find(|(first, _)| {
                bindings[*first].cache_key == *key
                    && known[*first].is_some_and(|ids| same_prompt(ids, tokens))
            }) {
                out.push(Some(Arc::clone(hits)));
                continue;
            }
            let mut hits = Vec::new();
            for peer in 0..known.len() {
                let Some(ids) = known[peer] else {
                    continue;
                };
                if bindings[peer].cache_key != *key {
                    continue;
                }
                if same_prompt(ids, tokens) {
                    hits.extend(grouped[peer].iter().cloned());
                } else {
                    hits.extend(lookup(&bindings[peer], tokens));
                }
            }
            let hits: Arc<[TierMatch]> = Arc::from(hits);
            results.push((position, Arc::clone(&hits)));
            out.push(Some(hits));
        }
        out
    }

    fn candidate_views<'p>(
        &self,
        workers: &[Arc<dyn Worker>],
        plan: &'p SelectionPlan,
    ) -> Vec<CandidateView<'p>> {
        plan.bindings
            .iter()
            .zip(plan.grouped.iter())
            .zip(plan.healthy.iter())
            .enumerate()
            .map(|(position, ((binding, matches), &worker_index))| {
                let mut load = self.load.sample(&binding.target);
                // Existing request paths already bracket Worker::load. Use it
                // as the live batch-size floor while the richer slot manager
                // additionally carries KV-credited prefill tokens.
                load.active_requests = load.active_requests.max(workers[worker_index].load());
                CandidateView {
                    target: &binding.index_target,
                    matches,
                    load,
                    input_tokens: plan.input_tokens[position],
                    prefill_tokens: plan
                        .mixed_prefix(position)
                        .map(|prefix| prefix.remaining_work(plan.input_tokens[position]))
                        .or(plan.prefill_tokens[position]),
                }
            })
            .collect()
    }

    fn score_candidates(
        &self,
        plan: &SelectionPlan,
        candidates: &[CandidateView<'_>],
    ) -> Option<(Vec<f64>, Vec<CostComponents>)> {
        let score = |group: &[CandidateView<'_>], params: &CostParams| {
            let mut costs = vec![0.0; group.len()];
            for scorer in &self.scorers {
                scorer.score(group, params, &mut costs).ok()?;
            }
            Some(costs)
        };
        let params_for = |binding: &WorkerBinding| CostParams {
            block_size: binding.block_size,
            ..self.params
        };

        // Workers serving the same cache identity already form one scoring
        // group in candidate order. Avoid hashing and copying it on every pick.
        let first = plan.bindings.first()?;
        if plan.bindings.iter().all(|b| b.cache_key == first.cache_key) {
            let params = params_for(first);
            let costs = score(candidates, &params)?;
            let components = candidates
                .iter()
                .map(|c| cost_components(c, &params))
                .collect();
            return Some((costs, components));
        }

        let mut costs = vec![0.0; candidates.len()];
        let mut components = vec![CostComponents::default(); candidates.len()];
        let mut indices_by_identity: HashMap<Option<&CacheKey>, Vec<usize>> = HashMap::new();
        for (index, binding) in plan.bindings.iter().enumerate() {
            indices_by_identity
                .entry(binding.cache_key.as_ref())
                .or_default()
                .push(index);
        }
        for indices in indices_by_identity.values() {
            let params = params_for(&plan.bindings[*indices.first()?]);
            let identity_candidates: Vec<_> =
                indices.iter().map(|&index| candidates[index]).collect();
            let identity_costs = score(&identity_candidates, &params)?;
            for ((&candidate_index, cost), candidate) in indices
                .iter()
                .zip(identity_costs)
                .zip(identity_candidates.iter())
            {
                costs[candidate_index] = cost;
                components[candidate_index] = cost_components(candidate, &params);
            }
        }
        Some((costs, components))
    }

    /// Positions the picker may choose: every binding, minus workers that
    /// already failed an attempt of this request. `None` when no exclusion
    /// applies or every worker is excluded (retry them all).
    fn eligible_positions(
        workers: &[Arc<dyn Worker>],
        plan: &SelectionPlan,
        excluded_workers: &[String],
    ) -> Option<Vec<usize>> {
        if excluded_workers.is_empty() {
            return None;
        }
        let eligible: Vec<usize> = (0..plan.bindings.len())
            .filter(|&position| {
                !excluded_workers
                    .iter()
                    .any(|url| workers[plan.healthy[position]].url() == url.as_str())
            })
            .collect();
        (!eligible.is_empty()).then_some(eligible)
    }

    fn pick_position(
        &self,
        has_tokens: bool,
        costs: &[f64],
        components: &[CostComponents],
        eligible: Option<&[usize]>,
    ) -> Option<usize> {
        let Some(eligible) = eligible else {
            return self.pick_among(has_tokens, costs, components);
        };
        let eligible_costs: Vec<f64> = eligible.iter().map(|&index| costs[index]).collect();
        let eligible_components: Vec<CostComponents> =
            eligible.iter().map(|&index| components[index]).collect();
        let offset = self.pick_among(has_tokens, &eligible_costs, &eligible_components)?;
        eligible.get(offset).copied()
    }

    fn pick_among(
        &self,
        has_tokens: bool,
        costs: &[f64],
        components: &[CostComponents],
    ) -> Option<usize> {
        // Zero work remains possible for token-less requests.
        // Preserve KV preference, breaking equal-work ties by projected load.
        if costs.iter().all(|cost| *cost == 0.0)
            || (self.params.router_temperature <= 0.0 && costs.contains(&0.0))
        {
            let rank = |component: &CostComponents| {
                (
                    if has_tokens { component.ptoken } else { 0 },
                    component.batchsize,
                )
            };
            let best = components
                .iter()
                .enumerate()
                .filter(|(index, _)| costs[*index] == 0.0)
                .min_by_key(|(_, component)| rank(component))
                .map(|(_, component)| rank(component))?;
            let tied: Vec<usize> = components
                .iter()
                .enumerate()
                .filter(|(index, component)| costs[*index] == 0.0 && rank(component) == best)
                .map(|(index, _)| index)
                .collect();
            pick_tied(&tied)
        } else {
            self.picker.pick(costs)
        }
    }

    pub(crate) fn pick_prefill_tied(
        &self,
        costs: &[f64],
        occupancy: &[usize],
        pick: impl FnOnce(&[usize]) -> Option<usize>,
    ) -> Option<usize> {
        if costs.len() != occupancy.len() || costs.iter().any(|cost| !cost.is_finite()) {
            return None;
        }
        if self.params.router_temperature <= 0.0 {
            let (best_index, best_cost) = costs
                .iter()
                .enumerate()
                .min_by(|(li, left), (ri, right)| {
                    left.total_cmp(right)
                        .then_with(|| occupancy[*li].cmp(&occupancy[*ri]))
                })
                .map(|(index, cost)| (index, *cost))?;
            // The caller can resolve ties only after both ranking signals agree.
            let tied: Vec<usize> = (0..costs.len())
                .filter(|&index| {
                    costs[index] == best_cost && occupancy[index] == occupancy[best_index]
                })
                .collect();
            pick(&tied)
        } else {
            self.picker.pick(costs)
        }
    }

    fn pick_decode_tied(
        &self,
        loads: &[usize],
        additional: &[u64],
        pool_credit: impl Fn(usize) -> u64,
    ) -> Option<usize> {
        if loads.len() != additional.len() {
            return None;
        }
        // Rank projected occupancy, then marginal GPU pages. Among otherwise
        // equal choices, prefer a verified shared Store restore.
        let rank = |index: usize| {
            (
                loads[index],
                additional[index],
                std::cmp::Reverse(pool_credit(index)),
            )
        };
        let best = (0..loads.len()).map(rank).min()?;
        let tied: Vec<_> = (0..loads.len())
            .filter(|&index| rank(index) == best)
            .collect();
        let cursor = self.decode_tie_cursor.fetch_add(1, Ordering::Relaxed) as usize;
        Some(tied[cursor % tied.len()])
    }

    fn decision_for_position(
        &self,
        plan: &SelectionPlan,
        costs: &[f64],
        components: &[CostComponents],
        position: usize,
    ) -> (usize, CostDecision) {
        let worker_index = plan.healthy[position];
        (
            worker_index,
            CostDecision {
                target: plan.bindings[position].target.clone(),
                cost: costs[position],
                components: components[position],
            },
        )
    }

    /// The pick and cost decision a selection would make for `token_ids` right
    /// now, without reserving anything. Used by the peer fetch end-to-end tests
    /// to wait for the index to converge.
    #[doc(hidden)]
    pub fn decision_for(
        &self,
        workers: &[Arc<dyn Worker>],
        token_ids: Option<&[u32]>,
    ) -> Option<CostDecision> {
        self.select_worker_pure(workers, token_ids, None, None)
            .map(|(_, decision)| decision)
    }
}

impl Default for KvAwarePolicy {
    fn default() -> Self {
        Self::new(CostParams::default())
    }
}

impl LoadBalancingPolicy for KvAwarePolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        self.select_worker_with_token_ids(workers, None)
    }

    fn tracks_request_load(&self) -> bool {
        true
    }

    /// Occupancy, KV events and affinity are all read live.
    fn can_redecide_at_dispatch(&self, _decode_cache_ready: bool) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "kv_aware"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl KvAwareOps for KvAwarePolicy {
    fn observe_pure_selection(
        &self,
        index: usize,
        stage: KvDecisionStage,
        started: Instant,
    ) -> Option<KvDecisionTrace> {
        let trace = KvDecisionTrace::new(KvDecisionReceipt::new(
            stage,
            KvDecisionOutcome::MissingTokens,
            index,
            None,
            None,
            started,
        ));
        Some(trace)
    }

    fn has_affinity(
        &self,
        workers: &[Arc<dyn Worker>],
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: &AffinityKey,
    ) -> bool {
        let _guard = self.selection_lock.lock();
        let records = self.affinity.records.lock();
        let record = records.peek(&affinity_key.scoped_digest(lora_name, cache_salt));
        let Some(record) = record else {
            return false;
        };
        !record.is_expired(Instant::now())
            && workers.iter().any(|worker| {
                worker.is_available()
                    && self.targets.get(worker.url()).is_some_and(|binding| {
                        binding.generation == record.generation && binding.target == record.target
                    })
            })
    }

    fn select_worker_with_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        KvAwarePolicy::select_worker_with_inputs(
            self,
            workers,
            tokens,
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }

    fn estimate_prefill_work<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
    ) -> Vec<PrefillWorkEstimate> {
        self.stage_work(inputs, hashes, WorkStage::Prefill)
            .map(|price| PrefillWorkEstimate {
                new_prefill_tokens: price.additional_tokens,
                placement_verified: price.identity_verified,
            })
            .collect()
    }

    /// Marginal Decode context: the prompt, once per request (sequences share one copy of
    /// its blocks), less
    /// the device blocks the scheduler can retain on this candidate.
    fn estimate_decode_work<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
    ) -> Vec<DecodeWorkEstimate> {
        self.estimate_decode_work_with_transfer(inputs, hashes, false)
    }

    fn estimate_decode_work_with_transfer<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
        nixl_pull: bool,
    ) -> Vec<DecodeWorkEstimate> {
        self.stage_work(inputs, hashes, WorkStage::Decode { nixl_pull })
            .map(|price| DecodeWorkEstimate {
                additional_tokens: price.identity_verified.then_some(price.additional_tokens),
            })
            .collect()
    }

    fn prepare_prefill_prices<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
    ) -> Option<PdWorkPrices> {
        self.prepare_pd_prices(inputs, hashes, WorkStage::Prefill)
    }

    fn prepare_decode_prices<'tokens>(
        &self,
        inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
        hashes: &mut PromptHashes<'tokens>,
        nixl_pull: bool,
    ) -> Option<PdWorkPrices> {
        self.prepare_pd_prices(inputs, hashes, WorkStage::Decode { nixl_pull })
    }

    fn pick_prefill(&self, costs: &[f64], occupancy: &[usize]) -> Option<usize> {
        self.pick_prefill_tied(costs, occupancy, pick_tied)
    }

    fn pick_decode(&self, loads: &[usize], additional: &[u64]) -> Option<usize> {
        self.pick_decode_tied(loads, additional, |_| 0)
    }

    fn session_affinity_enabled(&self) -> bool {
        self.affinity.ttl.is_some()
    }

    fn select_decode(
        &self,
        workers: &[Arc<dyn Worker>],
        session: Option<&AffinityKey>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        new_context: Option<&HashMap<String, u64>>,
    ) -> Option<StagePick> {
        self.select_decode_with_pool(workers, session, lora_name, cache_salt, new_context, None)
    }

    fn select_decode_with_pool(
        &self,
        workers: &[Arc<dyn Worker>],
        session: Option<&AffinityKey>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        new_context: Option<&HashMap<String, u64>>,
        pool_credits: Option<&HashMap<String, u64>>,
    ) -> Option<StagePick> {
        if workers.is_empty() {
            return None;
        }
        // A partial table would compare candidates in different units: a missing
        // entry read as zero makes the recovered worker look free. Enforce the
        // documented contract here instead of trusting every caller to filter.
        let new_context = new_context.filter(|context| {
            workers
                .iter()
                .all(|worker| context.contains_key(worker.url()))
        });
        // Occupancy is the caller's sample; the marginal context is ours. A
        // candidate that reuses its prefix adds only the remainder, so the two
        // are added in tokens rather than compared as separate rankings.
        let mut loads = Vec::with_capacity(workers.len());
        let mut additional_tokens = Vec::with_capacity(workers.len());
        for worker in workers {
            let occupancy = worker.load();
            let additional = new_context
                .and_then(|context| context.get(worker.url()).copied())
                .unwrap_or(0);
            additional_tokens.push(additional);
            loads.push(occupancy.saturating_add(usize::try_from(additional).unwrap_or(usize::MAX)));
        }
        let pick = || {
            self.pick_decode_tied(&loads, &additional_tokens, |index| {
                new_context
                    .and(pool_credits)
                    .and_then(|credits| credits.get(workers[index].url()).copied())
                    .unwrap_or_default()
            })
        };
        let Some(session) = session.filter(|_| self.session_affinity_enabled()) else {
            let index = pick()?;
            return Some(StagePick {
                index,
                outcome: "no_session",
                binding: None,
            });
        };
        // Bindings validate against live registrations: an unregistered
        // target has no generation, so a stale binding could survive a
        // restart. Register missing candidates up front (P workers also
        // register through the KV refresh loop; D workers only ever get
        // their load-only registration here).
        for worker in workers {
            if !self.targets.contains_key(worker.url()) {
                self.register_target(worker.url(), self.target_for_worker(worker.as_ref()));
            }
        }
        let digest = session.staged_digest("decode", lora_name, cache_salt);
        // Use the same projected request counts as P/D admission. Including
        // the incoming request allows one idle session to retain locality,
        // while simultaneous requests cannot pin an overloaded endpoint.
        // u128 keeps the sum and incoming +1 safe at usize::MAX loads.
        let fair_share = (loads.iter().map(|&load| load as u128).sum::<u128>() + 1)
            .div_ceil(workers.len() as u128);
        let mut rebind = false;
        if let Some(record) = self.affinity.acquire(&digest) {
            if let Some(index) = self.binding_position(&record, workers) {
                if (loads[index] as u128) < fair_share {
                    return Some(StagePick {
                        index,
                        outcome: "sticky_hit",
                        binding: Some(record),
                    });
                }
                rebind = true;
            }
            // Release this lookup's ref; existing attempts still own their
            // original record even when bind replaces the table entry.
            record.release_ref();
        }
        // A minimum-load worker always fits the rounded-up share.
        let index = pick()?;
        let binding = self.targets.get(workers[index].url()).and_then(|entry| {
            self.affinity
                .bind(digest, entry.target.clone(), entry.generation)
        });
        Some(StagePick {
            index,
            outcome: if binding.is_some() {
                if rebind {
                    "rebind"
                } else {
                    "bind"
                }
            } else {
                "capacity_bypass"
            },
            binding,
        })
    }

    fn register_worker(
        &self,
        worker: &dyn Worker,
        info: Option<&WorkerKvInfo>,
        matches: Option<Arc<dyn TieredMatchProvider>>,
    ) {
        self.register_worker_slot(worker, info, matches, None);
    }

    fn unregister_worker(&self, worker_url: &str) {
        self.unregister_target(worker_url);
    }

    fn select_worker_with_qualified_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        input: QualifiedKvInput<'_>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        affinity_key: Option<&AffinityKey>,
        excluded_workers: &[String],
    ) -> Option<KvSelectionReceipt> {
        KvAwarePolicy::select_worker_with_qualified_inputs(
            self,
            workers,
            input,
            lora_name,
            cache_salt,
            affinity_key,
            excluded_workers,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
impl KvAwarePolicy {
    /// Plan of the latest successful selection (`None` when none was made).
    fn last_transfer_plan(&self) -> Option<PeerFetchPlan> {
        self.last_transfer_plan.lock().clone()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    mod history;
    mod mooncake_store;

    use self::history::{
        check_history_charge, history_input, history_pick, history_request, history_worker_info,
        register_empty_history_worker, seed_history,
    };
    use super::*;
    use crate::kv_index::RankOwner;

    use crate::kv_index::StorageTier;
    use crate::request_identity::{resolve_affinity_identity, IdentityFields};
    use http::HeaderMap;
    use serde_json::Value as JsonValue;

    struct WithPlacementEvidence<P> {
        inner: Arc<P>,
        sources: Mutex<HashMap<RoutableTarget, SourceBinding>>,
    }

    impl<P: TieredMatchProvider> WithPlacementEvidence<P> {
        fn new(inner: Arc<P>) -> Self {
            Self {
                inner,
                sources: Mutex::new(HashMap::new()),
            }
        }
    }

    impl<P: TieredMatchProvider> TieredMatchProvider for WithPlacementEvidence<P> {
        fn target_scoped(&self) -> bool {
            self.inner.target_scoped()
        }

        fn hash_contract_failed(&self, rank: u32) -> bool {
            self.inner.hash_contract_failed(rank)
        }

        fn matches_with_cache<'a>(
            &self,
            tokens: &'a [u32],
            block_size: u32,
            lora: Option<&str>,
            rank: u32,
            cache: &mut RequestHashCache<'a>,
        ) -> Vec<TierMatch> {
            const PROOF_PROMPT: [u32; 17] = [42; 17];
            let hits = self
                .inner
                .matches_with_cache(tokens, block_size, lora, rank, cache);
            if cache.placement.is_some() {
                let mut sources = self.sources.lock();
                for hit in &hits {
                    let source = sources.entry(hit.target.clone()).or_insert_with(|| {
                        let source = full_binding(hit.target.clone(), 16);
                        source.begin_empty(0);
                        warm_full(&source, 0, &PROOF_PROMPT[..16]);
                        source
                    });
                    assert!(!source
                        .matches_with_cache(&PROOF_PROMPT, 16, None, hit.target.dp_rank, cache)
                        .is_empty());
                }
            }
            hits
        }
    }

    #[test]
    fn observed_pure_selection_runs_once_without_reserving_load() {
        struct Backlog;
        impl LoadProvider for Backlog {
            fn sample(&self, _: &RoutableTarget) -> LoadSample {
                LoadSample {
                    active_prefill_tokens: 1,
                    active_requests: 0,
                }
            }
        }
        #[derive(Debug)]
        struct CountPicker(Arc<AtomicUsize>);
        impl Picker for CountPicker {
            fn pick(&self, costs: &[f64]) -> Option<usize> {
                self.0.fetch_add(1, Ordering::Relaxed);
                (!costs.is_empty()).then_some(costs.len() - 1)
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let policy = KvAwarePolicy::with_components(
            Arc::new(EmptyMatchProvider),
            Arc::new(Backlog),
            vec![Arc::new(MultiplicativeScorer)],
            Arc::new(CountPicker(calls.clone())),
            CostParams::default(),
        );
        let workers = registered_worker_pair(&policy);
        let started = Instant::now();
        let index = policy
            .select_worker_with_headers(&workers, None, None)
            .unwrap();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let trace = metrics::with_local_recorder(&recorder, || {
            policy
                .observe_pure_selection(index, KvDecisionStage::Prefill, started)
                .unwrap()
        });
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_prefix_routing_decisions_total"));
        assert_eq!(index, 1);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(workers.iter().all(|worker| worker.load() == 0));
        let receipt = trace.receipt;
        assert_eq!(receipt.target_index, index);
        assert_eq!(receipt.stage, KvDecisionStage::Prefill);
        assert_eq!(receipt.outcome, KvDecisionOutcome::MissingTokens);
        assert_eq!(receipt.credited_tokens, None);
    }

    fn observe_selection(
        policy: &KvAwarePolicy,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        salt: Option<&str>,
        predict: bool,
    ) -> Option<ObservedKvSelection> {
        policy
            .select_worker_inner(
                workers,
                QualifiedKvInput {
                    tokens,
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                SelectionIdentity {
                    cache_salt: salt,
                    ..Default::default()
                },
                &[],
                None,
                if predict {
                    SelectionObservation::WithPrediction
                } else {
                    SelectionObservation::TraceOnly
                },
            )
            .map(|(receipt, prediction, _, trace)| (receipt, prediction, trace))
    }

    #[test]
    fn admitted_observations_keep_unknown_credit_distinct_from_a_zero_match() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let (receipt, _, trace) = observe_selection(
            &policy,
            &workers,
            KvRequestTokens::Shared(None),
            None,
            false,
        )
        .unwrap();
        assert_eq!(trace.receipt.outcome, KvDecisionOutcome::MissingTokens);
        assert_eq!(trace.receipt.credited_tokens, None);
        release_receipt(&workers, &receipt);
        let (receipt, _, trace) = observe_selection(
            &policy,
            &workers,
            KvRequestTokens::Shared(Some(&[1, 2, 3, 4])),
            Some("salt"),
            false,
        )
        .unwrap();
        assert_eq!(trace.receipt.outcome, KvDecisionOutcome::CacheSalt);
        assert_eq!(trace.receipt.credited_tokens, None);
        release_receipt(&workers, &receipt);
        for (i, worker) in workers.iter().enumerate() {
            register_full(
                &policy,
                worker.url(),
                target(&format!("empty-{i}"), 0),
                "model",
                1,
            );
        }
        let (receipt, _, trace) = observe_selection(
            &policy,
            &workers[..1],
            KvRequestTokens::Shared(Some(&[1, 2, 3, 4])),
            None,
            false,
        )
        .unwrap();
        assert_eq!(trace.receipt.outcome, KvDecisionOutcome::NoReusablePrefix);
        assert_eq!(trace.receipt.credited_tokens, Some(0));
        assert_eq!(trace.receipt.new_prefill_tokens, Some(4));
        assert_eq!(trace.receipt.target_index, receipt.worker_index);
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn remapped_rank_keeps_receipt_and_dense_memo_evidence_target_specific() {
        struct Dense(Arc<crate::kv_index::SourceBinding>, bool);
        impl TieredMatchProvider for Dense {
            fn index_rank(&self, local: u32) -> Option<u32> {
                (local == 0).then_some(3)
            }
            fn target_scoped(&self) -> bool {
                self.1
            }
            fn observed_matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                self.0
                    .observed_matches_with_cache(tokens, block, lora, rank, cache)
            }
        }
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let source = Arc::new(full_binding(target("a", 3), 16));
        source.begin_empty(0);
        let prompts = [vec![1; 33]];
        for scoped in [true, false] {
            policy.register_target_with_cache_identity(
                workers[0].url(),
                target("a", 0),
                CacheKey {
                    model: "m".into(),
                    block_size: 16,
                },
                Arc::new(Dense(source.clone(), scoped)),
            );
            let (receipt, _, trace) = observe_selection(
                &policy,
                &workers[..1],
                KvRequestTokens::Shared(Some(&prompts[0])),
                None,
                true,
            )
            .unwrap();
            assert_eq!(trace.receipt.credited_tokens, Some(0));
            assert_eq!(trace.receipt.outcome, KvDecisionOutcome::NoReusablePrefix);
            release_receipt(&workers, &receipt);
        }
        warm_full(&source, 0, &prompts[0][..32]);
        let (receipt, _, trace) = observe_selection(
            &policy,
            &workers[..1],
            KvRequestTokens::Shared(Some(&prompts[0])),
            None,
            true,
        )
        .unwrap();
        assert_eq!(trace.receipt.credited_tokens, Some(32));
        assert_eq!(receipt.new_prefill_tokens, 1);
        release_receipt(&workers, &receipt);
        let provider = Arc::new(Dense(source, false));
        for (worker, name) in workers.iter().zip(["a", "b"]) {
            policy.register_target_with_cache_identity(
                worker.url(),
                target(name, 0),
                CacheKey {
                    model: "m".into(),
                    block_size: 16,
                },
                provider.clone(),
            );
        }

        let inputs = workers
            .iter()
            .map(|w| (w.as_ref(), prompts.as_slice(), true))
            .collect::<Vec<_>>();
        let mut hashes = PromptHashes::default();
        let prices = policy.prepare_prefill_prices(&inputs, &mut hashes).unwrap();
        let validated = prices.validate(&workers);
        assert!(
            validated
                .prefill_work(workers[0].url())
                .unwrap()
                .lookup_available
        );
        assert!(
            !validated
                .prefill_work(workers[1].url())
                .unwrap()
                .lookup_available
        );
    }

    #[test]
    fn lookup_observation_memo_keeps_availability_without_requerying() {
        struct ChangingProvider(AtomicUsize);
        impl TieredMatchProvider for ChangingProvider {
            fn observed_matches_with_cache<'a>(
                &self,
                _: &'a [u32],
                _: u32,
                _: Option<&str>,
                _: u32,
                _: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                ObservedMatches {
                    matches: MatchLookup::default(),
                    available: self.0.fetch_add(1, Ordering::Relaxed) == 0,
                }
            }
        }
        let provider = Arc::new(ChangingProvider(AtomicUsize::new(0)));
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        policy.register_target_with_cache_identity(
            workers[0].url(),
            target("observed", 0),
            CacheKey {
                model: "m".into(),
                block_size: 1,
            },
            provider.clone(),
        );
        let binding = policy.binding_for_worker(workers[0].as_ref());
        let tokens = [1, 2, 3];
        let mut cache = PromptHashes::new();
        let mut lookups = crate::metrics::PlacementLookups::default();
        for _ in 0..2 {
            let (hits, coverage) = KvAwarePolicy::cached_matches(
                &mut cache,
                &mut lookups,
                &binding,
                &tokens,
                None,
                None,
                || false,
            );
            assert!(hits.hits.is_empty());
            assert!(coverage.available);
        }
        assert_eq!(provider.0.load(Ordering::Relaxed), 1);
        cache.set_stage_targets(&[(workers[0].as_ref(), &[tokens.to_vec()], true)], false);
        let (_, coverage) = KvAwarePolicy::cached_matches(
            &mut cache,
            &mut lookups,
            &binding,
            &tokens,
            None,
            None,
            || false,
        );
        assert!(!coverage.available);
        assert_eq!(provider.0.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_legacy_provider_cannot_certify_an_empty_lookup() {
        struct LegacyProvider(AtomicUsize);
        impl TieredMatchProvider for LegacyProvider {
            fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Vec::new()
            }
        }
        let provider = Arc::new(LegacyProvider(AtomicUsize::new(0)));
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        policy.register_target_with_cache_identity(
            workers[0].url(),
            target("legacy", 0),
            CacheKey {
                model: "m".into(),
                block_size: 1,
            },
            provider.clone(),
        );
        let (receipt, _, trace) = observe_selection(
            &policy,
            &workers[..1],
            KvRequestTokens::Shared(Some(&[1, 2, 3])),
            None,
            false,
        )
        .unwrap();
        assert_eq!(receipt.new_prefill_tokens, 3);
        assert_eq!(trace.receipt.credited_tokens, None);
        assert_eq!(
            trace.receipt.outcome,
            KvDecisionOutcome::PlacementUnavailable
        );
        assert_eq!(provider.0.load(Ordering::Relaxed), 1);
        release_receipt(&workers, &receipt);
        let estimates = policy
            .stage_work(
                &[(workers[0].as_ref(), &[vec![1, 2, 3]], true)],
                &mut PromptHashes::new(),
                WorkStage::Prefill,
            )
            .next()
            .unwrap();
        assert!(estimates.identity_verified);
        assert!(!estimates.lookup_available);
        assert_eq!(estimates.additional_tokens, 3);
    }

    #[test]
    fn replaying_source_keeps_identity_and_work_but_withholds_observed_credit() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let source = register_full(&policy, workers[0].url(), target("replaying", 0), "m", 1);
        let tokens = [1, 2, 3];
        let prompts = [tokens.to_vec()];
        let inputs = [(workers[0].as_ref(), &prompts[..], true)];
        let known = policy
            .stage_work(&inputs, &mut PromptHashes::new(), WorkStage::Prefill)
            .next()
            .unwrap();
        assert!(known.identity_verified && known.lookup_available);
        let stream = crate::kv_index::EventStream::new(source);
        let _lease = stream.begin_replay().unwrap();
        let unknown = policy
            .stage_work(&inputs, &mut PromptHashes::new(), WorkStage::Prefill)
            .next()
            .unwrap();
        assert!(unknown.identity_verified);
        assert!(!unknown.lookup_available);
        assert_eq!(known.additional_tokens, unknown.additional_tokens);
        let (selected, _, trace) = observe_selection(
            &policy,
            &workers[..1],
            KvRequestTokens::Shared(Some(&tokens)),
            None,
            false,
        )
        .unwrap();
        assert_eq!(selected.new_prefill_tokens, 3);
        assert_eq!(trace.receipt.credited_tokens, None);
        assert_eq!(
            trace.receipt.outcome,
            KvDecisionOutcome::PlacementUnavailable
        );
        release_receipt(&workers, &selected);
    }

    #[test]
    fn duplicate_workers_and_prompts_share_one_metric_per_registration() {
        let a = BasicWorker::new("http://repeat-a".to_string(), WorkerType::Regular);
        let duplicate = BasicWorker::new(a.url().to_owned(), WorkerType::Regular);
        let b = BasicWorker::new("http://repeat-b".to_string(), WorkerType::Regular);
        let ta = target("one", 0);
        let tb = target("two", 0);
        let provider = Arc::new(PlacementTestProvider {
            hits: vec![
                tier_match(&tb, StorageTier::Device, &[(0, 2)]),
                tier_match(&ta, StorageTier::Device, &[(0, 1)]),
            ],
            hybrid: true,
            queries: AtomicUsize::new(0),
        });
        let policy = KvAwarePolicy::default();
        let key = CacheKey {
            model: Arc::from("one"),
            block_size: 16,
        };
        policy.register_target_with_cache_identity(a.url(), ta, key.clone(), provider.clone());
        policy.register_target_with_cache_identity(b.url(), tb, key, provider.clone());
        let prompt = vec![vec![4u32; 49]];
        let prompts = vec![prompt[0].clone(), prompt[0].clone()];
        let prefill_recorder =
            metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let decode_recorder =
            metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let inputs = [
            (&a as &dyn Worker, prompt.as_slice(), true),
            (&b as &dyn Worker, prompts.as_slice(), true),
            (&duplicate as &dyn Worker, prompt.as_slice(), true),
        ];
        let mut h = PromptHashes::new();
        let pre = metrics::with_local_recorder(&prefill_recorder, || {
            policy.estimate_prefill_work(&inputs, &mut h)
        });
        assert_eq!(
            pre.iter().map(|s| s.new_prefill_tokens).collect::<Vec<_>>(),
            vec![33, 34, 33]
        );
        let dec = metrics::with_local_recorder(&decode_recorder, || {
            policy.estimate_decode_work(&inputs, &mut h)
        });
        assert_eq!(
            dec.iter().map(|s| s.additional_tokens).collect::<Vec<_>>(),
            vec![Some(33), Some(34), Some(33)]
        );
        assert_eq!(provider.queries.load(Ordering::Relaxed), 4);
        for recorder in [prefill_recorder, decode_recorder] {
            assert!(recorder
                .handle()
                .render()
                .contains("vllm_router_kv_placement_lookups_total{result=\"hit\"} 2"));
        }
    }
    fn affinity_from_request(
        headers: Option<&HeaderMap>,
        body: Option<&JsonValue>,
        model: &str,
    ) -> Option<AffinityKey> {
        resolve_affinity_identity(
            headers,
            body.map(IdentityFields::from_body).unwrap_or_default(),
        )
        .ok()
        .flatten()
        .map(|identity| AffinityKey::from_identity(identity, model))
    }

    use crate::core::{BasicWorker, DPAwareWorker, WorkerType};
    use crate::kv_index::source::test_support::{
        current_registration, event_batch, full_binding, full_binding_with_adapter, full_store,
        warm_full,
    };
    use crate::kv_index::{KVEvent, SourceBinding};
    use crate::policies::RoundRobinPolicy;

    fn target(name: &str, rank: u32) -> RoutableTarget {
        RoutableTarget {
            instance_id: Arc::from(name),
            dp_rank: rank,
        }
    }

    #[test]
    fn lookup_reports_only_the_rank_with_a_rejected_hash_contract() {
        use crate::kv_index::{wire::ExternalBlockHash, SourceError};
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let metrics = recorder.handle();
        let policy = KvAwarePolicy::default();
        let domain = Arc::new(crate::kv_index::KvBlockIndexer::new());
        let workers = decode_pool(&["http://a", "http://b", "http://excluded"]);
        let indexes: Vec<_> = workers
            .iter()
            .map(|w| {
                let target = target(w.url(), 0);
                let index =
                    Arc::new(full_binding(target.clone(), 16).with_shared_index(domain.clone()));
                index.begin_empty(0);
                policy.register_target_with_cache_identity(
                    w.url(),
                    target,
                    CacheKey {
                        model: "m".into(),
                        block_size: 16,
                    },
                    index.clone(),
                );
                index
            })
            .collect();
        let tokens = [42; 33];
        let mut bad = full_store(&tokens[..16], 16, None);
        bad.block_hashes[0] = ExternalBlockHash::Int(7);
        assert_eq!(
            indexes[0].apply_batch(0, &event_batch(vec![KVEvent::BlockStored(bad)])),
            Err(SourceError::IntBlockHashes)
        );
        assert!(WithPlacementEvidence::new(indexes[0].clone()).hash_contract_failed(0));
        let lookup = |workers: &[Arc<dyn Worker>], tokens: &[u32]| {
            policy
                .prepare_selection(
                    workers,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::Shared(Some(tokens)),
                        eligibility: Some(&[true, true, false][..workers.len()]),
                        cache_read_fallback: None,
                        allow_transfer_plan: true,
                    },
                    &SelectionIdentity::default(),
                    true,
                    false,
                    false,
                )
                .unwrap()
                .grouped
        };
        // One shared miss on two ranks, then one direct miss on the affected rank.
        assert!(lookup(&workers, &tokens).iter().all(Vec::is_empty));
        assert!(lookup(&workers[..1], &tokens)[0].is_empty());
        let check = |ordinary, mismatched, misses| {
            let text = metrics.render();
            let series = text
                .lines()
                .filter(|line| line.starts_with("vllm_router_kv_index_miss_reason_total{"))
                .count();
            assert_eq!(series, 2, "{text}");
            for line in [
                format!(r#"vllm_router_kv_index_requests_total{{result="miss"}} {misses}"#),
                format!(
                    r#"vllm_router_kv_index_miss_reason_total{{reason="no_match"}} {ordinary}"#
                ),
                format!(
                    r#"vllm_router_kv_index_miss_reason_total{{reason="hash_mismatch"}} {mismatched}"#
                ),
                r#"vllm_router_kv_index_errors_total{kind="hash_contract"} 1"#.to_owned(),
            ] {
                assert!(
                    text.lines().any(|seen| seen == line),
                    "missing {line} in {text}"
                );
            }
        };
        check(1, 2, 2);
        assert!(!metrics
            .render()
            .contains(r#"vllm_router_kv_index_requests_total{result="hit"}"#));

        indexes[0].begin_empty(0);
        assert!(lookup(&workers[..1], &tokens)[0].is_empty());
        check(1, 3, 3);
        warm_full(&indexes[0], 0, &tokens[..32]);
        assert!(!lookup(&workers[..1], &tokens)[0].is_empty());
        assert!(lookup(&workers[..1], &[8; 33])[0].is_empty());
        check(2, 3, 4);
        assert!(metrics
            .render()
            .contains(r#"vllm_router_kv_index_requests_total{result="hit"} 1"#));
    }

    #[test]
    fn shared_first_page_miss_skips_rank_matching_only_for_one_contract() {
        use std::sync::atomic::AtomicBool;
        struct Counted(Arc<SourceBinding>, AtomicUsize, AtomicBool);

        impl TieredMatchProvider for Counted {
            fn target_scoped(&self) -> bool {
                true
            }

            fn shared_prefix_lookup(&self, rank: u32) -> Option<SharedPrefixLookup> {
                self.0.shared_prefix_lookup(rank)
            }

            fn observed_matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block_size: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.2
                    .store(cache.require_layout_for_pinning, Ordering::Relaxed);
                self.0
                    .observed_matches_with_cache(tokens, block_size, lora, rank, cache)
            }
        }

        let policy = KvAwarePolicy {
            picker: Arc::new(FirstPicker),
            ..Default::default()
        };
        let domain = Arc::new(crate::kv_index::KvBlockIndexer::new());
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000"]
            .into_iter()
            .map(|url| {
                Arc::new(BasicWorker::new(url.into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let register = |worker: &Arc<dyn Worker>, domain: &Arc<crate::kv_index::KvBlockIndexer>| {
            let target = target(worker.url(), 0);
            let source = full_binding(target.clone(), 16).with_shared_index(domain.clone());
            source.begin_empty(0);
            let provider = Arc::new(Counted(
                Arc::new(source),
                AtomicUsize::new(0),
                AtomicBool::new(false),
            ));
            policy.register_history_worker(
                worker,
                Some(&history_worker_info(&target.instance_id, 16)),
                Some(provider.clone()),
                Some(current_registration()),
            );
            provider
        };
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let metrics = recorder.handle();
        let assert_samples = |lookups, fallback_probes| {
            let text = metrics.render();
            for (op, count) in [
                ("lookup", lookups),
                ("shared_prefix_probe_fallback", fallback_probes),
            ] {
                let prefix =
                    format!(r#"vllm_router_kv_index_request_duration_seconds_count{{op="{op}"}} "#);
                let actual: u64 = text
                    .lines()
                    .find_map(|line| line.strip_prefix(&prefix))
                    .map(|value| value.parse().unwrap())
                    .unwrap_or(0);
                assert_eq!(actual, count, "op={op}");
            }
        };
        let first = register(&workers[0], &domain);
        let second = register(&workers[1], &domain);
        let tokens = [42; 33];
        let inputs: WorkerTokenInputs = workers
            .iter()
            .map(|worker| (worker.base_url().into(), Arc::from([tokens.to_vec()])))
            .collect();
        let plan = |inputs: &WorkerTokenInputs, observe, collect_history_credit| {
            policy
                .prepare_selection(
                    &workers,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::PerWorker(inputs),
                        eligibility: None,
                        cache_read_fallback: None,
                        allow_transfer_plan: true,
                    },
                    &SelectionIdentity::default(),
                    true,
                    observe,
                    collect_history_credit,
                )
                .unwrap()
        };
        let receipt = policy
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        assert_eq!(receipt.new_prefill_tokens, tokens.len() as u64);
        release_receipt(&workers, &receipt);
        assert_eq!(first.1.load(Ordering::Relaxed), 0);
        assert_eq!(second.1.load(Ordering::Relaxed), 0);
        assert_samples(1, 0);

        // Prediction observation forces rank lookups. Scope those samples
        // separately from the fast-path counters checked by assert_samples.
        let prediction_recorder =
            metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let ordinary =
            metrics::with_local_recorder(&prediction_recorder, || plan(&inputs, false, false));
        assert!(ordinary.history.credits().is_empty());
        let prediction_for = |plan: &SelectionPlan, position: usize| {
            let candidates = policy.candidate_views(&workers, plan);
            let params = CostParams {
                block_size: plan.bindings[position].block_size,
                ..policy.params
            };
            let prefix = prefix_estimate(&candidates[position], &params);
            plan.prediction_at(position, Some(&prefix))
        };
        for (calls, history) in [(1, false), (2, true), (3, false)] {
            let cold =
                metrics::with_local_recorder(&prediction_recorder, || plan(&inputs, true, history));
            assert!(cold.grouped.iter().all(Vec::is_empty));
            if history {
                assert_eq!(cold.history.credits(), [Some(false), Some(false)]);
            } else {
                assert!(cold.history.credits().is_empty());
            }
            for (position, worker) in workers.iter().enumerate() {
                let prediction = prediction_for(&cold, position).unwrap();
                assert_eq!(prediction.target(), &cold.bindings[position].index_target);
                assert_eq!(prediction.target().instance_id.as_ref(), worker.url());
                assert_eq!(prediction.cached_tokens(), Some(0));
            }
            for provider in [&first, &second] {
                assert_eq!(provider.1.load(Ordering::Relaxed), calls);
                assert_eq!(provider.2.load(Ordering::Relaxed), history);
            }
        }

        let observation_metrics = metrics::set_default_local_recorder(&prediction_recorder);
        let history = history_request(&policy, &workers, "model");
        let select = |excluded: &[String], expected_worker: usize| {
            let (receipt, observation) = history_pick(
                &policy,
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                &history,
                excluded,
            );
            assert_eq!(receipt.worker_index, expected_worker);
            check_history_charge(&policy, &workers, &receipt, 33);
            assert_eq!(workers[expected_worker].load(), 0);
            observation
        };
        let seed = select(&[workers[0].url().to_owned()], 1).unwrap();
        policy.observe_completion_milestone(workers[1].as_ref(), seed);
        select(&[], 1); // Two accepted misses permit the warmed peer to refine the tie.

        let stream = crate::kv_index::EventStream::new(first.0.clone());
        let lease = stream.begin_replay().unwrap();
        let paused = plan(&inputs, true, true);
        assert_eq!(paused.history.credits(), [None, Some(false)]);
        assert!(prediction_for(&paused, 0).is_none());
        select(&[], 0); // The admitted but paused ordinary target is not a measured zero.
        stream.finish_replay(lease, 0).unwrap();
        drop(observation_metrics);

        warm_full(&second.0, 0, &tokens[..32]);
        assert!(!plan(&inputs, false, false).grouped[1].is_empty());
        assert_samples(3, 1);
        let warm = metrics::with_local_recorder(&prediction_recorder, || plan(&inputs, true, true));
        assert!(!warm.grouped[1].is_empty());
        assert_eq!(warm.history.credits(), [Some(false), Some(true)]);
        assert_eq!(prediction_for(&warm, 1).unwrap().cached_tokens(), Some(32));

        let mut different = inputs.clone();
        different.insert(
            workers[0].base_url().into(),
            Arc::from([vec![7; tokens.len()]]),
        );
        assert!(!plan(&different, false, false).grouped[1].is_empty());
        assert_samples(5, 2);

        // A separate index can have the same policy key and still hold
        // different pages. A miss on the first index must not mask this hit.
        let other_domain = Arc::new(crate::kv_index::KvBlockIndexer::new());
        let unlisted =
            full_binding(target("unlisted", 0), 16).with_shared_index(other_domain.clone());
        unlisted.begin_empty(0);
        register(&workers[0], &other_domain);
        let plan = plan(&inputs, false, false);
        assert!(plan.grouped[0].is_empty());
        assert!(!plan.grouped[1].is_empty());
        assert_samples(7, 3);
    }

    #[test]
    fn predictions_require_visible_evidence_even_without_routing_credit() {
        let policy = KvAwarePolicy::new(CostParams {
            transfer_credits: TransferCredits {
                host_pinned: 0.0,
                ..TransferCredits::default()
            },
            ..CostParams::default()
        });
        let workers = decode_pool(&["http://prefill"]);
        let target = target(workers[0].url(), 0);
        let source = Arc::new(full_binding(target.clone(), 16));
        policy.register_target_with_cache_identity(
            workers[0].url(),
            target,
            CacheKey {
                model: "model".into(),
                block_size: 16,
            },
            source.clone(),
        );
        let prompts = [vec![7; 33]];
        let inputs = [(workers[0].as_ref(), prompts.as_slice(), true)];
        let regular_prediction = || {
            let (receipt, prediction, trace) = select_with_kv_observation(
                &policy,
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(&prompts[0])),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                None,
                None,
                None,
                &[],
            )
            .unwrap();
            assert_eq!(receipt.new_prefill_tokens, 33);
            release_receipt(&workers, &receipt);
            (
                prediction.and_then(|sample| sample.cached_tokens()),
                trace.receipt.outcome,
            )
        };
        let unavailable = (None, KvDecisionOutcome::PlacementUnavailable);
        assert_eq!(regular_prediction(), unavailable);
        source.begin_empty(0);
        assert_eq!(
            regular_prediction(),
            (Some(0), KvDecisionOutcome::NoReusablePrefix)
        );
        let mut store = full_store(&prompts[0][..32], 16, None);
        store.medium = Some("CPU".into());
        source
            .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
            .unwrap();
        assert_eq!(
            regular_prediction(),
            (Some(32), KvDecisionOutcome::PrefixCost)
        );
        let mut hashes = PromptHashes::new();
        let warm = policy.prepare_prefill_prices(&inputs, &mut hashes).unwrap();
        {
            let live = warm.validate(&workers);
            assert_eq!(
                live.prefill_work(workers[0].url())
                    .unwrap()
                    .new_prefill_tokens,
                33
            );
            assert_eq!(
                live.prefill_prediction(workers[0].url())
                    .unwrap()
                    .cached_tokens(),
                Some(32)
            );
        }
        assert!(source.apply_batch(2, &event_batch(Vec::new())).is_err());
        assert_eq!(regular_prediction(), unavailable);
        let revoked = warm.validate(&workers);
        assert!(revoked.prefill_prediction(workers[0].url()).is_none());
        assert!(
            !revoked
                .prefill_work(workers[0].url())
                .unwrap()
                .lookup_available,
            "a rejected source pin cannot confirm zero credit at unchanged full price"
        );
        let hidden = policy.prepare_prefill_prices(&inputs, &mut hashes).unwrap();
        assert!(hidden
            .validate(&workers)
            .prefill_prediction(workers[0].url())
            .is_none());
    }

    #[test]
    fn forwarding_provider_prediction_requires_a_live_pin_without_a_slot() {
        struct Forward(Arc<SourceBinding>);
        impl TieredMatchProvider for Forward {
            fn matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> Vec<TierMatch> {
                self.0.matches_with_cache(tokens, block, lora, rank, cache)
            }
        }
        struct Revoke(Arc<SourceBinding>);
        impl LoadProvider for Revoke {
            fn sample(&self, _: &RoutableTarget) -> LoadSample {
                self.0.begin_empty(1);
                LoadSample::default()
            }
        }
        let workers = decode_pool(&["http://prefill"]);
        let mut policy = KvAwarePolicy {
            slot_manager: None,
            ..Default::default()
        };
        let target = target(workers[0].url(), 0);
        let source = Arc::new(full_binding(target.clone(), 16));
        let prompt = [7; 33];
        source.begin_empty(0);
        warm_full(&source, 0, &prompt[..16]);
        policy.register_target_with_cache_identity(
            workers[0].url(),
            target,
            CacheKey {
                model: "model".into(),
                block_size: 16,
            },
            Arc::new(Forward(source.clone())),
        );
        let select = |policy: &KvAwarePolicy, tokens: &[u32]| {
            let (receipt, prediction, trace) = select_with_kv_observation(
                policy,
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(tokens)),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                None,
                None,
                None,
                &[],
            )
            .unwrap();
            release_receipt(&workers, &receipt);
            (
                prediction.and_then(|p| p.cached_tokens()),
                trace.receipt.credited_tokens,
            )
        };
        assert_eq!(select(&policy, &prompt), (Some(16), Some(16)));
        assert_eq!(select(&policy, &[8; 33]), (None, None));
        let prompts = [prompt.to_vec()];
        let inputs = [(workers[0].as_ref(), prompts.as_slice(), true)];
        let prices = policy
            .prepare_prefill_prices(&inputs, &mut PromptHashes::new())
            .unwrap();
        let work = prices
            .validate(&workers)
            .prefill_work(workers[0].url())
            .unwrap();
        assert_eq!(work.new_prefill_tokens, 17);
        assert!(work.lookup_available);
        policy.load = Arc::new(Revoke(source));
        assert_eq!(select(&policy, &prompt), (None, None));
    }

    #[test]
    fn zero_credit_receipts_lose_availability_when_their_source_is_revoked() {
        struct RevokeOnSample(Arc<crate::kv_index::SourceBinding>);
        impl LoadProvider for RevokeOnSample {
            fn sample(&self, _: &RoutableTarget) -> LoadSample {
                assert!(self.0.apply_batch(2, &event_batch(Vec::new())).is_err());
                LoadSample::default()
            }
        }
        let mut observations = Vec::new();
        for with_slot in [false, true] {
            for batched in [false, true] {
                for observe in [false, true] {
                    let mut policy = KvAwarePolicy::default();
                    if !with_slot {
                        policy.slot_manager = None;
                    }
                    let workers = decode_pool(&["http://prefill"]);
                    let target = target(workers[0].url(), 0);
                    let source = Arc::new(full_binding(target.clone(), 16));
                    source.begin_empty(0);
                    policy.register_target_with_cache_identity(
                        workers[0].url(),
                        target,
                        CacheKey {
                            model: "model".into(),
                            block_size: 16,
                        },
                        source.clone(),
                    );
                    policy.load = Arc::new(RevokeOnSample(source));
                    let prompt = [7; 33];
                    let inputs = WorkerTokenInputs::from([(
                        workers[0].base_url().to_owned(),
                        Arc::from([prompt.to_vec(), prompt.to_vec()]),
                    )]);
                    let tokens = if batched {
                        KvRequestTokens::PerWorker(&inputs)
                    } else {
                        KvRequestTokens::Shared(Some(&prompt))
                    };
                    let (receipt, _, trace) =
                        observe_selection(&policy, &workers, tokens, None, observe).unwrap();
                    let observed = trace.receipt;
                    release_receipt(&workers, &receipt);
                    observations.push((with_slot, batched, observe, observed));
                }
            }
        }
        assert!(
            observations.iter().all(|(_, batched, _, receipt)| {
                receipt.new_prefill_tokens == Some(if *batched { 66 } else { 33 })
                    && receipt.credited_tokens.is_none()
                    && receipt.outcome == KvDecisionOutcome::PlacementUnavailable
            }),
            "revoked zero-credit observations: {observations:?}"
        );
    }

    #[test]
    fn shared_batch_misses_keep_rank_specific_credit_and_revocation() {
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://cold", "http://warm"]);
        let domain = Arc::new(crate::kv_index::KvBlockIndexer::new());
        let sources: Vec<_> = workers
            .iter()
            .map(|w| {
                let id = target(w.url(), 0);
                let source =
                    Arc::new(full_binding(id.clone(), 16).with_shared_index(domain.clone()));
                source.begin_empty(0);
                policy.register_target_with_cache_identity(
                    w.url(),
                    id,
                    CacheKey {
                        model: "model".into(),
                        block_size: 16,
                    },
                    source.clone(),
                );
                source
            })
            .collect();
        let prompts = [vec![1; 17], vec![2; 17], vec![3; 17], vec![3; 17]];
        warm_full(&sources[1], 0, &prompts[2][..16]);
        let batch = workers
            .iter()
            .map(|w| (w.as_ref(), prompts.as_slice(), true))
            .collect::<Vec<_>>();
        let prices = policy
            .prepare_prefill_prices(&batch, &mut PromptHashes::new())
            .unwrap();
        let work = |i: usize| {
            prices
                .validate(&workers)
                .prefill_work(workers[i].url())
                .unwrap()
        };
        assert_eq!(work(0).new_prefill_tokens, 68);
        assert_eq!(prices.evidence[&target(workers[0].url(), 0)].len(), 3);
        assert_eq!(work(1).new_prefill_tokens, 36);
        assert!(work(1).lookup_available);
        // A single miss proof and a single hit proof cover the warm rank.
        assert_eq!(prices.evidence[&target(workers[1].url(), 0)].len(), 2);

        // Worker 0 scans the second prompt. Worker 1 can then reuse its first
        // miss proof when its registration is priced again for that prompt.
        let repeated = [
            (workers[0].as_ref(), &prompts[1..2], true),
            (workers[1].as_ref(), &prompts[..1], true),
            (workers[1].as_ref(), &prompts[1..2], true),
        ];
        let single = policy
            .prepare_prefill_prices(&repeated, &mut PromptHashes::new())
            .unwrap();
        let url = workers[1].url();
        assert_eq!(single.evidence[&target(url, 0)].len(), 1);
        assert!(matches!(
            single.validate(&workers).prefill_prediction(url),
            Some(KvRoutePrediction::Single {
                cached_tokens: 0,
                ..
            })
        ));

        let per_worker: WorkerTokenInputs = workers
            .iter()
            .map(|worker| (worker.base_url().into(), Arc::from(prompts.clone())))
            .collect();
        let mut plan = policy
            .prepare_selection(
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::PerWorker(&per_worker),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                &SelectionIdentity::default(),
                true,
                true,
                false,
            )
            .unwrap();
        assert_eq!(plan.prefill_tokens, [Some(68), Some(36)]);

        sources[1].begin_empty(1);
        assert!(single.validate(&workers).prefill_prediction(url).is_none());
        plan.discard_revoked_credit();
        assert_eq!(plan.prefill_tokens, [Some(68), None]);
        assert_eq!(plan.lookup_available, [true, false]);
        assert!(!work(1).lookup_available);
        assert_eq!(work(1).new_prefill_tokens, 68);
        assert!(work(0).lookup_available);
    }

    #[test]
    fn repeated_prompts_preserve_batch_work_and_prediction_shape() {
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://repeat"]);
        let worker = workers[0].as_ref();
        let source = register_full(&policy, worker.url(), target("repeat", 0), "model", 16);
        let prompts: Arc<[Vec<u32>]> = vec![vec![7; 17]; 4].into();
        warm_full(&source, 0, &prompts[0][..16]);
        let inputs = WorkerTokenInputs::from([(worker.base_url().into(), prompts.clone())]);
        for (salt, expected) in [(None, 4), (Some("salt"), 68)] {
            let (receipt, prediction, _) = observe_selection(
                &policy,
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                salt,
                true,
            )
            .unwrap();
            assert_eq!(receipt.new_prefill_tokens, expected);
            assert!(matches!(
                prediction,
                Some(KvRoutePrediction::MultiPrompt { .. })
            ));
            release_receipt(&workers, &receipt);
        }
        let prices = policy
            .prepare_prefill_prices(&[(worker, &prompts, true)], &mut PromptHashes::new())
            .unwrap();
        {
            let live = prices.validate(&workers);
            assert_eq!(
                live.prefill_work(worker.url()).unwrap().new_prefill_tokens,
                4
            );
            assert!(live.prefill_prediction(worker.url()).is_none());
        }
        source.begin_empty(1);
        let revoked = prices.validate(&workers);
        let work = revoked.prefill_work(worker.url()).unwrap();
        assert_eq!(work.new_prefill_tokens, 68);
        assert!(!work.lookup_available);
        assert_eq!(revoked.tokens()[worker.url()], 68);
    }

    #[test]
    fn batched_prefill_zero_credit_requires_a_live_source_at_commit() {
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://prefill"]);
        let target = target(workers[0].url(), 0);
        let source = Arc::new(full_binding(target.clone(), 16));
        source.begin_empty(0);
        policy.register_target_with_cache_identity(
            workers[0].url(),
            target,
            CacheKey {
                model: "model".into(),
                block_size: 16,
            },
            source.clone(),
        );
        let prompts = [vec![7; 33], vec![8; 33]];
        let inputs = [(workers[0].as_ref(), prompts.as_slice(), true)];
        let mut hashes = PromptHashes::new();
        let prices = policy.prepare_prefill_prices(&inputs, &mut hashes).unwrap();
        {
            let live = prices.validate(&workers);
            let work = live.prefill_work(workers[0].url()).unwrap();
            assert_eq!(work.new_prefill_tokens, 66);
            assert!(work.lookup_available);
            assert!(live.prefill_prediction(workers[0].url()).is_none());
        }
        assert!(source.apply_batch(2, &event_batch(Vec::new())).is_err());
        let revoked = prices.validate(&workers);
        let work = revoked.prefill_work(workers[0].url()).unwrap();
        assert_eq!(work.new_prefill_tokens, 66);
        assert!(
            !work.lookup_available,
            "a batched miss needs a live source, even at unchanged full price"
        );
    }

    #[test]
    fn decode_observes_stores_and_clears_after_prefill() {
        let prefill = KvAwarePolicy::default();
        let decode = KvAwarePolicy::default();
        let worker = BasicWorker::new("http://worker".to_owned(), WorkerType::Regular);
        let target = target(worker.url(), 0);
        let source = Arc::new(full_binding(target.clone(), 16));
        source.begin_empty(0);
        for policy in [&prefill, &decode] {
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: "model".into(),
                    block_size: 16,
                },
                source.clone(),
            );
        }
        let prompts = [vec![42; 65]];
        let inputs = [(&worker as &dyn Worker, prompts.as_slice(), true)];
        for (seq, before, after) in [(0, 65, 1), (1, 1, 65)] {
            let mut cache = PromptHashes::new();
            assert_eq!(
                prefill.estimate_prefill_work(&inputs, &mut cache)[0].new_prefill_tokens,
                before
            );
            if seq == 0 {
                warm_full(&source, seq, &prompts[0][..64]);
            } else {
                let clear = KVEvent::AllBlocksCleared(crate::kv_index::AllBlocksCleared {});
                source.apply_batch(seq, &event_batch(vec![clear])).unwrap();
            }
            assert_eq!(
                decode.estimate_decode_work(&inputs, &mut cache)[0].additional_tokens,
                Some(after)
            );
        }
    }

    /// Undo a reserving selection's reservations (mirrors the router's request
    /// guard) so sequential test selections observe the production baseline.
    fn release_receipt(workers: &[Arc<dyn Worker>], receipt: &KvSelectionReceipt) {
        if let Some(slot) = &receipt.slot {
            slot.release();
        }
        if let Some(worker) = workers.get(receipt.worker_index) {
            worker.decrement_load();
        }
    }

    fn tier_match(
        target: &RoutableTarget,
        tier: StorageTier,
        segments: &[(u32, u32)],
    ) -> TierMatch {
        TierMatch {
            target: target.clone(),
            tier,
            segments: segments.to_vec(),
        }
    }

    fn register_full(
        policy: &KvAwarePolicy,
        url: &str,
        target: RoutableTarget,
        model: &str,
        block_size: u32,
    ) -> Arc<SourceBinding> {
        let binding = Arc::new(full_binding(target.clone(), block_size));
        binding.begin_empty(0);
        policy.register_target_with_cache_identity(
            url,
            target,
            CacheKey {
                model: Arc::from(model),
                block_size,
            },
            binding.clone(),
        );
        binding
    }

    #[test]
    fn hybrid_token_matches_are_scored_per_target_for_regular_and_prefill() {
        use crate::kv_index::source::binding::tests::qwen_index;

        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://worker-{i}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let policy = KvAwarePolicy::default();
        let mut indexes = Vec::new();
        for worker in &workers {
            let target = target(worker.url(), 0);
            let index = Arc::new(qwen_index(target.clone(), 8));
            index.begin_empty(0);
            policy.register_target_with_cache_identity(
                worker.url(),
                target,
                CacheKey {
                    model: Arc::from("qwen"),
                    block_size: 528,
                },
                index.clone(),
            );
            indexes.push(index);
        }
        let payload = crate::kv_index::source::binding::tests::qwen35_payload();
        indexes[1].apply_payload(0, &payload).unwrap();
        let prompt: Vec<u32> = (0..1024).map(|i| 100 + i % 100).collect();
        assert_eq!(
            policy.select_worker_with_token_ids(&workers, Some(&prompt)),
            Some(1)
        );

        let prompts = [prompt.clone()];
        let estimates = policy.estimate_prefill_work(
            &[
                (workers[0].as_ref(), &prompts, true),
                (workers[1].as_ref(), &prompts, true),
            ],
            &mut PromptHashes::new(),
        );
        assert_eq!(estimates[0].new_prefill_tokens, 1024);
        assert_eq!(estimates[1].new_prefill_tokens, 496);
        assert!(indexes[1]
            .matches(&prompt, 528, Some("adapter"), 0)
            .is_empty());
        let _stream = crate::kv_index::EventStream::new(indexes[1].clone());
        assert_eq!(
            policy.estimate_prefill_work(
                &[(workers[1].as_ref(), &prompts, true)],
                &mut PromptHashes::new(),
            )[0]
            .new_prefill_tokens,
            1024
        );
    }

    struct PlacementTestProvider {
        hits: Vec<TierMatch>,
        hybrid: bool,
        queries: AtomicUsize,
    }
    impl TieredMatchProvider for PlacementTestProvider {
        fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            self.hits.clone()
        }
        fn target_scoped(&self) -> bool {
            self.hybrid
        }
    }

    #[test]
    fn request_qualification_applies_to_dense_and_hybrid_placement() {
        for hybrid in [false, true] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let metrics_handle = recorder.handle();
            let _metrics = metrics::set_default_local_recorder(&recorder);
            let policy = KvAwarePolicy::default();
            let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
                "http://qualified".into(),
                WorkerType::Regular,
            ))];
            let provider = Arc::new(PlacementTestProvider {
                hits: vec![tier_match(
                    &target(workers[0].url(), 0),
                    StorageTier::Device,
                    &[(0, 4)],
                )],
                hybrid,
                queries: AtomicUsize::new(0),
            });
            policy.register_target_with_cache_identity(
                workers[0].url(),
                target(workers[0].url(), 0),
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                Arc::new(WithPlacementEvidence::new(provider.clone())),
            );
            let ids: Vec<u32> = (0..65).collect();
            for (allowed, prefill) in [(true, 1), (false, 65)] {
                let receipt = policy
                    .select_worker_with_qualified_inputs(
                        &workers,
                        QualifiedKvInput {
                            tokens: KvRequestTokens::Shared(Some(&ids)),
                            eligibility: Some(&[allowed]),
                            cache_read_fallback: None,
                            allow_transfer_plan: true,
                        },
                        None,
                        None,
                        None,
                        &[],
                    )
                    .unwrap();
                assert_eq!(receipt.new_prefill_tokens, prefill, "hybrid={hybrid}");
                release_receipt(&workers, &receipt);
                let pd = policy.estimate_prefill_work(
                    &[(workers[0].as_ref(), std::slice::from_ref(&ids), allowed)],
                    &mut PromptHashes::new(),
                );
                assert_eq!(pd[0].new_prefill_tokens, prefill, "hybrid={hybrid}");
            }
            assert_eq!(
                provider.queries.load(Ordering::Relaxed),
                2,
                "hybrid={hybrid}"
            );
            assert!(
                metrics_handle
                    .render()
                    .contains(r#"vllm_router_kv_placement_lookups_total{result="hit"} 2"#),
                "both regular and prefill lookups must be recorded; hybrid={hybrid}"
            );
        }
    }

    #[test]
    fn placement_metrics_count_actual_misses_and_unavailable_lookups() {
        for (hybrid, keyed, label, per_lookup) in [
            (true, true, "miss", 2),
            (false, true, "miss", 1),
            (true, false, "index_unavailable", 2),
            (false, false, "index_unavailable", 1),
        ] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _metrics = metrics::set_default_local_recorder(&recorder);
            let provider = Arc::new(PlacementTestProvider {
                hits: Vec::new(),
                hybrid,
                queries: AtomicUsize::new(0),
            });
            let policy = KvAwarePolicy {
                matches: provider.clone(),
                ..KvAwarePolicy::default()
            };
            let workers: Vec<Arc<dyn Worker>> = (0..2)
                .map(|n| {
                    Arc::new(BasicWorker::new(
                        format!("http://worker-{n}"),
                        WorkerType::Regular,
                    )) as Arc<dyn Worker>
                })
                .collect();
            for worker in &workers {
                if keyed {
                    policy.register_target_with_cache_identity(
                        worker.url(),
                        target(worker.url(), 0),
                        CacheKey {
                            model: Arc::from("model"),
                            block_size: 16,
                        },
                        provider.clone(),
                    );
                } else {
                    policy.register_target(worker.url(), target(worker.url(), 0));
                }
            }
            let ids: Vec<u32> = (0..65).collect();
            let receipt = policy
                .select_worker_with_qualified_inputs(
                    &workers,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::Shared(Some(&ids)),
                        eligibility: None,
                        cache_read_fallback: None,
                        allow_transfer_plan: true,
                    },
                    None,
                    None,
                    None,
                    &[],
                )
                .unwrap();
            release_receipt(&workers, &receipt);
            assert_eq!(provider.queries.load(Ordering::Relaxed), per_lookup);
            assert!(handle.render().contains(&format!(
                "vllm_router_kv_placement_lookups_total{{result=\"{label}\"}} {per_lookup}"
            )));
            let prompts = vec![ids];
            policy.estimate_prefill_work(
                &[
                    (workers[0].as_ref(), &prompts, true),
                    (workers[1].as_ref(), &prompts, true),
                ],
                &mut PromptHashes::new(),
            );
            let expected = if keyed { 2 * per_lookup } else { per_lookup };
            assert_eq!(provider.queries.load(Ordering::Relaxed), expected);
            assert!(handle.render().contains(&format!(
                "vllm_router_kv_placement_lookups_total{{result=\"{label}\"}} {expected}"
            )));
            let reason = r#"vllm_router_kv_index_miss_reason_total{reason="no_match"}"#;
            let scrape = handle.render();
            if keyed {
                assert!(scrape
                    .lines()
                    .any(|line| line == format!("{reason} {expected}")));
            } else {
                assert!(!scrape.contains("vllm_router_kv_index_miss_reason_total"));
            }
        }
    }

    #[test]
    fn placement_eligibility_keeps_unknown_targets_selectable_without_shared_identity_credit() {
        struct Matches {
            queries: AtomicUsize,
            block_size: AtomicUsize,
            hits: Vec<TierMatch>,
        }
        impl TieredMatchProvider for Matches {
            fn matches(
                &self,
                _: &[u32],
                block_size: u32,
                _: Option<&str>,
                _: u32,
            ) -> Vec<TierMatch> {
                self.queries.fetch_add(1, Ordering::Relaxed);
                self.block_size
                    .store(block_size as usize, Ordering::Relaxed);
                self.hits.clone()
            }
        }
        for (case, count, block_size) in [
            ("shared_identity_filters_qualified_targets", 3, 2),
            ("single_worker_larger_block_retry_boundary", 1, 4),
        ] {
            let policy = KvAwarePolicy::new(CostParams {
                router_temperature: 0.0,
                ..CostParams::default()
            });
            let workers: Vec<Arc<dyn Worker>> = (0..count)
                .map(|index| {
                    Arc::new(BasicWorker::new(
                        format!("http://worker-{index}"),
                        WorkerType::Regular,
                    )) as Arc<dyn Worker>
                })
                .collect();
            let provider = Arc::new(Matches {
                queries: AtomicUsize::new(0),
                block_size: AtomicUsize::new(0),
                hits: workers
                    .iter()
                    .map(|worker| {
                        tier_match(&target(worker.url(), 0), StorageTier::Device, &[(0, 2)])
                    })
                    .collect(),
            });
            let key = CacheKey {
                model: Arc::from("engine-cache-identity"),
                block_size,
            };
            let evidenced = Arc::new(WithPlacementEvidence::new(provider.clone()));
            for worker in &workers {
                policy.register_target_with_cache_identity(
                    worker.url(),
                    target(worker.url(), 0),
                    key.clone(),
                    evidenced.clone(),
                );
            }
            let ids: Vec<u32> = (0..2 * block_size + 1).collect();
            let mut mask = vec![true; count];
            if count > 1 {
                mask[count - 1] = false;
            }
            let select = |mask: &[bool], excluded: &[String]| {
                select_with_kv_observation(
                    &policy,
                    &workers,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::Shared(Some(&ids)),
                        eligibility: Some(mask),
                        cache_read_fallback: None,
                        allow_transfer_plan: true,
                    },
                    None,
                    None,
                    None,
                    excluded,
                )
                .unwrap_or_else(|| panic!("{case}: no worker selected for {mask:?}"))
            };
            let (receipt, prediction, _) = select(&mask, &[]);
            assert!(mask[receipt.worker_index], "{case}: ineligible worker");
            assert_eq!(receipt.new_prefill_tokens, 1, "{case}");
            assert_eq!(
                prediction
                    .as_ref()
                    .and_then(KvRoutePrediction::cached_tokens),
                Some(u64::from(2 * block_size)),
                "{case}"
            );
            assert_eq!(provider.queries.load(Ordering::Relaxed), 1, "{case}");
            assert_eq!(
                provider.block_size.load(Ordering::Relaxed),
                block_size as usize,
                "{case}"
            );
            release_receipt(&workers, &receipt);

            if count == 1 {
                let (retry, _, _) = select(&mask, &[workers[0].url().to_owned()]);
                assert_eq!(retry.worker_index, 0, "{case}: exhausted exclusions");
                assert_eq!(retry.new_prefill_tokens, 1, "{case}: retained credit");
                assert_eq!(workers[0].load(), 1, "{case}: retry reservation");
                release_receipt(&workers, &retry);
                assert_eq!(workers[0].load(), 0, "{case}: retry release");
            }

            if count > 1 {
                let mask = vec![false; count];
                let key = affinity_key("qualified-input");
                let select = |excluded: &[String]| {
                    policy
                        .select_worker_with_qualified_inputs(
                            &workers,
                            QualifiedKvInput {
                                tokens: KvRequestTokens::Shared(Some(&ids)),
                                eligibility: Some(&mask),
                                cache_read_fallback: None,
                                allow_transfer_plan: true,
                            },
                            None,
                            None,
                            Some(&key),
                            excluded,
                        )
                        .unwrap()
                };
                let bound = select(&[]);
                let bound_index = bound.worker_index;
                assert_eq!(
                    bound.new_prefill_tokens,
                    ids.len() as u64,
                    "{case}: affinity"
                );
                assert_eq!(workers[bound_index].load(), 1, "{case}: affinity");
                release_receipt(&workers, &bound);
                let excluded = vec![workers[bound_index].url().to_owned()];
                let retry = select(&excluded);
                assert_ne!(retry.worker_index, bound_index, "{case}: retry exclusion");
                assert_eq!(retry.new_prefill_tokens, ids.len() as u64, "{case}: retry");
                release_receipt(&workers, &retry);
                let retained = select(&[]);
                assert_eq!(
                    retained.worker_index, bound_index,
                    "{case}: retained affinity"
                );
                release_receipt(&workers, &retained);
                assert!(
                    workers.iter().all(|worker| worker.load() == 0),
                    "{case}: release"
                );
            }

            // A provider query for one qualified target returns hits for
            // every target in this identity. None may leak to an unproved
            // candidate, even though it remains in the common cost model.
            for worker in &workers[..count.saturating_sub(1)] {
                for _ in 0..ids.len() {
                    worker.increment_load();
                }
            }
            if count > 1 {
                let (receipt, prediction, _) = select(&mask, &[]);
                assert!(prediction.is_none());
                assert_eq!(receipt.worker_index, count - 1, "{case}: unproved target");
                assert_eq!(
                    receipt.new_prefill_tokens,
                    ids.len() as u64,
                    "{case}: unproved target"
                );
                assert_eq!(
                    receipt.decision.cost,
                    ids.len() as f64,
                    "{case}: unproved target"
                );
                release_receipt(&workers, &receipt);
            }

            for (mask_case, mask) in [
                ("all_ineligible", vec![false; count]),
                ("wrong_length", vec![true; count + 1]),
                ("empty", vec![]),
            ] {
                provider.queries.store(0, Ordering::Relaxed);
                let (receipt, prediction, _) = select(&mask, &[]);
                assert!(prediction.is_none());
                assert_eq!(
                    provider.queries.load(Ordering::Relaxed),
                    0,
                    "{case}: {mask_case}"
                );
                assert_eq!(
                    receipt.new_prefill_tokens,
                    ids.len() as u64,
                    "{case}: {mask_case}"
                );
                release_receipt(&workers, &receipt);
            }

            if count > 1 {
                workers[0].set_healthy(false);
                let mut mask = vec![false; count];
                mask[count - 1] = true;
                let (receipt, _, _) = select(&mask, &[]);
                assert_eq!(
                    receipt.worker_index,
                    count - 1,
                    "{case}: healthy candidate positions"
                );
                assert_eq!(
                    receipt.new_prefill_tokens, 1,
                    "{case}: healthy candidate positions"
                );
                release_receipt(&workers, &receipt);
            }
        }
    }

    #[test]
    fn slot_manager_moves_colocated_and_separated_load() {
        let slots = InMemorySlotManager::new();
        let prefill = target("p", 1);
        let decode = target("d", 2);
        slots.begin_prefill(&prefill, 90);
        assert_eq!(
            slots.sample(&prefill),
            LoadSample {
                active_prefill_tokens: 90,
                active_requests: 1
            }
        );
        slots.begin_decode(&prefill, &prefill, 90);
        assert_eq!(slots.sample(&prefill).active_prefill_tokens, 0);
        assert_eq!(slots.sample(&prefill).active_requests, 1);
        slots.free(&prefill);
        assert_eq!(slots.sample(&prefill).active_requests, 0);

        slots.begin_prefill(&prefill, 30);
        slots.begin_decode(&prefill, &decode, 30);
        assert_eq!(slots.sample(&prefill), LoadSample::default());
        assert_eq!(slots.sample(&decode).active_requests, 1);
        slots.free(&decode);
        slots.free(&decode); // duplicate cleanup saturates
        assert_eq!(slots.sample(&decode).active_requests, 0);
    }

    #[test]
    fn unregister_and_request_cleanup_prune_only_idle_slots() {
        let slots = InMemorySlotManager::new();
        let idle = target("idle", 0);
        slots
            .slots
            .insert(idle.clone(), Arc::new(SlotCounters::default()));
        slots.unregister_target(&idle);
        assert!(!slots.slots.contains_key(&idle));

        let active = target("active", 1);
        slots.begin_prefill(&active, 32);
        slots.unregister_target(&active);
        assert_eq!(slots.sample(&active).active_requests, 1);
        assert_eq!(slots.sample(&active).active_prefill_tokens, 32);

        slots.begin_decode(&active, &active, 32);
        slots.free(&active);
        assert!(!slots.slots.contains_key(&active));
    }

    #[test]
    fn prefill_reports_replace_only_the_live_requests_charge() {
        let slots = Arc::new(InMemorySlotManager::new());
        let t = target("progress", 0);
        slots.begin_prefill(&t, 7); // A different request on the same worker.
        slots.begin_prefill(&t, 100);
        let slot = KvRequestSlot::new(slots.clone(), t.clone(), 100, None);
        let tokens = || slots.sample(&t).active_prefill_tokens;

        slot.apply_prefill_progress(30);
        assert_eq!(tokens(), 37);
        slot.begin_decode();
        assert_eq!(tokens(), 7);
        // A later report can put work back. Repeated output must not clear it.
        slot.apply_prefill_progress(80);
        slot.begin_decode();
        assert_eq!(tokens(), 87);
        slot.release();
        slot.apply_prefill_progress(300);
        slot.release();
        assert_eq!(tokens(), 7);
        assert_eq!(slots.sample(&t).active_requests, 1);
    }

    #[test]
    fn cancel_waits_for_a_report_in_the_ledger() {
        let slots = Arc::new(InMemorySlotManager::new());
        let t = target("race", 0);
        slots.begin_prefill(&t, 100);
        let slot = KvRequestSlot::new(slots.clone(), t.clone(), 100, None);

        // Hold the target so the report cannot finish updating its charge.
        let entry = slots.slots.get_mut(&t).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| slot.apply_prefill_progress(300));
            let deadline = Instant::now() + Duration::from_secs(5);
            while slot.state.try_lock().is_some() {
                if Instant::now() >= deadline {
                    drop(entry);
                    panic!("the report did not lock the slot");
                }
                std::thread::yield_now();
            }
            scope.spawn(|| slot.release());
            drop(entry);
        });
        assert_eq!(slots.sample(&t), LoadSample::default());
    }

    #[test]
    fn two_segment_credit_uses_device_and_one_continuation() {
        let t = target("w", 0);
        let matches = vec![
            tier_match(&t, StorageTier::Device, &[(0, 5)]),
            tier_match(&t, StorageTier::HostPinned, &[(5, 9)]),
            tier_match(&t, StorageTier::Disk, &[(5, 10)]),
        ];
        let candidate = CandidateView {
            target: &t,
            matches: &matches,
            load: LoadSample {
                active_prefill_tokens: 7,
                active_requests: 3,
            },
            prefill_tokens: None,
            input_tokens: 160,
        };
        let params = CostParams {
            block_size: 16,
            transfer_credits: TransferCredits {
                host_pinned: 0.5,
                ..TransferCredits::default()
            },
            ..CostParams::default()
        };
        // 5 device blocks + 4 * .5 host blocks = 112 credited tokens.
        assert_eq!(
            cost_components(&candidate, &params),
            CostComponents {
                ptoken: 55,
                batchsize: 3
            }
        );
        assert_eq!(
            prefix_estimate(&candidate, &params).predicted_cached_tokens,
            160
        );
    }

    #[test]
    fn disconnected_external_segment_is_not_credited() {
        let t = target("w", 0);
        let matches = vec![
            tier_match(&t, StorageTier::Device, &[(0, 3)]),
            tier_match(&t, StorageTier::HostPinned, &[(4, 10)]),
        ];
        let candidate = CandidateView {
            target: &t,
            matches: &matches,
            load: LoadSample::default(),
            prefill_tokens: None,
            input_tokens: 160,
        };
        assert_eq!(
            prefix_estimate(&candidate, &CostParams::default()).predicted_cached_tokens,
            48
        );
        assert_eq!(
            cost_components(&candidate, &CostParams::default()).ptoken,
            112
        );
    }

    #[test]
    fn none_token_ids_reduce_ptoken_to_backlog() {
        let t = target("w", 0);
        let candidate = CandidateView {
            target: &t,
            matches: &[],
            load: LoadSample {
                active_prefill_tokens: 42,
                active_requests: 2,
            },
            prefill_tokens: None,
            input_tokens: 0,
        };
        assert_eq!(
            cost_components(&candidate, &CostParams::default()).ptoken,
            42
        );
    }

    #[test]
    fn gpu_credit_reserves_the_engine_last_token_block() {
        let t = target("w", 0);
        let params = CostParams::default();
        for (tokens, cached, new_prefill) in [
            (0, 0, 0),
            (16, 0, 16),
            (17, 16, 1),
            (32, 16, 16),
            (48, 32, 16),
            (49, 48, 1),
        ] {
            let hits = [tier_match(&t, StorageTier::Device, &[(0, 10)])];
            let candidate = CandidateView {
                target: &t,
                matches: &hits,
                load: LoadSample::default(),
                prefill_tokens: None,
                input_tokens: tokens,
            };
            assert_eq!(
                prefix_estimate(&candidate, &params).credited_tokens,
                cached as f64,
                "tokens={tokens}"
            );
            assert_eq!(
                request_prefill_tokens(&candidate, &params),
                new_prefill,
                "tokens={tokens}"
            );
        }
    }

    #[test]
    fn external_credit_cannot_remove_last_token_work() {
        let t = target("w", 0);
        let params = CostParams {
            transfer_credits: TransferCredits {
                external: 1.0,
                ..TransferCredits::default()
            },
            ..CostParams::default()
        };
        let hits = [tier_match(&t, StorageTier::External, &[(0, 3)])];
        let candidate = CandidateView {
            target: &t,
            matches: &hits,
            load: LoadSample::default(),
            prefill_tokens: None,
            input_tokens: 48,
        };
        assert_eq!(request_prefill_tokens(&candidate, &params), 1);
    }

    #[test]
    fn mixed_zero_cost_candidates_still_choose_the_idle_worker() {
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = ["http://decode", "http://idle", "http://prefill"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let slots = policy.slot_manager().unwrap();
        let decode = policy.target_for_worker(workers[0].as_ref());
        slots.begin_prefill(&decode, 8);
        slots.begin_decode(&decode, &decode, 8);
        assert_eq!(
            policy.select_worker_with_token_ids(&workers[..2], None),
            Some(1)
        );
        let prefill = policy.target_for_worker(workers[2].as_ref());
        slots.begin_prefill(&prefill, 8);
        let receipt = policy
            .select_worker_with_receipt(&workers, None, None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 1);
        assert_eq!(receipt.decision.cost, 0.0);
        assert_eq!(receipt.decision.components.batchsize, 0);
        assert!(receipt.slot.is_some());
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn cached_and_empty_prompts_prefer_idle_worker_over_one_hundred_active_requests() {
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = ["http://busy", "http://idle"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let ids: Vec<u32> = (0..32).collect();
        for worker in &workers {
            let target = policy.target_for_worker(worker.as_ref());
            let binding = register_full(&policy, worker.url(), target, "model", 16);
            warm_full(&binding, 0, &ids);
        }
        for _ in 0..100 {
            workers[0].increment_load();
        }
        for (tokens, expected_prefill) in [(&ids[..0], 0), (&ids[..], 16)] {
            let receipt = policy
                .select_worker_with_receipt(&workers, Some(tokens), None, None, None, &[])
                .unwrap();
            assert_eq!(receipt.worker_index, 1);
            assert_eq!(receipt.new_prefill_tokens, expected_prefill);
            assert_eq!(receipt.decision.components.batchsize, 0);
            release_receipt(&workers, &receipt);
        }
    }

    #[test]
    fn scorer_counts_incoming_request_in_batchsize() {
        let t = target("w", 0);
        let candidate = CandidateView {
            target: &t,
            matches: &[],
            load: LoadSample {
                active_prefill_tokens: 5,
                active_requests: 2,
            },
            prefill_tokens: None,
            input_tokens: 10,
        };
        let mut costs = [3.0];
        MultiplicativeScorer
            .score(&[candidate], &CostParams::default(), &mut costs)
            .unwrap();
        assert_eq!(costs, [48.0]);
    }

    #[test]
    fn idle_cold_worker_is_charged_for_candidate_prefill() {
        let hot = target("hot", 0);
        let cold = target("cold", 0);
        let matches = [tier_match(&hot, StorageTier::Device, &[(0, 2468)])];
        let candidates = [
            CandidateView {
                target: &hot,
                matches: &matches,
                load: LoadSample {
                    active_requests: 1,
                    ..LoadSample::default()
                },
                prefill_tokens: None,
                input_tokens: 40_000,
            },
            CandidateView {
                target: &cold,
                matches: &[],
                load: LoadSample::default(),
                prefill_tokens: None,
                input_tokens: 40_000,
            },
        ];
        let mut costs = [0.0; 2];
        MultiplicativeScorer
            .score(&candidates, &CostParams::default(), &mut costs)
            .unwrap();
        assert_eq!(costs, [1024.0, 40_000.0]);
        assert_eq!(TemperaturePicker::new(0.0).pick(&costs), Some(0));
    }

    #[test]
    fn active_batch_size_preserves_saturation() {
        let t = target("w", 0);
        let candidate = CandidateView {
            target: &t,
            matches: &[],
            load: LoadSample {
                active_requests: usize::MAX,
                ..LoadSample::default()
            },
            prefill_tokens: None,
            input_tokens: 1,
        };
        assert_eq!(
            cost_components(&candidate, &CostParams::default()).batchsize,
            usize::MAX
        );
        let mut costs = [0.0];
        MultiplicativeScorer
            .score(&[candidate], &CostParams::default(), &mut costs)
            .unwrap();
        assert!(costs[0] > 0.0);
    }

    #[test]
    fn program_recommendation_uses_prepared_ids_without_reserving_the_worker() {
        let policy = KvAwarePolicy::default();
        let warm = register_full(&policy, "grpc://warm", target("grpc://warm", 0), "model", 2);
        policy.register_target("grpc://cold", target("grpc://cold", 0));
        let ids = [1_u32, 2, 3, 4, 5, 6];
        warm_full(&warm, 0, &ids[..4]);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("grpc://cold".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("grpc://warm".into(), WorkerType::Regular)),
        ];
        workers[1].increment_load();
        let reported = |prompt: &[u32], running: &[usize]| {
            let input = QualifiedKvInput {
                tokens: KvRequestTokens::Shared(Some(prompt)),
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            };
            policy.recommend_program(&workers, input, None, None, running)
        };
        let recommend = |prompt: &[u32]| reported(prompt, &[0, 0]);
        assert_eq!(reported(&ids, &[0, 20]), Some(0));
        assert_eq!(reported(&ids[2..], &[20, 1]), Some(1));
        assert_eq!(recommend(&ids), Some(1));
        let miss = &ids[2..];
        assert_eq!(recommend(miss), Some(0));
        assert_eq!(workers[0].load(), 0);
        assert_eq!(workers[1].load(), 1);

        // With no reusable prefix, prefill work only breaks request-count ties.
        let slots = policy.slot_manager().unwrap();
        slots.begin_prefill(&policy.target_for_worker(workers[0].as_ref()), 1000);
        assert_eq!(recommend(miss), Some(1));
        workers[1].increment_load();
        assert_eq!(recommend(miss), Some(0));
        // A single matched final block must still be recomputed for logits.
        assert_eq!(recommend(&ids[..2]), Some(0));
    }

    #[test]
    fn cache_hit_offsets_load_until_cold_prefill_becomes_cheaper() {
        let policy = KvAwarePolicy::default();
        let warm = register_full(&policy, "http://warm", target("http://warm", 0), "model", 2);
        policy.register_target("http://cold", target("http://cold", 0));
        let ids = [1_u32, 2, 3, 4, 5, 6];
        warm_full(&warm, 0, &ids[..4]);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://warm".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://cold".into(), WorkerType::Regular)),
        ];
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.new_prefill_tokens, 2);
        assert_eq!(receipt.decision.cost, 2.0);
        assert_eq!(receipt.decision.components.batchsize, 0);
        release_receipt(&workers, &receipt);

        workers[0].increment_load();
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.decision.cost, 4.0);
        assert_eq!(receipt.decision.components.batchsize, 1);
        release_receipt(&workers, &receipt);

        workers[0].increment_load();
        workers[0].increment_load();
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 1);
        assert_eq!(receipt.decision.cost, 6.0);
        assert_eq!(receipt.decision.components.batchsize, 0);
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn argmin_picker_spreads_exact_ties_and_keeps_the_ranking() {
        let picker = TemperaturePicker::new(0.0);
        let mut seen = [false; 3];
        for _ in 0..64 {
            let index = picker.pick(&[5.0, 2.0, 2.0]).unwrap();
            assert_ne!(index, 0, "a dearer candidate must never win a tie");
            seen[index] = true;
        }
        assert_eq!(seen, [false, true, true]);
        assert_eq!(picker.pick(&[]), None);
    }

    #[test]
    fn zero_cost_ties_spread_across_equivalent_workers() {
        let policy = KvAwarePolicy::default();
        let components = [
            CostComponents {
                ptoken: 8,
                batchsize: 1,
            },
            CostComponents {
                ptoken: 8,
                batchsize: 1,
            },
            CostComponents {
                ptoken: 8,
                batchsize: 2,
            },
        ];
        let mut seen = [false; 3];
        for _ in 0..64 {
            let index = policy
                .pick_among(true, &[0.0, 0.0, 0.0], &components)
                .unwrap();
            assert_ne!(index, 2, "a busier worker must not win a full tie");
            seen[index] = true;
        }
        assert_eq!(seen, [true, true, false]);
    }

    #[test]
    fn missing_token_ids_fall_back_to_live_worker_load() {
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://busy".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://idle".into(), WorkerType::Regular)),
        ];
        workers[0].increment_load();
        workers[0].increment_load();
        workers[1].increment_load();

        assert_eq!(policy.select_worker_with_token_ids(&workers, None), Some(1));
    }

    #[test]
    fn batches_match_each_prompt_from_the_root_and_sum_remaining_work() {
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://warm".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://cold".into(), WorkerType::Regular)),
        ];
        let warm = register_full(&policy, workers[0].url(), target("warm", 0), "model", 2);
        policy.register_target(workers[1].url(), target("cold", 0));
        let prompts: Arc<[Vec<u32>]> =
            Arc::from(vec![vec![1, 2, 3, 4, 5, 6], vec![11, 12, 13, 14, 15, 16]]);
        for (sequence, ids) in prompts.iter().enumerate() {
            warm_full(&warm, sequence as u64, &ids[..4]);
        }
        let inputs = WorkerTokenInputs::from([
            (workers[0].base_url().into(), prompts.clone()),
            (workers[1].base_url().into(), prompts),
        ]);
        let (receipt, prediction, _) = select_with_kv_observation(
            &policy,
            &workers,
            QualifiedKvInput {
                tokens: KvRequestTokens::PerWorker(&inputs),
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.new_prefill_tokens, 4);
        assert_eq!(
            prediction
                .as_ref()
                .and_then(KvRoutePrediction::cached_tokens),
            None
        );
        release_receipt(&workers, &receipt);
        let (receipt, prediction, _) = select_with_kv_observation(
            &policy,
            &workers,
            QualifiedKvInput {
                tokens: KvRequestTokens::PerWorker(&inputs),
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            None,
            Some("salt"),
            None,
            &[],
        )
        .unwrap();
        assert_eq!(receipt.new_prefill_tokens, 12);
        assert_eq!(
            prediction
                .as_ref()
                .and_then(KvRoutePrediction::cached_tokens),
            None
        );
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn lora_name_is_seeded_into_request_block_hashes() {
        let policy = KvAwarePolicy::default();
        let base = register_full(&policy, "http://base", target("http://base", 0), "model", 2);
        let lora = target("http://lora", 0);
        let adapter = ("adapter", "/adapters/adapter");
        let binding = Arc::new(full_binding_with_adapter(
            lora.clone(),
            2,
            adapter.0,
            adapter.1,
        ));
        binding.begin_empty(0);
        policy.register_target_with_cache_identity(
            "http://lora",
            lora,
            CacheKey {
                model: Arc::from("model"),
                block_size: 2,
            },
            binding.clone(),
        );
        let ids = [1_u32, 2, 3, 4];
        warm_full(&base, 0, &ids);
        binding
            .apply_batch(
                0,
                &event_batch(vec![KVEvent::BlockStored(full_store(
                    &ids,
                    2,
                    Some(adapter),
                ))]),
            )
            .unwrap();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://base".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://lora".into(), WorkerType::Regular)),
        ];
        for worker in &workers {
            worker.increment_load();
        }

        assert_eq!(
            policy
                .select_worker_with_receipt(&workers, Some(&ids), Some("adapter"), None, None, &[])
                .map(|receipt| receipt.worker_index),
            Some(1)
        );
    }

    #[test]
    fn decode_credit_requires_every_candidate_to_be_eligible() {
        for (cacheable, salt, models, expected) in [
            (true, None, vec![true, true], true),
            (true, Some(""), vec![true], true),
            (false, None, vec![true], false),
            (true, Some("tenant"), vec![true], false),
            (true, None, vec![true, false], false),
            (true, None, vec![], false),
        ] {
            assert_eq!(
                KvAwarePolicy::all_candidates_priceable(cacheable, salt, models),
                expected
            );
        }
    }

    #[test]
    fn cache_salt_disables_incompatible_placement_credit() {
        for (salt, verified, expected) in [
            (None, true, None),
            (Some(""), true, None),
            (None, false, Some("unverified_model")),
            (Some("tenant-salt"), true, Some("cache_salt")),
            (Some("tenant-salt"), false, Some("cache_salt")),
        ] {
            assert_eq!(KvAwarePolicy::credit_fallback(salt, verified), expected);
        }
        let policy = KvAwarePolicy::default();
        let cached = register_full(
            &policy,
            "http://cached",
            target("http://cached", 0),
            "model",
            2,
        );
        policy.register_target("http://uncached", target("http://uncached", 0));
        let ids = [1_u32, 2, 3, 4];
        warm_full(&cached, 0, &ids);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://cached".into(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://uncached".into(),
                WorkerType::Regular,
            )),
        ];
        workers[0].increment_load();
        workers[0].increment_load();
        workers[1].increment_load();

        assert_eq!(
            policy
                .select_worker_with_receipt(
                    &workers,
                    Some(&ids),
                    None,
                    Some("tenant-salt"),
                    None,
                    &[]
                )
                .map(|receipt| receipt.worker_index),
            Some(1)
        );
        assert_eq!(
            policy
                .select_worker_with_receipt(
                    std::slice::from_ref(&workers[0]),
                    Some(&ids),
                    None,
                    Some("tenant-salt"),
                    None,
                    &[],
                )
                .unwrap()
                .new_prefill_tokens,
            ids.len() as u64
        );
    }

    #[test]
    fn scoring_preserves_cache_groups_and_candidate_order() {
        #[derive(Debug)]
        struct GroupOrder;
        impl Scorer for GroupOrder {
            fn score(
                &self,
                candidates: &[CandidateView<'_>],
                params: &CostParams,
                costs: &mut [f64],
            ) -> Result<(), SelectionError> {
                assert_eq!(candidates.len(), costs.len());
                for (position, cost) in costs.iter_mut().enumerate() {
                    *cost = f64::from(params.block_size) + position as f64;
                }
                Ok(())
            }
        }

        let policy = KvAwarePolicy {
            scorers: vec![Arc::new(GroupOrder)],
            ..Default::default()
        };
        let workers = decode_pool(&["http://a", "http://b", "http://c", "http://d"]);
        let register = |i: usize, model, size| {
            let url = workers[i].url();
            register_full(&policy, url, target(url, 0), model, size);
        };
        let costs = || {
            let plan = policy
                .prepare_selection(
                    &workers,
                    history_input(KvRequestTokens::Shared(Some(&[9; 33]))),
                    &SelectionIdentity::default(),
                    true,
                    true,
                    false,
                )
                .unwrap();
            let candidates = policy.candidate_views(&workers, &plan);
            policy.score_candidates(&plan, &candidates).unwrap().0
        };
        for i in 0..workers.len() {
            register(i, "model", 16);
        }
        assert_eq!(costs(), [16., 17., 18., 19.]);
        register(1, "other", 16);
        register(3, "model", 8);
        assert_eq!(costs(), [16., 16., 17., 8.]);
    }

    #[test]
    fn selection_queries_each_cache_identity_with_its_own_provider() {
        let policy = KvAwarePolicy::default();
        let first = target("first-instance", 0);
        let first_binding = register_full(&policy, "http://first", first.clone(), "model-a", 2);
        register_full(
            &policy,
            "http://second",
            target("second-instance", 0),
            "model-b",
            4,
        );
        let ids = [1_u32, 2, 3, 4];
        warm_full(&first_binding, 0, &ids);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://first".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new(
                "http://second".into(),
                WorkerType::Regular,
            )),
        ];
        for worker in &workers {
            worker.increment_load();
        }

        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.decision.target, first);
        assert_eq!(receipt.new_prefill_tokens, 2);
    }

    #[test]
    fn idle_pool_prefers_deep_hit() {
        let policy = KvAwarePolicy::default();
        let first = register_full(&policy, "http://w1", target("http://w1", 0), "model", 2);
        policy.register_target("http://w2", target("http://w2", 0));
        let ids = [1_u32, 2, 3, 4];
        warm_full(&first, 0, &ids);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://w1".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://w2".into(), WorkerType::Regular)),
        ];
        assert_eq!(
            policy.select_worker_with_token_ids(&workers, Some(&ids)),
            Some(0)
        );
    }
    #[test]
    fn stateless_policy_has_no_kv_capability() {
        assert!(kv_aware_ops(&RoundRobinPolicy::new()).is_none());
    }

    #[test]
    fn optional_qualification_does_not_invoke_an_ordinary_only_implementer() {
        struct OrdinaryOnly {
            selections: AtomicUsize,
        }

        impl KvAwareOps for OrdinaryOnly {
            fn estimate_prefill_work<'tokens>(
                &self,
                _inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
                _hashes: &mut PromptHashes<'tokens>,
            ) -> Vec<PrefillWorkEstimate> {
                unreachable!("ordinary-only qualification must not enter PD selection")
            }

            fn estimate_decode_work<'tokens>(
                &self,
                _inputs: &[(&dyn Worker, &'tokens [Vec<u32>], bool)],
                _hashes: &mut PromptHashes<'tokens>,
            ) -> Vec<DecodeWorkEstimate> {
                unreachable!("ordinary-only qualification must not enter PD selection")
            }

            fn pick_prefill(&self, _costs: &[f64], _occupancy: &[usize]) -> Option<usize> {
                unreachable!("ordinary-only qualification must not enter PD selection")
            }

            fn pick_decode(&self, _loads: &[usize], _additional: &[u64]) -> Option<usize> {
                unreachable!("ordinary-only qualification must not enter PD selection")
            }

            fn select_decode(
                &self,
                _workers: &[Arc<dyn Worker>],
                _session: Option<&AffinityKey>,
                _lora_name: Option<&str>,
                _cache_salt: Option<&str>,
                _new_context: Option<&HashMap<String, u64>>,
            ) -> Option<StagePick> {
                unreachable!("ordinary-only qualification must not enter PD selection")
            }

            fn session_affinity_enabled(&self) -> bool {
                false
            }

            fn register_worker(
                &self,
                _worker: &dyn Worker,
                _info: Option<&WorkerKvInfo>,
                _matches: Option<Arc<dyn TieredMatchProvider>>,
            ) {
            }

            fn unregister_worker(&self, _worker_url: &str) {}

            fn has_affinity(
                &self,
                _workers: &[Arc<dyn Worker>],
                _lora_name: Option<&str>,
                _cache_salt: Option<&str>,
                _affinity_key: &AffinityKey,
            ) -> bool {
                false
            }

            fn select_worker_with_inputs(
                &self,
                _workers: &[Arc<dyn Worker>],
                _tokens: KvRequestTokens<'_>,
                _lora_name: Option<&str>,
                _cache_salt: Option<&str>,
                _affinity_key: Option<&AffinityKey>,
                _excluded_workers: &[String],
            ) -> Option<KvSelectionReceipt> {
                self.selections.fetch_add(1, Ordering::Relaxed);
                None
            }
        }

        let ordinary = OrdinaryOnly {
            selections: AtomicUsize::new(0),
        };
        let ops: &dyn KvAwareOps = &ordinary;
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://ordinary".into(),
            WorkerType::Regular,
        ))];
        let denied = [false];
        for eligibility in [None, Some(denied.as_slice())] {
            assert!(ops
                .select_worker_with_qualified_inputs(
                    &workers,
                    QualifiedKvInput {
                        tokens: KvRequestTokens::Shared(Some(&[1, 2])),
                        eligibility,
                        allow_transfer_plan: true,
                        cache_read_fallback: None,
                    },
                    None,
                    None,
                    None,
                    &[],
                )
                .is_none());
        }
        assert_eq!(ordinary.selections.load(Ordering::Relaxed), 1);
        assert_eq!(workers[0].load(), 0);
    }

    fn registered_worker_pair(policy: &KvAwarePolicy) -> Vec<Arc<dyn Worker>> {
        let workers: Vec<Arc<dyn Worker>> = ["http://a", "http://b"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        policy.register_target("http://a", target("instance-a", 0));
        policy.register_target("http://b", target("instance-b", 0));
        workers
    }

    fn affinity_key(session: &str) -> AffinityKey {
        affinity_from_request(
            None,
            Some(&serde_json::json!({"session_id": session})),
            "default",
        )
        .unwrap()
    }

    #[derive(Debug)]
    struct FirstPicker;

    impl Picker for FirstPicker {
        fn pick(&self, costs: &[f64]) -> Option<usize> {
            (!costs.is_empty()).then_some(0)
        }
    }

    #[test]
    fn regular_policy_decisions_count_each_successful_selection_once() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let workers = &workers[..1];
        let registry = crate::core::WorkerRegistry::new();
        registry.register(workers[0].clone());

        assert_eq!(policy.select_worker(workers, None), Some(0));
        let receipt = policy
            .select_worker_with_receipt(workers, None, None, None, None, &[])
            .unwrap();
        release_receipt(workers, &receipt);
        workers[0].set_healthy(false);
        assert!(policy.select_worker(workers, None).is_none());
        assert!(policy
            .select_worker_with_receipt(workers, None, None, None, None, &[])
            .is_none());

        let rendered = handle.render();
        let decisions: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("vllm_router_policy_decisions_total{"))
            .collect();
        assert_eq!(
            decisions,
            [r#"vllm_router_policy_decisions_total{policy="kv_aware",worker="0"} 2"#]
        );
    }

    #[test]
    fn affinity_preparation_hint_rejects_stale_and_out_of_scope_bindings() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("session-a");
        assert!(!policy.has_affinity(&workers, None, None, &key));
        let receipt = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &receipt);
        assert!(policy.has_affinity(&workers, None, None, &key));
        assert!(!policy.has_affinity(&workers, Some("adapter"), None, &key));
        assert!(!policy.has_affinity(&workers, None, Some("salt"), &key));
        assert!(!policy.has_affinity(&[], None, None, &key));
        let worker = &workers[receipt.worker_index];
        worker.set_healthy(false);
        assert!(!policy.has_affinity(&workers, None, None, &key));
        worker.set_healthy(true);
        let record = policy.affinity.get(&key.scoped_digest(None, None)).unwrap();
        record.state.lock().idle_deadline = Some(Instant::now());
        assert!(!policy.has_affinity(&workers, None, None, &key));
        record.state.lock().idle_deadline = None;
        policy.register_target(worker.url(), record.target.clone());
        assert!(!policy.has_affinity(&workers, None, None, &key));
    }

    #[test]
    fn untokenized_binding_never_credits_prefill() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("tools-session");

        // First turn has no exact tokens: it binds, but with no credit.
        let first = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(first.new_prefill_tokens, 0);
        release_receipt(&workers, &first);

        // Later turns reuse the worker, still without any prefill reduction.
        workers[first.worker_index].increment_load();
        let second = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(second.worker_index, first.worker_index);
        assert_eq!(second.new_prefill_tokens, 0);
        release_receipt(&workers, &second);

        // Identity isolation: a LoRA or salt changes the binding scope.
        let adapter = policy
            .select_worker_with_receipt(&workers, None, Some("adapter"), None, Some(&key), &[])
            .unwrap();
        assert!(policy
            .affinity
            .get(&key.scoped_digest(Some("adapter"), None))
            .is_some());
        release_receipt(&workers, &adapter);
        workers[first.worker_index].decrement_load();

        // With exact tokens but no verified cache, the same binding must still
        // charge the full input: affinity picks the worker, never the credit.
        let prompt: Vec<u32> = (0..64).collect();
        let tokenized = policy
            .select_worker_with_receipt(&workers, Some(&prompt), None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(tokenized.worker_index, first.worker_index);
        assert_eq!(tokenized.new_prefill_tokens, prompt.len() as u64);
        release_receipt(&workers, &tokenized);
    }

    #[test]
    fn affinity_keeps_failover_binding_when_old_worker_recovers() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("failover-session");
        let prompt: Vec<u32> = (0..64).collect();

        let first = policy
            .select_worker_with_receipt(&workers, Some(&prompt), None, None, Some(&key), &[])
            .unwrap();
        let original = first.worker_index;
        release_receipt(&workers, &first);
        workers[original].set_healthy(false);

        let failover = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_ne!(failover.worker_index, original);
        let rebound = failover.worker_index;
        release_receipt(&workers, &failover);
        workers[original].set_healthy(true);

        let recovered = policy
            .select_worker_with_receipt(&workers, Some(&prompt), None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(recovered.worker_index, rebound);
        assert_eq!(recovered.new_prefill_tokens, prompt.len() as u64);
        release_receipt(&workers, &recovered);
    }

    #[test]
    fn sticky_hit_preserves_the_selection_reason_on_a_verified_miss() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        register_full(&policy, workers[0].url(), target("cold", 0), "m", 16);
        let warm = register_full(&policy, workers[1].url(), target("warm", 0), "m", 16);
        let prompt = [7; 33];
        warm_full(&warm, 0, &prompt[..32]);
        let key = affinity_key("cold");
        let first = policy
            .select_worker_with_receipt(&workers[..1], None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &first);
        let (receipt, _, trace) = select_with_kv_observation(
            &policy,
            &workers,
            QualifiedKvInput {
                tokens: KvRequestTokens::Shared(Some(&prompt)),
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            None,
            None,
            Some(&key),
            &[],
        )
        .unwrap();
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(trace.receipt.credited_tokens, Some(0));
        assert_eq!(trace.receipt.outcome, KvDecisionOutcome::StickyHit);
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn affinity_reuses_recorded_worker_across_requests() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("session-a");

        let first = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        // Another in-flight request shares the binding; releasing both must
        // leave it available for the next request.
        let concurrent = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(concurrent.worker_index, first.worker_index);
        release_receipt(&workers, &concurrent);
        release_receipt(&workers, &first);
        // Ordinary load changes must not migrate a valid binding.
        workers[first.worker_index].increment_load();
        workers[first.worker_index].increment_load();

        let second = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(second.worker_index, first.worker_index);
        release_receipt(&workers, &second);

        // A different key selects by fresh load instead.
        let other = policy
            .select_worker_with_receipt(
                &workers,
                None,
                None,
                None,
                Some(&affinity_key("session-b")),
                &[],
            )
            .unwrap();
        assert_ne!(other.worker_index, first.worker_index);
        release_receipt(&workers, &other);

        // Requests without a key keep the original selection behavior.
        let unkeyed = policy
            .select_worker_with_receipt(&workers, None, None, None, None, &[])
            .unwrap();
        assert_eq!(unkeyed.worker_index, other.worker_index);
        release_receipt(&workers, &unkeyed);
    }

    #[test]
    fn affinity_scope_separates_lora_and_salt_bindings() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("session-a");

        let plain = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &plain);
        workers[plain.worker_index].increment_load();

        // Same session under a different LoRA/salt scope is a fresh binding
        // and picks by load, not by the plain-scope record.
        let salted = policy
            .select_worker_with_receipt(&workers, None, None, Some("tenant"), Some(&key), &[])
            .unwrap();
        assert_ne!(salted.worker_index, plain.worker_index);
        release_receipt(&workers, &salted);
        let lora = policy
            .select_worker_with_receipt(&workers, None, Some("adapter"), None, Some(&key), &[])
            .unwrap();
        assert_ne!(lora.worker_index, plain.worker_index);
    }

    #[test]
    fn affinity_rebinds_on_unregistration_and_reregistration() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let targets = [target("instance-a", 0), target("instance-b", 0)];
        let urls = ["http://a", "http://b"];
        let key = affinity_key("session-a");

        // The idle pair is an exact tie, so the first placement may bind
        // either worker; keep the rest of the test relative to that choice.
        let bound = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        let first = bound.worker_index;
        let second = 1 - first;
        assert_eq!(bound.decision.target, targets[first]);
        release_receipt(&workers, &bound);

        // Removal invalidates the binding; under load the next request rebinds.
        workers[first].increment_load();
        policy.unregister_target(urls[first]);
        policy.register_target(urls[first], targets[first].clone());
        let rebound = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(rebound.decision.target, targets[second]);
        release_receipt(&workers, &rebound);

        // Re-registering the same target bumps its registration generation,
        // so the stale record rebinds through fresh selection.
        workers[second].increment_load();
        workers[second].increment_load();
        policy.register_target(urls[second], targets[second].clone());
        let fresh = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(fresh.decision.target, targets[first]);
    }

    #[test]
    fn affinity_retry_exclusion_keeps_binding() {
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("session-a");

        let first = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &first);

        let excluded: Vec<String> = vec![workers[first.worker_index].url().to_string()];
        let retry = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &excluded)
            .unwrap();
        assert_ne!(retry.worker_index, first.worker_index);
        release_receipt(&workers, &retry);

        let third = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(third.worker_index, first.worker_index);
        release_receipt(&workers, &third);
    }

    #[test]
    fn affinity_key_ignores_program_scheduling_constraints() {
        let body = serde_json::json!({
            "agent_hint": {"session_id": "hint-session", "blocks_parent": true}
        });
        let key = affinity_from_request(None, Some(&body), "model").unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("agent_hint", "hint-session")
        );
    }

    #[test]
    fn affinity_never_binds_unregistered_targets() {
        let table = Arc::new(KvAffinityTable::new());
        let policy = KvAwarePolicy::default().with_shared_affinity(table.clone());
        let workers: Vec<Arc<dyn Worker>> = ["http://a", "http://b"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let key = affinity_key("session-a");

        let first = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &first);

        assert!(table.get(&key.scoped_digest(None, None)).is_none());
    }

    #[test]
    fn affinity_releases_reference_without_slot_manager() {
        let policy = KvAwarePolicy {
            slot_manager: None,
            ..KvAwarePolicy::default()
        };
        let table = policy.affinity.clone();
        let workers = registered_worker_pair(&policy);
        let key = affinity_key("session-a");

        let first = policy
            .select_worker_with_receipt(&workers, None, None, None, Some(&key), &[])
            .unwrap();
        release_receipt(&workers, &first);

        let record = table
            .get(&key.scoped_digest(None, None))
            .expect("registered target binds");
        assert_eq!(record.state.lock().in_flight, 0);
    }

    fn header_map(name: &str, value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
        headers
    }

    #[test]
    fn affinity_key_follows_program_identity_precedence() {
        let canonical = serde_json::json!({
            "vllm_xargs": {"agentic_context": {"program_id": "task-a:researcher"}},
            "session_id": "ignored"
        });
        let key = affinity_from_request(None, Some(&canonical), "model").unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("agentic_context", "task-a:researcher")
        );

        let agent_hint = serde_json::json!({
            "agent_hint": {"session_id": "hint-session"}
        });
        let key = affinity_from_request(
            Some(&header_map("x-session-id", "header-session")),
            Some(&agent_hint),
            "model",
        )
        .unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("agent_hint", "hint-session")
        );

        let mut claude = header_map("x-claude-code-session-id", "claude-session");
        claude.insert("x-claude-code-agent-id", "researcher".parse().unwrap());
        let key = affinity_from_request(Some(&claude), None, "model").unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("framework_header", "claude-session:researcher")
        );

        let mut codex = header_map("session-id", "codex-session");
        codex.insert("thread-id", "worker".parse().unwrap());
        let key = affinity_from_request(Some(&codex), None, "model").unwrap();
        assert_eq!(key.identity, "codex-session:worker");

        let mut dsh = header_map("x-deepseek-harness-session-id", "dsh-session");
        dsh.insert("x-deepseek-harness-user-id", "anon-user".parse().unwrap());
        let key = affinity_from_request(Some(&dsh), None, "model").unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("framework_header", "dsh-session:lead")
        );

        let body = serde_json::json!({"session_id": "body-session"});
        let key = affinity_from_request(
            Some(&header_map("x-session-id", "generic-session")),
            Some(&body),
            "model",
        )
        .unwrap();
        assert_eq!(key.identity, "generic-session:lead");

        let key = affinity_from_request(None, Some(&body), "model").unwrap();
        assert_eq!(
            (key.source, key.identity.as_str()),
            ("body_session", "body-session")
        );
        let params = serde_json::json!({"session_params": {"session_id": "params-session"}});
        let key = affinity_from_request(None, Some(&params), "model").unwrap();
        assert_eq!(key.identity, "params-session");
    }

    #[test]
    fn affinity_key_rejects_unstable_and_malformed_identities() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "request-1".parse().unwrap());
        headers.insert("x-trace-id", "trace-1".parse().unwrap());
        assert!(affinity_from_request(Some(&headers), None, "model").is_none());

        let user_scoped = serde_json::json!({"user": "user-a", "user_id": "user-a"});
        assert!(affinity_from_request(None, Some(&user_scoped), "model").is_none());

        let malformed_hint = serde_json::json!({"agent_hint": {"session_id": []}});
        assert!(affinity_from_request(None, Some(&malformed_hint), "model").is_none());

        let malformed_context = serde_json::json!({
            "vllm_xargs": {"agentic_context": {"task_id": [], "agent_id": "worker"}}
        });
        assert!(affinity_from_request(None, Some(&malformed_context), "model").is_none());
        for params in [serde_json::json!({"session_id": []}), serde_json::json!([])] {
            let body = serde_json::json!({"session_params": params, "session_id": "fallback"});
            assert!(affinity_from_request(None, Some(&body), "model").is_none());
        }
        for params in [serde_json::json!({}), JsonValue::Null] {
            let body = serde_json::json!({"session_params": params, "session_id": "fallback"});
            assert_eq!(
                affinity_from_request(None, Some(&body), "model")
                    .unwrap()
                    .identity,
                "fallback"
            );
        }
    }

    #[test]
    fn affinity_digest_scopes_model_lora_salt_and_identity_kind() {
        let body = serde_json::json!({"session_id": "session-a"});
        let key = affinity_from_request(None, Some(&body), "model-a").unwrap();
        let header_key = affinity_from_request(
            Some(&header_map("x-session-id", "session-a")),
            None,
            "model-a",
        )
        .unwrap();
        assert_ne!(
            key.scoped_digest(None, None),
            header_key.scoped_digest(None, None)
        );

        let other_model = affinity_from_request(None, Some(&body), "model-b").unwrap();
        assert_ne!(
            key.scoped_digest(None, None),
            other_model.scoped_digest(None, None)
        );
        assert_ne!(
            key.scoped_digest(Some("adapter"), None),
            key.scoped_digest(None, None)
        );
        assert_ne!(
            key.scoped_digest(None, Some("salt")),
            key.scoped_digest(None, None)
        );
    }

    fn affinity_digest(index: u64) -> [u8; 32] {
        let mut digest = [0u8; 32];
        digest[..8].copy_from_slice(&index.to_le_bytes());
        digest
    }

    fn small_affinity_table() -> KvAffinityTable {
        KvAffinityTable {
            records: Mutex::new(LruCache::new(NonZeroUsize::new(2).unwrap())),
            ..KvAffinityTable::new()
        }
    }

    #[test]
    fn affinity_table_evicts_lru_idle_at_capacity() {
        let table = small_affinity_table();
        let target = target("worker", 0);
        for index in 0..2 {
            table
                .bind(affinity_digest(index), target.clone(), 1)
                .unwrap()
                .release_ref();
        }
        table.acquire(&affinity_digest(0)).unwrap().release_ref();
        assert!(table.bind(affinity_digest(2), target, 1).is_some());
        assert_eq!(table.len(), 2);
        assert!(table.get(&affinity_digest(0)).is_some());
        assert!(table.get(&affinity_digest(1)).is_none());
    }

    #[test]
    fn affinity_table_bypasses_when_all_records_are_in_flight() {
        let table = small_affinity_table();
        let target = target("worker", 0);
        let old = table.bind(affinity_digest(0), target.clone(), 1).unwrap();
        table.bind(affinity_digest(1), target.clone(), 1).unwrap();
        assert!(table.bind(affinity_digest(2), target.clone(), 1).is_none());

        // Replacing an active key preserves capacity and owns its own references.
        let replacement = table.bind(affinity_digest(0), target.clone(), 2).unwrap();
        old.release_ref();
        assert_eq!(replacement.state.lock().in_flight, 1);
        assert_eq!(table.get(&affinity_digest(0)).unwrap().generation, 2);
        assert_eq!(table.len(), 2);
        replacement.release_ref();
        assert!(table.bind(affinity_digest(2), target.clone(), 1).is_some());
        table.remove_target(&target);
        assert!(table.is_empty());
    }

    #[test]
    fn affinity_ttl_expires_after_last_in_flight_reference_is_released() {
        let ttl = Duration::from_secs(60);
        let table = KvAffinityTable::with_ttl(Some(ttl));
        let digest = affinity_digest(7);
        let first = table.bind(digest, target("worker", 0), 1).unwrap();
        first.state.lock().idle_deadline = Some(Instant::now() - ttl);
        let second = table
            .acquire(&digest)
            .expect("in-flight binding stays valid");
        first.release_ref();
        assert!(!second.is_expired(Instant::now() + ttl * 2));

        let before_release = Instant::now();
        second.release_ref();
        let after_release = Instant::now();
        let deadline = second.state.lock().idle_deadline.unwrap();
        // Successive clock reads can be equal. Use the recorded deadline
        // for the strict boundary and independently verify the TTL interval.
        assert!((before_release + ttl..=after_release + ttl).contains(&deadline));
        assert!(!second.is_expired(deadline - Duration::from_nanos(1)));
        assert!(second.is_expired(deadline));
        second.state.lock().idle_deadline = Some(Instant::now() - ttl);
        assert!(table.acquire(&digest).is_none());
    }

    #[test]
    fn affinity_concurrent_release_and_acquire_preserve_binding() {
        let ttl = Duration::from_secs(60);
        let table = KvAffinityTable::with_ttl(Some(ttl));
        let digest = affinity_digest(8);
        let record = table.bind(digest, target("worker", 0), 1).unwrap();
        record.state.lock().idle_deadline = Some(Instant::now() - ttl);
        let ready = std::sync::Barrier::new(2);
        let acquired = std::thread::scope(|scope| {
            let acquire = scope.spawn(|| {
                ready.wait();
                table.acquire(&digest).expect("binding must not expire")
            });
            ready.wait();
            record.release_ref();
            acquire.join().unwrap()
        });
        assert!(Arc::ptr_eq(&record, &acquired));
        assert_eq!(record.state.lock().in_flight, 1);
        let released_at = Instant::now();
        acquired.release_ref();
        assert!(record.state.lock().idle_deadline.unwrap() >= released_at + ttl);
    }

    #[test]
    fn placement_memos_keep_distinct_providers_and_reuse_shared_arcs() {
        struct Matches {
            calls: AtomicUsize,
            hits: Vec<TierMatch>,
        }
        impl TieredMatchProvider for Matches {
            fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.hits.clone()
            }
        }
        let policy = KvAwarePolicy::default();
        let workers = registered_worker_pair(&policy);
        let first = Arc::new(Matches {
            calls: AtomicUsize::new(0),
            hits: Vec::new(),
        });
        let second = Arc::new(Matches {
            calls: AtomicUsize::new(0),
            hits: vec![tier_match(
                &target(workers[1].url(), 0),
                StorageTier::Device,
                &[(0, 1)],
            )],
        });
        let info = WorkerKvInfo {
            cache_key: Some(CacheKey {
                model: Arc::from("shared"),
                block_size: 2,
            }),
            ..Default::default()
        };
        let first_provider = Arc::new(WithPlacementEvidence::new(first.clone()));
        let second_provider = Arc::new(WithPlacementEvidence::new(second.clone()));
        for (worker, provider) in workers.iter().zip([
            first_provider.clone() as Arc<dyn TieredMatchProvider>,
            second_provider.clone(),
        ]) {
            policy.register_worker(worker.as_ref(), Some(&info), Some(provider));
        }
        let prompts = [vec![1, 2, 3, 4]];
        for shared in [false, true] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            if shared {
                policy.register_worker(
                    workers[1].as_ref(),
                    Some(&info),
                    Some(first_provider.clone()),
                );
            }
            let calls_before = [
                first.calls.load(Ordering::Relaxed),
                second.calls.load(Ordering::Relaxed),
            ];
            // An exclusion fixes the selected target, not its placement credit.
            let (receipt, prediction, _) = select_with_kv_observation(
                &policy,
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(&prompts[0])),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                None,
                None,
                None,
                &[workers[0].url().to_owned()],
            )
            .unwrap();
            let inputs = [
                (workers[0].as_ref(), prompts.as_slice(), true),
                (workers[1].as_ref(), prompts.as_slice(), true),
            ];
            let mut hashes = PromptHashes::new();
            let prefill_prices = policy.prepare_prefill_prices(&inputs, &mut hashes).unwrap();
            let validated = prefill_prices.validate(&workers);
            let prefill: Vec<_> = workers
                .iter()
                .map(|w| validated.prefill_work(w.url()).unwrap())
                .collect();
            let decode = policy.estimate_decode_work(&inputs, &mut hashes);
            let expected = if shared { 4 } else { 2 };
            let actual = (
                receipt.new_prefill_tokens,
                prefill
                    .iter()
                    .map(|estimate| estimate.new_prefill_tokens)
                    .collect::<Vec<_>>(),
                decode
                    .iter()
                    .map(|estimate| estimate.additional_tokens)
                    .collect::<Vec<_>>(),
            );
            release_receipt(&workers, &receipt);
            assert_eq!(
                actual,
                (expected, vec![4, expected], vec![Some(4), Some(expected)]),
                "shared={shared}"
            );
            assert_eq!(receipt.worker_index, 1);
            assert!(prefill.iter().all(|estimate| estimate.placement_verified));
            let expected_cached = (!shared).then_some(2);
            assert_eq!(
                prediction
                    .as_ref()
                    .and_then(KvRoutePrediction::cached_tokens),
                expected_cached,
                "shared={shared}: route prediction must use the selected provider"
            );
            assert_eq!(
                workers
                    .iter()
                    .map(|worker| {
                        validated
                            .prefill_prediction(worker.url())
                            .as_ref()
                            .and_then(KvRoutePrediction::cached_tokens)
                    })
                    .collect::<Vec<_>>(),
                [None, expected_cached],
                "shared={shared}: Prefill predictions must not leak across providers"
            );
            let expected_calls = [3, if shared { 0 } else { 3 }];
            assert_eq!(
                [
                    first.calls.load(Ordering::Relaxed) - calls_before[0],
                    second.calls.load(Ordering::Relaxed) - calls_before[1],
                ],
                expected_calls,
                "each request-local memo reuses only the same provider Arc"
            );
            let scrape = recorder.handle().render();
            let lookups: usize = scrape
                .lines()
                .filter(|line| line.starts_with("vllm_router_kv_index_requests_total{"))
                .map(|line| line.rsplit_once(' ').unwrap().1.parse::<usize>().unwrap())
                .sum();
            assert_eq!(lookups, expected_calls.iter().sum::<usize>());
            let samples = format!(
                "vllm_router_kv_index_request_duration_seconds_count{{op=\"lookup\"}} {lookups}"
            );
            assert!(scrape.lines().any(|line| line == samples));
            assert_eq!(
                policy.load.sample(&receipt.decision.target),
                LoadSample::default()
            );
            assert_eq!(workers[1].load(), 0);
        }
    }

    #[test]
    fn pd_prefill_queries_once_per_cache_identity_and_prompt() {
        struct Matches {
            calls: AtomicUsize,
            hits: Vec<TierMatch>,
        }
        impl TieredMatchProvider for Matches {
            fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.hits.clone()
            }
        }
        let policy = KvAwarePolicy::default();
        let workers: Vec<_> = (0..3)
            .map(|i| BasicWorker::new(format!("http://p{i}"), WorkerType::Regular))
            .collect();
        let targets: Vec<_> = workers
            .iter()
            .map(|worker| target(worker.url(), 0))
            .collect();
        let matches = Arc::new(Matches {
            calls: AtomicUsize::new(0),
            hits: vec![
                tier_match(&targets[0], StorageTier::Device, &[(0, 1)]),
                tier_match(&targets[1], StorageTier::Device, &[(0, 2)]),
            ],
        });
        for (i, worker) in workers.iter().enumerate() {
            policy.register_target_with_cache_identity(
                worker.url(),
                targets[i].clone(),
                CacheKey {
                    model: Arc::from(if i == 2 { "other" } else { "shared" }),
                    block_size: 2,
                },
                matches.clone(),
            );
        }
        let prompts = [vec![1, 2, 3, 4, 5, 6]];
        let batch = [prompts[0].clone(), prompts[0].clone()];
        let other = [vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let work = policy.estimate_prefill_work(
            &[
                (&workers[0], &prompts, false),
                (&workers[0], &batch, true),
                (&workers[1], &prompts, true),
                (&workers[2], &prompts, true),
                (&workers[0], &other, true),
            ],
            &mut PromptHashes::new(),
        );
        assert_eq!(matches.calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            work.iter()
                .map(|work| work.new_prefill_tokens)
                .collect::<Vec<_>>(),
            [6, 8, 2, 6, 6]
        );
        assert_eq!(
            work.iter()
                .map(|work| work.placement_verified)
                .collect::<Vec<_>>(),
            [false, true, true, true, true]
        );
    }

    #[test]
    fn regular_reservation_only_credits_lookups_with_evidence() {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::SourceBinding;

        struct MixedMatches {
            index: SourceBinding,
            unverified: Option<TierMatch>,
        }
        impl TieredMatchProvider for MixedMatches {
            fn target_scoped(&self) -> bool {
                true
            }

            fn observed_matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block_size: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                ObservedMatches {
                    matches: self
                        .matches_with_cache(tokens, block_size, lora, rank, cache)
                        .into(),
                    available: true,
                }
            }

            fn matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block_size: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> Vec<TierMatch> {
                if tokens[0] == 7 {
                    self.index
                        .matches_with_cache(tokens, block_size, lora, rank, cache)
                } else {
                    self.unverified.clone().into_iter().collect()
                }
            }
        }

        for unverified_hit in [true, false] {
            let mut policy = KvAwarePolicy::default();
            let workers = decode_pool(&["http://mixed-evidence"]);
            let target = target(workers[0].url(), 0);
            let index = full_binding(target.clone(), 16);
            index.begin_empty(0);
            warm_full(&index, 0, &[7; 32]);
            policy.register_target_with_cache_identity(
                workers[0].url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                Arc::new(MixedMatches {
                    index,
                    unverified: unverified_hit
                        .then(|| tier_match(&target, StorageTier::Device, &[(0, 2)])),
                }),
            );
            let manager = policy.slot_manager().unwrap();
            let inputs = WorkerTokenInputs::from([(
                workers[0].base_url().to_owned(),
                Arc::from([vec![7; 33], vec![8; 33]]),
            )]);
            for reserve_prefill in [true, false] {
                if !reserve_prefill {
                    policy.slot_manager = None;
                }
                let expected = if reserve_prefill || !unverified_hit {
                    34
                } else {
                    2
                };
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let (receipt, _, trace) = metrics::with_local_recorder(&recorder, || {
                    observe_selection(
                        &policy,
                        &workers,
                        KvRequestTokens::PerWorker(&inputs),
                        None,
                        false,
                    )
                    .unwrap()
                });
                let rendered = recorder.handle().render();
                let unevidenced = "vllm_router_kv_placement_lookups_total{result=\"unevidenced\"}";
                if reserve_prefill && unverified_hit {
                    assert!(rendered.contains(&format!("{unevidenced} 1")));
                } else {
                    assert!(!rendered.contains(unevidenced));
                }
                let indexed_hits = r#"vllm_router_kv_index_requests_total{result="hit"}"#;
                let indexed_misses = r#"vllm_router_kv_index_requests_total{result="miss"}"#;
                if reserve_prefill || !unverified_hit {
                    assert!(rendered.contains(&format!("{indexed_hits} 1")));
                    assert!(rendered.contains(&format!("{indexed_misses} 1")));
                } else {
                    assert!(rendered.contains(&format!("{indexed_hits} 2")));
                    assert!(!rendered.contains(indexed_misses));
                }
                assert_eq!(receipt.new_prefill_tokens, expected);
                assert_eq!(receipt.slot.is_some(), reserve_prefill);
                assert_eq!(trace.receipt.credited_tokens, None,
                    "the first prompt's proof cannot certify an unevidenced hit or miss in the second");
                assert_eq!(
                    manager.sample(&target).active_prefill_tokens,
                    if reserve_prefill { expected } else { 0 }
                );
                release_receipt(&workers, &receipt);
                assert_eq!(manager.sample(&target), LoadSample::default());
            }
        }
    }

    type Mutation = Mutex<Option<Box<dyn FnMut() + Send>>>;

    struct RevokingLoad {
        slots: Arc<dyn SlotManager>,
        trigger: RoutableTarget,
        after_lookup: Mutation,
        revocations: AtomicUsize,
    }

    impl LoadProvider for RevokingLoad {
        fn sample(&self, target: &RoutableTarget) -> LoadSample {
            if *target == self.trigger {
                if let Some(action) = self.after_lookup.lock().as_mut() {
                    action();
                    self.revocations.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.slots.sample(target)
        }
    }

    #[test]
    fn regular_reservation_rechecks_revoked_kv_credit() {
        use crate::kv_index::source::test_support::{
            event_batch, full_binding, full_store, warm_full,
        };
        use crate::kv_index::{KVEvent, SourceBinding};

        struct Peer {
            index: Arc<SourceBinding>,
            before_lookup: Mutation,
        }

        impl TieredMatchProvider for Peer {
            fn target_scoped(&self) -> bool {
                true
            }

            fn observed_matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block_size: u32,
                lora: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                if let Some(action) = self.before_lookup.lock().as_mut() {
                    action();
                }
                self.index
                    .observed_matches_with_cache(tokens, block_size, lora, rank, cache)
            }
        }

        let mut policy = KvAwarePolicy {
            picker: Arc::new(FirstPicker),
            ..Default::default()
        };
        let workers = registered_worker_pair(&policy);
        let targets = [target(workers[0].url(), 0), target(workers[1].url(), 0)];
        let publishers = [target("first", 0), target("peer", 0)];
        let manager = policy.slot_manager().unwrap();
        let load = Arc::new(RevokingLoad {
            slots: manager.clone(),
            trigger: targets[1].clone(),
            after_lookup: Mutex::new(None),
            revocations: AtomicUsize::new(0),
        });
        policy.load = load.clone();
        let first = Arc::new(full_binding(publishers[0].clone(), 16));
        let peer = Arc::new(Peer {
            index: Arc::new(full_binding(publishers[1].clone(), 16)),
            before_lookup: Mutex::new(None),
        });
        let providers: [Arc<dyn TieredMatchProvider>; 2] = [first.clone(), peer.clone()];
        for ((worker, target), provider) in workers.iter().zip(&publishers).zip(providers) {
            policy.register_history_worker(
                worker,
                Some(&history_worker_info(&target.instance_id, 16)),
                Some(provider),
                Some(current_registration()),
            );
        }

        let prompt = [7; 33];
        for index in [&first, &peer.index] {
            index.begin_empty(0);
            warm_full(index, 0, &prompt[..32]);
        }
        let select = |tokens, expected_worker: usize, expected_prefill, expected_prediction| {
            let excluded = [workers[1 - expected_worker].url().to_owned()];
            let (receipt, prediction, trace) = select_with_kv_observation(
                &policy,
                &workers,
                QualifiedKvInput {
                    tokens,
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                None,
                None,
                None,
                &excluded,
            )
            .unwrap();
            assert_eq!(receipt.worker_index, expected_worker);
            assert_eq!(receipt.new_prefill_tokens, expected_prefill);
            assert_eq!(trace.receipt.target_index, expected_worker);
            assert_eq!(trace.receipt.new_prefill_tokens, Some(expected_prefill));
            let input_tokens = tokens
                .prompts_for(workers[expected_worker].as_ref())
                .input_tokens()
                .unwrap() as u64;
            assert_eq!(
                trace.receipt.credited_tokens,
                (expected_prefill < input_tokens).then_some(input_tokens - expected_prefill)
            );
            assert_eq!(
                prediction
                    .as_ref()
                    .and_then(KvRoutePrediction::cached_tokens),
                expected_prediction,
            );
            assert_eq!(
                manager
                    .sample(&targets[expected_worker])
                    .active_prefill_tokens,
                expected_prefill
            );
            release_receipt(&workers, &receipt);
            assert_eq!(
                manager.sample(&targets[expected_worker]),
                LoadSample::default()
            );
            assert_eq!(workers[expected_worker].load(), 0);
            trace.receipt
        };

        let mut second_prompt = prompt;
        second_prompt[32] = 8;
        let batch: Arc<[Vec<u32>]> = Arc::from([prompt.to_vec(), second_prompt.to_vec()]);
        let inputs = workers
            .iter()
            .map(|worker| (worker.base_url().to_owned(), batch.clone()))
            .collect();
        let batch_tokens = KvRequestTokens::PerWorker(&inputs);
        let single_tokens = KvRequestTokens::Shared(Some(&prompt));
        select(batch_tokens, 0, 2, None);

        let clear = event_batch(vec![KVEvent::AllBlocksCleared(Default::default())]);
        let mut clear_seq = Some(1);
        *peer.before_lookup.lock() = Some(Box::new({
            let first = first.clone();
            move || {
                if let Some(seq) = clear_seq.take() {
                    first.apply_batch(seq, &clear).unwrap();
                }
            }
        }));
        let revoked = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&revoked, || select(batch_tokens, 0, 66, None));
        let rendered = revoked.handle().render();
        assert!(rendered
            .contains("vllm_router_kv_placement_lookups_total{result=\"credit_revoked\"} 1"));
        assert!(!rendered.contains("credit_pin_revoked"));

        // Revoke the first rank on every lookup, while giving the peer an
        // uninterrupted generation and keeping the first rank queryable.
        warm_full(&first, 2, &prompt[..32]);
        let replace = event_batch(vec![
            KVEvent::AllBlocksCleared(Default::default()),
            KVEvent::BlockStored(full_store(&prompt[..32], 16, None)),
        ]);
        let mut seq = 3;
        *peer.before_lookup.lock() = Some(Box::new({
            let first = first.clone();
            move || {
                first.apply_batch(seq, &replace).unwrap();
                seq += 1;
            }
        }));
        select(single_tokens, 1, 1, Some(32));
        select(single_tokens, 0, 33, None);

        // Invalidate after the initial plan check on every scored attempt.
        // The existing final attempt reserves full input without a KV query.
        *load.after_lookup.lock() = peer.before_lookup.lock().take();
        let pin_failure = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let receipt =
            metrics::with_local_recorder(&pin_failure, || select(single_tokens, 0, 33, None));
        assert_eq!(receipt.outcome, KvDecisionOutcome::PlacementPinFailed);
        let rendered = pin_failure.handle().render();
        assert!(rendered
            .contains("vllm_router_kv_placement_lookups_total{result=\"credit_pin_revoked\"} 3"));
        assert!(rendered.contains("outcome=\"placement_pin_failed\""));
        assert!(!rendered.contains("registration_churn"));
        assert_eq!(load.revocations.load(Ordering::Relaxed), 4);

        // With history enabled, revocation before scoring is unknown, not a
        // zero-credit tie that the trained peer can override.
        *load.after_lookup.lock() = None;
        peer.index.begin_empty(0);
        let captured = history_request(&policy, &workers, "model");
        seed_history(&policy, &workers, single_tokens, &captured, 1);
        *peer.before_lookup.lock() = Some(Box::new(move || first.begin_empty(0)));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let (receipt, _) = metrics::with_local_recorder(&recorder, || {
            history_pick(&policy, &workers, single_tokens, &captured, &[])
        });
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.new_prefill_tokens, 33);
        release_receipt(&workers, &receipt);
        assert_eq!(manager.sample(&targets[0]), LoadSample::default());
        let rendered = recorder.handle().render();
        assert!(rendered.contains("result=\"credit_revoked\""), "{rendered}");
        assert!(
            rendered.contains("reason=\"missing_evidence\""),
            "{rendered}"
        );

        // A and B publish the same instance/rank under distinct cache keys.
        // Use a fresh prompt: the previous case trained B, not C.
        let other = register_empty_history_worker(&policy, &workers[0], &publishers[1], 8);
        let mut retry = workers.clone();
        retry.extend(decode_pool(&["http://c"]));
        register_empty_history_worker(&policy, &retry[2], &target("third", 0), 16);
        let request = history_request(&policy, &retry, "model");
        let fresh = KvRequestTokens::Shared(Some(&[8; 33]));
        *peer.before_lookup.lock() = None;
        seed_history(&policy, &retry, fresh, &request, 2);
        let check_tie = |case: &str| {
            let (receipt, _) = history_pick(
                &policy,
                &retry,
                fresh,
                &request,
                &[retry[0].url().to_owned()],
            );
            release_receipt(&retry, &receipt);
            assert_eq!(receipt.worker_index, 2, "{case}: C must beat B on history");
            assert_eq!(receipt.new_prefill_tokens, 33);
        };
        check_tie("control");
        let revoke = other.clone();
        *peer.before_lookup.lock() = Some(Box::new(move || revoke.begin_empty(0)));
        check_tie("only excluded A revoked");

        // Without history B's own hit survives revocation at either checkpoint.
        warm_full(&peer.index, 0, &prompt[..32]);
        // Reserving without prediction or tracing must use B's proof too.
        warm_full(&other, 0, &prompt[..32]);
        let receipt = policy
            .select_worker_with_receipt(
                &workers,
                Some(&prompt),
                None,
                None,
                None,
                &[workers[0].url().to_owned()],
            )
            .unwrap();
        assert_eq!(receipt.new_prefill_tokens, 1);
        release_receipt(&workers, &receipt);
        select(single_tokens, 1, 1, Some(32));
        *load.after_lookup.lock() = peer.before_lookup.lock().take();
        select(single_tokens, 1, 1, Some(32));
    }

    #[test]
    fn churn_fallback_preserves_each_workers_known_input() {
        check_churn_fallback(false);
        check_churn_fallback(true);
    }

    fn check_churn_fallback(history_enabled: bool) {
        #[derive(Default)]
        struct Churn {
            replace: Mutex<Option<Box<dyn Fn() + Send>>>,
            queries: AtomicUsize,
        }
        impl TieredMatchProvider for Churn {
            fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
                self.queries.fetch_add(1, Ordering::Relaxed);
                self.replace.lock().as_ref().unwrap()();
                Vec::new()
            }
        }
        let policy = Arc::new(KvAwarePolicy::new(CostParams {
            router_temperature: 0.0,
            ..CostParams::default()
        }));
        let workers = registered_worker_pair(&policy);
        let matches = Arc::new(Churn::default());
        let info = history_worker_info("", 16);
        let register =
            move |policy: &KvAwarePolicy, worker: &Arc<dyn Worker>, matches: Arc<Churn>| {
                if history_enabled {
                    policy.register_history_worker(
                        worker,
                        Some(&info),
                        Some(matches),
                        Some(current_registration()),
                    );
                } else {
                    policy.register_worker(worker.as_ref(), Some(&info), Some(matches));
                }
            };
        for worker in &workers {
            register(&policy, worker, matches.clone());
        }
        let weak_policy = Arc::downgrade(&policy);
        let weak_matches = Arc::downgrade(&matches);
        let registered = workers.clone();
        // Every query replaces both registrations, forcing selection to reach
        // the final, query-free attempt rather than reserve a stale snapshot.
        *matches.replace.lock() = Some(Box::new(move || {
            let policy = weak_policy.upgrade().unwrap();
            let matches = weak_matches.upgrade().unwrap();
            for worker in &registered {
                register(&policy, worker, matches.clone());
            }
        }));
        let both_known: [Option<&[usize]>; 2] = [Some(&[33]), Some(&[17])];
        let missing_second = [both_known[0], None];
        let cases = [
            ("known and missing", missing_second, None, None, 33, 3),
            ("both known", both_known, None, Some(1), 17, 6),
            ("forced longer", both_known, Some(1), Some(0), 33, 6),
            ("forced shorter", both_known, Some(0), Some(1), 17, 6),
            ("forced missing", missing_second, Some(0), Some(1), 33, 3),
            (
                "empty prompt",
                [Some(&[33]), Some(&[0])],
                None,
                Some(1),
                0,
                3,
            ),
            ("all unknown", [None, None], None, None, 0, 0),
            ("two prompts", [Some(&[17, 16]); 2], None, None, 33, 6),
        ];
        for (case, lengths, excluded, chosen, expected, queries) in cases {
            let case = format!("{case} (history={history_enabled})");
            let inputs: WorkerTokenInputs = workers
                .iter()
                .zip(lengths)
                .filter_map(|(worker, lengths)| {
                    lengths.map(|lengths| {
                        (
                            worker.base_url().to_owned(),
                            Arc::from(
                                lengths
                                    .iter()
                                    .map(|&length| vec![7; length])
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    })
                })
                .collect();
            let excluded: Vec<_> = excluded
                .map(|index: usize| workers[index].url().to_owned())
                .into_iter()
                .collect();
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let queries_before = matches.queries.load(Ordering::Relaxed);
            let (receipt, prediction, observation, _) =
                metrics::with_local_recorder(&recorder, || {
                    let request = history_enabled.then(|| {
                        let request = history_request(&policy, &workers, "model");
                        assert!(
                            workers.iter().all(|w| request
                                .registration_id(w.as_ref(), &policy.targets.get(w.url()).unwrap())
                                .is_some()),
                            "{case}"
                        );
                        request
                    });
                    select_with_kv_observation_and_history(
                        policy.as_ref(),
                        &workers,
                        QualifiedKvInput {
                            tokens: KvRequestTokens::PerWorker(&inputs),
                            eligibility: None,
                            cache_read_fallback: None,
                            allow_transfer_plan: true,
                        },
                        SelectionIdentity::default(),
                        &excluded,
                        request.as_ref(),
                    )
                    .unwrap()
                });
            assert!(observation.is_none(), "{case}");
            if queries > 0 {
                assert!(
                    prediction.is_none(),
                    "{case}: churn fallback must not claim a prediction"
                );
            }
            assert_eq!(
                matches.queries.load(Ordering::Relaxed) - queries_before,
                queries,
                "{case}",
            );
            if let Some(chosen) = chosen {
                assert_eq!(receipt.worker_index, chosen, "{case}");
            }
            let worker = &workers[receipt.worker_index];
            let target = &receipt.decision.target;
            let reserved = policy.load.sample(target);
            assert_eq!(
                receipt.new_prefill_tokens,
                expected,
                "{case}: {} (cost {}, reserved {reserved:?})",
                worker.url(),
                receipt.decision.cost,
            );
            assert_eq!(receipt.decision.components.ptoken, expected, "{case}");
            assert_eq!(receipt.decision.cost, expected as f64, "{case}");
            assert_eq!(
                reserved,
                LoadSample {
                    active_prefill_tokens: expected,
                    active_requests: 1,
                },
                "{case}",
            );
            assert_eq!(worker.load(), 1, "{case}");
            release_receipt(&workers, &receipt);
            assert_eq!(policy.load.sample(target), LoadSample::default(), "{case}");
            assert_eq!(worker.load(), 0, "{case}");

            let rendered = recorder.handle().render();
            let mut outcomes = rendered
                .lines()
                .filter(|line| line.starts_with("vllm_router_prefix_routing_decisions_total{"));
            let reason = if queries == 0 {
                "missing_tokens"
            } else {
                "registration_churn"
            };
            assert!(
                outcomes.next().is_some_and(|line| {
                    line.contains(&format!("outcome=\"{reason}\"")) && line.ends_with(" 1")
                }) && outcomes.next().is_none(),
                "{case}: {rendered}",
            );
            if history_enabled && queries != 0 {
                assert!(
                    !rendered
                        .lines()
                        .any(|line| line.starts_with("vllm_router_history_decisions_total{")),
                    "{case}: churn fallback recorded a history decision: {rendered}",
                );
            }
        }
    }

    #[test]
    fn registration_uses_the_discovered_cache_block_size_and_provider() {
        #[derive(Default)]
        struct QueryBlocks(
            AtomicUsize,
            Mutex<Option<Box<dyn FnMut() + Send>>>,
            AtomicUsize,
        );
        impl TieredMatchProvider for QueryBlocks {
            fn matches(
                &self,
                _: &[u32],
                block_size: u32,
                _: Option<&str>,
                _: u32,
            ) -> Vec<TierMatch> {
                self.0.store(block_size as usize, Ordering::Relaxed);
                self.2.fetch_add(1, Ordering::Relaxed);
                if let Some(mutate) = self.1.lock().as_mut() {
                    mutate();
                }
                Vec::new()
            }
        }
        let policy = Arc::new(KvAwarePolicy::default());
        let ops = kv_aware_ops(policy.as_ref()).unwrap();
        let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            "grpc://worker:50051".into(),
            1,
            2,
            WorkerType::Regular,
        ));
        let matches = Arc::new(QueryBlocks::default());
        let info = WorkerKvInfo {
            instance_id: "engine-instance".into(),
            cache_key: Some(CacheKey {
                model: Arc::from("model"),
                block_size: 2,
            }),
            ..WorkerKvInfo::default()
        };
        ops.register_worker(worker.as_ref(), Some(&info), Some(matches.clone()));
        let workers = vec![worker.clone()];
        let select = || {
            ops.select_worker_with_receipt(&workers, Some(&[1, 2, 3, 4, 5]), None, None, None, &[])
        };
        release_receipt(&workers, &select().unwrap());
        assert_eq!(matches.0.load(Ordering::Relaxed), 2);

        // An unrelated registration change must not repeat the candidate's KV query.
        let weak = Arc::downgrade(&policy);
        *matches.1.lock() = Some(Box::new(move || {
            let policy = weak.upgrade().unwrap();
            policy.register_target("http://other", target("other", 0));
            policy.unregister_target("http://other");
        }));
        let before = matches.2.load(Ordering::Relaxed);
        release_receipt(&workers, &select().unwrap());
        assert_eq!(matches.2.load(Ordering::Relaxed) - before, 1);

        // Mutate the live candidate after its snapshot, during a KV query.
        for mutation in 0..3 {
            ops.register_worker(worker.as_ref(), Some(&info), Some(matches.clone()));
            let weak = Arc::downgrade(&policy);
            let worker = worker.clone();
            *matches.1.lock() = Some(Box::new(move || match mutation {
                0 => worker.set_healthy(false),
                1 => weak.upgrade().unwrap().unregister_target(worker.url()),
                _ => weak
                    .upgrade()
                    .unwrap()
                    .register_target(worker.url(), target("restarted", 1)),
            }));
            let selected = select();
            if let Some(receipt) = selected {
                assert_eq!(mutation, 2);
                assert_eq!(receipt.decision.target.instance_id.as_ref(), "restarted");
                release_receipt(&workers, &receipt);
            } else {
                assert_ne!(mutation, 2);
            }
            workers[0].set_healthy(true);
        }
        // Every placement query changes the target generation. Selection must
        // terminate with a current full-input reservation after three queries.
        let weak_policy = Arc::downgrade(&policy);
        let weak_matches = Arc::downgrade(&matches);
        let churn_worker = workers[0].clone();
        let churn_info = info.clone();
        *matches.1.lock() = Some(Box::new(move || {
            weak_policy.upgrade().unwrap().register_worker(
                churn_worker.as_ref(),
                Some(&churn_info),
                Some(weak_matches.upgrade().unwrap()),
            );
        }));
        policy.register_worker(workers[0].as_ref(), Some(&info), Some(matches.clone()));
        let queries_before = matches.2.load(Ordering::Relaxed);
        let receipt = select().unwrap();
        assert_eq!(matches.2.load(Ordering::Relaxed) - queries_before, 3);
        assert_eq!(receipt.new_prefill_tokens, 5);
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn shared_publisher_id_does_not_merge_http_origin_load() {
        struct Publisher(u32, SourceBinding);
        impl RankOwner for Publisher {
            fn current(&self, rank: u32) -> bool {
                rank == self.0
            }
        }
        impl TieredMatchProvider for Publisher {
            fn index_rank(&self, local: u32) -> Option<u32> {
                (local == 0).then_some(self.0)
            }

            fn observed_matches_with_cache<'a>(
                &self,
                tokens: &'a [u32],
                block_size: u32,
                lora_name: Option<&str>,
                rank: u32,
                cache: &mut RequestHashCache<'a>,
            ) -> ObservedMatches {
                self.1
                    .observed_matches_with_cache(tokens, block_size, lora_name, rank, cache)
            }
        }
        let policy = KvAwarePolicy {
            picker: Arc::new(FirstPicker),
            ..Default::default()
        };
        let register = |worker: &Arc<dyn Worker>, rank, history| {
            let info = WorkerKvInfo {
                ranks: vec![rank],
                ..history_worker_info("replica", 16)
            };
            let source = full_binding(target("replica", rank), 16);
            source.begin_empty(0);
            let publisher = Arc::new(Publisher(rank, source));
            if history {
                policy.register_history_worker(
                    worker,
                    Some(&info),
                    Some(publisher.clone()),
                    Some(publisher),
                );
            } else {
                policy.register_worker(worker.as_ref(), Some(&info), Some(publisher));
            }
        };
        let workers: Vec<Arc<dyn Worker>> = [1u32, 2]
            .into_iter()
            .map(|rank| {
                let worker = Arc::new(DPAwareWorker::new(
                    format!("http://worker{rank}:8000"),
                    0,
                    2,
                    WorkerType::Regular,
                )) as Arc<dyn Worker>;
                register(&worker, rank, false);
                worker
            })
            .collect();
        let receipt = policy
            .select_worker_with_receipt(&workers[..1], Some(&vec![1; 32768]), None, None, None, &[])
            .unwrap();

        let plan = policy
            .prepare_selection(
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(None),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                &SelectionIdentity::default(),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(plan.bindings[0].index_target.dp_rank, 1);
        assert_eq!(plan.bindings[1].index_target.dp_rank, 2);
        assert!(plan.bindings[0].cache_key.is_some());
        assert!(plan.bindings[1].cache_key.is_some());
        let loads = || {
            policy
                .candidate_views(&workers, &plan)
                .iter()
                .map(|c| c.load.active_prefill_tokens)
                .collect::<Vec<_>>()
        };
        assert_eq!(loads(), [32768, 0]);
        receipt.slot.as_ref().unwrap().begin_decode();
        release_receipt(&workers, &receipt);

        // One unpinned HTTP origin per external rank, both with the same publisher ID.
        let origins: Vec<Arc<dyn Worker>> = workers
            .iter()
            .enumerate()
            .map(|(i, worker)| {
                let origin: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                    worker.base_url().into(),
                    WorkerType::Regular,
                ));
                register(&origin, i as u32 + 1, true);
                origin
            })
            .collect();
        let request = history_request(&policy, &origins, "model");
        let tokens = KvRequestTokens::Shared(Some(&[7; 33]));
        seed_history(&policy, &origins, tokens, &request, 1);
        let (receipt, prediction, observation, _) = select_with_kv_observation_and_history(
            &policy,
            &origins,
            QualifiedKvInput {
                tokens,
                eligibility: None,
                cache_read_fallback: None,
                allow_transfer_plan: true,
            },
            SelectionIdentity::default(),
            &[],
            Some(&request),
        )
        .unwrap();
        assert_eq!(receipt.worker_index, 1); // History overrides FirstPicker.
        assert!(observation.is_some());
        let prediction = prediction.unwrap();
        assert_eq!(prediction.target(), &target("replica", 2));
        assert_eq!(prediction.cached_tokens(), Some(0));
        assert_eq!(receipt.decision.target, target(origins[1].base_url(), 0));
        assert_eq!(loads(), [0, 33]);
        release_receipt(&origins, &receipt);
        assert_eq!(loads(), [0, 0]);
    }
    #[test]
    fn publisher_remap_keeps_inflight_load_on_the_local_slot() {
        struct Publisher(bool);
        impl TieredMatchProvider for Publisher {
            fn index_rank(&self, local: u32) -> Option<u32> {
                if self.0 {
                    (local == 0).then_some(3)
                } else {
                    Some(local)
                }
            }
        }
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = [0, 3]
            .into_iter()
            .map(|rank| {
                Arc::new(DPAwareWorker::new(
                    "http://worker:8000".into(),
                    rank,
                    4,
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let register = |verified| {
            for worker in &workers {
                policy.register_target_with_cache_identity(
                    worker.url(),
                    target("engine", worker.dp_rank().unwrap() as u32),
                    CacheKey {
                        model: "m".into(),
                        block_size: 16,
                    },
                    Arc::new(Publisher(verified)),
                );
            }
        };
        register(false);
        let receipt = policy
            .select_worker_with_receipt(&workers[..1], Some(&vec![1; 32768]), None, None, None, &[])
            .unwrap();
        register(true);
        let plan = policy
            .prepare_selection(
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(None),
                    eligibility: None,
                    cache_read_fallback: None,
                    allow_transfer_plan: true,
                },
                &SelectionIdentity::default(),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(plan.bindings[0].index_target.dp_rank, 3);
        assert!(plan.bindings[0].cache_key.is_some());
        assert!(plan.bindings[1].cache_key.is_none());
        let loads = || {
            policy
                .candidate_views(&workers, &plan)
                .iter()
                .map(|c| c.load.active_prefill_tokens)
                .collect::<Vec<_>>()
        };
        assert_eq!(loads(), [32768, 0]);
        receipt.slot.as_ref().unwrap().begin_decode();
        assert_eq!(loads(), [0, 0]);
        release_receipt(&workers, &receipt);
    }

    #[test]
    fn capability_preserves_rank_identity_and_request_lifecycle() {
        let policy = KvAwarePolicy::default();
        let ops = kv_aware_ops(&policy).unwrap();
        let worker: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            "grpc://worker:50051".into(),
            2,
            4,
            WorkerType::Regular,
        ));
        // Router registration alone must support affinity, even without KV discovery.
        let key = affinity_key("load-only");
        ops.register_worker(worker.as_ref(), None, None);
        let initial = ops
            .select_worker_with_receipt(
                std::slice::from_ref(&worker),
                None,
                None,
                None,
                Some(&key),
                &[],
            )
            .unwrap();
        let original = policy.affinity.get(&key.scoped_digest(None, None)).unwrap();
        release_receipt(std::slice::from_ref(&worker), &initial);
        ops.unregister_worker(worker.url());
        assert!(policy.affinity.is_empty());
        ops.register_worker(
            worker.as_ref(),
            Some(&WorkerKvInfo {
                instance_id: "engine-instance".into(),
                ..WorkerKvInfo::default()
            }),
            None,
        );
        let target = policy.target_for_worker(worker.as_ref());
        assert_eq!(target.instance_id.as_ref(), "engine-instance");
        assert_eq!(target.dp_rank, 2);
        let manager = policy.slot_manager().unwrap();
        let receipt = ops
            .select_worker_with_receipt(
                std::slice::from_ref(&worker),
                Some(&[1, 2, 3]),
                None,
                None,
                Some(&key),
                &[],
            )
            .unwrap();
        assert_ne!(
            policy
                .affinity
                .get(&key.scoped_digest(None, None))
                .unwrap()
                .generation,
            original.generation
        );
        assert_eq!(receipt.decision.target, target);
        assert_eq!(worker.load(), 1);
        let tokens = receipt.new_prefill_tokens;
        let slot = receipt.slot.expect("selection reserves a request slot");
        assert_eq!(
            manager.sample(&target),
            LoadSample {
                active_prefill_tokens: tokens,
                active_requests: 1,
            }
        );
        let cloned_slot = slot.clone();
        slot.begin_decode();
        cloned_slot.begin_decode();
        assert_eq!(
            manager.sample(&target),
            LoadSample {
                active_prefill_tokens: 0,
                active_requests: 1,
            }
        );
        slot.release();
        cloned_slot.release();
        assert_eq!(manager.sample(&target), LoadSample::default());
        ops.unregister_worker(worker.url());
        assert_eq!(
            policy
                .target_for_worker(worker.as_ref())
                .instance_id
                .as_ref(),
            worker.base_url()
        );
    }

    #[test]
    fn pick_decode_selects_minimum_load_and_rotates_ties() {
        let policy = KvAwarePolicy::default();
        assert_eq!(policy.pick_decode(&[4, 1], &[0, 0]), Some(1));
        assert!(policy.pick_decode(&[], &[]).is_none());
        let first = policy.pick_decode(&[0, 0], &[0, 0]).unwrap();
        let second = policy.pick_decode(&[0, 0], &[0, 0]).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn decode_ties_prefer_the_candidate_that_reuses_more() {
        let policy = KvAwarePolicy::default();
        // Same projected load: the engine holding the prefix (occupancy 25K,
        // 5K to add) must beat the empty one (0 + 30K), and it must win every
        // time rather than on a rotation.
        for _ in 0..16 {
            assert_eq!(
                policy.pick_decode(&[30_000, 30_000], &[5_000, 30_000]),
                Some(0)
            );
        }
        // Load still decides first: a candidate with a lighter projection wins
        // even if it must add more.
        assert_eq!(
            policy.pick_decode(&[20_000, 30_000], &[20_000, 5_000]),
            Some(0)
        );
    }

    #[test]
    fn pick_prefill_spreads_exact_ties_and_keeps_the_ranking() {
        let policy = KvAwarePolicy::default();
        // Equal cost and occupancy: every tied candidate must be reachable.
        let mut seen = [false; 3];
        for _ in 0..64 {
            let index = policy
                .pick_prefill(&[8_000.0, 8_000.0, 12_000.0], &[0, 0, 0])
                .unwrap();
            assert!(index < 2, "a dearer candidate must never win a tie");
            seen[index] = true;
        }
        assert_eq!(seen, [true, true, false]);

        // A cost tie still resolves by occupancy, without introducing chance.
        for _ in 0..16 {
            assert_eq!(policy.pick_prefill(&[8_000.0, 8_000.0], &[1, 0]), Some(1));
        }

        assert_eq!(policy.pick_prefill(&[], &[]), None);
        assert_eq!(policy.pick_prefill(&[1.0], &[]), None);
        assert_eq!(policy.pick_prefill(&[f64::NAN], &[0]), None);
    }

    #[test]
    fn colocated_equal_costs_spread_across_idle_workers() {
        let policy = KvAwarePolicy::default();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://cold0".into(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://cold1".into(), WorkerType::Regular)),
        ];
        policy.register_target(workers[0].url(), target("cold0", 0));
        policy.register_target(workers[1].url(), target("cold1", 0));

        let ids: Vec<u32> = (0..32).collect();
        let mut seen = [false; 2];
        for _ in 0..32 {
            let receipt = policy
                .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
                .unwrap();
            seen[receipt.worker_index] = true;
            release_receipt(&workers, &receipt);
        }
        assert_eq!(seen, [true, true], "equal costs must use every worker");
    }

    fn stage_policy() -> KvAwarePolicy {
        KvAwarePolicy::default().with_shared_affinity(Arc::new(KvAffinityTable::with_ttl(Some(
            Duration::from_secs(1800),
        ))))
    }

    #[test]
    fn stage_binding_stays_within_fair_share() {
        let policy = stage_policy();
        let key = affinity_key("s1");
        let workers = decode_pool(&["http://d0", "http://d1"]);

        let first = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((first.index, first.outcome), (0, "bind"));
        assert!(first.binding.is_some());

        // Equal counts preserve locality even if the picker prefers d1.
        workers[0].increment_load();
        workers[1].increment_load();
        let hit = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((hit.index, hit.outcome), (0, "sticky_hit"));
        first.binding.unwrap().release_ref();
        hit.binding.unwrap().release_ref();
    }

    #[test]
    fn stage_binding_rebinds_above_fair_share_and_releases_old_references() {
        let policy = stage_policy();
        let key = affinity_key("s1");
        let workers = decode_pool(&["http://d0", "http://d1", "http://d2"]);
        let first = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        let original = first.binding.unwrap();
        workers[0].increment_load();
        let moved = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((moved.index, moved.outcome), (2, "rebind"));
        let replacement = moved.binding.unwrap();
        assert_eq!(original.in_flight(), 1);
        assert_eq!(replacement.in_flight(), 1);
        original.release_ref();
        assert_eq!(original.in_flight(), 0);
        assert_eq!(replacement.in_flight(), 1);
        replacement.release_ref();
        let hit = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((hit.index, hit.outcome), (2, "sticky_hit"));
        hit.binding.unwrap().release_ref();
    }

    #[test]
    fn decode_without_ttl_uses_minimum_occupancy_without_binding() {
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://d0", "http://d1"]);
        workers[0].increment_load();
        let pick = policy
            .select_decode(&workers, Some(&affinity_key("s1")), None, None, None)
            .unwrap();
        assert_eq!(pick.index, 1);
        assert!(pick.binding.is_none());
        assert!(policy.affinity.is_empty());
    }

    #[test]
    fn stage_binding_expires_after_last_reference_is_released() {
        let policy = KvAwarePolicy::default()
            .with_shared_affinity(Arc::new(KvAffinityTable::with_ttl(Some(Duration::ZERO))));
        let workers = decode_pool(&["http://d0", "http://d1"]);
        let key = affinity_key("s1");
        let first = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        let hit = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!(hit.outcome, "sticky_hit");
        first.binding.unwrap().release_ref();
        hit.binding.unwrap().release_ref();
        let expired = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((expired.index, expired.outcome), (1, "bind"));
        expired.binding.unwrap().release_ref();
    }

    #[test]
    fn stage_binding_accepts_a_single_busy_worker_and_empty_pools_fail_cleanly() {
        let policy = stage_policy();
        let key = affinity_key("s1");
        let workers = decode_pool(&["http://d0"]);
        workers[0].increment_load();
        let pick = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!(pick.index, 0);
        pick.binding.unwrap().release_ref();
        assert!(policy
            .select_decode(&[], Some(&key), None, None, None)
            .is_none());
    }

    #[test]
    fn stage_binding_reselects_on_removal_and_re_registration() {
        let policy = stage_policy();
        let key = affinity_key("s1");
        let workers = decode_pool(&["http://d0", "http://d1"]);
        let pick = policy
            .select_decode(&workers, Some(&key), None, None, None)
            .unwrap();
        assert_eq!(pick.outcome, "bind");

        // The pool shrank to d1: the stale binding must rebind, not fail.
        let shrunk = decode_pool(&["http://d1"]);
        policy.unregister_target("http://d0");
        assert!(!policy.targets.contains_key("http://d0"));
        let rebound = policy
            .select_decode(&shrunk, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((rebound.index, rebound.outcome), (0, "bind"));

        // A re-registered target reports a new registration epoch: the old
        // binding is stale and the stage reselects by its own score.
        let moved = decode_pool(&["http://d0", "http://d1"]);
        policy.register_target("http://d1", target("http://d1", 0));
        moved[0].increment_load();
        let rebind = policy
            .select_decode(&moved, Some(&key), None, None, None)
            .unwrap();
        assert_eq!((rebind.index, rebind.outcome), (1, "bind"));
        policy.unregister_target("http://d0");
        policy.unregister_target("http://d1");
        assert!(policy.targets.is_empty());
    }

    #[test]
    fn stage_binding_without_session_selects_per_request() {
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://d0", "http://d1"]);
        workers[0].increment_load();
        let pick = policy
            .select_decode(&workers, None, None, None, None)
            .unwrap();
        assert_eq!((pick.index, pick.outcome), (1, "no_session"));
        assert!(pick.binding.is_none());
        assert!(policy.affinity.is_empty());
    }

    fn decode_pool(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).to_owned(), WorkerType::Regular))
                    as Arc<dyn Worker>
            })
            .collect()
    }

    // Transfer planning ------------------------------------

    struct FixedLoad(HashMap<RoutableTarget, LoadSample>);
    impl LoadProvider for FixedLoad {
        fn sample(&self, target: &RoutableTarget) -> LoadSample {
            self.0.get(target).copied().unwrap_or_default()
        }
    }

    struct FixedMatches(Vec<TierMatch>);
    impl TieredMatchProvider for FixedMatches {
        fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
            self.0.clone()
        }
    }

    /// One worker (`target`) holds `held` on device. A query matches the full
    /// blocks it shares with `held` from the start, as a chained-hash index
    /// would.
    struct PrefixMatches {
        target: RoutableTarget,
        held: Vec<u32>,
    }
    impl TieredMatchProvider for PrefixMatches {
        fn matches(
            &self,
            tokens: &[u32],
            block_size: u32,
            _: Option<&str>,
            _: u32,
        ) -> Vec<TierMatch> {
            let shared = tokens
                .iter()
                .zip(&self.held)
                .take_while(|(a, b)| a == b)
                .count();
            let blocks = (shared / block_size as usize) as u32;
            if blocks == 0 {
                return Vec::new();
            }
            vec![tier_match(
                &self.target,
                StorageTier::Device,
                &[(0, blocks)],
            )]
        }
    }

    fn transfer_policy() -> crate::policies::PeerFetchRules {
        crate::policies::PeerFetchRules {
            enabled: true,
            min_prefix_blocks: 4,
            require_capability: false,
            transfer_fixed_ms: 0.0,
            ..crate::policies::PeerFetchRules::from(
                &crate::config::types::PeerFetchConfig::default(),
            )
        }
    }

    fn capability(fingerprint: &str) -> TransferCapability {
        TransferCapability {
            can_export: true,
            can_import: true,
            connector: Arc::from("nixl"),
            connector_version: Arc::from("1"),
            layout_fingerprint: Arc::from(fingerprint),
        }
    }

    /// Busy worker `a` holds 16 device blocks (32 tokens) of a 40-token prompt;
    /// idle worker `b` holds nothing. `b` is the pick.
    fn transfer_fixture(
        planner: bool,
    ) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, Vec<RoutableTarget>) {
        transfer_fixture_with_urls(planner, ["http://a", "http://b"])
    }

    fn transfer_fixture_with_urls(
        planner: bool,
        urls: [&str; 2],
    ) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, Vec<RoutableTarget>) {
        let workers: Vec<Arc<dyn Worker>> = urls
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let targets: Vec<_> = workers.iter().map(|w| target(w.url(), 0)).collect();
        let load = FixedLoad(HashMap::from([(
            targets[0].clone(),
            LoadSample {
                active_prefill_tokens: 100_000,
                active_requests: 8,
            },
        )]));
        let params = CostParams {
            block_size: 2,
            ..CostParams::default()
        };
        let mut policy = KvAwarePolicy::with_components(
            Arc::new(FixedMatches(vec![])),
            Arc::new(load),
            vec![Arc::new(MultiplicativeScorer)],
            Arc::new(TemperaturePicker::new(0.0)),
            params,
        );
        if planner {
            policy =
                policy.with_transfer_planner(Arc::new(crate::policies::CostRulePeerFetchPlanner {
                    policy: transfer_policy(),
                }));
        }
        let matches = Arc::new(FixedMatches(vec![tier_match(
            &targets[0],
            StorageTier::Device,
            &[(0, 16)],
        )]));
        for (worker, target) in workers.iter().zip(&targets) {
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("m"),
                    block_size: 2,
                },
                matches.clone(),
            );
        }
        (policy, workers, targets)
    }

    fn transfer_ids() -> Vec<u32> {
        (0..40).collect()
    }

    #[test]
    fn no_planner_leaves_receipts_without_a_transfer() {
        let (policy, workers, _) = transfer_fixture(false);
        let ids = transfer_ids();
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, 1);
        assert!(policy.last_transfer_plan().is_none());
    }

    #[test]
    fn planner_attaches_shadow_plan_without_changing_the_selection() {
        let ids = transfer_ids();
        let (baseline, workers, _) = transfer_fixture(false);
        let expected = baseline
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        release_receipt(&workers, &expected);

        let (policy, workers, targets) = transfer_fixture(true);
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(receipt.worker_index, expected.worker_index);
        assert_eq!(receipt.new_prefill_tokens, expected.new_prefill_tokens);
        assert_eq!(receipt.decision, expected.decision);
        let plan = policy.last_transfer_plan().expect("plan");
        assert_eq!(plan.source, targets[0]);
        assert_eq!(plan.destination, targets[1]);
        assert_eq!(plan.blocks, (0, 16));
        assert_eq!(plan.credited_tokens, 32);
        assert_eq!(plan.plan_id, 1);
        release_receipt(&workers, &receipt);
        let _again = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert_eq!(policy.last_transfer_plan().unwrap().plan_id, 2);
    }

    fn peer_endpoint(engine_id: &str, port: u16) -> PeerEndpoint {
        PeerEndpoint {
            engine_id: Arc::from(engine_id),
            host: Arc::from("10.0.0.1"),
            port,
            tp_size: 1,
            dcp_size: 1,
            pp_size: 1,
        }
    }

    /// The capability recorded for `url`, whatever its source.
    fn capability_of(policy: &KvAwarePolicy, url: &str) -> Option<TransferCapability> {
        policy
            .peers
            .peer_regs
            .get(url)
            .and_then(|reg| reg.capability.clone())
    }

    /// Whether any worker's capability came from an engine record.
    fn any_engine_owned(policy: &KvAwarePolicy) -> bool {
        policy.peers.peer_regs.iter().any(|reg| reg.engine_owned)
    }

    /// Pin `url`'s side-channel host, as `--peer-fetch-capability` would, so a
    /// fixture address that is not the worker URL's host passes the trust check.
    fn pin_host(policy: &KvAwarePolicy, url: &str, host: &str) {
        policy
            .peers
            .trusted_hosts
            .insert(url.to_owned(), Arc::from(host));
    }

    /// Replace only the endpoint of `url`'s record, with a new `Arc` and epoch.
    fn set_endpoint(policy: &KvAwarePolicy, url: &str, endpoint: Option<PeerEndpoint>) {
        let current = policy.peers.peer_regs.get(url).map(|reg| Arc::clone(&reg));
        let capability = current.as_ref().and_then(|reg| reg.capability.clone());
        let engine_owned = current.as_ref().is_some_and(|reg| reg.engine_owned);
        if capability.is_none() && endpoint.is_none() {
            policy.peers.peer_regs.remove(url);
            return;
        }
        policy.peers.peer_regs.insert(
            url.to_owned(),
            Arc::new(PeerRegistration {
                epoch: policy.peers.next_peer_epoch.fetch_add(1, Ordering::AcqRel),
                capability,
                endpoint,
                engine_owned,
            }),
        );
    }

    /// `transfer_fixture` with the planner and active mode on, and `a` (the
    /// source) reporting a peer address.
    fn active_fixture(
        max_inflight: usize,
    ) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, Vec<RoutableTarget>) {
        let (policy, workers, targets) = transfer_fixture(true);
        let policy = policy.with_shared_peer_fetch(max_inflight, Arc::new(AtomicBool::new(true)));
        set_endpoint(&policy, "http://a", Some(peer_endpoint("engine-a", 5600)));
        pin_host(&policy, "http://a", "10.0.0.1");
        (policy, workers, targets)
    }

    fn select(policy: &KvAwarePolicy, workers: &[Arc<dyn Worker>]) -> KvSelection {
        select_as(policy, workers, None, true)
    }

    /// `select_worker_with_qualified_inputs`, keeping the peer fetch grant.
    fn select_as(
        policy: &KvAwarePolicy,
        workers: &[Arc<dyn Worker>],
        cache_salt: Option<&str>,
        allow_transfer_plan: bool,
    ) -> KvSelection {
        let ids = transfer_ids();
        let input = QualifiedKvInput {
            tokens: KvRequestTokens::Shared(Some(&ids)),
            eligibility: None,
            cache_read_fallback: None,
            allow_transfer_plan,
        };
        let identity = SelectionIdentity {
            cache_salt,
            ..Default::default()
        };
        let observation = SelectionObservation::None;
        policy
            .select_worker_inner(workers, input, identity, &[], None, observation)
            .unwrap()
            .0
    }

    #[test]
    fn active_mode_grants_the_sources_address_for_a_plan() {
        let (policy, workers, _) = active_fixture(4);
        let receipt = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some());
        let grant = receipt.peer_fetch.as_ref().expect("grant");
        assert_eq!(grant.endpoint, peer_endpoint("engine-a", 5600));
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
    }

    /// Value of `metric{outcome="<outcome>"}` in a rendered Prometheus exposition.
    fn outcome_count(
        handle: &metrics_exporter_prometheus::PrometheusHandle,
        metric: &str,
        outcome: &str,
    ) -> u64 {
        let label = format!("outcome=\"{outcome}\"");
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(metric) && line.contains(&label))
            .and_then(|line| line.rsplit(' ').next())
            .map_or(0, |value| value.parse().expect("counter value"))
    }

    const PLANS_TOTAL: &str = "vllm_router_peer_fetch_plans_total";
    const REQUESTS_TOTAL: &str = "vllm_router_peer_fetch_requests_total";

    #[test]
    fn grpc_destination_plans_but_takes_no_slot() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (policy, workers, _) = transfer_fixture_with_urls(true, ["http://a", "grpc://b"]);
        let policy = policy.with_shared_peer_fetch(4, Arc::new(AtomicBool::new(true)));
        set_endpoint(&policy, "http://a", Some(peer_endpoint("engine-a", 5600)));
        let receipt = select(&policy, &workers);
        assert_eq!(receipt.worker_index, 1, "grpc worker is the destination");
        assert!(policy.last_transfer_plan().is_some());
        assert!(receipt.peer_fetch.is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(
            outcome_count(&handle, REQUESTS_TOTAL, "grpc_destination"),
            1
        );
    }

    /// A salted request skips the KV lookup, so the destination's residency is
    /// unknown, not empty: the planner must report `unknown_destination_input`
    /// rather than reason from an empty hit list (`no_peer` and friends).
    #[test]
    fn salted_request_reports_unknown_destination_input() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (policy, workers, _) = active_fixture(4);
        let receipt = select_as(&policy, &workers, Some("tenant"), true);
        assert!(receipt.peer_fetch.is_none());
        assert!(policy.last_transfer_plan().is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(
            outcome_count(&handle, PLANS_TOTAL, "unknown_destination_input"),
            1
        );

        // An empty salt is no salt: the same request is planned.
        let _ = select_as(&policy, &workers, Some(""), true);
        assert!(policy.last_transfer_plan().is_some());
    }

    #[test]
    fn shadow_mode_never_grants_even_with_an_address() {
        let (policy, workers, _) = transfer_fixture(true);
        set_endpoint(&policy, "http://a", Some(peer_endpoint("engine-a", 5600)));
        let receipt = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some());
        assert!(receipt.peer_fetch.is_none());
        assert!(!policy.peer_fetch_enabled());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
    }

    #[test]
    fn active_mode_without_a_source_address_plans_but_does_not_grant() {
        let (policy, workers, _) = active_fixture(4);
        set_endpoint(&policy, "http://a", None);
        let receipt = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some());
        assert!(receipt.peer_fetch.is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
    }

    /// An engine record for `fingerprint` reachable at `engine_id`:`port`.
    fn engine_record(engine_id: &str, fingerprint: &str, port: u16) -> PeerLookupRecord {
        PeerLookupRecord {
            engine_id: engine_id.into(),
            ..peer_record(fingerprint, port)
        }
    }

    /// Active policy whose source `a` and destination `b` both hold engine
    /// records, applied through the public API.
    fn planned_grant_fixture() -> (KvAwarePolicy, Vec<Arc<dyn Worker>>) {
        let (policy, workers, _) = transfer_fixture(true);
        let policy = policy.with_shared_peer_fetch(4, Arc::new(AtomicBool::new(true)));
        policy.apply_peer_lookup("http://a", Some(&engine_record("engine-a", "fp", 5600)));
        policy.apply_peer_lookup("http://b", Some(&engine_record("engine-b", "fp", 5700)));
        pin_host(&policy, "http://a", "10.0.0.5");
        (policy, workers)
    }

    /// Plan the picked destination (`b`) through the production planner and
    /// return the plan with the registrations it saw.
    fn plan_for_grant<'w>(
        policy: &KvAwarePolicy,
        workers: &'w [Arc<dyn Worker>],
    ) -> (PeerFetchPlan, PlannedPeers<'w>) {
        plan_for_grant_at(policy, workers, "http://b")
    }

    /// [`plan_for_grant`] with the destination at `destination_url`.
    fn plan_for_grant_at<'w>(
        policy: &KvAwarePolicy,
        workers: &'w [Arc<dyn Worker>],
        destination_url: &str,
    ) -> (PeerFetchPlan, PlannedPeers<'w>) {
        let ids = transfer_ids();
        let plan = policy
            .prepare_selection(
                workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(&ids)),
                    eligibility: None,
                    allow_transfer_plan: true,
                    cache_read_fallback: None,
                },
                &SelectionIdentity::default(),
                false,
                false,
                false,
            )
            .expect("snapshot");
        let candidates = policy.candidate_views(workers, &plan);
        let position = plan
            .healthy
            .iter()
            .position(|&index| workers[index].url() == destination_url)
            .expect("destination");
        policy
            .plan_transfer_for_pick(PlanInputs {
                planner: policy.transfer_planner.as_deref().expect("planner"),
                workers,
                plan: &plan,
                candidates: &candidates,
                position,
                used_binding: false,
                excluded: &|_| false,
            })
            .expect("plan")
    }

    /// `registration_changed` count in a rendered Prometheus exposition.
    fn registration_changed_count(handle: &metrics_exporter_prometheus::PrometheusHandle) -> u64 {
        handle
            .render()
            .lines()
            .find(|line| {
                line.starts_with("vllm_router_peer_fetch_requests_total")
                    && line.contains("outcome=\"registration_changed\"")
            })
            .and_then(|line| line.rsplit(' ').next())
            .map_or(0, |value| value.parse().expect("counter value"))
    }

    /// The grant must refuse: no grant, no slot on `a`, and exactly one
    /// `registration_changed` count.
    fn assert_grant_refused_as_changed(
        policy: &KvAwarePolicy,
        transfer: &PeerFetchPlan,
        planned: &PlannedPeers<'_>,
    ) {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        assert_eq!(registration_changed_count(&handle), 0);
        assert!(policy.peer_fetch_grant(transfer, planned, false).is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(registration_changed_count(&handle), 1);
    }

    #[test]
    fn grant_skips_when_source_endpoint_changed_after_planning() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        // The engine restarted: new engine id and port, same layout.
        policy.apply_peer_lookup("http://a", Some(&engine_record("a-rank0", "fp", 5601)));
        assert_grant_refused_as_changed(&policy, &transfer, &planned);
    }

    #[test]
    fn grant_skips_when_source_capability_changed_after_planning() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        policy.register_transfer_capability("http://a", capability("other-layout"));
        assert_grant_refused_as_changed(&policy, &transfer, &planned);
    }

    #[test]
    fn grant_skips_when_source_was_reregistered_after_planning() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        let epoch = policy.peers.peer_regs.get("http://a").unwrap().epoch;
        let generation = policy.targets.get("http://a").unwrap().generation;
        // Same target, same record: only the generation moves.
        policy.register_target("http://a", transfer.source.clone());
        assert_eq!(policy.peers.peer_regs.get("http://a").unwrap().epoch, epoch);
        assert!(policy.targets.get("http://a").unwrap().generation > generation);
        assert_grant_refused_as_changed(&policy, &transfer, &planned);
    }

    #[test]
    fn grant_skips_when_destination_record_changed_after_planning() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        policy.apply_peer_lookup("http://b", Some(&engine_record("b-new", "fp-new", 5800)));
        assert_grant_refused_as_changed(&policy, &transfer, &planned);
    }

    /// Selection plans outside the lock, so the source can unregister between
    /// the snapshot and the grant. Driving that interleaving deterministically
    /// is impractical, so this calls the grant directly on a plan made earlier,
    /// after the source was unregistered: no grant, no limiter slot.
    #[test]
    fn grant_skips_when_source_unregistered_after_planning() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        policy.unregister_target("http://a");
        assert_grant_refused_as_changed(&policy, &transfer, &planned);
    }

    #[test]
    fn grant_uses_the_planned_endpoint_when_nothing_changed() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        let grant = policy
            .peer_fetch_grant(&transfer, &planned, false)
            .expect("grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-a");
        assert_eq!(grant.endpoint.port, 5600);
        assert_eq!(
            Some(grant.endpoint.clone()),
            planned.sources[0]
                .1
                .registration
                .as_ref()
                .and_then(|reg| reg.endpoint.clone())
        );
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
    }

    #[test]
    fn grant_survives_an_identical_record_being_reapplied() {
        let (policy, workers) = planned_grant_fixture();
        let (transfer, planned) = plan_for_grant(&policy, &workers);
        let epoch = policy.peers.peer_regs.get("http://a").unwrap().epoch;
        policy.apply_peer_lookup("http://a", Some(&engine_record("engine-a", "fp", 5600)));
        assert_eq!(policy.peers.peer_regs.get("http://a").unwrap().epoch, epoch);
        let grant = policy
            .peer_fetch_grant(&transfer, &planned, false)
            .expect("grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-a");
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
    }

    /// Active policy over `a`, `b` and `c`. `a` and `b` are busy and hold 16
    /// and 12 device blocks of a 40-token prompt, so `a` ranks first as a
    /// source; idle `c` holds nothing and is the pick. All three report an
    /// engine record, and `a` and `b` report the pinned side-channel host.
    fn fallback_fixture(max_inflight: usize) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>) {
        let workers: Vec<Arc<dyn Worker>> = ["http://a", "http://b", "http://c"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let targets: Vec<_> = workers.iter().map(|w| target(w.url(), 0)).collect();
        let busy = LoadSample {
            active_prefill_tokens: 100_000,
            active_requests: 8,
        };
        let load = FixedLoad(HashMap::from([
            (targets[0].clone(), busy),
            (targets[1].clone(), busy),
        ]));
        let policy = KvAwarePolicy::with_components(
            Arc::new(FixedMatches(vec![])),
            Arc::new(load),
            vec![Arc::new(MultiplicativeScorer)],
            Arc::new(TemperaturePicker::new(0.0)),
            CostParams {
                block_size: 2,
                ..CostParams::default()
            },
        )
        .with_transfer_planner(Arc::new(crate::policies::CostRulePeerFetchPlanner {
            policy: transfer_policy(),
        }))
        .with_shared_peer_fetch(max_inflight, Arc::new(AtomicBool::new(true)));
        let matches = Arc::new(FixedMatches(vec![
            tier_match(&targets[0], StorageTier::Device, &[(0, 16)]),
            tier_match(&targets[1], StorageTier::Device, &[(0, 12)]),
        ]));
        for (worker, target) in workers.iter().zip(&targets) {
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("m"),
                    block_size: 2,
                },
                matches.clone(),
            );
        }
        for (url, engine) in [("a", "engine-a"), ("b", "engine-b"), ("c", "engine-c")] {
            policy.apply_peer_lookup(
                &format!("http://{url}"),
                Some(&engine_record(engine, "fp", 5600)),
            );
        }
        pin_host(&policy, "http://a", "10.0.0.5");
        pin_host(&policy, "http://b", "10.0.0.5");
        (policy, workers)
    }

    /// Plan the fallback fixture's pick (`c`) and check the ranking.
    fn plan_fallback<'w>(
        policy: &KvAwarePolicy,
        workers: &'w [Arc<dyn Worker>],
    ) -> (PeerFetchPlan, PlannedPeers<'w>) {
        let (transfer, planned) = plan_for_grant_at(policy, workers, "http://c");
        let urls: Vec<_> = planned.sources.iter().map(|(_, peer)| peer.url).collect();
        assert_eq!(urls, ["http://a", "http://b"]);
        assert_eq!(transfer.source, planned.sources[0].0.source);
        assert!(planned
            .sources
            .iter()
            .all(|(plan, _)| plan.plan_id == transfer.plan_id));
        (transfer, planned)
    }

    /// Run `grant` against a fresh recorder and return its result with a
    /// counter reader for the request outcomes.
    fn grant_with_counts(
        policy: &KvAwarePolicy,
        transfer: &PeerFetchPlan,
        planned: &PlannedPeers<'_>,
    ) -> (Option<PeerFetchGrant>, Vec<(&'static str, u64)>) {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let grant = policy.peer_fetch_grant(transfer, planned, false);
        let counts = [
            "registration_changed",
            "no_peer_endpoint",
            "untrusted_endpoint",
            "inflight_cap",
        ]
        .map(|label| (label, outcome_count(&handle, REQUESTS_TOTAL, label)))
        .to_vec();
        (grant, counts)
    }

    fn count_of(counts: &[(&'static str, u64)], label: &str) -> u64 {
        counts
            .iter()
            .find(|(name, _)| *name == label)
            .expect("label")
            .1
    }

    fn assert_no_failure_recorded(counts: &[(&'static str, u64)]) {
        assert!(counts.iter().all(|(_, count)| *count == 0), "{counts:?}");
    }

    #[test]
    fn grant_falls_back_to_the_next_source_when_the_top_one_is_at_its_cap() {
        let (policy, workers) = fallback_fixture(1);
        let (transfer, planned) = plan_fallback(&policy, &workers);
        let _held = policy
            .peer_fetch
            .as_ref()
            .unwrap()
            .limiter
            .try_acquire("http://a")
            .expect("slot");
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        let grant = grant.expect("fallback grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-b");
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
        assert_eq!(policy.peer_fetch_inflight("http://b"), 1);
        assert_no_failure_recorded(&counts);
    }

    #[test]
    fn grant_records_the_cap_once_when_every_source_is_at_it() {
        let (policy, workers) = fallback_fixture(1);
        let (transfer, planned) = plan_fallback(&policy, &workers);
        let limiter = &policy.peer_fetch.as_ref().unwrap().limiter;
        let _held_a = limiter.try_acquire("http://a").expect("slot");
        let _held_b = limiter.try_acquire("http://b").expect("slot");
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        assert!(grant.is_none());
        assert_eq!(count_of(&counts, "inflight_cap"), 1);
        assert_eq!(
            counts.iter().map(|(_, count)| count).sum::<u64>(),
            1,
            "{counts:?}"
        );
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
        assert_eq!(policy.peer_fetch_inflight("http://b"), 1);
    }

    #[test]
    fn grant_falls_back_when_the_top_sources_registration_changed() {
        let (policy, workers) = fallback_fixture(4);
        let (transfer, planned) = plan_fallback(&policy, &workers);
        policy.apply_peer_lookup("http://a", Some(&engine_record("a-rank0", "fp", 5601)));
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        let grant = grant.expect("fallback grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-b");
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(policy.peer_fetch_inflight("http://b"), 1);
        assert_no_failure_recorded(&counts);
    }

    #[test]
    fn grant_falls_back_when_the_top_source_has_no_endpoint() {
        let (policy, workers) = fallback_fixture(4);
        set_endpoint(&policy, "http://a", None);
        let (transfer, planned) = plan_fallback(&policy, &workers);
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        let grant = grant.expect("fallback grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-b");
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_no_failure_recorded(&counts);
    }

    #[test]
    fn grant_falls_back_when_the_top_sources_endpoint_is_untrusted() {
        let (policy, workers) = fallback_fixture(4);
        set_endpoint(
            &policy,
            "http://a",
            Some(PeerEndpoint {
                host: Arc::from("10.0.0.9"),
                ..peer_endpoint("engine-a", 5600)
            }),
        );
        let (transfer, planned) = plan_fallback(&policy, &workers);
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        let grant = grant.expect("fallback grant");
        assert_eq!(&*grant.endpoint.engine_id, "engine-b");
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(policy.peer_fetch_inflight("http://b"), 1);
        assert_no_failure_recorded(&counts);
    }

    #[test]
    fn grant_records_the_top_sources_failure_when_no_source_is_usable() {
        let (policy, workers) = fallback_fixture(1);
        // Top source untrusted, second at its cap: the top source's label wins.
        set_endpoint(
            &policy,
            "http://a",
            Some(PeerEndpoint {
                host: Arc::from("10.0.0.9"),
                ..peer_endpoint("engine-a", 5600)
            }),
        );
        let (transfer, planned) = plan_fallback(&policy, &workers);
        let _held = policy
            .peer_fetch
            .as_ref()
            .unwrap()
            .limiter
            .try_acquire("http://b")
            .expect("slot");
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        assert!(grant.is_none());
        assert_eq!(count_of(&counts, "untrusted_endpoint"), 1);
        assert_eq!(count_of(&counts, "inflight_cap"), 0);
    }

    #[test]
    fn grant_checks_the_destination_before_trying_any_source() {
        let (policy, workers) = fallback_fixture(1);
        let (transfer, planned) = plan_fallback(&policy, &workers);
        // Both sources are at their cap: were they tried first, `inflight_cap`
        // would be the recorded failure.
        let limiter = &policy.peer_fetch.as_ref().unwrap().limiter;
        let _held_a = limiter.try_acquire("http://a").expect("slot");
        let _held_b = limiter.try_acquire("http://b").expect("slot");
        policy.apply_peer_lookup("http://c", Some(&engine_record("c-new", "fp-new", 5800)));
        let (grant, counts) = grant_with_counts(&policy, &transfer, &planned);
        assert!(grant.is_none());
        assert_eq!(count_of(&counts, "registration_changed"), 1);
        assert_eq!(count_of(&counts, "inflight_cap"), 0);
        assert_eq!(
            counts.iter().map(|(_, count)| count).sum::<u64>(),
            1,
            "{counts:?}"
        );
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);
        assert_eq!(policy.peer_fetch_inflight("http://b"), 1);
    }

    #[test]
    fn several_qualifying_sources_record_the_plan_metrics_once() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (policy, workers) = fallback_fixture(4);
        let receipt = select(&policy, &workers);
        assert_eq!(receipt.worker_index, 2, "c is the destination");
        assert_eq!(outcome_count(&handle, PLANS_TOTAL, "planned"), 1);
        let rendered = handle.render();
        let count_of_series = |prefix: &str, label: Option<&str>| -> u64 {
            rendered
                .lines()
                .find(|line| {
                    line.starts_with(prefix) && label.is_none_or(|label| line.contains(label))
                })
                .and_then(|line| line.rsplit(' ').next())
                .map_or(0, |value| value.parse::<f64>().expect("count") as u64)
        };
        assert_eq!(
            count_of_series("vllm_router_peer_fetch_estimated_saved_ms_count", None),
            1
        );
        for path in ["fetch", "wait"] {
            assert_eq!(
                count_of_series(
                    "vllm_router_peer_fetch_estimated_cost_ms_count",
                    Some(&format!("path=\"{path}\""))
                ),
                1,
                "{path}"
            );
        }
    }

    #[test]
    fn register_worker_binds_generation_and_record_together() {
        let (policy, workers, targets) = transfer_fixture(true);
        let policy = policy.with_shared_peer_fetch(4, Arc::new(AtomicBool::new(true)));
        let mut info = peer_info(&[(0, engine_record("engine-a", "fp", 5600))]);
        info.cache_key = Some(CacheKey {
            model: Arc::from("m"),
            block_size: 2,
        });
        KvAwareOps::register_worker(
            &policy,
            workers[0].as_ref(),
            Some(&info),
            Some(Arc::new(FixedMatches(vec![tier_match(
                &targets[0],
                StorageTier::Device,
                &[(0, 16)],
            )]))),
        );
        let ids = transfer_ids();
        let plan = policy
            .prepare_selection(
                &workers,
                QualifiedKvInput {
                    tokens: KvRequestTokens::Shared(Some(&ids)),
                    eligibility: None,
                    allow_transfer_plan: true,
                    cache_read_fallback: None,
                },
                &SelectionIdentity::default(),
                false,
                false,
                false,
            )
            .expect("snapshot");
        let position = plan
            .healthy
            .iter()
            .position(|&index| workers[index].url() == "http://a")
            .expect("registered worker");
        assert_eq!(
            plan.bindings[position].generation,
            policy.targets.get("http://a").unwrap().generation
        );
        let current = Arc::clone(&policy.peers.peer_regs.get("http://a").expect("record"));
        assert_eq!(&*current.endpoint.as_ref().unwrap().engine_id, "engine-a");
        // The planner clones the same Arc the registration stored.
        let (_, planned) = plan_for_grant(&policy, &workers);
        assert_eq!(
            planned.sources[0].1.generation,
            policy.targets.get("http://a").unwrap().generation
        );
        assert!(Arc::ptr_eq(
            planned.sources[0].1.registration.as_ref().expect("planned"),
            &current
        ));
    }

    #[test]
    fn a_request_that_skips_transfer_keeps_its_worker_but_takes_no_permit() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let (policy, workers, _) = active_fixture(1);
        let skipped = select_as(&policy, &workers, None, false);
        assert!(skipped.peer_fetch.is_none());
        assert!(policy.last_transfer_plan().is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        assert_eq!(outcome_count(&handle, PLANS_TOTAL, "prompt_logprobs"), 1);

        // Same worker as a request that may fetch, and the cap is still free.
        let fetching = select(&policy, &workers);
        assert_eq!(fetching.worker_index, skipped.worker_index);
        assert!(fetching.peer_fetch.is_some());
    }

    /// Active policy over two workers at real hosts, with source `a` reporting
    /// a side channel on `reported_host`.
    fn trust_fixture(reported_host: &str) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>) {
        let (policy, workers, _) =
            transfer_fixture_with_urls(true, ["http://10.0.0.1:8000", "http://10.0.0.2:8000"]);
        let policy = policy.with_shared_peer_fetch(4, Arc::new(AtomicBool::new(true)));
        set_endpoint(
            &policy,
            "http://10.0.0.1:8000",
            Some(PeerEndpoint {
                host: Arc::from(reported_host),
                ..peer_endpoint("engine-a", 5600)
            }),
        );
        (policy, workers)
    }

    /// Select once and return the grant (if any), the source's slots and the
    /// `untrusted_endpoint` count.
    fn trust_outcome(
        policy: &KvAwarePolicy,
        workers: &[Arc<dyn Worker>],
    ) -> (Option<PeerFetchGrant>, usize, u64) {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let receipt = select(policy, workers);
        assert!(policy.last_transfer_plan().is_some(), "the pair is planned");
        (
            receipt.peer_fetch,
            policy.peer_fetch_inflight("http://10.0.0.1:8000"),
            outcome_count(&handle, REQUESTS_TOTAL, "untrusted_endpoint"),
        )
    }

    #[test]
    fn grant_needs_the_reported_host_to_be_the_worker_url_host() {
        let (policy, workers) = trust_fixture("10.0.0.1");
        let (grant, slots, untrusted) = trust_outcome(&policy, &workers);
        assert_eq!(&*grant.expect("grant").endpoint.host, "10.0.0.1");
        assert_eq!((slots, untrusted), (1, 0));

        let (policy, workers) = trust_fixture("10.0.0.9");
        let (grant, slots, untrusted) = trust_outcome(&policy, &workers);
        assert!(grant.is_none());
        assert_eq!((slots, untrusted), (0, 1));
    }

    #[test]
    fn a_pinned_host_replaces_the_worker_url_host() {
        let pinned = |reported: &str, pin: &str| {
            let (policy, workers) = trust_fixture(reported);
            // Through the production path: a static capability with a pin.
            policy.register_static_capabilities([(
                "http://10.0.0.1:8000".to_owned(),
                (capability("fp"), Some(Arc::from(pin))),
            )]);
            trust_outcome(&policy, &workers)
        };
        // A side channel on another NIC, pinned by the operator: fetched.
        let (grant, slots, untrusted) = pinned("192.168.7.1", "192.168.7.1");
        assert!(grant.is_some());
        assert_eq!((slots, untrusted), (1, 0));
        // With a pin, the worker URL's host is no longer enough.
        let (grant, slots, untrusted) = pinned("10.0.0.1", "192.168.7.1");
        assert!(grant.is_none());
        assert_eq!((slots, untrusted), (0, 1));
    }

    #[test]
    fn a_pin_survives_unregister() {
        let (policy, _) = trust_fixture("192.168.7.1");
        policy.register_static_capabilities([(
            "http://10.0.0.1:8000".to_owned(),
            (capability("fp"), Some(Arc::from("192.168.7.1"))),
        )]);
        policy.unregister_target("http://10.0.0.1:8000");
        assert_eq!(
            policy
                .peers
                .trusted_hosts
                .get("http://10.0.0.1:8000")
                .as_deref()
                .map(|h| &**h),
            Some("192.168.7.1")
        );
    }

    #[test]
    fn shadow_mode_ignores_an_untrusted_host() {
        let (policy, workers, _) =
            transfer_fixture_with_urls(true, ["http://10.0.0.1:8000", "http://10.0.0.2:8000"]);
        set_endpoint(
            &policy,
            "http://10.0.0.1:8000",
            Some(PeerEndpoint {
                host: Arc::from("10.0.0.9"),
                ..peer_endpoint("engine-a", 5600)
            }),
        );
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let receipt = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some());
        assert!(receipt.peer_fetch.is_none());
        assert_eq!(
            outcome_count(&handle, REQUESTS_TOTAL, "untrusted_endpoint"),
            0
        );
    }

    #[test]
    fn the_endpoint_is_the_sources_not_the_destinations() {
        let (policy, workers, _) = active_fixture(4);
        set_endpoint(&policy, "http://b", Some(peer_endpoint("engine-b", 5700)));
        let receipt = select(&policy, &workers);
        assert_eq!(receipt.worker_index, 1, "b is the destination");
        assert_eq!(
            receipt
                .peer_fetch
                .as_ref()
                .unwrap()
                .endpoint
                .engine_id
                .as_ref(),
            "engine-a"
        );
    }

    #[test]
    fn the_in_flight_cap_holds_until_the_receipt_is_dropped() {
        let (policy, workers, _) = active_fixture(1);
        let first = select(&policy, &workers);
        assert!(first.peer_fetch.is_some());

        // Over the cap: still planned, but no grant.
        let second = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some());
        assert!(second.peer_fetch.is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 1);

        drop(first);
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);
        let third = select(&policy, &workers);
        assert!(third.peer_fetch.is_some());
    }

    #[test]
    fn kill_switch_returns_to_shadow_and_back() {
        let (policy, workers, _) = active_fixture(4);
        assert!(policy.peer_fetch_enabled());

        assert!(!policy.set_peer_fetch_enabled(false));
        let receipt = select(&policy, &workers);
        assert!(policy.last_transfer_plan().is_some(), "planning continues");
        assert!(receipt.peer_fetch.is_none());
        assert_eq!(policy.peer_fetch_inflight("http://a"), 0);

        assert!(policy.set_peer_fetch_enabled(true));
        assert!(select(&policy, &workers).peer_fetch.is_some());
    }

    #[test]
    fn a_policy_not_built_active_cannot_be_switched_on() {
        let (policy, _, _) = transfer_fixture(true);
        assert!(!policy.set_peer_fetch_enabled(true));
        assert!(!policy.peer_fetch_enabled());
    }

    /// Busy worker `a` holds all of `a_prompt` in a real index; idle `b` holds
    /// nothing. Each worker is asked about its own entry in `inputs`.
    fn per_worker_transfer_fixture(
        a_prompt: &[u32],
    ) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, Vec<RoutableTarget>) {
        let workers: Vec<Arc<dyn Worker>> = ["http://a", "http://b"]
            .iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).into(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let targets: Vec<_> = workers.iter().map(|w| target(w.url(), 0)).collect();
        let load = FixedLoad(HashMap::from([(
            targets[0].clone(),
            LoadSample {
                active_prefill_tokens: 100_000,
                active_requests: 8,
            },
        )]));
        let provider = Arc::new(PrefixMatches {
            target: targets[0].clone(),
            held: a_prompt.to_vec(),
        });
        let policy = KvAwarePolicy::with_components(
            provider.clone(),
            Arc::new(load),
            vec![Arc::new(MultiplicativeScorer)],
            Arc::new(TemperaturePicker::new(0.0)),
            CostParams {
                block_size: 2,
                ..CostParams::default()
            },
        )
        .with_transfer_planner(Arc::new(crate::policies::CostRulePeerFetchPlanner {
            policy: transfer_policy(),
        }));
        for (worker, target) in workers.iter().zip(&targets) {
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("m"),
                    block_size: 2,
                },
                provider.clone(),
            );
        }
        (policy, workers, targets)
    }

    /// 40-token prompt that shares its first `shared_tokens` tokens with
    /// `transfer_ids()` and diverges afterwards.
    fn diverging_ids(shared_tokens: usize) -> Vec<u32> {
        (0..40u32)
            .map(|i| {
                if (i as usize) < shared_tokens {
                    i
                } else {
                    1000 + i
                }
            })
            .collect()
    }

    fn per_worker_transfer(
        a_prompt: Vec<u32>,
        b_prompt: Option<Vec<u32>>,
    ) -> (
        KvSelectionReceipt,
        Vec<RoutableTarget>,
        Option<PeerFetchPlan>,
    ) {
        let (policy, workers, targets) = per_worker_transfer_fixture(&a_prompt);
        let mut inputs = WorkerTokenInputs::new();
        inputs.insert(workers[0].base_url().into(), Arc::from(vec![a_prompt]));
        if let Some(prompt) = b_prompt {
            inputs.insert(workers[1].base_url().into(), Arc::from(vec![prompt]));
        }
        let receipt = policy
            .select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        (receipt, targets, policy.last_transfer_plan())
    }

    #[test]
    fn per_worker_plan_credits_only_the_shared_part_of_the_destination_prompt() {
        // `a` caches its whole 20-block prompt; `b`'s prompt shares 6 blocks.
        let (receipt, targets, plan) = per_worker_transfer(transfer_ids(), Some(diverging_ids(12)));
        assert_eq!(receipt.worker_index, 1);
        let plan = plan.expect("shared part is planned");
        assert_eq!(plan.source, targets[0]);
        assert_eq!(plan.destination, targets[1]);
        assert_eq!(plan.blocks, (0, 6));
        assert_eq!(plan.credited_tokens, 12);

        // Only 3 shared blocks: below `min_prefix_blocks`, so no plan.
        let (receipt, _, plan) = per_worker_transfer(transfer_ids(), Some(diverging_ids(6)));
        assert_eq!(receipt.worker_index, 1);
        assert!(plan.is_none());

        // Fully disjoint prompts: nothing to fetch.
        let (receipt, _, plan) = per_worker_transfer(transfer_ids(), Some(diverging_ids(0)));
        assert_eq!(receipt.worker_index, 1);
        assert!(plan.is_none());
    }

    #[test]
    fn per_worker_identical_prompts_plan_like_shared_tokens() {
        let (receipt, targets, plan) = per_worker_transfer(transfer_ids(), Some(transfer_ids()));
        assert_eq!(receipt.worker_index, 1);
        let plan = plan.expect("plan");
        assert_eq!(plan.source, targets[0]);
        assert_eq!(plan.blocks, (0, 20));
        assert_eq!(plan.credited_tokens, 39);
    }

    #[test]
    fn per_worker_destination_without_a_prompt_gets_no_plan() {
        let (receipt, _, plan) = per_worker_transfer(transfer_ids(), None);
        assert_eq!(receipt.worker_index, 1);
        assert!(plan.is_none());
    }

    #[test]
    fn shadow_plan_requires_registered_capabilities_when_configured() {
        let ids = transfer_ids();
        let (mut policy, workers, _) = transfer_fixture(true);
        policy =
            policy.with_transfer_planner(Arc::new(crate::policies::CostRulePeerFetchPlanner {
                policy: crate::policies::PeerFetchRules {
                    require_capability: true,
                    ..transfer_policy()
                },
            }));
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert!(policy.last_transfer_plan().is_none());
        release_receipt(&workers, &receipt);

        policy.register_transfer_capability("http://a", capability("x"));
        policy.register_transfer_capability("http://b", capability("x"));
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert!(policy.last_transfer_plan().is_some());
        release_receipt(&workers, &receipt);

        policy.register_transfer_capability("http://b", capability("y"));
        let receipt = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
            .unwrap();
        assert!(policy.last_transfer_plan().is_none());
        release_receipt(&workers, &receipt);

        // Static capabilities are operator config and survive unregister.
        policy.unregister_target("http://a");
        assert!(capability_of(&policy, "http://a").is_some());
        assert!(capability_of(&policy, "http://b").is_some());
    }

    #[test]
    fn static_capability_survives_unregister_and_reregister() {
        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://a".into(), WorkerType::Regular));
        KvAwareOps::register_worker(&policy, worker.as_ref(), None, None);
        policy.register_transfer_capability("http://a", capability("static"));

        policy.unregister_target("http://a");
        assert_eq!(
            &*capability_of(&policy, "http://a")
                .unwrap()
                .layout_fingerprint,
            "static"
        );

        KvAwareOps::register_worker(&policy, worker.as_ref(), None, None);
        assert!(capability_of(&policy, "http://a").is_some());
        assert!(!any_engine_owned(&policy));
    }

    #[test]
    fn engine_capability_is_removed_on_unregister() {
        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://a".into(), WorkerType::Regular));
        KvAwareOps::register_worker(
            &policy,
            worker.as_ref(),
            Some(&peer_info(&[(0, peer_record("engine", 5600))])),
            None,
        );
        assert!(capability_of(&policy, "http://a").is_some());

        policy.unregister_target("http://a");
        assert!(capability_of(&policy, "http://a").is_none());
        assert!(!any_engine_owned(&policy));
    }

    #[test]
    fn session_binding_and_missing_tokens_skip_the_planner() {
        let ids = transfer_ids();
        let (policy, workers, _) = transfer_fixture(true);
        let key = affinity_key("session-a");
        let first = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, Some(&key), &[])
            .unwrap();
        assert!(policy.last_transfer_plan().is_some());
        release_receipt(&workers, &first);
        let second = policy
            .select_worker_with_receipt(&workers, Some(&ids), None, None, Some(&key), &[])
            .unwrap();
        assert_eq!(second.worker_index, first.worker_index);
        assert!(policy.last_transfer_plan().is_none());
        release_receipt(&workers, &second);

        let load_only = policy
            .select_worker_with_receipt(&workers, None, None, None, None, &[])
            .unwrap();
        assert!(policy.last_transfer_plan().is_none());
        release_receipt(&workers, &load_only);
    }

    fn kv_aware_config(
        peer_fetch: Option<crate::config::types::PeerFetchConfig>,
    ) -> crate::config::PolicyConfig {
        crate::config::PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
            peer_fetch: peer_fetch.map(Box::new),
        }
    }

    fn transfer_block(
        mode: crate::config::types::PeerFetchMode,
    ) -> crate::config::types::PeerFetchConfig {
        crate::config::types::PeerFetchConfig {
            mode,
            min_prefix_blocks: 4,
            transfer_fixed_ms: 0.0,
            // The fixture registers no capabilities, so shadow plans on cache
            // identity alone; active mode cannot drop the check.
            ignore_capability: mode == crate::config::types::PeerFetchMode::Shadow,
            ..Default::default()
        }
    }

    fn built_policy(
        config: &crate::config::PolicyConfig,
    ) -> Arc<dyn crate::policies::LoadBalancingPolicy> {
        crate::policies::PolicyFactory::create_from_config(config, None)
    }

    #[test]
    fn factory_builds_a_planner_only_for_shadow_mode() {
        use crate::config::types::PeerFetchMode::{Off, Shadow};
        for (config, expect_planner) in [
            (kv_aware_config(None), false),
            (kv_aware_config(Some(transfer_block(Off))), false),
            (kv_aware_config(Some(transfer_block(Shadow))), true),
        ] {
            let policy = built_policy(&config);
            let policy = policy.as_any().downcast_ref::<KvAwarePolicy>().unwrap();
            assert_eq!(policy.transfer_planner.is_some(), expect_planner);
        }

        // The registry path shares the helper.
        let registry_policy =
            crate::policies::PolicyRegistry::new(kv_aware_config(Some(transfer_block(Shadow))))
                .get_default_policy();
        let registry_policy = registry_policy
            .as_any()
            .downcast_ref::<KvAwarePolicy>()
            .unwrap();
        assert!(registry_policy.transfer_planner.is_some());
    }

    #[test]
    fn configured_capabilities_reach_the_policy_only_in_shadow_mode() {
        use crate::config::types::PeerFetchMode::{Off, Shadow};
        let capabilities = HashMap::from([(
            "http://a".to_string(),
            crate::config::types::StaticTransferCapability {
                can_export: true,
                can_import: false,
                connector: "nixl".into(),
                connector_version: "1".into(),
                layout_fingerprint: "fp".into(),
                side_channel_host: None,
            },
        )]);
        for (mode, expected) in [(Shadow, true), (Off, false)] {
            let mut block = transfer_block(mode);
            block.capabilities = capabilities.clone();
            let policy = built_policy(&kv_aware_config(Some(block)));
            let policy = policy.as_any().downcast_ref::<KvAwarePolicy>().unwrap();
            let registered = capability_of(policy, "http://a");
            assert_eq!(registered.is_some(), expected);
            if let Some(capability) = registered {
                assert!(capability.can_export && !capability.can_import);
                assert_eq!(&*capability.layout_fingerprint, "fp");
            }
        }
    }

    #[test]
    fn shadow_mode_from_config_picks_exactly_what_off_picks() {
        use crate::config::types::PeerFetchMode::{Off, Shadow};
        let ids = transfer_ids();
        let mut picks = Vec::new();
        for mode in [Off, Shadow] {
            let (base, workers, _) = transfer_fixture(false);
            let policy = crate::policies::PolicyFactory::apply_peer_fetch_config(
                base,
                Some(&transfer_block(mode)),
                &Arc::new(AtomicBool::new(true)),
            );
            let mut sequence = Vec::new();
            for _ in 0..3 {
                let receipt = policy
                    .select_worker_with_receipt(&workers, Some(&ids), None, None, None, &[])
                    .unwrap();
                sequence.push((
                    receipt.worker_index,
                    receipt.new_prefill_tokens,
                    receipt.decision.clone(),
                    policy.last_transfer_plan().is_some(),
                ));
                release_receipt(&workers, &receipt);
            }
            picks.push(sequence);
        }
        // Same worker, tokens and decision; only the shadow run carries a plan.
        for (off, shadow) in picks[0].iter().zip(&picks[1]) {
            assert_eq!((off.0, off.1, &off.2), (shadow.0, shadow.1, &shadow.2));
            assert!(!off.3 && shadow.3);
        }
    }

    fn peer_record(fingerprint: &str, port: u16) -> PeerLookupRecord {
        PeerLookupRecord {
            engine_id: "engine".into(),
            side_channel_host: "10.0.0.5".into(),
            side_channel_port: port,
            tp_size: 2,
            dcp_size: 1,
            pp_size: 1,
            connector: "nixl".into(),
            connector_version: "1".into(),
            layout_fingerprint: fingerprint.into(),
        }
    }

    fn peer_info(records: &[(u32, PeerLookupRecord)]) -> WorkerKvInfo {
        WorkerKvInfo {
            peer_lookup: records.iter().cloned().collect(),
            ..WorkerKvInfo::default()
        }
    }

    #[test]
    fn engine_peer_record_registers_capability_and_address_for_its_rank() {
        let policy = KvAwarePolicy::default();
        let rank0: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            "http://w:8000".into(),
            0,
            2,
            WorkerType::Regular,
        ));
        let rank1: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            "http://w:8000".into(),
            1,
            2,
            WorkerType::Regular,
        ));
        let info = peer_info(&[(0, peer_record("fp0", 5600)), (1, peer_record("fp1", 5601))]);
        for worker in [&rank0, &rank1] {
            KvAwareOps::register_worker(&policy, worker.as_ref(), Some(&info), None);
        }
        for (worker, fingerprint, port) in [(&rank0, "fp0", 5600), (&rank1, "fp1", 5601)] {
            let capability = capability_of(&policy, worker.url()).unwrap();
            assert!(capability.can_export && capability.can_import);
            assert_eq!(&*capability.connector, "nixl");
            assert_eq!(&*capability.connector_version, "1");
            assert_eq!(&*capability.layout_fingerprint, fingerprint);
            let endpoint = policy.peer_endpoint(worker.url()).unwrap();
            assert_eq!((&*endpoint.host, endpoint.port), ("10.0.0.5", port));
            assert_eq!(&*endpoint.engine_id, "engine");
            assert_eq!(
                (endpoint.tp_size, endpoint.dcp_size, endpoint.pp_size),
                (2, 1, 1)
            );
        }

        // A worker without dp_rank takes rank 0; a rank with no record gets none.
        let plain: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://p:8000".into(),
            WorkerType::Regular,
        ));
        KvAwareOps::register_worker(&policy, plain.as_ref(), Some(&info), None);
        assert_eq!(
            &*capability_of(&policy, "http://p:8000")
                .unwrap()
                .layout_fingerprint,
            "fp0"
        );
        let missing: Arc<dyn Worker> = Arc::new(DPAwareWorker::new(
            "http://m:8000".into(),
            3,
            4,
            WorkerType::Regular,
        ));
        KvAwareOps::register_worker(&policy, missing.as_ref(), Some(&info), None);
        assert!(policy.peer_endpoint(missing.url()).is_none());
        assert!(capability_of(&policy, missing.url()).is_none());
    }

    #[test]
    fn static_capability_wins_over_engine_record_but_address_is_kept() {
        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://a".into(), WorkerType::Regular));
        policy.register_transfer_capability("http://a", capability("static"));
        let info = peer_info(&[(0, peer_record("engine", 5600))]);
        KvAwareOps::register_worker(&policy, worker.as_ref(), Some(&info), None);
        assert_eq!(
            &*capability_of(&policy, "http://a")
                .unwrap()
                .layout_fingerprint,
            "static"
        );
        assert_eq!(policy.peer_endpoint("http://a").unwrap().port, 5600);

        // Re-discovery without a record leaves the static entry alone.
        KvAwareOps::register_worker(&policy, worker.as_ref(), None, None);
        assert_eq!(
            &*capability_of(&policy, "http://a")
                .unwrap()
                .layout_fingerprint,
            "static"
        );
        assert!(policy.peer_endpoint("http://a").is_none());

        // A static declaration made after an engine record replaces it for good.
        let engine_first = KvAwarePolicy::default();
        KvAwareOps::register_worker(&engine_first, worker.as_ref(), Some(&info), None);
        engine_first.register_transfer_capability("http://a", capability("static"));
        KvAwareOps::register_worker(&engine_first, worker.as_ref(), None, None);
        assert!(capability_of(&engine_first, "http://a").is_some());
    }

    #[test]
    fn failed_rediscovery_clears_engine_sourced_entries() {
        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://a".into(), WorkerType::Regular));
        let info = peer_info(&[(0, peer_record("one", 5600))]);
        KvAwareOps::register_worker(&policy, worker.as_ref(), Some(&info), None);
        assert!(capability_of(&policy, "http://a").is_some());

        // A changed record replaces the engine-sourced capability.
        let changed = peer_info(&[(0, peer_record("two", 5700))]);
        KvAwareOps::register_worker(&policy, worker.as_ref(), Some(&changed), None);
        assert_eq!(
            &*capability_of(&policy, "http://a")
                .unwrap()
                .layout_fingerprint,
            "two"
        );
        assert_eq!(policy.peer_endpoint("http://a").unwrap().port, 5700);

        // No valid record (empty map, or no info at all) removes both.
        for info in [Some(WorkerKvInfo::default()), None] {
            KvAwareOps::register_worker(&policy, worker.as_ref(), Some(&changed), None);
            assert!(policy.peer_endpoint("http://a").is_some());
            KvAwareOps::register_worker(&policy, worker.as_ref(), info.as_ref(), None);
            assert!(capability_of(&policy, "http://a").is_none());
            assert!(policy.peer_endpoint("http://a").is_none());
        }
    }

    #[test]
    fn late_peer_apply_after_unregister_is_ignored_and_unregister_clears_both() {
        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorker::new("http://a".into(), WorkerType::Regular));
        let record = peer_record("fp", 5600);
        KvAwareOps::register_worker(
            &policy,
            worker.as_ref(),
            Some(&peer_info(&[(0, record.clone())])),
            None,
        );
        assert!(policy.peer_endpoint("http://a").is_some());

        policy.unregister_target("http://a");
        assert!(capability_of(&policy, "http://a").is_none());
        assert!(policy.peer_endpoint("http://a").is_none());

        // A discovery result that lands after removal must not resurrect them.
        policy.apply_peer_lookup("http://a", Some(&record));
        assert!(capability_of(&policy, "http://a").is_none());
        assert!(policy.peer_endpoint("http://a").is_none());
        assert!(!any_engine_owned(&policy));
    }

    /// A Decode pool whose engines publish KV events: each worker gets a cache
    /// identity, and `held` gives the root-aligned device blocks it already has.
    fn decode_pool_with_blocks(
        policy: &KvAwarePolicy,
        urls: &[&str],
        held: &[u32],
        block_size: u32,
    ) -> Vec<Arc<dyn Worker>> {
        let workers = decode_pool(urls);
        let provider = Arc::new(StaticMatches {
            blocks: held.to_vec(),
            targets: workers
                .iter()
                .map(|worker| target(worker.url(), 0))
                .collect(),
        });
        let key = CacheKey {
            model: Arc::from("decode-pool"),
            block_size,
        };
        for worker in &workers {
            policy.register_target_with_cache_identity(
                worker.url(),
                target(worker.url(), 0),
                key.clone(),
                provider.clone(),
            );
        }
        workers
    }

    /// Answers every placement query with the same per-target intervals, which
    /// is what a fixed set of held blocks looks like to the cost model.
    struct StaticMatches {
        blocks: Vec<u32>,
        targets: Vec<RoutableTarget>,
    }

    impl TieredMatchProvider for StaticMatches {
        fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
            self.targets
                .iter()
                .zip(&self.blocks)
                .map(|(target, blocks)| {
                    let segments = if *blocks == 0 {
                        Vec::new()
                    } else {
                        vec![(0, *blocks)]
                    };
                    tier_match(target, StorageTier::Device, &segments)
                })
                .collect()
        }
    }

    #[test]
    fn decode_credit_charges_only_the_blocks_a_candidate_does_not_hold() {
        // Two decoders at equal occupancy. `d0` holds half the prompt's blocks,
        // `d1` holds none, so only d0 can resume the prefix: it must win even
        // though plain occupancy is a tie.
        let block_size = 4u32;
        let policy = KvAwarePolicy::default();
        let workers =
            decode_pool_with_blocks(&policy, &["http://d0", "http://d1"], &[4, 0], block_size);
        let ids: Vec<u32> = (0..8 * block_size).collect();
        let prompts: Arc<[Vec<u32>]> = Arc::from(vec![ids]);
        let context: HashMap<String, u64> = workers
            .iter()
            .map(|worker| {
                let estimate = kv_aware_ops(&policy).unwrap().estimate_decode_work(
                    &[(worker.as_ref(), &prompts[..], true)],
                    &mut PromptHashes::new(),
                );
                (
                    worker.url().to_owned(),
                    estimate[0].additional_tokens.expect("verified identity"),
                )
            })
            .collect();
        assert_eq!(context["http://d0"], 16, "half the prompt is reusable");
        assert_eq!(context["http://d1"], 32, "a cold decoder pays the prompt");

        let pick = policy
            .select_decode(&workers, None, None, None, Some(&context))
            .unwrap();
        assert_eq!(pick.index, 0, "the holder must be preferred");

        // Without the credit both are tied at zero occupancy, so the tie cursor
        // rotates between them instead of always taking the holder.
        let first = policy
            .select_decode(&workers, None, None, None, None)
            .unwrap();
        let second = policy
            .select_decode(&workers, None, None, None, None)
            .unwrap();
        assert_ne!(first.index, second.index);
    }

    #[test]
    fn decode_credit_stays_device_only_while_prefill_prediction_counts_external_hits() {
        struct Matches(Vec<TierMatch>);
        impl TieredMatchProvider for Matches {
            fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
                self.0.clone()
            }
        }
        for (device_blocks, expected_new, expected_decode) in [(4, 8, 16), (8, 2, 4)] {
            let policy = KvAwarePolicy::new(CostParams {
                block_size: 4,
                transfer_credits: TransferCredits {
                    host_pinned: 0.5,
                    ..TransferCredits::default()
                },
                ..CostParams::default()
            });
            let worker = BasicWorker::new("http://shared".to_owned(), WorkerType::Regular);
            let target = target(worker.url(), 0);
            policy.register_target_with_cache_identity(
                worker.url(),
                target.clone(),
                CacheKey {
                    model: Arc::from("shared"),
                    block_size: 4,
                },
                Arc::new(Matches(vec![
                    tier_match(&target, StorageTier::Device, &[(0, device_blocks)]),
                    tier_match(&target, StorageTier::HostPinned, &[(4, 8)]),
                ])),
            );
            let prompts = vec![(0..32).collect()];
            let inputs = [(&worker as &dyn Worker, prompts.as_slice(), true)];
            let mut hashes = PromptHashes::new();
            let prefill = policy
                .stage_work(&inputs, &mut hashes, WorkStage::Prefill)
                .next()
                .unwrap();
            assert_eq!(prefill.additional_tokens, expected_new);
            assert_eq!(prefill.predicted_cached_tokens, Some(32));
            assert_eq!(
                policy.estimate_decode_work(&inputs, &mut hashes)[0].additional_tokens,
                Some(expected_decode)
            );
        }
    }

    #[test]
    fn decode_partial_context_table_falls_back_to_occupancy() {
        // A table that omits a candidate would read that absence as zero, making
        // the unlisted worker look free. The policy must drop the whole table.
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://d0", "http://d1"]);
        let partial: HashMap<String, u64> = HashMap::from([("http://d0".to_owned(), 100)]);
        let pick = policy
            .select_decode(&workers, None, None, None, Some(&partial))
            .unwrap();
        assert_eq!(
            pick.index, 0,
            "d1's missing entry is not a zero price, so idle d0 wins"
        );
    }

    #[test]
    fn decode_work_estimate_returns_nothing_without_a_verified_identity() {
        let block_size = 4u32;
        let policy = KvAwarePolicy::default();
        let workers = decode_pool(&["http://d0"]);
        let ids: Vec<u32> = (0..8 * block_size).collect();
        let prompts = vec![ids];
        let estimates = kv_aware_ops(&policy).unwrap().estimate_decode_work(
            &[(workers[0].as_ref(), prompts.as_slice(), false)],
            &mut PromptHashes::new(),
        );
        assert_eq!(estimates, vec![DecodeWorkEstimate::default()]);
    }
}
