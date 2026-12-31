//! Inputs and results shared by placement and execution. No ledger or queue handles.
use crate::core::Worker;
use crate::kv_decision::{KvDecisionReceipt, KvDecisionTrace};
use crate::kv_index::KvRoutePrediction;
use crate::policies::{
    AffinityKey, AffinityRecord, ObservedPrefillWork, PdWorkPrices, RequestHeaders,
    ValidatedWorkPrices,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PdEndpoint {
    pub http_url: String,
    pub dp_rank: Option<usize>,
}

impl PdEndpoint {
    pub(crate) fn for_worker(worker: &dyn Worker) -> Self {
        Self {
            http_url: worker.base_url().to_owned(),
            dp_rank: worker.dp_rank(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Stage {
    Prefill,
    Decode,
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
pub(crate) enum StagePricing<'a> {
    Prepared(&'a PdWorkPrices),
    Validated(&'a ValidatedWorkPrices<'a>),
}

/// Token inputs are keyed by the P base URL: each backend renders its own
/// effective input, so different tokenizer/template configurations never mix.
#[derive(Clone)]
pub struct PdRequestContext<'a> {
    pub(crate) pressure: Option<&'a dyn crate::policies::cache_pressure::PressureReader>,
    pub(crate) decode_fit_single_sequence: bool,
    pub worker_pairs: Option<&'a HashSet<(PdEndpoint, PdEndpoint)>>,
    pub prefill_inputs: Option<&'a HashMap<String, PdPrefillInput>>,
    pub model_id: Option<&'a str>,
    pub legacy_policy_input: Option<&'a str>,
    pub(crate) prefill_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub(crate) decode_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub headers: Option<&'a RequestHeaders>,
    /// Hard session pin in front of a stateless stage policy. Separate from
    /// kv_aware's affinity key. `None` places the request by policy.
    pub session: Option<crate::session_affinity::StageSession<'a>>,
    /// Stable session identity for the optional kv_aware decode binding.
    /// Resolved at request entry, only when the affinity switch is on;
    /// `None` selects per request on both stages.
    pub affinity_key: Option<AffinityKey>,
    /// Borrowed LoRA name from the request; used for Decode binding only with an eligible affinity key.
    pub lora_name: Option<&'a str>,
    /// Request cache salt scoping the binding digest.
    pub cache_salt: Option<&'a str>,
    /// Prefill work per candidate, validated before admission ranks the workers.
    pub(crate) prefill_pricing: Option<StagePricing<'a>>,
    /// Marginal Decode context per candidate, validated at its own commit.
    pub(crate) decode_pricing: Option<StagePricing<'a>>,
    pub route: &'a str,
    /// True when this admission is a health probe: it takes a pair but starts
    /// no sequence, so it must not reserve Decode occupancy.
    pub probe: bool,
}

impl<'a> StagePricing<'a> {
    /// The caller keeps the guard slot outside the selection callback so it
    /// outlives both the callback and the ledger write.
    pub(crate) fn validate<'b>(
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

impl<'a> PdRequestContext<'a> {
    pub(crate) fn stage_cache(
        &self,
        stage: Stage,
    ) -> Option<&'a crate::policies::PreparedCacheSelection> {
        match stage {
            Stage::Prefill => self.prefill_cache,
            Stage::Decode => self.decode_cache,
        }
    }
}

impl PdRequestContext<'_> {
    pub(crate) fn prefill_work(&self, worker_url: &str) -> Option<ObservedPrefillWork> {
        match self.prefill_pricing {
            Some(StagePricing::Validated(prices)) => prices.prefill_work(worker_url),
            _ => None,
        }
    }

    pub(crate) fn prefill_prediction(&self, worker_url: &str) -> Option<KvRoutePrediction> {
        match self.prefill_pricing {
            Some(StagePricing::Validated(prices)) => prices.prefill_prediction(worker_url),
            _ => None,
        }
    }

    pub(crate) fn validated_decode_prices(&self) -> Option<&ValidatedWorkPrices<'_>> {
        match self.decode_pricing {
            Some(StagePricing::Validated(prices)) => Some(prices),
            _ => None,
        }
    }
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

/// A single unit across a candidate set: missing evidence makes the pool
/// compare requests instead of adding tokens to request counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageLoad {
    pub requests: usize,
    pub tokens: Option<u64>,
}

/// Synchronous view borrowed during selection. The ledger and all write
/// operations remain private to the runtime.
pub(crate) trait PdReadLoad {
    fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)>;
    fn sample(&self, stage: Stage, endpoint: &PdEndpoint) -> StageLoad;
    fn last_decode_dispatch_at(&self, _endpoint: &PdEndpoint) -> Option<std::time::Instant> {
        None
    }
}

// Keep tracing internal so downstream code can still construct and
// destructure StageDecision and PdSelection without observation fields.
pub(crate) type ObservedStageDecision = (StageDecision, Option<KvDecisionReceipt>);

#[derive(Debug, Clone)]
pub(crate) struct ObservedPdSelection {
    pub prefill: StageDecision,
    pub diverted_from: Option<std::sync::Weak<dyn Worker>>,
    pub decode: StageDecision,
    pub prefill_trace: Option<KvDecisionTrace>,
    pub decode_trace: Option<KvDecisionTrace>,
}
