//! Existing scheduler clients use this facade for observations, authorized
//! attempts, diagnostics and settlement. Admission internals stay private.

use super::ProgramScheduler;
use crate::admission::{BackendObservationEpoch, ProgramSchedulerDiagnostic};
use crate::program_core::{
    prediction_profile, ArrivalTokenFacts, BackendObservation, ContextTokens, ProgramDispatch,
    ProgramSchedulingEnableKey, ProgramTarget, ProgramUsageObservation, TokenCountMode,
};
use std::time::Duration;

impl ProgramScheduler {
    /// Immutable, bounded rank factors used by the PD keep/drop solver.
    pub fn pd_ttl_factors(&self, target: &str) -> (Vec<f64>, usize, f64) {
        self.admission.pd_ttl_factors(target)
    }

    /// Output reservation applied when a request carries no explicit budget.
    pub(crate) fn decode_buffer_tokens(&self) -> usize {
        self.admission.decode_buffer_tokens()
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn prediction_snapshot(&self) -> Option<prediction_profile::PredictionProfileFile> {
        self.admission.prediction_snapshot()
    }

    pub fn pd_explicit_ttl_enabled(&self) -> bool {
        self.admission.pd_explicit_ttl_enabled()
    }

    /// Exact attempt fence shared with the PD response/candidate adapter.
    pub fn dispatch_is_current(&self, dispatch: &ProgramDispatch) -> bool {
        self.admission.dispatch_is_current(dispatch)
    }

    pub(crate) fn running_requests<'a>(
        &self,
        targets: impl Iterator<Item = &'a str>,
    ) -> Vec<usize> {
        self.admission.running_requests(targets)
    }

    /// Fresh rank load for a calibrated PD decision; never grants capacity.
    pub fn pd_rank_load(&self, target: &str) -> Option<usize> {
        self.admission.pd_rank_load(target)
    }

    pub fn pd_rank_kv_usage(&self, target: &str) -> Option<f64> {
        self.admission.pd_rank_kv_usage(target)
    }

    /// Online acting-TTL fallback for automatic PD TTL without a static
    /// calibration: fit the keep/drop window from the rank's observed
    /// inter-turn intervals and the estimated cold-prefill cost.
    ///
    /// The window is bounded by `max_acting_ttl`; callers must still clamp it to
    /// the verified PD source lease. Returns `None` while the interval window is
    /// incomplete or the fitted utility is not positive.
    pub fn pd_fitted_ttl(&self, target: &str, uncached_prompt_tokens: usize) -> Option<Duration> {
        self.admission.pd_fitted_ttl(target, uncached_prompt_tokens)
    }

    /// Backend observation and periodic scheduling interval.
    pub fn metrics_interval(&self) -> Duration {
        self.admission.metrics_interval()
    }

    /// Take one bounded online-profile snapshot for lock-free serialization.
    pub(crate) fn take_prediction_profile_snapshot(
        &self,
    ) -> Option<(String, u64, prediction_profile::PredictionProfileFile)> {
        self.admission.take_prediction_profile_snapshot()
    }

    pub(crate) fn mark_prediction_profile_snapshotted(&self, revision: u64) {
        self.admission.mark_prediction_profile_snapshotted(revision)
    }

    /// Metadata source that opts one request into Program scheduling.
    pub fn enable_key(&self) -> ProgramSchedulingEnableKey {
        self.admission.enable_key()
    }

    /// Current target snapshot for one model pool.
    pub fn targets(&self, model_pool: &str) -> Vec<ProgramTarget> {
        self.admission.targets(model_pool)
    }

    /// Snapshot every concrete target across model pools without duplicates.
    pub fn all_targets(&self) -> Vec<ProgramTarget> {
        self.admission.all_targets()
    }

    /// Model pools whose target snapshots must be refreshed by observation.
    pub fn model_pools(&self) -> Vec<String> {
        self.admission.model_pools()
    }

    /// Capture the Router ledger before a non-blocking metrics scrape begins.
    pub fn begin_observation(&self, targets: &[ProgramTarget]) -> BackendObservationEpoch {
        self.admission.begin_observation(targets)
    }

    /// Install raw observations and preserve transitions committed during I/O.
    pub fn apply_observations(
        &self,
        epoch: BackendObservationEpoch,
        observations: impl IntoIterator<Item = BackendObservation>,
    ) {
        self.admission.apply_observations(epoch, observations)
    }

    /// Feed one prefill target's metrics sample (base URL keyed).
    ///
    /// Distinct P endpoints have no rank observation, so the warm-read gates
    /// read these per-target samples instead.
    pub fn observe_prefill_target(
        &self,
        target: &str,
        kv_usage: Option<f64>,
        running_requests: Option<usize>,
    ) {
        self.admission
            .observe_prefill_target(target, kv_usage, running_requests)
    }

    /// Fresh P-target KV usage for the warm-read gate.
    pub fn pd_prefill_kv_usage(&self, target: &str) -> Option<f64> {
        self.admission.pd_prefill_kv_usage(target)
    }

    /// Fresh P-target running requests for the warm-read gate.
    pub fn pd_prefill_load(&self, target: &str) -> Option<usize> {
        self.admission.pd_prefill_load(target)
    }

    /// Feed the current P KV-cache usage sample (maximum across P engines).
    ///
    /// Exclusive D accounting lets a rank admit until its own KV capacity
    /// fills, but every Program's prefill also competes for the shared P
    /// prefix cache. This sample is the P-side bound: once the P KV pool is
    /// under pressure the Program-count cap tightens back to the configured P
    /// prefill permits.
    pub fn observe_prefill_kv_usage(&self, kv_usage: f64) {
        self.admission.observe_prefill_kv_usage(kv_usage)
    }

    /// Commit a new pre-output retry attempt with an atomic resource recheck.
    /// Existing q is counted once. Force deadlines never bypass this gate.
    pub fn restart_pd_attempt(&self, old: &ProgramDispatch) -> Option<ProgramDispatch> {
        self.admission.restart_pd_attempt(old)
    }

    /// Record one backend completion and run the same follow-up decisions as a tick.
    pub fn complete(
        &self,
        dispatch: &ProgramDispatch,
        success: bool,
        terminate: bool,
        usage: impl Into<ProgramUsageObservation>,
        decode_seconds: Option<f64>,
    ) {
        self.admission
            .complete(dispatch, success, terminate, usage, decode_seconds)
    }

    /// A trusted PD adapter supplies its independently calibrated keep/drop TTL.
    /// Capacity repair and the existing generation/placement/deadline transaction remain authoritative.
    pub fn complete_with_pd_ttl(
        &self,
        dispatch: &ProgramDispatch,
        success: bool,
        terminate: bool,
        usage: ProgramUsageObservation,
        decode_seconds: Option<f64>,
        pd_ttl: Option<std::time::Duration>,
    ) {
        self.settle_attempt(dispatch, success, terminate, usage, decode_seconds, pd_ttl);
    }

    /// Return whether this callback owned a live attempt. External feedback
    /// is only valid after the same commit that accepted the resource release.
    pub(crate) fn settle_attempt(
        &self,
        dispatch: &ProgramDispatch,
        success: bool,
        terminate: bool,
        usage: ProgramUsageObservation,
        decode_seconds: Option<f64>,
        pd_ttl: Option<std::time::Duration>,
    ) -> bool {
        self.admission
            .settle(dispatch, success, terminate, usage, decode_seconds, pd_ttl)
    }

    /// Evaluate deadlines, repair capacity, and admit rank-local waiters.
    pub fn tick(&self) {
        self.admission.tick()
    }

    /// Record the active token-count mode once at startup.
    pub fn publish_token_count_mode(&self) {
        self.admission.publish_token_count_mode()
    }

    /// Gate optional preparation/usage injection before paying their CPU cost.
    pub(crate) fn prepared_token_pool_enabled(&self, model_pool: &str) -> bool {
        self.admission.prepared_token_pool_enabled(model_pool)
    }

    /// Resolve the applied context demand for one arrival.
    ///
    /// In `estimated` mode this returns the legacy byte estimate unchanged. In
    /// `shadow` mode it also records the prepared counterfactual without
    /// changing any decision. In `exact` mode it applies the
    /// prepared count unless the model pool is not allowlisted or the
    /// fingerprint was revoked after an Engine disagreement.
    pub fn resolve_arrival_tokens(
        &self,
        model_pool: &str,
        arrival: ArrivalTokenFacts,
    ) -> ContextTokens {
        self.admission.resolve_arrival_tokens(model_pool, arrival)
    }

    /// Whether Router-side text tokenization may supply exact facts for one
    /// endpoint. Only consulted when a prepared count exists; any Engine
    /// disagreement later revokes the fingerprint.
    pub fn exact_text_endpoint_enabled(&self, endpoint: &str) -> bool {
        self.admission.exact_text_endpoint_enabled(endpoint)
    }

    /// Whether any configured text endpoint may use Router-tokenized facts.
    pub fn exact_text_enabled(&self) -> bool {
        self.admission.exact_text_enabled()
    }

    /// HTTP metrics endpoint overrides configured for Program targets.
    pub fn metrics_base_urls(&self) -> std::collections::BTreeMap<String, String> {
        self.admission.metrics_base_urls()
    }

    /// Lifetime count of fingerprint revocations, for diagnostics.
    pub fn token_fingerprint_revocations(&self) -> u64 {
        self.admission.token_fingerprint_revocations()
    }

    pub fn token_count_mode(&self) -> TokenCountMode {
        self.admission.token_count_mode()
    }

    /// Build a stable operator snapshot without affecting scheduling state.
    pub fn diagnostics(&self) -> ProgramSchedulerDiagnostic {
        self.admission.diagnostics()
    }
}
