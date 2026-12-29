//! Source-aware input-token facts for Program scheduling.
//!
//! Program admission, context-growth accounting, and the Progress-TTL cost
//! model all consume one number: how many input tokens this request adds to a
//! Program's context. Historically that number came from a byte-count
//! estimator, which is only as good as the estimator's learned tokens-per-byte
//! coefficient for the endpoint.
//!
//! This module keeps *where the number came from* next to the number itself so
//! the scheduler can:
//!
//! - deliberately apply a count that was produced before dispatch
//!   (`ClientTokenIds` for token-ID prompts, `PreparedTokenIds` for Router
//!   request preparation) while labelling every decision with its source;
//! - record a shadow decision when an exact count is available but not trusted
//!   yet, without changing scheduling behavior;
//! - revoke one tokenizer fingerprint when Engine `prompt_info`/usage disagrees
//!   with the prepared count, and fall back to estimation for that fingerprint.
//!
//! "Exact" here means only that the token IDs were known and forwarded before
//! dispatch. Future output length, next tool-return time, physical KV
//! occupancy, and future KV hits stay unknown, and a Router-side encoding-cache
//! hit is never evidence of an Engine KV hit.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

/// Immutable evidence for how one input-token count was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenFactSource {
    /// Byte estimate, or the client ID count during exact-mode probation.
    Estimated,
    /// Token IDs supplied by the client and forwarded to the Engine verbatim.
    ClientTokenIds,
    /// Token IDs produced by Router request preparation (render + encode).
    PreparedTokenIds,
}

impl TokenFactSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Estimated => "estimated",
            Self::ClientTokenIds => "client_token_ids",
            Self::PreparedTokenIds => "prepared_token_ids",
        }
    }

    /// Whether the IDs for this count were known and dispatched before the
    /// Engine tokenized anything.
    pub fn is_prepared(self) -> bool {
        matches!(self, Self::ClientTokenIds | Self::PreparedTokenIds)
    }
}

impl fmt::Display for TokenFactSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Stable identity of the token-equivalence context a prepared count belongs to.
///
/// The fingerprint covers the inputs that change how a count relates to the
/// Engine's own accounting: request model, Router frontend asset overrides,
/// chat-template rendering options, and the encode backend. Per-request
/// identity, sampling knobs, and credentials are excluded so one equivalence
/// class is not split per request. A mismatch between two fingerprints is never
/// compared as a "close enough" count; each fingerprint is verified or revoked
/// across its pool, without distinguishing Engine versions or target ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct TokenizerFingerprint([u8; 16]);

impl TokenizerFingerprint {
    /// Hash a set of identity parts into a bounded, log-safe fingerprint.
    ///
    /// Parts are joined with a separator that cannot appear in the inputs we
    /// pass (they are model names, JSON snippets, and enum names), so
    /// `["a", "bc"]` and `["ab", "c"]` never collide by concatenation.
    pub fn from_parts(parts: &[&str]) -> Self {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update(part.as_bytes());
            hasher.update([0x1f]);
        }
        let digest = hasher.finalize();
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&digest[..16]);
        Self(bytes)
    }

    pub fn as_hex(&self) -> String {
        let mut out = String::with_capacity(32);
        for byte in self.0 {
            use fmt::Write;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

impl fmt::Display for TokenizerFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_hex())
    }
}

/// One candidate input-token count together with its provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenFacts {
    tokens: usize,
    source: TokenFactSource,
    fingerprint: Option<TokenizerFingerprint>,
}

impl TokenFacts {
    pub fn client_token_ids(tokens: usize, fingerprint: TokenizerFingerprint) -> Self {
        Self {
            tokens,
            source: TokenFactSource::ClientTokenIds,
            fingerprint: Some(fingerprint),
        }
    }

    pub fn prepared_token_ids(tokens: usize, fingerprint: TokenizerFingerprint) -> Self {
        Self {
            tokens,
            source: TokenFactSource::PreparedTokenIds,
            fingerprint: Some(fingerprint),
        }
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn source(&self) -> TokenFactSource {
        self.source
    }

    pub fn fingerprint(&self) -> Option<TokenizerFingerprint> {
        self.fingerprint
    }
}

/// The counts available for one request at arrival.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrivalTokenFacts {
    estimated_tokens: usize,
    prepared: Option<TokenFacts>,
    /// Whether settlement can observe the Engine's own prompt count for this
    /// request. A streaming HTTP client that does not request
    /// `stream_options.include_usage` gets no wire usage, so a prepared fact
    /// could never be verified and `exact` must keep the estimate.
    observable: bool,
}

impl ArrivalTokenFacts {
    pub fn new(estimated_tokens: usize, prepared: Option<TokenFacts>) -> Self {
        Self {
            estimated_tokens: estimated_tokens.max(1),
            prepared: prepared.filter(|facts| facts.tokens() > 0),
            observable: true,
        }
    }

    /// Mark whether settlement can verify a prepared count against Engine usage.
    pub fn with_observability(mut self, observable: bool) -> Self {
        self.observable = observable;
        self
    }

    /// Whether settlement can verify a prepared count against Engine usage.
    pub fn observable(&self) -> bool {
        self.observable
    }

    pub fn estimated_only(estimated_tokens: usize) -> Self {
        Self::new(estimated_tokens, None)
    }

    /// Legacy byte-estimated count, always available.
    pub fn estimated_tokens(&self) -> usize {
        self.estimated_tokens
    }

    /// Exact pre-dispatch count when one exists.
    pub fn prepared(&self) -> Option<TokenFacts> {
        self.prepared
    }
}

/// Why an available prepared count was not applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenFactFallback {
    /// The model pool is not in the exact-token allowlist.
    PoolNotAllowed,
    /// The fingerprint previously disagreed with Engine usage and was revoked.
    FingerprintRevoked,
    /// No pre-dispatch count was available for this request shape.
    NoPreparedFact,
    /// Settlement cannot observe Engine usage for this request, so a prepared
    /// count cannot be verified.
    UnobservableStream,
    /// The fingerprint has not yet accumulated enough matching settlements
    /// (`token_count_verification_settlements`).
    FingerprintUnverified,
    /// Repeated successful settlements lacked Engine prompt usage.
    UsageUnavailable,
}

impl TokenFactFallback {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PoolNotAllowed => "pool_not_allowed",
            Self::FingerprintRevoked => "fingerprint_revoked",
            Self::NoPreparedFact => "no_prepared_fact",
            Self::UnobservableStream => "unobservable_stream",
            Self::FingerprintUnverified => "fingerprint_unverified",
            Self::UsageUnavailable => "usage_unavailable",
        }
    }
}

impl fmt::Display for TokenFactFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Token-count source selection mode.
///
/// `Exact` is the default: it estimates during probation and falls
/// back when prepared facts cannot be trusted. `Estimated` remains a supported
/// compatibility override. `Shadow` is an advanced diagnostic; deployments do
/// not need to pass through it before using exact counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenCountMode {
    /// Supported compatibility mode: byte estimator only; no shadow accounting.
    Estimated,
    /// Advanced diagnostic: keep estimating even after verification, and
    /// record what the prepared count would decide. Preparation still costs work.
    Shadow,
    /// Apply the prepared count once its fingerprint is allowed and verified.
    #[default]
    #[serde(alias = "exact_when_verified")]
    Exact,
}

impl TokenCountMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Estimated => "estimated",
            Self::Shadow => "shadow",
            Self::Exact => "exact",
        }
    }

    pub fn uses_prepared_facts(self) -> bool {
        !matches!(self, Self::Estimated)
    }
}

impl fmt::Display for TokenCountMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Applied demand for one arrival, plus its pending prepared fact, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextTokens {
    pub(crate) tokens: usize,
    /// Original byte estimate, retained so queued exact facts can be revoked.
    pub(crate) estimated_tokens: usize,
    pub(crate) source: TokenFactSource,
    pub(crate) fingerprint: Option<TokenizerFingerprint>,
    pub(crate) shadow: Option<TokenFacts>,
    pub(crate) fallback: Option<TokenFactFallback>,
}

/// Test-only convenience: a bare count is an arrival estimate.
///
/// Production call sites must state where the number came from
/// (`ContextTokens::estimated`, `from_prepared`, or an arrival fact), which is
/// exactly the property this type exists to enforce.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
impl From<usize> for ContextTokens {
    fn from(tokens: usize) -> Self {
        Self::estimated(tokens)
    }
}

impl ContextTokens {
    pub fn estimated(tokens: usize) -> Self {
        Self {
            tokens: tokens.max(1),
            estimated_tokens: tokens.max(1),
            source: TokenFactSource::Estimated,
            fingerprint: None,
            shadow: None,
            fallback: None,
        }
    }

    pub fn from_prepared(facts: TokenFacts, estimated_tokens: usize) -> Self {
        Self {
            tokens: facts.tokens().max(1),
            estimated_tokens: estimated_tokens.max(1),
            source: facts.source(),
            fingerprint: facts.fingerprint(),
            shadow: None,
            fallback: None,
        }
    }

    /// Attach a prepared shadow counterfactual or exact-mode probation witness.
    ///
    /// The whole fact is kept, not only its count: settlement reconciles this
    /// prepared count with Engine usage even though the *applied* decision used
    /// the estimate, so a shadow rollout can detect equivalence drift.
    pub fn with_shadow(mut self, shadow: Option<TokenFacts>) -> Self {
        self.shadow = shadow.filter(|facts| facts.tokens() > 0);
        self
    }

    pub fn with_fallback(mut self, fallback: TokenFactFallback) -> Self {
        self.fallback = Some(fallback);
        self
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn source(&self) -> TokenFactSource {
        self.source
    }

    pub fn fingerprint(&self) -> Option<TokenizerFingerprint> {
        self.fingerprint
    }

    pub fn shadow_tokens(&self) -> Option<usize> {
        self.shadow.map(|facts| facts.tokens())
    }

    /// Prepared counterfactual or probation witness, including its provenance.
    pub fn shadow_facts(&self) -> Option<TokenFacts> {
        self.shadow
    }

    pub fn fallback(&self) -> Option<TokenFactFallback> {
        self.fallback
    }

    pub(crate) fn is_provisional_id_count(&self) -> bool {
        self.source == TokenFactSource::Estimated && self.fingerprint.is_some()
    }

    pub(crate) fn fallback_if_revoked(self, revoked: bool) -> Self {
        // Client ID estimates also depend on the fingerprint during probation.
        if revoked && self.fingerprint.is_some() {
            Self::estimated(self.estimated_tokens)
                .with_fallback(TokenFactFallback::FingerprintRevoked)
        } else {
            self
        }
    }

    pub(crate) fn fallback_if_usage_unavailable(self, unavailable: bool) -> Self {
        if unavailable {
            Self::estimated(self.estimated_tokens)
                .with_fallback(TokenFactFallback::UsageUnavailable)
        } else {
            self
        }
    }

    /// Keep the larger demand while preserving the strongest provenance.
    ///
    /// A Program's ledger entry is the largest unfinished context demand across
    /// its retained and in-flight attempts, so the merge keeps the larger
    /// count. Ties prefer a prepared count, and the shadow counterfactual also
    /// keeps its larger value so a shadow decision can never shrink because a
    /// later estimated request arrived.
    pub fn max_with(self, other: Self) -> Self {
        let other_wins = other.tokens > self.tokens
            || (other.tokens == self.tokens
                && other.source.is_prepared()
                && !self.source.is_prepared());
        Self {
            // Both counters describe what the *same* prepared fact would have
            // decided, so keeping either is enough; prefer the larger count and
            // let a tie keep the prepared provenance.
            shadow: match (self.shadow, other.shadow) {
                (Some(left), Some(right)) => Some(if right.tokens() > left.tokens() {
                    right
                } else {
                    left
                }),
                (Some(value), None) | (None, Some(value)) => Some(value),
                (None, None) => None,
            },
            ..if other_wins { other } else { self }
        }
    }
}

/// Resolve the applied count for one arrival.
///
/// `allowed` is true when the model pool is allowlisted for exact counts;
/// `revoked` is true when the request's fingerprint already disagreed with
/// Engine usage; `verified` is true when it accumulated enough matching
/// settlements (or verification is disabled). The returned `ContextTokens` is
/// the only value the scheduler may use for admission, growth accounting, and
/// TTL cost.
pub fn resolve_context_tokens(
    mode: TokenCountMode,
    arrival: ArrivalTokenFacts,
    allowed: bool,
    revoked: bool,
    verified: bool,
) -> ContextTokens {
    let estimated = ContextTokens::estimated(arrival.estimated_tokens());
    let Some(prepared) = arrival.prepared() else {
        return match mode {
            TokenCountMode::Exact => estimated.with_fallback(TokenFactFallback::NoPreparedFact),
            _ => estimated,
        };
    };
    let usable = allowed && !revoked;
    match mode {
        TokenCountMode::Estimated => estimated,
        TokenCountMode::Shadow => {
            if usable {
                estimated.with_shadow(Some(prepared))
            } else {
                estimated
            }
        }
        TokenCountMode::Exact => {
            if !allowed {
                return estimated.with_fallback(TokenFactFallback::PoolNotAllowed);
            }
            if !arrival.observable() {
                return estimated.with_fallback(TokenFactFallback::UnobservableStream);
            }
            if revoked {
                return estimated.with_fallback(TokenFactFallback::FingerprintRevoked);
            }
            if !verified {
                // A token-ID prompt has no text to estimate from. Its routing
                // label (e.g. "token_ids:48640") would cost only a few tokens.
                // Size admission by the forwarded IDs, retaining the byte
                // estimate for revocation and the witness for verification.
                let mut estimated = estimated;
                if prepared.source() == TokenFactSource::ClientTokenIds {
                    estimated.tokens = prepared.tokens();
                    estimated.fingerprint = prepared.fingerprint();
                }
                return estimated
                    .with_shadow(Some(prepared))
                    .with_fallback(TokenFactFallback::FingerprintUnverified);
            }
            ContextTokens::from_prepared(prepared, arrival.estimated_tokens())
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use TokenCountMode::{Estimated, Exact, Shadow};

    fn fingerprint() -> TokenizerFingerprint {
        TokenizerFingerprint::from_parts(&["model-a", "{}", "vllm-tokenizer"])
    }

    #[test]
    fn unobservable_stream_keeps_the_estimate() {
        let prepared = TokenFacts::prepared_token_ids(100, fingerprint());
        let unobservable = ArrivalTokenFacts::new(50, Some(prepared)).with_observability(false);
        let context = resolve_context_tokens(Exact, unobservable, true, false, true);
        assert_eq!(context.tokens(), 50);
        assert_eq!(
            context.fallback(),
            Some(TokenFactFallback::UnobservableStream)
        );
        let observable = ArrivalTokenFacts::new(50, Some(prepared));
        let context = resolve_context_tokens(Exact, observable, true, false, true);
        assert_eq!(context.tokens(), 100);
        assert_eq!(context.source(), TokenFactSource::PreparedTokenIds);
    }

    #[test]
    fn exact_mode_probation_keeps_estimate_until_verified() {
        let prepared = TokenFacts::prepared_token_ids(98_304, fingerprint());
        let arrival = ArrivalTokenFacts::new(4, Some(prepared));
        let pending = resolve_context_tokens(Exact, arrival, true, false, false);
        assert_eq!(pending.tokens(), 4);
        assert_eq!(pending.shadow_tokens(), Some(98_304));
        assert_eq!(
            pending.fallback(),
            Some(TokenFactFallback::FingerprintUnverified)
        );
        let verified = resolve_context_tokens(Exact, arrival, true, false, true);
        assert_eq!(verified.tokens(), 98_304);
        assert_eq!(verified.fallback(), None);
    }

    #[test]
    fn cold_program_admission_can_revoke_a_client_id_estimate() {
        let prepared = TokenFacts::client_token_ids(48_640, fingerprint());
        let arrival = ArrivalTokenFacts::new(4, Some(prepared));
        let pending = resolve_context_tokens(Exact, arrival, true, false, false);
        assert_eq!(pending.tokens(), 48_640);
        assert_eq!(pending.fingerprint(), prepared.fingerprint());
        assert_eq!(pending.shadow_facts(), Some(prepared));
        let revoked = pending.fallback_if_revoked(true);
        assert_eq!(revoked.tokens(), 4);
        assert_eq!(
            revoked.fallback(),
            Some(TokenFactFallback::FingerprintRevoked)
        );
        assert_eq!(revoked.shadow_facts(), None);
        assert_eq!(pending.fallback_if_usage_unavailable(true).tokens(), 4);
        for mode in [Estimated, Shadow] {
            assert_eq!(
                resolve_context_tokens(mode, arrival, true, false, false).tokens(),
                4
            );
        }
        let unobservable = arrival.with_observability(false);
        assert_eq!(
            resolve_context_tokens(Exact, unobservable, true, false, false).tokens(),
            4
        );
    }

    #[test]
    fn fingerprint_is_stable_and_separator_safe() {
        let first = TokenizerFingerprint::from_parts(&["a", "bc"]);
        let second = TokenizerFingerprint::from_parts(&["a", "bc"]);
        let concatenated = TokenizerFingerprint::from_parts(&["ab", "c"]);
        assert_eq!(first, second);
        assert_ne!(first, concatenated);
        assert_eq!(first.as_hex().len(), 32);
    }

    #[test]
    fn estimated_mode_never_applies_prepared_count() {
        let arrival = ArrivalTokenFacts::new(
            100,
            Some(TokenFacts::prepared_token_ids(98_304, fingerprint())),
        );
        let context = resolve_context_tokens(Estimated, arrival, true, false, true);
        assert_eq!(context.tokens(), 100);
        assert_eq!(context.source(), TokenFactSource::Estimated);
        assert_eq!(context.shadow_tokens(), None);
    }

    #[test]
    fn shadow_mode_records_counterfactual_without_changing_decision() {
        let arrival =
            ArrivalTokenFacts::new(4, Some(TokenFacts::client_token_ids(98_304, fingerprint())));
        let context = resolve_context_tokens(Shadow, arrival, true, false, true);
        assert_eq!(context.tokens(), 4);
        assert_eq!(context.shadow_tokens(), Some(98_304));
    }

    #[test]
    fn exact_mode_applies_prepared_count_when_allowed() {
        let arrival =
            ArrivalTokenFacts::new(4, Some(TokenFacts::client_token_ids(98_304, fingerprint())));
        let context = resolve_context_tokens(Exact, arrival, true, false, true);
        assert_eq!(context.tokens(), 98_304);
        assert_eq!(context.source(), TokenFactSource::ClientTokenIds);
        assert_eq!(context.fallback(), None);
    }

    #[test]
    fn exact_mode_falls_back_when_pool_not_allowed_or_revoked() {
        let arrival =
            ArrivalTokenFacts::new(4, Some(TokenFacts::client_token_ids(98_304, fingerprint())));
        let not_allowed = resolve_context_tokens(Exact, arrival, false, false, true);
        assert_eq!(not_allowed.tokens(), 4);
        assert_eq!(
            not_allowed.fallback(),
            Some(TokenFactFallback::PoolNotAllowed)
        );
        let revoked = resolve_context_tokens(Exact, arrival, true, true, true);
        assert_eq!(revoked.tokens(), 4);
        assert_eq!(
            revoked.fallback(),
            Some(TokenFactFallback::FingerprintRevoked)
        );
    }

    #[test]
    fn exact_mode_labels_missing_prepared_fact() {
        let context = resolve_context_tokens(
            Exact,
            ArrivalTokenFacts::estimated_only(512),
            true,
            false,
            true,
        );
        assert_eq!(context.tokens(), 512);
        assert_eq!(context.fallback(), Some(TokenFactFallback::NoPreparedFact));
    }

    #[test]
    fn max_with_keeps_larger_demand_and_prefers_prepared_on_ties() {
        let estimated = ContextTokens::estimated(100)
            .with_shadow(Some(TokenFacts::prepared_token_ids(900, fingerprint())));
        let prepared =
            ContextTokens::from_prepared(TokenFacts::client_token_ids(100, fingerprint()), 100);
        let merged = estimated.max_with(prepared);
        assert_eq!(merged.tokens(), 100);
        assert_eq!(merged.source(), TokenFactSource::ClientTokenIds);
        assert_eq!(merged.shadow_tokens(), Some(900));

        let larger = ContextTokens::estimated(200);
        assert_eq!(merged.max_with(larger).tokens(), 200);
    }
}
