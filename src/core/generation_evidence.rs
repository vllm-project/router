//! Evidence that a worker really produced generated tokens for a proxied user
//! request.
//!
//! The observational inference probe ([`crate::core::inference_probe`]) exists
//! to catch a worker that answers but cannot infer. A worker that is already
//! serving real traffic has answered that question by itself, so
//! [`crate::core::WorkerRegistry::start_inference_probe`] skips it while its
//! evidence is fresh, instead of spending a real one-token generation on it
//! every interval.
//!
//! Two pieces live here:
//!
//! * the monotonic evidence clock ([`now_millis`]) — milliseconds since this
//!   process started, derived from an [`Instant`], never from `SystemTime`, so
//!   a wall-clock jump cannot make evidence look fresh forever;
//! * the bounded body scan ([`body_shows_generated_tokens`]) used by the
//!   HTTP relay paths to decide whether a 2xx response actually
//!   carries a generation. It applies the same bar as the probe itself: a bare
//!   2xx with an empty `choices: []` is *not* evidence.
//!
//! Evidence is recorded per worker (see `Worker::note_generation_evidence`).
//! A hung stream stops producing chunks, its evidence goes stale, and the
//! worker is probed again on a later sweep — that self-healing property is why
//! skipping a busy worker is safe.

use std::ops::ControlFlow;
use std::sync::OnceLock;
use std::time::Instant;

/// Process-start reference for the monotonic evidence clock.
fn process_start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// Monotonic milliseconds since this process started, never `0`.
///
/// The evidence clock must not be a wall-clock timestamp: `SystemTime` can jump
/// backwards (NTP step, suspend/resume), which would make stale evidence look
/// fresh and silently stop probing a worker that has stopped generating.
///
/// It must also never return `0`, because `0` is the "no generation seen yet"
/// sentinel (see `Worker::last_generation_ts`): a worker that first served
/// within the process's first millisecond would otherwise be indistinguishable
/// from one that has never served. Clamping the first millisecond to `1` keeps
/// the clock monotonic non-decreasing and the sentinel unambiguous.
pub fn now_millis() -> u64 {
    let millis: u64 = process_start()
        .elapsed()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX);
    millis.max(1)
}

/// Upper bound on how much of a response body the evidence scan inspects.
///
/// Never credit a prefix. A trailing usage field can veto earlier choice text.
pub(crate) const MAX_SCAN_BYTES: usize = 64 * 1024;

/// Deserialize only the fields used to qualify a complete JSON response or
/// SSE event. Metadata and logprobs must never supply generation evidence.
#[derive(serde::Deserialize)]
struct Generation {
    choices: Option<Vec<Choice>>,
    usage: Option<serde_json::Value>,
    error: Option<serde::de::IgnoredAny>,
    object: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    status: Option<String>,
    response: Option<ResponseStatus>,
}

#[derive(serde::Deserialize)]
struct ResponseStatus {
    status: Option<String>,
}

#[derive(serde::Deserialize)]
struct Choice {
    finish_reason: Option<String>,
    text: Option<String>,
    message: Option<Message>,
    delta: Option<Message>,
}

#[derive(serde::Deserialize)]
struct Message {
    content: Option<String>,
}

pub fn body_shows_generated_tokens(body: &[u8]) -> bool {
    inspect_generation(body) == ControlFlow::Break(true)
}

/// An explicit failure ends observation even if later SSE events contain text.
pub(crate) fn inspect_generation(body: &[u8]) -> ControlFlow<bool> {
    if body.len() > MAX_SCAN_BYTES {
        return ControlFlow::Continue(());
    }
    let Ok(frame) = serde_json::from_slice::<Generation>(body) else {
        return ControlFlow::Continue(());
    };
    let choices = frame.choices.as_deref();
    if frame.error.is_some()
        || crate::protocols::spec::has_failure_marker(
            frame.object.as_deref(),
            frame.kind.as_deref(),
            frame.status.as_deref(),
            frame.response.as_ref().and_then(|r| r.status.as_deref()),
        )
        || choices.is_some_and(|items| {
            items.iter().any(|choice| {
                matches!(
                    choice.finish_reason.as_deref(),
                    Some("error" | "abort" | "content_filter")
                )
            })
        })
    {
        return ControlFlow::Break(false);
    }
    if choices.is_some_and(<[_]>::is_empty) {
        return ControlFlow::Continue(());
    }

    // An explicit zero or malformed count vetoes the text fallback. A bare
    // usage document can qualify, but the empty choices of an SSE trailer cannot.
    let generated = if let Some(count) = frame
        .usage
        .as_ref()
        .and_then(|usage| usage.get("completion_tokens"))
    {
        count.as_u64().is_some_and(|tokens| tokens > 0)
    } else {
        choices.is_some_and(|items| {
            items.iter().any(|choice| {
                [
                    choice.text.as_deref(),
                    choice.message.as_ref().and_then(|m| m.content.as_deref()),
                    choice.delta.as_ref().and_then(|m| m.content.as_deref()),
                ]
                .into_iter()
                .flatten()
                .any(|text| !text.is_empty())
            })
        })
    };
    if generated {
        ControlFlow::Break(true)
    } else {
        ControlFlow::Continue(())
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_well_formed_completion_with_usage() {
        let body = br#"{"id":"cmpl-1","choices":[{"text":".","index":0,"finish_reason":"length"}],"usage":{"completion_tokens":1,"prompt_tokens":1}}"#;
        assert!(body_shows_generated_tokens(body));
    }

    #[test]
    fn accepts_a_positive_token_count_with_empty_text() {
        // A legitimate end-of-sequence token can yield empty text while still
        // being a completed generation (the probe accepts this too).
        let body =
            br#"{"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":3}}"#;
        assert!(body_shows_generated_tokens(body));
    }

    #[test]
    fn tolerates_whitespace_around_the_separator() {
        let body = b"{\"usage\": {\"completion_tokens\" : 12 }}";
        assert!(body_shows_generated_tokens(body));
    }

    #[test]
    fn accepts_a_chat_completion_without_usage() {
        let body = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        assert!(body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_a_bare_2xx_body() {
        assert!(!body_shows_generated_tokens(b"{}"));
        assert!(!body_shows_generated_tokens(br#"{"status":"ok"}"#));
    }

    #[test]
    fn rejects_empty_choices() {
        // This is exactly the probe's own `no_choice` outcome: 200, no token.
        let body = br#"{"id":"cmpl-1","choices":[],"usage":{"completion_tokens":1}}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_zero_tokens() {
        let body = br#"{"choices":[{"text":"","index":0,"finish_reason":"length"}],"usage":{"completion_tokens":0}}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_an_explicit_zero_even_when_a_choice_carries_text() {
        // The probe tests' `Reply::ZeroTokens` fixture: a non-empty text with
        // `completion_tokens: 0`. `probe_inference` classifies this body as
        // `zero_tokens`, so it must not count as evidence either -- otherwise a
        // worker that never generates tokens could keep its sweep skipped and
        // `inference_ok` pinned to 1 for as long as it keeps answering.
        let body = br#"{"choices":[{"text":".","finish_reason":"length"}],"usage":{"completion_tokens":0}}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_failed_choices_and_unrelated_token_counts() {
        for body in [
            r#"{"choices":[{"text":".","finish_reason":"error"}],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"."}],"usage":{"completion_tokens":0},"metadata":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"."}],"usage":{"completion_tokens":null}}"#,
            r#"{"choices":[{"text":"."}],"error":{"message":"aborted"}}"#,
        ] {
            assert!(!body_shows_generated_tokens(body.as_bytes()), "{body}");
        }
    }

    #[test]
    fn rejects_failed_responses_even_with_text_and_positive_usage() {
        for mut frame in [
            serde_json::json!({"object": "error"}),
            serde_json::json!({"type": "error"}),
            serde_json::json!({"type": "response.failed"}),
            serde_json::json!({"status": "failed"}),
            serde_json::json!({"response": {"status": "cancelled"}}),
        ] {
            frame["choices"] = serde_json::json!([{"text": ".", "finish_reason": "stop"}]);
            frame["usage"] = serde_json::json!({"completion_tokens": 1});
            assert!(
                !body_shows_generated_tokens(frame.to_string().as_bytes()),
                "{frame}"
            );
        }
    }

    #[test]
    fn accepts_text_only_when_the_token_count_is_absent() {
        // Same shape with the usage field removed: no count to veto, so the
        // text fallback applies (a streamed chunk, or a worker that omits usage).
        let body = br#"{"choices":[{"text":".","finish_reason":"length"}]}"#;
        assert!(body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_an_error_shaped_body() {
        let body = br#"{"error":{"message":"engine cannot infer","type":"internal"}}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_a_choice_without_a_text_field() {
        let body = br#"{"choices":[{"index":0,"finish_reason":"error"}]}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn rejects_a_completion_tokens_field_that_is_not_a_number() {
        let body = br#"{"usage":{"completion_tokens":"1"}}"#;
        assert!(!body_shows_generated_tokens(body));
    }

    #[test]
    fn never_credits_a_truncated_prefix() {
        let mut body = Vec::new();
        body.extend_from_slice(br#"{"choices":[{"text":"."}]"#);
        body.resize(MAX_SCAN_BYTES + 8, b' ');
        body.extend_from_slice(br#","usage":{"completion_tokens":0}}"#);
        assert!(!body_shows_generated_tokens(&body));
    }

    #[test]
    fn evidence_clock_is_monotonic_and_nonzero_after_start() {
        let first = now_millis();
        let second = now_millis();
        assert!(second >= first);
        // `0` is the "never served" sentinel, so the clock must not hand it out
        // even when this test runs inside the process's first millisecond.
        assert!(
            first > 0,
            "the evidence clock must never return the sentinel"
        );
    }
}
