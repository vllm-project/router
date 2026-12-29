//! One-token checks and registration-scoped evidence from proxied requests.
use super::worker::{add_dp_rank_header, Worker, UNLABELED_WORKER_MODEL_ID};
use axum::body::{to_bytes, Body};
use serde_json::Value;
use std::io;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, LazyLock,
};
use std::time::{Duration, Instant};

pub(crate) const MAX_SCAN_BYTES: usize = 64 * 1024;

// A late response may only update the registration captured at dispatch.
#[derive(Debug, Default, Clone)]
pub(crate) struct GenerationEvidence(Arc<AtomicU64>);

impl GenerationEvidence {
    fn now_ms() -> u64 {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        // Reserve zero for a registration that has never served a token.
        START.elapsed().as_millis() as u64 + 1
    }

    pub(crate) fn record(&self) {
        self.0.fetch_max(Self::now_ms(), Ordering::Relaxed);
    }

    pub(crate) fn is_fresh(&self, window_ms: u64) -> bool {
        let last = self.0.load(Ordering::Relaxed);
        last != 0 && Self::now_ms().saturating_sub(last) < window_ms
    }
}

pub(crate) fn first_deadline(interval: u64, timeout: u64) -> io::Result<tokio::time::Instant> {
    let invalid = |msg: &'static str| io::Error::new(io::ErrorKind::InvalidInput, msg);
    if timeout == 0 {
        return Err(invalid(
            "--inference-probe-timeout-secs must be greater than 0",
        ));
    }
    tokio::time::Instant::now()
        .checked_add(Duration::from_secs(interval.max(1)))
        .ok_or_else(|| {
            invalid("--inference-probe-interval-secs is too large for the monotonic clock")
        })
}

fn failed(frame: &Value) -> bool {
    let mut choices = frame["choices"].as_array().into_iter().flatten();
    crate::protocols::spec::is_failed_response(frame)
        || choices.any(|c| {
            !c.is_object()
                || c["finish_reason"] == "error"
                || c["finish_reason"] == "content_filter"
        })
}

// Missing usage permits a text fallback. An explicit invalid count vetoes it.
fn generated_tokens(frame: &Value) -> Option<bool> {
    frame["usage"]
        .get("completion_tokens")
        .map(|n| n.as_u64().is_some_and(|n| n > 0))
}

/// A trailing token count can override earlier SSE text. JSON starts with no prior output.
pub(crate) fn inspect_generation(body: &[u8], prior: bool) -> Option<(bool, bool)> {
    if body.len() > MAX_SCAN_BYTES {
        return None;
    }
    let frame: Value = serde_json::from_slice(body).ok()?;
    if failed(&frame) {
        return None;
    }
    let choices = frame["choices"].as_array().map_or(&[][..], Vec::as_slice);
    let generated = match generated_tokens(&frame) {
        Some(false) => false,
        Some(true) => prior || !choices.is_empty(),
        None => {
            prior
                || choices.iter().any(|c| {
                    [&c["text"], &c["message"]["content"], &c["delta"]["content"]]
                        .into_iter()
                        .any(|s| s.as_str().is_some_and(|s| !s.is_empty()))
                })
        }
    };
    let finished = choices
        .iter()
        .any(|c| matches!(c["finish_reason"].as_str(), Some("stop" | "length")));
    Some((generated, finished))
}

pub(super) async fn probe_inference(
    worker: &dyn Worker,
    timeout_secs: u64,
) -> Result<(), (&'static str, String)> {
    // Following a redirect could attribute another worker's output to this one.
    static CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .pool_max_idle_per_host(0)
            .build()
            .expect("inference probe HTTP client")
    });
    let mut body = serde_json::json!({"prompt": "hi", "max_tokens": 1});
    if worker.model_id() != UNLABELED_WORKER_MODEL_ID {
        body["model"] = worker.model_id().into();
    }
    let request = CLIENT
        .post(worker.endpoint_url("/v1/completions"))
        .timeout(Duration::from_secs(timeout_secs))
        .json(&body);
    let request = add_dp_rank_header(request, worker.dp_rank());
    let response = worker
        .authorize_http_probe(request)
        .send()
        .await
        .map_err(|e| ("request_failed", e.to_string()))?;
    if !response.status().is_success() {
        return Err(("http_error", response.status().to_string()));
    }
    let bytes = to_bytes(Body::from_stream(response.bytes_stream()), MAX_SCAN_BYTES)
        .await
        .map_err(|e| ("unreadable_body", e.to_string()))?;
    let frame: Value =
        serde_json::from_slice(&bytes).map_err(|e| ("unreadable_body", e.to_string()))?;
    let choice = &frame["choices"][0];
    if !choice["text"].is_string() && !choice["message"]["content"].is_string() {
        return Err(("no_choice", "missing completion choice".into()));
    }
    if failed(&frame) || !matches!(choice["finish_reason"].as_str(), Some("stop" | "length")) {
        return Err((
            "abnormal_finish",
            "completion did not finish normally".into(),
        ));
    }
    if generated_tokens(&frame) != Some(true) {
        return Err(("zero_tokens", "no generated tokens".into()));
    }
    Ok(())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::{inspect_generation, GenerationEvidence, MAX_SCAN_BYTES};

    #[test]
    fn traffic_requires_generation_without_failure_markers() {
        let credited = |b: &[u8]| matches!(inspect_generation(b, false), Some((true, _)));
        for body in [
            r#"{"choices":[{"text":""}],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}]}"#,
            r#"{"choices":[{"message":{"content":"hi"}}]}"#,
            r#"{"choices":[{"delta":{"content":"hi"}}]}"#,
        ] {
            assert!(credited(body.as_bytes()), "{body}");
        }
        for body in [
            r#"{}"#,
            r#"{"usage":{"completion_tokens" : 1}}"#,
            r#"{"choices":null,"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[null],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"usage":{"completion_tokens":0},"metadata":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"usage":{"completion_tokens":null}}"#,
            r#"{"usage":{"completion_tokens":"1"}}"#,
            r#"{"choices":[{"text":"x","finish_reason":"error"}],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"error":{"message":"abort"}}"#,
            r#"{"object":"error","choices":[{"text":"x"}]}"#,
            r#"{"type":"error","choices":[{"text":"x"}],"usage":{"completion_tokens":1}}"#,
            r#"{"type":"response.failed","choices":[{"text":"x"}],"usage":{"completion_tokens":1}}"#,
            r#"{"status":"failed","choices":[{"text":"x"}],"usage":{"completion_tokens":1}}"#,
            r#"{"response":{"status":"cancelled"},"choices":[{"text":"x"}],"usage":{"completion_tokens":1}}"#,
        ] {
            assert!(!credited(body.as_bytes()), "{body}");
        }
        let mut body = br#"{"choices":[{"text":"x"}]}"#.to_vec();
        body.resize(MAX_SCAN_BYTES, b' ');
        assert!(credited(&body));
        body.push(b' ');
        assert!(!credited(&body));
    }

    #[test]
    fn only_recent_output_skips_the_probe() {
        let evidence = GenerationEvidence::default();
        assert!(!evidence.is_fresh(60_000));
        evidence.record();
        assert!(evidence.is_fresh(60_000));
        assert!(!evidence.is_fresh(0));
    }
}
