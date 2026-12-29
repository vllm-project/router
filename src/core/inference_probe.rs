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

fn choices(frame: &Value) -> &[Value] {
    frame["choices"].as_array().map_or(&[], Vec::as_slice)
}

fn failed(frame: &Value) -> bool {
    crate::protocols::spec::is_failed_response(frame)
        || choices(frame)
            .iter()
            .any(|c| c["finish_reason"] == "error" || c["finish_reason"] == "content_filter")
}

// Missing usage permits a text fallback. An explicit invalid count vetoes it.
fn generated_tokens(frame: &Value) -> Option<bool> {
    frame["usage"]
        .get("completion_tokens")
        .map(|n| n.as_u64().is_some_and(|n| n > 0))
}

/// Only a failure ends observation. Unreadable events leave prior SSE output intact.
pub(crate) fn inspect_generation(body: &[u8], prior: bool) -> Option<(bool, bool)> {
    if body.is_empty() || body.len() > MAX_SCAN_BYTES {
        return Some((prior, false));
    }
    let Ok(frame) = serde_json::from_slice::<Value>(body) else {
        return Some((prior, false));
    };
    if failed(&frame) {
        return None;
    }
    let tokens = generated_tokens(&frame);
    if tokens == Some(false) {
        return Some((false, false));
    }
    let choices = choices(&frame);
    if choices.iter().any(|c| !c.is_object()) {
        return Some((prior, false));
    }
    let output = |c: &Value| {
        if tokens == Some(true) {
            return c["text"].is_string() || c["message"].is_object() || c["delta"].is_object();
        }
        [&c["text"], &c["message"]["content"], &c["delta"]["content"]]
            .into_iter()
            .any(|s| s.as_str().is_some_and(|s| !s.is_empty()))
    };
    let generated = prior || choices.iter().any(output);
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
    if failed(&frame)
        || choices(&frame).iter().any(|c| !c.is_object())
        || !matches!(choice["finish_reason"].as_str(), Some("stop" | "length"))
    {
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
    use super::GenerationEvidence;

    #[test]
    fn only_recent_output_skips_the_probe() {
        let evidence = GenerationEvidence::default();
        assert!(!evidence.is_fresh(60_000));
        evidence.record();
        assert!(evidence.is_fresh(60_000));
        assert!(!evidence.is_fresh(0));
    }
}
