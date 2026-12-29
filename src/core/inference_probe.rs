//! One-token checks and registration-scoped evidence from proxied requests.
use super::worker::{add_dp_rank_header, Worker, UNLABELED_WORKER_MODEL_ID};
use std::ops::ControlFlow;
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

pub(crate) fn first_deadline(interval_secs: u64) -> std::io::Result<tokio::time::Instant> {
    tokio::time::Instant::now()
        .checked_add(Duration::from_secs(interval_secs.max(1)))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--inference-probe-interval-secs is too large for the monotonic clock",
            )
        })
}

// Ignore metadata and logprobs. Only generation fields can qualify a worker.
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

impl Generation {
    fn failed(&self) -> bool {
        self.error.is_some()
            || crate::protocols::spec::has_failure_marker(
                self.object.as_deref(),
                self.kind.as_deref(),
                self.status.as_deref(),
                self.response.as_ref().and_then(|r| r.status.as_deref()),
            )
            || self.choices.iter().flatten().any(|c| {
                matches!(
                    c.finish_reason.as_deref(),
                    Some("error" | "abort" | "content_filter")
                )
            })
    }

    // Missing usage permits a text fallback for traffic. Invalid counts veto it.
    fn generated_tokens(&self) -> Option<bool> {
        self.usage
            .as_ref()?
            .get("completion_tokens")
            .map(|n| n.as_u64().is_some_and(|n| n > 0))
    }
}

/// Inspect a complete JSON response or one complete SSE event.
pub(crate) fn inspect_generation(body: &[u8]) -> ControlFlow<bool> {
    if body.len() > MAX_SCAN_BYTES {
        return ControlFlow::Continue(());
    }
    let Ok(frame) = serde_json::from_slice::<Generation>(body) else {
        return ControlFlow::Continue(());
    };
    if frame.failed() {
        return ControlFlow::Break(false);
    }
    if frame.choices.as_ref().is_some_and(Vec::is_empty) {
        return ControlFlow::Continue(());
    }
    let generated = frame.generated_tokens().unwrap_or_else(|| {
        frame.choices.iter().flatten().any(|c| {
            [
                c.text.as_ref(),
                c.message.as_ref().and_then(|m| m.content.as_ref()),
                c.delta.as_ref().and_then(|m| m.content.as_ref()),
            ]
            .into_iter()
            .flatten()
            .any(|s| !s.is_empty())
        })
    });
    if generated {
        ControlFlow::Break(true)
    } else {
        ControlFlow::Continue(())
    }
}

pub(super) async fn probe_inference(
    worker: &dyn Worker,
    timeout_secs: u64,
) -> Result<(), (&'static str, String)> {
    // Following a redirect could attribute another worker's output to this one.
    static CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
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
    let mut response = worker
        .authorize_http_probe(request)
        .send()
        .await
        .map_err(|e| ("request_failed", e.to_string()))?;
    if !response.status().is_success() {
        return Err(("http_error", response.status().to_string()));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| ("unreadable_body", e.to_string()))?
    {
        if chunk.len() > MAX_SCAN_BYTES - bytes.len() {
            return Err(("unreadable_body", "probe response too large".into()));
        }
        bytes.extend_from_slice(&chunk);
    }
    let frame: Generation =
        serde_json::from_slice(&bytes).map_err(|e| ("unreadable_body", e.to_string()))?;
    let choice = frame
        .choices
        .as_deref()
        .and_then(|choices| choices.first())
        .filter(|c| c.text.is_some() || c.message.as_ref().is_some_and(|m| m.content.is_some()))
        .ok_or_else(|| ("no_choice", "missing completion choice".to_owned()))?;
    if frame.failed() || !matches!(choice.finish_reason.as_deref(), Some("stop" | "length")) {
        return Err((
            "abnormal_finish",
            "completion did not finish normally".into(),
        ));
    }
    if frame.generated_tokens() != Some(true) {
        return Err(("zero_tokens", "no generated tokens".into()));
    }
    Ok(())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::{inspect_generation, GenerationEvidence, MAX_SCAN_BYTES};
    use std::ops::ControlFlow;

    #[test]
    fn traffic_requires_generation_without_failure_markers() {
        let credited = |b: &[u8]| inspect_generation(b) == ControlFlow::Break(true);
        for body in [
            r#"{"usage":{"completion_tokens" : 1}}"#,
            r#"{"choices":[{"text":""}],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}]}"#,
            r#"{"choices":[{"message":{"content":"hi"}}]}"#,
            r#"{"choices":[{"delta":{"content":"hi"}}]}"#,
        ] {
            assert!(credited(body.as_bytes()), "{body}");
        }
        for body in [
            r#"{}"#,
            r#"{"choices":[],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"usage":{"completion_tokens":0},"metadata":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"usage":{"completion_tokens":null}}"#,
            r#"{"usage":{"completion_tokens":"1"}}"#,
            r#"{"choices":[{"text":"x","finish_reason":"error"}],"usage":{"completion_tokens":1}}"#,
            r#"{"choices":[{"text":"x"}],"error":{"message":"abort"}}"#,
            r#"{"object":"error","choices":[{"text":"x"}]}"#,
            r#"{"type":"error","usage":{"completion_tokens":1}}"#,
            r#"{"type":"response.failed","usage":{"completion_tokens":1}}"#,
            r#"{"status":"failed","usage":{"completion_tokens":1}}"#,
            r#"{"response":{"status":"cancelled"},"usage":{"completion_tokens":1}}"#,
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
