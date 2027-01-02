//! Tells an engine that refuses work because its queue is full from one that is
//! broken. Both answer 503, with the same error type; only the message differs.
use axum::http::StatusCode;
use bytes::Bytes;
use parking_lot::RwLock;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::core::Worker;

/// What vLLM (`--max-num-queued-reqs`, `--max-num-queued-tokens`) and SGLang
/// (`--max-queued-requests`, without and with priority scheduling) answer.
/// Compared as a whole: vLLM's 503 for a faulted engine ends the same way.
const REFUSALS: [&str; 4] = [
    "The engine is currently busy and cannot accept new requests. \
     Please try again later or on a different instance.",
    "The engine has reached its prefill token backlog limit. \
     Please try again later or on a different instance.",
    "The request queue is full.",
    "The request is aborted by a higher priority request.",
];

/// The refusals above are below 300 bytes.
const MAX_REFUSAL_BYTES: u64 = 1024;

/// The body of a small error follows its headers at once. A worker that hangs in
/// between must not hold up the retry on another worker.
const BODY_TIMEOUT: Duration = Duration::from_secs(1);

/// How long all requests avoid a worker after it refused one.
const COOLDOWN: Duration = Duration::from_secs(1);

/// Workers whose queue was full a moment ago, with the time of the last refusal.
/// A worker that refuses at once has no load, so without this the load-based
/// policies would keep choosing it.
#[derive(Debug, Default)]
pub(super) struct FullQueues(RwLock<HashMap<String, Instant>>);

impl FullQueues {
    pub(super) fn mark(&self, url: &str) {
        tracing::debug!("Queue of {url} is full, avoiding it for {COOLDOWN:?}");
        let now = Instant::now();
        let mut refusals = self.0.write();
        refusals.retain(|_, refused| now.duration_since(*refused) < COOLDOWN);
        refusals.insert(url.to_string(), now);
    }

    pub(super) fn among(&self, workers: &[Arc<dyn Worker>]) -> Vec<Arc<dyn Worker>> {
        let refusals = self.0.read();
        if refusals.is_empty() {
            return Vec::new();
        }
        let full = |worker: &&Arc<dyn Worker>| {
            refusals
                .get(worker.url())
                .is_some_and(|refused| refused.elapsed() < COOLDOWN)
        };
        workers.iter().filter(full).cloned().collect()
    }

    /// Whether any worker is avoided now, also one that serves another model.
    pub(super) fn any(&self) -> bool {
        let refusals = self.0.read();
        refusals
            .values()
            .any(|refused| refused.elapsed() < COOLDOWN)
    }
}

/// vLLM has one limit for all data-parallel ranks of a server, so look for another
/// server first. SGLang has one per rank, so then look for another rank.
pub(super) fn without(
    workers: &[Arc<dyn Worker>],
    avoided: &[Arc<dyn Worker>],
) -> Option<Vec<Arc<dyn Worker>>> {
    let rest = |same: fn(&dyn Worker, &dyn Worker) -> bool| {
        let rest: Vec<_> = workers
            .iter()
            .filter(|worker| {
                !avoided
                    .iter()
                    .any(|other| same(other.as_ref(), worker.as_ref()))
            })
            .cloned()
            .collect();
        (!rest.is_empty()).then_some(rest)
    };
    rest(|a, b| a.base_url() == b.base_url()).or_else(|| rest(|a, b| a.url() == b.url()))
}

/// What a policy gets when only `rest` of the workers may be used. KV-aware routing
/// and session pins (`bindings`) need the whole list to keep their bindings, so they
/// get the other workers as an exclusion.
pub(super) fn candidates<'a>(
    workers: &'a [Arc<dyn Worker>],
    rest: Option<&'a [Arc<dyn Worker>]>,
    excluded: &'a [String],
    bindings: bool,
) -> (&'a [Arc<dyn Worker>], Cow<'a, [String]>) {
    let Some(rest) = rest else {
        return (workers, excluded.into());
    };
    if !bindings {
        return (rest, excluded.into());
    }
    let (kept, mut left_out): (Vec<_>, Vec<_>) = workers
        .iter()
        .map(|worker| worker.url().to_string())
        .partition(|url| rest.iter().any(|worker| worker.url() == url));
    // Also leave out the workers that failed before the refusal, unless that
    // leaves none.
    if kept.iter().any(|url| !excluded.contains(url)) {
        left_out.extend(kept.into_iter().filter(|url| excluded.contains(url)));
    }
    (workers, left_out.into())
}

fn is_refusal(body: &[u8]) -> bool {
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    // SGLang's `/v1/chat/completions` has the message at the top level.
    let message = body.pointer("/error/message").or(body.get("message"));
    message
        .and_then(|message| message.as_str())
        .is_some_and(|message| REFUSALS.contains(&message))
}

/// Whether the worker refused the request because its queue is full. Reads the
/// body of a small 503 to find out, and returns an equal response.
pub(super) async fn detect_refusal(response: reqwest::Response) -> (reqwest::Response, bool) {
    if response.status() != StatusCode::SERVICE_UNAVAILABLE
        || response
            .content_length()
            .is_none_or(|length| length > MAX_REFUSAL_BYTES)
    {
        return (response, false);
    }
    let mut copy = http::Response::new(());
    *copy.status_mut() = response.status();
    *copy.version_mut() = response.version();
    *copy.headers_mut() = response.headers().clone();

    let body: Result<Bytes, std::io::Error> =
        match tokio::time::timeout(BODY_TIMEOUT, response.bytes()).await {
            Ok(body) => body.map_err(std::io::Error::other),
            Err(_) => Err(std::io::ErrorKind::TimedOut.into()),
        };
    let refused = body.as_ref().is_ok_and(|body| is_refusal(body));
    let body = match body {
        Ok(body) => reqwest::Body::from(body),
        // Callers handle a broken body themselves.
        Err(error) => {
            reqwest::Body::wrap_stream(futures_util::stream::iter([Err::<Bytes, _>(error)]))
        }
    };
    (copy.map(|()| body).into(), refused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[test]
    fn a_full_queue_is_forgotten_after_the_cooldown() {
        let workers: Vec<Arc<dyn Worker>> = ["http://a", "http://b"]
            .map(|url| {
                Arc::new(BasicWorker::new(url.to_string(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .into();
        let queues = FullQueues::default();
        assert!(!queues.any() && queues.among(&workers).is_empty());
        queues.mark("http://a");
        assert!(queues.any());
        let full = queues.among(&workers);
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].url(), "http://a");

        let past = Instant::now().checked_sub(COOLDOWN).unwrap();
        queues.0.write().insert("http://a".to_string(), past);
        assert!(!queues.any() && queues.among(&workers).is_empty());
        // The next refusal drops the old entry.
        queues.mark("http://b");
        assert_eq!(queues.0.read().len(), 1);
    }

    #[test]
    fn only_queue_limits_are_refusals() {
        for message in REFUSALS {
            for body in [
                serde_json::json!({"error": {"message": message, "code": 503}}),
                serde_json::json!({"object": "error", "message": message, "code": 503}),
            ] {
                assert!(is_refusal(body.to_string().as_bytes()), "{body}");
            }
        }
        for body in [
            // vLLM's EngineFaultedError.
            r#"{"error":{"message":"The engine has faulted and cannot accept new requests. Please try again later or on a different instance.","type":"Service Unavailable","param":null,"code":503}}"#,
            r#"{"error":{"message":"Generation is paused."}}"#,
            r#"{"error":"The request queue is full."}"#,
            "The request queue is full.",
            "",
        ] {
            assert!(!is_refusal(body.as_bytes()), "{body}");
        }
    }
}
