//! Tells an engine that refuses work because its queue is full from one that is
//! broken. Both answer 503, with the same error type; only the message differs.
use axum::http::StatusCode;
use bytes::Bytes;
use std::time::Duration;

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
