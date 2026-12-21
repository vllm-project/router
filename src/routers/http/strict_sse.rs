use super::{
    sse::{sse_lines, FrameScanner},
    usage_stream::is_supported_path,
};
use crate::kv_index::observation::MAX_USAGE_BYTES;
use axum::{body::Body, extract::Request, middleware::Next, response::Response};
use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use http::{header, Method};
use std::pin::Pin;

const INVALID_FRAME: &str = "upstream sent a malformed SSE frame";
const OVERSIZED_FRAME: &str = "upstream SSE frame exceeded the validation limit";

pub(crate) async fn validate_response(request: Request, next: Next) -> Response {
    let path = request.uri().path();
    let enabled = request.method() == Method::POST && is_supported_path(path);
    let named_error = path == "/v1/responses";
    let response = next.run(request).await;
    let headers = response.headers();
    let sse = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("text/event-stream")
            })
        });
    let encoded = headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|value| !value.as_bytes().eq_ignore_ascii_case(b"identity"));
    if !enabled || !response.status().is_success() || !sse || encoded {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(
        parts,
        Body::from_stream(validate_stream(
            body.into_data_stream(),
            named_error,
            MAX_USAGE_BYTES,
        )),
    )
}

fn valid_frame(frame: &[u8]) -> bool {
    let mut fields = sse_lines(frame).filter_map(|(line, _)| {
        if line == b"data" {
            return Some(&b""[..]);
        }
        let data = line.strip_prefix(b"data:")?;
        Some(data.strip_prefix(b" ").unwrap_or(data))
    });
    let Some(first) = fields.next() else {
        return true;
    };
    let mut joined = Vec::new();
    let payload = if let Some(second) = fields.next() {
        joined.extend_from_slice(first);
        for field in std::iter::once(second).chain(fields) {
            joined.push(b'\n');
            joined.extend_from_slice(field);
        }
        joined.as_slice()
    } else {
        first
    };
    payload == b"[DONE]" || serde_json::from_slice::<serde_json::Value>(payload).is_ok()
}

struct State<S> {
    source: Option<Pin<Box<S>>>,
    scanner: FrameScanner,
    pending: Bytes,
    frame: Vec<u8>,
    first_frame: bool,
}

fn validate_stream<S, E>(
    source: S,
    named_error: bool,
    limit: usize,
) -> impl Stream<Item = Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    let state = State {
        source: Some(Box::pin(source)),
        scanner: FrameScanner::default(),
        pending: Bytes::new(),
        frame: Vec::new(),
        first_frame: true,
    };
    stream::unfold(state, move |mut state| async move {
        let reason = loop {
            if state.pending.is_empty() {
                state.pending = match state.source.as_mut()?.next().await {
                    Some(Ok(chunk)) if chunk.is_empty() => continue,
                    Some(Ok(chunk)) => chunk,
                    Some(Err(error)) => {
                        state.source = None;
                        return Some((Err(error), state));
                    }
                    None => return None,
                };
            }

            // The previous complete frame ended at a CR. Forward a split
            // optional LF without counting it toward the next frame.
            if state.frame.is_empty() && state.scanner.skip_lf && state.pending[0] == b'\n' {
                state.scanner.skip_lf = false;
                let lf = state.pending.split_to(1);
                return Some((Ok(lf), state));
            }

            let scan_len = state.pending.len().min(limit - state.frame.len());
            let end = state.scanner.frame_end(&state.pending[..scan_len]);
            state
                .frame
                .extend_from_slice(&state.pending.split_to(end.unwrap_or(scan_len)));
            if end.is_some() {
                let frame = if std::mem::take(&mut state.first_frame) {
                    state
                        .frame
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&state.frame)
                } else {
                    &state.frame
                };
                if !valid_frame(frame) {
                    break INVALID_FRAME;
                }
                let frame = Bytes::from(std::mem::take(&mut state.frame));
                return Some((Ok(frame), state));
            }
            if state.frame.len() == limit {
                break OVERSIZED_FRAME;
            }
        };

        // Drop the upstream stream before yielding the terminal error.
        state.source = None;
        state.pending = Bytes::new();
        state.frame.clear();
        let event = if named_error { "event: error\n" } else { "" };
        let error = serde_json::json!({"message": reason, "type": "upstream_error"});
        let payload = if named_error {
            serde_json::json!({
                "type": "error",
                "code": "upstream_error",
                "message": reason,
                "param": null,
                "error": error,
            })
        } else {
            serde_json::json!({"error": error})
        };
        Some((
            Ok(Bytes::from(format!("{event}data: {payload}\n\n"))),
            state,
        ))
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    async fn output(input: &[u8], chunk_size: usize, named_error: bool, limit: usize) -> Vec<u8> {
        let source = stream::iter(
            input
                .chunks(chunk_size)
                .map(|chunk| Ok::<_, std::io::Error>(Bytes::copy_from_slice(chunk))),
        );
        validate_stream(source, named_error, limit)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flat_map(Result::unwrap)
            .collect()
    }

    #[tokio::test]
    async fn terminates_before_forwarding_the_invalid_frame_or_any_following_frame() {
        let prefix = b": comment\r\n\r\ndata: {\n data: ignored\ndata: \"key\": \"\xc3\xa9\"\ndata: }\n\n";
        let mut input = prefix.to_vec();
        input.extend_from_slice(b"data: {\"broken\":\n\ndata: [DONE]\n\n");
        for chunk_size in [1, 5, input.len()] {
            for named_error in [false, true] {
                let result = output(&input, chunk_size, named_error, 1024).await;
                let error = result.strip_prefix(prefix).unwrap();
                let error = if named_error {
                    error.strip_prefix(b"event: error\n").unwrap()
                } else {
                    error
                };
                let data = error.strip_prefix(b"data: ").unwrap();
                let parsed: serde_json::Value = serde_json::from_slice(data).unwrap();
                assert_eq!(parsed["error"]["message"], INVALID_FRAME);
                if named_error {
                    assert_eq!(parsed["type"], "error");
                    assert_eq!(parsed["message"], INVALID_FRAME);
                }
            }
        }
    }

    #[tokio::test]
    async fn response_layer_only_validates_successful_unencoded_sse() {
        use axum::{body::to_bytes, middleware::from_fn, routing::post, Router};
        use http::StatusCode;
        use tower::ServiceExt;

        let malformed = "data: nope\n\n";
        for (path, status, content_type, encoding, strict, rewritten) in [
            (
                "/v1/chat/completions",
                StatusCode::OK,
                "text/event-stream",
                "identity",
                true,
                true,
            ),
            (
                "/v1/completions",
                StatusCode::OK,
                "text/event-stream",
                "identity",
                false,
                false,
            ),
            (
                "/v1/responses",
                StatusCode::BAD_GATEWAY,
                "text/event-stream",
                "identity",
                true,
                false,
            ),
            (
                "/v1/responses",
                StatusCode::OK,
                "text/event-stream",
                "gzip",
                true,
                false,
            ),
            (
                "/v1/responses",
                StatusCode::OK,
                "application/json",
                "identity",
                true,
                false,
            ),
            (
                "/generate",
                StatusCode::OK,
                "text/event-stream",
                "identity",
                true,
                false,
            ),
        ] {
            let mut app = Router::new().route(
                path,
                post(move || async move {
                    Response::builder()
                        .status(status)
                        .header(header::CONTENT_TYPE, content_type)
                        .header(header::CONTENT_ENCODING, encoding)
                        .header(header::CONTENT_LENGTH, malformed.len())
                        .body(Body::from(malformed))
                        .unwrap()
                }),
            );
            if strict {
                app = app.route_layer(from_fn(validate_response));
            }
            let response = app
                .oneshot(Request::post(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), status);
            assert_eq!(
                response.headers().contains_key(header::CONTENT_LENGTH),
                !rewritten
            );
            let bytes = to_bytes(response.into_body(), 1024).await.unwrap();
            if rewritten {
                assert!(String::from_utf8_lossy(&bytes).contains(INVALID_FRAME));
            } else {
                assert_eq!(bytes, malformed);
            }
        }
    }

    #[tokio::test]
    async fn preserves_done_and_rejects_frames_that_exceed_the_buffer_limit() {
        let done = b"data: [DONE]\n\n";
        assert_eq!(output(done, 1, false, done.len()).await, done);
        let result = output(done, 1, false, done.len() - 1).await;
        assert!(String::from_utf8(result).unwrap().contains(OVERSIZED_FRAME));
    }
}
