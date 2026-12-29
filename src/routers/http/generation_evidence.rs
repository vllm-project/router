//! Observe the selected worker's response without changing downstream framing.

use super::completion_output::CompletionOutputObserver;
use crate::core::{
    body_shows_generated_tokens,
    generation_evidence::{inspect_generation, MAX_SCAN_BYTES},
    worker::GenerationEvidence,
    Worker,
};
use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use std::ops::ControlFlow;
use std::task::{ready, Poll};

pub(super) fn for_response(
    evidence: Option<GenerationEvidence>,
    worker: &dyn Worker,
    path: &str,
    echo: bool,
    response: &reqwest::Response,
) -> Option<GenerationEvidence> {
    // Prompt echoes can precede any generated token. A redirect can return
    // another worker's output. Forward both, but keep probing this worker.
    evidence.filter(|_| {
        !echo
            && response.status().is_success()
            && reqwest::Url::parse(&worker.endpoint_url(path))
                .is_ok_and(|url| url == *response.url())
            && response
                .headers()
                .get_all(http::header::CONTENT_ENCODING)
                .iter()
                .all(|value| value.as_bytes().eq_ignore_ascii_case(b"identity"))
    })
}

pub(super) fn observe_body(evidence: Option<GenerationEvidence>, body: &[u8]) {
    if let Some(evidence) = evidence {
        if body_shows_generated_tokens(body) {
            evidence.note_generation_evidence();
        }
    }
}

/// Forward each fragment immediately. A JSON prefix cannot prove the absence
/// of a trailing zero token count. SSE events are independent JSON documents.
pub(super) fn observe_stream<S, E>(
    mut source: S,
    mut evidence: Option<GenerationEvidence>,
    is_sse: bool,
) -> impl Stream<Item = Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
{
    let mut json = Vec::new();
    let mut sse = is_sse.then(|| CompletionOutputObserver::new(false));
    stream::poll_fn(move |cx| {
        let item = ready!(source.poll_next_unpin(cx));
        if let Some(selected) = &evidence {
            let chunk = match &item {
                Some(Ok(bytes)) => Some(bytes.as_ref()),
                Some(Err(_)) => {
                    evidence = None;
                    return Poll::Ready(item);
                }
                None => None,
            };
            if let Some(sse) = &mut sse {
                if sse.observe_with(chunk, |event, data| {
                    if matches!(event, Some(b"error" | b"abort" | b"response.failed"))
                        || data.trim_ascii() == b"[DONE]"
                    {
                        ControlFlow::Break(false)
                    } else {
                        inspect_generation(data)
                    }
                }) {
                    selected.note_generation_evidence();
                    evidence = None;
                }
            } else if let Some(bytes) = chunk {
                if bytes.len() > MAX_SCAN_BYTES - json.len() {
                    evidence = None;
                    json = Vec::new();
                } else {
                    json.extend_from_slice(bytes);
                }
            } else {
                observe_body(evidence.take(), &json);
            }
        }
        Poll::Ready(item)
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn json_waits_for_clean_eof_before_crediting_text() {
        let prefix = Bytes::from_static(br#"{"choices":[{"text":".","finish_reason":"length"}]"#);
        for (tail, expected) in [
            (
                Ok(Bytes::from_static(br#","usage":{"completion_tokens":0}}"#)),
                false,
            ),
            (Ok(Bytes::from_static(b"}")), true),
            (Ok(Bytes::new()), false),
            (Err("truncated"), false),
        ] {
            let worker = GenerationEvidence::default();
            let source = stream::iter([Ok(prefix.clone()), tail.clone()]);
            let mut stream = observe_stream(source, Some(worker.clone()), false);
            assert_eq!(stream.next().await, Some(Ok(prefix.clone())));
            assert_eq!(stream.next().await, Some(tail));
            assert_eq!(worker.last_generation_ts(), 0);
            assert!(stream.next().await.is_none());
            assert_eq!(worker.last_generation_ts() > 0, expected);
        }
    }

    #[tokio::test]
    async fn failed_sse_events_stop_observation_without_changing_the_stream() {
        for event in [
            "event: abort\ndata: {\"choices\":[{\"text\":\"echo\"}]}\n\n",
            "data: {\"object\":\"error\",\"choices\":[{\"text\":\"echo\"}]}\n\n",
            "data: {\"type\":\"response.failed\"}\n\n",
        ] {
            let worker = GenerationEvidence::default();
            let chunks = [
                Ok::<_, ()>(Bytes::from_static(event.as_bytes())),
                Ok(Bytes::from_static(
                    b"data: {\"choices\":[{\"text\":\"late\"}]}\n\n",
                )),
            ];
            let stream = observe_stream(stream::iter(chunks.clone()), Some(worker.clone()), true);
            assert_eq!(stream.collect::<Vec<_>>().await, chunks);
            assert_eq!(worker.last_generation_ts(), 0, "{event}");
        }
    }

    #[tokio::test]
    async fn sse_observes_complete_events_across_transport_chunks() {
        let worker = GenerationEvidence::default();
        let chunks: &[&[u8]] = &[
            br#"data: {"choices":[{"text":"."}]"#,
            b",\"usage\":{\"completion_tokens\":0}}\r\n\r",
            b"\ndata: {\"choices\":[]}\n\ndata: {\"choices\":[{\"delta\":{\"con",
            b"tent\":\"hi\"}}]}\n",
            b"\ndata: [DONE]\n\n",
        ];
        let source = stream::iter(
            chunks
                .iter()
                .map(|bytes| Ok::<_, ()>(Bytes::from_static(bytes))),
        );
        let mut stream = observe_stream(source, Some(worker.clone()), true);
        for &chunk in chunks {
            assert_eq!(worker.last_generation_ts(), 0);
            assert_eq!(stream.next().await.unwrap().unwrap(), chunk);
        }
        assert!(worker.last_generation_ts() > 0);
    }
}
