//! Bounded HTTP output observation for Completion and Chat.

use std::ops::ControlFlow;
use std::task::{ready, Poll};

use crate::core::inference_probe::{inspect_generation, GenerationEvidence, MAX_SCAN_BYTES};
use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};

use serde_json::Value;

use super::sse::{sse_lines, FrameScanner};

const MAX_OBSERVABLE_BYTES: usize = 1024 * 1024;

pub(super) fn observe_body_with(
    body: &[u8],
    predicate: impl FnOnce(Option<&[u8]>, &[u8]) -> ControlFlow<bool>,
) -> bool {
    body.len() <= MAX_OBSERVABLE_BYTES && matches!(predicate(None, body), ControlFlow::Break(true))
}

pub(super) struct CompletionOutputObserver {
    event: Vec<u8>,
    scanner: FrameScanner,
    first_event: bool,
    pending_cr_at_limit: bool,
    stopped: bool,
}

impl CompletionOutputObserver {
    pub(super) fn new(disabled: bool) -> Self {
        Self {
            event: Vec::new(),
            scanner: FrameScanner::default(),
            first_event: true,
            pending_cr_at_limit: false,
            stopped: disabled,
        }
    }

    fn stop(&mut self) {
        self.event = Vec::new();
        self.stopped = true;
    }

    pub(super) fn observe(&mut self, chunk: Option<&[u8]>) -> bool {
        self.observe_with(chunk, |event_type, data| {
            let (load, _) = inspect_output(event_type, data, None);
            if load {
                ControlFlow::Break(true)
            } else {
                ControlFlow::Continue(())
            }
        })
    }

    /// Return true only once, after a complete SSE event proves model output.
    /// None is clean EOF, not an empty chunk. It only resolves a pending CR
    /// delimiter; an unterminated event is never evidence.
    /// The bound counts wire bytes, including CRLF delimiters.
    pub(super) fn observe_with(
        &mut self,
        chunk: Option<&[u8]>,
        mut predicate: impl FnMut(Option<&[u8]>, &[u8]) -> ControlFlow<bool>,
    ) -> bool {
        if self.stopped {
            return false;
        }
        let eof = chunk.is_none();
        let mut chunk = chunk.unwrap_or_default();
        // A split LF belongs to the completed event, not the next one's budget.
        if self.event.is_empty() && self.scanner.skip_lf && chunk.starts_with(b"\n") {
            self.scanner.skip_lf = false;
            chunk = &chunk[1..];
        }
        while !chunk.is_empty() || (eof && self.pending_cr_at_limit) {
            let remaining = MAX_OBSERVABLE_BYTES - self.event.len();
            let scan_len = chunk.len().min(remaining + 1);
            let end = if std::mem::take(&mut self.pending_cr_at_limit) {
                self.scanner.skip_lf = false;
                Some(usize::from(chunk.starts_with(b"\n")))
            } else {
                self.scanner.frame_end(&chunk[..scan_len])
            };
            let consumed = end.unwrap_or(scan_len);
            if consumed > remaining {
                self.stop();
                return false;
            }
            self.event.extend_from_slice(&chunk[..consumed]);
            chunk = &chunk[consumed..];
            if end.is_some() {
                // Only a CR in the last available byte needs lookahead: an
                // optional LF would make this event too large to observe.
                if consumed == remaining && chunk.is_empty() && self.scanner.skip_lf {
                    self.pending_cr_at_limit = true;
                    return false;
                }
                let event = if std::mem::take(&mut self.first_event) {
                    self.event
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&self.event)
                } else {
                    &self.event
                };
                if let ControlFlow::Break(output) = inspect_event(event, &mut predicate) {
                    self.stop();
                    return output;
                }
                self.event.clear();
            }
        }
        if eof {
            self.stop();
        }
        false
    }
}

fn inspect_event(
    event: &[u8],
    predicate: impl FnOnce(Option<&[u8]>, &[u8]) -> ControlFlow<bool>,
) -> ControlFlow<bool> {
    let mut data = Vec::new();
    let mut event_type = None;
    for (line, _) in sse_lines(event) {
        if let Some(value) = line.strip_prefix(b"data:") {
            if !data.is_empty() {
                data.push(b'\n');
            }
            data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
        } else if let Some(value) = line.strip_prefix(b"event:") {
            event_type = Some(value.strip_prefix(b" ").unwrap_or(value));
        }
    }
    predicate(event_type, &data)
}

#[derive(Clone, Copy)]
pub(super) enum OutputRoute {
    Completion,
    ChatDelta,
    ChatMessage,
}

/// Inspect once for Completion load and, optionally, route-specific generated text.
/// Load ignores rejected events and keeps looking. A terminal event ends text
/// observation even if another choice in the same event contains text.
pub(super) fn inspect_output(
    event_type: Option<&[u8]>,
    data: &[u8],
    route: Option<OutputRoute>,
) -> (bool, ControlFlow<bool>) {
    if event_type == Some(b"error".as_slice()) || data.trim_ascii() == b"[DONE]" {
        return (false, ControlFlow::Break(false));
    }
    let mut terminal = event_type == Some(b"abort".as_slice());
    let mut generated = false;
    let mut load = false;
    if let Ok(value) = serde_json::from_slice::<Value>(data) {
        terminal |= route.is_some() && super::response_usage::is_failed_response(&value);
        let choices = value.get("choices").and_then(Value::as_array);
        for choice in choices.into_iter().flatten() {
            let text = match route {
                None | Some(OutputRoute::Completion) => choice.get("text"),
                Some(OutputRoute::ChatDelta) => choice.get("delta").and_then(|v| v.get("content")),
                Some(OutputRoute::ChatMessage) => {
                    choice.get("message").and_then(|v| v.get("content"))
                }
            };
            generated |= text.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
            if route.is_some() {
                terminal |= choice.get("finish_reason").and_then(Value::as_str) == Some("error");
            } else if generated {
                break;
            }
        }
        // Completion load rejects even an explicit null error field.
        load = matches!(route, None | Some(OutputRoute::Completion))
            && generated
            && value.get("error").is_none();
    }
    let output = if terminal || generated {
        ControlFlow::Break(generated && !terminal)
    } else {
        ControlFlow::Continue(())
    };
    (load, output)
}

pub(super) fn probe_evidence(
    evidence: Option<GenerationEvidence>,
    request_url: &str,
    echo: bool,
    response: &reqwest::Response,
) -> Option<GenerationEvidence> {
    // Prompt echoes can precede any generated token. A redirect can return
    // another worker's output. Forward both, but keep probing this worker.
    evidence.filter(|_| {
        !echo
            && response.status().is_success()
            && reqwest::Url::parse(request_url).is_ok_and(|url| url == *response.url())
            && response
                .headers()
                .get_all(http::header::CONTENT_ENCODING)
                .iter()
                .all(|value| value.as_bytes().eq_ignore_ascii_case(b"identity"))
    })
}

pub(super) fn observe_generation_body(evidence: Option<GenerationEvidence>, body: &[u8]) {
    if let Some(evidence) =
        evidence.filter(|_| matches!(inspect_generation(body, false), Some((true, _))))
    {
        evidence.record();
    }
}

/// Cap each data payload, but keep reading event names even after an oversized line.
fn generation_events() -> impl FnMut(Option<&[u8]>) -> ControlFlow<bool> {
    use ControlFlow::{Break, Continue};
    let (mut line, mut data) = (Vec::new(), Vec::new());
    let (mut first, mut skip_lf) = (true, false);
    let (mut generated, mut finished) = (false, false);
    move |chunk| {
        let Some(chunk) = chunk else {
            return Break(finished);
        };
        for (part, end) in sse_lines(chunk) {
            if std::mem::take(&mut skip_lf) && part.is_empty() && end == b"\n" {
                continue;
            }
            skip_lf = end == b"\r";
            // Allow a BOM, "data: " and one byte to detect overflow.
            let remaining = MAX_SCAN_BYTES + b"\xef\xbb\xbfdata: ".len() + 1 - line.len();
            line.extend_from_slice(&part[..part.len().min(remaining)]);
            if end.is_empty() {
                continue;
            }
            if std::mem::take(&mut first) && line.starts_with(b"\xef\xbb\xbf") {
                line.drain(..3);
            }
            if let Some(name) = line.strip_prefix(b"event:") {
                if matches!(name.trim_ascii(), b"abort" | b"error" | b"response.failed") {
                    return Break(false);
                }
            } else if let Some(value) = line.strip_prefix(b"data:") {
                if !data.is_empty() && data.len() <= MAX_SCAN_BYTES {
                    data.push(b'\n');
                }
                let value = value.strip_prefix(b" ").unwrap_or(value);
                let remaining = MAX_SCAN_BYTES + 1 - data.len();
                data.extend_from_slice(&value[..value.len().min(remaining)]);
            } else if line.is_empty() {
                if data.len() <= MAX_SCAN_BYTES && data.trim_ascii() == b"[DONE]" {
                    return Break(generated);
                }
                let Some((output, normal)) = inspect_generation(&data, generated) else {
                    return Break(false);
                };
                generated = output;
                finished = output && (finished || normal);
                data.clear();
            }
            line.clear();
        }
        Continue(())
    }
}

/// Forward each fragment immediately. A JSON prefix cannot prove the absence
/// of a trailing zero token count. SSE events are independent JSON documents.
pub(super) fn observe_generation_stream<S, E>(
    mut source: S,
    mut evidence: Option<GenerationEvidence>,
    is_sse: bool,
) -> impl Stream<Item = Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
{
    let mut json = Vec::new();
    let mut sse = generation_events();
    stream::poll_fn(move |cx| {
        let item = ready!(source.poll_next_unpin(cx));
        if let Some(selected) = &evidence {
            match item.as_ref().map(Result::as_deref).transpose() {
                Ok(chunk) if is_sse => {
                    if let ControlFlow::Break(success) = sse(chunk) {
                        if success {
                            selected.record();
                        }
                        evidence = None;
                    }
                }
                Ok(Some(bytes)) if bytes.len() <= MAX_SCAN_BYTES - json.len() => {
                    json.extend_from_slice(bytes)
                }
                Ok(None) => observe_generation_body(evidence.take(), &json),
                _ => evidence = None,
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
            let evidence = GenerationEvidence::default();
            let source = stream::iter([Ok(prefix.clone()), tail.clone()]);
            let mut stream = observe_generation_stream(source, Some(evidence.clone()), false);
            assert_eq!(stream.next().await, Some(Ok(prefix.clone())));
            assert_eq!(stream.next().await, Some(tail));
            assert!(!evidence.is_fresh(60_000));
            assert!(stream.next().await.is_none());
            assert_eq!(evidence.is_fresh(60_000), expected);
        }
    }

    async fn assert_sse_chunks(chunks: &[&'static [u8]], generated: bool) {
        let evidence = GenerationEvidence::default();
        let source = stream::iter(chunks.iter().map(|b| Ok::<_, ()>(Bytes::from_static(b))));
        let mut stream = observe_generation_stream(source, Some(evidence.clone()), true);
        for &chunk in chunks {
            assert!(!evidence.is_fresh(60_000));
            assert_eq!(stream.next().await.unwrap().unwrap(), chunk);
        }
        if chunks.last().unwrap().ends_with(b"[DONE]\n\n") {
            assert_eq!(evidence.is_fresh(60_000), generated, "{chunks:?}");
        }
        assert!(stream.next().await.is_none());
        assert_eq!(evidence.is_fresh(60_000), generated, "{chunks:?}");
    }

    #[tokio::test]
    async fn failed_sse_events_stop_observation_without_changing_the_stream() {
        let late = b"data: {\"choices\":[{\"text\":\"late\"}]}\n\n";
        for event in [
            "event: abort\ndata: {\"choices\":[{\"text\":\"echo\"}]}\n\n",
            "data: {\"object\":\"error\",\"choices\":[{\"text\":\"echo\"}]}\n\n",
            "data: {\"type\":\"response.failed\"}\n\n",
        ] {
            assert_sse_chunks(&[event.as_bytes(), late, b"data: [DONE]\n\n"], false).await;
        }
    }

    #[tokio::test]
    async fn sse_requires_a_normal_end_after_generated_text() {
        let text = b"data: {\"choices\":[{\"text\":\"x\"}]}\n\n";
        let done = b"data: [DONE]\n\n";
        for failure in [
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":0}}\n\n",
            "data: {\"usage\":{\"completion_tokens\":null}}\n\n",
            "data: {\"choices\":[{\"finish_reason\":\"abort\"}]}\n\n",
            "event: abort\ndata: {}\n\n",
            "event: error\ndata: {}\n\n",
            "event: response.failed\ndata: {}\n\n",
            "data: {\"type\":\"response.failed\"}\n\n",
        ] {
            assert_sse_chunks(&[text, failure.as_bytes(), done], false).await;
        }
        let stop = b"data: {\"choices\":[{\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":0}}\n\n";
        assert_sse_chunks(&[text, stop], false).await;
        assert_sse_chunks(&[text], false).await;
        assert_sse_chunks(&[text, done], true).await;
        let usage = b"data: {\"usage\":{\"completion_tokens\":1}}\n\n";
        assert_sse_chunks(&[usage, done], false).await;
        for finish in [
            "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[{\"finish_reason\":\"length\"}]}\n\n",
        ] {
            assert_sse_chunks(&[text, finish.as_bytes()], true).await;
            let abort = b"event: abort\ndata: {}\n\n";
            assert_sse_chunks(&[text, finish.as_bytes(), abort, done], false).await;
        }
    }

    #[tokio::test]
    async fn sse_observes_complete_events_across_transport_chunks() {
        let chunks: &[&[u8]] = &[
            br#"data: {"choices":[{"text":"."}]"#,
            b",\"usage\":{\"completion_tokens\":0}}\r\n\r",
            b"\ndata: {\"choices\":[]}\n\ndata: {\"choices\":[{\"delta\":{\"con",
            b"tent\":\"hi\"}}]}\n",
            b"\ndata: [DONE]\n\n",
        ];
        assert_sse_chunks(chunks, true).await;
    }

    fn assert_output_at(event: &[u8], complete_at: usize) {
        for split in 0..=event.len() {
            let mut observer = CompletionOutputObserver::new(false);
            assert_eq!(
                observer.observe(Some(&event[..split])),
                split >= complete_at,
                "split {split}"
            );
            assert_eq!(
                observer.observe(Some(&event[split..])),
                split < complete_at,
                "split {split}"
            );
            assert!(!observer.observe(Some(event)), "repeated output");
        }
        let mut observer = CompletionOutputObserver::new(false);
        for (index, byte) in event.iter().enumerate() {
            assert_eq!(
                observer.observe(Some(&[*byte])),
                index + 1 == complete_at,
                "byte {index}"
            );
        }
    }

    #[test]
    fn bare_cr_proves_complete_output_across_every_split() {
        let event = b"data: {\"choices\":\rdata: [{\"text\":\"output\"}]}\r\r";
        assert_output_at(event, event.len());
    }

    #[test]
    fn one_initial_bom_proves_output_across_every_split() {
        for ending in ["\n", "\r\n", "\r"] {
            for blank_line in ["", ending] {
                let event = format!(
                    "\u{feff}{blank_line}data: {{\"choices\":[{{\"text\":\"output\"}}]}}{ending}{ending}"
                );
                let complete_at = event.len() - usize::from(ending == "\r\n");
                assert_output_at(event.as_bytes(), complete_at);
            }
        }
    }

    #[test]
    fn later_or_duplicate_bom_is_not_a_stream_prefix() {
        for prefix in ["\u{feff}\u{feff}", ": first line\n\u{feff}", "\n\u{feff}"] {
            let event = format!("{prefix}data: {{\"choices\":[{{\"text\":\"not output\"}}]}}\r\r");
            for split in 0..=event.len() {
                let mut observer = CompletionOutputObserver::new(false);
                assert!(!observer.observe(Some(&event.as_bytes()[..split])));
                assert!(!observer.observe(Some(&event.as_bytes()[split..])));
            }
        }
    }

    #[test]
    fn output_requires_complete_lf_or_crlf_event_across_every_split() {
        for event in [
            b"data: {\"choices\":[{\"text\":\"output\"}]}\n\n".as_slice(),
            b"data: {\"choices\":[{\"text\":\"output\"}]}\r\n\r\n".as_slice(),
            b"data: {\"choices\":\r\ndata: [{\"text\":\"output\"}]}\n\r\n".as_slice(),
        ] {
            // The final CR completes a CRLF delimiter before its optional LF.
            assert_output_at(event, event.len() - usize::from(event.ends_with(b"\r\n")));
        }
    }

    #[test]
    fn comments_metadata_and_invalid_events_cannot_prove_output() {
        let mut observer = CompletionOutputObserver::new(false);
        for event in [
            ": comment containing data: [DONE]\n\n",
            "\n\n",
            "data:\r\n\r\n",
            "data: [DONE]\n\n",
            "data: {\"choices\":[{\"text\":\"\"}]}\n\n",
            "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n\n",
            "data: {\"error\":{},\"choices\":[{\"text\":\"not output\"}]}\n\n",
            "event: error\r\ndata: {\"choices\":[{\"text\":\"not output\"}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"chat, not completion\"}}]}\n\n",
            "data: not-json\n\n",
            "data: {\"choices\":[{\"text\":42}]}\n\n",
        ] {
            assert!(!observer.observe(Some(event.as_bytes())), "{event:?}");
        }
        assert!(observer.observe(Some(b"data: {\"choices\":[{\"text\":\"yes\"}]}\n\n")));
    }

    #[test]
    fn disabled_and_unterminated_events_cannot_prove_output() {
        let event = b"data: {\"choices\":[{\"text\":\"prompt echo\"}]}\n\n";
        assert!(!CompletionOutputObserver::new(true).observe(Some(event)));
        let mut observer = CompletionOutputObserver::new(false);
        assert!(!observer.observe(Some(&event[..event.len() - 1])));
        assert!(!observer.stopped);
        assert!(!observer.observe(None));
        assert_eq!(observer.event.capacity(), 0);
    }

    #[test]
    fn split_crlf_and_bare_cr_respect_the_event_budget() {
        let mut event = br#"data: {"choices":[{"text":"output"}]}"#.to_vec();
        event.resize(MAX_OBSERVABLE_BYTES - 4, b' ');
        event.extend_from_slice(b"\r\n\r\n");
        let mut exact = CompletionOutputObserver::new(false);
        assert!(!exact.observe(Some(b": ping\r\n\r")));
        assert!(exact.observe(Some(&[b"\n", event.as_slice()].concat())));

        event.insert(6, b' ');
        assert!(!CompletionOutputObserver::new(false).observe(Some(&event)));
        let (prefix, lf) = event.split_at(event.len() - 1);
        for (next, expected) in [
            (Some(lf), false),
            (Some(b":".as_slice()), true),
            (None, true),
        ] {
            let mut observer = CompletionOutputObserver::new(false);
            assert!(!observer.observe(Some(prefix)));
            assert!(!observer.observe(Some(b"")));
            assert_eq!(observer.observe(next), expected, "lookahead {next:?}");
            assert!(!observer.observe(None));
            assert_eq!(observer.event.capacity(), 0);
        }
    }

    #[test]
    fn oversized_event_disables_detection_before_buffer_growth() {
        let pending = vec![b'x'; MAX_OBSERVABLE_BYTES];
        let mut observer = CompletionOutputObserver::new(false);
        let unexpected = |_: Option<&[u8]>, _: &[u8]| panic!("oversized event reached callback");
        assert!(!observer.observe_with(Some(&pending), unexpected));
        assert_eq!(observer.event.len(), MAX_OBSERVABLE_BYTES);
        assert!(!observer.observe_with(Some(b"x\n\ndata: too late\n\n"), unexpected));
        assert_eq!(observer.event.capacity(), 0);
        assert!(observer.stopped);
        assert!(!observer.observe_with(Some(b"data: still disabled\n\n"), unexpected));
    }

    #[test]
    fn callback_can_stop_without_evidence_and_skip_later_events() {
        let mut observer = CompletionOutputObserver::new(false);
        let inspect = |event: Option<&[u8]>, data: &[u8]| match (event, data) {
            (None, b"wait") => ControlFlow::Continue(()),
            (Some(b"stop"), b"first\nsecond") => ControlFlow::Break(false),
            _ => panic!("stopped observer inspected another event"),
        };
        assert!(!observer.observe_with(Some(b"data: wait\n\n"), inspect));
        assert!(!observer.stopped);
        assert!(observer.event.capacity() > 0);
        assert!(!observer.observe_with(
            Some(b"event: stop\r\ndata: first\r\ndata: second\r\n\r\ndata: too late\n\n"),
            inspect,
        ));
        assert!(observer.stopped);
        assert_eq!(observer.event.capacity(), 0);
        assert!(!observer.observe_with(Some(b"data: still stopped\n\n"), inspect));
    }

    #[test]
    fn complete_body_observation_is_bounded_before_callback() {
        let mut body = vec![b' '; MAX_OBSERVABLE_BYTES];
        assert!(observe_body_with(&body, |event, bytes| {
            assert!(event.is_none());
            assert_eq!(bytes, body.as_slice());
            ControlFlow::Break(true)
        }));
        body.push(b' ');
        assert!(!observe_body_with(&body, |_, _| panic!(
            "oversized body reached callback"
        )));
    }

    #[test]
    fn generated_text_respects_route_and_terminal_precedence() {
        use OutputRoute::{ChatDelta, ChatMessage, Completion};

        let wait = ControlFlow::Continue(());
        let text = ControlFlow::Break(true);
        let stop = ControlFlow::Break(false);
        for (json, expected) in [
            (
                r#"{"error":null,"choices":[{"text":" ","finish_reason":"stop"}]}"#,
                [text, wait, wait],
            ),
            (
                r#"{"choices":[{"delta":{"content":"ok"}}]}"#,
                [wait, text, wait],
            ),
            (
                r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"length"}]}"#,
                [wait, wait, text],
            ),
            (
                r#"{"choices":[{"text":"","delta":{"content":42},"message":{"content":[]}}]}"#,
                [wait; 3],
            ),
            (
                r#"{"choices":[{"prompt_token_ids":[1],"delta":{"role":"assistant","reasoning":"hidden","tool_calls":[{}]},"message":{"role":"assistant","reasoning_content":"hidden","tool_calls":[{}]}}]}"#,
                [wait; 3],
            ),
            (
                r#"{"choices":[],"usage":{"completion_tokens":1}}"#,
                [wait; 3],
            ),
            (r#"{"choices":[{"text":"partial"}"#, [wait; 3]),
            (
                r#"{"choices":[{"text":"","finish_reason":"stop"},{"finish_reason":"length"}]}"#,
                [wait; 3],
            ),
            (
                r#"{"choices":[{"text":"x"},{"finish_reason":"abort"}]}"#,
                [stop; 3],
            ),
            (
                r#"{"choices":[{"delta":{"content":"x"}},{"finish_reason":"error"}]}"#,
                [stop; 3],
            ),
            (r#"{"object":"error","choices":[{"text":"x"}]}"#, [stop; 3]),
            (
                r#"{"error":{},"choices":[{"message":{"content":"x"}}]}"#,
                [stop; 3],
            ),
        ] {
            let actual = [Completion, ChatDelta, ChatMessage]
                .map(|route| inspect_output(None, json.as_bytes(), Some(route)).1);
            assert_eq!(actual, expected, "{json}");
        }
    }
}
