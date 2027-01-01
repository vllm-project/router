//! Bounded HTTP output observation for Completion and Chat, and for the
//! generation streams that hold a peer fetch slot.

use std::ops::ControlFlow;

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

/// Which events of a route's stream show that prefill, and so a peer fetch,
/// is over. Routes without one keep the peer fetch slot until the body ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PeerFetchOutput {
    /// `/v1/completions` and `/v1/chat/completions`: any event with a non-empty
    /// `choices` list. vLLM sends its first such event (for chat, the role-only
    /// delta) only after the engine's first output, so after prefill. SSE
    /// comments (heartbeats), usage-only events (`choices: []`) and error
    /// events are not output.
    Choices,
    /// `/v1/responses`: an event whose `type` ends in `.delta`
    /// (`output_text.delta`, `reasoning_text.delta`,
    /// `function_call_arguments.delta`, ...). vLLM sends `response.created` and
    /// `response.in_progress` before the engine runs; the deltas only follow
    /// engine output.
    ResponsesDelta,
}

impl PeerFetchOutput {
    pub(super) fn for_route(route: &str) -> Option<Self> {
        match route {
            "/v1/completions" | "/v1/chat/completions" => Some(Self::Choices),
            "/v1/responses" => Some(Self::ResponsesDelta),
            _ => None,
        }
    }

    fn matches(self, event_type: Option<&[u8]>, data: &[u8]) -> bool {
        if event_type == Some(b"error".as_slice()) {
            return false;
        }
        let Ok(value) = serde_json::from_slice::<Value>(data) else {
            return false;
        };
        if value.get("error").is_some() {
            return false;
        }
        match self {
            Self::Choices => value
                .get("choices")
                .and_then(Value::as_array)
                .is_some_and(|choices| !choices.is_empty()),
            Self::ResponsesDelta => value
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.ends_with(".delta")),
        }
    }
}

/// Detects the first engine output on a stream of the given kind. Used to free
/// a peer fetch source slot once prefill (and so the fetch) is over; a stream
/// without such an event keeps the slot until the body ends.
pub(super) struct PeerFetchOutputObserver {
    events: CompletionOutputObserver,
    output: PeerFetchOutput,
}

impl PeerFetchOutputObserver {
    pub(super) fn new(output: PeerFetchOutput) -> Self {
        Self {
            events: CompletionOutputObserver::new(false),
            output,
        }
    }

    /// True only once, at the first output event.
    pub(super) fn observe(&mut self, chunk: &[u8]) -> bool {
        let output = self.output;
        self.events.observe_with(Some(chunk), |event_type, data| {
            if output.matches(event_type, data) {
                ControlFlow::Break(true)
            } else {
                ControlFlow::Continue(())
            }
        })
    }
}

/// Observe the protocol outcome of a Chat Completions SSE body. Use the same
/// bounded event framing as output observation and leave forwarding to the caller.
pub(super) struct OpenAiSseOutcome {
    events: CompletionOutputObserver,
    saw_done: bool,
}

impl OpenAiSseOutcome {
    pub(super) fn new() -> Self {
        Self {
            events: CompletionOutputObserver::new(false),
            saw_done: false,
        }
    }

    pub(super) fn observe_chunk(&mut self, chunk: &[u8]) {
        self.observe(Some(chunk));
    }

    pub(super) fn finish(mut self) -> bool {
        // A wire error or an event exceeding the observation bound stopped
        // the observer before EOF, so it cannot certify this stream.
        if self.events.stopped {
            return false;
        }
        self.observe(None);
        self.saw_done
    }

    fn observe(&mut self, chunk: Option<&[u8]>) {
        self.events.observe_with(chunk, |event_type, data| {
            if event_type == Some(b"error".as_slice()) || event_type == Some(b"abort".as_slice()) {
                self.saw_done = false;
                return ControlFlow::Break(false);
            }
            if data.trim_ascii() == b"[DONE]" {
                self.saw_done = true;
            } else if serde_json::from_slice::<Value>(data)
                .is_ok_and(|value| is_failed_completion(&value))
            {
                self.saw_done = false;
                return ControlFlow::Break(false);
            }
            ControlFlow::Continue(())
        });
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

pub(super) fn is_failed_completion(value: &Value) -> bool {
    super::response_usage::is_failed_response(value)
        || value["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice.get("finish_reason").and_then(Value::as_str) == Some("error"))
        })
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
        terminal |= route.is_some() && is_failed_completion(&value);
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
            if route.is_none() && generated {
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

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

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

    fn assert_peer_output(output: PeerFetchOutput, held: &[&str], freed: &[&str]) {
        for event in held {
            let mut observer = PeerFetchOutputObserver::new(output);
            assert!(!observer.observe(event.as_bytes()), "{output:?} {event:?}");
        }
        for event in freed {
            let mut observer = PeerFetchOutputObserver::new(output);
            assert!(observer.observe(event.as_bytes()), "{output:?} {event:?}");
        }
    }

    #[test]
    fn choices_output_is_any_choices_event_but_not_heartbeats_or_metadata() {
        assert_peer_output(
            PeerFetchOutput::Choices,
            &[
                ": keepalive\n\n",
                "event: ping\ndata: {}\n\n",
                "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n\n",
                "data: {\"error\":{},\"choices\":[{\"delta\":{\"content\":\"no\"}}]}\n\n",
                "event: error\ndata: {\"choices\":[{\"delta\":{\"content\":\"no\"}}]}\n\n",
                "data: {\"error\":{\"message\":\"failed\"}}\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"no\"}\n\n",
                "data: [DONE]\n\n",
            ],
            &[
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "data: {\"choices\":[{\"text\":\"completion\"}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"chat\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0}]}}]}\n\n",
            ],
        );
    }

    #[test]
    fn responses_output_is_a_delta_event_not_a_lifecycle_event() {
        assert_peer_output(
            PeerFetchOutput::ResponsesDelta,
            &[
                ": keepalive\n\n",
                "event: response.created\ndata: {\"type\":\"response.created\"}\n\n",
                "data: {\"type\":\"response.in_progress\"}\n\n",
                "data: {\"type\":\"response.output_item.added\"}\n\n",
                "data: {\"type\":\"response.content_part.added\"}\n\n",
                "data: {\"type\":\"response.web_search_call.in_progress\"}\n\n",
                "data: {\"type\":\"response.output_text.done\"}\n\n",
                "data: {\"type\":\"response.completed\"}\n\n",
                "data: {\"type\":\"error\",\"message\":\"failed\"}\n\n",
                "event: error\ndata: {\"type\":\"response.output_text.delta\"}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"chat, not responses\"}}]}\n\n",
            ],
            &[
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n",
                "data: {\"type\":\"response.reasoning_text.delta\",\"delta\":\"Let\"}\n\n",
                "data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{\"}\n\n",
            ],
        );
    }

    #[test]
    fn peer_fetch_output_is_chosen_by_route() {
        for (route, output) in [
            ("/v1/completions", Some(PeerFetchOutput::Choices)),
            ("/v1/chat/completions", Some(PeerFetchOutput::Choices)),
            ("/v1/responses", Some(PeerFetchOutput::ResponsesDelta)),
            ("/generate", None),
            ("/v1/embeddings", None),
        ] {
            assert_eq!(PeerFetchOutput::for_route(route), output, "{route}");
        }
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
