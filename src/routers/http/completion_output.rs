//! SSE model-output and first-token detection for proxied HTTP streams.

use serde_json::Value;

use super::sse::{sse_lines, FrameScanner};

const MAX_EVENT_BYTES: usize = 1024 * 1024;

#[derive(Default)]
struct SseFramer {
    event: Vec<u8>,
    scanner: FrameScanner,
    saw_first_event: bool,
    stopped: bool,
}

impl SseFramer {
    fn observe<T>(
        &mut self,
        mut chunk: &[u8],
        idle: T,
        overflow: T,
        mut on_event: impl FnMut(&[u8]) -> Option<T>,
    ) -> T {
        if self.stopped {
            return overflow;
        }
        while !chunk.is_empty() {
            let scan_len = chunk.len().min(MAX_EVENT_BYTES - self.event.len() + 1);
            let end = self.scanner.frame_end(&chunk[..scan_len]);
            let consumed = end.unwrap_or(scan_len);
            if consumed > MAX_EVENT_BYTES - self.event.len() {
                self.event.clear();
                self.stopped = true;
                return overflow;
            }
            self.event.extend_from_slice(&chunk[..consumed]);
            chunk = &chunk[consumed..];
            if end.is_some() {
                let event = if !std::mem::replace(&mut self.saw_first_event, true) {
                    self.event
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&self.event)
                } else {
                    &self.event
                };
                let decision = on_event(event);
                self.event.clear();
                if let Some(outcome) = decision {
                    self.stopped = true;
                    return outcome;
                }
            }
        }
        idle
    }
}

pub(super) struct CompletionOutputObserver {
    framer: SseFramer,
}

impl CompletionOutputObserver {
    pub(super) fn new(disabled: bool) -> Self {
        Self {
            framer: SseFramer {
                stopped: disabled,
                ..SseFramer::default()
            },
        }
    }

    /// Return true only once, after a complete SSE event proves model output.
    /// No EOF flush: an unterminated event is not evidence. Oversized events
    /// permanently disable detection for this attempt without affecting bytes.
    /// The bound counts wire bytes, including CRLF delimiters.
    pub(super) fn observe(&mut self, chunk: &[u8]) -> bool {
        self.framer.observe(chunk, false, false, |event| {
            event_has_output(event).then_some(true)
        })
    }
}

#[derive(Default)]
pub(super) struct FirstTokenObserver {
    framer: SseFramer,
    wait_for_done: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Observation {
    Pending,
    Output,
    End,
}

impl FirstTokenObserver {
    pub(super) fn new(wait_for_done: bool) -> Self {
        Self {
            framer: SseFramer::default(),
            wait_for_done,
        }
    }

    pub(super) fn observe(&mut self, bytes: &[u8]) -> Observation {
        let wait_for_done = self.wait_for_done;
        self.framer
            .observe(bytes, Observation::Pending, Observation::End, |event| {
                match classify_first_token_event(event, wait_for_done) {
                    Observation::Pending => None,
                    terminal => Some(terminal),
                }
            })
    }
}

fn parse_sse_event(event: &[u8]) -> (Option<&[u8]>, Option<Vec<u8>>) {
    let mut data: Option<Vec<u8>> = None;
    let mut event_type = None;
    for (line, _) in sse_lines(event) {
        if let Some(value) = line.strip_prefix(b"data:") {
            let payload = value.strip_prefix(b" ").unwrap_or(value);
            match &mut data {
                Some(buf) => {
                    buf.push(b'\n');
                    buf.extend_from_slice(payload);
                }
                None => data = Some(payload.to_vec()),
            }
        } else if let Some(value) = line.strip_prefix(b"event:") {
            event_type = Some(value.strip_prefix(b" ").unwrap_or(value));
        }
    }
    (event_type, data)
}

fn event_has_output(event: &[u8]) -> bool {
    let (event_type, Some(data)) = parse_sse_event(event) else {
        return false;
    };
    if event_type == Some(b"error".as_slice()) {
        return false;
    }
    let Ok(value) = serde_json::from_slice::<Value>(&data) else {
        return false;
    };
    value.get("error").is_none()
        && value.get("object").and_then(Value::as_str) != Some("error")
        && value
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(|choices| choices.iter().any(|choice| nonempty(choice.get("text"))))
}

fn nonempty(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn function_output(value: &Value) -> bool {
    nonempty(value.get("name")) || nonempty(value.get("arguments"))
}

fn classify_first_token_event(event: &[u8], wait_for_done: bool) -> Observation {
    let (event_type, data) = parse_sse_event(event);
    if event_type == Some(b"error".as_slice()) {
        return Observation::End;
    }
    let Some(data) = data else {
        return Observation::Pending;
    };
    if data == b"[DONE]" {
        return if wait_for_done {
            Observation::Output
        } else {
            Observation::End
        };
    }
    let Ok(value) = serde_json::from_slice::<Value>(&data) else {
        return Observation::Pending;
    };
    if value.get("error").is_some_and(|error| !error.is_null())
        || value.get("object").and_then(Value::as_str) == Some("error")
    {
        return Observation::End;
    }
    if wait_for_done {
        return Observation::Pending;
    }
    let Some(choices) = value.get("choices").and_then(Value::as_array) else {
        return Observation::Pending;
    };
    for choice in choices {
        if nonempty(choice.get("text"))
            || choice
                .get("token_ids")
                .and_then(Value::as_array)
                .is_some_and(|ids| !ids.is_empty())
        {
            return Observation::Output;
        }
        if let Some(delta) = choice.get("delta") {
            if ["content", "reasoning", "reasoning_content", "refusal"]
                .iter()
                .any(|field| nonempty(delta.get(field)))
                || delta.get("function_call").is_some_and(function_output)
                || delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|calls| {
                        calls
                            .iter()
                            .any(|call| call.get("function").is_some_and(function_output))
                    })
            {
                return Observation::Output;
            }
        }
    }
    Observation::Pending
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn assert_output_at(event: &[u8], complete_at: usize) {
        for split in 0..=event.len() {
            let mut observer = CompletionOutputObserver::new(false);
            assert_eq!(
                observer.observe(&event[..split]),
                split >= complete_at,
                "split {split}"
            );
            assert_eq!(
                observer.observe(&event[split..]),
                split < complete_at,
                "split {split}"
            );
            assert!(!observer.observe(event), "output transition is idempotent");
        }
        let mut observer = CompletionOutputObserver::new(false);
        for (index, byte) in event.iter().enumerate() {
            assert_eq!(
                observer.observe(&[*byte]),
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
                assert!(!observer.observe(&event.as_bytes()[..split]));
                assert!(!observer.observe(&event.as_bytes()[split..]));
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
            "data: {\"object\":\"error\",\"choices\":[{\"text\":\"not output\"}]}\n\n",
            "event: error\r\ndata: {\"choices\":[{\"text\":\"not output\"}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"chat, not completion\"}}]}\n\n",
            "data: not-json\n\n",
            "data: {\"choices\":[{\"text\":42}]}\n\n",
        ] {
            assert!(!observer.observe(event.as_bytes()), "{event:?}");
        }
        assert!(observer.observe(b"data: {\"choices\":[{\"text\":\"yes\"}]}\n\n"));
    }

    #[test]
    fn disabled_and_unterminated_events_cannot_prove_output() {
        let event = b"data: {\"choices\":[{\"text\":\"prompt echo\"}]}\n\n";
        assert!(!CompletionOutputObserver::new(true).observe(event));
        let mut observer = CompletionOutputObserver::new(false);
        assert!(!observer.observe(&event[..event.len() - 1]));
        assert!(!observer.framer.stopped);
    }

    #[test]
    fn oversized_event_disables_detection_before_buffer_growth() {
        let mut observer = CompletionOutputObserver::new(false);
        assert!(!observer.observe(&vec![b'x'; MAX_EVENT_BYTES]));
        assert_eq!(observer.framer.event.len(), MAX_EVENT_BYTES);
        assert!(!observer.observe(b"x\n\ndata: {\"choices\":[{\"text\":\"false positive\"}]}\n\n"));
        assert!(observer.framer.event.is_empty());
        assert!(observer.framer.stopped);
        assert!(!observer.observe(b"data: {\"choices\":[{\"text\":\"still disabled\"}]}\n\n"));
    }

    #[test]
    fn first_token_observer_handles_formats_splits_errors_and_wait_for_done() {
        for frame in [
            "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n",
            "data: {\"choices\":[{\"token_ids\":[17],\"text\":\"\"}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"cannot comply\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"function_call\":{\"name\":\"lookup\"}}}]}\n\n",
            "\u{feff}data: {\"choices\":[{\"delta\":{\"content\":\"bom\"}}]}\r\r",
        ] {
            assert_eq!(
                FirstTokenObserver::default().observe(frame.as_bytes()),
                Observation::Output,
                "{frame:?}"
            );
        }

        let mut observer = FirstTokenObserver::default();
        assert_eq!(
            observer.observe(
                b"event: message\nid: 1\n: keepalive\ndata: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":\n"
            ),
            Observation::Pending
        );
        assert_eq!(
            observer.observe(b"data: [{\"index\":1,\"text\":\"hello\"}]}\n\n"),
            Observation::Output
        );

        for (event, done_outcome) in [
            ("data: {\"error\":\"failed\"}\n\n", Observation::End),
            (
                "data: {\"object\":\"error\",\"message\":\"backend failed\"}\n\n",
                Observation::End,
            ),
            (
                "event: error\ndata: {\"choices\":[{\"text\":\"not output\"}]}\n\n",
                Observation::End,
            ),
            ("event: error\n\n", Observation::End),
            ("data: [DONE]\n\n", Observation::Output),
        ] {
            for (wait_for_done, expected) in [(false, Observation::End), (true, done_outcome)] {
                let mut obs = FirstTokenObserver::new(wait_for_done);
                if wait_for_done {
                    assert_eq!(
                        obs.observe(b"data: {\"choices\":[{\"text\":\"echoed prompt\"}]}\n\n"),
                        Observation::Pending
                    );
                }
                for &b in &event.as_bytes()[..event.len() - 1] {
                    assert_eq!(obs.observe(&[b]), Observation::Pending);
                }
                assert_eq!(obs.observe(b"\n"), expected, "{event:?}");
                assert_eq!(obs.observe(b"data: [DONE]\n\n"), Observation::End);
            }
        }

        for wait_for_done in [false, true] {
            let mut obs = FirstTokenObserver::new(wait_for_done);
            assert_eq!(
                obs.observe(&vec![b'x'; MAX_EVENT_BYTES + 1]),
                Observation::End
            );
            assert_eq!(obs.observe(b"data: [DONE]\n\n"), Observation::End);
        }
    }
}
