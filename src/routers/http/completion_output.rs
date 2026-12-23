//! Conservative model-output detection for proxied Completion SSE streams.

use super::sse::{sse_lines, FrameScanner};

const MAX_OBSERVABLE_BYTES: usize = 1024 * 1024;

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

    /// Return true only once, after a complete SSE event proves model output.
    /// None is clean EOF, not an empty chunk. It only resolves a pending CR
    /// delimiter; an unterminated event is never evidence.
    /// The bound counts wire bytes, including CRLF delimiters.
    pub(super) fn observe(&mut self, chunk: Option<&[u8]>) -> bool {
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
                if event_has_output(event) {
                    self.stop();
                    return true;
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

fn event_has_output(event: &[u8]) -> bool {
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
    if event_type == Some(b"error".as_slice()) {
        return false;
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&data) else {
        return false;
    };
    value.get("error").is_none()
        && value
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|choices| {
                choices.iter().any(|choice| {
                    choice
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|text| !text.is_empty())
                })
            })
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
    fn crlf_budget_includes_split_lf_and_only_clean_eof_resolves_a_final_cr() {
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
        let mut observer = CompletionOutputObserver::new(false);
        assert!(!observer.observe(Some(&vec![b'x'; MAX_OBSERVABLE_BYTES])));
        assert_eq!(observer.event.len(), MAX_OBSERVABLE_BYTES);
        let text = b"data: {\"choices\":[{\"text\":\"too late\"}]}\n\n";
        assert!(!observer.observe(Some(&[b"x\n\n", text.as_slice()].concat())));
        assert_eq!(observer.event.capacity(), 0);
        assert!(observer.stopped);
        assert!(!observer.observe(Some(text)));
    }
}
