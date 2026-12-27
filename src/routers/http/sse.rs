//! SSE framing shared by local response consumers; payload semantics stay local.

use super::response_usage::is_failed_response;

#[derive(Default)]
pub(super) struct FrameScanner {
    line_has_bytes: bool,
    pub(super) skip_lf: bool,
}

impl FrameScanner {
    // CR, LF and CRLF all terminate lines. Process CR immediately and remember
    // to ignore its optional LF, including when it arrives in a later chunk.
    pub(super) fn frame_end(&mut self, bytes: &[u8]) -> Option<usize> {
        let mut offset = 0;
        while offset < bytes.len() {
            let byte = bytes[offset];
            offset += 1;
            if std::mem::take(&mut self.skip_lf) && byte == b'\n' {
                continue;
            }
            if byte == b'\r' || byte == b'\n' {
                let blank = !self.line_has_bytes;
                self.line_has_bytes = false;
                self.skip_lf = byte == b'\r';
                if blank {
                    // Include an available LF; the PD wrapper forwards a split
                    // optional LF separately without rewriting its bytes.
                    if self.skip_lf && bytes.get(offset) == Some(&b'\n') {
                        self.skip_lf = false;
                        offset += 1;
                    }
                    return Some(offset);
                }
            } else {
                self.line_has_bytes = true;
            }
        }
        None
    }
}

/// Split complete frame lines while retaining the original line terminators.
pub(super) fn sse_lines(mut bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        if bytes.is_empty() {
            return None;
        }
        let end = bytes
            .iter()
            .position(|byte| *byte == b'\r' || *byte == b'\n')
            .unwrap_or(bytes.len());
        let (line, rest) = bytes.split_at(end);
        let ending_len = if rest.starts_with(b"\r\n") {
            2
        } else {
            usize::from(!rest.is_empty())
        };
        let (ending, tail) = rest.split_at(ending_len);
        bytes = tail;
        Some((line, ending))
    })
}

/// Observe explicit SSE failures without changing or delaying forwarded bytes.
#[derive(Default)]
pub(super) struct ErrorObserver {
    scanner: FrameScanner,
    frame: Vec<u8>,
    skipping_frame: bool,
    saw_oversized_frame: bool,
}

impl ErrorObserver {
    const MAX_FRAME_BYTES: usize = 1024 * 1024;

    pub(super) fn saw_oversized_frame(&self) -> bool {
        self.saw_oversized_frame
    }

    pub(super) fn observe(&mut self, mut chunk: &[u8]) -> bool {
        while !chunk.is_empty() {
            let end = self.scanner.frame_end(chunk);
            let consumed = end.unwrap_or(chunk.len());
            if !self.skipping_frame {
                if consumed > Self::MAX_FRAME_BYTES - self.frame.len() {
                    self.frame.clear();
                    self.skipping_frame = true;
                    self.saw_oversized_frame = true;
                } else {
                    self.frame.extend_from_slice(&chunk[..consumed]);
                }
            }
            chunk = &chunk[consumed..];
            if end.is_some() {
                let failed = !self.skipping_frame && self.frame_failed();
                self.frame.clear();
                self.skipping_frame = false;
                if failed {
                    return true;
                }
            }
        }
        false
    }

    fn frame_failed(&self) -> bool {
        // Skip ordinary token events, but inspect escaped JSON keys and values.
        let frame = self.frame.as_slice();
        let needs_parse = frame.contains(&b'\\')
            || frame
                .windows(5)
                .any(|bytes| matches!(bytes, b"error" | b"abort"))
            || frame
                .windows(6)
                .any(|bytes| matches!(bytes, b"status" | b"failed"));
        if !needs_parse {
            return false;
        }
        let mut data = Vec::new();
        let mut event = None;
        for (line, _) in sse_lines(frame.strip_prefix(b"\xef\xbb\xbf").unwrap_or(frame)) {
            if let Some(value) = line.strip_prefix(b"event:") {
                event = Some(value.strip_prefix(b" ").unwrap_or(value));
            } else if let Some(value) = line.strip_prefix(b"data:") {
                if !data.is_empty() {
                    data.push(b'\n');
                }
                data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            }
        }
        event == Some(b"error".as_slice())
            || serde_json::from_slice(&data).is_ok_and(|value| is_failed_response(&value))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn error_observer_handles_fragmented_frames_and_ignores_content() {
        for frame in [
            b"event: error\r\ndata: {}\r\n\r\n".as_slice(),
            b"data: {\"error\":\ndata: \"failed\"}\n\n",
            b"data: {\"type\":\"error\"}\r\r",
            b"data: {\"\\u0065rror\":\"failed\"}\n\n",
            b"data: {\"choices\":[{\"finish_reason\":\"stop\"},{\"finish_reason\":\"abort\"}]}\n\n",
            b"data: {\"choices\":[{\"finish_reason\":\"\\u0061bort\"}]}\n\n",
            b"data: {\"type\":\"response.failed\"}\n\n",
            b"data: {\"response\":{\"status\":\"cancelled\"}}\n\n",
        ] {
            for split in 0..=frame.len() {
                let mut observer = ErrorObserver::default();
                let first = observer.observe(&frame[..split]);
                assert!(first || observer.observe(&frame[split..]), "split {split}");
            }
        }
        let mut observer = ErrorObserver::default();
        assert!(
            !observer.observe(b"data: {\"choices\":[{\"text\":\"error\"}]}\n\ndata: [DONE]\n\n")
        );
        assert!(!observer.observe(b"data: {\"error\":null,\"choices\":[]}\n\n"));
        assert!(!observer.observe(b"data: {\"choices\":[{\"text\":\"abort\"}]}\n\n"));
        assert!(!observer.observe(b"data: {\"error\":\"unterminated\"}"));
    }

    #[test]
    fn oversized_frames_do_not_hide_later_errors() {
        let mut observer = ErrorObserver::default();
        let payload = vec![b'x'; ErrorObserver::MAX_FRAME_BYTES - 2];
        assert!(!observer.observe(&payload));
        assert!(!observer.observe(b"\n\n"));
        assert!(!observer.saw_oversized_frame());

        assert!(!observer.observe(&payload));
        assert!(!observer.observe(b"xxx"));
        assert!(!observer.observe(b"\n\n"));
        assert!(observer.saw_oversized_frame());
        assert!(observer.observe(b"event: error\n\n"));
    }
}
