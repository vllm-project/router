//! HTTP SSE first-token observation for SMetric.
//!
//! Reuses shared SSE frame scanning from `crate::routers::http::sse` and
//! classifies each complete event into `None`, `Output`, `Done`, or `Error`
//! under a strict per-event memory bound.

use std::fmt;

use serde_json::Value;

use crate::routers::http::sse::{sse_lines, FrameScanner};

/// Maximum buffered wire bytes for a single SSE event (including line endings).
/// Events exceeding this bound permanently stop observation and report `Error`
/// without growing the buffer further.
pub(super) const MAX_EVENT_BYTES: usize = 1024 * 1024;

/// Result of feeding one HTTP response chunk to [`FirstTokenObserver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Observation {
    /// No terminal evidence yet (or observation already completed).
    None,
    /// First generated output arrived.
    Output,
    /// A terminated `data: [DONE]` sentinel arrived.
    Done,
    /// Upstream reported an SSE error frame or exceeded the event byte bound.
    Error,
}

/// Incremental SSE event framer and first-token classifier.
#[derive(Default)]
pub(super) struct FirstTokenObserver {
    pub(super) event: Vec<u8>,
    scanner: FrameScanner,
    saw_first_event: bool,
    pub(super) stopped: bool,
    /// When true (`echo: true` requests), prompt-echo chunks are ignored so
    /// echoed prompt text never falsely triggers TTFT sampling; only `data: [DONE]`
    /// yields `Observation::Done` while error frames yield `Observation::Error`.
    ignore_prompt_echo: bool,
}

impl fmt::Debug for FirstTokenObserver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FirstTokenObserver")
            .field("buffered_len", &self.event.len())
            .field("saw_first_event", &self.saw_first_event)
            .field("stopped", &self.stopped)
            .field("ignore_prompt_echo", &self.ignore_prompt_echo)
            .finish()
    }
}

impl FirstTokenObserver {
    pub(super) fn new(ignore_prompt_echo: bool) -> Self {
        Self {
            ignore_prompt_echo,
            ..Self::default()
        }
    }

    /// Observe the next raw HTTP SSE chunk.
    ///
    /// No EOF flush is performed: unterminated events never count as evidence.
    /// Once a terminal event (`Output`, `Error`, `[DONE]`, or overflow) stops
    /// the observer, subsequent calls return `Observation::None`.
    pub(super) fn observe(&mut self, mut chunk: &[u8]) -> Observation {
        if self.stopped {
            return Observation::None;
        }
        while !chunk.is_empty() {
            let remaining_cap = MAX_EVENT_BYTES - self.event.len();
            let scan_len = chunk.len().min(remaining_cap + 1);
            let end = self.scanner.frame_end(&chunk[..scan_len]);
            let consumed = end.unwrap_or(scan_len);
            if consumed > remaining_cap {
                self.event = Vec::new();
                self.stopped = true;
                return Observation::Error;
            }
            self.event.extend_from_slice(&chunk[..consumed]);
            chunk = &chunk[consumed..];
            if end.is_some() {
                let raw_event = if !std::mem::replace(&mut self.saw_first_event, true) {
                    self.event
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&self.event)
                } else {
                    &self.event
                };
                let decision = classify_event(raw_event, self.ignore_prompt_echo);
                match decision {
                    EventDecision::Continue => {
                        self.event.clear();
                    }
                    EventDecision::Output => {
                        self.event = Vec::new();
                        self.stopped = true;
                        return Observation::Output;
                    }
                    EventDecision::Done => {
                        self.event = Vec::new();
                        self.stopped = true;
                        return Observation::Done;
                    }
                    EventDecision::Error => {
                        self.event = Vec::new();
                        self.stopped = true;
                        return Observation::Error;
                    }
                }
            }
        }
        Observation::None
    }
}

enum EventDecision {
    Continue,
    Output,
    Done,
    Error,
}

fn parse_sse_event(event: &[u8]) -> (Option<&[u8]>, Option<Vec<u8>>) {
    let mut data: Option<Vec<u8>> = None;
    let mut event_type = None;
    for (line, _ending) in sse_lines(event) {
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

fn nonempty_str(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn function_has_output(value: &Value) -> bool {
    nonempty_str(value.get("name")) || nonempty_str(value.get("arguments"))
}

fn choice_has_output(choice: &Value) -> bool {
    if nonempty_str(choice.get("text"))
        || choice
            .get("token_ids")
            .and_then(Value::as_array)
            .is_some_and(|ids| !ids.is_empty())
    {
        return true;
    }
    if let Some(delta) = choice.get("delta") {
        if ["content", "reasoning", "reasoning_content", "refusal"]
            .iter()
            .any(|field| nonempty_str(delta.get(field)))
            || delta.get("function_call").is_some_and(function_has_output)
            || delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| {
                    calls
                        .iter()
                        .any(|call| call.get("function").is_some_and(function_has_output))
                })
        {
            return true;
        }
    }
    false
}

fn classify_event(event: &[u8], ignore_prompt_echo: bool) -> EventDecision {
    let (event_type, data) = parse_sse_event(event);
    if event_type == Some(b"error".as_slice()) {
        return EventDecision::Error;
    }
    let Some(data) = data else {
        return EventDecision::Continue;
    };
    if data == b"[DONE]" {
        return EventDecision::Done;
    }
    let Ok(value) = serde_json::from_slice::<Value>(&data) else {
        return EventDecision::Continue;
    };
    if value.get("error").is_some_and(|error| !error.is_null())
        || value.get("object").and_then(Value::as_str) == Some("error")
    {
        return EventDecision::Error;
    }
    if ignore_prompt_echo {
        return EventDecision::Continue;
    }
    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        if choices.iter().any(choice_has_output) {
            return EventDecision::Output;
        }
        return EventDecision::Continue;
    }
    // Native `/generate` streaming payloads carry generated text at top level.
    if nonempty_str(value.get("text")) {
        return EventDecision::Output;
    }
    EventDecision::Continue
}
