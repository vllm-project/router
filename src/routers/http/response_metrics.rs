//! Observe public OpenAI HTTP response bodies without changing their framing.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use metrics::histogram;
use serde_json::Value;

use super::sse::{event_fields, FrameScanner};

const BODY_LIMIT: usize = 1024 * 1024;
pub(super) type Usage = (Option<u64>, Option<u64>);

/// P/D's response rewriter may emit several downstream frames from one
/// upstream body chunk. Preserve that coalescing evidence without changing
/// how the rewriter frames any of the bytes it forwards.
#[derive(Clone, Default)]
pub(super) struct SseBatch(Arc<AtomicBool>);

impl SseBatch {
    pub(super) fn track<S, E>(
        &self,
        source: S,
    ) -> impl Stream<Item = Result<Bytes, E>> + Send + 'static
    where
        S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    {
        stream::unfold(
            (Box::pin(source), self.clone(), FrameScanner::default()),
            |(mut source, batch, mut scanner)| async move {
                let item = source.next().await?;
                if let Ok(bytes) = &item {
                    let mut tail = bytes.as_ref();
                    let mut events = 0;
                    while let Some(end) = scanner.frame_end(tail) {
                        events += 1;
                        tail = &tail[end..];
                    }
                    batch.0.store(events > 1, Ordering::Relaxed);
                }
                Some((item, (source, batch, scanner)))
            },
        )
    }

    pub(super) fn is_coalesced(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

pub(super) enum Observer {
    Sse(Sse),
    Json(Option<Vec<u8>>),
}

impl Observer {
    pub(super) fn new(route: &'static str, sse: bool, echo: bool) -> Option<Self> {
        matches!(
            route,
            "/v1/completions" | "/v1/chat/completions" | "/v1/responses"
        )
        .then(|| {
            if sse {
                Self::Sse(Sse::new(route, echo))
            } else {
                Self::Json(Some(Vec::new()))
            }
        })
    }

    pub(super) fn observe(
        &mut self,
        bytes: &Bytes,
        started: Instant,
        at: Instant,
        coalesced: bool,
    ) {
        match self {
            Self::Sse(sse) => sse.observe(bytes, started, at, coalesced),
            Self::Json(body) => {
                if let Some(buf) = body {
                    if bytes.len() <= BODY_LIMIT - buf.len() {
                        buf.extend_from_slice(bytes);
                    } else {
                        *body = None;
                    }
                }
            }
        }
    }

    pub(super) fn terminal(&self) -> bool {
        matches!(self, Self::Sse(sse) if sse.terminal || sse.failed)
    }

    pub(super) fn failed(&self) -> bool {
        matches!(self, Self::Sse(sse) if sse.failed)
    }

    pub(super) fn finish(self, route: &'static str, hidden_usage: Option<Usage>) -> Option<bool> {
        let observed = match self {
            Self::Sse(sse) if sse.failed => return Some(false),
            Self::Sse(sse) if sse.uncertain => return None,
            Self::Sse(sse) if sse.terminal => sse.usage.or(hidden_usage),
            Self::Json(None) => return None,
            Self::Json(Some(bytes)) => {
                let Some(value) = serde_json::from_slice::<Value>(&bytes)
                    .ok()
                    .filter(|value| {
                        value.is_object()
                            && !is_error(value)
                            && !bad_response_status(route, value)
                            && !has_aborted_choice(route, choices(value))
                    })
                else {
                    return Some(false);
                };
                if is_pending_response(route, &value) {
                    return None;
                }
                value.get("usage").and_then(usage)
            }
            _ => return Some(false),
        };
        if let Some((input, output)) = observed {
            if let Some(input) = input {
                histogram!("vllm_router_input_tokens", "route" => route).record(input as f64);
            }
            if let Some(output) = output {
                histogram!("vllm_router_output_tokens", "route" => route).record(output as f64);
            }
        }
        Some(true)
    }
}

pub(super) fn usage(value: &Value) -> Option<Usage> {
    let input = value
        .get("prompt_tokens")
        .or_else(|| value.get("input_tokens"))
        .and_then(Value::as_u64);
    let output = value
        .get("completion_tokens")
        .or_else(|| value.get("output_tokens"))
        .and_then(Value::as_u64);
    (input.is_some() || output.is_some()).then_some((input, output))
}

pub(super) fn is_error(value: &Value) -> bool {
    value.get("error").is_some_and(|err| !err.is_null())
        || value.get("object").and_then(Value::as_str) == Some("error")
}

pub(super) fn choices(value: &Value) -> Option<&[Value]> {
    value.get("choices")?.as_array().map(Vec::as_slice)
}

pub(super) fn has_aborted_choice(route: &str, choices: Option<&[Value]>) -> bool {
    matches!(route, "/v1/completions" | "/v1/chat/completions")
        && choices.is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice.get("finish_reason").and_then(Value::as_str) == Some("abort"))
        })
}

fn reached_output_cap(route: &str, response: &Value) -> bool {
    route == "/v1/responses"
        && response.get("status").and_then(Value::as_str) == Some("incomplete")
        && response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            == Some("max_output_tokens")
}

pub(super) fn bad_response_status(route: &str, value: &Value) -> bool {
    match value.get("status").and_then(Value::as_str) {
        Some("failed" | "cancelled") => true,
        Some("incomplete") => !reached_output_cap(route, value),
        _ => false,
    }
}

pub(super) fn is_pending_response(route: &str, value: &Value) -> bool {
    route == "/v1/responses"
        && matches!(
            value.get("status").and_then(Value::as_str),
            Some("queued" | "in_progress")
        )
}

pub(super) struct Sse {
    route: &'static str,
    echo: bool,
    scanner: FrameScanner,
    event: Vec<u8>,
    oversized: bool,
    uncertain: bool,
    first_event: bool,
    first_output: bool,
    last_single: Option<(Instant, u64)>,
    reset_interval: bool,
    terminal: bool,
    failed: bool,
    usage: Option<Usage>,
}

#[derive(Clone, Copy)]
enum Output {
    None,
    Uncounted,
    Single(u64),
}

impl Sse {
    fn new(route: &'static str, echo: bool) -> Self {
        Self {
            route,
            echo,
            scanner: FrameScanner::default(),
            event: Vec::new(),
            oversized: false,
            uncertain: false,
            first_event: true,
            first_output: false,
            last_single: None,
            reset_interval: false,
            terminal: false,
            failed: false,
            usage: None,
        }
    }

    fn observe(&mut self, mut bytes: &[u8], started: Instant, at: Instant, coalesced: bool) {
        let mut batch = Output::None;
        self.reset_interval = false;
        while !bytes.is_empty() {
            let end = self.scanner.frame_end(bytes);
            let len = end.unwrap_or(bytes.len());
            if !self.oversized && len <= BODY_LIMIT - self.event.len() {
                self.event.extend_from_slice(&bytes[..len]);
            } else {
                self.oversized = true;
                self.event.clear();
            }
            bytes = &bytes[len..];
            if end.is_some() {
                let first_event = std::mem::take(&mut self.first_event);
                if std::mem::take(&mut self.oversized) {
                    // The omitted event could hide output or a failure.
                    self.uncertain = true;
                    self.last_single = None;
                    continue;
                }
                let event = std::mem::take(&mut self.event);
                let fields = if first_event {
                    event.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&event)
                } else {
                    &event
                };
                let output = self.event(fields);
                self.event = event;
                self.event.clear();
                batch = match (batch, output) {
                    (output, Output::None) | (Output::None, output) => output,
                    _ => Output::Uncounted,
                };
            }
        }
        if !self.uncertain && !matches!(batch, Output::None) {
            if !self.first_output {
                self.first_output = true;
                histogram!("vllm_router_ttft_seconds", "route" => self.route, "stream" => "true")
                    .record(at.duration_since(started).as_secs_f64());
            }
            let current = match (batch, self.reset_interval || coalesced) {
                (Output::Single(index), false) => Some((at, index)),
                _ => None,
            };
            if let (Some((previous, old_index)), Some((now, index))) = (self.last_single, current) {
                if old_index == index && now > previous {
                    histogram!("vllm_router_itl_seconds", "route" => self.route)
                        .record(now.duration_since(previous).as_secs_f64());
                }
            }
            self.last_single = current;
        }
    }

    fn event(&mut self, event: &[u8]) -> Output {
        let (kind, data) = event_fields(event);
        let kind = kind.and_then(|kind| std::str::from_utf8(kind).ok());
        let failed = |kind| matches!(kind, "error" | "response.failed" | "response.cancelled");
        let incomplete_header = kind == Some("response.incomplete");
        if kind.is_some_and(failed)
            || (incomplete_header && (self.route != "/v1/responses" || data.is_empty()))
        {
            self.failed = true;
            return Output::None;
        }
        if data.is_empty() {
            return Output::None;
        }
        if data == b"[DONE]" && self.route != "/v1/responses" {
            self.terminal = true;
            return Output::None;
        }
        let Ok(value) = serde_json::from_slice::<Value>(&data) else {
            // A malformed data event is not successful stream evidence.
            self.failed = true;
            return Output::None;
        };
        let event_type = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let incomplete_event = incomplete_header || event_type == "response.incomplete";
        let response = value.get("response");
        let choices = choices(&value);
        // An engine abort can still be followed by usage and a clean EOF.
        if is_error(&value)
            || failed(event_type)
            || has_aborted_choice(self.route, choices)
            || (incomplete_event
                && !response.is_some_and(|r| reached_output_cap(self.route, r) && !is_error(r)))
        {
            self.failed = true;
            return Output::None;
        }
        if self.failed || self.terminal {
            return Output::None;
        }
        if self.route == "/v1/responses" {
            if event_type == "response.completed" || incomplete_event {
                let Some(response) = response.filter(|response| response.is_object()) else {
                    self.failed = true;
                    return Output::None;
                };
                // A pending snapshot is valid on its own, but contradicts a
                // terminal SSE event and cannot provide final usage.
                if is_pending_response(self.route, response)
                    || bad_response_status(self.route, response)
                    || is_error(response)
                {
                    self.failed = true;
                    return Output::None;
                }
                self.terminal = true;
                self.usage = response.get("usage").and_then(usage);
            } else if matches!(
                event_type,
                "response.output_text.delta"
                    | "response.refusal.delta"
                    | "response.reasoning_text.delta"
                    | "response.reasoning_summary_text.delta"
                    | "response.function_call_arguments.delta"
            ) && nonempty(value.get("delta"))
                && !self.echo
            {
                return Output::Uncounted;
            }
            return Output::None;
        }
        let Some(choices) = choices else {
            return Output::None;
        };
        // Only the terminal usage-only chunk is authoritative. Do not take
        // running totals embedded in choice frames or combine snapshots.
        if choices.is_empty() {
            if let Some(usage) = value.get("usage").and_then(usage) {
                self.usage = Some(usage);
            }
        }
        if !choices.is_empty() {
            self.usage = None;
        }
        if self.echo {
            return Output::None;
        }
        let mut generated = choices.iter().filter(|choice| {
            if self.route == "/v1/completions" {
                nonempty(choice.get("text"))
            } else {
                let Some(delta) = choice.get("delta") else {
                    return false;
                };
                ["content", "reasoning_content", "reasoning", "refusal"]
                    .iter()
                    .any(|key| nonempty(delta.get(*key)))
                    || nonempty(delta.pointer("/function_call/arguments"))
                    || delta
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|tools| {
                            tools
                                .iter()
                                .any(|tool| nonempty(tool.pointer("/function/arguments")))
                        })
            }
        });
        let Some(choice) = generated.next() else {
            // Token evidence without a visible delta still breaks adjacency
            // between the surrounding output events.
            if choices.iter().any(|choice| {
                choice
                    .get("token_ids")
                    .and_then(Value::as_array)
                    .is_some_and(|ids| !ids.is_empty())
                    || if self.route == "/v1/completions" {
                        completion_logprob_tokens(choice)
                            .is_some_and(|tokens| tokens.iter().any(Value::is_string))
                    } else {
                        chat_logprob_tokens(choice).next().is_some()
                    }
            }) {
                self.last_single = None;
                self.reset_interval = true;
            }
            return Output::None;
        };
        if choices.len() == 1 && generated.next().is_none() {
            if let (Some(index), true) = (
                choice.get("index").and_then(Value::as_u64),
                single_token(choice, self.route),
            ) {
                return Output::Single(index);
            }
        }
        Output::Uncounted
    }
}

fn nonempty(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn completion_logprob_tokens(choice: &Value) -> Option<&[Value]> {
    choice
        .pointer("/logprobs/tokens")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
}

fn chat_logprob_tokens(choice: &Value) -> impl Iterator<Item = &Value> {
    ["content", "refusal"]
        .into_iter()
        .filter_map(|key| choice.get("logprobs")?.get(key)?.as_array())
        .flatten()
}

fn single_token(choice: &Value, route: &str) -> bool {
    if let Some(ids) = choice.get("token_ids").and_then(Value::as_array) {
        return ids.len() == 1 && ids[0].is_u64();
    }
    if route == "/v1/completions" {
        completion_logprob_tokens(choice)
            .is_some_and(|tokens| tokens.len() == 1 && tokens[0].is_string())
    } else {
        // Chat logprobs for visible content or refusal, but never infer
        // token counts for a combined reasoning/tool/content event from them.
        let Some(delta) = choice.get("delta") else {
            return false;
        };
        if [
            "reasoning",
            "reasoning_content",
            "function_call",
            "tool_calls",
        ]
        .iter()
        .any(|key| delta.get(*key).is_some_and(|v| !v.is_null()))
        {
            return false;
        }
        chat_logprob_tokens(choice).take(2).count() == 1
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn setup(route: &'static str, echo: bool) -> Sse {
        Sse::new(route, echo)
    }

    #[test]
    fn classifies_chat_output_without_counting_metadata_or_ambiguous_tokens() {
        let mut sse = setup("/v1/chat/completions", false);
        assert!(matches!(
            sse.event(br#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#),
            Output::None
        ));
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call","function":{"name":"lookup","arguments":""}}]}}]}"#), Output::None));
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{"}}]}}]}"#), Output::Uncounted));
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"},"token_ids":[12]}]}"#), Output::Single(0)));
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"content":"many words"},"token_ids":[13,14]}]}"#), Output::Uncounted));
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"content":"yes"},"logprobs":{"content":[{"token":"yes"}]}}]}"#), Output::Single(0)));
    }

    #[test]
    fn skips_echo_and_uses_responses_terminal_usage() {
        let mut sse = setup("/v1/completions", true);
        assert!(matches!(sse.event(br#"data: {"choices":[{"index":0,"text":"echo and maybe output","token_ids":[7]}]}"#), Output::None));
        let mut sse = setup("/v1/responses", false);
        assert!(matches!(
            sse.event(br#"data: {"type":"response.output_item.added","item":{"type":"message"}}"#),
            Output::None
        ));
        assert!(matches!(
            sse.event(br#"data: {"type":"response.output_text.delta","delta":"hello"}"#),
            Output::Uncounted
        ));
        sse.event(br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":1}}}"#);
        assert!(sse.terminal);
        assert_eq!(sse.usage, Some((Some(3), Some(1))));
        sse.event(b"event: response.failed");
        assert!(sse.failed);
    }
}
