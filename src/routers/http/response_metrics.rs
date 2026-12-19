//! Observe public OpenAI HTTP response bodies without changing their framing.

use std::time::Instant;

use bytes::Bytes;
use metrics::histogram;
use serde_json::Value;

use super::sse::{event_fields, FrameScanner};

const BODY_LIMIT: usize = 1024 * 1024;
pub(super) type Usage = (Option<u64>, Option<u64>);

/// Classification of an OpenAI Chat/Completion SSE JSON frame for authoritative
/// final-usage tracking. Shared by [`Sse`] and `program_adapter::SseUsageStripper`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TerminalUsageFrame {
    /// Non-error frame with `choices: []` and parseable `usage`.
    UsageOnly(Usage),
    /// Hide injected usage that cannot supply final token counts.
    StripOnly,
    /// Non-error frame with non-empty `choices`, invalidating any earlier usage snapshot.
    NonEmptyChoices,
    /// Error, metadata, or non-usage frame.
    Ignore,
}

pub(super) fn classify_terminal_usage_frame(value: &Value) -> TerminalUsageFrame {
    if is_error(value) {
        return TerminalUsageFrame::Ignore;
    }
    let choices = choices(value);
    if choices.is_some_and(|items| !items.is_empty()) {
        return TerminalUsageFrame::NonEmptyChoices;
    }
    let Some(raw) = value.get("usage").filter(|u| !u.is_null()) else {
        return TerminalUsageFrame::Ignore;
    };
    // Only an explicit empty choices array identifies a final usage snapshot.
    match choices.and_then(|_| usage(raw)) {
        Some(tokens) => TerminalUsageFrame::UsageOnly(tokens),
        None => TerminalUsageFrame::StripOnly,
    }
}

pub(super) enum Observer {
    Sse(Sse),
    Json(Option<Vec<u8>>),
}

pub(super) fn supports_route(route: &str) -> bool {
    matches!(
        route,
        "/v1/completions" | "/v1/chat/completions" | "/v1/responses"
    )
}

impl Observer {
    pub(super) fn new(route: &'static str, sse: bool, echo: bool) -> Option<Self> {
        supports_route(route).then(|| {
            if sse {
                Self::Sse(Sse::new(route, echo))
            } else {
                Self::Json(Some(Vec::new()))
            }
        })
    }

    pub(super) fn observe(&mut self, bytes: &Bytes, started: Instant, at: Instant) {
        match self {
            Self::Sse(sse) => sse.observe(bytes, started, at),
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
                        let choices = choices(value);
                        value.is_object()
                            && (route == "/v1/responses" || choices.is_some_and(|c| !c.is_empty()))
                            && !is_error(value)
                            && !bad_response_status(route, value)
                            && !has_aborted_choice(route, choices)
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
        Some("completed" | "queued" | "in_progress") => false,
        Some("failed" | "cancelled") => true,
        Some("incomplete") => !reached_output_cap(route, value),
        _ => route == "/v1/responses",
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
    terminal: bool,
    failed: bool,
    usage: Option<Usage>,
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
            terminal: false,
            failed: false,
            usage: None,
        }
    }

    fn observe(&mut self, mut bytes: &[u8], started: Instant, at: Instant) {
        while !bytes.is_empty() {
            // If the preceding completed event ended at the CR of a CRLF delimiter,
            // consume its carried-over LF before charging bytes to the next event.
            if self.event.is_empty() && !self.oversized && std::mem::take(&mut self.scanner.skip_lf)
            {
                if let Some(rest) = bytes.strip_prefix(b"\n") {
                    bytes = rest;
                    continue;
                }
            }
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
                    continue;
                }
                let event = std::mem::take(&mut self.event);
                let fields = if first_event {
                    event.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&event)
                } else {
                    &event
                };
                if self.event(fields) && !self.uncertain && !self.first_output {
                    self.first_output = true;
                    histogram!("vllm_router_ttft_seconds", "route" => self.route, "stream" => "true")
                        .record(at.duration_since(started).as_secs_f64());
                }
                self.event = event;
                self.event.clear();
            }
        }
    }

    fn event(&mut self, event: &[u8]) -> bool {
        let (kind, data) = event_fields(event);
        let kind = kind.and_then(|kind| std::str::from_utf8(kind).ok());
        let failed = |kind| matches!(kind, "error" | "response.failed" | "response.cancelled");
        let incomplete_header = kind == Some("response.incomplete");
        if kind.is_some_and(failed)
            || (incomplete_header && (self.route != "/v1/responses" || data.is_empty()))
        {
            self.failed = true;
            return false;
        }
        if data.is_empty() {
            return false;
        }
        if data == b"[DONE]" {
            // Responses may append the sentinel after a terminal event, but
            // only the event itself can establish a successful response.
            if self.route == "/v1/responses" {
                self.failed |= !self.terminal || incomplete_header;
            } else {
                self.terminal = true;
            }
            return false;
        }
        let Ok(value) = serde_json::from_slice::<Value>(&data) else {
            // A malformed data event is not successful stream evidence.
            self.failed = true;
            return false;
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
            return false;
        }
        if self.failed || self.terminal {
            return false;
        }
        if self.route == "/v1/responses" {
            if event_type == "response.completed" || incomplete_event {
                let Some(response) = response.filter(|response| response.is_object()) else {
                    self.failed = true;
                    return false;
                };
                // A pending snapshot is valid on its own, but contradicts a
                // terminal SSE event and cannot provide final usage.
                if is_pending_response(self.route, response)
                    || bad_response_status(self.route, response)
                    || is_error(response)
                {
                    self.failed = true;
                    return false;
                }
                self.terminal = true;
                self.usage = response.get("usage").and_then(usage);
                return false;
            }
            return matches!(
                event_type,
                "response.output_text.delta"
                    | "response.refusal.delta"
                    | "response.reasoning_text.delta"
                    | "response.reasoning_summary_text.delta"
                    | "response.function_call_arguments.delta"
            ) && nonempty(value.get("delta"))
                && !self.echo;
        }
        // Only the terminal usage-only chunk is authoritative. Do not take
        // running totals embedded in choice frames or combine snapshots.
        match classify_terminal_usage_frame(&value) {
            TerminalUsageFrame::UsageOnly(usage) => self.usage = Some(usage),
            TerminalUsageFrame::NonEmptyChoices => self.usage = None,
            TerminalUsageFrame::StripOnly | TerminalUsageFrame::Ignore => {}
        }
        let Some(choices) = choices else {
            return false;
        };
        if self.echo {
            return false;
        }
        choices.iter().any(|choice| {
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
        })
    }
}

fn nonempty(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;

    const RESPONSES: &str = "/v1/responses";
    const COMPLETIONS: &str = "/v1/completions";
    const CHAT: &str = "/v1/chat/completions";

    fn recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new()
            .set_buckets(&[0.01, 1., 10.])
            .unwrap()
            .build_recorder()
    }

    fn feed(observer: &mut Observer, chunks: &[String]) {
        let now = Instant::now();
        for (n, chunk) in chunks.iter().enumerate() {
            observer.observe(
                &Bytes::copy_from_slice(chunk.as_bytes()),
                now,
                now + Duration::from_millis(n as u64 + 1),
            );
        }
    }

    fn sse(kind: &str, payload: &Value) -> String {
        format!("event: {kind}\ndata: {payload}\n\n")
    }

    fn assert_observation(
        route: &'static str,
        stream: bool,
        chunks: &[String],
        outcome: Option<bool>,
        has_usage: bool,
    ) {
        let recorder = recorder();
        let mut observer = Observer::new(route, stream, false).unwrap();
        metrics::with_local_recorder(&recorder, || {
            feed(&mut observer, chunks);
            assert_eq!(observer.finish(route, None), outcome, "{chunks:?}");
        });
        let scrape = recorder.handle().render();
        for metric in ["input_tokens", "output_tokens"] {
            let key = format!("vllm_router_{metric}_count{{route=\"{route}\"}} 1");
            assert_eq!(
                scrape.lines().any(|line| line == key),
                has_usage,
                "{chunks:?} {scrape}"
            );
        }
    }

    #[test]
    fn responses_sse_terminal_shape_and_status() {
        assert_observation(
            RESPONSES,
            true,
            &["data: [DONE]\n\n".into()],
            Some(false),
            false,
        );
        let kind = "response.completed";
        let progress = sse(
            "response.in_progress",
            &json!({"type":"response.in_progress","response":{"status":"in_progress"}}),
        );
        let valid = |status| json!({"status":status,"usage":{"input_tokens":4,"output_tokens":1}});
        for (response, outcome, usage) in [
            (None, false, false),
            (Some(Value::Null), false, false),
            (Some(json!("not an object")), false, false),
            (Some(json!([])), false, false),
            (Some(json!({})), false, false),
            (Some(json!({"usage":{"output_tokens":1}})), false, false),
            (Some(valid("unknown")), false, false),
            (Some(valid("queued")), false, false),
            (Some(valid("in_progress")), false, false),
            (Some(valid("completed")), true, true),
            (Some(json!({"status":"completed"})), true, false),
        ] {
            let mut event = json!({"type":kind});
            if let Some(response) = response {
                event["response"] = response;
            }
            assert_observation(
                RESPONSES,
                true,
                &[
                    progress.clone(),
                    sse(kind, &event),
                    "data: [DONE]\n\n".into(),
                ],
                Some(outcome),
                usage,
            );
        }
    }

    #[test]
    fn responses_output_cap_and_final_usage() {
        let capped = json!({
            "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
            "usage":{"input_tokens":4,"output_tokens":2}
        });
        let mut filtered = capped.clone();
        filtered["incomplete_details"]["reason"] = json!("content_filter");
        let mut no_reason = capped.clone();
        no_reason["incomplete_details"] = Value::Null;
        let mut error = capped.clone();
        error["error"] = json!({"code":"server_error"});
        let mut no_usage = capped.clone();
        no_usage["usage"] = Value::Null;
        for (kind, response, trailing_error, outcome, usage) in [
            (None, &json!({}), false, false, false),
            (None, &json!({"status":null}), false, false, false),
            (None, &json!({"status":"unknown"}), false, false, false),
            (None, &json!({"status":"completed"}), false, true, false),
            (None, &capped, false, true, true),
            (None, &error, false, false, false),
            (None, &no_reason, false, false, false),
            (Some("response.completed"), &capped, false, true, true),
            (Some("response.incomplete"), &capped, false, true, true),
            (Some("response.incomplete"), &no_usage, false, true, false),
            (Some("response.incomplete"), &filtered, false, false, false),
            (Some("response.completed"), &capped, true, false, false),
        ] {
            let mut chunks = match kind {
                Some(kind) => vec![sse(kind, &json!({"type":kind,"response":response}))],
                None => vec![response.to_string()],
            };
            if trailing_error {
                chunks.push(sse(
                    "error",
                    &json!({"type":"error","error":"late failure"}),
                ));
            }
            assert_observation(RESPONSES, kind.is_some(), &chunks, Some(outcome), usage);
        }
        for status in ["queued", "in_progress"] {
            let response = json!({"status":status,"usage":{"input_tokens":4,"output_tokens":2}});
            assert_observation(RESPONSES, false, &[response.to_string()], None, false);
        }
    }

    #[test]
    fn empty_choices_are_not_a_buffered_completion() {
        for route in [CHAT, COMPLETIONS] {
            let body = json!({"choices":[], "usage":{"prompt_tokens":4,"completion_tokens":2}});
            assert_observation(route, false, &[body.to_string()], Some(false), false);
        }
    }

    #[test]
    fn abort_on_any_choice_suppresses_usage_in_json_and_sse() {
        for (route, normal) in [(CHAT, "stop"), (COMPLETIONS, "length")] {
            for reason in [normal, "abort"] {
                let choices = json!([{"finish_reason":normal},{"finish_reason":reason}]);
                let usage = json!({"prompt_tokens":4,"completion_tokens":2});
                let ok = reason != "abort";
                assert_observation(
                    route,
                    false,
                    &[json!({"choices":choices,"usage":usage}).to_string()],
                    Some(ok),
                    ok,
                );
                let chunks = [
                    format!("data: {}\n\n", json!({"choices":choices})),
                    format!("data: {}\n\n", json!({"choices":[],"usage":usage})),
                    "data: [DONE]\n\n".to_owned(),
                ];
                assert_observation(route, true, &chunks, Some(ok), ok);
            }
        }
    }

    #[test]
    fn trailing_error_after_done_and_malformed_json_suppress_usage() {
        let chunks = [
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n"
                .to_owned(),
            "data: [DONE]\n\n".to_owned(),
            "event: error\ndata: {\"error\":{\"message\":\"late failure\"}}\n\n".to_owned(),
        ];
        assert_observation(COMPLETIONS, true, &chunks, Some(false), false);
        assert_observation(COMPLETIONS, false, &["".to_owned()], Some(false), false);
        assert_observation(COMPLETIONS, false, &["{".to_owned()], Some(false), false);
    }

    #[test]
    fn terminal_usage_frame_predicate_matches_final_usage_rules() {
        assert_eq!(
            classify_terminal_usage_frame(&json!({
                "choices": [],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}
            })),
            TerminalUsageFrame::UsageOnly((Some(7), Some(3)))
        );
        assert_eq!(
            classify_terminal_usage_frame(&json!({
                "choices": [{"delta": {"content": "hi"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}
            })),
            TerminalUsageFrame::NonEmptyChoices
        );
        assert_eq!(
            classify_terminal_usage_frame(&json!({
                "error": {"message": "boom"},
                "choices": [],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}
            })),
            TerminalUsageFrame::Ignore
        );
        assert_eq!(
            classify_terminal_usage_frame(&json!({"choices": [], "usage": null})),
            TerminalUsageFrame::Ignore
        );
        assert_eq!(
            classify_terminal_usage_frame(&json!({"usage": {"prompt_tokens": 7}})),
            TerminalUsageFrame::StripOnly
        );
    }

    #[test]
    fn classifies_chat_output_without_counting_metadata() {
        let mut sse = Sse::new(CHAT, false);
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#));
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call","function":{"name":"lookup","arguments":""}}]}}]}"#));
        assert!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{"}}]}}]}"#));
        assert!(
            sse.event(br#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#)
        );
        assert!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"content":"yes"}}]}"#));
    }

    #[test]
    fn skips_echo_and_uses_responses_terminal_usage() {
        let mut sse = Sse::new(COMPLETIONS, true);
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"text":"echo and maybe output"}]}"#));
        let mut sse = Sse::new(RESPONSES, false);
        assert!(
            !sse.event(br#"data: {"type":"response.output_item.added","item":{"type":"message"}}"#)
        );
        assert!(sse.event(br#"data: {"type":"response.output_text.delta","delta":"hello"}"#));
        assert!(!sse.event(br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":1}}}"#));
        assert!(sse.terminal);
        assert_eq!(sse.usage, Some((Some(3), Some(1))));
        assert!(!sse.event(b"event: response.failed"));
        assert!(sse.failed);
    }

    #[test]
    fn ttft_records_first_token_before_later_oversized_frame_across_chunkings() {
        let first = "data: {\"choices\":[{\"text\":\"hi\"}]}\n\n".to_owned();
        let oversized = format!(
            "data: {{\"choices\":[{{\"text\":\"{}\"}}]}}\n\n",
            "x".repeat(BODY_LIMIT + 16)
        );
        let done = "data: [DONE]\n\n";
        let ttft_key =
            format!("vllm_router_ttft_seconds_count{{route=\"{COMPLETIONS}\",stream=\"true\"}} 1");

        for (chunks, expect_ttft) in [
            // Generated event followed by an oversized event: TTFT is recorded
            // identically whether split across body frames or coalesced in one.
            (vec![first.clone(), format!("{oversized}{done}")], true),
            (vec![format!("{first}{oversized}{done}")], true),
            // Oversized event before the first generated event: earlier frame
            // is uncertain, so TTFT is suppressed in both chunkings.
            (vec![oversized.clone(), format!("{first}{done}")], false),
            (vec![format!("{oversized}{first}{done}")], false),
        ] {
            let recorder = recorder();
            let mut observer = Observer::new(COMPLETIONS, true, false).unwrap();
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
                assert_eq!(observer.finish(COMPLETIONS, None), None);
            });
            let scrape = recorder.handle().render();
            assert_eq!(
                scrape.lines().any(|line| line == ttft_key),
                expect_ttft,
                "expect_ttft={expect_ttft}, chunks_len={}, scrape={scrape}",
                chunks.len()
            );
            for metric in ["input_tokens", "output_tokens"] {
                assert!(
                    !scrape.contains(&format!("vllm_router_{metric}_count")),
                    "uncertain stream should not emit {metric}: {scrape}"
                );
            }
        }
    }

    #[test]
    fn carried_over_crlf_lf_is_excluded_from_next_event_body_limit() {
        let preceding = ": keepalive\r\n\r\n";
        let preceding_to_cr = &preceding[..preceding.len() - 1];

        let out_prefix = "data: {\"choices\":[{\"text\":\"";
        let out_suffix = "\"}]}\r\n\r\n";
        let exact_output = format!(
            "{out_prefix}{}{out_suffix}",
            "x".repeat(BODY_LIMIT - out_prefix.len() - out_suffix.len())
        );
        assert_eq!(exact_output.len(), BODY_LIMIT);
        let exact_output_to_cr = &exact_output[..exact_output.len() - 1];

        let multiline_header = "event: message\r\n";
        let multiline_body = format!(
            "{out_prefix}{}{out_suffix}",
            "m".repeat(BODY_LIMIT - multiline_header.len() - out_prefix.len() - out_suffix.len())
        );
        let exact_multiline = format!("{multiline_header}{multiline_body}");
        assert_eq!(exact_multiline.len(), BODY_LIMIT);

        let u_prefix = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3},\"pad\":\"";
        let u_suffix = "\"}\r\n\r\n";
        let exact_usage = format!(
            "{u_prefix}{}{u_suffix}",
            "y".repeat(BODY_LIMIT - u_prefix.len() - u_suffix.len())
        );
        assert_eq!(exact_usage.len(), BODY_LIMIT);

        let done = "data: [DONE]\r\n\r\n";
        let ttft_key =
            format!("vllm_router_ttft_seconds_count{{route=\"{COMPLETIONS}\",stream=\"true\"}} 1");

        for chunks in [
            // Coalesced in a single body chunk.
            vec![format!("{preceding}{exact_output}{exact_usage}{done}")],
            // Split between CR and LF of preceding delimiter, followed by a full
            // BODY_LIMIT output event in the same chunk (1 + BODY_LIMIT bytes).
            vec![
                preceding_to_cr.to_owned(),
                format!("\n{exact_output}"),
                exact_usage.clone(),
                done.to_owned(),
            ],
            // Isolated 1-byte carried-over LF chunk followed by full BODY_LIMIT events.
            vec![
                preceding_to_cr.to_owned(),
                "\n".to_owned(),
                exact_output.clone(),
                exact_usage.clone(),
                done.to_owned(),
            ],
            // Split at output event's final CR, followed by a full BODY_LIMIT usage event.
            vec![
                format!("{preceding}{exact_output_to_cr}"),
                format!("\n{exact_usage}{done}"),
            ],
            // Bare-CR preceding delimiter leaves non-LF leading byte of exact-limit event intact.
            vec![
                ": keepalive\r\r".to_owned(),
                format!("{exact_output}{exact_usage}{done}"),
            ],
            // Mid-event CRLF split inside an exact-limit multi-line event still counts once.
            vec![
                "event: message\r".to_owned(),
                format!("\n{multiline_body}{exact_usage}{done}"),
            ],
        ] {
            let recorder = recorder();
            let mut observer = Observer::new(COMPLETIONS, true, false).unwrap();
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
                assert_eq!(
                    observer.finish(COMPLETIONS, None),
                    Some(true),
                    "chunks_len={}",
                    chunks.len()
                );
            });
            let scrape = recorder.handle().render();
            assert!(
                scrape.lines().any(|line| line == ttft_key),
                "missing TTFT for chunks_len={}: {scrape}",
                chunks.len()
            );
            for metric in ["input_tokens", "output_tokens"] {
                let key = format!("vllm_router_{metric}_count{{route=\"{COMPLETIONS}\"}} 1");
                assert!(
                    scrape.lines().any(|line| line == key),
                    "missing {metric} for chunks_len={}: {scrape}",
                    chunks.len()
                );
            }
        }

        // One byte over BODY_LIMIT (and unfinished oversized mid-event CR/LF splits)
        // are still rejected across chunkings.
        let over_suffix = "\"}]}\n\n";
        let over_output = format!(
            "{out_prefix}{}{over_suffix}",
            "z".repeat(BODY_LIMIT + 1 - out_prefix.len() - over_suffix.len())
        );
        assert_eq!(over_output.len(), BODY_LIMIT + 1);
        for chunks in [
            vec![format!("{preceding}{over_output}{exact_usage}{done}")],
            vec![
                preceding_to_cr.to_owned(),
                format!("\n{over_output}{exact_usage}{done}"),
            ],
            vec![
                format!("data: {}\r", "z".repeat(BODY_LIMIT)),
                format!("\ndata: tail\r\n\r\n{exact_output}{exact_usage}{done}"),
            ],
        ] {
            let recorder = recorder();
            let mut observer = Observer::new(COMPLETIONS, true, false).unwrap();
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
                assert_eq!(observer.finish(COMPLETIONS, None), None);
            });
            let scrape = recorder.handle().render();
            assert!(!scrape.lines().any(|line| line == ttft_key), "{scrape}");
            for metric in ["input_tokens", "output_tokens"] {
                assert!(
                    !scrape.contains(&format!("vllm_router_{metric}_count")),
                    "{scrape}"
                );
            }
        }
    }
}
