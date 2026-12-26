//! Observe final usage without requesting usage, rewriting frames or delaying delivery.
use super::{
    response_usage::is_failed_response,
    sse::{event_fields, FrameScanner},
    usage_merge::{usage_dialect, UsageDialect},
};
use axum::{body::Body, response::Response};
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use metrics::histogram;
use serde_json::Value;
use std::{
    pin::Pin,
    task::{Context, Poll},
};

const LIMIT: usize = 1024 * 1024;
type Counts = (Option<u64>, Option<u64>);

fn counts(value: &Value) -> Counts {
    let usage = &value["usage"];
    // P/D rewrites only the selected dialect. The other spelling may
    // still contain the original decode count.
    let primary = usage_dialect(value, None);
    let fallback = match primary {
        UsageDialect::Completions => UsageDialect::Responses,
        UsageDialect::Responses => UsageDialect::Completions,
    };
    let (input, _, output) = primary.keys();
    let (other_input, _, other_output) = fallback.keys();
    let count = |key: &str, other: &str| {
        usage
            .get(key)
            .or_else(|| usage.get(other))
            .and_then(Value::as_u64)
    };
    (count(input, other_input), count(output, other_output))
}

fn failed_generation(value: &Value) -> bool {
    is_failed_response(value)
        || value["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice["finish_reason"] == "error")
        })
}

fn successful_response(value: &Value) -> bool {
    !is_failed_response(value)
        && (value["status"] == "completed"
            || (value["status"] == "incomplete"
                && value["incomplete_details"]["reason"] == "max_output_tokens"))
}

pub(super) struct FinalUsage {
    route: &'static str,
    scanner: Option<FrameScanner>,
    pending: Vec<u8>,
    first: bool,
    last_frame_at_limit: bool,
    terminal: bool,
    failed: bool,
    usage: Counts,
}

impl FinalUsage {
    pub(super) fn new(path: &str, stream: bool) -> Option<Self> {
        let route = match path {
            "/v1/completions" => "/v1/completions",
            "/v1/chat/completions" => "/v1/chat/completions",
            "/v1/responses" => "/v1/responses",
            _ => return None,
        };
        Some(Self {
            route,
            scanner: stream.then(FrameScanner::default),
            pending: Vec::new(),
            first: true,
            last_frame_at_limit: false,
            terminal: false,
            failed: false,
            usage: (None, None),
        })
    }

    pub(super) fn observe(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() && !self.failed {
            let end = if let Some(scanner) = &mut self.scanner {
                if self.pending.is_empty() && std::mem::take(&mut scanner.skip_lf) {
                    if let Some(rest) = bytes.strip_prefix(b"\n") {
                        // A split LF is the last byte of the previous CRLF.
                        if self.last_frame_at_limit {
                            self.failed = true;
                            return;
                        }
                        bytes = rest;
                        continue;
                    }
                }
                scanner.frame_end(bytes)
            } else {
                None
            };
            let n = end.unwrap_or(bytes.len());
            if n > LIMIT - self.pending.len() {
                self.failed = true;
                return;
            }
            self.pending.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if end.is_some() {
                self.last_frame_at_limit = self.pending.len() == LIMIT;
                let mut frame = std::mem::take(&mut self.pending);
                let raw = if std::mem::take(&mut self.first) {
                    frame.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&frame)
                } else {
                    &frame
                };
                self.event(raw);
                frame.clear();
                self.pending = frame;
            }
        }
    }

    fn event(&mut self, frame: &[u8]) {
        let (kind, data) = event_fields(frame);
        let kind = kind
            .and_then(|v| std::str::from_utf8(v).ok())
            .unwrap_or_default();
        if matches!(
            kind,
            "abort" | "error" | "response.failed" | "response.cancelled"
        ) {
            self.failed = true;
            return;
        }
        if data.is_empty() {
            return;
        }
        if data == b"[DONE]" {
            if self.route != "/v1/responses" {
                self.terminal = true;
            } else if !self.terminal {
                self.failed = true;
            }
            return;
        }
        let Ok(value) = serde_json::from_slice::<Value>(&data) else {
            self.failed = true;
            return;
        };
        if failed_generation(&value) || self.terminal {
            self.failed = true;
            return;
        }
        if self.route == "/v1/responses" {
            match value["type"].as_str().unwrap_or(kind) {
                "response.completed" | "response.incomplete" => {
                    let response = &value["response"];
                    self.terminal = successful_response(response);
                    self.failed = !self.terminal;
                    self.usage = counts(response);
                }
                "response.cancelled" => self.failed = true,
                _ => {}
            }
        } else if let Some(choices) = value["choices"].as_array() {
            // A new choice invalidates any earlier snapshot. Running counts
            // attached to content are never combined with the final report.
            if !choices.is_empty() {
                self.usage = (None, None)
            } else if !value["usage"].is_null() {
                self.usage = counts(&value)
            }
        }
    }

    fn finish(self) -> Option<Counts> {
        if self.failed {
            return None;
        }
        if self.scanner.is_some() {
            return (self.terminal && self.pending.iter().all(u8::is_ascii_whitespace))
                .then_some(self.usage);
        }
        let value: Value = serde_json::from_slice(&self.pending).ok()?;
        let ok = if self.route == "/v1/responses" {
            successful_response(&value)
        } else {
            !failed_generation(&value)
                && value["status"] != "incomplete"
                && value["choices"].as_array().is_some_and(|v| !v.is_empty())
        };
        ok.then(|| counts(&value))
    }

    pub(super) fn sample(self) -> Option<UsageSample> {
        let route = self.route;
        self.finish().map(|counts| UsageSample { route, counts })
    }
}

pub(super) struct UsageSample {
    route: &'static str,
    counts: Counts,
}

impl UsageSample {
    pub(super) fn record(self) {
        let route = self.route;
        let (input, output) = self.counts;
        if let Some(n) = input {
            histogram!("vllm_router_input_tokens","route"=>route).record(n as f64);
        }
        if let Some(n) = output {
            histogram!("vllm_router_output_tokens","route"=>route).record(n as f64);
        }
    }
}

pub(super) fn track(response: Response, path: &str, stream: bool) -> Response {
    if !response.status().is_success() {
        return response;
    }
    let Some(usage) = FinalUsage::new(path, stream) else {
        return response;
    };
    let headers = response.headers();
    let remaining = if headers.contains_key(http::header::TRANSFER_ENCODING) {
        None
    } else {
        headers
            .get(http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()?.parse::<u64>().ok())
    };
    response.map(|body| {
        Body::new(UsageBody {
            body,
            usage: Some(usage),
            remaining,
        })
    })
}

struct UsageBody {
    body: Body,
    usage: Option<FinalUsage>,
    remaining: Option<u64>,
}

impl HttpBody for UsageBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        match &frame {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    if let Some(usage) = &mut self.usage {
                        usage.observe(data)
                    }
                    if let Some(remaining) = self.remaining {
                        self.remaining = remaining.checked_sub(data.len() as u64);
                        if self.remaining.is_none() {
                            self.usage = None;
                        }
                    }
                }
            }
            Poll::Ready(Some(Err(_))) => self.usage = None,
            _ => {}
        }
        // Hyper may stop polling a fixed-length response after its last byte.
        let complete = match self.remaining {
            Some(n) => n == 0,
            None => matches!(frame, Poll::Ready(None)) || self.body.is_end_stream(),
        };
        if complete {
            if let Some(usage) = self.usage.take().and_then(FinalUsage::sample) {
                usage.record();
            }
        }
        frame
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    const CHAT: &str = "/v1/chat/completions";
    const RESP: &str = "/v1/responses";
    const USAGE:&str="data: {\"choices\":[],\r\ndata: \"usage\":{\"prompt_tokens\":7,\"completion_tokens\":0}}\r\n\r\n";
    const DONE: &str = "data: [DONE]\n\n";

    fn parse(path: &str, stream: bool, data: &str) -> Option<Counts> {
        let mut observer = FinalUsage::new(path, stream).unwrap();
        for b in data.as_bytes().chunks(1) {
            observer.observe(b)
        }
        observer.finish()
    }

    #[test]
    fn reconciled_responses_usage_wins_over_stale_completion_counts() {
        use serde_json::json;
        let p = json!({"usage":{"input_tokens":186}});
        let mut d = json!({"status":"completed","usage":{
            "prompt_tokens":64,"input_tokens":64,"output_tokens":8,"completion_tokens":5
        }});
        assert!(super::super::usage_merge::merge_pd_usage(&p, &mut d));
        assert_eq!(d["usage"]["total_tokens"], 194);
        assert_eq!(d["usage"]["prompt_tokens"], 64);
        let expected = Some((Some(186), Some(8)));
        assert_eq!(parse(RESP, false, &d.to_string()), expected);
        let frame = json!({"type":"response.completed","response":d});
        assert_eq!(parse(RESP, true, &format!("data: {frame}\n\n")), expected);
    }

    #[test]
    fn requires_success_and_preserves_missing_counts() {
        assert_eq!(
            parse(
                CHAT,
                false,
                r#"{"choices":[{}],"usage":{"prompt_tokens":10}}"#
            ),
            Some((Some(10), None))
        );
        assert_eq!(
            parse(
                CHAT,
                false,
                r#"{"choices":[{"finish_reason":"abort"}],"usage":{"completion_tokens":1}}"#
            ),
            None
        );
        assert_eq!(
            parse(
                RESP,
                false,
                r#"{"status":"queued","usage":{"input_tokens":3}}"#
            ),
            None
        );
        assert_eq!(
            parse(
                RESP,
                false,
                r#"{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"output_tokens":0}}"#
            ),
            Some((None, Some(0)))
        );
    }

    #[test]
    fn failed_choice_cannot_contribute_usage() {
        let error = r#"{"choices":[{"finish_reason":"error"}],"usage":{"prompt_tokens":7}}"#;
        assert_eq!(parse(CHAT, false, error), None);
        assert_eq!(
            parse(CHAT, true, &format!("data: {error}\n\n{USAGE}{DONE}")),
            None
        );
    }

    #[test]
    fn split_crlf_counts_toward_the_event_limit() {
        let mut event = USAGE.trim_end().as_bytes().to_vec();
        event.resize(LIMIT - 2, b' ');
        event.extend_from_slice(b"\r\r");
        for (tail, expected) in [
            (DONE, Some((Some(7), Some(0)))),
            ("\ndata: [DONE]\n\n", None),
        ] {
            let mut usage = FinalUsage::new(CHAT, true).unwrap();
            usage.observe(&event);
            usage.observe(tail.as_bytes());
            assert_eq!(usage.finish(), expected);
            let mut whole = FinalUsage::new(CHAT, true).unwrap();
            whole.observe(&[event.as_slice(), tail.as_bytes()].concat());
            assert_eq!(whole.finish(), expected);
        }
    }

    #[test]
    fn only_the_last_usage_event_before_done_counts() {
        assert_eq!(
            parse(CHAT, true, &format!("{USAGE}{DONE}")),
            Some((Some(7), Some(0)))
        );
        assert_eq!(parse(CHAT, true, USAGE), None);
        for bad in [
            "event: error\n\n",
            "event: abort\n\n",
            "data: nope\n\n",
            "data: {\"choices\":[{\"finish_reason\":\"abort\"}]}\n\n",
        ] {
            assert_eq!(parse(CHAT, true, &format!("{USAGE}{bad}{DONE}")), None);
        }
        let delta = "data: {\"choices\":[{}],\"usage\":{\"completion_tokens\":2}}\n\n";
        assert_eq!(
            parse(CHAT, true, &format!("{USAGE}{delta}{DONE}")),
            Some((None, None))
        );
        let last = "data: {\"choices\":[],\"usage\":{\"completion_tokens\":9}}\n\n";
        assert_eq!(
            parse(CHAT, true, &format!("{USAGE}{last}{DONE}")),
            Some((None, Some(9)))
        );
        assert_eq!(
            parse(
                CHAT,
                true,
                &format!(":{}\n\n{USAGE}{DONE}", "x".repeat(LIMIT))
            ),
            None
        );
    }

    #[test]
    fn responses_require_terminal_status() {
        let data="data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":9,\"output_tokens\":4}}}\n\n";
        assert_eq!(parse(RESP, true, data), Some((Some(9), Some(4))));
        assert_eq!(
            parse(
                RESP,
                true,
                &data.replace("completed\",\"usage", "failed\",\"usage")
            ),
            None
        );
        assert_eq!(parse(RESP, true, DONE), None);
    }

    #[tokio::test]
    async fn empty_event_name_resets_error_and_records_usage_once() {
        use http_body_util::BodyExt;

        for reset in ["event:", "event"] {
            let wire = bytes::Bytes::from(format!("event: error\n{reset}\n{USAGE}{DONE}"));
            assert_eq!(
                parse(CHAT, true, std::str::from_utf8(&wire).unwrap()),
                Some((Some(7), Some(0)))
            );
            for fixed in [true, false] {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let _guard = metrics::set_default_local_recorder(&recorder);
                let chunks = futures_util::stream::iter([Ok::<_, std::io::Error>(wire.clone())]);
                let mut response = Response::new(Body::from_stream(chunks));
                if fixed {
                    response
                        .headers_mut()
                        .insert(http::header::CONTENT_LENGTH, wire.len().into());
                }
                let mut body = track(response, CHAT, true).into_body();
                let data = body.frame().await.unwrap().unwrap().into_data().unwrap();
                assert_eq!(data, wire);
                if !fixed {
                    assert!(!recorder
                        .handle()
                        .render()
                        .contains("vllm_router_input_tokens"));
                    assert!(body.frame().await.is_none());
                }
                // Hyper may drop a fixed-length body without polling for EOF.
                drop(body);
                let scrape = recorder.handle().render();
                for (metric, sum) in [("input", 7), ("output", 0)] {
                    for (suffix, value) in [("count", 1), ("sum", sum)] {
                        let expected = format!(
                            r#"vllm_router_{metric}_tokens_{suffix}{{route="{CHAT}"}} {value}"#
                        );
                        assert!(scrape.lines().any(|line| line == expected), "{scrape}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn short_bodies_and_transport_errors_discard_usage() {
        use futures_util::stream;
        use http_body_util::BodyExt;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let wire = bytes::Bytes::from(format!("{USAGE}{DONE}"));
        let mut response = Response::new(Body::from(wire.clone()));
        response
            .headers_mut()
            .insert(http::header::CONTENT_LENGTH, (wire.len() + 1).into());
        let body = track(response, CHAT, true)
            .into_body()
            .collect()
            .await
            .unwrap();
        assert_eq!(body.to_bytes(), wire);
        let body = Body::from_stream(stream::iter([
            Ok(wire),
            Err(std::io::Error::other("broken")),
        ]));
        assert!(track(Response::new(body), CHAT, true)
            .into_body()
            .collect()
            .await
            .is_err());
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_input_tokens"));
    }
}
