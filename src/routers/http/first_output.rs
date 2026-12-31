//! Router-side time to first output, including time in the admission queue.
use super::completion_output::{is_failed_completion, CompletionOutputObserver};
use axum::{body::Body, extract::Request, middleware::Next, response::Response};
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use std::{cell::Cell, ops::ControlFlow, time::Instant};
use std::{
    pin::Pin,
    task::{Context, Poll},
};

tokio::task_local! {
    static MEASURE: Cell<bool>;
}

pub(super) fn http_stream(echo: bool) {
    // A prompt echo can be indistinguishable from generated text.
    let _ = MEASURE.try_with(|eligible| eligible.set(!echo));
}

pub(crate) async fn observe_response(request: Request, next: Next) -> Response {
    let route = match request.uri().path() {
        "/v1/completions" => "/v1/completions",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/responses" => "/v1/responses",
        _ => return next.run(request).await,
    };
    let started = Instant::now();
    MEASURE
        .scope(Cell::new(false), async move {
            let response = next.run(request).await;
            if !response.status().is_success()
                || !MEASURE.with(Cell::get)
                || response
                    .headers()
                    .get_all(http::header::CONTENT_ENCODING)
                    .iter()
                    .any(|encoding| !encoding.as_bytes().eq_ignore_ascii_case(b"identity"))
            {
                return response;
            }
            let remaining = response
                .headers()
                .get(http::header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok()?.parse().ok());
            response.map(|body| {
                Body::new(FirstOutput {
                    body,
                    route,
                    started,
                    output: CompletionOutputObserver::new(false),
                    remaining,
                })
            })
        })
        .await
}

struct FirstOutput {
    body: Body,
    route: &'static str,
    started: Instant,
    output: CompletionOutputObserver,
    remaining: Option<u64>,
}

impl CompletionOutputObserver {
    fn observe_ttft(&mut self, route: &str, chunk: Option<&[u8]>) -> bool {
        self.observe_with(chunk, |event, data| {
            let terminal = |kind: &str| {
                matches!(
                    kind,
                    "error"
                        | "abort"
                        | "response.failed"
                        | "response.cancelled"
                        | "response.incomplete"
                        | "response.completed"
                )
            };
            if event
                .and_then(|v| std::str::from_utf8(v).ok())
                .is_some_and(terminal)
                || data.trim_ascii() == b"[DONE]"
            {
                return ControlFlow::Break(false);
            }
            if data.is_empty() {
                return ControlFlow::Continue(());
            }
            let Ok(value) = serde_json::from_slice::<serde_json::Value>(data) else {
                return ControlFlow::Break(false);
            };
            let kind = value["type"].as_str().unwrap_or_default();
            if terminal(kind) || is_failed_completion(&value) {
                return ControlFlow::Break(false);
            }
            let text = |v: &serde_json::Value| v.as_str().is_some_and(|s| !s.is_empty());
            let generated = if route == "/v1/responses" {
                matches!(
                    kind,
                    "response.output_text.delta"
                        | "response.refusal.delta"
                        | "response.reasoning_text.delta"
                        | "response.reasoning_summary_text.delta"
                        | "response.function_call_arguments.delta"
                ) && text(&value["delta"])
            } else {
                let choices = value["choices"].as_array().map_or(&[][..], Vec::as_slice);
                choices.iter().any(|choice| {
                    if route == "/v1/completions" {
                        return text(&choice["text"]);
                    }
                    let delta = &choice["delta"];
                    ["content", "reasoning_content", "reasoning", "refusal"]
                        .iter()
                        .any(|key| text(&delta[*key]))
                        || text(&delta["function_call"]["arguments"])
                        || delta["tool_calls"].as_array().is_some_and(|calls| {
                            calls
                                .iter()
                                .any(|call| text(&call["function"]["arguments"]))
                        })
                })
            };
            if generated {
                ControlFlow::Break(true)
            } else {
                ControlFlow::Continue(())
            }
        })
    }
}

impl HttpBody for FirstOutput {
    type Data = bytes::Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        let route = self.route;
        let output = match &frame {
            Poll::Ready(Some(Ok(f))) => f.data_ref().is_some_and(|data| {
                // Hyper can stop polling at Content-Length. Resolve a pending CR on that byte.
                let last = match self.remaining {
                    Some(n) => {
                        self.remaining = n.checked_sub(data.len() as u64);
                        self.remaining == Some(0)
                    }
                    None => self.body.is_end_stream(),
                };
                self.output.observe_ttft(route, Some(data))
                    || (last && self.output.observe_ttft(route, None))
            }),
            Poll::Ready(None) if self.remaining.is_none() => self.output.observe_ttft(route, None),
            _ => false,
        };
        if output {
            metrics::histogram!(
                "vllm_router_ttft_seconds",
                "route" => self.route, "stream" => "true"
            )
            .record(self.started.elapsed().as_secs_f64());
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
    use axum::{routing::post, Router};
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    const CHAT: &str = "/v1/chat/completions";
    const RESPONSES: &str = "/v1/responses";

    #[test]
    fn waits_for_generated_output_across_every_split() {
        for (route, metadata, output) in [
            (
                CHAT,
                r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
                r#"{"choices":[{"delta":{"content":"ok"}}]}"#,
            ),
            (
                CHAT,
                r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"f"}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{"}}]}}]}"#,
            ),
            (
                RESPONSES,
                r#"{"type":"response.output_item.added"}"#,
                r#"{"type":"response.output_text.delta","delta":"ok"}"#,
            ),
        ] {
            let frame = format!("data: {output}\r\n\r\n");
            for split in 0..=frame.len() {
                let mut observer = CompletionOutputObserver::new(false);
                assert!(!observer.observe_ttft(
                    route,
                    Some(format!(": comment\r\ndata: {metadata}\r\n\r\n").as_bytes())
                ));
                let (a, b) = frame.as_bytes().split_at(split);
                assert_ne!(
                    observer.observe_ttft(route, Some(a)),
                    observer.observe_ttft(route, Some(b))
                );
                assert!(!observer.observe_ttft(route, Some(frame.as_bytes())));
            }
        }
    }

    #[test]
    fn ttft_resolves_a_cr_at_the_limit_only_on_clean_eof() {
        let mut frame = b"data: {\"choices\":[{\"text\":\"ok\"}]}".to_vec();
        frame.resize(1024 * 1024 - 2, b' ');
        frame.extend_from_slice(b"\r\r");
        for (tail, expected) in [(None, true), (Some(b"\n".as_slice()), false)] {
            let mut observer = CompletionOutputObserver::new(false);
            assert!(!observer.observe_ttft("/v1/completions", Some(&frame)));
            assert_eq!(observer.observe_ttft("/v1/completions", tail), expected);
        }
    }

    #[test]
    fn empty_event_name_clears_an_error_before_output() {
        for reset in ["event:", "event"] {
            let frame = format!(
                "event: error\n{reset}\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"ok\"}}}}]}}\n\n"
            );
            for size in [frame.len(), 1] {
                let mut observer = CompletionOutputObserver::new(false);
                assert!(
                    frame
                        .as_bytes()
                        .chunks(size)
                        .any(|part| observer.observe_ttft(CHAT, Some(part))),
                    "{reset}"
                );
            }
        }
    }

    #[test]
    fn terminal_events_prevent_a_later_sample() {
        for end in [
            "data: [DONE]",
            "event: error",
            "event: abort",
            "data: {\"choices\":[{\"finish_reason\":\"error\"}]}",
            "data: {\"choices\":[{\"finish_reason\":\"abort\"}]}",
            "data: invalid",
        ] {
            let mut observer = CompletionOutputObserver::new(false);
            assert!(!observer.observe_ttft(
                CHAT,
                Some(
                    format!(
                    "{end}\n\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"late\"}}}}]}}\n\n"
                )
                    .as_bytes()
                )
            ));
        }
    }

    #[tokio::test]
    async fn fixed_length_stream_resolves_the_last_cr_without_an_eof_poll() {
        let mut event = br#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.to_vec();
        event.resize(1024 * 1024 - 2, b' ');
        event.extend_from_slice(b"\r\r");
        let len = event.len();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let app = Router::new()
            .route(
                CHAT,
                post(move || async move {
                    http_stream(false);
                    let chunk = Ok::<_, std::io::Error>(bytes::Bytes::from(event));
                    Response::builder()
                        .header(http::header::CONTENT_LENGTH, len)
                        .body(Body::from_stream(futures_util::stream::iter([chunk])))
                        .unwrap()
                }),
            )
            .route_layer(axum::middleware::from_fn(observe_response));
        let req = Request::post(CHAT).body(Body::empty()).unwrap();
        let mut body = app.oneshot(req).await.unwrap().into_body();
        assert_eq!(
            body.frame()
                .await
                .unwrap()
                .unwrap()
                .data_ref()
                .unwrap()
                .len(),
            len
        );
        drop(body);
        assert!(recorder
            .handle()
            .render()
            .contains("vllm_router_ttft_seconds_count"));
    }

    #[tokio::test]
    async fn observation_is_lazy_and_preserves_framing() {
        const DATA: &str =
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        for echo in [true, false] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let app = Router::new()
                .route(
                    CHAT,
                    post(move || async move {
                        http_stream(echo);
                        DATA
                    }),
                )
                .route_layer(axum::middleware::from_fn(observe_response));
            let req = Request::post(CHAT).body(Body::empty()).unwrap();
            let response = app.oneshot(req).await.unwrap();
            assert!(!recorder
                .handle()
                .render()
                .contains("vllm_router_ttft_seconds"));
            assert_eq!(response.headers()["content-length"], DATA.len().to_string());
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                DATA
            );
            assert_eq!(
                recorder
                    .handle()
                    .render()
                    .contains("vllm_router_ttft_seconds_count"),
                !echo
            );
        }
    }

    // A gzip stored block can contain literal SSE lines. They are not wire events.
    const GZIP: &[u8] = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x04\xff\x018\x00\xc7\xff: ping\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n{\xd0\x07\x838\x00\x00\x00";

    #[tokio::test]
    async fn ttft_encoding_preserves_gzip_and_observes_identity() {
        const PLAIN: &[u8] =
            b": ping\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        for (encoding, wire) in [("gzip", GZIP), ("identity", PLAIN)] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let app = Router::new()
                .route(
                    CHAT,
                    post(move || async move {
                        http_stream(false);
                        ([(http::header::CONTENT_ENCODING, encoding)], wire)
                    }),
                )
                .route_layer(axum::middleware::from_fn(observe_response));
            let response = app
                .oneshot(Request::post(CHAT).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.headers()["content-encoding"], encoding);
            assert_eq!(response.headers()["content-length"], wire.len().to_string());
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                wire
            );
            assert_eq!(
                recorder
                    .handle()
                    .render()
                    .contains("vllm_router_ttft_seconds_count"),
                encoding == "identity"
            );
        }
    }

    #[tokio::test]
    async fn openai_backend_counts_chat_output_and_skips_echo() {
        use crate::routers::{openai_router::OpenAIRouter, RouterTrait};
        use serde_json::json;
        const STREAM: &str =
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
        for (echo, encoding, wire) in [
            (true, "identity", STREAM.as_bytes()),
            (false, "identity", STREAM.as_bytes()),
            (false, "gzip", GZIP),
        ] {
            let worker = Router::new().route(
                CHAT,
                post(move || async move { ([(http::header::CONTENT_ENCODING, encoding)], wire) }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
            let backend = std::sync::Arc::new(OpenAIRouter::new(url.clone(), None).await.unwrap());
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let app = Router::new()
                .route(
                    CHAT,
                    post(move || async move {
                        let chat = serde_json::from_value(json!({
                            "model":"test", "messages":[{"role":"user","content":"hello"}],
                            "stream":true,"echo":echo
                        }))
                        .unwrap();
                        backend.route_chat(None, &chat, None).await
                    }),
                )
                .route_layer(axum::middleware::from_fn(observe_response));
            let req = Request::post(CHAT).body(Body::empty()).unwrap();
            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.headers()["content-encoding"], encoding);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                wire
            );
            assert_eq!(
                recorder
                    .handle()
                    .render()
                    .contains("vllm_router_ttft_seconds_count"),
                !echo && encoding == "identity"
            );
            task.abort();
        }
    }
}
