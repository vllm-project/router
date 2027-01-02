use axum::http::HeaderMap;
use tracing::{field::Empty, info_span, instrument::WithSubscriber, Instrument, Span};
use tracing_opentelemetry::OpenTelemetrySpanExt;
use url::Url;

pub const TRACE_HEADER_NAMES: &[&str] = &["traceparent", "tracestate", "baggage"];

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Keep pooled connection tasks from inheriting a request's span. The owned
/// send is cancelled when its caller is dropped; ordinary reqwest errors and
/// task panic payloads retain their original meaning.
pub(crate) async fn send_request(
    request: reqwest::RequestBuilder,
) -> Result<reqwest::Response, reqwest::Error> {
    send_in_context(crate::otel_trace::is_otel_enabled(), async move {
        request.send().await
    })
    .await
}

/// The private task cannot be aborted while its caller is polling it, except
/// during runtime shutdown. In that case propagate task failure as a panic:
/// reqwest has no cancellation error and retrying a send could duplicate work.
async fn send_in_context<T: Send + 'static>(
    enabled: bool,
    send: impl std::future::Future<Output = T> + Send + 'static,
) -> T {
    if !enabled || Span::current().is_none() {
        return send.await;
    }
    // RequestBuilder::send also performs synchronous setup, so construct its
    // future inside the task. Carry the dispatcher, without entering a span.
    let mut task = AbortOnDrop(tokio::spawn(send.with_current_subscriber()));
    match (&mut task.0).await {
        Ok(result) => result,
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        // The handle is private. Normal caller cancellation drops this entire
        // awaiter and aborts the task; cancellation while it is still alive is
        // an unexpected runtime failure, not a fabricated reqwest error.
        Err(error) => panic!("HTTP send task cancelled unexpectedly: {error}"),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClientRequestOptions<'a> {
    pub method: &'a str,
    pub url: &'a str,
    pub route: Option<&'a str>,
    pub request_phase: Option<&'a str>,
}

pub struct PreparedClientRequest {
    request: reqwest::RequestBuilder,
    span: Span,
    error_description: Option<fn(&reqwest::Error) -> &'static str>,
}

impl PreparedClientRequest {
    /// Override the description recorded for send errors without changing the
    /// returned error. Request phase labels do not select an error policy.
    pub fn with_error_description(mut self, describe: fn(&reqwest::Error) -> &'static str) -> Self {
        self.error_description = Some(describe);
        self
    }

    pub async fn send(self) -> Result<reqwest::Response, reqwest::Error> {
        let Self {
            request,
            span,
            error_description,
        } = self;

        let response = if span.is_none() {
            send_request(request).await
        } else {
            send_request(request).instrument(span.clone()).await
        };

        match response {
            Ok(response) => {
                if !span.is_disabled() {
                    let status = response.status();
                    span.record("http.response.status_code", status.as_u16());

                    if status.is_server_error() {
                        span.set_status(opentelemetry::trace::Status::error(format!(
                            "HTTP {}",
                            status.as_u16()
                        )));
                    }
                }

                Ok(response)
            }
            Err(error) => {
                if !span.is_disabled() {
                    let message = error_description
                        .map(|describe| describe(&error).to_owned())
                        .unwrap_or_else(|| error.to_string());
                    span.record("error", message.as_str());
                    span.set_status(opentelemetry::trace::Status::error(message));
                }

                Err(error)
            }
        }
    }
}

pub fn prepare_client_request(
    mut request: reqwest::RequestBuilder,
    incoming_headers: Option<&HeaderMap>,
    options: ClientRequestOptions<'_>,
) -> PreparedClientRequest {
    let span = if crate::otel_trace::is_otel_enabled() {
        let span = info_span!(
            target: "otel_trace",
            "http_client_request",
            otel.kind = "client",
            otel.name = %format_args!(
                "{} {}",
                options.method,
                options.route.unwrap_or(options.url)
            ),
            http.request.method = %options.method,
            http.route = Empty,
            url.full = %options.url,
            server.address = Empty,
            server.port = Empty,
            vllm.request_phase = Empty,
            http.response.status_code = Empty,
            error = Empty,
        );

        if let Some(route) = options.route {
            span.record("http.route", route);
        }
        if let Some(request_phase) = options.request_phase {
            span.record("vllm.request_phase", request_phase);
        }
        record_server_address(&span, options.url);

        {
            let _enter = span.enter();
            request = propagate_trace_headers(request, incoming_headers);
        }
        span
    } else {
        request = propagate_trace_headers(request, incoming_headers);
        Span::none()
    };

    PreparedClientRequest {
        request,
        span,
        error_description: None,
    }
}

pub async fn send_client_request(
    request: reqwest::RequestBuilder,
    incoming_headers: Option<&HeaderMap>,
    options: ClientRequestOptions<'_>,
) -> Result<reqwest::Response, reqwest::Error> {
    prepare_client_request(request, incoming_headers, options)
        .send()
        .await
}

pub fn propagate_trace_headers(
    mut request: reqwest::RequestBuilder,
    headers: Option<&HeaderMap>,
) -> reqwest::RequestBuilder {
    if crate::otel_trace::is_otel_enabled() {
        let mut trace_headers = HeaderMap::new();
        crate::otel_trace::inject_trace_context_http(&mut trace_headers);
        for (name, value) in trace_headers.iter() {
            request = request.header(name, value);
        }
        return request;
    }

    crate::routers::header_utils::propagate_headers(request, headers, TRACE_HEADER_NAMES)
}

fn record_server_address(span: &Span, url: &str) {
    let Ok(parsed) = Url::parse(url) else {
        return;
    };

    if let Some(host) = parsed.host_str() {
        span.record("server.address", host);
    }

    if let Some(port) = parsed.port_or_known_default() {
        span.record("server.port", port);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn enabled_send_without_a_current_span_stays_in_the_callers_task() {
        tokio::spawn(async {
            assert!(Span::current().is_none());
            let caller = tokio::task::id();
            assert_eq!(
                send_in_context(true, async { tokio::task::id() }).await,
                caller
            );
        })
        .await
        .unwrap();
    }

    #[test]
    fn passive_trace_propagation_honors_connection_options() {
        // The passive path only runs when OTel is off. The enabled flag latches
        // on first use, so a developer with OTEL_* exported in their shell would
        // otherwise see this fail confusingly instead of being skipped.
        assert!(!crate::otel_trace::is_otel_enabled());
        let mut headers = HeaderMap::new();
        headers.append("connection", "keep-alive".parse().unwrap());
        headers.append("connection", " TraceParent , baggage".parse().unwrap());
        headers.insert(
            "traceparent",
            "00-11111111111111111111111111111111-2222222222222222-01"
                .parse()
                .unwrap(),
        );
        headers.insert("baggage", "private=value".parse().unwrap());
        headers.insert("tracestate", "vendor=value".parse().unwrap());
        let request = propagate_trace_headers(
            reqwest::Client::new().get("https://worker.example/"),
            Some(&headers),
        )
        .build()
        .unwrap();
        assert!(!request.headers().contains_key("traceparent"));
        assert!(!request.headers().contains_key("baggage"));
        assert_eq!(request.headers()["tracestate"], "vendor=value");
    }
}
