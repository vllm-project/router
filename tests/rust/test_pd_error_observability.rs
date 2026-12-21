//! Run the process-global OTel toggle and scoped subscribers in isolation.
#![cfg(all(feature = "cpu", feature = "ready"))]

mod common;
use common::pd_mock::{assert_error, Fixture};
use std::{sync::Arc, time::Duration};

#[test]
fn logs_and_otel_use_safe_diagnostics_at_info_and_debug() {
    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_sdk::{testing::trace::InMemorySpanExporter, trace::TracerProvider};
    use tracing_subscriber::{layer::SubscriberExt, Layer};
    #[derive(Clone)]
    struct Writer(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    async fn exercise(
        level: tracing::Level,
        output: &std::sync::Mutex<Vec<u8>>,
    ) -> (String, Vec<(&'static str, String)>) {
        let f = Fixture::direct(Duration::from_millis(150)).await;
        let response = f.request("/v1/chat/completions", "p-422", false).await;
        let public_error = response.text().await.unwrap();
        let initial_logs = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        let failures: Vec<_> = initial_logs
            .lines()
            .filter(|line| line.contains("P/D request failed"))
            .collect();
        assert_eq!(failures.len(), usize::from(level == tracing::Level::DEBUG));
        assert!(failures.iter().all(|line| line.contains("DEBUG")));
        let dispatch_log = initial_logs
            .lines()
            .find(|line| line.contains("P/D dispatch failed"));
        assert_eq!(dispatch_log.is_some(), level == tracing::Level::DEBUG);
        if let Some(line) = dispatch_log {
            assert!(line.contains("prefill_worker=") && line.contains(&f._p.url));
            assert!(line.contains("decode_worker=") && line.contains(&f._d.url));
        }
        assert!(!initial_logs.contains("P/D error classification"));
        assert!(!initial_logs.contains("Transparent proxy request failed"));
        assert_eq!(
            f.request("/v1/chat/completions", "p-preview", false)
                .await
                .status(),
            503
        );
        assert_eq!(
            f.request("/v1/chat/completions", "p-error-body-timeout", false)
                .await
                .status(),
            503
        );
        f.control
            .p_status
            .store(503, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            f.request("/v1/chat/completions", "body-65537", false)
                .await
                .status(),
            503
        );
        f.control
            .p_status
            .store(0, std::sync::atomic::Ordering::SeqCst);
        assert_error(
            f.request("/v1/chat/completions", "p-timeout", false).await,
            504,
            "prefill",
        )
        .await;
        // Worker bodies that pass HTTP but fail validation, and cookies on
        // successful responses, must stay out of DEBUG logs as well.
        let invalid = f
            .request("/v1/chat/completions", "p-invalid-json", false)
            .await;
        assert_eq!(invalid.status(), 500);
        assert!(!invalid.text().await.unwrap().contains("secret-marker"));
        let cookies = f
            .request("/v1/chat/completions", "compat-headers", false)
            .await;
        assert_eq!(cookies.status(), 200);
        cookies.bytes().await.unwrap();
        let success = f
            .request("/v1/chat/completions", "success-logprobs", true)
            .await;
        assert_eq!(success.status(), 200);
        success.bytes().await.unwrap();
        let configured = Fixture::moriio_without_mode(Duration::from_secs(2)).await;
        let response = configured
            .request("/v1/chat/completions", "test", false)
            .await;
        assert_eq!(response.status(), 500);
        let public = response.text().await.unwrap();
        assert!(!public.contains("MoriIoTransferModeMissing"));
        assert!(public.contains("The router could not complete the request."));
        let client = reqwest::Client::new();
        let describe: fn(&reqwest::Error) -> &'static str = |_| "explicit policy";
        let mut policy_expectations = Vec::new();
        for (phase, callback) in [("renamed-stage", Some(describe)), ("prefill", None)] {
            let mut prepared = vllm_router_rs::otel_http::prepare_client_request(
                client.get("invalid URL"),
                None,
                vllm_router_rs::otel_http::ClientRequestOptions {
                    method: "GET",
                    url: &f._p.url,
                    route: Some("/policy-check"),
                    request_phase: Some(phase),
                },
            );
            if let Some(callback) = callback {
                prepared = prepared.with_error_description(callback);
            }
            let error = prepared.send().await.unwrap_err();
            policy_expectations.push((
                phase,
                callback
                    .map(|f| f(&error).to_owned())
                    .unwrap_or_else(|| error.to_string()),
            ));
        }
        (public_error, policy_expectations)
    }

    let mut outputs = Vec::new();
    for level in [tracing::Level::INFO, tracing::Level::DEBUG] {
        let output = Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer_output = output.clone();
        let exporter = InMemorySpanExporter::default();
        let provider = TracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(
                tracing_subscriber::fmt::layer()
                    .without_time()
                    .with_ansi(false)
                    .with_writer(move || Writer(writer_output.clone()))
                    .with_filter(tracing_subscriber::filter::LevelFilter::from_level(level)),
            )
            .with(
                tracing_opentelemetry::layer()
                    .with_tracer(provider.tracer("pd-errors"))
                    .with_filter(tracing_subscriber::filter::filter_fn(|metadata| {
                        // Match the production CustomOtelFilter: ordinary logs
                        // must not become span events.
                        metadata.target().starts_with("otel_trace")
                    })),
            );
        let _guard = tracing::subscriber::set_default(subscriber);
        vllm_router_rs::otel_trace::mark_otel_enabled();
        // Tear down all worker tasks while their tracing subscriber is still installed.
        let (public_error, policy_expectations) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(exercise(level, &output));
        outputs.push(public_error);
        for result in provider.force_flush() {
            result.unwrap();
        }
        let spans = exporter.get_finished_spans().unwrap();
        for (phase, message) in policy_expectations {
            assert!(spans.iter().any(|span| {
                let has = |key: &str, value: &str| {
                    span.attributes
                        .iter()
                        .any(|kv| kv.key.as_str() == key && kv.value.to_string() == value)
                };
                has("http.route", "/policy-check")
                    && has("vllm.request_phase", phase)
                    && has("error", &message)
            }));
        }
        assert!(spans.iter().any(|s| s.attributes.iter().any(
            |kv| kv.key.as_str() == "error" && kv.value.to_string() == "P/D upstream timeout"
        )));
        let logs = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        let span_diagnostics = format!("{spans:?}");
        assert!(!span_diagnostics.contains("P/D dispatch failed"));
        assert!(!logs.contains("Serialized chat request:"));
        let diagnostics = format!("{logs} {span_diagnostics}");
        assert!(
            diagnostics.contains("MoriIoTransferModeMissing"),
            "controlled internal reason must remain visible to operators"
        );
        assert_eq!(
            logs.contains("📥 Decode response status:"),
            level == tracing::Level::DEBUG
        );
        assert!(!logs.contains("Prefill response body content"));
        assert!(!logs.to_ascii_lowercase().contains("set-cookie"));
        assert!(!logs.contains("x-backend"));
        for restored in [
            "📤 Prefill request payload:",
            "📥 Prefill response headers",
            "📥 Decode response headers",
            "📤 Decode request payload:",
            "Successfully merged logprobs",
        ] {
            assert_eq!(
                // OTel sampling/filtering is independent of the fmt layer's
                // log level; only the formatted log output is level-filtered.
                logs.contains(restored),
                level == tracing::Level::DEBUG,
                "restored log: {restored}"
            );
        }
        // Capture details remain available even when the worker body is sensitive.
        assert!(logs.lines().any(|line| {
            line.contains("P/D request failed")
                && line.contains("phase: Prefill")
                && line.contains("status: 503")
                && line.contains("saved_bytes: 0")
                && line.contains("body_state: Skipped")
        }));
        assert!(!logs.contains("Upstream error body preview"));
        for marker in [
            "/private/secret.py",
            "worker-secret.internal",
            "secret-marker",
            "Traceback",
            "preview-tail-marker",
            "incomplete-body-marker",
            &"界".repeat(256),
        ] {
            assert!(
                !diagnostics.contains(marker),
                "worker error body leaked: {marker}"
            );
        }
    }
    assert_eq!(
        outputs[0], outputs[1],
        "log level must not affect public error body"
    );
}
