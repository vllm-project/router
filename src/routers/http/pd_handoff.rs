//! One observation per HTTP split attempt, up to the Decode response headers.
use super::response_usage::is_failed_response;
use http::StatusCode;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Ok,
    Rejected,
    Timeout,
    Failed,
}

impl Outcome {
    pub(super) fn status(status: StatusCode) -> Self {
        match status {
            StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => Self::Timeout,
            s if s.is_client_error() => Self::Rejected,
            s if s.is_success() => Self::Ok,
            _ => Self::Failed,
        }
    }

    pub(super) fn transport(error: &reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else {
            Self::Failed
        }
    }

    pub(super) fn record(self) {
        let result = match self {
            Self::Ok => "ok",
            Self::Rejected => "rejected",
            Self::Timeout => "timeout",
            Self::Failed => "failed",
        };
        metrics::counter!("vllm_router_pd_handoff_total", "result" => result).increment(1);
    }
}

#[derive(Default)]
pub(super) enum Handoff {
    #[default]
    Idle,
    Pending,
    PrefillInProgress,
    Invalid,
}

impl Handoff {
    pub(super) fn start(&mut self) {
        *self = Self::Pending;
    }

    pub(super) fn prefill(&mut self, path: &str, reply: &Value) {
        let choice_error = reply["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice["finish_reason"] == "error")
        });
        if !reply.is_object() || is_failed_response(reply) || choice_error {
            *self = Self::Invalid;
        } else if path == "/v1/responses" {
            // A Responses prefill acknowledgement may carry only KV metadata.
            match reply.get("status").and_then(Value::as_str) {
                Some("queued" | "in_progress") => *self = Self::PrefillInProgress,
                Some("completed") => {}
                Some("incomplete")
                    if reply["incomplete_details"]["reason"] == "max_output_tokens" => {}
                None if reply["status"].is_null()
                    && reply["kv_transfer_params"]
                        .as_object()
                        .is_some_and(|p| !p.is_empty()) => {}
                _ => *self = Self::Invalid,
            }
        }
    }

    pub(super) fn finish(&mut self, outcome: Outcome) {
        match std::mem::take(self) {
            Self::Idle => {}
            Self::PrefillInProgress if outcome == Outcome::Ok => {}
            Self::Pending | Self::PrefillInProgress => outcome.record(),
            Self::Invalid => Outcome::Failed.record(),
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn first_terminal_result_wins_and_retry_is_independent() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            let mut attempt = Handoff::default();
            attempt.finish(Outcome::Ok);
            attempt.start();
            attempt.finish(Outcome::status(StatusCode::TOO_MANY_REQUESTS));
            attempt.finish(Outcome::Failed);
            attempt.start();
            attempt.finish(Outcome::Ok);
            attempt.start();
            attempt.prefill("/v1/completions", &json!({"error":"prefill"}));
            attempt.finish(Outcome::Timeout);
            let scrape = recorder.handle().render();
            for result in ["ok", "rejected", "failed"] {
                assert!(scrape
                    .lines()
                    .any(|line| line
                        == format!("vllm_router_pd_handoff_total{{result=\"{result}\"}} 1")));
            }
            assert!(!scrape.contains("timeout"));
        });
    }

    #[test]
    fn responses_prefill_accepts_metadata_without_terminal_status() {
        for reply in [
            json!({"kv_transfer_params":{"remote_engine_id":"p"}}),
            json!({"status":null,"kv_transfer_params":{"remote_engine_id":"p"}}),
            json!({"status":"completed"}),
        ] {
            let mut h = Handoff::Pending;
            h.prefill("/v1/responses", &reply);
            assert!(matches!(h, Handoff::Pending));
        }
        for reply in [
            json!({"status":"failed"}),
            json!({"status":null}),
            json!({"kv_transfer_params":{}}),
        ] {
            let mut h = Handoff::Pending;
            h.prefill("/v1/responses", &reply);
            assert!(matches!(h, Handoff::Invalid));
        }
    }

    #[test]
    fn pending_responses_prefill_only_suppresses_success() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            for (status, decode) in [
                ("queued", StatusCode::OK),
                ("queued", StatusCode::TOO_MANY_REQUESTS),
                ("in_progress", StatusCode::GATEWAY_TIMEOUT),
            ] {
                let mut h = Handoff::Pending;
                h.prefill("/v1/responses", &json!({"status":status}));
                h.finish(Outcome::status(decode));
                h.finish(Outcome::Failed);
            }
            let scrape = recorder.handle().render();
            for result in ["rejected", "timeout"] {
                assert!(scrape.lines().any(|line| line
                    == format!(r#"vllm_router_pd_handoff_total{{result="{result}"}} 1"#)));
            }
            assert_eq!(scrape.matches("vllm_router_pd_handoff_total{").count(), 2);
        });
    }

    #[test]
    fn maps_transport_statuses() {
        for (status, result) in [
            (408, Outcome::Timeout),
            (504, Outcome::Timeout),
            (403, Outcome::Rejected),
            (500, Outcome::Failed),
            (307, Outcome::Failed),
            (200, Outcome::Ok),
        ] {
            assert_eq!(
                Outcome::status(StatusCode::from_u16(status).unwrap()),
                result
            );
        }
    }
}
