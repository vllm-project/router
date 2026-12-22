//! Request and output milestones for Regular completion prefix history.

use std::{ops::ControlFlow, sync::Arc};

use http::{header::CONTENT_ENCODING, HeaderMap, StatusCode};
use serde_json::Value;

use super::completion_output::{
    inspect_completion_load, observe_body_with, CompletionOutputObserver,
};
use crate::{
    backend::{
        preprocess::{completion_cache_read_fallback, completion_ids_need_render},
        WorkerPoolKind,
    },
    core::{Worker, WorkerRegistry},
    policies::{CompletionHistoryRequest, HistoryObservation, LoadBalancingPolicy},
    protocols::spec::{CompletionRequest, GenerationRequest, GrpcRequestRef, PromptInput},
};

pub(super) struct HistoryCapture {
    pub(super) request: CompletionHistoryRequest,
    echo: bool,
}

pub(super) struct HistoryAttempt {
    policy: Arc<dyn LoadBalancingPolicy>,
    observation: HistoryObservation,
    registry: Arc<WorkerRegistry>,
    worker_url: String,
    echo: bool,
}

impl HistoryCapture {
    // Freeze the registrations before the first input-preparation await.
    pub(super) fn capture(
        enabled: bool,
        pool: Option<WorkerPoolKind>,
        request: &impl GenerationRequest,
        model_id: Option<&str>,
        policy: impl FnOnce() -> Arc<dyn LoadBalancingPolicy>,
        workers: impl FnOnce() -> Vec<Arc<dyn Worker>>,
    ) -> Option<Self> {
        if !enabled {
            return None;
        }
        let (echo, direct_ids) = match (pool, request.grpc_request()) {
            (Some(pool), Some(GrpcRequestRef::Completion(request)))
                if completion_history_input(request)
                    && (pool == WorkerPoolKind::Http
                        || matches!(request.prompt, PromptInput::IntArray(_))) =>
            {
                (
                    request.echo,
                    matches!(request.prompt, PromptInput::IntArray(_))
                        && !completion_ids_need_render(request),
                )
            }
            // Chat uses the existing identity/render qualification below
            // rather than a second field allowlist.
            (Some(WorkerPoolKind::Http), Some(GrpcRequestRef::Chat(request))) => {
                (request.echo == Some(true), false)
            }
            _ => return None,
        };
        // Allocation guard, not eligibility: pinned cache identities keep ordinary placement.
        if request.cache_identity() != (None, None) {
            return None;
        }
        let model = request
            .get_model()
            .filter(|m| !m.is_empty() && model_id.is_none_or(|id| id == *m))?;
        let policy = policy();
        let mut request = CompletionHistoryRequest::capture(policy.as_ref(), workers, model)?;
        request.direct_ids = direct_ids;
        Some(Self { request, echo })
    }

    // Only the actual policy selection can mint the observation for an attempt.
    pub(super) fn bind(
        &self,
        observation: HistoryObservation,
        policy: Arc<dyn LoadBalancingPolicy>,
        registry: Arc<WorkerRegistry>,
        worker_url: &str,
    ) -> HistoryAttempt {
        HistoryAttempt {
            policy,
            observation,
            registry,
            worker_url: worker_url.to_owned(),
            echo: self.echo,
        }
    }
}

fn completion_history_input(request: &CompletionRequest) -> bool {
    // Deliberate cache-read subset: history admits one prompt and only these extensions.
    matches!(
        request.prompt,
        PromptInput::String(_) | PromptInput::IntArray(_)
    ) && request.lora_path.is_none()
        && completion_cache_read_fallback(request).is_none()
        && request
            .other
            .iter()
            .all(|(field, value)| match field.as_str() {
                "add_special_tokens" | "return_token_ids" => value.is_boolean(),
                "priority" => value.is_i64() || value.is_u64(),
                "truncate_prompt_tokens" | "session_id" => true,
                _ => false,
            })
}

impl HistoryAttempt {
    pub(super) fn for_http_response(
        self,
        route: &str,
        stream: bool,
        status: StatusCode,
        headers: &HeaderMap,
        observe_completion_load: bool,
    ) -> Option<HttpHistoryAttempt> {
        // Echo and response encoding affect observation, not history-assisted selection.
        if self.echo
            || !status.is_success()
            || headers
                .get_all(CONTENT_ENCODING)
                .iter()
                .any(|value| !value.as_bytes().eq_ignore_ascii_case(b"identity"))
        {
            return None;
        }
        let output = match (route, stream) {
            ("/v1/completions", _) => HistoryOutput::Completion,
            ("/v1/chat/completions", true) => HistoryOutput::ChatDelta,
            ("/v1/chat/completions", false) => HistoryOutput::ChatMessage,
            _ => return None,
        };
        Some(HttpHistoryAttempt {
            attempt: Some(self),
            history_pending: Some(output),
            load_pending: stream && observe_completion_load,
            observer: CompletionOutputObserver::new(false),
        })
    }

    pub(super) fn commit(self) {
        // The worker at output time can differ from the one selected earlier.
        if let Some(worker) = self.registry.get_by_url(&self.worker_url) {
            self.observation
                .commit(self.policy.as_ref(), worker.as_ref());
        }
    }
}

pub(super) struct HttpHistoryAttempt {
    attempt: Option<HistoryAttempt>,
    history_pending: Option<HistoryOutput>,
    load_pending: bool,
    observer: CompletionOutputObserver,
}

impl HttpHistoryAttempt {
    pub(super) fn observe(&mut self, chunk: Option<&[u8]>) -> (bool, bool) {
        let mut load_ready = false;
        let mut history_ready = false;
        self.observer.observe_with(chunk, |event, data| {
            let value = serde_json::from_slice::<Value>(data).ok();
            if self.load_pending
                && value
                    .as_ref()
                    .is_some_and(|value| inspect_completion_load(event, value))
            {
                self.load_pending = false;
                load_ready = true;
            }
            if let Some(ControlFlow::Break(observed)) = self
                .history_pending
                .map(|output| output.inspect(event, data, value.as_ref()))
            {
                self.history_pending = None;
                history_ready = observed;
            }
            // A terminal history event need not be terminal for load detection.
            if !self.load_pending && self.history_pending.is_none() {
                ControlFlow::Break(load_ready || history_ready)
            } else {
                ControlFlow::Continue(())
            }
        });
        (load_ready, history_ready)
    }

    pub(super) fn observe_body(&self, body: &[u8]) -> bool {
        self.history_pending.is_some_and(|output| {
            observe_body_with(body, |event, data| {
                let value = serde_json::from_slice::<Value>(data).ok();
                output.inspect(event, data, value.as_ref())
            })
        })
    }

    pub(super) fn commit(&mut self) {
        if let Some(attempt) = self.attempt.take() {
            attempt.commit();
        }
    }
}

#[derive(Clone, Copy)]
enum HistoryOutput {
    Completion,
    ChatDelta,
    ChatMessage,
}

impl HistoryOutput {
    fn inspect(
        self,
        event_type: Option<&[u8]>,
        data: &[u8],
        value: Option<&Value>,
    ) -> ControlFlow<bool> {
        if matches!(event_type, Some(b"error" | b"abort")) || data.trim_ascii() == b"[DONE]" {
            return ControlFlow::Break(false);
        }
        let Some(value) = value else {
            return ControlFlow::Continue(());
        };
        if super::response_usage::is_failed_response(value) {
            return ControlFlow::Break(false);
        }
        let Some(choices) = value.get("choices").and_then(Value::as_array) else {
            return ControlFlow::Continue(());
        };
        let mut output = false;
        for choice in choices {
            if choice.get("finish_reason").and_then(Value::as_str) == Some("error") {
                return ControlFlow::Break(false);
            }
            // Reasoning, tools, roles and prompt metadata are not generated text.
            let text = match self {
                Self::Completion => choice.get("text"),
                Self::ChatDelta => choice.get("delta").and_then(|delta| delta.get("content")),
                Self::ChatMessage => choice
                    .get("message")
                    .and_then(|message| message.get("content")),
            };
            output |= text
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty());
        }
        if output {
            ControlFlow::Break(true)
        } else {
            ControlFlow::Continue(())
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn history_capture_limits_grpc_to_token_ids() {
        use crate::policies::KvAwarePolicy;
        use serde_json::json;

        use WorkerPoolKind::{Grpc, Http};
        for (case, pool, prompt, option, direct) in [
            ("HTTP text", Http, json!("prompt"), None, Some(false)),
            ("HTTP IDs", Http, json!([1, 2]), None, Some(true)),
            (
                "truncated IDs",
                Http,
                json!([1, 2]),
                Some(("truncate_prompt_tokens", json!(1))),
                Some(false),
            ),
            (
                "IDs with suffix",
                Http,
                json!([1, 2]),
                Some(("suffix", json!("tail"))),
                Some(false),
            ),
            (
                "nested session",
                Http,
                json!(vec![7; 33]),
                Some(("session_params", json!({"session_id": "s"}))),
                Some(true),
            ),
            (
                "invalid session",
                Http,
                json!(vec![7; 33]),
                Some(("session_id", json!(7))),
                None,
            ),
            (
                "flat session",
                Http,
                json!(vec![7; 33]),
                Some(("session_id", json!("s"))),
                Some(true),
            ),
            ("gRPC IDs", Grpc, json!([1, 2]), None, Some(true)),
            ("gRPC text", Grpc, json!("prompt"), None, None),
        ] {
            let mut body = json!({"model": "model", "prompt": prompt});
            if let Some((field, value)) = option {
                body[field] = value;
            }
            let request: CompletionRequest = serde_json::from_value(body).unwrap();
            let capture = HistoryCapture::capture(
                true,
                Some(pool),
                &request,
                Some("model"),
                || Arc::new(KvAwarePolicy::default()),
                Vec::new,
            );
            assert_eq!(capture.map(|c| c.request.direct_ids), direct, "{case}");
        }
    }

    fn completion_observer() -> HttpHistoryAttempt {
        HttpHistoryAttempt {
            attempt: None,
            history_pending: Some(HistoryOutput::Completion),
            load_pending: true,
            observer: CompletionOutputObserver::new(false),
        }
    }

    #[test]
    fn completion_crlf_limit_is_independent_of_chunk_boundaries() {
        let mut event = br#"data: {"choices":[{"text":"output"}]}"#.to_vec();
        event.resize(1024 * 1024 - 4, b' ');
        event.extend_from_slice(b"\r\n\r\n");
        let mut exact = completion_observer();
        assert_eq!(exact.observe(Some(b": ping\r\n\r")), (false, false));
        assert_eq!(
            exact.observe(Some(&[b"\n", event.as_slice()].concat())),
            (true, true),
            "exact after ping"
        );

        event.insert(6, b' ');
        let mut split = completion_observer();
        let (prefix, lf) = event.split_at(event.len() - 1);
        assert_eq!(
            completion_observer().observe(Some(&event)),
            (false, false),
            "oversized CRLF"
        );
        assert_eq!(
            split.observe(Some(prefix)),
            (false, false),
            "pending last CR"
        );
        assert_eq!(
            split.observe(Some(lf)),
            (false, false),
            "oversized split CRLF"
        );

        assert_eq!(split.observe(None), (false, false), "no revival on EOF");
        let mut load = CompletionOutputObserver::new(false);
        assert!(!load.observe(Some(prefix)));
        assert!(!load.observe(Some(b"")));
        assert!(load.observe(None));
        assert!(!load.observe(None));

        let mut bare = completion_observer();
        assert_eq!(bare.observe(Some(prefix)), (false, false));
        assert_eq!(
            bare.observe(Some(b":")),
            (true, true),
            "bare CR at the limit"
        );
    }

    #[test]
    fn completion_stream_load_and_history_end_independently() {
        const TEXT: &[u8] = b"data: {\"choices\":[{\"text\":\"generated\"}]}\n\n";
        for (case, first, second, expected) in [
            ("text", TEXT, TEXT, [(true, true), (false, false)]),
            (
                "JSON error before text",
                b"data: {\"type\":\"error\",\"message\":\"backend failed\",\"code\":\"server_error\"}\n\n".as_slice(),
                TEXT,
                [(false, false), (true, false)],
            ),
            (
                "SSE error before text",
                b"event: error\ndata: {\"choices\":[{\"text\":\"error\"}]}\n\n".as_slice(),
                TEXT,
                [(false, false), (true, false)],
            ),
            (
                "DONE before text",
                b"data: [DONE]\n\n".as_slice(),
                TEXT,
                [(false, false), (true, false)],
            ),
            (
                "null error before ordinary text",
                b"data: {\"error\":null,\"choices\":[{\"text\":\"generated\"}]}\n\n".as_slice(),
                TEXT,
                [(false, true), (true, false)],
            ),
            (
                "abort finish with text",
                b"data: {\"choices\":[{\"text\":\"abort\",\"finish_reason\":\"abort\"}]}\n\n"
                    .as_slice(),
                TEXT,
                [(true, false), (false, false)],
            ),
            (
                "error finish with text",
                b"data: {\"choices\":[{\"text\":\"error\",\"finish_reason\":\"error\"}]}\n\n"
                    .as_slice(),
                TEXT,
                [(true, false), (false, false)],
            ),
            (
                "SSE abort with text",
                b"event: abort\ndata: {\"choices\":[{\"text\":\"abort\"}]}\n\n".as_slice(),
                TEXT,
                [(true, false), (false, false)],
            ),
            (
                "error object with text",
                b"data: {\"object\":\"error\",\"choices\":[{\"text\":\"error\"}]}\n\n".as_slice(),
                TEXT,
                [(true, false), (false, false)],
            ),
        ] {
            let mut split = completion_observer();
            assert_eq!(split.observe(Some(first)), expected[0], "{case}: first chunk");
            assert_eq!(split.observe(Some(second)), expected[1], "{case}: second chunk");
            assert_eq!(split.observe(Some(TEXT)), (false, false), "{case}: no repeat");
            assert_eq!(
                completion_observer().observe(Some(&[first, second].concat())),
                (
                    expected[0].0 || expected[1].0,
                    expected[0].1 || expected[1].1
                ),
                "{case}: same chunk"
            );
        }
    }

    fn inspect(output: HistoryOutput, event: Option<&[u8]>, data: &[u8]) -> ControlFlow<bool> {
        let value = serde_json::from_slice::<Value>(data).ok();
        output.inspect(event, data, value.as_ref())
    }

    #[test]
    fn history_requires_route_specific_generated_text() {
        for (case, json, expected) in [
            (
                "final completion text",
                r#"{"error":null,"choices":[{"text":" ","finish_reason":"stop"}]}"#,
                [true, false, false],
            ),
            (
                "chat delta",
                r#"{"choices":[{"delta":{"content":"generated"}}]}"#,
                [false, true, false],
            ),
            (
                "chat message",
                r#"{"choices":[{"message":{"content":"generated"},"finish_reason":"length"}]}"#,
                [false, false, true],
            ),
            (
                "wrong types and empty text",
                r#"{"choices":[{"text":"","delta":{"content":42},"message":{"content":[]}}]}"#,
                [false; 3],
            ),
            (
                "role, reasoning, tools and prompt metadata",
                r#"{"choices":[{"prompt_token_ids":[1],"delta":{"role":"assistant","reasoning":"hidden","tool_calls":[{}]},"message":{"role":"assistant","reasoning_content":"hidden","tool_calls":[{}]}}]}"#,
                [false; 3],
            ),
            (
                "usage only",
                r#"{"choices":[],"usage":{"completion_tokens":1}}"#,
                [false; 3],
            ),
            (
                "incomplete JSON",
                r#"{"choices":[{"text":"partial"}"#,
                [false; 3],
            ),
            (
                "abort takes precedence over text in any choice",
                r#"{"choices":[{"text":"not output","delta":{"content":"not output"},"message":{"content":"not output"}},{"finish_reason":"abort"}]}"#,
                [false; 3],
            ),
            (
                "error object takes precedence over text",
                r#"{"object":"error","choices":[{"text":"not output","delta":{"content":"not output"},"message":{"content":"not output"}}]}"#,
                [false; 3],
            ),
            (
                "non-null error field takes precedence over text",
                r#"{"error":{},"choices":[{"text":"not output","delta":{"content":"not output"},"message":{"content":"not output"}}]}"#,
                [false; 3],
            ),
        ] {
            for ((output, mode), expected) in [
                (HistoryOutput::Completion, "completion"),
                (HistoryOutput::ChatDelta, "chat stream"),
                (HistoryOutput::ChatMessage, "chat body"),
            ]
            .into_iter()
            .zip(expected)
            {
                let observed = inspect(output, None, json.as_bytes());
                assert_eq!(
                    matches!(observed, ControlFlow::Break(true)),
                    expected,
                    "{case}: {mode}"
                );
            }
        }
    }

    #[test]
    fn history_predicate_marks_abort_error_and_done_terminal() {
        let output = HistoryOutput::Completion;
        for (event, data) in [
            (None, " \t[DONE] \t"),
            (
                Some(b"error".as_slice()),
                r#"{"choices":[{"text":"not output"}]}"#,
            ),
            (Some(b"abort".as_slice()), ""),
            (None, r#"{"error":{}}"#),
            (None, r#"{"object":"error"}"#),
            (
                None,
                r#"{"choices":[{"text":"not output","finish_reason":"abort"}]}"#,
            ),
            (
                None,
                r#"{"choices":[{"text":"not output","finish_reason":"error"}]}"#,
            ),
        ] {
            assert_eq!(
                inspect(output, event, data.as_bytes()),
                ControlFlow::Break(false),
                "{event:?}: {data}"
            );
        }
        // A normal finish belongs to one choice, not the entire response.
        for reason in ["stop", "length"] {
            let data =
                format!(r#"{{"choices":[{{"index":0,"text":"","finish_reason":"{reason}"}}]}}"#);
            assert_eq!(
                inspect(output, None, data.as_bytes()),
                ControlFlow::Continue(())
            );
        }
        assert_eq!(
            inspect(
                output,
                None,
                br#"{"choices":[{"index":1,"text":"generated"}]}"#
            ),
            ControlFlow::Break(true)
        );
    }
}
