//! Request and output milestones for Regular completion prefix history.

use std::{ops::ControlFlow, sync::Arc};

use http::{header::CONTENT_ENCODING, HeaderMap, StatusCode};

use super::completion_output::{
    inspect_output, observe_body_with, CompletionOutputObserver, OutputRoute,
};
use crate::{
    backend::{
        preprocess::{completion_cache_read_fallback, completion_ids_need_render},
        WorkerPoolKind,
    },
    core::{Worker, WorkerRegistry},
    policies::{CompletionHistoryRequest, HistoryObservation, HistoryPlugin, LoadBalancingPolicy},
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

impl HistoryPlugin {
    pub(super) fn for_router(
        config: &crate::config::RouterConfig,
        pool: Option<WorkerPoolKind>,
    ) -> Option<Self> {
        if !config.kv_aware_completion_history || config.regular_history_support().is_err() {
            return None;
        }
        if config.epd.is_some() {
            tracing::info!("E+PD routes all Chat requests transparently. Prefix history is available only for eligible Completions.");
        }
        match pool {
            Some(_) => tracing::info!(
                "Completion history enabled for eligible Regular requests. Every feasible worker needs a registered KV event source"
            ),
            None => tracing::info!("Completion history pending until a worker pool is resolved"),
        }
        Some(Self)
    }

    // Freeze the registrations before the first input-preparation await.
    pub(super) fn capture(
        self,
        pool: Option<WorkerPoolKind>,
        request: &impl GenerationRequest,
        model_id: Option<&str>,
        policy: impl FnOnce() -> Arc<dyn LoadBalancingPolicy>,
        workers: impl FnOnce() -> Vec<Arc<dyn Worker>>,
    ) -> Option<HistoryCapture> {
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
        let mut request = self.capture_request(policy.as_ref(), workers, model)?;
        request.direct_ids = direct_ids;
        Some(HistoryCapture { request, echo })
    }
}

impl HistoryCapture {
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
            ("/v1/completions", _) => OutputRoute::Completion,
            ("/v1/chat/completions", true) => OutputRoute::ChatDelta,
            ("/v1/chat/completions", false) => OutputRoute::ChatMessage,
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
    history_pending: Option<OutputRoute>,
    load_pending: bool,
    observer: CompletionOutputObserver,
}

impl HttpHistoryAttempt {
    pub(super) fn observe(&mut self, chunk: Option<&[u8]>) -> (bool, bool) {
        let mut load_ready = false;
        let mut history_ready = false;
        self.observer.observe_with(chunk, |event, data| {
            let (load, output) = inspect_output(event, data, self.history_pending);
            if self.load_pending && load {
                self.load_pending = false;
                load_ready = true;
            }
            if let (Some(_), ControlFlow::Break(observed)) = (self.history_pending, output) {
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
        self.history_pending.is_some_and(|route| {
            observe_body_with(body, |event, data| {
                inspect_output(event, data, Some(route)).1
            })
        })
    }

    pub(super) fn commit(&mut self) {
        if let Some(attempt) = self.attempt.take() {
            attempt.commit();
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
        let ids = json!(vec![7; 33]);
        for (pool, prompt, mut body, direct) in [
            (Http, json!("prompt"), json!({}), Some(false)),
            (Http, ids.clone(), json!({}), Some(true)),
            (
                Http,
                ids.clone(),
                json!({"truncate_prompt_tokens": 1}),
                Some(false),
            ),
            (Http, ids.clone(), json!({"suffix": "tail"}), Some(false)),
            (
                Http,
                ids.clone(),
                json!({"session_params": {"session_id": "s"}}),
                Some(true),
            ),
            (Http, ids.clone(), json!({"session_id": 7}), None),
            (Http, ids.clone(), json!({"session_id": "s"}), Some(true)),
            (Grpc, ids, json!({}), Some(true)),
            (Grpc, json!("prompt"), json!({}), None),
        ] {
            body["model"] = json!("model");
            body["prompt"] = prompt;
            let request: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
            let capture = HistoryPlugin.capture(
                Some(pool),
                &request,
                Some("model"),
                || Arc::new(KvAwarePolicy::default()),
                Vec::new,
            );
            assert_eq!(
                capture.map(|c| c.request.direct_ids),
                direct,
                "{pool:?} {body}"
            );
        }
    }

    fn completion_observer() -> HttpHistoryAttempt {
        HttpHistoryAttempt {
            attempt: None,
            history_pending: Some(OutputRoute::Completion),
            load_pending: true,
            observer: CompletionOutputObserver::new(false),
        }
    }

    #[test]
    fn completion_stream_load_and_history_end_independently() {
        const TEXT: &str = r#"{"choices":[{"text":"ok"}]}"#;
        let second = format!("data: {TEXT}\n\n");
        let neither = (false, false);
        let load = (true, false);
        let history = (false, true);
        let both = (true, true);
        for (event, data, first_ready, second_ready) in [
            ("", TEXT, both, neither),
            (
                "",
                r#"{"choices":[{"finish_reason":"stop"}]}"#,
                neither,
                both,
            ),
            ("", r#"{"type":"error"}"#, neither, load),
            ("error", TEXT, neither, load),
            ("abort", "", neither, load),
            ("", " \t[DONE] \t", neither, load),
            (
                "",
                r#"{"error":null,"choices":[{"text":"ok"}]}"#,
                history,
                load,
            ),
            (
                "",
                r#"{"choices":[{"text":"x","finish_reason":"abort"}]}"#,
                load,
                neither,
            ),
            (
                "",
                r#"{"choices":[{"text":"x","finish_reason":"error"}]}"#,
                load,
                neither,
            ),
            ("abort", TEXT, load, neither),
            (
                "",
                r#"{"object":"error","choices":[{"text":"x"}]}"#,
                load,
                neither,
            ),
        ] {
            let first = format!("event: {event}\ndata: {data}\n\n");
            let mut split = completion_observer();
            assert_eq!(
                split.observe(Some(first.as_bytes())),
                first_ready,
                "{first}"
            );
            assert_eq!(
                split.observe(Some(second.as_bytes())),
                second_ready,
                "{first}"
            );
            assert_eq!(split.observe(Some(second.as_bytes())), neither, "{first}");
            let combined = format!("{first}{second}");
            assert_eq!(
                completion_observer().observe(Some(combined.as_bytes())),
                (
                    first_ready.0 || second_ready.0,
                    first_ready.1 || second_ready.1
                ),
                "{first}"
            );
        }
    }
}
