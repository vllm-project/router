//! Inputs shared across attempts of one typed request. Each retry still
//! resolves the live policy, target and exclusions after admission.
use super::{placement::Destination, Router};
use crate::backend::preprocess::{
    chat_render_endpoints_missing, http_cache_read_fallback, prepare_completion_direct_inputs,
    prepare_http_kv_inputs,
};
use crate::core::Worker;
use crate::kv_index::discovery::inferred_lora_name;
use crate::metrics::RouterMetrics;
use crate::policies::{
    cache_aware_policy, kv_aware_ops,
    regular::{LegacyText, RegularRequest, SelectedWorker},
    CompletionHistoryRequest, KvRequestTokens, LoadBalancingPolicy, ToolChatPrefix,
    WorkerTokenInputs,
};
use crate::protocols::spec::{GenerationRequest, GrpcRequestRef};
use crate::request_identity::{resolve_affinity_identity, StableIdentity};
use crate::routers::http::completion_route::CompletionRoute;
use crate::session_affinity::SessionAffinity;
use axum::http::HeaderMap;
use parking_lot::Mutex;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};
use tracing::debug;

pub(super) struct TypedPlacement<'a, T> {
    router: &'a Router,
    request: &'a T,
    headers: Option<&'a HeaderMap>,
    route: &'a str,
    model_id: Option<&'a str>,
    grpc_tokens: Option<&'a [u32]>,
    cache_tokens: Option<&'a [u32]>,
    completion: Option<&'a CompletionRoute>,
    identity: OnceLock<Option<StableIdentity>>,
    cache_read_fallback: OnceLock<Option<&'static str>>,
    routing_text: OnceLock<String>,
    cache_key: OnceLock<String>,
    tool_chat_fallback: OnceLock<Option<ConfirmedToolChat>>,
    http_inputs: Mutex<Option<Arc<PreparedHttpInputs>>>,
    full_queues: Mutex<Vec<Arc<dyn Worker>>>,
}

struct PreparedHttpInputs {
    workers: HashMap<String, Arc<dyn Worker>>,
    render_images: bool,
    inputs: Option<Arc<WorkerTokenInputs>>,
}

struct ConfirmedToolChat {
    key: Arc<str>,
    workers: Mutex<HashMap<String, Arc<dyn Worker>>>,
}

impl<'a, T: GenerationRequest + serde::Serialize> TypedPlacement<'a, T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        router: &'a Router,
        request: &'a T,
        headers: Option<&'a HeaderMap>,
        route: &'a str,
        model_id: Option<&'a str>,
        grpc_tokens: Option<&'a [u32]>,
        cache_tokens: Option<&'a [u32]>,
        completion: Option<&'a CompletionRoute>,
    ) -> Self {
        Self {
            router,
            request,
            headers,
            route,
            model_id,
            grpc_tokens,
            cache_tokens,
            completion,
            identity: OnceLock::new(),
            cache_read_fallback: OnceLock::new(),
            routing_text: OnceLock::new(),
            cache_key: OnceLock::new(),
            tool_chat_fallback: OnceLock::new(),
            http_inputs: Mutex::new(None),
            full_queues: Mutex::default(),
        }
    }

    /// The worker refused this request because its queue is full. Its circuit
    /// stays closed, so a policy that maps the request to one worker would
    /// retry it there.
    pub(super) fn avoid_full_queue(&self, worker: Arc<dyn Worker>) {
        self.full_queues.lock().push(worker);
    }

    /// Another worker is broken. A full one may have room again, so it is the
    /// better choice for the next attempt.
    pub(super) fn allow_full_queues(&self) {
        self.full_queues.lock().clear();
    }

    /// Workers for a policy without its own retry exclusion. vLLM has one limit
    /// for all data-parallel ranks of a server, so look for another server first.
    /// SGLang has one per rank, so then look for another rank. Once every worker
    /// has refused the request, start again with all of them.
    fn without_full_queues(&self, workers: &[Arc<dyn Worker>]) -> Option<Vec<Arc<dyn Worker>>> {
        let mut full = self.full_queues.lock();
        if full.is_empty() {
            return None;
        }
        let without = |same: fn(&dyn Worker, &dyn Worker) -> bool| {
            let rest: Vec<_> = workers
                .iter()
                .filter(|worker| !full.iter().any(|full| same(full.as_ref(), worker.as_ref())))
                .cloned()
                .collect();
            (!rest.is_empty()).then_some(rest)
        };
        let rest = without(|a, b| a.base_url() == b.base_url())
            .or_else(|| without(|a, b| a.url() == b.url()));
        if rest.is_none() {
            full.clear();
        }
        rest
    }

    fn cache_read_fallback(&self) -> Option<&'static str> {
        *self.cache_read_fallback.get_or_init(|| {
            let fallback = match self.completion {
                Some(completion) => completion.cache_read_fallback,
                None => serde_json::to_value(self.request)
                    .map(|body| http_cache_read_fallback(&body))
                    .unwrap_or(Some("unsupported_cache_read")),
            };
            if let Some(reason) = fallback {
                RouterMetrics::record_kv_placement_lookup(reason);
            }
            fallback
        })
    }

    /// Legacy text is unused for forced targets, native pins and KV policies.
    fn legacy_text(&self, policy: &dyn LoadBalancingPolicy) -> Option<&str> {
        if policy.needs_cache_routing_key() {
            return Some(
                self.cache_key
                    .get_or_init(|| self.request.extract_cache_routing_key()),
            );
        }
        if !policy.needs_request_text() {
            return None;
        }
        Some(self.routing_text.get_or_init(|| {
            if self.grpc_tokens.is_some() && self.route == "/v1/completions" {
                if let Some(GrpcRequestRef::Completion(completion)) = self.request.grpc_request() {
                    return completion.extract_text_for_grpc_routing();
                }
            }
            self.request.extract_text_for_routing()
        }))
    }

    fn confirm_tool_chat_fallback(
        &self,
        workers: &[Arc<dyn Worker>],
    ) -> Option<&ConfirmedToolChat> {
        let Some(GrpcRequestRef::Chat(chat)) = self.request.grpc_request() else {
            return None;
        };
        if self.route != "/v1/chat/completions"
            || chat.tools.as_ref().is_none_or(Vec::is_empty)
            || !chat_render_endpoints_missing(
                &self.router.worker_registry,
                workers,
                self.headers,
                self.router.api_key.as_deref(),
            )
        {
            return None;
        }
        let confirmed = self
            .tool_chat_fallback
            .get_or_init(|| {
                Some(ConfirmedToolChat {
                    key: Arc::from(chat.tool_chat_fallback_key()?),
                    workers: Mutex::default(),
                })
            })
            .as_ref()?;
        confirmed.workers.lock().extend(
            workers
                .iter()
                .map(|worker| (worker.url().to_owned(), worker.clone())),
        );
        Some(confirmed)
    }

    async fn http_tokens(
        &self,
        workers: &[Arc<dyn Worker>],
        render_images: bool,
        skip_rpc: bool,
    ) -> Option<Arc<WorkerTokenInputs>> {
        // HTTP preparation depends on the worker registration and render mode.
        // DP ranks share the same origin, so a changed registration invalidates
        // the preparation for that origin.
        let cached = self
            .http_inputs
            .lock()
            .clone()
            .filter(|cached| cached.render_images == render_images);
        let pending: Vec<_> = workers
            .iter()
            .filter(|worker| {
                !cached
                    .as_ref()
                    .and_then(|cached| cached.workers.get(worker.url()))
                    .is_some_and(|prepared| Arc::ptr_eq(prepared, worker))
            })
            .cloned()
            .collect();
        if pending.is_empty() {
            return cached.and_then(|cached| cached.inputs.clone());
        }

        let inputs = if skip_rpc {
            // An affinity hit can skip a render. Keep a direct token plan if
            // available, but leave the retry free to render otherwise.
            let Some(GrpcRequestRef::Completion(request)) = self.request.grpc_request() else {
                return None;
            };
            if self.route != "/v1/completions" || !request.prompt.is_token_based() {
                return None;
            }
            Some(prepare_completion_direct_inputs(request, &pending)?)
        } else if let Ok(body) = serde_json::to_value(self.request) {
            Some(
                prepare_http_kv_inputs(
                    &self.router.client,
                    &self.router.worker_registry,
                    &pending,
                    self.headers,
                    &body,
                    self.route,
                    self.router.api_key.as_deref(),
                    self.router.prefix_preparation_timeout,
                    render_images,
                )
                .await,
            )
        } else {
            None
        };
        let inputs = inputs.map(|fresh| {
            let Some(previous) = cached.as_ref().and_then(|cached| cached.inputs.as_deref()) else {
                return Arc::new(fresh);
            };
            let live: HashSet<_> = workers.iter().map(|worker| worker.base_url()).collect();
            let refreshed: HashSet<_> = pending.iter().map(|worker| worker.base_url()).collect();
            let mut inputs = previous.clone();
            // Remove old inputs even if the refreshed origin did not render.
            inputs.retain_origins(|url| live.contains(url) && !refreshed.contains(url));
            inputs.merge(fresh);
            Arc::new(inputs)
        });
        *self.http_inputs.lock() = Some(Arc::new(PreparedHttpInputs {
            workers: workers
                .iter()
                .map(|worker| (worker.url().to_owned(), worker.clone()))
                .collect(),
            render_images,
            inputs: inputs.clone(),
        }));
        inputs
    }

    pub(super) async fn select(
        &self,
        policy: &dyn LoadBalancingPolicy,
        pin: Option<&SessionAffinity>,
        target: Option<(&str, Option<&str>)>,
        excluded: &[String],
        attempt: u32,
        history: Option<&CompletionHistoryRequest>,
    ) -> Option<(SelectedWorker, Option<ToolChatPrefix>)> {
        let workers = self.router.available_workers(self.model_id);
        let kv = kv_aware_ops(policy);
        let keys = self.router.placement_keys(
            policy,
            pin.is_some(),
            || {
                self.identity
                    .get_or_init(|| {
                        resolve_affinity_identity(self.headers, self.request.affinity_identity())
                            .ok()
                            .flatten()
                    })
                    .clone()
            },
            self.model_id,
            self.model_id.or_else(|| self.request.get_model()),
        );
        let cache_read_fallback = kv.and_then(|_| self.cache_read_fallback());
        let (declared_lora, cache_salt) = self.request.cache_identity();
        let lora_name = declared_lora.or_else(|| {
            if self.grpc_tokens.is_some() || kv.is_none() {
                return None;
            }
            inferred_lora_name(&workers, self.request.get_model()?)
        });
        let http_inputs;
        let grpc_tokens = if policy.needs_cache_routing_key() {
            self.cache_tokens.or(self.grpc_tokens)
        } else {
            self.grpc_tokens
        };
        let tokens = if let Some(ids) = grpc_tokens {
            // Only gRPC already owns the token IDs it sends. HTTP exact-token
            // facts are for admission and do not replace worker preparation.
            if kv.is_some() {
                RouterMetrics::record_kv_routing_input("grpc", "prepared");
            }
            KvRequestTokens::Shared(Some(ids))
        } else if kv.is_some() || policy.needs_cache_routing_key() {
            let skip_rpc = excluded.is_empty()
                && keys.kv.as_ref().is_some_and(|key| {
                    kv.is_some_and(|ops| ops.has_affinity(&workers, lora_name, cache_salt, key))
                });
            http_inputs = self.http_tokens(&workers, kv.is_some(), skip_rpc).await;
            http_inputs
                .as_deref()
                .map(KvRequestTokens::PerWorker)
                .unwrap_or(KvRequestTokens::Shared(None))
        } else {
            KvRequestTokens::Shared(None)
        };
        let rest = (kv.is_none() && pin.is_none())
            .then(|| self.without_full_queues(&workers))
            .flatten();
        let destination = match target {
            Some((target, expected_model)) => Destination::Program {
                target,
                expected_model,
            },
            None => Destination::Native {
                workers: rest.as_deref().unwrap_or(&workers),
                excluded,
                pin,
                session: keys.session.as_deref(),
            },
        };
        let mut tool_chat = None;
        let selection = self.router.place(
            RegularRequest {
                policy,
                model_id: self.model_id,
                tokens,
                lora_name,
                cache_salt,
                affinity_key: keys.kv.as_ref(),
                cache_read_fallback,
                history: history.filter(|_| cache_read_fallback.is_none()),
            },
            destination,
            self.request.get_model(),
            self.headers,
            self.request.session_affinity_key(),
            |text| match text {
                LegacyText::ToolChatFallback => {
                    if let Some(confirmed) = self.confirm_tool_chat_fallback(&workers) {
                        tool_chat = Some(confirmed);
                        return (attempt == 0).then_some(Cow::Borrowed(confirmed.key.as_ref()));
                    }
                    if attempt != 0 {
                        // An availability change invalidates the shared render
                        // cache. The original proof can still credit a retry
                        // served by one of those exact worker registrations.
                        tool_chat = self.tool_chat_fallback.get().and_then(Option::as_ref);
                    }
                    None
                }
                _ => self.legacy_text(policy).map(Cow::Borrowed),
            },
        )?;
        let tool_chat_prefix = tool_chat.and_then(|confirmed| {
            let is_confirmed = confirmed
                .workers
                .lock()
                .get(selection.worker.url())
                .is_some_and(|worker| Arc::ptr_eq(worker, &selection.worker));
            if !is_confirmed {
                return None;
            }
            cache_aware_policy(policy)?.tool_chat_prefix(
                &workers,
                confirmed.key.clone(),
                self.model_id,
            )
        });
        if let Some((receipt, _, _)) = &selection.kv_receipt {
            let input_tokens = match tokens {
                KvRequestTokens::Shared(ids) => ids.map(<[u32]>::len),
                KvRequestTokens::PerWorker(_) => None,
            };
            debug!(
                attempt, worker_url = selection.worker.url(),
                target = %receipt.decision.target.instance_id, rank = receipt.decision.target.dp_rank,
                new_prefill_tokens = receipt.new_prefill_tokens, input_known = input_tokens.is_some(),
                input_tokens, "KV request selected"
            );
        }
        Some((selection, tool_chat_prefix))
    }
}
