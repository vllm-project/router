//! Inputs shared across attempts of one typed request. Each retry still
//! resolves the live policy, target and exclusions after admission.
use super::{
    placement::{Destination, PlacementKeys},
    Router,
};
use crate::backend::preprocess::{
    http_cache_read_fallback, prepare_completion_direct_inputs, prepare_http_kv_inputs,
};
use crate::core::Worker;
use crate::kv_index::discovery::inferred_lora_name;
use crate::metrics::RouterMetrics;
use crate::policies::{
    kv_aware_ops,
    regular::{RegularRequest, SelectedWorker},
    KvRequestTokens, LoadBalancingPolicy, WorkerTokenInputs,
};
use crate::protocols::spec::{GenerationRequest, GrpcRequestRef};
use crate::routers::http::completion_route::CompletionRoute;
use crate::session_affinity::SessionAffinity;
use axum::http::HeaderMap;
use std::{
    borrow::Cow,
    sync::{Arc, OnceLock},
};
use tokio::sync::OnceCell;
use tracing::debug;

pub(super) struct TypedPlacement<'a, T> {
    router: &'a Router,
    request: &'a T,
    headers: Option<&'a HeaderMap>,
    route: &'a str,
    model_id: Option<&'a str>,
    grpc_tokens: Option<&'a [u32]>,
    keys: PlacementKeys,
    cache_read_fallback: Option<&'static str>,
    routing_text: OnceLock<String>,
    cache_key: OnceLock<String>,
    http_inputs: OnceCell<Option<WorkerTokenInputs>>,
}

impl<'a, T: GenerationRequest + serde::Serialize> TypedPlacement<'a, T> {
    pub(super) fn new(
        router: &'a Router,
        request: &'a T,
        headers: Option<&'a HeaderMap>,
        route: &'a str,
        model_id: Option<&'a str>,
        grpc_tokens: Option<&'a [u32]>,
        completion: Option<&CompletionRoute>,
    ) -> Self {
        let policy = router.policy_for_model(model_id);
        let fallback = kv_aware_ops(policy.as_ref()).and_then(|_| match completion {
            Some(completion) => completion.cache_read_fallback,
            None => serde_json::to_value(request)
                .map(|body| http_cache_read_fallback(&body))
                .unwrap_or(Some("unsupported_cache_read")),
        });
        if let Some(reason) = fallback {
            RouterMetrics::record_kv_placement_lookup(reason);
        }
        let keys = router.placement_keys(
            policy.as_ref(),
            router.session_pin(policy.as_ref()).is_some(),
            headers,
            || request.affinity_identity(),
            model_id,
            model_id.or_else(|| request.get_model()),
        );
        Self {
            router,
            request,
            headers,
            route,
            model_id,
            grpc_tokens,
            keys,
            cache_read_fallback: fallback,
            routing_text: OnceLock::new(),
            cache_key: OnceLock::new(),
            http_inputs: OnceCell::new(),
        }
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

    async fn tokens(
        &self,
        policy: &dyn LoadBalancingPolicy,
        workers: &[Arc<dyn Worker>],
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        excluded: &[String],
    ) -> KvRequestTokens<'_> {
        let kv = kv_aware_ops(policy);
        // HTTP exact-text facts are for admission only. The gRPC wire input
        // is already tokenized, while HTTP must use the Engine's tokenizer.
        if let Some(ids) = self.grpc_tokens {
            if kv.is_some() {
                RouterMetrics::record_kv_routing_input("grpc", "prepared");
            }
            return KvRequestTokens::Shared(Some(ids));
        }
        if kv.is_none() && !policy.needs_cache_routing_key() {
            return KvRequestTokens::Shared(None);
        }
        // A valid affinity binding can skip the RPC. Do not cache an absent
        // input here: a retry excluding this worker might still need a render.
        let skip_rpc = excluded.is_empty()
            && self.keys.kv.as_ref().is_some_and(|key| {
                kv.is_some_and(|ops| ops.has_affinity(workers, lora_name, cache_salt, key))
            });
        let inputs = if skip_rpc {
            if self.http_inputs.get().is_none() && self.route == "/v1/completions" {
                if let Some(GrpcRequestRef::Completion(request)) = self.request.grpc_request() {
                    if request.prompt.is_token_based() {
                        if let Some(direct) = prepare_completion_direct_inputs(request, workers) {
                            self.http_inputs
                                .get_or_init(|| async { Some(direct) })
                                .await;
                        }
                    }
                }
            }
            self.http_inputs.get().and_then(Option::as_ref)
        } else {
            self.http_inputs
                .get_or_init(|| async {
                    let body = serde_json::to_value(self.request).ok()?;
                    Some(
                        prepare_http_kv_inputs(
                            &self.router.client,
                            workers,
                            self.headers,
                            &body,
                            self.route,
                            self.router.api_key.as_deref(),
                            self.router.prefix_preparation_timeout,
                            kv.is_some(),
                        )
                        .await,
                    )
                })
                .await
                .as_ref()
        };
        inputs
            .map(KvRequestTokens::PerWorker)
            .unwrap_or(KvRequestTokens::Shared(None))
    }

    pub(super) async fn select(
        &self,
        policy: &dyn LoadBalancingPolicy,
        pin: Option<&SessionAffinity>,
        target: Option<&str>,
        excluded: &[String],
        attempt: u32,
    ) -> Option<SelectedWorker> {
        let workers = self.router.available_workers(self.model_id);
        let (declared_lora, cache_salt) = self.request.cache_identity();
        let lora_name = declared_lora.or_else(|| {
            if self.grpc_tokens.is_some() || kv_aware_ops(policy).is_none() {
                return None;
            }
            inferred_lora_name(&workers, self.request.get_model()?)
        });
        let tokens = self
            .tokens(policy, &workers, lora_name, cache_salt, excluded)
            .await;
        let destination = match target {
            Some(target) => Destination::Program {
                target,
                expected_model: self.model_id,
            },
            None => Destination::Native {
                workers: &workers,
                excluded,
                pin,
                session: self.keys.session.as_deref(),
            },
        };
        let selection = self.router.place(
            RegularRequest {
                policy,
                model_id: self.model_id,
                tokens,
                lora_name,
                cache_salt,
                affinity_key: self.keys.kv.as_ref(),
                cache_read_fallback: self.cache_read_fallback,
            },
            destination,
            self.request.get_model(),
            self.headers,
            self.request.session_affinity_key(),
            // Typed requests use the same prepared text on both selection paths.
            |_| self.legacy_text(policy).map(Cow::Borrowed),
        )?;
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
        Some(selection)
    }
}
