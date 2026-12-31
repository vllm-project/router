//! Adapt a prepared request and live registry to the regular policy.
//! A Program target is authoritative. Its only policy operation is the KV
//! observation on that one worker. It must never fall through to native routing.
use super::{Router, UNLABELED_WORKER_MODEL_ID};
use crate::core::{Worker, WorkerRegistry, WorkerType};
use crate::policies::{
    kv_aware_ops,
    regular::{LegacyText, RegularRequest, SelectedWorker},
    AffinityKey, LoadBalancingPolicy,
};
use crate::program_core::binding::ProgramTargetEligibility;
use crate::request_identity::StableIdentity;
use crate::session_affinity::{pin_key_from_identity, SessionAffinity};
use axum::http::HeaderMap;
use std::{borrow::Cow, sync::Arc};

#[derive(Debug)]
pub(super) struct RegularEligibility {
    pub registry: Arc<WorkerRegistry>,
    pub model: Option<String>,
}

impl ProgramTargetEligibility for RegularEligibility {
    fn allows(&self, target: &str) -> bool {
        self.registry.get_by_url(target).is_some_and(|worker| {
            Router::eligible_program_worker(worker.as_ref(), self.model.as_deref())
        })
    }
}

pub(super) struct PlacementKeys {
    pub kv: Option<AffinityKey>,
    pub session: Option<String>,
}

pub(super) enum Destination<'a> {
    Program {
        target: &'a str,
        expected_model: Option<&'a str>,
    },
    Native {
        workers: &'a [Arc<dyn Worker>],
        excluded: &'a [String],
        pin: Option<&'a SessionAffinity>,
        session: Option<&'a str>,
    },
}

impl Router {
    /// Convert axum HeaderMap to policy RequestHeaders (HashMap<String, String>)
    pub(super) fn headers_to_request_headers(
        headers: Option<&HeaderMap>,
    ) -> Option<crate::policies::RequestHeaders> {
        headers.map(|h| {
            h.iter()
                .filter_map(|(name, value)| {
                    value
                        .to_str()
                        .ok()
                        .map(|v| (name.as_str().to_lowercase(), v.to_string()))
                })
                .collect()
        })
    }

    /// Add a body level session key (for example Anthropic
    /// `metadata.user_id`) to the policy view of the headers, only when no
    /// session header is present. Headers always win, and nothing is added
    /// to the headers forwarded to the worker.
    fn apply_session_key(
        request_headers: Option<crate::policies::RequestHeaders>,
        session_key: Option<&str>,
    ) -> Option<crate::policies::RequestHeaders> {
        let Some(key) = session_key else {
            return request_headers;
        };
        let mut map = request_headers.unwrap_or_default();
        if crate::routing_key::extract_hash_key_from_headers(&map).is_none() {
            map.insert("x-user-id".to_string(), key.to_string());
        }
        Some(map)
    }

    pub(super) fn policy_for_model(&self, model_id: Option<&str>) -> Arc<dyn LoadBalancingPolicy> {
        match model_id {
            Some(model) => self.policy_registry.get_policy_or_default(model),
            None => self.policy_registry.get_default_policy(),
        }
    }

    pub(super) fn kv_program_policy(&self, model_id: Option<&str>) -> Arc<dyn LoadBalancingPolicy> {
        let policy = self.policy_for_model(model_id);
        if kv_aware_ops(policy.as_ref()).is_some() {
            policy
        } else {
            // Model hints can override native routing. Membership also registers
            // each rank with the default KV policy used by Program binding.
            self.policy_registry.get_default_policy()
        }
    }

    /// Recheck the resolved registry pool before sending a prompt. Worker URLs
    /// may be reused by another model while a Program waits for capacity.
    pub(super) fn program_worker(
        &self,
        target: &str,
        registry_model: Option<&str>,
    ) -> Option<Arc<dyn Worker>> {
        self.worker_registry
            .get_by_url(target)
            .filter(|worker| Self::eligible_program_worker(worker.as_ref(), registry_model))
    }

    fn eligible_program_worker(worker: &dyn Worker, registry_model: Option<&str>) -> bool {
        worker.worker_type() == WorkerType::Regular
            && worker.is_available()
            && registry_model.is_none_or(|model| worker.model_id() == model)
    }

    pub(super) fn available_workers(&self, model_id: Option<&str>) -> Vec<Arc<dyn Worker>> {
        let workers = match model_id {
            Some(model) => self.worker_registry.get_by_model_fast(model),
            None => self.worker_registry.get_all(),
        };
        workers
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect()
    }

    pub(super) fn kv_placement_eligibility(
        &self,
        workers: &[Arc<dyn Worker>],
        model: Option<&str>,
        lora_name: Option<&str>,
        skip_read: bool,
    ) -> Option<Vec<bool>> {
        if skip_read {
            return Some(vec![false; workers.len()]);
        }
        let supervisor = self.kv_index_supervisor.as_ref()?;
        let model = model?;
        if lora_name.is_some()
            || workers
                .first()
                .is_none_or(|worker| crate::backend::is_grpc_url(worker.base_url()))
        {
            return None;
        }
        supervisor.cache_eligible_workers(workers, model)
    }

    pub(super) fn session_pin(
        &self,
        policy: &dyn LoadBalancingPolicy,
    ) -> Option<Arc<SessionAffinity>> {
        let pin = self.policy_registry.session_affinity();
        pin.for_policy(policy.name()).is_some().then_some(pin)
    }

    /// Only parse the identity when needed. Native pins use the registered
    /// model pool, while KV affinity preserves an explicitly named alias.
    pub(super) fn placement_keys(
        &self,
        policy: &dyn LoadBalancingPolicy,
        use_pin: bool,
        identity: impl FnOnce() -> Option<StableIdentity>,
        routing_model: Option<&str>,
        affinity_model: Option<&str>,
    ) -> PlacementKeys {
        let use_kv =
            self.kv_aware_session_affinity_ttl_secs.is_some() && kv_aware_ops(policy).is_some();
        let identity = (use_kv || use_pin).then(identity).flatten();
        let session = identity
            .as_ref()
            .filter(|_| use_pin)
            .map(|id| pin_key_from_identity(id, routing_model));
        let kv = identity
            .filter(|_| use_kv)
            .map(|id| AffinityKey::from_identity(id, affinity_model.unwrap_or("default")));
        PlacementKeys { kv, session }
    }

    pub(super) fn place<'a>(
        &self,
        request: RegularRequest<'_>,
        destination: Destination<'_>,
        declared_model: Option<&str>,
        headers: Option<&HeaderMap>,
        body_session_key: Option<&str>,
        legacy_text: impl FnOnce(LegacyText) -> Option<Cow<'a, str>>,
    ) -> Option<SelectedWorker> {
        let eligibility = |workers: &[Arc<dyn Worker>]| {
            kv_aware_ops(request.policy)?;
            self.kv_placement_eligibility(
                workers,
                declared_model,
                request.lora_name,
                request.cache_read_fallback.is_some(),
            )
        };
        match destination {
            Destination::Program {
                target,
                expected_model,
            } => {
                // A tokenization RPC can outlive a worker. Check the current
                // registration and its availability immediately before dispatch.
                // A Program stays on its target: while that worker's half-open
                // probe is in flight, refuse before reserving anything.
                let worker = self.worker_registry.get_by_url(target)?;
                if !worker.can_accept_new_request() {
                    return None;
                }
                if self
                    .program_scheduler
                    .as_ref()
                    .is_some_and(|s| s.uses_kv_aware_binding())
                {
                    if !Self::eligible_program_worker(worker.as_ref(), expected_model)
                        || !crate::backend::is_grpc_url(worker.url())
                    {
                        return None;
                    }
                } else if expected_model.is_some_and(|model| {
                    worker.model_id() != model && worker.model_id() != UNLABELED_WORKER_MODEL_ID
                }) {
                    return None;
                }
                let mask = eligibility(std::slice::from_ref(&worker));
                Some(request.bound(worker, mask.as_deref()))
            }
            Destination::Native {
                workers,
                excluded,
                pin,
                session,
            } => request.select(
                workers,
                eligibility(workers).as_deref(),
                excluded,
                pin,
                session,
                |text| {
                    let policy_headers = (text != LegacyText::ToolChatFallback)
                        .then(|| {
                            Self::apply_session_key(
                                Self::headers_to_request_headers(headers),
                                body_session_key,
                            )
                        })
                        .flatten();
                    (legacy_text(text), policy_headers)
                },
            ),
        }
    }
}
