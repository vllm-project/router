//! Bridge the caller's prepared inputs to a read-only placement decision.
//! Only admission can commit the recommendation. In particular, a failed
//! recommendation must not take a worker slot or update session affinity.
use super::*;
use crate::policies::{kv_aware_policy, QualifiedKvInput, WorkerTokenInputs};
use crate::program_core::binding::Recommendation;
use crate::program_scheduling::{ProgramBindingCandidate, SessionRankScorer};
use std::collections::{HashMap, HashSet};

pub(super) enum Inputs<'a> {
    Prepared(KvRequestTokens<'a>),
    Http(&'a dyn HttpPlacementInputs),
}

#[async_trait::async_trait]
pub(super) trait HttpPlacementInputs: Sync {
    async fn for_workers(&self, workers: &[Arc<dyn Worker>]) -> Option<Arc<WorkerTokenInputs>>;
}

#[derive(Default)]
pub(super) struct HttpInputCache(parking_lot::Mutex<Option<Arc<PreparedHttpInputs>>>);

struct PreparedHttpInputs {
    workers: HashMap<String, Arc<dyn Worker>>,
    render_images: bool,
    inputs: Arc<WorkerTokenInputs>,
}

impl HttpInputCache {
    pub(super) async fn get_or_prepare<F, Fut>(
        &self,
        workers: &[Arc<dyn Worker>],
        render_images: bool,
        prepare: F,
    ) -> Option<Arc<WorkerTokenInputs>>
    where
        F: FnOnce(Vec<Arc<dyn Worker>>) -> Fut,
        Fut: std::future::Future<Output = Option<WorkerTokenInputs>>,
    {
        // HTTP preparation depends on the worker registration and render mode.
        // DP ranks share the same origin, so a changed registration invalidates
        // the preparation for that origin.
        let cached = self
            .0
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
            return cached.map(|cached| cached.inputs.clone());
        }

        let refreshed: HashSet<_> = pending
            .iter()
            .map(|worker| worker.base_url().to_owned())
            .collect();
        let inputs = prepare(pending).await?;
        let inputs = if let Some(previous) = cached.as_ref() {
            let live: HashSet<_> = workers.iter().map(|worker| worker.base_url()).collect();
            let mut merged = (*previous.inputs).clone();
            // Remove old inputs even if the refreshed origin did not render.
            merged.retain_origins(|url| live.contains(url) && !refreshed.contains(url));
            merged.merge(inputs);
            Arc::new(merged)
        } else {
            Arc::new(inputs)
        };
        *self.0.lock() = Some(Arc::new(PreparedHttpInputs {
            workers: workers
                .iter()
                .map(|worker| (worker.url().to_owned(), worker.clone()))
                .collect(),
            render_images,
            inputs: inputs.clone(),
        }));
        Some(inputs)
    }
}

pub(super) struct TransparentInputs<'a> {
    pub router: &'a Router,
    pub headers: Option<&'a HeaderMap>,
    pub body: &'a serde_json::Value,
    pub path: &'a str,
    pub cache: HttpInputCache,
}

#[async_trait::async_trait]
impl HttpPlacementInputs for TransparentInputs<'_> {
    async fn for_workers(&self, workers: &[Arc<dyn Worker>]) -> Option<Arc<WorkerTokenInputs>> {
        self.cache
            .get_or_prepare(workers, true, |pending| async move {
                Some(
                    prepare_http_kv_inputs(
                        &self.router.client,
                        &self.router.worker_registry,
                        &pending,
                        self.headers,
                        self.body,
                        self.path,
                        self.router.api_key.as_deref(),
                        self.router.prefix_preparation_timeout,
                        true,
                    )
                    .await,
                )
            })
            .await
    }
}

pub(super) struct ProgramPlacement<'a> {
    pub router: &'a Router,
    pub model_pool: &'a ResolvedProgramModelPool,
    pub model: Option<&'a str>,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    pub skip_read: bool,
    pub inputs: Inputs<'a>,
}

#[async_trait::async_trait]
impl SessionRankScorer for ProgramPlacement<'_> {
    async fn recommend(
        &self,
        candidates: &[ProgramBindingCandidate],
    ) -> Result<Option<Recommendation>, ScheduleError> {
        let registry_model = self.model_pool.registry_model();
        let workers: Vec<_> = candidates
            .iter()
            .filter_map(|rank| self.router.program_worker(&rank.target_id, registry_model))
            .collect();
        if workers.is_empty() {
            return Err(ScheduleError::NoTargets);
        }
        let http_inputs;
        let tokens = match &self.inputs {
            Inputs::Prepared(tokens) => *tokens,
            Inputs::Http(cache) => {
                http_inputs = cache.for_workers(&workers).await;
                http_inputs
                    .as_deref()
                    .map(KvRequestTokens::PerWorker)
                    .unwrap_or(KvRequestTokens::Shared(None))
            }
        };
        let lora = self.lora_name.or_else(|| {
            if matches!(tokens, KvRequestTokens::PerWorker(_)) {
                inferred_lora_name(&workers, self.model?)
            } else {
                None
            }
        });
        let mask = self
            .router
            .kv_placement_eligibility(&workers, self.model, lora, self.skip_read);
        let input = QualifiedKvInput {
            tokens,
            eligibility: mask.as_deref(),
            cache_read_fallback: None,
        };
        let policy = self
            .router
            .kv_program_policy(self.model_pool.routing_model());
        let kv = kv_aware_policy(policy.as_ref()).ok_or(ScheduleError::NoTargets)?;
        let running = self
            .router
            .program_scheduler
            .as_ref()
            .ok_or(ScheduleError::NoTargets)?
            .running_requests(workers.iter().map(|worker| worker.url()));
        let index = kv.recommend_program(&workers, input, lora, self.cache_salt, &running);
        // An HTTP render can outlive its worker. Reusing a URL does not
        // make the replacement's tokenizer or KV evidence interchangeable.
        if workers
            .iter()
            .any(|worker| !worker.is_available() || !self.router.worker_registry.is_current(worker))
        {
            return Ok(None);
        }
        let worker = workers[index.ok_or(ScheduleError::NoTargets)?].clone();
        let registry = self.router.worker_registry.clone();
        Ok(Some(Recommendation::external(
            worker.url().to_owned(),
            move || registry.is_current(&worker),
        )))
    }
}
