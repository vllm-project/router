//! Serialize worker publication and removal, never network I/O. Discovery
//! belongs to the worker registry and operates independently of history.
use super::{dp_utils, Router};
use crate::core::{BasicWorker, Worker, WorkerRegistry, WorkerType};
use crate::kv_index::provider::conductor::ExternalRegistrations;
use crate::kv_index::{discovery::WorkerRegistration, KvIndexSupervisor, WorkerKvInfo};
use crate::policies::{
    kv_aware_ops, register_kv_target_for_policy, HistoryPlugin, LoadBalancingPolicy, PolicyRegistry,
};
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use tracing::warn;

/// Concurrent direct adds are provisional until their model labels arrive.
/// Only the latest live attempt may publish. A managed upsert takes ownership
/// immediately and invalidates any outstanding direct attempts.
pub(super) type PendingAdds = HashMap<String, Vec<u64>>;

struct DirectAdd<'a> {
    router: &'a Router,
    url: &'a str,
    admission: u64,
}

impl DirectAdd<'_> {
    fn ensure_latest(&self, pending: &PendingAdds) -> Result<(), String> {
        if pending.get(self.url).and_then(|v| v.last()) == Some(&self.admission) {
            return Ok(());
        }
        Err(format!("Worker {} was replaced during discovery", self.url))
    }
}

impl Drop for DirectAdd<'_> {
    fn drop(&mut self) {
        let mut pending = self.router.kv_membership.lock();
        let Some(attempts) = pending.get_mut(self.url) else {
            return;
        };
        attempts.retain(|id| *id != self.admission);
        if attempts.is_empty() {
            pending.remove(self.url);
            // Cancellation after discovery must not leave a subscriber or a
            // scheduled refresh behind for a URL that was never published.
            self.router.retire_unshared_source(self.url, None);
        }
    }
}

/// Managed workers are already visible when discovery starts. On cancellation
/// keep the current worker routable by load and let reconciliation try again.
struct ManagedProbe<'a> {
    router: &'a Router,
    worker: &'a Arc<dyn Worker>,
    completed: bool,
}

impl ManagedProbe<'_> {
    fn publish(&self, info: Option<&WorkerKvInfo>) {
        let _membership = self.router.kv_membership.lock();
        if self
            .router
            .worker_registry
            .get_by_url(self.worker.url())
            .is_some_and(|current| Arc::ptr_eq(&current, self.worker))
        {
            if !self.completed {
                if let Some(supervisor) = &self.router.kv_index_supervisor {
                    supervisor.retry_cancelled_probe(self.worker.base_url());
                }
            }
            self.router.register_kv_target(self.worker, info);
        }
    }
}

impl Drop for ManagedProbe<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.publish(None);
        }
    }
}

impl Router {
    pub(super) async fn add_regular_worker(
        &self,
        worker_url: &str,
        worker_api_key: Option<Arc<str>>,
    ) -> Result<(Arc<dyn Worker>, Arc<dyn LoadBalancingPolicy>), String> {
        let current_admission = || {
            self.kv_index_supervisor
                .as_ref()
                .and_then(|s| s.worker_admission(worker_url))
        };
        let mut attempt: Option<DirectAdd<'_>> = None;
        loop {
            let probe = {
                let mut pending = self.kv_membership.lock();
                if self.worker_registry.get_by_url(worker_url).is_some() {
                    return Err(format!("Worker {worker_url} already exists"));
                }
                if let Some(previous) = &attempt {
                    previous.ensure_latest(&pending)?;
                }
                self.retire_unshared_source(worker_url, Some(worker_url));
                let probe = self.discover_kv_worker(worker_url);
                if let Some(admission) = current_admission() {
                    let attempts = pending.entry(worker_url.to_owned()).or_default();
                    if let Some(previous) = &mut attempt {
                        attempts.pop();
                        previous.admission = admission;
                    } else {
                        attempt = Some(DirectAdd {
                            router: self,
                            url: worker_url,
                            admission,
                        });
                    }
                    attempts.push(admission);
                }
                probe
            };
            let kv_info = probe.await;
            // The registered name is what the engine serves, so an
            // adapter selected through `model` stays distinguishable
            // from a base-model alias.
            let policy = self.policy_registry.get_default_policy();
            let labels = if kv_aware_ops(policy.as_ref()).is_some() {
                let (_, dp_rank) = dp_utils::parse_worker_url(worker_url);
                let base_models = kv_info
                    .as_ref()
                    .filter(|_| dp_rank.is_none())
                    .and_then(|(_, models)| models.clone());
                crate::kv_index::discovery::served_model_labels(
                    &self.client,
                    worker_url,
                    self.api_key.as_deref(),
                    dp_rank,
                    base_models,
                )
                .await
            } else {
                HashMap::new()
            };
            let new_worker = BasicWorker::new(worker_url.to_string(), WorkerType::Regular)
                .with_labels(labels)
                .with_circuit_breaker_config(self.circuit_breaker_config.clone())
                .with_health_config(self.health_config.clone())
                .with_selected_worker_api_key(worker_api_key.clone());

            let worker_arc: Arc<dyn Worker> = Arc::new(new_worker);

            let mut pending = self.kv_membership.lock();
            if self.worker_registry.get_by_url(worker_url).is_some() {
                return Err(format!("Worker {worker_url} already exists"));
            }
            if let Some(attempt) = &attempt {
                attempt.ensure_latest(&pending)?;
                // A newer probe was cancelled while we waited. Re-read both
                // sources and labels rather than binding that probe's result.
                if current_admission() != Some(attempt.admission) {
                    continue;
                }
                pending.remove(worker_url);
            }
            self.worker_registry.register(worker_arc.clone());
            let policy = self
                .policy_registry
                .on_worker_added(worker_arc.model_id(), None);
            self.register_kv_target(&worker_arc, kv_info.as_ref().map(|(info, _)| info));
            return Ok((worker_arc, policy));
        }
    }

    pub(super) fn discover_kv_worker<'a>(
        &'a self,
        worker_url: &'a str,
    ) -> impl Future<Output = Option<(WorkerKvInfo, Option<std::collections::HashSet<String>>)>> + 'a
    {
        let probe = self
            .kv_index_supervisor
            .as_ref()
            .map(|supervisor| supervisor.on_worker_added_with_models(worker_url));
        async move {
            match probe?.await {
                Ok(info) => Some(info),
                Err(error) => {
                    warn!(worker_url, %error, "kv_aware discovery failed; worker will use load-only scoring");
                    None
                }
            }
        }
    }

    pub(crate) async fn register_managed_worker(
        &self,
        worker: &Arc<dyn Worker>,
        policy_hint: Option<&str>,
    ) -> (crate::core::WorkerId, Arc<dyn LoadBalancingPolicy>) {
        let (id, policy, probe) = {
            let mut pending = self.kv_membership.lock();
            pending.remove(worker.base_url());
            // Retire the old publisher before the registry exposes its successor.
            self.retire_unshared_source(worker.base_url(), Some(worker.url()));
            let id = self.worker_registry.register(worker.clone());
            let policy = self
                .policy_registry
                .on_worker_added(worker.model_id(), policy_hint);
            (id, policy, self.discover_kv_worker(worker.base_url()))
        };
        let mut publication = ManagedProbe {
            router: self,
            worker,
            completed: false,
        };
        let info = probe.await;
        publication.completed = true;
        publication.publish(info.as_ref().map(|(info, _)| info));
        (id, policy)
    }

    // A completed probe only tells us which bases changed. Membership and the
    // provider may both have changed before we acquired the publication lock.
    pub(super) fn publish_kv_changes(
        supervisor: &KvIndexSupervisor,
        workers: &WorkerRegistry,
        policies: &PolicyRegistry,
        history: Option<HistoryPlugin>,
        changed: impl Fn(&str) -> bool,
    ) {
        Self::publish_kv_changes_with_conductor(
            supervisor,
            workers,
            policies,
            None,
            history,
            changed,
        );
    }

    pub(super) fn publish_kv_changes_with_conductor(
        supervisor: &KvIndexSupervisor,
        workers: &WorkerRegistry,
        policies: &PolicyRegistry,
        conductor: Option<&Arc<ExternalRegistrations>>,
        history: Option<HistoryPlugin>,
        changed: impl Fn(&str) -> bool,
    ) {
        let current = supervisor.worker_registrations();
        for worker in workers.get_by_type(&WorkerType::Regular) {
            if !changed(worker.base_url()) {
                continue;
            }
            if let Some(registration) = current.get(worker.base_url()) {
                if let (Some(conductor), Some(info)) =
                    (conductor, registration.info.as_ref())
                {
                    match supervisor.worker_event_sources(worker.base_url()) {
                        Some(sources) => {
                            let hash_seed = supervisor.worker_hash_seed(worker.base_url());
                            Self::register_external_target(
                                conductor,
                                worker.base_url(),
                                info,
                                &sources,
                                worker.url(),
                                hash_seed.as_deref(),
                            );
                        }
                        None => warn!(
                            worker_url = worker.url(),
                            "conductor mode needs this worker's event endpoints, but discovery \
                             reported none and no --kv-event-source / --pd-kv-events is configured; \
                             it will not be registered and cannot earn placement credit"
                        ),
                    }
                }
                let effective = Self::conductor_registration(
                    Some(registration),
                    None,
                    conductor,
                    Some(supervisor),
                    worker.as_ref(),
                );
                Self::attach_kv_provider(
                    policies,
                    &worker,
                    effective.as_ref(),
                    None,
                    history,
                );
            }
        }
    }

    // Under kv_membership, after the last await. A retry may already have
    // recovered this admission, even if its first probe was load-only.
    pub(super) fn register_kv_target(&self, worker: &Arc<dyn Worker>, info: Option<&WorkerKvInfo>) {
        let registration = self
            .kv_index_supervisor
            .as_ref()
            .and_then(|s| s.worker_registration_for_worker(worker.base_url()));
        if let Some(conductor) = &self.conductor {
            if let Some(info) = registration
                .as_ref()
                .and_then(|registration| registration.info.as_ref())
                .or(info)
            {
                match self
                    .kv_index_supervisor
                    .as_ref()
                    .and_then(|supervisor| supervisor.worker_event_sources(worker.base_url()))
                {
                    Some(sources) => {
                        let hash_seed = self
                            .kv_index_supervisor
                            .as_ref()
                            .and_then(|supervisor| supervisor.worker_hash_seed(worker.base_url()));
                        Self::register_external_target(
                            conductor,
                            worker.base_url(),
                            info,
                            &sources,
                            worker.url(),
                            hash_seed.as_deref(),
                        );
                    }
                    None => warn!(
                        worker_url = worker.url(),
                        "conductor mode needs this worker's event endpoints, but discovery \
                         reported none and no --kv-event-source / --pd-kv-events is configured; \
                         it will not be registered and cannot earn placement credit"
                    ),
                }
            }
        }
        let registration = Self::conductor_registration(
            registration.as_ref(),
            info,
            self.conductor.as_ref(),
            self.kv_index_supervisor.as_deref(),
            worker.as_ref(),
        );
        Self::attach_kv_provider(
            &self.policy_registry,
            worker,
            registration.as_ref(),
            info,
            self.completion_history,
        );
    }

    pub(super) fn conductor_registration(
        registration: Option<&WorkerRegistration>,
        fallback_info: Option<&WorkerKvInfo>,
        conductor: Option<&Arc<ExternalRegistrations>>,
        supervisor: Option<&KvIndexSupervisor>,
        worker: &dyn Worker,
    ) -> Option<WorkerRegistration> {
        let Some(conductor) = conductor else {
            return registration.cloned();
        };
        let local = worker.dp_rank().unwrap_or(0) as u32;
        let mapped = supervisor.map_or(Some(local), |supervisor| {
            supervisor.worker_index_rank(worker.base_url(), local)
        });
        let provider = conductor.provider_for_rank(local, mapped);
        let mut effective = registration.cloned().unwrap_or(WorkerRegistration {
            revision: 0,
            info: fallback_info.cloned(),
            provider: None,
            current: None,
        });
        if effective.info.is_none() {
            effective.info = fallback_info.cloned();
        }
        effective.provider = Some(provider);
        Some(effective)
    }

    pub(super) fn register_external_target(
        registrations: &Arc<ExternalRegistrations>,
        base_url: &str,
        info: &WorkerKvInfo,
        sources: &[(String, Option<String>)],
        worker_url: &str,
        worker_hash_seed: Option<&str>,
    ) {
        let registrations = registrations.clone();
        let base_url = base_url.to_owned();
        let info = info.clone();
        let sources = sources.to_vec();
        let worker_url = worker_url.to_owned();
        let worker_hash_seed = worker_hash_seed.map(str::to_owned);
        let generation = registrations.reserve(&base_url, &info.instance_id);
        let run = move || {
            for error in registrations.register_reserved(
                &base_url,
                &info,
                &sources,
                worker_hash_seed.as_deref(),
                generation,
            ) {
                warn!(%error, worker_url, "conductor registration failed");
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let _ = handle.spawn_blocking(run);
            }
            Err(_) => run(),
        }
    }

    pub(super) fn remove_external_target(
        registrations: &Arc<ExternalRegistrations>,
        base: &str,
    ) {
        let Some((instance_id, generation)) = registrations.begin_remove(base) else {
            return;
        };
        let registrations = registrations.clone();
        let base = base.to_owned();
        let run = move || {
            for error in registrations.finish_remove(&base, &instance_id, generation) {
                warn!(%error, base, "conductor unregister failed");
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let _ = handle.spawn_blocking(run);
            }
            Err(_) => run(),
        }
    }

    // Register the model first so its policy, not just the default, receives the binding.
    pub(super) fn attach_kv_provider(
        policies: &PolicyRegistry,
        worker: &Arc<dyn Worker>,
        registration: Option<&WorkerRegistration>,
        fallback_info: Option<&WorkerKvInfo>,
        history: Option<HistoryPlugin>,
    ) {
        let policy = policies.get_policy_or_default(worker.model_id());
        let default = policies.get_default_policy();
        register_kv_target_for_policy(
            policy.as_ref(),
            worker,
            registration,
            fallback_info,
            history,
        );
        if !Arc::ptr_eq(&policy, &default) {
            register_kv_target_for_policy(
                default.as_ref(),
                worker,
                registration,
                fallback_info,
                history,
            );
        }
    }

    // Under kv_membership. An empty slot can still have a retiring source or
    // an in-flight probe. Other ranks sharing the base retain their publisher.
    pub(super) fn retire_unshared_source(&self, base: &str, outgoing: Option<&str>) {
        let no_other_worker = !self
            .worker_registry
            .get_by_type(&WorkerType::Regular)
            .iter()
            .any(|worker| worker.base_url() == base && Some(worker.url()) != outgoing);
        if no_other_worker {
            if let Some(registrations) = &self.conductor {
                Self::remove_external_target(registrations, base);
            }
        }
        let Some(supervisor) = &self.kv_index_supervisor else {
            return;
        };
        // A fresh base has no publisher or in-flight probe to retire.
        if supervisor.worker_admission(base).is_none() {
            return;
        }
        if no_other_worker {
            if outgoing.is_some() {
                supervisor.retire_for_replacement(base);
            } else {
                supervisor.on_worker_removed(base);
            }
        }
    }

    // Keep the registry removal and retirement of the last publisher in one
    // critical section. A new add can own a probe before it has a registry entry.
    pub(crate) fn remove_registered_worker(&self, url: &str) -> Option<Arc<dyn Worker>> {
        let _membership = self.kv_membership.lock();
        let worker = self.remove_worker_locked(url)?;
        if worker.worker_type() == WorkerType::Regular {
            self.retire_unshared_source(worker.base_url(), None);
        }
        Some(worker)
    }

    // Caller holds kv_membership and retires the shared source once per base.
    pub(super) fn remove_worker_locked(&self, url: &str) -> Option<Arc<dyn Worker>> {
        let worker = self.worker_registry.remove_by_url(url)?;
        let model = worker.model_id();
        if worker.worker_type() == WorkerType::Regular {
            self.frontend.remove_worker(url);
            Self::unregister_kv_target(&self.policy_registry, worker.as_ref());
            if let Some(policy) = self.policy_registry.get_policy(model) {
                if let Some(cache_aware) = policy
                    .as_any()
                    .downcast_ref::<crate::policies::CacheAwarePolicy>()
                {
                    cache_aware.remove_worker_by_url(url);
                }
            }
        }
        self.policy_registry.on_worker_removed(model);
        Some(worker)
    }

    pub(crate) fn unregister_kv_target(policies: &PolicyRegistry, worker: &dyn Worker) {
        let policy = policies.get_policy_or_default(worker.model_id());
        let default = policies.get_default_policy();
        if let Some(kv_aware) = kv_aware_ops(policy.as_ref()) {
            kv_aware.unregister_worker(worker.url());
        }
        if !Arc::ptr_eq(&policy, &default) {
            if let Some(kv_aware) = kv_aware_ops(default.as_ref()) {
                kv_aware.unregister_worker(worker.url());
            }
        }
    }
}
