//! Worker Registry for multi-router support
//!
//! Provides centralized registry for workers with model-based indexing

use super::worker::WorkerLoadGauge;
use super::worker_canary::RetiredTraffic;
use crate::config::WorkerMetricLabel;
use crate::core::{ConnectionMode, Worker, WorkerType};
use dashmap::DashMap;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, RwLock,
};
use uuid::Uuid;

/// Unique identifier for a worker
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct WorkerId(String);

impl WorkerId {
    /// Create a new worker ID
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Create a worker ID from a string
    pub fn from_string(s: String) -> Self {
        Self(s)
    }

    /// Get the ID as a string
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for WorkerId {
    fn default() -> Self {
        Self::new()
    }
}

/// Type alias for the model index to reduce complexity
type ModelIndex = Arc<DashMap<String, Arc<RwLock<Vec<Arc<dyn Worker>>>>>>;

/// Result of registering a worker, including the object actually replaced.
#[derive(Debug)]
pub struct WorkerRegistration {
    pub worker_id: WorkerId,
    pub previous: Option<Arc<dyn Worker>>,
}

#[derive(Debug, Default)]
struct WorkerLoadSlots {
    label: WorkerMetricLabel,
    by_url: HashMap<String, Arc<WorkerLoadGauge>>,
    free: Vec<usize>,
}

impl WorkerLoadSlots {
    fn register(&mut self, url: &str) -> &Arc<WorkerLoadGauge> {
        let next = self.by_url.len();
        self.by_url.entry(url.to_owned()).or_insert_with(|| {
            let slot = self.free.pop().unwrap_or(next);
            let label = match self.label {
                WorkerMetricLabel::Slot => slot.to_string(),
                WorkerMetricLabel::Url => url.to_owned(),
            };
            Arc::new(WorkerLoadGauge::new(slot, label))
        })
    }

    fn remove(&mut self, url: &str) {
        if let Some(gauge) = self.by_url.remove(url) {
            gauge.retire(self.label);
            self.free.push(gauge.slot);
        }
    }
}

/// Worker registry with model-based indexing
#[derive(Debug)]
pub struct WorkerRegistry {
    /// All workers indexed by ID
    workers: Arc<DashMap<WorkerId, Arc<dyn Worker>>>,

    /// Optimized model index for O(1) lookups (stores Arc<dyn Worker> directly)
    model_index: ModelIndex,

    /// Workers indexed by worker type
    type_workers: Arc<DashMap<WorkerType, Vec<WorkerId>>>,

    /// Workers indexed by connection mode
    connection_workers: Arc<DashMap<ConnectionMode, Vec<WorkerId>>>,

    /// Registration order across worker types. Prefill types differ by
    /// bootstrap port, so the per-type lists cannot reconstruct --prefill order.
    registration_order: Arc<RwLock<Vec<WorkerId>>>,

    /// URL to worker ID mapping (for backward compatibility)
    url_to_id: Arc<DashMap<String, WorkerId>>,

    /// Monotonic topology and availability revision for read-side caches.
    revision: Arc<AtomicU64>,
    canary: parking_lot::Mutex<Option<RetiredTraffic>>,

    /// Serialize ownership transfers, including concurrent first registration
    /// and removal/re-registration of the same URL. Load transitions never take it.
    mutation_lock: parking_lot::Mutex<WorkerLoadSlots>,
}

impl Drop for WorkerRegistry {
    fn drop(&mut self) {
        let slots = self.mutation_lock.get_mut();
        for gauge in slots.by_url.values() {
            gauge.retire(slots.label);
        }
    }
}

impl WorkerRegistry {
    /// Creates a registry with numeric worker slots local to this registry.
    ///
    /// If multiple registries share a metrics recorder, use [`Self::with_metric_label`]
    /// with [`WorkerMetricLabel::Url`] and distinct worker URLs across registries.
    pub fn new() -> Self {
        Self::with_metric_label(WorkerMetricLabel::default())
    }

    pub fn with_metric_label(label: WorkerMetricLabel) -> Self {
        Self {
            workers: Arc::new(DashMap::new()),
            model_index: Arc::new(DashMap::new()),
            type_workers: Arc::new(DashMap::new()),
            connection_workers: Arc::new(DashMap::new()),
            registration_order: Arc::new(RwLock::new(Vec::new())),
            url_to_id: Arc::new(DashMap::new()),
            revision: Arc::new(AtomicU64::new(0)),
            canary: parking_lot::Mutex::new(None),
            mutation_lock: parking_lot::Mutex::new(WorkerLoadSlots {
                label,
                ..Default::default()
            }),
        }
    }

    /// Register a new worker
    pub fn register(&self, worker: Arc<dyn Worker>) -> WorkerId {
        self.register_with_previous(worker).worker_id
    }

    /// Register and return the previous object for lifecycle notifications.
    /// Replacing an object also replaces its health/load/circuit-breaker state;
    /// callers that want to preserve that state must reuse the existing Arc.
    pub fn register_with_previous(&self, worker: Arc<dyn Worker>) -> WorkerRegistration {
        self.register_with_notification(worker, |_, _| ()).0
    }

    /// Update synchronous policy state before publishing the new worker, while
    /// holding the topology mutation lock. The callback must not mutate the registry.
    pub(crate) fn register_with_notification<T>(
        &self,
        worker: Arc<dyn Worker>,
        notify: impl FnOnce(&dyn Worker, Option<&dyn Worker>) -> T,
    ) -> (WorkerRegistration, T) {
        self.register_locked(worker, notify, &mut self.mutation_lock.lock())
    }

    /// Run synchronous lifecycle work without allowing registration/removal to
    /// interleave. The callback may read the registry but must not mutate it.
    pub(crate) fn with_topology_lock<T>(&self, f: impl FnOnce() -> T) -> T {
        let _mutation = self.mutation_lock.lock();
        f()
    }

    /// Commit delayed work only for the registration that initiated it.
    pub(crate) fn with_current_worker<T>(
        &self,
        worker: &Arc<dyn Worker>,
        f: impl FnOnce(&dyn Worker) -> T,
    ) -> Option<T> {
        self.with_topology_lock(|| {
            self.get_by_url(worker.url())
                .filter(|current| Arc::ptr_eq(current, worker))
                .map(|current| f(current.as_ref()))
        })
    }

    /// Register still-vacant URLs from one add operation. In particular, all
    /// accepted DP ranks can consume the same discovery under one lock.
    pub(crate) fn register_vacant_workers(
        &self,
        workers: Vec<Arc<dyn Worker>>,
        allow_partial: bool,
        mut notify: impl FnMut(&dyn Worker),
    ) -> usize {
        let mut slots = self.mutation_lock.lock();
        if !allow_partial
            && workers
                .iter()
                .any(|worker| self.get_by_url(worker.url()).is_some())
        {
            return 0;
        }
        let mut count = 0;
        for worker in workers {
            if self.get_by_url(worker.url()).is_none() {
                self.register_locked(worker, |worker, _| notify(worker), &mut slots);
                count += 1;
            }
        }
        count
    }

    /// Prepare a binding only for a vacant URL, before publishing the worker.
    /// A failed preparation leaves both the registry and policy untouched.
    pub(crate) fn try_register_vacant<T>(
        &self,
        worker: Arc<dyn Worker>,
        prepare: impl FnOnce(&dyn Worker) -> Result<T, String>,
        notify: impl FnOnce(&dyn Worker, T),
    ) -> Result<bool, String> {
        let mut slots = self.mutation_lock.lock();
        if self.get_by_url(worker.url()).is_some() {
            return Ok(false);
        }
        let binding = prepare(worker.as_ref())?;
        self.register_locked(worker, |worker, _| notify(worker, binding), &mut slots);
        Ok(true)
    }

    fn register_locked<T>(
        &self,
        worker: Arc<dyn Worker>,
        notify: impl FnOnce(&dyn Worker, Option<&dyn Worker>) -> T,
        slots: &mut WorkerLoadSlots,
    ) -> (WorkerRegistration, T) {
        let (worker_id, is_new) = if let Some(existing_id) = self.url_to_id.get(worker.url()) {
            // Worker with this URL already exists, update it
            (existing_id.clone(), false)
        } else {
            (WorkerId::new(), true)
        };
        if is_new {
            self.registration_order
                .write()
                .expect("RwLock for registration_order is poisoned")
                .push(worker_id.clone());
        }

        let previous = self.get(&worker_id);
        let notification = notify(worker.as_ref(), previous.as_deref());
        let worker_type = worker.worker_type();
        let connection_mode = worker.connection_mode();
        let mut replaces_same_type = false;
        let mut replaces_same_connection = false;

        // Keep publishing in-flight load on this URL through the handoff.
        // Initial publication can wait for earlier writes; leave all routing
        // entries visible until that completes.
        if let Some(load) = worker.load_state() {
            load.register(slots.register(worker.url()), worker.circuit_breaker());
        } else {
            slots.remove(worker.url());
        }

        if let Some(previous) = &previous {
            let previous_type = previous.worker_type();
            let previous_connection = previous.connection_mode();
            replaces_same_type = previous_type == worker_type;
            replaces_same_connection = previous_connection == connection_mode;
            if !replaces_same_type {
                self.remove_type_index(&worker_id, &previous_type);
            }
            if !replaces_same_connection {
                self.remove_connection_index(&worker_id, &previous_connection);
            }
        }

        {
            // Keep publication and the canary lifecycle ordered with canary
            // startup/shutdown, without holding this lock during load handoff.
            let mut canary = self.canary.lock();
            let replaced = previous
                .as_ref()
                .filter(|old| !Arc::ptr_eq(old, &worker))
                .map(Arc::as_ref);
            if let Some(retired) = canary.as_mut() {
                // Attach traffic accounting before this worker is visible to
                // new requests. Probe evidence stays registration-scoped.
                retired.enable(worker.as_ref(), replaced);
            }
            self.publish_worker(&worker_id, &worker, previous.as_deref());
            if let Some(old) = replaced {
                super::worker_canary::retire_replaced(old, worker.as_ref());
            }
        }
        self.url_to_id
            .insert(worker.url().to_string(), worker_id.clone());

        if !replaces_same_type {
            self.type_workers
                .entry(worker_type)
                .or_default()
                .push(worker_id.clone());
        }

        if !replaces_same_connection {
            self.connection_workers
                .entry(connection_mode)
                .or_default()
                .push(worker_id.clone());
        }

        // Publish the initial state even if no health transition occurs.
        super::worker::publish_worker_health(worker.as_ref());

        self.notify_worker_state_change();

        (
            WorkerRegistration {
                worker_id,
                previous,
            },
            notification,
        )
    }

    /// Publish the replacement while holding the affected model pools' write locks.
    /// Readers see the old model until the active worker changes.
    fn publish_worker(
        &self,
        worker_id: &WorkerId,
        worker: &Arc<dyn Worker>,
        previous: Option<&dyn Worker>,
    ) {
        let model_entry = self
            .model_index
            .entry(worker.model_id().to_string())
            .or_default()
            .clone();
        let old_model_entry = previous
            .filter(|old| old.model_id() != worker.model_id())
            .and_then(|old| {
                self.model_index
                    .get(old.model_id())
                    .map(|entry| entry.clone())
            });
        let mut old_workers = old_model_entry
            .as_ref()
            .map(|entry| entry.write().expect("RwLock for model_index is poisoned"));
        let mut model_workers = model_entry
            .write()
            .expect("RwLock for model_index is poisoned");

        if let Some(old_workers) = &mut old_workers {
            old_workers.retain(|old| old.url() != worker.url());
        }
        if let Some(existing) = model_workers
            .iter_mut()
            .find(|old| old.url() == worker.url())
        {
            *existing = worker.clone();
        } else {
            model_workers.push(worker.clone());
        }
        self.workers.insert(worker_id.clone(), worker.clone());
    }

    /// Caller must hold mutation_lock while changing the secondary indexes.
    fn remove_type_index(&self, worker_id: &WorkerId, worker_type: &WorkerType) {
        if let Some(mut type_workers) = self.type_workers.get_mut(worker_type) {
            type_workers.retain(|id| id != worker_id);
        }
    }

    /// Caller must hold mutation_lock while changing the secondary indexes.
    fn remove_connection_index(&self, worker_id: &WorkerId, connection_mode: &ConnectionMode) {
        if let Some(mut conn_workers) = self.connection_workers.get_mut(connection_mode) {
            conn_workers.retain(|id| id != worker_id);
        }
    }

    /// Remove a worker by ID
    pub fn remove(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.remove_locked(worker_id, &mut self.mutation_lock.lock())
    }

    /// Caller must hold mutation_lock throughout the topology change.
    fn remove_locked(
        &self,
        worker_id: &WorkerId,
        slots: &mut WorkerLoadSlots,
    ) -> Option<Arc<dyn Worker>> {
        let worker = self.get(worker_id)?;
        {
            let entry = self.model_index.get(worker.model_id());
            let mut model_workers = entry
                .as_ref()
                .map(|entry| entry.write().expect("RwLock for model_index is poisoned"));
            self.workers.remove(worker_id);
            if let Some(model_workers) = &mut model_workers {
                model_workers.retain(|old| old.url() != worker.url());
            }
        }
        if let Some(retired) = self.canary.lock().as_mut() {
            retired.retire(worker.as_ref());
        } else if let Some(state) = worker.canary_state() {
            state.retire();
        }
        slots.remove(worker.url());
        self.url_to_id.remove(worker.url());
        self.remove_type_index(worker_id, &worker.worker_type());
        self.remove_connection_index(worker_id, &worker.connection_mode());
        self.registration_order
            .write()
            .expect("RwLock for registration_order is poisoned")
            .retain(|id| id != worker_id);

        self.notify_worker_state_change();
        Some(worker)
    }

    /// Remove a worker by URL
    pub fn remove_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.remove_by_url_if(url, |_| true)
    }

    /// Remove a worker by URL only if it still matches the predicate.
    ///
    /// The predicate runs while holding the mutation lock, so the checked
    /// worker cannot be replaced between validation and removal.
    /// It must not call back into the registry or block on other operations.
    pub fn remove_by_url_if<F>(&self, url: &str, predicate: F) -> Option<Arc<dyn Worker>>
    where
        F: FnOnce(&dyn Worker) -> bool,
    {
        self.remove_by_url_if_with_notification(url, predicate, |_| ())
    }

    /// Like `remove_by_url_if`, but also retire synchronous policy state before
    /// another registration can take the URL. The callback must not mutate the registry.
    pub(crate) fn remove_by_url_if_with_notification(
        &self,
        url: &str,
        predicate: impl FnOnce(&dyn Worker) -> bool,
        notify: impl FnOnce(&dyn Worker),
    ) -> Option<Arc<dyn Worker>> {
        let mut slots = self.mutation_lock.lock();
        let worker_id = self.url_to_id.get(url).map(|id| id.clone())?;
        let worker = self.get(&worker_id)?;
        if !predicate(worker.as_ref()) {
            return None;
        }
        let removed = self.remove_locked(&worker_id, &mut slots)?;
        notify(removed.as_ref());
        Some(removed)
    }

    /// Remove an exact registration, or all expanded P/D ranks for a bare URL.
    /// Select and remove the group under one topology lock so a concurrent
    /// replacement cannot be swept up halfway through a base URL removal.
    pub(crate) fn remove_worker_group_with_notification(
        &self,
        url: &str,
        mut notify: impl FnMut(&dyn Worker),
    ) -> Vec<Arc<dyn Worker>> {
        let mut slots = self.mutation_lock.lock();
        let ids = if let Some(id) = self.url_to_id.get(url) {
            vec![id.clone()]
        } else if !url.contains('@') {
            let prefix = format!("{url}@");
            self.get_prefill_workers()
                .into_iter()
                .chain(self.get_decode_workers())
                .filter(|worker| {
                    worker.url().strip_prefix(&prefix).is_some_and(|rank| {
                        !rank.is_empty() && rank.bytes().all(|byte| byte.is_ascii_digit())
                    })
                })
                .filter_map(|worker| self.url_to_id.get(worker.url()).map(|id| id.clone()))
                .collect()
        } else {
            Vec::new()
        };
        ids.iter()
            .filter_map(|id| {
                let removed = self.remove_locked(id, &mut slots)?;
                notify(removed.as_ref());
                Some(removed)
            })
            .collect()
    }

    /// Snapshot of registered URLs and their metric slots, as in GET /list_workers.
    /// URL mode returns an empty map. Workers without load state have no slot.
    /// Slots may be reused as soon as a worker is removed. Do not cache this
    /// mapping for future writes. Prefer the Worker methods for decisions and outcomes.
    pub fn list_with_load_slots(&self) -> (Vec<String>, HashMap<String, usize>) {
        let slots = self.mutation_lock.lock();
        let mapping = match slots.label {
            WorkerMetricLabel::Slot => slots
                .by_url
                .iter()
                .map(|(url, gauge)| (url.clone(), gauge.slot))
                .collect(),
            WorkerMetricLabel::Url => HashMap::new(),
        };
        (self.get_all_urls(), mapping)
    }

    /// Get a worker by ID
    pub fn get(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.workers.get(worker_id).map(|entry| entry.clone())
    }

    /// Get a worker by URL
    pub fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.url_to_id.get(url).and_then(|id| self.get(&id))
    }

    /// Get all workers for a model
    pub fn get_by_model(&self, model_id: &str) -> Vec<Arc<dyn Worker>> {
        self.get_by_model_fast(model_id)
    }

    /// Get all workers for a model (O(1) optimized version)
    /// This method uses the pre-indexed model_index for fast lookups
    pub fn get_by_model_fast(&self, model_id: &str) -> Vec<Arc<dyn Worker>> {
        self.model_index
            .get(model_id)
            .map(|workers| {
                workers
                    .read()
                    .expect("RwLock for model_index is poisoned")
                    .clone()
            })
            .unwrap_or_default()
    }

    /// Whether the optimized model index contains at least one worker.
    pub fn has_model(&self, model_id: &str) -> bool {
        self.model_index.get(model_id).is_some_and(|workers| {
            !workers
                .read()
                .expect("RwLock for model_index is poisoned")
                .is_empty()
        })
    }

    /// Current worker topology and availability revision.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Invalidate target caches after topology or availability changes.
    pub fn notify_worker_state_change(&self) {
        self.revision.fetch_add(1, Ordering::AcqRel);
    }

    /// Get all workers by worker type
    pub fn get_by_type(&self, worker_type: &WorkerType) -> Vec<Arc<dyn Worker>> {
        self.type_workers
            .get(worker_type)
            .map(|ids| ids.iter().filter_map(|id| self.get(id)).collect())
            .unwrap_or_default()
    }

    /// Get all prefill workers (regardless of bootstrap_port), in registration order.
    pub fn get_prefill_workers(&self) -> Vec<Arc<dyn Worker>> {
        self.registration_order
            .read()
            .expect("RwLock for registration_order is poisoned")
            .iter()
            .filter_map(|id| {
                let worker = self.get(id)?;
                matches!(worker.worker_type(), WorkerType::Prefill { .. }).then_some(worker)
            })
            .collect()
    }

    /// Get all decode workers
    pub fn get_decode_workers(&self) -> Vec<Arc<dyn Worker>> {
        self.get_by_type(&WorkerType::Decode)
    }

    /// Regular inference candidates.
    pub fn get_regular_workers(&self, model_id: Option<&str>) -> Vec<Arc<dyn Worker>> {
        match model_id {
            Some(model) => {
                self.get_workers_filtered(Some(model), Some(WorkerType::Regular), None, false)
            }
            // The role index preserves registration order for static pools.
            None => self.get_by_type(&WorkerType::Regular),
        }
    }

    /// Inference consumers across routers; management views still use get_all.
    pub fn get_consumer_workers(&self, model_id: Option<&str>) -> Vec<Arc<dyn Worker>> {
        self.get_workers_filtered(model_id, None, None, false)
            .into_iter()
            .filter(|worker| worker.worker_type().is_consumer())
            .collect()
    }

    /// P/D candidates, including prefill workers with any bootstrap port.
    pub fn get_pd_workers(&self) -> Vec<Arc<dyn Worker>> {
        self.get_consumer_workers(None)
            .into_iter()
            .filter(|worker| {
                matches!(
                    worker.worker_type(),
                    WorkerType::Prefill { .. } | WorkerType::Decode
                )
            })
            .collect()
    }

    /// Get all workers by connection mode
    pub fn get_by_connection(&self, connection_mode: &ConnectionMode) -> Vec<Arc<dyn Worker>> {
        self.connection_workers
            .get(connection_mode)
            .map(|ids| ids.iter().filter_map(|id| self.get(id)).collect())
            .unwrap_or_default()
    }

    /// Get all workers
    pub fn get_all(&self) -> Vec<Arc<dyn Worker>> {
        self.workers
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Get all workers with their IDs
    pub fn get_all_with_ids(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        self.workers
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect()
    }

    /// Get all worker URLs
    pub fn get_all_urls(&self) -> Vec<String> {
        self.workers
            .iter()
            .map(|entry| entry.value().url().to_string())
            .collect()
    }

    /// Get all model IDs with workers
    pub fn get_models(&self) -> Vec<String> {
        self.model_index
            .iter()
            .filter(|entry| {
                !entry
                    .read()
                    .expect("RwLock for model_index is poisoned")
                    .is_empty()
            })
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// Get workers filtered by multiple criteria
    ///
    /// This method allows flexible filtering of workers based on:
    /// - model_id: Filter by specific model
    /// - worker_type: Filter by worker type (Regular, Prefill, Decode)
    /// - connection_mode: Filter by connection mode
    /// - healthy_only: Only return healthy workers
    pub fn get_workers_filtered(
        &self,
        model_id: Option<&str>,
        worker_type: Option<WorkerType>,
        connection_mode: Option<ConnectionMode>,
        healthy_only: bool,
    ) -> Vec<Arc<dyn Worker>> {
        // Start with the most efficient collection based on filters
        // Use model index when possible as it's O(1) lookup
        let workers = if let Some(model) = model_id {
            self.get_by_model_fast(model)
        } else {
            self.get_all()
        };

        // Apply remaining filters
        workers
            .into_iter()
            .filter(|w| {
                // Check worker_type if specified
                if let Some(ref wtype) = worker_type {
                    if w.worker_type() != *wtype {
                        return false;
                    }
                }

                // Check connection_mode if specified
                if let Some(ref conn) = connection_mode {
                    if w.connection_mode() != *conn {
                        return false;
                    }
                }

                // Check health if required
                if healthy_only && !w.is_healthy() {
                    return false;
                }

                true
            })
            .collect()
    }

    /// Get worker statistics
    pub fn stats(&self) -> WorkerRegistryStats {
        let total_workers = self.workers.len();
        let total_models = self.get_models().len();

        let mut healthy_count = 0;
        let mut total_load = 0;
        let mut regular_count = 0;
        let mut prefill_count = 0;
        let mut decode_count = 0;

        for worker in self.get_all() {
            if worker.is_healthy() {
                healthy_count += 1;
            }
            total_load += worker.load();

            match worker.worker_type() {
                WorkerType::Regular => regular_count += 1,
                WorkerType::Prefill { .. } => prefill_count += 1,
                WorkerType::Decode => decode_count += 1,
            }
        }

        WorkerRegistryStats {
            total_workers,
            total_models,
            healthy_workers: healthy_count,
            total_load,
            regular_workers: regular_count,
            prefill_workers: prefill_count,
            decode_workers: decode_count,
        }
    }

    pub(crate) fn enable_canary(&self) -> bool {
        let mut canary = self.canary.lock();
        if canary.is_some() {
            return false;
        }
        let mut retired = RetiredTraffic::default();
        for entry in self.workers.iter() {
            retired.enable(entry.value().as_ref(), None);
        }
        *canary = Some(retired);
        true
    }

    pub(crate) fn prune_retired_canary_traffic(&self) {
        if let Some(retired) = self.canary.lock().as_mut() {
            retired.prune();
        }
    }

    pub(crate) fn disable_canary(&self) {
        let mut canary = self.canary.lock();
        *canary = None;
        for entry in self.workers.iter() {
            let worker = entry.value();
            if let Some(state) = worker.canary_state() {
                let was = worker.is_healthy();
                state.retire();
                if worker.is_healthy() != was {
                    super::worker::publish_worker_health(worker.as_ref());
                    self.notify_worker_state_change();
                }
            }
        }
    }

    /// Fence verdict publication against removal and same-URL replacement.
    pub(crate) fn with_registered_worker<T>(
        &self,
        id: &WorkerId,
        expected: &Arc<dyn Worker>,
        inspect: impl FnOnce() -> T,
    ) -> Option<T> {
        let worker = self.workers.get(id)?;
        Arc::ptr_eq(worker.value(), expected).then(inspect)
    }

    /// Start a health checker for all workers in the registry
    /// This should be called once after the registry is populated with workers
    pub fn start_health_checker(&self, check_interval_secs: u64) -> crate::core::HealthChecker {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = shutdown.clone();
        let workers_ref = self.workers.clone();
        let revision = self.revision.clone();

        let handle = tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(tokio::time::Duration::from_secs(check_interval_secs));

            loop {
                interval.tick().await;

                // Check for shutdown signal
                if shutdown_clone.load(Ordering::Acquire) {
                    tracing::debug!("Registry health checker shutting down");
                    break;
                }

                // Get all workers from registry
                let workers: Vec<Arc<dyn crate::core::Worker>> = workers_ref
                    .iter()
                    .map(|entry| entry.value().clone())
                    .collect();

                // Perform health checks
                for worker in &workers {
                    let was_available = worker.is_available();
                    let _ = worker.check_health_async().await; // Use async version directly
                    if was_available != worker.is_available() {
                        revision.fetch_add(1, Ordering::AcqRel);
                    }
                }
            }
        });

        crate::core::HealthChecker::new(handle, shutdown)
    }
}

impl Default for WorkerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics for the worker registry
#[derive(Debug, Clone)]
pub struct WorkerRegistryStats {
    pub total_workers: usize,
    pub total_models: usize,
    pub healthy_workers: usize,
    pub total_load: usize,
    pub regular_workers: usize,
    pub prefill_workers: usize,
    pub decode_workers: usize,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::worker::WorkerMetadata;
    use crate::core::{
        BasicWorker, CircuitBreaker, CircuitBreakerConfig, WorkerFactory, WorkerResult,
    };
    use std::collections::HashMap;

    #[test]
    fn replacement_model_lookup_returns_only_the_current_worker() {
        let registry = WorkerRegistry::new();
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorker::new("http://replacement:8000".into(), WorkerType::Regular)
                .with_labels(HashMap::from([("model_id".into(), "model".into())])),
        );
        let current: Arc<dyn Worker> = Arc::new(
            BasicWorker::new(old.url().into(), WorkerType::Regular)
                .with_labels(HashMap::from([("model_id".into(), "model".into())])),
        );
        let id = registry.register(old);
        assert_eq!(registry.register(current.clone()), id);
        // Registering the same live object must not duplicate any index entry.
        registry.register(current.clone());
        for indexed in [
            registry.get_by_model_fast("model"),
            registry.get_by_model("model"),
            registry.get_by_type(&WorkerType::Regular),
            registry.get_by_connection(&ConnectionMode::Http),
        ] {
            assert_eq!(indexed.len(), 1);
            assert!(Arc::ptr_eq(&indexed[0], &current));
        }
    }

    #[test]
    fn replacement_moves_worker_out_of_old_metadata_indexes() {
        let registry = WorkerRegistry::new();
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorker::new("http://replacement:8000".into(), WorkerType::Regular)
                .with_labels(HashMap::from([("model_id".into(), "old-model".into())])),
        );
        let current: Arc<dyn Worker> = Arc::new(
            BasicWorker::with_connection_mode(
                old.url().into(),
                WorkerType::Decode,
                ConnectionMode::Grpc,
            )
            .with_labels(HashMap::from([("model_id".into(), "new-model".into())])),
        );
        let id = registry.register(old);
        assert_eq!(registry.register(current.clone()), id);
        assert!(!registry.has_model("old-model"));
        assert!(registry.get_by_model_fast("old-model").is_empty());
        assert!(registry.get_by_model("old-model").is_empty());
        assert!(registry.get_by_type(&WorkerType::Regular).is_empty());
        assert!(registry.get_by_connection(&ConnectionMode::Http).is_empty());
        for indexed in [
            registry.get_by_model_fast("new-model"),
            registry.get_by_model("new-model"),
            registry.get_by_type(&WorkerType::Decode),
            registry.get_by_connection(&ConnectionMode::Grpc),
        ] {
            assert_eq!(indexed.len(), 1);
            assert!(Arc::ptr_eq(&indexed[0], &current));
        }
        registry.remove(&id);
        assert!(registry.get_by_model_fast("new-model").is_empty());
        assert!(registry.get_by_type(&WorkerType::Decode).is_empty());
        assert!(registry.get_by_connection(&ConnectionMode::Grpc).is_empty());
    }

    fn registry_worker(
        url: &str,
        model: &str,
        role: WorkerType,
        mode: ConnectionMode,
    ) -> Arc<dyn Worker> {
        Arc::new(
            crate::core::BasicWorker::with_connection_mode(url.to_string(), role, mode)
                .with_labels(HashMap::from([("model_id".to_string(), model.to_string())])),
        )
    }

    #[test]
    fn register_with_previous_reports_replacement_and_keeps_each_index_current() {
        let registry = WorkerRegistry::new();
        let url = "http://replacement:8000";
        let old = registry_worker(url, "old-model", WorkerType::Regular, ConnectionMode::Http);
        let id = registry.register(old.clone());
        let current = registry_worker(
            url,
            "new-model",
            WorkerType::Prefill {
                bootstrap_port: Some(9000),
            },
            ConnectionMode::Grpc,
        );

        let registration = registry.register_with_previous(current.clone());
        assert_eq!(registration.worker_id, id);
        assert!(registration
            .previous
            .as_ref()
            .is_some_and(|previous| Arc::ptr_eq(previous, &old)));

        assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &current));
        assert!(Arc::ptr_eq(&registry.get_by_url(url).unwrap(), &current));
        for indexed in [
            registry.get_all(),
            registry.get_by_model("new-model"),
            registry.get_by_model_fast("new-model"),
            registry.get_by_type(&WorkerType::Prefill {
                bootstrap_port: Some(9000),
            }),
            registry.get_by_connection(&ConnectionMode::Grpc),
        ] {
            assert_eq!(indexed.len(), 1);
            assert!(Arc::ptr_eq(&indexed[0], &current));
        }
        assert!(!registry.has_model("old-model"));
        assert!(registry.get_by_type(&WorkerType::Regular).is_empty());
        assert!(registry.get_by_connection(&ConnectionMode::Http).is_empty());
    }

    #[test]
    fn replaying_registration_reports_no_replaced_object_and_no_duplicate_entries() {
        let registry = WorkerRegistry::new();
        let worker = registry_worker(
            "http://replay:8000",
            "model",
            WorkerType::Regular,
            ConnectionMode::Http,
        );
        let id = registry.register(worker.clone());

        let registration = registry.register_with_previous(worker.clone());
        assert_eq!(registration.worker_id, id);
        assert!(registration
            .previous
            .as_ref()
            .is_some_and(|previous| Arc::ptr_eq(previous, &worker)));
        for indexed in [
            registry.get_all(),
            registry.get_by_model("model"),
            registry.get_by_model_fast("model"),
            registry.get_by_type(&WorkerType::Regular),
            registry.get_by_connection(&ConnectionMode::Http),
        ] {
            assert_eq!(indexed.len(), 1);
            assert!(Arc::ptr_eq(&indexed[0], &worker));
        }
    }

    fn assert_load_sample(handle: &metrics_exporter_prometheus::PrometheusHandle, load: usize) {
        let sample = handle
            .render()
            .lines()
            .find(|line| line.starts_with("vllm_router_worker_load{"))
            .map(str::to_owned);
        assert_eq!(
            sample,
            Some(format!("vllm_router_worker_load{{worker=\"0\"}} {load}"))
        );
    }

    fn assert_samples(handle: &metrics_exporter_prometheus::PrometheusHandle, samples: &[&str]) {
        let scrape = handle.render();
        for sample in samples {
            assert!(
                scrape.lines().any(|s| s == *sample),
                "missing {sample} in {scrape}"
            );
        }
    }

    #[test]
    fn worker_load_series_stay_bounded_when_registered_urls_change() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let register = |n| {
            registry.register(Arc::new(BasicWorker::new(
                format!("http://worker-{n}"),
                WorkerType::Regular,
            )))
        };
        let mut ids: Vec<_> = (0..8).map(register).collect();
        for i in 0..64 {
            let id = &mut ids[i % 8];
            registry.remove(id).unwrap();
            *id = register(8 + i);
        }
        let (urls, slots) = registry.list_with_load_slots();
        assert_eq!(urls.len(), 8);
        for (slot, id) in ids.iter().enumerate() {
            assert_eq!(slots[registry.get(id).unwrap().url()], slot);
        }
        // Free several non-adjacent slots before registering in a different order.
        for i in [1, 5, 3] {
            registry.remove(&ids[i]).unwrap();
        }
        for i in [5, 3, 1] {
            register(72 + i);
        }
        let mut assigned: Vec<_> = registry.list_with_load_slots().1.into_values().collect();
        assigned.sort_unstable();
        assert_eq!(assigned, (0..8).collect::<Vec<_>>());
        assert_eq!(
            handle
                .render()
                .lines()
                .filter(|l| l.starts_with("vllm_router_worker_load{"))
                .count(),
            8
        );
    }

    #[test]
    fn conditional_removal_preserves_replacement_and_indices_on_role_mismatch() {
        let registry = WorkerRegistry::new();
        let url = "http://worker";
        let id = registry.register(registry_worker(
            url,
            "prefill-model",
            WorkerType::Prefill {
                bootstrap_port: Some(1234),
            },
            ConnectionMode::Grpc,
        ));
        let decoder = registry_worker(
            url,
            "decode-model",
            WorkerType::Decode,
            ConnectionMode::Http,
        );
        assert_eq!(registry.register(decoder.clone()), id);
        let revision = registry.revision();

        let removed = registry.remove_by_url_if(url, |worker| {
            matches!(worker.worker_type(), WorkerType::Prefill { .. })
        });
        assert!(removed.is_none());
        assert_eq!(registry.revision(), revision);
        assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &decoder));
        assert!(Arc::ptr_eq(&registry.get_by_url(url).unwrap(), &decoder));
        for workers in [
            registry.get_all(),
            registry.get_by_model("decode-model"),
            registry.get_by_model_fast("decode-model"),
            registry.get_by_type(&WorkerType::Decode),
            registry.get_by_connection(&ConnectionMode::Http),
        ] {
            assert_eq!(workers.len(), 1);
            assert!(Arc::ptr_eq(&workers[0], &decoder));
        }

        assert!(Arc::ptr_eq(
            &registry
                .remove_by_url_if(url, |worker| worker.worker_type() == WorkerType::Decode)
                .unwrap(),
            &decoder,
        ));
        assert!(registry.revision() > revision);
        assert!(registry.get_all().is_empty());
        assert!(registry.get_by_type(&WorkerType::Decode).is_empty());
        assert!(registry.get_by_connection(&ConnectionMode::Http).is_empty());
        assert!(!registry.has_model("decode-model"));
    }

    #[test]
    fn conditional_removal_checks_current_role_during_concurrent_replacement() {
        let registry = Arc::new(WorkerRegistry::new());
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let writer_registry = registry.clone();
        let writer_barrier = barrier.clone();
        let writer = std::thread::spawn(move || {
            writer_barrier.wait();
            for _ in 0..500 {
                for role in [
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                    WorkerType::Decode,
                ] {
                    writer_registry.register(registry_worker(
                        "http://worker",
                        "model",
                        role,
                        ConnectionMode::Http,
                    ));
                }
            }
        });
        barrier.wait();
        for _ in 0..1000 {
            if let Some(removed) = registry.remove_by_url_if("http://worker", |worker| {
                matches!(worker.worker_type(), WorkerType::Prefill { .. })
            }) {
                assert!(matches!(removed.worker_type(), WorkerType::Prefill { .. }));
            }
        }
        writer.join().unwrap();
        assert_eq!(
            registry.get_by_url("http://worker").unwrap().worker_type(),
            WorkerType::Decode
        );
        assert_eq!(registry.get_by_type(&WorkerType::Decode).len(), 1);
        assert_eq!(registry.get_by_model_fast("model").len(), 1);
    }

    #[test]
    fn worker_load_gauge_is_published_at_registration() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let worker = Arc::new(BasicWorker::new(
            "http://lifecycle:8000".into(),
            WorkerType::Regular,
        ));

        registry.register(worker.clone());
        assert_load_sample(&handle, 0);
        worker.increment_load();
        registry.register(worker.clone());
        assert_eq!(worker.load(), 1);
        assert_load_sample(&handle, 1);
    }

    #[test]
    fn replacement_gauge_counts_both_worker_generations() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let old = Arc::new(BasicWorker::new(
            "http://lifecycle:8000".into(),
            WorkerType::Regular,
        ));
        let old_clone = old.as_ref().clone();
        let id = registry.register(old.clone());
        old.increment_load();
        let current = Arc::new(BasicWorker::new(old.url().into(), WorkerType::Regular));
        assert_eq!(registry.register(current.clone()), id);
        current.increment_load();
        current.increment_load();
        assert_load_sample(&handle, 3);

        old_clone.decrement_load();
        assert_eq!(old.load(), 0);
        assert_load_sample(&handle, 2);
        old.increment_load();
        assert_eq!(old.load(), 1);
        assert_load_sample(&handle, 3);
        old.reset_load();
        assert_eq!(old.load(), 0);
        assert_load_sample(&handle, 2);

        current.decrement_load();
        current.decrement_load();
        assert_load_sample(&handle, 0);
    }

    #[test]
    fn removed_worker_cannot_publish_after_url_is_registered_again() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let old = Arc::new(BasicWorker::new(
            "http://lifecycle:8000".into(),
            WorkerType::Regular,
        ));
        registry.register(old.clone());
        old.increment_load();
        let replacement = Arc::new(BasicWorker::new(old.url().into(), WorkerType::Regular));
        registry.register(replacement.clone());
        replacement.increment_load();
        assert_load_sample(&handle, 2);
        registry.remove_by_url(old.url()).unwrap();
        assert_load_sample(&handle, 0);
        let current = Arc::new(BasicWorker::new(old.url().into(), WorkerType::Regular));
        registry.register(current.clone());
        current.increment_load();
        old.decrement_load();
        replacement.decrement_load();
        assert_eq!(old.load(), 0);
        assert_load_sample(&handle, 1);
    }

    // A third-party wrapper implementing just the required Worker methods.
    #[derive(Debug)]
    struct WorkerWithoutLoadState(BasicWorker);

    #[async_trait::async_trait]
    impl Worker for WorkerWithoutLoadState {
        fn url(&self) -> &str {
            self.0.url()
        }

        fn worker_type(&self) -> WorkerType {
            self.0.worker_type()
        }

        fn connection_mode(&self) -> ConnectionMode {
            self.0.connection_mode()
        }

        fn is_healthy(&self) -> bool {
            self.0.is_healthy()
        }

        fn set_healthy(&self, healthy: bool) {
            self.0.set_healthy(healthy)
        }

        async fn check_health_async(&self) -> WorkerResult<()> {
            self.0.check_health_async().await
        }

        fn load(&self) -> usize {
            self.0.load()
        }

        fn increment_load(&self) {
            self.0.increment_load()
        }

        fn decrement_load(&self) {
            self.0.decrement_load()
        }

        fn processed_requests(&self) -> usize {
            self.0.processed_requests()
        }

        fn increment_processed(&self) {
            self.0.increment_processed()
        }

        fn metadata(&self) -> &WorkerMetadata {
            self.0.metadata()
        }

        fn circuit_breaker(&self) -> &CircuitBreaker {
            self.0.circuit_breaker()
        }
    }

    #[test]
    fn custom_worker_without_load_state_is_routable_but_unbound() {
        for mode in [WorkerMetricLabel::Slot, WorkerMetricLabel::Url] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let registry = WorkerRegistry::with_metric_label(mode);
            let url = "http://custom:8000";
            registry.register(Arc::new(WorkerWithoutLoadState(BasicWorker::new(
                url.into(),
                WorkerType::Regular,
            ))));

            let (urls, slots) = registry.list_with_load_slots();
            assert_eq!(urls, [url]);
            assert!(slots.is_empty());
            let worker = registry.get_by_url(url).unwrap();
            worker.increment_load();
            worker.record_processed_policy_decision("round_robin");
            worker.record_outcome(true);

            assert_samples(
                &handle,
                &[
                    r#"vllm_router_processed_requests_total{worker="unregistered"} 1"#,
                    r#"vllm_router_policy_decisions_total{policy="round_robin",worker="unregistered"} 1"#,
                    r#"vllm_router_cb_outcomes_total{worker="unregistered",outcome="success"} 1"#,
                    "vllm_router_unbound_worker_events_total 2",
                ],
            );
            let scrape = handle.render();
            for gauge in [
                "worker_load",
                "running_requests",
                "worker_health",
                "cb_state",
            ] {
                assert!(
                    !scrape.contains(&format!("vllm_router_{gauge}{{")),
                    "{scrape}"
                );
            }
        }
    }

    #[test]
    fn only_unbound_traffic_counts_as_a_missing_binding() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let worker = Arc::new(BasicWorker::new(
            "http://worker".into(),
            WorkerType::Regular,
        ));
        worker.set_healthy(true);
        worker.record_policy_decision("kv_aware");
        worker.record_outcome(true);
        let id = registry.register(worker.clone());
        worker.record_processed_policy_decision("round_robin");
        registry.remove(&id).unwrap();
        worker.record_outcome(false);
        worker.record_policy_decision("kv_aware");
        let discovered = BasicWorker::new("http://discovered".into(), WorkerType::Decode)
            .with_discovery_metrics();
        discovered.record_policy_decision("kv_aware");
        discovered.record_outcome(true);
        assert!(handle
            .render()
            .lines()
            .any(|line| line == "vllm_router_unbound_worker_events_total 2"));
    }

    #[test]
    fn retired_generation_cannot_enable_running_gauge() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let worker = || Arc::new(BasicWorker::new("http://same".into(), WorkerType::Regular));
        let retired = worker();
        let current = worker();
        registry.register(retired.clone());
        registry.register(current.clone());
        retired.load_state().unwrap().track_running_requests();
        current.increment_load();
        assert!(!handle.render().contains("vllm_router_running_requests"));
        current.load_state().unwrap().track_running_requests();
        assert!(handle
            .render()
            .contains(r#"vllm_router_running_requests{worker="0"} 1"#));
    }

    #[test]
    fn replacement_with_independent_breaker_keeps_shared_load_only() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let old = Arc::new(
            BasicWorker::new("http://same".into(), WorkerType::Regular)
                .with_circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                }),
        );
        registry.register(old.clone());
        old.increment_load();
        let current = Arc::new(
            old.as_ref()
                .clone()
                .with_circuit_breaker_config(Default::default()),
        );
        registry.register(current.clone());
        old.record_outcome(false);
        assert_samples(
            &handle,
            &[
                r#"vllm_router_cb_state{worker="0"} 0"#,
                r#"vllm_router_cb_outcomes_total{worker="unregistered",outcome="failure"} 1"#,
            ],
        );
        assert_eq!(current.load(), 1);
        assert_load_sample(&handle, 1);
        old.decrement_load();
        assert_load_sample(&handle, 0);
    }

    #[test]
    fn dropping_registry_retires_vacant_and_reused_slots() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let worker = |url: &str| Arc::new(BasicWorker::new(url.into(), WorkerType::Regular));
        let old = worker("http://old");
        registry.register(old.clone());
        let spare = worker("http://spare");
        registry.register(spare.clone());
        spare.increment_load();
        spare.load_state().unwrap().track_running_requests();
        drop(registry);

        let next = WorkerRegistry::new();
        next.register(worker("http://new"));
        old.increment_load();
        old.set_healthy(false);
        assert_samples(
            &handle,
            &[
                r#"vllm_router_worker_load{worker="0"} 0"#,
                r#"vllm_router_worker_health{worker="0"} 1"#,
                r#"vllm_router_worker_load{worker="1"} 0"#,
                r#"vllm_router_running_requests{worker="1"} 0"#,
                r#"vllm_router_worker_health{worker="1"} NaN"#,
                r#"vllm_router_cb_state{worker="1"} NaN"#,
            ],
        );
    }

    #[test]
    fn slot_status_survives_replacement_and_late_completions() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let worker = |url: &str| {
            Arc::new(
                BasicWorker::new(url.into(), WorkerType::Regular).with_circuit_breaker_config(
                    CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..CircuitBreakerConfig::default()
                    },
                ),
            )
        };
        let check = |samples: &[&str]| assert_samples(&handle, samples);
        let old = worker("http://first");
        registry.register(old.clone());
        old.increment_load();
        old.load_state().unwrap().track_running_requests();
        old.set_healthy(false);
        old.record_outcome(false);
        check(&[
            r#"vllm_router_worker_health{worker="0"} 0"#,
            r#"vllm_router_cb_state{worker="0"} 1"#,
            r#"vllm_router_cb_state_transitions_total{worker="0",from="closed",to="open"} 1"#,
            r#"vllm_router_running_requests{worker="0"} 1"#,
        ]);

        let current = worker(old.url());
        registry.register(current.clone());
        current.increment_load();
        check(&[r#"vllm_router_running_requests{worker="0"} 2"#]);
        old.set_healthy(false);
        old.record_outcome(false);
        old.decrement_load();
        check(&[
            r#"vllm_router_worker_health{worker="0"} 1"#,
            r#"vllm_router_cb_state{worker="0"} 0"#,
            r#"vllm_router_cb_outcomes_total{worker="unregistered",outcome="failure"} 1"#,
            r#"vllm_router_running_requests{worker="0"} 1"#,
        ]);

        registry.remove_by_url(current.url()).unwrap();
        check(&[
            r#"vllm_router_worker_health{worker="0"} NaN"#,
            r#"vllm_router_cb_state{worker="0"} NaN"#,
            r#"vllm_router_running_requests{worker="0"} 0"#,
        ]);
        let next = worker("http://second");
        registry.register(next.clone());
        next.increment_load();
        next.load_state().unwrap().track_running_requests();
        current.decrement_load();
        current.set_healthy(false);
        current.record_outcome(false);
        check(&[
            r#"vllm_router_worker_health{worker="0"} 1"#,
            r#"vllm_router_cb_state{worker="0"} 0"#,
            r#"vllm_router_running_requests{worker="0"} 1"#,
            r#"vllm_router_cb_state_transitions_total{worker="unregistered",from="closed",to="open"} 1"#,
        ]);
    }

    #[test]
    fn policy_decisions_reuse_slots_across_worker_churn() {
        use crate::policies::{
            LeastLoadPolicy, LoadBalancingPolicy, PowerOfTwoPolicy, RoundRobinPolicy,
        };

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let power = PowerOfTwoPolicy::new();
        let round_robin = RoundRobinPolicy::new();
        let select = |workers: &[Arc<dyn Worker>]| {
            assert_eq!(power.select_worker(workers, None), Some(0));
            assert_eq!(round_robin.select_worker(workers, None), Some(0));
        };
        let worker = |i| {
            Arc::new(BasicWorker::new(
                format!("http://worker-{i}"),
                WorkerType::Regular,
            )) as Arc<dyn Worker>
        };
        let retired = worker(0);
        for w in std::iter::once(retired.clone()).chain((1..32).map(worker)) {
            let id = registry.register(w.clone());
            select(&[w]);
            registry.remove(&id).unwrap();
        }
        // A retired handle must not increment the new owner's counters.
        let busy = worker(32);
        registry.register(busy.clone());
        select(&[retired]);
        assert!(power.select_worker(&[], None).is_none());

        // Least-load must label the selected worker, even when it is not slot zero.
        busy.increment_load();
        let idle = worker(33);
        registry.register(idle.clone());
        assert_eq!(
            LeastLoadPolicy::new().select_worker(&[busy, idle], None),
            Some(1)
        );
        let rendered = handle.render();
        let mut series: Vec<_> = rendered
            .lines()
            .filter(|line| {
                line.starts_with("vllm_router_policy_decisions_total{")
                    || line.starts_with("vllm_router_processed_requests_total{")
            })
            .collect();
        series.sort_unstable();
        assert_eq!(
            series,
            [
                r#"vllm_router_policy_decisions_total{policy="least_load",worker="1"} 1"#,
                r#"vllm_router_policy_decisions_total{policy="power_of_two",worker="0"} 32"#,
                r#"vllm_router_policy_decisions_total{policy="power_of_two",worker="unregistered"} 1"#,
                r#"vllm_router_policy_decisions_total{policy="round_robin",worker="0"} 32"#,
                r#"vllm_router_policy_decisions_total{policy="round_robin",worker="unregistered"} 1"#,
                r#"vllm_router_processed_requests_total{worker="0"} 64"#,
                r#"vllm_router_processed_requests_total{worker="1"} 1"#,
                r#"vllm_router_processed_requests_total{worker="unregistered"} 2"#,
            ]
        );
    }

    #[test]
    fn concurrent_registrations_share_one_load_gauge() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|_| {
                let worker = BasicWorker::new("http://lifecycle:8000".into(), WorkerType::Regular);
                worker.increment_load();
                Arc::new(worker) as Arc<dyn Worker>
            })
            .collect();
        let start = std::sync::Barrier::new(workers.len());
        std::thread::scope(|scope| {
            for worker in &workers {
                scope.spawn(|| {
                    metrics::with_local_recorder(&recorder, || {
                        start.wait();
                        registry.register(worker.clone());
                    })
                });
            }
        });
        assert_eq!(registry.get_all().len(), 1);
        assert_load_sample(&handle, workers.len());
        let current = registry.get_by_url("http://lifecycle:8000").unwrap();
        let mut remaining = workers.len();
        for worker in &workers {
            if !Arc::ptr_eq(worker, &current) {
                worker.decrement_load();
                assert_eq!(worker.load(), 0);
                remaining -= 1;
                assert_load_sample(&handle, remaining);
            }
        }
        current.decrement_load();
        assert_load_sample(&handle, 0);
    }

    #[test]
    fn retired_dp_worker_cannot_overwrite_new_worker_load_gauge() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        let old = Arc::new(crate::core::DPAwareWorker::new(
            "http://lifecycle:8000".into(),
            0,
            2,
            WorkerType::Decode,
        ));
        registry.register(old.clone());
        old.increment_load();
        let current = Arc::new(crate::core::DPAwareWorker::new(
            "http://lifecycle:8000".into(),
            0,
            2,
            WorkerType::Decode,
        ));
        registry.register(current.clone());
        current.increment_load();
        current.increment_load();
        old.decrement_load();
        assert_eq!(old.load(), 0);
        assert!(handle
            .render()
            .lines()
            .any(|line| line == "vllm_router_worker_load{worker=\"0\"} 2"));
    }

    #[test]
    fn prefill_workers_follow_registration_order() {
        let registry = WorkerRegistry::new();
        for (url, port) in [("http://z", Some(2u16)), ("http://a", Some(1))] {
            registry.register(Arc::new(BasicWorker::new(
                url.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: port,
                },
            )));
        }
        let urls: Vec<_> = registry
            .get_prefill_workers()
            .iter()
            .map(|worker| worker.url().to_string())
            .collect();
        assert_eq!(urls, ["http://z", "http://a"]);
    }

    #[test]
    fn test_worker_registry() {
        let registry = WorkerRegistry::new();

        // Create a worker with labels
        let mut labels = HashMap::new();
        labels.insert("model_id".to_string(), "llama-3-8b".to_string());
        labels.insert("priority".to_string(), "50".to_string());
        labels.insert("cost".to_string(), "0.8".to_string());

        let worker = WorkerFactory::create_regular_with_labels(
            "http://worker1:8080".to_string(),
            labels,
            CircuitBreakerConfig::default(),
        );

        // Register worker (WorkerFactory returns Box<dyn Worker>, convert to Arc)
        let worker_id = registry.register(Arc::from(worker));

        // Verify registration
        assert!(registry.get(&worker_id).is_some());
        assert!(registry.get_by_url("http://worker1:8080").is_some());
        assert_eq!(registry.get_by_model("llama-3-8b").len(), 1);
        assert_eq!(registry.get_by_type(&WorkerType::Regular).len(), 1);
        assert_eq!(registry.get_by_connection(&ConnectionMode::Http).len(), 1);

        // Test stats
        let stats = registry.stats();
        assert_eq!(stats.total_workers, 1);
        assert_eq!(stats.total_models, 1);

        // Remove worker
        registry.remove(&worker_id);
        assert!(registry.get(&worker_id).is_none());
    }

    #[test]
    fn test_model_index_fast_lookup() {
        let registry = WorkerRegistry::new();

        // Create workers for different models
        let mut labels1 = HashMap::new();
        labels1.insert("model_id".to_string(), "llama-3".to_string());
        let worker1 = WorkerFactory::create_regular_with_labels(
            "http://worker1:8080".to_string(),
            labels1,
            CircuitBreakerConfig::default(),
        );

        let mut labels2 = HashMap::new();
        labels2.insert("model_id".to_string(), "llama-3".to_string());
        let worker2 = WorkerFactory::create_regular_with_labels(
            "http://worker2:8080".to_string(),
            labels2,
            CircuitBreakerConfig::default(),
        );

        let mut labels3 = HashMap::new();
        labels3.insert("model_id".to_string(), "gpt-4".to_string());
        let worker3 = WorkerFactory::create_regular_with_labels(
            "http://worker3:8080".to_string(),
            labels3,
            CircuitBreakerConfig::default(),
        );

        // Register workers
        registry.register(Arc::from(worker1));
        registry.register(Arc::from(worker2));
        registry.register(Arc::from(worker3));

        // Test get_by_model_fast for llama-3
        let llama_workers = registry.get_by_model_fast("llama-3");
        assert_eq!(llama_workers.len(), 2);
        let urls: Vec<String> = llama_workers.iter().map(|w| w.url().to_string()).collect();
        assert!(urls.contains(&"http://worker1:8080".to_string()));
        assert!(urls.contains(&"http://worker2:8080".to_string()));

        // Test get_by_model_fast for gpt-4
        let gpt_workers = registry.get_by_model_fast("gpt-4");
        assert_eq!(gpt_workers.len(), 1);
        assert_eq!(gpt_workers[0].url(), "http://worker3:8080");

        // Test get_by_model_fast for non-existent model
        let unknown_workers = registry.get_by_model_fast("unknown-model");
        assert_eq!(unknown_workers.len(), 0);

        // Test that both get_by_model and get_by_model_fast return same results
        let llama_workers_slow = registry.get_by_model("llama-3");
        assert_eq!(llama_workers.len(), llama_workers_slow.len());

        // Test removal updates the model index
        registry.remove_by_url("http://worker1:8080");
        let llama_workers_after = registry.get_by_model_fast("llama-3");
        assert_eq!(llama_workers_after.len(), 1);
        assert_eq!(llama_workers_after[0].url(), "http://worker2:8080");
    }
}
