//! Router-side ownership of Conductor registrations.
//!
//! Both colocated and P/D routers perform the same three operations: register a
//! worker's event sources, retire them when the worker disappears, and replay
//! whatever a restarted Conductor forgot. They also share one bookkeeping rule:
//! the instance id used for removal must be the one that was registered. This
//! module keeps that state in one place.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{Runtime, SourceRegistration};
use crate::kv_index::source::discovery::WorkerKvInfo;

/// Pair one worker's live event endpoints with their optional replay
/// endpoints, preserving the per-rank position (a compacted list would shift
/// replay endpoints onto the wrong rank).
pub fn event_source_pairs(
    endpoints: &[String],
    replay_endpoints: Option<&[String]>,
) -> Vec<(String, Option<String>)> {
    endpoints
        .iter()
        .enumerate()
        .map(|(index, endpoint)| {
            (
                endpoint.clone(),
                replay_endpoints.and_then(|replay| replay.get(index).cloned()),
            )
        })
        .collect()
}

/// Turn a worker's discovered identity and event endpoints into one registration
/// per data-parallel rank.
pub fn registrations_for(
    info: &WorkerKvInfo,
    sources: &[(String, Option<String>)],
    publisher: super::PublisherKind,
) -> Result<Vec<SourceRegistration>, String> {
    let Some(cache_key) = &info.cache_key else {
        return Err(format!(
            "{}: no cache identity, cannot register with Conductor",
            info.instance_id
        ));
    };
    if sources.is_empty() {
        return Err(format!(
            "{}: no event endpoints, cannot register with Conductor",
            info.instance_id
        ));
    }
    // `sources[i]` belongs to `ranks[i]`. The enumerate index is not the rank:
    // a P/D worker may declare one endpoint at rank N.
    let ranks: Vec<u32> = if info.ranks.is_empty() {
        (0..sources.len() as u32).collect()
    } else {
        info.ranks.clone()
    };
    let mut registrations = Vec::with_capacity(sources.len());
    for (slot, (endpoint, replay_endpoint)) in sources.iter().enumerate() {
        let Some(&dp_rank) = ranks.get(slot) else {
            continue;
        };
        registrations.push(SourceRegistration {
            instance_id: info.instance_id.clone(),
            model: cache_key.model.to_string(),
            block_size: cache_key.block_size,
            dp_rank,
            endpoint: endpoint.clone(),
            replay_endpoint: replay_endpoint.clone(),
            publisher,
        });
    }
    if registrations.is_empty() {
        return Err(format!(
            "{}: event endpoints outnumber the declared ranks",
            info.instance_id
        ));
    }
    Ok(registrations)
}

/// The registrations one router owns with one Conductor, plus the base-URL
/// bookkeeping removal needs and the next reconcile deadline.
#[derive(Debug)]
pub struct ExternalRegistrations {
    runtime: Arc<Runtime>,
    /// `worker base URL -> instance id` for every worker this router has tried
    /// to register. Kept even after a partial failure: the placement remembers
    /// the desired ranks and reconciliation retries them.
    instances: Mutex<HashMap<String, String>>,
    next_reconcile: Mutex<Option<Instant>>,
}

impl ExternalRegistrations {
    pub fn new(runtime: Arc<Runtime>) -> Self {
        Self {
            runtime,
            instances: Mutex::new(HashMap::new()),
            next_reconcile: Mutex::new(None),
        }
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Register one worker's sources. Returns per-source failures; the caller
    /// logs them. The base URL is recorded once a registration was attempted,
    /// so removing the worker retires exactly the instance it created.
    pub fn register(
        &self,
        base_url: &str,
        info: &WorkerKvInfo,
        sources: &[(String, Option<String>)],
    ) -> Vec<String> {
        let registrations = match registrations_for(info, sources, super::PublisherKind::Vllm) {
            Ok(registrations) => registrations,
            Err(error) => return vec![error],
        };
        let instance_id = info.instance_id.clone();
        let failures = self.runtime.register_sources(&registrations);
        self.instances
            .lock()
            .insert(base_url.to_owned(), instance_id);
        failures
    }

    /// Retire the instance a worker produced, once no target of that worker
    /// remains. Removal failures stay pending inside the placement and are
    /// retried by reconciliation.
    pub fn remove(&self, base_url: &str) -> Vec<String> {
        let Some(instance_id) = self.instances.lock().remove(base_url) else {
            return Vec::new();
        };
        self.runtime.placement.unregister_instance(&instance_id)
    }

    /// Re-register forgotten sources at most once per configured interval. The
    /// P/D refresh loop already ticks periodically, so its heartbeat rides on
    /// that loop instead of spawning a second timer.
    pub fn reconcile_if_due(&self) {
        let interval: Duration = self.runtime.reconcile_interval;
        if interval.is_zero() {
            return;
        }
        let now = Instant::now();
        {
            let mut next = self.next_reconcile.lock();
            if next.is_some_and(|at| now < at) {
                return;
            }
            *next = Some(now + interval);
        }
        match self.runtime.placement.reconcile() {
            Ok(0) => {}
            Ok(restored) => tracing::warn!(
                restored,
                "conductor reconciliation re-registered forgotten sources"
            ),
            Err(error) => tracing::warn!(%error, "conductor reconciliation failed"),
        }
    }
}
