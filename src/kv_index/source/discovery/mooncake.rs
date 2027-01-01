//! Attach Store pools to verified worker ranks and retain their shared indexes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::{Mutex, RwLock};
use tracing::{info, warn};

use super::{
    split_worker_rank, CacheKey, InstalledWorkers, KvIndexSupervisor, LayoutWorkerProvider,
};
use crate::config::StaticKvEventSources;
use crate::kv_index::source::events::mooncake_store::{MooncakeKvEventAdapter, PoolSource};
use crate::kv_index::{
    CacheCapabilities, KvBlockIndexer, MooncakePoolConfig, PoolAccess, SourceBinding,
};

pub(super) struct MooncakeRegistry {
    pub(super) endpoint: String,
    ctx: Arc<zmq::Context>,
    configured: HashMap<String, Vec<MooncakePoolConfig>>,
    adapter: Mutex<Option<Arc<MooncakeKvEventAdapter>>>,
}

/// Retain an index identity until its Store projection is retired.
pub(in crate::kv_index) struct StoreIndexPin {
    installed: Weak<InstalledWorkers>,
    key: CacheKey,
}

impl StoreIndexPin {
    fn new(installed: &Arc<InstalledWorkers>, key: &CacheKey, index: &Arc<KvBlockIndexer>) -> Self {
        let pinned = installed.acquire_identity(key);
        debug_assert!(Arc::ptr_eq(&pinned, index));
        Self {
            installed: Arc::downgrade(installed),
            key: key.clone(),
        }
    }
}

impl Drop for StoreIndexPin {
    fn drop(&mut self) {
        if let Some(installed) = self.installed.upgrade() {
            installed.release_identity(&self.key);
        }
    }
}

impl PoolAccess {
    pub(in crate::kv_index) fn conflicts_with(&self, other: &Self) -> bool {
        self.backend_id == other.backend_id
            && self.tenant_id == other.tenant_id
            && self.data_master != other.data_master
    }
}

impl KvIndexSupervisor {
    pub(super) fn attach_mooncake(
        &self,
        key: &CacheKey,
        capabilities: &CacheCapabilities,
        worker_url: &str,
        mut binding: SourceBinding,
    ) -> SourceBinding {
        if let Some(registry) = &self.mooncake {
            binding.pool_access = Some(RwLock::new(registry.bind(
                &self.installed,
                key,
                worker_url,
                &binding,
                capabilities,
            )));
        }
        binding
    }
}

impl MooncakeRegistry {
    pub(super) fn new(
        endpoint: String,
        ctx: Arc<zmq::Context>,
        sources: &HashMap<String, StaticKvEventSources>,
    ) -> Self {
        Self {
            endpoint,
            ctx,
            configured: sources
                .iter()
                .map(|(worker, source)| {
                    let pools = source
                        .hybrid
                        .as_ref()
                        .map(|layout| layout.mooncake_pools.clone())
                        .unwrap_or_default();
                    (worker.clone(), pools)
                })
                .collect(),
            adapter: Mutex::default(),
        }
    }

    pub(super) fn refresh(
        &self,
        installed: &Arc<InstalledWorkers>,
        worker_url: &str,
        provider: &Arc<LayoutWorkerProvider>,
        previous: &CacheCapabilities,
        observed: &CacheCapabilities,
    ) {
        let mut changed = provider
            .indexes
            .values()
            .filter_map(|binding| {
                let access = binding.pool_access.as_ref()?;
                let rank = binding.target.dp_rank;
                (Self::reported_access(previous, rank) != Self::reported_access(observed, rank)
                    && self.operator_pools(worker_url, rank).is_empty())
                .then_some((binding, access))
            })
            .peekable();
        if changed.peek().is_none() {
            return;
        }
        // Retirement or shutdown cannot release this identity during rebinding.
        let workers = installed.workers.lock();
        let Some(current) = workers.get(worker_url).filter(|current| {
            Arc::ptr_eq(&current.provider, provider) && current.active.load(Ordering::Acquire)
        }) else {
            return;
        };
        let mut state = provider.lifecycle.state.lock();
        state.pool_grant.store(false, Ordering::Release);
        for (binding, access) in changed {
            let pools = self.bind(installed, &current.key, worker_url, binding, observed);
            *access.write() = pools;
        }
        state.pool_grant = Arc::new(AtomicBool::new(true));
    }

    fn bind(
        &self,
        installed: &Arc<InstalledWorkers>,
        key: &CacheKey,
        worker_url: &str,
        binding: &SourceBinding,
        capabilities: &CacheCapabilities,
    ) -> Vec<Arc<PoolSource>> {
        let rank = binding.target.dp_rank;
        let pools = self.operator_pools(worker_url, rank);
        let reported = pools
            .is_empty()
            .then(|| Self::reported_access(capabilities, rank))
            .flatten();
        let mut bound = Vec::new();
        for (namespace, access) in pools
            .iter()
            .map(|pool| (pool.namespace.as_deref(), &pool.access))
            .chain(reported.map(|access| (None, access)))
        {
            // Operator aliases remain authoritative even after idle eviction.
            if self
                .configured
                .values()
                .flatten()
                .any(|pool| pool.access.conflicts_with(access))
            {
                warn!(
                    worker_url,
                    rank, "conflicting Mooncake data Masters for one backend and tenant"
                );
                continue;
            }
            // Validate against the same rank layout used for lookups.
            let groups_match = binding.accepts_pool(access);
            let namespace_matches = namespace.is_none_or(|name| {
                !name.is_empty() && binding.adapters.iter().any(|(adapter, _)| adapter == name)
            });
            if !groups_match || !namespace_matches {
                warn!(
                    worker_url,
                    rank, "Mooncake pool does not match the verified cache layout"
                );
                continue;
            }
            if binding.partial_hash_hits && !binding.supports_partial_store_restore(access) {
                info!(
                    worker_url,
                    rank,
                    backend = %access.backend_id,
                    "Mooncake pool layout uses whole-block Store restore boundaries"
                );
            }
            let shared = self.adapter().and_then(|adapter| {
                adapter.register(
                    access.clone(),
                    binding.index.clone(),
                    namespace.map(str::to_owned),
                    binding.max_entries,
                    Some(StoreIndexPin::new(installed, key, &binding.index)),
                )
            });
            match shared {
                Ok(source) => bound.push(source),
                Err(error) => warn!(
                    worker_url,
                    rank, error, "Mooncake pool registration rejected"
                ),
            }
        }
        bound
    }

    /// The event publisher's configured backend ID must name the worker's
    /// data Master. Arbitrary backend aliases require an operator declaration.
    fn reported_access(capabilities: &CacheCapabilities, rank: u32) -> Option<&PoolAccess> {
        capabilities
            .rank_capability(rank)?
            .mooncake_store
            .as_ref()
            .filter(|pool| pool.data_master == pool.backend_id)
    }

    /// Explicit operator bindings take precedence over automatic discovery.
    fn operator_pools(&self, worker_url: &str, rank: u32) -> &[MooncakePoolConfig] {
        if self.configured.is_empty() {
            return &[];
        }
        let (base, _) = split_worker_rank(worker_url);
        let ranked = format!("{base}@{rank}");
        self.configured
            .get(&ranked)
            .or_else(|| self.configured.get(worker_url))
            .or_else(|| self.configured.get(base))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    fn adapter(&self) -> Result<Arc<MooncakeKvEventAdapter>, String> {
        let mut slot = self.adapter.lock();
        if let Some(adapter) = slot.as_ref() {
            return Ok(adapter.clone());
        }
        let adapter = MooncakeKvEventAdapter::start(&self.endpoint, self.ctx.clone())?;
        info!(endpoint = %self.endpoint, "subscribing to Mooncake Store events");
        *slot = Some(adapter.clone());
        Ok(adapter)
    }

    pub(super) fn clear(&self) {
        *self.adapter.lock() = None;
    }
}
