//! Attach Store pools to verified worker ranks and retain their shared indexes.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use tracing::{info, warn};

use super::{split_worker_rank, CacheKey, InstalledWorkers, KvIndexSupervisor};
use crate::config::StaticKvEventSources;
use crate::kv_index::source::events::mooncake_store::MooncakeKvEventAdapter;
use crate::kv_index::{
    CacheCapabilities, KvBlockIndexer, MooncakePoolConfig, PoolAccess, SourceBinding,
};

#[derive(Default)]
pub(super) struct MooncakeRegistry {
    pub(super) endpoint: Option<String>,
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
        let Some(endpoint) = self.mooncake.endpoint.as_deref() else {
            return binding;
        };
        let rank = binding.target.dp_rank;
        let mut pools = MooncakeRegistry::operator_pools(&self.static_sources, worker_url, rank);
        if pools.is_empty() {
            if let Some(access) = capabilities
                .rank_capability(rank)
                .and_then(MooncakeRegistry::reported_access)
            {
                pools.push(MooncakePoolConfig {
                    namespace: None,
                    access: access.clone(),
                });
            }
        }
        for pool in pools {
            // Operator aliases remain authoritative even after idle eviction.
            if self
                .static_sources
                .values()
                .filter_map(|source| source.hybrid.as_ref())
                .flat_map(|layout| &layout.mooncake_pools)
                .any(|configured| configured.access.conflicts_with(&pool.access))
            {
                warn!(
                    worker_url,
                    rank, "conflicting Mooncake data Masters for one backend and tenant"
                );
                continue;
            }
            // Validate against the same rank layout used for lookups.
            let groups_match = binding.accepts_pool(&pool.access);
            let namespace_matches = pool.namespace.as_deref().is_none_or(|name| {
                !name.is_empty() && binding.adapters.iter().any(|(adapter, _)| adapter == name)
            });
            if !groups_match || !namespace_matches {
                warn!(
                    worker_url,
                    rank, "Mooncake pool does not match the verified cache layout"
                );
                continue;
            }
            if binding.partial_hash_hits && !binding.supports_partial_store_restore(&pool.access) {
                info!(
                    worker_url,
                    rank,
                    backend = %pool.access.backend_id,
                    "Mooncake pool layout uses whole-block Store restore boundaries"
                );
            }
            let shared = self
                .mooncake
                .adapter(endpoint, &self.ctx)
                .and_then(|adapter| {
                    adapter.register(
                        pool.access,
                        binding.index.clone(),
                        pool.namespace,
                        binding.max_entries,
                        Some(StoreIndexPin::new(&self.installed, key, &binding.index)),
                    )
                });
            match shared {
                Ok(source) => binding.pool_access.push(source),
                Err(error) => warn!(
                    worker_url,
                    rank, error, "Mooncake pool registration rejected"
                ),
            }
        }
        binding
    }
}

impl MooncakeRegistry {
    /// The event publisher's configured backend ID must name the worker's
    /// data Master. Arbitrary backend aliases require an operator declaration.
    fn reported_access(rank: &crate::kv_index::RankCapability) -> Option<&PoolAccess> {
        rank.mooncake_store
            .as_ref()
            .filter(|pool| pool.data_master == pool.backend_id)
    }

    /// Explicit operator bindings take precedence over automatic discovery.
    fn operator_pools(
        sources: &HashMap<String, StaticKvEventSources>,
        worker_url: &str,
        rank: u32,
    ) -> Vec<MooncakePoolConfig> {
        let (base, _) = split_worker_rank(worker_url);
        let ranked = format!("{base}@{rank}");
        sources
            .get(&ranked)
            .or_else(|| sources.get(worker_url))
            .or_else(|| sources.get(base))
            .and_then(|source| source.hybrid.as_ref())
            .map(|layout| layout.mooncake_pools.clone())
            .unwrap_or_default()
    }

    fn adapter(
        &self,
        endpoint: &str,
        ctx: &Arc<zmq::Context>,
    ) -> Result<Arc<MooncakeKvEventAdapter>, String> {
        let mut slot = self.adapter.lock();
        if let Some(adapter) = slot.as_ref() {
            return Ok(adapter.clone());
        }
        let adapter = MooncakeKvEventAdapter::start(endpoint, ctx.clone())?;
        info!(endpoint, "subscribing to Mooncake Store events");
        *slot = Some(adapter.clone());
        Ok(adapter)
    }

    pub(super) fn clear(&self) {
        *self.adapter.lock() = None;
    }
}
