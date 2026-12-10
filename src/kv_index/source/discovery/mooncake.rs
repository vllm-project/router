//! Attach Store pools to verified worker ranks and retain their shared indexes.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;
use tracing::{info, warn};

use super::{split_worker_rank, CacheKey, InstalledWorkers};
use crate::config::StaticKvEventSources;
use crate::kv_index::source::events::mooncake_store::MooncakeKvEventAdapter;
use crate::kv_index::{
    CacheCapabilities, KvBlockIndexer, MooncakePoolConfig, PoolAccess, SourceBinding,
};

#[derive(Default)]
pub(super) struct MooncakeRegistry {
    pub(super) endpoint: Option<String>,
    adapters: Mutex<HashMap<String, Arc<MooncakeKvEventAdapter>>>,
    pins: Mutex<HashSet<CacheKey>>,
}

impl MooncakeRegistry {
    pub(super) fn attach(
        &self,
        sources: &HashMap<String, StaticKvEventSources>,
        capabilities: &CacheCapabilities,
        worker_url: &str,
        mut binding: SourceBinding,
        ctx: &Arc<zmq::Context>,
    ) -> SourceBinding {
        let rank = binding.target.dp_rank;
        let mut pools = Self::operator_pools(sources, worker_url, rank);
        if pools.is_empty() && !crate::backend::is_grpc_url(worker_url) {
            if let (Some(endpoint), Some(access)) = (
                self.endpoint.as_ref(),
                capabilities
                    .rank_capability(rank)
                    .and_then(Self::reported_access),
            ) {
                pools.push(MooncakePoolConfig {
                    endpoint: Some(endpoint.clone()),
                    namespace: None,
                    access: access.clone(),
                });
            }
        }
        for pool in pools {
            let Some(endpoint) = pool.endpoint.as_deref() else {
                continue;
            };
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
                .adapter(endpoint, ctx, sources, capabilities)
                .and_then(|adapter| {
                    adapter.register(
                        pool.access,
                        binding.index.clone(),
                        pool.namespace,
                        binding.max_entries,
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

    /// The event publisher's configured backend ID must name the worker's
    /// data Master. Arbitrary backend aliases require an operator declaration.
    fn reported_access(rank: &crate::kv_index::RankCapability) -> Option<&PoolAccess> {
        rank.mooncake_store
            .as_ref()
            .filter(|pool| pool.data_master == pool.backend_id)
    }

    /// Explicit operator bindings take precedence over automatic discovery.
    pub(super) fn operator_pools(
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
        sources: &HashMap<String, StaticKvEventSources>,
        capabilities: &CacheCapabilities,
    ) -> Result<Arc<MooncakeKvEventAdapter>, String> {
        let mut adapters = self.adapters.lock();
        if let Some(adapter) = adapters.get(endpoint) {
            return Ok(adapter.clone());
        }
        let configured_pools = sources
            .values()
            .filter_map(|source| source.hybrid.as_ref())
            .flat_map(|layout| &layout.mooncake_pools)
            .filter(|pool| pool.endpoint.as_deref() == Some(endpoint))
            .map(|pool| &pool.access);
        let reported_pools = capabilities
            .ranks
            .iter()
            .filter(|_| self.endpoint.as_deref() == Some(endpoint))
            .filter_map(Self::reported_access);
        let adapter = MooncakeKvEventAdapter::start(
            endpoint,
            ctx.clone(),
            configured_pools.chain(reported_pools),
        )?;
        adapters.insert(endpoint.to_owned(), adapter.clone());
        Ok(adapter)
    }

    /// Store sources can remain live after the last worker using an identity.
    pub(super) fn pin(
        &self,
        key: &CacheKey,
        index: &Arc<KvBlockIndexer>,
        installed: &InstalledWorkers,
    ) {
        if self.pins.lock().insert(key.clone()) {
            let pinned = installed.acquire_identity(key);
            debug_assert!(Arc::ptr_eq(&pinned, index));
        }
    }

    pub(super) fn clear(&self, installed: &InstalledWorkers) {
        self.adapters.lock().clear();
        for key in self.pins.lock().drain() {
            installed.release_identity(&key);
        }
    }
}
