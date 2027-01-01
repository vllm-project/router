//! Worker trust, source retirement and replay recovery.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use tracing::info;

use super::metrics_meta::{reported_prefix_hash, EngineCacheConfigs};
use super::probe::{RegistrationProbe, WorkerDescriptor};
use super::reconcile::{
    native_sources_match, probe_keeps_trust, probe_renews_trust, static_hybrid_sources_match,
    BoundSource, BoundSources, StaticHybridMatch,
};
use super::{
    CacheKey, InstalledWorkers, KvIndexSupervisor, StartupHashReport, WorkerKvInfo, WorkerSubs,
};
use crate::kv_index::routing_provider::WorkerLayoutGrant;
use crate::kv_index::subscriber::EventSource;
use crate::kv_index::{routing_provider::LocalObservation, ObservedMatches, RequestHashCache};
use crate::kv_index::{
    CacheCapabilities, EventStream, EventSubscriberHandle, IngestionSignal, KvBlockIndexer,
    SourceBinding,
};
use crate::kv_index::{RankOwner, TieredMatchProvider};

pub(crate) const CONTROL_TIMEOUT: Duration = Duration::from_secs(3);
pub(super) const OPTIONAL_METADATA_BUDGET: Duration = CONTROL_TIMEOUT.checked_div(4).unwrap();
pub(super) const REFRESH_INTERVAL: Duration = Duration::from_secs(30);
pub(super) const MAX_PROBE_FAILURES: u8 = 3;
const LAYOUT_FRESHNESS: Duration = Duration::from_secs(5);

/// A read-only registration. Providers and policy bindings share its revision.
#[derive(Clone)]
pub(crate) struct WorkerRegistration {
    pub(crate) revision: u64,
    pub(crate) info: Option<WorkerKvInfo>,
    pub(crate) provider: Option<Arc<dyn TieredMatchProvider>>,
    pub(crate) current: Option<Arc<dyn RankOwner>>,
}

impl WorkerRegistration {
    pub(super) fn snapshot(lifecycle: &WorkerLifecycle, worker: Option<&WorkerSubs>) -> Self {
        let state = lifecycle.state.lock();
        // Both ports come from the same installed owner as this metadata.
        let owner = worker.filter(|worker| {
            state.info.is_some() && Arc::ptr_eq(&worker.active, &lifecycle.active)
        });
        Self {
            revision: state.revision,
            info: state.info.clone(),
            provider: owner.map(|worker| worker.provider.clone() as Arc<dyn TieredMatchProvider>),
            // Dispatch can reach an incompatible rank even if just one subscriber survived.
            current: owner
                .filter(|worker| worker.single_publisher && !state.publisher_set_expanded)
                .map(|worker| worker.provider.clone() as Arc<dyn RankOwner>),
        }
    }
}

/// Control observations for the same owner used by its event subscribers.
/// Descriptor failures and layout freshness have distinct clocks and evidence.
pub(super) struct WorkerLifecycle {
    // The initial revision survives refreshes, but not removal and re-add.
    pub(super) admission: u64,
    // Retain the candidate across contradictory reports so a later refresh can re-admit it.
    pub(super) external_rank: Option<u32>,
    pub(super) external_rank_verified: bool,
    pub(super) external_hash: Option<String>,
    pub(super) active: Arc<AtomicBool>,
    layout: bool,
    pub(super) state: Mutex<LifecycleState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HashFence {
    None,
    Unattributed,
    Instance(String),
}

impl HashFence {
    pub(super) fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) fn from_mismatch(
        report: Option<&StartupHashReport>,
        expected: &str,
        previous: Option<&WorkerLifecycle>,
    ) -> Self {
        let Some(report) = report else {
            return Self::None;
        };
        match report.hash.as_deref() {
            Some(hash) if hash != expected => Self::Instance(report.instance_id.clone()),
            // Conflicting reports can straddle a restart. Keep the prior fence, if any.
            Some(_) => previous
                .map(|worker| worker.state.lock().hash_fence.clone())
                .filter(Self::is_active)
                .unwrap_or(Self::Unattributed),
            None => Self::Unattributed,
        }
    }
}

pub(super) struct LifecycleState {
    pub(super) revision: u64,
    pub(super) info: Option<WorkerKvInfo>,
    pub(super) base_models: HashSet<String>,
    pub(super) descriptor: Option<WorkerDescriptor>,
    pub(super) hash_fence: HashFence,
    // None schedules immediate descriptor discovery after a layout change.
    pub(super) checked: Option<Instant>,
    pub(super) probe_failures: u8,
    pub(super) retry_sources: bool,
    first_probe: bool,
    pub(super) trusted: bool,
    pub(super) verified_at: Instant,
    pub(super) pool_grant: Arc<AtomicBool>,
    // A later report can disprove unique dispatch without moving a subscribed
    // source. Only a new registration may restore the old owner's eligibility.
    publisher_set_expanded: bool,
}

impl LifecycleState {
    fn note_extra_publishers(&mut self) {
        if self.publisher_set_expanded {
            return;
        }
        self.publisher_set_expanded = true;
        // Fence a lookup that checked its owner just before the probe. Future
        // ordinary reads can still use the same sources and layout.
        self.pool_grant.store(false, Ordering::Release);
        self.pool_grant = Arc::new(AtomicBool::new(self.trusted));
    }

    fn revoke_layout(&mut self) -> bool {
        self.pool_grant.store(false, Ordering::Release);
        std::mem::replace(&mut self.trusted, false)
    }

    pub(super) fn readmission_hash<'a>(
        &self,
        report: Option<&'a StartupHashReport>,
    ) -> Option<&'a str> {
        let report = report?;
        match &self.hash_fence {
            HashFence::None => None,
            HashFence::Instance(id) if id == &report.instance_id => None,
            _ => report.hash.as_deref(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum SourceAction {
    Keep,
    Recover,
    Rebuild,
    Stop,
}

pub(super) enum RankRead {
    Local,
    RequireLayout,
    WithPool,
}

impl WorkerLifecycle {
    pub(super) fn requires_explicit_layout(&self, url: &str, instance: Option<&str>) -> bool {
        let state = self.state.lock();
        let Some(previous) = state
            .descriptor
            .as_ref()
            .filter(|d| d.has_nonplain_layout())
        else {
            return false;
        };
        // Keep the existing rule for installed sources. Only a replacement
        // with a different engine can release the inherited constraint.
        self.layout || state.info.is_some() || !previous.different_instance(url, instance)
    }

    pub(super) fn reports_external_rank(&self, configs: &EngineCacheConfigs) -> bool {
        self.external_rank
            .is_some_and(|rank| configs.len() == 1 && configs.contains_key(&rank))
    }

    pub(super) fn external_hash_report<'a>(
        &self,
        configs: &'a EngineCacheConfigs,
    ) -> Option<&'a str> {
        configs
            .get(&self.external_rank?)?
            .prefix_caching_hash_algo
            .as_deref()
    }

    pub(super) fn index_rank(&self, local: u32) -> Option<u32> {
        if self.external_rank_verified {
            // One publisher can credit only the endpoint's local slot zero.
            return self.external_rank.filter(|_| local == 0 && self.layout);
        }
        Some(local)
    }

    pub(super) fn new(
        active: Arc<AtomicBool>,
        layout: bool,
        descriptor: Option<WorkerDescriptor>,
    ) -> Self {
        let revision = crate::kv_index::next_owner_incarnation();
        Self {
            admission: revision,
            active,
            external_rank: None,
            external_rank_verified: false,
            external_hash: None,
            layout,
            state: Mutex::new(LifecycleState {
                revision,
                info: None,
                base_models: HashSet::new(),
                descriptor,
                hash_fence: HashFence::None,
                checked: Some(Instant::now()),
                probe_failures: 0,
                retry_sources: false,
                first_probe: true,
                trusted: true,
                verified_at: Instant::now(),
                pool_grant: Arc::new(AtomicBool::new(true)),
                publisher_set_expanded: false,
            }),
        }
    }

    pub(super) fn trusted_at(&self, state: &LifecycleState, now: impl FnOnce() -> Instant) -> bool {
        self.active.load(Ordering::Acquire)
            && state.trusted
            && (!self.layout
                || now().saturating_duration_since(state.verified_at) <= LAYOUT_FRESHNESS)
    }
    fn trusted(&self, state: &LifecycleState) -> bool {
        self.trusted_at(state, Instant::now)
    }

    pub(super) fn read_rank<T>(
        &self,
        rank: &SourceBinding,
        mut first_trust_check: Option<Instant>,
        now: impl Fn() -> Instant,
        access: RankRead,
        mut query: impl FnMut() -> Option<T>,
    ) -> Option<(T, Option<WorkerLayoutGrant>)> {
        let allow_cold_local = matches!(access, RankRead::WithPool);
        let retain_grant =
            allow_cold_local || (self.layout && matches!(access, RankRead::RequireLayout));
        for _ in 0..2 {
            let generation = rank.control.generation();
            let (initial, grant) = {
                let state = self.state.lock();
                if (generation == 0 && !allow_cold_local)
                    || !self.trusted_at(&state, || first_trust_check.take().unwrap_or_else(&now))
                {
                    return None;
                }
                (
                    state.verified_at,
                    retain_grant.then(|| state.pool_grant.clone()),
                )
            };
            let hits = query()?;
            let state = self.state.lock();
            let end = now();
            if !self.trusted_at(&state, || end) {
                return None;
            }
            // The same source and the original grant must cover the observation.
            // Renewal alone cannot certify pages observed during an expiry gap.
            if rank.control.generation() == generation
                && grant
                    .as_ref()
                    .is_none_or(|active| active.load(Ordering::Acquire))
                && (!self.layout || end.saturating_duration_since(initial) <= LAYOUT_FRESHNESS)
            {
                let grant = grant.map(|active| WorkerLayoutGrant {
                    active,
                    expires_at: self.layout.then(|| state.verified_at + LAYOUT_FRESHNESS),
                });
                return Some((hits, grant));
            }
        }
        None
    }

    fn first_trust_check(&self, cache: &mut RequestHashCache<'_>) -> Option<Instant> {
        self.layout
            .then(|| *cache.first_trust_check.get_or_insert_with(Instant::now))
    }

    pub(super) fn match_rank<'a>(
        &self,
        index: &SourceBinding,
        cache: &mut RequestHashCache<'a>,
        mut query: impl FnMut(&mut RequestHashCache<'a>) -> LocalObservation,
    ) -> ObservedMatches {
        let first = self.first_trust_check(cache);
        // Publish evidence only after the lifecycle accepts the read.
        let access = if cache.require_layout_for_pinning {
            RankRead::RequireLayout
        } else {
            RankRead::Local
        };
        let Some((local, grant)) = self.read_rank(index, first, Instant::now, access, || {
            let local = query(cache);
            (local.hit.is_some() || local.available).then_some(local)
        }) else {
            return Default::default();
        };
        local.publish_local(index, cache, grant)
    }

    pub(super) fn expire_if_needed(&self) -> bool {
        let mut state = self.state.lock();
        self.layout && state.verified_at.elapsed() > LAYOUT_FRESHNESS && state.revoke_layout()
    }

    pub(super) fn refresh_due(&self) -> bool {
        let state = self.state.lock();
        state.checked.is_none_or(|checked| {
            // Give a new, unverified or load-only publisher one early retry.
            // Persistent disagreement and outages use the normal probe cadence.
            let interval = if state.first_probe
                && self.external_rank.is_some()
                && (!self.external_rank_verified || !self.layout)
            {
                CONTROL_TIMEOUT
            } else if state.retry_sources
                || state.hash_fence.is_active()
                || (state.info.is_some() && (!self.layout || self.trusted(&state)))
            {
                REFRESH_INTERVAL
            } else {
                CONTROL_TIMEOUT
            };
            checked.elapsed() >= interval
        })
    }

    pub(super) fn layout_rebind_due(&self) -> bool {
        if !self.layout {
            return false;
        }
        let state = self.state.lock();
        !state.trusted
            && state
                .checked
                .is_none_or(|checked| checked.elapsed() >= CONTROL_TIMEOUT)
    }

    pub(super) fn keeps_descriptor(
        &self,
        state: &LifecycleState,
        descriptor: &WorkerDescriptor,
    ) -> bool {
        state.info.is_some()
            && state.descriptor.as_ref() == Some(descriptor)
            && (!self.layout || self.trusted(state))
    }

    /// Descriptor probes run every 30s; three failures retire an installed owner.
    pub(super) fn observe_descriptor(&self, probe: Option<&mut RegistrationProbe>) -> SourceAction {
        let mut state = self.state.lock();
        state.checked = Some(Instant::now());
        state.first_probe = false;
        let report = probe
            .as_ref()
            .and_then(|probe| probe.worker.native_startup.as_ref());
        let readmit = state.readmission_hash(report).is_some();
        match probe {
            // Keep a load-only registration until admission publishes a replacement.
            _ if readmit => SourceAction::Rebuild,
            _ if state.hash_fence.is_active() => SourceAction::Keep,
            Some(probe)
                if self.keeps_descriptor(&state, &probe.descriptor)
                    && probe
                        .worker
                        .engine_cache_configs
                        .as_ref()
                        .is_none_or(|configs| {
                            self.reports_external_rank(configs) == self.external_rank_verified
                                && self.external_hash_report(configs)
                                    == self.external_hash.as_deref()
                        }) =>
            {
                state.probe_failures = 0;
                if probe.worker.extra_publishers {
                    state.note_extra_publishers();
                }
                state.base_models = probe.worker.base_models.take().unwrap_or_default();
                SourceAction::Keep
            }
            Some(probe) => {
                self.active.store(false, Ordering::Release);
                state.info = None;
                // Keep the aliases available if replacement admission fails.
                state.base_models = probe.worker.base_models.clone().unwrap_or_default();
                state.revoke_layout();
                state.revision = crate::kv_index::next_owner_incarnation();
                SourceAction::Rebuild
            }
            None if state.info.is_some() => {
                state.probe_failures = state.probe_failures.saturating_add(1);
                if state.probe_failures < MAX_PROBE_FAILURES {
                    SourceAction::Keep
                } else {
                    state.info = None;
                    state.base_models.clear();
                    state.revoke_layout();
                    state.probe_failures = 0;
                    state.revision = crate::kv_index::next_owner_incarnation();
                    SourceAction::Stop
                }
            }
            None => SourceAction::Keep,
        }
    }

    /// A fast layout probe cannot advance the descriptor failure counter.
    pub(super) fn observe_layout(&self, outcome: &StaticHybridMatch) -> SourceAction {
        let mut state = self.state.lock();
        if !self.active.load(Ordering::Acquire) || !probe_keeps_trust(outcome) {
            self.stop_layout(&mut state);
            return SourceAction::Stop;
        }
        if matches!(outcome, StaticHybridMatch::ExtraPublishers { .. }) {
            state.note_extra_publishers();
        }
        if probe_renews_trust(outcome) {
            state.verified_at = Instant::now();
            if !state.trusted {
                return SourceAction::Recover;
            }
        }
        SourceAction::Keep
    }

    fn stop_layout(&self, state: &mut LifecycleState) {
        if self.active.swap(false, Ordering::AcqRel) {
            state.checked = None;
        }
        state.revoke_layout();
        // An in-flight layout probe may finish after the last rank was fenced.
        if state.hash_fence.is_active() {
            return;
        }
        state.base_models.clear();
        if state.info.take().is_some() {
            state.revision = crate::kv_index::next_owner_incarnation();
        }
    }

    pub(super) fn finish_layout_recovery(&self, recovered: bool) -> bool {
        let mut state = self.state.lock();
        if recovered && self.active.load(Ordering::Acquire) {
            state.pool_grant = Arc::new(AtomicBool::new(true));
            state.trusted = true;
            return true;
        }
        self.stop_layout(&mut state);
        false
    }
}

pub(super) struct LayoutWorkerProvider {
    /// Rank lookups share lifecycle evidence but never another rank's pages.
    pub(super) indexes: HashMap<u32, Arc<SourceBinding>, foldhash::fast::RandomState>,
    pub(super) lifecycle: Arc<WorkerLifecycle>,
}

impl LayoutWorkerProvider {
    /// Local index visibility only. A cold local index can still use a remote pool.
    pub(super) fn visible_rank_count(&self) -> usize {
        if !self.lifecycle.trusted(&self.lifecycle.state.lock()) {
            return 0;
        }
        self.indexes
            .values()
            .filter(|rank| {
                rank.control.generation() != 0
                    && rank.binding.as_ref().is_none_or(|lease| lease.is_active())
            })
            .count()
    }
    fn fence_runtime_hashes(
        &self,
        worker: &str,
        configs: &EngineCacheConfigs,
        report: Option<&StartupHashReport>,
    ) {
        let mut state = self.lifecycle.state.lock();
        let Some(layout) = state.descriptor.as_ref().and_then(WorkerDescriptor::layout) else {
            return;
        };
        let mut fenced = Vec::new();
        let mut hash_fence = HashFence::None;
        for (&rank, index) in &self.indexes {
            let Some(lease) = index.binding.as_ref().filter(|lease| lease.is_active()) else {
                continue;
            };
            let reported = reported_prefix_hash(configs, worker, rank);
            let Some((expected, reported)) = layout
                .rank_capability(rank)
                .and_then(|contract| contract.reported_hash_mismatch(reported))
            else {
                continue;
            };
            tracing::warn!(
                worker,
                rank,
                expected,
                reported,
                "KV credit disabled after failed worker re-registration"
            );
            hash_fence = HashFence::from_mismatch(report, expected, None);
            lease.fence_hash();
            fenced.push((rank, index, lease));
        }
        if let Some(info) = &mut state.info {
            info.ranks
                .retain(|rank| !fenced.iter().any(|(fenced, _, _)| fenced == rank));
            if !fenced.is_empty() && info.ranks.is_empty() {
                tracing::warn!(
                    worker,
                    "No KV ranks remain after failed worker re-registration"
                );
                if hash_fence.is_active() {
                    info.cache_key = None;
                    state.hash_fence = hash_fence;
                    state.revision = crate::kv_index::next_owner_incarnation();
                }
            }
        }
        drop(state);
        for (_, index, lease) in fenced {
            let _guard = lease.gate.lock();
            index.invalidate();
        }
    }
}

impl RankOwner for LayoutWorkerProvider {
    fn current(&self, rank: u32) -> bool {
        if !self.indexes.contains_key(&rank) {
            return false;
        }
        let state = self.lifecycle.state.lock();
        self.lifecycle.active.load(Ordering::Acquire)
            && !state.publisher_set_expanded
            && state
                .info
                .as_ref()
                .is_some_and(|info| info.cache_key.is_some() && info.ranks.contains(&rank))
    }
}

impl TieredMatchProvider for LayoutWorkerProvider {
    fn index_rank(&self, local: u32) -> Option<u32> {
        self.lifecycle.index_rank(local)
    }

    fn confirms_batch_miss<'a>(
        &self,
        tokens: &'a [u32],
        rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> bool {
        let Some(index) = self.indexes.get(&rank) else {
            return false;
        };
        let first = self.lifecycle.first_trust_check(cache);
        self.lifecycle
            .read_rank(index, first, Instant::now, RankRead::Local, || {
                index.confirms_batch_miss(tokens, rank, cache).then_some(())
            })
            .is_some()
    }

    fn hash_contract_failed(&self, rank: u32) -> bool {
        self.indexes
            .get(&rank)
            .is_some_and(|index| index.hash_contract_failed(rank))
    }

    fn shared_prefix_lookup(&self, rank: u32) -> Option<crate::kv_index::SharedPrefixLookup> {
        self.indexes.get(&rank)?.shared_prefix_lookup(rank)
    }

    fn target_scoped(&self) -> bool {
        true
    }

    fn nixl_decode_credit(&self, rank: u32, prompt_len: usize, reused: u64) -> u64 {
        self.indexes
            .get(&rank)
            .map_or(reused, |index| index.nixl_decode_credit(prompt_len, reused))
    }

    fn matches(
        &self,
        tokens: &[u32],
        block_size: u32,
        lora: Option<&str>,
        dp_rank: u32,
    ) -> Vec<crate::kv_index::TierMatch> {
        self.matches_with_cache(
            tokens,
            block_size,
            lora,
            dp_rank,
            &mut crate::kv_index::RequestHashCache::for_single_target(),
        )
    }

    fn matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> Vec<crate::kv_index::TierMatch> {
        self.matches_with_fallback(tokens, block_size, lora, dp_rank, cache)
            .hits
    }

    fn matches_with_fallback<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> crate::kv_index::MatchLookup {
        self.observed_matches_with_cache(tokens, block_size, lora, dp_rank, cache)
            .matches
    }

    fn observed_matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> crate::kv_index::ObservedMatches {
        let Some(index) = self.indexes.get(&dp_rank) else {
            return crate::kv_index::ObservedMatches::default();
        };
        if cache.allow_pool && index.pool_access.is_some() {
            let first_trust_check = self.lifecycle.first_trust_check(cache);
            let result = self.lifecycle.read_rank(
                index,
                first_trust_check,
                Instant::now,
                RankRead::WithPool,
                || {
                    let local =
                        index.lookup_observed_placement(tokens, block_size, lora, dp_rank, cache);
                    let pool = index.query_pool(tokens, block_size, lora, cache);
                    Some((local, pool))
                },
            );
            let Some(((local, pool), Some(grant))) = result else {
                return crate::kv_index::ObservedMatches::default();
            };
            let hits = local.hit.map_or_else(Vec::new, |hit| {
                let local_grant = cache.require_layout_for_pinning.then(|| grant.clone());
                hit.publish(index, cache, local_grant)
            });
            // A trusted Store hit remains usable with a cold local stream.
            // A zero requires complete evidence from both domains.
            let available = pool.complete && (local.available || !pool.matches.hits.is_empty());
            return crate::kv_index::ObservedMatches {
                matches: index.append_pool_matches(hits, (pool.matches, pool.proofs), grant, cache),
                available,
            };
        }
        self.lifecycle.match_rank(index, cache, |cache| {
            index.lookup_observed_placement(tokens, block_size, lora, dp_rank, cache)
        })
    }
}

impl KvIndexSupervisor {
    pub(super) fn fence_failed_registration(
        &self,
        worker_url: &str,
        observed: &Arc<WorkerLifecycle>,
        configs: &EngineCacheConfigs,
        report: Option<&StartupHashReport>,
    ) {
        let mut workers = self.installed.workers.lock();
        if let Some(previous) = workers
            .get(worker_url)
            .filter(|previous| Arc::ptr_eq(&previous.provider.lifecycle, observed))
        {
            let provider = &previous.provider;
            provider.fence_runtime_hashes(worker_url, configs, report);
            if observed.state.lock().hash_fence.is_active() {
                self.installed
                    .retire_worker(workers.remove(worker_url).expect("checked owner"));
            }
        }
    }

    pub(super) fn monitor_hybrid_source(
        &self,
        provider: &Arc<LayoutWorkerProvider>,
        worker_url: &str,
        mut handles: Vec<Arc<EventSubscriberHandle>>,
        targets: Vec<(EventSource, Arc<SourceBinding>)>,
        capability: CacheCapabilities,
        assumed_plain_full: bool,
    ) {
        // Revalidate only publishers with an installed subscriber.
        let bound: BoundSources = targets
            .iter()
            .map(|(source, _)| {
                (
                    source.dp_rank,
                    BoundSource {
                        endpoint: source.pub_endpoint.clone(),
                        replay_endpoint: source.replay_endpoint.clone(),
                        topic: source.topic.clone(),
                    },
                )
            })
            .collect();
        let provider = Arc::downgrade(provider);
        let probe_ctx = self.ctx.clone();
        let client = self.client.clone();
        let signals = Some(self.signal_tx.clone());
        let worker = worker_url.to_owned();
        let api_key = self.worker_auth.key_for(worker_url);
        let static_config = self.resolved_static_source(worker_url);
        let mooncake = self.mooncake.clone();
        let local_layout = capability.local_layout();
        let installed = Arc::downgrade(&self.installed);
        let strict_recovery = self.strict_recovery;
        tokio::spawn(async move {
            let mut capability = capability;
            let invalidate = |handles: &[Arc<EventSubscriberHandle>]| {
                for handle in handles {
                    handle.shutdown();
                }
                for (source, _) in &targets {
                    crate::kv_index::subscriber::emit(
                        &signals,
                        IngestionSignal::Invalidated {
                            source: source.source.clone(),
                            dp_rank: source.dp_rank,
                            reason: "cache_contract",
                        },
                    );
                }
            };
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let Some(provider) = provider.upgrade() else {
                    break;
                };
                if !provider.lifecycle.active.load(Ordering::Acquire) {
                    break;
                }
                if provider.lifecycle.expire_if_needed() {
                    invalidate(&handles);
                }
                if let Some(installed) = installed.upgrade() {
                    installed.sample_index_coverage(&worker, &provider);
                }
                let (outcome, observed_layout) = if let Some(config) = &static_config {
                    (
                        static_hybrid_sources_match(
                            &client,
                            &worker,
                            api_key.as_deref(),
                            config,
                            Some(&bound),
                        )
                        .await,
                        None,
                    )
                } else {
                    native_sources_match(
                        &client,
                        &worker,
                        api_key.as_deref(),
                        (!assumed_plain_full).then_some(&local_layout),
                        &bound,
                    )
                    .await
                };
                if !provider.lifecycle.active.load(Ordering::Acquire) {
                    for handle in &handles {
                        handle.shutdown();
                    }
                    break;
                }
                // A probe may cross the deadline while it is in flight.
                if provider.lifecycle.expire_if_needed() {
                    invalidate(&handles);
                }
                if let (Some(mooncake), Some(observed)) = (&mooncake, observed_layout) {
                    if let Some(installed) = installed.upgrade() {
                        mooncake.refresh(&installed, &worker, &provider, &capability, &observed);
                    }
                    capability = observed;
                }
                match provider.lifecycle.observe_layout(&outcome) {
                    SourceAction::Stop => {}
                    SourceAction::Recover => {
                        handles.clear();
                        let mut recovered = true;
                        for (ev, index) in &targets {
                            let Some(lease) =
                                index.binding.as_ref().filter(|lease| lease.is_active())
                            else {
                                continue;
                            };
                            let stream = Arc::new(
                                EventStream::new(index.clone())
                                    .with_strict_recovery(strict_recovery),
                            );
                            match super::super::events::event_stream::spawn_zmq_with_signals(
                                ev.clone(),
                                stream,
                                probe_ctx.clone(),
                                signals.clone(),
                            ) {
                                Ok(handle) => handles.push(Arc::new(handle)),
                                Err(_) if lease.is_active() => recovered = false,
                                Err(_) => {}
                            }
                        }
                        // Retirement can race the awaited probe and the new
                        // subscriptions. Never make it active again.
                        if provider.lifecycle.finish_layout_recovery(recovered) {
                            continue;
                        }
                    }
                    SourceAction::Keep => continue,
                    SourceAction::Rebuild => {
                        unreachable!("layout probe cannot install a descriptor")
                    }
                }
                invalidate(&handles);
                if let Some(installed) = installed.upgrade() {
                    installed.retire_if_current(&worker, &provider.lifecycle);
                }
                break;
            }
        });
    }
}

impl KvIndexSupervisor {
    pub(crate) fn worker_admission(&self, worker_url: &str) -> Option<u64> {
        self.lifecycles.lock().get(worker_url).map(|l| l.admission)
    }

    /// Shut down this worker's subscribers, clear its residency, release its
    /// identity ref.
    pub fn on_worker_removed(&self, worker_url: &str) {
        self.retire_source(worker_url, false);
    }

    /// An upsert replaces the Worker object even when the engine hasn't restarted.
    pub(crate) fn retire_for_replacement(&self, worker_url: &str) {
        self.retire_source(worker_url, true);
    }

    fn retire_source(&self, worker_url: &str, replacing: bool) {
        if let Some(observers) = &self.observers {
            observers.lock().remove(worker_url);
            return;
        }
        let mut workers = self.installed.workers.lock();
        let mut lifecycles = self.lifecycles.lock();
        if let Some(old) = lifecycles.remove(worker_url).filter(|_| replacing) {
            // A new worker must earn its own credit, but a missing report
            // cannot erase a known layout or an incompatible hash algorithm.
            let mut state = old.state.lock();
            let mut next = WorkerLifecycle::new(
                Arc::new(AtomicBool::new(false)),
                false,
                state.descriptor.take(),
            );
            let inherited = next.state.get_mut();
            // A transient failure may precede the first descriptor. Keep
            // the existing retry deadline, including an immediate retry.
            if state.retry_sources {
                inherited.retry_sources = true;
                inherited.checked = state.checked;
            }
            inherited.hash_fence = state.hash_fence.clone();
            lifecycles.insert(worker_url.to_owned(), Arc::new(next));
        }
        drop(lifecycles);
        if let Some(subs) = workers.remove(worker_url) {
            self.installed.retire_worker(subs);
            info!("kv_index {}: removed subscribers", worker_url);
        }
    }

    /// Shut down every subscriber and drop all indexers.
    pub fn shutdown(&self) {
        if let Some(observers) = &self.observers {
            observers.lock().clear();
            return;
        }
        let mut workers = self.installed.workers.lock();
        for (_url, subs) in workers.drain() {
            self.installed.retire_worker(subs);
        }
        if let Some(mooncake) = &self.mooncake {
            mooncake.clear();
        }
        self.lifecycles.lock().clear();
        drop(workers);
        info!("kv_index supervisor shut down");
    }
}

impl InstalledWorkers {
    pub(super) fn retire_if_current(&self, worker_url: &str, lifecycle: &Arc<WorkerLifecycle>) {
        let mut workers = self.workers.lock();
        if workers
            .get(worker_url)
            .is_none_or(|worker| !Arc::ptr_eq(&worker.provider.lifecycle, lifecycle))
        {
            return;
        }
        if let Some(subs) = workers.remove(worker_url) {
            self.retire_worker(subs);
        }
    }

    pub(super) fn retire_worker(&self, subs: WorkerSubs) {
        subs.active.store(false, Ordering::Release);
        for handle in &subs.handles {
            handle.shutdown();
        }
        for live in &subs.live_sources {
            let _guard = live.lease.gate.lock();
            subs.indexer.retire_source(&subs.source_id, live.rank);
        }
        self.release_identity(&subs.key);
    }

    /// Ref-count an identity; on first acquisition create its indexer.
    pub(super) fn acquire_identity(&self, key: &CacheKey) -> Arc<KvBlockIndexer> {
        let mut refs = self.identity_refs.lock();
        let count = refs.entry(key.clone()).or_insert(0);
        if *count == 0 {
            self.indexers
                .insert(key.clone(), Arc::new(KvBlockIndexer::new()));
        }
        *count += 1;
        self.indexers.get(key).expect("just inserted").clone()
    }

    /// Decrement an identity's ref-count; on last release drop its indexer.
    pub(super) fn release_identity(&self, key: &CacheKey) {
        let mut refs = self.identity_refs.lock();
        if let Some(c) = refs.get_mut(key) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                refs.remove(key);
                self.indexers.remove(key);
            }
        }
    }
}
