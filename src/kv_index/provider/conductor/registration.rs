//! Router-side ownership of Conductor registrations.
//!
//! Both colocated and P/D routers perform the same three operations: register a
//! worker's event sources, retire them when the worker disappears, and replay
//! whatever a restarted Conductor forgot. They also share one bookkeeping rule:
//! the instance id used for removal must be the one that was registered. This
//! module keeps that state in one place.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{ConductorConfig, HashProfile, Runtime, SourceRegistration};
use crate::kv_index::source::discovery::WorkerKvInfo;
use crate::kv_index::{ObservedMatches, SharedPrefixLookup, TierMatch, TieredMatchProvider};

/// Identity fields needed to register one worker's sources with Conductor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistrationIdentity {
    pub instance_id: String,
    pub model: String,
    pub block_size: u32,
    pub ranks: Vec<u32>,
}

impl RegistrationIdentity {
    fn from_worker_info(info: &WorkerKvInfo) -> Result<Self, String> {
        let Some(cache_key) = &info.cache_key else {
            return Err(format!(
                "{}: no cache identity, cannot register with Conductor",
                info.instance_id
            ));
        };
        Ok(Self {
            instance_id: info.instance_id.clone(),
            model: cache_key.model.to_string(),
            block_size: cache_key.block_size,
            ranks: info.ranks.clone(),
        })
    }
}

/// Turn a worker's identity and event endpoints into one registration per
/// data-parallel rank.
pub fn registrations_for(
    identity: &RegistrationIdentity,
    sources: &[(String, Option<String>)],
    publisher: super::PublisherKind,
) -> Result<Vec<SourceRegistration>, String> {
    if sources.is_empty() {
        return Err(format!(
            "{}: no event endpoints, cannot register with Conductor",
            identity.instance_id
        ));
    }
    // `sources[i]` belongs to `ranks[i]`. The enumerate index is not the rank:
    // a P/D worker may declare one endpoint at rank N.
    let ranks: Vec<u32> = if identity.ranks.is_empty() {
        (0..sources.len() as u32).collect()
    } else {
        identity.ranks.clone()
    };
    let mut registrations = Vec::with_capacity(sources.len());
    for (slot, (endpoint, replay_endpoint)) in sources.iter().enumerate() {
        let Some(&dp_rank) = ranks.get(slot) else {
            continue;
        };
        registrations.push(SourceRegistration {
            instance_id: identity.instance_id.clone(),
            model: identity.model.clone(),
            block_size: identity.block_size,
            dp_rank,
            endpoint: endpoint.clone(),
            replay_endpoint: replay_endpoint.clone(),
            publisher,
        });
    }
    if registrations.is_empty() {
        return Err(format!(
            "{}: event endpoints outnumber the declared ranks",
            identity.instance_id
        ));
    }
    Ok(registrations)
}

/// A dense provider with one worker's local-to-index rank mapping.
///
/// The shared Conductor provider answers for every target; the mapping belongs
/// to the worker's lifecycle (for example an externally verified DP publisher).
struct MappedProvider {
    inner: Arc<dyn TieredMatchProvider>,
    /// Base-level mapping: `(externally_verified, external_rank)`.
    mapping: Option<(bool, Option<u32>)>,
}

impl TieredMatchProvider for MappedProvider {
    fn index_rank(&self, local: u32) -> Option<u32> {
        match self.mapping {
            Some((true, rank)) if local == 0 => rank,
            Some((true, _)) => None,
            _ => Some(local),
        }
    }

    fn matches(
        &self,
        tokens: &[u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
    ) -> Vec<TierMatch> {
        self.inner.matches(tokens, block_size, lora_name, dp_rank)
    }

    fn matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> Vec<TierMatch> {
        self.inner
            .matches_with_cache(tokens, block_size, lora_name, dp_rank, cache)
    }

    fn target_scoped(&self) -> bool {
        self.inner.target_scoped()
    }

    fn observed_matches_with_cache_for_model<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        model: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> ObservedMatches {
        self.inner.observed_matches_with_cache_for_model(
            tokens, block_size, lora_name, model, dp_rank, cache,
        )
    }

    fn observed_matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora_name: Option<&str>,
        dp_rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> ObservedMatches {
        self.inner
            .observed_matches_with_cache(tokens, block_size, lora_name, dp_rank, cache)
    }

    fn confirms_batch_miss<'a>(
        &self,
        tokens: &'a [u32],
        rank: u32,
        cache: &mut crate::kv_index::RequestHashCache<'a>,
    ) -> bool {
        self.inner.confirms_batch_miss(tokens, rank, cache)
    }

    fn shared_prefix_lookup(&self, rank: u32) -> Option<SharedPrefixLookup> {
        self.inner.shared_prefix_lookup(rank)
    }

    fn nixl_decode_credit(&self, rank: u32, prompt_len: usize, reused: u64) -> u64 {
        self.inner.nixl_decode_credit(rank, prompt_len, reused)
    }
}

/// One base URL's current registration intent. `None` means a removal has
/// invalidated any in-flight registration; a generation after it means a later
/// registration superseded the removal.
#[derive(Clone, Debug)]
struct InstanceEntry {
    instance_id: Option<String>,
    generation: u64,
}

/// The registrations one router owns with one Conductor, plus the base-URL
/// bookkeeping removal needs and the next reconcile deadline.
pub struct ExternalRegistrations {
    runtime: Arc<Runtime>,
    /// `worker base URL -> instance id` for every worker this router has tried
    /// to register. Kept even after a partial failure: the placement remembers
    /// the desired ranks and reconciliation retries them.
    instances: Mutex<HashMap<String, InstanceEntry>>,
    next_generation: AtomicU64,
    next_reconcile: Mutex<Option<Instant>>,
    /// The single control-plane lock: registration, removal and reconciliation
    /// all take it, so their network calls never interleave.
    reconcile_lock: Mutex<()>,
    /// Old instance ids retired when a base URL changes instance id.
    retired: Mutex<HashMap<String, Vec<String>>>,
    /// Per-base provider wrappers, shared by every rank of that base.
    providers: Mutex<RankProviders>,
}

/// Per-base provider wrappers keyed by the base URL and its rank mapping.
type RankProviders =
    HashMap<(String, Option<(bool, Option<u32>)>), Arc<dyn TieredMatchProvider>>;

impl std::fmt::Debug for ExternalRegistrations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalRegistrations")
            .field("runtime", &self.runtime)
            .field("instances", &self.instances)
            .finish_non_exhaustive()
    }
}

impl ExternalRegistrations {
    pub fn from_document(config: &crate::kv_index::ConductorBackendConfig) -> Result<Self, String> {
        let runtime = Runtime::start(
            &config.url,
            ConductorConfig {
                tenant_id: config.tenant_id.clone(),
                hash: HashProfile::vllm_v1(config.hash.python_hash_seed.clone()),
                evidence_ttl: Duration::from_millis(config.evidence_ttl_ms),
                breaker: super::super::breaker::BreakerConfig::default(),
            },
            Duration::from_secs(config.heartbeat_secs),
        )?;
        Ok(Self::new(Arc::new(runtime)))
    }

    pub fn new(runtime: Arc<Runtime>) -> Self {
        Self {
            runtime,
            instances: Mutex::new(HashMap::new()),
            next_generation: AtomicU64::new(0),
            next_reconcile: Mutex::new(None),
            reconcile_lock: Mutex::new(()),
            retired: Mutex::new(HashMap::new()),
            providers: Mutex::new(HashMap::new()),
        }
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Provider for one base URL. Every rank of the same base shares one
    /// wrapper (and therefore one dense lookup memo scope) while `index_rank`
    /// applies the base's complete local-to-index mapping.
    pub fn provider_for_mapping(
        &self,
        base_url: &str,
        mapping: Option<(bool, Option<u32>)>,
    ) -> Arc<dyn TieredMatchProvider> {
        if mapping.is_none() || matches!(mapping, Some((false, _))) {
            return self.runtime.provider.clone();
        }
        let mut providers = self.providers.lock();
        providers.retain(|_, provider| Arc::strong_count(provider) > 1);
        providers
            .entry((base_url.to_owned(), mapping))
            .or_insert_with(|| {
                Arc::new(MappedProvider {
                    inner: self.runtime.provider.clone(),
                    mapping,
                })
            })
            .clone()
    }

    /// Record this base URL's registration intent and return its generation.
    /// Called at scheduling time so a later removal cannot miss a registration
    /// that has not started its network call yet.
    pub fn reserve(&self, base_url: &str, instance_id: &str) -> u64 {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let previous = {
            let mut instances = self.instances.lock();
            instances
                .insert(
                    base_url.to_owned(),
                    InstanceEntry {
                        instance_id: Some(instance_id.to_owned()),
                        generation,
                    },
                )
                .and_then(|entry| entry.instance_id)
        };
        if let Some(previous) = previous {
            if previous != instance_id {
                self.retired
                    .lock()
                    .entry(base_url.to_owned())
                    .or_default()
                    .push(previous);
            }
        }
        generation
    }

    fn take_retired(&self, base_url: &str) -> Vec<String> {
        self.retired.lock().remove(base_url).unwrap_or_default()
    }

    /// Register one worker's sources under a generation reserved at scheduling
    /// time. Returns per-source failures; the caller logs them.
    pub fn register_reserved(
        &self,
        base_url: &str,
        info: &WorkerKvInfo,
        sources: &[(String, Option<String>)],
        worker_hash_seed: Option<&str>,
        generation: u64,
    ) -> Vec<String> {
        match RegistrationIdentity::from_worker_info(info) {
            Ok(identity) => self.register_identity_reserved(
                base_url,
                &identity,
                sources,
                worker_hash_seed,
                generation,
            ),
            Err(error) => self.failed_registration(base_url, error),
        }
    }

    fn failed_registration(&self, base_url: &str, error: String) -> Vec<String> {
        // A replacement may already have retired the previous instance id;
        // drain that retirement even when the new metadata is invalid so the
        // old registration does not survive forever.
        let _reconcile_guard = self.reconcile_lock.lock();
        let mut failures = vec![error];
        for retired in self.take_retired(base_url) {
            failures.extend(self.runtime.placement.unregister_instance(&retired));
        }
        failures
    }

    fn register_identity_reserved(
        &self,
        base_url: &str,
        identity: &RegistrationIdentity,
        sources: &[(String, Option<String>)],
        worker_hash_seed: Option<&str>,
        generation: u64,
    ) -> Vec<String> {
        let registrations = match registrations_for(identity, sources, super::PublisherKind::Vllm) {
            Ok(registrations) => registrations,
            Err(error) => return self.failed_registration(base_url, error),
        };
        if let Some(worker_hash_seed) = worker_hash_seed {
            let configured = self.runtime.placement.configured_hash_seed();
            if worker_hash_seed != configured {
                tracing::warn!(
                    worker_url = base_url,
                    worker_hash_seed,
                    configured,
                    "worker layout hash_seed differs from conductor.hash.python_hash_seed; \
                     Conductor will report zero hits for this worker"
                );
            }
        }
        let _reconcile_guard = self.reconcile_lock.lock();
        let mut failures = Vec::new();
        for retired in self.take_retired(base_url) {
            failures.extend(self.runtime.placement.unregister_instance(&retired));
        }
        let current = {
            let instances = self.instances.lock();
            instances
                .get(base_url)
                .map(|entry| entry.generation == generation)
                .unwrap_or(false)
        };
        if !current {
            return failures;
        }
        let instance_id = identity.instance_id.clone();
        failures.extend(self.runtime.register_sources(&registrations));
        let keep: HashSet<u32> = registrations.iter().map(|source| source.dp_rank).collect();
        failures.extend(
            self.runtime
                .placement
                .unregister_ranks_except(&instance_id, &keep),
        );
        // A removal may have invalidated this generation while the network call
        // was in flight. Retire what we registered unless a newer registration
        // for the same instance already owns the base URL.
        let stale_instance = {
            let instances = self.instances.lock();
            match instances.get(base_url) {
                Some(entry) if entry.generation == generation => None,
                Some(entry) if entry.instance_id.as_deref() == Some(instance_id.as_str()) => None,
                _ => Some(instance_id),
            }
        };
        if let Some(instance_id) = stale_instance {
            failures.extend(self.runtime.placement.unregister_instance(&instance_id));
        }
        failures
    }

    /// Register one worker's sources from an explicit identity. This is the
    /// P/D path, which may have static metadata instead of a discovered
    /// `WorkerKvInfo`.
    pub fn register_identity(
        &self,
        base_url: &str,
        identity: &RegistrationIdentity,
        sources: &[(String, Option<String>)],
        worker_hash_seed: Option<&str>,
    ) -> Vec<String> {
        let generation = self.reserve(base_url, &identity.instance_id);
        self.register_identity_reserved(base_url, identity, sources, worker_hash_seed, generation)
    }

    /// Register one worker's sources. This is the direct path used by the P/D
    /// refresh loop and tests; the router's scheduled path reserves first.
    pub fn register(
        &self,
        base_url: &str,
        info: &WorkerKvInfo,
        sources: &[(String, Option<String>)],
        worker_hash_seed: Option<&str>,
    ) -> Vec<String> {
        let generation = self.reserve(base_url, &info.instance_id);
        self.register_reserved(base_url, info, sources, worker_hash_seed, generation)
    }

    /// Start a removal: invalidate any in-flight registration for this base and
    /// return the instance id plus the generation that owns the removal.
    pub fn begin_remove(&self, base_url: &str) -> Option<(String, u64)> {
        let mut instances = self.instances.lock();
        let entry = instances.get(base_url)?;
        let instance_id = entry.instance_id.clone()?;
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
        instances.insert(
            base_url.to_owned(),
            InstanceEntry {
                instance_id: None,
                generation,
            },
        );
        Some((instance_id, generation))
    }

    /// Complete a removal unless a later registration superseded it.
    pub fn finish_remove(&self, base_url: &str, instance_id: &str, generation: u64) -> Vec<String> {
        let _reconcile_guard = self.reconcile_lock.lock();
        let mut failures = Vec::new();
        for retired in self.take_retired(base_url) {
            failures.extend(self.runtime.placement.unregister_instance(&retired));
        }
        {
            let mut instances = self.instances.lock();
            match instances.get(base_url) {
                Some(entry) if entry.generation == generation && entry.instance_id.is_none() => {
                    instances.remove(base_url);
                }
                // A newer registration for the same instance owns the base now;
                // unregistering the old id would kill that registration.
                Some(entry) if entry.instance_id.as_deref() == Some(instance_id) => {
                    return failures;
                }
                // A newer registration for a different instance survives; the
                // old instance still needs removal. A newer removal tombstone or
                // an already-finished removal is likewise not this removal's map
                // entry to delete.
                Some(_) => {}
                None => return failures,
            }
        }
        failures.extend(self.runtime.placement.unregister_instance(instance_id));
        failures
    }

    /// Retire the instance a worker produced, once no target of that worker
    /// remains. Removal failures stay pending inside the placement and are
    /// retried by reconciliation.
    pub fn remove(&self, base_url: &str) -> Vec<String> {
        let Some((instance_id, generation)) = self.begin_remove(base_url) else {
            return Vec::new();
        };
        self.finish_remove(base_url, &instance_id, generation)
    }

    /// Reconcile against `/services`. This shares the control-plane
    /// serialization with registration and removal, so a stale reconcile
    /// snapshot cannot re-register an instance after its removal.
    pub fn reconcile(&self) -> Result<usize, String> {
        let _guard = self.reconcile_lock.lock();
        self.runtime.placement.reconcile()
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
            let Some(next_at) = now.checked_add(interval) else {
                return;
            };
            *next = Some(next_at);
        }
        match self.reconcile() {
            Ok(0) => {}
            Ok(restored) => tracing::warn!(
                restored,
                "conductor reconciliation re-registered forgotten sources"
            ),
            Err(error) => tracing::warn!(%error, "conductor reconciliation failed"),
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::provider::conductor::transport::ScriptedTransport;
    use crate::kv_index::provider::conductor::{build, test_support, Runtime};
    use crate::kv_index::{CacheKey, WorkerKvInfo};
    use std::time::Duration;

    #[derive(Debug)]
    struct IdentityProvider;

    impl TieredMatchProvider for IdentityProvider {}

    fn registrations() -> (ExternalRegistrations, Arc<ScriptedTransport>) {
        let transport = ScriptedTransport::new(vec![]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        (
            ExternalRegistrations::new(Arc::new(Runtime {
                placement,
                provider,
                reconcile_interval: Duration::ZERO,
            })),
            transport,
        )
    }

    fn info() -> WorkerKvInfo {
        WorkerKvInfo {
            instance_id: "inst-a".to_string(),
            block_size: Some(16),
            ranks: vec![0],
            cache_key: Some(CacheKey {
                model: Arc::from("m"),
                block_size: 16,
            }),
        }
    }

    #[test]
    fn mapped_provider_remaps_only_its_local_rank() {
        let provider = MappedProvider {
            inner: Arc::new(IdentityProvider),
            mapping: Some((true, Some(3))),
        };
        assert_eq!(provider.index_rank(0), Some(3));
        assert_eq!(provider.index_rank(2), None);
    }

    /// A completed registration for an old instance id is retired when the
    /// same base URL is replaced by a new instance id.
    #[test]
    fn replacing_the_instance_id_retires_the_old_instance() {
        let transport = ScriptedTransport::new(vec![
            Ok(test_support::ok_body()),
            Ok(Vec::new()),
            Ok(test_support::ok_body()),
        ]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        let registrations = ExternalRegistrations::new(Arc::new(Runtime {
            placement: placement.clone(),
            provider,
            reconcile_interval: Duration::ZERO,
        }));
        let generation = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                generation,
            )
            .is_empty());
        let mut replacement = info();
        replacement.instance_id = "inst-b".to_string();
        let readd = registrations.reserve("http://w:1", "inst-b");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &replacement,
                &[("tcp://h:1".to_string(), None)],
                None,
                readd,
            )
            .is_empty());
        assert_eq!(
            transport
                .requests()
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/register", "/unregister", "/register"]
        );
        assert!(placement.registered().contains(&("inst-b".to_string(), 0)));
        assert!(!placement.registered().contains(&("inst-a".to_string(), 0)));
    }

    /// Replacing an instance with invalid KV metadata still retires the old one
    /// when the new registration cannot proceed.
    #[test]
    fn invalid_replacement_still_retires_the_old_instance() {
        let transport = ScriptedTransport::new(vec![Ok(test_support::ok_body()), Ok(Vec::new())]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        let registrations = ExternalRegistrations::new(Arc::new(Runtime {
            placement: placement.clone(),
            provider,
            reconcile_interval: Duration::ZERO,
        }));
        let generation = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                generation,
            )
            .is_empty());
        let mut replacement = info();
        replacement.instance_id = "inst-b".to_string();
        replacement.cache_key = None;
        let readd = registrations.reserve("http://w:1", "inst-b");
        assert!(!registrations
            .register_reserved(
                "http://w:1",
                &replacement,
                &[("tcp://h:1".to_string(), None)],
                None,
                readd,
            )
            .is_empty());
        assert_eq!(
            transport
                .requests()
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/register", "/unregister"]
        );
        assert!(placement.registered().is_empty());
    }

    /// A registration with fewer ranks retracts the ranks that disappeared.
    #[test]
    fn shrinking_the_rank_set_retracts_old_ranks() {
        let transport = ScriptedTransport::new(vec![
            Ok(test_support::ok_body()),
            Ok(test_support::ok_body()),
            Ok(test_support::ok_body()),
            Ok(Vec::new()),
        ]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        let registrations = ExternalRegistrations::new(Arc::new(Runtime {
            placement: placement.clone(),
            provider,
            reconcile_interval: Duration::ZERO,
        }));
        let mut two_ranks = info();
        two_ranks.ranks = vec![0, 1];
        let generation = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &two_ranks,
                &[
                    ("tcp://h:1".to_string(), None),
                    ("tcp://h:2".to_string(), None),
                ],
                None,
                generation,
            )
            .is_empty());
        let mut one_rank = info();
        one_rank.ranks = vec![0];
        let readd = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &one_rank,
                &[("tcp://h:1".to_string(), None)],
                None,
                readd,
            )
            .is_empty());
        assert_eq!(
            transport
                .requests()
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/register", "/register", "/register", "/unregister"]
        );
        assert_eq!(
            placement.registered(),
            HashSet::from([("inst-a".to_string(), 0)])
        );
    }

    /// A removal scheduled while a registration is still pending invalidates
    /// that registration generation before its network call starts.
    #[test]
    fn removal_invalidates_a_pending_registration() {
        let (registrations, transport) = registrations();
        let generation = registrations.reserve("http://w:1", "inst-a");
        let removal = registrations.begin_remove("http://w:1").unwrap();
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                generation,
            )
            .is_empty());
        assert!(transport.requests().is_empty());
        assert!(registrations
            .finish_remove("http://w:1", &removal.0, removal.1)
            .is_empty());
    }

    /// A re-add under a different instance id still unregisters the old
    /// instance; only a newer registration for the same id may survive untouched.
    #[test]
    fn re_add_with_a_new_instance_removes_the_old_instance() {
        let transport = ScriptedTransport::new(vec![
            Ok(test_support::ok_body()),
            Ok(test_support::ok_body()),
            Ok(Vec::new()),
        ]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        let registrations = ExternalRegistrations::new(Arc::new(Runtime {
            placement: placement.clone(),
            provider,
            reconcile_interval: Duration::ZERO,
        }));
        let generation = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                generation,
            )
            .is_empty());
        let removal = registrations.begin_remove("http://w:1").unwrap();
        let mut replacement = info();
        replacement.instance_id = "inst-b".to_string();
        let readd = registrations.reserve("http://w:1", "inst-b");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &replacement,
                &[("tcp://h:1".to_string(), None)],
                None,
                readd,
            )
            .is_empty());
        assert!(registrations
            .finish_remove("http://w:1", &removal.0, removal.1)
            .is_empty());
        assert_eq!(
            transport
                .requests()
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/register", "/register", "/unregister"]
        );
        assert!(placement.registered().contains(&("inst-b".to_string(), 0)));
        assert!(!placement.registered().contains(&("inst-a".to_string(), 0)));
    }

    /// A re-add after a removal supersedes the deferred removal, so the new
    /// registration is not unregistered by the old removal task.
    #[test]
    fn re_add_supersedes_a_deferred_removal() {
        let transport = ScriptedTransport::new(vec![
            Ok(test_support::ok_body()),
            Ok(test_support::ok_body()),
        ]);
        let (placement, provider) = build(transport.clone(), test_support::config());
        let registrations = ExternalRegistrations::new(Arc::new(Runtime {
            placement,
            provider,
            reconcile_interval: Duration::ZERO,
        }));
        let generation = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                generation,
            )
            .is_empty());
        let removal = registrations.begin_remove("http://w:1").unwrap();
        let readd = registrations.reserve("http://w:1", "inst-a");
        assert!(registrations
            .finish_remove("http://w:1", &removal.0, removal.1)
            .is_empty());
        assert!(registrations
            .register_reserved(
                "http://w:1",
                &info(),
                &[("tcp://h:1".to_string(), None)],
                None,
                readd,
            )
            .is_empty());
        assert_eq!(
            transport
                .requests()
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/register", "/register"]
        );
    }
}
