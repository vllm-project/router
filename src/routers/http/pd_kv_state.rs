//! P/D KV source registration and request-input preparation.

use super::pd_types::{PdEndpoint, PdPrefillInput};
use crate::backend::preprocess::{
    http_cache_read_fallback, http_input_requires_render, prepare_http_token_inputs,
    router_token_inputs,
};
use crate::backend::WorkerAuth;
use crate::config::KvConnector;
use crate::core::{Worker, WorkerRegistry};
use crate::kv_index::discovery::{split_worker_rank, CONTROL_TIMEOUT};
use crate::kv_index::KvIndexSupervisor;
use crate::policies::{
    kv_aware_ops, KvAwareOps, KvAwarePolicy, LoadBalancingPolicy, PdWorkPrices, PromptHashes,
};
use axum::http::HeaderMap;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

// The supervisor owns the refresh and recovery deadlines for each source.
const REFRESH_TICK: Duration = Duration::from_secs(1);

type StagePool<'a> = (&'a [Arc<dyn Worker>], Option<&'a dyn KvAwareOps>);
type SourceOwners = HashMap<String, HashMap<String, Weak<dyn Worker>>>;
type DiscoveryHandles = HashMap<String, Weak<[u8]>>;
type DiscoveredDecodes =
    dyn Fn(&mut DiscoveryHandles) -> Result<Vec<Arc<dyn Worker>>, String> + Send + Sync;

struct TargetRegistration {
    revision: u64,
    decode: bool,
    // The source revision describes a base URL, not the worker bound to it.
    owner: Weak<dyn Worker>,
    discovery: Option<Weak<[u8]>>,
}

impl TargetRegistration {
    fn is_owned_by(&self, worker: &Arc<dyn Worker>) -> bool {
        self.owner
            .upgrade()
            .is_some_and(|owner| Arc::ptr_eq(&owner, worker))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
struct DetachGate {
    before_detach: bool,
    gate: PauseGate,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[derive(Default)]
struct PauseGate {
    paused: Arc<tokio::sync::Notify>,
    resume: Arc<tokio::sync::Notify>,
}

pub(super) struct PdKvState {
    client: reqwest::Client,
    api_key: Option<String>,
    prefix_preparation_timeout: Duration,
    supervisor: KvIndexSupervisor,
    registry: Option<Arc<WorkerRegistry>>,
    discovered_decodes: OnceLock<Box<DiscoveredDecodes>>,
    prefill_policy: Option<Arc<dyn LoadBalancingPolicy>>,
    decode_policy: Option<Arc<dyn LoadBalancingPolicy>>,
    // Serializes discovery and remembers the worker incarnations it ran for,
    // independently of the policy targets (which removal can detach mid-probe).
    source_owners: Mutex<SourceOwners>,
    // Serializes updates to the target bindings in both policies.
    targets: Mutex<HashMap<String, TargetRegistration>>,
    worker_pairs: Option<HashMap<String, HashSet<String>>>,
    allow_hybrid_layouts: bool,
    render_images: bool,
    nixl_decode_replay: bool,
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    credit_gate: Mutex<()>,
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    detach_gate: Option<Arc<DetachGate>>,
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    source_retirement_gate: Option<Arc<PauseGate>>,
}

impl std::fmt::Debug for PdKvState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdKvState")
            .field("supervisor", &self.supervisor)
            .finish()
    }
}

impl PdKvState {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn start(
        client: reqwest::Client,
        api_key: Option<String>,
        kv_probe_auth: WorkerAuth,
        prefix_preparation_timeout: Duration,
        sources: HashMap<String, crate::config::types::PdKvEventSources>,
        mooncake_endpoint: Option<String>,
        connector: KvConnector,
        pairs: HashMap<String, Vec<String>>,
        registry: Arc<WorkerRegistry>,
        prefill_policy: Option<Arc<dyn LoadBalancingPolicy>>,
        decode_policy: Option<Arc<dyn LoadBalancingPolicy>>,
        strict_recovery: bool,
        allow_hybrid_layouts: bool,
        render_images: bool,
    ) -> Arc<Self> {
        let mut state = Self::new_with_statics(client, sources);
        state.worker_pairs = (!pairs.is_empty()).then(|| {
            pairs
                .into_iter()
                .map(|(prefill, decodes)| (prefill, decodes.into_iter().collect()))
                .collect()
        });
        state.api_key = api_key;
        state.prefix_preparation_timeout = prefix_preparation_timeout;
        state.allow_hybrid_layouts = allow_hybrid_layouts;
        state.render_images = render_images;
        state.nixl_decode_replay = connector == KvConnector::Nixl;
        state.supervisor.set_worker_auth(kv_probe_auth);
        state.supervisor.set_strict_recovery(strict_recovery);
        state.supervisor.set_mooncake_endpoint(mooncake_endpoint);
        state.supervisor.set_pd_connector(connector);
        state.registry = Some(registry);
        state.prefill_policy = prefill_policy;
        state.decode_policy = decode_policy;
        let state = Arc::new(state);
        if tokio::time::timeout(CONTROL_TIMEOUT, state.bind_refresh())
            .await
            .is_err()
        {
            tracing::warn!(
                "Initial PD KV binding timed out; using no-credit fallback until refresh"
            );
        }
        state.spawn_refresh();
        state
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn new(client: reqwest::Client) -> Self {
        Self::new_with_statics(client, HashMap::new())
    }

    /// Pause credit preparation so a commit test can remove a Decode worker.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) async fn lock_bindings_for_test(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.credit_gate.lock().await
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn pause_before_detach_for_test(
        client: reqwest::Client,
    ) -> (
        Arc<Self>,
        Arc<tokio::sync::Notify>,
        Arc<tokio::sync::Notify>,
    ) {
        let mut state = Self::new(client);
        let gate = Arc::new(DetachGate {
            before_detach: true,
            gate: PauseGate::default(),
        });
        state.detach_gate = Some(gate.clone());
        (
            Arc::new(state),
            gate.gate.paused.clone(),
            gate.gate.resume.clone(),
        )
    }

    /// Pause removal on either side of the KV detach, outside `targets`.
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) async fn pause_removal_for_test(&self, before_detach: bool) {
        if let Some(gate) = self
            .detach_gate
            .as_ref()
            .filter(|gate| gate.before_detach == before_detach)
        {
            gate.gate.paused.notify_one();
            gate.gate.resume.notified().await;
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) async fn bind_decode_source_for_test(
        registry: Arc<WorkerRegistry>,
        policy: Arc<dyn LoadBalancingPolicy>,
        base: String,
        source: crate::config::PdKvEventSources,
    ) -> Arc<Self> {
        let mut state =
            Self::new_with_statics(reqwest::Client::new(), HashMap::from([(base, source)]));
        state.registry = Some(registry);
        state.decode_policy = Some(policy);
        state.bind_refresh().await;
        Arc::new(state)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) async fn has_target_for_test(&self, url: &str) -> bool {
        self.targets.lock().await.contains_key(url)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn has_source_for_test(&self, base: &str) -> bool {
        self.supervisor.match_provider_for_worker(base).is_some()
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn mooncake_endpoint(&self) -> Option<&str> {
        self.supervisor.mooncake_endpoint()
    }

    fn new_with_statics(
        client: reqwest::Client,
        static_sources: HashMap<String, crate::config::types::PdKvEventSources>,
    ) -> Self {
        let (supervisor, signals) = KvIndexSupervisor::new_pd(client.clone(), static_sources);
        drop(signals);
        Self {
            client,
            api_key: None,
            prefix_preparation_timeout: Duration::from_millis(
                crate::config::types::DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS,
            ),
            supervisor,
            registry: None,
            discovered_decodes: OnceLock::new(),
            prefill_policy: None,
            decode_policy: None,
            source_owners: Mutex::new(HashMap::new()),
            targets: Mutex::new(HashMap::new()),
            worker_pairs: None,
            allow_hybrid_layouts: true,
            render_images: true,
            nixl_decode_replay: false,
            #[cfg(all(test, feature = "cpu", feature = "ready"))]
            credit_gate: Mutex::new(()),
            #[cfg(all(test, feature = "cpu", feature = "ready"))]
            detach_gate: None,
            #[cfg(all(test, feature = "cpu", feature = "ready"))]
            source_retirement_gate: None,
        }
    }

    /// Match Prefill workers with their configured Decode workers.
    pub(super) fn allowed_worker_pairs(
        &self,
        prefill: &[Arc<dyn Worker>],
        decode: &[Arc<dyn Worker>],
    ) -> Option<HashSet<(PdEndpoint, PdEndpoint)>> {
        let configured = self.worker_pairs.as_ref()?;
        let mut allowed = HashSet::new();
        for p in prefill {
            for d in decode {
                if configured
                    .get(p.base_url())
                    .is_some_and(|decodes| decodes.contains(d.base_url()))
                {
                    allowed.insert((
                        PdEndpoint::for_worker(p.as_ref()),
                        PdEndpoint::for_worker(d.as_ref()),
                    ));
                }
            }
        }
        Some(allowed)
    }

    /// Refresh both stages together so one stage cannot retire a source
    /// still used by the other.
    fn spawn_refresh(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(REFRESH_TICK);
            loop {
                interval.tick().await;
                let Some(state) = weak.upgrade() else { break };
                state.bind_refresh().await;
            }
        });
    }

    pub(super) fn track_zmq_decodes(&self, source: Box<DiscoveredDecodes>) {
        self.discovered_decodes.get_or_init(|| source);
    }

    async fn bind_refresh(&self) {
        let Some(registry) = &self.registry else {
            return;
        };
        let prefill_policy = self.prefill_policy.as_deref().and_then(kv_aware_ops);
        let decode_policy = self.decode_policy.as_deref().and_then(kv_aware_ops);
        let mut source_owners = self.source_owners.lock().await;
        let (prefill, decode) = registry.with_topology_lock(|| {
            (
                registry.get_prefill_workers(),
                registry.get_decode_workers(),
            )
        });
        self.bind_pools(
            [
                (prefill.as_slice(), prefill_policy),
                (decode.as_slice(), decode_policy),
            ],
            &mut source_owners,
        )
        .await;
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    async fn bind(&self, workers: &[Arc<dyn Worker>], policy: &dyn KvAwareOps) {
        let mut source_owners = self.source_owners.lock().await;
        self.bind_pools([(workers, Some(policy)), (&[], None)], &mut source_owners)
            .await;
    }

    pub(super) fn is_current_worker(&self, worker: &Arc<dyn Worker>) -> bool {
        self.registry.as_ref().is_none_or(|registry| {
            let current = registry.get_by_url(worker.url());
            current.is_some_and(|registered| Arc::ptr_eq(worker, &registered))
        })
    }

    async fn bind_pools(&self, pools: [StagePool<'_>; 2], source_owners: &mut SourceOwners) {
        let mut discovered = HashMap::new();
        // Discovery rebuilds workers on each refresh. The sender identifies a live registration.
        let snapshot = self.discovered_decodes.get().map(|f| f(&mut discovered));
        let decode = match snapshot.transpose() {
            Ok(workers) => workers,
            Err(error) => return tracing::warn!(%error, "Skipping invalid Decode snapshot"),
        };
        let workers = decode.as_deref().unwrap_or(pools[1].0);
        let pools = [pools[0], (workers, pools[1].1)];
        let mut bases = HashSet::new();
        let mut replaced = HashSet::new();
        for (workers, _) in pools.iter().filter(|(_, policy)| policy.is_some()) {
            for worker in *workers {
                let base = worker.base_url();
                bases.insert(base.to_owned());
                if discovered.contains_key(worker.url()) {
                    continue;
                }
                let owner = Arc::downgrade(worker);
                let previous = source_owners
                    .entry(base.to_owned())
                    .or_default()
                    .insert(worker.url().to_owned(), owner.clone());
                if previous.is_some_and(|previous| !previous.ptr_eq(&owner)) {
                    replaced.insert(base);
                }
            }
        }
        for base in replaced {
            // A normal refresh can reuse a provider, even on a failed probe.
            // Retire it before discovery so replacement requires new source
            // evidence and starts with a new subscriber/index generation.
            self.supervisor.on_worker_removed(base);
        }
        let (prefill, prefill_policy) = pools[0];
        let prefill_bases = prefill
            .iter()
            .filter(|_| prefill_policy.is_some())
            .map(|worker| worker.base_url().to_owned())
            .collect();
        let plain_only = if self.allow_hybrid_layouts {
            HashSet::new()
        } else {
            bases.clone()
        };
        let is_replaced = |worker: &Arc<dyn Worker>| {
            let stage = usize::from(worker.worker_type() == crate::core::WorkerType::Decode);
            pools[stage].1.is_some()
                && source_owners
                    .get(worker.base_url())
                    .and_then(|owners| owners.get(worker.url()))
                    .is_some_and(|owner| !owner.ptr_eq(&Arc::downgrade(worker)))
        };
        let same_registration = |url: &str, old: &TargetRegistration| {
            let pair = old.discovery.as_ref().zip(discovered.get(url));
            pair.is_some_and(|(a, b)| a.ptr_eq(b) && a.strong_count() > 0)
        };
        if decode.is_some() {
            for (url, old) in self.targets.lock().await.iter() {
                if old.decode && !same_registration(url, old) {
                    self.supervisor.on_worker_removed(split_worker_rank(url).0);
                }
            }
        }
        // ZMQ decodes are not in the worker registry. Recheck their sender
        // lifetime both before probing and before publishing the result.
        let current_bases = |registry: &WorkerRegistry| {
            let mut live =
                KvIndexSupervisor::current_pd_source_bases(registry, &bases, &is_replaced);
            if pools[1].1.is_some() {
                for worker in pools[1].0 {
                    if discovered
                        .get(worker.url())
                        .is_some_and(|handle| handle.strong_count() > 0)
                    {
                        live.insert(worker.base_url().to_owned());
                    }
                }
            }
            live
        };
        let registrations = self
            .supervisor
            .refresh_pd_workers(
                &bases,
                &plain_only,
                &prefill_bases,
                self.registry.as_deref(),
                &current_bases,
            )
            .await;

        let mut targets = self.targets.lock().await;
        // Checking ownership and writing the URL-keyed policy binding must be
        // atomic with registry replacement. Source discovery stays outside the lock.
        let mut apply = || {
            // A probe may finish after its base disappeared or changed owners.
            // Retire that source before binding any surviving sibling ranks.
            let current_bases = self.registry.as_ref().map(|registry| {
                let current = current_bases(registry);
                for base in bases.difference(&current) {
                    self.supervisor.on_worker_removed(base);
                }
                current
            });
            // A source probe may outlive the worker it started for.
            let is_current = |worker: &Arc<dyn Worker>| match discovered.get(worker.url()) {
                None => self.is_current_worker(worker),
                Some(handle) => handle.strong_count() > 0,
            };
            targets.retain(|url, target| {
                let (workers, policy) = pools[usize::from(target.decode)];
                if let Some(policy) = policy {
                    let still_registered = match &self.registry {
                        _ if target.decode && decode.is_some() => same_registration(url, target),
                        Some(registry) => registry
                            .get_by_url(url)
                            .is_some_and(|worker| target.is_owned_by(&worker)),
                        None => workers
                            .iter()
                            .any(|worker| worker.url() == url && target.is_owned_by(worker)),
                    };
                    if still_registered {
                        return true;
                    }
                    policy.unregister_worker(url);
                }
                false
            });
            for (stage, (workers, policy)) in pools.into_iter().enumerate() {
                let Some(policy) = policy else { continue };
                for worker in workers.iter().filter(|worker| is_current(worker)) {
                    let registration = current_bases
                        .as_ref()
                        .is_none_or(|bases| bases.contains(worker.base_url()))
                        .then(|| registrations.get(worker.base_url()))
                        .flatten();
                    let revision = registration.map_or(0, |registration| registration.revision);
                    let decode = stage == 1;
                    if targets.get(worker.url()).is_some_and(|target| {
                        target.revision == revision
                            && target.decode == decode
                            && (target.is_owned_by(worker)
                                || same_registration(worker.url(), target))
                    }) {
                        continue;
                    }
                    policy.unregister_worker(worker.url());
                    let info = registration.and_then(|registration| registration.info.as_ref());
                    let local = worker.dp_rank().unwrap_or(0) as u32;
                    let provider = registration
                        .and_then(|reg| reg.provider.as_ref())
                        .filter(|provider| {
                            info.is_some_and(|info| {
                                provider
                                    .index_rank(local)
                                    .is_some_and(|rank| info.ranks.contains(&rank))
                            })
                        })
                        .cloned();
                    policy.register_worker(worker.as_ref(), info, provider);
                    targets.insert(
                        worker.url().to_owned(),
                        TargetRegistration {
                            revision,
                            decode,
                            owner: Arc::downgrade(worker),
                            discovery: discovered.get(worker.url()).cloned(),
                        },
                    );
                }
            }
        };
        if let Some(registry) = &self.registry {
            registry.with_topology_lock(apply);
        } else {
            apply();
        }
        // A rank can disappear while a sibling keeps the base source alive.
        // Keep its last owner until the whole source goes away so re-adding it
        // cannot adopt the old rank's warm index.
        source_owners.retain(|base, _| bases.contains(base));
    }

    /// Each remaining Decode candidate needs both an eligible model and a
    /// registered index for its rank before any of them receive a KV price.
    fn all_priceable(
        &self,
        workers: &[Arc<dyn Worker>],
        request: &Value,
        allow_credit: &HashMap<String, bool>,
    ) -> bool {
        KvAwarePolicy::all_candidates_priceable(
            http_cache_read_fallback(request).is_none(),
            request.get("cache_salt").and_then(Value::as_str),
            workers.iter().map(|worker| {
                allow_credit
                    .get(worker.base_url())
                    .copied()
                    .unwrap_or(false)
            }),
        ) && self.supervisor.workers_have_cache_bindings(
            workers
                .iter()
                .map(|worker| (worker.base_url(), worker.dp_rank().unwrap_or(0) as u32)),
        )
    }

    pub(super) async fn unregister_worker(
        &self,
        removed: &Arc<dyn Worker>,
        policy: Option<&dyn KvAwareOps>,
    ) {
        let mut targets = self.targets.lock().await;
        let url = removed.url();
        // A refresh that acquired the lock first may have bound a replacement.
        if targets
            .get(url)
            .is_some_and(|target| target.is_owned_by(removed))
        {
            if let Some(policy) = policy {
                policy.unregister_worker(url);
            }
            targets.remove(url);
        }
        #[cfg(all(test, feature = "cpu", feature = "ready"))]
        if let Some(gate) = &self.source_retirement_gate {
            gate.paused.notify_one();
            gate.resume.notified().await;
        }

        let base = removed.base_url();
        if let Some(registry) = &self.registry {
            // Discovery installs sources before taking `targets`. Fence the
            // liveness check and retirement with worker registration instead.
            registry.with_topology_lock(|| {
                let base_still_live = registry
                    .get_prefill_workers()
                    .iter()
                    .chain(registry.get_decode_workers().iter())
                    .any(|worker| worker.base_url() == base);
                if !base_still_live {
                    self.supervisor.on_worker_removed(base);
                }
            });
        } else {
            self.supervisor.on_worker_removed(base);
        }
    }

    pub async fn credit_by_base(&self, bases: &[String], request: &Value) -> HashMap<String, bool> {
        #[cfg(all(test, feature = "cpu", feature = "ready"))]
        let _wait = self.credit_gate.lock().await;
        self.supervisor
            .worker_model_eligibility(bases, request.get("model").and_then(Value::as_str))
    }

    /// Prepare both stages for one request.
    ///
    /// Render both pools concurrently, then share the local hash cache and credit decision.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn prepare_stages(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        prefill_policy: &Arc<dyn LoadBalancingPolicy>,
        decode_workers: &[Arc<dyn Worker>],
        decode_policy: &Arc<dyn LoadBalancingPolicy>,
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
        defer_decode: bool,
    ) -> (
        HashMap<String, PdPrefillInput>,
        Option<PdWorkPrices>,
        Option<PdWorkPrices>,
    ) {
        let started = Instant::now();
        let bases = |workers: &[Arc<dyn Worker>]| -> Vec<String> {
            workers
                .iter()
                .map(|worker| worker.base_url().to_owned())
                .collect()
        };
        let prefill_bases = bases(prefill_workers);
        let decode_bases = bases(decode_workers);
        let mut all_bases = prefill_bases.clone();
        all_bases.extend(decode_bases.iter().cloned());
        let allow_credit = self.credit_by_base(&all_bases, request).await;
        // Decide whether any Decode candidate can be credited *before* rendering: a salted
        // request, an unverified identity or a pool that publishes no events all end with
        // the rendered result discarded, and the render is the slow part.
        // A deferred decision only picks a provisional worker here and re-prices at commit,
        // so rendering and pricing Decode now would be discarded - and could stall admission
        // on a slow backend for nothing.
        // A candidate can only be priced when its base is creditable. The Decode
        // price table needs an estimate for every candidate, so pricing a partial set
        // always falls back - after paying for the slowest render. Require the whole set.
        // Decode pricing also never renders on non-gRPC pools: only gRPC router_prompts
        // and direct token-id prompts price without a `/render` fan-out.
        let decode_expected = (!defer_decode || self.worker_pairs.is_some())
            && kv_aware_ops(decode_policy.as_ref()).is_some();
        let decode_requires_render =
            router_prompts.is_none() && http_input_requires_render(request, route);
        let decode_priced_here = decode_expected
            && !decode_requires_render
            && self.all_priceable(decode_workers, request, &allow_credit);
        let auth = (headers, self.api_key.as_deref());
        let (prefill_results, decode_results) = tokio::join!(
            self.tokenize(prefill_bases, request, route, auth, router_prompts),
            async {
                if decode_priced_here {
                    self.tokenize(decode_bases, request, route, auth, router_prompts)
                        .await
                } else {
                    HashMap::new()
                }
            },
        );
        let prepared = Self::build_prefill_inputs(request, &allow_credit, prefill_results);
        let mut hashes = PromptHashes::new();
        let prefill_prices = kv_aware_ops(prefill_policy.as_ref())
            .and_then(|kv| Self::prefill_prices(kv, prefill_workers, &prepared, &mut hashes));
        let decode_prices = if decode_priced_here {
            let kv = kv_aware_ops(decode_policy.as_ref()).expect("priced decode policy");
            self.decode_prices_from_results(
                kv,
                decode_workers,
                &allow_credit,
                &decode_results,
                &mut hashes,
            )
        } else {
            if decode_expected {
                crate::metrics::RouterMetrics::record_kv_placement_lookup("decode_unbound");
            }
            None
        };

        drop(hashes);
        metrics::histogram!("vllm_router_pd_kv_prepare_seconds")
            .record(started.elapsed().as_secs_f64());
        (prepared, prefill_prices, decode_prices)
    }

    /// Render the request against each base, or reuse the router's own ids.
    pub(super) async fn tokenize(
        &self,
        bases: Vec<String>,
        request: &Value,
        route: &str,
        (headers, api_key): (Option<&HeaderMap>, Option<&str>),
        router_prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> HashMap<String, Result<crate::backend::preprocess::HttpTokenInput, &'static str>> {
        match router_prompts {
            Some(prompts) => router_token_inputs(bases, request, prompts),
            None => {
                prepare_http_token_inputs(
                    &self.client,
                    bases,
                    request,
                    route,
                    headers,
                    api_key,
                    self.prefix_preparation_timeout,
                    self.render_images,
                )
                .await
            }
        }
    }

    /// Pure: rendered prompts plus credit eligibility become `PdPrefillInput`s.
    fn build_prefill_inputs(
        request: &Value,
        allow_credit: &HashMap<String, bool>,
        results: HashMap<String, Result<crate::backend::preprocess::HttpTokenInput, &'static str>>,
    ) -> HashMap<String, PdPrefillInput> {
        let mut prepared = HashMap::with_capacity(results.len());
        for (base, result) in results {
            let fallback = http_cache_read_fallback(request).or_else(|| {
                KvAwarePolicy::credit_fallback(
                    request.get("cache_salt").and_then(Value::as_str),
                    allow_credit.get(&base).copied().unwrap_or(false),
                )
            });
            let (prompts, image, fallback_reason, source) = match result {
                Ok(input) => (Some(input.prompts), input.image, fallback, input.source),
                Err(reason) => (None, None, Some(reason), reason),
            };
            crate::metrics::RouterMetrics::record_kv_routing_input("pd", source);
            let input = PdPrefillInput {
                prompts,
                image,
                allow_credit: fallback_reason.is_none(),
                fallback_reason,
            };
            metrics::gauge!("vllm_router_pd_identity_verified", "worker" => base.clone())
                .set(if input.allow_credit { 1.0 } else { 0.0 });
            prepared.insert(base, input);
        }
        prepared
    }

    fn prefill_prices<'tokens>(
        kv: &dyn KvAwareOps,
        workers: &[Arc<dyn Worker>],
        prepared: &'tokens HashMap<String, PdPrefillInput>,
        hashes: &mut PromptHashes<'tokens>,
    ) -> Option<PdWorkPrices> {
        let inputs: Vec<_> = workers
            .iter()
            .filter_map(|worker| {
                let input = prepared.get(worker.base_url())?;
                let prompts = input.prompts.as_deref()?;
                if let ([tokens], Some(image)) = (prompts, input.image.as_ref()) {
                    hashes.register_image(tokens, image);
                }
                Some((worker.as_ref(), prompts, input.allow_credit))
            })
            .collect();
        kv.prepare_prefill_prices(&inputs, hashes)
    }

    /// Pure: the Decode estimate over already-rendered prompts.
    ///
    /// Returns `None` when any candidate is unpriced, because one credited
    /// figure beside a full-price one would compare different units across the
    /// pool.
    fn decode_prices_from_results<'tokens>(
        &self,
        kv: &dyn KvAwareOps,
        workers: &[Arc<dyn Worker>],
        allow_credit: &HashMap<String, bool>,
        results: &'tokens HashMap<
            String,
            Result<crate::backend::preprocess::HttpTokenInput, &'static str>,
        >,
        hashes: &mut PromptHashes<'tokens>,
    ) -> Option<PdWorkPrices> {
        let inputs: Vec<_> = workers
            .iter()
            .filter_map(|worker| {
                let result = results.get(worker.base_url())?;
                match result {
                    Ok(input) => Some((
                        worker.as_ref(),
                        input.prompts.as_ref(),
                        allow_credit
                            .get(worker.base_url())
                            .copied()
                            .unwrap_or(false),
                    )),
                    Err(reason) => {
                        crate::metrics::RouterMetrics::record_kv_routing_input("pd_decode", reason);
                        None
                    }
                }
            })
            .collect();
        if inputs.len() != workers.len() {
            crate::metrics::RouterMetrics::record_kv_placement_lookup("decode_unpriced");
            return None;
        }
        kv.prepare_decode_prices(&inputs, hashes, self.nixl_decode_replay)
    }

    pub(super) fn local_prefill_revision(&self, worker: &dyn Worker) -> Option<u64> {
        let rank = u32::try_from(worker.dp_rank().unwrap_or(0)).ok()?;
        let base = worker.base_url();
        let revision = self.supervisor.local_prefill_revision(base, rank)?;
        if self.discovered_decodes.get().is_none() {
            return Some(revision);
        }
        let targets = self.targets.try_lock().ok()?;
        let target = targets.get(worker.url())?;
        let live = target.discovery.as_ref()?.strong_count() > 0;
        (live && target.revision == revision).then_some(revision)
    }

    /// Marginal Decode context per candidate, priced against the KV index.
    /// `hashes` is the caller's cache: the admission path shares it with the
    /// Prefill estimate, while the deferred commit starts a fresh one because it
    /// prices against the index as it stands at commit time.
    pub(super) async fn prepare_decode_prices(
        &self,
        workers: &[Arc<dyn Worker>],
        policy: &Arc<dyn LoadBalancingPolicy>,
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
        router_prompts: Option<&Arc<[Vec<u32>]>>,
    ) -> Option<PdWorkPrices> {
        // The only caller is the deferred commit, which prices against the index as it
        // stands now, so this owns its cache. The admission path shares one cache across both
        // stages through `prepare_stages`.
        let kv = kv_aware_ops(policy.as_ref())?;
        // Same no-render rule as admission: the commit path must not pay a
        // second fan-out for ids that cannot have changed.
        if router_prompts.is_none() && http_input_requires_render(request, route) {
            crate::metrics::RouterMetrics::record_kv_placement_lookup("decode_unbound");
            return None;
        }
        let bases: Vec<_> = workers
            .iter()
            .map(|worker| worker.base_url().to_owned())
            .collect();
        let allow_credit = self.credit_by_base(&bases, request).await;
        if !self.all_priceable(workers, request, &allow_credit) {
            crate::metrics::RouterMetrics::record_kv_placement_lookup("decode_unbound");
            return None;
        }
        let auth = (headers, self.api_key.as_deref());
        let results = self
            .tokenize(bases, request, route, auth, router_prompts)
            .await;
        self.decode_prices_from_results(
            kv,
            workers,
            &allow_credit,
            &results,
            &mut PromptHashes::new(),
        )
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(super) mod kv_input_tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::{kv_aware_ops, KvAwarePolicy, PromptHashes};
    use axum::extract::Request;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use reqwest::Client;
    use serde_json::json;

    /// Exercise the same preparation entry point as the request path. Decode is
    /// deferred so these prefill-only tests need no Decode pool.
    async fn prepare_prefill(
        state: &PdKvState,
        workers: &[Arc<dyn Worker>],
        policy: &Arc<dyn LoadBalancingPolicy>,
        request: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
    ) -> (HashMap<String, PdPrefillInput>, Option<PdWorkPrices>) {
        let (inputs, prices, _) = state
            .prepare_stages(
                workers,
                policy,
                &[],
                policy,
                request,
                route,
                headers,
                None,
                true,
            )
            .await;
        (inputs, prices)
    }

    #[test]
    fn prefill_prices_the_rendered_image() {
        use crate::kv_index::request_hash::ImagePrefix;
        use crate::kv_index::source::test_support::{
            full_binding, warm_test_image, TEST_IMAGE_HASH,
        };
        use crate::kv_index::{CacheKey, RoutableTarget};

        let policy = KvAwarePolicy::default();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://image-worker".into(),
            WorkerType::Regular,
        ));
        let base = worker.base_url().to_owned();
        let target = RoutableTarget {
            instance_id: Arc::from(base.as_str()),
            dp_rank: 0,
        };
        let binding = Arc::new(full_binding(target.clone(), 64));
        binding.begin_empty(0);
        warm_test_image(&binding);
        policy.register_target_with_cache_identity(
            &base,
            target,
            CacheKey {
                model: Arc::from("m"),
                block_size: 64,
            },
            binding,
        );
        let workers = [worker];
        let prepared = HashMap::from([(
            base,
            PdPrefillInput {
                prompts: Some(Arc::from([(0..129).collect()])),
                image: ImagePrefix::new(TEST_IMAGE_HASH, 60, 8, 129),
                allow_credit: true,
                fallback_reason: None,
            },
        )]);
        let prefill =
            PdKvState::prefill_prices(&policy, &workers, &prepared, &mut PromptHashes::default())
                .unwrap();
        let validated = prefill.validate(&workers);
        assert_eq!(
            validated
                .prefill_work(workers[0].url())
                .unwrap()
                .new_prefill_tokens,
            1
        );
    }

    #[tokio::test]
    async fn prompt_scoring_keeps_prefill_tokens_but_disables_pd_credit() {
        let state = PdKvState::new(Client::new());
        let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://worker".into(),
            WorkerType::Regular,
        ));
        let prompt: Vec<u32> = (0..65).collect();
        for (field, expected) in [
            (
                json!({"skip_reading_prefix_cache":true}),
                "skip_prefix_cache",
            ),
            (json!({"prompt_logprobs":0}), "unsupported_prompt_scoring"),
            (
                json!({"skip_reading_prefix_cache":false,"prompt_logprob_start":32}),
                "unsupported_prompt_scoring",
            ),
        ] {
            let mut body = json!({"model":"m","prompt":prompt});
            body.as_object_mut()
                .unwrap()
                .extend(field.as_object().unwrap().clone());
            let (result, prices) = prepare_prefill(
                &state,
                std::slice::from_ref(&worker),
                &policy,
                &body,
                "/v1/completions",
                None,
            )
            .await;
            let input = &result[worker.base_url()];
            assert_eq!(input.fallback_reason, Some(expected));
            assert!(!input.allow_credit);
            assert_eq!(input.prompts.as_ref().unwrap()[0].len(), 65);
            let prices = prices.unwrap();
            let work = prices.validate(std::slice::from_ref(&worker));
            assert_eq!(
                work.prefill_work(worker.url()).unwrap().new_prefill_tokens,
                65
            );
        }
    }

    #[tokio::test]
    async fn configured_worker_pairs_restrict_hybrid_and_preserve_full_workers() {
        let mut state = PdKvState::new(Client::new());
        state.worker_pairs = Some(HashMap::from([
            ("http://p0".into(), HashSet::from(["http://d0".into()])),
            ("http://p1".into(), HashSet::from(["http://d1".into()])),
        ]));
        let workers = |prefix: &str| -> Vec<Arc<dyn Worker>> {
            (0..2)
                .map(|i| {
                    Arc::new(BasicWorker::new(
                        format!("http://{prefix}{i}"),
                        WorkerType::Regular,
                    )) as Arc<dyn Worker>
                })
                .collect()
        };
        let p = workers("p");
        let d = workers("d");
        let pairs = state.allowed_worker_pairs(&p, &d).unwrap();
        assert_eq!(
            pairs,
            HashSet::from([
                (
                    PdEndpoint::for_worker(p[0].as_ref()),
                    PdEndpoint::for_worker(d[0].as_ref())
                ),
                (
                    PdEndpoint::for_worker(p[1].as_ref()),
                    PdEndpoint::for_worker(d[1].as_ref())
                )
            ])
        );
    }

    #[tokio::test]
    async fn unsupported_inputs_fall_back_without_control_or_tokenization_requests() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let app = axum::Router::new().fallback(move || {
            let calls = observed.clone();
            async move {
                calls.fetch_add(1, Ordering::Relaxed);
                StatusCode::INTERNAL_SERVER_ERROR
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = PdKvState::new(Client::new());
        let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            base.clone(),
            WorkerType::Regular,
        ))];
        for (route, request) in [
            (
                "/v1/completions",
                json!({"model":"m","prompt_embeds":[[0.1,0.2]]}),
            ),
            (
                "/v1/chat/completions",
                json!({"model":"m","messages":[{"role":"user","content":"hello"}],"lora_name":"unsupported"}),
            ),
            (
                "/v1/responses",
                json!({"model":"m","input":"hello","previous_response_id":"resp_1"}),
            ),
        ] {
            let (prepared, prices) =
                prepare_prefill(&state, &workers, &policy, &request, route, None).await;
            let input = &prepared[&base];
            assert!(input.prompts.is_none());
            assert!(prices
                .unwrap()
                .validate(&workers)
                .prefill_work(workers[0].url())
                .is_none());
            assert!(input.fallback_reason.is_some());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        task.abort();
    }

    #[tokio::test]
    async fn http_preparation_uses_backend_tokens_and_forwards_auth() {
        use axum::{
            routing::{get, post},
            Json, Router,
        };
        for (configured_key, forwarded_auth, expected_auth) in [
            (None, None, None),
            (None, Some("Bearer caller"), Some("Bearer caller")),
            (
                Some("backend-key"),
                Some("Bearer caller"),
                Some("Bearer backend-key"),
            ),
        ] {
            let app = Router::new()
                .route(
                    "/get_server_info",
                    get(|| async {
                        Json(json!({"model_id":"m","block_size":16,"instance_id":"p"}))
                    }),
                )
                .route("/kv_event_sources", get(|| async { Json(json!({})) }))
                .route(
                    "/v1/models",
                    get(|| async { Json(json!({"data":[{"id":"m","parent":null}]})) }),
                )
                .route(
                    "/tokenize",
                    post(
                        move |headers: HeaderMap, Json(body): Json<Value>| async move {
                            assert_eq!(
                                headers
                                    .get("authorization")
                                    .map(|value| value.to_str().unwrap()),
                                expected_auth
                            );
                            assert_eq!(body["prompt"], "hello");
                            Json(json!({"tokens":[7,8,9],"count":3,"max_model_len":128}))
                        },
                    ),
                );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let mut state = PdKvState::new(reqwest::Client::new());
            state.api_key = configured_key.map(str::to_owned);
            let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
            let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
                base.clone(),
                WorkerType::Regular,
            ))];
            let mut headers = HeaderMap::new();
            if let Some(auth) = forwarded_auth {
                headers.insert("authorization", auth.parse().unwrap());
            }
            state
                .bind(&workers, kv_aware_ops(policy.as_ref()).unwrap())
                .await;
            let (inputs, _) = prepare_prefill(
                &state,
                &workers,
                &policy,
                &json!({"model":"m","prompt":"hello"}),
                "/v1/completions",
                Some(&headers),
            )
            .await;
            assert_eq!(
                inputs[&base].prompts.as_deref(),
                Some([vec![7, 8, 9]].as_slice())
            );
            let work = &kv_aware_ops(policy.as_ref())
                .unwrap()
                .estimate_prefill_work(
                    &[(workers[0].as_ref(), &[vec![7, 8, 9]], true)],
                    &mut PromptHashes::new(),
                )[0];
            assert_eq!(work.new_prefill_tokens, 3);
            assert!(!work.placement_verified); // No event source: exact tokens, zero fabricated credit.
            task.abort();
        }
    }

    pub(in crate::routers::http) struct TestPublisher {
        live: zmq::Socket,
        replay: zmq::Socket,
        topic: &'static str,
    }

    impl TestPublisher {
        pub(in crate::routers::http) fn new(topic: &'static str) -> Self {
            let context = zmq::Context::new();
            let bound = |kind| {
                let socket = context.socket(kind).unwrap();
                socket.set_linger(0).unwrap();
                if kind == zmq::XPUB {
                    // Report a replacement SUB even while the old pipe is closing.
                    socket.set_xpub_verbose(true).unwrap();
                }
                socket.bind("tcp://127.0.0.1:*").unwrap();
                socket
            };
            Self {
                live: bound(zmq::XPUB),
                replay: bound(zmq::ROUTER),
                topic,
            }
        }

        fn endpoints(&self) -> (String, String) {
            (
                self.live.get_last_endpoint().unwrap().unwrap(),
                self.replay.get_last_endpoint().unwrap().unwrap(),
            )
        }

        fn layout(&self, model: &str) -> Value {
            json!({
                "schema_version": 1,
                "adapters": [],
                "ranks": [{
                    "rank": 0, "model": model, "weight_version": "default",
                    "publisher_topic": self.topic, "instance_topic": true,
                    "hash_algorithm": "sha256_cbor", "full_hashes": true, "hash_seed": "0",
                    "hash_block_size": 16, "hash_lookahead_tokens": 0, "speculative_tokens": 0,
                    "prefix_caching": true, "declared_groups": 1, "transfer": null,
                    "groups": [{
                        "group_idx": 0, "kind": "full_attention", "spec_type": "FullAttentionSpec",
                        "block_size": 16, "prefix_cacheable": true, "prefix_replay_tokens": 0
                    }]
                }]
            })
        }

        pub(in crate::routers::http) fn static_source(
            &self,
            model: &str,
        ) -> crate::config::PdKvEventSources {
            let (live, replay) = self.endpoints();
            crate::config::PdKvEventSources {
                endpoints: vec![live],
                replay_endpoints: Some(vec![replay]),
                block_size: 16,
                model: Some(model.into()),
                hybrid: Some(serde_json::from_value(self.layout(model)).unwrap()),
            }
        }

        async fn replay_empty_and_publish(&self, rank: u32, events: &[crate::kv_index::KVEvent]) {
            async fn receive(
                socket: &zmq::Socket,
                matches: impl Fn(&[Vec<u8>]) -> bool,
            ) -> Vec<Vec<u8>> {
                tokio::time::timeout(Duration::from_secs(3), async {
                    loop {
                        match socket.recv_multipart(zmq::DONTWAIT) {
                            Ok(frames) if matches(&frames) => return frames,
                            Ok(_) => continue,
                            Err(zmq::Error::EAGAIN) => {
                                tokio::time::sleep(Duration::from_millis(2)).await
                            }
                            Err(error) => panic!("KV test publisher receive: {error}"),
                        }
                    }
                })
                .await
                .expect("subscriber did not connect")
            }

            // Ignore the retired SUB's unsubscribe and any queued idle replay.
            let subscription = [b"\x01".as_slice(), self.topic.as_bytes()].concat();
            receive(&self.live, |frames| frames[0] == subscription).await;
            let request = receive(&self.replay, |frames| {
                frames.last().unwrap().as_slice() == 0_u64.to_be_bytes()
            })
            .await;
            self.replay
                .send_multipart(
                    [
                        request[0].as_slice(),
                        &[],
                        &[],
                        &(-1_i64).to_be_bytes(),
                        &[],
                    ],
                    0,
                )
                .unwrap();
            let payload =
                crate::kv_index::source::test_support::event_payload(1.0, events, Some(rank));
            self.live
                .send_multipart([self.topic.as_bytes(), &0_i64.to_be_bytes(), &payload], 0)
                .unwrap();
        }
    }

    #[test]
    fn static_bypass_requires_http_and_plain_full_attention_publishers() {
        let url = "http://decode:8000";
        let mut source = TestPublisher::new("kv/boot").static_source("m");
        assert!(source.supports_prefill_bypass(url));
        assert!(!source.supports_prefill_bypass("grpc://decode:50051"));
        let mut layout_only = source.clone();
        layout_only.endpoints.clear();
        layout_only.replay_endpoints = None;
        assert!(!layout_only.supports_prefill_bypass(url));
        source.hybrid.as_mut().unwrap().ranks[0].speculative_tokens = 1;
        assert!(!source.supports_prefill_bypass(url));
        source.hybrid = None;
        assert!(!source.supports_prefill_bypass(url));
    }

    #[tokio::test]
    async fn discovered_and_static_sources_enable_real_prefix_credit() {
        use crate::kv_index::source::test_support::full_store;
        use crate::kv_index::KVEvent;
        use axum::{routing::get, Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

        for (static_source, rank) in [(false, 0_u32), (true, 0), (false, 3)] {
            let publisher = TestPublisher::new("kv/boot");
            let (endpoint, replay_endpoint) = publisher.endpoints();
            let probes = Arc::new(AtomicUsize::new(0));
            let mut app = Router::new().route(
                "/v1/models",
                get(|| async { Json(json!({"data":[{"id":"m","parent":null}]})) }),
            );
            if !static_source {
                let info_probes = probes.clone();
                let source_probes = probes.clone();
                let layout_probes = probes.clone();
                let sources = json!({(rank.to_string()): {
                    "publisher": "zmq", "endpoint": endpoint, "replay_endpoint": replay_endpoint,
                    "topic": publisher.topic, "enable_kv_cache_events": true
                }});
                let mut layout = publisher.layout("engine-model");
                layout["ranks"][0]["rank"] = json!(rank);
                if rank != 0 {
                    app = app.route("/metrics", get(move || async move {
                        format!("vllm:cache_config_info{{engine=\"{rank}\",prefix_caching_hash_algo=\"sha256_cbor\"}} 1\n")
                    }));
                }
                app = app
                    .route("/server_info", get(move || {
                        let probes = info_probes.clone();
                        async move {
                            probes.fetch_add(1, Ordering::Relaxed);
                            Json(json!({"vllm_config":{
                                "model_config":{"model":"engine-model"}, "cache_config":{"block_size":16}
                            }}))
                        }
                    }))
                    .route("/kv_event_sources", get(move || {
                        let (probes, sources) = (source_probes.clone(), sources.clone());
                        async move {
                            probes.fetch_add(1, Ordering::Relaxed);
                            Json(sources)
                        }
                    }))
                    .route("/kv_routing_capabilities", get(move || {
                        let (probes, layout) = (layout_probes.clone(), layout.clone());
                        async move {
                            probes.fetch_add(1, Ordering::Relaxed);
                            Json(layout)
                        }
                    }));
            }
            let app = app.layer(axum::middleware::from_fn(
                |request: Request, next: axum::middleware::Next| async move {
                    if request
                        .headers()
                        .get("authorization")
                        .and_then(|value| value.to_str().ok())
                        != Some("Bearer pd-test-key")
                    {
                        return StatusCode::UNAUTHORIZED.into_response();
                    }
                    next.run(request).await
                },
            ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let sources = if static_source {
                HashMap::from([(base.clone(), publisher.static_source("m"))])
            } else {
                HashMap::new()
            };
            let mut state = PdKvState::new_with_statics(reqwest::Client::new(), sources);
            state.api_key = Some("pd-test-key".to_owned());
            state.supervisor.set_worker_auth(
                WorkerAuth::new(state.api_key.as_deref(), std::iter::empty(), false).unwrap(),
            );
            let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
            let ops = kv_aware_ops(policy.as_ref()).unwrap();
            let workers: Vec<Arc<dyn Worker>> = if rank == 0 {
                vec![Arc::new(BasicWorker::new(
                    base.clone(),
                    WorkerType::Regular,
                ))]
            } else {
                vec![Arc::new(crate::core::DPAwareWorker::new(
                    base.clone(),
                    0,
                    8,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ))]
            };
            let tokens: Vec<u32> = (0..33).collect();
            let request = json!({"model":"m", "prompt":tokens});
            state.bind(&workers, ops).await;
            assert_eq!(
                probes.load(Ordering::Relaxed),
                if static_source { 0 } else { 3 }
            );

            let initial =
                prepare_prefill(&state, &workers, &policy, &request, "/v1/completions", None).await;
            let initial_prices = initial.1.unwrap();
            let validated = initial_prices.validate(&workers);
            let work = validated.prefill_work(workers[0].url()).unwrap();
            assert_eq!(work.new_prefill_tokens, 33);
            assert!(work.placement_verified);

            publisher
                .replay_empty_and_publish(
                    rank,
                    &[KVEvent::BlockStored(full_store(&tokens[..32], 16, None))],
                )
                .await;
            tokio::time::timeout(Duration::from_secs(3), async {
                loop {
                    let work = &ops.estimate_prefill_work(
                        &[(workers[0].as_ref(), std::slice::from_ref(&tokens), true)],
                        &mut PromptHashes::new(),
                    )[0];
                    if work.new_prefill_tokens == 1 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("subscriber should ingest the warm prefix");

            let warm =
                prepare_prefill(&state, &workers, &policy, &request, "/v1/completions", None).await;
            let warm_prices = warm.1.unwrap();
            let validated = warm_prices.validate(&workers);
            let work = validated.prefill_work(workers[0].url()).unwrap();
            assert_eq!(work.new_prefill_tokens, 1);
            assert!(work.placement_verified);
            drop(validated);
            let revision = state.local_prefill_revision(workers[0].as_ref());
            assert!(revision.is_some(), "publisher rank {rank}");
            assert!(state.supervisor.local_prefill_revision(&base, 3).is_none());
            drop(state);
            task.abort();
        }
    }

    async fn models_server() -> (String, tokio::task::JoinHandle<()>) {
        use axum::{routing::get, Json, Router};
        let models = || async { Json(json!({"data":[{"id":"m","parent":null}]})) };
        let app = Router::new()
            .route("/p/v1/models", get(models))
            .route("/d/v1/models", get(models));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, task)
    }

    #[tokio::test]
    async fn decode_removal_preserves_same_url_kv_replacement() {
        use crate::core::DPAwareWorker;
        use crate::routers::http::pd_router::tests::create_test_pd_router;

        let (base, server) = models_server().await;
        let url = format!("{base}/d");
        for (dp_expanded, before_detach) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let publisher = TestPublisher::new("kv/decode-replacement");
            let mut router = create_test_pd_router();
            let policy = Arc::new(KvAwarePolicy::default());
            router.policy_registry.set_decode_policy(policy.clone());
            let gate = Arc::new(DetachGate {
                before_detach,
                gate: PauseGate::default(),
            });
            let mut state = PdKvState::new_with_statics(
                router.client.clone(),
                HashMap::from([(url.clone(), publisher.static_source("m"))]),
            );
            state.registry = Some(router.worker_registry.clone());
            state.decode_policy = Some(policy.clone());
            state.detach_gate = Some(gate.clone());
            let state = Arc::new(state);
            router.kv_state = Some(state.clone());

            let worker = || -> Arc<dyn Worker> {
                if dp_expanded {
                    Arc::new(DPAwareWorker::new(url.clone(), 0, 2, WorkerType::Decode))
                } else {
                    Arc::new(BasicWorker::new(url.clone(), WorkerType::Decode))
                }
            };
            let old = worker();
            router.policy_registry.on_worker_added(old.model_id(), None);
            router.worker_registry.register(old.clone());
            state.bind_refresh().await;
            let decode_work = |worker: &dyn Worker| {
                policy.estimate_decode_work(
                    &[(worker, &[vec![1, 2, 3]], true)],
                    &mut PromptHashes::new(),
                )[0]
                .additional_tokens
            };
            assert!(decode_work(old.as_ref()).is_some());
            let old_revision = state.targets.lock().await[old.url()].revision;

            let removal = {
                let router = router.clone();
                let url = url.clone();
                tokio::spawn(async move { router.remove_decode_server(&url).await })
            };
            tokio::time::timeout(Duration::from_secs(3), gate.gate.paused.notified())
                .await
                .expect("removal did not reach the detach gate");
            assert!(router.worker_registry.get_by_url(old.url()).is_none());
            if !before_detach {
                assert_eq!(decode_work(old.as_ref()), None);
            }

            let replacement = worker();
            router
                .policy_registry
                .on_worker_added(replacement.model_id(), None);
            router.worker_registry.register(replacement.clone());
            state.bind_refresh().await;
            assert!(decode_work(replacement.as_ref()).is_some());
            let revision = {
                let targets = state.targets.lock().await;
                let target = &targets[replacement.url()];
                assert!(target.is_owned_by(&replacement));
                assert_ne!(target.revision, old_revision);
                target.revision
            };

            gate.gate.resume.notify_one();
            removal.await.unwrap().unwrap();
            assert!(
                decode_work(replacement.as_ref()).is_some(),
                "old removal detached the replacement (DP-expanded={dp_expanded}, replacement before detach={before_detach})"
            );
            state.bind_refresh().await;
            assert_eq!(
                state.targets.lock().await[replacement.url()].revision,
                revision,
            );
            assert!(decode_work(replacement.as_ref()).is_some());
            assert_eq!(
                router.policy_registry.get_worker_counts(),
                HashMap::from([(replacement.model_id().to_owned(), 1)])
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn worker_removal_preserves_replacement_source_before_target_binding() {
        let (base, server) = models_server().await;
        let url = format!("{base}/d");
        let publisher = TestPublisher::new("kv/source-retirement");
        let registry = Arc::new(WorkerRegistry::new());
        let policy = Arc::new(KvAwarePolicy::default());
        let gate = Arc::new(PauseGate::default());
        let mut state = PdKvState::new_with_statics(
            Client::new(),
            HashMap::from([(url.clone(), publisher.static_source("m"))]),
        );
        state.registry = Some(registry.clone());
        state.decode_policy = Some(policy.clone());
        state.source_retirement_gate = Some(gate.clone());
        let worker =
            || -> Arc<dyn Worker> { Arc::new(BasicWorker::new(url.clone(), WorkerType::Decode)) };
        registry.register(worker());
        state.bind_refresh().await;
        let old = state.supervisor.worker_registration(&url).unwrap();
        assert!(old.provider.is_some());

        let removed = registry.remove_by_url(&url).unwrap();
        let mut removal = std::pin::pin!(state.unregister_worker(&removed, Some(policy.as_ref())));
        assert!(futures::poll!(&mut removal).is_pending());
        gate.paused.notified().await;
        let replacement = worker();
        registry.register(replacement.clone());

        // Let discovery publish while removal still holds `targets`, so the
        // replacement cannot rely on having a target owner to protect its source.
        let mut refresh = std::pin::pin!(state.bind_refresh());
        let fresh = tokio::time::timeout(CONTROL_TIMEOUT, async {
            loop {
                assert!(futures::poll!(&mut refresh).is_pending());
                if let Some(source) = state.supervisor.worker_registration(&url) {
                    if source.revision != old.revision && source.provider.is_some() {
                        break source;
                    }
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("replacement source was not discovered");

        gate.resume.notify_one();
        removal.await;
        let current = state.supervisor.worker_registration(&url).unwrap();
        assert_eq!(current.revision, fresh.revision);
        assert!(current.provider.is_some());
        refresh.await;
        let targets = state.targets.lock().await;
        assert!(targets[replacement.url()].is_owned_by(&replacement));
        assert_eq!(targets[replacement.url()].revision, fresh.revision);
        server.abort();
    }

    #[tokio::test]
    async fn pd_removal_preserves_same_url_cache_aware_replacement() {
        use crate::config::PolicyConfig;
        use crate::policies::{CacheAwareCandidate, CacheAwarePolicy};
        use crate::routers::http::pd_router::tests::create_test_pd_router;
        use axum::{routing::get, Router};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new().route("/health", get(|| async { "ok" })),
            )
            .await
            .unwrap();
        });
        for (prefill, dp_size) in [(true, 1), (false, 1), (true, 2), (false, 2)] {
            let mut router = create_test_pd_router();
            router.dp_size = dp_size;
            router.policy_registry = Arc::new(crate::policies::PolicyRegistry::new(
                PolicyConfig::CacheAware {
                    cache_threshold: 0.3,
                    balance_abs_threshold: 32,
                    balance_rel_threshold: 1.5,
                    eviction_interval_secs: 0,
                    max_tree_size: 1024,
                },
            ));
            // The selected role's KV policy is what makes removal yield; its
            // independent model policy still tracks cache-aware affinity.
            let kv = Arc::new(KvAwarePolicy::default());
            if prefill {
                router.policy_registry.set_prefill_policy(kv);
            } else {
                router.policy_registry.set_decode_policy(kv);
            }
            let state = Arc::new(PdKvState::new(router.client.clone()));
            router.kv_state = Some(state.clone());
            let add = || async {
                if prefill {
                    router.add_prefill_server(url.clone(), None).await
                } else {
                    router.add_decode_server(url.clone()).await
                }
                .unwrap();
            };
            add().await;
            let registered = router.worker_registry.get_all();
            let model = registered[0].model_id();
            let policy = router.policy_registry.get_policy(model).unwrap();
            let cache = policy.as_any().downcast_ref::<CacheAwarePolicy>().unwrap();
            for worker in &registered {
                cache.commit_placement("adapter", "retired prefix", worker.url());
            }

            let targets = state.targets.lock().await;
            let mut removal = std::pin::pin!(async {
                if prefill {
                    router.remove_prefill_server(&url).await
                } else {
                    router.remove_decode_server(&url).await
                }
            });
            assert!(futures::poll!(&mut removal).is_pending());
            // For DP, re-add just the removed rank through the management API;
            // add_*_server rejects a base URL when the other rank is still live.
            let retired = registered
                .iter()
                .find(|worker| router.worker_registry.get_by_url(worker.url()).is_none())
                .unwrap();
            let manager = crate::routers::router_manager::RouterManager::new(
                crate::config::RouterConfig {
                    intra_node_data_parallel_size: dp_size,
                    ..Default::default()
                },
                router.client.clone(),
                router.worker_registry.clone(),
                router.policy_registry.clone(),
            );
            if dp_size == 1 {
                add().await;
            } else {
                manager
                    .add_worker(crate::protocols::worker_spec::WorkerConfigRequest {
                        url: retired.url().into(),
                        model_id: Some(model.into()),
                        worker_type: Some(if prefill { "prefill" } else { "decode" }.into()),
                        bootstrap_port: None,
                        priority: None,
                        cost: None,
                        labels: HashMap::new(),
                    })
                    .await
                    .unwrap();
            }
            let replacement = router.worker_registry.get_by_url(retired.url()).unwrap();
            assert!(!Arc::ptr_eq(&replacement, retired));
            let match_rate = |prompt| {
                cache
                    .evaluate_initial_placement(
                        "adapter",
                        prompt,
                        &[CacheAwareCandidate {
                            target_id: retired.url(),
                            kv_pressure: 0.0,
                        }],
                    )
                    .unwrap()
                    .match_rate
            };
            let retired_match = match_rate("retired prefix");
            cache.commit_placement("adapter", "fresh prefix", replacement.url());

            drop(targets);
            removal.await.unwrap();
            assert_eq!(
                match_rate("fresh prefix"),
                1.0,
                "old cleanup erased the replacement's prefix"
            );
            assert_eq!(
                retired_match, 0.0,
                "the replacement saw retired cache affinity"
            );
            assert!(cache.has_worker(replacement.as_ref()));
            assert!(Arc::ptr_eq(
                &replacement,
                &router.worker_registry.get_by_url(retired.url()).unwrap()
            ));
            assert_eq!(
                router.policy_registry.get_worker_counts().get(model),
                Some(&1)
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn dp_removal_preserves_later_rank_replaced_during_cleanup() {
        use crate::core::DPAwareWorker;
        use crate::routers::http::pd_router::tests::create_test_pd_router;

        let url = "http://decode:8000";
        let mut router = create_test_pd_router();
        router
            .policy_registry
            .set_decode_policy(Arc::new(KvAwarePolicy::default()));
        let mut state = PdKvState::new(router.client.clone());
        state.registry = Some(router.worker_registry.clone());
        let state = Arc::new(state);
        router.kv_state = Some(state.clone());

        let worker = |rank| -> Arc<dyn Worker> {
            Arc::new(DPAwareWorker::new(url.into(), rank, 2, WorkerType::Decode))
        };
        let ranks = [worker(0), worker(1)];
        for rank in &ranks {
            router
                .policy_registry
                .on_worker_added(rank.model_id(), None);
            router.worker_registry.register(rank.clone());
        }

        // Prevent the first retirement from finishing KV cleanup so the second
        // rank is still in the registry but has already been snapshotted.
        let targets = state.targets.lock().await;
        let mut removal = std::pin::pin!(router.remove_decode_server(url));
        assert!(futures::poll!(&mut removal).is_pending());
        let live = router.worker_registry.get_all();
        assert_eq!(live.len(), 1);
        let later_rank = &live[0]; // Registry iteration is not ordered by rank.
        assert!(ranks.iter().any(|rank| Arc::ptr_eq(rank, later_rank)));
        let replacement = worker(later_rank.dp_rank().unwrap());
        let registration = router
            .worker_registry
            .register_with_previous(replacement.clone());
        assert!(Arc::ptr_eq(&registration.previous.unwrap(), later_rank));
        drop(targets);

        let result = removal.await.unwrap();
        let remaining = router.worker_registry.get_all();
        assert_eq!(
            remaining.len(),
            1,
            "the stale snapshot removed the replacement"
        );
        assert!(Arc::ptr_eq(&remaining[0], &replacement));
        assert_eq!(
            result,
            format!("Successfully removed 1 decode server(s) for {url}")
        );
        assert_eq!(
            router.policy_registry.get_worker_counts(),
            HashMap::from([(replacement.model_id().to_owned(), 1)])
        );
    }

    #[tokio::test]
    async fn worker_removal_does_not_wait_for_source_discovery() {
        for replace in [false, true] {
            check_worker_removal_during_probe(replace).await;
        }
    }

    #[tokio::test]
    async fn removed_base_in_stale_snapshot_cannot_allocate_source_lifecycle() {
        let registry = WorkerRegistry::new();
        let url = "http://127.0.0.1:1";
        let stale_snapshot = HashSet::from([url.to_owned()]);
        let state = PdKvState::new(Client::new());
        let registrations = state
            .supervisor
            .refresh_pd_workers(
                &stale_snapshot,
                &HashSet::new(),
                &HashSet::new(),
                Some(&registry),
                |registry| {
                    KvIndexSupervisor::current_pd_source_bases(registry, &stale_snapshot, &|_| {
                        false
                    })
                },
            )
            .await;
        assert!(!registrations.contains_key(url));
    }

    #[tokio::test]
    async fn discovered_decode_source_tracks_sender_not_temporary_worker() {
        let (server_url, server) = models_server().await;
        let base = format!("{server_url}/d");
        let sender: Arc<[u8]> = Arc::from([1]);
        let handle = Arc::downgrade(&sender);
        let publisher = TestPublisher::new("kv/discovered-decode");
        let mut state = PdKvState::new_with_statics(
            Client::new(),
            HashMap::from([(base.clone(), publisher.static_source("m"))]),
        );
        state.registry = Some(Arc::new(WorkerRegistry::new()));
        state.decode_policy = Some(Arc::new(KvAwarePolicy::default()));
        let url = base.clone();
        state.track_zmq_decodes(Box::new(move |handles| {
            handles.insert(url.clone(), handle.clone());
            Ok(vec![Arc::new(BasicWorker::new(
                url.clone(),
                WorkerType::Decode,
            ))])
        }));
        state.bind_refresh().await;
        assert!(state.has_source_for_test(&base));
        let revision = state.targets.lock().await[&base].revision;
        state.bind_refresh().await;
        assert_eq!(state.targets.lock().await[&base].revision, revision);
        drop(sender);
        state.bind_refresh().await;
        assert!(!state.has_source_for_test(&base));
        assert!(!state.has_target_for_test(&base).await);
        server.abort();
    }

    #[tokio::test]
    async fn stale_snapshot_retires_installed_source_and_target() {
        use axum::{routing::get, Json, Router};

        let app = Router::new().route(
            "/v1/models",
            get(|| async { Json(json!({"data":[{"id":"m","parent":null}]})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let publisher = TestPublisher::new("kv/stale-snapshot");
        let policy = Arc::new(KvAwarePolicy::default());

        for replace in [false, true] {
            let registry = Arc::new(WorkerRegistry::new());
            let worker = || -> Arc<dyn Worker> {
                Arc::new(BasicWorker::new(base.clone(), WorkerType::Decode))
            };
            let old = worker();
            registry.register(old.clone());
            let state = PdKvState::bind_decode_source_for_test(
                registry.clone(),
                policy.clone(),
                base.clone(),
                publisher.static_source("m"),
            )
            .await;
            assert!(state.has_source_for_test(&base));
            assert!(state.has_target_for_test(&base).await);
            let snapshot = registry.get_decode_workers();

            // Registry mutation wins after the snapshot but before source reconciliation.
            // Async detach has not run yet.
            registry.remove_by_url(&base).unwrap();
            let replacement = replace.then(|| {
                let new = worker();
                registry.register(new.clone());
                new
            });
            state
                .bind_pools(
                    [(&[], None), (&snapshot, Some(policy.as_ref()))],
                    &mut *state.source_owners.lock().await,
                )
                .await;
            assert!(!state.has_source_for_test(&base));
            assert!(!state.has_target_for_test(&base).await);
            if let Some(new) = replacement {
                state.bind_refresh().await;
                assert!(state.has_source_for_test(&base));
                assert!(state
                    .targets
                    .lock()
                    .await
                    .get(&base)
                    .unwrap()
                    .is_owned_by(&new));
            }
        }
        server.abort();
    }

    async fn check_worker_removal_during_probe(replace: bool) {
        use axum::{routing::get, Json, Router};
        use tokio::sync::Notify;

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let app = Router::new().route(
            "/get_server_info",
            get({
                let (entered, release) = (entered.clone(), release.clone());
                move || {
                    let (entered, release) = (entered.clone(), release.clone());
                    async move {
                        entered.notify_one();
                        release.notified().await;
                        Json(json!({"model_id": "m", "kv_block_size": 16}))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::new(BasicWorker::new(url.clone(), WorkerType::Decode)));
        let policy = Arc::new(KvAwarePolicy::default());
        let mut state = PdKvState::new(Client::new());
        state.registry = Some(registry.clone());
        state.decode_policy = Some(policy.clone());
        let state = Arc::new(state);
        let refresh = {
            let state = state.clone();
            tokio::spawn(async move { state.bind_refresh().await })
        };
        tokio::time::timeout(Duration::from_secs(1), entered.notified())
            .await
            .expect("source probe did not start");
        let removed = registry.remove_by_url(&url).unwrap();
        tokio::time::timeout(
            Duration::from_millis(500),
            state.unregister_worker(&removed, Some(policy.as_ref())),
        )
        .await
        .expect("worker removal must finish while the source probe is blocked");
        if replace {
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorker::new(url.clone(), WorkerType::Decode));
            registry.register(worker.clone());
            policy.register_worker(worker.as_ref(), None, None);
            state.targets.lock().await.insert(
                url.clone(),
                TargetRegistration {
                    revision: 1,
                    decode: true,
                    owner: Arc::downgrade(&worker),
                    discovery: None,
                },
            );
        }
        release.notify_one();
        refresh.await.unwrap();
        assert_eq!(
            state
                .targets
                .lock()
                .await
                .get(&url)
                .map(|binding| binding.revision),
            replace.then_some(1),
        );
        server.abort();
    }

    #[tokio::test]
    async fn same_url_prefill_replacement_retires_kv_before_refresh() {
        use crate::config::{PolicyConfig, RouterConfig};
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::PolicyRegistry;
        use crate::protocols::worker_spec::WorkerConfigRequest;
        use crate::routers::router_manager::RouterManager;
        use axum::{routing::get, Json, Router};
        use tokio::sync::Notify;

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let app = Router::new().route(
            "/get_server_info",
            get({
                let (entered, release) = (entered.clone(), release.clone());
                move || {
                    let (entered, release) = (entered.clone(), release.clone());
                    async move {
                        entered.notify_one();
                        release.notified().await;
                        Json(json!({"model_id": "m", "kv_block_size": 16}))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let policy = Arc::new(KvAwarePolicy::default());
        policies.set_prefill_policy(policy.clone());
        let client = Client::new();
        let manager = RouterManager::new(
            RouterConfig::default(),
            client.clone(),
            registry.clone(),
            policies,
        );
        let request = || WorkerConfigRequest {
            url: url.clone(),
            model_id: Some("m".into()),
            worker_type: Some("prefill".into()),
            bootstrap_port: None,
            priority: None,
            cost: None,
            labels: HashMap::from([("served_model_aliases".into(), "".into())]),
        };
        manager.add_worker(request()).await.unwrap();
        let previous = registry.get_by_url(&url).unwrap();
        let prompts = [(0..17).collect::<Vec<u32>>()];
        let target = RoutableTarget {
            instance_id: Arc::from("retired-prefill"),
            dp_rank: 0,
        };
        let binding = Arc::new(full_binding(target.clone(), 16));
        binding.begin_empty(0);
        warm_full(&binding, 0, &prompts[0][..16]);
        policy.register_target_with_cache_identity(
            &url,
            target,
            CacheKey {
                model: Arc::from("m"),
                block_size: 16,
            },
            binding,
        );
        let prefill_work = |worker: &dyn Worker| {
            policy.estimate_prefill_work(&[(worker, &prompts, true)], &mut PromptHashes::new())[0]
                .new_prefill_tokens
        };
        assert_eq!(prefill_work(previous.as_ref()), 1);

        let mut state = PdKvState::new(client);
        state.registry = Some(registry.clone());
        state.prefill_policy = Some(policy.clone());
        let mut refresh = std::pin::pin!(state.bind_refresh());
        tokio::time::timeout(Duration::from_secs(1), async {
            tokio::select! {
                () = entered.notified() => {},
                () = &mut refresh => panic!("refresh completed before the source probe"),
            }
        })
        .await
        .expect("refresh did not reach the source probe");

        manager.add_worker(request()).await.unwrap();
        let replacement = registry.get_by_url(&url).unwrap();
        assert!(!Arc::ptr_eq(&previous, &replacement));
        assert_eq!(
            prefill_work(replacement.as_ref()),
            17,
            "replacement inherited old cache credit before refresh"
        );
        assert!(!policy.target_registered(&url));

        release.notify_one();
        refresh.await;
        assert!(
            !policy.target_registered(&url),
            "the stale refresh reinstalled a binding"
        );
        assert!(!state.targets.lock().await.contains_key(&url));
        assert_eq!(prefill_work(replacement.as_ref()), 17);

        release.notify_one();
        state.bind_refresh().await;
        assert!(policy.target_registered(&url));
        assert!(state.targets.lock().await[&url].is_owned_by(&replacement));
        server.abort();
    }

    #[tokio::test]
    async fn same_url_prefill_replacement_revalidates_warm_supervisor_source() {
        use crate::config::PolicyConfig;
        use crate::kv_index::source::test_support::full_store;
        use crate::kv_index::KVEvent;
        use crate::policies::PolicyRegistry;
        use axum::{routing::get, Json, Router};
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::sync::Notify;

        let publisher = TestPublisher::new("kv/prefill-replacement");
        let (endpoint, replay_endpoint) = publisher.endpoints();
        let sources = json!({"0": {
            "publisher": "zmq", "endpoint": endpoint, "replay_endpoint": replay_endpoint,
            "topic": publisher.topic, "enable_kv_cache_events": true
        }});
        let pause_probe = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let app = Router::new()
            .route(
                "/v1/models",
                get({
                    let (pause_probe, entered, release) =
                        (pause_probe.clone(), entered.clone(), release.clone());
                    move || {
                        let (pause_probe, entered, release) =
                            (pause_probe.clone(), entered.clone(), release.clone());
                        async move {
                            // The hybrid source monitor checks event sources, not models.
                            if pause_probe.swap(false, Ordering::SeqCst) {
                                entered.notify_one();
                                release.notified().await;
                            }
                            Json(json!({"data":[{"id":"m","parent":null}]}))
                        }
                    }
                }),
            )
            .route(
                "/kv_event_sources",
                get(move || async move { Json(sources) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let policy = Arc::new(KvAwarePolicy::default());
        policies.set_prefill_policy(policy.clone());
        let mut state = PdKvState::new_with_statics(
            Client::new(),
            HashMap::from([(url.clone(), publisher.static_source("m"))]),
        );
        state.registry = Some(registry.clone());
        state.prefill_policy = Some(policy.clone());
        let register = || {
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
                url.clone(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ));
            registry.register_with_notification(worker.clone(), |worker, previous| {
                policies.notify_consumer_registered(worker, previous, None);
            });
            worker
        };
        let previous = register();
        state.bind_refresh().await;
        let old_source = state.supervisor.worker_registration(&url).unwrap();
        assert!(old_source.provider.is_some());
        let prompts = [(0..17).collect::<Vec<u32>>()];
        let prefill_work = |worker: &dyn Worker| {
            policy.estimate_prefill_work(&[(worker, &prompts, true)], &mut PromptHashes::new())[0]
                .new_prefill_tokens
        };
        let events = [KVEvent::BlockStored(full_store(
            &prompts[0][..16],
            16,
            None,
        ))];
        publisher.replay_empty_and_publish(0, &events).await;
        tokio::time::timeout(Duration::from_secs(3), async {
            while prefill_work(previous.as_ref()) != 1 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("old supervisor source did not warm");

        pause_probe.store(true, Ordering::SeqCst);
        let replacement = register();
        assert_eq!(prefill_work(replacement.as_ref()), 17);
        assert_eq!(
            state.supervisor.worker_registration(&url).unwrap().revision,
            old_source.revision
        );
        let mut refresh = std::pin::pin!(state.bind_refresh());
        tokio::time::timeout(Duration::from_secs(1), async {
            tokio::select! {
                () = entered.notified() => {},
                () = &mut refresh => panic!("replacement rebound without a fresh source probe"),
            }
        })
        .await
        .expect("replacement did not probe the source");
        assert_eq!(
            prefill_work(replacement.as_ref()),
            17,
            "credit during revalidation"
        );
        assert!(state.supervisor.match_provider_for_worker(&url).is_none());

        release.notify_one();
        tokio::time::timeout(CONTROL_TIMEOUT, refresh)
            .await
            .expect("replacement refresh did not finish after releasing the probe");
        let new_source = state.supervisor.worker_registration(&url).unwrap();
        assert!(new_source.provider.is_some());
        assert_ne!(new_source.revision, old_source.revision);
        assert!(state.targets.lock().await[&url].is_owned_by(&replacement));
        assert_eq!(
            prefill_work(replacement.as_ref()),
            17,
            "replacement inherited retired residency"
        );
        publisher.replay_empty_and_publish(0, &events).await;
        tokio::time::timeout(Duration::from_secs(3), async {
            while prefill_work(replacement.as_ref()) != 1 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("replacement supervisor source did not warm");

        tokio::time::timeout(CONTROL_TIMEOUT, state.bind_refresh())
            .await
            .expect("unchanged worker refresh did not finish");
        assert_eq!(
            state.supervisor.worker_registration(&url).unwrap().revision,
            new_source.revision
        );
        assert_eq!(
            prefill_work(replacement.as_ref()),
            1,
            "refresh cleared credit for the same worker Arc"
        );
        server.abort();
    }

    #[tokio::test]
    async fn start_registers_and_prices_both_pools_before_any_request() {
        // Lazy request-path binding would leave a burst unpriced for one tick.
        let (base, server) = models_server().await;
        let p_base = format!("{base}/p");
        let d_base = format!("{base}/d");
        let prefill_publisher = TestPublisher::new("kv/prefill");
        let decode_publisher = TestPublisher::new("kv/decode");
        let prefill_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
        let decode_policy: Arc<dyn LoadBalancingPolicy> = Arc::new(KvAwarePolicy::default());
        let prefill: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            p_base.clone(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ))];
        let decode: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            d_base.clone(),
            WorkerType::Decode,
        ))];
        let registry = Arc::new(crate::core::WorkerRegistry::new());
        for worker in prefill.iter().chain(decode.iter()) {
            registry.register(worker.clone());
        }
        let state = PdKvState::start(
            reqwest::Client::new(),
            None,
            WorkerAuth::default(),
            Duration::from_millis(crate::config::types::DEFAULT_PREFIX_PREPARATION_TIMEOUT_MS),
            HashMap::from([
                (p_base.clone(), prefill_publisher.static_source("m")),
                (d_base.clone(), decode_publisher.static_source("m")),
            ]),
            None,
            KvConnector::Nixl,
            HashMap::new(),
            registry.clone(),
            Some(prefill_policy.clone()),
            Some(decode_policy.clone()),
            false,
            true,
            true,
        )
        .await;
        tokio::join!(
            prefill_publisher.replay_empty_and_publish(0, &[]),
            decode_publisher.replay_empty_and_publish(0, &[]),
        );
        let request = json!({"model":"m","prompt":[1,2,3]});
        let credit = state
            .credit_by_base(&[p_base.clone(), d_base.clone()], &request)
            .await;
        assert_eq!(credit.get(&p_base), Some(&true));
        assert_eq!(credit.get(&d_base), Some(&true));
        assert!(state.all_priceable(&prefill, &request, &credit));
        let unbound: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://unbound".to_owned(),
            WorkerType::Decode,
        ));
        let mixed = [decode[0].clone(), unbound.clone()];
        let mut mixed_credit = credit.clone();
        mixed_credit.insert(unbound.base_url().to_owned(), true);
        assert!(!state.all_priceable(&mixed, &request, &mixed_credit));
        let prompts: Arc<[Vec<u32>]> = Arc::from(vec![vec![1, 2, 3]]);
        assert!(
            state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    Some(&prompts),
                )
                .await
                .is_some(),
            "Decode must be priced before the first request"
        );
        // HTTP prices Decode only from free ids: a token-id prompt prices, a string falls back.
        assert!(
            state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    None,
                )
                .await
                .is_some(),
            "an HTTP direct token-id prompt prices without rendering"
        );
        for (extra, eligible) in [
            (json!({}), true),
            (json!({"cache_salt": "tenant"}), false),
            (json!({"skip_reading_prefix_cache": true}), false),
        ] {
            let mut request = request.clone();
            request
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (_, _, admission) = state
                .prepare_stages(
                    &prefill,
                    &prefill_policy,
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    Some(&prompts),
                    false,
                )
                .await;
            let commit = state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    Some(&prompts),
                )
                .await;
            assert_eq!(admission.is_some(), eligible, "admission: {extra}");
            assert_eq!(commit.is_some(), eligible, "commit: {extra}");
        }
        assert!(
            state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &json!({"model":"m","prompt":"hello"}),
                    "/v1/completions",
                    None,
                    None,
                )
                .await
                .is_none(),
            "an HTTP string body must not render Decode for pricing"
        );
        // The same URL changes role before the next refresh. The new owner
        // needs a revalidated source and a binding in the Decode policy.
        let prefill_kv = kv_aware_ops(prefill_policy.as_ref()).unwrap();
        let decode_kv = kv_aware_ops(decode_policy.as_ref()).unwrap();
        let old_prefill = prefill[0].clone();
        registry.remove_by_url(old_prefill.url());
        let decode_role: Arc<dyn Worker> =
            Arc::new(BasicWorker::new(p_base.clone(), WorkerType::Decode));
        registry.register(decode_role.clone());
        state.bind_refresh().await;
        assert!(
            decode_kv.estimate_decode_work(
                &[(decode_role.as_ref(), &[vec![1, 2, 3]], true)],
                &mut PromptHashes::new(),
            )[0]
            .additional_tokens
            .is_some(),
            "a role change must register the new owning policy"
        );
        assert_eq!(
            prefill_kv.estimate_decode_work(
                &[(decode_role.as_ref(), &[vec![1, 2, 3]], true)],
                &mut PromptHashes::new(),
            )[0]
            .additional_tokens,
            None,
            "the old Prefill policy target must be removed"
        );
        // Refresh removes a deleted Decode worker from its owning policy.
        let removed = decode[0].clone();
        registry.remove_by_url(removed.url());
        state.bind_refresh().await;
        assert_eq!(
            decode_kv.estimate_decode_work(
                &[(removed.as_ref(), &[vec![1, 2, 3]], true)],
                &mut PromptHashes::new(),
            )[0]
            .additional_tokens,
            None,
            "Prefill refresh must unregister the Decode target through Decode policy"
        );
        registry.register(removed.clone());
        state.bind_refresh().await;
        // A stale refresh snapshot must not revive the removed worker.
        registry.remove_by_url(removed.url());
        state.unregister_worker(&removed, Some(decode_kv)).await;
        state.bind_refresh().await;
        assert!(
            state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    Some(&prompts),
                )
                .await
                .is_none(),
            "a stale refresh must not re-register a removed Decode worker"
        );
        registry.register(decode[0].clone());
        state.bind_refresh().await;
        assert!(
            state
                .prepare_decode_prices(
                    &decode,
                    &decode_policy,
                    &request,
                    "/v1/completions",
                    None,
                    Some(&prompts),
                )
                .await
                .is_some(),
            "re-added Decode worker must be registered and priceable again"
        );
        server.abort();
    }
}
