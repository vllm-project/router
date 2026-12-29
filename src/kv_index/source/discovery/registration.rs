//! Admit and install one worker and its event sources.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tracing::{debug, info, warn};

use super::lifecycle::{HashFence, LayoutWorkerProvider, WorkerLifecycle};
use super::metrics_meta::reported_prefix_hash;
use super::probe::{layout_model, server_instance_id, worker_descriptor};
use super::{
    discovered_block_size, event_source_label, event_sources_for_worker, metadata_source_label,
    CacheKey, KvIndexSupervisor, LiveSource, ServerInfo, SourcesProbe, WorkerDiscovery,
    WorkerKvInfo, WorkerSubs, NATIVE_HASH_ALGORITHM,
};
use crate::config::KvConnector;
use crate::kv_index::{EventStream, SourceId};

impl KvIndexSupervisor {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn install_worker(
        &self,
        worker_url: &str,
        discovery: WorkerDiscovery,
    ) -> Result<WorkerKvInfo, String> {
        let observed = self
            .installed
            .workers
            .lock()
            .get(worker_url)
            .map(|worker| worker.active.clone());
        self.install_observed_worker(worker_url, discovery, observed, None, None)
    }

    pub(super) fn install_observed_worker(
        &self,
        worker_url: &str,
        discovery: WorkerDiscovery,
        observed: Option<Arc<AtomicBool>>,
        expected_lifecycle: Option<Arc<WorkerLifecycle>>,
        connector: Option<KvConnector>,
    ) -> Result<WorkerKvInfo, String> {
        let descriptor = worker_descriptor(&discovery).ok().map(|mut descriptor| {
            descriptor.connector = connector;
            descriptor
        });
        let report = discovery.native_startup.as_ref();
        let assumed_plain_full = discovery.assumed_plain_full;
        let grpc = crate::backend::is_grpc_url(worker_url);
        let full_attention_http =
            !grpc && self.full_attention_http && self.resolved_static_source(worker_url).is_none();
        let server_info = discovery.server_info.unwrap_or_else(|e| {
            warn!(
                "kv_index {}: {} — falling back to URL as instance/model id",
                worker_url, e
            );
            ServerInfo {
                model_id: Some(worker_url.to_string()),
                ..Default::default()
            }
        });

        let instance_id = server_instance_id(&server_info, worker_url);
        let block_size = discovered_block_size(&server_info);
        let model_id = match discovery.model_id {
            Ok(Some(model_id)) if !model_id.trim().is_empty() => Some(model_id),
            Ok(_) => {
                warn!(
                    "kv_index {}: GetModelInfo returned an empty model_id — cannot create cache identity",
                    worker_url
                );
                None
            }
            Err(error) => {
                warn!(
                    "kv_index {}: no worker model id: {} — cannot create cache identity; pass --kv-event-model",
                    worker_url, error
                );
                None
            }
        };

        let sources = match discovery.sources {
            Ok(s) => s,
            Err(unavailable) => {
                // A sibling add must not cancel or accelerate an existing retry.
                // Only a refresh can disarm it on an unsupported endpoint.
                if self.full_attention_http && observed.is_none() && unavailable.probe.retryable() {
                    if let Some(lifecycle) = &expected_lifecycle {
                        let mut state = lifecycle.state.lock();
                        // A previously verified static or gRPC source can also
                        // fail revalidation transiently during replacement.
                        if !state.retry_sources
                            && state.info.is_none()
                            && (full_attention_http || state.descriptor.is_some())
                        {
                            state.retry_sources = true;
                            state.checked = None;
                        }
                    }
                }
                match unavailable.probe {
                    SourcesProbe::Unsupported => debug!(
                        "kv_index {}: engine does not expose KV event sources; no subscribers",
                        worker_url
                    ),
                    SourcesProbe::Failed => warn!(
                        "kv_index {}: {} probe failed: {}; will retry",
                        worker_url,
                        event_source_label(worker_url),
                        unavailable.detail
                    ),
                    SourcesProbe::StaticMismatch => warn!(
                        worker_url,
                        reason = unavailable.detail,
                        "configured KV event sources rejected"
                    ),
                }
                return Ok(WorkerKvInfo {
                    instance_id,
                    block_size,
                    ranks: vec![],
                    cache_key: None,
                });
            }
        };

        let Some(block_size) = block_size else {
            warn!(
                "kv_index {}: no cache metadata from {} — cannot index; pass --kv-event-block-size, or enable a metadata source",
                worker_url,
                metadata_source_label(worker_url)
            );
            return Ok(WorkerKvInfo {
                instance_id,
                block_size: None,
                ranks: vec![],
                cache_key: None,
            });
        };
        let Some(model_id) = model_id else {
            return Ok(WorkerKvInfo {
                instance_id,
                block_size: Some(block_size),
                ranks: vec![],
                cache_key: None,
            });
        };
        let Some(capability) = discovery.hybrid else {
            debug!(
                worker_url,
                "no verified sha256_cbor cache contract; skipping KV subscription"
            );
            let info = WorkerKvInfo {
                instance_id,
                block_size: Some(block_size),
                ..Default::default()
            };
            if grpc && observed.is_none() {
                if let (Some(previous), Some(report)) = (expected_lifecycle, report) {
                    let workers = self.installed.workers.lock();
                    if !workers.contains_key(worker_url)
                        && self.lifecycle_is_current(worker_url, &previous)
                    {
                        let mut lifecycle = WorkerLifecycle::new(
                            Arc::new(AtomicBool::new(false)),
                            false,
                            descriptor,
                        );
                        lifecycle.admission = previous.admission;
                        lifecycle.state.lock().hash_fence =
                            HashFence::from_mismatch(Some(report), NATIVE_HASH_ALGORITHM, None);
                        self.publish_registration(
                            worker_url,
                            Arc::new(lifecycle),
                            &info,
                            discovery.base_models,
                        );
                    }
                }
            }
            return Ok(info);
        };
        // Policy intervals use this unit to translate hits back into tokens.
        // A hybrid hash boundary can lie inside the physical attention page.
        // A common divisor is used for scores only. Each binding addresses
        // pages using the hash unit from its own rank contract.
        let block_size = capability
            .ranks
            .iter()
            .filter_map(|rank| rank.hash_block_size)
            .filter(|size| *size > 0)
            .fold(block_size, |mut a, mut b| {
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            });
        let key = CacheKey {
            model: Arc::from(model_id.as_str()),
            block_size,
        };
        let source_id: SourceId = Arc::from(instance_id.as_str());
        let mut event_sources = event_sources_for_worker(worker_url, &source_id, &sources, true)?;

        // Admit each rank on its own verified contract.
        let engine_model = layout_model(&server_info, &model_id, &capability);
        // Native NIXL started trimming bounded-replay layouts in vLLM 0.32.
        let nixl_truncates_replay = server_info
            .vllm_version
            .is_none_or(|version| version >= (0, 32));
        let native_hash = expected_lifecycle
            .as_ref()
            .and_then(|old| old.state.lock().readmission_hash(report));
        let mut bindings = HashMap::new();
        let publisher_rank = event_sources.first().map(|ev| ev.dp_rank);
        let reported_ranks = event_sources.len();
        let mut incompatible_ranks = 0;
        let mut incompatible_hash = None;
        event_sources.retain(|source| {
            let rank = source.dp_rank;
            let reported = discovery
                .engine_cache_configs
                .as_ref()
                .and_then(|configs| reported_prefix_hash(configs, worker_url, rank));
            let mismatch = capability.rank_capability(rank).and_then(|contract| {
                // Either report can veto admission, even when the other matches.
                contract
                    .reported_hash_mismatch(reported)
                    .or_else(|| contract.reported_hash_mismatch(native_hash))
            });
            if let Some((expected, reported)) = mismatch {
                warn!(
                    worker_url,
                    rank,
                    expected,
                    reported,
                    "KV credit disabled for incompatible worker prefix hash algorithm"
                );
                incompatible_ranks += 1;
                incompatible_hash = Some(expected);
                return false;
            }
            match capability
                .bind_worker_source(source, engine_model, 1_000_000)
                .and_then(|binding| binding.with_tail_proof_limit(server_info.vllm_version))
            {
                Ok(binding) => {
                    let binding = if assumed_plain_full {
                        binding.require_root_proof()
                    } else {
                        binding
                    };
                    bindings.insert(
                        source.dp_rank,
                        binding.with_pd_prefill(
                            connector,
                            nixl_truncates_replay,
                            server_info.mooncake_truncates_compressed,
                        ),
                    );
                    true
                }
                Err(reason) => {
                    warn!(
                        worker_url,
                        rank = source.dp_rank,
                        reason,
                        "KV source has no verified cache layout"
                    );
                    false
                }
            }
        });
        let load_only = reported_ranks != 0 && incompatible_ranks == reported_ranks;
        if bindings.is_empty() && !load_only {
            return Err("no KV event rank has a verified layout".into());
        }

        // Full-attention HTTP bindings require plain origins. Generic discovery retains
        // its backend-specific URI scope, including HTTP base paths.
        let worker_origin = if full_attention_http && !load_only {
            Some(crate::kv_index::source::endpoints::canonical_worker(
                worker_url,
            )?)
        } else {
            None
        };
        // Admission and publication share the existing source-owner lock. Two
        // concurrent discoveries must not both accept an ambiguous binding.
        let mut workers = self.installed.workers.lock();
        let unchanged = match (observed.as_ref(), workers.get(worker_url)) {
            (Some(observed), Some(current)) => Arc::ptr_eq(observed, &current.active),
            (None, None) => true,
            _ => false,
        };
        let lifecycle_unchanged = expected_lifecycle
            .as_ref()
            .is_none_or(|observed| self.lifecycle_is_current(worker_url, observed));
        if !unchanged || !lifecycle_unchanged {
            return Err("KV worker was registered while discovery was pending".into());
        }
        if worker_origin.as_ref().is_some_and(|origin| {
            workers.iter().any(|(url, worker)| {
                url != worker_url && worker.worker_origin.as_ref() == Some(origin)
            })
        }) {
            return Err("KV worker origins must be independent".into());
        }
        let mut seen_replays = HashSet::new();
        let mut live_endpoints = HashSet::new();
        for source in &event_sources {
            // Topic-specific continuity requires one publisher stream per rank.
            if !live_endpoints.insert((&source.pub_endpoint, &source.topic)) {
                return Err("live KV streams must be independent".into());
            }
            if let Some(endpoint) = &source.replay_endpoint {
                // This replay protocol sends only start_seq, not a source key.
                if !seen_replays.insert(endpoint)
                    || workers.iter().any(|(url, worker)| {
                        url != worker_url
                            && worker
                                .replay_endpoints
                                .iter()
                                .flatten()
                                .any(|candidate| candidate == endpoint)
                    })
                {
                    return Err("KV replay endpoints must be independent".into());
                }
            }
            for (url, worker) in workers.iter().filter(|(url, _)| url.as_str() != worker_url) {
                if worker
                    .live_sources
                    .iter()
                    .any(|live| live.publisher == source.pub_endpoint && live.topic == source.topic)
                {
                    return Err("live KV streams must be independent".into());
                }
                if worker.key == key
                    && worker.source_id == source_id
                    && worker.ranks.contains(&source.dp_rank)
                {
                    return Err(format!("KV index targets must be independent: {url}"));
                }
            }
        }
        // Publish the new registration while holding the source-owner lock.
        let active = Arc::new(AtomicBool::new(!load_only));
        let mut lifecycle = WorkerLifecycle::new(active.clone(), !load_only, descriptor);
        if let Some(previous) = &expected_lifecycle {
            lifecycle.admission = previous.admission;
        }
        if self
            .external_placement_only
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            lifecycle = lifecycle.without_layout_freshness();
        }
        // Keep the original single publisher even if hash admission rejected it.
        // A later metrics report can restore credit without a worker re-add.
        lifecycle.external_rank = publisher_rank.filter(|rank| {
            *rank != 0
                && sources.len() == 1
                && !grpc
                && (self.full_attention_http || self.http_pd)
                && !self.static_pd_sources.contains_key(worker_url)
                && self.resolved_static_source(worker_url).is_none()
        });
        lifecycle.external_rank_verified = discovery
            .engine_cache_configs
            .as_ref()
            .is_some_and(|configs| lifecycle.reports_external_rank(configs));
        lifecycle.external_hash = discovery
            .engine_cache_configs
            .as_ref()
            .and_then(|configs| lifecycle.external_hash_report(configs))
            .map(str::to_owned);
        if let Some(rank) = lifecycle.external_rank {
            debug!(
                worker_url,
                rank,
                verified = lifecycle.external_rank_verified,
                load_only,
                "Evaluated external DP publisher for local rank zero"
            );
        }
        let lifecycle = Arc::new(lifecycle);
        if let Some(previous) = workers.remove(worker_url) {
            self.installed.retire_worker(previous);
        }
        if load_only {
            if let Some(hash) = incompatible_hash {
                lifecycle.state.lock().hash_fence =
                    HashFence::from_mismatch(report, hash, expected_lifecycle.as_deref());
            }
            let info = WorkerKvInfo {
                instance_id,
                block_size: Some(block_size),
                ..Default::default()
            };
            // Preserve model eligibility even though this registration has no cache key.
            let mut base_models = discovery.base_models.unwrap_or_default();
            base_models.insert(model_id);
            base_models.extend(server_info.served_model_aliases);
            self.publish_registration(worker_url, lifecycle, &info, Some(base_models));
            info!(
                worker_url,
                incompatible_ranks,
                recovery = "restart vLLM with --prefix-caching-hash-algo sha256_cbor, then re-add the worker or restart Router",
                "KV registration is load-only because every rank reported an incompatible prefix hash"
            );
            return Ok(info);
        }
        // External placement index owns residency: publish this worker's event
        // endpoints and cache identity, but spawn no subscriber and record no
        // residency. Without this the router ingests a second, unused copy of the
        // stream -- and that copy's root-proof gate rejects entire batches whenever
        // the connector publishes hybrid layout metadata.
        if self
            .external_placement_only
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            let mut live_sources = Vec::with_capacity(event_sources.len());
            let mut replay_endpoints = Vec::new();
            let mut ranks = Vec::with_capacity(event_sources.len());
            for ev in &event_sources {
                live_sources.push(LiveSource {
                    publisher: ev.pub_endpoint.clone(),
                    topic: ev.topic.clone(),
                    rank: ev.dp_rank,
                    lease: crate::kv_index::source::binding::SourceLease::new(active.clone()),
                });
                replay_endpoints.push(ev.replay_endpoint.clone());
                ranks.push(ev.dp_rank);
            }
            let published = ranks.len();
            let indexer = self.installed.acquire_identity(&key);
            let provider = Arc::new(LayoutWorkerProvider {
                indexes: HashMap::default(),
                lifecycle: lifecycle.clone(),
            });
            workers.insert(
                worker_url.to_string(),
                WorkerSubs {
                    active,
                    key: key.clone(),
                    source_id,
                    worker_origin,
                    replay_endpoints,
                    live_sources,
                    single_publisher: sources.len() == 1 && !discovery.extra_publishers,
                    ranks: ranks.clone(),
                    indexer,
                    provider,
                    handles: Vec::new(),
                },
            );
            let info = WorkerKvInfo {
                instance_id,
                block_size: Some(block_size),
                ranks,
                cache_key: Some(key),
            };
            self.publish_worker(worker_url, lifecycle, &info, discovery.base_models);
            info!(
                worker_url,
                endpoints = published,
                "kv_index: external placement index owns residency; endpoints published without local subscription"
            );
            return Ok(info);
        }
        let indexer = self.installed.acquire_identity(&key);
        let mut ranks = Vec::with_capacity(event_sources.len());
        let mut handles = Vec::with_capacity(event_sources.len());
        let mut live_sources = Vec::with_capacity(event_sources.len());
        let mut replay_endpoints = Vec::new();
        let mut targets = Vec::new();
        let mut indexes = HashMap::default();
        for ev in event_sources {
            let rank = ev.dp_rank;
            let lease = crate::kv_index::source::binding::SourceLease::new(active.clone());
            let index = bindings
                .remove(&rank)
                .expect("admitted rank has a source binding")
                .with_shared_index(indexer.clone())
                .with_source_binding(lease.clone());
            let index = self.attach_mooncake(&key, &capability, worker_url, index);
            let index = Arc::new(index);
            let stream = Arc::new(
                EventStream::new(index.clone()).with_strict_recovery(self.strict_recovery),
            );
            let handle = match super::super::events::event_stream::spawn_zmq_with_signals(
                ev.clone(),
                stream,
                self.ctx.clone(),
                Some(self.signal_tx.clone()),
            ) {
                Ok(handle) => handle,
                Err(error) => {
                    warn!(worker_url, rank, error, "KV event subscription rejected");
                    continue;
                }
            };
            live_sources.push(LiveSource {
                publisher: ev.pub_endpoint.clone(),
                topic: ev.topic.clone(),
                rank,
                lease,
            });
            replay_endpoints.push(ev.replay_endpoint.clone());
            targets.push((ev, index.clone()));
            indexes.insert(rank, index);
            handles.push(Arc::new(handle));
            info!(
                "kv_index {}: spawned subscriber rank{} (instance {})",
                worker_url, rank, instance_id
            );
            ranks.push(rank);
        }
        if ranks.is_empty() {
            self.installed.release_identity(&key);
            return Err("no KV event subscribers started".into());
        }

        let provider = Arc::new(LayoutWorkerProvider {
            indexes,
            lifecycle: lifecycle.clone(),
        });
        self.monitor_hybrid_source(
            &provider,
            worker_url,
            handles.clone(),
            targets,
            capability,
            assumed_plain_full,
        );

        workers.insert(
            worker_url.to_string(),
            WorkerSubs {
                active,
                key: key.clone(),
                source_id,
                worker_origin,
                replay_endpoints,
                live_sources,
                single_publisher: sources.len() == 1 && !discovery.extra_publishers,
                ranks: ranks.clone(),
                indexer,
                handles,
                provider,
            },
        );
        let info = WorkerKvInfo {
            instance_id,
            block_size: Some(block_size),
            ranks,
            cache_key: Some(key),
        };
        self.publish_worker(worker_url, lifecycle, &info, discovery.base_models);
        Ok(info)
    }

    fn publish_worker(
        &self,
        worker_url: &str,
        lifecycle: Arc<WorkerLifecycle>,
        info: &WorkerKvInfo,
        base_models: Option<HashSet<String>>,
    ) {
        self.publish_registration(worker_url, lifecycle, info, base_models);
        self.check_block_size(worker_url, info.block_size);
    }

    fn publish_registration(
        &self,
        worker_url: &str,
        lifecycle: Arc<WorkerLifecycle>,
        info: &WorkerKvInfo,
        base_models: Option<HashSet<String>>,
    ) {
        {
            let mut state = lifecycle.state.lock();
            state.info = Some(info.clone());
            state.base_models = base_models.unwrap_or_default();
        }
        self.lifecycles
            .lock()
            .insert(worker_url.to_owned(), lifecycle);
    }
}
