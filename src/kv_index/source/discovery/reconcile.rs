//! Compare admitted sources with current engine metadata.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use super::lifecycle::{SourceAction, WorkerLifecycle, WorkerRegistration, CONTROL_TIMEOUT};
use super::probe::{fetch_native_sources, fetch_source_report, worker_serves_base_model};
use super::{
    events_enabled, resolve_endpoint, split_worker_rank, worker_host, KvEventSourceEntry,
    KvIndexSupervisor, SourcesProbe, WorkerDiscovery,
};
use crate::core::{worker::UNLABELED_WORKER_MODEL_ID, Worker};
use crate::kv_index::CacheCapabilities;

impl KvIndexSupervisor {
    pub(crate) fn cache_eligible_workers(
        &self,
        workers: &[Arc<dyn Worker>],
        model: &str,
    ) -> Option<Vec<bool>> {
        let mut allowed: Vec<_> = workers
            .iter()
            .map(|worker| {
                model != UNLABELED_WORKER_MODEL_ID
                    && worker_serves_base_model(worker.as_ref(), model)
            })
            .collect();
        let missing: Vec<_> = workers
            .iter()
            .zip(&allowed)
            .filter(|(_, allowed)| !**allowed)
            .map(|(worker, _)| worker.base_url().to_owned())
            .collect();
        if missing.is_empty() {
            return None;
        }
        let verified = self.worker_model_eligibility(&missing, Some(model));
        for (worker, allowed) in workers.iter().zip(&mut allowed) {
            *allowed |= verified.get(worker.base_url()).copied().unwrap_or(false);
        }
        Some(allowed)
    }

    /// Request preparation needs only model eligibility, not cloned registrations.
    pub(crate) fn worker_model_eligibility(
        &self,
        bases: &[String],
        model: Option<&str>,
    ) -> HashMap<String, bool> {
        let lifecycles = self.lifecycles.lock();
        bases
            .iter()
            .map(|base| {
                let allowed = model.is_some_and(|model| {
                    lifecycles.get(base).is_some_and(|lifecycle| {
                        let state = lifecycle.state.lock();
                        state.base_models.contains(model)
                            || state
                                .info
                                .as_ref()
                                .and_then(|info| info.cache_key.as_ref())
                                .is_some_and(|key| key.model.as_ref() == model)
                    })
                });
                (base.clone(), allowed)
            })
            .collect()
    }

    /// A Decode price requires an installed cache binding for each candidate rank.
    pub(crate) fn workers_have_cache_bindings<'a>(
        &self,
        mut targets: impl Iterator<Item = (&'a str, u32)>,
    ) -> bool {
        let lifecycles = self.lifecycles.lock();
        targets.all(|(base, rank)| {
            lifecycles.get(base).is_some_and(|lifecycle| {
                lifecycle.active.load(Ordering::Acquire)
                    && lifecycle.state.lock().info.as_ref().is_some_and(|info| {
                        info.cache_key.is_some()
                            && lifecycle
                                .index_rank(rank)
                                .is_some_and(|index| info.ranks.contains(&index))
                    })
            })
        })
    }

    pub(super) fn lifecycle_for_worker(&self, worker_url: &str) -> Arc<WorkerLifecycle> {
        self.lifecycles
            .lock()
            .entry(worker_url.to_owned())
            .or_insert_with(|| {
                Arc::new(WorkerLifecycle::new(
                    Arc::new(AtomicBool::new(false)),
                    false,
                    None,
                ))
            })
            .clone()
    }

    pub(super) fn lifecycle_is_current(&self, url: &str, observed: &Arc<WorkerLifecycle>) -> bool {
        self.lifecycles
            .lock()
            .get(url)
            .is_some_and(|current| Arc::ptr_eq(observed, current))
    }

    /// Clone policy inputs without exposing or duplicating the source state machine.
    pub(crate) fn worker_registrations(&self) -> HashMap<String, WorkerRegistration> {
        let workers = self.installed.workers.lock();
        self.lifecycles
            .lock()
            .iter()
            .map(|(url, lifecycle)| {
                (
                    url.clone(),
                    WorkerRegistration::snapshot(lifecycle, workers.get(url)),
                )
            })
            .collect()
    }

    pub(crate) fn worker_registration_for_worker(
        &self,
        worker_url: &str,
    ) -> Option<WorkerRegistration> {
        let workers = self.installed.workers.lock();
        self.lifecycles
            .lock()
            .get(worker_url)
            .map(|lifecycle| WorkerRegistration::snapshot(lifecycle, workers.get(worker_url)))
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn force_refresh_for_test(&self, url: &str) {
        self.lifecycle_for_worker(url).state.lock().checked = None;
    }

    /// Reconcile one pool outside its request path, sharing registration and trust.
    pub(crate) async fn refresh_workers(
        &self,
        bases: &HashSet<String>,
        plain_only: &HashSet<String>,
        prefill_bases: &HashSet<String>,
    ) -> HashMap<String, WorkerRegistration> {
        let _refresh = self.refresh_lock.lock().await;
        let removed: Vec<_> = self
            .lifecycles
            .lock()
            .iter()
            .filter(|(base, lifecycle)| {
                !bases.contains(*base)
                    || (plain_only.contains(*base)
                        && lifecycle
                            .state
                            .lock()
                            .descriptor
                            .as_ref()
                            .is_some_and(super::probe::WorkerDescriptor::has_nonplain_layout))
            })
            .map(|(base, _)| base.clone())
            .collect();
        for base in removed {
            self.on_worker_removed(&base);
        }
        let refresh: Vec<_> = {
            let workers = self.installed.workers.lock();
            bases
                .iter()
                .filter_map(|base| {
                    let missing = !self.lifecycles.lock().contains_key(base);
                    let lifecycle = self.lifecycle_for_worker(base);
                    (missing || lifecycle.refresh_due()).then(|| {
                        (
                            base.clone(),
                            lifecycle,
                            workers.get(base).map(|worker| worker.active.clone()),
                        )
                    })
                })
                .collect()
        };
        self.refresh_registrations(refresh, plain_only, prefill_bases)
            .await;
        self.worker_registrations()
    }

    /// Ordinary serving rechecks external rank ownership even for trusted
    /// layouts: engine metrics can change without a publisher change.
    pub(crate) async fn refresh_discovered_workers(&self) -> HashMap<String, WorkerRegistration> {
        let _refresh = self.refresh_lock.lock().await;
        let refresh = {
            let workers = self.installed.workers.lock();
            self.lifecycles
                .lock()
                .iter()
                .filter(|(base, lifecycle)| {
                    let needs_probe = {
                        let state = lifecycle.state.lock();
                        // A manual layout can bind one rank while the URL
                        // publishes several. Recheck ownership when the extra
                        // publishers disappear without changing that binding.
                        state.retry_sources
                            || state.hash_fence.is_active()
                            || (self.full_attention_http
                                && !crate::backend::is_grpc_url(base)
                                && state.info.as_ref().is_some_and(
                                    |info| matches!(info.ranks.as_slice(), [rank] if *rank != 0),
                                )
                                && self
                                    .static_sources
                                    .get(base.as_str())
                                    .is_some_and(|source| source.endpoints.is_empty()))
                    };
                    if lifecycle.external_rank.is_some() || needs_probe {
                        return lifecycle.refresh_due();
                    }
                    lifecycle.layout_rebind_due()
                        && self.resolved_static_source(base).is_none_or(|source| {
                            super::layout_only(&source)
                                && source.hybrid.as_ref().is_some_and(|layout| {
                                    layout
                                        .ranks
                                        .iter()
                                        .any(|rank| rank.publisher_topic.is_none())
                                })
                        })
                })
                .map(|(base, lifecycle)| {
                    (
                        base.clone(),
                        lifecycle.clone(),
                        workers.get(base).map(|worker| worker.active.clone()),
                    )
                })
                .collect()
        };
        let changed = self
            .refresh_registrations(refresh, &HashSet::new(), &HashSet::new())
            .await;
        if changed.is_empty() {
            return HashMap::new();
        }
        let mut registrations = self.worker_registrations();
        registrations.retain(|base, _| changed.contains(base));
        registrations
    }

    async fn refresh_registrations(
        &self,
        refresh: Vec<(String, Arc<WorkerLifecycle>, Option<Arc<AtomicBool>>)>,
        plain_only: &HashSet<String>,
        prefill_bases: &HashSet<String>,
    ) -> HashSet<String> {
        use futures_util::{stream, StreamExt};
        let probes: Vec<_> = stream::iter(refresh.into_iter().map(
            |(base, lifecycle, owner)| async move {
                let connector = self.pd_connector.filter(|_| prefill_bases.contains(&base));
                let deadline = tokio::time::Instant::now() + CONTROL_TIMEOUT;
                let probe = tokio::time::timeout_at(
                    deadline,
                    self.probe_registration(
                        &base,
                        plain_only.contains(&base),
                        connector,
                        &lifecycle,
                        deadline,
                    ),
                )
                .await
                .ok()
                .and_then(Result::ok);
                (base, lifecycle, owner, connector, probe)
            },
        ))
        .buffer_unordered(8)
        .collect()
        .await;
        let mut changed = HashSet::new();
        for (base, lifecycle, owner, connector, mut probe) in probes {
            if !self.lifecycle_is_current(&base, &lifecycle) {
                continue;
            }
            // A fenced registration may have published metadata but no
            // subscriber. Its changes still need to reach the policy.
            let had_registration = owner.is_some() || lifecycle.state.lock().info.is_some();
            match lifecycle.observe_descriptor(probe.as_mut()) {
                SourceAction::Keep => {}
                SourceAction::Rebuild => {
                    let probe = probe.expect("rebuilding requires a descriptor");
                    // Both owner and control-record identities are compared under
                    // the publication lock; an old probe cannot resurrect a source.
                    let installation = self.install_observed_worker(
                        &base,
                        probe.worker,
                        owner,
                        Some(lifecycle.clone()),
                        connector,
                    );
                    if !installation.is_ok_and(|info| info.cache_key.is_some()) {
                        self.installed.retire_if_current(&base, &lifecycle);
                    }
                    // A load-only retry that installed nothing must preserve
                    // the original load slot and active session generation.
                    if had_registration || !self.lifecycle_is_current(&base, &lifecycle) {
                        changed.insert(base);
                    }
                }
                SourceAction::Stop => {
                    self.installed.retire_if_current(&base, &lifecycle);
                    changed.insert(base);
                }
                SourceAction::Recover => {
                    unreachable!("descriptor probe does not recover replay")
                }
            }
        }
        changed
    }
}

/// Outcome of reconciling a declared static hybrid layout with the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StaticHybridMatch {
    /// The engine advertises exactly the declared sources.
    Matches,
    /// Dispatch can reach more ranks, independently of layout freshness.
    ExtraPublishers { layout_verified: bool },
    /// The engine advertises different sources than the layout declares.
    Differs,
    /// The engine has no control endpoint to ask (stock vLLM serves none over
    /// HTTP, and the extension may be off), or it is unreachable.
    Unavailable(SourcesProbe),
}

impl StaticHybridMatch {
    fn matched(expected: usize, observed: usize) -> Self {
        if observed > expected {
            Self::ExtraPublishers {
                layout_verified: true,
            }
        } else {
            Self::Matches
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct BoundSource {
    pub(super) endpoint: String,
    pub(super) replay_endpoint: Option<String>,
    pub(super) topic: String,
}

/// The publisher endpoints a worker's hybrid subscribers are attached to, by
/// rank. Used to notice a publisher that moved while keeping its identity.
pub(super) type BoundSources = HashMap<u32, BoundSource>;

/// Check that the bound publishers and their reported layout are unchanged.
/// A default layout has no worker report. Its hash and block size are checked
/// in the publisher's event stream, bound to the topic for this boot.
pub(super) async fn native_sources_match(
    client: &reqwest::Client,
    worker: &str,
    api_key: Option<&str>,
    expected: Option<&CacheCapabilities>,
    bound: &BoundSources,
) -> (StaticHybridMatch, Option<CacheCapabilities>) {
    let timeout = Duration::from_secs(2);
    let observed = tokio::time::timeout(
        timeout,
        fetch_native_sources(client, worker, api_key, timeout),
    )
    .await;
    let Ok((Ok(sources), layout)) = observed else {
        return (StaticHybridMatch::Unavailable(SourcesProbe::Failed), None);
    };
    let Ok(layout) = layout else {
        // A failed layout probe cannot renew trust, but a successful source
        // report can still disprove the unique publisher needed for history.
        let outcome = if sources.rank_count > bound.len() {
            StaticHybridMatch::ExtraPublishers {
                layout_verified: false,
            }
        } else {
            StaticHybridMatch::Unavailable(SourcesProbe::Failed)
        };
        return (outcome, None);
    };
    let Some(host) = worker_host(worker) else {
        return (StaticHybridMatch::Differs, None);
    };
    if layout
        .as_ref()
        .map(CacheCapabilities::local_layout)
        .as_ref()
        == expected
        && bound_sources_match(&host, bound, &sources.entries)
    {
        (
            StaticHybridMatch::matched(bound.len(), sources.rank_count),
            layout,
        )
    } else {
        (StaticHybridMatch::Differs, None)
    }
}

/// Whether a probe result keeps the provider alive. A transient failure is not
/// a contradiction: the worker stays routable and only its credit expires.
pub(super) fn probe_keeps_trust(outcome: &StaticHybridMatch) -> bool {
    !matches!(outcome, StaticHybridMatch::Differs)
}

/// Whether a probe result may extend the freshness window. A confirming probe
/// does, and so does an engine that has no control endpoint at all (the static
/// declaration is authoritative there). A failing probe must let the window
/// expire, otherwise a worker that restarts at the same URL while the endpoint
/// returns 503 would keep crediting claims from before the restart.
pub(super) fn probe_renews_trust(outcome: &StaticHybridMatch) -> bool {
    matches!(
        outcome,
        StaticHybridMatch::Matches
            | StaticHybridMatch::ExtraPublishers {
                layout_verified: true
            }
            | StaticHybridMatch::Unavailable(SourcesProbe::Unsupported)
    )
}

pub(super) async fn static_hybrid_sources_match(
    client: &reqwest::Client,
    worker_url: &str,
    api_key: Option<&str>,
    discovery: &WorkerDiscovery,
    bound: Option<&BoundSources>,
) -> StaticHybridMatch {
    // A rank-pinned worker URL (`base@1`) still queries the engine's HTTP
    // control plane on the base URL.
    let (http_url, _) = split_worker_rank(worker_url);
    // Revalidate with the same probe (gRPC or HTTP) discovery used.
    let observed = match tokio::time::timeout(
        Duration::from_secs(2),
        fetch_source_report(client, http_url, api_key),
    )
    .await
    {
        Ok(Ok(sources)) => sources,
        // Only a static endpoint can remain authoritative after a 404.
        Ok(Err(unavailable)) if !super::layout_only(discovery) => {
            return StaticHybridMatch::Unavailable(unavailable.probe);
        }
        _ => return StaticHybridMatch::Unavailable(SourcesProbe::Failed),
    };
    let Some(host) = worker_host(http_url) else {
        return StaticHybridMatch::Differs;
    };
    if let Some(bound) = bound {
        return if bound_sources_match(&host, bound, &observed.entries) {
            StaticHybridMatch::matched(bound.len(), observed.rank_count)
        } else {
            StaticHybridMatch::Differs
        };
    }
    let Ok(expected) = &discovery.sources else {
        return StaticHybridMatch::Differs;
    };
    // Layout-only sources are verified against their bound publishers above.
    // A rank-pinned declaration only compares the rank it supplies.
    let matches = !expected.is_empty()
        && expected.iter().all(|(rank, expected)| {
            observed.entries.get(rank).is_some_and(|actual| {
                source_matches(
                    &host,
                    actual,
                    &expected.endpoint,
                    expected.replay_endpoint.as_deref(),
                    &expected.topic,
                )
            })
        });
    if matches {
        StaticHybridMatch::matched(expected.len(), observed.rank_count)
    } else {
        StaticHybridMatch::Differs
    }
}

fn bound_sources_match(
    host: &str,
    bound: &BoundSources,
    sources: &super::KvEventSourcesResponse,
) -> bool {
    !bound.is_empty()
        && bound.iter().all(|(rank, installed)| {
            sources
                .get(&rank.to_string())
                .is_some_and(|actual| !bound_source_moved(host, installed, actual))
        })
}

/// Whether the engine's current answer for one rank no longer matches the
/// endpoints its subscribers are attached to. The engine reports the addresses
/// it bound (`tcp://*:port`) while the installed source holds the resolved
/// ones, so both sides are resolved against the worker host before comparing.
pub(super) fn bound_source_moved(
    host: &str,
    installed: &BoundSource,
    actual: &KvEventSourceEntry,
) -> bool {
    !source_matches(
        host,
        actual,
        &installed.endpoint,
        installed.replay_endpoint.as_deref(),
        &installed.topic,
    )
}

fn source_matches(
    host: &str,
    actual: &KvEventSourceEntry,
    endpoint: &str,
    replay_endpoint: Option<&str>,
    topic: &str,
) -> bool {
    let same_endpoint = |left: &str, right: &str| {
        resolve_endpoint(left, host)
            .ok()
            .zip(resolve_endpoint(right, host).ok())
            .is_some_and(|(left, right)| left == right)
    };
    events_enabled(actual)
        && actual.topic == topic
        && same_endpoint(&actual.endpoint, endpoint)
        && match (actual.replay_endpoint.as_deref(), replay_endpoint) {
            (None, None) => true,
            (Some(left), Some(right)) => same_endpoint(left, right),
            _ => false,
        }
}
