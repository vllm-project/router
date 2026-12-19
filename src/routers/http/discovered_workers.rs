//! Workers built from service-discovery registrations.
//!
//! [`expand`] is the only place that turns a registration into workers, one per
//! DP rank. [`DiscoveredWorkerCache`] keeps those workers between native P/D
//! turns, so a session pin still matches the worker it was bound to.

use super::dp_utils;
use super::pd_types::PdEndpoint;
use super::vllm_service_discovery::{ServiceType, Snapshot};
use crate::core::{BasicWorker, DPAwareWorker, Worker, WorkerType};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// What a registration says about one rank.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct WorkerSpec {
    prefill: bool,
    url: String,
    rank: Option<usize>,
    dp_size: usize,
    bootstrap_port: Option<u16>,
}

impl WorkerSpec {
    fn build(&self) -> Arc<dyn Worker> {
        let role = if self.prefill {
            WorkerType::Prefill {
                bootstrap_port: self.bootstrap_port,
            }
        } else {
            WorkerType::Decode
        };
        match self.rank {
            Some(rank) => Arc::new(
                DPAwareWorker::new(self.url.clone(), rank, self.dp_size, role)
                    .with_discovery_metrics(),
            ),
            None => Arc::new(
                BasicWorker::new(self.url.clone(), role)
                    .with_dp_size(self.dp_size)
                    .with_discovery_metrics(),
            ),
        }
    }
}

pub(super) fn base_url(address: &str) -> String {
    let (base, _) = dp_utils::parse_worker_url(address);
    if base.starts_with("http://") || base.starts_with("https://") {
        base
    } else {
        format!("http://{base}")
    }
}

fn planned_specs<T: Clone>(
    instances: Vec<Snapshot<T>>,
    service_type: ServiceType,
    min_dp: usize,
    prefill_port: impl Fn(&str, Option<usize>) -> Option<u16>,
) -> Result<Vec<(WorkerSpec, T)>, String> {
    let prefill = matches!(service_type, ServiceType::Prefill);
    let mut planned = Vec::new();
    for (address, value, registered_dp_size) in instances {
        let dp_size = registered_dp_size.unwrap_or(1).max(min_dp).max(1);
        let url = base_url(&address);
        for rank in dp_utils::expand_dp_ranks(&address, dp_size)? {
            let bootstrap_port = if prefill {
                prefill_port(&url, rank)
            } else {
                None
            };
            planned.push((
                WorkerSpec {
                    prefill,
                    url: url.clone(),
                    rank,
                    dp_size,
                    bootstrap_port,
                },
                value.clone(),
            ));
        }
    }
    Ok(planned)
}

fn expand_with<T: Clone>(
    instances: Vec<Snapshot<T>>,
    service_type: ServiceType,
    min_dp: usize,
    prefill_port: impl Fn(&str, Option<usize>) -> Option<u16>,
    mut worker: impl FnMut(WorkerSpec, &T) -> Arc<dyn Worker>,
) -> Result<Vec<Arc<dyn Worker>>, String> {
    let mut workers = Vec::new();
    for (spec, value) in planned_specs(instances, service_type, min_dp, prefill_port)? {
        workers.push(worker(spec, &value));
    }
    // Instances live in a HashMap. Endpoint order keeps a round-robin
    // cursor stable when the map rehashes. Static pools do not come
    // through here; admission leaves their registration order alone.
    workers.sort_by(|left, right| {
        PdEndpoint::for_worker(left.as_ref()).cmp(&PdEndpoint::for_worker(right.as_ref()))
    });
    Ok(workers)
}

/// Build fresh workers. `register` sees each worker URL with the value its
/// registration carries.
pub(super) fn expand<T: Clone>(
    instances: Vec<Snapshot<T>>,
    service_type: ServiceType,
    min_dp: usize,
    mut register: impl FnMut(&str, &T),
    prefill_port: impl Fn(&str, Option<usize>) -> Option<u16>,
) -> Result<Vec<Arc<dyn Worker>>, String> {
    expand_with(
        instances,
        service_type,
        min_dp,
        prefill_port,
        |spec, value| {
            let worker = spec.build();
            register(worker.url(), value);
            worker
        },
    )
}

/// One worker per rank of each live registration.
///
/// The registration generation is part of the key. It changes when an address
/// leaves the registry and registers again, so a replacement is a new worker
/// even if no lookup saw the address absent.
#[derive(Debug, Default)]
pub(super) struct DiscoveredWorkerCache {
    workers: Mutex<HashMap<(WorkerSpec, u64), Arc<dyn Worker>>>,
}

impl DiscoveredWorkerCache {
    /// Workers for `snapshot`, which must be the whole live set of this role: a
    /// cached worker of the role that is absent from it is dropped.
    ///
    /// The snapshot is taken under the cache lock, so a turn with an older one
    /// cannot drop a worker that a newer turn just cached and pinned.
    pub(super) fn workers(
        &self,
        snapshot: impl FnOnce() -> Vec<Snapshot<u64>>,
        service_type: ServiceType,
        min_dp: usize,
        prefill_port: impl Fn(&str, Option<usize>) -> Option<u16>,
    ) -> Result<Vec<Arc<dyn Worker>>, String> {
        let prefill = matches!(service_type, ServiceType::Prefill);
        let mut cache = self.workers.lock().unwrap();
        // Snapshot and expand under the lock, and only then mutate. A bad rank
        // after a valid registration must not leave a partial update, and a
        // turn with an older snapshot cannot drop a worker just pinned.
        let planned = planned_specs(snapshot(), service_type, min_dp, prefill_port)?;
        let mut live = HashSet::new();
        let mut workers = Vec::with_capacity(planned.len());
        for (spec, generation) in planned {
            let key = (spec, generation);
            live.insert(key.clone());
            workers.push(Arc::clone(
                cache
                    .entry(key)
                    .or_insert_with_key(|(spec, _)| spec.build()),
            ));
        }
        workers.sort_by(|left, right| {
            PdEndpoint::for_worker(left.as_ref()).cmp(&PdEndpoint::for_worker(right.as_ref()))
        });
        cache.retain(|key, _| key.0.prefill != prefill || live.contains(key));
        Ok(workers)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn registration(address: &str, generation: u64) -> Snapshot<u64> {
        (address.to_string(), generation, None)
    }

    #[test]
    fn discovery_worker_cache_follows_the_live_snapshot() {
        let cache = DiscoveredWorkerCache::default();
        let len = || cache.workers.lock().unwrap().len();
        let prefill = |instances| {
            let snapshot = || {
                assert!(cache.workers.try_lock().is_err(), "snapshot outside lock");
                instances
            };
            cache
                .workers(snapshot, ServiceType::Prefill, 1, |_, _| None)
                .unwrap()
        };

        let decode = cache
            .workers(
                || vec![registration("d:1", 1)],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap();
        let first = prefill(vec![registration("a:1", 2), registration("b:1", 3)]);
        assert_eq!(len(), 3);

        // `b` left. Its worker goes; `a` and the decode role stay.
        let second = prefill(vec![registration("a:1", 2)]);
        assert_eq!(len(), 2);
        assert!(Arc::ptr_eq(&first[0], &second[0]));
        let decode_again = cache
            .workers(
                || vec![registration("d:1", 1)],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&decode[0], &decode_again[0]));

        // The same address in a new generation is a new worker.
        let third = prefill(vec![registration("a:1", 4)]);
        assert!(!Arc::ptr_eq(&second[0], &third[0]));
        assert_eq!(len(), 2);
    }

    #[test]
    fn discovered_prefill_has_no_registry_pressure_hint() {
        use crate::core::worker::PrefillActivity;
        let cache = DiscoveredWorkerCache::default();
        for dp in [1, 2] {
            let workers = cache
                .workers(
                    || vec![registration("p:1", 1)],
                    ServiceType::Prefill,
                    dp,
                    |_, _| None,
                )
                .unwrap();
            assert_eq!(workers.len(), dp);
            for p in workers {
                let load = p.load_state().unwrap();
                for requests in [0, 8] {
                    assert_eq!(
                        load.prefill_activity(requests, std::time::Instant::now()),
                        PrefillActivity::Other
                    );
                }
            }
        }
    }

    #[test]
    fn cached_and_fresh_workers_carry_the_same_labels() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let cached = DiscoveredWorkerCache::default()
            .workers(
                || vec![registration("a:1@1", 1)],
                ServiceType::Decode,
                2,
                |_, _| None,
            )
            .unwrap();
        let fresh = expand(
            vec![registration("a:1@1", 1)],
            ServiceType::Decode,
            2,
            |_, _| {},
            |_, _| None,
        )
        .unwrap();
        for worker in [&cached[0], &fresh[0]] {
            worker.record_policy_decision("round_robin");
        }
        let line =
            r#"vllm_router_policy_decisions_total{policy="round_robin",worker="http://a:1@1"} 2"#;
        assert!(handle.render().lines().any(|sample| sample == line));
    }

    #[test]
    fn rankless_discovery_workers_carry_the_discovery_label() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let cached = DiscoveredWorkerCache::default()
            .workers(
                || vec![registration("a:1", 1)],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap();
        let fresh = expand(
            vec![registration("a:1", 1)],
            ServiceType::Decode,
            1,
            |_, _| {},
            |_, _| None,
        )
        .unwrap();
        for worker in [&cached[0], &fresh[0]] {
            worker.record_policy_decision("round_robin");
        }
        let line =
            r#"vllm_router_policy_decisions_total{policy="round_robin",worker="http://a:1"} 2"#;
        assert!(handle.render().lines().any(|sample| sample == line));
    }

    #[test]
    fn a_bad_rank_leaves_the_discovery_cache_unchanged() {
        let cache = DiscoveredWorkerCache::default();
        let first = cache
            .workers(
                || vec![registration("a:1", 1)],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap();
        let error = cache
            .workers(
                || vec![registration("c:1", 3), ("b:1@1".to_string(), 2, Some(1))],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap_err();
        assert!(error.contains("outside DP size"), "{error}");
        assert_eq!(cache.workers.lock().unwrap().len(), 1);
        let again = cache
            .workers(
                || vec![registration("a:1", 1)],
                ServiceType::Decode,
                1,
                |_, _| None,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&first[0], &again[0]));
        assert_eq!(cache.workers.lock().unwrap().len(), 1);
    }
}
