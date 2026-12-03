//! Refreshes worker-reported loads for the router's registered gRPC workers.

use std::{
    collections::HashMap,
    convert::Infallible,
    future::Future,
    num::NonZeroU16,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use futures_util::{stream, StreamExt};
use url::Url;

use crate::{
    backend::{load_metrics, parse_dp_rank},
    core::{Worker, WorkerRegistry},
    policies::PolicyRegistry,
};

pub(crate) fn run_grpc_load_monitor<'a>(
    port: NonZeroU16,
    interval: Duration,
    registry: &'a WorkerRegistry,
    policies: &'a PolicyRegistry,
) -> reqwest::Result<impl Future<Output = Infallible> + 'a> {
    let monitor = GrpcLoadMonitor::new(port, interval)?;
    Ok(async move {
        let mut timer = tokio::time::interval(interval);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            timer.tick().await;
            monitor.refresh(registry, policies).await;
        }
    })
}

struct GrpcLoadMonitor {
    client: reqwest::Client,
    port: NonZeroU16,
    interval: Duration,
}

impl GrpcLoadMonitor {
    fn new(port: NonZeroU16, interval: Duration) -> reqwest::Result<Self> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .build()?;
        Ok(Self {
            client,
            port,
            interval,
        })
    }

    async fn refresh(&self, registry: &WorkerRegistry, policies: &PolicyRegistry) {
        let mut endpoints: HashMap<Url, EndpointWorkers> = HashMap::new();
        for (worker, address, topology) in registry.grpc_load_snapshot() {
            let (url, grpc_port) = metrics_endpoint(address, self.port);
            // An equal port also disqualifies the endpoint for other workers on this host.
            let group = endpoints.entry(url).or_insert_with(|| EndpointWorkers {
                grpc_port,
                ambiguous: grpc_port == self.port.get(),
                has_consumer: false,
                topology,
                workers: Vec::new(),
            });
            group.ambiguous |= group.grpc_port != grpc_port;
            group.has_consumer |= policies.uses_worker_reported_load(worker.as_ref());
            group.workers.push(worker);
        }

        let timeout = self.interval.min(Duration::from_secs(1));
        stream::iter(endpoints)
            .for_each_concurrent(8, |(url, group)| async move {
                let expires_at = Instant::now().checked_add(self.interval.saturating_mul(2));
                let loads = if group.has_consumer && !group.ambiguous {
                    // Keep the previous report and its deadline on a failed scrape.
                    let Some(loads) = load_metrics::scrape(&self.client, &url, timeout).await
                    else {
                        return;
                    };
                    Some(loads)
                } else {
                    None
                };
                if group.topology.strong_count() == 0 {
                    return;
                }
                for worker in group.workers {
                    if let Some(load) = worker.load_state() {
                        let rank = parse_dp_rank(worker.url())
                            .map(|rank| rank as usize)
                            .or_else(|| worker.dp_rank());
                        let count = loads.as_ref().and_then(|loads| loads.load_for(rank));
                        load.set_reported_load(count.zip(expires_at), &group.topology);
                    }
                }
            })
            .await;
    }
}

struct EndpointWorkers {
    grpc_port: u16,
    ambiguous: bool,
    has_consumer: bool,
    topology: Weak<()>,
    workers: Vec<Arc<dyn Worker>>,
}

fn metrics_endpoint(mut url: Url, metrics_port: NonZeroU16) -> (Url, u16) {
    let grpc_port = url.port_or_known_default().expect("normalized HTTP URL");
    url.set_port(Some(metrics_port.get()))
        .expect("normalized HTTP URL");
    url.set_path("/metrics");
    (url, grpc_port)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::get,
        Router,
    };

    use super::*;
    use crate::{
        config::PolicyConfig,
        core::{BasicWorker, DPAwareWorker, WorkerType},
        policies::RandomPolicy,
    };

    fn power_of_two() -> PolicyRegistry {
        PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 1,
        })
    }

    #[test]
    fn uses_registered_host_and_shared_http_port() {
        let port = NonZeroU16::new(8000).unwrap();
        let registry = WorkerRegistry::new();
        for worker_url in [
            "grpc://[::1]:50051@2",
            "grpc://key@worker:50051",
            "grpc://worker:50051/other",
        ] {
            registry.register(Arc::new(BasicWorker::new(
                worker_url.into(),
                WorkerType::Regular,
            )));
        }
        let snapshot = registry.grpc_load_snapshot();
        let [(_, address, _)] = snapshot.as_slice() else {
            panic!("only the IPv6 worker should have a scrape address");
        };
        let (url, grpc_port) = metrics_endpoint(address.clone(), port);
        assert_eq!(url.as_str(), "http://[::1]:8000/metrics");
        assert_eq!(grpc_port, 50051);
    }

    #[tokio::test]
    async fn refreshes_ranked_and_unranked_workers_and_isolates_probe_failures() {
        const METRICS: &str = "vllm:num_requests_running{engine=\"0\"} 1\n\
            vllm:num_requests_waiting{engine=\"0\"} 2\n\
            vllm:num_requests_running{engine=\"1\"} 5\n\
            vllm:num_requests_waiting{engine=\"1\"} 0\n";
        const UPDATED_METRICS: &str = "vllm:num_requests_running 9\n\
            vllm:num_requests_waiting 0\n";
        let probes = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/metrics",
                get(
                    |State(probes): State<Arc<AtomicUsize>>, headers: HeaderMap| async move {
                        assert!(!headers.contains_key("authorization"));
                        let probe = probes.fetch_add(1, Ordering::Relaxed);
                        let other_host = headers
                            .get("host")
                            .is_some_and(|host| host.as_bytes().starts_with(b"localhost:"));
                        match (probe < 2, other_host) {
                            (true, _) => (StatusCode::OK, METRICS),
                            (false, true) => (StatusCode::OK, UPDATED_METRICS),
                            (false, false) => (StatusCode::SERVICE_UNAVAILABLE, ""),
                        }
                    },
                ),
            )
            .with_state(probes.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = NonZeroU16::new(listener.local_addr().unwrap().port()).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let monitor = GrpcLoadMonitor::new(port, Duration::from_secs(2)).unwrap();
        let registry = WorkerRegistry::new();
        let grpc_port = if port.get() == 50051 { 50052 } else { 50051 };
        let base = format!("grpc://127.0.0.1:{grpc_port}");
        let workers: [Arc<dyn Worker>; 4] = [
            Arc::new(
                BasicWorker::new(base.clone(), WorkerType::Regular)
                    .with_worker_api_key(Some(Arc::from("test-key"))),
            ),
            Arc::new(DPAwareWorker::new(base.clone(), 1, 2, WorkerType::Regular)),
            Arc::new(BasicWorker::new(format!("{base}@0"), WorkerType::Regular)),
            Arc::new(BasicWorker::new(
                format!("grpc://localhost:{grpc_port}"),
                WorkerType::Regular,
            )),
        ];
        for worker in &workers {
            worker.increment_load();
            registry.register(worker.clone());
        }
        monitor
            .refresh(&registry, &PolicyRegistry::new(PolicyConfig::Random))
            .await;
        assert_eq!(probes.load(Ordering::Relaxed), 0);
        let policies = power_of_two();
        let mut original_expiry_upper_bound = Instant::now();
        for (round, expected) in [
            [Some(8), Some(5), Some(3), Some(8)],
            [Some(8), Some(5), Some(3), Some(9)],
        ]
        .into_iter()
        .enumerate()
        {
            monitor.refresh(&registry, &policies).await;
            let now = Instant::now();
            for (worker, expected) in workers.iter().zip(expected) {
                assert_eq!(worker.load_state().unwrap().reported_load(now), expected);
                assert_eq!(worker.load(), 1);
            }
            assert_eq!(probes.load(Ordering::Relaxed), 2 * (round + 1));
            if round == 0 {
                original_expiry_upper_bound = now + monitor.interval * 2;
            }
        }
        for worker in &workers[..3] {
            assert_eq!(
                worker
                    .load_state()
                    .unwrap()
                    .reported_load(original_expiry_upper_bound),
                None,
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn clears_samples_when_distinct_grpc_ports_share_one_metrics_endpoint() {
        let port = NonZeroU16::new(8000).unwrap();
        let monitor = GrpcLoadMonitor::new(port, Duration::from_secs(2)).unwrap();
        let policies = power_of_two();
        for grpc_ports in [[50051, 50052], [50051, port.get()]] {
            let registry = WorkerRegistry::new();
            let workers = grpc_ports.map(|port| {
                Arc::new(BasicWorker::new(
                    format!("grpc://127.0.0.1:{port}"),
                    WorkerType::Regular,
                ))
            });
            for worker in &workers {
                registry.register(worker.clone());
            }
            for (worker, _, topology) in registry.grpc_load_snapshot() {
                worker.load_state().unwrap().set_reported_load(
                    Some((1, Instant::now() + Duration::from_secs(60))),
                    &topology,
                );
            }
            monitor.refresh(&registry, &policies).await;
            for worker in &workers {
                assert_eq!(
                    worker.load_state().unwrap().reported_load(Instant::now()),
                    None
                );
            }
        }
    }

    #[tokio::test]
    async fn registration_invalidates_only_the_changed_hosts_reports() {
        use tokio::sync::Notify;

        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let probes = Arc::new(AtomicUsize::new(0));
        let app = Router::new().route(
            "/metrics",
            get({
                let (started, release, probes) = (started.clone(), release.clone(), probes.clone());
                move || {
                    let (started, release, probes) =
                        (started.clone(), release.clone(), probes.clone());
                    async move {
                        if probes.fetch_add(1, Ordering::Relaxed) == 1 {
                            started.notify_one();
                            release.notified().await;
                        }
                        "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = NonZeroU16::new(listener.local_addr().unwrap().port()).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let monitor = GrpcLoadMonitor::new(port, Duration::from_secs(2)).unwrap();
        let policies = power_of_two();
        policies.set_prefill_policy(Arc::new(RandomPolicy::new()));
        let registry = WorkerRegistry::new();
        let mut grpc_ports = [50051, 50052, 50053, 50054]
            .into_iter()
            .filter(|p| *p != port.get());
        let first = Arc::new(BasicWorker::new(
            format!("grpc://127.0.0.1:{}", grpc_ports.next().unwrap()),
            WorkerType::Regular,
        ));
        registry.register(first.clone());
        let other_listener = tokio::net::TcpListener::bind(("::1", port.get()))
            .await
            .unwrap();
        let other_app = Router::new().route(
            "/metrics",
            get(|| async { "vllm:num_requests_running 7\nvllm:num_requests_waiting 0\n" }),
        );
        let other_server =
            tokio::spawn(async move { axum::serve(other_listener, other_app).await.unwrap() });
        let other = Arc::new(BasicWorker::new(
            format!("grpc://[::1]:{}", grpc_ports.next().unwrap()),
            WorkerType::Regular,
        ));
        registry.register(other.clone());
        monitor.refresh(&registry, &policies).await;
        let report = || first.load_state().unwrap().reported_load(Instant::now());
        assert_eq!(report(), Some(0));
        let other_report = || other.load_state().unwrap().reported_load(Instant::now());
        assert_eq!(other_report(), Some(7));

        let colliding = Arc::new(BasicWorker::new(
            format!("grpc://127.0.0.1:{}", grpc_ports.next().unwrap()),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        assert!(!policies.uses_worker_reported_load(colliding.as_ref()));
        let change = async {
            tokio::time::timeout(Duration::from_secs(2), started.notified())
                .await
                .unwrap();
            registry.register(colliding.clone());
            assert_eq!(report(), None);
            assert_eq!(other_report(), Some(7));
            release.notify_one();
        };
        tokio::join!(monitor.refresh(&registry, &policies), change);
        assert_eq!(report(), None);
        assert_eq!(other_report(), Some(7));
        monitor.refresh(&registry, &policies).await;
        assert_eq!(probes.load(Ordering::Relaxed), 2);
        assert_eq!(report(), None);

        registry.remove_by_url(colliding.url()).unwrap();
        monitor.refresh(&registry, &policies).await;
        assert_eq!(probes.load(Ordering::Relaxed), 3);
        assert_eq!(report(), Some(0));
        assert_eq!(other_report(), Some(7));
        other_server.abort();
        server.abort();
    }
}
