//! Refreshes worker-reported loads for the router's registered gRPC workers.

use std::{
    collections::HashMap,
    convert::Infallible,
    future::Future,
    num::NonZeroU16,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use futures_util::{stream::FuturesUnordered, StreamExt};
use url::Url;

use crate::{
    backend::{load_metrics, parse_dp_rank},
    core::{Worker, WorkerRegistry},
    policies::PolicyRegistry,
};

const MAX_CONCURRENT_SCRAPES: usize = 8;

pub(crate) fn run_grpc_load_monitor<'a>(
    port: NonZeroU16,
    interval: Duration,
    registry: &'a WorkerRegistry,
    policies: &'a PolicyRegistry,
) -> reqwest::Result<impl Future<Output = Infallible> + 'a> {
    let monitor = GrpcLoadMonitor::new(port, interval)?;
    Ok(async move { monitor.run(registry, policies).await })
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

    async fn run(&self, registry: &WorkerRegistry, policies: &PolicyRegistry) -> Infallible {
        let mut timer = tokio::time::interval(self.interval);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut endpoints: HashMap<Url, EndpointWorkers> = HashMap::new();
        let mut schedule: HashMap<Url, ScrapeSchedule> = HashMap::new();
        let mut scrapes = FuturesUnordered::new();
        let timeout = self.interval.min(Duration::from_secs(1));
        let ttl = self.interval.saturating_mul(2);

        loop {
            let mut wake_at = None;
            while scrapes.len() < MAX_CONCURRENT_SCRAPES {
                let now = Instant::now();
                let Some((url, state)) = next_scrape(&mut schedule, &endpoints, now, self.interval)
                else {
                    break;
                };
                if state.next_due > now {
                    // Nothing is due. Wake for the next endpoint rather than the next tick.
                    wake_at = Some(state.next_due);
                    break;
                }
                state.in_flight = true;
                state.next_due = now + self.interval;
                let url = url.clone();
                let topology = Weak::clone(&endpoints[&url].topology);
                scrapes.push(async move {
                    let loads = load_metrics::scrape(&self.client, &url, timeout).await;
                    (url, topology, now.checked_add(ttl), loads)
                });
            }

            tokio::select! {
                _ = timer.tick() => {
                    let mut current = self.endpoint_groups(registry, policies);
                    current.retain(|_, group| {
                        if group.has_consumer && !group.ambiguous {
                            true
                        } else {
                            group.clear_reports();
                            false
                        }
                    });
                    let now = Instant::now();
                    schedule.retain(|url, state| {
                        if !matches!(
                            (endpoints.get(url), current.get(url)),
                            (Some(old), Some(new)) if old.topology.ptr_eq(&new.topology)
                        ) {
                            state.expires_at = None;
                            state.aggregate_ranks.clear();
                            state.next_due = now;
                            state.failures = ScrapeFailures::default();
                        }
                        state.in_flight || current.contains_key(url)
                    });
                    for url in current.keys() {
                        if !schedule.contains_key(url) {
                            schedule.insert(url.clone(), ScrapeSchedule {
                                next_due: now,
                                expires_at: None,
                                in_flight: false,
                                failures: ScrapeFailures::default(),
                                aggregate_ranks: Vec::new(),
                            });
                        }
                    }
                    endpoints = current;
                }
                Some((url, topology, expires_at, loads)) = scrapes.next() => {
                    if let Some(group) = endpoints.get(&url) {
                        let state = schedule.get_mut(&url).expect("in-flight scrape is tracked");
                        state.in_flight = false;
                        if group.topology.ptr_eq(&topology) && topology.strong_count() != 0 {
                            match loads {
                                Ok(loads) => {
                                    state.failures.previous_failed = false;
                                    state.expires_at = group
                                        .publish(&loads, expires_at, &mut state.aggregate_ranks)
                                        .or(state.expires_at);
                                }
                                Err(error) => {
                                    // Leave the last report and its deadline untouched.
                                    if state.failures.should_warn(Instant::now()) {
                                        tracing::warn!(endpoint = %url, %error, "Repeated gRPC worker metrics scrape failures");
                                    }
                                }
                            }
                        }
                    } else {
                        schedule.remove(&url);
                    }
                }
                _ = async {
                    tokio::time::sleep_until(wake_at.expect("scheduled wake").into()).await;
                }, if wake_at.is_some() => {}
            }
        }
    }

    fn endpoint_groups(
        &self,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
    ) -> HashMap<Url, EndpointWorkers> {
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

        endpoints
    }
}

fn next_scrape<'a>(
    schedule: &'a mut HashMap<Url, ScrapeSchedule>,
    endpoints: &HashMap<Url, EndpointWorkers>,
    now: Instant,
    interval: Duration,
) -> Option<(&'a Url, &'a mut ScrapeSchedule)> {
    schedule
        .iter_mut()
        .filter(|(url, state)| !state.in_flight && endpoints.contains_key(*url))
        .min_by_key(|(_, state)| state.priority(now, interval))
}

#[derive(Default)]
struct ScrapeFailures {
    previous_failed: bool,
    last_warning: Option<Instant>,
}

impl ScrapeFailures {
    fn should_warn(&mut self, now: Instant) -> bool {
        let consecutive = std::mem::replace(&mut self.previous_failed, true);
        if consecutive
            && self
                .last_warning
                .is_none_or(|last| now.duration_since(last) >= Duration::from_secs(60))
        {
            self.last_warning = Some(now);
            true
        } else {
            false
        }
    }
}

struct ScrapeSchedule {
    next_due: Instant,
    expires_at: Option<Instant>,
    in_flight: bool,
    failures: ScrapeFailures,
    // The rank set covered by the last endpoint total for this topology.
    aggregate_ranks: Vec<usize>,
}

impl ScrapeSchedule {
    fn priority(&self, now: Instant, interval: Duration) -> (u8, Instant) {
        if self.next_due > now {
            (3, self.next_due)
        } else if now.duration_since(self.next_due) >= interval {
            // Once overdue by a full interval, stop letting fresh reports cut in line.
            (0, self.next_due)
        } else if let Some(expiry) = self.expires_at.filter(|expiry| *expiry > now) {
            (1, expiry)
        } else {
            (2, self.next_due)
        }
    }
}

struct EndpointWorkers {
    grpc_port: u16,
    ambiguous: bool,
    has_consumer: bool,
    topology: Weak<()>,
    workers: Vec<Arc<dyn Worker>>,
}

impl EndpointWorkers {
    fn publish(
        &self,
        loads: &load_metrics::EngineLoads,
        expires_at: Option<Instant>,
        aggregate_ranks: &mut Vec<usize>,
    ) -> Option<Instant> {
        let expires_at = expires_at?;
        if self.topology.strong_count() == 0 {
            return None;
        }
        let mut published = None;
        let mut aggregate = None;
        for worker in &self.workers {
            if let Some(load) = worker.load_state() {
                let rank = parse_dp_rank(worker.url())
                    .map(|rank| rank as usize)
                    .or_else(|| worker.dp_rank());
                let count = match rank {
                    Some(_) => loads.load_for(rank),
                    None => {
                        *aggregate.get_or_insert_with(|| loads.aggregate_covering(aggregate_ranks))
                    }
                };
                if let Some(count) = count {
                    load.set_reported_load(Some((count, expires_at)), &self.topology);
                    published = Some(expires_at);
                }
            }
        }
        published
    }

    fn clear_reports(&self) {
        if self.topology.strong_count() != 0 {
            for worker in &self.workers {
                if let Some(load) = worker.load_state() {
                    load.set_reported_load(None, &self.topology);
                }
            }
        }
    }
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
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        OnceLock,
    };

    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::get,
        Router,
    };
    use tokio::sync::Notify;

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

    async fn while_monitoring(
        monitor: &GrpcLoadMonitor,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        check: impl Future<Output = ()>,
    ) {
        tokio::select! {
            _ = monitor.run(registry, policies) => unreachable!(),
            result = tokio::time::timeout(Duration::from_secs(3), check) => {
                result.expect("monitor scenario timed out");
            }
        }
    }

    async fn wait_until(mut observed: impl FnMut() -> bool) {
        while !observed() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn reported(worker: &dyn Worker) -> Option<usize> {
        worker.load_state().unwrap().reported_load(Instant::now())
    }

    #[test]
    fn next_slot_prefers_a_fresh_report_over_an_older_cold_endpoint() {
        let interval = Duration::from_secs(1);
        let now = Instant::now();
        let monitor = GrpcLoadMonitor::new(NonZeroU16::new(8000).unwrap(), interval).unwrap();
        let registry = WorkerRegistry::new();
        for host in ["cold.test", "warm.test"] {
            registry.register(Arc::new(BasicWorker::new(
                format!("grpc://{host}:50051"),
                WorkerType::Regular,
            )));
        }
        let endpoints = monitor.endpoint_groups(&registry, &power_of_two());
        let cold = Url::parse("http://cold.test:8000/metrics").unwrap();
        let warm = Url::parse("http://warm.test:8000/metrics").unwrap();
        let mut schedule = HashMap::from([
            (
                cold.clone(),
                ScrapeSchedule {
                    next_due: now - interval / 2,
                    expires_at: None,
                    in_flight: false,
                    failures: ScrapeFailures::default(),
                    aggregate_ranks: Vec::new(),
                },
            ),
            (
                warm.clone(),
                ScrapeSchedule {
                    next_due: now,
                    expires_at: Some(now + interval),
                    in_flight: false,
                    failures: ScrapeFailures::default(),
                    aggregate_ranks: Vec::new(),
                },
            ),
        ]);

        let (selected, state) = next_scrape(&mut schedule, &endpoints, now, interval).unwrap();
        assert_eq!(selected, &warm);
        state.in_flight = true;
        let (selected, _) = next_scrape(&mut schedule, &endpoints, now, interval).unwrap();
        assert_eq!(selected, &cold);
    }

    #[test]
    fn scrape_failure_warnings_require_a_streak_and_respect_the_cooldown() {
        let mut failures = ScrapeFailures::default();
        let start = Instant::now();
        let second = Duration::from_secs(1);
        assert!(!failures.should_warn(start));
        assert!(failures.should_warn(start + second));
        assert!(!failures.should_warn(start + second * 60));
        assert!(failures.should_warn(start + second * 61));

        // A successful scrape breaks the streak; one isolated failure is not enough.
        failures.previous_failed = false;
        assert!(!failures.should_warn(start + second * 121));
        assert!(failures.should_warn(start + second * 122));
    }

    #[test]
    fn overdue_new_and_expired_endpoints_get_slots_under_sustained_load() {
        let start = Instant::now();
        let slot_period = Duration::from_millis(10);
        let interval = slot_period * 10;
        let mut warm: Vec<_> = (0..12)
            .map(|i| ScrapeSchedule {
                next_due: start - interval / 2 + slot_period * i,
                expires_at: Some(start + interval / 2 + slot_period * i),
                in_flight: false,
                failures: ScrapeFailures::default(),
                aggregate_ranks: Vec::new(),
            })
            .collect();
        let mut cold = [
            ScrapeSchedule {
                next_due: start + slot_period,
                expires_at: Some(start + slot_period),
                in_flight: false,
                failures: ScrapeFailures::default(),
                aggregate_ranks: Vec::new(),
            },
            ScrapeSchedule {
                next_due: start,
                expires_at: None,
                in_flight: false,
                failures: ScrapeFailures::default(),
                aggregate_ranks: Vec::new(),
            },
            ScrapeSchedule {
                next_due: start + slot_period * 4,
                expires_at: None,
                in_flight: false,
                failures: ScrapeFailures::default(),
                aggregate_ranks: Vec::new(),
            },
        ];
        let cold_count = cold.len();
        let mut cold_admissions = Vec::new();

        // Model one slot opening at each step. Warm endpoints refresh often enough to
        // contend at every slot, even as new and expired endpoints wait.
        for slot in (0..20).filter(|&slot| slot != 10) {
            let now = start + slot_period * slot;
            assert!(warm.iter().any(|state| {
                state.next_due <= now && state.expires_at.is_some_and(|expiry| expiry > now)
            }));
            let (index, state) = cold
                .iter_mut()
                .chain(warm.iter_mut())
                .enumerate()
                .min_by_key(|(_, state)| state.priority(now, interval))
                .unwrap();
            if index < cold_count {
                cold_admissions.push((index, now - state.next_due));
            }
            state.next_due = now + interval;
            state.expires_at = Some(now + interval * 2);
        }

        // Both first contenders are overdue at step 11; the oldest wins despite being
        // second in iteration order. The last contender wins right at the threshold.
        let waited = interval + slot_period;
        assert_eq!(cold_admissions, [(1, waited), (0, waited), (2, interval)]);
    }

    #[derive(Default)]
    struct SlowProbeGate {
        armed: AtomicBool,
        started_at: OnceLock<Instant>,
        second_fast_started: OnceLock<Instant>,
        third_fast_started: OnceLock<Instant>,
        release: Notify,
    }

    #[tokio::test]
    async fn fast_worker_stays_fresh_while_a_slow_scrape_is_in_flight() {
        // Keep a slow request in flight across the fast refresh without deliberately
        // creating an overdue backlog. The separate fairness test covers that case.
        const SLOW_WORKERS: usize = 26;
        let interval = Duration::from_millis(350);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let port = NonZeroU16::new(addr.port()).unwrap();
        let grpc_port = if port.get() == 50051 { 50052 } else { 50051 };
        let gate = Arc::new(SlowProbeGate::default());
        let app = Router::new().route(
            "/metrics",
            get({
                let fast_count = Arc::new(AtomicUsize::new(0));
                let gate = gate.clone();
                move |headers: HeaderMap| {
                    let fast_count = fast_count.clone();
                    let gate = gate.clone();
                    async move {
                        if headers["host"].as_bytes().starts_with(b"fast.test:") {
                            let count = 7 + fast_count.fetch_add(1, Ordering::Relaxed);
                            match count {
                                8 => gate.second_fast_started.set(Instant::now()).unwrap(),
                                9 => gate.third_fast_started.set(Instant::now()).unwrap(),
                                _ => {}
                            }
                            (
                                StatusCode::OK,
                                format!("vllm:num_requests_running {count}\nvllm:num_requests_waiting 0\n"),
                            )
                        } else {
                            if gate.armed.swap(false, Ordering::Relaxed) {
                                gate.started_at.set(Instant::now()).unwrap();
                                gate.release.notified().await;
                            } else {
                                tokio::time::sleep(Duration::from_millis(100)).await;
                            }
                            (StatusCode::SERVICE_UNAVAILABLE, String::new())
                        }
                    }
                }
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut client = reqwest::Client::builder()
            .no_proxy()
            .resolve("fast.test", addr);
        for i in 0..SLOW_WORKERS {
            client = client.resolve(&format!("slow-{i}.test"), addr);
        }
        let monitor = GrpcLoadMonitor {
            client: client.build().unwrap(),
            port,
            interval,
        };
        let registry = WorkerRegistry::new();
        let policies = power_of_two();
        let fast = Arc::new(BasicWorker::new(
            format!("grpc://fast.test:{grpc_port}"),
            WorkerType::Regular,
        ));
        registry.register(fast.clone());
        while_monitoring(&monitor, &registry, &policies, async {
            wait_until(|| reported(fast.as_ref()).is_some()).await;
            let first_expiry = Instant::now() + interval * 2;
            for i in 0..SLOW_WORKERS {
                registry.register(Arc::new(BasicWorker::new(
                    format!("grpc://slow-{i}.test:{grpc_port}"),
                    WorkerType::Regular,
                )));
            }
            let mut arm_at = None;
            let mut armed = false;
            loop {
                let now = Instant::now();
                let report = reported(fast.as_ref()).expect("fast report expired");
                if report >= 8 {
                    // Start holding a slow request before the next fast refresh is due,
                    // with enough of its timeout left for a different slot to open.
                    let arm_at = *arm_at.get_or_insert(now + interval / 2);
                    if !armed && now >= arm_at {
                        gate.armed.store(true, Ordering::Relaxed);
                        armed = true;
                    }
                }
                if let Some(started) = gate.started_at.get() {
                    // The HTTP timeout starts before the handler sees the request.
                    // Leave a margin so waiting for that timeout cannot satisfy the check.
                    assert!(
                        now < *started + interval - Duration::from_millis(35),
                        "fast report did not advance before the blocked scrape timed out"
                    );
                    if now >= first_expiry && report >= 9 {
                        assert!(
                            *started + Duration::from_millis(35)
                                < *gate.second_fast_started.get().unwrap() + interval,
                            "gated scrape must start before the third fast scrape is due"
                        );
                        assert!(gate.third_fast_started.get().unwrap() > started);
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            gate.release.notify_one();
        })
        .await;
        server.abort();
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
        const UPDATED_METRICS: &str = "vllm:num_requests_running{engine=\"0\"} 4\n\
            vllm:num_requests_waiting{engine=\"0\"} 0\n\
            vllm:num_requests_running{engine=\"1\"} 5\n\
            vllm:num_requests_waiting{engine=\"1\"} 0\n";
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
                            (false, false) => (StatusCode::OK, "process_uptime_seconds 42\n"),
                        }
                    },
                ),
            )
            .with_state(probes.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = NonZeroU16::new(listener.local_addr().unwrap().port()).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let interval = Duration::from_millis(200);
        let monitor = GrpcLoadMonitor::new(port, interval).unwrap();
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
        let random = PolicyRegistry::new(PolicyConfig::Random);
        while_monitoring(&monitor, &registry, &random, async {
            tokio::time::sleep(interval * 2).await;
            assert_eq!(probes.load(Ordering::Relaxed), 0);
        })
        .await;
        while_monitoring(&monitor, &registry, &power_of_two(), async {
            wait_until(|| {
                workers
                    .iter()
                    .all(|worker| reported(worker.as_ref()).is_some())
            })
            .await;
            let original_expiry_upper_bound = Instant::now() + interval * 2;
            for (worker, expected) in workers.iter().zip([8, 5, 3, 8]) {
                assert_eq!(reported(worker.as_ref()), Some(expected));
                assert_eq!(worker.load(), 1);
            }
            assert_eq!(probes.load(Ordering::Relaxed), 2);

            wait_until(|| reported(workers[3].as_ref()) == Some(9)).await;
            let retained_until = Instant::now() + interval / 4;
            while Instant::now() < retained_until {
                for (worker, expected) in workers[..3].iter().zip([8, 5, 3]) {
                    assert_eq!(reported(worker.as_ref()), Some(expected));
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(probes.load(Ordering::Relaxed), 4);
            for worker in &workers[..3] {
                assert_eq!(
                    worker
                        .load_state()
                        .unwrap()
                        .reported_load(original_expiry_upper_bound),
                    None,
                );
            }

            // Keep returning the unrelated metrics page through another scrape.
            wait_until(|| probes.load(Ordering::Relaxed) >= 6).await;
            for worker in &workers[..3] {
                assert_eq!(reported(worker.as_ref()), None);
            }
        })
        .await;
        server.abort();
    }

    #[tokio::test]
    async fn partial_scrape_preserves_missing_rank_and_aggregate_expiry() {
        const FULL: &str = "vllm:num_requests_running{engine=\"0\"} 3\n\
            vllm:num_requests_waiting{engine=\"0\"} 0\n\
            vllm:num_requests_running{engine=\"1\"} 5\n\
            vllm:num_requests_waiting{engine=\"1\"} 0\n";
        const PARTIAL: &str = "vllm:num_requests_running{engine=\"0\"} 7\n\
            vllm:num_requests_waiting{engine=\"0\"} 0\n";
        const DIFFERENT_RANKS: &str = "vllm:num_requests_running{engine=\"0\"} 7\n\
            vllm:num_requests_waiting{engine=\"0\"} 0\n\
            vllm:num_requests_running{engine=\"2\"} 0\n\
            vllm:num_requests_waiting{engine=\"2\"} 0\n";
        const RECOVERED: &str = "vllm:num_requests_running{engine=\"0\"} 7\n\
            vllm:num_requests_waiting{engine=\"0\"} 0\n\
            vllm:num_requests_running{engine=\"1\"} 6\n\
            vllm:num_requests_waiting{engine=\"1\"} 0\n";
        let app = Router::new().route(
            "/metrics",
            get({
                let probes = Arc::new(AtomicUsize::new(0));
                move || {
                    let body = match probes.fetch_add(1, Ordering::Relaxed) {
                        0 => FULL,
                        1 => PARTIAL,
                        2 => DIFFERENT_RANKS,
                        _ => RECOVERED,
                    };
                    async move { body }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = NonZeroU16::new(listener.local_addr().unwrap().port()).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let interval = Duration::from_secs(1);
        let monitor = GrpcLoadMonitor::new(port, interval).unwrap();
        let registry = WorkerRegistry::new();
        let grpc_port = if port.get() == 50051 { 50052 } else { 50051 };
        let base = format!("grpc://127.0.0.1:{grpc_port}");
        let workers = [format!("{base}@0"), format!("{base}@1"), base]
            .map(|url| Arc::new(BasicWorker::new(url, WorkerType::Regular)));
        for worker in &workers {
            registry.register(worker.clone());
        }
        let groups = monitor.endpoint_groups(&registry, &power_of_two());
        let (url, group) = groups.iter().next().unwrap();
        let start = Instant::now();
        let expiry = start + interval * 2;
        let full = load_metrics::scrape(&monitor.client, url, interval)
            .await
            .unwrap();
        let mut aggregate_ranks = Vec::new();
        group.publish(&full, Some(expiry), &mut aggregate_ranks);

        let rank0 = workers[0].load_state().unwrap();
        let rank1 = workers[1].load_state().unwrap();
        let aggregate = workers[2].load_state().unwrap();
        let refresh_at = start + interval;
        assert_eq!(rank0.reported_load(refresh_at), Some(3));
        assert_eq!(rank1.reported_load(refresh_at), Some(5));
        assert_eq!(aggregate.reported_load(refresh_at), Some(8));

        let partial = load_metrics::scrape(&monitor.client, url, interval)
            .await
            .unwrap();
        group.publish(&partial, Some(expiry + interval), &mut aggregate_ranks);
        assert_eq!(rank0.reported_load(refresh_at), Some(7));
        assert_eq!(
            rank1.reported_load(expiry - Duration::from_nanos(1)),
            Some(5)
        );
        assert_eq!(
            aggregate.reported_load(expiry - Duration::from_nanos(1)),
            Some(8)
        );
        assert_eq!(rank0.reported_load(expiry), Some(7));
        assert_eq!(rank1.reported_load(expiry), None);
        assert_eq!(aggregate.reported_load(expiry), None);

        let different_ranks = load_metrics::scrape(&monitor.client, url, interval)
            .await
            .unwrap();
        group.publish(
            &different_ranks,
            Some(expiry + interval * 2),
            &mut aggregate_ranks,
        );
        assert_eq!(aggregate.reported_load(expiry), None);

        let recovered = load_metrics::scrape(&monitor.client, url, interval)
            .await
            .unwrap();
        group.publish(
            &recovered,
            Some(expiry + interval * 2),
            &mut aggregate_ranks,
        );
        assert_eq!(aggregate.reported_load(expiry + interval), Some(13));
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
            while_monitoring(&monitor, &registry, &policies, async {
                wait_until(|| {
                    workers
                        .iter()
                        .all(|worker| reported(worker.as_ref()).is_none())
                })
                .await;
            })
            .await;
        }
    }

    #[tokio::test]
    async fn registration_invalidates_only_the_changed_hosts_reports() {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let probes = Arc::new(AtomicUsize::new(0));
        let app = Router::new().route(
            "/metrics",
            get({
                let (started, release, probes) = (started.clone(), release.clone(), probes.clone());
                move |headers: HeaderMap| {
                    let (started, release, probes) =
                        (started.clone(), release.clone(), probes.clone());
                    async move {
                        if headers["host"].as_bytes().starts_with(b"other.test:") {
                            return "vllm:num_requests_running 7\nvllm:num_requests_waiting 0\n";
                        }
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
        let addr = listener.local_addr().unwrap();
        let port = NonZeroU16::new(addr.port()).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let interval = Duration::from_millis(200);
        let mut monitor = GrpcLoadMonitor::new(port, interval).unwrap();
        monitor.client = reqwest::Client::builder()
            .no_proxy()
            .resolve("other.test", addr)
            .build()
            .unwrap();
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
        let other = Arc::new(BasicWorker::new(
            format!("grpc://other.test:{}", grpc_ports.next().unwrap()),
            WorkerType::Regular,
        ));
        registry.register(other.clone());
        let report = || reported(first.as_ref());
        let other_report = || reported(other.as_ref());
        let colliding = Arc::new(BasicWorker::new(
            format!("grpc://127.0.0.1:{}", grpc_ports.next().unwrap()),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ));
        assert!(!policies.uses_worker_reported_load(colliding.as_ref()));
        while_monitoring(&monitor, &registry, &policies, async {
            wait_until(|| report() == Some(0) && other_report() == Some(7)).await;
            started.notified().await;
            registry.register(colliding.clone());
            assert_eq!(report(), None);
            assert_eq!(other_report(), Some(7));
            release.notify_one();

            let through_collision_tick = Instant::now() + interval * 2;
            while Instant::now() < through_collision_tick {
                assert_eq!(report(), None);
                assert_eq!(other_report(), Some(7));
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(probes.load(Ordering::Relaxed), 2);

            registry.remove_by_url(colliding.url()).unwrap();
            wait_until(|| report() == Some(0)).await;
            assert_eq!(probes.load(Ordering::Relaxed), 3);
            assert_eq!(other_report(), Some(7));
        })
        .await;
        server.abort();
    }
}
