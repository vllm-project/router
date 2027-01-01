use crate::core::{Worker, WorkerRegistry, WorkerType};
use crate::policies::{LoadBalancingPolicy, PowerOfTwoPolicy, SchedulerGaugeLoad};
use crate::protocols::prometheus_text::{parse_series, split_series_value};
use futures_util::{stream, StreamExt};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;
use tokio::time::Instant;

const SCRAPE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_METRICS_BYTES: usize = 4 * 1024 * 1024;
const SCRAPE_CONCURRENCY: usize = 8;
const FAMILIES: [&str; 2] = ["vllm:num_requests_running", "vllm:num_requests_waiting"];

fn parse_load(text: &str) -> Option<isize> {
    let mut samples = [None, None];
    for line in text.lines().map(str::trim) {
        let Some(index) = FAMILIES.iter().position(|name| {
            line.strip_prefix(name).is_some_and(|suffix| {
                suffix.is_empty()
                    || suffix.starts_with('{')
                    || suffix.starts_with(char::is_whitespace)
            })
        }) else {
            continue;
        };
        let (series, value) = split_series_value(line)?;
        let (name, labels) = parse_series(series);
        if name != FAMILIES[index] || (series.contains('{') && !series.ends_with('}')) {
            return None;
        }
        let value = value.parse::<f64>().ok()?;
        if !value.is_finite()
            || value < 0.0
            || value.fract() != 0.0
            || value >= isize::MAX as f64
            || samples[index].replace((labels, value as isize)).is_some()
        {
            return None;
        }
    }
    let [Some((running_labels, running)), Some((waiting_labels, waiting))] = samples else {
        return None;
    };
    (running_labels == waiting_labels)
        .then(|| running.checked_add(waiting))
        .flatten()
}

async fn scrape(
    client: &reqwest::Client,
    worker: &dyn Worker,
    timeout: Duration,
    max_bytes: usize,
) -> Result<isize, String> {
    tokio::time::timeout(timeout, async {
        let url = format!("{}/metrics", worker.base_url().trim_end_matches('/'));
        let request = worker.authorize_http_probe(client.get(url));
        let mut response = crate::otel_http::send_request(request)
            .await
            .map_err(|error| error.without_url().to_string())?
            .error_for_status()
            .map_err(|error| error.without_url().to_string())?;
        if response
            .content_length()
            .is_some_and(|size| size > max_bytes as u64)
        {
            return Err("metrics body exceeds byte limit".into());
        }
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| error.without_url().to_string())?
        {
            if chunk.len() > max_bytes.saturating_sub(body.len()) {
                return Err("metrics body exceeds byte limit".into());
            }
            body.extend_from_slice(&chunk);
        }
        let text = std::str::from_utf8(&body).map_err(|_| "metrics body is not UTF-8")?;
        parse_load(text).ok_or_else(|| "scheduler gauges are missing, invalid or ambiguous".into())
    })
    .await
    .map_err(|_| "metrics scrape timed out".to_string())?
}

/// Returns no result when the registration retired while waiting for a slot.
async fn sample_worker(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    worker: Arc<dyn Worker>,
) -> (Arc<dyn Worker>, Instant, Option<Result<isize, String>>) {
    let observed_at = Instant::now();
    let result = if registry.is_current(&worker) {
        Some(scrape(client, worker.as_ref(), SCRAPE_TIMEOUT, MAX_METRICS_BYTES).await)
    } else {
        None
    };
    (worker, observed_at, result)
}

pub(super) async fn monitor(
    registry: Arc<WorkerRegistry>,
    policy: Arc<dyn LoadBalancingPolicy>,
    client: reqwest::Client,
    period: Duration,
    tx: watch::Sender<HashMap<String, isize>>,
) {
    let policy = policy
        .as_any()
        .downcast_ref::<PowerOfTwoPolicy>()
        .expect("validated power_of_two policy");
    let mut interval = tokio::time::interval(period);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut loads: HashMap<String, isize> = HashMap::new();
    'rounds: loop {
        tokio::select! {
            _ = tx.closed() => break,
            _ = interval.tick() => {}
        }
        let workers = registry
            .get_by_type(&WorkerType::Regular)
            .into_iter()
            // An aggregate exporter is not a reliable per-rank observation.
            .filter(|worker| {
                worker.dp_rank().is_none() && !crate::backend::is_grpc_url(worker.url())
            })
            .collect::<Vec<_>>();
        let urls = workers
            .iter()
            .map(|w| w.url().to_string())
            .collect::<HashSet<_>>();
        loads.retain(|url, _| urls.contains(url));
        policy.retain_scheduler_gauges(|url| urls.contains(url));
        let scrapes = workers
            .into_iter()
            .map(|worker| sample_worker(&registry, &client, worker))
            .collect::<Vec<_>>();
        let mut results = stream::iter(scrapes).buffer_unordered(SCRAPE_CONCURRENCY);
        // Publish each result as it arrives so slow workers in later scrape
        // batches cannot age earlier samples past the freshness limit.
        loop {
            let (worker, observed_at, result) = tokio::select! {
                _ = tx.closed() => break 'rounds,
                next = results.next() => match next {
                    Some(next) => next,
                    None => break,
                },
            };
            // The registration can also retire while its scrape is in flight.
            let result = result.filter(|_| registry.is_current(&worker));
            let sample = match result {
                Some(Ok(load)) => {
                    loads.insert(worker.url().to_string(), load);
                    Some(SchedulerGaugeLoad::new(&worker, load, observed_at))
                }
                Some(Err(error)) => {
                    loads.remove(worker.url());
                    tracing::warn!(
                        worker_url = worker.url(),
                        %error,
                        "Scheduler-gauge scrape failed; keeping the last sample until it expires"
                    );
                    continue;
                }
                None => {
                    loads.remove(worker.url());
                    None
                }
            };
            policy.set_scheduler_gauge(worker.url(), sample);
        }
        if tx.send(loads.clone()).is_err() {
            break;
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker};
    use axum::{body::Body, http::HeaderMap, response::Response, routing::get};

    fn gauge_load(policy: &PowerOfTwoPolicy, worker: &Arc<dyn Worker>) -> isize {
        policy.pair_loads(worker.as_ref(), worker.as_ref())[0]
    }

    const VALID: &str = "vllm:num_requests_running 6\nvllm:num_requests_waiting 2\n";

    #[test]
    fn scheduler_gauges_require_complete_unambiguous_counts() {
        assert_eq!(parse_load(VALID), Some(8));
        assert_eq!(parse_load(&VALID.replace(['6', '2'], "0")), Some(0));
        for invalid in [
            "vllm:num_requests_running 6\n",
            "vllm:num_requests_running NaN\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running -1\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running 0.5\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running +Inf\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running{engine=\"0\"} 6\nvllm:num_requests_waiting{engine=\"1\"} 2\n",
            "vllm:num_requests_running 1\nvllm:num_requests_running 2\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running 1\nvllm:num_requests_running\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running{engine=\"0\" 6\nvllm:num_requests_waiting 0\n",
            "vllm:num_requests_running 9223372036854775808\nvllm:num_requests_waiting 0\n",
        ] {
            assert_eq!(parse_load(invalid), None, "{invalid}");
        }
    }

    #[tokio::test]
    async fn scheduler_gauges_bound_the_body_and_use_worker_auth() {
        let app = axum::Router::new().route(
            "/metrics",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers["authorization"], "Bearer worker-key");
                VALID
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let worker = BasicWorker::new(url, WorkerType::Regular)
            .with_worker_api_key(Some(Arc::from("worker-key")));
        let client = reqwest::Client::new();
        assert_eq!(
            scrape(&client, &worker, SCRAPE_TIMEOUT, 256).await.unwrap(),
            8
        );
        assert!(scrape(&client, &worker, SCRAPE_TIMEOUT, 8)
            .await
            .unwrap_err()
            .contains("byte limit"));
        server.abort();
    }

    #[tokio::test]
    async fn scheduler_gauges_bound_chunked_and_delayed_bodies() {
        for delayed in [false, true] {
            let app = axum::Router::new().route(
                "/metrics",
                get(move || async move {
                    let chunks = stream::once(async { Ok::<_, std::io::Error>(VALID) }).chain(
                        stream::once(async move {
                            if delayed {
                                tokio::time::sleep(Duration::from_secs(1)).await;
                            }
                            Ok("# trailing padding padding padding padding padding\n")
                        }),
                    );
                    Response::new(Body::from_stream(chunks))
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let worker = BasicWorker::new(url, WorkerType::Regular);
            let client = reqwest::Client::new();
            let limit = if delayed { 256 } else { VALID.len() };
            let error = scrape(&client, &worker, Duration::from_millis(100), limit)
                .await
                .unwrap_err();
            assert!(
                error.contains(if delayed { "timed out" } else { "byte limit" }),
                "{error}"
            );
            // The same response completes and parses without the tested bound.
            assert_eq!(
                scrape(&client, &worker, Duration::from_secs(3), 256)
                    .await
                    .unwrap(),
                8
            );
            server.abort();
        }
    }

    #[tokio::test]
    async fn scheduler_gauges_follow_registration_and_do_not_scrape_ranked_workers() {
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = hits.clone();
        let app = axum::Router::new().route(
            "/metrics",
            get(move || {
                seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async { VALID }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        let policy = Arc::new(PowerOfTwoPolicy::new());
        let (tx, mut rx) = watch::channel(HashMap::new());
        let task = tokio::spawn(monitor(
            registry.clone(),
            policy.clone(),
            reqwest::Client::new(),
            Duration::from_millis(20),
            tx,
        ));
        rx.changed().await.unwrap();
        registry.register(Arc::new(DPAwareWorker::new(
            url.clone(),
            0,
            2,
            WorkerType::Regular,
        )));
        registry.register(Arc::new(DPAwareWorker::new(
            url.clone(),
            1,
            2,
            WorkerType::Regular,
        )));
        rx.changed().await.unwrap();
        assert!(rx.borrow_and_update().is_empty());
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);
        let sampled: Arc<dyn Worker> = Arc::new(BasicWorker::new(url.clone(), WorkerType::Regular));
        registry.register(sampled.clone());
        drop(
            tokio::time::timeout(
                Duration::from_secs(2),
                rx.wait_for(|loads| loads.get(&url) == Some(&8)),
            )
            .await
            .unwrap()
            .unwrap(),
        );
        assert_eq!(gauge_load(&policy, &sampled), 8);
        registry.remove_by_url(&url);
        drop(
            tokio::time::timeout(Duration::from_secs(2), rx.wait_for(HashMap::is_empty))
                .await
                .unwrap()
                .unwrap(),
        );
        assert_eq!(
            gauge_load(&policy, &sampled),
            0,
            "the policy must drop a removed worker's sample"
        );
        drop(rx);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn scheduler_gauges_keep_the_last_sample_when_scrapes_fail() {
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = hits.clone();
        let app = axum::Router::new().route(
            "/metrics",
            get(move || {
                let first = seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0;
                async move {
                    first
                        .then_some(VALID)
                        .ok_or(http::StatusCode::SERVICE_UNAVAILABLE)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
        registry.register(worker.clone());
        let policy = Arc::new(PowerOfTwoPolicy::new());
        let (tx, rx) = watch::channel(HashMap::new());
        let task = tokio::spawn(monitor(
            registry,
            policy.clone(),
            reqwest::Client::new(),
            Duration::from_millis(20),
            tx,
        ));
        // The fourth request starts after two failed rounds have finished.
        tokio::time::timeout(Duration::from_secs(5), async {
            while hits.load(std::sync::atomic::Ordering::SeqCst) < 4 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(gauge_load(&policy, &worker), 8);
        drop(rx);
        task.await.unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn scheduler_gauges_publish_each_sample_before_slow_scrapes_finish() {
        async fn serve(
            delay: Duration,
            body: &'static str,
        ) -> (String, tokio::task::JoinHandle<()>) {
            let app = axum::Router::new().route(
                "/metrics",
                get(move || async move {
                    tokio::time::sleep(delay).await;
                    body
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            (
                url,
                tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }),
            )
        }
        let (busy_url, busy_server) = serve(
            Duration::ZERO,
            "vllm:num_requests_running 6\nvllm:num_requests_waiting 0\n",
        )
        .await;
        let (slow_url, slow_server) = serve(Duration::from_millis(1500), VALID).await;
        let registry = Arc::new(WorkerRegistry::new());
        let busy: Arc<dyn Worker> = Arc::new(BasicWorker::new(busy_url, WorkerType::Regular));
        registry.register(busy.clone());
        registry.register(Arc::new(BasicWorker::new(slow_url, WorkerType::Regular)));
        let policy = Arc::new(PowerOfTwoPolicy::new());
        let (tx, rx) = watch::channel(HashMap::new());
        let task = tokio::spawn(monitor(
            registry,
            policy.clone(),
            reqwest::Client::new(),
            Duration::from_secs(60),
            tx,
        ));
        tokio::time::timeout(Duration::from_secs(1), async {
            while gauge_load(&policy, &busy) != 6 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("busy sample must be used before the slow scrape finishes");
        assert!(!rx.has_changed().unwrap(), "the round is still in progress");
        drop(rx);
        task.await.unwrap();
        busy_server.abort();
        slow_server.abort();
    }

    #[tokio::test]
    async fn scheduler_gauges_skip_workers_retired_while_queued_or_in_flight() {
        let hits = Arc::new(std::sync::Mutex::new(HashSet::new()));
        let seen = hits.clone();
        let (release, gate) = watch::channel(false);
        let app = axum::Router::new().route(
            "/{worker}/metrics",
            get(
                move |axum::extract::Path(worker): axum::extract::Path<usize>| {
                    seen.lock().unwrap().insert(worker);
                    let mut gate = gate.clone();
                    async move {
                        gate.wait_for(|open| *open).await.unwrap();
                        VALID
                    }
                },
            ),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        // Two more workers than scrape slots, so two stay queued.
        let workers = (0..SCRAPE_CONCURRENCY + 2)
            .map(|index| -> Arc<dyn Worker> {
                Arc::new(BasicWorker::new(
                    format!("http://{address}/{index}"),
                    WorkerType::Regular,
                ))
            })
            .collect::<Vec<_>>();
        for worker in &workers {
            registry.register(worker.clone());
        }
        let policy = Arc::new(PowerOfTwoPolicy::new());
        let (tx, mut rx) = watch::channel(HashMap::new());
        let task = tokio::spawn(monitor(
            registry.clone(),
            policy.clone(),
            reqwest::Client::new(),
            Duration::from_secs(60),
            tx,
        ));
        tokio::time::timeout(Duration::from_secs(1), async {
            while hits.lock().unwrap().len() < SCRAPE_CONCURRENCY {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("every scrape slot must be in use");

        let started = hits.lock().unwrap().clone();
        let (in_flight, queued): (Vec<_>, Vec<_>) =
            (0..workers.len()).partition(|index| started.contains(index));
        assert_eq!(queued.len(), 2);
        let retired = [in_flight[0], in_flight[1], queued[0], queued[1]];
        for pair in retired.chunks(2) {
            let url = workers[pair[0]].url().to_string();
            registry.register(Arc::new(BasicWorker::new(url, WorkerType::Regular)));
            registry.remove_by_url(workers[pair[1]].url());
        }
        release.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), rx.changed())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(
            *hits.lock().unwrap(),
            started,
            "a retired queued registration must not be scraped"
        );
        let loads = rx.borrow().clone();
        for (index, worker) in workers.iter().enumerate() {
            let is_retired = retired.contains(&index);
            assert_eq!(
                loads.get(worker.url()),
                (!is_retired).then_some(&8),
                "published load for worker {index}"
            );
            // The retired object itself would match a sample published for it.
            assert_eq!(
                gauge_load(&policy, worker),
                if is_retired { 0 } else { 8 },
                "policy sample for worker {index}"
            );
        }
        drop(rx);
        task.await.unwrap();
        server.abort();
    }
}
