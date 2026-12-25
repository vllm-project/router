//! Optional one-token generation checks. Never dispatch through inference routes.

use std::{
    collections::HashMap,
    io,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use futures_util::{stream, StreamExt};
use metrics::{counter, gauge};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::{
    sync::watch,
    task::JoinHandle,
    time::{self, Instant},
};

use super::{
    worker::UNLABELED_WORKER_MODEL_ID, ConnectionMode, Worker, WorkerId, WorkerRegistry, WorkerType,
};
use crate::config::types::HealthCheckConfig;

const CONCURRENCY: usize = 4;
const RESPONSE_LIMIT_BYTES: usize = 64 * 1024;
const UNSUPPORTED_REPROBE_FACTOR: u32 = 8;

#[derive(Clone, Copy)]
struct ProbeConfig {
    timeout: Duration,
    failure_threshold: u32,
    success_threshold: u32,
}

impl From<&HealthCheckConfig> for ProbeConfig {
    fn from(health: &HealthCheckConfig) -> Self {
        Self {
            timeout: Duration::from_secs(health.timeout_secs.max(1)),
            failure_threshold: health.failure_threshold.max(1),
            success_threshold: health.success_threshold.max(1),
        }
    }
}

#[derive(Clone, Debug, Default)]
#[doc(hidden)]
pub struct CanaryState {
    inner: Arc<CanaryInner>,
}

#[derive(Debug, Default)]
struct CanaryInner {
    enabled: AtomicBool,
    generation: AtomicU64,
    blocked: AtomicBool,
    slot: Mutex<CanarySlot>,
}

#[derive(Debug, Default)]
struct CanarySlot {
    endpoint: Option<Arc<Mutex<EndpointTraffic>>>,
    registration: Option<Registration>,
}

/// Survives same-URL replacement while each registration owns its own probes.
#[derive(Debug)]
struct EndpointTraffic {
    users: usize,
    // A short request can start and finish in the same clock tick, leaving
    // both users and idle_since unchanged while invalidating the probe.
    revision: u64,
    idle_since: Instant,
}

#[derive(Debug)]
struct Registration {
    generation: u64,
    cancel: watch::Sender<()>,
    last_probe: Instant,
    probing: bool,
    verified: bool,
    unsupported: bool,
    failures: u32,
    successes: u32,
}

impl CanaryState {
    pub(crate) fn healthy(&self) -> bool {
        !self.inner.blocked.load(Ordering::Acquire)
    }

    /// Serialize combined-health metric updates with canary transitions.
    pub(crate) fn update_passive_health(&self, update: impl FnOnce()) {
        if self.inner.enabled.load(Ordering::Acquire) {
            let _slot = self.inner.slot.lock();
            update();
        } else {
            update();
        }
    }

    fn shares_slot(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn configure(
        &self,
        eligible: bool,
        previous: Option<&Self>,
        retired: Option<Arc<Mutex<EndpointTraffic>>>,
    ) {
        let inherited = previous
            .and_then(|old| old.inner.slot.lock().endpoint.clone())
            .or(retired);
        let mut slot = self.inner.slot.lock();
        if previous.is_some_and(|old| self.shares_slot(old)) {
            self.retire_probe(&mut slot);
        }
        if let Some(inherited) = inherited {
            slot.endpoint = Some(inherited);
        }
        if eligible && slot.registration.is_none() {
            let now = Instant::now();
            slot.endpoint.get_or_insert_with(|| {
                Arc::new(Mutex::new(EndpointTraffic {
                    users: 0,
                    revision: 0,
                    idle_since: now,
                }))
            });
            slot.registration = Some(Registration {
                generation: self.inner.generation.fetch_add(1, Ordering::Relaxed),
                cancel: watch::channel(()).0,
                last_probe: now,
                probing: false,
                verified: false,
                unsupported: false,
                failures: 0,
                successes: 0,
            });
        }
        self.inner
            .enabled
            .store(slot.endpoint.is_some(), Ordering::Release);
    }

    fn retire_probe(&self, slot: &mut CanarySlot) {
        // Closing the registration's channel wakes any in-flight probe.
        slot.registration = None;
        self.inner.blocked.store(false, Ordering::Release);
    }

    pub(crate) fn retire(&self) {
        let mut slot = self.inner.slot.lock();
        self.retire_probe(&mut slot);
        slot.endpoint = None;
        self.inner.enabled.store(false, Ordering::Release);
    }

    fn idle_seconds(&self, now: Instant) -> Option<f64> {
        let slot = self.inner.slot.lock();
        slot.registration.as_ref()?;
        let endpoint = slot.endpoint.as_ref()?.lock();
        Some(if endpoint.users == 0 {
            now.saturating_duration_since(endpoint.idle_since)
                .as_secs_f64()
        } else {
            0.
        })
    }

    fn reserve(&self, now: Instant, interval: Duration) -> Option<Probe> {
        let mut slot = self.inner.slot.lock();
        let CanarySlot {
            endpoint,
            registration,
        } = &mut *slot;
        let state = registration.as_mut()?;
        let traffic = endpoint.as_ref()?.lock();
        let probe_interval = if state.unsupported {
            interval.saturating_mul(UNSUPPORTED_REPROBE_FACTOR)
        } else {
            interval
        };
        if state.probing
            || traffic.users != 0
            || now.saturating_duration_since(traffic.idle_since) < interval
            || now.saturating_duration_since(state.last_probe) < probe_interval
        {
            return None;
        }
        state.probing = true;
        state.last_probe = now;
        Some(Probe {
            state: self.clone(),
            revision: traffic.revision,
            generation: state.generation,
            cancel: state.cancel.subscribe(),
        })
    }

    fn enter(&self) -> Option<UserTraffic> {
        if !self.inner.enabled.load(Ordering::Acquire) {
            return None;
        }
        let slot = self.inner.slot.lock();
        let endpoint = slot.endpoint.as_ref()?;
        let mut traffic = endpoint.lock();
        traffic.users += 1;
        traffic.revision = traffic.revision.wrapping_add(1);
        Some(UserTraffic(endpoint.clone()))
    }
}

pub(crate) struct UserTraffic(Arc<Mutex<EndpointTraffic>>);

impl UserTraffic {
    pub(crate) fn begin(worker: &dyn Worker) -> Option<Self> {
        worker.canary_state()?.enter()
    }

    pub(crate) fn track<S: futures_util::Stream>(
        guard: Option<Self>,
        stream: S,
    ) -> impl futures_util::Stream<Item = S::Item> {
        stream::unfold(
            (Box::pin(stream), guard),
            |(mut stream, guard)| async move { stream.next().await.map(|item| (item, (stream, guard))) },
        )
    }
}

impl Drop for UserTraffic {
    fn drop(&mut self) {
        let mut traffic = self.0.lock();
        traffic.users -= 1;
        if traffic.users == 0 {
            traffic.idle_since = Instant::now();
        }
    }
}

struct Probe {
    state: CanaryState,
    revision: u64,
    generation: u64,
    cancel: watch::Receiver<()>,
}

impl Probe {
    fn apply(&self, worker: &dyn Worker, config: ProbeConfig, result: ResultKind) -> ResultKind {
        let mut slot = self.state.inner.slot.lock();
        let CanarySlot {
            endpoint,
            registration,
        } = &mut *slot;
        let (Some(endpoint), Some(state)) = (endpoint.as_ref(), registration.as_mut()) else {
            return ResultKind::Superseded;
        };
        let traffic = endpoint.lock();
        if state.generation != self.generation
            || traffic.revision != self.revision
            || traffic.users != 0
        {
            return ResultKind::Superseded;
        }
        let was_healthy = self.state.healthy();
        let mut healthy = was_healthy;
        match result {
            ResultKind::Ok => {
                state.verified = true;
                state.unsupported = false;
                state.failures = 0;
                state.successes = state.successes.saturating_add(1);
                if state.successes >= config.success_threshold {
                    healthy = true;
                }
            }
            ResultKind::Unsupported if !state.verified => {
                // Recheck slowly: a model server may not have exposed the
                // endpoint yet, even if its passive health check succeeds.
                state.unsupported = true;
            }
            ResultKind::Superseded => {}
            _ if state.verified => {
                state.successes = 0;
                state.failures = state.failures.saturating_add(1);
                if state.failures >= config.failure_threshold {
                    healthy = false;
                }
            }
            _ => {}
        }
        if healthy != was_healthy {
            self.state.inner.blocked.store(!healthy, Ordering::Release);
            super::worker::publish_worker_health(worker);
            tracing::info!(
                worker = worker.url(),
                healthy,
                "Worker generation health changed"
            );
        }
        result
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        if let Some(state) = self
            .state
            .inner
            .slot
            .lock()
            .registration
            .as_mut()
            .filter(|state| state.generation == self.generation)
        {
            state.probing = false;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultKind {
    Ok,
    Failed,
    Timeout,
    Unsupported,
    Superseded,
}

impl ResultKind {
    fn record(self) {
        let result = match self {
            Self::Ok => "ok",
            Self::Failed => "failed",
            Self::Timeout => "timeout",
            Self::Unsupported => "unsupported",
            Self::Superseded => "superseded",
        };
        counter!("vllm_router_worker_canary_total", "result" => result).increment(1);
    }

    fn transport(error: &reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else {
            Self::Failed
        }
    }
}

/// A URL can be re-added before a response from its removed worker drains.
/// Carry only a weak reference to that endpoint's traffic, never the worker,
/// credentials or probe verdict. The entry expires when existing owners drop it.
#[derive(Debug, Default)]
pub(crate) struct RetiredTraffic(HashMap<String, Weak<Mutex<EndpointTraffic>>>);

impl RetiredTraffic {
    pub(crate) fn enable(&mut self, worker: &dyn Worker, previous: Option<&dyn Worker>) {
        // Dedicated P/D roles are not evidence of independent generation support.
        let eligible = worker.worker_type() == WorkerType::Regular
            && worker.connection_mode() == ConnectionMode::Http
            && (worker.dp_rank().is_some() || worker.dp_size().unwrap_or(1) <= 1);
        if let Some(state) = worker.canary_state() {
            let retired = self
                .0
                .remove(worker.url())
                .and_then(|entry| entry.upgrade());
            state.configure(eligible, previous.and_then(Worker::canary_state), retired);
        }
    }

    pub(crate) fn retire(&mut self, worker: &dyn Worker) {
        self.prune();
        if let Some(state) = worker.canary_state() {
            let mut slot = state.inner.slot.lock();
            state.retire_probe(&mut slot);
            if let Some(endpoint) = &slot.endpoint {
                self.0
                    .insert(worker.url().to_owned(), Arc::downgrade(endpoint));
            }
        }
    }

    pub(crate) fn prune(&mut self) {
        self.0.retain(|_, endpoint| endpoint.strong_count() != 0);
    }
}

pub(crate) fn retire_replaced(previous: &dyn Worker, current: &dyn Worker) {
    if let Some(old) = previous.canary_state() {
        if !current
            .canary_state()
            .is_some_and(|new| old.shares_slot(new))
        {
            // A request may have selected this object just before replacement.
            // It must still enter the shared traffic gate if dispatched later.
            old.retire_probe(&mut old.inner.slot.lock());
        }
    }
}

async fn generate(client: &reqwest::Client, worker: &dyn Worker, timeout: Duration) -> ResultKind {
    let mut payload = json!({
        "prompt": "hi",
        "max_tokens": 1,
        "temperature": 0,
        "stream": false
    });
    if worker.model_id() != UNLABELED_WORKER_MODEL_ID {
        payload["model"] = json!(worker.model_id());
    }
    let mut request = client
        .post(worker.endpoint_url("/v1/completions"))
        .timeout(timeout)
        .json(&payload);
    if let Some(rank) = worker.dp_rank() {
        request = request.header("X-data-parallel-rank", rank.to_string());
    }
    let response = match worker.authorize_http_probe(request).send().await {
        Ok(response) => response,
        Err(error) => return ResultKind::transport(&error),
    };
    match response.status().as_u16() {
        404 | 405 | 501 => return ResultKind::Unsupported,
        408 | 504 => return ResultKind::Timeout,
        200..=299 => {}
        _ => return ResultKind::Failed,
    }
    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) if bytes.len() <= RESPONSE_LIMIT_BYTES - body.len() => {
                body.extend_from_slice(&bytes)
            }
            Ok(_) => return ResultKind::Failed,
            Err(error) => return ResultKind::transport(&error),
        }
    }
    let Ok(value) = serde_json::from_slice::<Value>(&body) else {
        return ResultKind::Failed;
    };
    let Some([choice]) = value["choices"].as_array().map(Vec::as_slice) else {
        return ResultKind::Failed;
    };
    // An empty EOS reply still needs evidence of one generated token.
    if value["error"].is_null()
        && value["usage"]["completion_tokens"].as_u64() == Some(1)
        && matches!(choice["finish_reason"].as_str(), Some("length" | "stop"))
        && choice["text"].is_string()
    {
        ResultKind::Ok
    } else {
        ResultKind::Failed
    }
}

pub(crate) struct WorkerCanary {
    // Dropping the only sender requests shutdown even if nobody awaits it.
    stop: watch::Sender<()>,
    task: JoinHandle<()>,
}

impl WorkerCanary {
    pub(crate) fn validate_interval(interval: Duration) -> io::Result<()> {
        Instant::now()
            .checked_add(interval)
            .map(|_| ())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "--worker-canary-interval-secs is too large for the monotonic clock",
                )
            })
    }

    pub(crate) fn start(
        registry: Arc<WorkerRegistry>,
        interval: Duration,
        health: &HealthCheckConfig,
    ) -> io::Result<Option<Self>> {
        if interval.is_zero() {
            return Ok(None);
        }
        Self::validate_interval(interval)?;
        let config = ProbeConfig::from(health);
        // Generation evidence must come from the registered endpoint, not
        // another URL reached through the shared Router client's redirects.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            // Idle probes should not reuse a connection the engine may
            // already have closed since the last sweep.
            .pool_max_idle_per_host(0)
            .connect_timeout(config.timeout)
            .tcp_nodelay(true)
            .build()
            .map_err(io::Error::other)?;
        if !registry.enable_canary() {
            return Ok(None);
        }
        let (stop, stopped) = watch::channel(());
        let task = tokio::spawn(async move {
            let metric = gauge!("vllm_router_worker_idle_seconds");
            run_sweeps(&registry, &client, interval, config, &metric, stopped).await;
            registry.disable_canary();
            metric.set(0.);
        });
        Ok(Some(Self { stop, task }))
    }

    pub(crate) async fn shutdown(self) {
        drop(self.stop);
        let _ = self.task.await;
    }
}

async fn run_sweeps(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    interval: Duration,
    config: ProbeConfig,
    metric: &metrics::Gauge,
    mut stopped: watch::Receiver<()>,
) {
    loop {
        // Anchor the delay to the end of the last sweep. Workers that waited
        // for a concurrency slot still get a full interval before the next
        // sweep, rather than skipping a phase-aligned tick.
        tokio::select! {
            biased;
            _ = stopped.changed() => break,
            _ = time::sleep(interval) => {}
        }
        tokio::select! {
            biased;
            _ = stopped.changed() => break,
            _ = sweep(registry, client, interval, config, metric) => {}
        }
    }
}

async fn sweep(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    interval: Duration,
    config: ProbeConfig,
    metric: &metrics::Gauge,
) {
    registry.prune_retired_canary_traffic();
    let workers = registry.get_all_with_ids();
    let now = Instant::now();
    let oldest = workers
        .iter()
        .filter_map(|(_, worker)| worker.canary_state()?.idle_seconds(now))
        .fold(0., f64::max);
    metric.set(oldest);
    stream::iter(workers)
        .for_each_concurrent(CONCURRENCY, |(id, worker)| async move {
            run_one(registry, client, &id, &worker, interval, config).await;
        })
        .await;
}

async fn run_one(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
    interval: Duration,
    config: ProbeConfig,
) {
    let Some(mut probe) = worker
        .canary_state()
        .and_then(|state| state.reserve(Instant::now(), interval))
    else {
        return;
    };
    if registry.with_registered_worker(id, worker, || {}).is_none() {
        return;
    }
    let result = tokio::select! {
        biased;
        _ = probe.cancel.changed() => return,
        result = generate(client, worker.as_ref(), config.timeout) => result,
    };
    registry.with_registered_worker(id, worker, || {
        let was_healthy = worker.is_healthy();
        let result = probe.apply(worker.as_ref(), config, result);
        if worker.is_healthy() != was_healthy {
            registry.notify_worker_state_change();
        }
        result.record();
    });
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, DPAwareWorker, HealthConfig};
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        response::{IntoResponse, Response},
        routing::{get, post},
        Json, Router,
    };
    use tokio::{
        net::TcpListener,
        sync::{mpsc, oneshot},
    };

    struct Call {
        headers: HeaderMap,
        body: Value,
        reply: oneshot::Sender<Response>,
    }

    struct Mock {
        calls: mpsc::Receiver<Call>,
        url: String,
        task: JoinHandle<()>,
    }

    impl Mock {
        async fn start() -> Self {
            let (send, calls) = mpsc::channel(16);
            let completion = post(
                |State(send): State<mpsc::Sender<Call>>,
                 headers: HeaderMap,
                 Json(body): Json<Value>| async move {
                    let (reply, response) = oneshot::channel();
                    send.send(Call {
                        headers,
                        body,
                        reply,
                    })
                    .await
                    .unwrap();
                    response
                        .await
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                },
            );
            let app = Router::new()
                .route("/health", get(|| async { StatusCode::OK }))
                .route("/v1/completions", completion.clone())
                .route("/custom-generation", completion)
                .with_state(send);
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            Self { calls, url, task }
        }

        fn regular(&self) -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(self.url.clone(), WorkerType::Regular))
        }
    }

    impl Drop for Mock {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn test_config(timeout_secs: u64) -> HealthCheckConfig {
        HealthCheckConfig {
            timeout_secs,
            failure_threshold: 2,
            success_threshold: 2,
            ..Default::default()
        }
    }

    fn served_one_token() -> Response {
        Json(json!({
            "choices": [{"text":" x","finish_reason":"length"}],
            "usage": {"completion_tokens":1}
        }))
        .into_response()
    }

    async fn probe_and_reply(
        registry: &WorkerRegistry,
        client: &reqwest::Client,
        id: &WorkerId,
        worker: &Arc<dyn Worker>,
        mock: &mut Mock,
        response: Response,
    ) {
        tokio::join!(
            run_one(
                registry,
                client,
                id,
                worker,
                Duration::ZERO,
                ProbeConfig::from(&test_config(5)),
            ),
            async {
                let call = mock.calls.recv().await.unwrap();
                call.reply.send(response).unwrap();
            }
        );
    }

    #[tokio::test]
    async fn unsupported_unverified_worker_is_rechecked_and_resumes_normal_cadence() {
        time::timeout(Duration::from_secs(10), async {
            let mut mock = Mock::start().await;
            let registry = WorkerRegistry::new();
            let worker = mock.regular();
            let id = registry.register(worker.clone());
            assert!(registry.enable_canary());
            let client = reqwest::Client::new();
            probe_and_reply(
                &registry,
                &client,
                &id,
                &worker,
                &mut mock,
                StatusCode::NOT_FOUND.into_response(),
            )
            .await;
            let state = worker.canary_state().unwrap();
            let last = {
                let slot = state.inner.slot.lock();
                let registration = slot.registration.as_ref().unwrap();
                assert!(registration.unsupported);
                assert!(!registration.verified);
                registration.last_probe
            };
            assert!(worker.is_healthy());
            let interval = Duration::from_millis(100);
            assert!(state.reserve(last + interval, interval).is_none());
            let retry = last + interval.saturating_mul(UNSUPPORTED_REPROBE_FACTOR);
            assert!(state
                .reserve(retry - Duration::from_millis(1), interval)
                .is_none());
            time::sleep_until(retry).await;
            tokio::join!(
                run_one(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    interval,
                    ProbeConfig::from(&test_config(3))
                ),
                async {
                    let call = mock.calls.recv().await.unwrap();
                    call.reply.send(served_one_token()).unwrap();
                }
            );
            let last = {
                let slot = state.inner.slot.lock();
                let registration = slot.registration.as_ref().unwrap();
                assert!(!registration.unsupported);
                assert!(registration.verified);
                registration.last_probe
            };
            assert!(state.reserve(last + interval, interval).is_some());
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn probe_accepts_exactly_the_response_limit() {
        let mut mock = Mock::start().await;
        let worker = mock.regular();
        let client = reqwest::Client::new();
        let body = axum::body::to_bytes(served_one_token().into_body(), RESPONSE_LIMIT_BYTES)
            .await
            .unwrap();
        for (extra, expected) in [(0, ResultKind::Ok), (1, ResultKind::Failed)] {
            let mut padded = body.to_vec();
            padded.resize(RESPONSE_LIMIT_BYTES + extra, b' ');
            let (result, ()) = tokio::join!(
                generate(&client, worker.as_ref(), Duration::from_secs(3)),
                async {
                    let call = time::timeout(Duration::from_secs(3), mock.calls.recv())
                        .await
                        .unwrap()
                        .unwrap();
                    call.reply.send(padded.into_response()).unwrap();
                }
            );
            assert_eq!(result, expected);
        }
    }

    #[tokio::test]
    async fn validates_generation_evidence_and_requires_separate_recovery() {
        tokio::time::timeout(Duration::from_secs(15), async {
            let mut mock = Mock::start().await;
            let registry = Arc::new(WorkerRegistry::new());
            let worker = mock.regular();
            let id = registry.register(worker.clone());
            let client = reqwest::Client::new();

            assert!(
                WorkerCanary::start(registry.clone(), Duration::ZERO, &test_config(1),)
                    .unwrap()
                    .is_none()
            );
            run_one(
                &registry,
                &client,
                &id,
                &worker,
                Duration::ZERO,
                ProbeConfig::from(&test_config(1)),
            )
            .await;
            assert!(mock.calls.try_recv().is_err());

            assert!(registry.enable_canary());
            let revision = registry.revision();
            for _ in 0..3 {
                probe_and_reply(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    &mut mock,
                    Json(json!({"choices":[]})).into_response(),
                )
                .await;
                assert!(
                    worker.is_healthy(),
                    "an unverified 2xx has no generation evidence"
                );
            }
            probe_and_reply(
                &registry,
                &client,
                &id,
                &worker,
                &mut mock,
                served_one_token(),
            )
            .await;
            for attempt in 0..2 {
                probe_and_reply(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    &mut mock,
                    StatusCode::INTERNAL_SERVER_ERROR.into_response(),
                )
                .await;
                worker.check_health_async().await.unwrap();
                assert_eq!(worker.is_healthy(), attempt == 0);
            }
            assert_ne!(registry.revision(), revision);
            // More passive successes, including its recovery threshold, do not
            // recover the generation health gate.
            for _ in 0..3 {
                worker.check_health_async().await.unwrap();
                assert!(!worker.is_healthy());
            }
            // None of these responses can count toward recovery.
            for bad in [
                json!({"choices":[{"text":"","finish_reason":"abort"}],"usage":{"completion_tokens":1}}),
                json!({"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":0}}),
                json!({"choices":[{"token_ids":[42],"finish_reason":"length"}],"usage":{"completion_tokens":1}}),
            ] {
                probe_and_reply(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    &mut mock,
                    Json(bad).into_response(),
                )
                .await;
                assert!(!worker.canary_state().unwrap().healthy());
            }
            // Generation may recover first; it cannot clear passive health.
            worker.set_healthy(false);
            for (attempt, reply) in [
                Json(json!({
                    "choices": [{"text": "", "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}
                }))
                .into_response(),
                served_one_token(),
            ]
            .into_iter()
            .enumerate()
            {
                probe_and_reply(&registry, &client, &id, &worker, &mut mock, reply).await;
                assert_eq!(worker.canary_state().unwrap().healthy(), attempt == 1);
                assert!(!worker.is_healthy());
            }
            worker.check_health_async().await.unwrap();
            assert!(worker.is_healthy());
            assert_eq!(worker.load(), 0);
            assert_eq!(worker.processed_requests(), 0);
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn user_traffic_and_removal_fence_in_flight_probes() {
        tokio::time::timeout(Duration::from_secs(15), async {
            let mut mock = Mock::start().await;
            let registry = Arc::new(WorkerRegistry::new());
            assert!(registry.enable_canary());
            let worker = mock.regular();
            let id = registry.register(worker.clone());
            let client = reqwest::Client::new();
            probe_and_reply(
                &registry,
                &client,
                &id,
                &worker,
                &mut mock,
                served_one_token(),
            )
            .await;
            probe_and_reply(
                &registry,
                &client,
                &id,
                &worker,
                &mut mock,
                StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            )
            .await;

            let traffic = UserTraffic::begin(worker.as_ref()).unwrap();
            run_one(
                &registry,
                &client,
                &id,
                &worker,
                Duration::ZERO,
                ProbeConfig::from(&test_config(5)),
            )
            .await;
            assert!(mock.calls.try_recv().is_err());
            drop(traffic);

            let probe = |registry: Arc<WorkerRegistry>, id: WorkerId, worker: Arc<dyn Worker>| {
                let client = client.clone();
                tokio::spawn(async move {
                    run_one(
                        &registry,
                        &client,
                        &id,
                        &worker,
                        Duration::ZERO,
                        ProbeConfig::from(&test_config(10)),
                    )
                    .await;
                })
            };
            let running = probe(registry.clone(), id.clone(), worker.clone());
            let call = mock.calls.recv().await.unwrap();
            run_one(
                &registry,
                &client,
                &id,
                &worker,
                Duration::ZERO,
                ProbeConfig::from(&test_config(5)),
            )
            .await;
            assert!(mock.calls.try_recv().is_err());
            // Also reject a stale result if a whole request starts and finishes
            // during the probe, leaving the worker idle again.
            drop(UserTraffic::begin(worker.as_ref()).unwrap());
            call.reply
                .send(StatusCode::INTERNAL_SERVER_ERROR.into_response())
                .unwrap();
            running.await.unwrap();
            assert!(worker.is_healthy());

            let running = probe(registry.clone(), id.clone(), worker.clone());
            let _pending_reply = mock.calls.recv().await.unwrap();
            registry.remove(&id).unwrap();
            running.await.unwrap();
            assert!(worker
                .canary_state()
                .unwrap()
                .idle_seconds(Instant::now())
                .is_none());
            assert!(worker.is_healthy());

            let second = mock.regular();
            let id = registry.register(second.clone());
            probe_and_reply(
                &registry,
                &client,
                &id,
                &second,
                &mut mock,
                StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            )
            .await;
            assert!(second.is_healthy());
        })
        .await
        .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn traffic_within_one_clock_tick_supersedes_a_probe() {
        let registry = WorkerRegistry::new();
        assert!(registry.enable_canary());
        let worker = Arc::new(BasicWorker::new(
            "http://127.0.0.1:1".into(),
            WorkerType::Regular,
        ));
        registry.register(worker.clone());
        let state = worker.canary_state().unwrap();
        let probe = state.reserve(Instant::now(), Duration::ZERO).unwrap();
        drop(UserTraffic::begin(worker.as_ref()).unwrap());
        assert_eq!(
            probe.apply(
                worker.as_ref(),
                ProbeConfig::from(&test_config(1)),
                ResultKind::Failed
            ),
            ResultKind::Superseded
        );
    }

    #[test]
    fn canary_health_uses_the_registered_slot() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let registry = WorkerRegistry::new();
        assert!(registry.enable_canary());
        let worker = Arc::new(BasicWorker::new(
            "http://canary".into(),
            WorkerType::Regular,
        ));
        registry.register(worker.clone());
        let config = ProbeConfig::from(&test_config(5));
        let state = worker.canary_state().unwrap();
        let apply = |result| {
            state
                .reserve(Instant::now(), Duration::ZERO)
                .unwrap()
                .apply(worker.as_ref(), config, result)
        };
        // Failures only affect health once the endpoint has answered a probe.
        assert_eq!(apply(ResultKind::Ok), ResultKind::Ok);
        for _ in 0..config.failure_threshold {
            assert_eq!(apply(ResultKind::Failed), ResultKind::Failed);
        }
        assert!(!worker.is_healthy());
        assert!(handle
            .render()
            .contains(r#"vllm_router_worker_health{worker="0"} 0"#));
        registry.disable_canary();
        let metrics = handle.render();
        assert!(metrics.contains(r#"vllm_router_worker_health{worker="0"} 1"#));
        assert!(!metrics.contains(worker.url()), "{metrics}");
    }

    #[test]
    fn same_url_replacement_and_removal_retire_the_correct_probe() {
        let registry = WorkerRegistry::new();
        assert!(registry.enable_canary());
        let worker = || -> Arc<dyn Worker> {
            Arc::new(BasicWorker::new(
                "http://127.0.0.1:1".into(),
                WorkerType::Regular,
            ))
        };
        let reserve = |worker: &dyn Worker| {
            worker
                .canary_state()
                .unwrap()
                .reserve(Instant::now(), Duration::ZERO)
                .unwrap()
        };

        let old = worker();
        let id = registry.register(old.clone());
        let old_probe = reserve(old.as_ref());
        let current = worker();
        assert_eq!(registry.register(current.clone()), id);
        assert!(old_probe.cancel.has_changed().is_err());
        assert!(registry.with_registered_worker(&id, &old, || ()).is_none());

        let current_probe = reserve(current.as_ref());
        assert_eq!(registry.register(current.clone()), id);
        assert!(current_probe.cancel.has_changed().is_ok());
        assert!(Arc::ptr_eq(
            &registry.remove_by_url(current.url()).unwrap(),
            &current
        ));
        assert!(current_probe.cancel.has_changed().is_err());
    }

    fn igw_manager(
        config: crate::config::RouterConfig,
        client: &reqwest::Client,
    ) -> (
        Arc<crate::server::AppContext>,
        Arc<crate::routers::router_manager::RouterManager>,
    ) {
        use crate::{routers::router_manager::RouterManager, server::AppContext};
        let context = Arc::new(AppContext::new(config, client.clone(), 32, None, vec![]).unwrap());
        let manager = Arc::new(RouterManager::new(
            context.router_config.clone(),
            client.clone(),
            context.worker_registry.clone(),
            context.policy_registry.clone(),
        ));
        (context, manager)
    }

    fn dynamic_worker(
        url: &str,
        model: &str,
    ) -> crate::protocols::worker_spec::WorkerConfigRequest {
        serde_json::from_value(json!({"url":url,"model_id":model,"worker_type":"regular"})).unwrap()
    }

    struct RouterFixture {
        base: String,
        task: JoinHandle<()>,
        registry: Arc<WorkerRegistry>,
        client: reqwest::Client,
    }

    impl RouterFixture {
        async fn start(url: &str, api_key: Option<&str>) -> Self {
            use crate::{
                config::{PolicyConfig, RouterConfig, RoutingMode},
                routers::RouterFactory,
                server::{build_app, AppState},
            };
            let client = reqwest::Client::new();
            let (context, manager) = igw_manager(
                RouterConfig {
                    mode: RoutingMode::Regular {
                        worker_urls: vec![url.to_owned()],
                    },
                    api_key: api_key.map(str::to_owned),
                    policy: PolicyConfig::RoundRobin,
                    ..Default::default()
                },
                &client,
            );
            // The regular Router binds its configured worker credential.
            // API registrations share its registry and do not inherit that key.
            let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
            let registry = context.worker_registry.clone();
            let app = build_app(
                Arc::new(AppState {
                    router,
                    context,
                    concurrency_queue_tx: None,
                    router_manager: Some(manager),
                }),
                1024 * 1024,
                vec![],
                vec![],
                true,
            );
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            Self {
                base,
                task,
                registry,
                client,
            }
        }
    }

    impl Drop for RouterFixture {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[tokio::test]
    async fn router_canary_respects_configured_and_unbound_registrations() {
        time::timeout(Duration::from_secs(10), async {
            let mut configured = Mock::start().await;
            let mut unbound = Mock::start().await;
            let router =
                RouterFixture::start(&configured.url, Some("configured-worker-test-key")).await;
            let canary = WorkerCanary::start(
                router.registry.clone(),
                Duration::from_millis(50),
                &test_config(3),
            )
            .unwrap()
            .unwrap();
            router
                .client
                .post(format!("{}/workers", router.base))
                .json(&dynamic_worker(&unbound.url, "unbound"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            let check = |call: Call, expected: Option<&str>| {
                assert_eq!(
                    call.headers
                        .get("authorization")
                        .map(|v| v.to_str().unwrap()),
                    expected
                );
                call.reply.send(served_one_token()).unwrap();
            };
            tokio::join!(
                async {
                    check(
                        configured.calls.recv().await.unwrap(),
                        Some("Bearer configured-worker-test-key"),
                    )
                },
                async { check(unbound.calls.recv().await.unwrap(), None) }
            );
            canary.shutdown().await;
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn igw_registrations_keep_passive_defaults_and_exclude_unpinned_dp() {
        use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
        let health_check = HealthCheckConfig {
            timeout_secs: 17,
            check_interval_secs: 19,
            endpoint: "/custom-health".to_owned(),
            failure_threshold: 5,
            success_threshold: 4,
        };
        let client = reqwest::Client::new();
        for dp_size in [1, 2] {
            let (context, manager) = igw_manager(
                RouterConfig {
                    mode: RoutingMode::Regular {
                        worker_urls: vec![],
                    },
                    enable_igw: true,
                    policy: PolicyConfig::RoundRobin,
                    intra_node_data_parallel_size: dp_size,
                    health_check: health_check.clone(),
                    ..Default::default()
                },
                &client,
            );
            let registry = &context.worker_registry;
            assert!(registry.enable_canary());
            let url = "http://127.0.0.1:1";
            manager
                .add_worker(dynamic_worker(url, "model"))
                .await
                .unwrap();
            let worker = registry.get_by_url(url).unwrap();
            let health = &worker.metadata().health_config;
            let defaults = HealthConfig::default();
            assert_eq!(health.timeout_secs, defaults.timeout_secs);
            assert_eq!(health.check_interval_secs, defaults.check_interval_secs);
            assert_eq!(health.endpoint, defaults.endpoint);
            assert_eq!(health.failure_threshold, defaults.failure_threshold);
            assert_eq!(health.success_threshold, defaults.success_threshold);
            assert_eq!(worker.dp_rank(), None);
            assert_eq!(worker.dp_size(), (dp_size > 1).then_some(dp_size));
            let state = worker.canary_state().unwrap();
            let reserve = || state.reserve(Instant::now(), Duration::ZERO);
            if dp_size > 1 {
                assert!(reserve().is_none());
                continue;
            }
            // Canary decisions still obey the Router's thresholds, not the
            // passive defaults used by this registration.
            let config = ProbeConfig::from(&health_check);
            let apply = |result| reserve().unwrap().apply(worker.as_ref(), config, result);
            assert_eq!(apply(ResultKind::Ok), ResultKind::Ok);
            for n in 1..=health_check.failure_threshold {
                assert_eq!(apply(ResultKind::Failed), ResultKind::Failed);
                assert_eq!(worker.is_healthy(), n < health_check.failure_threshold);
            }
            for n in 1..=health_check.success_threshold {
                assert_eq!(apply(ResultKind::Ok), ResultKind::Ok);
                assert_eq!(worker.is_healthy(), n == health_check.success_threshold);
            }
        }
    }

    #[test]
    fn replacement_and_readd_share_traffic_until_old_guard_drains() {
        for remove_first in [false, true] {
            let registry = WorkerRegistry::new();
            assert!(registry.enable_canary());
            let url = "http://127.0.0.1:1";
            let worker = || Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular));
            let old = worker();
            let id = registry.register(old.clone());
            let traffic = UserTraffic::begin(old.as_ref()).unwrap();
            if remove_first {
                registry.remove_by_url(url).unwrap();
            }
            drop(old);
            let current = worker();
            assert_eq!(id != registry.register(current.clone()), remove_first);
            let state = current.canary_state().unwrap();
            assert!(state.reserve(Instant::now(), Duration::ZERO).is_none());
            drop(traffic);
            assert!(state.reserve(Instant::now(), Duration::ZERO).is_some());
        }
    }

    #[tokio::test]
    async fn live_router_stream_holds_idle_gate_through_delete_and_readd() {
        for path in ["/v1/completions", "/custom-generation"] {
            check_live_router_idle_gate(path).await;
        }
    }

    async fn check_live_router_idle_gate(path: &str) {
        use axum::body::{Body, Bytes};
        time::timeout(Duration::from_secs(10), async {
            let mut mock = Mock::start().await;
            let router = RouterFixture::start(&mock.url, None).await;
            let registry = &router.registry;
            assert!(registry.enable_canary());
            let request = router
                .client
                .post(format!("{}{path}", router.base))
                .json(&json!({"prompt":"user","max_tokens":8,"stream":true}));
            let user = tokio::spawn(request.send());
            let call = mock.calls.recv().await.unwrap();
            assert_eq!(call.body["max_tokens"], 8);
            let first = stream::once(async {
                Ok::<_, io::Error>(Bytes::from_static(
                    b"data: {\"choices\":[{\"text\":\"x\"}]}\n\n",
                ))
            });
            call.reply
                .send(
                    (
                        [("content-type", "text/event-stream")],
                        Body::from_stream(first.chain(stream::pending())),
                    )
                        .into_response(),
                )
                .unwrap();
            let mut user = user.await.unwrap().unwrap().error_for_status().unwrap();
            assert!(user.chunk().await.unwrap().is_some());
            let worker_path =
                url::form_urlencoded::byte_serialize(mock.url.as_bytes()).collect::<String>();
            router
                .client
                .delete(format!("{}/workers/{worker_path}", router.base))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            assert!(registry.get_all().is_empty());
            router
                .client
                .post(format!("{}/workers", router.base))
                .json(&dynamic_worker(&mock.url, "unknown"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            let (id, worker) = registry.get_all_with_ids().pop().unwrap();
            let state = worker.canary_state().unwrap();
            run_one(
                registry,
                &router.client,
                &id,
                &worker,
                Duration::ZERO,
                ProbeConfig::from(&test_config(1)),
            )
            .await;
            assert!(mock.calls.try_recv().is_err());
            assert_eq!(state.idle_seconds(Instant::now()), Some(0.));
            drop(user);
            loop {
                let busy = state
                    .inner
                    .slot
                    .lock()
                    .endpoint
                    .as_ref()
                    .unwrap()
                    .lock()
                    .users
                    != 0;
                if !busy {
                    break;
                }
                tokio::task::yield_now().await;
            }
            probe_and_reply(
                registry,
                &router.client,
                &id,
                &worker,
                &mut mock,
                served_one_token(),
            )
            .await;
        })
        .await
        .unwrap_or_else(|_| panic!("{path} did not release the canary idle gate"));
    }

    #[tokio::test]
    async fn shutdown_cancels_an_in_flight_probe() {
        let mut mock = Mock::start().await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker = mock.regular();
        registry.register(worker.clone());
        let canary = WorkerCanary::start(registry, Duration::from_millis(25), &test_config(10))
            .unwrap()
            .unwrap();
        let _pending = time::timeout(Duration::from_secs(2), mock.calls.recv())
            .await
            .unwrap()
            .unwrap();
        time::timeout(Duration::from_secs(2), canary.shutdown())
            .await
            .unwrap();
        assert!(worker
            .canary_state()
            .unwrap()
            .idle_seconds(Instant::now())
            .is_none());
        assert!(worker.is_healthy());
    }

    #[tokio::test]
    async fn consecutive_sweeps_reach_the_worker_waiting_for_a_slot() {
        struct SweepSignal(mpsc::UnboundedSender<()>);
        impl metrics::GaugeFn for SweepSignal {
            fn increment(&self, _: f64) {}
            fn decrement(&self, _: f64) {}
            fn set(&self, _: f64) {
                let _ = self.0.send(());
            }
        }
        time::timeout(Duration::from_secs(10), async {
            let registry = Arc::new(WorkerRegistry::new());
            let mut mocks = Vec::new();
            let mut workers = Vec::new();
            for _ in 0..=CONCURRENCY {
                let mock = Mock::start().await;
                let worker = mock.regular();
                registry.register(worker.clone());
                workers.push(worker);
                mocks.push(mock);
            }
            assert!(registry.enable_canary());
            let client = reqwest::Client::new();
            let (signal, mut sweeps) = mpsc::unbounded_channel();
            let metric = metrics::Gauge::from_arc(Arc::new(SweepSignal(signal)));
            let (stop, stopped) = watch::channel(());
            let interval = Duration::from_millis(80);
            let task = tokio::spawn({
                let registry = registry.clone();
                let client = client.clone();
                async move {
                    run_sweeps(
                        &registry,
                        &client,
                        interval,
                        ProbeConfig::from(&test_config(2)),
                        &metric,
                        stopped,
                    )
                    .await
                }
            });
            for round in 0..2 {
                sweeps.recv().await.unwrap();
                let mut receivers = mocks
                    .iter_mut()
                    .map(|mock| Box::pin(mock.calls.recv()))
                    .collect::<Vec<_>>();
                let mut held = Vec::new();
                for n in 0..=CONCURRENCY {
                    let (call, _, remaining) = tokio::select! {
                        biased;
                        _ = sweeps.recv() => panic!("round {round} skipped worker {n}"),
                        call = futures_util::future::select_all(receivers) => call,
                    };
                    receivers = remaining;
                    held.push(call.unwrap());
                    if n + 1 == CONCURRENCY {
                        let probing = workers
                            .iter()
                            .filter(|w| {
                                w.canary_state()
                                    .unwrap()
                                    .inner
                                    .slot
                                    .lock()
                                    .registration
                                    .as_ref()
                                    .unwrap()
                                    .probing
                            })
                            .count();
                        assert_eq!(probing, CONCURRENCY);
                        if round == 0 {
                            // The last worker reserves late relative to the sweep.
                            time::sleep(interval / 2).await;
                        }
                        held.pop().unwrap().reply.send(served_one_token()).unwrap();
                    }
                }
                for call in held {
                    call.reply.send(served_one_token()).unwrap();
                }
            }
            drop(stop);
            task.await.unwrap();

            let (result, _held_response) = tokio::join!(
                generate(&client, workers[0].as_ref(), Duration::from_secs(1)),
                async { mocks[0].calls.recv().await.unwrap() }
            );
            assert_eq!(result, ResultKind::Timeout);
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn only_regular_http_roles_are_eligible_and_dp_is_pinned() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut mock = Mock::start().await;
            let registry = Arc::new(WorkerRegistry::new());
            assert!(registry.enable_canary());
            let client = reqwest::Client::new();
            for (url, role) in [
                (
                    mock.url.clone(),
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ),
                (mock.url.clone(), WorkerType::Decode),
                ("grpc://127.0.0.1:12345".into(), WorkerType::Regular),
            ] {
                let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, role));
                let id = registry.register(worker.clone());
                assert!(UserTraffic::begin(worker.as_ref()).is_none());
                run_one(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    Duration::ZERO,
                    ProbeConfig::from(&test_config(1)),
                )
                .await;
                assert!(mock.calls.try_recv().is_err());
            }
            let worker: Arc<dyn Worker> = Arc::new(
                DPAwareWorker::new(mock.url.clone(), 1, 2, WorkerType::Regular)
                    .with_worker_api_key(Some(Arc::from("rank-test-key"))),
            );
            let id = registry.register(worker.clone());
            tokio::join!(
                run_one(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    Duration::ZERO,
                    ProbeConfig::from(&test_config(5)),
                ),
                async {
                    let call = mock.calls.recv().await.unwrap();
                    assert_eq!(call.headers.get("x-data-parallel-rank").unwrap(), "1");
                    assert_eq!(call.headers["authorization"], "Bearer rank-test-key");
                    call.reply.send(served_one_token()).unwrap();
                }
            );
        })
        .await
        .unwrap();
    }
}
