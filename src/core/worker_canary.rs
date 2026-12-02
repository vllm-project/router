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
    task::JoinHandle,
    time::{self, Instant},
};
use tokio_util::sync::CancellationToken;

use super::{
    worker::UNLABELED_WORKER_MODEL_ID, ConnectionMode, Worker, WorkerId, WorkerRegistry, WorkerType,
};
use crate::metrics::RouterMetrics;

const CONCURRENCY: usize = 4;
const RESPONSE_LIMIT_BYTES: usize = 64 * 1024;
const UNSUPPORTED_REPROBE_FACTOR: u32 = 8;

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
    revision: u64,
    idle_since: Instant,
}

#[derive(Debug)]
struct Registration {
    generation: u64,
    cancel: CancellationToken,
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
                cancel: CancellationToken::new(),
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
        if let Some(registration) = slot.registration.take() {
            registration.cancel.cancel();
        }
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
            cancel: state.cancel.clone(),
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
    cancel: CancellationToken,
}

impl Probe {
    fn apply(&self, worker: &dyn Worker, result: ResultKind) -> ResultKind {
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
        let health = &worker.metadata().health_config;
        let was_healthy = self.state.healthy();
        let mut healthy = was_healthy;
        match result {
            ResultKind::Ok => {
                state.verified = true;
                state.unsupported = false;
                state.failures = 0;
                state.successes = state.successes.saturating_add(1);
                if state.successes >= health.success_threshold.max(1) {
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
                if state.failures >= health.failure_threshold.max(1) {
                    healthy = false;
                }
            }
            _ => {}
        }
        if healthy != was_healthy {
            self.state.inner.blocked.store(!healthy, Ordering::Release);
            RouterMetrics::set_worker_health(worker.url(), worker.is_healthy());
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

/// Retain only a weak reference to traffic from removed registrations.
/// A removed worker is never probed and its credentials and verdicts are
/// not retained here. The weak entry expires once existing owners release it.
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
        "stream": false,
        "ignore_eos": true,
        "return_token_ids": true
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
    if value.get("error").is_none_or(Value::is_null)
        && value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            == Some(1)
        && value
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(|choices| {
                choices.len() == 1
                    && matches!(
                        choices[0].get("finish_reason").and_then(Value::as_str),
                        Some("length" | "stop")
                    )
                    && (choices[0]
                        .get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                        || choices[0]
                            .get("token_ids")
                            .and_then(Value::as_array)
                            .is_some_and(|s| s.len() == 1 && s[0].is_u64()))
            })
    {
        ResultKind::Ok
    } else {
        ResultKind::Failed
    }
}

pub(crate) struct WorkerCanary {
    stop: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl WorkerCanary {
    fn first_deadline(interval: Duration) -> io::Result<Instant> {
        Instant::now().checked_add(interval).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "--worker-canary-interval-secs is too large for the monotonic clock",
            )
        })
    }

    pub(crate) fn validate_interval(interval: Duration) -> io::Result<()> {
        Self::first_deadline(interval).map(|_| ())
    }

    pub(crate) fn start(
        registry: Arc<WorkerRegistry>,
        interval: Duration,
        timeout: Duration,
    ) -> io::Result<Option<Self>> {
        if interval.is_zero() {
            return Ok(None);
        }
        // Generation evidence must come from the registered endpoint, not
        // another URL reached through the shared Router client's redirects.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            // Idle probes should not reuse a connection the engine may
            // already have closed since the last sweep.
            .pool_max_idle_per_host(0)
            .connect_timeout(Duration::from_secs(10))
            .tcp_nodelay(true)
            .build()
            .map_err(io::Error::other)?;
        let mut ticks = time::interval_at(Self::first_deadline(interval)?, interval);
        ticks.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        if !registry.enable_canary() {
            return Ok(None);
        }
        let stop = CancellationToken::new();
        let cancelled = stop.clone();
        let task = tokio::spawn(async move {
            let metric = gauge!("vllm_router_worker_idle_seconds");
            loop {
                tokio::select! {
                    biased;
                    _ = cancelled.cancelled() => break,
                    _ = ticks.tick() => {}
                }
                tokio::select! {
                    biased;
                    _ = cancelled.cancelled() => break,
                    _ = sweep(&registry, &client, interval, timeout, &metric) => {}
                }
            }
            registry.disable_canary();
            metric.set(0.);
        });
        Ok(Some(Self {
            stop,
            task: Some(task),
        }))
    }

    pub(crate) async fn shutdown(mut self) {
        self.stop.cancel();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for WorkerCanary {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

async fn sweep(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    interval: Duration,
    timeout: Duration,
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
            run_one(registry, client, &id, &worker, interval, timeout).await;
        })
        .await;
}

async fn run_one(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
    interval: Duration,
    timeout: Duration,
) {
    let Some(probe) = worker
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
        _ = probe.cancel.cancelled() => return,
        result = generate(client, worker.as_ref(), timeout) => result,
    };
    registry.with_registered_worker(id, worker, || {
        let was_healthy = worker.is_healthy();
        let result = probe.apply(worker.as_ref(), result);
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
            let app = Router::new()
                .route("/health", get(|| async { StatusCode::OK }))
                .route(
                    "/v1/completions",
                    post(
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
                            response.await.unwrap_or_else(|_| {
                                StatusCode::INTERNAL_SERVER_ERROR.into_response()
                            })
                        },
                    ),
                )
                .with_state(send);
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            Self { calls, url, task }
        }

        fn regular(&self) -> Arc<dyn Worker> {
            Arc::new(
                BasicWorker::new(self.url.clone(), WorkerType::Regular)
                    .with_health_config(test_config()),
            )
        }
    }

    impl Drop for Mock {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn test_config() -> HealthConfig {
        HealthConfig {
            failure_threshold: 2,
            success_threshold: 2,
            ..Default::default()
        }
    }

    fn served_one_token() -> Response {
        Json(json!({
            "choices": [{"text":" x","token_ids":[42],"finish_reason":"length"}],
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
                Duration::from_secs(5),
            ),
            async {
                let call = mock.calls.recv().await.unwrap();
                assert!(!call.headers.contains_key("authorization"));
                assert_eq!(call.body["max_tokens"], 1);
                assert_eq!(call.body["stream"], false);
                assert!(call.body.get("kv_transfer_params").is_none());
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
                    Duration::from_secs(3)
                ),
                async {
                    let call = mock.calls.recv().await.unwrap();
                    assert_eq!(call.body["max_tokens"], 1);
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
    async fn overflowing_interval_does_not_enable_canary_state() {
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
            "http://127.0.0.1:1".into(),
            WorkerType::Regular,
        ));
        registry.register(worker.clone());
        let result = WorkerCanary::start(
            registry.clone(),
            Duration::from_secs(u64::MAX),
            Duration::from_secs(1),
        );
        assert!(matches!(result, Err(err) if err.kind() == io::ErrorKind::InvalidInput));
        assert!(worker
            .canary_state()
            .unwrap()
            .idle_seconds(Instant::now())
            .is_none());
        assert!(registry.enable_canary());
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
                WorkerCanary::start(registry.clone(), Duration::ZERO, Duration::from_secs(1),)
                    .unwrap()
                    .is_none()
            );
            run_one(
                &registry,
                &client,
                &id,
                &worker,
                Duration::ZERO,
                Duration::from_secs(1),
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
            for attempt in 0..2 {
                probe_and_reply(
                    &registry,
                    &client,
                    &id,
                    &worker,
                    &mut mock,
                    served_one_token(),
                )
                .await;
                assert_eq!(worker.is_healthy(), attempt == 1);
            }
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
                Duration::from_secs(5),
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
                        Duration::from_secs(10),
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
                Duration::from_secs(5),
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
        assert!(old_probe.cancel.is_cancelled());
        assert!(registry.with_registered_worker(&id, &old, || ()).is_none());

        let current_probe = reserve(current.as_ref());
        assert_eq!(registry.register(current.clone()), id);
        assert!(!current_probe.cancel.is_cancelled());
        assert!(Arc::ptr_eq(
            &registry.remove_by_url(current.url()).unwrap(),
            &current
        ));
        assert!(current_probe.cancel.is_cancelled());
    }

    #[tokio::test]
    async fn router_canary_respects_configured_and_unbound_registrations() {
        use crate::{
            config::{PolicyConfig, RouterConfig, RoutingMode},
            routers::{router_manager::RouterManager, RouterFactory},
            server::{build_app, AppContext, AppState},
        };

        time::timeout(Duration::from_secs(15), async {
            let mut configured = Mock::start().await;
            let mut unbound = Mock::start().await;
            let client = reqwest::Client::new();
            let config = RouterConfig {
                mode: RoutingMode::Regular {
                    worker_urls: vec![configured.url.clone()],
                },
                api_key: Some("configured-worker-test-key".into()),
                policy: PolicyConfig::RoundRobin,
                ..Default::default()
            };
            let context =
                Arc::new(AppContext::new(config, client.clone(), 32, None, vec![]).unwrap());
            // The actual regular Router sets a trusted credential on its
            // configured worker. IGW registrations share the registry but
            // do not inherit that binding.
            let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
            let registry = context.worker_registry.clone();
            let manager = Arc::new(RouterManager::new(
                context.router_config.clone(),
                client.clone(),
                registry.clone(),
                context.policy_registry.clone(),
            ));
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
                false,
            );
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let api = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            let canary =
                WorkerCanary::start(registry, Duration::from_millis(50), Duration::from_secs(3))
                    .unwrap()
                    .unwrap();
            client
                .post(format!("{api}/workers"))
                .json(&json!({"url":unbound.url,"model_id":"unbound","worker_type":"regular"}))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();

            let check = |call: Call, expected: Option<&str>| {
                assert_eq!(
                    call.headers
                        .get("authorization")
                        .map(|value| value.to_str().unwrap()),
                    expected
                );
                assert_eq!(call.body["max_tokens"], 1);
                assert!(call.body.get("kv_transfer_params").is_none());
                call.reply.send(served_one_token()).unwrap();
            };
            // Answer each worker immediately. The configured worker can be
            // probed in a sweep before the dynamic registration is visible.
            tokio::join!(
                async {
                    check(
                        configured.calls.recv().await.unwrap(),
                        Some("Bearer configured-worker-test-key"),
                    );
                },
                async {
                    check(unbound.calls.recv().await.unwrap(), None);
                }
            );
            canary.shutdown().await;
            server.abort();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn igw_unpinned_dp_endpoint_is_not_canary_eligible() {
        use crate::{
            config::{PolicyConfig, RouterConfig, RoutingMode},
            routers::{
                router_manager::{RouterId, RouterManager},
                RouterFactory,
            },
            server::{build_app, AppContext, AppState},
        };

        time::timeout(Duration::from_secs(10), async {
            let mut mock = Mock::start().await;
            let client = reqwest::Client::new();
            let config = RouterConfig {
                mode: RoutingMode::Regular { worker_urls: vec![] },
                policy: PolicyConfig::RoundRobin,
                enable_igw: true,
                intra_node_data_parallel_size: 2,
                ..Default::default()
            };
            let context =
                Arc::new(AppContext::new(config, client.clone(), 32, None, vec![]).unwrap());
            let registry = context.worker_registry.clone();
            let manager = Arc::new(RouterManager::new(
                context.router_config.clone(),
                client.clone(),
                registry.clone(),
                context.policy_registry.clone(),
            ));
            manager.register_router(
                RouterId::new("http-regular".into()),
                Arc::from(RouterFactory::create_regular_router(&[], &context).await.unwrap()),
            );
            let app = build_app(
                Arc::new(AppState {
                    router: manager.clone(),
                    context,
                    concurrency_queue_tx: None,
                    router_manager: Some(manager),
                }),
                1024 * 1024,
                vec![],
                vec![],
                false,
            );
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            assert!(registry.enable_canary());
            client.post(format!("{base}/workers"))
                .json(&json!({"url":mock.url, "model_id":"dp-model", "worker_type":"regular"}))
                .send().await.unwrap().error_for_status().unwrap();
            let (id, worker) = registry.get_all_with_ids().pop().unwrap();
            assert!(worker.dp_rank().is_none());
            assert_eq!(worker.dp_size(), Some(2));
            let interval = Duration::from_millis(25);
            time::sleep_until(Instant::now() + interval).await;
            run_one(&registry, &client, &id, &worker, interval, Duration::from_secs(1)).await;
            serving.abort();
            if let Ok(call) = mock.calls.try_recv() {
                panic!("IGW worker with configured DP size 2 received probe with rank {:?}, registered DP size {:?}, body {}", call.headers.get("x-data-parallel-rank"), worker.dp_size(), call.body);
            }
        }).await.unwrap();
    }

    #[tokio::test]
    async fn igw_dynamic_workers_honor_configured_canary_thresholds() {
        use crate::{
            config::{types::HealthCheckConfig, PolicyConfig, RouterConfig, RoutingMode},
            routers::{router_manager::RouterManager, RouterFactory},
            server::{build_app, AppContext, AppState},
        };

        time::timeout(Duration::from_secs(15), async {
            let mut configured = Mock::start().await;
            let mut dynamic = Mock::start().await;
            let client = reqwest::Client::new();
            let context = Arc::new(
                AppContext::new(
                    RouterConfig {
                        mode: RoutingMode::Regular {
                            worker_urls: vec![configured.url.clone()],
                        },
                        policy: PolicyConfig::RoundRobin,
                        health_check: HealthCheckConfig {
                            failure_threshold: 5,
                            success_threshold: 4,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    client.clone(),
                    32,
                    None,
                    vec![],
                )
                .unwrap(),
            );
            let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
            let registry = context.worker_registry.clone();
            let manager = Arc::new(RouterManager::new(
                context.router_config.clone(),
                client.clone(),
                registry.clone(),
                context.policy_registry.clone(),
            ));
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
                false,
            );
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            assert!(registry.enable_canary());
            client
                .post(format!("{base}/workers"))
                .json(&json!({"url":dynamic.url, "model_id":"dynamic", "worker_type":"regular"}))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            let mut results = Vec::new();
            for mock in [&mut configured, &mut dynamic] {
                let (id, worker) = registry
                    .get_all_with_ids()
                    .into_iter()
                    .find(|(_, w)| w.url() == mock.url)
                    .unwrap();
                let url = format!(
                    "{base}/workers/{}",
                    url::form_urlencoded::byte_serialize(mock.url.as_bytes()).collect::<String>()
                );
                probe_and_reply(&registry, &client, &id, &worker, mock, served_one_token()).await;
                let mut observed = Vec::new();
                for success in [false, false, false, false, false, true, true, true, true] {
                    let response = if success {
                        served_one_token()
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR.into_response()
                    };
                    probe_and_reply(&registry, &client, &id, &worker, mock, response).await;
                    worker.check_health_async().await.unwrap();
                    let state: Value = client
                        .get(&url)
                        .send()
                        .await
                        .unwrap()
                        .error_for_status()
                        .unwrap()
                        .json()
                        .await
                        .unwrap();
                    observed.push(state["is_healthy"].as_bool().unwrap());
                }
                results.push(observed);
            }
            let expected = vec![true, true, true, true, false, false, false, false, true];
            assert_eq!(
                results,
                vec![expected; 2],
                "startup and dynamically registered IGW worker should honor configured thresholds"
            );
            serving.abort();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn live_router_stream_holds_idle_gate_through_replacement_and_disconnect() {
        check_live_router_stream_idle_gate(false).await;
    }

    #[tokio::test]
    async fn live_router_stream_holds_idle_gate_through_delete_and_readd() {
        check_live_router_stream_idle_gate(true).await;
    }

    async fn check_live_router_stream_idle_gate(remove_first: bool) {
        use crate::{
            config::{PolicyConfig, RouterConfig, RoutingMode},
            routers::{router_manager::RouterManager, RouterFactory},
            server::{build_app, AppContext, AppState},
        };
        use axum::body::{Body, Bytes};

        time::timeout(Duration::from_secs(15), async {
            let mut mock = Mock::start().await;
            let client = reqwest::Client::new();
            let config = RouterConfig {
                mode: RoutingMode::Regular {
                    worker_urls: vec![mock.url.clone()],
                },
                policy: PolicyConfig::RoundRobin,
                ..Default::default()
            };
            let context =
                Arc::new(AppContext::new(config, client.clone(), 32, None, vec![]).unwrap());
            let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
            let registry = context.worker_registry.clone();
            assert!(registry.enable_canary());
            let (id, worker) = registry.get_all_with_ids().pop().unwrap();
            let manager = Arc::new(RouterManager::new(
                context.router_config.clone(),
                client.clone(),
                registry.clone(),
                context.policy_registry.clone(),
            ));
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
                false,
            );
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let url = format!("{base}/v1/completions");
            let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let user = tokio::spawn({
                let client = client.clone();
                async move {
                    client
                        .post(url)
                        .json(&json!({"prompt":"user","max_tokens":8,"stream":true}))
                        .send()
                        .await
                        .unwrap()
                        .error_for_status()
                        .unwrap()
                }
            });
            let call = mock.calls.recv().await.unwrap();
            assert_eq!(call.body["max_tokens"], 8);
            let first = stream::once(async {
                Ok::<_, std::io::Error>(Bytes::from_static(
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
            let mut user = user.await.unwrap();
            assert!(user.chunk().await.unwrap().is_some());
            run_one(
                &registry,
                &client,
                &id,
                &worker,
                Duration::ZERO,
                Duration::from_secs(1),
            )
            .await;
            assert!(
                mock.calls.try_recv().is_err(),
                "a live untracked-policy stream is busy"
            );

            if remove_first {
                let worker_path = url::form_urlencoded::byte_serialize(mock.url.as_bytes()).collect::<String>();
                client.delete(format!("{base}/workers/{worker_path}"))
                    .send().await.unwrap().error_for_status().unwrap();
                assert!(registry.get(&id).is_none());
                assert!(worker.canary_state().unwrap().idle_seconds(Instant::now()).is_none());
            }
            client
                .post(format!("{base}/workers"))
                .json(&json!({"url":mock.url, "model_id":"unknown", "worker_type":"regular"}))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            let (new_id, current) = registry.get_all_with_ids().pop().expect("same URL registered again");
            assert_eq!(id != new_id, remove_first);
            let id = new_id;
            assert!(!Arc::ptr_eq(&worker, &current));
            let state = current.canary_state().unwrap();
            let interval = Duration::from_millis(25);
            // Let the new registration pass its minimum probe age without
            // letting the user's stream finish.
            time::sleep_until(Instant::now() + interval).await;
            run_one(
                &registry,
                &client,
                &id,
                &current,
                interval,
                Duration::from_secs(1),
            )
            .await;
            if let Ok(call) = mock.calls.try_recv() {
                panic!("same backend received a probe while the original user SSE stream was still open: {}", call.body);
            }
            assert_eq!(state.idle_seconds(Instant::now()), Some(0.));

            let disconnect = Instant::now();
            drop(user);
            let idle_since = time::timeout(Duration::from_secs(5), async {
                loop {
                    let traffic = {
                        let slot = state.inner.slot.lock();
                        let traffic = slot.endpoint.as_ref().unwrap().lock();
                        (traffic.users, traffic.idle_since)
                    };
                    if traffic.0 == 0 {
                        break traffic.1;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(idle_since >= disconnect);
            time::sleep_until(idle_since + interval).await;
            tokio::join!(
                run_one(
                    &registry,
                    &client,
                    &id,
                    &current,
                    interval,
                    Duration::from_secs(3)
                ),
                async {
                    let probe = mock.calls.recv().await.unwrap();
                    assert_eq!(probe.body["max_tokens"], 1);
                    probe.reply.send(served_one_token()).unwrap();
                }
            );

            registry.disable_canary();
            let canary = WorkerCanary::start(
                registry.clone(),
                Duration::from_millis(25),
                Duration::from_secs(10),
            )
            .unwrap()
            .unwrap();
            let pending = mock.calls.recv().await.unwrap();
            assert_eq!(pending.body["max_tokens"], 1);
            time::timeout(Duration::from_secs(2), canary.shutdown())
                .await
                .unwrap();
            assert!(state.idle_seconds(Instant::now()).is_none());
            assert!(current.is_healthy());
            serving.abort();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn idle_sweep_caps_parallelism_and_probes_time_out() {
        time::timeout(Duration::from_secs(15), async {
            let registry = Arc::new(WorkerRegistry::new());
            assert!(registry.enable_canary());
            let mut mocks = Vec::new();
            let mut workers = Vec::new();
            for _ in 0..=CONCURRENCY {
                let mock = Mock::start().await;
                let worker = mock.regular();
                registry.register(worker.clone());
                workers.push(worker);
                mocks.push(mock);
            }
            let client = reqwest::Client::new();
            let sweep_task = tokio::spawn({
                let registry = registry.clone();
                let client = client.clone();
                async move {
                    sweep(
                        &registry,
                        &client,
                        Duration::ZERO,
                        Duration::from_secs(5),
                        &gauge!("vllm_router_worker_idle_seconds"),
                    )
                    .await;
                }
            });
            let mut receivers = mocks
                .iter_mut()
                .map(|mock| Box::pin(mock.calls.recv()))
                .collect::<Vec<_>>();
            let mut held = Vec::new();
            for _ in 0..CONCURRENCY {
                let (call, _, remaining) = futures_util::future::select_all(receivers).await;
                held.push(call.unwrap());
                receivers = remaining;
            }
            // The current-thread sweep has reserved its full first batch,
            // and all those requests will remain pending until we reply.
            let in_flight = workers
                .iter()
                .filter(|worker| {
                    worker
                        .canary_state()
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
            assert_eq!(in_flight, CONCURRENCY);
            held.pop().unwrap().reply.send(served_one_token()).unwrap();
            let (call, _, remaining) = futures_util::future::select_all(receivers).await;
            assert!(remaining.is_empty());
            drop(remaining);
            held.push(call.unwrap());
            for call in held {
                call.reply.send(served_one_token()).unwrap();
            }
            sweep_task.await.unwrap();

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
                    Duration::from_secs(1),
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
                    Duration::from_secs(5),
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
