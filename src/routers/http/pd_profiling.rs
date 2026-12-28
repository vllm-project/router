// Request-scoped profiling for vLLM PD workers.
use super::dp_utils;
use crate::otel_http;
use axum::http::StatusCode;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{oneshot, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

// Profiling must not occupy the worker lock for the inference request budget.
// Each confirmed start owns a generation. An explicit stop acts only on the
// current generation and keeps the session and fallback when the worker does
// not confirm the stop. An accepted replacement aborts the previous fallback;
// a rejected or unconfirmed one leaves it armed. The fallback makes one final
// best-effort stop for its own generation.
const PROFILING_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct ProfilingSession {
    generation: Uuid,
    timeout: tokio::task::AbortHandle,
}

// Serialize profiling I/O per worker; cancellation leaves the session and its
// timeout registered so a later start can still supersede the fallback.
type ProfilingWorker = Arc<Mutex<Option<ProfilingSession>>>;

enum ProfilingStartOutcome {
    Accepted,
    Rejected,
    /// The worker may have received the request, but no outcome was confirmed.
    Uncertain,
}

/// Per-worker profiling sessions, their timeout fallbacks, and the worker calls.
#[derive(Clone, Debug)]
pub(super) struct PdProfiler {
    enabled: bool,
    timeout_secs: u64,
    client: reqwest::Client,
    /// Per-worker profiling state, including in-flight cleanup and its fallback.
    workers: Arc<Mutex<HashMap<String, ProfilingWorker>>>,
}

impl PdProfiler {
    pub(super) fn new(enabled: bool, timeout_secs: u64, client: reqwest::Client) -> Self {
        Self {
            enabled,
            timeout_secs,
            client,
            workers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Start a new session while fencing the previous timeout with the worker lock.
    pub(super) async fn start(&self, worker_url: &str) -> Option<Uuid> {
        if !self.enabled {
            return None;
        }
        // Profiling is optional. Never queue inference behind a worker's
        // in-flight start or stop, and bound the remaining HTTP budget.
        let deadline = tokio::time::Instant::now() + PROFILING_TIMEOUT;
        let worker = worker(&self.workers, worker_url).await;
        let mut session = worker.try_lock().ok()?;
        let remaining = deadline.checked_duration_since(tokio::time::Instant::now())?;
        if remaining.is_zero() {
            return None;
        }
        let initial_start = if session.is_none() {
            // Arm cleanup before the worker can receive the first start. The
            // timer begins when the sender is dropped, including on cancellation.
            let (pending, finished) = oneshot::channel();
            *session = Some(self.schedule_stop(worker_url, &worker, Some(finished)));
            Some(pending)
        } else {
            None
        };
        let generation = match start_profile(&self.client, worker_url, remaining).await {
            ProfilingStartOutcome::Accepted => {
                if initial_start.is_none() {
                    // A confirmed replacement supersedes the previous fallback.
                    let replacement = self.schedule_stop(worker_url, &worker, None);
                    if let Some(previous) = session.replace(replacement) {
                        previous.timeout.abort();
                    }
                }
                session.as_ref().map(|session| session.generation)
            }
            ProfilingStartOutcome::Rejected if initial_start.is_some() => {
                if let Some(pending) = session.take() {
                    pending.timeout.abort();
                }
                None
            }
            // Keep cleanup without giving an unconfirmed start ownership.
            ProfilingStartOutcome::Rejected | ProfilingStartOutcome::Uncertain => None,
        };
        drop(initial_start);
        generation
    }

    fn schedule_stop(
        &self,
        worker_url: &str,
        worker: &ProfilingWorker,
        initial_start_finished: Option<oneshot::Receiver<()>>,
    ) -> ProfilingSession {
        let generation = Uuid::new_v4();
        let timeout_secs = self.timeout_secs;
        let worker_url = worker_url.to_owned();
        let client = self.client.clone();
        let timeout_worker = worker.clone();
        let task = tokio::spawn(async move {
            if let Some(finished) = initial_start_finished {
                let _ = finished.await;
            }
            tokio::time::sleep(Duration::from_secs(timeout_secs)).await;
            let mut session = timeout_worker.lock().await;
            if session
                .as_ref()
                .is_none_or(|current| current.generation != generation)
            {
                return;
            }
            info!(
                "Profiling timeout reached for {}, stopping profiling",
                worker_url
            );
            // Hold only this worker's lock: a new start must not overtake an
            // old stop that is already in flight.
            // This is the final best-effort attempt for this generation.
            stop_profile(&client, &worker_url).await;
            session.take();
        });
        ProfilingSession {
            generation,
            timeout: task.abort_handle(),
        }
    }

    /// Stop the owned session, retaining its fallback until the worker accepts.
    pub(super) async fn stop(&self, worker_url: &str, generation: Option<Uuid>) {
        if !self.enabled {
            return;
        }
        let Some(generation) = generation else {
            return;
        };
        // Charge lock contention and the stop POST to the same budget on
        // every awaited path, including bypass. Timeout leaves the fallback armed.
        let stop = stop_generation(&self.workers, &self.client, worker_url, generation);
        let _ = tokio::time::timeout(PROFILING_TIMEOUT, stop).await;
    }

    /// Like `stop`, without making the caller wait for the worker lock or the
    /// worker call. Successful responses use this because their upstream
    /// timeout keeps running while the body is unread. A later start may now
    /// reach the worker first: if it is accepted, this stale stop is skipped;
    /// if it is rejected, this stop still ends the current generation.
    pub(super) fn stop_detached(&self, worker_url: &str, generation: Option<Uuid>) {
        if !self.enabled {
            return;
        }
        let Some(generation) = generation else {
            return;
        };
        let workers = self.workers.clone();
        let client = self.client.clone();
        let worker_url = worker_url.to_owned();
        tokio::spawn(async move {
            stop_generation(&workers, &client, &worker_url, generation).await;
        });
    }
}

async fn worker(
    workers: &Mutex<HashMap<String, ProfilingWorker>>,
    worker_url: &str,
) -> ProfilingWorker {
    let mut workers = workers.lock().await;
    // A live operation or timeout owns another Arc. Reclaim completed
    // workers lazily without splitting concurrent callers across locks.
    workers.retain(|_, worker| Arc::strong_count(worker) > 1);
    workers
        .entry(worker_url.to_owned())
        .or_insert_with(|| Arc::new(Mutex::new(None)))
        .clone()
}

async fn stop_generation(
    workers: &Mutex<HashMap<String, ProfilingWorker>>,
    client: &reqwest::Client,
    worker_url: &str,
    generation: Uuid,
) {
    let worker = worker(workers, worker_url).await;
    let mut session = worker.lock().await;
    if session
        .as_ref()
        .is_none_or(|current| current.generation != generation)
    {
        return;
    }
    if !stop_profile(client, worker_url).await {
        return;
    }
    if let Some(finished) = session.take() {
        finished.timeout.abort();
    }
}

/// Distinguish a confirmed start, a definite failure, and an unconfirmed result.
async fn start_profile(
    client: &reqwest::Client,
    worker_url: &str,
    timeout: Duration,
) -> ProfilingStartOutcome {
    let (base_url, _) = dp_utils::parse_worker_url(worker_url);
    let url = format!("{}/start_profile", base_url);
    match otel_http::send_request(client.post(&url).timeout(timeout)).await {
        Ok(res) if res.status().is_success() => {
            info!("Started profiling on {}", base_url);
            ProfilingStartOutcome::Accepted
        }
        Ok(res) => {
            let status = res.status();
            warn!(
                "Failed to start profiling on {}: status {}",
                base_url, status
            );
            // A gateway can fail to relay the response after the worker starts.
            if matches!(
                status,
                StatusCode::BAD_GATEWAY | StatusCode::GATEWAY_TIMEOUT
            ) {
                ProfilingStartOutcome::Uncertain
            } else {
                ProfilingStartOutcome::Rejected
            }
        }
        Err(e) => {
            warn!("Error starting profiling on {}: {}", base_url, e);
            if e.is_builder() || e.is_connect() {
                ProfilingStartOutcome::Rejected
            } else {
                ProfilingStartOutcome::Uncertain
            }
        }
    }
}

/// Return whether the backend accepted the profiling stop.
async fn stop_profile(client: &reqwest::Client, worker_url: &str) -> bool {
    let (base_url, _) = dp_utils::parse_worker_url(worker_url);
    let url = format!("{}/stop_profile", base_url);
    match otel_http::send_request(client.post(&url).timeout(PROFILING_TIMEOUT)).await {
        Ok(res) if res.status().is_success() => {
            info!("Stopped profiling on {}", base_url);
            true
        }
        Ok(res) => {
            warn!(
                "Failed to stop profiling on {}: status {}",
                base_url,
                res.status()
            );
            false
        }
        Err(e) => {
            warn!("Error stopping profiling on {}: {}", base_url, e);
            false
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(super) mod test_support {
    use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::{Notify, Semaphore};

    /// A worker whose `/start_profile` and `/stop_profile` can be counted,
    /// blocked, and given a status. The first stop blocks until released.
    pub(in crate::routers::http) struct ProfileBackend {
        pub starts: AtomicUsize,
        pub stops: AtomicUsize,
        pub block_start: AtomicBool,
        pub start_entered: Notify,
        pub release_start: Semaphore,
        pub stop_entered: Notify,
        pub release_stop: Semaphore,
        pub start_status: AtomicU16,
        pub stop_status: AtomicU16,
    }

    fn status(code: &AtomicU16) -> axum::http::StatusCode {
        axum::http::StatusCode::from_u16(code.load(Ordering::SeqCst)).unwrap()
    }

    pub(in crate::routers::http) async fn spawn_server(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        url
    }

    pub(in crate::routers::http) async fn spawn_profile_backend() -> (String, Arc<ProfileBackend>) {
        let backend = Arc::new(ProfileBackend {
            starts: AtomicUsize::new(0),
            stops: AtomicUsize::new(0),
            block_start: AtomicBool::new(false),
            start_entered: Notify::new(),
            release_start: Semaphore::new(0),
            stop_entered: Notify::new(),
            release_stop: Semaphore::new(0),
            start_status: AtomicU16::new(200),
            stop_status: AtomicU16::new(200),
        });
        let app = axum::Router::new()
            .route(
                "/start_profile",
                axum::routing::post({
                    let backend = backend.clone();
                    move || {
                        let backend = backend.clone();
                        async move {
                            backend.starts.fetch_add(1, Ordering::SeqCst);
                            if backend.block_start.load(Ordering::SeqCst) {
                                backend.start_entered.notify_one();
                                backend.release_start.acquire().await.unwrap().forget();
                            }
                            (status(&backend.start_status), "ok")
                        }
                    }
                }),
            )
            .route(
                "/stop_profile",
                axum::routing::post({
                    let backend = backend.clone();
                    move || {
                        let backend = backend.clone();
                        async move {
                            let previous = backend.stops.fetch_add(1, Ordering::SeqCst);
                            backend.stop_entered.notify_one();
                            if previous == 0 {
                                backend.release_stop.acquire().await.unwrap().forget();
                            }
                            (status(&backend.stop_status), "ok")
                        }
                    }
                }),
            );
        (spawn_server(app).await, backend)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::test_support::{spawn_profile_backend, spawn_server, ProfileBackend};
    use super::*;
    use std::sync::atomic::Ordering;

    fn profiler(timeout_secs: u64) -> Arc<PdProfiler> {
        Arc::new(PdProfiler::new(true, timeout_secs, reqwest::Client::new()))
    }

    async fn fixture() -> (Arc<PdProfiler>, String, Arc<ProfileBackend>) {
        fixture_with_timeout(1).await
    }

    async fn fixture_with_timeout(
        timeout_secs: u64,
    ) -> (Arc<PdProfiler>, String, Arc<ProfileBackend>) {
        let (url, backend) = spawn_profile_backend().await;
        (profiler(timeout_secs), url, backend)
    }

    /// Outcome tests use a 3s fallback so it cannot race the 1s profiling
    /// HTTP timeout; counters are polled instead of relying on Notify permits.
    const OUTCOME_FALLBACK_SECS: u64 = 3;

    async fn wait_for_stops(backend: &ProfileBackend, expected: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while backend.stops.load(Ordering::SeqCst) < expected {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("expected {expected} /stop_profile calls"));
        assert_eq!(backend.stops.load(Ordering::SeqCst), expected);
    }

    async fn cancel_first_stop(
        profiler: &Arc<PdProfiler>,
        url: &str,
        backend: &ProfileBackend,
        generation: Option<Uuid>,
    ) {
        let stop = tokio::spawn({
            let profiler = profiler.clone();
            let url = url.to_owned();
            async move { profiler.stop(&url, generation).await }
        });
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .expect("first stop must reach the backend");
        stop.abort();
        assert!(stop.await.unwrap_err().is_cancelled());
    }

    #[tokio::test]
    async fn stale_attempt_cannot_stop_replacement_profile() {
        let (profiler, url, backend) = fixture().await;
        let stale = profiler.start(&url).await;
        let current = profiler.start(&url).await;
        profiler.stop(&url, stale).await;
        profiler.stop(&url, None).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        backend.release_stop.add_permits(1);
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .expect("stale cleanup must not cancel the replacement timeout");
        profiler.stop(&url, current).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn profiling_new_session_supersedes_cancelled_cleanup_fallback() {
        let (mut profiler, url, backend) = fixture().await;
        let generation = profiler.start(&url).await;
        cancel_first_stop(&profiler, &url, &backend, generation).await;
        // The old fallback expires in one second; the new session must
        // survive that deadline and still perform its own explicit stop.
        Arc::get_mut(&mut profiler).unwrap().timeout_secs = 60;
        let generation = profiler.start(&url).await;
        tokio::time::sleep(Duration::from_millis(1100)).await;
        assert_eq!(backend.starts.load(Ordering::SeqCst), 2);
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        profiler.stop(&url, generation).await;
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 2);
        backend.release_stop.add_permits(1);
    }

    #[tokio::test]
    async fn profiling_cancelled_cleanup_keeps_timeout_fallback() {
        let (profiler, url, backend) = fixture().await;
        let generation = profiler.start(&url).await;
        cancel_first_stop(&profiler, &url, &backend, generation).await;
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .expect("timeout must retry the cancelled cleanup");
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 2);
        backend.release_stop.add_permits(1);
    }

    #[tokio::test]
    async fn profiling_cancelled_start_keeps_previous_fallback() {
        let (profiler, url, backend) = fixture().await;
        let generation = profiler.start(&url).await;
        backend.block_start.store(true, Ordering::SeqCst);
        let start = tokio::spawn({
            let profiler = profiler.clone();
            let url = url.clone();
            async move { profiler.start(&url).await }
        });
        tokio::time::timeout(Duration::from_secs(2), backend.start_entered.notified())
            .await
            .expect("replacement start must reach the backend");
        start.abort();
        assert!(start.await.unwrap_err().is_cancelled());
        backend.release_stop.add_permits(1);
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .expect("cancelled replacement must retain the previous fallback");
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        backend.release_start.add_permits(1);
    }

    #[tokio::test]
    async fn rejected_replacement_keeps_previous_ownership() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        let owner = profiler.start(&url).await;
        assert!(owner.is_some());
        backend.start_status.store(409, Ordering::SeqCst);
        assert_eq!(profiler.start(&url).await, None);
        assert_eq!(backend.starts.load(Ordering::SeqCst), 2);
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        profiler.stop(&url, owner).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        profiler.stop(&url, owner).await;
        profiler.stop(&url, None).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn rejected_replacement_keeps_previous_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        let owner = profiler.start(&url).await;
        backend.start_status.store(503, Ordering::SeqCst);
        assert_eq!(profiler.start(&url).await, None);
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        wait_for_stops(&backend, 1).await;
        // The fallback consumed the session, so the owner has nothing left to stop.
        profiler.stop(&url, owner).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn failed_explicit_stop_keeps_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        let generation = profiler.start(&url).await;
        backend.stop_status.store(500, Ordering::SeqCst);
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        backend.stop_status.store(200, Ordering::SeqCst);
        wait_for_stops(&backend, 2).await;
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn explicit_stop_bounds_lock_wait_and_keeps_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        let owner = profiler.start(&url).await.unwrap();
        let worker = worker(&profiler.workers, &url).await;
        let busy = worker.lock().await;

        // Hold the worker lock past the stop budget, as a competing start can.
        tokio::time::pause();
        tokio::time::timeout(Duration::from_secs(2), profiler.stop(&url, Some(owner)))
            .await
            .expect("the stop budget must include the lock wait");
        tokio::time::resume();
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        drop(busy);
        backend.release_stop.add_permits(1);
        wait_for_stops(&backend, 1).await;
    }

    #[tokio::test]
    async fn timed_out_explicit_stop_keeps_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        let generation = profiler.start(&url).await;
        // The first stop blocks past PROFILING_TIMEOUT.
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
        wait_for_stops(&backend, 2).await;
        backend.release_stop.add_permits(1);
    }

    #[tokio::test]
    async fn uncertain_first_start_arms_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        for (expected, code) in [(1, 502), (2, 504)] {
            backend.start_status.store(code, Ordering::SeqCst);
            assert_eq!(profiler.start(&url).await, None, "status {code}");
            wait_for_stops(&backend, expected).await;
        }
    }

    #[tokio::test]
    async fn timed_out_first_start_arms_fallback() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        backend.block_start.store(true, Ordering::SeqCst);
        assert_eq!(profiler.start(&url).await, None);
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        wait_for_stops(&backend, 1).await;
        backend.release_start.add_permits(1);
    }

    #[tokio::test]
    async fn rejected_first_start_sends_no_stop() {
        let (profiler, url, backend) = fixture_with_timeout(OUTCOME_FALLBACK_SECS).await;
        backend.release_stop.add_permits(1);
        backend.start_status.store(409, Ordering::SeqCst);
        assert_eq!(profiler.start(&url).await, None);
        tokio::time::sleep(Duration::from_secs(OUTCOME_FALLBACK_SECS + 1)).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn detached_stop_does_not_wait_for_worker() {
        let (profiler, url, backend) = fixture_with_timeout(60).await;
        let generation = profiler.start(&url).await;
        // The first stop blocks in the backend; the caller must not.
        tokio::time::timeout(Duration::from_millis(100), async {
            profiler.stop_detached(&url, generation);
        })
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .expect("detached stop must reach the backend");
        backend.release_stop.add_permits(1);
        // Waits for the detached stop's lock; the session is already gone.
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn detached_stale_stop_skips_accepted_replacement() {
        let (profiler, url, backend) = fixture_with_timeout(60).await;
        backend.release_stop.add_permits(1);
        let stale = profiler.start(&url).await;
        let current = profiler.start(&url).await;
        profiler.stop_detached(&url, stale);
        profiler.stop_detached(&url, None);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
        profiler.stop(&url, current).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn detached_stop_after_rejected_replacement_stops_owner() {
        let (profiler, url, backend) = fixture_with_timeout(60).await;
        backend.release_stop.add_permits(1);
        let owner = profiler.start(&url).await;
        backend.start_status.store(409, Ordering::SeqCst);
        assert_eq!(profiler.start(&url).await, None);
        profiler.stop_detached(&url, owner);
        wait_for_stops(&backend, 1).await;
    }

    #[tokio::test]
    async fn concurrent_starts_skip_a_busy_worker() {
        let (profiler, url, backend) = fixture_with_timeout(60).await;
        backend.block_start.store(true, Ordering::SeqCst);
        let first = profiler.start(&url);
        let concurrent = async {
            backend.start_entered.notified().await;
            let starts = async {
                tokio::join!(
                    profiler.start(&url),
                    profiler.start(&url),
                    profiler.start(&url)
                )
            };
            let skipped = tokio::time::timeout(Duration::from_millis(200), starts)
                .await
                .expect("profiling must not queue behind the first start");
            assert_eq!(skipped, (None, None, None));
            backend.release_start.add_permits(1);
        };
        let (owner, ()) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(first, concurrent)
        })
        .await
        .unwrap();
        assert!(owner.is_some());
        assert_eq!(backend.starts.load(Ordering::SeqCst), 1);
        backend.release_stop.add_permits(1);
        profiler.stop(&url, owner).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn profiling_serializes_same_worker_without_blocking_other_workers() {
        let (url, backend) = spawn_profile_backend().await;
        let profiler = profiler(60);
        let generation = profiler.start(&url).await;
        let stop = tokio::spawn({
            let profiler = profiler.clone();
            let url = url.clone();
            async move { profiler.stop(&url, generation).await }
        });
        tokio::time::timeout(Duration::from_secs(2), backend.stop_entered.notified())
            .await
            .unwrap();
        let skipped = tokio::time::timeout(Duration::from_millis(200), profiler.start(&url))
            .await
            .expect("inference must not wait on a profiling stop");
        assert!(skipped.is_none());
        assert_eq!(backend.starts.load(Ordering::SeqCst), 1);
        let other = spawn_server(axum::Router::new().fallback(|| async { "ok" })).await;
        let other_generation = tokio::time::timeout(Duration::from_secs(1), profiler.start(&other))
            .await
            .expect("other workers must not wait for this worker's stop");
        profiler.stop(&other, other_generation).await;
        backend.release_stop.add_permits(1);
        stop.await.unwrap();
        let generation = profiler.start(&url).await;
        assert_eq!(backend.starts.load(Ordering::SeqCst), 2);
        profiler.stop(&url, generation).await;
        assert_eq!(backend.stops.load(Ordering::SeqCst), 2);
    }
}
