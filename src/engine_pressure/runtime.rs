use super::{
    parser::SeriesIndex,
    store::{EngineKey, Store},
    EnginePressureConfig, InvalidReason, PressureMapping, PressureStage, StageObservationConfig,
    StageSnapshot,
};
use crate::core::{Worker, WorkerRegistry};
use futures_util::{stream, StreamExt};
use parking_lot::Mutex;
use std::{
    collections::BTreeMap,
    fmt,
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::{sync::watch, task::JoinHandle};

pub struct EnginePressureRuntime {
    collector: Arc<Collector>,
    started: AtomicBool,
    cancelled: watch::Sender<bool>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

// Tasks may retain scrape state, but never the owner of their abort handles.
struct Collector {
    config: EnginePressureConfig,
    client: reqwest::Client,
    store: Mutex<Store>,
}

struct ScrapeGroup {
    url: String,
    auth: Option<String>,
    mappings: Vec<PressureMapping>,
}

impl fmt::Debug for EnginePressureRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnginePressureRuntime")
            .field("started", &self.started.load(Ordering::Acquire))
            .field("prefill_enabled", &self.collector.config.prefill.enabled)
            .field("decode_enabled", &self.collector.config.decode.enabled)
            .finish_non_exhaustive()
    }
}

impl EnginePressureRuntime {
    /// Pure construction; callers supply a dedicated, no-redirect HTTP client.
    pub fn new(config: EnginePressureConfig, client: reqwest::Client) -> Result<Arc<Self>, String> {
        config.validate()?;
        let (cancelled, _) = watch::channel(false);
        Ok(Arc::new(Self {
            collector: Arc::new(Collector {
                config,
                client,
                store: Mutex::new(Store::default()),
            }),
            started: AtomicBool::new(false),
            cancelled,
            tasks: Mutex::new(Vec::new()),
        }))
    }

    pub fn config(&self, stage: PressureStage) -> &StageObservationConfig {
        self.collector.config.stage(stage)
    }

    pub fn start(self: &Arc<Self>, registry: Arc<WorkerRegistry>) {
        if self.started.swap(true, Ordering::AcqRel) || *self.cancelled.borrow() {
            return;
        }
        for stage in [PressureStage::Prefill, PressureStage::Decode] {
            let config = self.config(stage);
            if !config.enabled() || config.mappings.is_empty() {
                continue;
            }
            let period = Duration::from_millis(config.poll_interval_ms);
            let collector = self.collector.clone();
            let registry = registry.clone();
            let mut cancelled = self.cancelled.subscribe();
            let handle = tokio::spawn(async move {
                let delay = if stage == PressureStage::Decode {
                    period / 2
                } else {
                    Duration::ZERO
                };
                let mut interval =
                    tokio::time::interval_at(tokio::time::Instant::now() + delay, period);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut last_skew_warning = None;
                loop {
                    if *cancelled.borrow() {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = cancelled.changed() => break,
                        _ = interval.tick() => {},
                    }
                    tokio::select! {
                        biased;
                        _ = cancelled.changed() => break,
                        _ = collector.collect_round(stage, registry.clone(), &mut last_skew_warning) => {},
                    }
                }
            });
            self.tasks.lock().push(handle);
        }
    }

    pub fn shutdown(&self) {
        self.cancelled.send_replace(true);
        for task in self.tasks.lock().drain(..) {
            task.abort();
        }
    }

    /// Reads only bound observations; never fetches metrics or changes worker health.
    pub fn snapshot(
        &self,
        stage: PressureStage,
        workers: &[Arc<dyn Worker>],
        eligible: &[usize],
        now: Instant,
    ) -> Result<StageSnapshot, InvalidReason> {
        self.collector
            .store
            .lock()
            .snapshot(stage, self.config(stage), workers, eligible, now)
    }

    /// Read one engine without choosing a worker or applying policy thresholds.
    /// The same cached sample and freshness rules back stage snapshots.
    pub fn observe(
        &self,
        key: &super::EngineKey,
        worker: &Arc<dyn Worker>,
        now: Instant,
    ) -> super::PressureObservation {
        let config = self.config(key.stage);
        if !config.enabled {
            return super::PressureObservation::Unknown(InvalidReason::Off);
        }
        self.collector.store.lock().observe(
            key,
            worker,
            now,
            Duration::from_millis(config.max_age_ms),
        )
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn inject_for_test(
        &self,
        stage: PressureStage,
        worker: &Arc<dyn Worker>,
        usage: f64,
        started: Instant,
    ) {
        debug_assert!(super::store::stage_matches(stage, worker.as_ref()));
        self.collector
            .store
            .lock()
            .inject(stage, worker, usage, started);
    }
}

// Keep scheduled starts inside both acceptance windows, leaving room for HTTP jitter.
pub(super) fn source_offset(
    config: &StageObservationConfig,
    index: usize,
    count: usize,
) -> Duration {
    let span_ms = config
        .poll_interval_ms
        .min(config.max_age_ms / 2)
        .min(config.max_skew_ms / 2);
    Duration::from_millis(span_ms * index as u64 / count as u64)
}

// Schedule lazy scrape futures. Only a successful publication returns a start time.
pub(super) async fn run_scrapes(
    stage: PressureStage,
    config: &StageObservationConfig,
    last_skew_warning: &mut Option<tokio::time::Instant>,
    scrapes: impl ExactSizeIterator<Item = impl Future<Output = Option<Instant>>>,
) {
    let count = scrapes.len();
    let round_start = tokio::time::Instant::now();
    // buffer_unordered pulls the next job only when a slot becomes available.
    let jobs = scrapes.enumerate().map(|(index, scrape)| {
        let scheduled_start = round_start + source_offset(config, index, count);
        let delayed =
            index >= config.max_concurrent_scrapes && tokio::time::Instant::now() > scheduled_start;
        async move {
            tokio::time::sleep_until(scheduled_start).await;
            (delayed, scrape.await)
        }
    });
    let mut scrapes = stream::iter(jobs).buffer_unordered(config.max_concurrent_scrapes);
    let mut range: Option<(Instant, Instant)> = None;
    let mut delayed_sources = 0usize;
    while let Some((delayed, started)) = scrapes.next().await {
        if let Some(started) = started {
            let (first, last) = range.get_or_insert((started, started));
            *first = (*first).min(started);
            *last = (*last).max(started);
            delayed_sources += usize::from(delayed);
        }
    }
    if let Some((first, last)) = range {
        let spread = last.duration_since(first);
        let now = tokio::time::Instant::now();
        if delayed_sources > 0
            && spread > Duration::from_millis(config.max_skew_ms)
            && last_skew_warning.is_none_or(|at| now.duration_since(at) >= Duration::from_secs(60))
        {
            tracing::warn!(
                stage = stage.as_str(),
                sources = count,
                delayed_sources,
                max_concurrent_scrapes = config.max_concurrent_scrapes,
                observed_skew_ms = spread.as_secs_f64() * 1000.0,
                max_skew_ms = config.max_skew_ms,
                "scrape concurrency delayed engine pressure samples; a snapshot spanning these starts would exceed max_skew_ms"
            );
            *last_skew_warning = Some(now);
        }
    }
}

impl Collector {
    async fn collect_round(
        self: &Arc<Self>,
        stage: PressureStage,
        registry: Arc<WorkerRegistry>,
        last_skew_warning: &mut Option<tokio::time::Instant>,
    ) {
        self.reconcile_workers(stage, &registry);
        let config = self.config.stage(stage);
        let mut groups: BTreeMap<(String, Option<String>), Vec<PressureMapping>> = BTreeMap::new();
        for mapping in &config.mappings {
            groups
                .entry((mapping.metrics_url.clone(), mapping.auth_token_env.clone()))
                .or_default()
                .push(mapping.clone());
        }
        let scrapes = groups.into_iter().map(|((url, auth), mappings)| {
            let group = ScrapeGroup {
                url,
                auth,
                mappings,
            };
            self.clone().collect_group(stage, registry.clone(), group)
        });
        run_scrapes(stage, config, last_skew_warning, scrapes).await;
    }

    async fn collect_group(
        self: Arc<Self>,
        stage: PressureStage,
        registry: Arc<WorkerRegistry>,
        group: ScrapeGroup,
    ) -> Option<Instant> {
        let config = self.config.stage(stage);
        let started = Instant::now();
        let tickets: Vec<_> = {
            let mut store = self.store.lock();
            group
                .mappings
                .into_iter()
                .filter_map(|mapping| {
                    let key = EngineKey {
                        stage,
                        endpoint: mapping.inference_endpoint.clone(),
                        rank: mapping.dp_rank,
                    };
                    store.begin(&key, started).map(|ticket| (mapping, ticket))
                })
                .collect()
        };
        if tickets.is_empty() {
            return None;
        }
        let response = tokio::time::timeout(
            Duration::from_millis(config.timeout_ms),
            self.fetch(&group.url, group.auth.as_deref(), config.max_response_bytes),
        )
        .await
        .unwrap_or(Err(InvalidReason::Timeout));
        let completed = Instant::now();
        // A delayed executor can observe an already-ready response after the
        // deadline. Classify that observation as a timeout in both storage and
        // scrape metrics, even if the async timeout selected the response.
        let response =
            if completed.duration_since(started) > Duration::from_millis(config.timeout_ms) {
                Err(InvalidReason::Timeout)
            } else {
                response
            };
        // Reconcile again before publishing: a response for a replaced Arc must not land.
        self.reconcile_workers(stage, &registry);
        let index = response.as_ref().map(|body| {
            SeriesIndex::new(
                body,
                tickets.iter().map(|(mapping, _)| mapping),
                config.collect_queue,
            )
        });
        let mut published_usage = false;
        for (mapping, ticket) in tickets {
            let result = index
                .as_ref()
                .map_err(|reason| **reason)
                .and_then(|series| {
                    let usage = series.usage(stage, &mapping)?;
                    let queue = if config.collect_queue {
                        series.queue(stage, &mapping)
                    } else {
                        Err(InvalidReason::Off)
                    };
                    Ok((usage, queue))
                });
            let reason = result
                .as_ref()
                .err()
                .map_or("valid", |reason| reason.as_str());
            let valid = result.is_ok();
            let accepted = self.store.lock().publish_observation(
                ticket,
                completed,
                &mapping.expected_layout_fingerprint,
                result,
            );
            published_usage |= accepted && valid;
            metrics::counter!("vllm_router_engine_pressure_scrapes_total",
                "stage" => stage.as_str(), "result" => if accepted { reason } else { "superseded" })
            .increment(1);
        }
        metrics::histogram!("vllm_router_engine_pressure_scrape_duration_seconds",
            "stage" => stage.as_str())
        .record(completed.duration_since(started).as_secs_f64());
        published_usage.then_some(started)
    }

    fn reconcile_workers(&self, stage: PressureStage, registry: &WorkerRegistry) {
        // Snapshot readers share this mutex. Scan the registry before taking it.
        let workers = self.bound_workers(stage, registry);
        self.store.lock().reconcile(stage, &workers);
    }

    fn bound_workers(
        &self,
        stage: PressureStage,
        registry: &WorkerRegistry,
    ) -> Vec<Arc<dyn Worker>> {
        registry
            .get_all()
            .into_iter()
            .filter(|worker| {
                super::store::stage_matches(stage, worker.as_ref())
                    && self.config.stage(stage).mappings.iter().any(|mapping| {
                        mapping.inference_endpoint == worker.base_url()
                            && mapping.dp_rank == worker.dp_rank()
                    })
            })
            .collect()
    }

    async fn fetch(
        &self,
        url: &str,
        auth: Option<&str>,
        limit: usize,
    ) -> Result<String, InvalidReason> {
        let mut request = self.client.get(url);
        if let Some(name) = auth {
            let token = std::env::var(name).map_err(|_| InvalidReason::ScrapeFailed)?;
            if token.is_empty() {
                return Err(InvalidReason::ScrapeFailed);
            }
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .map_err(|_| InvalidReason::ScrapeFailed)?;
        if !response.status().is_success() {
            return Err(InvalidReason::ScrapeFailed);
        }
        if response
            .content_length()
            .is_some_and(|size| size > limit as u64)
        {
            return Err(InvalidReason::ResponseTooLarge);
        }
        let mut body = Vec::new();
        let mut chunks = response.bytes_stream();
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.map_err(|_| InvalidReason::ScrapeFailed)?;
            if chunk.len() > limit.saturating_sub(body.len()) {
                return Err(InvalidReason::ResponseTooLarge);
            }
            body.extend_from_slice(&chunk);
        }
        String::from_utf8(body).map_err(|_| InvalidReason::MalformedResponse)
    }
}

impl Drop for EnginePressureRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
