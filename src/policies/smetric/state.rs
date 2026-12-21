//! Per-model prefix trees, per-worker prefill state, rolling P90 throughput
//! estimation, cost-model scoring, background LRU eviction, and worker removal.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use parking_lot::{Condvar, Mutex, RwLock};
use tracing::{debug, warn};

use super::config::SMetricConfig;
use super::prompt::RoutingPrompt;
use super::request::SMetricGuard;
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use crate::policies::normalize_model_key;
use crate::tree::Tree;

/// Characters per token used for HTTP text-tree routing.
pub(super) const CHARS_PER_TOKEN: f64 = 4.0;
/// Cache-affinity evidence threshold: a warm worker must hold more than 50% of
/// the request's expected reusable history to claim session stickiness.
pub(super) const HIT_RATIO: f64 = 0.5;
/// Multiplicative slack applied to the TTFT budget (`queued / rate <= SLACK * budget`).
pub(super) const SLACK: f64 = 1.0;
pub(super) const RATE_WINDOW: usize = 64;
pub(super) const RATE_MIN_SAMPLES: usize = 8;
/// Rolling P90 tracks peak prefill throughput and avoids the flapping trap
/// where congestion-depressed mean/median rates trigger unnecessary migration.
pub(super) const RATE_QUANTILE: f64 = 0.9;
/// Safety ceiling on single-request prefill cost so `pending` cannot saturate `u64::MAX`.
pub(super) const MAX_PREFILL_COST: f64 = (1u64 << 50) as f64;
/// Maximum prompt characters retained per request in `SMetricGuard` and inserted
/// into the prefix tree (128 Ki chars).
pub(super) const MAX_COMMIT_CHARS: usize = 131_072;

/// Prefill cost in linear-token equivalents: `n + n * (L - n / 2) / L_eq`
/// when `attention_crossover_tokens > 0`, or pure linear `n` when `0`.
pub(super) fn prefill_cost(attention_crossover_tokens: f64, len: f64, hit: f64) -> f64 {
    let new = (len - hit).max(0.0);
    let raw = if attention_crossover_tokens > 0.0 {
        new + new * (len - new / 2.0) / attention_crossover_tokens
    } else {
        new
    };
    raw.clamp(0.0, MAX_PREFILL_COST)
}

/// Effective TTFT budget in seconds for a prompt of `len` tokens.
pub(super) fn ttft_budget_secs(config: &SMetricConfig, len: f64) -> f64 {
    config.ttft_slo_secs + config.ttft_slo_secs_per_1k_tokens * (len / 1000.0)
}

/// Query one worker tenant's matched prompt character count in the per-model
/// prefix tree, stripping the disjoint format/scope namespace prefix.
pub(super) fn prefix_match(
    trees: &DashMap<String, Arc<Tree>>,
    model_key: &str,
    tenant: &str,
    scoped_text: &str,
    prefix_chars: usize,
) -> usize {
    trees
        .get(model_key)
        .map(|tree| {
            tree.prefix_match_tenant_char_count(scoped_text, tenant)
                .saturating_sub(prefix_chars)
        })
        .unwrap_or(0)
}

#[derive(Debug, Default)]
pub(super) struct RateHistory {
    pub(super) samples: VecDeque<f64>,
    pub(super) rate: Option<f64>,
}

impl RateHistory {
    pub(super) fn record(&mut self, rate: f64) {
        if !rate.is_finite() || rate <= 0.0 {
            return;
        }
        if self.samples.len() == RATE_WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(rate);
        if self.samples.len() >= RATE_MIN_SAMPLES {
            let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            let idx = ((sorted.len() - 1) as f64 * RATE_QUANTILE).round() as usize;
            self.rate = Some(sorted[idx]);
        }
    }
}

pub(super) struct WorkerState {
    worker: Weak<dyn Worker>,
    worker_id: usize,
    model_key: Arc<str>,
    pub(super) tenant: Arc<str>,
    trees: Arc<DashMap<String, Arc<Tree>>>,
    retired: Arc<RwLock<HashMap<usize, Weak<dyn Worker>>>>,
    flush_epoch: Arc<AtomicU64>,
    eviction: Arc<EvictionController>,
    max_tree_size: usize,
    commit_lock: Mutex<()>,
    pub(super) pending: AtomicU64,
    pub(super) rates: Mutex<RateHistory>,
    learn_rate: bool,
}

impl fmt::Debug for WorkerState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerState")
            .field("model_key", &self.model_key)
            .field("tenant", &self.tenant)
            .field("pending", &self.pending.load(Ordering::Relaxed))
            .field("max_tree_size", &self.max_tree_size)
            .finish()
    }
}

impl WorkerState {
    pub(super) fn reserve_pending(&self, work: u64) {
        let _ = self
            .pending
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                Some(p.saturating_add(work))
            });
    }

    pub(super) fn release_pending(&self, work: u64) {
        let _ = self
            .pending
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                Some(p.saturating_sub(work))
            });
    }

    pub(super) fn record_rate_sample(&self, work: u64, elapsed: Duration) {
        if self.learn_rate && work > 0 && !elapsed.is_zero() {
            self.rates
                .lock()
                .record(work as f64 / elapsed.as_secs_f64());
        }
    }

    pub(super) fn commit_prefix(&self, admitted_epoch: u64, scoped_text: &str) {
        if self.max_tree_size == 0 || scoped_text.is_empty() {
            return;
        }
        if self.flush_epoch.load(Ordering::Acquire) != admitted_epoch {
            return;
        }
        let scoped_chars = scoped_text.chars().count();
        let wake_eviction = {
            let retired = self.retired.read();
            if self.worker.strong_count() == 0
                || retired.contains_key(&self.worker_id)
                || self.flush_epoch.load(Ordering::Acquire) != admitted_epoch
            {
                return;
            }
            if self.eviction.interval_secs > 0 {
                self.eviction.ensure_started();
            }
            let running = self.eviction.is_running();
            let cap = if running {
                self.max_tree_size.saturating_mul(2)
            } else {
                self.max_tree_size
            };
            let _commit = self.commit_lock.lock();
            let existing_tree = self
                .trees
                .get(self.model_key.as_ref())
                .map(|t| Arc::clone(&t));
            let tenant_chars = existing_tree
                .as_ref()
                .and_then(|tree| tree.tenant_char_count.get(self.tenant.as_ref()).map(|v| *v))
                .unwrap_or(0);
            let post_chars = tenant_chars.saturating_add(scoped_chars);
            if post_chars <= cap {
                let tree = existing_tree.unwrap_or_else(|| {
                    self.trees
                        .entry(self.model_key.to_string())
                        .or_insert_with(|| Arc::new(Tree::new()))
                        .clone()
                });
                tree.insert(scoped_text, &self.tenant);
            }
            running && post_chars >= self.max_tree_size
        };
        if wake_eviction {
            self.eviction.wake();
        }
    }
}

struct RunningGuard(Arc<AtomicBool>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct EvictionSignal {
    stopped: bool,
    wake_requested: bool,
}

struct EvictionStop {
    state: Mutex<EvictionSignal>,
    cvar: Condvar,
}

impl fmt::Debug for EvictionStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.try_lock();
        f.debug_struct("EvictionStop")
            .field("stopped", &state.as_ref().map(|s| s.stopped))
            .field("wake_requested", &state.as_ref().map(|s| s.wake_requested))
            .finish()
    }
}

pub(super) struct EvictionController {
    interval_secs: u64,
    max_tree_size: usize,
    trees: Weak<DashMap<String, Arc<Tree>>>,
    running: Arc<AtomicBool>,
    stop: Arc<EvictionStop>,
    pub(super) handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl fmt::Debug for EvictionController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvictionController")
            .field("interval_secs", &self.interval_secs)
            .field("max_tree_size", &self.max_tree_size)
            .field("running", &self.running.load(Ordering::Relaxed))
            .field("has_handle", &self.handle.try_lock().map(|h| h.is_some()))
            .finish()
    }
}

impl EvictionController {
    fn new(config: &SMetricConfig, trees: &Arc<DashMap<String, Arc<Tree>>>) -> Self {
        Self {
            interval_secs: config.eviction_interval_secs,
            max_tree_size: config.max_tree_size,
            trees: Arc::downgrade(trees),
            running: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(EvictionStop {
                state: Mutex::new(EvictionSignal {
                    stopped: false,
                    wake_requested: false,
                }),
                cvar: Condvar::new(),
            }),
            handle: Mutex::new(None),
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub(super) fn wake(&self) {
        let mut state = self.stop.state.lock();
        if !state.stopped && !state.wake_requested {
            state.wake_requested = true;
            self.stop.cvar.notify_one();
        }
    }

    fn ensure_started(&self) {
        if self.interval_secs == 0 || self.running.load(Ordering::Acquire) {
            return;
        }
        let mut handle_slot = self.handle.lock();
        if self.running.load(Ordering::Acquire)
            || handle_slot.is_some()
            || self.stop.state.lock().stopped
        {
            return;
        }
        let stop_bg = Arc::clone(&self.stop);
        let running_bg = Arc::clone(&self.running);
        let eviction_trees = self.trees.clone();
        let max_size = self.max_tree_size;
        let interval = Duration::from_secs(self.interval_secs);
        // Set before spawn so an early exit in the child thread never races ahead of this store.
        self.running.store(true, Ordering::Release);
        match std::thread::Builder::new()
            .name("smetric-eviction".into())
            .spawn(move || {
                let _running = RunningGuard(running_bg);
                let mut state = stop_bg.state.lock();
                loop {
                    if state.stopped {
                        break;
                    }
                    let Some(deadline) = Instant::now().checked_add(interval) else {
                        warn!(
                            interval_secs = interval.as_secs(),
                            "SMetric eviction deadline overflowed Instant; stopping background eviction thread"
                        );
                        break;
                    };
                    while !state.stopped && !state.wake_requested {
                        if stop_bg.cvar.wait_until(&mut state, deadline).timed_out() {
                            break;
                        }
                    }
                    if state.stopped {
                        break;
                    }
                    state.wake_requested = false;
                    // Release mutex during eviction so Drop can signal without blocking.
                    drop(state);
                    let Some(trees) = eviction_trees.upgrade() else {
                        break;
                    };
                    // Snapshot Arc<Tree> handles so DashMap shard locks are not held across eviction.
                    let snapshot: Vec<Arc<Tree>> = trees
                        .iter()
                        .map(|entry| Arc::clone(entry.value()))
                        .collect();
                    for tree in snapshot {
                        if stop_bg.state.lock().stopped {
                            return;
                        }
                        tree.evict_tenant_by_size(max_size);
                    }
                    state = stop_bg.state.lock();
                }
            }) {
            Ok(handle) => {
                *handle_slot = Some(handle);
            }
            Err(err) => {
                self.running.store(false, Ordering::Release);
                warn!(error = %err, "Failed to spawn SMetric background eviction thread");
            }
        }
    }

    fn shutdown(&self) {
        let handle = {
            let mut handle_slot = self.handle.lock();
            {
                let mut state = self.stop.state.lock();
                state.stopped = true;
                self.stop.cvar.notify_all();
            }
            self.running.store(false, Ordering::Release);
            handle_slot.take()
        };
        if let Some(handle) = handle {
            if tokio::runtime::Handle::try_current().is_ok() {
                drop(handle);
            } else {
                let _ = handle.join();
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    idx: usize,
    hit: f64,
    cost: u64,
    queued: u64,
    score: u64,
    meets: bool,
    rate: Option<f64>,
    can_sample: bool,
    used_tree: bool,
}

pub(super) struct SMetricState {
    config: SMetricConfig,
    pub(super) trees: Arc<DashMap<String, Arc<Tree>>>,
    pub(super) states: DashMap<usize, Arc<WorkerState>>,
    pub(super) retired: Arc<RwLock<HashMap<usize, Weak<dyn Worker>>>>,
    pub(super) flush_epoch: Arc<AtomicU64>,
    round_robin: AtomicUsize,
    pub(super) fallback_warnings: AtomicU8,
    pub(super) eviction: Arc<EvictionController>,
}

impl fmt::Debug for SMetricState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SMetricState")
            .field("config", &self.config)
            .field("tracked_workers", &self.states.len())
            .field("model_trees", &self.trees.len())
            .field("flush_epoch", &self.flush_epoch.load(Ordering::Relaxed))
            .finish()
    }
}

impl SMetricState {
    pub(super) fn new(config: SMetricConfig) -> Self {
        let trees: Arc<DashMap<String, Arc<Tree>>> = Arc::new(DashMap::new());
        let eviction = Arc::new(EvictionController::new(&config, &trees));

        Self {
            config,
            trees,
            states: DashMap::new(),
            retired: Arc::new(RwLock::new(HashMap::new())),
            flush_epoch: Arc::new(AtomicU64::new(0)),
            round_robin: AtomicUsize::new(0),
            fallback_warnings: AtomicU8::new(0),
            eviction,
        }
    }

    pub(super) fn config(&self) -> &SMetricConfig {
        &self.config
    }

    pub(super) fn instance_id(worker: &Arc<dyn Worker>) -> usize {
        Arc::as_ptr(worker) as *const () as usize
    }

    pub(super) fn tenant_key(worker: &Arc<dyn Worker>) -> String {
        format!("{}#{:x}", worker.url(), Self::instance_id(worker))
    }

    pub(super) fn select_prefill(
        &self,
        workers: &[Arc<dyn Worker>],
        prompt: &RoutingPrompt,
        loads: Option<&[usize]>,
        colocated: bool,
        is_streaming: bool,
    ) -> Option<(usize, SMetricGuard)> {
        if workers.is_empty() {
            return None;
        }
        let total_chars = prompt.total_chars;
        let len = total_chars as f64 / CHARS_PER_TOKEN;
        let scoped_prompt =
            prompt.scoped_tree_text_capped(self.config.max_tree_size, MAX_COMMIT_CHARS);
        let effective_cap = scoped_prompt.as_ref().map_or(0, |(_, _, cap)| *cap);
        let history =
            prompt.est_hit_chars.min(total_chars).min(effective_cap) as f64 / CHARS_PER_TOKEN;
        let can_write_tree = scoped_prompt.is_some() && total_chars > 0;
        let can_sample_tree =
            can_write_tree && !prompt.is_prompt_echo && total_chars <= effective_cap;

        let retired = self.retired.read();
        let admitted_epoch = self.flush_epoch.load(Ordering::Acquire);
        let budget = ttft_budget_secs(&self.config, len);
        let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % workers.len();
        let mut min: Option<Candidate> = None;
        let mut prev: Option<Candidate> = None;
        let mut any_meets_ttft = false;

        for offset in 0..workers.len() {
            let idx = (start + offset) % workers.len();
            let worker = &workers[idx];
            let worker_id = Self::instance_id(worker);
            if retired.contains_key(&worker_id) || !worker.is_available() {
                continue;
            }
            let state = self.states.get(&worker_id);
            let (hit, can_sample, used_tree) =
                if let Some((ref scoped, prefix_chars, _)) = scoped_prompt {
                    let matched_chars = state
                        .as_ref()
                        .map(|s| {
                            prefix_match(
                                &self.trees,
                                s.model_key.as_ref(),
                                &s.tenant,
                                scoped,
                                prefix_chars,
                            )
                        })
                        .unwrap_or(0);
                    let hit = (matched_chars as f64 / CHARS_PER_TOKEN).min(len);
                    (hit, can_sample_tree, can_write_tree)
                } else {
                    (0.0, false, false)
                };

            let cost = prefill_cost(self.config.attention_crossover_tokens, len, hit).ceil() as u64;
            let prev_pending = state
                .as_ref()
                .map_or(0, |s| s.pending.load(Ordering::Acquire));
            let queued = prev_pending.saturating_add(cost);
            let rate = self
                .config
                .prefill_rate
                .or_else(|| state.as_ref().and_then(|s| s.rates.lock().rate));
            let meets = rate.is_none_or(|rate| (queued as f64) / rate <= SLACK * budget);
            any_meets_ttft |= meets;

            let inflight = loads
                .and_then(|ls| ls.get(idx).copied())
                .unwrap_or_else(|| worker.load()) as u64;
            let score = if colocated {
                let effective_inflight = if prev_pending > 0 {
                    inflight.max(1)
                } else {
                    inflight
                };
                queued.max(1).saturating_mul(effective_inflight)
            } else {
                queued
            };

            let candidate = Candidate {
                idx,
                hit,
                cost,
                queued,
                score,
                meets,
                rate,
                can_sample,
                used_tree,
            };

            if min.is_none_or(|b| {
                (!candidate.meets, candidate.score, candidate.queued)
                    < (!b.meets, b.score, b.queued)
            }) {
                min = Some(candidate);
            }
            if history > 0.0
                && candidate.hit > HIT_RATIO * history
                && prev.is_none_or(|b| {
                    candidate
                        .meets
                        .cmp(&b.meets)
                        .then_with(|| candidate.hit.total_cmp(&b.hit))
                        .then_with(|| b.queued.cmp(&candidate.queued))
                        .then_with(|| b.score.cmp(&candidate.score))
                        .is_gt()
                })
            {
                prev = Some(candidate);
            }
        }

        let chosen = match prev {
            Some(p) if prompt.allow_cache_affinity && (p.meets || !any_meets_ttft) => p,
            _ => min?,
        };

        let worker = &workers[chosen.idx];
        let est_prefill = (!is_streaming)
            .then(|| {
                chosen
                    .rate
                    .filter(|&r| r > 0.0 && chosen.cost > 0)
                    .and_then(|r| {
                        let cap = (budget * 4.0).clamp(5.0, 300.0);
                        Duration::try_from_secs_f64((chosen.queued as f64 / r).clamp(0.001, cap))
                            .ok()
                    })
            })
            .flatten();

        // Acquire or create `WorkerState` while still holding the `retired` read guard so a
        // concurrent `on_worker_removed` cannot remove from `states` before this call inserts.
        let worker_state = self.get_or_create_state(worker);
        let commit_text = if chosen.used_tree {
            scoped_prompt.map(|(scoped_text, _, _)| scoped_text)
        } else {
            None
        };
        let guard = SMetricGuard::new(
            worker_state,
            admitted_epoch,
            chosen.cost,
            chosen.can_sample,
            prompt.is_prompt_echo,
            is_streaming,
            est_prefill,
            commit_text,
        );
        drop(retired);

        debug!(
            worker_url = worker.url(),
            model = worker.model_id(),
            format = prompt.format.discriminator(),
            hit_tokens = chosen.hit,
            cost = chosen.cost,
            queued = chosen.queued,
            meets_ttft = chosen.meets,
            colocated,
            "SMetric selected worker"
        );
        worker.increment_processed();
        RouterMetrics::record_processed_request(worker.url());
        RouterMetrics::record_policy_decision("smetric", worker.url());
        Some((chosen.idx, guard))
    }

    pub(super) fn get_or_create_state(&self, worker: &Arc<dyn Worker>) -> Arc<WorkerState> {
        let worker_id = Self::instance_id(worker);
        self.states
            .get(&worker_id)
            .map(|s| Arc::clone(&s))
            .unwrap_or_else(|| {
                self.states
                    .entry(worker_id)
                    .or_insert_with(|| {
                        Arc::new(WorkerState {
                            worker: Arc::downgrade(worker),
                            worker_id,
                            model_key: Arc::from(normalize_model_key(worker.model_id())),
                            tenant: Arc::from(Self::tenant_key(worker)),
                            trees: Arc::clone(&self.trees),
                            retired: Arc::clone(&self.retired),
                            flush_epoch: Arc::clone(&self.flush_epoch),
                            eviction: Arc::clone(&self.eviction),
                            max_tree_size: self.config.max_tree_size,
                            commit_lock: Mutex::new(()),
                            pending: AtomicU64::new(0),
                            rates: Mutex::new(RateHistory::default()),
                            learn_rate: self.config.prefill_rate.is_none(),
                        })
                    })
                    .clone()
            })
    }

    pub(super) fn balance_least_inflight(
        &self,
        workers: &[Arc<dyn Worker>],
        route: &str,
        loads: Option<&[usize]>,
    ) -> Option<usize> {
        if workers.is_empty() {
            return None;
        }
        let retired = self.retired.read();
        let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % workers.len();
        let idx = (0..workers.len())
            .map(|offset| (start + offset) % workers.len())
            .filter(|&idx| {
                !retired.contains_key(&Self::instance_id(&workers[idx]))
                    && workers[idx].is_available()
            })
            .min_by_key(|&idx| {
                loads
                    .and_then(|ls| ls.get(idx).copied())
                    .unwrap_or_else(|| workers[idx].load())
            })?;
        drop(retired);

        let path = route.split('?').next().unwrap_or(route);
        let (input_kind, category_bit) = match path {
            "/v1/chat/completions" => ("non-text or unsupported chat", 1u8),
            "/v1/completions" => ("batched, suffixed, or token-ID completion", 2u8),
            "/generate" => ("batched, suffixed, or token-ID generate", 4u8),
            _ => ("unsupported endpoint or missing JSON prompt", 8u8),
        };
        if self
            .fallback_warnings
            .fetch_or(category_bit, Ordering::Relaxed)
            & category_bit
            == 0
        {
            warn!(
                route = path,
                input = input_kind,
                fallback = "least_inflight",
                worker_url = workers[idx].url(),
                "SMetric does not support this input; falling back to least-inflight balancing (cache affinity disabled)"
            );
        } else {
            debug!(
                route = path,
                input = input_kind,
                fallback = "least_inflight",
                worker_url = workers[idx].url(),
                "SMetric fallback to least-inflight"
            );
        }

        workers[idx].increment_processed();
        RouterMetrics::record_processed_request(workers[idx].url());
        RouterMetrics::record_policy_decision("smetric", workers[idx].url());
        Some(idx)
    }

    pub(super) fn on_worker_removed(&self, worker: &Arc<dyn Worker>) {
        let worker_id = Self::instance_id(worker);
        let tenant = Self::tenant_key(worker);
        let current_model_key = normalize_model_key(worker.model_id());

        let removed_state = {
            let mut retired = self.retired.write();
            retired.retain(|_, weak| weak.strong_count() > 0);
            retired.insert(worker_id, Arc::downgrade(worker));
            self.states.remove(&worker_id).map(|(_, s)| s)
        };

        let remove_from_model = |model_key: &str| {
            let tree = self.trees.get(model_key).map(|entry| Arc::clone(&entry));
            if let Some(tree) = tree {
                tree.remove_tenant(&tenant);
                let _retired = self.retired.write();
                self.trees.remove_if(model_key, |_, current| {
                    Arc::ptr_eq(current, &tree) && current.tenant_char_count.is_empty()
                });
            }
        };
        remove_from_model(current_model_key);
        if let Some(state) = removed_state.filter(|s| s.model_key.as_ref() != current_model_key) {
            remove_from_model(state.model_key.as_ref());
        }
    }

    pub(super) fn on_cache_flushed(&self) {
        let _retired = self.retired.write();
        self.flush_epoch.fetch_add(1, Ordering::AcqRel);
        self.trees.clear();
    }

    pub(super) fn reset(&self) {
        let mut retired = self.retired.write();
        self.flush_epoch.fetch_add(1, Ordering::AcqRel);
        retired.clear();
        self.states.clear();
        self.trees.clear();
        self.round_robin.store(0, Ordering::Relaxed);
        self.fallback_warnings.store(0, Ordering::Relaxed);
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn test_matched_chars(
        &self,
        worker: &Arc<dyn Worker>,
        prompt: &RoutingPrompt,
    ) -> usize {
        let Some((scoped, prefix_chars, _)) =
            prompt.scoped_tree_text_capped(usize::MAX, usize::MAX)
        else {
            return 0;
        };
        prefix_match(
            &self.trees,
            normalize_model_key(worker.model_id()),
            &Self::tenant_key(worker),
            &scoped,
            prefix_chars,
        )
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn test_set_eviction_running(&self, running: bool) {
        self.eviction.running.store(running, Ordering::Release);
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn test_insert_raw_for_eviction(
        &self,
        worker: &Arc<dyn Worker>,
        prompt: &RoutingPrompt,
    ) {
        if let Some((scoped, _, _)) = prompt.scoped_tree_text_capped(usize::MAX, usize::MAX) {
            let model_key = normalize_model_key(worker.model_id()).to_string();
            let tree = self
                .trees
                .entry(model_key)
                .or_insert_with(|| Arc::new(Tree::new()))
                .clone();
            tree.insert(&scoped, &Self::tenant_key(worker));
            self.eviction.ensure_started();
        }
    }
}

impl Drop for SMetricState {
    fn drop(&mut self) {
        self.eviction.shutdown();
    }
}
