//! SMetric: session-centric, SLO-aware routing with a prefill-work fallback.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Weak};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use tracing::{debug, warn};

use super::RoutingContext;
use crate::config::SMetricConfig;
use crate::core::Worker;
use crate::kv_index::{CacheKey, RoutableTarget, StorageTier, TierMatch, WorkerKvInfo};
use crate::metrics::RouterMetrics;
use crate::protocols::spec::{CacheIdentity, RoutingPrompt};
use crate::tree::Tree;

/// Characters per token used when KV token IDs are absent (HTTP text routing).
const CHARS_PER_TOKEN: f64 = 4.0;
/// Cache-affinity evidence threshold: a warm worker must hold more than 50% of
/// the request's expected reusable history to claim session stickiness.
const HIT_RATIO: f64 = 0.5;
const RATE_WINDOW: usize = 64;
const RATE_MIN_SAMPLES: usize = 8;
/// Rolling P90 tracks peak prefill throughput and avoids the flapping trap
/// where congestion-depressed mean/median rates trigger unnecessary migration.
const RATE_QUANTILE: f64 = 0.9;
/// Safety ceiling on single-request prefill cost so `pending` cannot saturate `u64::MAX`.
const MAX_PREFILL_COST: f64 = (1u64 << 50) as f64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefixMatch {
    Unmanaged,
    Unavailable,
    Bound { tokens: usize, can_sample: bool },
}

pub(super) fn prefix_match(
    target: &RoutableTarget,
    matches: &[TierMatch],
    input_tokens: usize,
    block_size: u32,
    ready: bool,
    cold_miss_verified: bool,
) -> PrefixMatch {
    if !ready && !cold_miss_verified {
        return PrefixMatch::Unavailable;
    }
    let block_size = block_size as usize;
    if input_tokens == 0 || block_size == 0 {
        return PrefixMatch::Bound {
            tokens: 0,
            can_sample: false,
        };
    }
    if !ready {
        return PrefixMatch::Bound {
            tokens: 0,
            can_sample: cold_miss_verified,
        };
    }
    let device_blocks = matches
        .iter()
        .filter(|hit| hit.target == *target && hit.tier == StorageTier::Device)
        .flat_map(|hit| hit.segments.iter())
        .filter(|(start, _)| *start == 0)
        .map(|(_, end)| *end as usize)
        .max()
        .unwrap_or(0);
    let offloaded_hit = matches
        .iter()
        .filter(|hit| hit.target == *target && hit.tier != StorageTier::Device)
        .flat_map(|hit| hit.segments.iter())
        .any(|&(start, end)| start as usize <= device_blocks && end as usize > device_blocks);
    let tokens = device_blocks.min(input_tokens.saturating_sub(1) / block_size) * block_size;
    PrefixMatch::Bound {
        tokens,
        can_sample: cold_miss_verified && !offloaded_hit,
    }
}

#[derive(Debug)]
pub(super) struct SMetricStrategy {
    config: SMetricConfig,
    trees: Arc<DashMap<String, Arc<Tree>>>,
    round_robin: AtomicUsize,
    states: DashMap<usize, Arc<WorkerState>>,
    retired: Arc<RwLock<HashMap<usize, Weak<dyn Worker>>>>,
    fallback_warnings: AtomicU8,
    eviction_shutdown: Option<mpsc::Sender<()>>,
    eviction_handle: Option<std::thread::JoinHandle<()>>,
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

impl SMetricStrategy {
    fn instance_id(worker: &Arc<dyn Worker>) -> usize {
        Arc::as_ptr(worker) as *const () as usize
    }

    fn tenant_key(worker: &Arc<dyn Worker>) -> String {
        format!("{}#{:x}", worker.url(), Self::instance_id(worker))
    }

    pub(super) fn binding_target(
        worker: &dyn Worker,
        info: Option<&WorkerKvInfo>,
    ) -> Option<(RoutableTarget, CacheKey)> {
        let info = info?;
        let rank = crate::backend::parse_dp_rank(worker.url())
            .or_else(|| worker.dp_rank().and_then(|rank| u32::try_from(rank).ok()))
            .or(info.default_rank)?;
        let key = info.cache_key.as_ref()?;
        if key.block_size == 0
            || info.block_size != Some(key.block_size)
            || !info.ranks.contains(&rank)
            || info.instance_id.is_empty()
        {
            return None;
        }
        Some((
            RoutableTarget {
                instance_id: Arc::from(info.instance_id.as_str()),
                dp_rank: rank,
            },
            key.clone(),
        ))
    }

    /// Namespace scoped HTTP prompts inside the worker's single per-model `Tree` using a
    /// disjoint fixed-length prefix so all scopes share one unified `MAX_TREE_SIZE` LRU.
    fn scoped_tree_text(prompt: &RoutingPrompt, route: &str) -> Option<(String, usize)> {
        let route_len = route.chars().count();
        match &prompt.cache_identity {
            CacheIdentity::Shared => Some((format!("0{route}\0{}", prompt.text), route_len + 2)),
            CacheIdentity::Scoped(scope) => Some((
                format!("1{route}\0{scope}\0{}", prompt.text),
                route_len + scope.chars().count() + 3,
            )),
            CacheIdentity::Unknown => None,
        }
    }

    pub fn new(config: SMetricConfig) -> Self {
        let trees: Arc<DashMap<String, Arc<Tree>>> = Arc::new(DashMap::new());
        let (eviction_shutdown, eviction_handle) = if config.eviction_interval_secs == 0 {
            (None, None)
        } else {
            let eviction_trees = Arc::downgrade(&trees);
            let max_size = config.max_tree_size;
            let interval = Duration::from_secs(config.eviction_interval_secs);
            let (shutdown, receiver) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                while matches!(
                    receiver.recv_timeout(interval),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    let Some(trees) = eviction_trees.upgrade() else {
                        break;
                    };
                    // Clone Arc<Tree> handles first so DashMap shard locks are never held across eviction.
                    let snapshot: Vec<Arc<Tree>> = trees
                        .iter()
                        .map(|entry| Arc::clone(entry.value()))
                        .collect();
                    for tree in snapshot {
                        if receiver.try_recv().is_ok() {
                            return;
                        }
                        tree.evict_tenant_by_size(max_size);
                    }
                }
            });
            (Some(shutdown), Some(handle))
        };
        Self {
            config,
            trees,
            states: DashMap::new(),
            retired: Arc::new(RwLock::new(HashMap::new())),
            round_robin: AtomicUsize::new(0),
            fallback_warnings: AtomicU8::new(0),
            eviction_shutdown,
            eviction_handle,
        }
    }

    /// Prefill cost in linear-token equivalents: `n + n * (L - n / 2) / L_eq`
    /// when `attention_crossover_tokens > 0`, or pure linear `n` when `0`.
    fn prefill_cost(&self, len: f64, hit: f64) -> f64 {
        let new = (len - hit).max(0.0);
        let raw = if self.config.attention_crossover_tokens > 0.0 {
            new + new * (len - new / 2.0) / self.config.attention_crossover_tokens
        } else {
            new
        };
        raw.clamp(0.0, MAX_PREFILL_COST)
    }

    fn ttft_budget_secs(&self, len: f64) -> f64 {
        self.config.ttft_slo_secs + self.config.ttft_slo_secs_per_1k_tokens * (len / 1000.0)
    }

    fn select_prefill(
        &self,
        workers: &[Arc<dyn Worker>],
        context: &RoutingContext<'_>,
        event_hits: Option<&[PrefixMatch]>,
    ) -> Option<(usize, RequestTracker)> {
        let prompt = context.prompt.as_ref();
        let input_tokens = context.kv.as_ref().map(|kv| kv.token_ids.len());
        let total_chars = prompt.map_or(0, |p| p.text.chars().count());
        let len = if let Some(n) = input_tokens {
            n as f64
        } else if prompt.is_some() {
            total_chars as f64 / CHARS_PER_TOKEN
        } else {
            return None;
        };
        let chars_to_tokens = if total_chars > 0 {
            len / total_chars as f64
        } else {
            0.0
        };
        // Chat sets `est_hit_chars` through the last assistant turn; `/v1/completions`
        // lacks turn boundaries so `est_hit_chars == total_chars` (cold turns have
        // `hit == 0`, fail `hit > HIT_RATIO * history`, and balance). Token-ID
        // requests without text (`prompt == None`) use `history == len`.
        let history = match prompt {
            Some(p) if total_chars > 0 => p.est_hit_chars.min(total_chars) as f64 * chars_to_tokens,
            _ => len,
        };
        let tree_allowed = context.kv.as_ref().is_none_or(|kv| {
            kv.allow_credit
                && kv.cache_salt.is_none_or(str::is_empty)
                && kv.lora_name.is_none_or(str::is_empty)
        });
        let scoped_prompt = prompt
            .filter(|_| tree_allowed)
            .and_then(|p| Self::scoped_tree_text(p, context.route));
        let can_write_tree = scoped_prompt.is_some() && prompt.is_some_and(|p| !p.text.is_empty());

        let retired = self.retired.read();
        let budget = self.ttft_budget_secs(len);
        let loads = context.loads;
        let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % workers.len().max(1);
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
            let (hit, can_sample, used_tree) = match event_hits.map(|hits| hits[idx]) {
                Some(PrefixMatch::Bound { tokens, can_sample }) => {
                    (tokens as f64, can_sample && input_tokens != Some(0), false)
                }
                Some(PrefixMatch::Unavailable) => (0.0, false, false),
                Some(PrefixMatch::Unmanaged) | None => {
                    if let Some((ref scoped, prefix_chars)) = scoped_prompt {
                        let tree_chars = state
                            .as_ref()
                            .and_then(|s| {
                                self.trees.get(s.model_key.as_ref()).map(|tree| {
                                    tree.prefix_match_tenant_char_count(scoped, &s.tenant)
                                        .saturating_sub(prefix_chars)
                                })
                            })
                            .unwrap_or(0);
                        let hit = (tree_chars as f64 * chars_to_tokens).min(len);
                        (hit, input_tokens != Some(0), can_write_tree)
                    } else {
                        (0.0, false, false)
                    }
                }
            };
            let cost = self.prefill_cost(len, hit).ceil() as u64;
            let queued = state
                .as_ref()
                .map_or(0, |s| s.pending.load(Ordering::Acquire))
                .saturating_add(cost);
            let rate = self
                .config
                .prefill_rate
                .or_else(|| state.as_ref().and_then(|s| s.rates.lock().rate));
            let meets = rate.is_none_or(|rate| (queued as f64) / rate <= budget);
            any_meets_ttft |= meets;
            let inflight = loads.map_or_else(|| worker.load(), |loads| loads[idx]) as u64;
            // Floor `queued` at 1 so a full cache hit (`cost == 0`) does not zero out
            // decode load on a busy worker, while idle workers (`inflight == 0`) still tie at 0.
            let score = if context.colocated {
                queued.max(1).saturating_mul(inflight)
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
            if candidate.hit > HIT_RATIO * history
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
            Some(p) if context.allow_affinity && (p.meets || !any_meets_ttft) => p,
            _ => min?,
        };

        let worker = &workers[chosen.idx];
        let est_prefill = chosen
            .rate
            .filter(|&r| r > 0.0 && chosen.cost > 0)
            .and_then(|r| {
                let cap = (budget * 4.0).clamp(5.0, 300.0);
                Duration::try_from_secs_f64((chosen.queued as f64 / r).clamp(0.001, cap)).ok()
            });
        // Create or fetch `WorkerState` while still holding the `retired` read guard so
        // concurrent `on_worker_removed` cannot clear `states` before this call inserts it.
        let mut tracker = self.track(worker, chosen.cost);
        drop(retired);

        worker.increment_processed();
        RouterMetrics::record_processed_request(worker.url());
        RouterMetrics::record_policy_decision("smetric", worker.url());
        tracker.estimated_prefill = est_prefill;
        if chosen.used_tree {
            tracker.commit_text = scoped_prompt.map(|(scoped_text, _)| scoped_text);
        }
        tracker.sample_rate = chosen.can_sample;
        Some((chosen.idx, tracker))
    }

    fn track(&self, worker: &Arc<dyn Worker>, work: u64) -> RequestTracker {
        let worker_id = Self::instance_id(worker);
        let state = self
            .states
            .get(&worker_id)
            .map(|s| s.clone())
            .unwrap_or_else(|| {
                self.states
                    .entry(worker_id)
                    .or_insert_with(|| {
                        Arc::new(WorkerState {
                            worker: Arc::downgrade(worker),
                            worker_id,
                            model_key: Arc::from(super::normalize_model_key(worker.model_id())),
                            tenant: Arc::from(Self::tenant_key(worker)),
                            trees: Arc::clone(&self.trees),
                            retired: Arc::clone(&self.retired),
                            pending: AtomicU64::new(0),
                            rates: Mutex::new(RateHistory::default()),
                            learn_rate: self.config.prefill_rate.is_none(),
                        })
                    })
                    .clone()
            });
        RequestTracker::new(state, work)
    }

    fn balance(
        &self,
        workers: &[Arc<dyn Worker>],
        route: &str,
        loads: Option<&[usize]>,
    ) -> Option<usize> {
        let retired = self.retired.read();
        let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % workers.len().max(1);
        let idx = (0..workers.len())
            .map(|offset| (start + offset) % workers.len())
            .filter(|&idx| {
                !retired.contains_key(&Self::instance_id(&workers[idx]))
                    && workers[idx].is_available()
            })
            .min_by_key(|&idx| loads.map_or_else(|| workers[idx].load(), |ls| ls[idx]))?;
        let (input, category) = match route {
            "/v1/chat/completions" => ("non-text chat", 1),
            "/v1/completions" => ("batched or token-ID prompt", 2),
            _ => ("unsupported endpoint or missing typed prompt", 4),
        };
        if self.fallback_warnings.fetch_or(category, Ordering::Relaxed) & category == 0 {
            warn!(
                route,
                input,
                fallback = "least_inflight",
                worker_url = workers[idx].url(),
                "SMetric does not support this input; falling back to least-inflight balancing (cache affinity disabled)"
            );
        } else {
            debug!(
                route,
                input,
                fallback = "least_inflight",
                worker_url = workers[idx].url(),
                "SMetric does not support this input; falling back to least-inflight balancing (cache affinity disabled)"
            );
        }
        workers[idx].increment_processed();
        RouterMetrics::record_processed_request(workers[idx].url());
        RouterMetrics::record_policy_decision("smetric", workers[idx].url());
        Some(idx)
    }
}

impl Drop for SMetricStrategy {
    fn drop(&mut self) {
        if let Some(shutdown) = self.eviction_shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(handle) = self.eviction_handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Debug, Default)]
struct RateHistory {
    samples: VecDeque<f64>,
    rate: Option<f64>,
}

impl RateHistory {
    fn record(&mut self, rate: f64) {
        if !rate.is_finite() || rate <= 0.0 {
            return;
        }
        if self.samples.len() == RATE_WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(rate);
        if self.samples.len() >= RATE_MIN_SAMPLES {
            let mut sorted: Vec<_> = self.samples.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            self.rate = Some(sorted[((sorted.len() - 1) as f64 * RATE_QUANTILE).round() as usize]);
        }
    }
}

#[derive(Debug)]
pub(crate) struct WorkerState {
    worker: Weak<dyn Worker>,
    worker_id: usize,
    model_key: Arc<str>,
    tenant: Arc<str>,
    trees: Arc<DashMap<String, Arc<Tree>>>,
    retired: Arc<RwLock<HashMap<usize, Weak<dyn Worker>>>>,
    pending: AtomicU64,
    rates: Mutex<RateHistory>,
    learn_rate: bool,
}

impl WorkerState {
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn for_test(worker: &Arc<dyn Worker>) -> Arc<Self> {
        Arc::new(Self {
            worker: Arc::downgrade(worker),
            worker_id: SMetricStrategy::instance_id(worker),
            model_key: Arc::from(super::normalize_model_key(worker.model_id())),
            tenant: Arc::from(SMetricStrategy::tenant_key(worker)),
            trees: Arc::new(DashMap::new()),
            retired: Arc::new(RwLock::new(HashMap::new())),
            pending: AtomicU64::new(0),
            rates: Mutex::new(RateHistory::default()),
            learn_rate: true,
        })
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn test_pending(&self) -> u64 {
        self.pending.load(Ordering::Acquire)
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn test_sample_count(&self) -> usize {
        self.rates.lock().samples.len()
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn test_matched_chars(&self, text: &str) -> usize {
        self.trees.get(self.model_key.as_ref()).map_or(0, |tree| {
            tree.prefix_match_tenant_char_count(text, &self.tenant)
        })
    }
}

/// Own one prefill work reservation, released exactly once on first token,
/// non-streaming timer/completion, or Drop.
#[doc(hidden)]
#[derive(Debug)]
pub struct RequestTracker {
    state: Arc<WorkerState>,
    pub(crate) work: u64,
    work_released: bool,
    started: Instant,
    pub(crate) sample_rate: bool,
    observes_first_token: bool,
    pub(crate) estimated_prefill: Option<Duration>,
    pub(crate) commit_text: Option<String>,
}

impl RequestTracker {
    pub(crate) fn new(state: Arc<WorkerState>, work: u64) -> Self {
        let _ = state
            .pending
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                Some(p.saturating_add(work))
            });
        Self {
            state,
            work,
            work_released: false,
            started: Instant::now(),
            sample_rate: true,
            observes_first_token: true,
            estimated_prefill: None,
            commit_text: None,
        }
    }

    pub(crate) fn without_rate_sample(mut self) -> Self {
        self.sample_rate = false;
        self
    }

    pub(crate) fn without_first_token_observation(mut self) -> Self {
        self.sample_rate = false;
        self.observes_first_token = false;
        self
    }

    pub(crate) fn observes_first_token(&self) -> bool {
        self.observes_first_token
    }

    pub(crate) fn release_pending_without_sample(&mut self) {
        self.finish(None, false);
    }

    pub(crate) fn commit_without_sample(&mut self) {
        self.finish(None, true);
    }

    pub(crate) fn on_first_token(&mut self) {
        self.finish(self.sample_rate.then(|| self.started.elapsed()), true);
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn backdate_for_test(&mut self, delta: Duration) {
        self.started -= delta;
    }

    fn finish(&mut self, elapsed: Option<Duration>, commit: bool) {
        if !std::mem::replace(&mut self.work_released, true) {
            let _ = self
                .state
                .pending
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                    Some(p.saturating_sub(self.work))
                });
            if let Some(d) =
                elapsed.filter(|d| self.state.learn_rate && self.work > 0 && !d.is_zero())
            {
                self.state
                    .rates
                    .lock()
                    .record(self.work as f64 / d.as_secs_f64());
            }
        }
        if commit {
            if let Some(scoped_text) = self.commit_text.take() {
                let retired = self.state.retired.read();
                if self.state.worker.strong_count() > 0
                    && !retired.contains_key(&self.state.worker_id)
                {
                    let tree = self
                        .state
                        .trees
                        .get(self.state.model_key.as_ref())
                        .map(|t| Arc::clone(&t))
                        .unwrap_or_else(|| {
                            self.state
                                .trees
                                .entry(self.state.model_key.to_string())
                                .or_insert_with(|| Arc::new(Tree::new()))
                                .clone()
                        });
                    tree.insert(&scoped_text, &self.state.tenant);
                }
            }
        }
    }
}

impl Drop for RequestTracker {
    fn drop(&mut self) {
        self.finish(None, false);
    }
}

impl SMetricStrategy {
    pub(super) fn on_worker_removed(&self, worker: &Arc<dyn Worker>) {
        let mut retired = self.retired.write();
        retired.retain(|_, worker| worker.strong_count() > 0);
        retired.insert(Self::instance_id(worker), Arc::downgrade(worker));
        self.states.remove(&Self::instance_id(worker));
        let tenant = Self::tenant_key(worker);
        let model_key = super::normalize_model_key(worker.model_id());
        self.trees.remove_if(model_key, |_, tree| {
            tree.remove_tenant(&tenant);
            tree.tenant_char_count.is_empty()
        });
    }

    pub(super) fn with_active_worker<T>(
        &self,
        worker: &dyn Worker,
        bind: impl FnOnce() -> T,
    ) -> Option<T> {
        let id = worker as *const dyn Worker as *const () as usize;
        let retired = self.retired.read();
        if retired.contains_key(&id) {
            None
        } else {
            Some(bind())
        }
    }

    pub(super) fn select_request(
        &self,
        workers: &[Arc<dyn Worker>],
        context: &RoutingContext<'_>,
        hits: Option<&[PrefixMatch]>,
    ) -> Option<(usize, Option<RequestTracker>)> {
        if context.prompt.is_some() || context.kv.is_some_and(|kv| !kv.token_ids.is_empty()) {
            self.select_prefill(workers, context, hits)
                .map(|(idx, tracker)| (idx, Some(tracker)))
        } else {
            self.balance(workers, context.route, context.loads)
                .map(|idx| (idx, None))
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::KvRequestContext;

    fn test_config(slo: f64, prefill_rate: Option<f64>) -> SMetricConfig {
        SMetricConfig {
            ttft_slo_secs: slo,
            ttft_slo_secs_per_1k_tokens: 0.0,
            attention_crossover_tokens: 0.0,
            prefill_rate,
            max_tree_size: 1000,
            eviction_interval_secs: 0,
        }
    }

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(url.into(), WorkerType::Regular))
    }

    fn workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter().map(|u| worker(u)).collect()
    }

    fn prompt(text: &str, est_hit_chars: usize) -> RoutingPrompt {
        RoutingPrompt {
            text: text.to_owned(),
            est_hit_chars,
            cache_identity: CacheIdentity::Shared,
        }
    }

    fn pending(policy: &SMetricStrategy, w: &Arc<dyn Worker>) -> u64 {
        policy
            .states
            .get(&SMetricStrategy::instance_id(w))
            .unwrap()
            .pending
            .load(Ordering::Acquire)
    }

    fn matched_chars(policy: &SMetricStrategy, w: &Arc<dyn Worker>, p: &RoutingPrompt) -> usize {
        let Some((scoped, prefix)) = SMetricStrategy::scoped_tree_text(p, "/v1/chat/completions")
        else {
            return 0;
        };
        policy
            .trees
            .get(super::super::normalize_model_key(w.model_id()))
            .map_or(0, |tree| {
                tree.prefix_match_tenant_char_count(&scoped, &SMetricStrategy::tenant_key(w))
                    .saturating_sub(prefix)
            })
    }

    fn select(
        policy: &SMetricStrategy,
        ws: &[Arc<dyn Worker>],
        p: RoutingPrompt,
        allow_affinity: bool,
        colocated: bool,
    ) -> (usize, RequestTracker) {
        let ctx = RoutingContext {
            prompt: Some(p),
            kv: None,
            loads: None,
            allow_affinity,
            colocated,
            route: "/v1/chat/completions",
        };
        policy.select_prefill(ws, &ctx, None).unwrap()
    }

    fn select_one(
        policy: &SMetricStrategy,
        w: &Arc<dyn Worker>,
        text: &str,
        hit: usize,
    ) -> RequestTracker {
        select(
            policy,
            std::slice::from_ref(w),
            prompt(text, hit),
            false,
            true,
        )
        .1
    }

    fn kv_ctx<'a>(
        p: Option<RoutingPrompt>,
        tokens: &'a [u32],
        route: &'a str,
    ) -> RoutingContext<'a> {
        RoutingContext {
            prompt: p,
            kv: Some(KvRequestContext {
                token_ids: tokens,
                lora_name: None,
                cache_salt: None,
                allow_credit: true,
            }),
            loads: None,
            allow_affinity: true,
            colocated: true,
            route,
        }
    }

    fn removal_test_policy() -> SMetricStrategy {
        SMetricStrategy::new(
            serde_json::from_str(r#"{"ttft_slo_secs": 10, "attention_crossover_tokens": 0}"#)
                .unwrap(),
        )
    }

    #[test]
    fn bound_cold_miss_trains_rate_while_unavailable_and_unknown_skip_it() {
        let policy = SMetricStrategy::new(test_config(20.0, None));
        let w = worker("grpc://worker:1");
        let tokens: Vec<u32> = (1..=13).collect();
        let ctx = kv_ctx(
            Some(prompt("abcdefghijklm", 0)),
            &tokens,
            "/v1/chat/completions",
        );

        for (hit, expected_samples) in [
            (Some(PrefixMatch::Unavailable), 0),
            (None, 0),
            (
                Some(PrefixMatch::Bound {
                    tokens: 0,
                    can_sample: true,
                }),
                1,
            ),
            (
                Some(PrefixMatch::Bound {
                    tokens: 0,
                    can_sample: false,
                }),
                1,
            ),
        ] {
            let mut tracker = match hit {
                Some(h) => {
                    policy
                        .select_prefill(std::slice::from_ref(&w), &ctx, Some(&[h]))
                        .unwrap()
                        .1
                }
                None => {
                    let u = RoutingPrompt {
                        text: "abcdefghijklm".into(),
                        est_hit_chars: 0,
                        cache_identity: CacheIdentity::Unknown,
                    };
                    select(&policy, std::slice::from_ref(&w), u, false, true).1
                }
            };
            assert!(pending(&policy, &w) > 0);
            tracker.backdate_for_test(Duration::from_millis(1));
            tracker.on_first_token();
            assert_eq!(pending(&policy, &w), 0);
            let samples = policy
                .states
                .get(&SMetricStrategy::instance_id(&w))
                .unwrap()
                .rates
                .lock()
                .samples
                .len();
            assert_eq!(samples, expected_samples, "{hit:?}");
        }
    }

    #[test]
    fn fallback_warns_once_balances_least_inflight_and_skips_unavailable() {
        let ws = workers(&["http://w0", "http://w1"]);
        ws[0].increment_load();
        let policy = removal_test_policy();
        assert_eq!(policy.fallback_warnings.load(Ordering::Relaxed), 0);

        for (route, expected_mask) in [
            ("/v1/chat/completions", 1),
            ("/v1/chat/completions", 1),
            ("/v1/completions", 3),
            ("/v1/completions", 3),
            ("/v1/embeddings", 7),
            ("/custom/one", 7),
        ] {
            let ctx = RoutingContext {
                route,
                ..Default::default()
            };
            assert_eq!(policy.select_request(&ws, &ctx, None).unwrap().0, 1);
            assert_eq!(
                policy.fallback_warnings.load(Ordering::Relaxed),
                expected_mask
            );
        }
        assert_eq!(ws[1].processed_requests(), 6);

        ws[0].decrement_load();
        assert_eq!(
            (
                policy.balance(&ws, "<generic>", None),
                policy.balance(&ws, "<generic>", None)
            ),
            (Some(0), Some(1))
        );
        ws[1].set_healthy(false);
        assert_eq!(policy.balance(&ws, "/v1/embeddings", None), Some(0));
        ws[0].set_healthy(false);
        assert_eq!(policy.balance(&ws, "/v1/embeddings", None), None);
    }

    #[test]
    fn eviction_expires_cache_when_enabled_and_stops_promptly_on_drop() {
        let enabled = SMetricStrategy::new(
            serde_json::from_str(
                r#"{"ttft_slo_secs": 10, "max_tree_size": 1, "eviction_interval_secs": 1}"#,
            )
            .unwrap(),
        );
        let disabled = SMetricStrategy::new(
            serde_json::from_str(
                r#"{"ttft_slo_secs": 10, "max_tree_size": 1, "eviction_interval_secs": 0}"#,
            )
            .unwrap(),
        );
        let w = worker("http://eviction-worker");
        for policy in [&enabled, &disabled] {
            select_one(policy, &w, "cached history", 0).on_first_token();
        }
        let p = prompt("cached history", 0);
        let deadline = Instant::now() + Duration::from_secs(4);
        while matched_chars(&enabled, &w, &p) != 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            (
                matched_chars(&enabled, &w, &p),
                matched_chars(&disabled, &w, &p)
            ),
            (0, 14)
        );

        let mut policy = removal_test_policy();
        let handle = policy.eviction_handle.take().unwrap();
        drop(policy);
        let deadline = Instant::now() + Duration::from_secs(1);
        while !handle.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(handle.is_finished());
        handle.join().unwrap();
    }

    #[test]
    fn deferred_tree_insert_ignores_failed_attempts_and_retired_workers() {
        let policy = SMetricStrategy::new(test_config(10.0, None));
        let w = worker("http://deferred");
        drop(select_one(&policy, &w, "failed attempt", 0));
        assert_eq!(pending(&policy, &w), 0);
        assert!(policy.trees.is_empty());

        select_one(&policy, &w, "succeeded prefix", 0).on_first_token();
        assert_eq!(
            matched_chars(&policy, &w, &prompt("succeeded prefix", 0)),
            16
        );

        let mut late = select_one(&policy, &w, "late prefix", 0);
        policy.on_worker_removed(&w);
        late.on_first_token();
        assert!(policy.trees.is_empty());
    }

    #[test]
    fn worker_removal_preserves_replacement_clears_only_its_tenant_and_prunes_dead_markers() {
        let policy = SMetricStrategy::new(test_config(10.0, None));
        let never_selected = worker("http://stale-first");
        policy.on_worker_removed(&never_selected);
        assert!(policy
            .select_prefill(
                std::slice::from_ref(&never_selected),
                &RoutingContext {
                    prompt: Some(prompt("stale", 0)),
                    ..RoutingContext::default()
                },
                None,
            )
            .is_none());
        assert!(policy.states.is_empty() && policy.trees.is_empty());
        drop(never_selected);

        let old = worker("http://same-url");
        let rep = worker("http://same-url");
        select_one(&policy, &old, "old history", 0).commit_without_sample();
        let mut old_t = select_one(&policy, &old, "in flight", 0);
        select_one(&policy, &rep, "new history", 0).commit_without_sample();
        let rep_active = select_one(&policy, &rep, "active pending", 0);

        policy.on_worker_removed(&old);
        assert_eq!(matched_chars(&policy, &old, &prompt("old history", 0)), 0);
        assert!(!policy
            .trees
            .get(super::super::normalize_model_key(rep.model_id()))
            .unwrap()
            .tenant_char_count
            .contains_key(SMetricStrategy::tenant_key(&old).as_str()));
        assert_eq!(matched_chars(&policy, &rep, &prompt("new history", 0)), 11);
        assert_eq!(pending(&policy, &rep), 4);
        old_t.on_first_token();
        assert_eq!(pending(&policy, &rep), 4);
        drop(rep_active);
        assert_eq!(pending(&policy, &rep), 0);

        for i in 0..8 {
            let tmp = worker(&format!("http://tmp-{i}"));
            policy.on_worker_removed(&tmp);
            assert_eq!(policy.retired.read().len(), 2);
        }
        assert_eq!(
            policy.balance(std::slice::from_ref(&old), "/v1/embeddings", None),
            None
        );
        policy.on_worker_removed(&rep);
        assert!(policy.states.is_empty() && policy.trees.is_empty());
    }

    #[test]
    fn single_model_tree_isolates_scopes_without_growing_tree_map() {
        let policy = SMetricStrategy::new(test_config(20.0, None));
        let w = worker("http://worker:1");
        let ws = std::slice::from_ref(&w);
        let text = "shared prefix across requests";
        let mut t1 = select_one(&policy, &w, text, 20);
        assert_eq!(t1.work, 8);
        t1.on_first_token();
        assert_eq!(select_one(&policy, &w, text, 20).work, 0);

        let mk_scoped = |ch: &str| RoutingPrompt {
            text: text.to_owned(),
            est_hit_chars: 20,
            cache_identity: CacheIdentity::Scoped(ch.repeat(64)),
        };
        let (_, mut t3) = select(&policy, ws, mk_scoped("a"), true, true);
        assert_eq!(t3.work, 8);
        t3.on_first_token();
        assert_eq!(select(&policy, ws, mk_scoped("a"), true, true).1.work, 0);
        assert_eq!(select(&policy, ws, mk_scoped("b"), true, true).1.work, 8);
        assert_eq!(policy.trees.len(), 1);

        let mk_unknown = || RoutingPrompt {
            text: text.to_owned(),
            est_hit_chars: 20,
            cache_identity: CacheIdentity::Unknown,
        };
        select(&policy, ws, mk_unknown(), true, true)
            .1
            .on_first_token();
        assert_eq!(select(&policy, ws, mk_unknown(), true, true).1.work, 8);

        policy.on_worker_removed(&w);
        assert!(policy.trees.is_empty());
    }

    #[test]
    fn affinity_feasible_migration_and_equal_hit_tie_break() {
        let policy = SMetricStrategy::new(test_config(20.0, Some(1.0)));
        let ws = workers(&["http://one", "http://two", "http://three"]);
        let (idx0, mut t0) = select(&policy, &ws[..2], prompt("shared", 0), false, false);
        assert_eq!(idx0, 0);
        t0.on_first_token();

        let first = policy.track(&ws[0], 100);
        let (idx1, mut t1) = select(&policy, &ws[..2], prompt("shared plus", 6), true, false);
        assert_eq!(idx1, 1);
        t1.on_first_token();

        // Both exceed TTFT: worker 1 keeps affinity (longest history).
        let second = policy.track(&ws[1], 1000);
        assert_eq!(
            select(
                &policy,
                &ws[..2],
                prompt("shared plus more", 11),
                true,
                false
            )
            .0,
            1
        );

        // Infeasible workers 0 & 1 yield to feasible worker 2 despite higher inflight load.
        ws[2].increment_load();
        ws[2].increment_load();
        assert_eq!(
            select(&policy, &ws, prompt("shared plus more", 11), true, true).0,
            2
        );
        ws[2].decrement_load();
        ws[2].decrement_load();
        drop((first, second));

        // Equal-hit tie-breaking in `prev`: lower `queued` wins regardless of round-robin start.
        select_one(&policy, &ws[1], "shared", 6).on_first_token();
        let busy0 = policy.track(&ws[0], 10);
        for _ in 0..2 {
            assert_eq!(
                select(&policy, &ws[..2], prompt("shared", 6), true, false).0,
                1
            );
        }
        drop(busy0);
        assert_eq!((pending(&policy, &ws[0]), pending(&policy, &ws[1])), (0, 0));
    }

    #[test]
    fn colocated_score_counts_inflight_even_on_zero_cost_hit_while_pd_ignores_inflight() {
        let config = test_config(10.0, Some(1.0));
        let ws = workers(&["http://one", "http://two"]);
        for _ in 0..3 {
            ws[0].increment_load();
        }
        ws[1].increment_load();
        assert_eq!(
            select(
                &SMetricStrategy::new(config.clone()),
                &ws,
                prompt("first turn", 0),
                false,
                true
            )
            .0,
            1
        );
        assert_eq!(
            select(
                &SMetricStrategy::new(config.clone()),
                &ws,
                prompt("first turn", 0),
                false,
                false
            )
            .0,
            0
        );

        // Full cache hit (`cost == 0`) on heavily loaded worker 0 must NOT zero out inflight load.
        let policy = SMetricStrategy::new(config);
        select_one(&policy, &ws[0], "first turn", 0).on_first_token();
        for _ in 0..7 {
            ws[0].increment_load();
        }
        assert_eq!(
            select(&policy, &ws, prompt("first turn", 0), false, true).0,
            1
        );
    }

    #[test]
    fn learned_rate_p90_and_config_override() {
        let config = test_config(20.0, None);
        let ws = workers(&["http://one", "http://two"]);
        let dynamic = SMetricStrategy::new(config.clone());
        select(&dynamic, &ws, prompt("shared", 0), false, false)
            .1
            .commit_without_sample();
        let queued = dynamic.track(&ws[0], 100);
        assert_eq!(
            select(&dynamic, &ws, prompt("shared plus", 6), true, false).0,
            0
        );

        for i in 0..RATE_MIN_SAMPLES {
            let other = dynamic.track(&ws[0], 13);
            let mut t = select_one(&dynamic, &ws[0], &format!("prefill-{i}"), 0);
            assert!(pending(&dynamic, &ws[0]) > 113);
            t.backdate_for_test(Duration::from_secs(3));
            t.on_first_token();
            t.on_first_token();
            assert_eq!(pending(&dynamic, &ws[0]), 113);
            drop(other);
            assert_eq!(
                dynamic
                    .states
                    .get(&SMetricStrategy::instance_id(&ws[0]))
                    .unwrap()
                    .rates
                    .lock()
                    .rate
                    .is_some(),
                i + 1 == RATE_MIN_SAMPLES
            );
        }
        assert_eq!(
            select(&dynamic, &ws, prompt("shared plus", 6), true, false).0,
            1
        );
        drop(queued);

        let mut history = RateHistory::default();
        for r in (1..=8).map(|k| k as f64 * 100.0) {
            history.record(r);
        }
        assert_eq!(history.rate, Some(700.0));

        let fixed = SMetricStrategy::new(SMetricConfig {
            prefill_rate: Some(1000.0),
            ..config
        });
        let mut ft = select_one(&fixed, &ws[0], "fixed prefill", 0);
        ft.backdate_for_test(Duration::from_millis(1));
        ft.on_first_token();
        assert!(fixed
            .states
            .get(&SMetricStrategy::instance_id(&ws[0]))
            .unwrap()
            .rates
            .lock()
            .samples
            .is_empty());
    }

    #[test]
    fn token_id_kv_events_mixed_pool_cjk_units_cold_completion_and_crossover() {
        let policy = SMetricStrategy::new(test_config(20.0, Some(1000.0)));
        let ws = workers(&["grpc://bound", "http://tree-only"]);
        let tokens: Vec<u32> = (1..=100).collect();

        // 1. Token-ID request (`prompt: None`) with bound KV events routes via KV affinity.
        ws[0].increment_load();
        let mm_ctx = kv_ctx(None, &tokens, "/v1/completions");
        let (picked, tracker) = policy
            .select_request(
                &ws,
                &mm_ctx,
                Some(&[
                    PrefixMatch::Bound {
                        tokens: 80,
                        can_sample: true,
                    },
                    PrefixMatch::Bound {
                        tokens: 0,
                        can_sample: true,
                    },
                ]),
            )
            .unwrap();
        assert_eq!((picked, tracker.unwrap().work), (0, 20));

        // Salted/unavailable token-ID request still enters `select_prefill` (tracks pending work).
        let (_, salted_tracker) = policy
            .select_request(
                &ws,
                &mm_ctx,
                Some(&[PrefixMatch::Unavailable, PrefixMatch::Unavailable]),
            )
            .unwrap();
        assert_eq!(salted_tracker.unwrap().work, 100);
        ws[0].decrement_load();

        // 2. Mixed pool with dense CJK text (~1 char/token): unified `chars_to_tokens` keeps 100% hit.
        let cjk_text = "中".repeat(100);
        let (_, mut seed) = select(
            &policy,
            std::slice::from_ref(&ws[1]),
            prompt(&cjk_text, 100),
            false,
            true,
        );
        seed.on_first_token();
        ws[1].increment_load();
        let mixed_ctx = kv_ctx(
            Some(prompt(&cjk_text, 100)),
            &tokens,
            "/v1/chat/completions",
        );
        let (picked, unmanaged_tracker) = policy
            .select_request(
                &ws,
                &mixed_ctx,
                Some(&[
                    PrefixMatch::Bound {
                        tokens: 0,
                        can_sample: true,
                    },
                    PrefixMatch::Unmanaged,
                ]),
            )
            .unwrap();
        assert_eq!(picked, 1);
        assert!(unmanaged_tracker.unwrap().sample_rate);

        // 3. Cold first-turn `/v1/completions` (`hit == 0`) fails `hit > HIT_RATIO * history` and balances.
        assert_eq!(
            select(
                &policy,
                &ws,
                prompt("brand new completion prompt", 27),
                true,
                true
            )
            .0,
            0
        );
        ws[1].decrement_load();

        // 4. attention_crossover_tokens (0 vs 16384, cold & partial hit) + per-1K SLO scaling.
        let quad = SMetricStrategy::new(SMetricConfig {
            ttft_slo_secs: 1.0,
            ttft_slo_secs_per_1k_tokens: 0.5,
            attention_crossover_tokens: 16_384.0,
            ..test_config(1.0, Some(1000.0))
        });
        assert_eq!(policy.prefill_cost(16_384.0, 0.0), 16_384.0);
        assert_eq!(quad.prefill_cost(16_384.0, 0.0), 24_576.0);
        assert_eq!(quad.prefill_cost(16_384.0, 8_192.0), 14_336.0);
        assert!((quad.ttft_budget_secs(4_000.0) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn retired_worker_does_not_reinsert_state_after_selection() {
        let policy = Arc::new(SMetricStrategy::new(test_config(1.0, None)));
        for round in 0..256 {
            let ws = workers(&[&format!("http://w-{round}")]);
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let p_bg = Arc::clone(&policy);
            let w_bg = Arc::clone(&ws[0]);
            let b_bg = Arc::clone(&barrier);
            let remover = std::thread::spawn(move || {
                b_bg.wait();
                p_bg.on_worker_removed(&w_bg);
            });

            let req_ctx = RoutingContext {
                prompt: Some(prompt("hello retired worker", 20)),
                colocated: true,
                route: "/v1/chat/completions",
                ..Default::default()
            };
            barrier.wait();
            let selected = policy.select_prefill(&ws, &req_ctx, None);
            remover.join().unwrap();

            if let Some((_, mut tracker)) = selected {
                tracker.on_first_token();
            }
            assert!(
                policy.states.is_empty(),
                "retired worker must not have a lingering state entry (round {round})"
            );
            assert!(policy.select_prefill(&ws, &req_ctx, None).is_none());
        }
    }

    #[test]
    fn chat_and_completion_do_not_share_http_tree_prefix() {
        let policy = SMetricStrategy::new(test_config(10.0, Some(1000.0)));
        let ws = workers(&["http://w0", "http://w1"]);
        let shared_bytes = "user: hello world\nassistant: hi there\n";
        let mk_ctx = |identity: CacheIdentity, route: &'static str| RoutingContext {
            prompt: Some(RoutingPrompt {
                text: shared_bytes.to_owned(),
                est_hit_chars: shared_bytes.chars().count(),
                cache_identity: identity,
            }),
            allow_affinity: true,
            colocated: true,
            route,
            ..Default::default()
        };

        for identity in [CacheIdentity::Shared, CacheIdentity::Scoped("c".repeat(64))] {
            let (_, mut seed) = policy
                .select_prefill(
                    std::slice::from_ref(&ws[1]),
                    &mk_ctx(identity.clone(), "/v1/chat/completions"),
                    None,
                )
                .unwrap();
            seed.on_first_token();
            ws[1].increment_load();

            // Same route + identity hits w1's warm tree entry despite higher load.
            assert_eq!(
                policy
                    .select_prefill(&ws, &mk_ctx(identity.clone(), "/v1/chat/completions"), None)
                    .unwrap()
                    .0,
                1
            );

            // Raw `/v1/completions` with identical bytes and scope must NOT match `/v1/chat/completions`.
            assert_eq!(
                policy
                    .select_prefill(&ws, &mk_ctx(identity, "/v1/completions"), None)
                    .unwrap()
                    .0,
                0
            );
            ws[1].decrement_load();
        }
    }
}
