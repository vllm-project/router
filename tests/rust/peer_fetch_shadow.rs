#![cfg(all(feature = "cpu", feature = "ready"))]

//! S1: the KV transfer planner, end to end (shadow mode first, then active), with
//! mock workers that publish real KV events.
//!
//! Each test starts a real `kv_aware` router (`RouterFactory::create_router`,
//! the same path `main` takes) with `peer_fetch: {mode: shadow}` (or active) and only
//! [`KvEventMock`] backends. The mocks answer discovery over HTTP and publish
//! `BlockStored` / `BlockRemoved` / `AllBlocksCleared` over ZMQ, so the router
//! builds its index from the wire exactly as it does against vLLM. Requests carry
//! token ids (`/v1/completions` with an integer prompt) and each test asserts on
//! the delta of `vllm_router_peer_fetch_plans_total{outcome}`.
//!
//! # How the counter is read
//!
//! The metric is recorded through the global `metrics` recorder, so the test
//! binary installs a `PrometheusBuilder` recorder once (no HTTP listener) and
//! scrapes `PrometheusHandle::render()`. The recorder is process-global, so tests
//! take a lock and run one at a time; assertions compare the complete outcome
//! delta around the request under test, never absolute values.
//!
//! # How a worker is made busy
//!
//! The router's `active_requests` / `active_prefill_tokens` come from its own
//! slot counters. A request carrying `"priority": HOLD_PRIORITY` is held open by the
//! mock, so the counters stay raised. Hold prompts reuse the worker's cached
//! prefix plus an uncached tail, which lets them route to that worker (cache
//! affinity) while charging it `tail` prefill tokens each. Each test comment
//! works the cost arithmetic out: router cost is
//! `(new_prefill + active_prefill_tokens) * (active_requests + 1)`, and the
//! planner prices 50 us per prefilled token, 5 ms + 5 us per transferred token.
//!
//! # Active mode
//!
//! The last section runs the same fixture with `peer_fetch: {mode: active}`.
//! The mocks record every request body, so those tests assert on exactly what
//! reached the destination worker (`kv_transfer_params` from the source's
//! `peer_lookup` record) and what did not.
//!
//! # Convergence
//!
//! Index convergence is polled through `KvAwarePolicy::decision_for` (a side
//! effect free selection over the same registered workers and index): a test
//! proceeds only when the router itself reports the expected cache credit.

mod common;

use axum::body::Body;
use axum::http::Request;
use axum::Router;
use common::kv_event_mock::{
    peer_port, KvEventMock, KvEventMockConfig, PeerLookupMock, Residency, HOLD_PRIORITY, PEER_HOST,
};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use serde_json::json;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::task::JoinHandle;
use tower::ServiceExt;
use vllm_router_rs::config::types::{PeerFetchConfig, PeerFetchMode};
use vllm_router_rs::config::{PolicyConfig, RouterConfig, RoutingMode};
use vllm_router_rs::policies::KvAwarePolicy;
use vllm_router_rs::routers::RouterFactory;
use vllm_router_rs::server::AppContext;

const BLOCK_SIZE: u32 = 16;
const COUNTER: &str = "vllm_router_peer_fetch_plans_total";
const REQUESTS: &str = "vllm_router_peer_fetch_requests_total";
const SAVED_MS: &str = "vllm_router_peer_fetch_estimated_saved_ms";
const COST_MS: &str = "vllm_router_peer_fetch_estimated_cost_ms";

// ---------------------------------------------------------------------------
// Metrics and serialization
// ---------------------------------------------------------------------------

fn metrics() -> &'static PrometheusHandle {
    static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
    HANDLE.get_or_init(|| {
        PrometheusBuilder::new()
            .install_recorder()
            .expect("install the test metrics recorder")
    })
}

/// Every `outcome` label of the transfer-plan counter, with its current value.
fn plan_counts() -> BTreeMap<String, u64> {
    counter_counts(COUNTER)
}

/// Every `outcome` label of the counter `name`, with its current value.
fn counter_counts(name: &str) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for line in metrics().render().lines() {
        let Some(rest) = line.strip_prefix(name).and_then(|r| r.strip_prefix('{')) else {
            continue;
        };
        let outcome = rest
            .split("outcome=\"")
            .nth(1)
            .and_then(|tail| tail.split('"').next())
            .expect("outcome label");
        let value: f64 = line
            .rsplit(' ')
            .next()
            .and_then(|value| value.parse().ok())
            .expect("counter value");
        counts.insert(outcome.to_owned(), value as u64);
    }
    counts
}

/// Observation count and sum of every histogram series this PR adds, keyed by
/// `saved`, `cost:fetch` and `cost:wait`. The test recorder has no buckets
/// configured, so the exporter renders these as summaries; `_count` and `_sum`
/// are present either way.
fn cost_histograms() -> BTreeMap<String, (u64, f64)> {
    let mut series: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    for line in metrics().render().lines() {
        for (name, base) in [(SAVED_MS, "saved"), (COST_MS, "cost")] {
            for (suffix, is_count) in [("_count", true), ("_sum", false)] {
                let Some(rest) = line.strip_prefix(&format!("{name}{suffix}")) else {
                    continue;
                };
                let key = match rest.strip_prefix('{') {
                    Some(labels) => {
                        let path = labels
                            .split("path=\"")
                            .nth(1)
                            .and_then(|tail| tail.split('"').next())
                            .expect("path label");
                        format!("{base}:{path}")
                    }
                    None => base.to_owned(),
                };
                let value: f64 = line
                    .rsplit(' ')
                    .next()
                    .and_then(|value| value.parse().ok())
                    .expect("histogram value");
                let entry = series.entry(key).or_default();
                if is_count {
                    entry.0 = value as u64;
                } else {
                    entry.1 = value;
                }
            }
        }
    }
    series
}

/// Per-series change in `(count, sum)` between two scrapes (only series whose
/// count changed).
fn cost_delta(
    before: &BTreeMap<String, (u64, f64)>,
    after: &BTreeMap<String, (u64, f64)>,
) -> BTreeMap<String, (u64, f64)> {
    after
        .iter()
        .filter_map(|(key, &(count, sum))| {
            let (old_count, old_sum) = before.get(key).copied().unwrap_or((0, 0.0));
            (count > old_count).then(|| (key.clone(), (count - old_count, sum - old_sum)))
        })
        .collect()
}

/// Assert the cost histogram delta has exactly the expected series, each with
/// the expected observation count and a sum within 0.01 ms of `sum`.
fn assert_cost_observations(actual: &BTreeMap<String, (u64, f64)>, expected: &[(&str, u64, f64)]) {
    let keys: Vec<_> = actual.keys().map(String::as_str).collect();
    let want: Vec<_> = expected.iter().map(|(key, _, _)| *key).collect();
    assert_eq!(keys, want, "series observed: {actual:?}");
    for &(key, count, sum) in expected {
        let (got_count, got_sum) = actual[key];
        assert_eq!(got_count, count, "{key} count");
        assert!((got_sum - sum).abs() < 0.01, "{key} sum {got_sum} != {sum}");
    }
}

/// What changed between two scrapes (only non-zero entries).
fn delta(before: &BTreeMap<String, u64>, after: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
    after
        .iter()
        .filter_map(|(outcome, value)| {
            let change = value - before.get(outcome).copied().unwrap_or(0);
            (change > 0).then(|| (outcome.clone(), change))
        })
        .collect()
}

fn outcomes(expected: &[(&str, u64)]) -> BTreeMap<String, u64> {
    expected
        .iter()
        .map(|(outcome, count)| ((*outcome).to_owned(), *count))
        .collect()
}

// ---------------------------------------------------------------------------
// Token helpers
// ---------------------------------------------------------------------------

/// `len` distinct token ids; different `seed`s never collide.
fn seq(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| seed * 1_000_000 + i).collect()
}

/// `prefix` followed by `tail` tokens that no worker has cached.
fn with_tail(prefix: &[u32], tail_seed: u32, tail: usize) -> Vec<u32> {
    let mut tokens = prefix.to_vec();
    tokens.extend(seq(90 + tail_seed, tail));
    tokens
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

/// One mock per `(instance_id, model)`. Two mocks share a cache identity when
/// their models are equal (block size is fixed).
struct Options {
    workers: Vec<(&'static str, &'static str)>,
    router_temperature: f64,
    session_ttl_secs: Option<u64>,
    transfer: PeerFetchConfig,
    /// `peer_lookup` record each mock reports, by instance id.
    peers: BTreeMap<&'static str, PeerLookupMock>,
}

impl Options {
    fn new(workers: &[(&'static str, &'static str)]) -> Self {
        Self {
            workers: workers.to_vec(),
            router_temperature: 0.0,
            session_ttl_secs: None,
            transfer: PeerFetchConfig {
                mode: PeerFetchMode::Shadow,
                // These scenarios plan on cache identity alone unless a test
                // opts into capabilities.
                ignore_capability: true,
                ..PeerFetchConfig::default()
            },
            peers: BTreeMap::new(),
        }
    }

    /// Active mode: planned requests carry `kv_transfer_params`. Capabilities
    /// come from the engines' records, as active mode requires.
    fn active(mut self, peers: &[(&'static str, PeerLookupMock)]) -> Self {
        self.transfer.mode = PeerFetchMode::Active;
        self.with_engine_capabilities(peers)
    }

    /// Capabilities come only from the engines' `peer_lookup` records: no
    /// static config, capability checked.
    fn with_engine_capabilities(mut self, peers: &[(&'static str, PeerLookupMock)]) -> Self {
        self.transfer.ignore_capability = false;
        self.peers = peers.iter().cloned().collect();
        self
    }
}

struct Fixture {
    app: Router,
    ctx: Arc<AppContext>,
    mocks: Vec<KvEventMock>,
    held: Vec<JoinHandle<u16>>,
    _serial: tokio::sync::MutexGuard<'static, ()>,
}

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

impl Fixture {
    async fn start(options: Options) -> Self {
        let serial = SERIAL.lock().await;
        metrics();

        let mut mocks = Vec::new();
        for (instance, model) in &options.workers {
            let mut mock_config = KvEventMockConfig::new(instance, model, BLOCK_SIZE);
            mock_config.peer_lookup = options.peers.get(instance).cloned();
            mocks.push(KvEventMock::start(mock_config).await);
        }
        let config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: mocks.iter().map(|mock| mock.url.clone()).collect(),
            },
            policy: PolicyConfig::KvAware {
                router_temperature: options.router_temperature,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
                peer_fetch: Some(Box::new(options.transfer.clone())),
            },
            kv_aware_session_affinity_ttl_secs: options.session_ttl_secs,
            port: 0,
            request_timeout_secs: 10,
            worker_startup_timeout_secs: 5,
            worker_startup_check_interval_secs: 1,
            max_concurrent_requests: 64,
            queue_size: 0,
            ..RouterConfig::default()
        };
        let ctx = common::create_test_context(config.clone());
        let router = RouterFactory::create_router(&ctx)
            .await
            .expect("router starts against the mock workers");
        let app = common::test_app::create_test_app_with_context(
            Arc::from(router),
            Arc::clone(&ctx),
            &config,
        );
        // The router subscribes during construction; the SUB connect itself is
        // asynchronous, so wait for each publisher to see it before any event.
        for mock in &mocks {
            mock.wait_subscribed().await;
        }
        Self {
            app,
            ctx,
            mocks,
            held: Vec::new(),
            _serial: serial,
        }
    }

    fn mock(&self, instance: &str) -> &KvEventMock {
        self.mocks
            .iter()
            .find(|mock| mock.config().instance_id == instance)
            .unwrap_or_else(|| panic!("no mock {instance}"))
    }

    /// What the router's own policy would pick for `tokens` right now, and the
    /// work it would charge there (new prefill plus queued prefill tokens). Pure.
    fn decision(&self, tokens: &[u32]) -> (String, u64) {
        let policy = self.ctx.policy_registry.get_default_policy();
        let kv = policy
            .as_any()
            .downcast_ref::<KvAwarePolicy>()
            .expect("kv_aware policy");
        let workers: Vec<_> = self
            .ctx
            .worker_registry
            .get_all()
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect();
        let decision = kv.decision_for(&workers, Some(tokens)).expect("a decision");
        // An HTTP worker's load key is its URL: name the mock behind it.
        let chosen = decision.target.instance_id.to_string();
        let instance = self
            .mocks
            .iter()
            .find(|mock| mock.url == chosen)
            .map_or(chosen, |mock| mock.config().instance_id.to_string());
        (instance, decision.components.ptoken)
    }

    /// Wait until the router's index makes `tokens` route to `instance` with
    /// exactly `ptoken` tokens of remaining work. Polls; never a fixed sleep.
    async fn converge(&self, tokens: &[u32], instance: &str, ptoken: u64) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let seen = self.decision(tokens);
            if seen == (instance.to_owned(), ptoken) {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "index never converged: wanted ({instance}, {ptoken}), last saw {seen:?}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Wait until `tokens` route with exactly `ptoken` remaining work, whichever
    /// worker is picked (used to see credit disappear).
    async fn converge_work(&self, tokens: &[u32], ptoken: u64) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let seen = self.decision(tokens);
            if seen.1 == ptoken {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "index never converged: wanted work {ptoken}, last saw {seen:?}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// POST `body` to `route` through the router and return the status.
    async fn post(&self, route: &str, body: serde_json::Value, session: Option<&str>) -> u16 {
        post(&self.app, route, body, session).await
    }

    /// A completion carrying token ids.
    async fn complete(&self, tokens: &[u32], session: Option<&str>) -> u16 {
        self.post(
            "/v1/completions",
            json!({"prompt": tokens, "max_tokens": 1}),
            session,
        )
        .await
    }

    /// A streaming completion whose response body the caller keeps. The
    /// router holds the request's load, and any peer fetch slot, until the
    /// body ends.
    async fn open_stream(&self, tokens: &[u32]) -> axum::response::Response {
        self.open_stream_at(
            "/v1/completions",
            json!({"prompt": tokens, "max_tokens": 1, "stream": true}),
        )
        .await
    }

    /// A streaming chat request whose body the caller keeps. The mock renders
    /// it to `tokens` (see `mock_token_ids`).
    async fn open_chat_stream(&self, tokens: &[u32]) -> axum::response::Response {
        self.open_stream_at(
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
                "stream": true,
                "mock_token_ids": tokens,
            }),
        )
        .await
    }

    /// A streaming Responses request whose body the caller keeps. The mock
    /// renders it to `tokens` (see `mock_token_ids`).
    async fn open_responses_stream(&self, tokens: &[u32]) -> axum::response::Response {
        self.open_stream_at(
            "/v1/responses",
            json!({
                "input": "hello",
                "max_output_tokens": 1,
                "stream": true,
                "mock_token_ids": tokens,
            }),
        )
        .await
    }

    async fn open_stream_at(&self, uri: &str, body: serde_json::Value) -> axum::response::Response {
        let request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.app
            .clone()
            .oneshot(request)
            .await
            .expect("router response")
    }

    /// Open `count` held requests, each `prefix` plus a distinct `tail`-token
    /// suffix, one at a time, and check each lands on `instance`.
    async fn make_busy(&mut self, instance: &str, prefix: &[u32], tail: usize, count: usize) {
        for i in 0..count {
            let app = self.app.clone();
            let tokens = with_tail(prefix, i as u32, tail);
            self.held.push(tokio::spawn(async move {
                post(
                    &app,
                    "/v1/completions",
                    json!({"prompt": tokens, "max_tokens": 1, "priority": HOLD_PRIORITY}),
                    None,
                )
                .await
            }));
            // Fails with a clear message if the request routed elsewhere.
            self.mock(instance).wait_held(i + 1).await;
        }
    }

    /// Release held requests and check they all completed.
    async fn finish(mut self) {
        for mock in &self.mocks {
            mock.release_held();
        }
        for task in self.held.drain(..) {
            assert_eq!(task.await.expect("held request task"), 200);
        }
    }
}

async fn post(app: &Router, route: &str, body: serde_json::Value, session: Option<&str>) -> u16 {
    let mut request = Request::builder()
        .method("POST")
        .uri(route)
        .header("content-type", "application/json");
    if let Some(session) = session {
        request = request.header("x-session-id", session);
    }
    let response = app
        .clone()
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .expect("router response");
    let status = response.status().as_u16();
    // Drain the body: the router releases its load accounting when it ends.
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    status
}

/// Run `request`, returning the delta of the active-mode request counter.
async fn request_outcomes_of<F: std::future::Future>(
    request: F,
) -> (F::Output, BTreeMap<String, u64>) {
    let before = counter_counts(REQUESTS);
    let result = request.await;
    (result, delta(&before, &counter_counts(REQUESTS)))
}

/// Run `request`, returning the outcome delta it produced.
async fn outcomes_of<F: std::future::Future>(request: F) -> (F::Output, BTreeMap<String, u64>) {
    let before = plan_counts();
    let result = request.await;
    (result, delta(&before, &plan_counts()))
}

/// Like [`outcomes_of`], also returning the cost histogram delta.
async fn observed_of<F: std::future::Future>(
    request: F,
) -> (
    F::Output,
    BTreeMap<String, u64>,
    BTreeMap<String, (u64, f64)>,
) {
    let (before, hist_before) = (plan_counts(), cost_histograms());
    let result = request.await;
    (
        result,
        delta(&before, &plan_counts()),
        cost_delta(&hist_before, &cost_histograms()),
    )
}

// ---------------------------------------------------------------------------
// Scenarios (design doc section 3.4). Block size 16, min_prefix_blocks 64.
//
// Planner prices, for a destination with nothing cached that would fetch `c`
// tokens from a source: transfer = 5 ms + c * 5 us; fetch = transfer + remaining
// prefill * 50 us; wait = source queued tokens * 50 us + source remaining
// prefill * 50 us. A plan needs fetch < wait and transfer < 0.8 * saved.
// ---------------------------------------------------------------------------

/// 1: A holds a 100-block prefix and is busy; B is idle and cold -> `planned`.
///
/// Prompt P = 1700 tokens, A caches 100 blocks (1600 tokens).
/// Two held requests (1600 cached + 300 tail) each charge A 300 tokens and route
/// to A (300 < 1900, then (300+300)*2 = 1200 < 1900). Then for P:
/// A = (100 + 600) * 3 = 2100 > B = 1700, so B is picked.
/// Plan: transfer 13 ms, fetch 13 + 5 = 18 ms, wait 600 * 0.05 + 5 = 35 ms.
#[tokio::test]
async fn s1_busy_source_with_long_prefix_is_planned() {
    let mut fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m")])).await;
    let prompt = seq(1, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;

    let (b_before, a_before) = (fx.mock("b").completions(), fx.mock("a").completions());
    let (status, delta, costs) = observed_of(fx.complete(&prompt, None)).await;

    assert_eq!(status, 200);
    assert_eq!(delta, outcomes(&[("planned", 1)]));
    // Saved prefill: 1600 credited tokens * 0.05 ms = 80 ms.
    assert_cost_observations(
        &costs,
        &[
            ("cost:fetch", 1, 18.0),
            ("cost:wait", 1, 35.0),
            ("saved", 1, 80.0),
        ],
    );
    assert_eq!(fx.mock("b").completions() - b_before, 1, "B was the pick");
    assert_eq!(
        fx.mock("a").completions(),
        a_before,
        "A was only the source"
    );
    fx.finish().await;
}

/// 4: the longest holder (A, 100 blocks) is excluded by a retry; a busy
/// 80-block peer (C) is still eligible -> `planned` from C.
///
/// Setup (P = 1700 tokens):
/// * C stores 80 blocks, then three held requests (1280 cached + 120 tail) make
///   it busy. Each routes to C (120, then (120+120)*2 = 480, then
///   (120+240)*3 = 1080, all below the cold 1400), leaving 3 active and 360
///   queued tokens. For P, C = (420 + 360) * 4 = 3120 > B = 1700.
/// * A stores 100 blocks and takes one small held request (1600 + 50 tail).
///   For P, A = (100 + 50) * 2 = 300, the cheapest, so attempt 1 picks A.
/// * A answers the request with HTTP 500, the router retries with A excluded and
///   attempt 2 picks B (1700 < C's 3120).
///
/// Attempt 1 plans for destination A, which already holds the longest prefix
/// (`picked_holds_longest_prefix`). Attempt 2 ranks A (excluded) then C (busy,
/// 80 blocks, fetch 11.4 + 21 = 32.4 ms < wait 18 + 21 = 39 ms) -> `planned`.
#[tokio::test]
async fn s4_excluded_longest_peer_falls_back_to_eligible_busy_peer() {
    let mut fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m"), ("c", "m")])).await;
    let prompt = seq(4, 1700);

    fx.mock("c")
        .store_prefix(&prompt, 80, Residency::Device)
        .await;
    fx.converge(&prompt, "c", 420).await;
    fx.make_busy("c", &prompt[..1280], 120, 3).await;

    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 50, 1).await;

    let (a_before, b_before, c_before) = (
        fx.mock("a").completions(),
        fx.mock("b").completions(),
        fx.mock("c").completions(),
    );
    fx.mock("a").fail_next(1);
    let (status, delta) = outcomes_of(fx.complete(&prompt, None)).await;

    assert_eq!(status, 200);
    assert_eq!(
        delta,
        outcomes(&[("picked_holds_longest_prefix", 1), ("planned", 1)])
    );
    assert_eq!(fx.mock("a").completions() - a_before, 1, "A failed once");
    assert_eq!(
        fx.mock("b").completions() - b_before,
        1,
        "B served the retry"
    );
    assert_eq!(
        fx.mock("c").completions(),
        c_before,
        "C was only the source"
    );
    fx.finish().await;
}

/// 5: the source holds 100 device blocks plus 25 Disk blocks, 280 queued
/// tokens and 4 active requests; the destination is idle -> `cost_rule`.
///
/// P = 2000 tokens (125 blocks). The second copy is on disk (`medium:
/// STORAGE`, `StorageTier::Disk`), which routing credits at 0.3 and the planner
/// never transfers. (A shared-pool copy, `ownership` set, is not indexed at all,
/// so it cannot model this case.) The final block is never credited (the last
/// prompt token must be recomputed), so A's work for P is
/// 2000 - (100 * 16 + 24 * 16 * 0.3) = 285 tokens (the test waits for exactly
/// that, which proves the Disk copy was indexed).
/// Four held requests (1600 cached + 70 tail) charge A 70 tokens each (70 j^2 <
/// 1670), leaving 4 active and 280 queued. For P: A = (285 + 280) * 5 = 2825 >
/// B = 2000, so B is picked.
/// Only the 100 device blocks are transferable: transfer 5 + 1600 * 0.005 = 13
/// ms, fetch 13 + 400 * 0.05 = 33 ms, wait 280 * 0.05 + 285 * 0.05 = 28.25 ms.
/// Fetching loses, so `cost_rule` (fetch 33 ms against wait 28.25 ms).
#[tokio::test]
async fn s5_disk_tier_makes_waiting_cheaper_than_fetching() {
    let mut fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m")])).await;
    let prompt = seq(5, 2000);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.mock("a")
        .store_prefix(&prompt, 125, Residency::Disk)
        .await;
    fx.converge(&prompt, "a", 285).await;
    fx.make_busy("a", &prompt[..1600], 70, 4).await;

    let b_before = fx.mock("b").completions();
    let (status, delta, costs) = observed_of(fx.complete(&prompt, None)).await;

    assert_eq!(status, 200);
    assert_eq!(delta, outcomes(&[("cost_rule", 1)]));
    // The estimates survive the failed rule; nothing is saved because no plan
    // was made.
    assert_cost_observations(&costs, &[("cost:fetch", 1, 33.0), ("cost:wait", 1, 28.25)]);
    assert_eq!(fx.mock("b").completions() - b_before, 1, "B was the pick");
    fx.finish().await;
}

/// 6: requests without token ids -> `missing_tokens`.
///
/// A text prompt and a chat request both need the worker to render token ids;
/// the mock serves neither `/render` nor `/tokenize`, so the router has no ids
/// and never consults the index. A busy long-prefix source is set up so that the
/// missing ids are the only thing between this request and a plan.
#[tokio::test]
async fn s6_request_without_token_ids_is_missing_tokens() {
    let mut fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m")])).await;
    let prompt = seq(6, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;

    let (status, text_delta) = outcomes_of(fx.post(
        "/v1/completions",
        json!({"prompt": "the quick brown fox", "max_tokens": 1}),
        None,
    ))
    .await;
    assert_eq!(status, 200);
    assert_eq!(text_delta, outcomes(&[("missing_tokens", 1)]));

    let (status, chat_delta) = outcomes_of(fx.post(
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 1}),
        None,
    ))
    .await;
    assert_eq!(status, 200);
    assert_eq!(chat_delta, outcomes(&[("missing_tokens", 1)]));
    fx.finish().await;
}

/// 7: a request routed by a session binding -> `session_binding`.
///
/// Same setup as scenario 1 with `kv_aware_session_affinity_ttl_secs` set. The
/// first request of session `s` binds the session to B. The second request of
/// `s` is served by the binding, and the planner reports `session_binding`
/// without planning, even though A is still busy and a fetch would still look
/// attractive.
#[tokio::test]
async fn s7_session_binding_skips_the_planner() {
    let mut options = Options::new(&[("a", "m"), ("b", "m")]);
    options.session_ttl_secs = Some(1800);
    let mut fx = Fixture::start(options).await;
    let prompt = seq(7, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;

    let status = fx.complete(&prompt, Some("s")).await;
    assert_eq!(status, 200);
    assert_eq!(fx.mock("b").completions(), 1, "first turn went to B");

    let (status, second) = outcomes_of(fx.complete(&prompt, Some("s"))).await;
    assert_eq!(status, 200);
    assert_eq!(second, outcomes(&[("session_binding", 1)]));
    assert_eq!(fx.mock("b").completions(), 2, "second turn stayed on B");
    fx.finish().await;
}

/// 9 (stretch): a lost event batch is recovered by replay.
///
/// The mock consumes one sequence number without sending it on the live socket
/// (an empty batch lost on the wire) and then publishes an unrelated store, so
/// the router's subscriber sees a gap. The router suspends the source, asks the
/// mock's replay endpoint for the missed sequence, and resumes. The prefix
/// credit learned before the gap survives, and the store sent after the gap is
/// applied (its single block is credited).
#[tokio::test]
async fn s9_gap_is_recovered_by_replay() {
    let fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m")])).await;
    let prompt = seq(9, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;

    // Lose a batch: the next one arrives with seq + 2.
    fx.mock("a").skip_seq().await;
    let unrelated = seq(19, 32);
    fx.mock("a")
        .store_prefix(&unrelated, 1, Residency::Device)
        .await;
    // The batch after the gap lands only once replay has filled the gap: one
    // 16-token block credited out of 32.
    fx.converge(&unrelated, "a", 16).await;
    fx.converge(&prompt, "a", 100).await;
    fx.finish().await;
}

/// `BlockRemoved` and `AllBlocksCleared` take credit away again, and a later
/// store brings it back, all through the same wiring. (Not a design-table row.)
/// Checked while both workers are idle, where the router's own pick shows the
/// index state directly.
#[tokio::test]
async fn removal_events_drop_credit_and_restore_recovers_it() {
    let fx = Fixture::start(Options::new(&[("a", "m"), ("b", "m")])).await;
    let prompt = seq(10, 1700);
    let stored = fx
        .mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;

    fx.mock("a").evict(&stored).await;
    fx.converge_work(&prompt, 1700).await;

    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;

    fx.mock("a").clear_all().await;
    fx.converge_work(&prompt, 1700).await;

    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.finish().await;
}

// ---------------------------------------------------------------------------
// Engine-reported capabilities (`peer_lookup` in /kv_event_sources), with
// the capability check on and no static `peer_fetch.capabilities`. Same
// setup as scenario 1: A holds 100 blocks and is busy, B is idle and cold.
// ---------------------------------------------------------------------------

/// Run scenario 1's request with the given per-worker records and return the
/// outcome delta, keeping the fixture for follow-up assertions.
async fn engine_capability_scenario(
    seed: u32,
    peers: &[(&'static str, PeerLookupMock)],
) -> (Fixture, BTreeMap<String, u64>) {
    let options = Options::new(&[("a", "m"), ("b", "m")]).with_engine_capabilities(peers);
    let mut fx = Fixture::start(options).await;
    let prompt = seq(seed, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;
    let (status, delta) = outcomes_of(fx.complete(&prompt, None)).await;
    assert_eq!(status, 200);
    (fx, delta)
}

fn peer_endpoint_of(
    fx: &Fixture,
    instance: &str,
) -> Option<vllm_router_rs::policies::PeerEndpoint> {
    let policy = fx.ctx.policy_registry.get_default_policy();
    policy
        .as_any()
        .downcast_ref::<KvAwarePolicy>()
        .expect("kv_aware policy")
        .peer_endpoint(&fx.mock(instance).url)
}

/// 10: both engines report the same fingerprint -> `planned`, and the source's
/// address is the one the mock advertised.
#[tokio::test]
async fn s10_engine_records_with_same_fingerprint_are_planned() {
    let (fx, delta) = engine_capability_scenario(
        21,
        &[
            ("a", PeerLookupMock::new("fp")),
            ("b", PeerLookupMock::new("fp")),
        ],
    )
    .await;
    assert_eq!(delta, outcomes(&[("planned", 1)]));
    let source = peer_endpoint_of(&fx, "a").expect("source address registered");
    assert_eq!(&*source.host, PEER_HOST);
    assert_eq!(source.port, peer_port(0));
    assert_eq!(&*source.engine_id, "a-rank0");
    assert!(peer_endpoint_of(&fx, "b").is_some());
    fx.finish().await;
}

/// 11: different fingerprints -> `incompatible`.
#[tokio::test]
async fn s11_engine_records_with_different_fingerprints_are_incompatible() {
    let (fx, delta) = engine_capability_scenario(
        22,
        &[
            ("a", PeerLookupMock::new("fp-a")),
            ("b", PeerLookupMock::new("fp-b")),
        ],
    )
    .await;
    assert_eq!(delta, outcomes(&[("incompatible", 1)]));
    fx.finish().await;
}

/// 12: one worker reports no record -> `incompatible`.
#[tokio::test]
async fn s12_worker_without_a_record_is_incompatible() {
    for (seed, peers) in [
        (23, vec![("a", PeerLookupMock::new("fp"))]),
        (24, vec![("b", PeerLookupMock::new("fp"))]),
    ] {
        let (fx, delta) = engine_capability_scenario(seed, &peers).await;
        assert_eq!(delta, outcomes(&[("incompatible", 1)]));
        fx.finish().await;
    }
}

/// 13: an invalid record (port 0) is dropped, and so is a disabled one, so the
/// worker has no capability -> `incompatible`. Discovery itself still works:
/// the request routed and the index converged.
#[tokio::test]
async fn s13_invalid_or_disabled_record_is_dropped_and_incompatible() {
    for (seed, bad) in [
        (25, PeerLookupMock::new("fp").invalid()),
        (26, PeerLookupMock::new("fp").disabled()),
    ] {
        let (fx, delta) =
            engine_capability_scenario(seed, &[("a", PeerLookupMock::new("fp")), ("b", bad)]).await;
        assert_eq!(delta, outcomes(&[("incompatible", 1)]));
        assert!(peer_endpoint_of(&fx, "a").is_some());
        assert!(peer_endpoint_of(&fx, "b").is_none());
        fx.finish().await;
    }
}

// ---------------------------------------------------------------------------
// Active mode. Same load setup as scenario 1: A holds a 100-block prefix and is
// busy (two held requests), B is idle and cold, so a request for the prefix is
// planned with A as the source and B as the destination.
// ---------------------------------------------------------------------------

fn both_report_fp() -> [(&'static str, PeerLookupMock); 2] {
    [
        ("a", PeerLookupMock::new("fp")),
        ("b", PeerLookupMock::new("fp")),
    ]
}

/// What the destination must receive for a fetch from mock `a` (rank 0).
fn expected_peer_params() -> serde_json::Value {
    json!({
        "do_remote_prefill": true,
        "peer_lookup": true,
        "remote_engine_id": "a-rank0",
        "remote_host": PEER_HOST,
        "remote_port": peer_port(0),
        "tp_size": 1,
        "dcp_size": 1,
        "pp_size": 1,
    })
}

fn kv_policy(fx: &Fixture) -> Arc<dyn vllm_router_rs::policies::LoadBalancingPolicy> {
    fx.ctx.policy_registry.get_default_policy()
}

/// Start the active-mode fixture of scenario 1 and return it with the prompt.
async fn active_fixture(seed: u32, options: Options) -> (Fixture, Vec<u32>) {
    let mut fx = Fixture::start(options).await;
    let prompt = seq(seed, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;
    (fx, prompt)
}

/// 14: a planned request reaches the destination with exactly the section 4.2
/// fields taken from the source's `peer_lookup` record; nothing else changes,
/// and requests that were not planned carry no `kv_transfer_params`.
#[tokio::test]
async fn s14_active_mode_sends_peer_params_to_the_destination_only() {
    let (fx, prompt) = active_fixture(
        31,
        Options::new(&[("a", "m"), ("b", "m")]).active(&both_report_fp()),
    )
    .await;
    let before_body = json!({"prompt": prompt, "max_tokens": 1});

    let ((status, plans), sent) = request_outcomes_of(outcomes_of(fx.post(
        "/v1/completions",
        before_body.clone(),
        None,
    )))
    .await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("sent", 1)]));

    // Destination B got the client's body plus exactly the peer params.
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 1);
    let mut expected = before_body;
    expected["kv_transfer_params"] = expected_peer_params();
    assert_eq!(b_bodies[0], expected);

    // The source saw only its two held requests, neither with params.
    let a_bodies = fx.mock("a").bodies();
    assert_eq!(a_bodies.len(), 2);
    assert!(a_bodies
        .iter()
        .all(|body| body.get("kv_transfer_params").is_none()));

    // A request that is not planned (nobody holds its prefix) is untouched.
    let cold = seq(32, 1700);
    let ((status, plans), sent) = request_outcomes_of(outcomes_of(fx.complete(&cold, None))).await;
    assert_eq!(status, 200);
    assert!(!plans.contains_key("planned"), "{plans:?}");
    assert!(sent.is_empty(), "{sent:?}");
    let last = fx
        .mock("a")
        .bodies()
        .into_iter()
        .chain(fx.mock("b").bodies())
        .filter(|body| body["prompt"] == json!(cold))
        .collect::<Vec<_>>();
    assert_eq!(last.len(), 1);
    assert!(last[0].get("kv_transfer_params").is_none());
    fx.finish().await;
}

/// 14b: a request with `prompt_logprobs` is placed like any other but never
/// planned: the engine computes every prompt token for it, so a fetch cannot
/// help. The plan counter reports `prompt_logprobs`, no fetch is attempted
/// (the request counter is unchanged), and the destination gets the client's
/// body untouched.
#[tokio::test]
async fn s14b_prompt_logprobs_request_is_not_planned_in_active_mode() {
    let (fx, prompt) = active_fixture(
        33,
        Options::new(&[("a", "m"), ("b", "m")]).active(&both_report_fp()),
    )
    .await;
    let body = json!({"prompt": prompt, "max_tokens": 1, "prompt_logprobs": 1});

    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.post("/v1/completions", body.clone(), None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("prompt_logprobs", 1)]));
    assert!(sent.is_empty(), "{sent:?}");

    // Placement is unchanged: the idle destination B still gets the request,
    // exactly as the client sent it.
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 1);
    assert_eq!(b_bodies[0], body);
    fx.finish().await;
}

/// Wait until `source`'s in-flight peer fetch count is `want`. The count moves
/// in the router's task that reads the engine's stream, not in the test's task.
async fn wait_for_inflight(kv: &KvAwarePolicy, source: &str, want: usize, why: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while kv.peer_fetch_inflight(source) != want {
        assert!(
            tokio::time::Instant::now() < deadline,
            "{why}: in-flight stayed at {}, wanted {want}",
            kv.peer_fetch_inflight(source)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// 15: the source's in-flight cap counts a fetch until the engine's first
/// output, which the router sees while it reads the engine's stream, whether
/// or not the client reads its body. With `max_inflight_per_source = 1`, a
/// streaming request that got a fetch and whose engine has sent only an SSE
/// heartbeat holds the only slot, so the next planned request goes out
/// unchanged (`inflight_cap`). Once the engine sends output the slot is freed,
/// although the client has not read a byte (a stalled client must not hold the
/// source through decode), and a third request is fetched again. A third
/// worker keeps an idle, cold destination available while the first request
/// occupies the other.
#[tokio::test]
async fn s15_slot_is_freed_at_output_even_if_the_client_never_reads() {
    let mut options = Options::new(&[("a", "m"), ("b", "m"), ("c", "m")]).active(&[
        ("a", PeerLookupMock::new("fp")),
        ("b", PeerLookupMock::new("fp")),
        ("c", PeerLookupMock::new("fp")),
    ]);
    options.transfer.max_inflight_per_source = 1;
    let (fx, prompt) = active_fixture(33, options).await;
    for instance in ["a", "b", "c"] {
        fx.mock(instance).heartbeat_streams();
    }
    let policy = kv_policy(&fx);
    let kv = policy
        .as_any()
        .downcast_ref::<KvAwarePolicy>()
        .expect("kv_aware policy");
    let source_url = fx.mock("a").url.clone();

    // First request: fetched. Its body is never read until the end.
    let (response, sent) = request_outcomes_of(fx.open_stream(&prompt)).await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(sent, outcomes(&[("sent", 1)]));
    assert_eq!(kv.peer_fetch_inflight(&source_url), 1);

    // Second request: the engine has sent only a heartbeat, so the source is
    // still at its cap.
    let (status, sent) = request_outcomes_of(fx.complete(&prompt, None)).await;
    assert_eq!(status, 200);
    assert_eq!(sent, outcomes(&[("inflight_cap", 1)]));
    assert_eq!(kv.peer_fetch_inflight(&source_url), 1);

    // The engine sends its output; the client still reads nothing.
    for instance in ["a", "b", "c"] {
        fx.mock(instance).release_stream_tails();
    }
    wait_for_inflight(
        kv,
        &source_url,
        0,
        "output must free the unread stream's slot",
    )
    .await;

    // Third request: fetched again.
    let (status, sent) = request_outcomes_of(fx.complete(&prompt, None)).await;
    assert_eq!(status, 200);
    assert_eq!(sent, outcomes(&[("sent", 1)]));

    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    fx.finish().await;
}

/// 15b: the fetch ends during prefill, so the source's slot is freed at the
/// engine's first output frame, not at the end of the stream, and without the
/// client reading it. With `max_inflight_per_source = 1`, a stream whose first
/// frame has arrived but whose tail is still held open no longer blocks the
/// source: the next planned request is fetched (`sent`), not refused
/// (`inflight_cap`).
#[tokio::test]
async fn s15b_slot_is_freed_at_the_first_output_frame() {
    use http_body_util::BodyExt as _;

    let mut options = Options::new(&[("a", "m"), ("b", "m"), ("c", "m")]).active(&[
        ("a", PeerLookupMock::new("fp")),
        ("b", PeerLookupMock::new("fp")),
        ("c", PeerLookupMock::new("fp")),
    ]);
    options.transfer.max_inflight_per_source = 1;
    let (fx, prompt) = active_fixture(33, options).await;
    for instance in ["a", "b", "c"] {
        fx.mock(instance).split_streams();
    }
    let policy = kv_policy(&fx);
    let kv = policy
        .as_any()
        .downcast_ref::<KvAwarePolicy>()
        .expect("kv_aware policy");
    let source_url = fx.mock("a").url.clone();

    // First request: fetched. The engine sends its first output frame at once
    // and holds the tail; the client has not read anything yet.
    let (response, sent) = request_outcomes_of(fx.open_stream(&prompt)).await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(sent, outcomes(&[("sent", 1)]));
    wait_for_inflight(kv, &source_url, 0, "the first output frame frees the slot").await;

    // Second request, while the first stream is still open: fetched.
    let (status, sent) = request_outcomes_of(fx.complete(&prompt, None)).await;
    assert_eq!(status, 200);
    assert_eq!(sent, outcomes(&[("sent", 1)]));

    // The client gets the first output frame, and the stream is still open.
    let mut body = response.into_body();
    let first = tokio::time::timeout(Duration::from_secs(10), body.frame())
        .await
        .expect("first frame in time")
        .expect("a first frame")
        .expect("frame ok");
    let first = first.into_data().expect("data frame");
    assert!(
        std::str::from_utf8(&first)
            .unwrap()
            .contains("\"text\":\"ok\""),
        "{first:?}"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), body.frame())
            .await
            .is_err(),
        "the first stream must still be open"
    );
    for instance in ["a", "b", "c"] {
        fx.mock(instance).release_stream_tails();
    }
    let _ = body.collect().await;
    fx.finish().await;
}

/// 15c: events before the model's output do not free the slot. Each route is
/// watched for its own output event: a chat stream (typed path) that has sent
/// only an SSE heartbeat, and a Responses stream (transparent proxy path) that
/// has sent only its lifecycle events (`response.created` ...
/// `response.content_part.added`), are still in prefill. The slot stays held
/// and the next planned request is refused (`inflight_cap`). The slot is freed
/// once the engine sends the output event (the chat delta,
/// `response.output_text.delta`), before the client reads it.
#[tokio::test]
async fn s15c_events_before_output_keep_the_slot() {
    use http_body_util::BodyExt as _;

    // (route, events the client reads first, text of the output event)
    let cases = [
        (
            "/v1/chat/completions",
            vec![": keepalive"],
            "\"content\":\"ok\"",
        ),
        (
            "/v1/responses",
            vec![
                ": keepalive",
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
            ],
            "response.output_text.delta",
        ),
    ];
    for (route, before_output, output) in cases {
        let mut options = Options::new(&[("a", "m"), ("b", "m"), ("c", "m")]).active(&[
            ("a", PeerLookupMock::new("fp")),
            ("b", PeerLookupMock::new("fp")),
            ("c", PeerLookupMock::new("fp")),
        ]);
        options.transfer.max_inflight_per_source = 1;
        let (fx, prompt) = active_fixture(33, options).await;
        for instance in ["a", "b", "c"] {
            fx.mock(instance).heartbeat_streams();
        }
        let policy = kv_policy(&fx);
        let kv = policy
            .as_any()
            .downcast_ref::<KvAwarePolicy>()
            .expect("kv_aware policy");
        let source_url = fx.mock("a").url.clone();

        let (response, sent) = match route {
            "/v1/chat/completions" => request_outcomes_of(fx.open_chat_stream(&prompt)).await,
            _ => request_outcomes_of(fx.open_responses_stream(&prompt)).await,
        };
        assert_eq!(response.status().as_u16(), 200, "{route}");
        assert_eq!(sent, outcomes(&[("sent", 1)]), "{route}");

        // Read only what comes before the output: the slot is still held. The
        // Router may forward those events in one frame or several, and the
        // engine holds the output back until `release_stream_tails`.
        let mut body = response.into_body();
        let mut first = String::new();
        while !before_output.iter().all(|event| first.contains(event)) {
            let frame = tokio::time::timeout(Duration::from_secs(10), body.frame())
                .await
                .unwrap_or_else(|_| panic!("{route}: {first:?} lacks {before_output:?}"))
                .expect("a frame before the output")
                .expect("frame ok")
                .into_data()
                .expect("data frame");
            first.push_str(std::str::from_utf8(&frame).unwrap());
        }
        assert!(!first.contains(output), "{route}: {first:?}");
        assert_eq!(
            kv.peer_fetch_inflight(&source_url),
            1,
            "{route}: events before output must not free the slot"
        );
        let (status, sent) = request_outcomes_of(fx.complete(&prompt, None)).await;
        assert_eq!(status, 200, "{route}");
        assert_eq!(sent, outcomes(&[("inflight_cap", 1)]), "{route}");

        // The engine sends its output: the slot is freed before the client
        // reads it.
        for instance in ["a", "b", "c"] {
            fx.mock(instance).release_stream_tails();
        }
        wait_for_inflight(
            kv,
            &source_url,
            0,
            &format!("{route}: the output event must free the slot"),
        )
        .await;
        let mut read = String::new();
        while !read.contains(output) {
            let frame = tokio::time::timeout(Duration::from_secs(10), body.frame())
                .await
                .expect("output in time")
                .unwrap_or_else(|| panic!("{route}: stream ended before {output}"))
                .expect("frame ok")
                .into_data()
                .expect("data frame");
            read.push_str(std::str::from_utf8(&frame).unwrap());
        }
        let _ = body.collect().await;
        fx.finish().await;
    }
}

/// 16: a source that reported no valid address is planned but never fetched
/// from: the request goes out unchanged and is counted as `no_peer_endpoint`.
/// Capabilities are registered directly (the address only comes from an engine
/// record, and a worker whose record is dropped loses its capability too), so
/// the planner accepts the pair while A has no address.
#[tokio::test]
async fn s16_source_without_an_address_is_not_fetched_from() {
    let mut options = Options::new(&[("a", "m"), ("b", "m")]);
    options.transfer.mode = PeerFetchMode::Active;
    options.transfer.ignore_capability = false;
    // No engine records at all; the capabilities are added below, once the
    // mock URLs are known.
    let (fx, prompt) = {
        let mut fx = Fixture::start(options).await;
        let policy = kv_policy(&fx);
        let kv = policy
            .as_any()
            .downcast_ref::<KvAwarePolicy>()
            .expect("kv_aware policy");
        for instance in ["a", "b"] {
            kv.register_transfer_capability(
                fx.mock(instance).url.clone(),
                vllm_router_rs::policies::TransferCapability {
                    can_export: true,
                    can_import: true,
                    connector: Arc::from("nixl"),
                    connector_version: Arc::from("1"),
                    layout_fingerprint: Arc::from("fp"),
                },
            );
        }
        let prompt = seq(34, 1700);
        fx.mock("a")
            .store_prefix(&prompt, 100, Residency::Device)
            .await;
        fx.converge(&prompt, "a", 100).await;
        fx.make_busy("a", &prompt[..1600], 300, 2).await;
        (fx, prompt)
    };

    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("no_peer_endpoint", 1)]));
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 1);
    assert!(b_bodies[0].get("kv_transfer_params").is_none());
    fx.finish().await;
}

/// 16b: a source whose engine reports a side-channel host that is not its
/// worker URL's host is planned but never fetched from. The reported address
/// is unverified, so without an operator pin for that host the request goes
/// out unchanged and is counted as `untrusted_endpoint`, and no source slot is
/// taken.
#[tokio::test]
async fn s16b_untrusted_side_channel_host_is_not_fetched_from() {
    let (fx, prompt) = active_fixture(
        35,
        Options::new(&[("a", "m"), ("b", "m")]).active(&[
            ("a", PeerLookupMock::new("fp").host("10.255.0.9")),
            ("b", PeerLookupMock::new("fp")),
        ]),
    )
    .await;
    let source_url = fx.mock("a").url.clone();

    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("untrusted_endpoint", 1)]));
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 1);
    assert!(b_bodies[0].get("kv_transfer_params").is_none());
    let policy = kv_policy(&fx);
    let kv = policy
        .as_any()
        .downcast_ref::<KvAwarePolicy>()
        .expect("kv_aware policy");
    assert_eq!(kv.peer_fetch_inflight(&source_url), 0);
    fx.finish().await;
}

/// 17: the fetch address follows the source's current record. The source first
/// reports R1 and a planned request is sent with R1's engine id and port. The
/// engine then reports R2 (new engine id and port, same layout fingerprint) and
/// the router rediscovers it by dropping and re-adding the worker. The next
/// planned request must carry R2, never R1.
///
/// A race between planning and the grant inside one request cannot be forced
/// from outside; the unit tests in `kv_aware.rs` cover that interleaving.
#[tokio::test]
async fn s17_rediscovered_source_record_replaces_the_old_address() {
    const R2_ENGINE: &str = "a-rank0-restarted";
    const R2_PORT: u16 = 5650;
    let (mut fx, prompt) = active_fixture(
        35,
        Options::new(&[("a", "m"), ("b", "m")]).active(&both_report_fp()),
    )
    .await;

    // R1.
    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("sent", 1)]));
    let first = fx.mock("b").bodies();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0]["kv_transfer_params"], expected_peer_params());

    // Drain A's held requests so the router can drop and re-add it cleanly.
    fx.mock("a").release_held();
    for task in fx.held.drain(..) {
        assert_eq!(task.await.expect("held request task"), 200);
    }
    fx.mock("a").rearm_held();

    // The engine now reports R2; rediscovery runs on re-adding the worker.
    let url = fx.mock("a").url.clone();
    fx.mock("a")
        .set_peer_lookup(PeerLookupMock::new("fp").at(R2_ENGINE, R2_PORT));
    fx.mock("a").reset_subscribed();
    for route in ["remove_worker", "add_worker"] {
        let request = Request::builder()
            .method("POST")
            .uri(format!("/{route}?url={url}"))
            .body(Body::empty())
            .unwrap();
        let response = fx.app.clone().oneshot(request).await.expect("response");
        assert_eq!(response.status(), 200, "{route}");
    }
    let rediscovered = peer_endpoint_of(&fx, "a").expect("source address registered");
    assert_eq!(&*rediscovered.engine_id, R2_ENGINE);
    assert_eq!(rediscovered.port, R2_PORT);
    fx.mock("a").wait_subscribed().await;

    // R2: same setup on a fresh prompt.
    let prompt = seq(36, 1700);
    fx.mock("a")
        .store_prefix(&prompt, 100, Residency::Device)
        .await;
    fx.converge(&prompt, "a", 100).await;
    fx.make_busy("a", &prompt[..1600], 300, 2).await;
    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("sent", 1)]));
    let second: Vec<_> = fx
        .mock("b")
        .bodies()
        .into_iter()
        .filter(|body| body["prompt"] == json!(prompt))
        .collect();
    assert_eq!(second.len(), 1);
    let params = &second[0]["kv_transfer_params"];
    assert_eq!(params["remote_engine_id"], R2_ENGINE);
    assert_eq!(params["remote_port"], R2_PORT);
    fx.finish().await;
}

// ---------------------------------------------------------------------------
// Kill switch: POST /peer_fetch flips active mode at runtime.
// ---------------------------------------------------------------------------

const PEER_FETCH_GAUGE: &str = "vllm_router_peer_fetch_enabled";

/// POST `{"enabled": enabled}` to the kill switch; returns status and body.
async fn set_peer_fetch(app: &Router, enabled: bool) -> (u16, serde_json::Value) {
    let request = Request::builder()
        .method("POST")
        .uri("/peer_fetch")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "enabled": enabled }).to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.expect("router response");
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    (status, serde_json::from_slice(&body).expect("JSON body"))
}

/// The kill switch gauge's current value, if it has been set.
fn peer_fetch_gauge() -> Option<f64> {
    metrics().render().lines().find_map(|line| {
        line.strip_prefix(PEER_FETCH_GAUGE)
            .and_then(|rest| rest.strip_prefix(' '))
            .and_then(|value| value.parse().ok())
    })
}

/// 18: disabling the switch keeps routing and planning (`planned` is still
/// counted) but the planned request goes out without `kv_transfer_params`
/// and is not counted on the requests counter; enabling it sends again.
#[tokio::test]
async fn s18_kill_switch_endpoint_stops_and_resumes_peer_fetch() {
    let (fx, prompt) = active_fixture(
        61,
        Options::new(&[("a", "m"), ("b", "m")]).active(&both_report_fp()),
    )
    .await;

    // Enabled: the planned request is fetched.
    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("sent", 1)]));

    // Disable.
    let (status, body) = set_peer_fetch(&fx.app, false).await;
    assert_eq!(status, 200);
    assert_eq!(body["enabled"], json!(false));
    assert_eq!(peer_fetch_gauge(), Some(0.0));

    // Disabled: still planned, but nothing sent and no params reach B.
    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert!(sent.is_empty(), "{sent:?}");
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 2);
    assert!(b_bodies[1].get("kv_transfer_params").is_none());

    // Enable again: sent.
    let (status, body) = set_peer_fetch(&fx.app, true).await;
    assert_eq!(status, 200);
    assert_eq!(body["enabled"], json!(true));
    assert_eq!(peer_fetch_gauge(), Some(1.0));
    let ((status, plans), sent) =
        request_outcomes_of(outcomes_of(fx.complete(&prompt, None))).await;
    assert_eq!(status, 200);
    assert_eq!(plans, outcomes(&[("planned", 1)]));
    assert_eq!(sent, outcomes(&[("sent", 1)]));
    let b_bodies = fx.mock("b").bodies();
    assert_eq!(b_bodies.len(), 3);
    assert!(b_bodies[2].get("kv_transfer_params").is_some());
    fx.finish().await;
}
