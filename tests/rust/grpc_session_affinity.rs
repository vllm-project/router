#![cfg(all(feature = "cpu", feature = "ready"))]
//! Session placement on the native gRPC worker path. Each fixture has its own registry.

mod common;

use axum::http::{HeaderMap, StatusCode};
use common::create_test_context;
use common::mock_vllm_rs::{HoldGate, MockVllmRs, MockVllmRsServer as Server};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{sleep, timeout};
use vllm_router_rs::config::{
    ConnectionMode, PolicyConfig, RouterConfig, RoutingMode, SessionAffinityMode as Mode,
};
use vllm_router_rs::policies::PolicyFactory;
use vllm_router_rs::protocols::spec::CompletionRequest;
use vllm_router_rs::routers::http::{router::Router, vllm_pd_router::VllmPDRouter};
use vllm_router_rs::routers::RouterTrait;
use vllm_router_rs::server::AppContext;
use Mode::{Hard, Off, Soft};

async fn pool(n: usize, prefill: bool, gate: &HoldGate, token: u32) -> Vec<Server> {
    let mut workers = Vec::new();
    for _ in 0..n {
        let kv = prefill.then(|| {
            json!({
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_engine_id": "P",
                "remote_block_ids": [[7, 8]],
                "remote_host": "prefill",
                "remote_port": 5600,
                "tp_size": 1,
            })
        });
        let mock = MockVllmRs {
            hold: Some(gate.clone()),
            hold_prompt_token: Some(token),
            finish_kv_transfer_params: kv,
            ..Default::default()
        };
        workers.push(Server::spawn_with_state(mock).await);
    }
    workers
}

fn config(mode: Mode, policy: PolicyConfig) -> RouterConfig {
    RouterConfig {
        connection_mode: ConnectionMode::Grpc,
        policy,
        session_affinity: mode,
        worker_startup_timeout_secs: 30,
        worker_startup_check_interval_secs: 1,
        disable_retries: true,
        disable_circuit_breaker: true,
        ..Default::default()
    }
}

struct Fixture {
    router: Arc<dyn RouterTrait>,
    ctx: Arc<AppContext>,
    pools: Vec<Vec<Server>>,
    gate: HoldGate,
}

fn urls(pool: &[Server]) -> Vec<String> {
    pool.iter().map(|w| w.grpc_url.clone()).collect()
}

impl Fixture {
    async fn regular(n: usize, mut cfg: RouterConfig) -> Self {
        let gate = HoldGate::hold_all();
        let workers = pool(n, false, &gate, 999).await;
        let urls = urls(&workers);
        cfg.mode = RoutingMode::Regular {
            worker_urls: urls.clone(),
        };
        let ctx = create_test_context(cfg);
        let router = Router::new(urls, &ctx).await.unwrap();
        router.pin_test_token_ids(vec![1]);
        Self {
            router: Arc::new(router),
            ctx,
            pools: vec![workers],
            gate,
        }
    }

    async fn pd(modes: [Mode; 2], sizes: [usize; 2], policy: PolicyConfig) -> Self {
        let gate = HoldGate::hold_all();
        // Distinct tokens allow the same session to exercise one stage at a time.
        let p = pool(sizes[0], true, &gate, 999).await;
        let d = pool(sizes[1], false, &gate, 1000).await;
        let prefill_urls: Vec<_> = urls(&p).into_iter().map(|url| (url, None)).collect();
        let decode_urls = urls(&d);
        let [pp, dp] = modes.map(|m| {
            if m == Off {
                PolicyConfig::RoundRobin
            } else {
                policy.clone()
            }
        });
        let mut cfg = config(modes[0], policy);
        if modes[0] != modes[1] {
            cfg.session_affinity = Off;
            cfg.prefill_session_affinity = Some(modes[0]);
            cfg.decode_session_affinity = Some(modes[1]);
        }
        cfg.mode = RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: decode_urls.clone(),
            prefill_policy: Some(pp.clone()),
            decode_policy: Some(dp.clone()),
            discovery_address: None,
        };
        let ctx = create_test_context(cfg);
        let registry = &ctx.policy_registry;
        let affinity = registry.kv_affinity_table();
        registry.set_prefill_policy(PolicyFactory::create_from_config(&pp, Some(&affinity)));
        registry.set_decode_policy(PolicyFactory::create_from_config(&dp, Some(&affinity)));
        let router = VllmPDRouter::new(prefill_urls, decode_urls, None, &ctx)
            .await
            .unwrap();
        router.pin_test_token_ids(vec![1]);
        Self {
            router: Arc::new(router),
            ctx,
            pools: vec![p, d],
            gate,
        }
    }

    fn hits(&self) -> Vec<Vec<usize>> {
        self.pools
            .iter()
            .map(|pool| {
                pool.iter()
                    .map(|s| s.state.captured.lock().unwrap().len())
                    .collect()
            })
            .collect()
    }

    async fn turn(&self, id: &str) -> Vec<usize> {
        self.pick(Some(id), Some(id), false).await
    }

    async fn pick(&self, header: Option<&str>, body: Option<&str>, stream: bool) -> Vec<usize> {
        let before = self.hits();
        send(self.router.as_ref(), header, body, 1, stream).await;
        self.hits()
            .iter()
            .zip(before)
            .map(|(now, was)| {
                let delta: Vec<_> = now.iter().zip(was).map(|(a, b)| a - b).collect();
                assert_eq!(delta.iter().sum::<usize>(), 1, "{delta:?}");
                delta.iter().position(|d| *d == 1).unwrap()
            })
            .collect()
    }

    async fn hold(
        &self,
        id: Option<&'static str>,
        stage: usize,
        index: usize,
    ) -> tokio::task::JoinHandle<()> {
        let router = self.router.clone();
        let before = self.hits()[stage][index];
        let task =
            tokio::spawn(
                async move { send(router.as_ref(), id, id, 999 + stage as u32, false).await },
            );
        timeout(Duration::from_secs(5), async {
            while self.hits()[stage][index] == before {
                assert!(!task.is_finished(), "hold finished early");
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("hold did not reach the pinned worker");
        task
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.gate.release();
    }
}

async fn send(
    router: &dyn RouterTrait,
    header: Option<&str>,
    body: Option<&str>,
    token: u32,
    stream: bool,
) {
    let mut headers = HeaderMap::new();
    if let Some(id) = header {
        headers.insert("x-session-id", id.parse().unwrap());
    }
    let mut data = json!({"model":"test-model","prompt":[token],"max_tokens":1,"stream":stream});
    if let Some(id) = body {
        data["session_params"] = json!({"session_id":id});
    }
    let request: CompletionRequest = serde_json::from_value(data).unwrap();
    timeout(Duration::from_secs(12), async {
        let response = router
            .route_completion(Some(&headers), &request, None)
            .await;
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{bytes:?}");
        if stream {
            assert!(String::from_utf8_lossy(&bytes).contains("[DONE]"));
        }
    })
    .await
    .expect("completion timed out");
}

async fn wave(f: Fixture, modes: &[Mode], least_load: bool) {
    let first = f.turn("wave").await;
    let mut rotated = vec![false; modes.len()];
    for _ in 1..4 {
        let next = f.turn("wave").await;
        for i in 0..modes.len() {
            rotated[i] |= first[i] != next[i];
        }
    }
    for (i, mode) in modes.iter().enumerate() {
        assert_eq!(rotated[i], *mode == Off, "stage {i}");
    }
    for (stage, &mode) in modes.iter().enumerate() {
        if mode == Off {
            continue;
        }
        // A previous P overlap can change the live D pin.
        let baseline = f.turn("wave").await;
        let index = baseline[stage];
        if least_load && mode == Soft && f.pools[stage].len() == 2 {
            let pinned = f.hold(Some("wave"), stage, index).await;
            let peer = f.hold(None, stage, 1 - index).await;
            assert_eq!(f.turn("wave").await[stage], index);
            assert!(!pinned.is_finished() && !peer.is_finished());
            f.gate.release();
            pinned.await.unwrap();
            peer.await.unwrap();
            f.gate.rearm();
        }
        let task = f.hold(Some("wave"), stage, index).await;
        let next = f.turn("wave").await;
        assert!(!task.is_finished());
        for (i, setting) in modes.iter().enumerate() {
            if *setting == Hard {
                assert_eq!(baseline[i], next[i]);
            } else if i == stage {
                assert_ne!(index, next[i]);
            }
        }
        f.gate.release();
        task.await.unwrap();
        f.gate.rearm();
        assert_eq!(f.turn("wave").await[stage], next[stage]);
    }
}

macro_rules! pd_cases {
    ($($name:ident: $p:ident,$d:ident,$prefill_count:literal,$decode_count:literal;)*) => {$(
        #[tokio::test]
        async fn $name() {
            let modes = [$p, $d];
            let sizes = [$prefill_count, $decode_count];
            let f = Fixture::pd(modes, sizes, PolicyConfig::LeastLoad).await;
            wave(f, &modes, true).await;
        }
    )*}
}
pd_cases! {
    both_hard: Hard,Hard,2,2;
    both_soft: Soft,Soft,2,2;
    prefill_hard: Hard,Off,2,2;
    prefill_soft: Soft,Off,2,2;
    decode_hard: Off,Hard,2,2;
    decode_soft: Off,Soft,2,2;
    hard_soft: Hard,Soft,2,2;
    soft_hard: Soft,Hard,2,2;
    both_off: Off,Off,2,2;
    single_prefill: Hard,Soft,1,2;
    single_decode: Soft,Hard,2,1;
    four_decodes: Hard,Soft,2,4;
}

#[tokio::test]
async fn regular_hard() {
    wave(
        Fixture::regular(2, config(Hard, PolicyConfig::LeastLoad)).await,
        &[Hard],
        true,
    )
    .await;
}
#[tokio::test]
async fn regular_soft() {
    wave(
        Fixture::regular(2, config(Soft, PolicyConfig::LeastLoad)).await,
        &[Soft],
        true,
    )
    .await;
}

macro_rules! cases {
    ($($name:ident: $call:expr;)*) => {$(
        #[tokio::test]
        async fn $name(){ $call.await; }
    )*};
}

async fn fair_share(loads: &[usize], move_pin: bool) {
    let f = Fixture::regular(loads.len(), config(Soft, PolicyConfig::RoundRobin)).await;
    check_share(&f, 0, loads, move_pin).await;
}

async fn pd_share(modes: [Mode; 2], stage: usize) {
    let f = Fixture::pd(modes, [2, 2], PolicyConfig::RoundRobin).await;
    for (loads, moved) in [
        ([1, 1], false),
        ([2, 1], true),
        ([3, 0], true),
        ([1, 2], false),
    ] {
        check_share(&f, stage, &loads, moved).await;
    }
}

async fn check_share(f: &Fixture, stage: usize, loads: &[usize], move_pin: bool) {
    let first = f.turn("fair").await[stage];
    // Re-align after a previous wave moved the pin.
    for _ in loads {
        if f.pick(None, None, false).await[stage] == first {
            break;
        }
    }
    let mut order = Vec::new();
    for _ in loads {
        order.push(f.pick(None, None, false).await[stage]);
    }
    assert_eq!(order.last(), Some(&first));
    // Unkeyed requests advance round robin without touching the pin.
    // The pinned worker comes last in the next complete cycle.
    let mut tasks = Vec::new();
    for level in 0..*loads.iter().max().unwrap() {
        for (i, &worker) in order.iter().enumerate() {
            if loads[(i + 1) % loads.len()] > level {
                tasks.push(f.hold(None, stage, worker).await);
            } else {
                assert_eq!(f.pick(None, None, false).await[stage], worker);
            }
        }
    }
    order.rotate_right(1);
    for (&index, &load) in order.iter().zip(loads) {
        let worker = f
            .ctx
            .worker_registry
            .get_by_url(&f.pools[stage][index].grpc_url)
            .unwrap();
        assert_eq!(worker.load(), load);
    }
    let next = f.turn("fair").await[stage];
    assert_eq!(next != first, move_pin);
    assert!(tasks.iter().all(|task| !task.is_finished()));
    f.gate.release();
    for task in tasks {
        task.await.unwrap();
    }
    f.gate.rearm();
    assert_eq!(f.turn("fair").await[stage], next);
}

cases! {
    both_prefill_share: pd_share([Soft, Soft], 0);
    both_decode_share: pd_share([Soft, Soft], 1);
    prefill_only_share: pd_share([Soft, Off], 0);
    decode_only_share: pd_share([Off, Soft], 1);
    equal_pair: fair_share(&[1,1],false);
    at_share: fair_share(&[2,1],true);
    above_share: fair_share(&[3,0],true);
    below_share: fair_share(&[1,2],false);
    one_busy: fair_share(&[1,0,0],true);
    equal_triple: fair_share(&[1,1,1],false);
    triple_at_share: fair_share(&[2,1,1],true);
    extra_idle: fair_share(&[1,1,0],true);
    singleton: fair_share(&[1],false);
}

async fn identity(mode: Mode, header: Option<&str>, body: Option<&str>, stream: bool) {
    let f = Fixture::regular(2, config(mode, PolicyConfig::RoundRobin)).await;
    let first = f.pick(header, body, stream).await;
    for i in 1..4 {
        let different = format!("different-{i}");
        let current = if header.is_some() && body.is_some() {
            Some(different.as_str())
        } else {
            body
        };
        let pick = f.pick(header, current, stream).await;
        let rotates = mode == Off || (header.is_none() && body.is_none());
        assert_eq!(first != pick, rotates && i % 2 == 1);
    }
}

enum Event {
    Finish,
    Unknown,
    Inflight,
    Isolation,
    Expire,
    Refresh,
    Unhealthy,
    Remove,
    Readd,
    Retry,
}

async fn lifecycle(mode: Mode, event: Event) {
    let mut cfg = config(mode, PolicyConfig::RoundRobin);
    if matches!(event, Event::Expire | Event::Refresh) {
        cfg.session_affinity_ttl_secs = 2;
    }
    cfg.disable_retries = !matches!(event, Event::Retry);
    let f = Fixture::regular(2, cfg).await;
    let first = f.turn("a").await;
    let server = &f.pools[0][first[0]];
    let registry = &f.ctx.policy_registry;
    let worker = f.ctx.worker_registry.get_by_url(&server.grpc_url).unwrap();
    match event {
        Event::Finish => registry.finish_session("a"),
        Event::Unknown => registry.finish_session("unknown"),
        Event::Inflight => {
            let task = f.hold(Some("a"), 0, first[0]).await;
            registry.finish_session("a");
            f.gate.release();
            task.await.unwrap();
        }
        Event::Isolation => {
            assert_ne!(first, f.turn("b").await);
            registry.finish_session("b");
        }
        Event::Expire => sleep(Duration::from_millis(2200)).await,
        Event::Refresh => {
            for _ in 0..3 {
                sleep(Duration::from_millis(800)).await;
                assert_eq!(first, f.turn("a").await);
            }
        }
        Event::Unhealthy => worker.set_healthy(false),
        Event::Remove | Event::Readd => f.router.remove_worker(&server.grpc_url),
        Event::Retry => {
            server
                .state
                .failures_remaining
                .store(1, std::sync::atomic::Ordering::Relaxed);
            let before = f.hits();
            send(f.router.as_ref(), Some("a"), Some("a"), 1, false).await;
            for (old, new) in before[0].iter().zip(&f.hits()[0]) {
                assert_eq!(*old + 1, *new);
            }
            assert_eq!(worker.load(), 0);
            // Retry bypasses a failed attempt without rebinding the session.
            assert_eq!(f.turn("a").await, first);
            return;
        }
    }
    let next = f.turn("a").await;
    assert_eq!(
        first == next,
        matches!(event, Event::Unknown | Event::Isolation | Event::Refresh)
    );
    if matches!(event, Event::Readd) {
        f.router.add_worker(&server.grpc_url).await.unwrap();
    }
    if matches!(event, Event::Unhealthy) {
        worker.set_healthy(true);
    }
    assert_eq!(next, f.turn("a").await);
}

async fn concurrent(mode: Mode, warm: bool, many: bool) {
    let f = Fixture::regular(2, config(mode, PolicyConfig::RoundRobin)).await;
    if warm {
        f.turn("a").await;
    }
    if many {
        f.turn("b").await;
    }
    let before = f.hits();
    futures_util::future::join_all((0..8).map(|i| {
        let id = if many && i % 2 == 1 { "b" } else { "a" };
        send(f.router.as_ref(), Some(id), Some(id), 1, false)
    }))
    .await;
    let mut counts: Vec<_> = f.hits()[0]
        .iter()
        .zip(&before[0])
        .map(|(a, b)| a - b)
        .collect();
    counts.sort();
    assert_eq!(counts.iter().sum::<usize>(), 8);
    if mode == Hard {
        assert_eq!(counts, if many { vec![4, 4] } else { vec![0, 8] });
    } else {
        // join_all polls every request before the mock can reply.
        assert!(counts[0] > 0, "soft did not spill any concurrent turns");
    }
    for w in f.ctx.worker_registry.get_all() {
        assert_eq!(w.load(), 0);
    }
    if mode == Soft {
        // Read the single live binding before another request can change it.
        let pin = f.ctx.policy_registry.session_affinity();
        let bound: Vec<_> = f.pools[0]
            .iter()
            .enumerate()
            .filter_map(|(i, server)| {
                let worker = f.ctx.worker_registry.get_by_url(&server.grpc_url).unwrap();
                (pin.active_sessions(worker.as_ref()) == 1).then_some(i)
            })
            .collect();
        assert_eq!(bound.len(), 1);
        assert_eq!(f.turn("a").await, bound);
    } else {
        assert_eq!(f.turn("a").await, f.turn("a").await);
    }
}

async fn policy(mode: Mode, policy: PolicyConfig) {
    wave(
        Fixture::regular(2, config(mode, policy)).await,
        &[mode],
        false,
    )
    .await;
}

macro_rules! mode_cases{
    ($module:ident,$mode:ident)=>{
        mod $module{
            use super::*;
            cases!{
                header: identity($mode,Some("key"),None,false);
                body: identity($mode,None,Some("key"),false);
                conflict: identity($mode,Some("key"),Some("other"),false);
                missing: identity($mode,None,None,false);
                special: identity($mode,Some("a:b|c-1"),None,false);
                stream: identity($mode,Some("key"),None,true);
                finish: lifecycle($mode,Event::Finish);
                unknown: lifecycle($mode,Event::Unknown);
                inflight: lifecycle($mode,Event::Inflight);
                isolation: lifecycle($mode,Event::Isolation);
                expire: lifecycle($mode,Event::Expire);
                refresh: lifecycle($mode,Event::Refresh);
                unhealthy: lifecycle($mode,Event::Unhealthy);
                remove: lifecycle($mode,Event::Remove);
                readd: lifecycle($mode,Event::Readd);
                retry: lifecycle($mode,Event::Retry);
                random: policy($mode,PolicyConfig::Random);
                round_robin: policy($mode,PolicyConfig::RoundRobin);
                cache: policy($mode,PolicyConfig::CacheAware{cache_threshold:0.3,balance_abs_threshold:64,balance_rel_threshold:1.5,eviction_interval_secs:60,max_tree_size:1<<24, cache_block_size: None,});
                new_session: concurrent($mode,false,false);
                warm_session: concurrent($mode,true,false);
            }
        }
    }
}
mode_cases!(hard, Hard);
mode_cases!(soft, Soft);
cases! {
    many_sessions: concurrent(Hard,true,true);
    disabled: identity(Off,Some("key"),None,false);
}

async fn pd_failure(mode: Mode, stage: usize) {
    let f = Fixture::pd([mode; 2], [2, 2], PolicyConfig::LeastLoad).await;
    let first = f.turn("failover").await;
    let failed = &f.pools[stage][first[stage]];
    let worker = f.ctx.worker_registry.get_by_url(&failed.grpc_url).unwrap();
    worker.set_healthy(false);
    let next = f.turn("failover").await;
    assert_ne!(first[stage], next[stage]);
    assert_eq!(first[1 - stage], next[1 - stage]);
    worker.set_healthy(true);
    assert_eq!(f.turn("failover").await, next);
}

async fn cancel(mode: Mode) {
    let f = Fixture::regular(2, config(mode, PolicyConfig::LeastLoad)).await;
    let first = f.turn("cancel").await;
    let task = f.hold(Some("cancel"), 0, first[0]).await;
    let worker = f
        .ctx
        .worker_registry
        .get_by_url(&f.pools[0][first[0]].grpc_url)
        .unwrap();
    assert_eq!(worker.load(), 1);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    f.gate.release();
    timeout(Duration::from_secs(5), async {
        while worker.load() != 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled request still counts towards fair share");
    assert_eq!(first, f.turn("cancel").await);
}

cases! {
    hard_prefill_failure: pd_failure(Hard, 0);
    hard_decode_failure: pd_failure(Hard, 1);
    soft_prefill_failure: pd_failure(Soft, 0);
    soft_decode_failure: pd_failure(Soft, 1);
    hard_cancel: cancel(Hard);
    soft_cancel: cancel(Soft);
}
