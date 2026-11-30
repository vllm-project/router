#![cfg(all(test, feature = "cpu", feature = "ready"))]

use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use super::*;
use crate::core::{BasicWorker, WorkerType};
use crate::kv_index::request_hash::BlockKeyGenerator;
use crate::kv_index::source::test_support::{
    event_batch, full_binding, full_store, gpu_remove, warm_full,
};
use crate::kv_index::wire::ExternalBlockHash;
use crate::kv_index::{AllBlocksCleared, KVEvent, SourceBinding, StorageTier, TierMatch};
use crate::policies::{KvRequestContext, LoadBalancingPolicy};
use crate::protocols::spec::{CacheIdentity, RoutingPrompt};

fn policy() -> KvAwarePolicy {
    let cfg = r#"{"ttft_slo_secs": 20, "attention_crossover_tokens": 0, "prefill_rate": 1, "eviction_interval_secs": 0}"#;
    KvAwarePolicy::default().with_smetric(serde_json::from_str(cfg).unwrap())
}

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(BasicWorker::new(url.into(), WorkerType::Regular))
}

fn info(src: &str, model: &str) -> WorkerKvInfo {
    let key = CacheKey {
        model: Arc::from(model),
        block_size: 4,
    };
    WorkerKvInfo {
        instance_id: src.into(),
        block_size: Some(4),
        ranks: vec![0],
        default_rank: Some(0),
        cache_key: Some(key),
    }
}

fn binding(src: &str, dp_rank: u32) -> Arc<SourceBinding> {
    let b = full_binding(
        RoutableTarget {
            instance_id: Arc::from(src),
            dp_rank,
        },
        4,
    );
    b.begin_empty(1);
    Arc::new(b)
}

fn reg(p: &KvAwarePolicy, w: &Arc<dyn Worker>, m: &WorkerKvInfo, s: Arc<dyn TieredMatchProvider>) {
    p.register_kv_worker(w.as_ref(), Some(m), Some(s));
}

fn registered_fixture() -> (KvAwarePolicy, Arc<SourceBinding>, Arc<dyn Worker>) {
    let (p, src, w) = (policy(), binding("engine", 0), worker("grpc://worker:1"));
    reg(&p, &w, &info("engine", "model"), src.clone());
    (p, src, w)
}

fn store(b: &SourceBinding, seq: u64) {
    warm_full(b, seq, &(1..=12).collect::<Vec<_>>());
}

fn store_on(b: &SourceBinding, seq: u64, rank: u32, medium: &str) {
    let mut stored = full_store(&(1..=12).collect::<Vec<_>>(), 4, None);
    stored.medium = Some(medium.into());
    let mut batch = event_batch(vec![KVEvent::BlockStored(stored)]);
    batch.data_parallel_rank = Some(rank);
    b.apply_batch(seq, &batch).unwrap();
}

fn clear(b: &SourceBinding, seq: u64) {
    let mut batch = event_batch(vec![KVEvent::AllBlocksCleared(AllBlocksCleared {})]);
    batch.data_parallel_rank = Some(0);
    b.apply_batch(seq, &batch).unwrap();
}

fn context(chars: usize, token_ids: &[u32]) -> RoutingContext<'_> {
    let prompt = RoutingPrompt {
        text: "x".repeat(chars),
        est_hit_chars: chars,
        cache_identity: CacheIdentity::Shared,
    };
    let kv = KvRequestContext {
        token_ids,
        lora_name: None,
        cache_salt: None,
        allow_credit: true,
    };
    RoutingContext {
        prompt: Some(prompt),
        allow_affinity: true,
        colocated: true,
        route: "/v1/chat/completions",
        loads: None,
        kv: Some(kv),
    }
}

fn select_work(p: &KvAwarePolicy, w: &Arc<dyn Worker>, ctx: &RoutingContext<'_>) -> (u64, bool) {
    let t = p
        .select_request(std::slice::from_ref(w), None, None, ctx)
        .unwrap()
        .1
        .unwrap();
    (t.work, t.sample_rate)
}

fn work(p: &KvAwarePolicy, w: &Arc<dyn Worker>, tokens: &[u32], chars: usize) -> (u64, bool) {
    select_work(p, w, &context(chars, tokens))
}

#[test]
fn block_credit_and_cost_units_survive_the_shared_selection_path() {
    let (p, src, w) = registered_fixture();
    store(&src, 1);
    for (n, rem, sample) in [
        (13, 1, true),
        (9, 1, true),
        (8, 4, true),
        (7, 3, true),
        (3, 3, true),
        (0, 0, false),
    ] {
        let ids: Vec<_> = (1..=n).collect();
        assert_eq!(work(&p, &w, &ids, 13), (rem, sample));
    }
}

#[test]
fn event_removal_clear_and_suspension_change_admitted_work() {
    let (p, src, w) = registered_fixture();
    let tokens: Vec<_> = (1..=13).collect();
    store(&src, 1);
    let keys = BlockKeyGenerator::new(4, 0).generate_block_keys(&(1..=12).collect::<Vec<_>>());
    let rm = gpu_remove(Some(0), vec![ExternalBlockHash::Bytes(keys[1].to_vec())]);
    src.apply_batch(2, &event_batch(vec![rm])).unwrap();
    assert_eq!(work(&p, &w, &tokens, 13), (9, true));
    src.suspend_for_test();
    assert_eq!(work(&p, &w, &tokens, 13), (13, false));
    src.resume_for_test();
    assert_eq!(work(&p, &w, &tokens, 13), (9, true));
    clear(&src, 3);
    assert_eq!(work(&p, &w, &tokens, 13), (13, true));
}

#[test]
fn lower_tiers_and_other_namespaces_do_not_reduce_smetric_work_or_poison_sampling() {
    let (p, src, w) = registered_fixture();
    let tokens: Vec<_> = (1..=13).collect();
    store_on(&src, 1, 0, "CPU");
    assert_eq!(work(&p, &w, &tokens, 13), (13, false));
    clear(&src, 2);
    store(&src, 3);

    let mut empty_lora = context(13, &tokens);
    empty_lora.kv.as_mut().unwrap().lora_name = Some("");
    assert_eq!(select_work(&p, &w, &empty_lora), (1, true));

    for (lora, salt, credit) in [
        (Some("undeclared-adapter"), None, true),
        (None, Some("private"), true),
        (None, None, false),
    ] {
        let mut ctx = context(13, &tokens);
        let kv = ctx.kv.as_mut().unwrap();
        (kv.lora_name, kv.cache_salt, kv.allow_credit) = (lora, salt, credit);
        assert_eq!(select_work(&p, &w, &ctx), (13, false));
    }
}

#[test]
fn root_proof_cold_miss_and_mid_lookup_invalidation_govern_credit_and_sampling() {
    struct MatrixProvider(Mutex<(bool, bool, u32, bool)>);
    impl TieredMatchProvider for MatrixProvider {
        fn is_target_ready(&self, _: &RoutableTarget) -> bool {
            self.0.lock().0
        }
        fn is_cold_miss_verified(&self, _: &RoutableTarget, _: Option<&str>) -> bool {
            self.0.lock().1
        }
        fn matches(&self, _: &[u32], _: u32, _: Option<&str>, dp_rank: u32) -> Vec<TierMatch> {
            let mut st = self.0.lock();
            if st.3 {
                (st.0, st.1) = (false, false);
            }
            if st.2 == 0 {
                return Vec::new();
            }
            let target = RoutableTarget {
                instance_id: Arc::from("assumed-plain"),
                dp_rank,
            };
            vec![TierMatch {
                target,
                tier: StorageTier::Device,
                segments: vec![(0, st.2)],
            }]
        }
    }

    let (p, w) = (policy(), worker("grpc://worker:1"));
    let provider = Arc::new(MatrixProvider(Mutex::new((false, false, 0, false))));
    reg(&p, &w, &info("assumed-plain", "model"), provider.clone());
    let tokens: Vec<_> = (1..=13).collect();
    for (state, expected) in [
        ((false, false, 0, false), (13, false)),
        ((false, true, 0, false), (13, true)),
        ((true, false, 3, false), (1, false)),
        ((true, false, 0, false), (13, false)),
        ((true, true, 3, true), (13, false)),
    ] {
        *provider.0.lock() = state;
        assert_eq!(work(&p, &w, &tokens, 13), expected, "{state:?}");
    }
}

#[test]
fn shared_queries_keep_model_cache_identities_separate() {
    struct SharedDenseProvider(AtomicUsize);
    impl TieredMatchProvider for SharedDenseProvider {
        fn target_scoped(&self) -> bool {
            false
        }
        fn matches(&self, _: &[u32], _: u32, _: Option<&str>, _: u32) -> Vec<TierMatch> {
            self.0.fetch_add(1, AtomicOrdering::Relaxed);
            let target = RoutableTarget {
                instance_id: Arc::from("hot"),
                dp_rank: 0,
            };
            vec![TierMatch {
                target,
                tier: StorageTier::Device,
                segments: vec![(0, 3)],
            }]
        }
    }

    let provider = Arc::new(SharedDenseProvider(AtomicUsize::new(0)));
    let (cold, hot) = (worker("grpc://cold:1"), worker("grpc://hot:1"));
    hot.increment_load();
    let workers = [cold.clone(), hot.clone()];
    let tokens: Vec<_> = (1..=13).collect();

    for (cold_m, hot_m, expected_calls) in [
        ("cold-model", "hot-model", 2),
        ("same-model", "same-model", 1),
    ] {
        provider.0.store(0, AtomicOrdering::Relaxed);
        let p = policy();
        reg(&p, &cold, &info("cold", cold_m), provider.clone());
        reg(&p, &hot, &info("hot", hot_m), provider.clone());
        let (picked, tracker) = p
            .select_request(&workers, None, None, &context(13, &tokens))
            .unwrap();
        assert_eq!((picked, tracker.unwrap().work), (1, 1));
        assert_eq!(provider.0.load(AtomicOrdering::Relaxed), expected_calls);
    }
}

#[test]
fn retired_worker_cannot_overwrite_or_remove_its_same_url_replacement() {
    let p = policy();
    let (old_src, new_src) = (binding("old", 0), binding("new", 0));
    let (old, new) = (worker("grpc://same:1"), worker("grpc://same:1"));
    let tokens: Vec<_> = (1..=13).collect();
    reg(&p, &old, &info("old", "model"), old_src.clone());
    store(&old_src, 1);
    assert_eq!(work(&p, &new, &tokens, 13).0, 13);
    reg(&p, &new, &info("new", "model"), new_src.clone());
    store(&new_src, 1);
    p.on_worker_removed(&old);
    p.unregister_kv_worker(old.url());
    reg(&p, &old, &info("old", "model"), old_src);
    assert_eq!(work(&p, &new, &tokens, 13).0, 1);
    assert!(p
        .select_request(&[old], None, None, &context(13, &tokens))
        .is_none());
}

#[test]
fn explicit_rank_and_confirmed_default_rank_are_required_for_binding() {
    let p = policy();
    let (r0, r1) = (binding("engine", 0), binding("engine", 1));
    let (pinned, unpinned) = (worker("grpc://worker:1@1"), worker("grpc://worker:1"));
    let mut meta = info("engine", "model");
    (meta.ranks, meta.default_rank) = (vec![0, 1], None);
    reg(&p, &pinned, &meta, r0.clone());
    reg(&p, &unpinned, &meta, r0.clone());
    let tokens: Vec<_> = (1..=13).collect();
    store(&r0, 1);
    assert_eq!(
        (
            work(&p, &pinned, &tokens, 13).0,
            work(&p, &unpinned, &tokens, 13).0
        ),
        (13, 13)
    );

    meta.ranks = vec![0];
    reg(&p, &unpinned, &meta, r0.clone());
    assert_eq!(work(&p, &unpinned, &tokens, 13).0, 13);
    meta.default_rank = Some(0);
    reg(&p, &unpinned, &meta, r0);
    assert_eq!(work(&p, &unpinned, &tokens, 13), (1, true));

    (meta.ranks, meta.default_rank) = (vec![0, 1], None);
    reg(&p, &pinned, &meta, r1.clone());
    store_on(&r1, 1, 1, "GPU");
    assert_eq!(work(&p, &pinned, &tokens, 13), (1, true));
}

#[test]
fn invalid_metadata_withdraws_cache_credit_without_blocking_routing() {
    let (p, src, w) = registered_fixture();
    let tokens: Vec<_> = (1..=13).collect();
    store(&src, 1);
    assert_eq!(work(&p, &w, &tokens, 13).0, 1);
    let mut meta = info("engine", "model");
    meta.block_size = Some(0);
    reg(&p, &w, &meta, src);
    assert_eq!(work(&p, &w, &tokens, 13), (13, false));
}

#[test]
fn ttft_budget_overrides_event_affinity_until_pending_work_is_released() {
    let (p, src) = (policy(), binding("hot", 0));
    let (cold, hot) = (worker("grpc://cold:1"), worker("grpc://hot:1"));
    reg(&p, &hot, &info("hot", "model"), src.clone());
    store(&src, 1);
    hot.increment_load();
    let tokens: Vec<_> = (1..=13).collect();
    let workers = [cold, hot.clone()];
    let pick = || {
        p.select_request(&workers, None, None, &context(13, &tokens))
            .unwrap()
            .0
    };
    assert_eq!(pick(), 1);
    let busy_tokens: Vec<_> = (100..140).collect();
    let mut busy_ctx = context(40, &busy_tokens);
    busy_ctx.prompt.as_mut().unwrap().est_hit_chars = 0;
    let busy = p
        .select_request(std::slice::from_ref(&hot), None, None, &busy_ctx)
        .unwrap()
        .1;
    assert_eq!(pick(), 0);
    drop(busy);
    assert_eq!(pick(), 1);
    clear(&src, 2);
    assert_eq!(pick(), 0);
}

#[test]
fn default_mode_does_not_use_an_unidentified_match_provider() {
    let p = KvAwarePolicy::default();
    let (src, w) = (binding("engine", 0), worker("grpc://worker:1"));
    let mut meta = info("engine", "model");
    meta.cache_key = None;
    store(&src, 1);
    reg(&p, &w, &meta, src);
    let r = p
        .select_worker_with_receipt(&[w], Some(&[1, 2, 3, 4, 5]), None, None, None, &[])
        .unwrap();
    assert_eq!(r.new_prefill_tokens, 5);
}
