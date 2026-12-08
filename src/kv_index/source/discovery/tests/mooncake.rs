#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;

#[test]
fn mooncake_pool_access_comes_only_from_the_matching_operator_layout() {
    use crate::config::RoutingMode;
    use crate::kv_index::config::KvSourceOptions;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("layout.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "http://worker:8000@1": {
                "ranks": [{"rank": 1, "model": "model", "hash_block_size": 16,
                    "declared_groups": 1, "speculative_tokens": 0,
                    "groups": [{"kind": "full_attention", "block_size": 16}]}],
                "mooncake_pools": [{"access": {"data_master": "master:50051",
                    "backend_id": "pool", "tenant_id": "default", "groups": [{
                        "group_idx": 0, "chunk_tokens": 16,
                        "object_prefixes": ["model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@"]
                    }]}}]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let mode = RoutingMode::Regular {
        worker_urls: vec!["http://worker:8000".into()],
    };
    let load = |endpoint| {
        KvSourceOptions {
            layout: Some(&path),
            mooncake_endpoint: endpoint,
            publishers: &[],
            pd_publishers: &[],
            replay: &[],
            topics: &[],
            model: None,
            block_size: 16,
        }
        .load(&mode)
        .unwrap()
    };
    let sources = load(Some("tcp://127.0.0.1:5557")).regular;
    let worker = "http://worker:8000";
    let pools = MooncakeRegistry::operator_pools(&sources, worker, 1);
    assert_eq!(pools.len(), 1);
    assert_eq!(pools[0].endpoint.as_deref(), Some("tcp://127.0.0.1:5557"));
    assert_eq!(pools[0].access.data_master, "master:50051");
    assert_eq!(pools[0].access.groups[0].chunk_tokens, 16);
    assert!(MooncakeRegistry::operator_pools(&sources, worker, 0).is_empty());
    assert!(MooncakeRegistry::operator_pools(&sources, "http://other:8000", 1).is_empty());

    let disabled = load(None).regular;
    let pools = MooncakeRegistry::operator_pools(&disabled, worker, 1);
    assert_eq!(pools.len(), 1);
    assert!(pools[0].endpoint.is_none());
}

#[test]
fn mooncake_pool_chunks_must_align_to_the_verified_rank_layout() {
    let binding = crate::kv_index::SourceBinding::new(
        crate::kv_index::RoutableTarget {
            instance_id: "worker".into(),
            dp_rank: 0,
        },
        vec![crate::kv_index::CacheGroup {
            group_idx: 3,
            block_size: 64,
            kind: crate::kv_index::GroupRule::FullAttention,
        }],
        16,
        0,
        1024,
    )
    .unwrap();
    let mut access = crate::kv_index::PoolAccess {
        data_master: "master".into(),
        backend_id: "pool".into(),
        tenant_id: "default".into(),
        allow_mixed_media: false,
        groups: vec![crate::kv_index::PoolGroup {
            group_idx: 3,
            chunk_tokens: 32,
            object_prefixes: vec!["model@".into()],
        }],
    };
    assert!(binding.accepts_pool(&access));
    for invalid in [0, 8, 48, 128] {
        access.groups[0].chunk_tokens = invalid;
        assert!(!binding.accepts_pool(&access), "chunk {invalid}");
    }
    access.groups[0].chunk_tokens = 32;
    access.groups[0].group_idx = 4;
    assert!(!binding.accepts_pool(&access));
}

#[test]
fn mooncake_pool_index_survives_the_last_worker_and_is_released_on_shutdown() {
    let (supervisor, _) = KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
    let key = CacheKey {
        model: "model".into(),
        block_size: 16,
    };
    let index = supervisor.installed.acquire_identity(&key);
    supervisor.mooncake.pin(&key, &index, &supervisor.installed);
    supervisor.mooncake.pin(&key, &index, &supervisor.installed);
    // Removing the only worker must leave the Store's index domain available.
    supervisor.installed.release_identity(&key);
    let later_worker_index = supervisor.installed.acquire_identity(&key);
    assert!(Arc::ptr_eq(&index, &later_worker_index));
    supervisor.installed.release_identity(&key);
    supervisor.shutdown();
    assert!(!supervisor.installed.indexers.contains_key(&key));
}

#[test]
fn mooncake_pool_can_use_a_trusted_rank_with_a_cold_local_stream() {
    use crate::kv_index::source::test_support::full_binding;
    let lifecycle = WorkerLifecycle::new(Arc::new(AtomicBool::new(true)), true, None);
    let rank = full_binding(
        crate::kv_index::RoutableTarget {
            instance_id: "p".into(),
            dp_rank: 0,
        },
        16,
    );
    assert_eq!(rank.control.generation(), 0);
    assert_eq!(
        lifecycle.read_rank(&rank, None, Instant::now, || Some(42)),
        None
    );
    assert_eq!(
        lifecycle
            .read_rank_inner(&rank, None, Instant::now, true, || Some(42))
            .map(|(hit, _)| hit),
        Some(42)
    );
    lifecycle.state.lock().trusted = false;
    assert!(lifecycle
        .read_rank_inner(&rank, None, Instant::now, true, || Some(42))
        .is_none());
}

#[tokio::test]
async fn mooncake_pool_proof_expires_with_the_worker_layout() {
    use crate::kv_index::source::binding::SourceLease;
    use crate::kv_index::source::events::mooncake_store::MooncakeKvEventAdapter;
    use crate::kv_index::source::test_support::full_binding;
    use crate::kv_index::{
        PlacementEvidence, PlacementPinError, PoolAccess, PoolGroup, RequestHashCache, StorageTier,
    };
    use crate::policies::TieredMatchProvider;

    let context = Arc::new(zmq::Context::new());
    let publisher = context.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
    let lifecycle = Arc::new(WorkerLifecycle::new(
        Arc::new(AtomicBool::new(true)),
        true,
        None,
    ));
    let rank = full_binding(
        crate::kv_index::RoutableTarget {
            instance_id: "worker".into(),
            dp_rank: 0,
        },
        16,
    )
    .with_source_binding(SourceLease::new(lifecycle.active.clone()));
    let access = PoolAccess {
        data_master: "pool:50051".into(),
        backend_id: "pool".into(),
        tenant_id: "default".into(),
        allow_mixed_media: false,
        groups: vec![PoolGroup {
            group_idx: 0,
            chunk_tokens: 16,
            object_prefixes: vec!["model@".into()],
        }],
    };
    let adapter = MooncakeKvEventAdapter::start(&endpoint, context.clone(), [&access]).unwrap();
    let pool = adapter
        .register(access, rank.index.clone(), None, 32)
        .unwrap();
    let tokens = [42; 17];
    let keys = rank.keys.generate_block_keys(&tokens[..16]);
    rank.index.with_stream_batch(
        &pool.owner.target(),
        &pool.owner,
        &pool.control,
        |stream, batch| {
            stream.reset(Some(1), true);
            batch
                .store_hash_pages(
                    &pool.owner,
                    0,
                    StorageTier::External,
                    None,
                    &keys,
                    false,
                    32,
                )
                .unwrap();
        },
    );
    let provider = LayoutWorkerProvider {
        indexes: [(0, Arc::new(rank.with_pool_access(pool.clone())))]
            .into_iter()
            .collect(),
        lifecycle: lifecycle.clone(),
    };
    let rank = &provider.indexes[&0];
    let cache = || {
        let mut cache = RequestHashCache::for_single_target();
        cache.allow_pool = true;
        cache.placement = Some(Vec::new());
        cache
    };
    let current_proofs = || {
        let mut cache = cache();
        let hits = provider.matches_with_cache(&tokens, 16, None, 0, &mut cache);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::External);
        let proofs = cache.placement.unwrap();
        assert_eq!(proofs.len(), 1);
        assert!(proofs[0].is_pool());
        proofs
    };
    let original = current_proofs();
    assert!(PlacementEvidence::try_pin_all(original.iter()).is_ok());
    let mut direct_cache = cache();
    assert!(rank
        .matches_with_cache(&tokens, 16, None, 0, &mut direct_cache)
        .is_empty());
    assert!(direct_cache.placement.unwrap().is_empty());
    assert_eq!(rank.control.generation(), 0);
    let pool_generation = pool.control.generation();

    // A delayed commit must reject the original deadline even before the monitor ticks.
    let past = Instant::now() - Duration::from_secs(6);
    lifecycle.state.lock().verified_at = past;
    let mut old_cache = cache();
    let (hits, grant) = lifecycle
        .read_rank_inner(
            rank,
            None,
            || past,
            true,
            || Some(rank.pool_matches(&tokens, 16, None, &mut old_cache)),
        )
        .unwrap();
    rank.append_pool_matches(&mut Vec::new(), hits, grant.unwrap(), &mut old_cache);
    assert!(lifecycle.state.lock().trusted);
    assert!(matches!(
        PlacementEvidence::try_pin_all(old_cache.placement.as_ref().unwrap().iter()),
        Err(PlacementPinError::Revoked)
    ));

    assert!(lifecycle.expire_if_needed());
    assert!(lifecycle.active.load(Ordering::Acquire));
    assert!(matches!(
        PlacementEvidence::try_pin_all(original.iter()),
        Err(PlacementPinError::Revoked)
    ));
    assert_eq!(
        lifecycle.observe_layout(&StaticHybridMatch::Matches),
        SourceAction::Recover
    );
    assert!(lifecycle.finish_layout_recovery(true));
    assert!(original[0].is_revoked());
    assert_eq!(rank.control.generation(), 0);
    assert_eq!(pool.control.generation(), pool_generation);
    assert!(PlacementEvidence::try_pin_all(current_proofs().iter()).is_ok());
}
