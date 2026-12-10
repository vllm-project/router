#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;

#[tokio::test]
async fn mooncake_pool_access_comes_only_from_the_matching_operator_layout() {
    use crate::config::RoutingMode;
    use crate::kv_index::config::KvSourceOptions;
    use crate::kv_index::source::test_support::full_binding;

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
    let sources = KvSourceOptions {
        layout: Some(&path),
        publishers: &[],
        pd_publishers: &[],
        replay: &[],
        topics: &[],
        model: None,
        block_size: 16,
    }
    .load(&mode)
    .unwrap()
    .regular;
    let (mut supervisor, _) = KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
    let layout = plain_full_layout("model", "boot", 16);
    let attach = |supervisor: &KvIndexSupervisor, worker, rank| {
        supervisor.mooncake.attach(
            &sources,
            &layout,
            worker,
            full_binding(
                crate::kv_index::RoutableTarget {
                    instance_id: "worker".into(),
                    dp_rank: rank,
                },
                16,
            ),
            &supervisor.ctx,
        )
    };

    let worker = "http://worker:8000";
    assert!(attach(&supervisor, worker, 1).pool_access.is_empty());
    let publisher = supervisor.ctx.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    supervisor.set_mooncake_endpoint(Some(publisher.get_last_endpoint().unwrap().unwrap()));
    let binding = attach(&supervisor, worker, 1);
    assert_eq!(binding.pool_access.len(), 1);
    assert_eq!(binding.pool_access[0].access.data_master, "master:50051");
    assert_eq!(binding.pool_access[0].access.backend_id, "pool");
    assert!(attach(&supervisor, worker, 0).pool_access.is_empty());
    assert!(attach(&supervisor, "http://other:8000", 1)
        .pool_access
        .is_empty());
}

#[tokio::test]
async fn mooncake_flag_binds_a_reported_rank_and_consumes_only_its_pool_events() {
    assert_reported_mooncake_pool("http://127.0.0.1:8000", "model").await;
}

#[tokio::test]
async fn mooncake_flag_binds_a_grpc_worker_report() {
    assert_reported_mooncake_pool("grpc://127.0.0.1:50051", "served-model").await;
}

async fn assert_reported_mooncake_pool(worker_url: &str, layout_model: &str) {
    use crate::kv_index::{RequestHashCache, StorageTier};
    use crate::policies::TieredMatchProvider;

    let (mut supervisor, _) = KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
    let publisher = supervisor.ctx.socket(zmq::XPUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    supervisor.set_mooncake_endpoint(Some(publisher.get_last_endpoint().unwrap().unwrap()));

    let mut report = plain_full_layout(layout_model, "boot-0", 16);
    report.ranks[0].weight_version = "default".into();
    report.ranks[0].mooncake_store = Some(crate::kv_index::PoolAccess {
        data_master: "store:50051".into(),
        backend_id: "store:50051".into(),
        tenant_id: "tenant-a".into(),
        allow_mixed_media: false,
        groups: vec![crate::kv_index::PoolGroup {
            group_idx: 0,
            chunk_tokens: 16,
            object_prefixes: vec!["model@".into()],
        }],
    });
    let mut rank_without_store = report.ranks[0].clone();
    rank_without_store.rank = 1;
    rank_without_store.publisher_topic = Some("boot-1".into());
    let mut unsupported = serde_json::to_value(rank_without_store).unwrap();
    unsupported["mooncake_store"] = serde_json::json!({"incompatible_version": 2});
    let rank_without_store: crate::kv_index::RankCapability =
        serde_json::from_value(unsupported).unwrap();
    assert!(rank_without_store.mooncake_store.is_none());
    report.ranks.push(rank_without_store);
    let sockets = [layout_endpoints(), layout_endpoints()];
    let sources = sockets
        .iter()
        .enumerate()
        .map(|(rank, (endpoint, replay, _, _))| {
            (
                rank.to_string(),
                KvEventSourceEntry {
                    endpoint: endpoint.clone(),
                    replay_endpoint: Some(replay.clone()),
                    publisher: Some("zmq".into()),
                    topic: format!("boot-{rank}"),
                    ..Default::default()
                },
            )
        })
        .collect();
    let discovery = native_worker_discovery(
        worker_url,
        Ok(ServerInfo {
            instance_id: Some("worker".into()),
            model_id: Some("model".into()),
            kv_block_size: Some(16),
            served_model_aliases: vec!["served-model".into()],
            ..Default::default()
        }),
        Ok(sources),
        Ok(Some("model".into())),
        Ok(Some(report)),
    );
    let installed = supervisor.install_worker(worker_url, discovery).unwrap();
    assert_eq!(&*installed.cache_key.unwrap().model, "model");
    let provider = supervisor.installed.workers.lock()[worker_url]
        .provider
        .clone();
    assert_eq!(provider.indexes[&0].pool_access.len(), 1);
    assert!(provider.indexes[&1].pool_access.is_empty());

    let prompt = [23; 17];
    let hash = provider.indexes[&0].keys.generate_block_keys(&prompt)[0];
    let key = format!(
        "model@{}",
        hash.iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let event = |kind, backend, tenant, key| {
        serde_json::json!({
            "event_type": kind, "backend_id": backend, "tenant_id": tenant,
            "object_key": key, "medium": "cpu",
        })
    };
    let send = |seq: u64, events| {
        let payload = rmp_serde::to_vec_named(&(0.0, events, None::<u32>)).unwrap();
        publisher
            .send_multipart([&b""[..], &seq.to_be_bytes(), &payload], 0)
            .unwrap();
    };
    tokio::time::timeout(Duration::from_secs(3), async {
        while publisher.recv_bytes(zmq::DONTWAIT) == Err(zmq::Error::EAGAIN) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        send(
            1,
            vec![
                event("cleared", "store:50051", "tenant-a", None),
                event("cleared", "other:50051", "tenant-a", None),
                event("stored", "other:50051", "tenant-a", Some(key.as_str())),
                event("cleared", "store:50051", "tenant-b", None),
                event("stored", "store:50051", "tenant-b", Some(key.as_str())),
            ],
        );
        while provider.indexes[&0].pool_access[0].control.generation() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let hits = |rank| {
            let mut cache = RequestHashCache::for_single_target();
            cache.allow_pool = true;
            provider.matches_with_cache(&prompt, 16, None, rank, &mut cache)
        };
        assert!(hits(0).is_empty());
        send(
            2,
            vec![event(
                "stored",
                "store:50051",
                "tenant-a",
                Some(key.as_str()),
            )],
        );
        loop {
            let found = hits(0);
            if !found.is_empty() {
                assert_eq!(found[0].tier, StorageTier::External);
                assert_eq!(found[0].segments, [(0, 1)]);
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(hits(1).is_empty());
    })
    .await
    .unwrap();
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
