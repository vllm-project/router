#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::kv_index::source::test_support::full_attention_pool;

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
    supervisor.static_sources = sources;
    let mut layout = plain_full_layout("model", "boot", 16);
    // Auto-discovery must not remap a configured alias to another Master,
    // even when no worker currently uses that alias.
    layout.ranks[0].mooncake_store = Some(full_attention_pool("pool", "default", 0, 16));
    let key = CacheKey {
        model: "model".into(),
        block_size: 16,
    };
    let attach = |supervisor: &KvIndexSupervisor, layout: &CacheCapabilities, worker, rank| {
        let index = supervisor.installed.acquire_identity(&key);
        let binding = supervisor.attach_mooncake(
            &key,
            layout,
            worker,
            full_binding(
                crate::kv_index::RoutableTarget {
                    instance_id: "worker".into(),
                    dp_rank: rank,
                },
                16,
            )
            .with_shared_index(index),
        );
        supervisor.installed.release_identity(&key);
        binding
    };

    let worker = "http://worker:8000";
    assert!(attach(&supervisor, &layout, worker, 1)
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));
    let publisher = supervisor.ctx.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    supervisor.set_mooncake_endpoint(Some(publisher.get_last_endpoint().unwrap().unwrap()));
    assert!(attach(&supervisor, &layout, worker, 0)
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));
    let binding = attach(&supervisor, &layout, worker, 1);
    assert_eq!(binding.pool_access.as_ref().unwrap().read().len(), 1);
    assert_eq!(
        binding.pool_access.as_ref().unwrap().read()[0]
            .access
            .data_master,
        "master:50051"
    );
    assert_eq!(
        binding.pool_access.as_ref().unwrap().read()[0]
            .access
            .backend_id,
        "pool"
    );
    assert!(attach(&supervisor, &layout, "http://other:8000", 1)
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));

    let access = layout.ranks[0].mooncake_store.as_mut().unwrap();
    access.data_master = "master:50051".into();
    let other = "http://other:8000";
    assert!(attach(&supervisor, &layout, other, 0)
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));

    let access = layout.ranks[0].mooncake_store.as_mut().unwrap();
    access.backend_id = access.data_master.clone();
    access.groups[0].chunk_tokens = 32;
    assert!(attach(&supervisor, &layout, other, 0)
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));
    layout.ranks[0].mooncake_store.as_mut().unwrap().groups[0].chunk_tokens = 16;
    assert_eq!(
        attach(&supervisor, &layout, other, 0)
            .pool_access
            .as_ref()
            .unwrap()
            .read()
            .len(),
        1
    );

    let (endpoint, replay, _publisher, _replay) = layout_endpoints();
    let mut report = plain_full_layout("model", "boot-1", 16);
    report.ranks[0].rank = 1;
    let discovery = native_worker_discovery(
        worker,
        Ok(ServerInfo {
            model_id: Some("model".into()),
            instance_id: Some("worker".into()),
            kv_block_size: Some(16),
            ..Default::default()
        }),
        Ok(HashMap::from([(
            "1".into(),
            KvEventSourceEntry {
                endpoint,
                replay_endpoint: Some(replay),
                publisher: Some("zmq".into()),
                topic: "boot-1".into(),
                ..Default::default()
            },
        )])),
        Ok(Some("model".into())),
        Ok(Some(report.clone())),
    );
    assert_eq!(
        supervisor.install_worker(worker, discovery).unwrap().ranks,
        [1]
    );
    let provider = supervisor.installed.workers.lock()[worker].provider.clone();
    let access = provider.indexes[&1].pool_access.as_ref().unwrap();
    let configured = access.read()[0].clone();
    let grant = provider.lifecycle.state.lock().pool_grant.clone();
    let mut changed = report.clone();
    changed.ranks[0].mooncake_store = Some(full_attention_pool("other:50051", "default", 0, 16));
    supervisor.mooncake.as_ref().unwrap().refresh(
        &supervisor.installed,
        worker,
        &provider,
        &report,
        &changed,
    );
    assert!(Arc::ptr_eq(&access.read()[0], &configured));
    assert!(grant.load(Ordering::Acquire));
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
    report.ranks[0].mooncake_store = Some(full_attention_pool("store:50051", "tenant-a", 0, 16));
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
    assert_eq!(
        provider.indexes[&0]
            .pool_access
            .as_ref()
            .unwrap()
            .read()
            .len(),
        1
    );
    assert!(provider.indexes[&1]
        .pool_access
        .as_ref()
        .is_none_or(|pools| pools.read().is_empty()));

    let prompt = [23; 17];
    let hash = provider.indexes[&0].keys.generate_block_keys(&prompt)[0];
    let key = format!(
        "model@{}",
        hash.iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let unrelated_key = format!("model@{}", "01".repeat(32));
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
                event("cleared", "other:50051", "tenant-a", None),
                event("stored", "other:50051", "tenant-a", Some(key.as_str())),
                event("cleared", "store:50051", "tenant-b", None),
                event("stored", "store:50051", "tenant-b", Some(key.as_str())),
                event(
                    "stored",
                    "store:50051",
                    "tenant-a",
                    Some(unrelated_key.as_str()),
                ),
            ],
        );
        while provider.indexes[&0].pool_access.as_ref().unwrap().read()[0]
            .control
            .generation()
            == 0
        {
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

#[tokio::test]
async fn mooncake_report_changes_keep_device_credit() {
    use crate::kv_index::{RequestHashCache, StorageTier};
    use crate::policies::TieredMatchProvider;
    use serde_json::json;

    for enabled in [false, true] {
        let (publisher_url, replay_url, publisher, replay) = layout_endpoints();
        let (mut supervisor, _) =
            KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
        let _store_publisher = enabled.then(|| {
            let publisher = supervisor.ctx.socket(zmq::PUB).unwrap();
            publisher.bind("tcp://127.0.0.1:*").unwrap();
            supervisor.set_mooncake_endpoint(Some(publisher.get_last_endpoint().unwrap().unwrap()));
            publisher
        });
        let topic = "boot-0";
        let mut report = plain_full_layout("model", topic, 16);
        let access = full_attention_pool("store:50051", "tenant", 0, 16);
        report.ranks[0].mooncake_store = Some(access.clone());
        let layout = Arc::new(Mutex::new(report));
        let served = layout.clone();
        let app = axum::Router::new().route(
            "/kv_routing_capabilities",
            axum::routing::get(move || {
                let report = automatic_layout(served.lock().clone());
                async move { axum::Json(report) }
            }),
        );
        let (worker, server) = source_boundary_worker_with_routes(
            app,
            json!({"model_id": "model", "instance_id": "worker", "kv_block_size": 16}),
            Arc::new(Mutex::new(json!({"0": {
                "endpoint": publisher_url, "replay_endpoint": replay_url,
                "topic": topic, "publisher": "zmq"
            }}))),
        )
        .await;
        let _server = AbortTestServer(server);
        supervisor.on_worker_added(&worker).await.unwrap();
        let provider = supervisor.installed.workers.lock()[&worker]
            .provider
            .clone();
        let index = &provider.indexes[&0];
        let prompt = [27; 33];
        boundary_subscription(&publisher, topic, false).await;
        finish_empty_startup_replay(&replay).await;
        live_frame(
            &publisher,
            topic.as_bytes(),
            0,
            &full_payload(&prompt[..16], 16, 0),
        );
        let lookup = || {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            cache.placement = Some(Vec::new());
            let matches = provider.matches_with_cache(&prompt, 16, None, 0, &mut cache);
            (matches, cache.placement.unwrap())
        };
        wait_for(|| !lookup().0.is_empty()).await;
        if enabled {
            let pools = index.pool_access.as_ref().unwrap().read();
            let source = &pools[0];
            let hashes = index.keys.generate_block_keys(&prompt);
            index.index.with_stream_batch(
                &source.owner.target(),
                &source.owner,
                &source.control,
                |state, batch| {
                    state.reset(None, true);
                    batch
                        .store_hash_pages(
                            &source.owner,
                            0,
                            StorageTier::External,
                            None,
                            &hashes,
                            false,
                            32,
                        )
                        .unwrap();
                },
            );
        }
        let (before, proofs) = lookup();
        assert!(before
            .iter()
            .any(|hit| hit.tier == StorageTier::Device && hit.segments == [(0, 1)]));
        assert_eq!(proofs.iter().any(|proof| proof.is_pool()), enabled);
        let initial = provider.lifecycle.state.lock().verified_at;
        layout.lock().ranks[0].mooncake_store = None;
        wait_for(|| provider.lifecycle.state.lock().verified_at != initial).await;
        let (local, _) = lookup();
        assert_eq!(local.len(), 1);
        assert_eq!(local[0].tier, StorageTier::Device);
        assert_eq!(local[0].segments, [(0, 1)]);
        assert!(proofs
            .iter()
            .all(|proof| proof.is_revoked() == proof.is_pool()));
        if enabled {
            layout.lock().ranks[0].mooncake_store = Some(access);
            wait_for(|| {
                lookup()
                    .0
                    .iter()
                    .any(|hit| hit.tier == StorageTier::External)
            })
            .await;
            assert!(proofs
                .iter()
                .filter(|proof| proof.is_pool())
                .all(|proof| proof.is_revoked()));
        }
        supervisor.shutdown();
    }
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
    let mut access = full_attention_pool("master", "default", 3, 32);
    access.backend_id = "pool".into();
    assert!(binding.accepts_pool(&access));
    for invalid in [0, 8, 48, 128] {
        access.groups[0].chunk_tokens = invalid;
        assert!(!binding.accepts_pool(&access), "chunk {invalid}");
    }
    access.groups[0].chunk_tokens = 32;
    access.groups[0].group_idx = 4;
    assert!(!binding.accepts_pool(&access));
}

#[tokio::test(start_paused = true)]
async fn mooncake_pool_index_survives_brief_idle_periods_and_then_expires() {
    use crate::kv_index::source::test_support::full_binding;

    let (mut supervisor, _) = KvIndexSupervisor::new_http_full_attention(reqwest::Client::new());
    let publisher = supervisor.ctx.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    supervisor.set_mooncake_endpoint(Some(publisher.get_last_endpoint().unwrap().unwrap()));
    let key = CacheKey {
        model: "model".into(),
        block_size: 16,
    };
    let mut layout = plain_full_layout("model", "boot", 16);
    layout.ranks[0].mooncake_store = Some(full_attention_pool("store:50051", "tenant", 0, 16));
    let attach = || {
        let index = supervisor.installed.acquire_identity(&key);
        let binding = supervisor.attach_mooncake(
            &key,
            &layout,
            "http://worker:8000",
            full_binding(
                crate::kv_index::RoutableTarget {
                    instance_id: "worker".into(),
                    dp_rank: 0,
                },
                16,
            )
            .with_shared_index(index),
        );
        supervisor.installed.release_identity(&key);
        binding
    };
    async fn tick(seconds: u64) {
        tokio::time::advance(Duration::from_secs(seconds)).await;
        tokio::task::yield_now().await;
    }

    let initial = attach();
    let index = initial.index.clone();
    let owner = initial.pool_access.as_ref().unwrap().read()[0]
        .owner
        .clone();
    tick(61).await;
    assert!(supervisor.installed.indexers.contains_key(&key));
    drop(initial);
    tick(1).await;
    tick(30).await;

    let replacement = attach();
    assert!(Arc::ptr_eq(&index, &replacement.index));
    assert_eq!(
        owner,
        replacement.pool_access.as_ref().unwrap().read()[0].owner
    );
    drop(replacement);
    tick(1).await;
    tick(30).await;
    assert!(supervisor.installed.indexers.contains_key(&key));
    tick(31).await;
    assert!(!supervisor.installed.indexers.contains_key(&key));

    let later = attach();
    assert!(!Arc::ptr_eq(&index, &later.index));
    assert_ne!(owner, later.pool_access.as_ref().unwrap().read()[0].owner);
    drop(later);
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
    assert!(lifecycle
        .read_rank(&rank, None, Instant::now, RankRead::Local, || Some(42))
        .is_none());
    assert_eq!(
        lifecycle
            .read_rank(&rank, None, Instant::now, RankRead::WithPool, || Some(42))
            .map(|(hit, _)| hit),
        Some(42)
    );
    lifecycle.state.lock().trusted = false;
    assert!(lifecycle
        .read_rank(&rank, None, Instant::now, RankRead::WithPool, || Some(42))
        .is_none());
}

#[tokio::test]
async fn mooncake_pool_proof_expires_with_the_worker_layout() {
    use crate::core::{BasicWorker, Worker, WorkerType};
    use crate::kv_index::source::binding::SourceLease;
    use crate::kv_index::source::events::mooncake_store::MooncakeKvEventAdapter;
    use crate::kv_index::source::test_support::full_binding;
    use crate::kv_index::{PlacementEvidence, PlacementPinError, RequestHashCache, StorageTier};
    use crate::policies::{KvAwareOps, KvAwarePolicy, PromptHashes, TieredMatchProvider};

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
    let mut access = full_attention_pool("pool:50051", "default", 0, 16);
    access.backend_id = "pool".into();
    let adapter = MooncakeKvEventAdapter::start(&endpoint, context.clone()).unwrap();
    let pool = adapter
        .register(access, rank.index.clone(), None, 32, None)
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
        let observed = provider.observed_matches_with_cache(&tokens, 16, None, 0, &mut cache);
        assert!(observed.available);
        let hits = observed.matches.hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::External);
        let proofs = cache.placement.unwrap();
        assert_eq!(proofs.len(), 1);
        assert!(proofs[0].is_pool());
        proofs
    };
    let mut skipped = cache();
    skipped.allow_pool = false;
    assert!(
        !provider
            .observed_matches_with_cache(&tokens, 16, None, 0, &mut skipped)
            .available
    );
    assert!(provider.shared_prefix_lookup(0).is_none());
    let other = [13; 17];
    let mut miss_cache = cache();
    miss_cache.track_misses = true;
    let miss = provider.observed_matches_with_cache(&other, 16, None, 0, &mut miss_cache);
    assert!(
        !miss.available,
        "cold local stream cannot establish a combined zero"
    );
    assert!(miss.matches.hits.is_empty());
    assert!(miss_cache
        .placement
        .unwrap()
        .iter()
        .any(PlacementEvidence::is_pool));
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
    assert!(
        !provider
            .observed_matches_with_cache(&tokens, 16, None, 0, &mut cache())
            .available
    );
    let mut old_cache = cache();
    let (hits, grant) = lifecycle
        .read_rank(
            rank,
            None,
            || past,
            RankRead::WithPool,
            || Some(rank.pool_matches(&tokens, 16, None, &mut old_cache)),
        )
        .unwrap();
    rank.append_pool_matches(Vec::new(), hits, grant.unwrap(), &mut old_cache);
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

    // A local miss is observation-only. Its revocation cannot reprice Store hits.
    rank.begin_empty(0);
    let policy = KvAwarePolicy::default();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(
        "http://worker".into(),
        WorkerType::Regular,
    ));
    let rank = rank.clone();
    policy.register_target_with_cache_identity(
        worker.url(),
        rank.target.clone(),
        CacheKey {
            model: "model".into(),
            block_size: 16,
        },
        Arc::new(provider),
    );
    let prompts = [tokens.to_vec(), tokens.to_vec()];
    let prices = policy
        .prepare_prefill_prices(
            &[(worker.as_ref(), &prompts, true)],
            &mut PromptHashes::new(),
        )
        .unwrap();
    let work = || {
        prices
            .validate(std::slice::from_ref(&worker))
            .prefill_work(worker.url())
            .unwrap()
    };
    let before = work();
    assert_eq!(before.new_prefill_tokens, 16);
    assert!(before.lookup_available);
    rank.begin_empty(1);
    let after = work();
    assert_eq!(after.new_prefill_tokens, before.new_prefill_tokens);
    assert!(!after.lookup_available);
    let costs = [after.new_prefill_tokens as f64, 24.0];
    assert_eq!(policy.pick_prefill(&costs, &[0, 0]), Some(0));
}
