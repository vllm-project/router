#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;

#[test]
fn mixed_store_credit_prices_only_the_uncached_portion_of_each_tier() {
    let target = target("worker", 0);
    let params = CostParams {
        block_size: 16,
        ..CostParams::default()
    };
    for device in [0_u32, 1, 3, 4] {
        let hits = [
            tier_match(&target, StorageTier::Device, &[(0, device)]),
            tier_match(&target, StorageTier::External, &[(0, 2)]),
            tier_match(&target, StorageTier::Disk, &[(2, 4)]),
        ];
        let candidate = CandidateView {
            target: &target,
            matches: &hits,
            load: LoadSample::default(),
            prefill_tokens: None,
            input_tokens: 65,
        };
        if device < 2 {
            // Equal endpoints alone cannot prove that these two media can be spliced.
            assert_eq!(
                prefix_estimate(&candidate, &params).predicted_cached_tokens,
                32
            );
        }
        let result = prefix_estimate_with_store(
            &candidate,
            &params,
            &[StoreDiskContinuation {
                ram_end: 2,
                disk_end: 4,
                ram_tail: None,
            }],
        );
        let expected = f64::from(device) * 16.0
            + f64::from(2_u32.saturating_sub(device)) * 16.0 * params.transfer_credits.external
            + f64::from(4 - device.max(2)) * 16.0 * params.transfer_credits.disk;
        assert!((result.credited_tokens - expected).abs() < 1e-9);
        assert_eq!(result.predicted_cached_tokens, 64);
    }
}

#[test]
fn ram_after_disk_outscores_a_single_ram_block_before_disk() {
    let target = target("worker", 0);
    let candidate = CandidateView {
        target: &target,
        matches: &[],
        load: LoadSample::default(),
        input_tokens: 65,
        prefill_tokens: None,
    };
    let params = CostParams {
        block_size: 16,
        ..CostParams::default()
    };
    let plans = [
        StoreDiskContinuation {
            ram_end: 1,
            disk_end: 4,
            ram_tail: None,
        },
        StoreDiskContinuation {
            ram_end: 0,
            disk_end: 4,
            ram_tail: Some(Arc::from([(1, 4)])),
        },
    ];
    let costs = plans.map(|plan| {
        let estimate = prefix_estimate_with_store(&candidate, &params, &[plan]);
        assert_eq!(estimate.predicted_cached_tokens, 64);
        estimate.remaining_work(65) as f64
    });
    assert_eq!(TemperaturePicker::new(0.0).pick(&costs), Some(1));
}

#[test]
fn filtering_store_matches_keeps_the_local_prefix_boundary() {
    let target = target("worker", 0);
    let mut matches = MatchLookup {
        hits: vec![
            tier_match(&target, StorageTier::Device, &[(0, 1)]),
            tier_match(&target, StorageTier::HostPinned, &[(1, 2)]),
            tier_match(&target, StorageTier::External, &[(0, 3)]),
        ],
        local_hit_count: Some(2),
        ..Default::default()
    };
    matches.retain_hits(|hit, _| hit.tier != StorageTier::Device);
    assert_eq!(
        matches.local_hits().unwrap()[0].tier,
        StorageTier::HostPinned
    );
    assert_eq!(matches.local_hit_count, Some(1));
    matches.retain_hits(|_, is_local| !is_local);
    assert!(matches.local_hits().unwrap().is_empty());
    assert_eq!(matches.hits[0].tier, StorageTier::External);
}

#[test]
fn store_revocation_preserves_local_prefill_and_decode_occupancy() {
    struct StoreMatches {
        local: SourceBinding,
        pool: SourceBinding,
        target: RoutableTarget,
    }

    impl TieredMatchProvider for StoreMatches {
        fn target_scoped(&self) -> bool {
            true
        }

        fn matches_with_fallback<'a>(
            &self,
            tokens: &'a [u32],
            block_size: u32,
            lora: Option<&str>,
            rank: u32,
            cache: &mut RequestHashCache<'a>,
        ) -> MatchLookup {
            let mut hits = self
                .local
                .matches_with_cache(tokens, block_size, lora, rank, cache);
            if !cache.allow_pool {
                return hits.into();
            }
            let start = cache.placement.as_ref().unwrap().len();
            let pool = self
                .pool
                .matches_with_cache(tokens, block_size, lora, rank, cache);
            if pool.is_empty() {
                return hits.into();
            }
            for proof in &mut cache.placement.as_mut().unwrap()[start..] {
                proof.set_pool_target_for_test(self.target.clone());
            }
            assert_eq!(pool[0].segments, [(0, 2)]);
            let local_hit_count = Some(hits.len());
            hits.push(tier_match(&self.target, StorageTier::External, &[(0, 1)]));
            MatchLookup {
                hits,
                local_hit_count,
                store_disk_continuations: vec![StoreDiskContinuation {
                    ram_end: 1,
                    disk_end: 2,
                    ram_tail: None,
                }],
            }
        }
    }

    let policy = KvAwarePolicy::default();
    let workers = registered_worker_pair(&policy);
    let target_a = target("a", 0);
    let source = Arc::new(StoreMatches {
        local: full_binding(target_a.clone(), 16),
        pool: full_binding(target("", 0), 16),
        target: target_a,
    });
    let register = |policy: &KvAwarePolicy| {
        policy.register_history_worker(
            &workers[0],
            Some(&history_worker_info("a", 16)),
            Some(source.clone()),
            Some(current_registration()),
        );
    };
    register(&policy);
    let batch = [vec![7; 33], vec![7; 33]];
    let prompt = &batch[0];
    let identity = SelectionIdentity::default();
    let single = QualifiedKvInput {
        tokens: KvRequestTokens::Shared(Some(prompt)),
        eligibility: None,
    };
    source.pool.begin_empty(0);
    warm_full(&source.pool, 0, &prompt[..32]);

    // Store access is possible before the local event stream is ready.
    // A zero-weight Store hit still predicts reuse, but cannot prove a local miss.
    let zero_weight = KvAwarePolicy::new(CostParams {
        transfer_credits: TransferCredits {
            external: 0.0,
            disk: 0.0,
            ..TransferCredits::default()
        },
        ..CostParams::default()
    });
    register(&zero_weight);
    let zero_plan = || {
        zero_weight
            .prepare_selection(&workers[..1], single, &identity, true, true, true)
            .unwrap()
    };
    let cold = zero_plan();
    assert_eq!(
        cold.prediction_at(0, None).unwrap().cached_tokens(),
        Some(32)
    );
    assert_eq!(cold.mixed_prefix(0).unwrap().remaining_work(33), 33);
    assert!(cold.history_credit[0].is_none());

    source.local.begin_empty(0);
    assert_eq!(zero_plan().history_credit[0], Some(false));
    warm_full(&source.local, 0, &prompt[..16]);
    let worker = &workers[0];
    let token_inputs = [(worker.base_url().to_owned(), Arc::from(batch.clone()))]
        .into_iter()
        .collect();
    let input = QualifiedKvInput {
        tokens: KvRequestTokens::PerWorker(&token_inputs),
        eligibility: None,
    };
    let mut plan = policy
        .prepare_selection(&workers, input, &identity, true, false, false)
        .unwrap();
    register_empty_history_worker(&policy, &workers[1], &target("b", 0), 16);
    // One lookup for A's worker + Store hit, and one for B's tracked miss.
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let guard = metrics::set_default_local_recorder(&recorder);
    let mut single_plan = policy
        .prepare_selection(&workers, single, &identity, true, true, true)
        .unwrap();
    drop(guard);
    let metrics = recorder.handle().render();
    for sample in [
        r#"vllm_router_kv_index_requests_total{result="hit"} 1"#,
        r#"vllm_router_kv_index_requests_total{result="miss"} 1"#,
        r#"vllm_router_kv_index_request_duration_seconds_count{op="lookup"} 2"#,
    ] {
        assert!(metrics.lines().any(|line| line == sample), "{metrics}");
    }
    assert_eq!(single_plan.history_credit[0], Some(true));
    let all_workers = &workers;
    let workers = std::slice::from_ref(worker);
    let stage_inputs = [(worker.as_ref(), batch.as_slice(), true)];
    let single_input = [(worker.as_ref(), &batch[..1], true)];
    let mut hashes = PromptHashes::default();
    let prefill = policy
        .prepare_prefill_prices(&stage_inputs, &mut hashes)
        .unwrap();
    let observed = policy
        .prepare_prefill_prices(&single_input, &mut hashes)
        .unwrap();
    let decode = policy
        .prepare_decode_prices(&stage_inputs, &mut hashes, false)
        .unwrap();
    let nixl = policy
        .prepare_decode_prices(&stage_inputs, &mut hashes, true)
        .unwrap();
    {
        let priced = nixl.validate(workers);
        assert_eq!(priced.tokens()[worker.url()], 34);
        assert!(priced.decode_pool_credits().is_none());
    }
    assert_eq!(plan.prefill_tokens[0], Some(26));
    assert_eq!(
        policy.candidate_views(all_workers, &single_plan)[0].prefill_tokens,
        Some(13)
    );
    assert_eq!(
        single_plan.prediction_at(0, None).unwrap().cached_tokens(),
        Some(32)
    );
    assert_eq!(prefill.validate(workers).tokens()[worker.url()], 26);
    assert_eq!(
        observed
            .validate(workers)
            .prefill_prediction(worker.url())
            .and_then(|prediction| prediction.cached_tokens()),
        Some(32)
    );
    {
        let priced = decode.validate(workers);
        assert_eq!(priced.tokens()[worker.url()], 34);
        assert_eq!(priced.decode_pool_credits().unwrap()[worker.url()], 8);
    }
    let decode_workers = decode_pool(&["http://ordinary", "http://store"]);
    let context = decode_workers
        .iter()
        .map(|worker| (worker.url().to_owned(), 34))
        .collect();
    let pool_credits = [(decode_workers[1].url().to_owned(), 8)].into();
    let pick = || {
        policy
            .select_decode_with_pool(
                &decode_workers,
                None,
                None,
                None,
                Some(&context),
                Some(&pool_credits),
            )
            .map(|decision| decision.index)
    };
    assert_eq!(pick(), Some(1));
    decode_workers[1].increment_load();
    assert_eq!(pick(), Some(0));

    source.pool.begin_empty(1);
    plan.discard_revoked_credit();
    single_plan.discard_revoked_credit();
    // Losing A's Store proof must not shift B's tracked miss to another lookup.
    assert!(single_plan.history_credit[0].is_none());
    assert_eq!(single_plan.history_credit[1], Some(false));
    assert!(PlacementEvidence::try_pin_history(single_plan.history_placement(1)).is_ok());
    assert_eq!(plan.prefill_tokens[0], Some(34));
    let view = policy.candidate_views(all_workers, &single_plan);
    assert_eq!(view[0].prefill_tokens, None);
    let prefix = prefix_estimate(&view[0], &policy.params);
    assert_eq!(prefix.remaining_work(33), 17);
    assert_eq!(
        single_plan
            .prediction_at(0, Some(&prefix))
            .unwrap()
            .cached_tokens(),
        Some(16)
    );
    assert!(pin_credit(plan.placement_for(0, 0..plan.placement.len())).is_some());
    assert_eq!(prefill.validate(workers).tokens()[worker.url()], 34);
    {
        let priced = observed.validate(workers);
        assert_eq!(priced.tokens()[worker.url()], 17);
        assert!(priced.prefill_prediction(worker.url()).is_none());
    }
    let priced = decode.validate(workers);
    assert_eq!(priced.tokens()[worker.url()], 34);
    assert!(priced.decode_pool_credits().is_none());
    drop(priced);

    source.local.begin_empty(1);
    warm_full(&source.pool, 1, &batch[0][..32]);
    let pool_only = policy
        .prepare_prefill_prices(&stage_inputs, &mut hashes)
        .unwrap();
    assert_eq!(pool_only.validate(workers).tokens()[worker.url()], 38);
    {
        let decode = policy
            .prepare_decode_prices(&stage_inputs, &mut hashes, false)
            .unwrap();
        let priced = decode.validate(workers);
        assert_eq!(priced.tokens()[worker.url()], 66);
        assert_eq!(priced.decode_pool_credits().unwrap()[worker.url()], 28);
    }

    warm_full(&source.local, 1, &batch[0][..16]);
    let mut plan = policy
        .prepare_selection(all_workers, input, &identity, true, false, false)
        .unwrap();
    assert_eq!(plan.prefill_tokens[0], Some(26));
    source.local.begin_empty(2);
    plan.discard_revoked_credit();
    assert!(plan.grouped[0].is_empty());
    assert_eq!(plan.prefill_tokens[0], None);
    assert!(!plan
        .placement_for(0, 0..plan.placement.len())
        .any(PlacementEvidence::is_pool));
}
