#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::kv_index::StoreDiskContinuation;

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
    check_store_revocation(false);
}

#[test]
fn store_revocation_with_a_store_only_prompt_requires_complete_local_evidence() {
    check_store_revocation(true);
}

struct StoreMatches {
    local: SourceBinding,
    pool: SourceBinding,
    target: RoutableTarget,
}

impl TieredMatchProvider for StoreMatches {
    fn target_scoped(&self) -> bool {
        true
    }

    fn observed_matches_with_cache<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora: Option<&str>,
        rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> ObservedMatches {
        let matches = self.matches_with_fallback(tokens, block_size, lora, rank, cache);
        ObservedMatches {
            available: tokens.last() != Some(&6)
                && (tokens.last() != Some(&8) || !matches.hits.is_empty()),
            matches,
        }
    }
    fn matches_with_fallback<'a>(
        &self,
        tokens: &'a [u32],
        block_size: u32,
        lora: Option<&str>,
        rank: u32,
        cache: &mut RequestHashCache<'a>,
    ) -> MatchLookup {
        // A final 8 marks a cold local source, 6 marks an incomplete Store view.
        let mut hits = if tokens.last() == Some(&8) {
            Vec::new()
        } else {
            self.local
                .matches_with_cache(tokens, block_size, lora, rank, cache)
        };
        if !cache.allow_pool || tokens.last() == Some(&6) {
            return hits.into();
        }
        let start = cache.placement.as_ref().unwrap().len();
        let pool = self
            .pool
            .matches_with_cache(tokens, block_size, lora, rank, cache);
        for proof in &mut cache.placement.as_mut().unwrap()[start..] {
            proof.set_pool_target_for_test(self.target.clone());
        }
        if pool.is_empty() {
            return MatchLookup {
                local_hit_count: Some(hits.len()),
                hits,
                ..Default::default()
            };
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

#[cfg_attr(coverage_nightly, coverage(off))]
fn store_fixture() -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, Arc<StoreMatches>) {
    let policy = KvAwarePolicy::default();
    let workers = registered_worker_pair(&policy);
    let target_a = target("a", 0);
    let source = Arc::new(StoreMatches {
        local: full_binding(target_a.clone(), 16),
        pool: full_binding(target("", 0), 16),
        target: target_a,
    });
    policy.register_history_worker(
        &workers[0],
        Some(&history_worker_info("a", 16)),
        Some(source.clone()),
        Some(current_registration()),
    );
    let prompt = [7; 33];
    source.local.begin_empty(0);
    warm_full(&source.local, 0, &prompt[..16]);
    source.pool.begin_empty(0);
    warm_full(&source.pool, 0, &prompt[..32]);

    (policy, workers, source)
}

#[test]
fn a_store_miss_alone_cannot_predict_zero_cached_tokens() {
    let (policy, workers, _source) = store_fixture();
    let workers = &workers[..1];
    let worker = &workers[0];
    // A cold local stream may still consume a Store hit. A Store miss
    // alone says nothing about residency on the worker.
    for (first, last, expected) in [
        (7, 8, Some(32)),
        (9, 9, Some(0)),
        (9, 8, None),
        (9, 6, None),
    ] {
        let mut prompt = vec![first; 33];
        prompt[32] = last;
        let (receipt, regular, trace) = observe_selection(
            &policy,
            workers,
            KvRequestTokens::Shared(Some(&prompt)),
            None,
            true,
        )
        .unwrap();
        release_receipt(workers, &receipt);
        assert_eq!(
            store_history_plan(&policy, workers, &prompt)
                .history
                .credits()[0],
            expected.map(|tokens| tokens > 0),
            "first={first}, last={last}"
        );
        let prompts = [prompt];
        let inputs = [(worker.as_ref(), prompts.as_slice(), true)];
        let prices = policy
            .prepare_prefill_prices(&inputs, &mut PromptHashes::new())
            .unwrap();
        let validated = prices.validate(workers);
        let pd = validated.prefill_prediction(worker.url());
        assert_eq!(trace.receipt.credited_tokens.is_some(), expected.is_some());
        assert_eq!(
            validated
                .prefill_work(worker.url())
                .unwrap()
                .lookup_available,
            expected.is_some()
        );
        assert_eq!(
            (
                regular.and_then(|p| p.cached_tokens()),
                pd.and_then(|p| p.cached_tokens())
            ),
            (expected, expected)
        );
    }
}

#[test]
fn revoked_local_miss_cannot_change_a_store_reservation() {
    struct ResetLocal(Arc<StoreMatches>);
    impl LoadProvider for ResetLocal {
        fn sample(&self, _: &RoutableTarget) -> LoadSample {
            self.0.local.begin_empty(2);
            LoadSample::default()
        }
    }
    let (mut policy, workers, source) = store_fixture();
    source.local.begin_empty(1);
    let worker = workers[0].as_ref();
    let single = [vec![7; 33]];
    let prices = policy
        .prepare_prefill_prices(&[(worker, &single, true)], &mut PromptHashes::new())
        .unwrap();
    let prediction = || {
        let checked = prices.validate(&workers[..1]);
        assert_eq!(
            checked
                .prefill_work(worker.url())
                .unwrap()
                .new_prefill_tokens,
            19
        );
        checked
            .prefill_prediction(worker.url())
            .and_then(|p| p.cached_tokens())
    };
    assert_eq!(prediction(), Some(32));

    // The load sample resets the local stream after lookup. Store pricing
    // survives, but its hit alone no longer proves the predicted total.
    policy.load = Arc::new(ResetLocal(source));
    let (receipt, regular, trace) = observe_selection(
        &policy,
        &workers[..1],
        KvRequestTokens::Shared(Some(&single[0])),
        None,
        true,
    )
    .unwrap();
    assert_eq!(receipt.new_prefill_tokens, 19);
    assert_eq!(trace.receipt.credited_tokens, None);
    assert!(regular.is_none());
    release_receipt(&workers, &receipt);
    assert_eq!(prediction(), None);

    let prompts = WorkerTokenInputs::from([(
        workers[0].base_url().into(),
        Arc::from([vec![7; 33], vec![7; 33]]),
    )]);
    let (receipt, _, trace) = observe_selection(
        &policy,
        &workers[..1],
        KvRequestTokens::PerWorker(&prompts),
        None,
        true,
    )
    .unwrap();
    assert_eq!(receipt.new_prefill_tokens, 38);
    assert_eq!(trace.receipt.credited_tokens, None);
    release_receipt(&workers, &receipt);
}

fn store_history_plan(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    prompt: &[u32],
) -> SelectionPlan {
    let input = history_input(KvRequestTokens::Shared(Some(prompt)));
    let identity = SelectionIdentity::default();
    policy
        .prepare_selection(workers, input, &identity, true, true, true)
        .unwrap()
}

#[test]
fn zero_weight_store_hit_is_not_a_miss() {
    let (mut policy, workers, source) = store_fixture();
    policy.params.transfer_credits.external = 0.0;
    policy.params.transfer_credits.disk = 0.0;
    let mut prompt = [7; 33];
    prompt[32] = 8;
    let (receipt, prediction, trace) = observe_selection(
        &policy,
        &workers[..1],
        KvRequestTokens::Shared(Some(&prompt)),
        None,
        true,
    )
    .unwrap();
    assert_eq!(receipt.new_prefill_tokens, 33);
    assert_eq!(prediction.unwrap().cached_tokens(), Some(32));
    assert_eq!(trace.receipt.credited_tokens, Some(0));
    assert_eq!(trace.receipt.outcome, KvDecisionOutcome::PrefixCost);
    release_receipt(&workers, &receipt);

    // No local proof on a cold stream. Only a verified local miss establishes
    // zero credit for history, even though Store predicts reuse in both cases.
    let credit = |prompt: &[u32]| {
        store_history_plan(&policy, &workers[..1], prompt)
            .history
            .credits()[0]
    };
    assert_eq!(credit(&prompt), None);
    source.local.begin_empty(1);
    prompt[32] = 7;
    assert_eq!(credit(&prompt), Some(false));
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn check_store_revocation(mixed: bool) {
    let (policy, workers, source) = store_fixture();
    let prompt = vec![7; 33];
    let mut batch = [prompt.clone(), prompt];
    if mixed {
        batch[1][32] = 8;
    }
    let worker = &workers[0];
    let token_inputs = [(worker.base_url().to_owned(), Arc::from(batch.clone()))]
        .into_iter()
        .collect();
    let input = history_input(KvRequestTokens::PerWorker(&token_inputs));
    let identity = SelectionIdentity::default();
    let mut plan = policy
        .prepare_selection(&workers, input, &identity, true, true, false)
        .unwrap();
    register_empty_history_worker(&policy, &workers[1], &target("b", 0), 16);
    // One lookup for A's worker + Store hit, and one for B's tracked miss.
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let guard = metrics::set_default_local_recorder(&recorder);
    let mut single_plan = store_history_plan(&policy, &workers, &batch[0]);
    drop(guard);
    let metrics = recorder.handle().render();
    for sample in [
        r#"vllm_router_kv_index_requests_total{result="hit"} 1"#,
        r#"vllm_router_kv_index_requests_total{result="miss"} 1"#,
        r#"vllm_router_kv_index_request_duration_seconds_count{op="lookup"} 2"#,
    ] {
        assert!(metrics.lines().any(|line| line == sample), "{metrics}");
    }
    assert_eq!(single_plan.history.credits()[0], Some(true));
    let all_workers = &workers;
    let workers = std::slice::from_ref(worker);
    let stage_inputs = [(worker.as_ref(), batch.as_slice(), true)];
    let single_input = [(worker.as_ref(), &batch[..1], true)];
    let mut hashes = PromptHashes::default();
    let prefill = policy
        .prepare_prefill_prices(&stage_inputs, &mut hashes)
        .unwrap();
    assert!(
        prefill
            .validate(workers)
            .prefill_work(worker.url())
            .unwrap()
            .lookup_available
    );
    if mixed {
        assert!(plan.lookup_available[0]);
        source.pool.begin_empty(1);
        plan.discard_revoked_credit();
        let validated = prefill.validate(workers);
        let work = validated.prefill_work(worker.url()).unwrap();
        assert_eq!(plan.prefill_tokens[0], Some(50));
        assert_eq!(work.new_prefill_tokens, 50);
        assert_eq!(
            (plan.lookup_available[0], work.lookup_available),
            (false, false)
        );
        return;
    }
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
    assert!(single_plan.lookup_available[0]);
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
    assert!(single_plan.history.credits()[0].is_none());
    assert_eq!(single_plan.history.credits()[1], Some(false));
    assert!(PlacementEvidence::try_pin_require_layout(single_plan.placement_for(1)).is_ok());
    assert!(plan.lookup_available[0]);
    assert!(single_plan.lookup_available[0]);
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
    assert!(pin_credit(plan.placement_for(0)).is_some());
    assert_eq!(prefill.validate(workers).tokens()[worker.url()], 34);
    {
        let priced = observed.validate(workers);
        assert_eq!(priced.tokens()[worker.url()], 17);
        assert!(priced.prefill_work(worker.url()).unwrap().lookup_available);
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
    // Both sources have since reset. The new plan has live credit, but
    // neither proof from the original batch can still be used.
    assert!(plan.lookup_available[0]);
    let stale = prefill.validate(workers);
    let work = stale.prefill_work(worker.url()).unwrap();
    assert_eq!(work.new_prefill_tokens, 66);
    assert!(!work.lookup_available);
    drop(stale);
    assert_eq!(plan.prefill_tokens[0], Some(26));
    source.local.begin_empty(2);
    plan.discard_revoked_credit();
    assert!(!plan.lookup_available[0]);
    assert!(plan.grouped[0].is_empty());
    assert_eq!(plan.prefill_tokens[0], None);
    assert!(!plan.placement_for(0).any(PlacementEvidence::is_pool));
}
