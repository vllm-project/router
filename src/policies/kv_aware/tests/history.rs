#![cfg(all(test, feature = "cpu", feature = "ready"))]

//! End-to-end selection and accounting with the optional history tie-break.

use super::*;

/// CPU report for the default selection path, including reservation and release.
/// Run in release mode with `-- --ignored --nocapture` on a quiet CPU.
#[test]
#[ignore = "manual history-off latency measurement"]
fn regular_kv_history_off_selection_report() {
    use std::hint::black_box;

    for count in [1, 8, 64] {
        let policy = KvAwarePolicy::default();
        let hit = [9; 33];
        let workers: Vec<Arc<dyn Worker>> = (0..count)
            .map(|i| {
                let url = format!("http://worker-{i}");
                let source = register_full(&policy, &url, target(&url, 0), "model", 16);
                if i == 0 {
                    warm_full(&source, 0, &hit[..32]);
                }
                Arc::new(BasicWorker::new(url, WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        for (tokens, cached) in [(hit, 32), ([10; 33], 0)] {
            let run = || {
                let (receipt, prediction, trace) = select_with_kv_observation(
                    &policy,
                    black_box(&workers),
                    history_input(KvRequestTokens::Shared(Some(black_box(&tokens)))),
                    None,
                    None,
                    None,
                    &[],
                )
                .unwrap();
                assert_eq!(receipt.new_prefill_tokens, 33 - cached);
                black_box((prediction, trace));
                release_receipt(&workers, &receipt);
            };
            for _ in 0..100 {
                run();
            }
            let start = Instant::now();
            for _ in 0..1000 {
                run();
            }
            let ns = start.elapsed().as_nanos() / 1000;
            println!("workers={count} cached_tokens={cached} ns/selection={ns}");
            assert!(workers.iter().all(|worker| worker.load() == 0));
        }
    }
}

#[track_caller]
pub(super) fn history_request(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    model: &str,
) -> CompletionHistoryRequest {
    policy.capture_history_registrations(workers, model)
}

pub(super) fn history_worker_info(instance_id: &str, block_size: u32) -> WorkerKvInfo {
    WorkerKvInfo {
        instance_id: instance_id.into(),
        ranks: vec![0],
        cache_key: Some(CacheKey {
            model: "model".into(),
            block_size,
        }),
        ..Default::default()
    }
}

pub(super) fn register_empty_history_worker(
    policy: &KvAwarePolicy,
    worker: &Arc<dyn Worker>,
    target: &RoutableTarget,
    block_size: u32,
) -> Arc<SourceBinding> {
    let source = Arc::new(full_binding(target.clone(), block_size));
    source.begin_empty(0);
    policy.register_history_worker(
        worker,
        Some(&history_worker_info(&target.instance_id, block_size)),
        Some(source.clone()),
        Some(current_registration()),
    );
    source
}

pub(super) fn history_input(tokens: KvRequestTokens<'_>) -> QualifiedKvInput<'_> {
    QualifiedKvInput {
        tokens,
        eligibility: None,
        cache_read_fallback: None,
    }
}

// Dispatch through the same selection path for every fixture. A caller can
// retain the one-shot observation across a registry or provider change.
#[track_caller]
pub(super) fn history_pick(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: KvRequestTokens<'_>,
    request: &CompletionHistoryRequest,
    excluded: &[String],
) -> (KvSelectionReceipt, Option<HistoryObservation>) {
    let (receipt, _, observation, _) = select_with_kv_observation_and_history(
        policy,
        workers,
        history_input(tokens),
        SelectionIdentity::default(),
        excluded,
        Some(request),
    )
    .unwrap();
    (receipt, observation)
}

#[track_caller]
fn history_attempt_for_worker(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: KvRequestTokens<'_>,
    request: &CompletionHistoryRequest,
    index: usize,
) -> (KvSelectionReceipt, HistoryObservation) {
    let excluded: Vec<_> = workers
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, worker)| worker.url().to_owned())
        .collect();
    let (receipt, observation) = history_pick(policy, workers, tokens, request, &excluded);
    assert_eq!(receipt.worker_index, index);
    (receipt, observation.unwrap())
}

#[track_caller]
fn assert_history_reason<T>(reason: &str, run: impl FnOnce() -> T) -> T {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let result = metrics::with_local_recorder(&recorder, run);
    let rendered = recorder.handle().render();
    let mut decisions = rendered
        .lines()
        .filter(|line| line.starts_with("vllm_router_history_decisions_total{"));
    assert!(
        decisions.next().is_some_and(|line| {
            line.contains(&format!("reason=\"{reason}\"")) && line.ends_with(" 1")
        }) && decisions.next().is_none(),
        "{rendered}"
    );
    assert_eq!(
        rendered.contains("outcome=\"history_hint\""),
        reason == "override",
        "{rendered}"
    );
    result
}

#[track_caller]
pub(super) fn check_history_charge(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    receipt: &KvSelectionReceipt,
    charge: u64,
) {
    assert_eq!(receipt.new_prefill_tokens, charge);
    let target = &receipt.decision.target;
    let worker = &workers[receipt.worker_index];
    assert_eq!(
        policy.load.sample(target),
        LoadSample {
            active_prefill_tokens: charge,
            active_requests: 1,
        }
    );
    let before = worker.load();
    release_receipt(workers, receipt);
    assert_eq!(policy.load.sample(target), LoadSample::default());
    assert_eq!(worker.load() + 1, before);
}

pub(super) fn seed_history(
    policy: &KvAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: KvRequestTokens<'_>,
    request: &CompletionHistoryRequest,
    index: usize,
) {
    let (receipt, observation) =
        history_attempt_for_worker(policy, workers, tokens, request, index);
    policy.observe_completion_milestone(workers[index].as_ref(), observation);
    release_receipt(workers, &receipt);
}

fn completion_history_fixture() -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, WorkerTokenInputs) {
    completion_history_fixture_with_block_size(2)
}

fn completion_history_fixture_with_block_size(
    block_size: u32,
) -> (KvAwarePolicy, Vec<Arc<dyn Worker>>, WorkerTokenInputs) {
    let policy = KvAwarePolicy {
        picker: Arc::new(FirstPicker),
        ..Default::default()
    };
    let workers = registered_worker_pair(&policy);
    let mut inputs = WorkerTokenInputs::new();
    for (index, worker) in workers.iter().enumerate() {
        // One incumbent per worker keeps the cost positive so FirstPicker
        // makes a deterministic baseline before the advisory tie-break.
        worker.increment_load();
        register_empty_history_worker(&policy, worker, &target(worker.url(), 0), block_size);
        inputs.insert(
            worker.base_url().to_owned(),
            Arc::from(vec![if index == 0 {
                vec![9, 8, 7, 6]
            } else {
                vec![1, 2, 3, 4]
            }]),
        );
    }
    (policy, workers, inputs)
}

#[test]
fn completion_history_requires_both_registration_and_request_opt_in() {
    use crate::kv_index::discovery::WorkerRegistration;

    let policy = KvAwarePolicy {
        picker: Arc::new(FirstPicker),
        ..Default::default()
    };
    let workers = registered_worker_pair(&policy);
    let registrations: Vec<_> = workers
        .iter()
        .map(|worker| {
            worker.increment_load();
            let source = Arc::new(full_binding(target(worker.url(), 0), 2));
            source.begin_empty(0);
            WorkerRegistration {
                revision: 1,
                info: Some(history_worker_info(worker.url(), 2)),
                provider: Some(source),
                current: Some(current_registration()),
            }
        })
        .collect();
    let register = |enabled: bool| {
        for (worker, registration) in workers.iter().zip(&registrations) {
            register_kv_target_for_policy(
                &policy,
                worker,
                Some(registration),
                None,
                enabled.then_some(HistoryPlugin),
            );
            assert_eq!(
                policy.targets.get(worker.url()).unwrap().history.is_some(),
                enabled
            );
        }
    };
    let tokens = KvRequestTokens::Shared(Some(&[1, 2, 3, 4]));
    let ordinary = || {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let (receipt, prediction, observation, trace) =
            metrics::with_local_recorder(&recorder, || {
                select_with_kv_observation_and_history(
                    &policy,
                    &workers,
                    history_input(tokens),
                    SelectionIdentity::default(),
                    &[],
                    None,
                )
                .unwrap()
            });
        assert!(observation.is_none());
        assert!(!recorder
            .handle()
            .render()
            .contains("vllm_router_history_decisions_total"));
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(trace.receipt.credited_tokens, Some(0));
        check_history_charge(&policy, &workers, &receipt, 4);
        (receipt.decision, prediction, trace.receipt.outcome)
    };

    register(false);
    let baseline = ordinary();
    assert!(policy.completion_history.get().is_none());

    register(true);
    let request = history_request(&policy, &workers, "model");
    seed_history(&policy, &workers, tokens, &request, 1);
    let (receipt, _) = assert_history_reason("override", || {
        history_pick(&policy, &workers, tokens, &request, &[])
    });
    assert_eq!(receipt.worker_index, 1);
    check_history_charge(&policy, &workers, &receipt, 4);
    // A warm hint must have no effect on a later request without a ticket.
    assert_eq!(ordinary(), baseline);
    register(false);
    assert_eq!(ordinary(), baseline);
}

#[test]
fn completion_history_equal_overlap_keeps_ordinary_selection_and_full_cost() {
    let (policy, workers, inputs) = completion_history_fixture();
    let request = history_request(&policy, &workers, "model");
    let tokens = KvRequestTokens::PerWorker(&inputs);
    for index in 0..2 {
        seed_history(&policy, &workers, tokens, &request, index);
    }
    let (receipt, observation) = assert_history_reason("eligible_ordinary", || {
        history_pick(&policy, &workers, tokens, &request, &[])
    });
    assert_eq!(receipt.worker_index, 0);
    assert!(observation.is_some());
    assert_eq!(workers[0].load(), 2);
    check_history_charge(&policy, &workers, &receipt, 4);
    assert_eq!((workers[0].load(), workers[1].load()), (1, 1));
}

#[test]
fn completion_history_is_advisory_with_worker_specific_inputs() {
    let (policy, workers, inputs) = completion_history_fixture();
    let ops: &dyn KvAwareOps = &policy;
    let request = history_request(&policy, &workers, "model");
    let tokens = KvRequestTokens::PerWorker(&inputs);
    let exclude_first = [workers[0].url().to_owned()];
    seed_history(&policy, &workers, tokens, &request, 1);
    let (receipt, observation) = history_pick(&policy, &workers, tokens, &request, &[]);
    assert_eq!(receipt.worker_index, 1);
    assert_eq!(receipt.new_prefill_tokens, 4);
    assert!(observation.is_some());
    release_receipt(&workers, &receipt);
    assert_eq!(
        policy.observed_completion_prefix(workers[1].as_ref(), &[9, 8, 7, 6]),
        0
    );

    let key = affinity_key("scoped-history");
    for (case, lora_name, cache_salt) in [
        ("LoRA", Some("adapter"), None),
        ("salt", None, Some("tenant-salt")),
    ] {
        // Ordinary selection establishes a scoped binding to the peer
        // that the unbound FirstPicker would not choose on its own.
        let ordinary = ops
            .select_worker_with_qualified_inputs(
                &workers,
                tokens,
                lora_name,
                cache_salt,
                Some(&key),
                &exclude_first,
                None,
            )
            .unwrap();
        assert_eq!(ordinary.worker_index, 1, "{case}");
        release_receipt(&workers, &ordinary);
        let binding = policy
            .affinity
            .get(&key.scoped_digest(lora_name, cache_salt))
            .unwrap();

        let (receipt, _, observation, _) = select_with_kv_observation_and_history(
            &policy,
            &workers,
            history_input(tokens),
            SelectionIdentity {
                lora_name,
                cache_salt,
                affinity_key: Some(&key),
            },
            &[],
            Some(&request),
        )
        .unwrap();
        assert_eq!(receipt.worker_index, ordinary.worker_index, "{case}");
        assert_eq!(receipt.decision, ordinary.decision, "{case}");
        assert_eq!(receipt.new_prefill_tokens, 4, "{case}");
        assert!(observation.is_none(), "{case}");
        assert_eq!(binding.in_flight(), 1, "{case}");
        assert_eq!(workers[1].load(), 2, "{case}");
        check_history_charge(&policy, &workers, &receipt, 4);
        assert_eq!(binding.in_flight(), 0, "{case}");
    }

    // Equal costs, different components. The workers have 400 * (0 + 1) and 200 * (1 + 1).
    let unequal_inputs: WorkerTokenInputs = [
        (
            workers[0].base_url().to_owned(),
            Arc::from(vec![[9, 8, 7, 6].repeat(100)]),
        ),
        (
            workers[1].base_url().to_owned(),
            Arc::from(vec![[1, 2, 3, 4].repeat(50)]),
        ),
    ]
    .into_iter()
    .collect();
    workers[0].decrement_load();
    let select = |excluded: &[String]| {
        history_pick(
            &policy,
            &workers,
            KvRequestTokens::PerWorker(&unequal_inputs),
            &request,
            excluded,
        )
    };
    let (peer, _) = select(&exclude_first);
    assert_eq!(peer.worker_index, 1);
    assert_eq!(peer.decision.cost, 400.0);
    assert_eq!(
        peer.decision.components,
        CostComponents {
            ptoken: 200,
            batchsize: 1
        }
    );
    release_receipt(&workers, &peer);
    let (receipt, observation) = select(&[]);
    assert_eq!(receipt.worker_index, 0);
    assert_eq!(receipt.decision.cost, peer.decision.cost);
    assert_ne!(receipt.decision.components, peer.decision.components);
    assert!(observation.is_some());
    check_history_charge(&policy, &workers, &receipt, 400);
    assert_eq!((workers[0].load(), workers[1].load()), (0, 1));
}

#[test]
fn completion_history_rechecks_every_feasible_provider_before_using_history() {
    use std::sync::atomic::AtomicBool;

    #[derive(Debug)]
    struct RetireOnPick(AtomicBool);
    impl crate::kv_index::RankOwner for RetireOnPick {
        fn current(&self, rank: u32) -> bool {
            rank == 0 && self.0.load(Ordering::Acquire)
        }
    }
    impl Picker for RetireOnPick {
        fn pick(&self, costs: &[f64]) -> Option<usize> {
            // Revoke ownership after the lookup while retaining the same registration.
            self.0.store(false, Ordering::Release);
            FirstPicker.pick(costs)
        }
    }

    let (mut policy, workers, inputs) = completion_history_fixture();
    let binding = policy.binding_for_worker(workers[0].as_ref());
    let owner = Arc::new(RetireOnPick(AtomicBool::new(true)));
    policy.register_history_worker(
        &workers[0],
        Some(&history_worker_info(
            &binding.target.instance_id,
            binding.block_size,
        )),
        Some(binding.matches.clone()),
        Some(owner.clone()),
    );
    let request = history_request(&policy, &workers, "model");
    let tokens = KvRequestTokens::PerWorker(&inputs);
    let (receipt, late) = history_attempt_for_worker(&policy, &workers, tokens, &request, 0);
    release_receipt(&workers, &receipt);
    seed_history(&policy, &workers, tokens, &request, 1);
    let (receipt, _) = history_pick(&policy, &workers, tokens, &request, &[]);
    assert_eq!(receipt.worker_index, 1);
    check_history_charge(&policy, &workers, &receipt, 4);
    policy.picker = owner;
    let (receipt, observation) = history_pick(&policy, &workers, tokens, &request, &[]);
    assert_eq!(receipt.worker_index, 0);
    assert!(observation.is_none());
    check_history_charge(&policy, &workers, &receipt, 4);

    let retired_registration = late.registration_id;
    policy.observe_completion_milestone(workers[0].as_ref(), late);
    assert!(policy
        .completion_history
        .get()
        .unwrap()
        .match_prefix(retired_registration, &[9, 8, 7, 6], 2, Instant::now())
        .is_none());
}

#[test]
fn completion_history_rejects_cross_policy_observations_for_the_same_worker() {
    let (policy, workers, inputs) = completion_history_fixture();
    let request = history_request(&policy, &workers, "model");
    let (receipt, observation) = history_attempt_for_worker(
        &policy,
        &workers,
        KvRequestTokens::PerWorker(&inputs),
        &request,
        1,
    );
    release_receipt(&workers, &receipt);
    // Identical local generations and the same Worker object in another
    // policy do not make that policy the origin of this capture or ticket.
    let other = KvAwarePolicy::default();
    // Match the initial generations in both policies.
    for worker in &workers {
        other.register_target(worker.url(), other.target_for_worker(worker.as_ref()));
    }
    for worker in &workers {
        let binding = policy.binding_for_worker(worker.as_ref());
        register_empty_history_worker(&other, worker, &binding.target, binding.block_size);
        assert_eq!(
            other.binding_for_worker(worker.as_ref()).generation,
            binding.generation,
        );
    }
    let other_capture = history_request(&other, &workers, "model");
    for (capture, target_policy) in [(&request, &other), (&other_capture, &policy)] {
        let binding = target_policy.binding_for_worker(workers[0].as_ref());
        assert!(capture
            .registration_id(workers[0].as_ref(), binding.registered().unwrap())
            .is_none());
    }
    other.observe_completion_milestone(workers[1].as_ref(), observation);
    assert_eq!(
        other.observed_completion_prefix(workers[1].as_ref(), &[1, 2, 3, 4]),
        0
    );
}

#[test]
fn completion_history_requires_qualified_single_worker_input() {
    let (policy, workers, inputs) = completion_history_fixture();
    let request = history_request(&policy, &workers, "model");
    let tokens = KvRequestTokens::PerWorker(&inputs);
    seed_history(&policy, &workers, tokens, &request, 1);
    let excluded = [workers[0].url().to_owned()];
    let wrong_model = history_request(&policy, &workers, "other-model");
    let mut batch = inputs.clone();
    let peer = workers[1].base_url();
    batch.insert(peer.to_owned(), Arc::from(vec![vec![1, 2], vec![3, 4]]));
    for (name, tokens, mask, captured) in [
        ("ineligible", tokens, Some([false, false]), &request),
        ("batch", KvRequestTokens::PerWorker(&batch), None, &request),
        ("model", tokens, None, &wrong_model),
    ] {
        let mut input = history_input(tokens);
        input.eligibility = mask.as_ref().map(|m| m.as_slice());
        let (receipt, _, observation, _) = select_with_kv_observation_and_history(
            &policy,
            &workers,
            input,
            SelectionIdentity::default(),
            &excluded,
            Some(captured),
        )
        .unwrap();
        assert_eq!(receipt.worker_index, 1, "{name}");
        assert!(observation.is_none(), "{name}");
        release_receipt(&workers, &receipt);
    }

    // Identical text with image content must neither refine nor train.
    for image_hash in ["a".repeat(64), "b".repeat(64)] {
        let mut image_inputs = inputs.clone();
        image_inputs.insert_image(
            peer.to_owned(),
            inputs[peer].clone(),
            ImagePrefix::new(&image_hash, 1, 1, 4).unwrap(),
        );
        let tokens = KvRequestTokens::PerWorker(&image_inputs);
        for (worker, excluded) in [(0, &[][..]), (1, excluded.as_slice())] {
            let (receipt, observation) =
                history_pick(&policy, &workers, tokens, &request, excluded);
            assert_eq!(receipt.worker_index, worker);
            assert_eq!(observation.is_some(), worker == 0);
            check_history_charge(&policy, &workers, &receipt, 4);
        }
    }

    // A missing or empty prompt is unknown. A nonempty prompt shorter
    // than a block has known zero credit, but still cannot override cost.
    for (case, ids, charge, observed, reason) in [
        ("missing", None, 4, false, "missing_evidence"),
        ("empty", Some(vec![]), 0, false, "missing_evidence"),
        ("short", Some(vec![9]), 1, false, "no_tie"),
    ] {
        let mut per_worker = inputs.clone();
        let peer = workers[0].base_url();
        if let Some(ids) = ids {
            per_worker.insert(peer.to_owned(), Arc::from(vec![ids]));
        } else {
            per_worker.prompts.remove(peer);
        }
        let tokens = KvRequestTokens::PerWorker(&per_worker);
        let (receipt, observation) = assert_history_reason(reason, || {
            history_pick(&policy, &workers, tokens, &request, &[])
        });
        assert_eq!(receipt.worker_index, 0, "{case}");
        assert_eq!(receipt.new_prefill_tokens, charge, "{case}");
        assert_eq!(observation.is_some(), observed, "{case}");
        release_receipt(&workers, &receipt);
    }
}

#[test]
fn completion_history_shared_grpc_input_keeps_identity_and_full_charge() {
    struct SharedMatches {
        sources: Vec<Arc<crate::kv_index::SourceBinding>>,
        lookups: AtomicUsize,
    }

    impl TieredMatchProvider for SharedMatches {
        fn observed_matches_with_cache<'a>(
            &self,
            tokens: &'a [u32],
            block: u32,
            lora: Option<&str>,
            rank: u32,
            cache: &mut RequestHashCache<'a>,
        ) -> crate::kv_index::ObservedMatches {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            let mut result = crate::kv_index::ObservedMatches {
                available: true,
                ..Default::default()
            };
            for source in &self.sources {
                let observed = source.observed_matches_with_cache(tokens, block, lora, rank, cache);
                result.available &= observed.available;
                result.matches.hits.extend(observed.matches.hits);
            }
            result
        }
    }

    let policy = KvAwarePolicy {
        picker: Arc::new(FirstPicker),
        slot_manager: None,
        ..Default::default()
    };
    let workers: Vec<Arc<dyn Worker>> = ["grpc://a", "grpc://b"]
        .into_iter()
        .map(|url| {
            Arc::new(BasicWorker::with_connection_mode(
                url.into(),
                WorkerType::Regular,
                crate::core::ConnectionMode::Grpc,
            )) as Arc<dyn Worker>
        })
        .collect();
    let matches = Arc::new(SharedMatches {
        sources: workers
            .iter()
            .map(|worker| {
                let source = Arc::new(full_binding(target(worker.url(), 0), 16));
                source.begin_empty(0);
                source
            })
            .collect(),
        lookups: AtomicUsize::new(0),
    });
    for worker in &workers {
        worker.increment_load();
        policy.register_history_worker(
            worker,
            Some(&history_worker_info(worker.url(), 16)),
            Some(matches.clone()),
            Some(current_registration()),
        );
    }
    let request = history_request(&policy, &workers, "model");
    let ids = [7; 33];
    let tokens = KvRequestTokens::Shared(Some(&ids));
    let (seed, observation) = history_attempt_for_worker(&policy, &workers, tokens, &request, 1);
    assert_eq!(seed.new_prefill_tokens, 33);
    let observed = || policy.observed_completion_prefix(workers[1].as_ref(), &ids);
    assert_eq!(observed(), 0);
    policy.observe_completion_milestone(workers[1].as_ref(), observation);
    release_receipt(&workers, &seed);
    assert_eq!(observed(), 32);

    let probe = |reason, expected| {
        let (receipt, observation) = assert_history_reason(reason, || {
            history_pick(&policy, &workers, tokens, &request, &[])
        });
        assert_eq!(receipt.worker_index, expected);
        assert_eq!(receipt.new_prefill_tokens, 33);
        assert!(receipt.slot.is_none());
        if expected == 1 {
            assert!(observation.is_some());
        }
        release_receipt(&workers, &receipt);
    };
    let before = matches.lookups.load(Ordering::Relaxed);
    probe("override", 1);
    assert_eq!(matches.lookups.load(Ordering::Relaxed), before + 1);
    // The shared memo cannot certify an invisible worker.
    let stream = crate::kv_index::EventStream::new(matches.sources[0].clone());
    let lease = stream.begin_replay().unwrap();
    probe("missing_evidence", 0);
    stream.finish_replay(lease, 0).unwrap();
    for worker in &workers {
        assert_eq!(worker.load(), 1, "background load remains");
        worker.decrement_load();
    }
}

#[test]
fn completion_history_respects_binding_load_exclusions_and_credit() {
    let (policy, workers, inputs) = completion_history_fixture();
    let request = history_request(&policy, &workers, "model");
    let input = history_input(KvRequestTokens::PerWorker(&inputs));
    seed_history(&policy, &workers, input.tokens, &request, 1);
    let key = affinity_key("history-cannot-rebind");
    let bound = policy
        .select_worker_with_qualified_inputs(
            &workers,
            input,
            None,
            None,
            Some(&key),
            &[workers[1].url().to_owned()],
        )
        .unwrap();
    release_receipt(&workers, &bound);
    let assert_pick = |identity, excluded: &[String], expected| {
        let (receipt, _, _, _) = select_with_kv_observation_and_history(
            &policy,
            &workers,
            input,
            identity,
            excluded,
            Some(&request),
        )
        .unwrap();
        assert_eq!(receipt.worker_index, expected, "excluded: {excluded:?}");
        release_receipt(&workers, &receipt);
    };
    assert_pick(
        SelectionIdentity {
            affinity_key: Some(&key),
            ..Default::default()
        },
        &[],
        0,
    );
    workers[1].increment_load();
    assert_pick(SelectionIdentity::default(), &[], 0);
    workers[1].decrement_load();
    assert_pick(
        SelectionIdentity::default(),
        &[workers[1].url().to_owned()],
        0,
    );
    let all_excluded: Vec<_> = workers
        .iter()
        .map(|worker| worker.url().to_owned())
        .collect();
    assert_pick(SelectionIdentity::default(), &all_excluded, 1);
    use crate::kv_index::source::test_support::{event_batch, full_binding, full_store};
    use crate::kv_index::KVEvent;
    let binding = policy.targets.get(workers[0].url()).unwrap().clone();
    // At B2 the disk tier supplies 0.6 token of credit: the bill remains
    // four, but this must still suppress the warm peer's history override.
    for (medium, expected_charge, reason) in [
        (Some("GPU"), 2, "positive_credit"),
        (Some("STORAGE"), 4, "positive_credit"),
        (None, 4, "missing_evidence"),
    ] {
        let provider: Arc<dyn TieredMatchProvider> = if let Some(medium) = medium {
            let source = full_binding(binding.target.clone(), 2);
            source.begin_empty(0);
            let mut store = full_store(&[9, 8], 2, None);
            store.medium = Some(medium.into());
            source
                .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
                .unwrap();
            Arc::new(source)
        } else {
            Arc::new(PlacementTestProvider {
                hits: vec![tier_match(&binding.target, StorageTier::Device, &[(0, 1)])],
                hybrid: true,
                queries: AtomicUsize::new(0),
            })
        };
        policy.register_history_worker(
            &workers[0],
            Some(&history_worker_info(
                &binding.target.instance_id,
                binding.block_size,
            )),
            Some(provider),
            Some(current_registration()),
        );
        let current = history_request(&policy, &workers, "model");
        let (receipt, _) = assert_history_reason(reason, || {
            history_pick(&policy, &workers, input.tokens, &current, &[])
        });
        assert_eq!(receipt.worker_index, 0);
        assert_eq!(receipt.new_prefill_tokens, expected_charge);
        release_receipt(&workers, &receipt);
    }
}

#[test]
fn completion_history_production_picker_stays_within_eligible_set() {
    let (mut policy, workers, inputs) = completion_history_fixture();
    policy.picker = Arc::new(TemperaturePicker::new(0.0));
    let captured = history_request(&policy, &workers, "model");
    let input = history_input(KvRequestTokens::PerWorker(&inputs));
    for target in 0..2 {
        seed_history(&policy, &workers, input.tokens, &captured, target);
    }
    for excluded in [None, Some(0), Some(1)] {
        let excluded_urls = excluded
            .map(|i| vec![workers[i].url().to_owned()])
            .unwrap_or_default();
        let (receipt, _) = history_pick(&policy, &workers, input.tokens, &captured, &excluded_urls);
        assert!(receipt.worker_index < workers.len());
        assert_ne!(Some(receipt.worker_index), excluded);
        assert_eq!(receipt.new_prefill_tokens, 4);
        release_receipt(&workers, &receipt);
    }
}

#[test]
fn completion_history_requires_complete_binding_block() {
    for (block_size, cases) in [
        (16, &[(15, 0), (16, 16), (17, 16), (33, 32)][..]),
        (24, &[(256, 240), (280, 240)][..]),
    ] {
        let (policy, workers, _) = completion_history_fixture_with_block_size(block_size);
        let worker = workers[1].as_ref();
        let captured = history_request(&policy, &workers, "model");
        let excluded = [workers[0].url().to_owned()];
        for &(length, expected) in cases {
            let ids = vec![42; length];
            let tokens = KvRequestTokens::Shared(Some(&ids));
            let (receipt, observation) =
                history_pick(&policy, &workers, tokens, &captured, &excluded);
            assert_eq!(receipt.new_prefill_tokens, length as u64);
            assert_eq!(observation.is_some(), expected > 0, "{block_size}/{length}");
            if let Some(observation) = observation {
                policy.observe_completion_milestone(worker, observation);
            }
            check_history_charge(&policy, &workers, &receipt, length as u64);
            assert_eq!(policy.observed_completion_prefix(worker, &ids), expected);
            if expected >= 2 * block_size as usize {
                let mut changed = ids;
                changed[block_size as usize] ^= 1;
                assert_eq!(
                    policy.observed_completion_prefix(worker, &changed),
                    block_size as usize,
                );
            }
        }
    }
}

#[test]
fn completion_history_partial_block_tails_do_not_evict_seed() {
    let (policy, workers, _) = completion_history_fixture_with_block_size(16);
    let worker = &workers[1];
    let captured = history_request(&policy, &workers, "model");
    let excluded = [workers[0].url().to_owned()];
    let seed = vec![42; 17];
    let probe = |ids: Vec<u32>, commit: bool| {
        let tokens = KvRequestTokens::Shared(Some(&ids));
        let (receipt, observation) = history_pick(
            &policy,
            &workers,
            tokens,
            &captured,
            if commit { &excluded } else { &[] },
        );
        if commit {
            assert_eq!(receipt.worker_index, 1);
            policy.observe_completion_milestone(worker.as_ref(), observation.unwrap());
        }
        check_history_charge(&policy, &workers, &receipt, 17);
        receipt.worker_index
    };
    probe(seed.clone(), true);
    assert_eq!(
        policy.observed_completion_prefix(worker.as_ref(), &seed),
        16
    );
    for tail in 0..128 {
        let mut ids = vec![7; 17];
        ids[16] = tail;
        probe(ids, true);
    }
    assert_eq!(
        probe(seed, false),
        1,
        "partial tails must not evict the seed's history tie-break"
    );
}

#[test]
fn completion_history_capture_cannot_cross_registration_or_worker_replacement() {
    let (policy, workers, inputs) = completion_history_fixture();
    let captured = history_request(&policy, &workers, "model");
    let mut direct = history_request(&policy, &workers, "model");
    direct.direct_ids = true;
    let tokens = KvRequestTokens::PerWorker(&inputs);
    let replacement = |i: usize| -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(
            workers[i].url().to_owned(),
            WorkerType::Regular,
        ))
    };
    let (receipt, pending) = history_attempt_for_worker(&policy, &workers, tokens, &captured, 0);
    release_receipt(&workers, &receipt);
    for i in 0..2 {
        seed_history(&policy, &workers, tokens, &captured, i);
    }

    // A worker at the same URL cannot donate evidence to the untouched peer.
    let new_a = replacement(0);
    new_a.increment_load();
    let updated = [new_a.clone(), workers[1].clone()];
    let (receipt, observation) = assert_history_reason("missing_evidence", || {
        history_pick(&policy, &updated, tokens, &captured, &[])
    });
    assert_eq!(receipt.worker_index, 0);
    assert!(observation.is_none());
    check_history_charge(&policy, &updated, &receipt, 4);

    let store = policy.completion_history.get().unwrap();
    let stored = |id, ids: &[u32]| store.match_prefix(id, ids, 2, Instant::now()).is_some();
    let binding = |i: usize| policy.targets.get(workers[i].url()).unwrap().clone();
    let old = binding(0);
    let old_id = pending.registration_id;
    let original = &[9, 8, 7, 6];
    assert!(stored(old_id, original));
    policy.unregister_target(workers[0].url());
    assert!(!stored(old_id, original));
    register_empty_history_worker(&policy, &workers[0], &old.target, 2);
    policy.observe_completion_milestone(workers[0].as_ref(), pending);
    let new = binding(0);
    assert!(captured
        .registration_id(workers[0].as_ref(), &new)
        .is_none());
    assert!(!stored(old_id, original));
    assert!(!stored(new.history.as_ref().unwrap().id, original));

    let check_unobserved =
        |pair: &[Arc<dyn Worker>], request: &CompletionHistoryRequest, i: usize| {
            let excluded = [pair[1 - i].url().to_owned()];
            let (receipt, observation) = history_pick(&policy, pair, tokens, request, &excluded);
            assert_eq!(receipt.worker_index, i);
            assert!(observation.is_none());
            check_history_charge(&policy, pair, &receipt, 4);
        };
    check_unobserved(&workers, &captured, 0);

    // A replaced object cannot use the old peer's capture or forge an observation.
    let peer = binding(1);
    let peer_id = peer.history.as_ref().unwrap().id;
    let swapped = [workers[0].clone(), replacement(1)];
    let fresh = history_request(&policy, &swapped, "model");
    assert!(captured
        .registration_id(workers[1].as_ref(), &peer)
        .is_some());
    for request in [&captured, &fresh] {
        assert!(request
            .registration_id(swapped[1].as_ref(), &peer)
            .is_none());
    }
    check_unobserved(&swapped, &fresh, 1);
    policy.observe_completion_milestone(
        swapped[1].as_ref(),
        HistoryObservation::new(peer_id, &[77, 88]),
    );
    assert!(!stored(peer_id, &[77, 88]));
    assert!(stored(peer_id, &[1, 2, 3, 4]));
    let (receipt, _) = history_pick(&policy, &workers, tokens, &captured, &[]);
    assert_eq!(receipt.worker_index, 1);
    release_receipt(&workers, &receipt);

    // Only direct or shared IDs survive replacement of the rendering worker.
    register_empty_history_worker(&policy, &new_a, &old.target, 2);
    for (case, input, ticket, expected) in [
        ("stale render", tokens, &captured, 0),
        ("direct IDs", tokens, &direct, 1),
        (
            "shared IDs",
            KvRequestTokens::Shared(Some(&[1, 2, 3, 4])),
            &captured,
            1,
        ),
    ] {
        let (receipt, observation) = history_pick(&policy, &updated, input, ticket, &[]);
        assert_eq!(receipt.worker_index, expected, "{case}");
        assert_eq!(observation.is_some(), expected == 1, "{case}");
        check_history_charge(&policy, &updated, &receipt, 4);
        assert_eq!((new_a.load(), workers[1].load()), (1, 1), "{case}");
    }
    new_a.decrement_load();

    // Ordinary re-registration clears the old history even with the same provider.
    policy.register_worker(
        workers[1].as_ref(),
        Some(&history_worker_info(
            &peer.target.instance_id,
            peer.block_size,
        )),
        Some(peer.matches.clone()),
    );
    assert!(!stored(peer_id, &[1, 2, 3, 4]));
    assert!(binding(1).history.is_none());
    check_unobserved(&workers, &captured, 1);
}

#[test]
fn completion_history_rechecks_an_accepted_miss_after_same_stream_replay() {
    use crate::kv_index::source::test_support::replay_same_stream;

    let mut policy = KvAwarePolicy {
        picker: Arc::new(FirstPicker),
        ..Default::default()
    };
    let workers = decode_pool(&["http://a", "http://b", "http://c"]);
    let targets = workers
        .iter()
        .map(|worker| target(worker.base_url(), 0))
        .collect::<Vec<_>>();
    let publishers = [
        target("instance-a", 0),
        target("instance-b", 0),
        target("instance-c", 0),
    ];
    let manager = policy.slot_manager().unwrap();
    let load = Arc::new(RevokingLoad {
        slots: manager.clone(),
        trigger: targets[0].clone(),
        after_lookup: Mutex::new(None),
        revocations: AtomicUsize::new(0),
    });
    policy.load = load.clone();
    let sources: Vec<_> = workers
        .iter()
        .zip(&publishers)
        .map(|(worker, target)| register_empty_history_worker(&policy, worker, target, 16))
        .collect();
    let prompt = [42; 33];
    let inputs = WorkerTokenInputs::from_iter(
        workers
            .iter()
            .map(|worker| (worker.base_url().to_owned(), Arc::from([prompt.to_vec()]))),
    );
    let request = history_request(&policy, &workers, "model");
    let select = |history, excluded: &[String]| {
        select_with_kv_observation_and_history(
            &policy,
            &workers,
            QualifiedKvInput {
                tokens: KvRequestTokens::PerWorker(&inputs),
                eligibility: None,
                cache_read_fallback: None,
            },
            SelectionIdentity::default(),
            excluded,
            history,
        )
        .unwrap()
    };
    let (ordinary, _, _, _) = select(None, &[]);
    assert_eq!(ordinary.decision.target, targets[0]);
    release_receipt(&workers, &ordinary);

    let (seed, _, observation, _) = select(Some(&request), &[workers[0].url().to_owned()]);
    assert_eq!(seed.decision.target, targets[1]);
    policy.observe_completion_milestone(workers[1].as_ref(), observation.unwrap());
    release_receipt(&workers, &seed);

    let (stable, _, _, trace) = assert_history_reason("override", || select(Some(&request), &[]));
    assert_eq!(stable.decision.target, targets[1]);
    assert_eq!(trace.receipt.outcome, KvDecisionOutcome::HistoryHint);
    assert_eq!(trace.receipt.credited_tokens, Some(0));
    assert_eq!(trace.receipt.new_prefill_tokens, Some(33));
    assert_eq!(stable.decision.cost, ordinary.decision.cost);
    assert_eq!(stable.decision.components, ordinary.decision.components);
    release_receipt(&workers, &stable);

    for (case, revoke, exclude, expected) in [
        ("ordinary", 0, false, 0),
        ("non-winner", 2, false, 0),
        ("excluded non-winner", 2, true, 1),
    ] {
        let before = policy.targets.get(workers[revoke].url()).unwrap().clone();
        assert!(before.history_registration_current(), "{case}");
        let mut replay_source = Some(sources[revoke].clone());
        *load.after_lookup.lock() = Some(Box::new(move || {
            // Load sampling follows prepare_selection on this same request.
            replay_same_stream(&replay_source.take().expect("only one replay"));
        }));
        let exclusions = exclude.then(|| workers[revoke].url().to_owned());
        let count = load.revocations.load(Ordering::Relaxed);
        let reason = if exclude {
            "override"
        } else {
            "missing_evidence"
        };
        let (receipt, prediction, observation, _) =
            assert_history_reason(reason, || select(Some(&request), exclusions.as_slice()));
        *load.after_lookup.lock() = None;
        assert_eq!(
            load.revocations.load(Ordering::Relaxed),
            count + 1,
            "{case}"
        );
        let after = policy.targets.get(workers[revoke].url()).unwrap().clone();
        assert_eq!(
            after.history.as_ref().unwrap().id,
            before.history.as_ref().unwrap().id,
            "{case}"
        );
        assert_eq!(after.generation, before.generation, "{case}");
        assert!(after.history_registration_current(), "{case}");
        assert_eq!(receipt.decision.target, targets[expected], "{case}");
        assert_eq!(receipt.new_prefill_tokens, 33, "{case}");
        assert!(receipt.slot.is_some(), "{case}");
        assert_eq!(
            observation.unwrap().registration_id,
            policy
                .binding_for_worker(workers[expected].as_ref())
                .registered()
                .unwrap()
                .history
                .as_ref()
                .unwrap()
                .id,
            "{case}"
        );
        if revoke != expected {
            let prediction = prediction.unwrap();
            assert_eq!(prediction.target(), &publishers[expected], "{case}");
            assert_eq!(prediction.cached_tokens(), Some(0), "{case}");
        } else {
            assert!(prediction.is_none(), "{case}");
        }
        for (index, (worker, target)) in workers.iter().zip(&targets).enumerate() {
            let selected = index == expected;
            assert_eq!(worker.load(), usize::from(selected), "{case}");
            assert_eq!(
                manager.sample(target),
                if selected {
                    LoadSample {
                        active_prefill_tokens: 33,
                        active_requests: 1,
                    }
                } else {
                    LoadSample::default()
                },
                "{case}"
            );
        }
        release_receipt(&workers, &receipt);
        for (worker, target) in workers.iter().zip(&targets) {
            assert_eq!(worker.load(), 0, "{case}");
            assert_eq!(manager.sample(target), LoadSample::default(), "{case}");
        }
    }

    let (fresh, prediction, _, _) = select(Some(&request), &[]);
    assert_eq!(fresh.decision.target, targets[1]);
    let prediction = prediction.unwrap();
    assert_eq!(prediction.target(), &publishers[1]);
    assert_eq!(prediction.cached_tokens(), Some(0));
    release_receipt(&workers, &fresh);
}

#[test]
fn prefill_history_requires_current_zero_prices_even_outside_the_tie() {
    use crate::kv_index::source::test_support::replay_same_stream;
    use crate::policies::pd::{PdPrefillInput, StageLoad};

    let policy = KvAwarePolicy::default();
    let workers = ["http://p0", "http://p1", "http://p2"].map(|url| {
        Arc::new(BasicWorker::new(
            url.into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )) as Arc<dyn Worker>
    });
    let sources = workers
        .each_ref()
        .map(|worker| register_empty_history_worker(&policy, worker, &target(worker.url(), 0), 2));
    let prompts = [vec![1, 2, 3, 4, 5]];
    let inputs = workers
        .each_ref()
        .map(|w| (w.as_ref(), prompts.as_slice(), true));
    let prepared = workers
        .iter()
        .map(|worker| {
            (
                worker.url().to_owned(),
                PdPrefillInput {
                    prompts: Some(Arc::from(prompts.clone())),
                    image: None,
                    allow_credit: true,
                    fallback_reason: None,
                },
            )
        })
        .collect();
    let capture = policy.capture_prefill_history(&workers, "model").unwrap();
    let price = || {
        let mut prices = policy
            .prepare_prefill_prices(&inputs, &mut PromptHashes::new())
            .unwrap();
        prices.attach_prefill_history(&policy, &capture, &workers, &prepared);
        prices
    };
    let observation = |prices: &PdWorkPrices| {
        prices
            .prefill_observation(workers[1].as_ref(), &prompts[0])
            .unwrap()
            .0
    };
    assert!(observation(&price()).commit(&policy, workers[1].as_ref()));
    assert_eq!(
        policy.observed_completion_prefix(workers[1].as_ref(), &prompts[0]),
        4
    );

    let refine = |prices: &PdWorkPrices, cost, occupancy, backlog| {
        let validated = prices.validate(&workers);
        for worker in &workers {
            assert_eq!(
                validated
                    .prefill_work(worker.url())
                    .unwrap()
                    .new_prefill_tokens,
                5
            );
        }
        validated.refine_prefill_tie(
            &policy,
            0,
            workers.iter().map(AsRef::as_ref),
            &[5.0, cost, 105.0],
            &[0, occupancy, 1],
            &[0, backlog, 100].map(|tokens| StageLoad {
                requests: 0,
                tokens: Some(tokens),
            }),
        )
    };
    let warm = price();
    assert_eq!(refine(&warm, 5.0, 0, 0), (1, "override"));
    for (cost, occupancy, backlog) in [(6.0, 0, 0), (5.0, 1, 0), (5.0, 0, 1)] {
        assert_eq!(refine(&warm, cost, occupancy, backlog), (0, "no_tie"));
    }

    // This worker is too busy to win, but its missing or stale view cannot
    // certify zero for the other workers.
    replay_same_stream(&sources[2]);
    assert_eq!(refine(&warm, 5.0, 0, 0), (0, "missing_evidence"));
    assert_eq!(refine(&price(), 5.0, 0, 0), (1, "override"));
    let mut store = full_store(&prompts[0][..2], 2, None);
    store.medium = Some("STORAGE".into());
    sources[2]
        .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
        .unwrap();
    // Two disk tokens have positive credit (0.6), even though the bill is 5.
    assert_eq!(refine(&price(), 5.0, 0, 0), (0, "positive_credit"));

    let late = observation(&warm);
    let worker = &workers[1];
    register_empty_history_worker(&policy, worker, &target(worker.url(), 0), 2);
    assert!(!late.commit(&policy, worker.as_ref()));
    assert!(price()
        .prefill_observation(worker.as_ref(), &prompts[0])
        .is_none());
}
