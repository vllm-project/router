#![cfg(all(feature = "cpu", feature = "ready"))]

use super::parser::SeriesIndex;
use super::*;
use crate::core::{BasicWorker, Worker, WorkerRegistry, WorkerType};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use std::{sync::Arc, time::Instant};

fn parse_usage(
    body: &str,
    stage: PressureStage,
    mapping: &PressureMapping,
) -> Result<f64, InvalidReason> {
    SeriesIndex::new(body, [mapping], false).usage(stage, mapping)
}

fn parse_queue(
    body: &str,
    stage: PressureStage,
    mapping: &PressureMapping,
) -> Result<SchedulerQueue, InvalidReason> {
    SeriesIndex::new(body, [mapping], true).queue(stage, mapping)
}

fn prefill() -> Arc<dyn Worker> {
    Arc::new(BasicWorker::new(
        "http://independent-engine:8000".into(),
        WorkerType::Prefill {
            bootstrap_port: None,
        },
    ))
}

#[test]
fn public_observer_is_policy_independent_and_shares_snapshot_freshness() {
    // No cache-aware policy, mode, threshold, request count or KV event source.
    let mut config = EnginePressureConfig::default();
    config.prefill.enabled = true;
    let runtime = EnginePressureRuntime::new(config, reqwest::Client::new()).unwrap();
    let worker = prefill();
    let key = EngineKey::for_worker(PressureStage::Prefill, worker.as_ref());
    let now = Instant::now();
    assert!(matches!(
        runtime.observe(&key, &worker, now),
        PressureObservation::Unknown(InvalidReason::UnboundWorker)
    ));
    runtime.inject_for_test(PressureStage::Prefill, &worker, 0.93, now);
    for age in [std::time::Duration::ZERO, MAX_OBSERVATION_AGE] {
        let PressureObservation::Known(sample) = runtime.observe(&key, &worker, now + age) else {
            panic!("valid sample missing")
        };
        let snapshot = runtime
            .snapshot(
                PressureStage::Prefill,
                std::slice::from_ref(&worker),
                &[0],
                now + age,
            )
            .unwrap();
        assert_eq!(sample.usage, 0.93);
        assert_eq!(snapshot.usage(0), Some(sample.usage));
        assert_eq!(
            snapshot.samples[0].binding_generation,
            sample.binding_generation
        );
    }
    let stale = now + MAX_OBSERVATION_AGE + std::time::Duration::from_nanos(1);
    assert!(matches!(
        runtime.observe(&key, &worker, stale),
        PressureObservation::Unknown(InvalidReason::Stale)
    ));
    assert_eq!(
        runtime
            .snapshot(
                PressureStage::Prefill,
                std::slice::from_ref(&worker),
                &[0],
                stale
            )
            .unwrap_err(),
        InvalidReason::Stale
    );
    let replacement = prefill();
    assert!(matches!(
        runtime.observe(&key, &replacement, now),
        PressureObservation::Unknown(InvalidReason::UnboundWorker)
    ));
    runtime.inject_for_test(PressureStage::Prefill, &worker, f64::NAN, now);
    assert!(matches!(
        runtime.observe(&key, &worker, now),
        PressureObservation::Unknown(InvalidReason::InvalidUsage)
    ));
}

#[test]
fn shared_limits_cannot_be_relaxed_by_a_consumer() {
    let mut config = EnginePressureConfig::default();
    assert_eq!(config.prefill.timeout_ms, 500);
    assert_eq!(config.prefill.max_age_ms, 2000);
    config.prefill.timeout_ms = 501;
    assert!(config.validate().unwrap_err().contains("500"));
    config.prefill.timeout_ms = 500;
    config.prefill.max_age_ms = 2001;
    assert!(config.validate().unwrap_err().contains("2000"));
}

#[test]
fn late_capture_becomes_unknown_and_engine_keys_do_not_cross_stages_or_ranks() {
    let mut store = store::Store::default();
    let worker = prefill();
    let now = Instant::now();
    let stage = PressureStage::Prefill;
    let key = EngineKey::for_worker(stage, worker.as_ref());
    store.reconcile(stage, std::slice::from_ref(&worker));
    let ticket = store.begin(&key, now).unwrap();
    assert!(store.publish(
        ticket,
        now + MAX_SCRAPE_DURATION + std::time::Duration::from_nanos(1),
        "layout",
        Ok(0.1)
    ));
    assert!(matches!(
        store.observe(
            &key,
            &worker,
            now + MAX_SCRAPE_DURATION,
            MAX_OBSERVATION_AGE
        ),
        PressureObservation::Unknown(InvalidReason::Timeout)
    ));
    let mut other = key.clone();
    other.stage = PressureStage::Decode;
    assert!(matches!(
        store.observe(&other, &worker, now, MAX_OBSERVATION_AGE),
        PressureObservation::Unknown(InvalidReason::UnboundWorker)
    ));
    other.stage = stage;
    other.rank = Some(1);
    assert!(matches!(
        store.observe(&other, &worker, now, MAX_OBSERVATION_AGE),
        PressureObservation::Unknown(InvalidReason::UnboundWorker)
    ));
}

fn mapping(endpoint: &str, metrics: &str) -> PressureMapping {
    PressureMapping {
        inference_endpoint: endpoint.into(),
        dp_rank: None,
        metrics_url: metrics.into(),
        auth_token_env: None,
        usage: MetricSelector {
            name: "vllm:kv_cache_usage_perc".into(),
            labels: BTreeMap::from([
                ("engine".into(), "0".into()),
                ("model_name".into(), "m".into()),
            ]),
        },
        identity: MetricSelector {
            name: "router_kv_identity".into(),
            labels: BTreeMap::from([("engine".into(), "0".into())]),
        },
        expected_engine_id: "engine-a".into(),
        expected_instance_epoch: "boot-a".into(),
        expected_layout_fingerprint: "layout-a".into(),
    }
}

fn text(mapping: &PressureMapping, usage: &str) -> String {
    format!("# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"m\"}} {usage}\n\
        router_kv_identity{{stage=\"prefill\",endpoint=\"{}\",dp_rank=\"aggregate\",engine_id=\"engine-a\",instance_epoch=\"boot-a\",layout_fingerprint=\"layout-a\",engine=\"0\",model_name=\"m\"}} 1\n",
        mapping.inference_endpoint)
}

#[test]
fn parser_requires_live_exact_identity_and_unique_series() {
    let mapping = mapping("http://p0", "http://metrics/metrics");
    let body = text(&mapping, "0.91");
    assert_eq!(
        parse_usage(&body, PressureStage::Prefill, &mapping),
        Ok(0.91)
    );
    assert_eq!(
        parse_usage(&body, PressureStage::Decode, &mapping),
        Err(InvalidReason::IdentityMismatch)
    );
    for (from, to) in [
        ("boot-a", "boot-b"),
        ("engine-a", "engine-b"),
        ("layout-a", "layout-b"),
        ("aggregate", "1"),
        ("http://p0", "http://p1"),
    ] {
        assert_eq!(
            parse_usage(&body.replace(from, to), PressureStage::Prefill, &mapping),
            Err(InvalidReason::IdentityMismatch)
        );
    }
    assert_eq!(
        parse_usage(
            body.lines().nth(1).unwrap(),
            PressureStage::Prefill,
            &mapping
        ),
        Err(InvalidReason::MissingSeries)
    );
    assert_eq!(
        parse_usage(
            &format!("{body}\n{}", body.lines().nth(1).unwrap()),
            PressureStage::Prefill,
            &mapping
        ),
        Err(InvalidReason::AmbiguousSeries)
    );
    assert_eq!(
        parse_usage(
            &format!("{body}\n{}", body.lines().nth(2).unwrap()),
            PressureStage::Prefill,
            &mapping
        ),
        Err(InvalidReason::AmbiguousSeries)
    );
    for value in ["NaN", "+Inf", "-Inf", "-0.1", "1.01"] {
        assert_eq!(
            parse_usage(&text(&mapping, value), PressureStage::Prefill, &mapping),
            Err(InvalidReason::InvalidUsage)
        );
    }
    let mismatched_join = body.replacen("model_name=\"m\"} 1", "model_name=\"other\"} 1", 1);
    assert!(parse_usage(&mismatched_join, PressureStage::Prefill, &mapping).is_err());
}

#[test]
fn queue_pressure_requires_engine_scoped_integer_scheduler_counts() {
    use crate::engine_pressure::store::SchedulerQueue;
    let bind = mapping("http://d0", "http://metrics/d0");
    let stage = PressureStage::Decode;
    let series = |running: &str, waiting: &str, cap: &str| {
        let labels = r#"engine="0",model_name="m""#;
        format!(
            "vllm:num_requests_running{{{labels}}} {running}\n\
                 vllm:num_requests_waiting{{{labels}}} {waiting}\n\
                 vllm:num_requests_waiting_by_reason{{{labels},reason=\"capacity\"}} {cap}\n\
                 vllm:num_requests_waiting_by_reason{{{labels},reason=\"deferred\"}} 1\n"
        )
    };
    let good = series("1", "3", "2");
    assert_eq!(
        parse_queue(&good, stage, &bind),
        Ok(SchedulerQueue {
            running: 1,
            waiting: 3,
            capacity_waiting: 2
        })
    );
    for (running, waiting, capacity) in [
        ("NaN", "1", "1"),
        ("-1", "1", "1"),
        ("2.5", "1", "1"),
        ("0", "1", "2"),
    ] {
        assert_eq!(
            parse_queue(&series(running, waiting, capacity), stage, &bind),
            Err(InvalidReason::InvalidQueue)
        );
    }
    for invalid in [
        good.replace("capacity", "another_reason"),
        good.replace("engine=\"0\"", "engine=\"1\""),
    ] {
        assert_eq!(
            parse_queue(&invalid, stage, &bind),
            Err(InvalidReason::MissingSeries)
        );
    }
    assert_eq!(
        parse_queue(&good.repeat(2), stage, &bind),
        Err(InvalidReason::AmbiguousSeries)
    );
    assert_eq!(
        parse_queue(
            &good.replace("engine=\"0\"", "engine=\"0\",instance_epoch=\"other\""),
            stage,
            &bind
        ),
        Err(InvalidReason::IdentityMismatch)
    );
}

#[test]
fn queue_selector_uses_engine_model_and_rank_without_occupancy_metadata() {
    let mut bind = mapping("http://d0", "http://metrics/d0");
    bind.dp_rank = Some(1);
    bind.usage.labels.insert("dp_rank".into(), "1".into());
    bind.usage
        .labels
        .insert("layout_fingerprint".into(), "layout-a".into());
    bind.validate().unwrap();
    let stage = PressureStage::Decode;
    let series = |labels: &str| {
        format!(
            "vllm:num_requests_running{{{labels}}} 1\n\
             vllm:num_requests_waiting{{{labels}}} 3\n\
             vllm:num_requests_waiting_by_reason{{{labels},reason=\"capacity\"}} 2\n"
        )
    };
    let labels = r#"engine="0",model_name="m",dp_rank="1""#;
    let target = series(labels);
    let other = [
        r#"engine="0",model_name="m",dp_rank="0""#,
        r#"engine="0",model_name="other",dp_rank="1""#,
        r#"engine="1",model_name="m",dp_rank="1""#,
        r#"engine="0",model_name="m""#,
    ]
    .map(series)
    .concat();
    assert_eq!(
        parse_queue(&other, stage, &bind),
        Err(InvalidReason::MissingSeries)
    );
    assert_eq!(
        parse_queue(&format!("{other}{target}"), stage, &bind),
        Ok(SchedulerQueue {
            running: 1,
            waiting: 3,
            capacity_waiting: 2
        })
    );
    let wrong = series(&format!(r#"{labels},layout_fingerprint="other""#));
    assert_eq!(
        parse_queue(&wrong, stage, &bind),
        Err(InvalidReason::IdentityMismatch)
    );
    assert_eq!(
        parse_queue(&format!("{target}{wrong}"), stage, &bind),
        Err(InvalidReason::AmbiguousSeries)
    );
}

#[test]
fn queue_selector_overlap_ignores_occupancy_only_differences() {
    let mut a = mapping("http://p0", "http://metrics/metrics");
    let mut b = mapping("http://d0", "http://metrics/metrics");
    b.expected_layout_fingerprint = "layout-b".into();
    for bind in [&mut a, &mut b] {
        bind.usage.labels.insert(
            "layout_fingerprint".into(),
            bind.expected_layout_fingerprint.clone(),
        );
    }
    let mut config = EnginePressureConfig::default();
    config.prefill.mappings.push(a);
    config.decode.mappings.push(b);
    config.validate().unwrap();
    config.decode.collect_queue = true;
    assert!(config
        .validate()
        .unwrap_err()
        .contains("queue selectors may overlap"));

    // A rankless selector can still match a ranked engine on the same exporter.
    for (stage, rank) in [(&mut config.decode, 0), (&mut config.prefill, 1)] {
        let bind = &mut stage.mappings[0];
        bind.dp_rank = Some(rank);
        bind.usage.labels.insert("dp_rank".into(), rank.to_string());
    }
    config.validate().unwrap();
    config.prefill.mappings[0].dp_rank = None;
    config.prefill.mappings[0].usage.labels.remove("dp_rank");
    assert!(config
        .validate()
        .unwrap_err()
        .contains("queue selectors may overlap"));
}

#[test]
fn queue_metrics_on_a_shared_exporter_require_disjoint_engine_labels() {
    let a = mapping("http://d0", "http://METRICS:80/metrics");
    let mut b = mapping("http://d1", "http://metrics/metrics");
    b.usage.name = "other_worker_kv_usage".into();
    b.identity.name = "other_worker_identity".into();
    b.expected_engine_id = "engine-b".into();
    let mut config = EnginePressureConfig::default();
    config.decode.mappings = vec![a, b];
    // Separate occupancy gauges are enough when queue collection is disabled.
    config.validate().unwrap();
    config.decode.enabled = true;
    config.decode.collect_queue = true;
    assert!(config
        .validate()
        .unwrap_err()
        .contains("queue selectors may overlap"));

    // An occupancy-only worker exposed alongside Decode must be disjoint too.
    config
        .prefill
        .mappings
        .push(config.decode.mappings.remove(0));
    assert!(config
        .validate()
        .unwrap_err()
        .contains("queue selectors may overlap"));
    config.decode.mappings[0]
        .usage
        .labels
        .insert("engine".into(), "1".into());
    config.validate().unwrap();
    config.decode.mappings[0]
        .usage
        .labels
        .insert("reason".into(), "custom".into());
    assert!(config
        .validate()
        .unwrap_err()
        .contains("reserve the reason label"));
}

#[tokio::test]
async fn collector_polls_only_enabled_stage_and_invalidates_failed_response() {
    use axum::{extract::State, routing::get, Router};
    let responses = Arc::new(AtomicUsize::new(0));
    let current = Arc::new(parking_lot::Mutex::new(String::new()));
    let state = (responses.clone(), current.clone());
    let app = Router::new()
        .route(
            "/metrics",
            get(
                |State((calls, body)): State<(
                    Arc<AtomicUsize>,
                    Arc<parking_lot::Mutex<String>>,
                )>| async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    body.lock().clone()
                },
            ),
        )
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let p: Arc<dyn Worker> = Arc::new(BasicWorker::new("http://d0".into(), WorkerType::Decode));
    let mut binding = mapping(p.base_url(), &metrics_url);
    // The exporter enriches occupancy and identity, but leaves scheduler gauges native.
    binding
        .usage
        .labels
        .insert("layout_fingerprint".into(), "layout-a".into());
    let occupancy = text(&binding, "0.93")
        .replace("stage=\"prefill\"", "stage=\"decode\"")
        .replacen(
            r#"engine="0""#,
            r#"engine="0",layout_fingerprint="layout-a""#,
            1,
        );
    let queues = concat!(
        "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1\n",
        "vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 2\n",
        "vllm:num_requests_waiting_by_reason{engine=\"0\",model_name=\"m\",reason=\"capacity\"} 1\n",
    );
    *current.lock() = format!("{occupancy}{queues}");
    let mut config = EnginePressureConfig::default();
    config.decode.enabled = true;
    config.decode.collect_queue = true;
    config.decode.poll_interval_ms = 20;
    config.decode.mappings.push(binding);
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(p.clone());
    let runtime = EnginePressureRuntime::new(
        config,
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap(),
    )
    .unwrap();
    runtime.start(registry);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if runtime
                .snapshot(
                    PressureStage::Decode,
                    std::slice::from_ref(&p),
                    &[0],
                    Instant::now(),
                )
                .is_ok_and(|s| {
                    s.samples[0].queue
                        == Ok(SchedulerQueue {
                            running: 1,
                            waiting: 2,
                            capacity_waiting: 1,
                        })
                })
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        runtime
            .snapshot(
                PressureStage::Prefill,
                std::slice::from_ref(&p),
                &[0],
                Instant::now()
            )
            .unwrap_err(),
        InvalidReason::Off
    );
    // A newer scrape can still prove occupancy after the scheduler series disappear.
    *current.lock() = occupancy.replace("0.93", "0.42");
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if runtime
                .snapshot(
                    PressureStage::Decode,
                    std::slice::from_ref(&p),
                    &[0],
                    Instant::now(),
                )
                .is_ok_and(|s| {
                    s.samples[0].usage == 0.42
                        && s.samples[0].queue == Err(InvalidReason::MissingSeries)
                })
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    *current.lock() = "vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.1".into();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if matches!(
                runtime.snapshot(
                    PressureStage::Decode,
                    std::slice::from_ref(&p),
                    &[0],
                    Instant::now()
                ),
                Err(InvalidReason::MissingSeries)
            ) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    runtime.shutdown();
    tokio::time::sleep(Duration::from_millis(10)).await;
    let stopped = responses.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(responses.load(Ordering::SeqCst), stopped);
    server.abort();
}

#[test]
fn scheduler_counts_cannot_masquerade_as_occupancy_or_identity() {
    for metric in [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_requests_waiting_by_reason",
    ] {
        let mut usage = mapping("http://d0", "http://metrics/d0");
        usage.usage.name = metric.into();
        assert!(usage.validate().unwrap_err().contains("scheduler counts"));
        let mut identity = mapping("http://d0", "http://metrics/d0");
        identity.identity.name = metric.into();
        assert!(identity
            .validate()
            .unwrap_err()
            .contains("scheduler counts"));
    }
}

#[test]
fn source_stagger_leaves_room_for_age_and_cross_engine_skew() {
    use super::runtime::source_offset;
    let mut config = StageObservationConfig {
        poll_interval_ms: 10_000,
        max_age_ms: 2_000,
        max_skew_ms: 2_000,
        ..Default::default()
    };
    assert_eq!(source_offset(&config, 1, 2), Duration::from_millis(500));
    config.poll_interval_ms = 1_000;
    config.max_skew_ms = 500;
    assert!(source_offset(&config, 3, 4) < Duration::from_millis(500));
    assert_eq!(source_offset(&config, 0, 4), Duration::ZERO);
}

#[test]
fn response_budget_is_shared_by_both_active_stages() {
    let mut config = EnginePressureConfig::default();
    for (stage, count) in [(&mut config.prefill, 2), (&mut config.decode, 3)] {
        stage.enabled = true;
        stage.max_response_bytes = 16 * 1024 * 1024;
        for i in 0..count {
            let endpoint = format!("http://worker-{count}-{i}");
            stage
                .mappings
                .push(mapping(&endpoint, &format!("{endpoint}/metrics")));
        }
    }
    assert!(config.validate().unwrap_err().contains("64 MiB"));
    config.decode.max_concurrent_scrapes = 2;
    assert!(config.validate().is_ok());
    config.decode.max_concurrent_scrapes = 3;
    config.prefill.enabled = false;
    assert!(config.validate().is_ok());
}

fn shared_mappings() -> (PressureMapping, PressureMapping) {
    let a = mapping("http://a", "http://exporter");
    let mut b = mapping("http://b", "http://exporter");
    for selector in [&mut b.usage, &mut b.identity] {
        selector.labels.insert("engine".into(), "1".into());
    }
    (a, b)
}

#[test]
fn one_shared_exporter_keeps_matches_and_ambiguities_engine_scoped() {
    let (a, b) = shared_mappings();
    let second = text(&b, "0.7").replace("engine=\"0\"", "engine=\"1\"");
    let body = format!("{}{}{}", text(&a, "0.2"), second, second);
    let index = SeriesIndex::new(&body, [&a, &b], false);
    assert_eq!(index.usage(PressureStage::Prefill, &a), Ok(0.2));
    assert_eq!(
        index.usage(PressureStage::Prefill, &b),
        Err(InvalidReason::AmbiguousSeries)
    );
}

#[test]
fn shared_exporter_isolates_malformed_samples_when_labels_are_known() {
    let stage = PressureStage::Prefill;
    let (a, b) = shared_mappings();
    let healthy = text(&a, "0.2");
    let second = |value| text(&b, value).replace("engine=\"0\"", "engine=\"1\"");
    for value in ["bad", "0.7 invalid-ts", "0.7 123 extra", ""] {
        let malformed = second(value);
        for body in [
            format!("{healthy}{malformed}"),
            format!("{malformed}{healthy}"),
        ] {
            let index = SeriesIndex::new(&body, [&a, &b], false);
            assert_eq!(index.usage(stage, &a), Ok(0.2), "bad sample: {value}");
            assert_eq!(
                index.usage(stage, &b),
                Err(InvalidReason::MalformedResponse)
            );
        }
    }

    let bad_labels = second("0.7").replacen("engine=\"1\"", "engine=unquoted", 1);
    let index = SeriesIndex::new(&format!("{healthy}{bad_labels}"), [&a, &b], false);
    for engine in [&a, &b] {
        assert_eq!(
            index.usage(stage, engine),
            Err(InvalidReason::MalformedResponse)
        );
    }
}

#[tokio::test]
async fn dropping_last_owner_cancels_an_active_scrape() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let worker = prefill();
    let mut config = EnginePressureConfig::default();
    config.prefill.enabled = true;
    config
        .prefill
        .mappings
        .push(mapping(worker.base_url(), &url));
    let runtime = EnginePressureRuntime::new(
        config,
        reqwest::Client::builder().no_proxy().build().unwrap(),
    )
    .unwrap();
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(worker);
    runtime.start(registry.clone());
    let (_connection, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let owner = Arc::downgrade(&runtime);
    drop(runtime);
    assert!(owner.upgrade().is_none());
    tokio::time::timeout(Duration::from_secs(2), async {
        while Arc::strong_count(&registry) > 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn multi_wave_scrapes_warn_once_and_preserve_snapshot_skew() {
    let stage = PressureStage::Prefill;
    let workers: Vec<Arc<dyn Worker>> = (0..4)
        .map(|i| {
            Arc::new(BasicWorker::new(
                format!("http://worker-{i}"),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )) as Arc<dyn Worker>
        })
        .collect();
    let mut config = EnginePressureConfig::default();
    config.prefill.enabled = true;
    config.prefill.max_skew_ms = 100;
    for slots in [2, 4] {
        let log = tempfile::NamedTempFile::new().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_max_level(tracing::Level::WARN)
            .with_writer(log.reopen().unwrap())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        config.prefill.max_concurrent_scrapes = slots;
        let runtime = EnginePressureRuntime::new(config.clone(), reqwest::Client::new()).unwrap();
        let mut last_warning = None;
        for round in 0..3 {
            if round == 2 {
                tokio::time::advance(Duration::from_secs(60)).await;
            }
            // Use the production scheduler and snapshot checks, with a controlled
            // 220 ms scrape in place of network I/O. Tokio advances only virtual time.
            let scrapes = workers.iter().map(|worker| {
                let runtime = &runtime;
                async move {
                    let started = tokio::time::Instant::now().into_std();
                    tokio::time::sleep(Duration::from_millis(220)).await;
                    runtime.inject_for_test(stage, worker, 0.5, started);
                    Some(started)
                }
            });
            runtime::run_scrapes(stage, &config.prefill, &mut last_warning, scrapes).await;
            let now = tokio::time::Instant::now().into_std();
            let snapshot = runtime.snapshot(stage, &workers, &[0, 1, 2, 3], now);
            if slots == 2 {
                assert_eq!(snapshot.unwrap_err(), InvalidReason::Skew);
            } else {
                assert_eq!(snapshot.unwrap().samples.len(), 4);
            }
            let logs = std::fs::read_to_string(log.path()).unwrap();
            let warnings: Vec<_> = logs
                .lines()
                .filter(|line| line.contains("scrape concurrency delayed engine pressure samples"))
                .collect();
            let expected = if slots == 2 { [1, 1, 2][round] } else { 0 };
            assert_eq!(
                warnings.len(),
                expected,
                "slots={slots}, round={round}: {logs}"
            );
            if slots == 2 && round == 0 {
                for field in [
                    "prefill",
                    "sources=4",
                    "delayed_sources=2",
                    "max_concurrent_scrapes=2",
                    "observed_skew_ms=",
                    "max_skew_ms=100",
                ] {
                    assert!(warnings[0].contains(field), "{}", warnings[0]);
                }
            }
        }
    }
}
