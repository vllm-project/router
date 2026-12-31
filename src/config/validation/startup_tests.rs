#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use serde_json::json;

#[track_caller]
fn invalid_value(config: &RouterConfig, expected_field: &str, reason: &str) {
    let error = config.validate().unwrap_err();
    match error {
        ConfigError::InvalidValue {
            field,
            reason: actual,
            ..
        } => {
            assert_eq!(field, expected_field);
            assert!(actual.contains(reason), "{field}: {actual}");
        }
        other => panic!("expected an invalid value for {expected_field}, got {other}"),
    }
}

#[track_caller]
fn rejected(config: &RouterConfig, reason: &str) {
    let error = config.validate().unwrap_err();
    assert!(error.to_string().contains(reason), "{error}");
}

#[test]
fn server_limits_reject_zero_but_accept_one() {
    for field in [
        "port",
        "max_payload_size",
        "request_timeout_secs",
        "sse_forward_stall_timeout_secs",
        "worker_startup_timeout_secs",
        "worker_startup_check_interval_secs",
    ] {
        let mut settings = serde_json::to_value(RouterConfig::default()).unwrap();
        settings[field] = json!(0);
        invalid_value(
            &serde_json::from_value(settings.clone()).unwrap(),
            field,
            "> 0",
        );
        settings[field] = json!(1);
        let valid: RouterConfig = serde_json::from_value(settings).unwrap();
        valid.validate().unwrap();
    }
}

#[test]
fn metrics_require_a_listen_address_and_nonzero_port() {
    let mut config = RouterConfig {
        metrics: Some(MetricsConfig {
            port: 0,
            ..Default::default()
        }),
        ..Default::default()
    };
    invalid_value(&config, "metrics.port", "> 0");
    let metrics = config.metrics.as_mut().unwrap();
    metrics.port = 1;
    metrics.host.clear();
    invalid_value(&config, "metrics.host", "cannot be empty");
    config.metrics.as_mut().unwrap().host = "::1".into();
    config.validate().unwrap();
}

#[test]
fn disable_flags_override_only_their_own_thresholds() {
    let mut config = RouterConfig::default();
    config.retry.max_retries = 0;
    config.circuit_breaker.failure_threshold = 0;
    invalid_value(&config, "retry.max_retries", ">= 1");
    config.disable_retries = true;
    invalid_value(&config, "circuit_breaker.failure_threshold", ">= 1");
    config.disable_circuit_breaker = true;
    config.validate().unwrap();
    assert_eq!(config.effective_retry_config().max_retries, 1);
    assert_eq!(
        config.effective_circuit_breaker_config().failure_threshold,
        u32::MAX
    );
    assert_eq!(config.retry.max_retries, 0);
    assert_eq!(config.circuit_breaker.failure_threshold, 0);

    config.retry.initial_backoff_ms = 0;
    invalid_value(&config, "retry.initial_backoff_ms", "> 0");
    config.retry.initial_backoff_ms = 1;
    config.circuit_breaker.success_threshold = 0;
    invalid_value(&config, "circuit_breaker.success_threshold", ">= 1");
}

#[test]
fn retry_backoff_can_be_constant_and_jitter_bounds_are_inclusive() {
    let mut config = RouterConfig::default();
    config.retry.initial_backoff_ms = 10;
    config.retry.max_backoff_ms = 9;
    invalid_value(&config, "retry.max_backoff_ms", ">= initial_backoff_ms");
    config.retry.max_backoff_ms = 10;
    for jitter in [0.0, 1.0] {
        config.retry.jitter_factor = jitter;
        config.validate().unwrap();
    }
    for jitter in [-0.1, 1.1, f32::NAN] {
        config.retry.jitter_factor = jitter;
        invalid_value(&config, "retry.jitter_factor", "between 0.0 and 1.0");
    }
}

#[test]
fn circuit_breaker_requires_both_timers_to_be_positive() {
    let mut config = RouterConfig::default();
    config.circuit_breaker.timeout_duration_secs = 0;
    invalid_value(&config, "circuit_breaker.timeout_duration_secs", "> 0");
    config.circuit_breaker.timeout_duration_secs = 1;
    config.circuit_breaker.window_duration_secs = 0;
    invalid_value(&config, "circuit_breaker.window_duration_secs", "> 0");
    config.circuit_breaker.window_duration_secs = 1;
    config.validate().unwrap();
}

fn pd_mode() -> RoutingMode {
    RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![("http://prefill:8000@0".into(), None)],
        decode_urls: vec!["http://decode:8000@1".into()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    }
}

#[test]
fn discovery_validates_active_settings_and_mode_specific_selectors() {
    let mut discovery = DiscoveryConfig {
        port: 0,
        check_interval_secs: 0,
        ..Default::default()
    };
    let regular = |discovery: &DiscoveryConfig| RouterConfig {
        discovery: Some(discovery.clone()),
        ..Default::default()
    };
    regular(&discovery).validate().unwrap();
    discovery.enabled = true;
    invalid_value(&regular(&discovery), "discovery.port", "> 0");
    discovery.port = 1;
    invalid_value(&regular(&discovery), "discovery.check_interval_secs", "> 0");
    discovery.check_interval_secs = 1;
    rejected(&regular(&discovery), "requires a non-empty selector");
    discovery.selector.insert("app".into(), "worker".into());
    regular(&discovery).validate().unwrap();

    let mut config = regular(&discovery);
    config.mode = pd_mode();
    rejected(
        &config,
        "at least one non-empty selector (prefill or decode)",
    );
    config.discovery.as_mut().unwrap().prefill_selector = discovery.selector;
    config.validate().unwrap();
    config.mode = RoutingMode::OpenAI {
        worker_urls: vec!["https://upstream.test".into()],
    };
    rejected(&config, "OpenAI mode does not support service discovery");
}

#[test]
fn openai_requires_one_parseable_upstream() {
    let openai =
        |worker_urls| RouterConfig::new(RoutingMode::OpenAI { worker_urls }, PolicyConfig::Random);
    let url = "https://upstream.test".to_owned();
    openai(vec![url.clone()]).validate().unwrap();
    for urls in [vec![], vec![url.clone(), "https://other.test".into()]] {
        rejected(&openai(urls), "exactly one --worker-urls entry");
    }
    rejected(
        &openai(vec!["bad-url".into()]),
        "Invalid OpenAI worker URL 'bad-url'",
    );
}

#[test]
fn regular_workers_require_well_formed_urls_even_with_rank_suffixes() {
    for (url, reason) in [
        ("", "URL cannot be empty"),
        ("grpc:///worker", "URL must have a valid host"),
        ("http://worker:65536@1", "Invalid URL format"),
    ] {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![url.into()],
            },
            PolicyConfig::Random,
        );
        invalid_value(&config, "worker_url", reason);
    }
}

#[test]
fn epd_requires_encoders_and_tcp_consumer_addresses_in_proxy_mode() {
    let mut config = RouterConfig {
        epd: Some(EpdConfig {
            encoder_urls: vec![],
            consumer_zmq_addrs: Default::default(),
        }),
        ..Default::default()
    };
    assert!(
        matches!(config.validate(), Err(ConfigError::MissingRequired {field}) if field == "epd.encoder_urls")
    );
    config
        .epd
        .as_mut()
        .unwrap()
        .encoder_urls
        .push("http://encoder:8000".into());
    config.mode = pd_mode();
    for (addr, reason) in [
        ("bad-address", "Invalid EC address"),
        (
            "http://prefill:9000",
            "EC addresses must be tcp://host:port",
        ),
        ("tcp://prefill", "EC addresses must be tcp://host:port"),
    ] {
        config
            .epd
            .as_mut()
            .unwrap()
            .consumer_zmq_addrs
            .insert("http://prefill:8000@0".into(), addr.into());
        rejected(&config, reason);
    }
    config
        .epd
        .as_mut()
        .unwrap()
        .consumer_zmq_addrs
        .insert("http://prefill:8000@0".into(), "tcp://prefill:9000".into());
    config.validate().unwrap();
    config.enable_igw = true;
    rejected(&config, "EPD currently requires proxy mode");
    config.enable_igw = false;
    if let RoutingMode::VllmPrefillDecode {
        discovery_address, ..
    } = &mut config.mode
    {
        *discovery_address = Some("0.0.0.0:30001".into());
    }
    rejected(
        &config,
        "EPD requires regular E+PD or static vLLM E/P/D routing",
    );
}

#[test]
fn routing_policies_reject_zero_sized_resources() {
    let cache_aware =
        |eviction_interval_secs, max_tree_size, cache_block_size| PolicyConfig::CacheAware {
            cache_threshold: 0.0,
            balance_abs_threshold: 1,
            balance_rel_threshold: 1.0,
            eviction_interval_secs,
            max_tree_size,
            cache_block_size,
        };
    for (field, invalid, valid) in [
        (
            "eviction_interval_secs",
            cache_aware(0, 1, Some(1)),
            cache_aware(1, 1, Some(1)),
        ),
        (
            "max_tree_size",
            cache_aware(1, 0, Some(1)),
            cache_aware(1, 1, Some(1)),
        ),
        (
            "cache_block_size",
            cache_aware(1, 1, Some(0)),
            cache_aware(1, 1, Some(1)),
        ),
        (
            "virtual_nodes",
            PolicyConfig::ConsistentHash { virtual_nodes: 0 },
            PolicyConfig::ConsistentHash { virtual_nodes: 1 },
        ),
        (
            "load_check_interval_secs",
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 0,
            },
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 1,
            },
        ),
    ] {
        let mut config = RouterConfig::new(pd_mode(), invalid);
        invalid_value(&config, field, "> 0");
        config.policy = valid;
        config.validate().unwrap();
    }
}

#[test]
fn kv_routing_requires_finite_temperature_and_bounded_tier_credits() {
    let config = |router_temperature, kv_penalty_host, kv_penalty_external, kv_penalty_disk| {
        RouterConfig::new(
            pd_mode(),
            PolicyConfig::KvAware {
                router_temperature,
                kv_penalty_host,
                kv_penalty_external,
                kv_penalty_disk,
                static_kv_event_sources: Default::default(),
            },
        )
    };
    config(0.0, 1.0, 0.5, 0.0).validate().unwrap();
    config(2.0, 0.0, 1.0, 1.0).validate().unwrap();
    for temperature in [f64::NAN, f64::INFINITY, -0.1] {
        invalid_value(
            &config(temperature, 1.0, 0.5, 0.0),
            "router_temperature",
            "finite and >= 0.0",
        );
    }
    for bad in [-0.1, 1.1, f64::NAN] {
        for (field, candidate) in [
            ("kv_penalty_host", config(0.0, bad, 0.5, 0.0)),
            ("kv_penalty_external", config(0.0, 1.0, bad, 0.0)),
            ("kv_penalty_disk", config(0.0, 1.0, 0.5, bad)),
        ] {
            invalid_value(&candidate, field, "finite and between 0.0 and 1.0");
        }
    }
}

#[test]
fn static_pd_requires_both_stages_and_valid_bootstrap_ports() {
    let config = |prefill_urls, decode_urls| {
        RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        )
    };
    let prefill = |port| vec![("http://prefill:8000".into(), Some(port))];
    let decode = vec!["http://decode:8000".into()];
    rejected(
        &config(vec![], decode.clone()),
        "at least one prefill worker URL",
    );
    rejected(
        &config(prefill(1), vec![]),
        "at least one decode worker URL",
    );
    invalid_value(
        &config(prefill(0), decode.clone()),
        "bootstrap_port",
        "between 1 and 65535",
    );
    for port in [1, u16::MAX] {
        config(prefill(port), decode.clone()).validate().unwrap();
    }
}

#[test]
fn pd_pairs_match_base_urls_and_require_complete_prefill_coverage() {
    let pairs =
        parse_pd_worker_pairs(&[" http://prefill:8000 = http://decode:8000 ".into()]).unwrap();
    let mut config = RouterConfig {
        pd_worker_pairs: pairs,
        ..Default::default()
    };
    rejected(&config, "--pd-pair requires P/D disaggregation");
    config.mode = pd_mode();
    rejected(&config, "--pd-pair requires KV-aware Prefill");
    config.policy = serde_json::from_value(json!({"type": "kv_aware"})).unwrap();
    config.validate().unwrap();

    for (specs, reason) in [
        (
            vec!["http://other:8000=http://decode:8000"],
            "entry for each configured Prefill",
        ),
        (
            vec![
                "http://prefill:8000=http://decode:8000",
                "http://other:8000=http://decode:8000",
            ],
            "'http://other:8000' is not a configured Prefill base URL",
        ),
        (
            vec!["http://prefill:8000=http://decode:8000,http://missing:8000"],
            "requires configured Decode base URLs",
        ),
    ] {
        let entries: Vec<_> = specs.into_iter().map(str::to_owned).collect();
        config.pd_worker_pairs = parse_pd_worker_pairs(&entries).unwrap();
        rejected(&config, reason);
    }
}

#[test]
fn pd_pairs_reject_missing_endpoints_and_duplicate_prefills() {
    for specs in [
        vec!["prefill".into()],
        vec!["=decode".into()],
        vec!["prefill=decode, ".into()],
        vec!["prefill=decode".into(), " prefill =other".into()],
    ] {
        let error = parse_pd_worker_pairs(&specs).unwrap_err().to_string();
        assert!(
            error.contains("--pd-pair expects one PREFILL=DECODE"),
            "{error}"
        );
        assert!(error.contains(specs.last().unwrap()), "{error}");
    }
}
