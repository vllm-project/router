use super::*;
use crate::backend::WorkerPoolKind;
use crate::config::types::{PeerFetchConfig, PeerFetchMode};
use crate::program_core::ProgramBindingStrategy;

impl EpdConfig {
    /// The transport the encoders, and so the whole EPD pool, speak. `None`
    /// when there are no encoders or they mix schemes; validation refuses
    /// both.
    pub fn transport(&self) -> Option<WorkerPoolKind> {
        crate::backend::classify_worker_urls(&self.encoder_urls)
            .ok()
            .flatten()
    }

    /// gRPC EPD: the encoder stage runs on the typed chat handler.
    pub fn is_grpc(&self) -> bool {
        self.transport() == Some(WorkerPoolKind::Grpc)
    }

    /// Why a worker added at runtime cannot join this pool. `embeds` is true
    /// for a combined PD or P worker, which receives the embeddings. A push
    /// connector has no address for a consumer that is not in the map, so its
    /// media requests would fail.
    pub(crate) fn worker_error(&self, url: &str, embeds: bool, dp_size: usize) -> Option<String> {
        let expected = match (self.is_grpc(), crate::backend::is_grpc_url(url)) {
            (true, false) => "a grpc://",
            (false, true) => "an http(s)://",
            _ if embeds && !self.consumer_zmq_addrs.is_empty() => {
                for resolved in resolved_consumer_urls(url, dp_size.max(1)) {
                    if !self.consumer_zmq_addrs.contains_key(&resolved) {
                        return Some(format!(
                            "EPD consumer_zmq_addrs has no address for {resolved}"
                        ));
                    }
                }
                return None;
            }
            _ => return None,
        };
        Some(format!("EPD encoders need {expected} worker, not {url}"))
    }
}

/// Ranks `url` would register at `dp_size`. A pinned `@rank` stays one URL;
/// a bare URL expands to every rank so an incomplete Mooncake map cannot
/// accept a base address when only one sibling is mapped.
fn resolved_consumer_urls(url: &str, dp_size: usize) -> Vec<String> {
    match crate::backend::parse_dp_rank(url) {
        Some(_) => vec![url.to_string()],
        None if dp_size > 1 => (0..dp_size).map(|rank| format!("{url}@{rank}")).collect(),
        None => vec![url.to_string()],
    }
}

impl ProgramSchedulingConfig {
    fn uses_pd_placement(&self) -> bool {
        self.binding_strategy == ProgramBindingStrategy::KvAware
            || self.pd.reserve_prefill_work
            || self.pd.prefill_recompute_weight != 1
            || self.pd.max_decode_requests_per_target != 0
    }

    pub(crate) fn validate_pd_discovery(&self, dynamic: bool) -> Result<(), String> {
        if dynamic && self.uses_pd_placement() {
            return Err("KV-aware Program placement, Prefill work accounting and Decode limits require static P/D workers".into());
        }
        Ok(())
    }

    pub(crate) fn validate_pd_transport(
        &self,
        grpc: bool,
        config: &RouterConfig,
    ) -> Result<(), String> {
        if !grpc
            && (self.uses_pd_placement()
                || self.pd.guarded_local_prefill
                || self.pd.progress_ttl
                || self.capacity_first_binding)
        {
            return Err(
                "Program placement, Progress-TTL and execution limits require gRPC P/D workers"
                    .into(),
            );
        }
        if grpc && config.kv_connector != KvConnector::Nixl {
            return Err("gRPC Program P/D requires NIXL pull".into());
        }
        if grpc
            && (!self.capacity_first_binding
                || self.binding_strategy != ProgramBindingStrategy::KvAware
                || !matches!(
                    config.mode.get_prefill_policy(&config.policy),
                    PolicyConfig::KvAware { .. }
                )
                || !matches!(
                    config.mode.get_decode_policy(&config.policy),
                    PolicyConfig::KvAware { .. }
                ))
        {
            return Err("gRPC Program P/D requires capacity_first_binding with kv_aware binding, Prefill and Decode policies".into());
        }
        Ok(())
    }

    /// A gRPC inference address cannot serve the HTTP scrapes required by admission.
    pub(crate) fn validate_pd_metrics_url(&self, url: &str, prefill: bool) -> Result<(), String> {
        let base = crate::backend::strip_dp_suffix(url);
        if (!prefill || self.pd.prefill_kv_high_watermark > 0.0)
            && crate::backend::is_grpc_url(base)
            && !self.metrics_base_urls.contains_key(base)
        {
            return Err(format!("Program P/D requires metrics_base_urls for {base}"));
        }
        Ok(())
    }
}

/// Configuration validator
pub struct ConfigValidator;

impl ConfigValidator {
    /// Validate a complete router configuration
    pub fn validate(config: &RouterConfig) -> ConfigResult<()> {
        if let Some(endpoint) = &config.mooncake_store_events {
            if !endpoint.starts_with("tcp://")
                || endpoint
                    .chars()
                    .any(|ch| ch.is_whitespace() || ch.is_control() || ch == '@')
                || endpoint.ends_with('/')
                || crate::kv_index::canonical_endpoint(endpoint).is_err()
            {
                return Err(ConfigError::ValidationFailed {
                    reason: "--mooncake-store-events must be a tcp://host:port address".into(),
                });
            }
        }
        if let Some(ttl_secs) = config.kv_aware_session_affinity_ttl_secs {
            if !(1..=31_536_000).contains(&ttl_secs) {
                return Err(ConfigError::InvalidValue {
                    field: "kv_aware_session_affinity_ttl_secs".to_string(),
                    value: ttl_secs.to_string(),
                    reason: "Must be between 1 and 31536000 seconds".to_string(),
                });
            }
        }
        let require_pin_ttl = |mode: SessionAffinityMode, ttl: u64, field: &str| {
            if mode != SessionAffinityMode::Off && !(1..=31_536_000).contains(&ttl) {
                Err(ConfigError::InvalidValue {
                    field: field.to_string(),
                    value: ttl.to_string(),
                    reason: "Must be between 1 and 31536000 seconds".to_string(),
                })
            } else {
                Ok(())
            }
        };
        require_pin_ttl(
            config.session_affinity,
            config.session_affinity_ttl_secs,
            "session_affinity_ttl_secs",
        )?;
        // Outside P/D both stages resolve to off, so there is nothing to bound.
        let stages = StageSessionAffinity::resolve(config);
        for (pin, field) in [
            (stages.prefill, "prefill_session_affinity_ttl_secs"),
            (stages.decode, "decode_session_affinity_ttl_secs"),
        ] {
            require_pin_ttl(pin.mode, pin.ttl_secs, field)?;
        }
        if !(1..=60_000).contains(&config.prefix_preparation_timeout_ms) {
            return Err(ConfigError::InvalidValue {
                field: "prefix_preparation_timeout_ms".to_string(),
                value: config.prefix_preparation_timeout_ms.to_string(),
                reason: "Must be between 1 and 60000 milliseconds".to_string(),
            });
        }
        // Check if service discovery is enabled (either via discovery config or vLLM mode)
        let has_service_discovery = config.discovery.as_ref().is_some_and(|d| d.enabled)
            || matches!(
                &config.mode,
                RoutingMode::VllmPrefillDecode {
                    discovery_address: Some(_),
                    ..
                }
            );

        Self::validate_mode(&config.mode, has_service_discovery)?;
        Self::validate_policy(&config.policy)?;
        if let Some(policy) = &config.prefill_policy {
            Self::validate_policy(policy)?;
        }
        if let Some(policy) = &config.decode_policy {
            Self::validate_policy(policy)?;
        }
        Self::validate_server_settings(config)?;
        if let Some(program_scheduling) = &config.program_scheduling {
            Self::validate_program_scheduling(program_scheduling)?;
        }
        Self::validate_epd(config)?;

        if let Some(discovery) = &config.discovery {
            Self::validate_discovery(discovery, &config.mode)?;
        }

        if let Some(metrics) = &config.metrics {
            Self::validate_metrics(metrics)?;
        }

        Self::validate_compatibility(config)?;

        // Validate effective retry/CB configs (respect disable flags)
        let retry_cfg = config.effective_retry_config();
        let cb_cfg = config.effective_circuit_breaker_config();
        Self::validate_retry(&retry_cfg)?;
        Self::validate_circuit_breaker(&cb_cfg)?;

        Ok(())
    }

    fn validate_program_scheduling(config: &ProgramSchedulingConfig) -> ConfigResult<()> {
        ProgramSchedulingConfig::validate_token_count_config(config)?;
        if config.capacity_first_binding && config.binding_only {
            return Err(ConfigError::ValidationFailed {
                reason: "capacity_first_binding requires admission, incompatible with binding_only"
                    .into(),
            });
        }
        if config.capacity_first_binding
            != (config.binding_strategy == ProgramBindingStrategy::KvAware)
        {
            return Err(ConfigError::ValidationFailed {
                reason:
                    "capacity_first_binding and kv_aware Program binding must be enabled together"
                        .into(),
            });
        }
        if config.binding_strategy == ProgramBindingStrategy::ReasoningTokenBalance
            && config.token_capacity_per_dp_rank.is_none()
        {
            return Err(ConfigError::ValidationFailed {
                reason: "reasoning_token_balance requires token_capacity_per_dp_rank".to_string(),
            });
        }
        let positive_finite = [
            ("metrics_interval_seconds", config.metrics_interval_seconds),
            ("queue_timeout_seconds", config.queue_timeout_seconds),
            (
                "force_resume_timeout_seconds",
                config.force_resume_timeout_seconds,
            ),
            (
                "paused_retention_ttl_seconds",
                config.paused_retention_ttl_seconds,
            ),
            (
                "shared_prefix_freshness_kv_turnovers",
                config.shared_prefix_freshness_kv_turnovers,
            ),
        ];
        for (field, value) in positive_finite {
            if !value.is_finite() || value <= 0.0 {
                return Err(ConfigError::InvalidValue {
                    field: field.to_string(),
                    value: value.to_string(),
                    reason: "Must be finite and > 0".to_string(),
                });
            }
        }
        let nonnegative_finite = [
            ("max_acting_ttl_seconds", config.max_acting_ttl_seconds),
            (
                "shared_prefix_freshness_warmup_seconds",
                config.shared_prefix_freshness_warmup_seconds,
            ),
            (
                "prefill_cost_model.intercept_seconds",
                config.prefill_cost_model.intercept_seconds,
            ),
            (
                "prefill_cost_model.linear_seconds_per_1k_tokens",
                config.prefill_cost_model.linear_seconds_per_1k_tokens,
            ),
            (
                "prefill_cost_model.quadratic_seconds_per_1k_tokens_squared",
                config
                    .prefill_cost_model
                    .quadratic_seconds_per_1k_tokens_squared,
            ),
            (
                "decode_throughput_model.batch_step_seconds_per_request",
                config
                    .decode_throughput_model
                    .batch_step_seconds_per_request,
            ),
            (
                "decode_throughput_model.context_step_seconds_per_token",
                config
                    .decode_throughput_model
                    .context_step_seconds_per_token,
            ),
        ];
        for (field, value) in nonnegative_finite {
            if !value.is_finite() || value < 0.0 {
                return Err(ConfigError::InvalidValue {
                    field: field.to_string(),
                    value: value.to_string(),
                    reason: "Must be finite and >= 0".to_string(),
                });
            }
        }
        if !config
            .prefill_cost_model
            .decode_throughput_alpha
            .is_finite()
            || !(0.0..=1.0).contains(&config.prefill_cost_model.decode_throughput_alpha)
        {
            return Err(ConfigError::InvalidValue {
                field: "prefill_cost_model.decode_throughput_alpha".to_string(),
                value: config
                    .prefill_cost_model
                    .decode_throughput_alpha
                    .to_string(),
                reason: "Must be finite and between 0 and 1 inclusive".to_string(),
            });
        }
        if !config
            .decode_throughput_model
            .fixed_step_seconds
            .is_finite()
            || config.decode_throughput_model.fixed_step_seconds <= 0.0
        {
            return Err(ConfigError::InvalidValue {
                field: "decode_throughput_model.fixed_step_seconds".to_string(),
                value: config
                    .decode_throughput_model
                    .fixed_step_seconds
                    .to_string(),
                reason: "Must be finite and > 0".to_string(),
            });
        }
        // Zero admission bounds mean "auto" and are resolved from the P permit
        // count when the scheduler is built, so they are valid here.
        if config.hash_virtual_nodes == 0
            || config.stats_window_size == 0
            || config.max_segment_rounds == 0
            || config.token_capacity_per_dp_rank == Some(0)
        {
            return Err(ConfigError::ValidationFailed {
                reason: "Program scheduling counts and configured token capacity must be > 0; zero admission bounds mean auto sizing"
                    .to_string(),
            });
        }
        if !config.cross_rank_headroom_ratio.is_finite() || config.cross_rank_headroom_ratio < 1.0 {
            return Err(ConfigError::ValidationFailed {
                reason: "cross_rank_headroom_ratio must be finite and >= 1".to_string(),
            });
        }
        if !(0.0 < config.low_watermark_ratio
            && config.low_watermark_ratio <= config.high_watermark_ratio
            && config.high_watermark_ratio <= 1.0)
        {
            return Err(ConfigError::ValidationFailed {
                reason: "Program scheduling watermarks must satisfy 0 < low <= high <= 1"
                    .to_string(),
            });
        }
        if config.force_resume_timeout_seconds > config.queue_timeout_seconds {
            return Err(ConfigError::ValidationFailed {
                reason: "force_resume_timeout_seconds must not exceed queue_timeout_seconds"
                    .to_string(),
            });
        }
        let prediction = &config.prediction_profile;
        if !prediction.snapshot_interval_seconds.is_finite()
            || prediction.snapshot_interval_seconds <= 0.0
            || !prediction.prior_weight.is_finite()
            || prediction.prior_weight < 0.0
            || prediction.max_keys == 0
            || prediction.return_time_min_support == 0
            || prediction.output_length_min_support == 0
            || prediction.output_length_tail_samples == 0
            || prediction.stability_window_size == 0
            || prediction.step_bucket_size == 0
        {
            return Err(ConfigError::ValidationFailed {
                reason: "Prediction profile intervals, weights, supports, windows, and limits must be valid and non-zero".to_string(),
            });
        }
        if !prediction.return_time_horizon_seconds.is_finite()
            || prediction.return_time_horizon_seconds <= 0.0
            || !prediction.output_length_quantile.is_finite()
            || !(0.0..1.0).contains(&prediction.output_length_quantile)
            || !prediction.stability_tolerance.is_finite()
            || prediction.stability_tolerance < 0.0
        {
            return Err(ConfigError::ValidationFailed {
                reason: "Prediction horizons, quantiles, and stability tolerance are invalid"
                    .to_string(),
            });
        }
        if !strictly_increasing_f64(&prediction.return_time_bucket_bounds_seconds)
            || !strictly_increasing_usize(&prediction.output_length_bucket_bounds_tokens)
        {
            return Err(ConfigError::ValidationFailed {
                reason:
                    "Prediction bucket bounds must be non-empty, positive, and strictly increasing"
                        .to_string(),
            });
        }
        if prediction.mode != PredictionMode::Off {
            if let Some(path) = prediction.profile_path.as_deref() {
                let raw = std::fs::read_to_string(path).map_err(|error| {
                    ConfigError::ValidationFailed {
                        reason: format!("Unable to read prediction profile '{path}': {error}"),
                    }
                })?;
                crate::program_core::prediction_profile::validate_profile_json(
                    &raw,
                    &prediction.return_time_bucket_bounds_seconds,
                    &prediction.output_length_bucket_bounds_tokens,
                    prediction.max_keys,
                )
                .map_err(|error| ConfigError::ValidationFailed {
                    reason: format!("Invalid prediction profile '{path}': {error}"),
                })?;
            }
        }
        Ok(())
    }

    fn validate_epd(config: &RouterConfig) -> ConfigResult<()> {
        let Some(epd) = &config.epd else {
            return Ok(());
        };
        let worker_urls: Vec<&String> = match &config.mode {
            RoutingMode::Regular { worker_urls } => worker_urls.iter().collect(),
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                discovery_address: None,
                ..
            } => prefill_urls.iter().map(|(url, _)| url).collect(),
            _ => {
                return Err(ConfigError::ValidationFailed {
                    reason: "EPD requires regular E+PD or static vLLM E/P/D routing".into(),
                })
            }
        };
        if config.enable_igw {
            return Err(ConfigError::ValidationFailed {
                reason: "EPD currently requires proxy mode".into(),
            });
        }
        // gRPC Program P/D takes `program_grpc`. It admits and places the turn
        // on the marker prompt and does not run the encoder stage, so a media
        // request would hold Program permits and then fail at dispatch with
        // 500. HTTP Program P/D encodes in the shared two-stage path, and gRPC
        // E+PD encodes in the regular router, before dispatch.
        if config.program_scheduling.is_some()
            && epd.is_grpc()
            && matches!(config.mode, RoutingMode::VllmPrefillDecode { .. })
        {
            return Err(ConfigError::ValidationFailed {
                reason: "gRPC E/P/D cannot be combined with Program scheduling: Program P/D dispatch does not run the encoder stage, so media requests would fail. Disable Program scheduling, or use gRPC E+PD or HTTP E/P/D".into(),
            });
        }
        if epd.encoder_urls.is_empty() {
            return Err(ConfigError::MissingRequired {
                field: "epd.encoder_urls".into(),
            });
        }
        Self::validate_urls(&epd.encoder_urls)?;
        let workers: Vec<String> = worker_urls.iter().map(|url| (*url).clone()).collect();
        let all_grpc = epd.transport() == Some(WorkerPoolKind::Grpc)
            && matches!(
                crate::backend::classify_worker_urls(&workers),
                Ok(None | Some(WorkerPoolKind::Grpc))
            );
        if all_grpc {
            // PodInfo::worker_url registers http:// consumers. The router
            // already picked the typed handler from `EpdConfig::transport`,
            // so those requests would skip the encoder stage.
            if config.discovery.as_ref().is_some_and(|d| d.enabled) {
                return Err(ConfigError::ValidationFailed {
                    reason: "Experimental gRPC EPD cannot be combined with service discovery, which registers http:// workers".into(),
                });
            }
        } else {
            for url in epd.encoder_urls.iter().chain(worker_urls.iter().copied()) {
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    return Err(ConfigError::InvalidValue {
                        field: "epd.worker_url".into(),
                        value: url.clone(),
                        reason: "EPD requires HTTP(S) encoder and consumer URLs, or gRPC for all of them".into(),
                    });
                }
            }
        }
        if !epd.consumer_zmq_addrs.is_empty() {
            for addr in epd.consumer_zmq_addrs.values() {
                let parsed = url::Url::parse(addr).map_err(|e| ConfigError::ValidationFailed {
                    reason: format!("Invalid EC address: {e}"),
                })?;
                if parsed.scheme() != "tcp"
                    || parsed.host_str().is_none()
                    || parsed.port().is_none()
                {
                    return Err(ConfigError::ValidationFailed {
                        reason: "EC addresses must be tcp://host:port".into(),
                    });
                }
            }
        }

        Ok(())
    }

    /// Validate routing mode configuration
    fn validate_mode(mode: &RoutingMode, has_service_discovery: bool) -> ConfigResult<()> {
        match mode {
            RoutingMode::Regular { worker_urls } => {
                // Validate URLs if any are provided
                if !worker_urls.is_empty() {
                    Self::validate_urls(worker_urls)?;
                    Self::reject_mixed_worker_urls(worker_urls)?;
                }
                // Note: We allow empty worker URLs even without service discovery
                // to let the router start and fail at runtime when routing requests.
                // This matches legacy behavior and test expectations.
            }
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                discovery_address: _,
            } => {
                // Only require URLs if service discovery is disabled
                if !has_service_discovery {
                    if prefill_urls.is_empty() {
                        return Err(ConfigError::ValidationFailed {
                            reason: "vLLM PD mode requires at least one prefill worker URL"
                                .to_string(),
                        });
                    }
                    if decode_urls.is_empty() {
                        return Err(ConfigError::ValidationFailed {
                            reason: "vLLM PD mode requires at least one decode worker URL"
                                .to_string(),
                        });
                    }
                }

                // Validate URLs if any are provided
                if !prefill_urls.is_empty() {
                    let prefill_url_strings: Vec<String> =
                        prefill_urls.iter().map(|(url, _)| url.clone()).collect();
                    Self::validate_urls(&prefill_url_strings)?;
                    Self::reject_mixed_worker_urls(&prefill_url_strings)?;
                }
                if !decode_urls.is_empty() {
                    Self::validate_urls(decode_urls)?;
                    Self::reject_mixed_worker_urls(decode_urls)?;
                }
                if !prefill_urls.is_empty() && !decode_urls.is_empty() {
                    let mut all: Vec<String> =
                        prefill_urls.iter().map(|(url, _)| url.clone()).collect();
                    all.extend(decode_urls.iter().cloned());
                    Self::reject_mixed_worker_urls(&all)?;
                }
                // Discovered P/D workers register as http://, so a grpc://
                // static pool would end up mixed at runtime.
                let has_grpc_url = prefill_urls
                    .iter()
                    .map(|(url, _)| url.as_str())
                    .chain(decode_urls.iter().map(String::as_str))
                    .any(crate::backend::is_grpc_url);
                if has_service_discovery && has_grpc_url {
                    return Err(ConfigError::ValidationFailed {
                        reason: "grpc:// P/D workers cannot be combined with service discovery, which registers http:// workers".to_string(),
                    });
                }

                // Validate bootstrap ports
                for (_url, port) in prefill_urls {
                    if let Some(port) = port {
                        if *port == 0 {
                            return Err(ConfigError::InvalidValue {
                                field: "bootstrap_port".to_string(),
                                value: port.to_string(),
                                reason: "Port must be between 1 and 65535".to_string(),
                            });
                        }
                    }
                }

                // Validate optional prefill and decode policies
                if let Some(p_policy) = prefill_policy {
                    Self::validate_policy(p_policy)?;
                }
                if let Some(d_policy) = decode_policy {
                    Self::validate_policy(d_policy)?;
                }
            }
            RoutingMode::OpenAI { worker_urls } => {
                // Require exactly one worker URL for OpenAI router
                if worker_urls.len() != 1 {
                    return Err(ConfigError::ValidationFailed {
                        reason: "OpenAI mode requires exactly one --worker-urls entry".to_string(),
                    });
                }
                // Validate URL format
                if let Err(e) = url::Url::parse(&worker_urls[0]) {
                    return Err(ConfigError::ValidationFailed {
                        reason: format!("Invalid OpenAI worker URL '{}': {}", worker_urls[0], e),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validate policy configuration
    fn validate_policy(policy: &PolicyConfig) -> ConfigResult<()> {
        match policy {
            PolicyConfig::Random | PolicyConfig::RoundRobin => {
                // No specific validation needed
            }
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold: _,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                if !(0.0..=1.0).contains(cache_threshold) {
                    return Err(ConfigError::InvalidValue {
                        field: "cache_threshold".to_string(),
                        value: cache_threshold.to_string(),
                        reason: "Must be between 0.0 and 1.0".to_string(),
                    });
                }

                if !(1.0..).contains(balance_rel_threshold) {
                    return Err(ConfigError::InvalidValue {
                        field: "balance_rel_threshold".to_string(),
                        value: balance_rel_threshold.to_string(),
                        reason: "Must be >= 1.0".to_string(),
                    });
                }

                if *eviction_interval_secs == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "eviction_interval_secs".to_string(),
                        value: eviction_interval_secs.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }

                if *max_tree_size == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "max_tree_size".to_string(),
                        value: max_tree_size.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::KvAware {
                router_temperature,
                kv_penalty_host,
                kv_penalty_external,
                kv_penalty_disk,
                static_kv_event_sources,
                peer_fetch,
            } => {
                if !router_temperature.is_finite() || *router_temperature < 0.0 {
                    return Err(ConfigError::InvalidValue {
                        field: "router_temperature".to_string(),
                        value: router_temperature.to_string(),
                        reason: "Must be finite and >= 0.0".to_string(),
                    });
                }
                for (field, value) in [
                    ("kv_penalty_host", kv_penalty_host),
                    ("kv_penalty_external", kv_penalty_external),
                    ("kv_penalty_disk", kv_penalty_disk),
                ] {
                    if !value.is_finite() || !(0.0..=1.0).contains(value) {
                        return Err(ConfigError::InvalidValue {
                            field: field.to_string(),
                            value: value.to_string(),
                            reason: "Must be finite and between 0.0 and 1.0".to_string(),
                        });
                    }
                }
                for (worker, source) in static_kv_event_sources.iter() {
                    source.validate(worker)?;
                }
                if let Some(peer_fetch) = peer_fetch {
                    Self::validate_peer_fetch(peer_fetch)?;
                }
            }
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs,
            } => {
                if *load_check_interval_secs == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "load_check_interval_secs".to_string(),
                        value: load_check_interval_secs.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::ConsistentHash { virtual_nodes } => {
                if *virtual_nodes == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "virtual_nodes".to_string(),
                        value: virtual_nodes.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::StickyLeastLoaded => {
                // Session expiration is sourced from the environment; no
                // structured config to validate here.
            }
            PolicyConfig::LeastLoad => {
                // In-flight load is read from the worker. No extra config.
            }
            PolicyConfig::RendezvousHash => {
                // No specific validation needed
            }
        }
        Ok(())
    }

    /// Validate server configuration
    fn validate_server_settings(config: &RouterConfig) -> ConfigResult<()> {
        if config.port == 0 {
            return Err(ConfigError::InvalidValue {
                field: "port".to_string(),
                value: config.port.to_string(),
                reason: "Port must be > 0".to_string(),
            });
        }

        if config.max_payload_size == 0 {
            return Err(ConfigError::InvalidValue {
                field: "max_payload_size".to_string(),
                value: config.max_payload_size.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.request_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "request_timeout_secs".to_string(),
                value: config.request_timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.sse_forward_stall_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "sse_forward_stall_timeout_secs".to_string(),
                value: config.sse_forward_stall_timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.worker_startup_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "worker_startup_timeout_secs".to_string(),
                value: config.worker_startup_timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.worker_startup_check_interval_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "worker_startup_check_interval_secs".to_string(),
                value: config.worker_startup_check_interval_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        Ok(())
    }

    /// Validate service discovery configuration
    fn validate_discovery(discovery: &DiscoveryConfig, mode: &RoutingMode) -> ConfigResult<()> {
        if !discovery.enabled {
            return Ok(()); // No validation needed if disabled
        }

        if discovery.port == 0 {
            return Err(ConfigError::InvalidValue {
                field: "discovery.port".to_string(),
                value: discovery.port.to_string(),
                reason: "Port must be > 0".to_string(),
            });
        }

        if discovery.check_interval_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "discovery.check_interval_secs".to_string(),
                value: discovery.check_interval_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        // Validate selectors based on mode
        match mode {
            RoutingMode::Regular { .. } => {
                if discovery.selector.is_empty() {
                    return Err(ConfigError::ValidationFailed {
                        reason: "Regular mode with service discovery requires a non-empty selector"
                            .to_string(),
                    });
                }
            }
            RoutingMode::VllmPrefillDecode { .. } => {
                if discovery.prefill_selector.is_empty() && discovery.decode_selector.is_empty() {
                    return Err(ConfigError::ValidationFailed {
                        reason: "vLLM PD mode with service discovery requires at least one non-empty selector (prefill or decode)".to_string(),
                    });
                }
            }
            RoutingMode::OpenAI { .. } => {
                // OpenAI mode doesn't use service discovery
                return Err(ConfigError::ValidationFailed {
                    reason: "OpenAI mode does not support service discovery".to_string(),
                });
            }
        }

        Ok(())
    }

    /// Validate metrics configuration
    fn validate_metrics(metrics: &MetricsConfig) -> ConfigResult<()> {
        if metrics.port == 0 {
            return Err(ConfigError::InvalidValue {
                field: "metrics.port".to_string(),
                value: metrics.port.to_string(),
                reason: "Port must be > 0".to_string(),
            });
        }

        if metrics.host.is_empty() {
            return Err(ConfigError::InvalidValue {
                field: "metrics.host".to_string(),
                value: metrics.host.clone(),
                reason: "Host cannot be empty".to_string(),
            });
        }

        Ok(())
    }

    /// Validate retry configuration
    fn validate_retry(retry: &RetryConfig) -> ConfigResult<()> {
        if retry.max_retries < 1 {
            return Err(ConfigError::InvalidValue {
                field: "retry.max_retries".to_string(),
                value: retry.max_retries.to_string(),
                reason: "Must be >= 1 (set to 1 to effectively disable retries)".to_string(),
            });
        }
        if retry.initial_backoff_ms == 0 {
            return Err(ConfigError::InvalidValue {
                field: "retry.initial_backoff_ms".to_string(),
                value: retry.initial_backoff_ms.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        if retry.max_backoff_ms < retry.initial_backoff_ms {
            return Err(ConfigError::InvalidValue {
                field: "retry.max_backoff_ms".to_string(),
                value: retry.max_backoff_ms.to_string(),
                reason: "Must be >= initial_backoff_ms".to_string(),
            });
        }
        if !(1.0..).contains(&retry.backoff_multiplier) {
            return Err(ConfigError::InvalidValue {
                field: "retry.backoff_multiplier".to_string(),
                value: retry.backoff_multiplier.to_string(),
                reason: "Must be >= 1.0".to_string(),
            });
        }
        if !(0.0..=1.0).contains(&retry.jitter_factor) {
            return Err(ConfigError::InvalidValue {
                field: "retry.jitter_factor".to_string(),
                value: retry.jitter_factor.to_string(),
                reason: "Must be between 0.0 and 1.0".to_string(),
            });
        }
        Ok(())
    }

    /// Validate circuit breaker configuration
    fn validate_circuit_breaker(cb: &CircuitBreakerConfig) -> ConfigResult<()> {
        if cb.failure_threshold < 1 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.failure_threshold".to_string(),
                value: cb.failure_threshold.to_string(),
                reason: "Must be >= 1 (set to u32::MAX to effectively disable CB)".to_string(),
            });
        }
        if cb.success_threshold < 1 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.success_threshold".to_string(),
                value: cb.success_threshold.to_string(),
                reason: "Must be >= 1".to_string(),
            });
        }
        if cb.timeout_duration_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.timeout_duration_secs".to_string(),
                value: cb.timeout_duration_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        if cb.window_duration_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.window_duration_secs".to_string(),
                value: cb.window_duration_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        Ok(())
    }

    /// Validate compatibility between different configuration sections
    fn validate_compatibility(config: &RouterConfig) -> ConfigResult<()> {
        // Transfer planning runs only in the colocated kv_aware
        // selector. PD picks its prefill and decode workers through
        // pd_router::select_stage, which never calls the planner, so a PD
        // config with a planner would accept the setting and record nothing.
        if let RoutingMode::VllmPrefillDecode {
            prefill_policy,
            decode_policy,
            ..
        } = &config.mode
        {
            let plans = |policy: &PolicyConfig| {
                matches!(
                    policy,
                    PolicyConfig::KvAware { peer_fetch: Some(peer_fetch), .. }
                        if peer_fetch.mode != PeerFetchMode::Off
                )
            };
            if plans(&config.policy)
                || prefill_policy.as_ref().is_some_and(plans)
                || decode_policy.as_ref().is_some_and(plans)
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "peer_fetch planning is not supported with PD routing yet; \
                             set peer_fetch.mode to off or use regular mode"
                        .to_string(),
                });
            }
        }
        // Active mode adds fetch params in the HTTP send path only; a gRPC
        // worker never gets them, so reject the combination up front.
        let active = |policy: &PolicyConfig| {
            matches!(
                policy,
                PolicyConfig::KvAware { peer_fetch: Some(peer_fetch), .. }
                    if peer_fetch.mode == PeerFetchMode::Active
            )
        };
        if active(&config.policy) {
            let has_grpc_url = match &config.mode {
                RoutingMode::Regular { worker_urls } => worker_urls
                    .iter()
                    .any(|url| crate::backend::is_grpc_url(url)),
                _ => false,
            };
            if has_grpc_url || config.connection_mode == ConnectionMode::Grpc {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "peer_fetch.mode=active needs HTTP workers; grpc:// workers are not supported"
                        .to_string(),
                });
            }
        }
        // Check whether vLLM supplies the P/D worker list dynamically.
        let has_vllm_discovery = matches!(
            &config.mode,
            RoutingMode::VllmPrefillDecode {
                discovery_address: Some(_),
                ..
            }
        );
        // Either K8s or vLLM discovery can supply the worker list.
        let has_service_discovery =
            config.discovery.as_ref().is_some_and(|d| d.enabled) || has_vllm_discovery;

        if let Some(program) = &config.program_scheduling {
            let pd_mode = matches!(config.mode, RoutingMode::VllmPrefillDecode { .. });
            if !matches!(config.mode, RoutingMode::Regular { .. }) && !pd_mode {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "Program scheduling requires regular or vLLM P/D mode".into(),
                });
            }
            program
                .validate_pd_discovery(config.enable_igw || (pd_mode && has_service_discovery))
                .map_err(|reason| ConfigError::IncompatibleConfig { reason })?;
            if program.binding_strategy == ProgramBindingStrategy::KvAware
                && !matches!(
                    config.mode.get_decode_policy(&config.policy),
                    PolicyConfig::KvAware { .. }
                )
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "kv_aware Program binding requires a kv_aware regular or Decode policy"
                        .into(),
                });
            }
            if program.binding_strategy == ProgramBindingStrategy::KvAware
                && matches!(&config.mode, RoutingMode::Regular { worker_urls }
                    if has_service_discovery || worker_urls.iter().any(|url| !crate::backend::is_grpc_url(url)))
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "kv_aware Program binding requires gRPC workers".into(),
                });
            }
            if program.pd.guarded_local_prefill
                && (!config.supports_grpc_program_pairs()
                    || config.enable_igw
                    || config.epd.is_some()
                    || has_service_discovery
                    || !matches!(
                        config.mode.get_decode_policy(&config.policy),
                        PolicyConfig::KvAware { .. }
                    ))
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "pd.guarded_local_prefill requires static NIXL gRPC P/D with a kv_aware Decode policy and no EPD or IGW".into(),
                });
            }
            if pd_mode && program.prediction_profile.mode == PredictionMode::Active {
                return Err(ConfigError::IncompatibleConfig {
                    reason:
                        "active return-time prediction does not support vLLM PD mode; use off or shadow"
                            .to_string(),
                });
            }
            if pd_mode {
                program
                    .pd
                    .validate()
                    .map_err(|reason| ConfigError::IncompatibleConfig { reason })?;
            } else if program.pd.warm_remote_enabled() {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "warm remote KV reuse and automatic TTL require HTTP PD mode".into(),
                });
            }
            if let RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                ..
            } = &config.mode
            {
                let grpc = prefill_urls
                    .iter()
                    .any(|(url, _)| crate::backend::is_grpc_url(url))
                    || decode_urls
                        .iter()
                        .any(|url| crate::backend::is_grpc_url(url));
                program
                    .validate_pd_transport(grpc, config)
                    .map_err(|reason| ConfigError::IncompatibleConfig { reason })?;
                if (grpc || config.connection_mode == ConnectionMode::Grpc)
                    && (decode_urls.is_empty()
                        || prefill_urls.is_empty()
                        || !decode_urls
                            .iter()
                            .all(|url| crate::backend::is_grpc_url(url))
                        || !prefill_urls
                            .iter()
                            .all(|(url, _)| crate::backend::is_grpc_url(url)))
                {
                    return Err(ConfigError::IncompatibleConfig {
                        reason: "gRPC Program P/D requires static grpc:// workers".into(),
                    });
                }
                if program.pd.guarded_local_prefill {
                    for decode in decode_urls {
                        let base = crate::backend::strip_dp_suffix(decode);
                        if config.pd_kv_event_sources.contains_key(base) {
                            return Err(ConfigError::IncompatibleConfig {
                                reason: format!(
                                    "pd.guarded_local_prefill requires worker-discovered Decode KV sources for {base}; remove its pd_kv_event_sources override"
                                ),
                            });
                        }
                    }
                }
                for (url, prefill) in decode_urls
                    .iter()
                    .map(|url| (url, false))
                    .chain(prefill_urls.iter().map(|(url, _)| (url, true)))
                {
                    program
                        .validate_pd_metrics_url(url, prefill)
                        .map_err(|reason| ConfigError::IncompatibleConfig { reason })?;
                }
                if program.pd.warm_remote_enabled()
                    && prefill_urls
                        .iter()
                        .map(|(url, _)| url.as_str())
                        .chain(decode_urls.iter().map(String::as_str))
                        .any(crate::backend::is_grpc_url)
                {
                    return Err(ConfigError::IncompatibleConfig {
                        reason:
                            "warm remote, LocalAppend and automatic TTL require HTTP P/D workers"
                                .to_string(),
                    });
                }
            }
            if pd_mode
                && (!(0.0..=1.0).contains(&program.pd.prefill_kv_high_watermark)
                    || program.pd.prefill_kv_window_seconds <= 0.0
                    || !program.pd.prefill_kv_window_seconds.is_finite())
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "PD prefill_kv_high_watermark must be within [0, 1] and prefill_kv_window_seconds must be finite and > 0; a zero watermark disables the guard".to_string(),
                });
            }
            if program.pd.prefill_recompute_weight == 0 {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "pd.prefill_recompute_weight must be positive".to_string(),
                });
            }
            if pd_mode
                && (program.binding_only
                    || program.enable_batch_gain_admission
                    || program.token_capacity_per_dp_rank.is_none()
                    || program.pd.max_prefill_requests_per_target == 0
                    || program.pd.max_prefill_requests_per_target > u32::MAX as usize
                    || !matches!(
                        program.pd.kv_hash_mode.as_str(),
                        "sha256" | "python_hash_seed" | "xxhash_cbor"
                    ))
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "PD scheduling requires per-rank capacity, positive bounded P concurrency and a known KV hash mode; binding_only and uncalibrated batch gain are unsupported".to_string(),
                });
            }
        }
        // IGW mode is independent - skip other compatibility checks when enabled
        if config.enable_igw {
            return Ok(());
        }

        crate::kv_index::config::validate_regular_sources(config)?;

        // Only validate worker counts if service discovery is disabled
        if !has_service_discovery {
            // Check if power-of-two policy makes sense with insufficient workers
            if let PolicyConfig::PowerOfTwo { .. } = &config.policy {
                let worker_count = config.mode.worker_count();
                if worker_count < 2 {
                    return Err(ConfigError::IncompatibleConfig {
                        reason: "Power-of-two policy requires at least 2 workers".to_string(),
                    });
                }
            }

            // For vLLM PD mode, validate that policies have sufficient workers
            if let RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                ..
            } = &config.mode
            {
                // Check power-of-two for prefill
                if let Some(PolicyConfig::PowerOfTwo { .. }) = prefill_policy {
                    if prefill_urls.len() < 2 {
                        return Err(ConfigError::IncompatibleConfig {
                            reason: "Power-of-two policy for prefill requires at least 2 prefill workers".to_string(),
                        });
                    }
                }

                // Check power-of-two for decode
                if let Some(PolicyConfig::PowerOfTwo { .. }) = decode_policy {
                    if decode_urls.len() < 2 {
                        return Err(ConfigError::IncompatibleConfig {
                            reason:
                                "Power-of-two policy for decode requires at least 2 decode workers"
                                    .to_string(),
                        });
                    }
                }
            }
        }

        // DP-aware routing is now automatically enabled when data_parallel_size > 1
        // and is compatible with service discovery

        // MoRI-IO requires service discovery: ZMQ addresses are obtained via instance
        // registration and are not available in direct URL mode.
        if config.kv_connector == KvConnector::MoriIO && !has_vllm_discovery {
            return Err(ConfigError::IncompatibleConfig {
                reason: "MoRI-IO KV connector requires service discovery to be enabled \
                         (ZMQ addresses are obtained via instance registration). Please \
                        run with `--vllm-discovery-address ${address}`"
                    .to_string(),
            });
        }

        crate::kv_index::config::validate_pd_sources(config)?;
        validate_pd_worker_pairs(config)?;

        Ok(())
    }

    /// Validate the `kv_aware` `peer_fetch` block. A capabilities table is
    /// ignored (but not required to be absent) when the mode is off.
    fn validate_peer_fetch(config: &PeerFetchConfig) -> ConfigResult<()> {
        if config.mode == PeerFetchMode::Active && config.max_inflight_per_source == 0 {
            return Err(ConfigError::InvalidValue {
                field: "peer_fetch.max_inflight_per_source".to_string(),
                value: "0".to_string(),
                reason: "must be greater than 0 in active mode".to_string(),
            });
        }
        if config.mode == PeerFetchMode::Active && config.ignore_capability {
            return Err(ConfigError::InvalidValue {
                field: "peer_fetch.ignore_capability".to_string(),
                value: "true".to_string(),
                reason: "is a shadow-mode measurement option; active mode always checks \
                         worker capability"
                    .to_string(),
            });
        }
        if !config.cost_constants_valid() {
            return Err(ConfigError::InvalidValue {
                field: "peer_fetch".to_string(),
                value: format!(
                    "margin={}, prefill_us_per_token={}, transfer_fixed_ms={}, \
                     transfer_us_per_token={}",
                    config.margin,
                    config.prefill_us_per_token,
                    config.transfer_fixed_ms,
                    config.transfer_us_per_token
                ),
                reason: "margin must be in (0, 1] and cost constants must be finite and >= 0"
                    .to_string(),
            });
        }
        if config.mode != PeerFetchMode::Off {
            validate_static_transfer_capabilities(&config.capabilities).map_err(|error| {
                ConfigError::InvalidValue {
                    field: "peer_fetch.capabilities".to_string(),
                    value: format!("{} entries", config.capabilities.len()),
                    reason: error,
                }
            })?;
        }
        Ok(())
    }

    /// Mixed `http://` + `grpc://` is rejected, not a silent fallback.
    ///
    /// Today gRPC chat is `token_ids` only and HTTP chat is text-only reverse
    /// proxy. `EngineFrontend` is the gRPC path (`prepare` → ids → dispatch);
    /// HTTP never enters that frontend. Those two wires cannot share one
    /// request path, so handling a mixed pool is left as future work.
    fn reject_mixed_worker_urls(urls: &[String]) -> ConfigResult<()> {
        crate::backend::classify_worker_urls(urls)
            .map_err(|reason| ConfigError::ValidationFailed { reason })?;
        Ok(())
    }

    /// Validate URL format
    fn validate_urls(urls: &[String]) -> ConfigResult<()> {
        for url in urls {
            if url.is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: "worker_url".to_string(),
                    value: url.clone(),
                    reason: "URL cannot be empty".to_string(),
                });
            }

            let scheme_ok = url.starts_with("http://")
                || url.starts_with("https://")
                || url.starts_with("grpc://");
            if !scheme_ok {
                return Err(ConfigError::InvalidValue {
                    field: "worker_url".to_string(),
                    value: url.clone(),
                    reason:
                        "URL must start with http://, https://, or grpc://; grpcs:// requires tonic TLS support and is not enabled yet"
                            .to_string(),
                });
            }

            // Strip optional `@dp_rank` before URL parse (`grpc://host:port@0`).
            let to_parse = url
                .rsplit_once('@')
                .and_then(|(prefix, rank)| rank.parse::<u32>().ok().map(|_| prefix))
                .unwrap_or(url.as_str());

            // Basic URL validation
            match ::url::Url::parse(to_parse) {
                Ok(parsed) => {
                    // Additional validation
                    if parsed.host_str().is_none() {
                        return Err(ConfigError::InvalidValue {
                            field: "worker_url".to_string(),
                            value: url.clone(),
                            reason: "URL must have a valid host".to_string(),
                        });
                    }
                }
                Err(e) => {
                    return Err(ConfigError::InvalidValue {
                        field: "worker_url".to_string(),
                        value: url.clone(),
                        reason: format!("Invalid URL format: {}", e),
                    });
                }
            }
        }
        Ok(())
    }
}

fn strictly_increasing_f64(values: &[f64]) -> bool {
    !values.is_empty()
        && values.iter().all(|value| value.is_finite() && *value > 0.0)
        && values.windows(2).all(|pair| pair[0] < pair[1])
}

fn validate_pd_worker_pairs(config: &RouterConfig) -> ConfigResult<()> {
    if config.pd_worker_pairs.is_empty() {
        return Ok(());
    }
    let invalid = |reason| ConfigError::IncompatibleConfig { reason };
    let RoutingMode::VllmPrefillDecode {
        prefill_urls,
        decode_urls,
        ..
    } = &config.mode
    else {
        return Err(invalid("--pd-pair requires P/D disaggregation".into()));
    };
    if (config.program_scheduling.is_some() && !config.supports_grpc_program_pairs())
        || !matches!(
            config.mode.get_prefill_policy(&config.policy),
            PolicyConfig::KvAware { .. }
        )
    {
        return Err(invalid(
            "--pd-pair requires KV-aware Prefill and either native routing or static NIXL gRPC Program routing".into(),
        ));
    }
    let base_url = crate::backend::strip_dp_suffix;
    if prefill_urls
        .iter()
        .any(|(url, _)| !config.pd_worker_pairs.contains_key(base_url(url)))
    {
        return Err(invalid(
            "--pd-pair requires an entry for each configured Prefill".into(),
        ));
    }
    for (prefill, decodes) in &config.pd_worker_pairs {
        if !prefill_urls
            .iter()
            .any(|(url, _)| base_url(url) == *prefill)
        {
            return Err(invalid(format!(
                "--pd-pair Prefill '{prefill}' is not a configured Prefill base URL"
            )));
        }
        if decodes.is_empty()
            || decodes
                .iter()
                .any(|decode| !decode_urls.iter().any(|url| base_url(url) == *decode))
        {
            return Err(invalid(format!(
                "--pd-pair for '{prefill}' requires configured Decode base URLs"
            )));
        }
    }
    Ok(())
}

fn strictly_increasing_usize(values: &[usize]) -> bool {
    !values.is_empty()
        && values.iter().all(|value| *value > 0)
        && values.windows(2).all(|pair| pair[0] < pair[1])
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod startup_tests;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn session_affinity_ttl_is_optional_and_bounded() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );
        assert!(ConfigValidator::validate(&config).is_ok());

        config.kv_aware_session_affinity_ttl_secs = Some(300);
        assert!(ConfigValidator::validate(&config).is_ok());

        for ttl in [0, 31_536_001] {
            config.kv_aware_session_affinity_ttl_secs = Some(ttl);
            assert!(ConfigValidator::validate(&config).is_err());
        }

        config.kv_aware_session_affinity_ttl_secs = None;
        config.session_affinity = SessionAffinityMode::Hard;
        config.session_affinity_ttl_secs = 7200;
        assert!(ConfigValidator::validate(&config).is_ok());
        for ttl in [0, 31_536_001] {
            config.session_affinity_ttl_secs = ttl;
            assert!(ConfigValidator::validate(&config).is_err());
        }

        config.session_affinity = SessionAffinityMode::Off;
        config.session_affinity_ttl_secs = 0;
        assert!(ConfigValidator::validate(&config).is_ok());
        // Outside P/D the stage flags are ignored, so they are not checked.
        config.prefill_session_affinity = Some(SessionAffinityMode::Hard);
        config.decode_session_affinity = Some(SessionAffinityMode::Hard);
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn stage_session_affinity_ttl_inherits_and_is_bounded() {
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        );
        config.session_affinity_ttl_secs = 0;
        assert!(ConfigValidator::validate(&config).is_ok());

        config.prefill_session_affinity = Some(SessionAffinityMode::Hard);
        assert!(ConfigValidator::validate(&config).is_err());
        config.prefill_session_affinity_ttl_secs = Some(60);
        assert!(ConfigValidator::validate(&config).is_ok());
        config.decode_session_affinity = Some(SessionAffinityMode::Hard);
        assert!(ConfigValidator::validate(&config).is_err());
        config.decode_session_affinity_ttl_secs = Some(60);
        assert!(ConfigValidator::validate(&config).is_ok());
        config.prefill_session_affinity = None;
        config.decode_session_affinity = None;
        config.prefill_session_affinity_ttl_secs = None;
        config.decode_session_affinity_ttl_secs = None;

        // Both stages inherit `session_affinity` and its TTL.
        config.session_affinity = SessionAffinityMode::Hard;
        assert!(ConfigValidator::validate(&config).is_err());
        config.session_affinity_ttl_secs = 7200;
        assert!(ConfigValidator::validate(&config).is_ok());
        config.prefill_session_affinity_ttl_secs = Some(0);
        assert!(ConfigValidator::validate(&config).is_err());
        config.prefill_session_affinity_ttl_secs = None;
        config.decode_session_affinity_ttl_secs = Some(0);
        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn prefix_preparation_timeout_defaults_to_one_second_and_is_bounded() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );
        assert_eq!(
            config.prefix_preparation_timeout(),
            std::time::Duration::from_secs(1)
        );
        for ms in [1, 2500, 60_000] {
            config.prefix_preparation_timeout_ms = ms;
            assert!(ConfigValidator::validate(&config).is_ok(), "{ms}");
        }
        for ms in [0, 60_001] {
            config.prefix_preparation_timeout_ms = ms;
            assert!(ConfigValidator::validate(&config).is_err(), "{ms}");
        }
    }

    #[test]
    fn capacity_first_requires_admission_and_explicit_kv_binding() {
        let mut program: ProgramSchedulingConfig =
            serde_json::from_str(r#"{"capacity_first_binding":true}"#).unwrap();
        assert!(!ProgramSchedulingConfig::default().capacity_first_binding);
        assert!(ConfigValidator::validate_program_scheduling(&program).is_err());
        program.binding_strategy = ProgramBindingStrategy::KvAware;
        program.binding_only = true;
        assert!(ConfigValidator::validate_program_scheduling(&program).is_err());
        program.binding_only = false;
        assert!(ConfigValidator::validate_program_scheduling(&program).is_ok());
        program.capacity_first_binding = false;
        assert!(ConfigValidator::validate_program_scheduling(&program).is_err());
    }

    #[test]
    fn test_validate_program_scheduling_boundaries() {
        let valid = ProgramSchedulingConfig::default();
        assert!(ConfigValidator::validate_program_scheduling(&valid).is_ok());

        let invalid = [
            ProgramSchedulingConfig {
                cross_rank_headroom_ratio: f64::NAN,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                low_watermark_ratio: 0.0,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                high_watermark_ratio: 1.1,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                low_watermark_ratio: 0.9,
                high_watermark_ratio: 0.8,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                force_resume_timeout_seconds: valid.queue_timeout_seconds + 1.0,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                shared_prefix_freshness_warmup_seconds: -1.0,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                shared_prefix_freshness_kv_turnovers: 0.0,
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                prefill_cost_model: crate::program_core::PrefillCostModel {
                    linear_seconds_per_1k_tokens: f64::NAN,
                    ..valid.prefill_cost_model
                },
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                prefill_cost_model: crate::program_core::PrefillCostModel {
                    decode_throughput_alpha: 1.1,
                    ..valid.prefill_cost_model
                },
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                decode_throughput_model: crate::program_core::DecodeThroughputModel {
                    fixed_step_seconds: 0.0,
                    ..valid.decode_throughput_model
                },
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                decode_throughput_model: crate::program_core::DecodeThroughputModel {
                    context_step_seconds_per_token: -1.0,
                    ..valid.decode_throughput_model
                },
                ..valid.clone()
            },
            ProgramSchedulingConfig {
                max_segment_rounds: 0,
                ..valid
            },
        ];
        for config in invalid {
            assert!(ConfigValidator::validate_program_scheduling(&config).is_err());
        }
    }

    #[test]
    fn prediction_off_skips_unused_profile_file_validation() {
        let mut config = ProgramSchedulingConfig::default();
        config.prediction_profile.mode = PredictionMode::Off;
        config.prediction_profile.profile_path =
            Some("/definitely/missing/prediction-profile.json".to_string());

        assert!(ConfigValidator::validate_program_scheduling(&config).is_ok());
    }

    fn assert_invalid_program(config: &RouterConfig, reason: &str) {
        let err = ConfigValidator::validate(config).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }

    #[test]
    fn queued_prefill_defaults_off_and_requires_a_positive_weight() {
        let defaults = ProgramSchedulingConfig::default().pd;
        assert!(!defaults.reserve_prefill_work);
        assert_eq!(defaults.prefill_recompute_weight, 1);
        for weight in [8, 0] {
            let mut config = grpc_program_config();
            let pd = &mut config.program_scheduling.as_mut().unwrap().pd;
            pd.reserve_prefill_work = true;
            pd.prefill_recompute_weight = weight;
            if weight == 0 {
                assert_invalid_program(&config, "prefill_recompute_weight");
            } else {
                ConfigValidator::validate(&config).unwrap();
            }
        }
    }

    #[test]
    fn active_return_prediction_rejects_pd_mode() {
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), Some(8081))],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        );
        let mut program = ProgramSchedulingConfig {
            token_capacity_per_dp_rank: Some(1_000),
            enable_batch_gain_admission: false,
            ..Default::default()
        };
        program.prediction_profile.mode = PredictionMode::Active;
        config.program_scheduling = Some(program);

        let error = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(error.contains("active return-time prediction does not support vLLM PD mode"));
    }

    #[test]
    fn test_validate_regular_mode() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn mooncake_events_require_a_tcp_connect_address() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );
        for valid in ["tcp://mooncake-master:5557", "tcp://[::1]:5557"] {
            config.mooncake_store_events = Some(valid.into());
            assert!(ConfigValidator::validate(&config).is_ok(), "{valid}");
        }
        for invalid in [
            "",
            "TCP://mooncake-master:5557",
            "http://mooncake-master:5557",
            "tcp://mooncake-master",
            "tcp://mooncake-master:0",
            "tcp://*:5557",
            "tcp://0.0.0.0:5557",
            "tcp://[::]:5557",
            "tcp://@mooncake-master:5557",
            "tcp://mooncake-master:5557/",
            "tcp://mooncake-master:5557/events",
            "tcp://mooncake-master:\t5557",
        ] {
            config.mooncake_store_events = Some(invalid.into());
            let error = ConfigValidator::validate(&config).unwrap_err();
            assert!(
                error.to_string().contains("--mooncake-store-events"),
                "{invalid}"
            );
        }
    }

    #[test]
    fn test_validate_empty_worker_urls() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::Random,
        );

        // Empty worker URLs are now allowed to match legacy behavior
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_empty_worker_urls_with_service_discovery() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::Random,
        );

        // Enable service discovery
        config.discovery = Some(DiscoveryConfig {
            enabled: true,
            selector: vec![("app".to_string(), "test".to_string())]
                .into_iter()
                .collect(),
            ..Default::default()
        });

        // Should pass validation since service discovery is enabled
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_invalid_urls() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["invalid-url".to_string()],
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn test_validate_rejects_grpcs_until_tls_is_enabled() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpcs://worker:50051".to_string()],
            },
            PolicyConfig::Random,
        );

        let err = ConfigValidator::validate(&config).unwrap_err();
        assert!(err.to_string().contains("grpcs:// requires tonic TLS"));
    }

    #[test]
    fn test_validate_rejects_mixed_http_grpc_workers() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker:8000".to_string(),
                    "grpc://worker:50051".to_string(),
                ],
            },
            PolicyConfig::Random,
        );

        let err = ConfigValidator::validate(&config).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("mixed"), "{msg}");
    }

    #[test]
    fn test_validate_all_grpc_workers() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "grpc://worker:50051".to_string(),
                    "grpc://worker:50052@0".to_string(),
                ],
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_epd_requires_http_workers() {
        for (encoder_scheme, consumer_scheme, supported) in [
            ("http", "http", true),
            ("https", "https", true),
            ("grpc", "http", false),
            ("http", "grpc", false),
        ] {
            let consumer = format!("{consumer_scheme}://consumer:8000");
            for mode in [
                RoutingMode::Regular {
                    worker_urls: vec![consumer.clone()],
                },
                RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![(consumer.clone(), None)],
                    decode_urls: vec![format!("{consumer_scheme}://decode:8000")],
                    prefill_policy: None,
                    decode_policy: None,
                    discovery_address: None,
                },
            ] {
                let mut config = RouterConfig::new(mode, PolicyConfig::Random);
                config.epd = Some(EpdConfig {
                    encoder_urls: vec![format!("{encoder_scheme}://encoder:8000")],
                    consumer_zmq_addrs: Default::default(),
                });
                let result = ConfigValidator::validate(&config);
                if supported {
                    result.unwrap();
                } else {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("EPD requires HTTP(S)"),
                        "encoder={encoder_scheme}, consumer={consumer_scheme}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_validate_experimental_grpc_epd_accepts_mooncake() {
        let epd = || EpdConfig {
            encoder_urls: vec!["grpc://encoder:9000".into()],
            consumer_zmq_addrs: Default::default(),
        };
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpc://consumer:9000".into()],
            },
            PolicyConfig::Random,
        );
        config.epd = Some(epd());
        ConfigValidator::validate(&config).unwrap();

        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("grpc://prefill:9000".into(), None)],
                decode_urls: vec!["grpc://decode:9000".into()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        );
        config.epd = Some(epd());
        ConfigValidator::validate(&config).unwrap();

        let mut mooncake = epd();
        mooncake
            .consumer_zmq_addrs
            .insert("grpc://prefill:9000".into(), "tcp://prefill:5555".into());
        config.epd = Some(mooncake);
        ConfigValidator::validate(&config).unwrap();
    }

    #[test]
    fn worker_error_rejects_every_unmapped_expanded_rank() {
        let epd = EpdConfig {
            encoder_urls: vec!["grpc://encoder:9000".into()],
            consumer_zmq_addrs: [("grpc://pd:50051@0".into(), "tcp://127.0.0.1:1".into())].into(),
        };
        assert!(epd.worker_error("grpc://pd:50051@0", true, 2).is_none());
        let error = epd
            .worker_error("grpc://pd:50051", true, 2)
            .expect("bare URL must not join on a partial map");
        assert!(error.contains("@1"), "{error}");
        assert!(epd
            .worker_error("grpc://pd:50051@1", true, 2)
            .unwrap()
            .contains("@1"));
        let mut both = epd.clone();
        both.consumer_zmq_addrs
            .insert("grpc://pd:50051@1".into(), "tcp://127.0.0.1:2".into());
        assert!(both.worker_error("grpc://pd:50051", true, 2).is_none());
    }

    #[test]
    fn test_validate_epd_rejects_program_scheduling() {
        let mut config = grpc_program_config();
        config.epd = Some(EpdConfig {
            encoder_urls: vec!["grpc://encoder:8000".into()],
            consumer_zmq_addrs: Default::default(),
        });
        let error = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(
            error.contains("gRPC E/P/D cannot be combined with Program scheduling"),
            "{error}"
        );

        let mut http = pd_config_with_static_kv_sources();
        http.program_scheduling = Some(
            serde_json::from_value(serde_json::json!({
                "token_capacity_per_dp_rank": 100000,
                "enable_batch_gain_admission": false
            }))
            .unwrap(),
        );
        http.epd = Some(EpdConfig {
            encoder_urls: vec!["http://encoder:8000".into()],
            consumer_zmq_addrs: Default::default(),
        });
        ConfigValidator::validate(&http).unwrap();
    }

    #[test]
    fn test_validate_experimental_grpc_epd_rejects_service_discovery() {
        let grpc_epd = EpdConfig {
            encoder_urls: vec!["grpc://encoder:9000".into()],
            consumer_zmq_addrs: Default::default(),
        };
        let discovery = DiscoveryConfig {
            enabled: true,
            selector: vec![("app".into(), "worker".into())].into_iter().collect(),
            ..Default::default()
        };
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::Random,
        );
        config.epd = Some(grpc_epd.clone());
        config.discovery = Some(discovery);
        let err = ConfigValidator::validate(&config).unwrap_err();
        assert!(err.to_string().contains("service discovery"), "{err}");

        config.mode = RoutingMode::Regular {
            worker_urls: vec!["grpc://consumer:9000".into()],
        };
        let err = ConfigValidator::validate(&config).unwrap_err();
        assert!(err.to_string().contains("service discovery"), "{err}");

        config.mode = RoutingMode::Regular {
            worker_urls: vec![],
        };
        config.epd = Some(EpdConfig {
            encoder_urls: vec!["http://encoder:8000".into()],
            consumer_zmq_addrs: Default::default(),
        });
        ConfigValidator::validate(&config).unwrap();

        config.epd = Some(grpc_epd);
        config.discovery = None;
        ConfigValidator::validate(&config).unwrap();
    }

    #[test]
    fn test_validate_cache_aware_thresholds() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                ],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 1.5, // Invalid: > 1.0
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn igw_validates_both_stage_overrides() {
        let invalid = PolicyConfig::CacheAware {
            cache_threshold: 2.0,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 120,
            max_tree_size: 1_000_000,
        };
        for (prefill_policy, decode_policy) in
            [(Some(invalid.clone()), None), (None, Some(invalid))]
        {
            let config = RouterConfig {
                enable_igw: true,
                prefill_policy,
                decode_policy,
                ..RouterConfig::default()
            };
            let error = ConfigValidator::validate(&config).unwrap_err().to_string();
            assert!(error.contains("cache_threshold"), "{error}");
        }
    }

    #[test]
    fn test_validate_cache_aware_balance_rel_threshold_bounds() {
        let make_config = |balance_rel_threshold| {
            RouterConfig::new(
                RoutingMode::Regular {
                    worker_urls: vec!["http://worker1:8000".to_string()],
                },
                PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 32,
                    balance_rel_threshold,
                    eviction_interval_secs: 60,
                    max_tree_size: 1000,
                },
            )
        };

        assert!(ConfigValidator::validate(&make_config(1.0)).is_ok());

        let result = ConfigValidator::validate(&make_config(f32::NAN));
        assert!(matches!(
            result,
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "balance_rel_threshold"
        ));
    }

    #[test]
    fn test_validate_cache_aware_single_worker() {
        // Cache-aware with single worker should be allowed (even if not optimal)
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker1:8000".to_string()],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_pd_mode() {
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), Some(8081))],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn ttl_subknobs_alone_do_not_enable_the_warm_executor() {
        let mode = || RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        for pd in [
            serde_json::json!({"feedback": true}),
            serde_json::json!({"ttl_online": true}),
        ] {
            let mut config = RouterConfig::new(mode(), PolicyConfig::RoundRobin);
            config.program_scheduling = Some(
                serde_json::from_value(serde_json::json!({
                    "token_capacity_per_dp_rank": 100000,
                    "enable_batch_gain_admission": false,
                    "pd": pd
                }))
                .unwrap(),
            );
            assert!(
                ConfigValidator::validate(&config).is_err(),
                "accepted a TTL sub-knob without automatic_ttl: {pd}"
            );
        }
        // A master switch keeps the sub-knob valid.
        let mut config = RouterConfig::new(mode(), PolicyConfig::RoundRobin);
        config.program_scheduling = Some(
            serde_json::from_value(serde_json::json!({
                "token_capacity_per_dp_rank": 100000,
                "enable_batch_gain_admission": false,
                "pd": {"warm_remote": true, "feedback": true}
            }))
            .unwrap(),
        );
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_roundrobin_with_pd_mode() {
        // RoundRobin with PD mode is now supported
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::RoundRobin,
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_cache_aware_with_pd_mode() {
        // CacheAware with PD mode is now supported
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_power_of_two_with_regular_mode() {
        // PowerOfTwo with Regular mode is now supported
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                ],
            },
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            },
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_pd_mode_with_separate_policies() {
        // Test PD mode with different policies for prefill and decode
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![
                    ("http://prefill1:8000".to_string(), None),
                    ("http://prefill2:8000".to_string(), None),
                ],
                decode_urls: vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
                prefill_policy: Some(PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 32,
                    balance_rel_threshold: 1.1,
                    eviction_interval_secs: 60,
                    max_tree_size: 1000,
                }),
                decode_policy: Some(PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 60,
                }),
                discovery_address: None,
            },
            PolicyConfig::Random, // Main policy as fallback
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_accepts_kv_aware_for_disaggregated_pd_mode() {
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
                peer_fetch: None,
            },
        );

        ConfigValidator::validate(&config).unwrap();
    }

    #[test]
    fn test_validate_pd_mode_power_of_two_insufficient_workers() {
        // Test that power-of-two policy requires at least 2 workers
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill1:8000".to_string(), None)], // Only 1 prefill
                decode_urls: vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
                prefill_policy: Some(PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 60,
                }), // Requires 2+ workers
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::Random,
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(e.to_string().contains("prefill requires at least 2"));
        }
    }

    #[test]
    fn test_validate_retry_backoff_multiplier_bounds() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );

        config.retry.backoff_multiplier = 1.0;
        assert!(ConfigValidator::validate(&config).is_ok());

        config.retry.backoff_multiplier = f32::NAN;
        let result = ConfigValidator::validate(&config);
        assert!(matches!(
            result,
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "retry.backoff_multiplier"
        ));
    }

    #[test]
    fn test_moriio_requires_service_discovery() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );
        config.kv_connector = KvConnector::MoriIO;
        config.discovery = None;

        let result = ConfigValidator::validate(&config);
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(e
                .to_string()
                .contains("MoRI-IO KV connector requires service discovery"));
        }
    }

    #[test]
    fn test_moriio_with_service_discovery_is_valid() {
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: Some("0.0.0.0:36367".to_string()),
            },
            PolicyConfig::Random,
        );
        config.kv_connector = KvConnector::MoriIO;

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn program_pd_placement_requires_static_workers() {
        let mut k8s = pd_config_with_static_kv_sources();
        k8s.pd_kv_event_sources.clear();
        let mut zmq = k8s.clone();
        zmq.mode = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: Some("127.0.0.1:36367".into()),
        };
        k8s.discovery = Some(DiscoveryConfig {
            enabled: true,
            prefill_selector: [("role".into(), "prefill".into())].into(),
            ..Default::default()
        });
        for mut dynamic in [zmq, k8s] {
            let base: ProgramSchedulingConfig = serde_json::from_value(serde_json::json!({
                "token_capacity_per_dp_rank": 4096,
                "enable_batch_gain_admission": false
            }))
            .unwrap();
            dynamic.program_scheduling = Some(base.clone());
            ConfigValidator::validate(&dynamic).unwrap();
            let mut reserve = base.clone();
            reserve.pd.reserve_prefill_work = true;
            let mut weight = base.clone();
            weight.pd.prefill_recompute_weight = 8;
            let mut limit = base.clone();
            limit.pd.max_decode_requests_per_target = 48;
            let mut kv = base;
            kv.capacity_first_binding = true;
            kv.binding_strategy = ProgramBindingStrategy::KvAware;
            for program in [reserve, weight, limit, kv] {
                dynamic.program_scheduling = Some(program);
                let error = ConfigValidator::validate(&dynamic).unwrap_err();
                assert!(error.to_string().contains("require static P/D"), "{error}");
            }
        }
    }

    #[test]
    fn test_grpc_pd_workers_reject_service_discovery() {
        let pd_mode = |discovery_address: Option<String>| RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("grpc://prefill:50051".to_string(), None)],
            decode_urls: vec!["grpc://decode:50052".to_string()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address,
        };

        let zmq = RouterConfig::new(
            pd_mode(Some("0.0.0.0:36367".to_string())),
            PolicyConfig::Random,
        );
        let mut k8s = RouterConfig::new(pd_mode(None), PolicyConfig::Random);
        k8s.discovery = Some(DiscoveryConfig {
            enabled: true,
            prefill_selector: vec![("role".to_string(), "prefill".to_string())]
                .into_iter()
                .collect(),
            ..Default::default()
        });
        for config in [zmq, k8s] {
            let err = ConfigValidator::validate(&config).unwrap_err();
            assert!(err.to_string().contains("service discovery"), "{err}");
        }

        let static_only = RouterConfig::new(pd_mode(None), PolicyConfig::Random);
        assert!(ConfigValidator::validate(&static_only).is_ok());
    }

    #[test]
    fn kv_program_binding_requires_a_compatible_placement_index() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpc://worker:50051".into()],
            },
            PolicyConfig::RoundRobin,
        );
        config.program_scheduling = Some(
            serde_json::from_value(serde_json::json!({
                "capacity_first_binding": true, "binding_strategy": "kv_aware"
            }))
            .unwrap(),
        );
        assert_invalid_program(&config, "kv_aware Program binding");
        config.policy = pd_config_with_static_kv_sources().policy;
        ConfigValidator::validate(&config).unwrap();
        let mut http = config.clone();
        http.mode = RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".into()],
        };
        assert_invalid_program(&http, "gRPC workers");

        // K8s registers HTTP endpoints even if the initial pool is empty.
        http.mode = RoutingMode::Regular {
            worker_urls: vec![],
        };
        http.discovery = Some(DiscoveryConfig {
            enabled: true,
            selector: [("role".into(), "regular".into())].into(),
            ..Default::default()
        });
        assert_invalid_program(&http, "gRPC workers");

        config.enable_igw = true;
        assert_invalid_program(&config, "require static P/D");
        config.program_scheduling = Some(ProgramSchedulingConfig::default());
        ConfigValidator::validate(&config).unwrap();
    }

    fn grpc_program_config() -> RouterConfig {
        let mut config = pd_config_with_static_kv_sources();
        config.pd_kv_event_sources.clear();
        config.mode = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![("grpc://p:50051".into(), None)],
            decode_urls: vec!["grpc://d:50052".into()],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        config.program_scheduling = Some(serde_json::from_value(serde_json::json!({
            "token_capacity_per_dp_rank": 100000,
            "enable_batch_gain_admission": false,
            "capacity_first_binding": true, "binding_strategy": "kv_aware",
            "metrics_base_urls": {"grpc://p:50051": "http://p:8000", "grpc://d:50052": "http://d:8000"}
        })).unwrap());
        config
    }

    #[test]
    fn grpc_program_requires_kv_placement_for_both_stages() {
        let mut config = grpc_program_config();
        ConfigValidator::validate(&config).unwrap();
        for (p, d) in [
            (Some(PolicyConfig::RoundRobin), None),
            (None, Some(PolicyConfig::Random)),
        ] {
            let mut invalid = config.clone();
            let RoutingMode::VllmPrefillDecode {
                prefill_policy,
                decode_policy,
                ..
            } = &mut invalid.mode
            else {
                unreachable!()
            };
            *prefill_policy = p;
            *decode_policy = d;
            assert_invalid_program(&invalid, "kv_aware");
        }
        let program = config.program_scheduling.as_mut().unwrap();
        program.binding_strategy = ProgramBindingStrategy::ConsistentHash;
        program.capacity_first_binding = false;
        assert_invalid_program(&config, "capacity_first_binding");
        config.mode = pd_config_with_static_kv_sources().mode;
        ConfigValidator::validate(&config).unwrap();
        config
            .program_scheduling
            .as_mut()
            .unwrap()
            .pd
            .reserve_prefill_work = true;
        assert_invalid_program(&config, "gRPC P/D");
    }

    #[test]
    fn test_grpc_pd_program_scheduling_allows_local_kv_only() {
        let mut grpc = grpc_program_config();
        grpc.connection_mode = ConnectionMode::Grpc;
        ConfigValidator::validate(&grpc).unwrap();
        let mut invalid = grpc.clone();
        invalid.kv_connector = KvConnector::Mooncake;
        assert_invalid_program(&invalid, "NIXL pull");
        for (url, reason) in [
            (None, "metrics_base_urls"),
            (Some("grpc://d:50052"), "HTTP(S)"),
        ] {
            let mut invalid = grpc.clone();
            let urls = &mut invalid
                .program_scheduling
                .as_mut()
                .unwrap()
                .metrics_base_urls;
            urls.remove("grpc://d:50052");
            if let Some(url) = url {
                urls.insert("grpc://d:50052".into(), url.into());
            }
            assert_invalid_program(&invalid, reason);
        }
        grpc.program_scheduling.as_mut().unwrap().pd.warm_remote = true;
        assert_invalid_program(&grpc, "require HTTP");
    }

    #[test]
    fn guarded_grpc_program_rejects_a_manual_decode_event_source() {
        let mut config = grpc_program_config();
        let source = pd_config_with_static_kv_sources()
            .pd_kv_event_sources
            .into_values()
            .next()
            .unwrap();
        config
            .pd_kv_event_sources
            .insert("grpc://d:50052".into(), source);
        ConfigValidator::validate(&config).unwrap();
        let program = config.program_scheduling.as_mut().unwrap();
        program.pd.guarded_local_prefill = true;
        assert_invalid_program(&config, "worker-discovered Decode KV sources");
        config.pd_kv_event_sources.clear();
        ConfigValidator::validate(&config).unwrap();
    }

    fn pd_config_with_static_kv_sources() -> RouterConfig {
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
                peer_fetch: None,
            },
        );
        config.pd_kv_event_sources.insert(
            "http://prefill:8000".to_string(),
            PdKvEventSources {
                endpoints: vec!["tcp://prefill:5557".to_string()],
                replay_endpoints: None,
                block_size: 16,
                model: None,
                hybrid: None,
            },
        );
        config
    }

    #[test]
    fn test_pd_kv_event_sources_valid() {
        assert!(ConfigValidator::validate(&pd_config_with_static_kv_sources()).is_ok());
    }

    #[test]
    fn hybrid_pd_checks_static_replay_independently_of_worker_pairs() {
        let mut config = pd_config_with_static_kv_sources();
        let source = config
            .pd_kv_event_sources
            .get_mut("http://prefill:8000")
            .unwrap();
        source.model = Some("model".into());
        source.replay_endpoints = Some(vec!["tcp://prefill:5558".into()]);
        source.hybrid = Some(serde_json::from_value(serde_json::json!({"schema_version":1,"ranks":[{
            "rank":0,"model":"model","weight_version":"v1","publisher_topic":"boot-1",
            "instance_topic":true,"hash_algorithm":"sha256_cbor","full_hashes":true,
            "root_hash":"4e1195df020de59e0d65a33a4279f1183e7ae4e5d980e309f8b55adff2e61c3e",
            "hash_block_size":16,"hash_lookahead_tokens":0,
            "speculative_tokens":0,"prefix_caching":true,"groups":[
                {"group_idx":0,"kind":"mamba","spec_type":"MambaSpec","block_size":16,
                 "prefix_cacheable":true,"prefix_replay_tokens":0,"mamba_cache_mode":"align"},
                {"group_idx":1,"kind":"full_attention","spec_type":"FullAttentionSpec","block_size":16,
                 "prefix_cacheable":true,"prefix_replay_tokens":0}
            ]
        }]})).unwrap());
        assert!(ConfigValidator::validate(&config).is_ok());
        config.pd_worker_pairs.insert(
            "http://prefill:8000".into(),
            vec!["http://decode:8000".into()],
        );
        assert!(ConfigValidator::validate(&config).is_ok());
        let mut bad_pair = config.clone();
        bad_pair
            .pd_worker_pairs
            .get_mut("http://prefill:8000")
            .unwrap()[0] = "http://unlisted:8000".into();
        assert!(ConfigValidator::validate(&bad_pair)
            .unwrap_err()
            .to_string()
            .contains("configured Decode base URLs"));
        let mut decode_layout = config.clone();
        let source = decode_layout
            .pd_kv_event_sources
            .remove("http://prefill:8000")
            .unwrap();
        decode_layout
            .pd_kv_event_sources
            .insert("http://decode:8000".into(), source);
        assert!(ConfigValidator::validate(&decode_layout).is_ok());
        if let RoutingMode::VllmPrefillDecode { decode_policy, .. } = &mut decode_layout.mode {
            *decode_policy = Some(PolicyConfig::RoundRobin);
        }
        assert!(ConfigValidator::validate(&decode_layout)
            .unwrap_err()
            .to_string()
            .contains("whose policy is not kv_aware"));
        for (case, expected) in [
            ("replay", "one replay endpoint per rank"),
            ("model", "model must not be empty"),
            ("rank", "rank 0: missing rank capability"),
            ("rank-model", "model does not match source model"),
            ("empty-replay", "invalid capability or source binding"),
            ("missing-topic", "invalid capability or source binding"),
            ("hash-root", "invalid root hash"),
            ("group-size", "invalid group layout"),
            ("duplicate-rank", "invalid capability or source binding"),
        ] {
            let mut invalid = config.clone();
            let source = invalid
                .pd_kv_event_sources
                .get_mut("http://prefill:8000")
                .unwrap();
            match case {
                "replay" => source.replay_endpoints = None,
                "model" => source.model = None,
                "rank" => source.hybrid.as_mut().unwrap().ranks[0].rank = 1,
                "rank-model" => source.hybrid.as_mut().unwrap().ranks[0].model = "other".into(),
                "empty-replay" => source.replay_endpoints = Some(vec![String::new()]),
                "missing-topic" => source.hybrid.as_mut().unwrap().ranks[0].publisher_topic = None,
                "hash-root" => {
                    source.hybrid.as_mut().unwrap().ranks[0].root_hash = Some("bad".into())
                }
                "group-size" => source.hybrid.as_mut().unwrap().ranks[0].groups[0].block_size = 17,
                "duplicate-rank" => {
                    source.endpoints.push("tcp://prefill:5559".into());
                    source
                        .replay_endpoints
                        .as_mut()
                        .unwrap()
                        .push("tcp://prefill:5560".into());
                    let ranks = &mut source.hybrid.as_mut().unwrap().ranks;
                    ranks.push(ranks[0].clone());
                }
                _ => unreachable!(),
            }
            let error = ConfigValidator::validate(&invalid).unwrap_err().to_string();
            assert!(error.contains(expected), "{case}: {error}");
        }
        let source = config
            .pd_kv_event_sources
            .get_mut("http://prefill:8000")
            .unwrap();
        source.endpoints.push("tcp://prefill:5559".into());
        source
            .replay_endpoints
            .as_mut()
            .unwrap()
            .push("tcp://prefill:5560".into());
        let ranks = &mut source.hybrid.as_mut().unwrap().ranks;
        let mut second = ranks[0].clone();
        second.rank = 1;
        second.publisher_topic = Some("boot-2".into());
        ranks.insert(0, second);
        assert!(ConfigValidator::validate(&config).is_ok());
        config.program_scheduling = Some(ProgramSchedulingConfig::default());
        assert!(ConfigValidator::validate(&config).is_err());
    }

    /// A rank-pinned prefill URL is keyed by its base URL at runtime.
    #[test]
    fn test_pd_kv_event_sources_accepts_rank_pinned_prefill_url() {
        let mut config = pd_config_with_static_kv_sources();
        if let RoutingMode::VllmPrefillDecode { prefill_urls, .. } = &mut config.mode {
            prefill_urls[0].0.push_str("@1");
        }
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_pd_kv_event_sources_rejects_unknown_prefill_url() {
        let mut config = pd_config_with_static_kv_sources();
        let sources = config
            .pd_kv_event_sources
            .remove("http://prefill:8000")
            .unwrap();
        config
            .pd_kv_event_sources
            .insert("http://other:8000".to_string(), sources);
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(
            err.contains("not a configured prefill or decode URL"),
            "{err}"
        );
    }

    #[test]
    fn test_pd_kv_event_sources_accept_a_decode_url() {
        // A Decode engine that publishes KV events is the only way the Router
        // can see which blocks a candidate already holds, so its URL must be
        // accepted on both a shared policy and a Decode-only one. Prefill and
        // Decode may differ: the stage whose policy is KV-aware is the stage
        // that subscribes.
        for decode_only_policy in [false, true] {
            let mut config = pd_config_with_static_kv_sources();
            if decode_only_policy {
                config.policy = PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 5,
                    balance_rel_threshold: 1.1,
                    eviction_interval_secs: 60,
                    max_tree_size: 4096,
                };
                if let RoutingMode::VllmPrefillDecode { decode_policy, .. } = &mut config.mode {
                    *decode_policy = Some(PolicyConfig::KvAware {
                        router_temperature: 0.0,
                        kv_penalty_host: 0.8,
                        kv_penalty_external: 0.6,
                        kv_penalty_disk: 0.3,
                        static_kv_event_sources: Default::default(),
                        peer_fetch: None,
                    });
                }
            }
            let sources = config
                .pd_kv_event_sources
                .remove("http://prefill:8000")
                .unwrap();
            config
                .pd_kv_event_sources
                .insert("http://decode:8000".to_string(), sources);
            assert!(
                ConfigValidator::validate(&config).is_ok(),
                "decode-keyed source rejected (decode_only_policy={decode_only_policy})"
            );
        }
    }

    #[test]
    fn test_pd_kv_event_sources_accepts_a_decode_owned_base_on_disjoint_ranks() {
        // Disjoint ranks share the base, and only Decode consumes the events.
        let base = "http://host:8000";
        let mut config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![(format!("{base}@0"), None)],
                decode_urls: vec![format!("{base}@1")],
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(PolicyConfig::KvAware {
                    router_temperature: 0.0,
                    kv_penalty_host: 0.8,
                    kv_penalty_external: 0.6,
                    kv_penalty_disk: 0.3,
                    static_kv_event_sources: Default::default(),
                    peer_fetch: None,
                }),
                discovery_address: None,
            },
            PolicyConfig::RoundRobin,
        );
        config.pd_kv_event_sources.insert(
            base.to_string(),
            PdKvEventSources {
                endpoints: vec!["tcp://host:5557".to_string()],
                replay_endpoints: None,
                block_size: 16,
                model: Some("m".to_string()),
                hybrid: None,
            },
        );
        ConfigValidator::validate(&config).unwrap();
    }
    #[test]
    fn test_pd_kv_event_sources_rejects_a_source_whose_stage_is_not_kv_aware() {
        // A Decode-keyed source with a count-based Decode policy would never be
        // subscribed, which is the silent drop this guard exists to stop.
        let mut config = pd_config_with_static_kv_sources();
        let sources = config
            .pd_kv_event_sources
            .remove("http://prefill:8000")
            .unwrap();
        config
            .pd_kv_event_sources
            .insert("http://decode:8000".to_string(), sources);
        if let RoutingMode::VllmPrefillDecode { decode_policy, .. } = &mut config.mode {
            *decode_policy = Some(PolicyConfig::RoundRobin);
        }
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(err.contains("policy is not kv_aware"), "{err}");

        // A Prefill-keyed source with a count-based Prefill policy is the same
        // mistake on the other side.
        let mut config = pd_config_with_static_kv_sources();
        if let RoutingMode::VllmPrefillDecode { prefill_policy, .. } = &mut config.mode {
            *prefill_policy = Some(PolicyConfig::RoundRobin);
        }
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(err.contains("policy is not kv_aware"), "{err}");
    }

    #[test]
    fn test_pd_kv_event_sources_rejects_bad_endpoints() {
        for (endpoints, block_size, message) in [
            (
                vec!["http://prefill:5557".to_string()],
                16,
                "without credentials or paths",
            ),
            (vec!["tcp://*:5557".into()], 16, "cannot be a wildcard"),
            (
                vec!["tcp://0.0.0.0:5557".into()],
                16,
                "cannot be unspecified",
            ),
            (vec!["tcp://[::]:5557".into()], 16, "cannot be unspecified"),
            (
                vec!["tcp://prefill:0".into()],
                16,
                "without credentials or paths",
            ),
            (
                vec!["tcp://prefill".into()],
                16,
                "without credentials or paths",
            ),
            (
                vec!["tcp://prefill:5557/x".into()],
                16,
                "without credentials or paths",
            ),
            (
                vec!["tcp://prefill:5557?rank=1".into()],
                16,
                "without credentials or paths",
            ),
            (
                vec!["tcp://prefill:5557#rank".into()],
                16,
                "without credentials or paths",
            ),
            (
                vec!["tcp://user:pass@prefill:5557".into()],
                16,
                "without credentials or paths",
            ),
            (vec!["ipc://".into()], 16, "requires a non-empty path"),
            (vec![], 16, "no endpoints"),
            (vec!["tcp://prefill:5557".to_string()], 0, "block_size"),
        ] {
            let mut config = pd_config_with_static_kv_sources();
            let sources = config
                .pd_kv_event_sources
                .get_mut("http://prefill:8000")
                .unwrap();
            sources.endpoints = endpoints;
            sources.block_size = block_size;
            let err = ConfigValidator::validate(&config).unwrap_err().to_string();
            assert!(err.contains(message), "{err}");
        }
    }

    #[test]
    fn test_pd_kv_event_sources_validates_replay_and_accepts_ipc_and_ipv6() {
        let mut config = pd_config_with_static_kv_sources();
        let source = config
            .pd_kv_event_sources
            .get_mut("http://prefill:8000")
            .unwrap();
        source.endpoints = vec!["ipc:///tmp/prefill-kv-events".into()];
        source.replay_endpoints = Some(vec!["tcp://[::1]:5558".into()]);
        assert!(ConfigValidator::validate(&config).is_ok());
        config
            .pd_kv_event_sources
            .get_mut("http://prefill:8000")
            .unwrap()
            .replay_endpoints = Some(vec!["tcp://[::]:5558".into()]);
        assert!(ConfigValidator::validate(&config).is_err());
        config
            .pd_kv_event_sources
            .get_mut("http://prefill:8000")
            .unwrap()
            .replay_endpoints = Some(vec!["tcp://prefill:5558/x".into()]);
        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn test_pd_kv_event_sources_requires_pd_mode_and_kv_aware_policy() {
        let mut config = pd_config_with_static_kv_sources();
        config.mode = RoutingMode::Regular {
            worker_urls: vec!["http://prefill:8000".to_string()],
        };
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(err.contains("requires vllm_prefill_decode mode"), "{err}");

        let mut config = pd_config_with_static_kv_sources();
        config.policy = PolicyConfig::RoundRobin;
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(err.contains("policy is not kv_aware"), "{err}");

        let mut config = pd_config_with_static_kv_sources();
        config.policy = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 5,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 60,
            max_tree_size: 4096,
        };
        let err = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(err.contains("policy is not kv_aware"), "{err}");
    }

    fn peer_fetch_config(block: PeerFetchConfig) -> RouterConfig {
        RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://a:8000".to_string()],
            },
            PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
                peer_fetch: Some(Box::new(block)),
            },
        )
    }

    fn bad_capability(
    ) -> std::collections::HashMap<String, crate::config::types::StaticTransferCapability> {
        std::collections::HashMap::from([(
            "http://a:8000".to_string(),
            crate::config::types::StaticTransferCapability {
                can_export: true,
                can_import: true,
                connector: " ".to_string(),
                connector_version: "1".to_string(),
                layout_fingerprint: "fp".to_string(),
                side_channel_host: None,
            },
        )])
    }

    #[test]
    fn test_validate_peer_fetch() {
        let block = |mode| PeerFetchConfig {
            mode,
            ..Default::default()
        };
        for mode in [PeerFetchMode::Off, PeerFetchMode::Shadow] {
            ConfigValidator::validate(&peer_fetch_config(block(mode))).unwrap();
        }

        // Active mode is accepted, with a positive per-source cap.
        ConfigValidator::validate(&peer_fetch_config(block(PeerFetchMode::Active))).unwrap();

        // Dropping the capability check is a shadow-only measurement option.
        let ignoring = |mode| PeerFetchConfig {
            ignore_capability: true,
            ..block(mode)
        };
        ConfigValidator::validate(&peer_fetch_config(ignoring(PeerFetchMode::Shadow))).unwrap();
        let error = ConfigValidator::validate(&peer_fetch_config(ignoring(PeerFetchMode::Active)))
            .unwrap_err();
        assert!(error.to_string().contains("ignore_capability"));
        let mut bad = block(PeerFetchMode::Active);
        bad.max_inflight_per_source = 0;
        let error = ConfigValidator::validate(&peer_fetch_config(bad)).unwrap_err();
        assert!(
            error.to_string().contains("max_inflight_per_source"),
            "{error}"
        );

        for margin in [0.0, 1.5, f64::NAN] {
            let mut bad = block(PeerFetchMode::Shadow);
            bad.margin = margin;
            assert!(ConfigValidator::validate(&peer_fetch_config(bad)).is_err());
        }
        let mut bad = block(PeerFetchMode::Shadow);
        bad.transfer_us_per_token = -1.0;
        assert!(ConfigValidator::validate(&peer_fetch_config(bad)).is_err());

        let mut bad = block(PeerFetchMode::Shadow);
        bad.capabilities = bad_capability();
        let error = ConfigValidator::validate(&peer_fetch_config(bad.clone())).unwrap_err();
        assert!(error.to_string().contains("http://a:8000"), "{error}");
        // The same table is ignored when the planner is off.
        bad.mode = PeerFetchMode::Off;
        ConfigValidator::validate(&peer_fetch_config(bad)).unwrap();
    }

    #[test]
    fn test_peer_fetch_planning_is_rejected_in_pd_mode() {
        let kv_aware = |mode| PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
            peer_fetch: Some(Box::new(PeerFetchConfig {
                mode,
                ..Default::default()
            })),
        };
        let pd = |prefill_policy, decode_policy, main| {
            RouterConfig::new(
                RoutingMode::VllmPrefillDecode {
                    prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                    decode_urls: vec!["http://decode:8000".to_string()],
                    prefill_policy,
                    decode_policy,
                    discovery_address: None,
                },
                main,
            )
        };
        let shadow = || kv_aware(PeerFetchMode::Shadow);
        for config in [
            pd(None, None, shadow()),
            pd(Some(shadow()), None, PolicyConfig::RoundRobin),
            pd(None, Some(shadow()), PolicyConfig::RoundRobin),
        ] {
            let error = ConfigValidator::validate(&config).unwrap_err();
            assert!(
                error.to_string().contains("not supported with PD"),
                "{error}"
            );
        }
        // Off stays accepted, and regular mode still accepts shadow.
        ConfigValidator::validate(&pd(None, None, kv_aware(PeerFetchMode::Off))).unwrap();
        ConfigValidator::validate(&peer_fetch_config(PeerFetchConfig {
            mode: PeerFetchMode::Shadow,
            ..Default::default()
        }))
        .unwrap();
    }

    #[test]
    fn test_peer_fetch_active_rejects_grpc_workers() {
        let active = || PeerFetchConfig {
            mode: PeerFetchMode::Active,
            ..Default::default()
        };
        let mut config = peer_fetch_config(active());
        config.mode = RoutingMode::Regular {
            worker_urls: vec!["grpc://a:50051".to_string(), "grpc://b:50051".to_string()],
        };
        let error = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(error.contains("needs HTTP workers"), "{error}");

        let mut config = peer_fetch_config(active());
        config.connection_mode = ConnectionMode::Grpc;
        let error = ConfigValidator::validate(&config).unwrap_err().to_string();
        assert!(error.contains("needs HTTP workers"), "{error}");

        // Shadow with gRPC workers and active with HTTP workers stay accepted.
        let mut shadow = peer_fetch_config(PeerFetchConfig {
            mode: PeerFetchMode::Shadow,
            ..Default::default()
        });
        shadow.mode = RoutingMode::Regular {
            worker_urls: vec!["grpc://b:50051".to_string()],
        };
        ConfigValidator::validate(&shadow).unwrap();
        ConfigValidator::validate(&peer_fetch_config(active())).unwrap();
    }
}
