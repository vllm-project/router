//! Stable configuration shared at router construction.
//! Runtime state is allocated separately by the admission ledger and policy.
use super::{
    ProgramBindingStrategy, ProgramSchedulingEnableKey, ProgressTtlConfig, TokenCountMode,
};
use crate::config::types::PredictionProfileConfig;
use std::collections::BTreeMap;
use std::time::Duration;

/// Ordinary paused-Program resume order within each priority tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramResumeOrder {
    /// Resume the Program whose retained request entered the RequestPool first.
    Fcfs,
    /// Prefer the Program that most recently completed a request.
    #[default]
    Mru,
    /// Let DP decide admission directly from waiting Programs and capacity.
    #[serde(rename = "dp_admission_tao")]
    DpAdmissionTAO,
}

/// Complete opt-in Program scheduler configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramSchedulerConfig {
    /// PD enforces serial turns and immediate capacity even after force timeout.
    pub pd_mode: bool,
    pub pd_explicit_ttl: bool,
    pub pd_progress_ttl: bool,
    /// PD treats native occupancy and Program reservations as overlapping KV.
    pub pd_exclusive_capacity_accounting: bool,
    /// Configured P prefill permits; also the tightened cap under P KV pressure.
    pub pd_prefill_permits: usize,
    /// P KV-usage watermark above which the Program-count cap tightens.
    pub pd_prefill_kv_high: f64,
    /// P KV-cache sampling window used for guard freshness.
    pub pd_prefill_kv_window: Duration,
    /// Metadata source that opts an individual request into Program scheduling.
    pub enable_key: ProgramSchedulingEnableKey,
    /// Preserve Program identity and binding but bypass Router admission.
    pub binding_only: bool,
    /// Defer new home bindings until a target passes the full admission gate.
    pub capacity_first_binding: bool,
    /// Permit paused reasoning Programs to resume on another target.
    pub global_queue: bool,
    /// Ordinary resume order after force-resume, priority, and one-shot yield.
    pub resume_order: ProgramResumeOrder,
    pub dynamic_token_capacity: bool,
    pub dp_capacity_quantum: usize,
    pub dp_state_budget: Option<usize>,
    pub resume_solver_strategy: crate::config::ResumeSolverStrategy,
    pub tao_non_double_counting_accounting: bool,
    /// Required destination-over-source headroom in complete Program contexts.
    pub cross_rank_headroom_ratio: f64,
    /// Initial Program generation binding policy.
    pub binding_strategy: ProgramBindingStrategy,
    /// Consistent-hash virtual nodes used only by Program binding.
    pub hash_virtual_nodes: u32,
    /// Coarse Program-count guard when explicit token capacity is unavailable.
    pub max_active_programs_per_target: usize,
    /// Input-token fact source used for admission, growth, and TTL cost.
    pub token_count_mode: TokenCountMode,
    /// Model pools allowed to apply prepared exact counts. Empty means all.
    pub token_count_model_pools: Vec<String>,
    /// Matching settlements required before a fingerprint is applied exactly.
    pub token_count_verification_settlements: usize,
    /// Text endpoints allowed to apply Router-tokenized exact counts.
    pub exact_text_endpoints: Vec<String>,
    /// HTTP metrics endpoint override keyed by Program target base URL.
    pub metrics_base_urls: BTreeMap<String, String>,
    /// Backend observation and periodic scheduling interval.
    pub metrics_interval: Duration,
    /// Block admission at or above this native waiting-request count.
    pub admission_waiting_request_threshold: usize,
    /// Maximum Router RequestPool residence time.
    pub queue_timeout: Duration,
    /// Static cold-start upper bound for forced resume.
    pub force_resume_timeout: Duration,
    /// Retain an idle paused Program generation for this duration.
    pub paused_retention_ttl: Duration,
    /// Cold-start reusable-prefix observation lifetime.
    pub shared_prefix_freshness_warmup: Duration,
    /// Estimated whole-KV-pool turnovers before refreshing shared prefix.
    pub shared_prefix_freshness_kv_turnovers: f64,
    /// Rank-local Progress-TTL formulas and calibration.
    pub progress_ttl: ProgressTtlConfig,
    /// Optional offline-seeded shadow predictors.
    pub prediction_profile: PredictionProfileConfig,
}

impl Default for ProgramSchedulerConfig {
    fn default() -> Self {
        Self {
            pd_mode: false,
            pd_explicit_ttl: false,
            pd_progress_ttl: false,
            pd_exclusive_capacity_accounting: true,
            pd_prefill_permits: 1,
            pd_prefill_kv_high: 0.85,
            pd_prefill_kv_window: Duration::from_secs(10),
            enable_key: ProgramSchedulingEnableKey::default(),
            binding_only: false,
            capacity_first_binding: false,
            global_queue: false,
            resume_order: ProgramResumeOrder::default(),
            dynamic_token_capacity: false,
            dp_capacity_quantum: 512,
            dp_state_budget: crate::config::types::default_dp_state_budget(),
            resume_solver_strategy: crate::config::ResumeSolverStrategy::Dp,
            tao_non_double_counting_accounting: false,
            cross_rank_headroom_ratio: 1.2,
            binding_strategy: ProgramBindingStrategy::ConsistentHash,
            hash_virtual_nodes: 160,
            max_active_programs_per_target: 64,
            token_count_mode: TokenCountMode::default(),
            token_count_model_pools: Vec::new(),
            token_count_verification_settlements: 1,
            exact_text_endpoints: Vec::new(),
            metrics_base_urls: BTreeMap::new(),
            metrics_interval: Duration::from_secs(1),
            admission_waiting_request_threshold: 1,
            queue_timeout: Duration::from_secs(600),
            force_resume_timeout: Duration::from_secs(300),
            paused_retention_ttl: Duration::from_secs(1800),
            shared_prefix_freshness_warmup: Duration::from_secs(100),
            shared_prefix_freshness_kv_turnovers: 2.0,
            progress_ttl: ProgressTtlConfig::default(),
            prediction_profile: PredictionProfileConfig::default(),
        }
    }
}

/// Resolve an optional admission bound: zero means "auto".
///
/// Two Programs per configured P prefill permit covers the short tool gaps
/// between turns; the permit count is the configured proxy for the per-target
/// decode slot count. The clamp keeps pathological configurations bounded.
pub(crate) fn resolve_auto_limit(configured: usize, prefill_permits: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    prefill_permits.saturating_mul(2).clamp(4, 64)
}

impl From<&crate::config::types::ProgramSchedulingConfig> for ProgramSchedulerConfig {
    fn from(config: &crate::config::types::ProgramSchedulingConfig) -> Self {
        Self::from_program_config(config, false)
    }
}

impl ProgramSchedulerConfig {
    /// Build the scheduler config for one routing mode. PD mode comes from the
    /// active `--vllm-pd-disaggregation` route, not from a second config flag.
    pub fn from_program_config(
        config: &crate::config::types::ProgramSchedulingConfig,
        pd_mode: bool,
    ) -> Self {
        // Auto sizing is a PD-mode concept. A regular-mode config that omitted
        // the fields deserializes the zero defaults; keep the historical
        // 64-Program cap and 1-request overload gate for those deployments.
        let permits = config.pd.max_prefill_requests_per_target;
        let max_active_programs_per_target = if config.max_active_programs_per_target > 0 {
            config.max_active_programs_per_target
        } else if pd_mode {
            resolve_auto_limit(0, permits)
        } else {
            64
        };
        let admission_waiting_request_threshold = if config.admission_waiting_request_threshold > 0
        {
            config.admission_waiting_request_threshold
        } else if pd_mode {
            resolve_auto_limit(0, permits)
        } else {
            1
        };
        Self {
            pd_mode,
            pd_explicit_ttl: config.pd.explicit_ttl,
            pd_progress_ttl: config.pd.progress_ttl,
            pd_exclusive_capacity_accounting: config.pd.exclusive_capacity_accounting,
            pd_prefill_permits: config.pd.max_prefill_requests_per_target.max(1),
            pd_prefill_kv_high: config.pd.prefill_kv_high_watermark,
            pd_prefill_kv_window: Duration::from_secs_f64(config.pd.prefill_kv_window_seconds),
            enable_key: config.enable_key,
            binding_only: config.binding_only,
            capacity_first_binding: config.capacity_first_binding,
            global_queue: config.global_queue,
            resume_order: config.resume_order,
            dynamic_token_capacity: config.dynamic_token_capacity,
            dp_capacity_quantum: config.dp_capacity_quantum,
            dp_state_budget: config.dp_state_budget,
            resume_solver_strategy: config.resume_solver_strategy,
            tao_non_double_counting_accounting: config.tao_non_double_counting_accounting,
            cross_rank_headroom_ratio: config.cross_rank_headroom_ratio,
            binding_strategy: config.binding_strategy,
            hash_virtual_nodes: config.hash_virtual_nodes,
            max_active_programs_per_target,
            token_count_mode: config.token_count_mode,
            token_count_model_pools: config.token_count_model_pools.clone(),
            token_count_verification_settlements: config.token_count_verification_settlements,
            exact_text_endpoints: config.exact_text_endpoints.clone(),
            metrics_base_urls: config.metrics_base_urls.clone(),
            metrics_interval: Duration::from_secs_f64(config.metrics_interval_seconds),
            admission_waiting_request_threshold,
            queue_timeout: Duration::from_secs_f64(config.queue_timeout_seconds),
            force_resume_timeout: Duration::from_secs_f64(config.force_resume_timeout_seconds),
            paused_retention_ttl: Duration::from_secs_f64(config.paused_retention_ttl_seconds),
            shared_prefix_freshness_warmup: Duration::from_secs_f64(
                config.shared_prefix_freshness_warmup_seconds,
            ),
            shared_prefix_freshness_kv_turnovers: config.shared_prefix_freshness_kv_turnovers,
            progress_ttl: ProgressTtlConfig {
                token_capacity: config.token_capacity_per_dp_rank,
                decode_buffer_tokens: config.decode_buffer_tokens,
                max_acting_ttl: Duration::from_secs_f64(config.max_acting_ttl_seconds),
                high_watermark_ratio: config.high_watermark_ratio,
                low_watermark_ratio: config.low_watermark_ratio,
                capacity_repair_policy: config.capacity_repair_policy,
                max_segment_rounds: config.max_segment_rounds,
                stats_window_size: config.stats_window_size,
                enable_batch_gain_admission: config.enable_batch_gain_admission,
                prefill: config.prefill_cost_model,
                decode: config.decode_throughput_model,
            },
            prediction_profile: config.prediction_profile.clone(),
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::{DecodeThroughputModel, PrefillCostModel};

    #[test]
    fn defaults_match_the_current_router_scheduler() {
        let config = ProgramSchedulerConfig::default();
        assert!(!config.binding_only);
        assert!(!config.global_queue);
        assert_eq!(config.resume_order, ProgramResumeOrder::Mru);
        assert_eq!(config.cross_rank_headroom_ratio, 1.2);
        assert_eq!(config.progress_ttl.stats_window_size, 100);
        assert_eq!(config.progress_ttl.max_acting_ttl, Duration::from_secs(10));
        assert_eq!(config.progress_ttl.max_segment_rounds, 14);
        assert_eq!(config.progress_ttl.prefill, PrefillCostModel::default());
        assert_eq!(config.progress_ttl.decode, DecodeThroughputModel::default());
    }

    #[test]
    fn auto_admission_limits_follow_the_prefill_permits() {
        assert_eq!(resolve_auto_limit(0, 4), 8);
        assert_eq!(resolve_auto_limit(0, 1), 4);
        assert_eq!(resolve_auto_limit(0, 64), 64);
        assert_eq!(resolve_auto_limit(0, usize::MAX), 64);
        assert_eq!(resolve_auto_limit(3, 4), 3);
        assert_eq!(resolve_auto_limit(96, 4), 96);

        let parsed: crate::config::types::ProgramSchedulingConfig =
            serde_json::from_str(r#"{"pd":{"max_prefill_requests_per_target":4}}"#).unwrap();
        let runtime = ProgramSchedulerConfig::from_program_config(&parsed, true);
        assert_eq!(runtime.max_active_programs_per_target, 8);
        assert_eq!(runtime.admission_waiting_request_threshold, 8);
        assert!(runtime.pd_exclusive_capacity_accounting);
        assert_eq!(runtime.pd_prefill_permits, 4);
        assert_eq!(runtime.pd_prefill_kv_high, 0.85);

        // Regular deployments deserialize the zero defaults but must keep the
        // historical admission pool and overload gate.
        let regular: crate::config::types::ProgramSchedulingConfig =
            serde_json::from_str("{}").unwrap();
        let runtime = ProgramSchedulerConfig::from(&regular);
        assert!(!runtime.pd_mode);
        assert_eq!(runtime.max_active_programs_per_target, 64);
        assert_eq!(runtime.admission_waiting_request_threshold, 1);
    }
}
