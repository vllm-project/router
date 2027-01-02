/// Policy Registry for managing model-to-policy mappings
///
/// This registry manages the dynamic assignment of load balancing policies to models.
/// When the first worker of a new model is added, it determines the policy for that model.
/// All subsequent workers of the same model use the established policy.
/// When the last worker of a model is removed, the policy mapping is cleaned up.
use super::{
    CacheAwareConfig, CacheAwarePolicy, ConsistentHashPolicy, CostParams, KvAffinityTable,
    KvAwarePolicy, LeastLoadPolicy, LoadBalancingPolicy, PowerOfTwoPolicy, RandomPolicy,
    RendezvousHashPolicy, RoundRobinPolicy, StickyLeastLoadedPolicy, TransferCredits,
};
use crate::config::types::PolicyConfig;
use crate::core::{worker::UNLABELED_WORKER_MODEL_ID, Worker, WorkerType};
use crate::session_affinity::{SessionAffinity, StagePins};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tracing::{debug, info, warn};

/// Registry for managing model-to-policy mappings
#[derive(Clone)]
pub struct PolicyRegistry {
    /// Model ID -> Policy instance mapping
    model_policies: Arc<RwLock<HashMap<String, Arc<dyn LoadBalancingPolicy>>>>,

    /// Model ID -> Worker count for cleanup tracking
    model_worker_counts: Arc<RwLock<HashMap<String, usize>>>,

    /// Default policy instance (cached)
    default_policy: Arc<dyn LoadBalancingPolicy>,

    /// Prefill policy for PD mode
    prefill_policy: Arc<RwLock<Option<Arc<dyn LoadBalancingPolicy>>>>,

    /// Decode policy for PD mode
    decode_policy: Arc<RwLock<Option<Arc<dyn LoadBalancingPolicy>>>>,

    /// Affinity table shared by every KV-aware policy this registry creates,
    /// bounding affinity state across models.
    kv_affinity_table: Arc<KvAffinityTable>,

    /// Hard session pin for stateless policies. Off until the CLI turns it on.
    session_affinity: Arc<SessionAffinity>,

    /// P/D stage pins. Off outside P/D.
    stage_pins: StagePins,
}

impl PolicyRegistry {
    /// Create a new PolicyRegistry with a default policy
    pub fn new(default_policy_config: PolicyConfig) -> Self {
        Self::new_with_affinity_ttl(default_policy_config, None)
    }

    /// Create a policy registry with an optional idle TTL for KV-aware affinity.
    pub fn new_with_affinity_ttl(
        default_policy_config: PolicyConfig,
        affinity_ttl: Option<Duration>,
    ) -> Self {
        let kv_affinity_table = Arc::new(KvAffinityTable::with_ttl(affinity_ttl));
        let default_policy =
            Self::create_policy_from_config(&default_policy_config, &kv_affinity_table);

        Self {
            model_policies: Arc::new(RwLock::new(HashMap::new())),
            model_worker_counts: Arc::new(RwLock::new(HashMap::new())),
            default_policy,
            prefill_policy: Arc::new(RwLock::new(None)),
            decode_policy: Arc::new(RwLock::new(None)),
            kv_affinity_table,
            session_affinity: Arc::new(SessionAffinity::off()),
            stage_pins: StagePins::off(),
        }
    }

    /// Turn on the hard session pin. Each request checks its own model's
    /// policy, so a `round_robin` model under a `kv_aware` default is pinned
    /// and the `kv_aware` models keep their own map.
    pub fn with_session_affinity(mut self, affinity: Arc<SessionAffinity>) -> Self {
        self.session_affinity = affinity;
        self
    }

    /// Set the P/D stage pins. Each stage asks for its own policy.
    pub fn with_stage_pins(mut self, pins: StagePins) -> Self {
        self.stage_pins = pins;
        self
    }

    pub fn session_affinity(&self) -> Arc<SessionAffinity> {
        Arc::clone(&self.session_affinity)
    }

    /// Borrowed form of [`Self::session_affinity`] for the request path.
    pub fn session_affinity_ref(&self) -> &SessionAffinity {
        &self.session_affinity
    }

    pub fn stage_pins(&self) -> &StagePins {
        &self.stage_pins
    }

    /// Called when a worker is added
    /// Returns the policy that should be used for this worker's model
    pub fn on_worker_added(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        // Increment worker count
        {
            let mut counts = self.model_worker_counts.write().unwrap();
            *counts.entry(model_id.to_string()).or_insert(0) += 1;
            debug!(
                "Worker added for model {}, count: {}",
                model_id,
                counts.get(model_id).unwrap()
            );
        }

        // Check if model already has a policy
        {
            let policies = self.model_policies.read().unwrap();
            if let Some(existing_policy) = policies.get(model_id) {
                debug!(
                    "Model {} already has policy: {}",
                    model_id,
                    existing_policy.name()
                );
                return Arc::clone(existing_policy);
            }
        }

        // New model - determine policy
        let policy = self.determine_policy_for_model(model_id, policy_hint);

        info!(
            "Assigning policy {} to new model {}",
            policy.name(),
            model_id
        );

        // Store policy for this model
        {
            let mut policies = self.model_policies.write().unwrap();
            policies.insert(model_id.to_string(), Arc::clone(&policy));
        }

        policy
    }

    /// Called when a worker is removed
    pub fn on_worker_removed(&self, model_id: &str) {
        let should_cleanup = {
            let mut counts = self.model_worker_counts.write().unwrap();
            if let Some(count) = counts.get_mut(model_id) {
                *count = count.saturating_sub(1);
                debug!("Worker removed for model {}, count: {}", model_id, *count);
                if *count == 0 {
                    counts.remove(model_id);
                    true
                } else {
                    false
                }
            } else {
                warn!(
                    "Attempted to remove worker for model {} with no registered workers",
                    model_id
                );
                false
            }
        };

        // Clean up policy if this was the last worker
        if should_cleanup {
            let mut policies = self.model_policies.write().unwrap();
            if let Some(policy) = policies.remove(model_id) {
                info!(
                    "Removed policy {} for model {} (last worker removed)",
                    policy.name(),
                    model_id
                );
                // Policy will be dropped here, cleaning up any resources
                drop(policy);
            }
        }
    }

    /// Get the policy for a model
    pub fn get_policy(&self, model_id: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        self.model_policies.read().unwrap().get(model_id).cloned()
    }

    /// Get the default policy
    pub fn get_default_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        Arc::clone(&self.default_policy)
    }

    /// The registry-owned KV affinity table. Its idle TTL carries the
    /// router-level session-affinity setting; policies created outside this
    /// registry must share this table or their affinity gate stays closed.
    pub fn kv_affinity_table(&self) -> Arc<KvAffinityTable> {
        Arc::clone(&self.kv_affinity_table)
    }

    /// Get policy for a model, or default if not found
    pub fn get_policy_or_default(&self, model_id: &str) -> Arc<dyn LoadBalancingPolicy> {
        self.get_policy(model_id)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Whether any routing policy that can select this worker reads its reported load.
    pub(crate) fn uses_worker_reported_load(&self, worker: &dyn Worker) -> bool {
        match worker.worker_type() {
            WorkerType::Regular => {
                // Requests without a routing model use the default even for workers
                // whose model has a different policy.
                if self.default_policy.name() == "power_of_two" {
                    return true;
                }
                let model_id = worker.model_id();
                let policies = self.model_policies.read().unwrap();
                if model_id == UNLABELED_WORKER_MODEL_ID {
                    policies
                        .values()
                        .any(|policy| policy.name() == "power_of_two")
                } else {
                    policies
                        .get(model_id)
                        .is_some_and(|policy| policy.name() == "power_of_two")
                }
            }
            WorkerType::Prefill { .. } => self.get_prefill_policy().name() == "power_of_two",
            WorkerType::Decode => self.get_decode_policy().name() == "power_of_two",
        }
    }

    /// Determine policy for a new model
    fn determine_policy_for_model(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        // 1. Check policy hint from worker
        if let Some(policy_type) = policy_hint {
            debug!("Using policy hint '{}' for model {}", policy_type, model_id);
            return self.create_policy_from_type(policy_type);
        }

        // 2. Use default policy
        debug!("Using default policy for model {}", model_id);
        self.default_policy_for_new_model()
    }

    /// Models share the default instance, except for round-robin. Its position
    /// belongs to one model's workers; sharing it makes interleaved models skip workers.
    fn default_policy_for_new_model(&self) -> Arc<dyn LoadBalancingPolicy> {
        if self.default_policy.as_any().is::<RoundRobinPolicy>() {
            return Arc::new(RoundRobinPolicy::new());
        }
        Arc::clone(&self.default_policy)
    }

    /// Create a policy from a type string
    fn create_policy_from_type(&self, policy_type: &str) -> Arc<dyn LoadBalancingPolicy> {
        match policy_type {
            "round_robin" => Arc::new(RoundRobinPolicy::new()),
            "random" => Arc::new(RandomPolicy::new()),
            "cache_aware" => Arc::new(CacheAwarePolicy::new()),
            "kv_aware" => Arc::new(
                KvAwarePolicy::default().with_shared_affinity(Arc::clone(&self.kv_affinity_table)),
            ),
            "power_of_two" => Arc::new(PowerOfTwoPolicy::new()),
            "consistent_hash" => Arc::new(ConsistentHashPolicy::new()),
            "sticky_least_loaded" => Arc::new(StickyLeastLoadedPolicy::new()),
            "least_load" => Arc::new(LeastLoadPolicy::new()),
            "rendezvous_hash" => Arc::new(RendezvousHashPolicy::new()),
            _ => {
                warn!("Unknown policy type '{}', using default", policy_type);
                self.default_policy_for_new_model()
            }
        }
    }

    /// Create a policy from a PolicyConfig
    fn create_policy_from_config(
        config: &PolicyConfig,
        kv_affinity_table: &Arc<KvAffinityTable>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        match config {
            PolicyConfig::RoundRobin => Arc::new(RoundRobinPolicy::new()),
            PolicyConfig::Random => Arc::new(RandomPolicy::new()),
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                let cache_config = CacheAwareConfig {
                    cache_threshold: *cache_threshold,
                    balance_abs_threshold: *balance_abs_threshold,
                    balance_rel_threshold: *balance_rel_threshold,
                    eviction_interval_secs: *eviction_interval_secs,
                    max_tree_size: *max_tree_size,
                };
                Arc::new(CacheAwarePolicy::with_config(cache_config))
            }
            PolicyConfig::KvAware {
                router_temperature,
                kv_penalty_host,
                kv_penalty_external,
                kv_penalty_disk,
                ..
            } => Arc::new(
                KvAwarePolicy::new(CostParams {
                    router_temperature: *router_temperature,
                    transfer_credits: TransferCredits {
                        device: 1.0,
                        host_pinned: *kv_penalty_host,
                        external: *kv_penalty_external,
                        disk: *kv_penalty_disk,
                    },
                    ..CostParams::default()
                })
                .with_shared_affinity(Arc::clone(kv_affinity_table)),
            ),
            PolicyConfig::PowerOfTwo { .. } => Arc::new(PowerOfTwoPolicy::new()),
            PolicyConfig::ConsistentHash { virtual_nodes } => {
                Arc::new(ConsistentHashPolicy::with_virtual_nodes(*virtual_nodes))
            }
            PolicyConfig::StickyLeastLoaded => Arc::new(StickyLeastLoadedPolicy::new()),
            PolicyConfig::LeastLoad => Arc::new(LeastLoadPolicy::new()),
            PolicyConfig::RendezvousHash => Arc::new(RendezvousHashPolicy::new()),
        }
    }

    /// Get current model->policy mappings (for debugging/monitoring)
    pub fn get_all_mappings(&self) -> HashMap<String, String> {
        let policies = self.model_policies.read().unwrap();
        policies
            .iter()
            .map(|(model, policy)| (model.clone(), policy.name().to_string()))
            .collect()
    }

    /// Get worker counts per model
    pub fn get_worker_counts(&self) -> HashMap<String, usize> {
        self.model_worker_counts.read().unwrap().clone()
    }

    /// Mark a session as finished across all registered policies.
    ///
    /// Session-aware policies (e.g. `sticky_least_loaded`) will release
    /// the replica capacity held by the session; all other policies ignore it.
    /// This fans out to the default policy, every per-model policy, and the
    /// prefill/decode policies (for PD mode), since we don't know which policy
    /// instance is tracking the session.
    pub fn finish_session(&self, session_id: &str) {
        self.session_affinity.finish_session(session_id);
        self.stage_pins.prefill.finish_session(session_id);
        self.stage_pins.decode.finish_session(session_id);
        self.default_policy.finish_session(session_id);

        {
            let policies = self.model_policies.read().unwrap();
            for policy in policies.values() {
                policy.finish_session(session_id);
            }
        }

        if let Some(policy) = self.prefill_policy.read().unwrap().as_ref() {
            policy.finish_session(session_id);
        }
        if let Some(policy) = self.decode_policy.read().unwrap().as_ref() {
            policy.finish_session(session_id);
        }
    }

    /// Clear all policies (useful for testing). Policy rebuilds also drop
    /// every affinity binding recorded against the old policy set.
    pub fn clear(&self) {
        let mut policies = self.model_policies.write().unwrap();
        policies.clear();
        let mut counts = self.model_worker_counts.write().unwrap();
        counts.clear();
        self.kv_affinity_table.clear();
    }

    /// Set the prefill policy for PD mode
    pub fn set_prefill_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        let mut prefill_policy = self.prefill_policy.write().unwrap();
        *prefill_policy = Some(policy);
    }

    /// Set the decode policy for PD mode
    pub fn set_decode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        let mut decode_policy = self.decode_policy.write().unwrap();
        *decode_policy = Some(policy);
    }

    /// Get the prefill policy for PD mode, or default if not set
    pub fn get_prefill_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        let prefill_policy = self.prefill_policy.read().unwrap();
        prefill_policy
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Get the decode override, or the main policy when no override is set.
    pub fn get_decode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        let decode_policy = self.decode_policy.read().unwrap();
        decode_policy
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }
}

impl std::fmt::Debug for PolicyRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolicyRegistry")
            .field("model_policies", &self.model_policies)
            .field("model_worker_counts", &self.model_worker_counts)
            .field("default_policy", &self.default_policy.name())
            .finish()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::BasicWorker;

    #[test]
    fn test_policy_registry_basic() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // First worker of a model sets the policy
        let policy1 = registry.on_worker_added("llama-3", Some("cache_aware"));
        assert_eq!(policy1.name(), "cache_aware");

        // Second worker of same model uses existing policy
        let policy2 = registry.on_worker_added("llama-3", Some("round_robin"));
        assert_eq!(policy2.name(), "cache_aware"); // Ignores hint, uses existing

        // Different model can have different policy
        let policy3 = registry.on_worker_added("gpt-4", Some("random"));
        assert_eq!(policy3.name(), "random");

        // Check mappings
        let mappings = registry.get_all_mappings();
        assert_eq!(mappings.get("llama-3").unwrap(), "cache_aware");
        assert_eq!(mappings.get("gpt-4").unwrap(), "random");

        // Check worker counts
        let counts = registry.get_worker_counts();
        assert_eq!(*counts.get("llama-3").unwrap(), 2);
        assert_eq!(*counts.get("gpt-4").unwrap(), 1);
    }

    #[test]
    fn test_policy_registry_cleanup() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Add workers
        registry.on_worker_added("llama-3", Some("cache_aware"));
        registry.on_worker_added("llama-3", None);
        assert_eq!(registry.get_worker_counts().get("llama-3"), Some(&2));

        // Remove one worker - policy should remain
        registry.on_worker_removed("llama-3");
        assert!(registry.get_policy("llama-3").is_some());
        assert_eq!(registry.get_worker_counts().get("llama-3"), Some(&1));

        // Remove last worker - policy should be cleaned up
        registry.on_worker_removed("llama-3");
        assert!(registry.get_policy("llama-3").is_none());
        assert_eq!(registry.get_worker_counts().get("llama-3"), None);
    }

    #[test]
    fn test_default_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // No hint, no template - uses default
        let policy = registry.on_worker_added("unknown-model", None);
        assert_eq!(policy.name(), "round_robin");

        // Get default directly
        let default = registry.get_default_policy();
        assert_eq!(default.name(), "round_robin");
    }

    #[test]
    fn reported_load_eligibility_follows_regular_model_hints() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let unlabeled = BasicWorker::new("http://unlabeled:8000".into(), WorkerType::Regular);
        let hinted = BasicWorker::new("http://hinted:8000".into(), WorkerType::Regular)
            .with_labels(HashMap::from([("model_id".into(), "hinted".into())]));
        let other = BasicWorker::new("http://other:8000".into(), WorkerType::Regular)
            .with_labels(HashMap::from([("model_id".into(), "other".into())]));

        assert!(!registry.uses_worker_reported_load(&unlabeled));
        assert!(!registry.uses_worker_reported_load(&hinted));
        registry.on_worker_added("hinted", Some("power_of_two"));
        assert!(registry.uses_worker_reported_load(&hinted));
        assert!(registry.uses_worker_reported_load(&unlabeled));
        assert!(!registry.uses_worker_reported_load(&other));
    }

    #[test]
    fn reported_load_eligibility_includes_model_less_regular_requests() {
        let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 1,
        });
        let worker = BasicWorker::new("http://worker:8000".into(), WorkerType::Regular)
            .with_labels(HashMap::from([("model_id".into(), "model".into())]));
        registry.on_worker_added("model", Some("round_robin"));
        assert!(registry.uses_worker_reported_load(&worker));
    }

    #[test]
    fn reported_load_eligibility_uses_stage_policy_instead_of_model_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 1,
        });
        let prefill = BasicWorker::new(
            "http://prefill:8000".into(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = BasicWorker::new("http://decode:8000".into(), WorkerType::Decode);
        registry.on_worker_added(UNLABELED_WORKER_MODEL_ID, Some("round_robin"));
        assert!(registry.uses_worker_reported_load(&prefill));
        assert!(registry.uses_worker_reported_load(&decode));

        registry.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
        assert!(!registry.uses_worker_reported_load(&prefill));
        assert!(registry.uses_worker_reported_load(&decode));

        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_decode_policy(Arc::new(PowerOfTwoPolicy::new()));
        assert!(!registry.uses_worker_reported_load(&prefill));
        assert!(registry.uses_worker_reported_load(&decode));
    }

    #[test]
    fn prefill_kv_aware_does_not_disable_decode_least_load() {
        let decode = Arc::new(SessionAffinity::hard(60));
        let registry = PolicyRegistry::new(PolicyConfig::LeastLoad).with_stage_pins(StagePins {
            prefill: Arc::new(SessionAffinity::hard(60)),
            decode: Arc::clone(&decode),
        });
        let pins = registry.stage_pins();
        assert!(pins.prefill.for_policy("kv_aware").is_none());
        assert!(pins.decode.for_policy("least_load").is_some());

        let workers = vec![Arc::new(crate::core::BasicWorker::new(
            "http://d0:8000".to_string(),
            crate::core::WorkerType::Decode,
        )) as Arc<dyn crate::core::Worker>];
        decode
            .route(Some("body|s|model"), &workers, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!(decode.active_sessions(workers[0].as_ref()), 1);
        registry.finish_session("s");
        assert_eq!(decode.active_sessions(workers[0].as_ref()), 0);
    }

    /// Released callers hold the pin past the registry, for example in a task.
    #[tokio::test]
    async fn session_affinity_getter_hands_out_an_owned_pin() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin)
            .with_session_affinity(Arc::new(SessionAffinity::hard(60)));
        let pin: Arc<SessionAffinity> = registry.session_affinity();
        drop(registry);
        let enabled = tokio::spawn(async move { pin.is_enabled() }).await.unwrap();
        assert!(enabled);
    }

    #[test]
    fn kv_default_keeps_the_pin_for_a_round_robin_model() {
        let affinity = Arc::new(SessionAffinity::hard(60));
        let registry = PolicyRegistry::new(PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.3,
            kv_penalty_external: 0.05,
            kv_penalty_disk: 0.01,
            static_kv_event_sources: Default::default(),
        })
        .with_session_affinity(Arc::clone(&affinity));
        assert!(registry.session_affinity().is_enabled());
        assert!(Arc::ptr_eq(&registry.session_affinity(), &affinity));
        assert!(std::ptr::eq(
            registry.session_affinity_ref(),
            affinity.as_ref()
        ));
        let policy = registry.on_worker_added("llama", Some("round_robin"));
        assert_eq!(policy.name(), "round_robin");
        assert!(affinity.for_policy(policy.name()).is_some());
        let workers = vec![Arc::new(crate::core::BasicWorker::new(
            "http://w0:8000".to_string(),
            crate::core::WorkerType::Regular,
        )) as Arc<dyn crate::core::Worker>];
        affinity
            .route(Some("body|s|llama"), &workers, &[], false, |_| Some(0))
            .unwrap();
        assert_eq!(affinity.active_sessions(workers[0].as_ref()), 1);
    }
}
