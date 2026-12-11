//! Factory for creating load balancing policies

use super::peer_fetch_capability::parse_static_capabilities;
use super::CostRulePeerFetchPlanner;
use super::{
    CacheAwareConfig, CacheAwarePolicy, ConsistentHashPolicy, CostParams, KvAffinityTable,
    KvAwarePolicy, LeastLoadPolicy, LoadBalancingPolicy, PeerFetchRules, PowerOfTwoPolicy,
    RandomPolicy, RendezvousHashPolicy, RoundRobinPolicy, StickyLeastLoadedPolicy, TransferCredits,
};
use crate::config::types::{PeerFetchConfig, PeerFetchMode};
use crate::config::PolicyConfig;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Factory for creating policy instances
pub struct PolicyFactory;

impl PolicyFactory {
    /// Create a policy from configuration
    ///
    /// `kv_affinity_table` is the registry-owned table whose idle TTL carries
    /// the router-level `--kv-aware-session-affinity-ttl-secs` setting. KV-aware
    /// policies built without it get a TTL-less table, which silently disables
    /// session affinity no matter what the CLI flag said — so callers that own
    /// a registry must always thread the table through here.
    pub fn create_from_config(
        config: &PolicyConfig,
        kv_affinity_table: Option<&Arc<KvAffinityTable>>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        match config {
            PolicyConfig::Random => Arc::new(RandomPolicy::new()),
            PolicyConfig::RoundRobin => Arc::new(RoundRobinPolicy::new()),
            PolicyConfig::PowerOfTwo { .. } => Arc::new(PowerOfTwoPolicy::new()),
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                let config = CacheAwareConfig {
                    cache_threshold: *cache_threshold,
                    balance_abs_threshold: *balance_abs_threshold,
                    balance_rel_threshold: *balance_rel_threshold,
                    eviction_interval_secs: *eviction_interval_secs,
                    max_tree_size: *max_tree_size,
                };
                Arc::new(CacheAwarePolicy::with_config(config))
            }
            PolicyConfig::KvAware {
                router_temperature,
                kv_penalty_host,
                kv_penalty_external,
                kv_penalty_disk,
                peer_fetch,
                ..
            } => {
                let mut policy = KvAwarePolicy::new(CostParams {
                    router_temperature: *router_temperature,
                    transfer_credits: TransferCredits {
                        device: 1.0,
                        host_pinned: *kv_penalty_host,
                        external: *kv_penalty_external,
                        disk: *kv_penalty_disk,
                    },
                    ..CostParams::default()
                });
                if let Some(table) = kv_affinity_table {
                    policy = policy.with_shared_affinity(Arc::clone(table));
                }
                // Only the PD stage policies come through here, and validation
                // rejects a non-off peer_fetch block for them, so this flag is
                // never consulted; the registry passes its shared one instead.
                Arc::new(Self::apply_peer_fetch_config(
                    policy,
                    peer_fetch.as_deref(),
                    &Arc::new(AtomicBool::new(true)),
                ))
            }
            PolicyConfig::ConsistentHash { virtual_nodes: _ } => {
                // Note: virtual_nodes parameter is available but not currently used
                // The consistent hash policy uses a hardcoded value for now
                Arc::new(ConsistentHashPolicy::new())
            }
            PolicyConfig::StickyLeastLoaded => Arc::new(StickyLeastLoadedPolicy::new()),
            PolicyConfig::LeastLoad => Arc::new(LeastLoadPolicy::new()),
            PolicyConfig::RendezvousHash => Arc::new(RendezvousHashPolicy::new()),
        }
    }

    /// Install the transfer planner and static capabilities when the
    /// config asks for it. Shared by the factory and the registry. With no
    /// block or `mode: off` the policy is returned untouched.
    ///
    /// In active mode the policy shares `peer_fetch_enabled`, the kill switch
    /// flag: the registry passes its own so one switch covers every policy it
    /// builds.
    pub(crate) fn apply_peer_fetch_config(
        policy: KvAwarePolicy,
        config: Option<&PeerFetchConfig>,
        peer_fetch_enabled: &Arc<AtomicBool>,
    ) -> KvAwarePolicy {
        let Some(config) = config.filter(|c| c.mode != PeerFetchMode::Off) else {
            return policy;
        };
        // Validation rejects bad capability tables at startup; a failure here
        // means the config skipped validation, so fall back to no declarations.
        let capabilities = match parse_static_capabilities(&config.capabilities) {
            Ok(capabilities) => capabilities,
            Err(error) => {
                tracing::warn!(%error, "ignoring invalid peer_fetch capabilities");
                Default::default()
            }
        };
        if config.ignore_capability {
            tracing::warn!(
                "peer_fetch shadow mode is ignoring worker capability: plans may include \
                 pairs that active mode rejects as `incompatible`"
            );
        }
        let policy = policy.with_transfer_planner(Arc::new(CostRulePeerFetchPlanner {
            policy: PeerFetchRules::from(config),
        }));
        policy.register_static_capabilities(capabilities);
        if config.mode == PeerFetchMode::Active {
            return policy.with_shared_peer_fetch(
                config.max_inflight_per_source,
                Arc::clone(peer_fetch_enabled),
            );
        }
        policy
    }

    /// Create a policy by name (for dynamic loading)
    pub fn create_by_name(name: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        match name.to_lowercase().as_str() {
            "random" => Some(Arc::new(RandomPolicy::new())),
            "round_robin" | "roundrobin" => Some(Arc::new(RoundRobinPolicy::new())),
            "power_of_two" | "poweroftwo" => Some(Arc::new(PowerOfTwoPolicy::new())),
            "cache_aware" | "cacheaware" => Some(Arc::new(CacheAwarePolicy::new())),
            "kv_aware" | "kvaware" => Some(Arc::new(KvAwarePolicy::default())),
            "consistent_hash" | "consistenthash" => Some(Arc::new(ConsistentHashPolicy::new())),
            "sticky_least_loaded" | "stickyleastloaded" => {
                Some(Arc::new(StickyLeastLoadedPolicy::new()))
            }
            "least_load" | "leastload" => Some(Arc::new(LeastLoadPolicy::new())),
            "rendezvous_hash" | "rendezvoushash" => Some(Arc::new(RendezvousHashPolicy::new())),
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_create_from_config() {
        // Test Random
        let policy = PolicyFactory::create_from_config(&PolicyConfig::Random, None);
        assert_eq!(policy.name(), "random");

        // Test RoundRobin
        let policy = PolicyFactory::create_from_config(&PolicyConfig::RoundRobin, None);
        assert_eq!(policy.name(), "round_robin");

        // Test PowerOfTwo
        let policy = PolicyFactory::create_from_config(
            &PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            },
            None,
        );
        assert_eq!(policy.name(), "power_of_two");

        // Test CacheAware
        let policy = PolicyFactory::create_from_config(
            &PolicyConfig::CacheAware {
                cache_threshold: 0.7,
                balance_abs_threshold: 10,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 30,
                max_tree_size: 1000,
            },
            None,
        );
        assert_eq!(policy.name(), "cache_aware");

        let policy = PolicyFactory::create_from_config(
            &PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
                peer_fetch: None,
            },
            None,
        );
        assert_eq!(policy.name(), "kv_aware");

        // Test ConsistentHash
        let policy = PolicyFactory::create_from_config(
            &PolicyConfig::ConsistentHash { virtual_nodes: 160 },
            None,
        );
        assert_eq!(policy.name(), "consistent_hash");

        // Test RendezvousHash
        let policy = PolicyFactory::create_from_config(&PolicyConfig::RendezvousHash, None);
        assert_eq!(policy.name(), "rendezvous_hash");

        // Test StickyLeastLoaded
        let policy = PolicyFactory::create_from_config(&PolicyConfig::StickyLeastLoaded, None);
        assert_eq!(policy.name(), "sticky_least_loaded");
    }

    #[test]
    fn test_kv_aware_affinity_table_controls_session_affinity() {
        use crate::policies::kv_aware_ops;

        let config = PolicyConfig::KvAware {
            router_temperature: 0.0,
            kv_penalty_host: 0.8,
            kv_penalty_external: 0.6,
            kv_penalty_disk: 0.3,
            static_kv_event_sources: Default::default(),
            peer_fetch: None,
        };

        // Without a shared table the factory-built policy must NOT report
        // session affinity (this is exactly the wiring that silently disabled
        // the CLI TTL flag in the PD path).
        let ttlless = PolicyFactory::create_from_config(&config, None);
        assert!(!kv_aware_ops(ttlless.as_ref())
            .expect("factory builds a KvAwarePolicy")
            .session_affinity_enabled());

        // With the registry-owned TTL'd table the gate opens.
        let table = Arc::new(KvAffinityTable::with_ttl(Some(
            std::time::Duration::from_secs(1800),
        )));
        let wired = PolicyFactory::create_from_config(&config, Some(&table));
        assert!(kv_aware_ops(wired.as_ref())
            .expect("factory builds a KvAwarePolicy")
            .session_affinity_enabled());
    }

    #[test]
    fn test_create_by_name() {
        assert!(PolicyFactory::create_by_name("random").is_some());
        assert!(PolicyFactory::create_by_name("RANDOM").is_some());
        assert!(PolicyFactory::create_by_name("round_robin").is_some());
        assert!(PolicyFactory::create_by_name("RoundRobin").is_some());
        assert!(PolicyFactory::create_by_name("power_of_two").is_some());
        assert!(PolicyFactory::create_by_name("PowerOfTwo").is_some());
        assert!(PolicyFactory::create_by_name("cache_aware").is_some());
        assert!(PolicyFactory::create_by_name("CacheAware").is_some());
        assert!(PolicyFactory::create_by_name("kv_aware").is_some());
        assert!(PolicyFactory::create_by_name("consistent_hash").is_some());
        assert!(PolicyFactory::create_by_name("ConsistentHash").is_some());
        assert!(PolicyFactory::create_by_name("sticky_least_loaded").is_some());
        assert!(PolicyFactory::create_by_name("StickyLeastLoaded").is_some());
        assert!(PolicyFactory::create_by_name("rendezvous_hash").is_some());
        assert!(PolicyFactory::create_by_name("RendezvousHash").is_some());
        assert!(PolicyFactory::create_by_name("unknown").is_none());
    }
}
