//! Factory for creating router instances

use super::{
    http::{openai_router::OpenAIRouter, router::Router, vllm_pd_router::VllmPDRouter},
    RouterTrait,
};
use crate::config::{PolicyConfig, RoutingMode};
use crate::policies::PolicyFactory;
use crate::server::AppContext;
use std::sync::Arc;

/// Factory for creating router instances based on configuration
pub struct RouterFactory;

impl RouterFactory {
    /// Create a router instance from application context
    pub async fn create_router(ctx: &Arc<AppContext>) -> Result<Box<dyn RouterTrait>, String> {
        match &ctx.router_config.mode {
            RoutingMode::Regular { worker_urls } => {
                Self::create_regular_router(worker_urls, ctx).await
            }
            RoutingMode::VllmPrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                discovery_address,
            } => {
                tracing::info!("Creating VllmPDRouter with prefill_urls: {:?}, decode_urls: {:?}, discovery: {:?}",
                              prefill_urls, decode_urls, discovery_address);
                Self::create_vllm_pd_router(
                    prefill_urls,
                    decode_urls,
                    discovery_address.clone(),
                    prefill_policy.as_ref(),
                    decode_policy.as_ref(),
                    &ctx.router_config.policy,
                    ctx,
                )
                .await
            }
            RoutingMode::OpenAI { worker_urls, .. } => {
                Self::create_openai_router(worker_urls.clone(), ctx).await
            }
        }
    }

    /// Create a regular router
    pub async fn create_regular_router(
        worker_urls: &[String],
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        // Create regular router with context
        let router = Router::new(worker_urls.to_vec(), ctx).await?;

        Ok(Box::new(router))
    }

    /// IGW registers workers later and stores stage policies outside the placeholder mode.
    pub(crate) async fn create_igw_pd_router(
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        let config = &ctx.router_config;
        let (prefill_policy, decode_policy) = config.stage_policies();
        Self::create_vllm_pd_router(
            &[],
            &[],
            None,
            Some(prefill_policy),
            Some(decode_policy),
            &config.policy,
            ctx,
        )
        .await
    }

    /// Create a vLLM PD router with service discovery and/or static URLs
    pub async fn create_vllm_pd_router(
        prefill_urls: &[(String, Option<u16>)],
        decode_urls: &[String],
        discovery_address: Option<String>,
        prefill_policy_config: Option<&PolicyConfig>,
        decode_policy_config: Option<&PolicyConfig>,
        main_policy_config: &PolicyConfig,
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        // Both stages inherit the main policy unless they have a stage override.
        // Build both policies against the registry-owned affinity table so the
        // router-level kv_aware session-affinity TTL applies to the PD path too.
        let kv_affinity_table = ctx.policy_registry.kv_affinity_table();
        let prefill_policy = PolicyFactory::create_from_config(
            prefill_policy_config.unwrap_or(main_policy_config),
            Some(&kv_affinity_table),
        );
        let decode_policy = PolicyFactory::create_from_config(
            decode_policy_config.unwrap_or(main_policy_config),
            Some(&kv_affinity_table),
        );

        // Set the prefill and decode policies in the registry
        ctx.policy_registry.set_prefill_policy(prefill_policy);
        ctx.policy_registry.set_decode_policy(decode_policy);

        // Create vLLM PD router with both static URLs and service discovery support
        if discovery_address.is_some() {
            tracing::info!(
                "Creating VllmPDRouter with service discovery at: {:?}",
                discovery_address
            );
        }
        if !prefill_urls.is_empty() || !decode_urls.is_empty() {
            tracing::info!(
                "Creating VllmPDRouter with static URLs - prefill: {:?}, decode: {:?}",
                prefill_urls,
                decode_urls
            );
        }

        let router = VllmPDRouter::new(
            prefill_urls.to_vec(),
            decode_urls.to_vec(),
            discovery_address,
            ctx,
        )
        .await?;
        tracing::info!("VllmPDRouter instance created successfully");

        Ok(Box::new(router))
    }

    /// Create an OpenAI router
    async fn create_openai_router(
        worker_urls: Vec<String>,
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        // Use the first worker URL as the OpenAI-compatible base
        let base_url = worker_urls
            .first()
            .cloned()
            .ok_or_else(|| "OpenAI mode requires at least one worker URL".to_string())?;

        let router = OpenAIRouter::with_stall_timeout(
            base_url,
            Some(ctx.router_config.circuit_breaker.clone()),
            std::time::Duration::from_secs(ctx.router_config.sse_forward_stall_timeout_secs),
        )
        .await?;

        Ok(Box::new(router))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
    use crate::policies::kv_aware_ops;

    /// The PD path builds its prefill/decode policies through PolicyFactory,
    /// bypassing the registry default policy. If the factory-built policies
    /// are not wired to the registry's TTL'd affinity table, the CLI
    /// `--kv-aware-session-affinity-ttl-secs` flag silently no-ops.
    #[tokio::test]
    async fn pd_router_policies_inherit_registry_affinity_ttl() {
        let config = RouterConfig {
            policy: PolicyConfig::KvAware {
                router_temperature: 0.0,
                kv_penalty_host: 0.8,
                kv_penalty_external: 0.6,
                kv_penalty_disk: 0.3,
                static_kv_event_sources: Default::default(),
            },
            kv_aware_session_affinity_ttl_secs: Some(1800),
            // Worker lists stay empty on purpose: the prefill/decode policies
            // are wired before worker startup, and an empty set keeps this test
            // off the network (a populated set would block on the 600s health
            // wait).
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            ..RouterConfig::default()
        };

        let ctx = Arc::new(
            AppContext::new(config, reqwest::Client::new(), 8, None, vec![])
                .expect("test app context"),
        );
        RouterFactory::create_router(&ctx)
            .await
            .expect("PD policies inherit the main policy and registry TTL");

        for name in ["prefill", "decode"] {
            let policy = match name {
                "prefill" => ctx.policy_registry.get_prefill_policy(),
                _ => ctx.policy_registry.get_decode_policy(),
            };
            assert_eq!(policy.name(), "kv_aware", "{name} policy");
            assert!(
                kv_aware_ops(policy.as_ref())
                    .expect("kv_aware policy")
                    .session_affinity_enabled(),
                "{name} policy must inherit the registry affinity TTL"
            );
        }
    }

    #[tokio::test]
    async fn igw_unset_stages_inherit_the_main_policy() {
        for (prefill_policy, decode_policy, expected) in [
            (Some(PolicyConfig::Random), None, ("random", "round_robin")),
            (None, Some(PolicyConfig::Random), ("round_robin", "random")),
            (None, None, ("round_robin", "round_robin")),
        ] {
            let config = RouterConfig {
                enable_igw: true,
                policy: PolicyConfig::RoundRobin,
                prefill_policy,
                decode_policy,
                ..Default::default()
            };
            let ctx =
                Arc::new(AppContext::new(config, reqwest::Client::new(), 8, None, vec![]).unwrap());
            RouterFactory::create_igw_pd_router(&ctx).await.unwrap();
            assert_eq!(ctx.policy_registry.get_prefill_policy().name(), expected.0);
            assert_eq!(ctx.policy_registry.get_decode_policy().name(), expected.1);
        }
    }

    #[tokio::test]
    async fn igw_stage_policy_overrides_reach_pd_router() {
        let config = RouterConfig {
            enable_igw: true,
            policy: PolicyConfig::RoundRobin,
            prefill_policy: Some(PolicyConfig::CacheAware {
                cache_threshold: 0.3,
                balance_abs_threshold: 18,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 120,
                max_tree_size: 1_000_000,
            }),
            decode_policy: Some(PolicyConfig::ConsistentHash { virtual_nodes: 160 }),
            session_affinity: crate::config::SessionAffinityMode::Hard,
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            AppContext::new(config, reqwest::Client::new(), 8, None, vec![])
                .expect("test app context"),
        );
        RouterFactory::create_igw_pd_router(&ctx)
            .await
            .expect("PD router creation");

        assert_eq!(
            ctx.policy_registry.get_prefill_policy().name(),
            "cache_aware"
        );
        assert_eq!(
            ctx.policy_registry.get_decode_policy().name(),
            "consistent_hash"
        );

        // The session pins of both IGW routers come from the same flags.
        let pins = ctx.policy_registry.stage_pins();
        assert!(pins.prefill.for_policy("cache_aware").is_some());
        assert!(pins.decode.for_policy("consistent_hash").is_none());
        let regular = ctx.policy_registry.session_affinity();
        assert!(regular.for_policy("round_robin").is_some());
    }
}
