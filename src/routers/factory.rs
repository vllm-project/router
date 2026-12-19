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
        let effective_decode = decode_policy_config.unwrap_or(main_policy_config);
        if effective_decode.is_smetric() {
            return Err("SMetric is a prefill policy; select another decode policy".into());
        }
        // Both stages inherit the main policy unless they have a stage override.
        // Build both policies against the registry-owned affinity table so the
        // router-level kv_aware session-affinity TTL applies to the PD path too.
        let kv_affinity_table = ctx.policy_registry.kv_affinity_table();
        if let Some(PolicyConfig::SMetric { config }) = prefill_policy_config {
            ctx.policy_registry.set_smetric_template((**config).clone());
        }
        let prefill_policy = if prefill_policy_config.is_none() && main_policy_config.is_smetric() {
            ctx.policy_registry.get_default_policy()
        } else {
            PolicyFactory::create_from_config(
                prefill_policy_config.unwrap_or(main_policy_config),
                Some(&kv_affinity_table),
            )
        };
        let decode_policy =
            PolicyFactory::create_from_config(effective_decode, Some(&kv_affinity_table));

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

    fn pd_ctx(
        policy: PolicyConfig,
        prefill_policy: Option<PolicyConfig>,
        decode_policy: Option<PolicyConfig>,
    ) -> Arc<AppContext> {
        let config = RouterConfig::new(
            RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy,
                decode_policy,
                discovery_address: None,
            },
            policy,
        );
        Arc::new(AppContext::new(config, reqwest::Client::new(), 8, None, vec![]).unwrap())
    }

    #[tokio::test]
    async fn pd_router_smetric_policy_wiring_and_decode_rejection() {
        use crate::policies::{SMetricConfig, SMetricPolicy};

        let custom = SMetricConfig {
            ttft_slo_secs: 3.0,
            ttft_slo_secs_per_1k_tokens: 0.1,
            attention_crossover_tokens: 4096.0,
            prefill_rate: Some(2048.0),
            max_tree_size: 2048,
            eviction_interval_secs: 0,
        };
        let smetric = PolicyConfig::SMetric {
            config: Box::new(custom.clone()),
        };

        // Main SMetric without prefill override reuses default_policy Arc.
        let ctx = pd_ctx(smetric.clone(), None, Some(PolicyConfig::RoundRobin));
        RouterFactory::create_router(&ctx).await.unwrap();
        assert!(Arc::ptr_eq(
            &ctx.policy_registry.get_prefill_policy(),
            &ctx.policy_registry.get_default_policy(),
        ));

        // Prefill SMetric override installs its config template on PolicyRegistry.
        let ctx2 = pd_ctx(
            PolicyConfig::RoundRobin,
            Some(smetric.clone()),
            Some(PolicyConfig::RoundRobin),
        );
        RouterFactory::create_router(&ctx2).await.unwrap();
        let per_model = ctx2.policy_registry.on_worker_added("m1", Some("smetric"));
        assert_eq!(
            per_model
                .as_any()
                .downcast_ref::<SMetricPolicy>()
                .unwrap()
                .config(),
            &custom
        );

        // Main SMetric without decode override is rejected; explicit non-SMetric override succeeds.
        let ctx3 = pd_ctx(smetric.clone(), None, None);
        let err = RouterFactory::create_vllm_pd_router(&[], &[], None, None, None, &smetric, &ctx3)
            .await
            .err()
            .expect("main SMetric without decode override must be rejected");
        assert!(err.contains("decode"), "unexpected error: {err}");

        RouterFactory::create_vllm_pd_router(
            &[],
            &[],
            None,
            None,
            Some(&PolicyConfig::RoundRobin),
            &smetric,
            &ctx3,
        )
        .await
        .unwrap();
        assert_eq!(ctx3.policy_registry.get_prefill_policy().name(), "smetric");
        assert_eq!(
            ctx3.policy_registry.get_decode_policy().name(),
            "round_robin"
        );
    }
}
