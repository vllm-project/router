//! Factory for creating router instances

use super::{
    http::{openai_router::OpenAIRouter, router::Router, vllm_pd_router::VllmPDRouter},
    RouterTrait,
};
use crate::config::{PolicyConfig, PolicyRoles, RoutingMode};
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
                discovery_address,
                ..
            } => {
                tracing::info!("Creating VllmPDRouter with prefill_urls: {:?}, decode_urls: {:?}, discovery: {:?}",
                              prefill_urls, decode_urls, discovery_address);
                Self::create_pd_with_roles(
                    prefill_urls,
                    decode_urls,
                    discovery_address.clone(),
                    ctx.router_config.policy_roles(),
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
        Self::create_vllm_pd_router(
            &[],
            &[],
            None,
            config.prefill_policy.as_ref(),
            config.decode_policy.as_ref(),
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
        // This public entry point accepts overrides independently of the
        // context. Preserve those arguments for downstream Rust callers.
        let roles = PolicyRoles::resolve(
            main_policy_config,
            prefill_policy_config,
            decode_policy_config,
            ctx.router_config.policy_roles().program,
        );
        Self::create_pd_with_roles(prefill_urls, decode_urls, discovery_address, roles, ctx).await
    }

    async fn create_pd_with_roles(
        prefill_urls: &[(String, Option<u16>)],
        decode_urls: &[String],
        discovery_address: Option<String>,
        roles: PolicyRoles<'_>,
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        ctx.policy_registry.configure_pd(roles);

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

    #[tokio::test]
    async fn direct_rust_construction_rejects_invalid_program_timers() {
        use crate::config::ProgramSchedulingConfig;

        async fn build(config: RouterConfig) -> Result<(), String> {
            // Rust callers can skip RouterConfig::validate() entirely.
            let ctx = AppContext::new(config, reqwest::Client::new(), 8, None, vec![])?;
            RouterFactory::create_router(&Arc::new(ctx)).await.map(drop)
        }

        let regular = RoutingMode::Regular {
            worker_urls: vec![],
        };
        let pd = RoutingMode::VllmPrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        };
        for mode in [regular, pd] {
            let config = |program| RouterConfig {
                mode: mode.clone(),
                program_scheduling: Some(program),
                ..RouterConfig::default()
            };
            for seconds in [f64::MAX, 1e-30, f64::NAN] {
                let program = ProgramSchedulingConfig {
                    queue_timeout_seconds: seconds,
                    ..Default::default()
                };
                let error = build(config(program)).await.unwrap_err();
                assert!(error.contains("queue_timeout_seconds"), "{error}");
            }
            let mut program = ProgramSchedulingConfig::default();
            program.pd.prefill_kv_window_seconds = f64::MAX;
            let error = build(config(program)).await.unwrap_err();
            assert!(error.contains("pd.prefill_kv_window_seconds"), "{error}");
        }
    }

    #[tokio::test]
    async fn inherited_pd_policies_have_independent_cursors() {
        use crate::core::{BasicWorker, Worker, WorkerType};

        let config = RouterConfig {
            policy: PolicyConfig::RoundRobin,
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            ..RouterConfig::default()
        };
        let ctx =
            Arc::new(AppContext::new(config, reqwest::Client::new(), 8, None, vec![]).unwrap());
        RouterFactory::create_router(&ctx).await.unwrap();
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let prefill = ctx.policy_registry.get_prefill_policy();
        let decode = ctx.policy_registry.get_decode_policy();
        assert_eq!(prefill.select_worker(&workers, None), Some(0));
        assert_eq!(decode.select_worker(&workers, None), Some(0));
        assert_eq!(prefill.select_worker(&workers, None), Some(1));
        assert_eq!(decode.select_worker(&workers, None), Some(1));
        assert_eq!(
            ctx.policy_registry
                .get_default_policy()
                .select_worker(&workers, None),
            Some(0)
        );
    }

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
    }
}
