#![cfg(all(feature = "cpu", feature = "ready"))]

//! Integration tests for PolicyRegistry with RouterManager

use std::collections::HashMap;
use std::sync::Arc;
use vllm_router_rs::config::RouterConfig;
use vllm_router_rs::core::WorkerRegistry;
use vllm_router_rs::policies::PolicyRegistry;
use vllm_router_rs::protocols::worker_spec::WorkerConfigRequest;
use vllm_router_rs::routers::router_manager::RouterManager;

#[tokio::test]
async fn igw_kv_affinity_survives_load_changes_and_rebinds_after_registration() {
    use vllm_router_rs::policies::{kv_aware_ops, AffinityKey};

    let config = RouterConfig {
        enable_igw: true,
        kv_aware_session_affinity_ttl_secs: Some(60),
        ..Default::default()
    };
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new_with_affinity_ttl(
        config.policy.clone(),
        Some(std::time::Duration::from_secs(60)),
    ));
    let manager = RouterManager::new(
        config,
        reqwest::Client::new(),
        workers.clone(),
        policies.clone(),
    );
    let worker_config = |url: &str| WorkerConfigRequest {
        url: url.into(),
        model_id: Some("model".into()),
        worker_type: None,
        priority: None,
        cost: None,
        labels: HashMap::from([("policy".into(), "kv_aware".into())]),
        bootstrap_port: None,
    };
    for url in ["http://a", "http://b"] {
        manager.add_worker(worker_config(url)).await.unwrap();
    }
    let policy = policies.get_policy("model").unwrap();
    let ops = kv_aware_ops(policy.as_ref()).unwrap();
    let body = serde_json::json!({"session_id": "s"});
    let identity = vllm_router_rs::request_identity::resolve_affinity_identity(
        None,
        vllm_router_rs::request_identity::IdentityFields::from_body(&body),
    )
    .unwrap()
    .unwrap();
    let key = AffinityKey::from_identity(identity, "model");
    let select = || {
        let candidates = workers.get_by_model_fast("model");
        let receipt = ops
            .select_worker_with_receipt(&candidates, None, None, None, Some(&key), &[])
            .unwrap();
        let worker = candidates[receipt.worker_index].clone();
        receipt.slot.unwrap().release();
        worker.decrement_load();
        worker
    };
    let first = select();
    first.increment_load();
    assert_eq!(select().url(), first.url());

    manager.remove_worker_from_registry(first.url()).unwrap();
    manager
        .add_worker(worker_config(first.url()))
        .await
        .unwrap();
    workers.get_by_url(first.url()).unwrap().increment_load();
    assert_ne!(select().url(), first.url());
}

/// A worker removed through the gateway manager is forgotten by the policy,
/// as it is through a router: a replacement registered under the same URL is
/// scored on what the router knows about it, not the departed worker's report.
#[tokio::test]
async fn igw_removed_worker_is_forgotten_by_the_policy() {
    use vllm_router_rs::config::PolicyConfig;

    let config = RouterConfig {
        enable_igw: true,
        policy: PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        },
        ..Default::default()
    };
    let workers = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new_with_affinity_ttl(
        config.policy.clone(),
        None,
    ));
    let manager = RouterManager::new(
        config,
        reqwest::Client::new(),
        workers.clone(),
        policies.clone(),
    );
    let worker_config = |url: &str| WorkerConfigRequest {
        url: url.into(),
        model_id: Some("model".into()),
        worker_type: None,
        priority: None,
        cost: None,
        labels: HashMap::new(),
        bootstrap_port: None,
    };
    for url in ["http://a", "http://b"] {
        manager.add_worker(worker_config(url)).await.unwrap();
    }
    let policy = policies.get_policy_or_default("model");
    assert_eq!(policy.name(), "power_of_two");
    let a = workers.get_by_url("http://a").unwrap();
    let b = workers.get_by_url("http://b").unwrap();
    policy.update_worker_load(a.as_ref(), Some(100));
    policy.update_worker_load(b.as_ref(), Some(5));

    manager.remove_worker_from_registry("http://a").unwrap();
    manager.add_worker(worker_config("http://a")).await.unwrap();
    let replacement = workers.get_by_url("http://a").unwrap();
    assert!(!Arc::ptr_eq(&replacement, &a));
    let candidates = vec![replacement, b];
    for _ in 0..50 {
        assert_eq!(
            policy.select_worker(&candidates, None),
            Some(0),
            "the replacement inherited the removed worker's report"
        );
    }
}

#[test]
fn test_policy_registry_cleanup() {
    use vllm_router_rs::config::PolicyConfig;
    use vllm_router_rs::policies::PolicyRegistry;

    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

    // Add workers for a model
    let policy1 = registry.on_worker_added("model-1", Some("cache_aware"));
    assert_eq!(policy1.name(), "cache_aware");

    // Second worker uses existing policy
    let policy2 = registry.on_worker_added("model-1", Some("random"));
    assert_eq!(policy2.name(), "cache_aware"); // Should still be cache_aware

    // Verify policy exists
    assert!(registry.get_policy("model-1").is_some());

    // Remove first worker - policy should remain
    registry.on_worker_removed("model-1", "http://a");
    assert!(registry.get_policy("model-1").is_some());

    // Remove second worker - policy should be cleaned up
    registry.on_worker_removed("model-1", "http://b");
    assert!(registry.get_policy("model-1").is_none());

    println!("✓ PolicyRegistry cleanup test passed");
}

#[test]
fn test_policy_registry_multiple_models() {
    use vllm_router_rs::config::PolicyConfig;
    use vllm_router_rs::policies::PolicyRegistry;

    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

    // Add workers for different models with different policies
    let llama_policy = registry.on_worker_added("llama-3", Some("cache_aware"));
    let gpt_policy = registry.on_worker_added("gpt-4", Some("random"));
    let mistral_policy = registry.on_worker_added("mistral", None); // Uses default

    assert_eq!(llama_policy.name(), "cache_aware");
    assert_eq!(gpt_policy.name(), "random");
    assert_eq!(mistral_policy.name(), "round_robin"); // Default

    // Verify all policies are stored
    assert!(registry.get_policy("llama-3").is_some());
    assert!(registry.get_policy("gpt-4").is_some());
    assert!(registry.get_policy("mistral").is_some());

    // Get all mappings
    let mappings = registry.get_all_mappings();
    assert_eq!(mappings.len(), 3);
    assert_eq!(mappings.get("llama-3").unwrap(), "cache_aware");
    assert_eq!(mappings.get("gpt-4").unwrap(), "random");
    assert_eq!(mappings.get("mistral").unwrap(), "round_robin");

    println!("✓ PolicyRegistry multiple models test passed");
}
