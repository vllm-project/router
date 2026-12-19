//! Identity-conditioned return-time shadow prediction.

use super::codex_workflow::CODEX_NATIVE_PROFILE;
use super::prediction_profile::{ReturnPrediction, ReturnTimeKey};
use super::scheduler_state::ProgramDecisionState;
use super::WorkflowSchema;
use crate::config::types::PredictionProfileConfig;

pub(crate) fn keys_for_decision(
    decision: &ProgramDecisionState,
    model_pool: &str,
    config: &PredictionProfileConfig,
) -> Vec<ReturnTimeKey> {
    if decision.workflow_schema == WorkflowSchema::CodexNative {
        return keys_for_codex_native(decision, model_pool, config);
    }
    keys_for_canonical(decision, model_pool, config)
}

/// Canonical / AgentInfer key backoff (unchanged philosophy).
fn keys_for_canonical(
    decision: &ProgramDecisionState,
    model_pool: &str,
    config: &PredictionProfileConfig,
) -> Vec<ReturnTimeKey> {
    let exact = ReturnTimeKey {
        workflow_profile_id: decision.workflow_profile_id.clone(),
        profile_version: decision.profile_version.clone(),
        model_pool: Some(model_pool.to_string()),
        agent_role: decision.agent_role.clone(),
        spawn_reason: decision.spawn_reason.clone(),
        subagent_kind: None,
        request_kind: None,
        blocks_parent: Some(decision.blocks_parent),
        expected_resume: Some(decision.expected_resume),
        step_bucket: Some(decision.step_id / config.step_bucket_size),
    };
    let mut keys = vec![exact.clone()];

    let mut without_step = exact.clone();
    without_step.step_bucket = None;
    push_unique(&mut keys, without_step);

    let role_state = ReturnTimeKey {
        workflow_profile_id: exact.workflow_profile_id.clone(),
        profile_version: exact.profile_version.clone(),
        model_pool: exact.model_pool.clone(),
        agent_role: exact.agent_role.clone(),
        spawn_reason: None,
        subagent_kind: None,
        request_kind: None,
        blocks_parent: None,
        expected_resume: exact.expected_resume,
        step_bucket: None,
    };
    push_unique(&mut keys, role_state);

    let model_role = ReturnTimeKey {
        workflow_profile_id: None,
        profile_version: None,
        model_pool: exact.model_pool.clone(),
        agent_role: exact.agent_role.clone(),
        spawn_reason: None,
        subagent_kind: None,
        request_kind: None,
        blocks_parent: None,
        expected_resume: None,
        step_bucket: None,
    };
    push_unique(&mut keys, model_role);

    push_unique(
        &mut keys,
        ReturnTimeKey {
            workflow_profile_id: None,
            profile_version: None,
            model_pool: exact.model_pool,
            agent_role: None,
            spawn_reason: None,
            subagent_kind: None,
            request_kind: None,
            blocks_parent: None,
            expected_resume: None,
            step_bucket: None,
        },
    );
    push_unique(
        &mut keys,
        ReturnTimeKey {
            workflow_profile_id: None,
            profile_version: None,
            model_pool: None,
            agent_role: None,
            spawn_reason: None,
            subagent_kind: None,
            request_kind: None,
            blocks_parent: None,
            expected_resume: None,
            step_bucket: None,
        },
    );
    keys
}

/// Codex-native backoff over Codex key columns (same ladder shape as AgentInfer).
///
/// Columns: `subagent_kind` / `request_kind` (not `agent_role` / `spawn_reason`).
fn keys_for_codex_native(
    decision: &ProgramDecisionState,
    model_pool: &str,
    config: &PredictionProfileConfig,
) -> Vec<ReturnTimeKey> {
    let exact = ReturnTimeKey {
        workflow_profile_id: Some(CODEX_NATIVE_PROFILE.to_string()),
        profile_version: decision.profile_version.clone(),
        model_pool: Some(model_pool.to_string()),
        agent_role: None,
        spawn_reason: None,
        subagent_kind: decision.subagent_kind.clone(),
        request_kind: decision.request_kind.clone(),
        blocks_parent: Some(decision.blocks_parent),
        expected_resume: Some(decision.expected_resume),
        step_bucket: Some(decision.step_id / config.step_bucket_size),
    };
    let mut keys = vec![exact.clone()];

    let mut without_step = exact.clone();
    without_step.step_bucket = None;
    push_unique(&mut keys, without_step);

    // Drop request_kind; keep subagent_kind + resume.
    let without_request_kind = ReturnTimeKey {
        workflow_profile_id: Some(CODEX_NATIVE_PROFILE.to_string()),
        profile_version: exact.profile_version.clone(),
        model_pool: exact.model_pool.clone(),
        agent_role: None,
        spawn_reason: None,
        subagent_kind: exact.subagent_kind.clone(),
        request_kind: None,
        blocks_parent: None,
        expected_resume: exact.expected_resume,
        step_bucket: None,
    };
    push_unique(&mut keys, without_request_kind);

    let kind_model = ReturnTimeKey {
        workflow_profile_id: Some(CODEX_NATIVE_PROFILE.to_string()),
        profile_version: None,
        model_pool: exact.model_pool.clone(),
        agent_role: None,
        spawn_reason: None,
        subagent_kind: exact.subagent_kind.clone(),
        request_kind: None,
        blocks_parent: None,
        expected_resume: None,
        step_bucket: None,
    };
    push_unique(&mut keys, kind_model);

    push_unique(
        &mut keys,
        ReturnTimeKey {
            workflow_profile_id: Some(CODEX_NATIVE_PROFILE.to_string()),
            profile_version: None,
            model_pool: exact.model_pool.clone(),
            agent_role: None,
            spawn_reason: None,
            subagent_kind: None,
            request_kind: None,
            blocks_parent: None,
            expected_resume: None,
            step_bucket: None,
        },
    );
    push_unique(
        &mut keys,
        ReturnTimeKey {
            workflow_profile_id: Some(CODEX_NATIVE_PROFILE.to_string()),
            profile_version: None,
            model_pool: None,
            agent_role: None,
            spawn_reason: None,
            subagent_kind: None,
            request_kind: None,
            blocks_parent: None,
            expected_resume: None,
            step_bucket: None,
        },
    );
    keys
}

fn push_unique(keys: &mut Vec<ReturnTimeKey>, key: ReturnTimeKey) {
    if !keys.contains(&key) {
        keys.push(key);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PendingReturnPrediction {
    pub keys: Vec<ReturnTimeKey>,
    pub prediction: Option<ReturnPrediction>,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::config::types::PredictionProfileConfig;
    use crate::program_scheduling::scheduler_state::ProgramDecisionState;
    use crate::program_scheduling::token_facts::ContextTokens;
    use std::time::Instant;

    #[test]
    fn codex_native_backoff_uses_codex_key_columns() {
        let mut decision = ProgramDecisionState::new(
            "session".into(),
            "hash".into(),
            None,
            ContextTokens::estimated(1),
            Instant::now(),
        );
        decision.workflow_profile_id = Some(CODEX_NATIVE_PROFILE.to_string());
        decision.workflow_schema = WorkflowSchema::CodexNative;
        decision.profile_version = Some("0.173".into());
        decision.subagent_kind = Some("thread_spawn".into());
        decision.request_kind = Some("turn".into());
        decision.blocks_parent = true;
        decision.expected_resume = true;
        decision.step_id = 9;
        let config = PredictionProfileConfig {
            step_bucket_size: 8,
            ..PredictionProfileConfig::default()
        };
        let keys = keys_for_decision(&decision, "pool", &config);
        assert_eq!(
            keys[0].workflow_profile_id.as_deref(),
            Some(CODEX_NATIVE_PROFILE)
        );
        assert!(keys[0].agent_role.is_none());
        assert!(keys[0].spawn_reason.is_none());
        assert_eq!(keys[0].subagent_kind.as_deref(), Some("thread_spawn"));
        assert_eq!(keys[0].request_kind.as_deref(), Some("turn"));
        assert_eq!(keys[0].blocks_parent, Some(true));
        assert_eq!(keys[0].expected_resume, Some(true));
        assert_eq!(keys[0].step_bucket, Some(1));
        assert!(keys.iter().any(|k| k.step_bucket.is_none()
            && k.request_kind.as_deref() == Some("turn")
            && k.subagent_kind.as_deref() == Some("thread_spawn")));
        assert!(keys.iter().any(|k| k.request_kind.is_none()
            && k.subagent_kind.as_deref() == Some("thread_spawn")
            && k.expected_resume == Some(true)
            && k.workflow_profile_id.as_deref() == Some(CODEX_NATIVE_PROFILE)));
        assert!(keys.iter().any(|k| k.workflow_profile_id.as_deref()
            == Some(CODEX_NATIVE_PROFILE)
            && k.subagent_kind.is_none()
            && k.model_pool.is_none()));
    }

    #[test]
    fn canonical_profile_named_codex_native_uses_agentinfer_columns() {
        let mut decision = ProgramDecisionState::new(
            "session".into(),
            "hash".into(),
            None,
            ContextTokens::estimated(1),
            Instant::now(),
        );
        decision.workflow_profile_id = Some(CODEX_NATIVE_PROFILE.to_string());
        decision.workflow_schema = WorkflowSchema::CanonicalAgenticContext;
        decision.agent_role = Some("subagent".into());
        decision.spawn_reason = Some("explore".into());
        decision.expected_resume = true;
        decision.step_id = 0;
        let config = PredictionProfileConfig {
            step_bucket_size: 1,
            ..PredictionProfileConfig::default()
        };
        let keys = keys_for_decision(&decision, "pool", &config);
        assert_eq!(keys[0].agent_role.as_deref(), Some("subagent"));
        assert_eq!(keys[0].spawn_reason.as_deref(), Some("explore"));
        assert!(keys[0].subagent_kind.is_none());
        assert!(keys[0].request_kind.is_none());
        assert!(keys.iter().any(|k| k.spawn_reason.is_none()
            && k.agent_role.as_deref() == Some("subagent")
            && k.workflow_profile_id.as_deref() == Some(CODEX_NATIVE_PROFILE)));
    }
}
