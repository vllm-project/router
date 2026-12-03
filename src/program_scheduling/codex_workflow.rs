//! Codex-native workflow facts for return-time prediction.
//!
//! This is an independent key contract for Codex traffic. It is not a
//! compatibility layer for AgentInfer and does not map Codex tokens into
//! `agent_role` / `spawn_reason` or synthesize `agentic_context`.
//!
//! Single ingress note: workflow fields are read only from the turn-metadata
//! payload. There is no fallback to `x-openai-subagent`, no
//! `vllm_xargs.codex_workflow` body mirror, and no alias such as
//! `collab_spawn` for `thread_spawn`. Missing or unknown wire values leave
//! the field unset instead of borrowing another schema's values.
//!
//! Source of truth (openai/codex, `codex-rs`):
//! - `CodexResponsesMetadata` — blob `x-codex-turn-metadata`
//!   (`request_kind`, `subagent_kind`, `parent_thread_id`, `compaction`, …).
//! - `CodexResponsesRequestKind` — `turn` | `prewarm` | `compaction` | `memory`.
//! - `SubAgentSource::kind` — `review` | `compact` | `thread_spawn` |
//!   `memory_consolidation` | …

use crate::request_identity::{
    read_nonempty_header, IdentityError, CODEX_SESSION_HEADER, CODEX_TURN_METADATA_HEADER,
    CODEX_VERSION_HEADER,
};
use http::HeaderMap;
use serde_json::{Map as JsonMap, Value as JsonValue};

/// Profile id that selects the Codex-native key space and backoff order.
pub(crate) const CODEX_NATIVE_PROFILE: &str = "codex-native";

/// Codex wire facts used for the identity overlay and prediction keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodexWorkflowRecord {
    /// Codex `session-id` (identity gate; already resolved by the caller).
    pub session_id: String,
    /// Turn-metadata `parent_thread_id` (`SubAgentSource::ThreadSpawn` lineage).
    pub parent_thread_id: Option<String>,
    /// Turn-metadata `subagent_kind` ← `SubAgentSource::kind()`.
    pub subagent_kind: Option<String>,
    /// Turn-metadata `request_kind` ← `CodexResponsesRequestKind::metadata`.
    pub request_kind: Option<String>,
    /// Turn-metadata `compaction.phase` (`CompactionTurnMetadata.phase`).
    pub compaction_phase: Option<String>,
    /// Turn-metadata `compaction.reason` (`CompactionTurnMetadata.reason`).
    pub compaction_reason: Option<String>,
    /// HTTP `x-codex-version` (profile pin). Absent means no version pin.
    pub codex_version: Option<String>,
}

/// Codex-native prediction / identity key fields (not AgentInfer names).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodexPredictionFields {
    /// -> `ReturnTimeKey.subagent_kind` (Codex role-like token).
    pub subagent_kind: Option<String>,
    /// -> `ReturnTimeKey.request_kind` (Codex stage-like token).
    pub request_kind: Option<String>,
    /// -> `blocks_parent`. Only a ThreadSpawn child with `parent_thread_id`.
    pub blocks_parent: bool,
    /// -> `expected_resume`. Non-Turn kinds do not resume by default.
    pub expected_resume: bool,
    /// -> `step_id` / `step_bucket`. Always unset; the scheduler owns steps.
    pub step_id: Option<u64>,
}

impl CodexWorkflowRecord {
    /// Resolve the single Codex ingress: turn metadata plus the version header.
    pub(crate) fn resolve(headers: Option<&HeaderMap>) -> Result<Option<Self>, IdentityError> {
        let Some(headers) = headers else {
            return Ok(None);
        };
        let Some(session_id) = read_nonempty_header(headers, CODEX_SESSION_HEADER)? else {
            return Ok(None);
        };
        let mut record = CodexWorkflowRecord {
            session_id,
            parent_thread_id: None,
            subagent_kind: None,
            request_kind: None,
            compaction_phase: None,
            compaction_reason: None,
            codex_version: read_nonempty_header(headers, CODEX_VERSION_HEADER)?,
        };
        if let Some(turn_metadata) = read_nonempty_header(headers, CODEX_TURN_METADATA_HEADER)? {
            apply_turn_metadata_json(&mut record, &turn_metadata);
        }
        Ok(Some(record))
    }

    pub(crate) fn profile_version(&self) -> Option<String> {
        pin_codex_profile_version(self.codex_version.as_deref())
    }

    pub(crate) fn prediction_fields(&self) -> CodexPredictionFields {
        let subagent_kind = self.subagent_kind.clone();
        let request_kind = if self.request_kind.as_deref() == Some("compaction") {
            self.compaction_reason
                .clone()
                .or_else(|| self.compaction_phase.clone())
                .or_else(|| self.request_kind.clone())
        } else {
            self.request_kind.clone()
        };
        let blocks_parent = self.is_thread_spawn_child();
        let expected_resume = match self.request_kind.as_deref() {
            Some("prewarm" | "compaction" | "memory") => false,
            Some("turn") | None => true,
            Some(_) => true,
        };
        CodexPredictionFields {
            subagent_kind,
            request_kind,
            blocks_parent,
            expected_resume,
            step_id: None,
        }
    }

    fn is_thread_spawn_child(&self) -> bool {
        self.parent_thread_id.is_some()
            && matches!(self.subagent_kind.as_deref(), Some("thread_spawn"))
    }
}

fn apply_turn_metadata_json(record: &mut CodexWorkflowRecord, text: &str) {
    let Ok(value) = serde_json::from_str::<JsonValue>(text) else {
        return;
    };
    let Some(map) = value.as_object() else {
        return;
    };
    take_string(map, "request_kind", &mut record.request_kind);
    take_string(map, "subagent_kind", &mut record.subagent_kind);
    take_string(map, "parent_thread_id", &mut record.parent_thread_id);
    if let Some(compaction) = map.get("compaction").and_then(JsonValue::as_object) {
        take_string(compaction, "phase", &mut record.compaction_phase);
        take_string(compaction, "reason", &mut record.compaction_reason);
    }
}

fn take_string(map: &JsonMap<String, JsonValue>, key: &str, slot: &mut Option<String>) {
    if slot.is_some() {
        return;
    }
    if let Some(value) = map.get(key).and_then(JsonValue::as_str) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            *slot = Some(trimmed.to_string());
        }
    }
}

fn pin_codex_profile_version(raw: Option<&str>) -> Option<String> {
    let raw = raw.map(str::trim).filter(|v| !v.is_empty())?;
    let mut parts = raw.split('.');
    match (parts.next(), parts.next()) {
        (Some(major), Some(minor))
            if !major.is_empty()
                && major.len() <= 8
                && !minor.is_empty()
                && minor.len() <= 8
                && major.chars().all(|c| c.is_ascii_alphanumeric())
                && minor.chars().all(|c| c.is_ascii_alphanumeric()) =>
        {
            Some(format!("{major}.{minor}"))
        }
        _ if raw.len() <= 16
            && raw
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-') =>
        {
            Some(raw.to_string())
        }
        _ => None,
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use http::HeaderMap;

    #[test]
    fn parses_rich_turn_metadata_into_prediction_fields() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_VERSION_HEADER, "0.173.0".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            concat!(
                r#"{"request_kind":"turn","subagent_kind":"thread_spawn","#,
                r#""parent_thread_id":"parent-thread"}"#
            )
            .parse()
            .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers))
            .unwrap()
            .unwrap();
        assert_eq!(record.subagent_kind.as_deref(), Some("thread_spawn"));
        assert_eq!(record.parent_thread_id.as_deref(), Some("parent-thread"));

        let fields = record.prediction_fields();
        assert_eq!(fields.subagent_kind.as_deref(), Some("thread_spawn"));
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
        assert!(fields.blocks_parent);
        assert!(fields.expected_resume);
        assert!(fields.step_id.is_none());
        assert_eq!(record.profile_version().as_deref(), Some("0.173"));
    }

    #[test]
    fn header_only_aliases_do_not_fill_prediction_fields() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(
            "x-openai-subagent".parse().unwrap(),
            "collab_spawn".parse().unwrap(),
        );
        headers.insert(
            "x-codex-parent-thread-id".parse().unwrap(),
            "parent-thread".parse().unwrap(),
        );
        headers.insert("version".parse().unwrap(), "0.169.0".parse().unwrap());
        let record = CodexWorkflowRecord::resolve(Some(&headers))
            .unwrap()
            .unwrap();
        assert!(record.subagent_kind.is_none());
        assert!(record.parent_thread_id.is_none());
        assert!(record.profile_version().is_none());
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert!(!fields.blocks_parent);
    }

    #[test]
    fn compaction_kind_disables_resume_and_uses_compaction_stage() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            concat!(
                r#"{"request_kind":"compaction","subagent_kind":"compact","#,
                r#""compaction":{"phase":"summarize","reason":"context_limit"}}"#
            )
            .parse()
            .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers))
            .unwrap()
            .unwrap();
        let fields = record.prediction_fields();
        assert_eq!(fields.subagent_kind.as_deref(), Some("compact"));
        assert_eq!(fields.request_kind.as_deref(), Some("context_limit"));
        assert!(!fields.expected_resume);
        assert!(!fields.blocks_parent);
        assert!(fields.step_id.is_none());
    }

    #[test]
    fn main_thread_without_optional_metadata_stays_sparse_but_valid() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        let record = CodexWorkflowRecord::resolve(Some(&headers))
            .unwrap()
            .unwrap();
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert!(fields.request_kind.is_none());
        assert!(!fields.blocks_parent);
        assert!(fields.expected_resume);
        assert!(fields.step_id.is_none());
        assert!(record.profile_version().is_none());
    }

    #[test]
    fn non_codex_fields_do_not_fill_prediction_fields() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            r#"{"request_kind":"turn","agent_name":"/root","thread_source":"user","turn_trigger":"delegate","window_number":12}"#
                .parse()
                .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers))
            .unwrap()
            .unwrap();
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
    }
}
