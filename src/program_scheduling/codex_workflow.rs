//! Codex-native workflow facts for return-time prediction.
//!
//! # Source of truth (openai/codex)
//!
//! Wire fields are defined in Codex `codex-rs`, not invented here:
//!
//! - [`CodexResponsesMetadata`](https://github.com/openai/codex/blob/main/codex-rs/core/src/responses_metadata.rs)
//!   — canonical blob `client_metadata["x-codex-turn-metadata"]` / header
//!   `x-codex-turn-metadata` (`request_kind`, `subagent_kind`, `thread_source`,
//!   `agent_name`, `turn_trigger`, `window_number`, `compaction`, …).
//! - [`CodexResponsesRequestKind`](https://github.com/openai/codex/blob/main/codex-rs/core/src/responses_metadata.rs)
//!   — `turn` | `prewarm` | `compaction` | `memory`.
//! - [`SubAgentSource::kind`](https://github.com/openai/codex/blob/main/codex-rs/protocol/src/protocol.rs)
//!   — metadata `subagent_kind`: `review` | `compact` | `thread_spawn` |
//!   `memory_consolidation` | …
//! - Parent lineage header/metadata: `x-codex-parent-thread-id` /
//!   `parent_thread_id`.
//!
//! `x-openai-subagent` may still appear on the wire (Codex
//! `subagent_header_value`, e.g. `collab_spawn` for ThreadSpawn), but this
//! module does **not** use it for prediction keys or `blocks_parent`. Only
//! metadata `subagent_kind` is canonical for those decisions.
//!
//! This module does **not** synthesize `vllm_xargs.agentic_context` and does not
//! invent SWE role/spawn vocabularies.
//!
//! # Prediction key dimensions
//!
//! Codex uses **its own** `ReturnTimeKey` columns (`subagent_kind`,
//! `request_kind`, plus shared `blocks_parent` / `expected_resume` /
//! `step_bucket`), not AgentInfer's `agent_role` / `spawn_reason`. Histogram /
//! EU math is shared; the key schema for `workflow_profile_id=codex-native` is
//! Codex-native (see [`CodexWorkflowRecord::prediction_fields`]).
//! `blocks_parent` / `expected_resume` are **derived** from Codex enums/lineage;
//! they are not separate Codex header names.

use crate::request_identity::{
    read_nonempty_header, IdentityError, CODEX_PARENT_THREAD_HEADER, CODEX_SESSION_HEADER,
    CODEX_SUBAGENT_HEADER, CODEX_THREAD_HEADER, CODEX_TURN_METADATA_HEADER, CODEX_VERSION_HEADER,
};
use http::HeaderMap;
use serde_json::{Map as JsonMap, Value as JsonValue};

/// Profile id that selects the Codex-native key space and backoff order.
pub(crate) const CODEX_NATIVE_PROFILE: &str = "codex-native";

/// Default profile version when Codex does not send a usable version header.
pub(crate) const CODEX_NATIVE_PROFILE_VERSION: &str = "1";

/// Codex wire facts used for Program identity overlay + prediction keys.
///
/// Field comments cite the Codex symbol / JSON key. Unused-in-key lineage ids
/// are still parsed when present so identity/debug can inspect the same blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodexWorkflowRecord {
    /// Codex `session_id` / HTTP `session-id`.
    pub session_id: String,
    /// Codex `thread_id` / HTTP `thread-id`.
    pub thread_id: Option<String>,
    /// Codex `parent_thread_id` / HTTP `x-codex-parent-thread-id`
    /// (`SubAgentSource::ThreadSpawn` lineage).
    pub parent_thread_id: Option<String>,
    /// HTTP `x-openai-subagent` (Codex `subagent_header_value`). Parsed for
    /// observability only; **not** a prediction-key source.
    pub subagent: Option<String>,
    /// Turn-metadata `subagent_kind` ← `SubAgentSource::kind()`
    /// (`review` / `compact` / `thread_spawn` / `memory_consolidation` / …).
    /// Canonical role-like prediction key.
    pub subagent_kind: Option<String>,
    /// Turn-metadata `thread_source` ← Codex `ThreadSource`
    /// (`user` / `subagent` / `guardian_review` / `memory_consolidation` / …).
    pub thread_source: Option<String>,
    /// Turn-metadata `agent_name` (CodexResponsesMetadata.agent_name).
    pub agent_name: Option<String>,
    /// Turn-metadata `request_kind` ← `CodexResponsesRequestKind::metadata`
    /// (`turn` / `prewarm` / `compaction` / `memory`).
    pub request_kind: Option<String>,
    /// Turn-metadata `turn_trigger` (app-server `turn/start` latch).
    pub turn_trigger: Option<String>,
    /// Turn-metadata `compaction.phase` (`CompactionTurnMetadata.phase`).
    pub compaction_phase: Option<String>,
    /// Turn-metadata `compaction.reason` (`CompactionTurnMetadata.reason`).
    pub compaction_reason: Option<String>,
    /// Turn-metadata `window_number` — Codex context-window ordinal (step analog).
    pub window_number: Option<u64>,
    /// Turn-metadata `parent_turn_id` (lineage; not a ReturnTimeKey column).
    pub parent_turn_id: Option<String>,
    /// Turn-metadata `root_turn_id` (lineage; not a ReturnTimeKey column).
    pub root_turn_id: Option<String>,
    /// Turn-metadata `turn_id` (lineage; not a ReturnTimeKey column).
    pub turn_id: Option<String>,
    /// Turn-metadata `sandbox_mode` (parsed; not currently keyed).
    pub sandbox_mode: Option<String>,
    /// HTTP `x-codex-version` (profile pin).
    pub codex_version: Option<String>,
}

/// Codex-native prediction / identity key fields (not AgentInfer names).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodexPredictionFields {
    /// → `ReturnTimeKey.subagent_kind` (metadata only; never header fallback).
    pub subagent_kind: Option<String>,
    /// → `ReturnTimeKey.request_kind` (Codex stage-like token).
    pub request_kind: Option<String>,
    /// → `blocks_parent`. Derived: parent thread + metadata
    /// `subagent_kind=thread_spawn` only.
    pub blocks_parent: bool,
    /// → `expected_resume`. Derived: Codex `request_kind` is Turn (or absent)
    /// vs non-Turn kinds `prewarm` / `compaction` / `memory`.
    pub expected_resume: bool,
    /// → `step_id` / `step_bucket`. Left unset so the scheduler auto-increments
    /// (do not pin Codex `window_number`).
    pub step_id: Option<u64>,
}

impl CodexWorkflowRecord {
    /// Resolve body `vllm_xargs.codex_workflow` (wins) over Codex headers.
    pub(crate) fn resolve(
        headers: Option<&HeaderMap>,
        request_object: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<Option<Self>, IdentityError> {
        let body = body_codex_workflow(request_object)?;
        let header = headers_codex_workflow(headers)?;
        match (body, header) {
            (Some(body), Some(header)) => Ok(Some(merge_body_over_headers(header, body))),
            (Some(body), None) => Ok(Some(finalize(body))),
            (None, Some(header)) => Ok(Some(finalize(header))),
            (None, None) => Ok(None),
        }
    }

    pub(crate) fn profile_version(&self) -> String {
        pin_codex_profile_version(self.codex_version.as_deref())
    }

    /// Map Codex wire facts onto **Codex-native** prediction key columns.
    ///
    /// Histogram/EU algorithm is shared with AgentInfer; the key dimensions for
    /// `codex-native` are not AgentInfer's `agent_role` / `spawn_reason`.
    ///
    /// | Codex key column | Codex source (priority) |
    /// | --- | --- |
    /// | `subagent_kind` | metadata `subagent_kind` only (**not** `x-openai-subagent`, **not** `agent_name`, **not** `thread_source`) |
    /// | `request_kind` | `request_kind`, or compaction.reason/phase when kind is compaction (**not** `turn_trigger`) |
    /// | `blocks_parent` | `parent_thread_id` + metadata `subagent_kind=thread_spawn` |
    /// | `expected_resume` | `request_kind` is Turn/absent |
    /// | `step_id` | left unset (scheduler auto-increments; **not** `window_number`) |
    ///
    /// Do **not** fall back to `x-openai-subagent` (`collab_spawn`, …): that
    /// header is a parallel Codex encoding with different tokens and would
    /// split histogram buckets. Do **not** fall back to `agent_name`: Codex
    /// stores the canonical agent *path* there (`/root`, `/root/worker`, …).
    ///
    /// Codex references: `responses_metadata.rs`, `protocol.rs` (`SubAgentSource`).
    pub(crate) fn prediction_fields(&self) -> CodexPredictionFields {
        // Metadata kind only — main root thread / header-only traffic stays None.
        let subagent_kind = self.subagent_kind.clone();
        // Stage-like = CodexResponsesRequestKind (+ compaction subtype), not launch modality.
        let request_kind = if self.request_kind.as_deref() == Some("compaction") {
            first_present(&[
                self.compaction_reason.as_deref(),
                self.compaction_phase.as_deref(),
                self.request_kind.as_deref(),
            ])
        } else {
            self.request_kind.clone()
        };
        let blocks_parent = self.is_thread_spawn_child();
        let expected_resume = match self.request_kind.as_deref() {
            // CodexResponsesRequestKind::{Prewarm,Compaction,Memory} — non-Turn kinds.
            Some("prewarm" | "compaction" | "memory") => false,
            // Turn, absent, or unknown future kinds: treat as interactive sampling.
            Some("turn") | None => true,
            Some(_) => true,
        };
        CodexPredictionFields {
            subagent_kind,
            request_kind,
            blocks_parent,
            expected_resume,
            // Do not pin window_number; let the scheduler auto-increment step.
            step_id: None,
        }
    }

    /// Codex ThreadSpawn child: metadata `subagent_kind=thread_spawn` + parent.
    /// Does not treat header `x-openai-subagent=collab_spawn` as equivalent.
    fn is_thread_spawn_child(&self) -> bool {
        self.parent_thread_id.is_some()
            && matches!(self.subagent_kind.as_deref(), Some("thread_spawn"))
    }
}

#[derive(Debug, Clone, Default)]
struct RawCodexWorkflow {
    session_id: Option<String>,
    thread_id: Option<String>,
    parent_thread_id: Option<String>,
    subagent: Option<String>,
    subagent_kind: Option<String>,
    thread_source: Option<String>,
    agent_name: Option<String>,
    request_kind: Option<String>,
    turn_trigger: Option<String>,
    compaction_phase: Option<String>,
    compaction_reason: Option<String>,
    window_number: Option<u64>,
    parent_turn_id: Option<String>,
    root_turn_id: Option<String>,
    turn_id: Option<String>,
    sandbox_mode: Option<String>,
    codex_version: Option<String>,
}

fn body_codex_workflow(
    request_object: Option<&JsonMap<String, JsonValue>>,
) -> Result<Option<RawCodexWorkflow>, IdentityError> {
    let Some(request) = request_object else {
        return Ok(None);
    };
    let Some(xargs) = request.get("vllm_xargs").and_then(JsonValue::as_object) else {
        return Ok(None);
    };
    let Some(raw) = xargs.get("codex_workflow") else {
        return Ok(None);
    };
    let object = match raw {
        JsonValue::Object(map) => map,
        JsonValue::String(text) => {
            let parsed: JsonValue = serde_json::from_str(text).map_err(|err| {
                IdentityError(format!(
                    "vllm_xargs.codex_workflow must be JSON object: {err}"
                ))
            })?;
            return match parsed {
                JsonValue::Object(map) => parse_body_object(&map).map(Some),
                _ => Err(IdentityError(
                    "vllm_xargs.codex_workflow must be a JSON object".into(),
                )),
            };
        }
        _ => {
            return Err(IdentityError(
                "vllm_xargs.codex_workflow must be a JSON object".into(),
            ))
        }
    };
    parse_body_object(object).map(Some)
}

fn parse_body_object(map: &JsonMap<String, JsonValue>) -> Result<RawCodexWorkflow, IdentityError> {
    let mut raw = RawCodexWorkflow {
        session_id: json_string(map, "session_id")?,
        thread_id: json_string(map, "thread_id")?,
        parent_thread_id: json_string(map, "parent_thread_id")?,
        subagent: json_string(map, "subagent")?,
        subagent_kind: json_string(map, "subagent_kind")?,
        thread_source: json_string(map, "thread_source")?,
        agent_name: json_string(map, "agent_name")?,
        request_kind: json_string(map, "request_kind")?,
        turn_trigger: json_string(map, "turn_trigger")?,
        compaction_phase: json_string(map, "compaction_phase")?,
        compaction_reason: json_string(map, "compaction_reason")?,
        window_number: json_u64(map, "window_number")?,
        parent_turn_id: json_string(map, "parent_turn_id")?,
        root_turn_id: json_string(map, "root_turn_id")?,
        turn_id: json_string(map, "turn_id")?,
        sandbox_mode: json_string(map, "sandbox_mode")?,
        codex_version: json_string(map, "codex_version")?,
    };
    // Nested `compaction: { phase, reason }` mirrors Codex turn-metadata shape.
    if let Some(compaction) = map.get("compaction").and_then(JsonValue::as_object) {
        if raw.compaction_phase.is_none() {
            raw.compaction_phase = json_string(compaction, "phase")?;
        }
        if raw.compaction_reason.is_none() {
            raw.compaction_reason = json_string(compaction, "reason")?;
        }
    }
    Ok(raw)
}

fn headers_codex_workflow(
    headers: Option<&HeaderMap>,
) -> Result<Option<RawCodexWorkflow>, IdentityError> {
    let Some(headers) = headers else {
        return Ok(None);
    };
    let Some(session_id) = read_nonempty_header(headers, CODEX_SESSION_HEADER)? else {
        return Ok(None);
    };
    let mut raw = RawCodexWorkflow {
        session_id: Some(session_id),
        thread_id: read_nonempty_header(headers, CODEX_THREAD_HEADER)?,
        parent_thread_id: read_nonempty_header(headers, CODEX_PARENT_THREAD_HEADER)?,
        subagent: read_nonempty_header(headers, CODEX_SUBAGENT_HEADER)?,
        ..RawCodexWorkflow::default()
    };
    let version = match read_nonempty_header(headers, CODEX_VERSION_HEADER)? {
        Some(version) => Some(version),
        None => read_nonempty_header(headers, "version")?,
    };
    raw.codex_version = version;

    if let Some(turn_metadata) = read_nonempty_header(headers, CODEX_TURN_METADATA_HEADER)? {
        apply_turn_metadata_json(&mut raw, &turn_metadata);
    }
    Ok(Some(raw))
}

fn apply_turn_metadata_json(raw: &mut RawCodexWorkflow, text: &str) {
    let Ok(value) = serde_json::from_str::<JsonValue>(text) else {
        return;
    };
    let Some(map) = value.as_object() else {
        return;
    };
    take_string(map, "request_kind", &mut raw.request_kind);
    take_string(map, "subagent_kind", &mut raw.subagent_kind);
    take_string(map, "thread_source", &mut raw.thread_source);
    take_string(map, "agent_name", &mut raw.agent_name);
    take_string(map, "turn_trigger", &mut raw.turn_trigger);
    take_string(map, "parent_turn_id", &mut raw.parent_turn_id);
    take_string(map, "root_turn_id", &mut raw.root_turn_id);
    take_string(map, "turn_id", &mut raw.turn_id);
    take_string(map, "sandbox_mode", &mut raw.sandbox_mode);
    // parent_thread_id may also appear inside turn-metadata; prefer header if already set.
    if raw.parent_thread_id.is_none() {
        take_string(map, "parent_thread_id", &mut raw.parent_thread_id);
    }
    if raw.thread_id.is_none() {
        take_string(map, "thread_id", &mut raw.thread_id);
    }
    if let Some(num) = map.get("window_number").and_then(json_number_as_u64) {
        raw.window_number = Some(num);
    }
    if let Some(compaction) = map.get("compaction").and_then(JsonValue::as_object) {
        take_string(compaction, "phase", &mut raw.compaction_phase);
        take_string(compaction, "reason", &mut raw.compaction_reason);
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

fn json_number_as_u64(value: &JsonValue) -> Option<u64> {
    match value {
        JsonValue::Number(num) => num.as_u64(),
        JsonValue::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

fn merge_body_over_headers(
    mut base: RawCodexWorkflow,
    body: RawCodexWorkflow,
) -> CodexWorkflowRecord {
    overlay(&mut base.session_id, body.session_id);
    overlay(&mut base.thread_id, body.thread_id);
    overlay(&mut base.parent_thread_id, body.parent_thread_id);
    overlay(&mut base.subagent, body.subagent);
    overlay(&mut base.subagent_kind, body.subagent_kind);
    overlay(&mut base.thread_source, body.thread_source);
    overlay(&mut base.agent_name, body.agent_name);
    overlay(&mut base.request_kind, body.request_kind);
    overlay(&mut base.turn_trigger, body.turn_trigger);
    overlay(&mut base.compaction_phase, body.compaction_phase);
    overlay(&mut base.compaction_reason, body.compaction_reason);
    overlay(&mut base.window_number, body.window_number);
    overlay(&mut base.parent_turn_id, body.parent_turn_id);
    overlay(&mut base.root_turn_id, body.root_turn_id);
    overlay(&mut base.turn_id, body.turn_id);
    overlay(&mut base.sandbox_mode, body.sandbox_mode);
    overlay(&mut base.codex_version, body.codex_version);
    finalize(base)
}

fn overlay<T>(slot: &mut Option<T>, incoming: Option<T>) {
    if incoming.is_some() {
        *slot = incoming;
    }
}

fn finalize(raw: RawCodexWorkflow) -> CodexWorkflowRecord {
    CodexWorkflowRecord {
        session_id: raw.session_id.unwrap_or_default(),
        thread_id: raw.thread_id,
        parent_thread_id: raw.parent_thread_id,
        subagent: raw.subagent,
        subagent_kind: raw.subagent_kind,
        thread_source: raw.thread_source,
        agent_name: raw.agent_name,
        request_kind: raw.request_kind,
        turn_trigger: raw.turn_trigger,
        compaction_phase: raw.compaction_phase,
        compaction_reason: raw.compaction_reason,
        window_number: raw.window_number,
        parent_turn_id: raw.parent_turn_id,
        root_turn_id: raw.root_turn_id,
        turn_id: raw.turn_id,
        sandbox_mode: raw.sandbox_mode,
        codex_version: raw.codex_version,
    }
}

fn first_present(values: &[Option<&str>]) -> Option<String> {
    values.iter().find_map(|value| value.map(str::to_string))
}

fn pin_codex_profile_version(raw: Option<&str>) -> String {
    let Some(raw) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return CODEX_NATIVE_PROFILE_VERSION.to_string();
    };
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
            format!("{major}.{minor}")
        }
        _ if raw.len() <= 16
            && raw
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-') =>
        {
            raw.to_string()
        }
        _ => CODEX_NATIVE_PROFILE_VERSION.to_string(),
    }
}

fn json_string(
    map: &JsonMap<String, JsonValue>,
    key: &str,
) -> Result<Option<String>, IdentityError> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(value)) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        Some(_) => Err(IdentityError(format!(
            "vllm_xargs.codex_workflow.{key} must be a string"
        ))),
    }
}

fn json_u64(map: &JsonMap<String, JsonValue>, key: &str) -> Result<Option<u64>, IdentityError> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(num)) => num.as_u64().map(Some).ok_or_else(|| {
            IdentityError(format!(
                "vllm_xargs.codex_workflow.{key} must be a non-negative integer"
            ))
        }),
        Some(JsonValue::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                trimmed.parse::<u64>().map(Some).map_err(|_| {
                    IdentityError(format!(
                        "vllm_xargs.codex_workflow.{key} must be a non-negative integer"
                    ))
                })
            }
        }
        Some(_) => Err(IdentityError(format!(
            "vllm_xargs.codex_workflow.{key} must be a non-negative integer"
        ))),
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
        headers.insert(CODEX_THREAD_HEADER, "child-thread".parse().unwrap());
        headers.insert(CODEX_PARENT_THREAD_HEADER, "parent-thread".parse().unwrap());
        headers.insert(CODEX_SUBAGENT_HEADER, "collab_spawn".parse().unwrap());
        headers.insert(CODEX_VERSION_HEADER, "0.173.0".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            concat!(
                r#"{"request_kind":"turn","subagent_kind":"thread_spawn","#,
                r#""thread_source":"subagent","agent_name":"explorer","#,
                r#""turn_trigger":"delegate","window_number":12,"#,
                r#""parent_turn_id":"pt1","root_turn_id":"rt1"}"#
            )
            .parse()
            .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers), None)
            .unwrap()
            .unwrap();
        assert_eq!(record.subagent.as_deref(), Some("collab_spawn"));
        assert_eq!(record.subagent_kind.as_deref(), Some("thread_spawn"));
        assert_eq!(record.thread_source.as_deref(), Some("subagent"));
        assert_eq!(record.agent_name.as_deref(), Some("explorer"));
        assert_eq!(record.turn_trigger.as_deref(), Some("delegate"));
        assert_eq!(record.window_number, Some(12));

        let fields = record.prediction_fields();
        // Role from metadata subagent_kind only; header collab_spawn is ignored.
        assert_eq!(fields.subagent_kind.as_deref(), Some("thread_spawn"));
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
        assert!(fields.blocks_parent);
        assert!(fields.expected_resume);
        assert!(fields.step_id.is_none());
        assert_eq!(record.turn_trigger.as_deref(), Some("delegate"));
        assert_eq!(record.window_number, Some(12));
        assert_eq!(record.profile_version(), "0.173");
    }

    #[test]
    fn openai_subagent_header_is_not_a_prediction_fallback() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_THREAD_HEADER, "child".parse().unwrap());
        headers.insert(CODEX_PARENT_THREAD_HEADER, "lead".parse().unwrap());
        headers.insert(CODEX_SUBAGENT_HEADER, "collab_spawn".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            r#"{"request_kind":"turn"}"#.parse().unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers), None)
            .unwrap()
            .unwrap();
        assert_eq!(record.subagent.as_deref(), Some("collab_spawn"));
        assert!(record.subagent_kind.is_none());
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert!(!fields.blocks_parent);
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
    }

    #[test]
    fn compaction_kind_disables_resume_and_uses_compaction_stage() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_SUBAGENT_HEADER, "compact".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            concat!(
                r#"{"request_kind":"compaction","subagent_kind":"compact","#,
                r#""thread_source":"subagent","#,
                r#""compaction":{"phase":"summarize","reason":"context_limit"},"#,
                r#""window_number":3}"#
            )
            .parse()
            .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers), None)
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
    fn body_overrides_preserve_codex_field_names_only() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_SUBAGENT_HEADER, "collab_spawn".parse().unwrap());
        let body = serde_json::json!({
            "vllm_xargs": {
                "codex_workflow": {
                    "session_id": "s1",
                    "subagent": "review",
                    "subagent_kind": "review",
                    "thread_source": "subagent",
                    "request_kind": "turn",
                    "turn_trigger": "slash_review",
                    "window_number": 4
                }
            }
        });
        let object = body.as_object().unwrap();
        let record = CodexWorkflowRecord::resolve(Some(&headers), Some(object))
            .unwrap()
            .unwrap();
        assert_eq!(record.subagent.as_deref(), Some("review"));
        assert_eq!(record.subagent_kind.as_deref(), Some("review"));
        let fields = record.prediction_fields();
        assert_eq!(fields.subagent_kind.as_deref(), Some("review"));
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
        assert_eq!(record.turn_trigger.as_deref(), Some("slash_review"));
        assert!(fields.step_id.is_none());
    }

    #[test]
    fn main_thread_without_optional_metadata_stays_sparse_but_valid() {
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_THREAD_HEADER, "t1".parse().unwrap());
        let record = CodexWorkflowRecord::resolve(Some(&headers), None)
            .unwrap()
            .unwrap();
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert!(fields.request_kind.is_none());
        assert!(!fields.blocks_parent);
        assert!(fields.expected_resume);
        assert!(fields.step_id.is_none());
    }

    #[test]
    fn agent_name_path_is_not_used_as_subagent_kind() {
        // Codex root sessions default agent_name to the path "/root".
        let mut headers = HeaderMap::new();
        headers.insert(CODEX_SESSION_HEADER, "s1".parse().unwrap());
        headers.insert(CODEX_THREAD_HEADER, "t1".parse().unwrap());
        headers.insert(
            CODEX_TURN_METADATA_HEADER,
            r#"{"request_kind":"turn","agent_name":"/root","thread_source":"user"}"#
                .parse()
                .unwrap(),
        );
        let record = CodexWorkflowRecord::resolve(Some(&headers), None)
            .unwrap()
            .unwrap();
        assert_eq!(record.agent_name.as_deref(), Some("/root"));
        let fields = record.prediction_fields();
        assert!(fields.subagent_kind.is_none());
        assert_eq!(fields.request_kind.as_deref(), Some("turn"));
    }
}
