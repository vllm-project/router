//! Routing keys shared by Program placement and load balancing.
//! A routing key may use request content even when no stable identity exists.

mod fbi;
pub(crate) use fbi::fbi_hash;

use crate::request_identity::{framework_session_header, RequestHeaders};
use http::HeaderMap;
use serde::Deserialize;
use serde_json::Value;
use tracing::debug;

/// HTTP header names to check for session ID (case-insensitive, checked in order)
pub(crate) const SESSION_HEADER_NAMES: &[&str] = &[
    "x-session-id",
    "x-user-id",
    "x-tenant-id",
    "x-correlation-id", // per-session — check before per-request
    "x-request-id",
    "x-trace-id",
];

/// Framework sessions take priority for Program placement. If absent, use
/// the ordinary routing key, which can also use user headers or request content.
pub(crate) fn consistent_hash_request_key(
    headers: Option<&HeaderMap>,
    request: Option<&Value>,
) -> String {
    if let Some(headers) = headers {
        if let Some((name, value)) = framework_session_header(headers) {
            return format!("header:{name}:{value}");
        }
        // The legacy map kept the last text value for each repeated header.
        // Look up just the routing headers, leaving unrelated values borrowed.
        if let Some(key) = header_key(|name| {
            headers
                .get_all(name)
                .iter()
                .rev()
                .find_map(|value| value.to_str().ok())
        }) {
            return key;
        }
    }
    let request_text = request.and_then(|request| serde_json::to_string(request).ok());
    extract_hash_key(request_text.as_deref(), None)
}

/// Extract hash key with priority: HTTP headers > body fields > request content hash
///
/// Priority order:
/// 1. HTTP Headers: x-session-id, x-user-id, x-tenant-id, x-correlation-id, x-request-id, x-trace-id
/// 2. Body: session_params.session_id (nested)
/// 3. Body: user field (OpenAI format)
/// 4. Body: session_id (legacy)
/// 5. Body: user_id (legacy)
/// 6. Fallback: hash of request body (long) or raw text (short)
pub(crate) fn extract_hash_key(
    request_text: Option<&str>,
    headers: Option<&RequestHeaders>,
) -> String {
    // 1. First priority: HTTP headers
    if let Some(hdrs) = headers {
        if let Some(key) = extract_hash_key_from_headers(hdrs) {
            return key;
        }
    }

    // 2. Second priority: Body fields
    if let Some(key) = extract_hash_key_from_body(request_text) {
        return key;
    }

    // 3. Final fallback: hash of request body
    let text = request_text.unwrap_or("");
    if text.len() > 100 {
        format!("request_hash:{:016x}", fbi_hash(text))
    } else {
        format!("request:{}", text)
    }
}

/// Extract a raw session identifier (the *value* only, without any prefix) from
/// HTTP headers or request body.
///
/// Unlike [`extract_hash_key`], this does NOT fall back to hashing the request
/// body when no explicit session/user identifier is present; it returns `None`
/// instead. This is used by load-balancing policies (e.g.
/// `sticky_least_loaded`) that need a stable, externally-addressable
/// session id so that a matching `finish_session(session_id)` call can later
/// release the session.
///
/// Lookup order mirrors [`extract_hash_key`]:
/// 1. HTTP headers: x-session-id, x-user-id, x-tenant-id, x-correlation-id, x-request-id, x-trace-id
/// 2. Body: session_params.session_id (nested)
/// 3. Body: user (OpenAI format)
/// 4. Body: session_id (legacy)
/// 5. Body: user_id (legacy)
///
/// The body is parsed as JSON and only top-level fields are read, so body ids
/// are decoded JSON strings, the same representation as header values and
/// `/finish_session?session_id=`. Text that is not a JSON object yields `None`.
pub(crate) fn extract_session_id(
    request_text: Option<&str>,
    headers: Option<&RequestHeaders>,
) -> Option<String> {
    if let Some(hdrs) = headers {
        if let Some((_, value)) = session_header(|name| hdrs.get(name).map(String::as_str)) {
            return Some(value.to_owned());
        }
    }

    // Fields not listed here, such as messages and prompt, are skipped
    // without being allocated.
    let fields: SessionIdFields = serde_json::from_str(request_text?).ok()?;
    let nested = fields
        .session_params
        .as_ref()
        .and_then(|params| params.get("session_id"));
    session_id_value(nested)
        .or_else(|| session_id_value(fields.user.as_ref()))
        .or_else(|| session_id_value(fields.session_id.as_ref()))
        .or_else(|| session_id_value(fields.user_id.as_ref()))
}

/// Top-level request body fields that can carry a session id.
#[derive(Deserialize)]
struct SessionIdFields {
    session_params: Option<Value>,
    user: Option<Value>,
    session_id: Option<Value>,
    user_id: Option<Value>,
}

/// A non-empty string or a number; other JSON types are not session ids.
fn session_id_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Resolve explicit identities on a parsed chat request without scanning messages or tools.
/// The policy handles headers and the no-identity fallback separately.
pub(crate) fn chat_hash_key(
    chat: &crate::protocols::spec::ChatCompletionRequest,
) -> Option<String> {
    // Keep the existing chat path's blank-session check without trimming real IDs.
    if let Some(id) = session_id_value(
        chat.session_params
            .as_ref()
            .and_then(|params| params.get("session_id")),
    )
    .filter(|id| !id.trim().is_empty())
    {
        return Some(format!("session:{id}"));
    }
    if let Some(id) = chat.user.as_deref().filter(|id| !id.is_empty()) {
        return Some(format!("user:{id}"));
    }
    if let Some(id) = session_id_value(chat.other.get("session_id")) {
        return Some(format!("session:{id}"));
    }
    if let Some(id) = session_id_value(chat.other.get("user_id")) {
        return Some(format!("user:{id}"));
    }
    None
}

/// Extract hash key from HTTP headers
pub(crate) fn extract_hash_key_from_headers(headers: &RequestHeaders) -> Option<String> {
    header_key(|name| headers.get(name).map(String::as_str))
}

fn session_header<'a>(lookup: impl Fn(&str) -> Option<&'a str>) -> Option<(&'static str, &'a str)> {
    SESSION_HEADER_NAMES.iter().find_map(|&name| {
        let value = lookup(name)?;
        (!value.is_empty()).then_some((name, value))
    })
}

fn header_key<'a>(lookup: impl Fn(&str) -> Option<&'a str>) -> Option<String> {
    let (name, value) = session_header(lookup)?;
    debug!(
        "Hash key extraction: found session key in header '{}': {}",
        name, value
    );
    Some(format!("header:{name}:{value}"))
}

/// Extract hash key from request body fields
///
/// Priority: session_params.session_id > user > session_id > user_id
pub(crate) fn extract_hash_key_from_body(request_text: Option<&str>) -> Option<String> {
    let text = request_text.unwrap_or("");
    if text.is_empty() {
        return None;
    }

    // 1. Try to extract session_params.session_id first (highest priority in body)
    if let Some(session_id) = extract_nested_field_value(text, "session_params", "session_id") {
        debug!(
            "Hash key extraction: found session_params.session_id: {}",
            session_id
        );
        return Some(format!("session:{}", session_id));
    }

    // 2. Try to extract direct user field (from OpenAI ChatCompletion/Completion requests)
    if let Some(user) = extract_field_value(text, "user") {
        debug!("Hash key extraction: found user field: {}", user);
        return Some(format!("user:{}", user));
    }

    // 3. Fallback: try legacy session_id field
    if let Some(session_id) = extract_field_value(text, "session_id") {
        return Some(format!("session:{}", session_id));
    }

    // 4. Fallback: try legacy user_id field
    if let Some(user_id) = extract_field_value(text, "user_id") {
        return Some(format!("user:{}", user_id));
    }

    None
}

/// Extract nested field value like session_params.session_id from JSON text
pub(crate) fn extract_nested_field_value(
    text: &str,
    parent_field: &str,
    child_field: &str,
) -> Option<String> {
    if let Some(parent_start) = find_field_start(text, parent_field) {
        if let Some(obj_start) = text[parent_start..].find('{') {
            let obj_start_pos = parent_start + obj_start;
            if let Some(obj_content) = extract_json_object(&text[obj_start_pos..]) {
                return extract_field_value(&obj_content, child_field);
            }
        }
    }
    None
}

/// Find the start position after the colon of a field in JSON text
pub(crate) fn find_field_start(text: &str, field_name: &str) -> Option<usize> {
    let patterns = [format!("\"{}\"", field_name), format!("'{}'", field_name)];

    for pattern in &patterns {
        if let Some(field_pos) = text.find(pattern) {
            let after_field = &text[field_pos + pattern.len()..];
            for (i, ch) in after_field.char_indices() {
                if ch == ':' {
                    return Some(field_pos + pattern.len() + i + 1);
                } else if !ch.is_whitespace() {
                    break;
                }
            }
        }
    }
    None
}

/// Extract JSON object content (simple brace matching)
pub(crate) fn extract_json_object(text: &str) -> Option<String> {
    if !text.starts_with('{') {
        return None;
    }

    let mut brace_count = 0;
    let mut end_pos = 0;

    for (i, ch) in text.char_indices() {
        match ch {
            '{' => brace_count += 1,
            '}' => {
                brace_count -= 1;
                if brace_count == 0 {
                    end_pos = i + 1;
                    break;
                }
            }
            _ => {}
        }
    }

    if brace_count == 0 && end_pos > 0 {
        Some(text[0..end_pos].to_string())
    } else {
        None
    }
}

/// Extract field value from JSON-like text (simple parser)
///
/// Supports double-quoted, single-quoted, and unquoted values.
pub(crate) fn extract_field_value(text: &str, field_name: &str) -> Option<String> {
    let patterns = [
        format!("\"{}\"", field_name),
        format!("'{}'", field_name),
        field_name.to_string(),
    ];

    for pattern in &patterns {
        if let Some(field_pos) = text.find(pattern) {
            let after_field = &text[field_pos + pattern.len()..];

            // Skip whitespace and look for colon
            let mut colon_pos = None;
            for (i, ch) in after_field.char_indices() {
                if ch == ':' {
                    colon_pos = Some(i);
                    break;
                } else if !ch.is_whitespace() {
                    break;
                }
            }

            if let Some(colon_idx) = colon_pos {
                let after_colon = &after_field[colon_idx + 1..];
                let trimmed = after_colon.trim_start();

                // Extract quoted string (double or single quotes)
                if trimmed.starts_with('"') {
                    if let Some(stripped) = trimmed.strip_prefix('"') {
                        if let Some(end_quote) = stripped.find('"') {
                            return Some(stripped[..end_quote].to_string());
                        }
                    }
                } else if trimmed.starts_with('\'') {
                    if let Some(stripped) = trimmed.strip_prefix('\'') {
                        if let Some(end_quote) = stripped.find('\'') {
                            return Some(stripped[..end_quote].to_string());
                        }
                    }
                } else {
                    // Unquoted value - extract until delimiter
                    let end_pos = trimmed
                        .find(&[',', ' ', '}', ']', '\n', '\r', '\t'][..])
                        .unwrap_or(trimmed.len());
                    if end_pos > 0 {
                        return Some(trimmed[..end_pos].to_string());
                    }
                }
            }
        }
    }

    None
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::protocols::spec::ChatCompletionRequest;
    use std::collections::HashMap;

    // === extract_field_value tests ===

    #[test]
    fn test_extract_field_value_double_quoted() {
        let text = r#"{"session_id": "abc123", "prompt": "hello"}"#;
        assert_eq!(
            extract_field_value(text, "session_id"),
            Some("abc123".to_string())
        );
    }

    #[test]
    fn test_extract_field_value_single_quoted() {
        let text = r#"{'session_id': 'def456', 'prompt': 'world'}"#;
        assert_eq!(
            extract_field_value(text, "session_id"),
            Some("def456".to_string())
        );
    }

    #[test]
    fn test_extract_field_value_unquoted() {
        let text = r#"{"count": 42, "name": "test"}"#;
        assert_eq!(extract_field_value(text, "count"), Some("42".to_string()));
    }

    #[test]
    fn test_extract_field_value_missing() {
        let text = r#"{"other": "val"}"#;
        assert_eq!(extract_field_value(text, "session_id"), None);
    }

    #[test]
    fn test_extract_field_value_no_space_after_colon() {
        let text = r#"{"session_id":"compact_value"}"#;
        assert_eq!(
            extract_field_value(text, "session_id"),
            Some("compact_value".to_string())
        );
    }

    #[test]
    fn test_extract_field_value_multiple_fields() {
        let text = r#"{"user": "bob", "prompt": "hi", "session_id": "sess1"}"#;
        assert_eq!(extract_field_value(text, "user"), Some("bob".to_string()));
        assert_eq!(
            extract_field_value(text, "session_id"),
            Some("sess1".to_string())
        );
    }

    // === extract_nested_field_value tests ===

    #[test]
    fn test_extract_nested_field_value() {
        let text = r#"{"session_params": {"session_id": "nested123"}, "prompt": "hi"}"#;
        assert_eq!(
            extract_nested_field_value(text, "session_params", "session_id"),
            Some("nested123".to_string())
        );
    }

    #[test]
    fn test_extract_nested_field_value_missing_parent() {
        let text = r#"{"prompt": "hi"}"#;
        assert_eq!(
            extract_nested_field_value(text, "session_params", "session_id"),
            None
        );
    }

    #[test]
    fn test_extract_nested_field_value_missing_child() {
        let text = r#"{"session_params": {"other": "val"}, "prompt": "hi"}"#;
        assert_eq!(
            extract_nested_field_value(text, "session_params", "session_id"),
            None
        );
    }

    // === extract_json_object tests ===

    #[test]
    fn test_extract_json_object_simple() {
        let text = r#"{"key": "value"} trailing"#;
        assert_eq!(
            extract_json_object(text),
            Some(r#"{"key": "value"}"#.to_string())
        );
    }

    #[test]
    fn test_extract_json_object_nested() {
        let text = r#"{"outer": {"inner": "val"}} trailing"#;
        assert_eq!(
            extract_json_object(text),
            Some(r#"{"outer": {"inner": "val"}}"#.to_string())
        );
    }

    #[test]
    fn test_extract_json_object_not_object() {
        assert_eq!(extract_json_object("not json"), None);
    }

    #[test]
    fn test_extract_json_object_unclosed() {
        assert_eq!(extract_json_object("{unclosed"), None);
    }

    // === extract_hash_key_from_headers tests ===

    #[test]
    fn test_header_extraction_priority() {
        let mut headers = HashMap::new();
        headers.insert("x-request-id".to_string(), "req-1".to_string());
        headers.insert("x-session-id".to_string(), "sess-1".to_string());

        // x-session-id has higher priority than x-request-id
        let key = extract_hash_key_from_headers(&headers).unwrap();
        assert_eq!(key, "header:x-session-id:sess-1");
    }

    #[test]
    fn test_header_extraction_skips_empty() {
        let mut headers = HashMap::new();
        headers.insert("x-session-id".to_string(), "".to_string());
        headers.insert("x-user-id".to_string(), "user-1".to_string());

        let key = extract_hash_key_from_headers(&headers).unwrap();
        assert_eq!(key, "header:x-user-id:user-1");
    }

    #[test]
    fn test_header_extraction_no_match() {
        let mut headers = HashMap::new();
        headers.insert("x-custom-header".to_string(), "val".to_string());
        assert_eq!(extract_hash_key_from_headers(&headers), None);
    }

    // === extract_hash_key_from_body tests ===

    #[test]
    fn test_body_extraction_session_params_priority() {
        // session_params.session_id takes priority over direct session_id
        let text = r#"{"session_params": {"session_id": "nested"}, "session_id": "direct"}"#;
        let key = extract_hash_key_from_body(Some(text)).unwrap();
        assert_eq!(key, "session:nested");
    }

    #[test]
    fn test_body_extraction_user_field() {
        let text = r#"{"user": "alice", "prompt": "hi"}"#;
        let key = extract_hash_key_from_body(Some(text)).unwrap();
        assert_eq!(key, "user:alice");
    }

    #[test]
    fn test_body_extraction_legacy_session_id() {
        let text = r#"{"session_id": "legacy123", "prompt": "hi"}"#;
        let key = extract_hash_key_from_body(Some(text)).unwrap();
        assert_eq!(key, "session:legacy123");
    }

    #[test]
    fn test_body_extraction_legacy_user_id() {
        let text = r#"{"user_id": "uid456", "prompt": "hi"}"#;
        let key = extract_hash_key_from_body(Some(text)).unwrap();
        assert_eq!(key, "user:uid456");
    }

    #[test]
    fn test_body_extraction_empty() {
        assert_eq!(extract_hash_key_from_body(None), None);
        assert_eq!(extract_hash_key_from_body(Some("")), None);
    }

    #[test]
    fn test_body_extraction_no_known_fields() {
        let text = r#"{"prompt": "hello", "model": "llama"}"#;
        assert_eq!(extract_hash_key_from_body(Some(text)), None);
    }

    // === extract_hash_key (top-level) tests ===

    #[test]
    fn test_hash_key_headers_over_body() {
        let mut headers = HashMap::new();
        headers.insert("x-session-id".to_string(), "from-header".to_string());
        let body = r#"{"session_id": "from-body"}"#;

        let key = extract_hash_key(Some(body), Some(&headers));
        assert_eq!(key, "header:x-session-id:from-header");
    }

    #[test]
    fn test_hash_key_fallback_short_text() {
        let key = extract_hash_key(Some("short"), None);
        assert_eq!(key, "request:short");
    }

    #[test]
    fn test_hash_key_fallback_long_text() {
        let long_text = "x".repeat(200);
        let key = extract_hash_key(Some(&long_text), None);
        assert!(key.starts_with("request_hash:"));
        assert_eq!(key.len(), "request_hash:".len() + 16); // 16 hex chars

        // Same long text should produce same hash
        let key2 = extract_hash_key(Some(&long_text), None);
        assert_eq!(key, key2);
    }

    #[test]
    fn test_hash_key_fallback_none() {
        let key = extract_hash_key(None, None);
        assert_eq!(key, "request:");
    }

    // === find_field_start tests ===

    #[test]
    fn test_find_field_start_double_quoted() {
        let text = r#"{"field": "value"}"#;
        let pos = find_field_start(text, "field");
        assert!(pos.is_some());
        // Should point to after the colon
        let after = &text[pos.unwrap()..];
        assert!(after.trim_start().starts_with('"'));
    }

    #[test]
    fn test_find_field_start_single_quoted() {
        let text = r#"{'field': 'value'}"#;
        let pos = find_field_start(text, "field");
        assert!(pos.is_some());
    }

    #[test]
    fn test_find_field_start_missing() {
        let text = r#"{"other": "value"}"#;
        assert_eq!(find_field_start(text, "field"), None);
    }

    // === extract_session_id tests ===

    #[test]
    fn test_extract_session_id_from_header() {
        let mut headers = HashMap::new();
        headers.insert("x-session-id".to_string(), "traj-42".to_string());
        // Returns the raw value, without any "header:" prefix
        assert_eq!(
            extract_session_id(None, Some(&headers)),
            Some("traj-42".to_string())
        );
    }

    #[test]
    fn test_extract_session_id_header_priority_over_body() {
        let mut headers = HashMap::new();
        headers.insert("x-session-id".to_string(), "from-header".to_string());
        let body = r#"{"session_id": "from-body"}"#;
        assert_eq!(
            extract_session_id(Some(body), Some(&headers)),
            Some("from-header".to_string())
        );
    }

    #[test]
    fn test_extract_session_id_from_body() {
        let body = r#"{"session_id": "legacy123", "prompt": "hi"}"#;
        assert_eq!(
            extract_session_id(Some(body), None),
            Some("legacy123".to_string())
        );
    }

    #[test]
    fn test_extract_session_id_no_fallback() {
        // No explicit session identifier -> None (unlike extract_hash_key)
        let body = r#"{"prompt": "hello", "model": "llama"}"#;
        assert_eq!(extract_session_id(Some(body), None), None);
        assert_eq!(extract_session_id(None, None), None);
    }

    #[test]
    fn test_extract_session_id_decodes_json_strings() {
        // Escaped characters are decoded, so the id matches the one a client
        // passes to /finish_session.
        let body = r#"{"user": "a\"b\\c", "prompt": "hi"}"#;
        assert_eq!(
            extract_session_id(Some(body), None),
            Some(r#"a"b\c"#.to_string())
        );
        let body = r#"{"session_id": "café"}"#;
        assert_eq!(
            extract_session_id(Some(body), None),
            Some("café".to_string())
        );
    }

    #[test]
    fn test_extract_session_id_reads_top_level_fields_only() {
        // "role": "user" inside messages is not the top-level user field.
        let body = r#"{"messages": [{"role": "user", "content": "hi"}], "user": "traj-1"}"#;
        assert_eq!(
            extract_session_id(Some(body), None),
            Some("traj-1".to_string())
        );
        // Field names inside prompt or message text are not session ids.
        let body = r#"{"prompt": "Transcript\nuser: Bob says hi"}"#;
        assert_eq!(extract_session_id(Some(body), None), None);
        let body = r#"{"messages": [{"role": "user", "content": "session_id: s1"}]}"#;
        assert_eq!(extract_session_id(Some(body), None), None);
    }

    #[test]
    fn test_extract_session_id_non_json_text() {
        // Regular mode passes the prompt or another routing string, not JSON.
        assert_eq!(extract_session_id(Some("user: Alice asked"), None), None);
        assert_eq!(extract_session_id(Some("traj-7"), None), None);
        assert_eq!(extract_session_id(Some(""), None), None);
    }

    #[test]
    fn test_extract_session_id_body_precedence() {
        let body = r#"{"user_id": "d", "session_id": "c", "user": "b", "session_params": {"session_id": "a"}}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("a".to_string()));
        let body = r#"{"user_id": "d", "session_id": "c", "user": "b"}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("b".to_string()));
        let body = r#"{"user_id": "d", "session_id": "c"}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("c".to_string()));
        let body = r#"{"user_id": "d"}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("d".to_string()));
    }

    #[test]
    fn test_extract_session_id_value_types() {
        // Numbers are accepted; empty strings, null and other types fall
        // through to the next field.
        let body = r#"{"user_id": 42}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("42".to_string()));
        let body = r#"{"user": "", "session_id": null, "user_id": "u"}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("u".to_string()));
        let body = r#"{"session_params": "s", "user": {"id": 1}, "session_id": "c"}"#;
        assert_eq!(extract_session_id(Some(body), None), Some("c".to_string()));
    }

    fn chat_with_session_params(session_id: serde_json::Value) -> ChatCompletionRequest {
        let mut params = HashMap::new();
        params.insert("session_id".to_string(), session_id);
        ChatCompletionRequest {
            session_params: Some(params),
            ..Default::default()
        }
    }

    fn chat_with_other(pairs: &[(&str, serde_json::Value)]) -> ChatCompletionRequest {
        let mut chat = ChatCompletionRequest::default();
        for (key, value) in pairs {
            chat.other.insert(key.to_string(), value.clone());
        }
        chat
    }

    #[test]
    fn test_chat_hash_key_session_params() {
        let chat = chat_with_session_params(serde_json::json!("sess-1"));
        assert_eq!(chat_hash_key(&chat), Some("session:sess-1".to_string()));
    }

    #[test]
    fn test_chat_hash_key_user() {
        let chat = ChatCompletionRequest {
            user: Some("alice".to_string()),
            ..Default::default()
        };
        assert_eq!(chat_hash_key(&chat), Some("user:alice".to_string()));
    }

    #[test]
    fn test_chat_hash_key_other_session_id() {
        let chat = chat_with_other(&[("session_id", serde_json::json!("legacy123"))]);
        assert_eq!(chat_hash_key(&chat), Some("session:legacy123".to_string()));
    }

    #[test]
    fn test_chat_hash_key_other_user_id() {
        let chat = chat_with_other(&[("user_id", serde_json::json!("uid456"))]);
        assert_eq!(chat_hash_key(&chat), Some("user:uid456".to_string()));
    }

    #[test]
    fn test_chat_hash_key_precedence() {
        // All four sources present: session_params wins, then user, then the
        // passthrough session_id, then the passthrough user_id.
        let mut chat = chat_with_other(&[
            ("session_id", serde_json::json!("c")),
            ("user_id", serde_json::json!("d")),
        ]);
        chat.user = Some("b".to_string());
        let mut params = HashMap::new();
        params.insert("session_id".to_string(), serde_json::json!("a"));
        chat.session_params = Some(params);
        assert_eq!(chat_hash_key(&chat), Some("session:a".to_string()));

        chat.session_params = None;
        assert_eq!(chat_hash_key(&chat), Some("user:b".to_string()));

        chat.user = None;
        assert_eq!(chat_hash_key(&chat), Some("session:c".to_string()));

        chat.other.remove("session_id");
        assert_eq!(chat_hash_key(&chat), Some("user:d".to_string()));
    }

    #[test]
    fn test_chat_hash_key_session_params_overrides_other_session_id() {
        let mut chat = chat_with_other(&[("session_id", serde_json::json!("shadow"))]);
        let mut params = HashMap::new();
        params.insert("session_id".to_string(), serde_json::json!("typed"));
        chat.session_params = Some(params);
        assert_eq!(chat_hash_key(&chat), Some("session:typed".to_string()));
    }

    #[test]
    fn test_chat_hash_key_empty_session_params_falls_through() {
        let mut chat = chat_with_session_params(serde_json::json!(""));
        chat.user = Some("alice".to_string());
        assert_eq!(chat_hash_key(&chat), Some("user:alice".to_string()));
    }

    #[test]
    fn test_chat_hash_key_blank_nested_session_does_not_mask_user() {
        let mut chat = chat_with_session_params(serde_json::json!(" \t\n"));
        assert_eq!(chat_hash_key(&chat), None);
        chat.user = Some("alice".to_string());
        assert_eq!(chat_hash_key(&chat).as_deref(), Some("user:alice"));

        let chat = chat_with_session_params(serde_json::json!(" s "));
        assert_eq!(chat_hash_key(&chat).as_deref(), Some("session: s "));
    }

    #[test]
    fn test_chat_hash_key_non_string_session_params_falls_through() {
        // Booleans, null, objects and arrays are not session ids; the search
        // continues with the next field instead of giving up.
        for bad in [
            serde_json::json!(true),
            serde_json::json!(null),
            serde_json::json!({"id": 1}),
            serde_json::json!(["s"]),
        ] {
            let mut chat = chat_with_session_params(bad);
            chat.user = Some("alice".to_string());
            assert_eq!(chat_hash_key(&chat), Some("user:alice".to_string()));
        }
    }

    #[test]
    fn test_chat_hash_key_session_params_without_session_id_falls_through() {
        let mut params = HashMap::new();
        params.insert("other".to_string(), serde_json::json!("val"));
        let chat = ChatCompletionRequest {
            session_params: Some(params),
            user: Some("alice".to_string()),
            ..Default::default()
        };
        assert_eq!(chat_hash_key(&chat), Some("user:alice".to_string()));
    }

    #[test]
    fn test_chat_hash_key_empty_user_falls_through() {
        let mut chat = chat_with_other(&[("session_id", serde_json::json!("legacy123"))]);
        chat.user = Some(String::new());
        assert_eq!(chat_hash_key(&chat), Some("session:legacy123".to_string()));
    }

    #[test]
    fn test_chat_hash_key_invalid_other_session_id_falls_through() {
        for bad in [
            serde_json::json!(""),
            serde_json::json!(null),
            serde_json::json!(false),
            serde_json::json!({"id": 1}),
        ] {
            let chat = chat_with_other(&[
                ("session_id", bad),
                ("user_id", serde_json::json!("uid456")),
            ]);
            assert_eq!(chat_hash_key(&chat), Some("user:uid456".to_string()));
        }
    }

    #[test]
    fn test_chat_hash_key_numeric_ids() {
        let chat = chat_with_session_params(serde_json::json!(42));
        assert_eq!(chat_hash_key(&chat), Some("session:42".to_string()));

        let chat = chat_with_other(&[("session_id", serde_json::json!(7))]);
        assert_eq!(chat_hash_key(&chat), Some("session:7".to_string()));

        let chat = chat_with_other(&[("user_id", serde_json::json!(99))]);
        assert_eq!(chat_hash_key(&chat), Some("user:99".to_string()));
    }

    #[test]
    fn test_chat_hash_key_none_when_missing() {
        let chat = ChatCompletionRequest::default();
        assert_eq!(chat_hash_key(&chat), None);
    }

    #[test]
    fn test_chat_hash_key_none_when_all_invalid() {
        let mut chat = chat_with_other(&[
            ("session_id", serde_json::json!(null)),
            ("user_id", serde_json::json!(["u"])),
        ]);
        chat.user = Some(String::new());
        let mut params = HashMap::new();
        params.insert("session_id".to_string(), serde_json::json!(false));
        chat.session_params = Some(params);
        assert_eq!(chat_hash_key(&chat), None);
    }
}
