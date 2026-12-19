//! Self-contained affinity prompt extraction, cache-identity scoping, and
//! session-turn gating for the standalone SMetric policy.

use std::io::Write;

use http::HeaderMap;
use serde_json::{Map as JsonMap, Value};
use sha2::{Digest, Sha256};

use super::state::MAX_COMMIT_CHARS;
use crate::policies::PolicyRequestInput;
use crate::protocols::spec::{
    ChatCompletionRequest, ChatMessage, CompletionRequest, GenerateRequest, PromptInput,
    StringOrArray, UserMessageContent,
};

pub(super) const SESSION_TURN_HEADER: &str = "x-session-turn";
/// Maximum JSON recursion depth accepted by all recursive prompt/cache walkers.
pub(super) const MAX_JSON_DEPTH: usize = 64;
/// Maximum JSON AST nodes accepted during canonical prompt/scope serialization.
pub(super) const MAX_JSON_NODES: usize = 16_384;

const NESTED_PARAM_CONTAINERS: [&str; 3] = ["extra_body", "sampling_params", "sampling_parameters"];

const OUT_OF_BAND_MULTIMODAL_KEYS: [&str; 6] = [
    "multi_modal_data",
    "mm_processor_kwargs",
    "prompt_embeds",
    "input_embeds",
    "input_embeddings",
    "features",
];

const OPAQUE_CACHE_KEYS: [&str; 13] = [
    "lora_request",
    "lora_id",
    "lora_int_id",
    "prompt_adapter_request",
    "prompt_adapter_name",
    "prompt_adapter_id",
    "chat_template",
    "chat_template_content_format",
    "truncate_prompt_tokens",
    "documents",
    "extra_body",
    "sampling_params",
    "sampling_parameters",
];

/// Cache-affecting keys that disallow sharing when hidden inside `/generate`'s
/// `sampling_params` object.
const GENERATE_SAMPLING_OPAQUE_KEYS: [&str; 18] = [
    "cache_salt",
    "lora_name",
    "lora_path",
    "lora_request",
    "lora_id",
    "lora_int_id",
    "prompt_adapter_request",
    "prompt_adapter_name",
    "prompt_adapter_id",
    "truncate_prompt_tokens",
    "add_special_tokens",
    "chat_template",
    "chat_template_kwargs",
    "documents",
    "reasoning_effort",
    "extra_body",
    "sampling_params",
    "sampling_parameters",
];

/// Route format discriminator embedded into every tree key so prompts from
/// different wire formats never alias in the prefix tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteFormat {
    Chat,
    Completion,
    Generate,
}

impl RouteFormat {
    pub(super) fn from_route(route: &str) -> Option<Self> {
        let path = route.split('?').next().unwrap_or(route);
        match path {
            "/v1/chat/completions" => Some(Self::Chat),
            "/v1/completions" => Some(Self::Completion),
            "/generate" => Some(Self::Generate),
            _ => None,
        }
    }

    pub(super) fn discriminator(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Completion => "completion",
            Self::Generate => "generate",
        }
    }
}

/// Cache isolation identity for HTTP text-tree prefix lookups.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum CacheIdentity {
    #[default]
    Shared,
    /// Fixed-length SHA-256 hex digest over canonical cache-affecting fields.
    Scoped(String),
    /// Cache scope cannot be determined safely (opaque adapters/templates/flags);
    /// disables tree reads/writes and rate sampling while still tracking pending work.
    Unknown,
}

/// Extracted text-only affinity prompt and routing metadata for SMetric.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RoutingPrompt {
    pub(super) format: RouteFormat,
    pub(super) text: String,
    pub(super) total_chars: usize,
    pub(super) est_hit_chars: usize,
    pub(super) cache_identity: CacheIdentity,
    pub(super) allow_cache_affinity: bool,
    pub(super) is_prompt_echo: bool,
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    if s.len() <= max_chars {
        return s;
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn take_prefix_and_count_chars(s: &str, max_chars: usize) -> (String, usize) {
    if s.is_ascii() {
        let total_chars = s.len();
        return (s[..total_chars.min(max_chars)].to_owned(), total_chars);
    }
    let mut total_chars = 0usize;
    let mut prefix_byte_end = s.len();
    for (byte_idx, _) in s.char_indices() {
        if total_chars == max_chars {
            prefix_byte_end = byte_idx;
        }
        total_chars += 1;
    }
    (s[..prefix_byte_end].to_owned(), total_chars)
}

/// UTF-8-aware bounded writer that retains at most `max_chars` characters in
/// memory while continuing to count `total_chars` across the entire stream.
struct BoundedCharWriter {
    buf: Vec<u8>,
    max_chars: usize,
    stored_chars: usize,
    total_chars: usize,
    /// True when the latest UTF-8 character started before `max_chars` was
    /// reached so its trailing continuation bytes (`10xxxxxx`) are still kept.
    capturing_char: bool,
}

impl BoundedCharWriter {
    fn new(max_chars: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_chars,
            stored_chars: 0,
            total_chars: 0,
            capturing_char: false,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.is_ascii() {
            let take = self
                .max_chars
                .saturating_sub(self.stored_chars)
                .min(bytes.len());
            if take > 0 {
                self.buf.extend_from_slice(&bytes[..take]);
                self.stored_chars += take;
            }
            self.total_chars = self.total_chars.saturating_add(bytes.len());
            self.capturing_char = false;
            return;
        }
        if self.stored_chars >= self.max_chars && !self.capturing_char {
            let chars = bytes.iter().filter(|&&b| (b & 0xC0) != 0x80).count();
            self.total_chars = self.total_chars.saturating_add(chars);
            return;
        }
        if self.stored_chars < self.max_chars
            && self.stored_chars.saturating_add(bytes.len()) <= self.max_chars
        {
            let chars = bytes.iter().filter(|&&b| (b & 0xC0) != 0x80).count();
            self.buf.extend_from_slice(bytes);
            self.stored_chars += chars;
            self.total_chars = self.total_chars.saturating_add(chars);
            self.capturing_char = true;
            return;
        }
        for (i, &b) in bytes.iter().enumerate() {
            if (b & 0xC0) != 0x80 {
                if self.stored_chars < self.max_chars {
                    self.buf.push(b);
                    self.stored_chars += 1;
                    self.total_chars = self.total_chars.saturating_add(1);
                    self.capturing_char = true;
                } else {
                    self.capturing_char = false;
                    let tail_chars = bytes[i..].iter().filter(|&&x| (x & 0xC0) != 0x80).count();
                    self.total_chars = self.total_chars.saturating_add(tail_chars);
                    return;
                }
            } else if self.capturing_char {
                self.buf.push(b);
            }
        }
    }
}

impl Write for BoundedCharWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.push_bytes(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct BoundedPromptBuf {
    writer: BoundedCharWriter,
    nodes: usize,
}

impl BoundedPromptBuf {
    fn new(max_chars: usize) -> Self {
        Self {
            writer: BoundedCharWriter::new(max_chars),
            nodes: 0,
        }
    }

    fn push_str(&mut self, s: &str) {
        self.writer.push_bytes(s.as_bytes());
    }

    fn write_json(&mut self, value: &Value) -> Result<(), ()> {
        write_canonical_json(&mut self.writer, value, 0, &mut self.nodes).map_err(|_| ())
    }

    fn total_chars(&self) -> usize {
        self.writer.total_chars
    }

    fn into_string(self) -> Option<String> {
        String::from_utf8(self.writer.buf).ok()
    }
}

impl RoutingPrompt {
    /// Build a disjoint, prefix-free tree key combining the route format
    /// discriminator (`chat`/`completion`/`generate`) and `CacheIdentity`,
    /// truncating the prompt body at a UTF-8 boundary to fit within
    /// `max_commit_chars` and `max_tree_size`.
    ///
    /// Returns `(scoped_text, prefix_char_count, effective_cap)` or `None` when
    /// `CacheIdentity::Unknown` or the tree budget cannot fit any prompt chars.
    pub(super) fn scoped_tree_text_capped(
        &self,
        max_tree_size: usize,
        max_commit_chars: usize,
    ) -> Option<(String, usize, usize)> {
        if max_tree_size == 0 {
            return None;
        }
        let disc = self.format.discriminator();
        let disc_chars = disc.len(); // ASCII
        let (prefix_chars, scope) = match &self.cache_identity {
            CacheIdentity::Shared => (disc_chars + 2, None),
            CacheIdentity::Scoped(scope) => {
                (disc_chars + scope.chars().count() + 3, Some(scope.as_str()))
            }
            CacheIdentity::Unknown => return None,
        };
        let effective_cap = max_tree_size
            .saturating_sub(prefix_chars)
            .min(max_commit_chars);
        if effective_cap == 0 {
            return None;
        }
        let body = truncate_chars(&self.text, effective_cap);
        match scope {
            None => {
                let mut out = String::with_capacity(1 + disc.len() + 1 + body.len());
                out.push('0');
                out.push_str(disc);
                out.push('\0');
                out.push_str(body);
                Some((out, prefix_chars, effective_cap))
            }
            Some(scope) => {
                let mut out =
                    String::with_capacity(1 + disc.len() + 1 + scope.len() + 1 + body.len());
                out.push('1');
                out.push_str(disc);
                out.push('\0');
                out.push_str(scope);
                out.push('\0');
                out.push_str(body);
                Some((out, prefix_chars, effective_cap))
            }
        }
    }
}

/// Fast pre-serialization check for routes and requests that may yield a text prefix.
pub(super) fn may_have_text_prefix(route: &str, req: &dyn std::any::Any) -> bool {
    if !matches!(
        route,
        "/v1/chat/completions" | "/v1/completions" | "/generate"
    ) {
        return false;
    }
    if let Some(chat) = req.downcast_ref::<ChatCompletionRequest>() {
        if has_out_of_band_multimodal_or_embeds(&chat.other, 0)
            || chat.other.get("audio").is_some_and(|v| !v.is_null())
            || !modalities_is_text_only(&chat.other)
        {
            return false;
        }
        let parts_ok = |parts: &[Value], allow_refusal: bool| {
            parts.iter().all(|p| {
                let ty = p.get("type").and_then(Value::as_str);
                ty == Some("text") || (allow_refusal && ty == Some("refusal"))
            })
        };
        return chat.messages.iter().all(|msg| match msg {
            ChatMessage::System {
                content: UserMessageContent::Parts(parts),
                ..
            }
            | ChatMessage::User {
                content: UserMessageContent::Parts(parts),
                ..
            } => parts_ok(parts, false),
            ChatMessage::Assistant {
                content: Some(UserMessageContent::Parts(parts)),
                ..
            } => parts_ok(parts, true),
            _ => true,
        });
    }
    if let Some(comp) = req.downcast_ref::<CompletionRequest>() {
        return matches!(comp.prompt, PromptInput::String(_))
            && comp.suffix.as_deref().is_none_or(str::is_empty)
            && !has_out_of_band_multimodal_or_embeds(&comp.other, 0);
    }
    if let Some(gen_req) = req.downcast_ref::<GenerateRequest>() {
        return gen_req.input_ids.is_none()
            && (gen_req.text.is_some()
                || matches!(gen_req.prompt, Some(StringOrArray::String(_))));
    }
    true
}

/// Extract a text-only [`RoutingPrompt`] from a lifecycle request input.
///
/// Returns `None` for unsupported routes (e.g. `/v1/embeddings`), missing or
/// malformed JSON bodies, multimodal content parts (including inside tool JSON),
/// unknown chat roles, completion `suffix`, and batched or token-ID prompts.
pub(super) fn extract_prompt(input: &PolicyRequestInput<'_>) -> Option<RoutingPrompt> {
    let format = RouteFormat::from_route(input.route)?;
    let obj = input.body_json?.as_object()?;
    if has_out_of_band_multimodal_or_embeds(obj, 0) {
        return None;
    }
    let turn_allows = allows_affinity_for_turn(input.headers);
    match format {
        RouteFormat::Chat => extract_chat_prompt(obj, turn_allows),
        RouteFormat::Completion => extract_completion_prompt(obj, turn_allows),
        RouteFormat::Generate => extract_generate_prompt(obj, turn_allows),
    }
}

/// Gate cache affinity on `x-session-turn`: turn `<= 1` disables affinity so
/// first turns always spread across workers.
pub(super) fn allows_affinity_for_turn(headers: Option<&HeaderMap>) -> bool {
    let Some(headers) = headers else {
        return true;
    };
    headers.get_all(SESSION_TURN_HEADER).iter().all(|value| {
        value
            .to_str()
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_none_or(|turn| turn > 1)
    })
}

fn nonempty_tool_defs(value: Option<&Value>) -> Option<&Value> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) if arr.is_empty() => None,
        Some(other) => Some(other),
    }
}

fn non_default_tool_choice<'a>(
    fields: &'a JsonMap<String, Value>,
    defs_key: &str,
    choice_key: &str,
) -> Option<&'a Value> {
    nonempty_tool_defs(fields.get(defs_key))?;
    fields
        .get(choice_key)
        .filter(|v| !v.is_null() && v.as_str() != Some("auto"))
}

fn extract_chat_prompt(obj: &JsonMap<String, Value>, turn_allows: bool) -> Option<RoutingPrompt> {
    if obj.get("audio").is_some_and(|v| !v.is_null()) || !modalities_is_text_only(obj) {
        return None;
    }
    let messages = obj.get("messages")?.as_array()?;
    if messages.len() > MAX_JSON_NODES {
        return None;
    }
    let mut buf = BoundedPromptBuf::new(MAX_COMMIT_CHARS);
    // Stable static metadata precedes messages so appending a turn preserves prefixes.
    if let Some(tools) = nonempty_tool_defs(obj.get("tools")) {
        buf.push_str("tools:");
        buf.write_json(tools).ok()?;
        buf.push_str("\n");
    }
    if let Some(functions) = nonempty_tool_defs(obj.get("functions")) {
        buf.push_str("functions:");
        buf.write_json(functions).ok()?;
        buf.push_str("\n");
    }

    let mut est_hit_chars = 0usize;
    let mut has_assistant = false;
    let mut tool_nodes = 0usize;
    for (prior_messages, msg) in messages.iter().enumerate() {
        let msg_obj = msg.as_object()?;
        if msg_obj.get("audio").is_some_and(|v| !v.is_null()) {
            return None;
        }
        let role = msg_obj.get("role")?.as_str()?;
        match role {
            "developer" | "system" | "user" => {
                if !chat_content_is_text_only(msg_obj.get("content"), false) {
                    return None;
                }
            }
            "assistant" => {
                if !chat_content_is_text_only(msg_obj.get("content"), true) {
                    return None;
                }
            }
            "tool" => {
                if let Some(content) = msg_obj.get("content").filter(|v| !v.is_null()) {
                    if !tool_content_is_text_only(content, content.is_array(), 0, &mut tool_nodes) {
                        return None;
                    }
                }
            }
            "function" => {
                if let Some(content) = msg_obj.get("content").filter(|v| !v.is_null()) {
                    if !content.is_string() {
                        return None;
                    }
                }
            }
            _ => return None, // Unknown roles cannot safely approximate text-only prompts.
        }
        // Record the char boundary BEFORE the last assistant message so `est_hit_chars`
        // matches the exact prefix committed on Turn k-1 (excluding Turn k-1's un-committed
        // assistant reply) and Turn 2 never loses affinity when assistant1 is long.
        let pre_msg_chars = buf.total_chars();
        buf.write_json(msg).ok()?;
        buf.push_str("\n");
        if role == "assistant" && prior_messages > 0 {
            has_assistant = true;
            est_hit_chars = pre_msg_chars;
        }
    }

    let total_chars = buf.total_chars();
    let text = buf.into_string()?;
    let allows_read = allows_prefix_cache_read(obj, false);
    let is_prompt_echo = fields_echo_prompt(obj, 0);
    let cache_identity = extract_http_cache_identity(obj, RouteFormat::Chat, allows_read);

    Some(RoutingPrompt {
        format: RouteFormat::Chat,
        text,
        total_chars,
        est_hit_chars,
        cache_identity,
        allow_cache_affinity: allows_read && has_assistant && est_hit_chars > 0 && turn_allows,
        is_prompt_echo,
    })
}

fn extract_completion_prompt(
    obj: &JsonMap<String, Value>,
    turn_allows: bool,
) -> Option<RoutingPrompt> {
    if !suffix_is_empty(obj) {
        return None;
    }
    let prompt = obj.get("prompt")?.as_str()?;
    let (text, total_chars) = take_prefix_and_count_chars(prompt, MAX_COMMIT_CHARS);
    let est_hit_chars = total_chars;
    let allows_read = allows_prefix_cache_read(obj, false);
    let is_prompt_echo = fields_echo_prompt(obj, 0);
    let cache_identity = extract_http_cache_identity(obj, RouteFormat::Completion, allows_read);

    Some(RoutingPrompt {
        format: RouteFormat::Completion,
        text,
        total_chars,
        est_hit_chars,
        cache_identity,
        allow_cache_affinity: allows_read && turn_allows,
        is_prompt_echo,
    })
}

fn extract_generate_prompt(
    obj: &JsonMap<String, Value>,
    turn_allows: bool,
) -> Option<RoutingPrompt> {
    if obj.get("input_ids").is_some_and(|v| !v.is_null()) || !suffix_is_empty(obj) {
        return None;
    }
    let prompt = if let Some(val) = obj.get("text").filter(|v| !v.is_null()) {
        val.as_str()?
    } else if let Some(val) = obj.get("prompt").filter(|v| !v.is_null()) {
        val.as_str()?
    } else {
        return None;
    };

    let (text, total_chars) = take_prefix_and_count_chars(prompt, MAX_COMMIT_CHARS);
    let est_hit_chars = total_chars;
    let params = obj.get("parameters").and_then(Value::as_object);
    let params_disable_read = params.is_some_and(|p| {
        p.get("decoder_input_details")
            .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
    });
    let params_echo = params
        .and_then(|p| p.get("return_full_text"))
        .and_then(Value::as_bool)
        == Some(true);
    let allows_read = allows_prefix_cache_read(obj, true) && !params_disable_read;
    let is_prompt_echo = fields_echo_prompt(obj, 0) || params_echo;
    let cache_identity = extract_http_cache_identity(obj, RouteFormat::Generate, allows_read);

    Some(RoutingPrompt {
        format: RouteFormat::Generate,
        text,
        total_chars,
        est_hit_chars,
        cache_identity,
        allow_cache_affinity: allows_read && turn_allows,
        is_prompt_echo,
    })
}

fn suffix_is_empty(obj: &JsonMap<String, Value>) -> bool {
    match obj.get("suffix") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(_) => false,
    }
}

fn modalities_is_text_only(obj: &JsonMap<String, Value>) -> bool {
    match obj.get("modalities") {
        None | Some(Value::Null) => true,
        Some(Value::Array(items)) => items.iter().all(|item| item.as_str() == Some("text")),
        Some(_) => false,
    }
}

fn has_out_of_band_multimodal_or_embeds(fields: &JsonMap<String, Value>, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return true;
    }
    if OUT_OF_BAND_MULTIMODAL_KEYS
        .iter()
        .any(|key| fields.get(*key).is_some_and(|v| !v.is_null()))
    {
        return true;
    }
    NESTED_PARAM_CONTAINERS.iter().any(|key| {
        fields
            .get(*key)
            .and_then(Value::as_object)
            .is_some_and(|nested| has_out_of_band_multimodal_or_embeds(nested, depth + 1))
    })
}

fn is_text_part(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("text")
        && part.get("text").is_some_and(Value::is_string)
}

fn is_refusal_part(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("refusal")
        && part.get("refusal").is_some_and(Value::is_string)
}

fn chat_content_is_text_only(content: Option<&Value>, allow_refusal: bool) -> bool {
    match content {
        None | Some(Value::Null | Value::String(_)) => true,
        Some(Value::Array(parts)) => {
            parts.len() <= MAX_JSON_NODES
                && parts
                    .iter()
                    .all(|part| is_text_part(part) || (allow_refusal && is_refusal_part(part)))
        }
        Some(_) => false,
    }
}

fn tool_content_is_text_only(
    content: &Value,
    is_content_part: bool,
    depth: usize,
    nodes: &mut usize,
) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    *nodes = nodes.saturating_add(1);
    if *nodes > MAX_JSON_NODES {
        return false;
    }
    match content {
        Value::Array(parts) => {
            if (*nodes).saturating_add(parts.len()) > MAX_JSON_NODES {
                return false;
            }
            parts
                .iter()
                .all(|part| tool_content_is_text_only(part, is_content_part, depth + 1, nodes))
        }
        Value::Object(object) => {
            if (*nodes).saturating_add(object.len()) > MAX_JSON_NODES {
                return false;
            }
            if is_content_part && object.contains_key("type") && !is_text_part(content) {
                return false;
            }
            if matches!(
                object.get("type").and_then(Value::as_str),
                Some(
                    "image_url"
                        | "image_embeds"
                        | "audio_embeds"
                        | "video_embeds"
                        | "input_image"
                        | "input_audio"
                        | "audio_url"
                        | "audio"
                        | "image"
                        | "video"
                        | "video_url"
                        | "input_video"
                        | "file"
                        | "input_file"
                )
            ) {
                return false;
            }
            object.iter().all(|(key, value)| {
                tool_content_is_text_only(value, key == "content", depth + 1, nodes)
            })
        }
        _ => true,
    }
}

fn allows_prefix_cache_read(fields: &JsonMap<String, Value>, check_return_logprob: bool) -> bool {
    fn inspect(
        fields: &JsonMap<String, Value>,
        check_return_logprob: bool,
        echo: &mut bool,
        logprobs: &mut bool,
        depth: usize,
    ) -> bool {
        if depth > MAX_JSON_DEPTH {
            return false;
        }
        if !matches!(
            fields.get("skip_reading_prefix_cache"),
            None | Some(Value::Null | Value::Bool(false))
        ) || fields
            .get("prompt_logprobs")
            .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
            || ["prompt_logprob_token_ids", "prompt_logprob_start"]
                .iter()
                .any(|k| fields.get(*k).is_some_and(|v| !v.is_null()))
        {
            return false;
        }
        match fields.get("echo") {
            None | Some(Value::Null | Value::Bool(false)) => {}
            Some(Value::Bool(true)) => *echo = true,
            Some(_) => return false,
        }
        *logprobs |= ["logprobs", "top_logprobs"].iter().any(|k| {
            fields
                .get(*k)
                .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
        });
        if check_return_logprob
            && fields
                .get("return_logprob")
                .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
        {
            *logprobs = true;
        }
        for key in NESTED_PARAM_CONTAINERS {
            if let Some(value) = fields.get(key).filter(|v| !v.is_null()) {
                let Some(nested) = value.as_object() else {
                    return false;
                };
                if !inspect(nested, check_return_logprob, echo, logprobs, depth + 1) {
                    return false;
                }
            }
        }
        true
    }
    let mut echo = false;
    let mut logprobs = false;
    inspect(fields, check_return_logprob, &mut echo, &mut logprobs, 0) && !(echo && logprobs)
}

fn fields_echo_prompt(fields: &JsonMap<String, Value>, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return true;
    }
    if fields.get("echo").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    NESTED_PARAM_CONTAINERS.iter().any(|key| {
        fields
            .get(*key)
            .and_then(Value::as_object)
            .is_some_and(|nested| fields_echo_prompt(nested, depth + 1))
    })
}

fn opt_nonempty_str<'a>(
    fields: &'a JsonMap<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, ()> {
    match fields.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v.as_str().map(|s| (!s.is_empty()).then_some(s)).ok_or(()),
    }
}

fn opt_bool(fields: &JsonMap<String, Value>, key: &str) -> Result<Option<bool>, ()> {
    match fields.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v.as_bool().map(Some).ok_or(()),
    }
}

struct CacheScopeFields<'a> {
    model: Option<&'a str>,
    adapter: Option<&'a str>,
    salt: Option<&'a str>,
    add_special: Option<bool>,
    reasoning_effort: Option<&'a str>,
    chat_template_kwargs: Option<&'a Value>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    tool_choice: Option<&'a Value>,
    function_call: Option<&'a Value>,
    generate_truncate: Option<&'a Value>,
}

impl CacheScopeFields<'_> {
    fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.adapter.is_none()
            && self.salt.is_none()
            && self.add_special.is_none()
            && self.reasoning_effort.is_none()
            && self.chat_template_kwargs.is_none()
            && self.add_generation_prompt.is_none()
            && self.continue_final_message.is_none()
            && self.tool_choice.is_none()
            && self.function_call.is_none()
            && self.generate_truncate.is_none()
    }
}

fn extract_http_cache_identity(
    fields: &JsonMap<String, Value>,
    format: RouteFormat,
    allows_read: bool,
) -> CacheIdentity {
    if !allows_read {
        return CacheIdentity::Unknown;
    }

    for &key in &OPAQUE_CACHE_KEYS {
        if format == RouteFormat::Generate && key == "sampling_params" {
            // Native `/generate` routinely carries benign sampling params (`max_new_tokens`,
            // `temperature`); only treat `sampling_params` as opaque if non-object or if it
            // carries cache-affecting keys.
            if let Some(sp) = fields.get(key).filter(|v| !v.is_null()) {
                let Some(sp_obj) = sp.as_object() else {
                    return CacheIdentity::Unknown;
                };
                if GENERATE_SAMPLING_OPAQUE_KEYS
                    .iter()
                    .any(|k| sp_obj.get(*k).is_some_and(|v| !v.is_null()))
                {
                    return CacheIdentity::Unknown;
                }
            }
            continue;
        }
        if fields.get(key).is_some_and(|v| !v.is_null()) {
            return CacheIdentity::Unknown;
        }
    }

    let Ok(model) = opt_nonempty_str(fields, "model") else {
        return CacheIdentity::Unknown;
    };
    let Ok(path_lora) = opt_nonempty_str(fields, "lora_path") else {
        // Batch `lora_path` arrays or non-strings fall through as Unknown.
        return CacheIdentity::Unknown;
    };
    let Ok(other_lora) = opt_nonempty_str(fields, "lora_name") else {
        return CacheIdentity::Unknown;
    };
    let adapter = match (path_lora, other_lora) {
        (Some(a), Some(b)) if a != b => return CacheIdentity::Unknown,
        (a, b) => a.or(b),
    };
    let Ok(salt) = opt_nonempty_str(fields, "cache_salt") else {
        return CacheIdentity::Unknown;
    };
    let Ok(add_special) = opt_bool(fields, "add_special_tokens") else {
        return CacheIdentity::Unknown;
    };
    let add_special = add_special.filter(|&v| !v);

    let (
        reasoning_effort,
        chat_template_kwargs,
        add_generation_prompt,
        continue_final_message,
        tool_choice,
        function_call,
    ) = if format == RouteFormat::Chat {
        let Ok(effort) = opt_nonempty_str(fields, "reasoning_effort") else {
            return CacheIdentity::Unknown;
        };
        let kwargs = match fields.get("chat_template_kwargs").filter(|v| !v.is_null()) {
            None => None,
            Some(v @ Value::Object(map)) => (!map.is_empty()).then_some(v),
            Some(_) => return CacheIdentity::Unknown,
        };
        let Ok(add_gen) = opt_bool(fields, "add_generation_prompt") else {
            return CacheIdentity::Unknown;
        };
        let add_gen = add_gen.filter(|&v| !v);
        let Ok(continue_final) = opt_bool(fields, "continue_final_message") else {
            return CacheIdentity::Unknown;
        };
        let continue_final = continue_final.filter(|&v| v);
        let tool_choice = non_default_tool_choice(fields, "tools", "tool_choice");
        let function_call = non_default_tool_choice(fields, "functions", "function_call");
        (
            effort,
            kwargs,
            add_gen,
            continue_final,
            tool_choice,
            function_call,
        )
    } else {
        (None, None, None, None, None, None)
    };

    let generate_truncate = if format == RouteFormat::Generate {
        match fields.get("parameters").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::Object(params)) => params.get("truncate").filter(|v| !v.is_null()),
            Some(_) => return CacheIdentity::Unknown,
        }
    } else {
        None
    };

    let scope = CacheScopeFields {
        model,
        adapter,
        salt,
        add_special,
        reasoning_effort,
        chat_template_kwargs,
        add_generation_prompt,
        continue_final_message,
        tool_choice,
        function_call,
        generate_truncate,
    };
    if scope.is_empty() {
        return CacheIdentity::Shared;
    }

    let mut hasher = Sha256::new();
    if write_cache_scope_tuple(&mut hasher, &scope).is_err() {
        return CacheIdentity::Unknown;
    }
    CacheIdentity::Scoped(format!("{:x}", hasher.finalize()))
}

fn write_opt_canonical<W: Write>(
    writer: &mut W,
    value: Option<&Value>,
    nodes: &mut usize,
) -> std::io::Result<()> {
    match value {
        Some(v) => write_canonical_json(writer, v, 0, nodes),
        None => writer.write_all(b"null"),
    }
}

fn write_cache_scope_tuple<W: Write>(
    writer: &mut W,
    scope: &CacheScopeFields<'_>,
) -> std::io::Result<()> {
    let mut nodes = 0usize;
    writer.write_all(b"[")?;
    serde_json::to_writer(
        &mut *writer,
        &(
            scope.model,
            scope.adapter,
            scope.salt,
            scope.add_special,
            scope.reasoning_effort,
            scope.add_generation_prompt,
            scope.continue_final_message,
        ),
    )
    .map_err(std::io::Error::other)?;
    for value in [
        scope.chat_template_kwargs,
        scope.tool_choice,
        scope.function_call,
        scope.generate_truncate,
    ] {
        writer.write_all(b",")?;
        write_opt_canonical(writer, value, &mut nodes)?;
    }
    writer.write_all(b"]")
}

/// Serialize `value` as compact JSON with object keys sorted lexicographically
/// at every depth so semantically identical JSON produces identical bytes.
fn write_canonical_json<W: Write>(
    writer: &mut W,
    value: &Value,
    depth: usize,
    nodes: &mut usize,
) -> std::io::Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "JSON nesting depth exceeded MAX_JSON_DEPTH",
        ));
    }
    *nodes = nodes.saturating_add(1);
    if *nodes > MAX_JSON_NODES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "JSON node count exceeded MAX_JSON_NODES",
        ));
    }
    match value {
        Value::Object(map) => {
            if (*nodes).saturating_add(map.len()) > MAX_JSON_NODES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "JSON node count exceeded MAX_JSON_NODES",
                ));
            }
            writer.write_all(b"{")?;
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            for (idx, key) in keys.into_iter().enumerate() {
                if idx > 0 {
                    writer.write_all(b",")?;
                }
                serde_json::to_writer(&mut *writer, key).map_err(std::io::Error::other)?;
                writer.write_all(b":")?;
                write_canonical_json(&mut *writer, &map[key], depth + 1, nodes)?;
            }
            writer.write_all(b"}")
        }
        Value::Array(items) => {
            if (*nodes).saturating_add(items.len()) > MAX_JSON_NODES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "JSON node count exceeded MAX_JSON_NODES",
                ));
            }
            writer.write_all(b"[")?;
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    writer.write_all(b",")?;
                }
                write_canonical_json(&mut *writer, item, depth + 1, nodes)?;
            }
            writer.write_all(b"]")
        }
        _ => serde_json::to_writer(writer, value).map_err(std::io::Error::other),
    }
}
